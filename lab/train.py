"""
Train one tiny model for a few minutes and score it on language modelling + the probes in lab/tasks.py.

  python -m lab.train name=base
  python -m lab.train name=pkm model.pkm_layers=3
  python -m lab.train name=swa model.attn=swa model.window=64 model.global_every=3
  python -m lab.train name=bot bot=true            # your compressed-memory bottleneck loss (bottleneck.py)
settings: key=value (RunConfig) and model.key=value (lab/model.py LabConfig); --key=value / --flag work too.

data: Cosmopedia tokens (datasets/cosmo20g.tok16k) at random offsets, mixed with synthetic task blocks
(task_frac of the rows; loss only on the answers there). Schedule: warmup, flat, linear cooldown to 0 over the
last cooldown_frac (the cooldown alone was worth 0.44 of loss in the big run, so every lab run gets one).
results: one line per run appended to lab/runs/results.jsonl; the eval history goes to lab/runs/<name>/log.jsonl.
compare runs with: python -m lab.sweep report
"""
import json
import math
import os
import queue
import random
import sys
import threading
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from lab import tasks as K                    # noqa: E402
from lab.model import LabConfig, LabModel     # noqa: E402
from muon import Muon                         # noqa: E402

DATA = os.path.join(ROOT, "datasets", "cosmo20g.tok16k")
TOKENIZER = os.path.join(ROOT, "datasets", "tokenizer16k_cosmo200.json")
RUNS = os.path.join(ROOT, "lab", "runs")


@dataclass
class RunConfig:
    name: str = "base"
    tag: str = ""                 # free label, e.g. the sweep a run belongs to
    steps: int = 3000
    micro_batch: int = 16
    grad_accum: int = 2           # 32 x context tokens per step
    warmup: int = 100
    cooldown_frac: float = 0.3
    muon_lr: float = 0.02
    adam_lr: float = 0.008        # norms, scalars, side-path vectors
    emb_lr: float = 0.03
    head_lr: float = 0.008
    pkm_lr: float = 0.01          # memory keys/values/query (AdamW)
    weight_decay: float = 0.0
    task_frac: float = 0.25       # share of rows that are synthetic task blocks
    tasks: str = "recall,grounded,multihop,arith"
    eval_every: int = 500
    eval_spans: int = 400         # answers scored per probe
    val_blocks: int = 128         # LM val loss on this many context-length blocks
    seed: int = 0
    compile: bool = True
    # your compressed-memory bottleneck loss (bottleneck.py), training-only
    bot: bool = False
    bot_m: int = 32
    bot_dz: int = 64
    bot_dim: int = 128
    bot_dec_layers: int = 1
    bot_lambda: float = 0.3
    bot_beta: float = 1e-3
    bot_read_layer: int = None


DEV = "cuda" if torch.cuda.is_available() else "cpu"
AMP = torch.autocast(device_type=DEV, dtype=torch.bfloat16)


def lr_mult(rc, step):
    if step < rc.warmup:
        return (step + 1) / rc.warmup
    start = rc.steps - int(rc.cooldown_frac * rc.steps)
    return 1.0 if step < start else max(0.0, 1.0 - (step - start + 1) / max(1, rc.steps - start))


def make_side(rc, c):
    from bottleneck import BotConfig, Bottleneck
    from model import Config
    proxy = Config(vocab_size=c.vocab_size, context=c.context, dim=c.dim, n_heads=c.n_heads, n_kv_heads=c.n_kv_heads,
                   n_layers=c.n_layers, rope_base=c.rope_base, norm_eps=c.norm_eps, logit_softcap=c.logit_softcap)
    return Bottleneck(proxy, BotConfig(m=rc.bot_m, dz=rc.bot_dz, dim=rc.bot_dim, dec_layers=rc.bot_dec_layers,
                                       read_layer=rc.bot_read_layer))


def optimizers(rc, model, side=None):
    """Muon: 2-D weights inside transformer blocks (trunk + side). AdamW: embedding, head, memory, everything else."""
    muon1, muon2, groups = [], [], {"emb": [], "head": [], "pkm": [], "mat": [], "vec": []}
    named = list(model.named_parameters()) + ([("side." + n, p) for n, p in side.named_parameters()] if side else [])
    for n, p in named:
        if ".pkm." in n:
            groups["pkm"].append(p)
        elif n == "emb.weight" or n.endswith("d_emb.weight"):
            groups["emb"].append(p)
        elif n == "head.weight" or n.endswith("d_head.weight"):
            groups["head"].append(p)
        elif p.dim() == 2 and ("blocks." in n or "c_block." in n or "d_blocks." in n):
            (muon2 if n.endswith(("attn.kv.weight", "mlp.gate_up.weight")) else muon1).append(p)
        elif p.dim() == 2:
            groups["mat"].append(p)
        else:
            groups["vec"].append(p)
    opts = [Muon([{"params": muon1, "chunks": 1}, {"params": muon2, "chunks": 2}] if muon2 else
                 [{"params": muon1, "chunks": 1}], lr=rc.muon_lr, momentum=0.95)]
    lrs = {"emb": rc.emb_lr, "head": rc.head_lr, "pkm": rc.pkm_lr, "mat": rc.adam_lr, "vec": rc.adam_lr}
    wd = {"emb": rc.weight_decay, "head": rc.weight_decay, "pkm": 0.0, "mat": rc.weight_decay, "vec": 0.0}
    opts.append(torch.optim.AdamW([{"params": g, "lr": lrs[k], "weight_decay": wd[k]} for k, g in groups.items() if g],
                                  betas=(0.9, 0.95), eps=1e-10, fused=DEV == "cuda"))
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    return opts


class Batches:
    """background thread: rows are LM blocks or task blocks -> (x, y) with y = -1 where there is no loss."""

    def __init__(self, rc, c, V, train, seed):
        self.rc, self.c, self.V, self.train = rc, c, V, train
        self.names = [t for t in rc.tasks.split(",") if t]
        self.rng = random.Random(seed)
        self.q = queue.Queue(maxsize=6)
        threading.Thread(target=self._fill, daemon=True).start()

    def _one(self):
        T, rows, ys = self.c.context, [], []
        for _ in range(self.rc.micro_batch):
            if self.names and self.rng.random() < self.rc.task_frac:
                blk, lm, _ = K.task_block(self.V, self.names, self.rng, T)
                rows.append(blk)
                ys.append(np.where(lm[1:], blk[1:], -1))
            else:
                o = self.rng.randrange(0, len(self.train) - T - 1)
                blk = self.train[o:o + T + 1].astype(np.int64)
                rows.append(blk)
                ys.append(blk[1:])
        x = torch.from_numpy(np.stack(rows)[:, :-1])
        return x.pin_memory() if DEV == "cuda" else x, torch.from_numpy(np.stack(ys))

    def _fill(self):
        while True:
            self.q.put(self._one())

    def next(self):
        return self.q.get()


@torch.no_grad()
def evaluate(model, c, rc, V, val, probes, bytes_per_token):
    model.eval()
    T, losses = c.context, []
    for i in range(0, rc.val_blocks, rc.micro_batch):
        b = torch.from_numpy(np.stack([val[j * T:j * T + T + 1].astype(np.int64)
                                       for j in range(i, min(i + rc.micro_batch, rc.val_blocks))])).to(DEV)
        with AMP:
            losses.append(model(b[:, :-1], b[:, 1:])[1].item())
    out = {"val_loss": float(np.mean(losses))}
    out["bpb"] = out["val_loss"] / math.log(2) / bytes_per_token

    def fwd(x):
        with AMP:
            return model(x)[0]
    for name, blocks in probes.items():
        r = K.score(model, blocks, DEV, rc.micro_batch, fwd)
        if name.startswith("recall"):
            out[name] = sum(v[0] for v in r.values()) / max(1, sum(v[1] for v in r.values()))
        elif name == "grounded":
            a, u = r.get("answerable", [0, 1]), r.get("unknown", [0, 1])
            out["grounded"] = (a[0] + u[0]) / (a[1] + u[1])
            out["grounded_answerable"] = a[0] / a[1]
            out["grounded_says_unknown"] = u[0] / u[1]
        elif name == "world":
            out["world"] = r.get("world", [0, 1])[0] / r.get("world", [0, 1])[1]
        else:
            out[name] = sum(v[0] for v in r.values()) / sum(v[1] for v in r.values())
    model.train()
    return out


def train(rc: RunConfig, c: LabConfig):
    torch.manual_seed(rc.seed)
    random.seed(rc.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    from tokenizer import Tokenizer
    tok = Tokenizer(vocab_size=c.vocab_size)
    tok.load(TOKENIZER)
    V = K.Vocab(tok)
    c = replace(c, eos_id=V.eos)
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    bytes_per_token = meta["val_bytes"] / meta["val_tokens"]
    train_tok = np.memmap(os.path.join(DATA, "train.u16"), dtype=np.uint16, mode="r")
    val_tok = np.memmap(os.path.join(DATA, "val.u16"), dtype=np.uint16, mode="r")

    T = c.context
    names = [t for t in rc.tasks.split(",") if t]
    probes = {t: K.eval_set(V, t, T, rc.eval_spans) for t in names if t != "recall"}
    if "recall" in names:
        for frac in (4, 2, 1):
            probes[f"recall@{T // frac}"] = K.eval_set(V, "recall", T, rc.eval_spans, recall_len=T // frac)

    model = LabModel(c).to(DEV)
    side = make_side(rc, c).to(DEV) if rc.bot else None
    opts = optimizers(rc, model, side)
    params = [p for o in opts for g in o.param_groups for p in g["params"]]
    counts = model.param_counts()
    fwd_model = torch.compile(model) if rc.compile and DEV == "cuda" else model
    fwd_side = torch.compile(side) if side is not None and rc.compile and DEV == "cuda" else side
    print(f"[{rc.name}] params {counts['total'] / 1e6:.2f}M (core {counts['core'] / 1e6:.2f}M, memory "
          f"{counts['memory'] / 1e6:.2f}M, embed+head {counts['embed_head'] / 1e6:.2f}M)"
          + (f" + side {sum(p.numel() for p in side.parameters()) / 1e6:.2f}M" if side else "")
          + f" | {model.flops_per_token() / 1e6:.0f} MFLOP/token | {rc.steps} steps x "
            f"{rc.micro_batch * rc.grad_accum * T:,} tokens")

    out_dir = os.path.join(RUNS, rc.name)
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "log.jsonl"), "w")
    data = Batches(rc, c, V, train_tok, rc.seed)
    t0, hist, tok_seen = time.time(), [], 0
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step in range(rc.steps):
        m = lr_mult(rc, step)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * m
        beta = rc.bot_beta * min(1.0, step / max(1, rc.steps / 2))
        tot = 0.0
        for _ in range(rc.grad_accum):
            x, y = data.next()
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            with AMP:
                if side is None:
                    _, loss = fwd_model(x, y)
                    obj = loss
                else:
                    _, loss, h = fwd_model(x, y, hidden_layer=side.read_layer)
                    ce, kl = fwd_side(h, x)
                    obj = loss + rc.bot_lambda * (ce.mean() + beta * kl)
            (obj / rc.grad_accum).backward()
            tot += loss.detach()
            tok_seen += x.numel()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        if (step + 1) % rc.eval_every == 0 or step + 1 == rc.steps:
            r = evaluate(fwd_model, c, rc, V, val_tok, probes, bytes_per_token)
            r.update(step=step + 1, train_loss=(tot / rc.grad_accum).item(), seconds=round(time.time() - t0, 1))
            hist.append(r)
            log.write(json.dumps(r) + "\n")
            log.flush()
            print(f"[{rc.name}] step {step + 1} | val {r['val_loss']:.4f} ({r['bpb']:.3f} bpb) | "
                  + " ".join(f"{k} {v:.2f}" for k, v in r.items() if k not in
                             ("val_loss", "bpb", "step", "train_loss", "seconds", "grounded_answerable",
                              "grounded_says_unknown")) + f" | {r['seconds']:.0f}s", flush=True)
    secs = time.time() - t0
    final = dict(hist[-1])
    res = {"name": rc.name, "tag": rc.tag, "time": time.strftime("%Y-%m-%d %H:%M"), "run": asdict(rc), "model": asdict(c),
           "params": counts, "flops_per_token": model.flops_per_token(), "tokens": tok_seen, "seconds": round(secs, 1),
           "tokens_per_s": round(tok_seen / secs), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
           if DEV == "cuda" else None, **final}
    os.makedirs(RUNS, exist_ok=True)
    with open(os.path.join(RUNS, "results.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    return res


if __name__ == "__main__":
    from pretrain import parse_overrides
    rc, c = parse_overrides(sys.argv[1:], RunConfig(), LabConfig())
    r = train(rc, c)
    print(json.dumps({k: v for k, v in r.items() if k not in ("run", "model")}, indent=1))
