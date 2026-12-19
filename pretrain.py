"""
Pretrain Model on a corpus (default datasets/cosmo200.txt: 200 MB of Cosmopedia, built by
research/get_cosmopedia.py; documents separated by <|EOS|>, shuffled).

  python3 pretrain.py                                  # full run with the defaults below
  python3 pretrain.py corpus=datasets/cosmo4.txt epochs=2 muon_lr=0.03 model.n_layers=12

pipeline (each stage is cached on disk, delete the file to redo it):
  tok_corpus  -> BPE tokenizer (vocab_size) -> datasets/tokenizer{V}k_{name}.json
  corpus      -> token ids (uint16)        -> datasets/{name}.tok{V}k.u16
              -> blocks of context+1 tokens (in memory, a view, no copy)
  each epoch: train blocks reshuffled with a fresh permutation, then trained once each.

optimizers: Muon for the 2D weights inside the blocks, AdamW for embedding, head, norms and scalars
(optimizer=adamw puts everything on AdamW, the old setup).
schedule:   wsd = linear warmup, flat, linear decay to min_lr_frac over the last cooldown_frac of steps;
            cosine = warmup then cosine down to min_lr_frac (the old setup used 0.1).
"""
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, fields, replace

import matplotlib
matplotlib.use("Agg")   # file output only, no window
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from model import Config, Model
from muon import Muon
from tokenizer import Tokenizer


@dataclass
class TrainConfig:
    corpus: str = "datasets/cosmo200.txt"
    tok_corpus: str = None     # text the tokenizer is trained on; None = corpus
    vocab_size: int = 8192     # tokenizer vocab = model vocab
    reflow: bool = False       # undo hard line wraps; only for the old hard-wrapped book corpus
    doc_mask: bool = True      # pass the tokenizer's <|EOS|> id to the model

    epochs: int = 1
    micro_batch: int = 8       # blocks per forward pass
    grad_accum: int = 4        # -> 32 blocks = 32k tokens per optimizer step

    optimizer: str = "muon"    # muon | adamw
    muon_lr: float = 0.02
    muon_momentum: float = 0.95
    muon_wd: float = 0.0
    adam_lr: float = 3e-2      # embedding/scalars under muon; everything under adamw (use ~1e-3 there)
    embed_lr: float = None     # optional separate AdamW lr for the token embedding (None = adam_lr)
    head_lr: float = 1e-1      # separate AdamW lr for the output head (None = adam_lr)
    adam_betas: tuple = (0.9, 0.95)
    weight_decay: float = 0.1  # AdamW, matrices only
    schedule: str = "wsd"      # wsd | cosine
    # lrs and cooldown from the 4 MB proxy sweep (research/sweep.py, research/out/sweep.jsonl)
    warmup: int = 100
    cooldown_frac: float = 0.4 # wsd: share of steps spent decaying
    min_lr_frac: float = 0.0   # final lr as a fraction of peak
    grad_clip: float = 1.0

    val_frac: float = 0.005    # tail of the corpus held out for val loss
    eval_every: int = 200
    plot_every: int = 40
    seed: int = 1337
    compile: bool = True
    out_dir: str = "checkpoints"
    save: bool = True          # checkpoint after every epoch
    progress: bool = True      # tqdm bar


device = "cuda" if torch.cuda.is_available() else "cpu"
amp = torch.autocast(device_type=device, dtype=torch.bfloat16)


def data_paths(tc):
    name = os.path.splitext(os.path.basename(tc.corpus))[0]
    tok_name = os.path.splitext(os.path.basename(tc.tok_corpus or tc.corpus))[0]
    k = tc.vocab_size // 1024
    return (os.path.join("datasets", f"tokenizer{k}k_{tok_name}.json"),
            os.path.join("datasets", f"{name}.tok{k}k.u16"))


def get_tokenizer(tc):
    tok_file, _ = data_paths(tc)
    tok = Tokenizer(vocab_size=tc.vocab_size, do_reflow=tc.reflow)
    if os.path.exists(tok_file):
        tok.load(tok_file)
    else:
        src = tc.tok_corpus or tc.corpus
        print(f"training tokenizer ({tc.vocab_size}) on {src} ...")
        tok.train_from_file(src)
        tok.save(tok_file)
    assert tok.vocab_size <= tc.vocab_size, f"tokenizer has {tok.vocab_size} ids, model only {tc.vocab_size}"
    return tok


def get_tokens(tc, tok):
    _, tokens_file = data_paths(tc)
    if not os.path.exists(tokens_file):
        print(f"encoding {tc.corpus} ...")
        t0 = time.time()
        with open(tc.corpus, "r", encoding="utf-8", errors="ignore") as f:
            ids = tok.encode(f.read())
        assert max(ids) < 2**16
        np.array(ids, dtype=np.uint16).tofile(tokens_file)
        print(f"  {len(ids):,} tokens in {time.time() - t0:.0f}s")
    return torch.from_numpy(np.fromfile(tokens_file, dtype=np.uint16).astype(np.int64))


def eos_id(tok):
    return tok.to_ext[tok.special_tokens["<|EOS|>"]]


def make_blocks(tokens, T):
    """(N, T+1) blocks. Stride T, so neighbours share one boundary token and every token is a target exactly once."""
    n = (len(tokens) - 1) // T
    return tokens[: n * T + 1].unfold(0, T + 1, T)


def lr_mult(tc, step, total):
    if step < tc.warmup:
        return (step + 1) / tc.warmup
    if tc.schedule == "cosine":
        p = (step - tc.warmup) / max(1, total - tc.warmup)
        return tc.min_lr_frac + 0.5 * (1 - tc.min_lr_frac) * (1 + math.cos(math.pi * p))
    decay_start = total - int(tc.cooldown_frac * total)
    if step < decay_start:
        return 1.0
    p = (step - decay_start + 1) / max(1, total - decay_start)
    return 1.0 - (1 - tc.min_lr_frac) * p


def make_optimizers(tc, model):
    blocks = {id(p) for p in model.blocks.parameters() if p.dim() >= 2}
    fused = {id(blk.attn.kv.weight) for blk in model.blocks} | {id(blk.mlp.gate_up.weight) for blk in model.blocks}
    mats = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]          # norms, skip weights, value lambdas
    opts = []
    if tc.optimizer == "muon":
        muon_mats = [p for p in mats if id(p) in blocks]
        adam_mats = [p for p in mats if id(p) not in blocks]          # embedding, head
        adam_mats = [p for p in adam_mats if p is not model.tok_emb.weight and p is not model.head.weight]
        opts.append(Muon([{"params": [p for p in muon_mats if id(p) not in fused], "chunks": 1},
                          {"params": [p for p in muon_mats if id(p) in fused], "chunks": 2}],
                         lr=tc.muon_lr, momentum=tc.muon_momentum, weight_decay=tc.muon_wd))
    elif tc.optimizer == "adamw":
        adam_mats = mats
    else:
        raise ValueError(f"optimizer {tc.optimizer!r}")
    groups = [{"params": adam_mats, "weight_decay": tc.weight_decay},
              {"params": rest, "weight_decay": 0.0}]
    if tc.optimizer == "muon":
        groups += [{"params": [model.tok_emb.weight], "weight_decay": tc.weight_decay, "lr": tc.embed_lr or tc.adam_lr},
                   {"params": [model.head.weight], "weight_decay": tc.weight_decay, "lr": tc.head_lr or tc.adam_lr}]
    groups = [g for g in groups if g["params"]]
    opts.append(torch.optim.AdamW(groups, lr=tc.adam_lr, betas=tc.adam_betas, fused=device == "cuda"))
    for opt in opts:
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
    return opts


@torch.no_grad()
def evaluate(model, val, micro_batch):
    model.eval()
    losses = []
    for i in range(0, len(val), micro_batch):
        b = val[i:i + micro_batch].to(device)
        with amp:
            _, loss = model(b[:, :-1], b[:, 1:])
        losses.append(loss.item() * len(b))
    model.train()
    return sum(losses) / len(val)


def save(tc, model, opts, cfg, step, epoch, name, tok_file):
    os.makedirs(tc.out_dir, exist_ok=True)
    path = os.path.join(tc.out_dir, name)
    torch.save({"model": model.state_dict(), "opt": [o.state_dict() for o in opts], "cfg": asdict(cfg),
                "train_cfg": asdict(tc), "step": step, "epoch": epoch, "tokenizer": tok_file}, path)
    tqdm.write(f"saved {path}")


def plot_loss(train_hist, val_hist, path):
    """train_hist: [loss per step], val_hist: [(step, loss)]. Overwrites the same png each call."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, len(train_hist) + 1), train_hist, lw=0.8, alpha=0.8, label="train")
    if val_hist:
        ax.plot(*zip(*val_hist), "o-", label="val")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def train(tc=TrainConfig(), cfg=Config()):
    """Returns {"val_loss", "bpb", "train_loss", "steps", "tokens", "seconds", "params"}."""
    torch.manual_seed(tc.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    tok = get_tokenizer(tc)
    tok_file, _ = data_paths(tc)
    tokens = get_tokens(tc, tok)
    cfg = replace(cfg, vocab_size=tc.vocab_size, eos_id=eos_id(tok) if tc.doc_mask else None)
    # loss per token is not comparable across tokenizers; bits per byte of the raw corpus is
    bytes_per_token = os.path.getsize(tc.corpus) / len(tokens)
    blocks = make_blocks(tokens, cfg.context)
    n_val = max(1, int(len(blocks) * tc.val_frac))
    train_blocks, val = blocks[:-n_val], blocks[-n_val:]

    per_step = tc.micro_batch * tc.grad_accum
    steps_per_epoch = len(train_blocks) // per_step   # the < per_step leftover blocks differ each epoch (reshuffled)
    total = tc.epochs * steps_per_epoch
    print(f"blocks: {len(train_blocks):,} train / {n_val:,} val of {cfg.context + 1} tokens | "
          f"{steps_per_epoch:,} steps/epoch, {total:,} total, {per_step * cfg.context:,} tokens/step")

    model = Model(cfg).to(device)
    print(model.describe())
    print(f"device {device} | corpus {tc.corpus} | tokenizer {tok_file} | optimizer {tc.optimizer} | "
          f"schedule {tc.schedule}")
    if tc.compile:
        # compile the whole model in place (nn.Module.compile), so state_dict keys stay the same
        model.compile()
    opts = make_optimizers(tc, model)
    params = list(model.parameters())

    step, t0 = 0, time.time()
    train_hist, val_hist = [], []
    plot_path = os.path.join(tc.out_dir, "loss.png")
    for epoch in range(tc.epochs):
        perm = torch.randperm(len(train_blocks), generator=torch.Generator().manual_seed(tc.seed + epoch))
        bar = tqdm(range(steps_per_epoch), desc=f"epoch {epoch + 1}/{tc.epochs}", unit="step",
                   disable=not tc.progress)
        for s in bar:
            mult = lr_mult(tc, step, total)
            for opt in opts:
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * mult

            loss_sum = 0.0
            for m in range(tc.grad_accum):
                i = (s * tc.grad_accum + m) * tc.micro_batch
                b = train_blocks[perm[i:i + tc.micro_batch]].to(device, non_blocking=True)
                with amp:
                    _, loss = model(b[:, :-1], b[:, 1:])
                (loss / tc.grad_accum).backward()
                loss_sum += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(params, tc.grad_clip)
            for opt in opts:
                opt.step()
                opt.zero_grad(set_to_none=True)
            step += 1

            train_hist.append(loss_sum.item() / tc.grad_accum)
            bar.set_postfix(loss=f"{train_hist[-1]:.4f}", lr=f"{mult:.2f}x", gnorm=f"{norm:.2f}")
            if step % tc.eval_every == 0 or step == total:
                val_hist.append((step, evaluate(model, val, tc.micro_batch)))
                tqdm.write(f"step {step}/{total} | val loss {val_hist[-1][1]:.4f} | "
                           f"~{val_hist[-1][1] / math.log(2) / bytes_per_token:.4f} bits/byte")
            if tc.plot_every and (step % tc.plot_every == 0 or step == total):
                plot_loss(train_hist, val_hist, plot_path)

        if tc.save:
            save(tc, model, opts, cfg, step, epoch, f"pretrain_ep{epoch + 1}.pt", tok_file)

    val_loss = val_hist[-1][1]
    tail = train_hist[-max(1, len(train_hist) // 20):]
    return {"val_loss": val_loss, "bpb": val_loss / math.log(2) / bytes_per_token,
            "train_loss": sum(tail) / len(tail), "steps": step, "tokens": step * per_step * cfg.context,
            "seconds": time.time() - t0, "params": sum(p.numel() for p in model.parameters())}


def parse_overrides(args, tc=TrainConfig(), cfg=Config()):
    """key=value (TrainConfig field) or model.key=value (model Config field)."""
    def cast(cls_obj, key, val):
        cur = {f.name: getattr(cls_obj, f.name) for f in fields(cls_obj)}
        if key not in cur:
            raise SystemExit(f"unknown setting {key!r}")
        old = cur[key]
        if isinstance(old, bool):
            return val.lower() in ("1", "true", "yes", "on")
        if isinstance(old, tuple):
            return tuple(float(x) for x in val.split(","))
        if val.lower() == "none":
            return None
        if old is None:   # use the declared type (float, int, str, ...)
            t = {f.name: f.type for f in fields(cls_obj)}[key]
            t = {"float": float, "int": int}.get(t, t) if isinstance(t, str) else t
            return t(val) if t in (float, int) else val
        return type(old)(val)

    for a in args:
        key, val = a.split("=", 1)
        if key.startswith("model."):
            key = key[len("model."):]
            cfg = replace(cfg, **{key: cast(cfg, key, val)})
        else:
            tc = replace(tc, **{key: cast(tc, key, val)})
    return tc, cfg


if __name__ == "__main__":
    print(train(*parse_overrides(sys.argv[1:])))
