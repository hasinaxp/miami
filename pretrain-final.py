"""
Pretrain model-final (~152M) on Cosmopedia (same data, tokenizer and pipeline as pretrain.py).

  python3 pretrain-final.py                          # full run with the defaults below
  python3 pretrain-final.py --bot                    # + the compressed-memory bottleneck loss (bottleneck.py)
  python3 pretrain-final.py model.loop= model.pkm_layers=     # ablation: no loop, no memory
settings are key=value (TrainConfig) or model.key=value (model-final Config); --key=value, --key value and a bare
--flag (= true) work too. An empty value (model.loop=) means "".

what differs from pretrain.py
  model       model-final.py: 18 blocks / 24 passes (layers 6-11 looped twice), local+global attention at context
              2048, a 16k-slot product-key memory at layer 5. See its docstring.
  batch       4 blocks x 4 accumulation x 2048 tokens = 32k tokens per step, as before.
  optimizer   Muon for block matrices (weight decay 0.1, from the v1 weight analysis), AdamW for embedding / head
              / norms / scalars, and its own AdamW group (pkm_lr, no decay) for the memory: query, keys, values.
  schedule    WSD with a 0.2 cooldown. The step-30,500 cooldown branch gained 0.44 val loss, so the decay matters;
              the stable phase stays resumable and the decay is the last 20% of steps.
  checkpoints checkpoints_final/ (never checkpoints/): final_latest.pt (resume point, every save_every steps),
              final_ep{n}.pt, final.model.pt (weights + config only). They carry arch="model-final".
  eval        val loss and bits per byte every eval_every steps; with --bot also the bottleneck metrics.

resume: a new run with the same settings continues from final_latest.pt (same step, data order, history); with
different settings (except RESUME_IGNORE) it starts fresh and keeps the old file as final_latest.prev.pt.
"""
import importlib.util
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, replace

import torch
from tqdm import tqdm

import pretrain as v1                     # lr_mult, bot_beta, plot_loss, bot_summary, parse_overrides
from bottleneck import BotConfig, Bottleneck
from model import Config as ProxyConfig  # the bottleneck sizes its side path from a v1-style config
from muon import Muon
from pretrain_data import eos_id, load

_spec = importlib.util.spec_from_file_location("model_final", os.path.join(os.path.dirname(__file__), "model-final.py"))
mf = importlib.util.module_from_spec(_spec)
sys.modules["model_final"] = mf
_spec.loader.exec_module(mf)
Config, Model = mf.Config, mf.Model

ARCH = "model-final"


@dataclass
class TrainConfig:
    corpus: str = "cosmopedia:20"
    tok_corpus: str = "datasets/cosmo200.txt"
    vocab_size: int = 16384
    reflow: bool = False
    doc_mask: bool = True
    val_frac: float = 0.005

    epochs: int = 1
    micro_batch: int = 4       # blocks of 2048 tokens per forward pass
    grad_accum: int = 4        # -> 16 blocks = 32k tokens per optimizer step

    muon_lr: float = 0.02
    muon_momentum: float = 0.95
    muon_wd: float = 0.1
    adam_lr: float = 3e-2      # norms, scalars, other matrices
    embed_lr: float = None     # None = adam_lr
    head_lr: float = 1e-1
    pkm_lr: float = 1e-2       # memory query / keys / values (lab setting)
    adam_betas: tuple = (0.9, 0.95)
    weight_decay: float = 0.1  # AdamW matrices (not the memory)
    schedule: str = "wsd"      # wsd | cosine
    warmup: int = 200
    cooldown_frac: float = 0.2
    min_lr_frac: float = 0.0
    grad_clip: float = 1.0

    # compressed-memory bottleneck (bottleneck.py), training-only auxiliary loss
    bot: bool = False
    bot_m: int = 32
    bot_dz: int = 64
    bot_lambda: float = 0.3
    bot_beta: float = 1e-3
    bot_read_layer: int = None # execution position whose output is compressed; None = passes // 2 - 1
    bot_raw_ablation: bool = False
    bot_dim: int = 256
    bot_dec_layers: int = 2

    eval_every: int = 500
    plot_every: int = 50
    seed: int = 1337
    compile: bool = True
    out_dir: str = "checkpoints_final"
    save: bool = True
    save_every: int = 500
    resume: bool = True
    progress: bool = True
    max_steps: int = 0         # stop after this many steps (0 = full run); for smoke tests, not a schedule change


RESUME_IGNORE = {"eval_every", "plot_every", "save", "save_every", "resume", "progress", "compile", "out_dir",
                 "max_steps"}

device = "cuda" if torch.cuda.is_available() else "cpu"
amp = torch.autocast(device_type=device, dtype=torch.bfloat16)


def make_side(tc, cfg, model):
    proxy = ProxyConfig(vocab_size=cfg.vocab_size, context=cfg.context, dim=cfg.dim, n_heads=cfg.n_heads,
                        n_kv_heads=cfg.n_kv_heads, n_layers=len(model.order), rope_base=cfg.rope_base,
                        norm_eps=cfg.norm_eps, logit_softcap=cfg.logit_softcap, eos_id=cfg.eos_id)
    return Bottleneck(proxy, BotConfig(m=tc.bot_m, dz=tc.bot_dz, dim=tc.bot_dim, dec_layers=tc.bot_dec_layers,
                                       read_layer=tc.bot_read_layer, raw_ablation=tc.bot_raw_ablation))


def make_optimizers(tc, model, side=None):
    """Muon: 2-D weights inside transformer blocks (trunk and side), except the memory. AdamW groups: embedding,
    head, memory (pkm_lr, no decay), other matrices (decay), vectors and scalars (no decay)."""
    named = [(n, p) for n, p in model.named_parameters()]
    if side is not None:
        named += [("side." + n, p) for n, p in side.named_parameters()]
    side_blocks = ("side.c_block.", "side.d_blocks.")
    muon1, muon2 = [], []
    g = {"emb": [], "head": [], "pkm": [], "mat": [], "vec": []}
    for n, p in named:
        if ".pkm." in n:
            g["pkm"].append(p)
        elif n in ("tok_emb.weight", "side.d_emb.weight"):
            g["emb"].append(p)
        elif n in ("head.weight", "side.d_head.weight"):
            g["head"].append(p)
        elif p.dim() >= 2 and (n.startswith("blocks.") or n.startswith(side_blocks)):
            (muon2 if n.endswith(("attn.kv.weight", "mlp.gate_up.weight")) else muon1).append(p)
        elif p.dim() >= 2:
            g["mat"].append(p)
        else:
            g["vec"].append(p)
    muon = Muon([{"params": muon1, "chunks": 1}, {"params": muon2, "chunks": 2}],
                lr=tc.muon_lr, momentum=tc.muon_momentum, weight_decay=tc.muon_wd)
    groups = [{"params": g["emb"], "lr": tc.embed_lr or tc.adam_lr, "weight_decay": tc.weight_decay},
              {"params": g["head"], "lr": tc.head_lr or tc.adam_lr, "weight_decay": tc.weight_decay},
              {"params": g["pkm"], "lr": tc.pkm_lr, "weight_decay": 0.0},
              {"params": g["mat"], "lr": tc.adam_lr, "weight_decay": tc.weight_decay},
              {"params": g["vec"], "lr": tc.adam_lr, "weight_decay": 0.0}]
    adam = torch.optim.AdamW([x for x in groups if x["params"]], lr=tc.adam_lr, betas=tc.adam_betas,
                             fused=device == "cuda")
    for opt in (muon, adam):
        for group in opt.param_groups:
            group["base_lr"] = group["lr"]
    return [muon, adam]


@torch.no_grad()
def evaluate(model, val, micro_batch):
    model.eval()
    total = 0.0
    for i in range(0, len(val), micro_batch):
        b = val[i:i + micro_batch].to(device)
        x = b[:, :-1]
        with amp:
            _, loss = model(x, b[:, 1:], masks=model.make_masks(x))
        total += loss.item() * len(b)
    model.train()
    return total / len(val)


@torch.no_grad()
def evaluate_bot(model, side, val, micro_batch):
    """pretrain.evaluate_bot, with the masks built outside the compiled model."""
    import torch.nn.functional as F
    model.eval(), side.eval()
    m = side.m
    trunk_pos, bot_pos, nomem_pos = (torch.zeros(m, device=device) for _ in range(3))
    kl_sum, n_rows = 0.0, 0
    for i in range(0, len(val), micro_batch):
        b = val[i:i + micro_batch].to(device)
        x, y = b[:, :-1], b[:, 1:]
        with amp:
            logits, _, h = model(x, y, hidden_layer=side.read_layer, masks=model.make_masks(x))
            ce_bot, kl = side(h, x, sample=False)
            ce_nomem, _ = side(h, x, zero_mem=True)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
        trunk_pos += ce.view(len(b), -1, m).sum(dim=(0, 1))
        bot_pos += ce_bot.sum(dim=(0, 1))
        nomem_pos += ce_nomem.sum(dim=(0, 1))
        kl_sum += kl.item() * len(b)
        n_rows += len(b)
    model.train(), side.train()
    trunk_pos /= n_rows * side.N
    bot_pos /= n_rows * (side.N - 1)
    nomem_pos /= n_rows * (side.N - 1)
    r = {"loss": trunk_pos.mean().item(), "L_bot": bot_pos.mean().item(), "L_nomem": nomem_pos.mean().item(),
         "kl": kl_sum / n_rows, "trunk_pos": trunk_pos.tolist(), "bot_pos": bot_pos.tolist(),
         "nomem_pos": nomem_pos.tolist()}
    r["delta"] = r["L_nomem"] - r["L_bot"]
    return r


def _atomic_save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def save(tc, model, opts, cfg, step, epoch, name, tok_file, train_hist, val_hist, side=None, bot_hist=()):
    os.makedirs(tc.out_dir, exist_ok=True)
    rng = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if device == "cuda" else None}
    ckpt = {"arch": ARCH, "model": model.state_dict(), "opt": [o.state_dict() for o in opts], "cfg": asdict(cfg),
            "train_cfg": asdict(tc), "step": step, "epoch": epoch, "tokenizer": tok_file,
            "train_hist": list(train_hist), "val_hist": list(val_hist), "rng": rng}
    if side is not None:
        ckpt.update(side=side.state_dict(), bot_cfg=asdict(side.bc), bot_hist=list(bot_hist))
    _atomic_save(ckpt, os.path.join(tc.out_dir, name))
    tqdm.write(f"saved {os.path.join(tc.out_dir, name)} (step {step})")


def export_weights(tc, model, cfg, step, tok_file, name="final.model.pt"):
    """inference file: weights + config only (torch.load(..., weights_only=True) works)."""
    path = os.path.join(tc.out_dir, name)
    _atomic_save({"arch": ARCH, "model": model.state_dict(), "cfg": asdict(cfg), "step": step,
                  "tokenizer": tok_file}, path)
    tqdm.write(f"exported weights -> {path}")


def find_resume(tc, cfg):
    path = os.path.join(tc.out_dir, "final_latest.pt")
    if not (tc.resume and os.path.exists(path)):
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    old = {k: v for k, v in {**asdict(TrainConfig()), **ckpt["train_cfg"]}.items() if k not in RESUME_IGNORE}
    new = {k: v for k, v in asdict(tc).items() if k not in RESUME_IGNORE}
    diff = [f"{k}: {old.get(k)!r} -> {new.get(k)!r}" for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)]
    old_cfg = {**asdict(Config()), **ckpt["cfg"]}
    diff += [f"model.{k}: {old_cfg.get(k)!r} -> {v!r}" for k, v in asdict(cfg).items()
             if old_cfg.get(k) != v and k != "attn_impl"]
    if diff:
        prev = os.path.join(tc.out_dir, "final_latest.prev.pt")
        os.replace(path, prev)
        print(f"settings changed since {path} (step {ckpt['step']}), starting fresh; old run kept as {prev}:\n  "
              + "\n  ".join(diff))
        return None
    return ckpt


def train(tc=TrainConfig(), cfg=Config()):
    torch.manual_seed(tc.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if os.path.abspath(tc.out_dir) == os.path.abspath("checkpoints"):
        raise SystemExit("out_dir=checkpoints holds the v1 run; pick another folder")

    data = load(tc, cfg.context)
    tok_file, bytes_per_token = data["tok_file"], data["bytes_per_token"]
    cfg = replace(cfg, vocab_size=tc.vocab_size, eos_id=eos_id(data["tok"]) if tc.doc_mask else None)
    if cfg.attn_impl == "flex" and (not tc.compile or device == "cpu"):
        print(f"{'compile=false' if tc.compile is False else 'CPU'}: FlexAttention is unusable for training, "
              "using attn_impl=sdpa")
        cfg = replace(cfg, attn_impl="sdpa")
    train_blocks, val = data["train"], data["val"]

    per_step = tc.micro_batch * tc.grad_accum
    steps_per_epoch = len(train_blocks) // per_step
    total = tc.epochs * steps_per_epoch
    print(f"blocks: {len(train_blocks):,} train / {len(val):,} val of {cfg.context + 1} tokens | "
          f"{steps_per_epoch:,} steps/epoch, {total:,} total, {per_step * cfg.context:,} tokens/step")

    model = Model(cfg).to(device)
    print(model.describe())
    side = make_side(tc, cfg, model).to(device) if tc.bot else None
    if side is not None:
        print(side.describe())
    print(f"device {device} | tokenizer {tok_file} | bottleneck loss {'ON' if side is not None else 'off'} | "
          f"out_dir {tc.out_dir}")
    if tc.compile:
        model.compile()
        if side is not None:
            side.compile()
    opts = make_optimizers(tc, model, side)
    params = list(model.parameters()) + (list(side.parameters()) if side is not None else [])

    step, t0 = 0, time.time()
    train_hist, val_hist, bot_hist = [], [], []
    ckpt = find_resume(tc, cfg)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        if side is not None:
            side.load_state_dict(ckpt["side"])
            bot_hist = [tuple(v) for v in ckpt.get("bot_hist") or []]
        for opt, sd in zip(opts, ckpt["opt"]):
            opt.load_state_dict(sd)
        step = ckpt["step"]
        train_hist = list(ckpt["train_hist"])
        val_hist = [tuple(v) for v in ckpt["val_hist"]]
        torch.set_rng_state(ckpt["rng"]["cpu"])
        if device == "cuda" and ckpt["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state(ckpt["rng"]["cuda"])
        print(f"resuming from {os.path.join(tc.out_dir, 'final_latest.pt')} at step {step:,}/{total:,}")
        del ckpt

    plot_path = os.path.join(tc.out_dir, "loss.png")
    bot_log = os.path.join(tc.out_dir, "bot_eval.jsonl")
    eval_log = os.path.join(tc.out_dir, "eval.jsonl")
    stop_at = min(total, step + tc.max_steps) if tc.max_steps else total
    for epoch in range(step // steps_per_epoch, tc.epochs):
        if step >= stop_at:
            break
        perm = torch.randperm(len(train_blocks), generator=torch.Generator().manual_seed(tc.seed + epoch))
        start = step - epoch * steps_per_epoch
        bar = tqdm(range(start, steps_per_epoch), desc=f"epoch {epoch + 1}/{tc.epochs}", unit="step",
                   initial=start, total=steps_per_epoch, disable=not tc.progress)
        for s in bar:
            mult = v1.lr_mult(tc, step, total)
            for opt in opts:
                for group in opt.param_groups:
                    group["lr"] = group["base_lr"] * mult
            beta = v1.bot_beta(tc, step, total)

            loss_sum, bot_sum, kl_sum = 0.0, 0.0, 0.0
            for mi in range(tc.grad_accum):
                i = (s * tc.grad_accum + mi) * tc.micro_batch
                b = train_blocks[perm[i:i + tc.micro_batch]].to(device, non_blocking=True)
                x, y = b[:, :-1], b[:, 1:]
                masks = model.make_masks(x)
                with amp:
                    if side is None:
                        _, loss = model(x, y, masks=masks)
                        objective = loss
                    else:
                        _, loss, h = model(x, y, hidden_layer=side.read_layer, masks=masks)
                        ce, kl = side(h, x)
                        l_bot = ce.mean()
                        objective = loss + tc.bot_lambda * (l_bot + beta * kl)
                        bot_sum += l_bot.detach()
                        kl_sum += kl.detach()
                (objective / tc.grad_accum).backward()
                loss_sum += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(params, tc.grad_clip)
            for opt in opts:
                opt.step()
                opt.zero_grad(set_to_none=True)
            step += 1

            train_hist.append(loss_sum.item() / tc.grad_accum)
            post = {"loss": f"{train_hist[-1]:.4f}", "lr": f"{mult:.2f}x", "gnorm": f"{norm:.2f}"}
            if side is not None:
                post.update(bot=f"{bot_sum.item() / tc.grad_accum:.3f}", kl=f"{kl_sum.item() / tc.grad_accum:.1f}")
            bar.set_postfix(post)

            last = step == stop_at
            if step % tc.eval_every == 0 or step == total:
                if side is None:
                    val_hist.append((step, evaluate(model, val, tc.micro_batch)))
                else:
                    r = evaluate_bot(model, side, val, tc.micro_batch)
                    val_hist.append((step, r["loss"]))
                    bot_hist.append((step, r["L_bot"], r["L_nomem"]))
                    os.makedirs(tc.out_dir, exist_ok=True)
                    with open(bot_log, "a") as f:
                        f.write(json.dumps({"step": step, "beta": beta, **r}) + "\n")
                bpb = val_hist[-1][1] / math.log(2) / bytes_per_token
                os.makedirs(tc.out_dir, exist_ok=True)
                with open(eval_log, "a") as f:
                    f.write(json.dumps({"step": step, "val_loss": val_hist[-1][1], "bpb": bpb, "lr_mult": mult,
                                        "minutes": (time.time() - t0) / 60}) + "\n")
                tqdm.write(f"step {step}/{total} | val loss {val_hist[-1][1]:.4f} | {bpb:.4f} bits/byte")
                if side is not None:
                    tqdm.write(v1.bot_summary(r, side.m))
            if tc.plot_every and (step % tc.plot_every == 0 or step == total or last):
                v1.plot_loss(train_hist, val_hist, plot_path, bot_hist)
            if tc.save and tc.save_every and (step % tc.save_every == 0 or last) and step != total:
                save(tc, model, opts, cfg, step, epoch, "final_latest.pt", tok_file, train_hist, val_hist,
                     side, bot_hist)
            if last:
                break
        bar.close()
        if tc.save and step == (epoch + 1) * steps_per_epoch:
            save(tc, model, opts, cfg, step, epoch, f"final_ep{epoch + 1}.pt", tok_file, train_hist, val_hist,
                 side, bot_hist)

    if tc.save and step == total:
        save(tc, model, opts, cfg, step, tc.epochs - 1, "final_latest.pt", tok_file, train_hist, val_hist,
             side, bot_hist)
        export_weights(tc, model, cfg, step, tok_file)
    if not val_hist:
        val_hist.append((step, evaluate(model, val, tc.micro_batch)))
    tail = train_hist[-max(1, len(train_hist) // 20):]
    res = {"val_loss": val_hist[-1][1], "bpb": val_hist[-1][1] / math.log(2) / bytes_per_token,
           "train_loss": sum(tail) / len(tail), "steps": step, "tokens": step * per_step * cfg.context,
           "seconds": time.time() - t0, "params": sum(p.numel() for p in model.parameters())}
    if side is not None and bot_hist:
        res.update(L_bot=bot_hist[-1][1], L_nomem=bot_hist[-1][2], delta=bot_hist[-1][2] - bot_hist[-1][1])
    return res


def load_model(path, device="cpu"):
    """-> (model, ckpt) from final.model.pt / final_latest.pt / final_ep{n}.pt, ready for eval."""
    ckpt = torch.load(path, map_location="cpu", weights_only=path.endswith(".model.pt"))
    cfg = Config(**ckpt["cfg"])
    if device == "cpu":
        cfg = replace(cfg, attn_impl="sdpa")
    model = Model(cfg)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


if __name__ == "__main__":
    print(train(*v1.parse_overrides(sys.argv[1:], TrainConfig(), Config())))
