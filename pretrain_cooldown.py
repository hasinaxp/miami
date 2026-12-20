"""
Cooldown branch: take a pretraining checkpoint from the flat-LR phase of the WSD schedule, decay the LR to
min_lr_frac over a few thousand steps, and save the cooled model. The main run is never touched.

  python3 pretrain_cooldown.py                                   # from checkpoints/pretrain_latest.pt
  python3 pretrain_cooldown.py steps=3000 shape=sqrt
  python3 pretrain_cooldown.py source=checkpoints_cooldown/step30000/base.pt   # cool the same base again
settings are key=value (--key=value, --key value and a bare --flag work too); see CooldownConfig.

the GPU: the main run fills the A30, so the two cannot run at the same time. To branch off:
  1. wait for "saved checkpoints/pretrain_latest.pt (step N)" in the main run, then stop it (Ctrl+C)
  2. python3 pretrain_cooldown.py              -> checkpoints_cooldown/stepN/
  3. python3 pretrain.py                       -> the main run resumes from step N, exactly as before
  (this script refuses to start while less than min_free_gb of GPU memory is free; force=true skips that)

safety: the source is only read. It is first copied whole to {out_root}/step{N}/base.pt from one open file
handle, so the copy is consistent even if the main run replaces pretrain_latest.pt meanwhile, and everything
is loaded from that copy. Nothing is written inside the source's folder (out_root may not be that folder).
Every file is written to .tmp and renamed, so an interrupted save never leaves a broken file.

{out_root}/step{N}/ holds:
  base.pt              the source checkpoint as it was (the step-N base, kept: the main run overwrites its own)
  cooldown_latest.pt   full state every save_every steps; running the same command again resumes from it
  cooled.pt            final full state (same format as pretrain.py's checkpoints, optimizer included)
  cooled.model.pt      final weights + config + tokenizer only (what run.py / eval_bpb.py / fine-tuning load)
  cooldown.jsonl       val loss before, during and after; loss.png the main run's curve plus the branch

data: the branch trains on the blocks the main run would have trained on next (same permutation, continued
from step N). The main run will also see them later; the two runs are separate, so that does no harm.
"""
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass, replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

import pretrain
from pretrain_data import load


@dataclass
class CooldownConfig:
    source: str = "checkpoints/pretrain_latest.pt"
    out_root: str = "checkpoints_cooldown"  # the branch goes to {out_root}/step{N}/
    steps: int = None          # cooldown length; None = frac * N, rounded to 100
    frac: float = 0.15         # used when steps is None (10-20% of the steps so far is the usual range)
    shape: str = "linear"      # linear (as in pretrain.py's WSD) | sqrt (1 - sqrt(p): decays faster at the end)
    min_lr_frac: float = 0.0   # final lr as a fraction of the flat lr
    micro_batch: int = None    # None = the source's; a smaller one raises grad_accum to keep tokens/step equal
    eval_every: int = 500
    save_every: int = 500
    plot_every: int = 50
    compile: bool = True
    progress: bool = True
    min_free_gb: float = 20.0  # refuse to start with less free GPU memory than this (the main run still on)
    force: bool = False        # skip the free-memory check


# settings that change what the branch trains; a saved branch is resumed only if all of them match
BRANCH_KEYS = ("steps", "shape", "min_lr_frac", "micro_batch")


def lr_mult(cc, k):
    """multiplier on the flat lr for cooldown step k (0-based): 1 -> min_lr_frac at k = steps - 1."""
    p = (k + 1) / cc.steps
    drop = p if cc.shape == "linear" else math.sqrt(p)
    return 1.0 - (1.0 - cc.min_lr_frac) * drop


def fsync_replace(tmp, path):
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def check_gpu(cc):
    if pretrain.device != "cuda" or cc.force:
        return
    free, total = torch.cuda.mem_get_info()
    if free / 2**30 < cc.min_free_gb:
        raise SystemExit(
            f"only {free / 2**30:.1f} of {total / 2**30:.1f} GB GPU memory free (need {cc.min_free_gb:.0f}).\n"
            "Is the main run still training? Stop it right after a 'saved ... pretrain_latest.pt' line, run this,\n"
            "then restart it with python3 pretrain.py: it resumes from that save. (force=true skips this check.)")


def snapshot(cc):
    """-> (checkpoint dict, out_dir). Copies the source to {out_root}/step{N}/base.pt unless it is that file."""
    src = os.path.realpath(cc.source)
    root = os.path.realpath(cc.out_root)
    if root == os.path.dirname(src) and os.path.basename(src) != "base.pt":
        raise SystemExit(f"out_root {cc.out_root!r} is the source's own folder; pick another")
    if os.path.basename(src) == "base.pt" and os.path.dirname(os.path.dirname(src)) == root:
        out_dir = os.path.dirname(src)                       # re-cooling a kept base: no copy
        print(f"using the kept base {cc.source}")
    else:
        os.makedirs(root, exist_ok=True)
        tmp = os.path.join(root, f".incoming.{os.getpid()}.tmp")
        with open(src, "rb") as f:                           # one handle: a later os.replace can't change it
            size = os.fstat(f.fileno()).st_size
            print(f"copying {cc.source} ({size / 2**30:.2f} GB) ...")
            with open(tmp, "wb") as g:
                shutil.copyfileobj(f, g, 64 << 20)
        if os.path.getsize(tmp) != size:
            os.remove(tmp)
            raise SystemExit("copy is incomplete (disk full?); nothing was changed")
        step = torch.load(tmp, map_location="cpu", weights_only=False, mmap=True)["step"]
        out_dir = os.path.join(root, f"step{step}")
        base = os.path.join(out_dir, "base.pt")
        if os.path.exists(base):
            os.remove(tmp)
            print(f"{base} already holds step {step}; using it")
        else:
            os.makedirs(out_dir, exist_ok=True)
            fsync_replace(tmp, base)
            print(f"kept the step-{step} base as {base}")
    ckpt = torch.load(os.path.join(out_dir, "base.pt"), map_location="cpu", weights_only=False, mmap=True)
    return ckpt, out_dir


def save(path, model, opts, cfg, tc, step, epoch, tok_file, train_hist, val_hist, arch, cooldown,
         side=None, bot_hist=(), opt_state=True):
    """same layout as pretrain.py's checkpoints (+ "cooldown"); opt_state=False -> weights-only file."""
    rng = {"cpu": torch.get_rng_state(),
           "cuda": torch.cuda.get_rng_state() if pretrain.device == "cuda" else None}
    if opt_state:
        ckpt = {"model": model.state_dict(), "opt": [o.state_dict() for o in opts], "cfg": asdict(cfg),
                "train_cfg": asdict(tc), "step": step, "epoch": epoch, "tokenizer": tok_file,
                "train_hist": list(train_hist), "val_hist": list(val_hist), "rng": rng, "cooldown": cooldown}
        if side is not None:
            ckpt.update(side=side.state_dict(), bot_cfg=asdict(side.bc), bot_hist=list(bot_hist))
    else:   # loadable with weights_only=True (run.py): tensors, plain dicts, ints, strings
        ckpt = {"model": model.state_dict(), "cfg": asdict(cfg), "step": step, "epoch": epoch,
                "tokenizer": tok_file}
    if arch:
        ckpt["arch"] = arch
    torch.save(ckpt, path + ".tmp")
    fsync_replace(path + ".tmp", path)
    tqdm.write(f"saved {path} (step {step})")


def plot(train_hist, val_hist, start, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(1, len(train_hist) + 1)
    ax.plot(x[:start], train_hist[:start], lw=0.6, alpha=0.5, color="0.55", label="main run (train)")
    ax.plot(x[start:], train_hist[start:], lw=0.8, color="C0", label="cooldown (train)")
    v0 = [(s, l) for s, l in val_hist if s <= start]
    v1 = [(s, l) for s, l in val_hist if s >= start]
    if v0:
        ax.plot(*zip(*v0), "o-", ms=3, color="0.3", label="main run (val)")
    if v1:
        ax.plot(*zip(*v1), "o-", ms=4, color="C3", label="cooldown (val)")
    ax.axvline(start, color="0.4", lw=0.8, ls="--")
    lo = min([l for _, l in val_hist] + train_hist[start:]) if train_hist[start:] else None
    if lo is not None:
        ax.set_ylim(lo - 0.1, lo + 1.2)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(path + ".tmp.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    os.replace(path + ".tmp.png", path)


def main(cc):
    check_gpu(cc)
    ckpt, out_dir = snapshot(cc)
    arch = ckpt.get("arch")
    P = pretrain
    if arch == "modelv2":
        import pretrainv2 as P
    src_step = ckpt["step"]

    tc = replace(P.TrainConfig(), **{k: v for k, v in ckpt["train_cfg"].items()
                                     if k in P.TrainConfig.__dataclass_fields__})
    if isinstance(tc.adam_betas, list):
        tc = replace(tc, adam_betas=tuple(tc.adam_betas))
    per_step = tc.micro_batch * tc.grad_accum
    if cc.micro_batch and cc.micro_batch != tc.micro_batch:
        if per_step % cc.micro_batch:
            raise SystemExit(f"micro_batch must divide {per_step} (blocks per step)")
        tc = replace(tc, micro_batch=cc.micro_batch, grad_accum=per_step // cc.micro_batch)
    if cc.steps is None:
        cc = replace(cc, steps=max(100, round(cc.frac * src_step / 100) * 100))
    if cc.shape not in ("linear", "sqrt"):
        raise SystemExit(f"shape must be linear or sqrt, not {cc.shape!r}")
    cfg = P.Config(**ckpt["cfg"])
    if getattr(cfg, "attn_impl", None) == "flex" and (not cc.compile or P.device == "cpu"):
        cfg = replace(cfg, attn_impl="sdpa")
    cooldown = {"source": cc.source, "source_step": src_step, **{k: getattr(cc, k) for k in BRANCH_KEYS},
                "micro_batch": tc.micro_batch}
    end = src_step + cc.steps

    torch.manual_seed(tc.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    data = load(tc, cfg.context)
    train_blocks, val, tok_file = data["train"], data["val"], data["tok_file"]
    bpt = data["bytes_per_token"]
    spe = len(train_blocks) // per_step
    if tok_file != ckpt["tokenizer"]:
        print(f"note: tokenizer path {tok_file} differs from the checkpoint's {ckpt['tokenizer']}")

    model = P.Model(cfg).to(P.device)
    side = None
    if ckpt.get("side") is not None:
        side = P.Bottleneck(cfg, P.BotConfig(**ckpt["bot_cfg"])).to(P.device)
    if cc.compile:
        model.compile()
        if side is not None:
            side.compile()
    opts = P.make_optimizers(tc, model, side)
    params = list(model.parameters()) + (list(side.parameters()) if side is not None else [])
    v2 = hasattr(model, "make_mask")

    # resume the branch itself, or start it from the base
    latest = os.path.join(out_dir, "cooldown_latest.pt")
    state = ckpt
    if os.path.exists(latest):
        prev = torch.load(latest, map_location="cpu", weights_only=False, mmap=True)
        same = all(prev["cooldown"].get(k) == cooldown.get(k) for k in BRANCH_KEYS) \
            and prev["cooldown"]["source_step"] == src_step
        if same:
            state = prev
            print(f"resuming the cooldown from {latest} at step {prev['step']:,}/{end:,}")
        else:
            kept = os.path.join(out_dir, f"cooldown_latest.{prev['cooldown']['steps']}steps."
                                         f"{prev['cooldown']['shape']}.prev.pt")
            os.replace(latest, kept)
            print(f"different cooldown settings than {latest}; starting over, kept it as {kept}")
    model.load_state_dict(state["model"])
    if side is not None:
        side.load_state_dict(state["side"])
    for opt, sd in zip(opts, state["opt"]):
        opt.load_state_dict(sd)
    for opt in opts:            # the flat lr the main run used (load_state_dict restores base_lr too)
        for g in opt.param_groups:
            g.setdefault("base_lr", g["lr"])
    step = state["step"]
    train_hist = list(state.get("train_hist") or [float("nan")] * step)
    val_hist = [tuple(v) for v in state.get("val_hist") or []]
    bot_hist = [tuple(v) for v in state.get("bot_hist") or []]
    if state.get("rng"):
        torch.set_rng_state(state["rng"]["cpu"])
        if P.device == "cuda" and state["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state(state["rng"]["cuda"])
    del state, ckpt

    n_params = sum(p.numel() for p in model.parameters())
    print(f"cooldown {src_step:,} -> {end:,} ({cc.steps:,} steps, {cc.shape}, lr 1.0x -> {cc.min_lr_frac}x) | "
          f"{n_params / 1e6:.1f}M params | {per_step * cfg.context:,} tokens/step | "
          f"micro_batch {tc.micro_batch} x {tc.grad_accum} | out {out_dir}")

    def run(x, y=None, hidden_layer=None):
        kw = {"block_mask": model.make_mask(x)} if v2 else {}
        if hidden_layer is not None:
            kw["hidden_layer"] = hidden_layer
        return model(x, y, **kw)

    def evaluate():
        if side is None:
            return P.evaluate(model, val, tc.micro_batch), None
        r = P.evaluate_bot(model, side, val, tc.micro_batch)
        return r["loss"], r

    log_path = os.path.join(out_dir, "cooldown.jsonl")

    def log_val(step, loss, r=None):
        val_hist.append((step, loss))
        if r is not None:
            bot_hist.append((step, r["L_bot"], r["L_nomem"]))
        rec = {"step": step, "k": step - src_step, "val_loss": loss, "bpb": loss / math.log(2) / bpt,
               "lr_mult": lr_mult(cc, step - src_step - 1) if step > src_step else 1.0}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        tqdm.write(f"step {step:,} (cooldown {step - src_step:,}/{cc.steps:,}) | val loss {loss:.4f} | "
                   f"~{rec['bpb']:.4f} bits/byte")

    if step == src_step:        # the base's val loss, measured here so before/after use the same code
        val_hist = [v for v in val_hist if v[0] < src_step]
        log_val(step, *evaluate())
    base_val = next((l for s, l in val_hist if s == src_step), None)

    plot_path = os.path.join(out_dir, "loss.png")
    t0 = time.time()
    bar = tqdm(desc="cooldown", unit="step", initial=step - src_step, total=cc.steps, disable=not cc.progress)
    perm, perm_epoch = None, None
    while step < end:
        k = step - src_step
        mult = lr_mult(cc, k)
        for opt in opts:
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * mult
        epoch, s = divmod(step, spe)                  # continue the main run's data order
        if perm_epoch != epoch:
            perm = torch.randperm(len(train_blocks), generator=torch.Generator().manual_seed(tc.seed + epoch))
            perm_epoch = epoch
        beta = P.bot_beta(tc, step, tc.epochs * spe)

        loss_sum = 0.0
        for mi in range(tc.grad_accum):
            i = (s * tc.grad_accum + mi) * tc.micro_batch
            b = train_blocks[perm[i:i + tc.micro_batch]].to(P.device, non_blocking=True)
            x, y = b[:, :-1], b[:, 1:]
            with P.amp:
                if side is None:
                    _, loss = run(x, y)
                    objective = loss
                else:
                    _, loss, h = run(x, y, hidden_layer=side.read_layer)
                    ce, kl = side(h, x)
                    objective = loss + tc.bot_lambda * (ce.mean() + beta * kl)
            (objective / tc.grad_accum).backward()
            loss_sum += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(params, tc.grad_clip)
        for opt in opts:
            opt.step()
            opt.zero_grad(set_to_none=True)
        step += 1

        train_hist.append(loss_sum.item() / tc.grad_accum)
        bar.update(1)
        bar.set_postfix(loss=f"{train_hist[-1]:.4f}", lr=f"{mult:.3f}x", gnorm=f"{norm:.2f}")
        if (step - src_step) % cc.eval_every == 0 or step == end:
            log_val(step, *evaluate())
        if cc.plot_every and ((step - src_step) % cc.plot_every == 0 or step == end):
            plot(train_hist, val_hist, src_step, plot_path)
        if cc.save_every and (step - src_step) % cc.save_every == 0 and step < end:
            save(latest, model, opts, cfg, tc, step, epoch, tok_file, train_hist, val_hist, arch, cooldown,
                 side, bot_hist)
    bar.close()

    epoch = step // spe
    save(os.path.join(out_dir, "cooled.pt"), model, opts, cfg, tc, step, epoch, tok_file, train_hist, val_hist,
         arch, cooldown, side, bot_hist)
    save(os.path.join(out_dir, "cooled.model.pt"), model, opts, cfg, tc, step, epoch, tok_file, train_hist,
         val_hist, arch, cooldown, opt_state=False)
    if os.path.exists(latest):
        os.remove(latest)       # superseded by cooled.pt
    final = val_hist[-1][1]
    res = {"source_step": src_step, "steps": cc.steps, "shape": cc.shape, "val_before": base_val,
           "val_after": final, "gain": None if base_val is None else base_val - final,
           "bpb_after": final / math.log(2) / bpt, "minutes": (time.time() - t0) / 60, "out_dir": out_dir}
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    cc, _ = pretrain.parse_overrides(sys.argv[1:], CooldownConfig())
    print(main(cc))
