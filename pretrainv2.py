"""
Pretrain modelv2 (pretrain.py with the changes from the step-7,000 weight analysis):

  - modelv2: 24 blocks x mlp_hidden 1408 (same block budget as v1's 36 x 704), U-Net skips start at 0,
    FlexAttention for the document mask. The mask is built outside torch.compile (Model.make_mask) and passed in.
  - Muon weight decay 0.1 (v1: 0): v1's block weights grew to ~14x their init with nothing holding them back.
  - checkpoints go to checkpoints_v2/, so a v2 run never touches v1's resume point; they carry arch="modelv2".
  - with compile=false or on CPU, FlexAttention can't train (slow reference path / no CPU backward), so the
    run switches to sdpa.
Everything else (data, schedule, resume, bottleneck loss) is as in pretrain.py.

  python3 pretrainv2.py                                  # full run with the defaults below
  python3 pretrainv2.py model.n_layers=36 model.mlp_hidden=704 model.skip_init=1   # v1 shape, to compare
  python3 pretrainv2.py --bot --bot_m=32 --bot_lambda=0.3   # with the compressed-memory bottleneck loss
settings are key=value (TrainConfig) or model.key=value (model Config); --key=value, --key value and a bare
--flag (= true) work too.

data (pretrain_data.py; each stage is cached on disk, delete the file to redo it):
  tok_corpus  -> BPE tokenizer (vocab_size) -> datasets/tokenizer{V}k_{name}.json
  corpus      -> token ids (uint16)        -> datasets/cosmo{GB}g.tok{V}k/{train,val}.u16  (cosmopedia:GB)
                                              datasets/{name}.tok{V}k.u16                 (a .txt corpus)
              -> blocks of context+1 tokens, gathered from a memmap per batch
  each epoch: train blocks reshuffled with a fresh permutation, then trained once each.

optimizers: Muon for the 2D weights inside the blocks, AdamW for embedding, head, norms and scalars
(optimizer=adamw puts everything on AdamW, the old setup).
schedule:   wsd = linear warmup, flat, linear decay to min_lr_frac over the last cooldown_frac of steps;
            cosine = warmup then cosine down to min_lr_frac (the old setup used 0.1).
resume:     every save_every steps the full state goes to {out_dir}/pretrain_latest.pt. A new run with the same
            settings continues from it (same step, same data order, same loss history); different settings
            (anything but the RESUME_IGNORE fields) start fresh and keep the old file as pretrain_latest.prev.pt.
            resume=false always starts fresh.
bottleneck: bot=true adds a training-only auxiliary loss (bottleneck.py):
              L = L_ntp + bot_lambda * (L_bot + beta_t * KL),  beta_t: 0 -> bot_beta over the first half of training
            Its modules join the same optimizers (block matrices on Muon, the rest on AdamW, as for the trunk).
            Checkpoints keep the trunk in ckpt["model"] (unchanged format, what run.py loads) and the side
            modules in ckpt["side"]; each epoch also writes pretrain_ep{n}.trunk.pt with the trunk only.
            Every eval logs main val loss, trunk loss per position in a chunk, L_bot (memory = mu), L_nomem
            (memory zeroed) and delta = L_nomem - L_bot, to the console and {out_dir}/bot_eval.jsonl.
"""
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, fields, replace

import matplotlib
matplotlib.use("Agg")   # file output only, no window
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from tqdm import tqdm

from bottleneck import BotConfig, Bottleneck
from modelv2 import Config, Model
from muon import Muon
from pretrain_data import eos_id, load


@dataclass
class TrainConfig:
    corpus: str = "cosmopedia:20"             # cosmopedia:GB, or a .txt file of <|EOS|>-separated documents
    tok_corpus: str = "datasets/cosmo200.txt" # text the tokenizer is trained on; None = corpus (.txt only)
    vocab_size: int = 16384    # tokenizer vocab = model vocab
    reflow: bool = False       # undo hard line wraps; only for the old hard-wrapped book corpus
    doc_mask: bool = True      # pass the tokenizer's <|EOS|> id to the model

    epochs: int = 1
    micro_batch: int = 8       # blocks per forward pass
    grad_accum: int = 4        # -> 32 blocks = 32k tokens per optimizer step

    optimizer: str = "muon"    # muon | adamw
    muon_lr: float = 0.02
    muon_momentum: float = 0.95
    muon_wd: float = 0.1       # v1: 0.0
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

    # compressed-memory bottleneck (bottleneck.py): training-only auxiliary loss
    bot: bool = False          # on/off
    bot_m: int = 32            # chunk length (context must be divisible by it)
    bot_dz: int = 64           # memory size per chunk
    bot_lambda: float = 0.3    # weight of the whole auxiliary term
    bot_beta: float = 1e-3     # final KL weight, reached linearly at half of training
    bot_read_layer: int = None # trunk block whose output is compressed; None = n_layers // 2 - 1
    bot_raw_ablation: bool = False  # control: decoder also sees all raw past tokens
    bot_dim: int = 256         # width of the compressor and decoder
    bot_dec_layers: int = 2    # decoder blocks
    bot_bench: int = 5         # timed steps at startup to measure the side path's step-time overhead (0 = skip)

    val_frac: float = 0.005    # .txt corpus: tail held out for val loss (cosmopedia: see pretrain_data.VAL_EVERY)
    eval_every: int = 500
    plot_every: int = 50
    seed: int = 1337
    compile: bool = True
    out_dir: str = "checkpoints_v2"
    save: bool = True          # checkpoint after every epoch
    save_every: int = 500      # overwrite pretrain_latest.pt (the resume point) every this many steps (0 = off)
    resume: bool = True        # continue from pretrain_latest.pt if its settings match these
    progress: bool = True      # tqdm bar


# settings that may change between a run and its resumption (they don't change what is trained)
RESUME_IGNORE = {"eval_every", "plot_every", "save", "save_every", "resume", "progress", "compile", "out_dir",
                 "bot_bench"}


device = "cuda" if torch.cuda.is_available() else "cpu"
amp = torch.autocast(device_type=device, dtype=torch.bfloat16)


def bot_config(tc):
    return BotConfig(m=tc.bot_m, dz=tc.bot_dz, dim=tc.bot_dim, dec_layers=tc.bot_dec_layers,
                     read_layer=tc.bot_read_layer, raw_ablation=tc.bot_raw_ablation)


def bot_beta(tc, step, total):
    """KL weight: linear 0 -> bot_beta over the first half of training, then flat."""
    return tc.bot_beta * min(1.0, step / max(1, total / 2))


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


def make_optimizers(tc, model, side=None):
    """side (bottleneck modules) joins the same optimizers by the same rules: its block matrices on Muon, its
    embedding / head with the trunk's embedding / head groups, other matrices on AdamW with weight decay,
    vectors (norms, biases, learned query, start token) on AdamW without. With side=None this is unchanged."""
    blocks = {id(p) for p in model.blocks.parameters() if p.dim() >= 2}
    fused = {id(blk.attn.kv.weight) for blk in model.blocks} | {id(blk.mlp.gate_up.weight) for blk in model.blocks}
    mats = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]          # norms, skip weights, value lambdas
    emb, head = [model.tok_emb.weight], [model.head.weight]
    if side is not None:
        side_blocks = [side.c_block, *side.d_blocks]
        blocks |= {id(p) for b in side_blocks for p in b.parameters() if p.dim() >= 2}
        fused |= {id(b.attn.kv.weight) for b in side_blocks} | {id(b.mlp.gate_up.weight) for b in side_blocks}
        side_special = {id(side.d_emb.weight), id(side.d_head.weight)}
        mats += [p for p in side.parameters() if p.dim() >= 2 and id(p) not in side_special]
        rest += [p for p in side.parameters() if p.dim() < 2]
        emb.append(side.d_emb.weight)
        head.append(side.d_head.weight)
    opts = []
    if tc.optimizer == "muon":
        muon_mats = [p for p in mats if id(p) in blocks]
        adam_mats = [p for p in mats if id(p) not in blocks]          # embedding, head, side projections
        adam_mats = [p for p in adam_mats if p is not model.tok_emb.weight and p is not model.head.weight]
        opts.append(Muon([{"params": [p for p in muon_mats if id(p) not in fused], "chunks": 1},
                          {"params": [p for p in muon_mats if id(p) in fused], "chunks": 2}],
                         lr=tc.muon_lr, momentum=tc.muon_momentum, weight_decay=tc.muon_wd))
    elif tc.optimizer == "adamw":
        adam_mats = mats + ([side.d_emb.weight, side.d_head.weight] if side is not None else [])
    else:
        raise ValueError(f"optimizer {tc.optimizer!r}")
    groups = [{"params": adam_mats, "weight_decay": tc.weight_decay},
              {"params": rest, "weight_decay": 0.0}]
    if tc.optimizer == "muon":
        groups += [{"params": emb, "weight_decay": tc.weight_decay, "lr": tc.embed_lr or tc.adam_lr},
                   {"params": head, "weight_decay": tc.weight_decay, "lr": tc.head_lr or tc.adam_lr}]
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
            _, loss = model(b[:, :-1], b[:, 1:], block_mask=model.make_mask(b[:, :-1]))
        losses.append(loss.item() * len(b))
    model.train()
    return sum(losses) / len(val)


@torch.no_grad()
def evaluate_bot(model, side, val, micro_batch):
    """one pass over val -> {"loss": main NTP loss, "trunk_pos": trunk loss per position in a chunk (m),
    "L_bot" / "L_nomem" and their per-position lists (decoder with memory = mu, and with memory zeroed),
    "delta": L_nomem - L_bot, "kl"}."""
    model.eval()
    side.eval()
    m = side.m
    trunk_pos = torch.zeros(m, device=device)
    bot_pos = torch.zeros(m, device=device)
    nomem_pos = torch.zeros(m, device=device)
    kl_sum, n_rows = 0.0, 0
    for i in range(0, len(val), micro_batch):
        b = val[i:i + micro_batch].to(device)
        x, y = b[:, :-1], b[:, 1:]
        with amp:
            logits, _, h = model(x, y, hidden_layer=side.read_layer, block_mask=model.make_mask(x))
            ce_bot, kl = side(h, x, sample=False)
            ce_nomem, _ = side(h, x, zero_mem=True)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
        trunk_pos += ce.view(len(b), -1, m).sum(dim=(0, 1))
        bot_pos += ce_bot.sum(dim=(0, 1))
        nomem_pos += ce_nomem.sum(dim=(0, 1))
        kl_sum += kl.item() * len(b)
        n_rows += len(b)
    model.train()
    side.train()
    trunk_pos /= n_rows * side.N
    bot_pos /= n_rows * (side.N - 1)
    nomem_pos /= n_rows * (side.N - 1)
    r = {"loss": trunk_pos.mean().item(), "L_bot": bot_pos.mean().item(), "L_nomem": nomem_pos.mean().item(),
         "kl": kl_sum / n_rows, "trunk_pos": trunk_pos.tolist(), "bot_pos": bot_pos.tolist(),
         "nomem_pos": nomem_pos.tolist()}
    r["delta"] = r["L_nomem"] - r["L_bot"]
    return r


def bench_side(model, side, b, tc, n):
    """time n forward+backward passes of the trunk alone and of trunk + side path on one micro-batch (after two
    untimed ones, which also compile the graphs training uses). Gradients and RNG state are left as found."""
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state() if device == "cuda" else None)
    x, y = b[:, :-1], b[:, 1:]
    mask = model.make_mask(x)
    params = list(model.parameters()) + list(side.parameters())

    def trunk_only():
        with amp:
            _, loss, _ = model(x, y, hidden_layer=side.read_layer, block_mask=mask)
        loss.backward()

    def both():
        with amp:
            _, loss, h = model(x, y, hidden_layer=side.read_layer, block_mask=mask)
            ce, kl = side(h, x)
            loss = loss + tc.bot_lambda * (ce.mean() + tc.bot_beta * kl)
        loss.backward()

    def timed(fn):
        for _ in range(2):
            fn()
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        if device == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t) / n

    t_trunk, t_both = timed(trunk_only), timed(both)
    for p in params:
        p.grad = None
    torch.set_rng_state(rng[0])
    if rng[1] is not None:
        torch.cuda.set_rng_state(rng[1])
    return t_trunk, t_both


def save(tc, model, opts, cfg, step, epoch, name, tok_file, train_hist=(), val_hist=(), side=None, bot_hist=()):
    """written to a temp file and renamed, so an interrupted save never leaves a broken checkpoint.
    ckpt["model"] is always the trunk alone; side modules go to ckpt["side"]."""
    os.makedirs(tc.out_dir, exist_ok=True)
    path = os.path.join(tc.out_dir, name)
    rng = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if device == "cuda" else None}
    ckpt = {"arch": "modelv2", "model": model.state_dict(), "opt": [o.state_dict() for o in opts], "cfg": asdict(cfg),
            "train_cfg": asdict(tc), "step": step, "epoch": epoch, "tokenizer": tok_file,
            "train_hist": list(train_hist), "val_hist": list(val_hist), "rng": rng}
    if side is not None:
        ckpt.update(side=side.state_dict(), bot_cfg=asdict(side.bc), bot_hist=list(bot_hist))
    torch.save(ckpt, path + ".tmp")
    os.replace(path + ".tmp", path)
    tqdm.write(f"saved {path} (step {step})")


def export_trunk(tc, model, cfg, step, epoch, name, tok_file):
    """inference-only file: trunk weights + config, no optimizer state, no side modules (run.py loads it)."""
    path = os.path.join(tc.out_dir, name)
    torch.save({"arch": "modelv2", "model": model.state_dict(), "cfg": asdict(cfg), "step": step, "epoch": epoch,
                "tokenizer": tok_file}, path + ".tmp")
    os.replace(path + ".tmp", path)
    tqdm.write(f"exported trunk only -> {path}")


def find_resume(tc, cfg):
    """-> the checkpoint dict to continue from, or None. Settings that differ are printed; the old file
    is then kept as pretrain_latest.prev.pt so the fresh run cannot overwrite it. A setting the checkpoint
    predates counts as its default."""
    path = os.path.join(tc.out_dir, "pretrain_latest.pt")
    if not (tc.resume and os.path.exists(path)):
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    old_tc = {**asdict(TrainConfig()), **ckpt["train_cfg"]}
    old_tc = {k: v for k, v in old_tc.items() if k not in RESUME_IGNORE}
    new_tc = {k: v for k, v in asdict(tc).items() if k not in RESUME_IGNORE}
    diff = [f"{k}: {old_tc.get(k)!r} -> {new_tc.get(k)!r}" for k in sorted(set(old_tc) | set(new_tc))
            if old_tc.get(k) != new_tc.get(k)]
    diff += [f"model.{k}: {ckpt['cfg'].get(k)!r} -> {v!r}" for k, v in asdict(cfg).items()
             if ckpt["cfg"].get(k) != v]
    if diff:
        prev = os.path.join(tc.out_dir, "pretrain_latest.prev.pt")
        os.replace(path, prev)
        print(f"settings changed since {path} (step {ckpt['step']}), starting fresh; old run kept as {prev}:\n  "
              + "\n  ".join(diff))
        return None
    return ckpt


def plot_loss(train_hist, val_hist, path, bot_hist=()):
    """train_hist: [loss per step], val_hist: [(step, loss)], bot_hist: [(step, L_bot, L_nomem)].
    Overwrites the same png each call."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, len(train_hist) + 1), train_hist, lw=0.8, alpha=0.8, label="train")
    if val_hist:
        ax.plot(*zip(*val_hist), "o-", label="val")
    if bot_hist:
        s, lb, ln = zip(*bot_hist)
        ax.plot(s, lb, "s-", ms=3, label="val L_bot (memory)")
        ax.plot(s, ln, "^--", ms=3, label="val L_nomem (memory zeroed)")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def bot_summary(r, m):
    """one console line: the delta at a few positions in the chunk (the first tokens need memory most)."""
    at = sorted({0, 1, m // 4, m // 2, m - 1})
    d = [r["nomem_pos"][k] - r["bot_pos"][k] for k in at]
    t = [r["trunk_pos"][k] for k in at]
    return (f"  bot: L_bot {r['L_bot']:.4f} | L_nomem {r['L_nomem']:.4f} | delta {r['delta']:+.4f} | KL {r['kl']:.2f}\n"
            f"  by position in chunk {at}: delta " + " ".join(f"{v:+.3f}" for v in d)
            + " | trunk loss " + " ".join(f"{v:.3f}" for v in t))


def train(tc=TrainConfig(), cfg=Config()):
    """Returns {"val_loss", "bpb", "train_loss", "steps", "tokens", "seconds", "params"} (+ bottleneck metrics)."""
    torch.manual_seed(tc.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    data = load(tc, cfg.context)
    tok, tok_file = data["tok"], data["tok_file"]
    cfg = replace(cfg, vocab_size=tc.vocab_size, eos_id=eos_id(tok) if tc.doc_mask else None)
    if cfg.attn_impl == "flex" and (not tc.compile or device == "cpu"):
        # FlexAttention is only fast compiled, and has no backward on CPU
        print(f"{'compile=false' if not tc.compile else 'CPU'}: FlexAttention unavailable for training, using attn_impl=sdpa")
        cfg = replace(cfg, attn_impl="sdpa")
    # loss per token is not comparable across tokenizers; bits per byte of the raw corpus is
    bytes_per_token = data["bytes_per_token"]
    train_blocks, val = data["train"], data["val"]
    n_val = len(val)

    per_step = tc.micro_batch * tc.grad_accum
    steps_per_epoch = len(train_blocks) // per_step   # the < per_step leftover blocks differ each epoch (reshuffled)
    total = tc.epochs * steps_per_epoch
    print(f"blocks: {len(train_blocks):,} train / {n_val:,} val of {cfg.context + 1} tokens | "
          f"{steps_per_epoch:,} steps/epoch, {total:,} total, {per_step * cfg.context:,} tokens/step")

    model = Model(cfg).to(device)
    print(model.describe())
    side = Bottleneck(cfg, bot_config(tc)).to(device) if tc.bot else None
    if side is not None:
        print(side.describe())
    print(f"device {device} | corpus {tc.corpus} | tokenizer {tok_file} | optimizer {tc.optimizer} | "
          f"schedule {tc.schedule}")
    if tc.compile:
        # compile the whole model in place (nn.Module.compile), so state_dict keys stay the same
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
        # older checkpoints carry no history: pad so the plot's x axis still counts real steps
        train_hist = list(ckpt.get("train_hist") or [float("nan")] * step)
        val_hist = [tuple(v) for v in ckpt.get("val_hist") or []]
        if ckpt.get("rng"):
            torch.set_rng_state(ckpt["rng"]["cpu"])
            if device == "cuda" and ckpt["rng"]["cuda"] is not None:
                torch.cuda.set_rng_state(ckpt["rng"]["cuda"])
        print(f"resuming from {os.path.join(tc.out_dir, 'pretrain_latest.pt')} at step {step:,}/{total:,}")
        del ckpt

    if side is not None and tc.bot_bench and step < total:
        t_trunk, t_both = bench_side(model, side, train_blocks[0:tc.micro_batch].to(device), tc, tc.bot_bench)
        mem = f" | peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device == "cuda" else ""
        print(f"bottleneck step-time overhead: {1e3 * t_trunk:.0f} ms -> {1e3 * t_both:.0f} ms per micro-batch "
              f"fwd+bwd (+{100 * (t_both / t_trunk - 1):.1f}%){mem}")

    plot_path = os.path.join(tc.out_dir, "loss.png")
    bot_log = os.path.join(tc.out_dir, "bot_eval.jsonl")
    for epoch in range(step // steps_per_epoch, tc.epochs):
        # the order within an epoch depends only on seed + epoch, so a resumed run picks up where it stopped
        perm = torch.randperm(len(train_blocks), generator=torch.Generator().manual_seed(tc.seed + epoch))
        bar = tqdm(range(step - epoch * steps_per_epoch, steps_per_epoch), desc=f"epoch {epoch + 1}/{tc.epochs}",
                   unit="step", initial=step - epoch * steps_per_epoch, total=steps_per_epoch,
                   disable=not tc.progress)
        for s in bar:
            mult = lr_mult(tc, step, total)
            for opt in opts:
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * mult
            beta = bot_beta(tc, step, total)

            loss_sum, bot_sum, kl_sum = 0.0, 0.0, 0.0
            for mi in range(tc.grad_accum):
                i = (s * tc.grad_accum + mi) * tc.micro_batch
                b = train_blocks[perm[i:i + tc.micro_batch]].to(device, non_blocking=True)
                x, y = b[:, :-1], b[:, 1:]
                mask = model.make_mask(x)
                with amp:
                    if side is None:
                        _, loss = model(x, y, block_mask=mask)
                        objective = loss
                    else:
                        _, loss, h = model(x, y, hidden_layer=side.read_layer, block_mask=mask)
                        ce, kl = side(h, x)                 # e sampled; gradient flows into the trunk through h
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
                tqdm.write(f"step {step}/{total} | val loss {val_hist[-1][1]:.4f} | "
                           f"~{val_hist[-1][1] / math.log(2) / bytes_per_token:.4f} bits/byte")
                if side is not None:
                    tqdm.write(bot_summary(r, side.m))
            if tc.plot_every and (step % tc.plot_every == 0 or step == total):
                plot_loss(train_hist, val_hist, plot_path, bot_hist)
            if tc.save and tc.save_every and step % tc.save_every == 0:
                save(tc, model, opts, cfg, step, epoch, "pretrain_latest.pt", tok_file, train_hist, val_hist,
                     side, bot_hist)

        if tc.save:
            save(tc, model, opts, cfg, step, epoch, f"pretrain_ep{epoch + 1}.pt", tok_file, train_hist, val_hist,
                 side, bot_hist)
            if side is not None:
                export_trunk(tc, model, cfg, step, epoch, f"pretrain_ep{epoch + 1}.trunk.pt", tok_file)

    if not val_hist:    # resumed a run that had already finished
        val_hist.append((step, evaluate(model, val, tc.micro_batch)))
    val_loss = val_hist[-1][1]
    tail = train_hist[-max(1, len(train_hist) // 20):]
    res = {"val_loss": val_loss, "bpb": val_loss / math.log(2) / bytes_per_token,
           "train_loss": sum(tail) / len(tail), "steps": step, "tokens": step * per_step * cfg.context,
           "seconds": time.time() - t0, "params": sum(p.numel() for p in model.parameters())}
    if side is not None:
        res["side_params"] = sum(p.numel() for p in side.parameters())
        if bot_hist:
            res.update(L_bot=bot_hist[-1][1], L_nomem=bot_hist[-1][2], delta=bot_hist[-1][2] - bot_hist[-1][1])
    return res


def parse_overrides(args, tc=TrainConfig(), cfg=Config()):
    """key=value (TrainConfig field) or model.key=value (model Config field). Also --key=value, --key value,
    and a bare --flag for a boolean (= true)."""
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

    def is_bool(key):
        obj, k = (cfg, key[len("model."):]) if key.startswith("model.") else (tc, key)
        return isinstance(getattr(obj, k, None), bool)

    args, i, pairs = list(args), 0, []
    while i < len(args):
        a = args[i]
        if a.startswith("--"):
            a = a[2:]
            if "=" not in a:
                nxt = args[i + 1] if i + 1 < len(args) else None
                if is_bool(a) and (nxt is None or nxt.startswith("--") or "=" in nxt):
                    a += "=true"                     # bare --flag
                elif nxt is not None:
                    a, i = f"{a}={nxt}", i + 1       # --key value
                else:
                    raise SystemExit(f"--{a} needs a value")
        if "=" not in a:
            raise SystemExit(f"expected key=value, got {args[i]!r}")
        pairs.append(a.split("=", 1))
        i += 1

    for key, val in pairs:
        if key.startswith("model."):
            key = key[len("model."):]
            cfg = replace(cfg, **{key: cast(cfg, key, val)})
        else:
            tc = replace(tc, **{key: cast(tc, key, val)})
    return tc, cfg


if __name__ == "__main__":
    print(train(*parse_overrides(sys.argv[1:])))
