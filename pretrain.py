"""
Pretrain Model on CORPUS (currently datasets/cosmo200.txt: 200 MB of Cosmopedia, built by
research/get_cosmopedia.py; documents separated by <|EOS|>, shuffled) for EPOCHS epochs.

pipeline (each stage is cached on disk, delete the file to redo it):
  TOK_CORPUS  -> BPE tokenizer (VOCAB_SIZE) -> TOK_FILE
  CORPUS      -> token ids (uint16)        -> TOKENS_FILE
              -> blocks of context+1 tokens (in memory, a view, no copy)
  each epoch: train blocks reshuffled with a fresh permutation, then trained once each.
"""
import math
import os
import time
from dataclasses import asdict

import matplotlib
matplotlib.use("Agg")   # file output only, no window
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from model import Config, Model
from tokenizer import Tokenizer

VOCAB_SIZE = 8192                             # tokenizer vocab = model vocab; files below follow it
TOK_CORPUS = "datasets/cosmo200.txt"         # tokenizer is trained on the full corpus
TOK_FILE = f"datasets/tokenizer{VOCAB_SIZE // 1024}k_cosmo.json"
CORPUS = "datasets/cosmo200.txt"            # old book corpus: "datasets/corpus1.txt" + tokenizer8k.json, REFLOW = True
TOKENS_FILE = f"datasets/cosmo200.tok{VOCAB_SIZE // 1024}k.u16"
REFLOW = False           # undo hard line wraps; only for the hard-wrapped book corpus, Cosmopedia is not wrapped
CKPT_DIR = "checkpoints"

EPOCHS = 1
MICRO_BATCH = 8          # blocks per forward pass
GRAD_ACCUM = 4           # -> 32 blocks = 32k tokens per optimizer step
LR, MIN_LR = 1e-3, 1e-4  # cosine from LR to MIN_LR after warmup
WARMUP = 100
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
VAL_FRAC = 0.005         # tail of the corpus held out for val loss
EVAL_EVERY = 200
PLOT_EVERY = 40
SEED = 1337

device = "cuda" if torch.cuda.is_available() else "cpu"
amp = torch.autocast(device_type=device, dtype=torch.bfloat16)


def get_tokenizer(vocab_size):
    tok = Tokenizer(vocab_size=vocab_size, do_reflow=REFLOW)
    if os.path.exists(TOK_FILE):
        tok.load(TOK_FILE)
    else:
        print(f"training tokenizer ({vocab_size}) on {TOK_CORPUS} ...")
        tok.train_from_file(TOK_CORPUS)
        tok.save(TOK_FILE)
    assert tok.vocab_size <= vocab_size, f"tokenizer has {tok.vocab_size} ids, model only {vocab_size}"
    return tok


def get_tokens(tok):
    if not os.path.exists(TOKENS_FILE):
        print(f"encoding {CORPUS} ...")
        t0 = time.time()
        with open(CORPUS, "r", encoding="utf-8", errors="ignore") as f:
            ids = tok.encode(f.read())
        assert max(ids) < 2**16
        np.array(ids, dtype=np.uint16).tofile(TOKENS_FILE)
        print(f"  {len(ids):,} tokens in {time.time() - t0:.0f}s")
    return torch.from_numpy(np.fromfile(TOKENS_FILE, dtype=np.uint16).astype(np.int64))


def make_blocks(tokens, T):
    """(N, T+1) blocks. Stride T, so neighbours share one boundary token and every token is a target exactly once."""
    n = (len(tokens) - 1) // T
    return tokens[: n * T + 1].unfold(0, T + 1, T)


def lr_at(step, total):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    p = (step - WARMUP) / max(1, total - WARMUP)
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1 + math.cos(math.pi * p))


@torch.no_grad()
def evaluate(model, val):
    model.eval()
    losses = []
    for i in range(0, len(val), MICRO_BATCH):
        b = val[i:i + MICRO_BATCH].to(device)
        with amp:
            _, loss = model(b[:, :-1], b[:, 1:])
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def save(model, opt, cfg, step, epoch, name):
    os.makedirs(CKPT_DIR, exist_ok=True)
    path = os.path.join(CKPT_DIR, name)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "cfg": asdict(cfg),
                "step": step, "epoch": epoch, "tokenizer": TOK_FILE}, path)
    tqdm.write(f"saved {path}")


def plot_loss(train_hist, val_hist, path=os.path.join(CKPT_DIR, "loss.png")):
    """train_hist: [loss per step], val_hist: [(step, loss)]. Overwrites the same png each call."""
    os.makedirs(CKPT_DIR, exist_ok=True)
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


def main():
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = Config(vocab_size=VOCAB_SIZE)

    tok = get_tokenizer(cfg.vocab_size)
    tokens = get_tokens(tok)
    # loss per token is not comparable across tokenizers; bits per byte of the raw corpus is
    bytes_per_token = os.path.getsize(CORPUS) / len(tokens)
    blocks = make_blocks(tokens, cfg.context)
    n_val = max(1, int(len(blocks) * VAL_FRAC))
    train, val = blocks[:-n_val], blocks[-n_val:]

    per_step = MICRO_BATCH * GRAD_ACCUM
    steps_per_epoch = len(train) // per_step   # the < per_step leftover blocks differ each epoch (reshuffled)
    total = EPOCHS * steps_per_epoch
    print(f"blocks: {len(train):,} train / {n_val:,} val of {cfg.context + 1} tokens | "
          f"{steps_per_epoch:,} steps/epoch, {total:,} total, {per_step * cfg.context:,} tokens/step")

    model = Model(cfg).to(device)
    print(model.describe())
    print(f"device {device} | corpus {CORPUS} | tokenizer {TOK_FILE}")
    # compile the whole model in place (nn.Module.compile), so state_dict keys stay the same
    model.compile()

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]   # norms
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=LR, betas=(0.9, 0.95), fused=device == "cuda")

    step = 0
    train_hist, val_hist = [], []
    for epoch in range(EPOCHS):
        perm = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED + epoch))
        bar = tqdm(range(steps_per_epoch), desc=f"epoch {epoch + 1}/{EPOCHS}", unit="step")
        for s in bar:
            lr = lr_at(step, total)
            for g in opt.param_groups:
                g["lr"] = lr

            loss_sum = 0.0
            for m in range(GRAD_ACCUM):
                i = (s * GRAD_ACCUM + m) * MICRO_BATCH
                b = train[perm[i:i + MICRO_BATCH]].to(device, non_blocking=True)
                with amp:
                    _, loss = model(b[:, :-1], b[:, 1:])
                (loss / GRAD_ACCUM).backward()
                loss_sum += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            train_hist.append(loss_sum.item() / GRAD_ACCUM)
            bar.set_postfix(loss=f"{train_hist[-1]:.4f}", lr=f"{lr:.2e}", gnorm=f"{norm:.2f}")
            if step % EVAL_EVERY == 0 or step == total:
                val_hist.append((step, evaluate(model, val)))
                tqdm.write(f"step {step}/{total} | val loss {val_hist[-1][1]:.4f} | "
                           f"~{val_hist[-1][1] / math.log(2) / bytes_per_token:.4f} bits/byte")
            if step % PLOT_EVERY == 0 or step == total:
                plot_loss(train_hist, val_hist)

        save(model, opt, cfg, step, epoch, f"pretrain_ep{epoch + 1}.pt")

if __name__ == "__main__":
    main()
