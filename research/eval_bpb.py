"""
Bits per byte of checkpoints on the same raw text, whatever tokenizer they were trained with.
Per-token loss can't be compared across tokenizers (a v2 token covers ~45% more text); bits/byte can.

  python research/eval_bpb.py checkpoints/pretrain_ep*.pt
Text: 1 MB of corpus1.txt right after the 10 MB pretraining slice (never trained on).
"""
import glob
import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research"))
from model import Config, Model

START, SIZE = 10_500_000, 1_000_000


def heldout_text():
    with open(os.path.join(ROOT, "datasets", "corpus1.txt"), encoding="utf-8", errors="ignore") as f:
        t = f.read(START + SIZE + 10_000)
    s = t.index("\n\n", START) + 2
    e = t.index("\n\n", START + SIZE) + 2
    return t[s:e]


def load_tokenizer(path, vocab_size):
    if path.endswith(".json"):
        from tokenizer import Tokenizer
    else:
        from tokenizer_v1 import Tokenizer
    tok = Tokenizer(vocab_size=vocab_size)
    tok.load(os.path.join(ROOT, path))
    return tok


@torch.no_grad()
def bpb(ckpt_path, text, device="cuda"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = Config(**ckpt["cfg"])
    model = Model(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"])
    tok = load_tokenizer(ckpt["tokenizer"], cfg.vocab_size)
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    T = cfg.context
    n = (len(ids) - 1) // T
    blocks = ids[: n * T + 1].unfold(0, T + 1, T)
    tail = ids[n * T:]                       # leftover tokens, scored too so every byte counts
    nll, count = 0.0, 0
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        for i in range(0, len(blocks), 8):
            b = blocks[i:i + 8].to(device)
            _, loss = model(b[:, :-1], b[:, 1:])
            nll += loss.item() * b[:, 1:].numel()
            count += b[:, 1:].numel()
        if len(tail) > 1:
            b = tail.unsqueeze(0).to(device)
            _, loss = model(b[:, :-1], b[:, 1:])
            nll += loss.item() * (len(tail) - 1)
            count += len(tail) - 1
    return {"ckpt": os.path.basename(ckpt_path), "step": ckpt["step"], "tokenizer": ckpt["tokenizer"],
            "tokens": len(ids), "loss_per_token": nll / count,
            "bits_per_byte": nll / math.log(2) / len(text.encode())}


if __name__ == "__main__":
    text = heldout_text()
    paths = [p for a in sys.argv[1:] for p in sorted(glob.glob(a), key=lambda p: (len(p), p))]
    print(f"held-out text: {len(text):,} bytes")
    for p in paths:
        r = bpb(p, text)
        print(f"{p:40s} step {r['step']:>5}  {r['tokens']:>8,} tok  loss/tok {r['loss_per_token']:.4f}  "
              f"bits/byte {r['bits_per_byte']:.4f}  [{r['tokenizer']}]", flush=True)
