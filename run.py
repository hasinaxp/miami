"""
Sample from a pretrained checkpoint.

  python run.py --prompt "once upon a time"
  python run.py --prompt "the theory of" --tokens 300 --temperature 0.7
"""
import argparse
import glob
import os

import torch

from model import Config, Model
from tokenizer import Tokenizer


def latest_checkpoint():
    paths = glob.glob(os.path.join("checkpoints", "*.pt"))
    if not paths:
        raise SystemExit("no checkpoints/*.pt found, train first or pass --ckpt")
    return max(paths, key=os.path.getmtime)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--ckpt", default=None, help="default: newest checkpoints/*.pt")
    ap.add_argument("--tokens", type=int, default=200, help="new tokens to generate")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--truecase", action="store_true", help="restore sentence case on output")
    ap.add_argument("--wrap", type=int, default=None, help="re-wrap output at this many columns")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    path = args.ckpt or latest_checkpoint()
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = Config(**ckpt["cfg"])

    model = Model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tok = Tokenizer(vocab_size=cfg.vocab_size)
    tok.load(ckpt["tokenizer"])

    ids = tok.encode(args.prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k)

    print(f"[{os.path.basename(path)} | step {ckpt['step']} | {cfg.n_layers} layers]\n")
    ids = out[0].tolist()
    print(tok.decode(ids, truecase_text=args.truecase, wrap=args.wrap))


if __name__ == "__main__":
    main()
