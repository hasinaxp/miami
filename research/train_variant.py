"""
Run pretrain.py unchanged with a given tokenizer, into its own checkpoint dir, then score every epoch
in bits/byte on held-out text (research/eval_bpb.py).

  python research/train_variant.py NAME TOKENIZER_FILE TOKENS_FILE
  e.g. python research/train_variant.py v1 datasets/tokenizer16k.txt datasets/corpus1_10mb.tokens.u16
A TOKENIZER_FILE ending in .json is the current tokenizer.py, anything else research/tokenizer_v1.py.
Output: research/runs/NAME/ (checkpoints, loss.png, eval.txt)
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research"))

import pretrain as P

name, tok_file, tokens_file = sys.argv[1:4]
run_dir = os.path.join("research", "runs", name)
os.makedirs(run_dir, exist_ok=True)

if not tok_file.endswith(".json"):
    from tokenizer_v1 import Tokenizer as V1
    P.Tokenizer = V1
P.TOK_FILE, P.TOKENS_FILE, P.CKPT_DIR = tok_file, tokens_file, run_dir
_plot = P.plot_loss
P.plot_loss = lambda tr, va: _plot(tr, va, path=os.path.join(run_dir, "loss.png"))

P.main()

with open(os.path.join(run_dir, "eval.txt"), "w") as f:
    subprocess.run([sys.executable, "research/eval_bpb.py", os.path.join(run_dir, "pretrain_ep*.pt")],
                   stdout=f, check=True)
print(open(os.path.join(run_dir, "eval.txt")).read())
