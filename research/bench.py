"""
Tokenizer ablations.  Every variant is trained on corpus1.txt minus its last 5 MB, and scored on
  slice10: datasets/corpus1_10mb.txt (what pretrain.py trains on; inside the tokenizer train split)
  heldout: the last 5 MB of corpus1.txt (never seen by any tokenizer trained here)

  python research/bench.py v1_file                        # the existing datasets/tokenizer16k.txt
  python research/bench.py v1_retrain
  python research/bench.py NAME [key=value ...]          # tokenizer.py with those settings
      e.g.  python research/bench.py sw75 stage1_frac=0.75

Writes research/out/NAME.json (tokenizer) and research/out/NAME.metrics.json.
"""
import json
import math
import os
import sys
import time
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "research"))   # tokenizer_v1.py (baseline)
OUT = os.path.join(ROOT, "research", "out")
CORPUS = os.path.join(ROOT, "datasets", "corpus1.txt")
SLICE = os.path.join(ROOT, "datasets", "corpus1_10mb.txt")
HOLDOUT_CHARS = 5_000_000
V = 16384


def read(p):
    with open(p, encoding="utf-8", errors="ignore") as f:
        return f.read()


def splits():
    full = read(CORPUS)
    cut = full.rfind("\n\n", 0, len(full) - HOLDOUT_CHARS) + 2
    return full[:cut], full[cut:]


def metrics(tok, ids, raw, vocab_size, decode_ok):
    c = Counter(ids)
    p = np.array(list(c.values()), float)
    p /= p.sum()
    renyi = lambda a: (math.log((p ** a).sum()) / (1 - a)) / math.log(vocab_size)
    words = len(raw.split())
    return {
        "tokens": len(ids),
        "raw_chars_per_token": len(raw) / len(ids),
        "tokens_per_word": len(ids) / words,
        "newline_tokens": sum(n for i, n in c.items() if "\n" in tok.vocab[i]),
        "vocab_used": len(c),
        "vocab_used_le5": sum(1 for i in range(vocab_size) if c.get(i, 0) <= 5),
        "renyi_2.5_eff": renyi(2.5),
        "shannon_eff": float(-(p * np.log(p)).sum() / math.log(vocab_size)),
        "roundtrip_ok": decode_ok,
    }


def main():
    name = sys.argv[1]
    kw = {}
    for a in sys.argv[2:]:
        k, v = a.split("=")
        kw[k] = {"True": True, "False": False}.get(v, v)
        for cast in (int, float):
            try:
                kw[k] = cast(v)
                break
            except (TypeError, ValueError):
                pass
    os.makedirs(OUT, exist_ok=True)
    train, held = splits()
    evals = {"slice10": read(SLICE), "heldout": held}

    t0 = time.time()
    if name.startswith("v1"):
        from tokenizer_v1 import Tokenizer as T1, normalize as n1
        tok = T1(vocab_size=V)
        if name == "v1_file":
            tok.load(os.path.join(ROOT, "datasets", "tokenizer16k.txt"))
        else:
            tok.train_from_text(train)
        canon = lambda s: n1(s)
    else:
        from tokenizer import Tokenizer as T2, normalize, reflow
        tok = T2(vocab_size=V, **kw)
        tok.train_from_text(train)
        tok.save(os.path.join(OUT, name + ".json"))
        canon = lambda s: reflow(normalize(s)) if tok.do_reflow else normalize(s)
    train_s = time.time() - t0
    del train

    res = {"name": name, "config": kw, "vocab_size": tok.vocab_size, "train_s": round(train_s)}
    if not name.startswith("v1"):
        res["dead"] = len(tok.dead)
        res["stage2_tokens"] = len(tok.merges2) - sum(1 for i in tok.dead if i >= tok.n_base + len(tok.merges1))
        res["multiword_tokens"] = sum(1 for s in tok.vocab.values() if s.strip(" ").count(" ") >= 1)
    for k, raw in evals.items():
        t0 = time.time()
        ids = tok.encode(raw)
        enc_s = time.time() - t0
        dec = tok.decode(ids)
        ok = dec == canon(raw)
        res[k] = metrics(tok, ids, raw, tok.vocab_size, ok)
        res[k]["encode_s"] = round(enc_s, 1)
    with open(os.path.join(OUT, name + ".metrics.json"), "w") as f:
        json.dump(res, f, indent=1)
    s, h = res["slice10"], res["heldout"]
    print(f"{name:14s} V={tok.vocab_size} slice10 {s['tokens']:>9,} ({s['raw_chars_per_token']:.2f} c/t) "
          f"heldout {h['tokens']:>9,} ({h['raw_chars_per_token']:.2f} c/t) renyi {s['renyi_2.5_eff']:.3f} "
          f"used {s['vocab_used']} rt {s['roundtrip_ok']}/{h['roundtrip_ok']} train {train_s:.0f}s")


if __name__ == "__main__":
    main()
