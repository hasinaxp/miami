"""
One sweep run on the small sample: train, append the result to research/out/sweep.jsonl.

  python3 research/sweep.py NAME [key=value | model.key=value ...]

BASE below holds the sample-corpus / proxy-model settings; the command line overrides them.
A NAME already in the results file is skipped (delete its line to rerun).
  python3 research/sweep.py --table      # results sorted by val loss
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "research", "out", "sweep.jsonl")

BASE = [
    "corpus=datasets/cosmo4.txt", "val_frac=0.05", "save=false", "progress=false", "plot_every=0",
    "eval_every=1000000", "out_dir=research/runs/sweep", "micro_batch=8", "grad_accum=1",
    "warmup=30", "epochs=2", "compile=false",
    # proxy model: same shape family (deep, narrow, GQA 4:1), ~4x fewer block params
    "model.dim=256", "model.n_heads=4", "model.n_kv_heads=1", "model.mlp_hidden=480", "model.n_layers=16",
]


def done():
    if not os.path.exists(OUT):
        return {}
    return {r["name"]: r for r in map(json.loads, open(OUT))}


def table():
    rows = sorted(done().values(), key=lambda r: r["val_loss"])
    best = rows[0]["val_loss"] if rows else 0
    print(f"{'name':28s} {'val':>7s} {'Δbest':>7s} {'bpb':>6s} {'train':>7s} {'steps':>6s} {'sec':>5s}  overrides")
    for r in rows:
        print(f"{r['name']:28s} {r['val_loss']:7.4f} {r['val_loss'] - best:+7.4f} {r['bpb']:6.4f} "
              f"{r['train_loss']:7.4f} {r['steps']:6d} {r['seconds']:5.0f}  {' '.join(r['overrides'])}")


def main():
    if sys.argv[1] == "--table":
        return table()
    name, overrides = sys.argv[1], sys.argv[2:]
    if name in done():
        print(f"{name}: already done ({done()[name]['val_loss']:.4f})")
        return
    from pretrain import parse_overrides, train
    tc, cfg = parse_overrides(BASE + overrides)
    res = train(tc, cfg)
    res.update(name=name, overrides=overrides)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(res) + "\n")
    print(f"RESULT {name}: val {res['val_loss']:.4f} bpb {res['bpb']:.4f} ({res['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
