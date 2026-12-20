"""
Run groups of lab experiments one after another and compare them.

  python -m lab.sweep list                 # the groups and their variants
  python -m lab.sweep run stage1           # runs every variant not already in lab/runs/results.jsonl
  python -m lab.sweep report stage1        # comparison table (also written to lab/runs/stage1.md)

Each variant runs in its own process (python -m lab.train name=... tag=<group> ...); its console output goes to
lab/runs/<name>/stdout.log. Base runs with 3 seeds give the noise level: a difference smaller than ~2x the spread
of those is not a finding.
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "lab", "runs")

GROUPS = {
    # what each mechanism buys at ~13M params, 512 context, 3000 steps (~49M tokens)
    "stage1": [
        ("s1_base", []),
        ("s1_base_seed1", ["seed=1"]),
        ("s1_base_seed2", ["seed=2"]),
        ("s1_pkm", ["model.pkm_layers=3"]),
        ("s1_pkm2", ["model.pkm_layers=2,4"]),
        ("s1_swa", ["model.attn=swa", "model.window=128", "model.global_every=3"]),
        ("s1_bot", ["bot=true"]),
        ("s1_deeper", ["model.n_layers=10"]),
        ("s1_loop", ["model.loop=1-4", "model.loops=2"]),          # 10 layers of compute, 6 layers of weights
        ("s1_wider", ["model.dim=384", "model.n_heads=6", "model.n_kv_heads=2"]),
    ],
    # knowledge capacity: 60k closed-book facts (lab/tasks.py world); where should knowledge live?
    "knowledge": [
        ("kn_base", ["tasks=world,grounded", "task_frac=0.4"]),
        ("kn_pkm", ["tasks=world,grounded", "task_frac=0.4", "model.pkm_layers=3"]),
        ("kn_pkm2", ["tasks=world,grounded", "task_frac=0.4", "model.pkm_layers=1,4"]),
        ("kn_pkm_big", ["tasks=world,grounded", "task_frac=0.4", "model.pkm_layers=3", "model.pkm_keys=512"]),
        ("kn_deeper", ["tasks=world,grounded", "task_frac=0.4", "model.n_layers=10"]),
        ("kn_wider", ["tasks=world,grounded", "task_frac=0.4", "model.dim=384", "model.n_heads=6"]),
    ],
    # long context: 2048 tokens, recall measured at 512 / 1024 / 2048
    "longctx": [
        ("lc_base", ["model.context=2048", "micro_batch=4", "grad_accum=2"]),
        ("lc_swa", ["model.context=2048", "micro_batch=4", "grad_accum=2", "model.attn=swa", "model.window=256",
                    "model.global_every=3"]),
        ("lc_pkm", ["model.context=2048", "micro_batch=4", "grad_accum=2", "model.pkm_layers=3"]),
        ("lc_bot", ["model.context=2048", "micro_batch=4", "grad_accum=2", "bot=true"]),
    ],
}

COLS = [("bpb", "bpb", "{:.3f}"), ("recall@128", "rec128", "{:.2f}"), ("recall@256", "rec256", "{:.2f}"),
        ("recall@512", "rec512", "{:.2f}"), ("recall@1024", "rec1k", "{:.2f}"), ("recall@2048", "rec2k", "{:.2f}"),
        ("grounded_answerable", "ground", "{:.2f}"), ("grounded_says_unknown", "unknown", "{:.2f}"),
        ("multihop", "2hop", "{:.2f}"), ("arith", "arith", "{:.2f}"), ("world", "world", "{:.3f}")]


def results():
    path = os.path.join(RUNS, "results.jsonl")
    out = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            out[r["name"]] = r          # the latest run of a name wins
    return out


def run(group):
    done = results()
    for name, args in GROUPS[group]:
        if name in done:
            print(f"skip {name} (done)")
            continue
        os.makedirs(os.path.join(RUNS, name), exist_ok=True)
        cmd = [sys.executable, "-m", "lab.train", f"name={name}", f"tag={group}", *args]
        print(f"\n=== {name}: {' '.join(args) or '(baseline)'}", flush=True)
        t = time.time()
        with open(os.path.join(RUNS, name, "stdout.log"), "w") as log:
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                log.write(line)
                if line.startswith("["):
                    print(line.rstrip(), flush=True)
            p.wait()
        print(f"=== {name}: {'ok' if p.returncode == 0 else 'FAILED (see stdout.log)'} in {(time.time() - t) / 60:.1f} min")
    report(group)


def report(group):
    res = results()
    rows = [res[n] for n, _ in GROUPS[group] if n in res]
    if not rows:
        print("no results yet")
        return
    cols = [c for c in COLS if any(c[0] in r for r in rows)]
    head = ["run", "params (core+mem)", "MFLOP/tok"] + [c[1] for c in cols] + ["tok/s", "min"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        p = r["params"]
        cells = [r["name"], f"{p['core'] / 1e6:.1f}+{p['memory'] / 1e6:.1f}M", f"{r['flops_per_token'] / 1e6:.0f}"]
        cells += [c[2].format(r[c[0]]) if c[0] in r else "" for c in cols]
        cells += [f"{r['tokens_per_s'] / 1e3:.0f}k", f"{r['seconds'] / 60:.1f}"]
        lines.append("| " + " | ".join(cells) + " |")
    seeds = [r for r in rows if r["name"].startswith(GROUPS[group][0][0])]
    if len(seeds) > 1:
        import statistics as st
        noise = {c[1]: st.pstdev([s[c[0]] for s in seeds]) for c in cols if all(c[0] in s for s in seeds)}
        lines.append("\nnoise (spread of the base seeds): " + ", ".join(f"{k} ±{v:.3f}" for k, v in noise.items()))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(RUNS, f"{group}.md"), "w") as f:
        f.write(f"# {group}\n\n{text}\n")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        for g, vs in GROUPS.items():
            print(g)
            for n, a in vs:
                print(f"  {n:16s} {' '.join(a) or '(baseline)'}")
    elif cmd == "run":
        run(sys.argv[2])
    elif cmd == "report":
        report(sys.argv[2])
    else:
        raise SystemExit(__doc__)
