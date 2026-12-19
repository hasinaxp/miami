"""
Build datasets/cosmo200.txt: ~200 MB of HuggingFaceTB/cosmopedia text (LLM-written textbooks, stories, blog posts).

  python3 research/get_cosmopedia.py [TOTAL_MB]

Each subset gets a share of TOTAL_MB in proportion to its size on the Hub, so the mix matches the full
dataset. Whole parquet files are downloaded and kept in datasets/cosmopedia/<subset>/ (re-runs reuse them);
only as many files per subset as its share needs (one each at 200 MB).
Documents are shuffled across subsets and written as  doc<|EOS|>doc<|EOS|>...  so the tail that
pretrain.py holds out for validation is a random sample of documents.
"""
import json
import os
import random
import sys
import urllib.request

import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "HuggingFaceTB/cosmopedia"
TOTAL = int(float(sys.argv[1] if len(sys.argv) > 1 else 200) * 1e6)
RAW = os.path.join(ROOT, "datasets", "cosmopedia")
OUT = os.path.join(ROOT, "datasets", f"cosmo{TOTAL // 10**6}.txt")
EOS = "<|EOS|>"
SEED = 0


def get(url, headers=None):
    req = urllib.request.Request(url, headers={"User-Agent": "dataset-fetch", **(headers or {})})
    return urllib.request.urlopen(req, timeout=60)


def download(path, size):
    """whole parquet file -> datasets/cosmopedia/<subset>/<file> (kept; skipped if already complete)."""
    dst = os.path.join(RAW, *path.split("/")[1:])
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        return dst, 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with get(f"https://huggingface.co/datasets/{REPO}/resolve/main/{path}") as r, open(dst + ".part", "wb") as f:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
    assert os.path.getsize(dst + ".part") == size, f"{path}: incomplete download"
    os.replace(dst + ".part", dst)
    return dst, size


def main():
    files = json.load(get(f"https://huggingface.co/api/datasets/{REPO}/tree/main/data?recursive=true"))
    shards = {}
    for f in files:
        if f["type"] == "file" and f["path"].endswith(".parquet"):
            shards.setdefault(f["path"].split("/")[1], []).append((f["path"], f["size"]))
    sizes = {k: sum(s for _, s in v) for k, v in shards.items()}
    rng = random.Random(SEED)

    docs, downloaded = [], 0
    for sub in sorted(shards, key=sizes.get, reverse=True):
        quota = TOTAL * sizes[sub] / sum(sizes.values())
        got = 0
        for path, size in sorted(shards[sub]):
            local, n = download(path, size)
            downloaded += n
            pf = pq.ParquetFile(local)
            groups = list(range(pf.num_row_groups))
            rng.shuffle(groups)
            for g in groups:
                for t in pf.read_row_group(g, columns=["text"]).column("text").to_pylist():
                    t = (t or "").strip().replace(EOS, " ")
                    if t and got < quota:
                        docs.append(t)
                        got += len(t.encode("utf-8"))
                if got >= quota:
                    break
            if got >= quota:
                break
        print(f"{sub:16s} {got / 1e6:7.1f} MB text ({100 * sizes[sub] / sum(sizes.values()):4.1f}% share)", flush=True)

    rng.shuffle(docs)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(EOS.join(docs) + EOS)
    print(f"{len(docs):,} docs -> {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB), downloaded {downloaded / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
