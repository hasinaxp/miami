"""
Pretraining data for pretrain.py: corpus -> tokenizer + token ids on disk -> (T+1)-token blocks.

TrainConfig.corpus is either
  cosmopedia:GB   GB gigabytes of HuggingFaceTB/cosmopedia text, e.g. cosmopedia:20
  path/to/x.txt   one text file, documents separated by <|EOS|> (research/get_cosmopedia.py builds these)

Prepare the data ahead of training (pretrain.py does the same on its own if the files are missing):
  python3 pretrain_data.py                                  # the TrainConfig defaults
  python3 pretrain_data.py corpus=cosmopedia:20 vocab_size=16384

cosmopedia:GB pipeline (each stage is cached on disk; delete its output to redo it):
  download   whole parquet files -> datasets/cosmopedia/<subset>/ (same layout as research/get_cosmopedia.py,
             so files are shared). Each subset gets a share of GB in proportion to its size on the Hub, so the
             mix matches the full dataset. One download thread per subset.
  tokenizer  trained on tok_corpus (default datasets/cosmo200.txt, built with research/get_cosmopedia.py 200)
             -> datasets/tokenizer{V}k_{name}.json
  encode     every parquet file in its own process, one per CPU -> datasets/cosmo{GB}g.tok{V}k/
             train.u16, val.u16 (uint16 ids, each document followed by <|EOS|>) and meta.json.
             Every VAL_EVERY-th document goes to val, so val is a random sample of documents from every subset.
  load       np.memmap of the .u16 files. Batches are gathered from it, so nothing large is held in RAM.
"""
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from array import array
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from tqdm import tqdm

from tokenizer import Tokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "datasets")
REPO = "HuggingFaceTB/cosmopedia"
RAW = os.path.join(DATA, "cosmopedia")
EOS = "<|EOS|>"
VAL_EVERY = 5000          # 1 document in 5000 is held out: ~1M val tokens per 20 GB


# ------------------------------------------------------------------ naming
def is_cosmopedia(corpus):
    return corpus.startswith("cosmopedia:")


def corpus_name(corpus):
    if is_cosmopedia(corpus):
        return f"cosmo{float(corpus.split(':', 1)[1]):g}g"
    return os.path.splitext(os.path.basename(corpus))[0]


def data_paths(tc):
    """(tokenizer json, token ids): a .u16 file for a text corpus, a directory for cosmopedia:GB."""
    k = tc.vocab_size // 1024
    tok_name = corpus_name(tc.tok_corpus or tc.corpus)
    tokens = f"{corpus_name(tc.corpus)}.tok{k}k" + ("" if is_cosmopedia(tc.corpus) else ".u16")
    return os.path.join(DATA, f"tokenizer{k}k_{tok_name}.json"), os.path.join(DATA, tokens)


# ------------------------------------------------------------------ tokenizer
def get_tokenizer(tc):
    tok_file, _ = data_paths(tc)
    tok = Tokenizer(vocab_size=tc.vocab_size, do_reflow=tc.reflow)
    if os.path.exists(tok_file):
        tok.load(tok_file)
    else:
        src = tc.tok_corpus or tc.corpus
        assert not is_cosmopedia(src), "set tok_corpus to a text file (e.g. datasets/cosmo200.txt)"
        if not os.path.exists(src) and os.path.basename(src).startswith("cosmo") and src.endswith(".txt"):
            mb = os.path.basename(src)[len("cosmo"):-len(".txt")]
            print(f"building {src} (research/get_cosmopedia.py {mb}) ...")
            subprocess.run([sys.executable, os.path.join(ROOT, "research", "get_cosmopedia.py"), mb], check=True)
        print(f"training tokenizer ({tc.vocab_size}) on {src} ...")
        t0 = time.time()
        tok.train_from_file(src)
        tok.save(tok_file)
        print(f"  saved {tok_file} ({time.time() - t0:.0f}s)")
    assert tok.vocab_size <= tc.vocab_size, f"tokenizer has {tok.vocab_size} ids, model only {tc.vocab_size}"
    assert tok.encode(EOS) == [eos_id(tok)], "tokenizer writes a different <|EOS|> id than the model masks on"
    return tok


def eos_id(tok):
    return tok.to_ext[tok.special_tokens[EOS]]


# ------------------------------------------------------------------ blocks
class Blocks:
    """(T+1)-token blocks at stride T over a 1-D uint16 array (in RAM or a memmap): neighbours share one
    boundary token, so every token is a target exactly once. Indexing with an int, slice, list, numpy array
    or tensor of block numbers gives an int64 tensor (B, T+1)."""

    def __init__(self, tokens, T, first=0, n=None):
        self.tokens, self.T, self.first = tokens, T, first
        self.n = (len(tokens) - 1) // T - first if n is None else n
        self._ar = np.arange(T + 1)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            idx = np.arange(*idx.indices(self.n))
        elif torch.is_tensor(idx):
            idx = idx.numpy()
        idx = np.atleast_1d(np.asarray(idx, dtype=np.int64))
        rows = self.tokens[(self.first + idx)[:, None] * self.T + self._ar]
        return torch.from_numpy(rows.astype(np.int64))


# ------------------------------------------------------------------ cosmopedia: download
def _hf_token():
    """HF_TOKEN, else the token `hf auth login` saved (~/.cache/huggingface/token). Optional: it only
    raises the Hub's rate limits."""
    try:
        from huggingface_hub import get_token
        return get_token()
    except ImportError:
        return os.environ.get("HF_TOKEN")


def _get(url):
    headers = {"User-Agent": "dataset-fetch"}
    if token := _hf_token():
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def _download(path, size, tries=5):
    """whole parquet file -> datasets/cosmopedia/<subset>/<file>; skipped if already complete."""
    dst = os.path.join(RAW, *path.split("/")[1:])
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for attempt in range(tries):
        try:
            with _get(f"https://huggingface.co/datasets/{REPO}/resolve/main/{path}") as r, \
                    open(dst + ".part", "wb") as f:
                shutil.copyfileobj(r, f, 1 << 22)
            if os.path.getsize(dst + ".part") == size:
                os.replace(dst + ".part", dst)
                return dst
            err = "incomplete"
        except OSError as e:
            err = e
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{path}: download failed ({err})")


def _text_bytes(local):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    return pc.sum(pc.binary_length(pq.read_table(local, columns=["text"]).column("text"))).as_py()


def download_cosmopedia(total_bytes):
    """-> [(local parquet, text bytes to take from it)], in a fixed order (by subset, then file)."""
    files = json.load(_get(f"https://huggingface.co/api/datasets/{REPO}/tree/main/data?recursive=true"))
    shards = {}
    for f in files:
        if f["type"] == "file" and f["path"].endswith(".parquet"):
            shards.setdefault(f["path"].split("/")[1], []).append((f["path"], f["size"]))
    sizes = {k: sum(s for _, s in v) for k, v in shards.items()}
    total_hub = sum(sizes.values())
    bar = tqdm(total=total_bytes, unit="B", unit_scale=True, desc="download (text bytes)")

    def subset(sub):
        quota, got, plan = total_bytes * sizes[sub] / total_hub, 0, []
        for path, size in sorted(shards[sub]):
            if got >= quota:
                break
            local = _download(path, size)
            n = min(_text_bytes(local), quota - got)
            plan.append((local, int(n)))
            got += n
            bar.update(int(n))
        return plan

    with ThreadPoolExecutor(len(shards)) as ex:
        plans = dict(zip(sorted(shards), ex.map(subset, sorted(shards))))
    bar.close()
    return [p for sub in sorted(plans) for p in plans[sub]]


# ------------------------------------------------------------------ cosmopedia: encode
_tok = None
CACHE_MAX = 500_000        # tokenizer word-cache entries per worker before it is emptied
WORKER_GB = 3              # memory budget per encode worker


def _n_workers(n_jobs):
    """CPUs this process may use (not the host's count), and no more workers than the memory limit
    (cgroup, else physical RAM) fits at WORKER_GB each, leaving room for the parent."""
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    try:
        with open("/sys/fs/cgroup/memory.max") as f:
            mem = int(f.read().strip())
    except (OSError, ValueError):            # no cgroup v2 limit ("max") or not Linux
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    by_mem = max(1, int(mem / 2**30 * 0.75) // WORKER_GB)
    return max(1, min(n_jobs, cpus, by_mem))


def _init_worker(tok_file, vocab_size):
    global _tok
    _tok = Tokenizer(vocab_size=vocab_size)
    _tok.load(tok_file)


def _encode_file(job):
    """one parquet file -> parts/<i>.train.u16, parts/<i>.val.u16, parts/<i>.json. Takes documents in file
    order until max_bytes of text. Memory stays flat: ids go to disk after every row group and the
    tokenizer's word caches are emptied when they grow past CACHE_MAX entries."""
    import pyarrow.parquet as pq
    i, src, max_bytes, parts = job
    stem = os.path.join(parts, f"{i:05d}")
    if os.path.exists(stem + ".json"):
        with open(stem + ".json") as f:
            return json.load(f)
    out = {s: open(stem + f".{s}.u16", "wb") for s in ("train", "val")}
    ntok = {"train": 0, "val": 0}
    nbytes = {"train": 0, "val": 0}
    ndocs, used = 0, 0
    pf = pq.ParquetFile(src)
    for g in range(pf.num_row_groups):
        ids = {"train": array("H"), "val": array("H")}
        for t in pf.read_row_group(g, columns=["text"]).column("text").to_pylist():
            t = (t or "").strip().replace(EOS, " ")
            if not t:
                continue
            split = "val" if ndocs % VAL_EVERY == VAL_EVERY - 1 else "train"
            ids[split].extend(_tok.encode(t + EOS))
            b = len(t.encode("utf-8"))
            nbytes[split] += b + len(EOS)
            ndocs += 1
            used += b
            if used >= max_bytes:
                break
        for s, a in ids.items():
            a.tofile(out[s])
            ntok[s] += len(a)
        if len(_tok._cache1) > CACHE_MAX:
            _tok._cache1.clear()
        if used >= max_bytes:
            break
    for f in out.values():
        f.close()
    meta = {"src": src, "docs": ndocs, "text_bytes": used,
            **{f"{s}_tokens": n for s, n in ntok.items()}, **{f"{s}_bytes": b for s, b in nbytes.items()}}
    with open(stem + ".json.part", "w") as f:
        json.dump(meta, f)
    os.replace(stem + ".json.part", stem + ".json")
    return meta


def build_cosmopedia(tc, out_dir):
    tok_file, _ = data_paths(tc)
    total = int(float(tc.corpus.split(":", 1)[1]) * 1e9)
    plan = download_cosmopedia(total)
    parts = os.path.join(out_dir, "parts")
    os.makedirs(parts, exist_ok=True)
    jobs = [(i, src, n, parts) for i, (src, n) in enumerate(plan)]
    workers = _n_workers(len(jobs))
    print(f"encoding {len(jobs)} parquet files ({total / 1e9:g} GB of text) with {workers} processes ...")
    t0 = time.time()
    metas = [None] * len(jobs)
    # spawn, not fork: safe even when called from a process that already uses torch/CUDA.
    # maxtasksperchild=1: a fresh worker per file, so nothing accumulates across files.
    # Biggest files first, so the last few running are small ones.
    jobs.sort(key=lambda j: -j[2])
    with mp.get_context("spawn").Pool(workers, _init_worker, (tok_file, tc.vocab_size), maxtasksperchild=1) as pool, \
            tqdm(total=sum(n for _, _, n, _ in jobs), unit="B", unit_scale=True, desc="encode") as bar:
        for m in pool.imap_unordered(_encode_file, jobs):
            i, _, n, _ = next(j for j in jobs if j[1] == m["src"])
            metas[i] = m
            bar.update(n)
    # concatenate in plan order, so the result does not depend on which worker finished first
    for split in ("train", "val"):
        with open(os.path.join(out_dir, f"{split}.u16.part"), "wb") as out:
            for i in range(len(jobs)):
                with open(os.path.join(parts, f"{i:05d}.{split}.u16"), "rb") as f:
                    shutil.copyfileobj(f, out, 1 << 24)
        os.replace(os.path.join(out_dir, f"{split}.u16.part"), os.path.join(out_dir, f"{split}.u16"))
    meta = {k: sum(m[k] for m in metas) for k in ("docs", "text_bytes", "train_tokens", "val_tokens",
                                                     "train_bytes", "val_bytes")}
    meta.update(corpus=tc.corpus, tokenizer=tok_file, files=len(jobs), seconds=round(time.time() - t0))
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    shutil.rmtree(parts)
    print(f"  {meta['train_tokens']:,} train / {meta['val_tokens']:,} val tokens from {meta['docs']:,} docs "
          f"in {meta['seconds']}s -> {out_dir}")


# ------------------------------------------------------------------ text file corpus (the old setup)
def get_text_tokens(tc, tok):
    _, tokens_file = data_paths(tc)
    if not os.path.exists(tokens_file):
        print(f"encoding {tc.corpus} ...")
        t0 = time.time()
        with open(tc.corpus, "r", encoding="utf-8", errors="ignore") as f:
            ids = tok.encode(f.read())
        assert max(ids) < 2**16
        np.array(ids, dtype=np.uint16).tofile(tokens_file)
        print(f"  {len(ids):,} tokens in {time.time() - t0:.0f}s")
    return np.fromfile(tokens_file, dtype=np.uint16)


# ------------------------------------------------------------------ entry point
def load(tc, T):
    """-> dict(tok, tok_file, train: Blocks, val: Blocks, bytes_per_token)."""
    tok = get_tokenizer(tc)
    tok_file, tokens_path = data_paths(tc)
    if is_cosmopedia(tc.corpus):
        if not os.path.exists(os.path.join(tokens_path, "meta.json")):
            build_cosmopedia(tc, tokens_path)
        with open(os.path.join(tokens_path, "meta.json")) as f:
            meta = json.load(f)
        mm = lambda s: np.memmap(os.path.join(tokens_path, f"{s}.u16"), dtype=np.uint16, mode="r")
        train, val = Blocks(mm("train"), T), Blocks(mm("val"), T)
        bytes_per_token = meta["val_bytes"] / meta["val_tokens"]   # what val loss is scored on
    else:
        tokens = get_text_tokens(tc, tok)
        bytes_per_token = os.path.getsize(tc.corpus) / len(tokens)
        n = (len(tokens) - 1) // T
        n_val = max(1, int(n * tc.val_frac))                         # tail of the corpus
        train, val = Blocks(tokens, T, 0, n - n_val), Blocks(tokens, T, n - n_val, n_val)
    return {"tok": tok, "tok_file": tok_file, "train": train, "val": val, "bytes_per_token": bytes_per_token}


if __name__ == "__main__":
    from model import Config
    from pretrain import parse_overrides
    tc, cfg = parse_overrides(sys.argv[1:])
    d = load(tc, cfg.context)
    print(f"{tc.corpus}: {len(d['train']):,} train / {len(d['val']):,} val blocks of {cfg.context + 1} tokens, "
          f"{d['bytes_per_token']:.2f} bytes/token, tokenizer {d['tok_file']}")
