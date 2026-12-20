"""
Data for train_single_chat.py: single-turn (question, answer) pairs, tokenized and cached.

  python3 chat_data.py            # same as: python3 train_single_chat.py prep

sources (all permissively licensed):
  smol-smoltalk   HuggingFaceTB/smol-smoltalk (Apache-2.0)  the base mix, all of it: ~460k, built for ~135M models
  extras, only questions that match one of TOPICS, deduplicated against the base and each other:
    smoltalk      HuggingFaceTB/smoltalk "all" (Apache-2.0)    the larger parent of smol-smoltalk
    ultrachat     HuggingFaceH4/ultrachat_200k (MIT)           strong on society / ethics / economics / talk
    codefeedback  m-a-p/CodeFeedback-Filtered-Instruction (Apache-2.0)   code, tagged by language
    magicoder     ise-uiuc/Magicoder-OSS-Instruct-75K (MIT)    code, tagged by language
  From each conversation only the first exchange is used; a system prompt is folded into the question.
  extra_cap caps the extras per topic (python is already ~15% of the base, so it gets fewer).
splits in the cache: train | val (smol-smoltalk test) | tval (held-out extras, per topic, for per-topic val loss)
"""
import json
import os
import re
import shutil
import sys
import time

import numpy as np
from tqdm import tqdm

from pretrain_data import DATA, _get
from tokenizer import Tokenizer

RAW = os.path.join(DATA, "chat")
VERSION = 2
SPECIALS = ("<|BOS|>", "<|EOS|>", "<|PAD|>", "<|UNK|>", "<|USER|>", "<|ASSISTANT|>")

# topic -> regex on the question. Order = priority when a question matches several (rarest first).
TOPICS = {
    "c": (r"(?<![\w+#])C(?![\w+#])(?= (?:language|programs?|programming|code|functions?|compiler|standard|"
          r"library|implementation|struct))|\b(?:in|using|write|written in|implement in) C\b(?![+#])|"
          r"#include\s*<std|\bmalloc\(|\bprintf\(|\bpointer arithmetic\b|\bsegmentation fault\b|\bgcc\b"),
    "linux": (r"(?i)\b(?:linux|ubuntu|debian|fedora|centos|arch linux|bash|zsh|shell scripts?|command[- ]line|"
              r"terminal|chmod|chown|grep|sed|awk|systemd|systemctl|crontab|cron job|ssh|sudo|apt-get|apt install|"
              r"yum|kernel|file permissions|unix|posix|/etc/|/usr/|/var/)\b"),
    "ethics": (r"(?i)\b(?:moral|morals|morality|immoral|morally|ethic|ethics|ethical|unethical|right or wrong|"
                 r"virtue|utilitarian\w*|deontolog\w*|kant\w*|dilemma|trolley problem|is it wrong|is it okay to|"
                 r"justice|fairness|integrity|honesty)\b"),
    "economics": (r"(?i)\b(?:econom\w*|inflation|deflation|gdp|recession|supply and demand|interest rates?|"
                  r"monetary policy|fiscal policy|central bank|tariffs?|unemployment|opportunity cost|"
                  r"elasticity|microeconomics|macroeconomics|stock market|market equilibrium|taxation|"
                  r"trade deficit|capitalism|socialism|keynes\w*|scarcity|comparative advantage|monopoly)\b"),
    "talk": (r"(?i)^\W*(?:hi|hello|hey|good (?:morning|afternoon|evening))\b|\bhow are you\b|"
             r"\bwhat do you think\b|\bany (?:advice|tips|suggestions)\b|\b(?:can|could) you recommend\b|"
             r"\bi(?:'m| am)? (?:feel|feeling)\b|\bfavou?rite\b|\bhow (?:can|do|should) i (?:improve|deal|cope|"
             r"stay|become|make|get better|start|stop|handle|talk|find)\b|\bshould i\b|\bwhat would you\b|"
             r"\btell me (?:a joke|about yourself)\b|\bwho are you\b|\bi need (?:help|advice)\b"),
    "python": r"(?i)\b(?:python|pandas|numpy|django|flask|pytest|pip install|list comprehension|jupyter)\b|\bdef \w+\(|\.py\b",
    "computing": (r"(?i)\b(?:computers?|cpu|gpu|ram|operating systems?|algorithms?|data structures?|linked lists?|"
                  r"binary (?:search|tree)|recursion|recursive|big[- ]o|time complexity|git|github|sql|database|"
                  r"javascript|typescript|html|css|java|rust|golang|c\+\+|c#|compiler|debug\w*|api|http|tcp|"
                  r"ip address|network\w*|router|software|programming|programmer|coding|source code|code|"
                  r"variables?|loops?|arrays?|hash ?(?:map|table)|regex|json|docker|virtual machine|file system|"
                  r"bits?|bytes?|binary|memory|cache|threads?|process(?:es)?|server|browser|install\w*)\b"),
}
TOPIC_NAMES = list(TOPICS)
RX = {k: re.compile(v) for k, v in TOPICS.items()}
LANG_TOPIC = {"c": "c", "shell": "linux", "bash": "linux", "sh": "linux", "python": "python"}

BASE = ("smol-smoltalk", "HuggingFaceTB/smol-smoltalk")
EXTRAS = [  # name, repo, file prefix, kind
    ("smoltalk", "HuggingFaceTB/smoltalk", "data/all/train-", "messages"),
    ("ultrachat", "HuggingFaceH4/ultrachat_200k", "data/train_sft-", "messages"),
    ("codefeedback", "m-a-p/CodeFeedback-Filtered-Instruction", "CodeFeedback-Filtered-Instruction.jsonl",
     "jsonl:query:answer:lang"),
    ("magicoder", "ise-uiuc/Magicoder-OSS-Instruct-75K", "data-oss_instruct-decontaminated.jsonl",
     "jsonl:problem:solution:lang"),
]
EXTRA_CAP = {"c": 40000, "linux": 40000, "ethics": 40000, "economics": 40000, "python": 15000,
             "talk": 40000, "computing": 60000}
TALK_SOURCES = {"everyday-conversations"}   # counted as talk whatever they say
TVAL_PER_TOPIC = 300


def topic_mask(question, lang=None, source=None):
    m = 1 << TOPIC_NAMES.index("talk") if source in TALK_SOURCES else 0
    for b, (k, r) in enumerate(RX.items()):
        if r.search(question):
            m |= 1 << b
    if lang and LANG_TOPIC.get(lang.lower()) in TOPICS:
        m |= 1 << TOPIC_NAMES.index(LANG_TOPIC[lang.lower()])
    if lang and m == 0:                       # any other programming language: general coding
        m |= 1 << TOPIC_NAMES.index("computing")
    return m


def primary(mask):
    return next((b for b in range(len(TOPIC_NAMES)) if mask >> b & 1), None)


# ------------------------------------------------------------------------------------------ download
def _files(repo, prefix):
    tree = json.load(_get(f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"))
    return [(f["path"], f["size"]) for f in tree if f["type"] == "file" and f["path"].startswith(prefix)
            and f["path"].endswith((".parquet", ".jsonl"))]


def fetch(name, repo, prefix):
    out = []
    for path, size in sorted(_files(repo, prefix)):
        dst = os.path.join(RAW, name, os.path.basename(path))
        if not (os.path.exists(dst) and os.path.getsize(dst) == size):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            print(f"downloading {repo}/{path} ({size / 2**20:.0f} MB)")
            for attempt in range(5):
                try:
                    with _get(f"https://huggingface.co/datasets/{repo}/resolve/main/{path}") as r, \
                            open(dst + ".part", "wb") as f:
                        shutil.copyfileobj(r, f, 1 << 22)
                    if os.path.getsize(dst + ".part") == size:
                        break
                except OSError as e:
                    print(f"  retry ({e})")
                time.sleep(2 ** attempt)
            else:
                raise SystemExit(f"{repo}/{path}: download failed")
            os.replace(dst + ".part", dst)
        out.append(dst)
    return out


# ------------------------------------------------------------------------------------------ reading
def first_exchange(messages):
    """-> (question with any system prompt folded in, answer), or None."""
    system, user = None, None
    for m in messages:
        if m["role"] == "system" and user is None:
            system = m["content"]
        elif m["role"] == "user" and user is None:
            user = m["content"]
        elif m["role"] == "assistant" and user is not None:
            if system and system.strip():
                user = system.strip() + "\n\n" + user
            return user, m["content"]
        else:
            return None
    return None


def read(path, kind):
    """yields (question, answer, lang or None, source subset or None)"""
    if kind == "messages":
        import pyarrow.parquet as pq
        f = pq.ParquetFile(path)
        cols = ["messages"] + (["source"] if "source" in f.schema_arrow.names else [])
        for batch in f.iter_batches(batch_size=5000, columns=cols):
            srcs = batch.column(1).to_pylist() if len(cols) > 1 else [None] * batch.num_rows
            for msgs, src in zip(batch.column(0).to_pylist(), srcs):
                ex = first_exchange(msgs or [])
                if ex:
                    yield ex[0], ex[1], None, src
    else:
        _, q, a, lang = kind.split(":")
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r.get(q) and r.get(a):
                    yield r[q], r[a], r.get(lang), None


def key(question):
    return re.sub(r"\s+", " ", question.lower()).strip()[:400]


# ------------------------------------------------------------------------------------------ tokenize
def _clean(text):
    for s in SPECIALS:                       # literal special-token text must not become a special id
        text = text.replace(s, s.replace("|", "| "))
    return text.strip()


_tok = None


def _init_worker(tok_path, vocab):
    global _tok
    _tok = Tokenizer(vocab_size=vocab)
    _tok.load(tok_path)


def _encode_rows(rows):
    """rows: [(question, answer, ...)] -> [(ids uint16, prompt_len)]"""
    out = []
    asst = _tok.special_tokens["<|ASSISTANT|>"]
    for r in rows:
        ids = _tok.encode(f"<|USER|>{_clean(r[0])}<|ASSISTANT|>{_clean(r[1])}<|EOS|>", reflow_text=False)
        out.append((np.array(ids, dtype=np.uint16), ids.index(asst) + 1))
        if len(_tok._cache1) > 500_000:
            _tok._cache1.clear()
    return out


def cache_path(tok_path):
    name = os.path.splitext(os.path.basename(tok_path))[0]
    return os.path.join(RAW, f"single_turn_v{VERSION}.{name}.npz")


def prep(tok_path, vocab=16384):
    """download + select + tokenize -> {RAW}/single_turn_v2.<tokenizer>.npz (skipped when it exists)."""
    path = cache_path(tok_path)
    if os.path.exists(path):
        return path
    import multiprocessing as mp

    # base: everything; its questions are the dedup set for the extras
    rows = {"train": [], "val": [], "tval": []}
    seen = set()
    for split, pref in (("train", "data/train-"), ("val", "data/test-")):
        for p in fetch(BASE[0], BASE[1], pref):
            for q, a, _, src in read(p, "messages"):
                if q.strip() and a.strip():
                    rows[split].append((q, a, BASE[0], topic_mask(q, source=src)))
                    seen.add(key(q))
    # extras: on-topic only, deduplicated, capped per primary topic
    pools = {t: [] for t in TOPIC_NAMES}
    for name, repo, pref, kind in EXTRAS:
        n0 = sum(map(len, pools.values()))
        for p in fetch(name, repo, pref):
            for q, a, lang, src in tqdm(read(p, kind), desc=f"scan {name}/{os.path.basename(p)}", unit=" ex",
                                   mininterval=5):
                if not (q.strip() and a.strip()):
                    continue
                m = topic_mask(q, lang, src)
                k = key(q)
                if m == 0 or k in seen:
                    continue
                seen.add(k)
                pools[TOPIC_NAMES[primary(m)]].append((q, a, name, m))
        print(f"  {name}: {sum(map(len, pools.values())) - n0:,} new on-topic examples")
    rng = np.random.default_rng(0)
    for t, pool in pools.items():
        order = rng.permutation(len(pool))
        n_val = min(TVAL_PER_TOPIC, len(pool) // 10)
        rows["tval"] += [pool[i] for i in order[:n_val]]
        rows["train"] += [pool[i] for i in order[n_val:n_val + EXTRA_CAP[t]]]
        print(f"  extra {t:10s}: {len(pool):7,} found, {min(len(pool) - n_val, EXTRA_CAP[t]):7,} to train, "
              f"{n_val} held out")

    arrays = {"topic_names": np.array(TOPIC_NAMES), "tokenizer": np.array(os.path.abspath(tok_path))}
    workers = max(1, min(10, len(os.sched_getaffinity(0)) - 2))   # leave cores for a run in progress
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(tok_path, vocab)) as pool:
        for split, rs in rows.items():
            chunks = [rs[i:i + 500] for i in range(0, len(rs), 500)]
            enc = []
            for part in tqdm(pool.imap(_encode_rows, chunks), total=len(chunks), desc=f"tokenize {split}"):
                enc.extend(part)
            lens = np.array([len(e[0]) for e in enc], dtype=np.int64)
            sources = sorted({r[2] for r in rs})
            arrays[f"{split}_tokens"] = np.concatenate([e[0] for e in enc])
            arrays[f"{split}_offsets"] = np.concatenate([[0], np.cumsum(lens)])
            arrays[f"{split}_plen"] = np.array([e[1] for e in enc], dtype=np.int32)
            arrays[f"{split}_source"] = np.array([sources.index(r[2]) for r in rs], dtype=np.int16)
            arrays[f"{split}_sources"] = np.array(sources)
            arrays[f"{split}_topics"] = np.array([r[3] for r in rs], dtype=np.uint8)
            print(f"{split}: {len(rs):,} examples, {lens.sum():,} tokens, median {int(np.median(lens))}, "
                  f"{(lens <= 1024).mean():.1%} fit in 1024")
    np.savez(path + ".tmp.npz", **arrays)
    os.replace(path + ".tmp.npz", path)
    print(f"saved {path}")
    report(path)
    return path


def report(path):
    d = np.load(path)
    names = list(d["topic_names"])
    n = len(d["train_topics"])
    print("train examples per topic (an example can have several):")
    for b, t in enumerate(names):
        k = int((d["train_topics"] >> b & 1).sum())
        print(f"  {t:10s} {k:8,} ({k / n:.1%})")


if __name__ == "__main__":
    tok = sys.argv[1] if len(sys.argv) > 1 else "datasets/tokenizer16k_cosmo200.json"
    prep(tok)
