"""
Synthetic probes for the lab, generated directly as token ids (no tokenizer at run time). Every fact is random per
example, so nothing can be memorized from training: the answer is only in the context (or, for "unknown", nowhere).

  recall     long-range lookup: a list of "name city," pairs, then "name: ?" queries   -> memory / long context
  grounded   facts about a few people, then questions; 30% ask what the text never says -> must answer "unknown"
  multihop   "the friend of A is B. B lives in C." -> "where does the friend of A live?" -> two lookups chained
  arith      multi-digit addition, digits as separate tokens                            -> carrying = small algorithm

An example = (tokens, spans): spans are (start, end, tag) over answer tokens; training loss and scoring use only
those. Examples are packed into blocks separated by <|EOS|>; the model's document mask keeps them apart.
"""
import random

import numpy as np
import torch

NAMES = """anna mark john mary paul lisa peter sarah james emma david laura michael kate robert alice tom jane
chris susan steve linda frank helen george nancy henry ruth jack carol sam diana ben grace leo nina oscar rose
victor wendy adam bella carl dora eric fiona hugo iris ivan julia kevin lucy martin nora oliver paula ray sofia
tony uma walter zoe brian claire daniel ella felix hannah isaac jason karen liam maya noah olga ryan sara tina
""".split()
CITIES = """paris london rome berlin madrid tokyo delhi cairo lima oslo vienna prague dublin lisbon athens moscow
boston chicago denver dallas miami seattle toronto sydney mumbai beijing seoul bangkok nairobi lagos dubai
istanbul warsaw budapest geneva zurich munich milan naples venice florence amsterdam brussels stockholm helsinki
""".split()
JOBS = """teacher doctor farmer baker pilot nurse lawyer singer painter writer driver cook builder dancer
engineer soldier sailor student banker artist actor judge miner tailor potter barber poet chef""".split()
FOODS = """bread rice apples cheese fish soup pasta beans cake eggs honey milk oranges potatoes chicken
noodles carrots grapes nuts pizza salad tea coffee chocolate""".split()


class Vocab:
    def __init__(self, tok):
        self.tok = tok
        one = lambda ws: sorted({ids[0] for w in ws if len(ids := tok.encode(w, reflow_text=False)) == 1})
        self.names, self.cities, self.jobs, self.foods = one(NAMES), one(CITIES), one(JOBS), one(FOODS)
        self.digits = tok.encode("0 1 2 3 4 5 6 7 8 9", reflow_text=False)
        assert len(self.digits) == 10, self.digits
        self.eos = tok.special_tokens["<|EOS|>"]
        self.pad = tok.special_tokens["<|PAD|>"]
        self._f = {}

    def f(self, text):
        if text not in self._f:
            self._f[text] = self.tok.encode(text, reflow_text=False)
        return self._f[text]


# ------------------------------------------------------------------------------------------------- tasks
def recall(V, rng, length, n_queries=8):
    """two-name keys -> a city, filling ~`length` tokens, then queries. tag = tokens between the pair and its query."""
    head, mid = V.f("memorize the list:"), V.f("now recall:")
    per_pair, per_q = 3 + len(V.f(",")), 3 + len(V.f(":")) + len(V.f(";"))
    n_pairs = max(2, (length - len(head) - len(mid) - n_queries * per_q) // per_pair)
    keys = set()
    while len(keys) < n_pairs:
        keys.add((rng.choice(V.names), rng.choice(V.names)))
    keys = list(keys)
    rng.shuffle(keys)
    vals = {k: rng.choice(V.cities) for k in keys}
    toks, pos = list(head), {}
    for k in keys:
        pos[k] = len(toks)
        toks += [*k, vals[k]] + V.f(",")
    toks += mid
    spans = []
    for k in rng.sample(keys, min(n_queries, n_pairs)):
        toks += [*k] + V.f(":")
        spans.append((len(toks), len(toks) + 1, len(toks) - pos[k]))
        toks += [vals[k]] + V.f(";")
    return toks, spans


ATTRS = (("city", "lives in", "where does {} live?"),
         ("job", "works as a", "what is the job of {}?"),
         ("food", "likes to eat", "what does {} like to eat?"))


def grounded(V, rng, n_people=None, n_q=3, p_unknown=0.3):
    """tag = "answerable" or "unknown"."""
    n_people = n_people or rng.randint(2, 5)
    people = rng.sample(V.names, n_people + 1)
    stranger, people = people[-1], people[:-1]
    pools = {"city": V.cities, "job": V.jobs, "food": V.foods}
    facts, known = [], {}
    for p in people:
        for a, verb, _ in rng.sample(ATTRS, rng.randint(1, 3)):
            known[(p, a)] = rng.choice(pools[a])
            facts.append([p] + V.f(verb) + [known[(p, a)]] + V.f("."))
    rng.shuffle(facts)
    toks = V.f("text:") + [t for fct in facts for t in fct]
    spans = []
    for _ in range(n_q):
        a, _, q = rng.choice(ATTRS)
        if rng.random() < p_unknown:          # an attribute the text never gives, or a person it never mentions
            p = rng.choice([x for x in people if (x, a) not in known] or [stranger])
            ans, tag = V.f("unknown"), "unknown"
        else:
            p = rng.choice([x for x in people if (x, a) in known] or people)
            if (p, a) not in known:
                continue
            ans, tag = [known[(p, a)]], "answerable"
        pre, post = q.split("{}")
        toks += V.f("question: " + pre.strip()) + [p] + V.f(post.strip() + " answer:")
        spans.append((len(toks), len(toks) + len(ans), tag))
        toks += ans + V.f(".")
    return toks, spans


def multihop(V, rng, n_people=None, n_q=2):
    n_people = n_people or rng.randint(3, 6)
    people = rng.sample(V.names, n_people)
    friend = {p: rng.choice([q for q in people if q != p]) for p in people}
    city = {p: rng.choice(V.cities) for p in people}
    facts = [V.f("the friend of") + [p] + V.f("is") + [friend[p]] + V.f(".") for p in people]
    facts += [[p] + V.f("lives in") + [city[p]] + V.f(".") for p in people]
    rng.shuffle(facts)
    toks = V.f("text:") + [t for fct in facts for t in fct]
    spans = []
    for p in rng.sample(people, min(n_q, n_people)):
        toks += V.f("question: where does the friend of") + [p] + V.f("live? answer:")
        spans.append((len(toks), len(toks) + 1, "2-hop"))
        toks += [city[friend[p]]] + V.f(".")
    return toks, spans


def arith(V, rng, max_digits=4, n_q=4):
    """tag = number of digits of the larger operand."""
    d = V.digits
    num = lambda n: [d[int(c)] for c in str(n)]
    toks, spans = list(V.f("compute:")), []
    for _ in range(n_q):
        na, nb = rng.randint(1, max_digits), rng.randint(1, max_digits)
        a, b = rng.randrange(10 ** (na - 1), 10 ** na), rng.randrange(10 ** (nb - 1), 10 ** nb)
        toks += num(a) + V.f("+") + num(b) + V.f("=")
        ans = num(a + b)
        spans.append((len(toks), len(toks) + len(ans), f"{max(na, nb)}-digit"))
        toks += ans + V.f(";")
    return toks, spans


def world_of(V, n=20000, seed=777):
    """a fixed world: n people with 3-name keys, each with a city, a job and a food (3n facts)."""
    if getattr(V, "_world", None) is None:
        rng = random.Random(seed)
        keys = set()
        while len(keys) < n:
            keys.add((rng.choice(V.names), rng.choice(V.names), rng.choice(V.names)))
        keys = sorted(keys)
        rng.shuffle(keys)
        V._world = [(k, {"city": rng.choice(V.cities), "job": rng.choice(V.jobs), "food": rng.choice(V.foods)})
                    for k in keys]
    return V._world


def world(V, rng, n_facts=6, n_q=3, eval_mode=False):
    """closed-book knowledge. Training: fact statements (loss on the values) + questions about any world person.
    Eval (eval_mode): questions only, nothing in context -> the answer must be stored in the weights/memory."""
    W = world_of(V)
    toks, spans = [], []
    if not eval_mode:
        toks += V.f("facts:")
        for k, attrs in rng.sample(W, n_facts):
            a, verb, _ = rng.choice(ATTRS)
            toks += [*k] + V.f(verb)
            spans.append((len(toks), len(toks) + 1, "fact"))
            toks += [attrs[a]] + V.f(".")
    for k, attrs in rng.sample(W, n_q):
        a, _, q = rng.choice(ATTRS)
        pre, post = q.split("{}")
        toks += V.f("question: " + pre.strip()) + [*k] + V.f(post.strip() + " answer:")
        spans.append((len(toks), len(toks) + 1, "world"))
        toks += [attrs[a]] + V.f(".")
    return toks, spans


TASKS = {"recall": recall, "grounded": grounded, "multihop": multihop, "arith": arith, "world": world}


def make_example(V, name, rng, T):
    if name == "recall":
        return recall(V, rng, rng.randint(32, T - 2))
    return TASKS[name](V, rng)


# ------------------------------------------------------------------------------------------------- packing
def pack_block(V, examples, T):
    """examples [(toks, spans)] -> (block (T+1,) int64, lossmask (T+1,) bool, spans in block coordinates).
    block = <|EOS|> ex <|EOS|> ex ... padded with <|PAD|>. Caller makes sure they fit."""
    blk = np.full(T + 1, V.pad, dtype=np.int64)
    lm = np.zeros(T + 1, dtype=bool)
    spans, pos = [], 0
    for toks, sp in examples:
        blk[pos] = V.eos
        pos += 1
        blk[pos:pos + len(toks)] = toks
        for s, e, tag in sp:
            lm[pos + s:pos + e] = True
            spans.append((pos + s, pos + e, tag))
        pos += len(toks)
    return blk, lm, spans


def task_block(V, names, rng, T):
    """one training block filled with examples of random tasks from `names`."""
    exs, used = [], 0
    while True:
        ex = make_example(V, rng.choice(names), rng, T)
        if used + len(ex[0]) + 1 > T + 1:
            if not exs:
                continue
            break
        exs.append(ex)
        used += len(ex[0]) + 1
    return pack_block(V, exs, T)


def eval_set(V, name, T, n_spans=512, seed=12345, recall_len=None):
    """fixed blocks for one probe: list of (block, spans)."""
    rng = random.Random(seed)
    out, count = [], 0
    while count < n_spans:
        if name == "recall":
            ex = recall(V, rng, recall_len or T)
            exs = [ex]
            if len(ex[0]) + 1 > T + 1:
                raise ValueError("recall_len too long for context")
        else:
            exs, used = [], 0
            while True:
                ex = world(V, rng, eval_mode=True) if name == "world" else TASKS[name](V, rng)
                if used + len(ex[0]) + 1 > T + 1:
                    break
                exs.append(ex)
                used += len(ex[0]) + 1
        blk, lm, spans = pack_block(V, exs, T)
        out.append((blk, spans))
        count += len(spans)
    return out


@torch.no_grad()
def score(model, blocks, device, batch=16, fwd=None):
    """exact match per answer span under teacher forcing (every answer token is the argmax).
    -> {tag: [correct, total]}, plus "unknown_hallucinated" for grounded: answered something else than unknown."""
    fwd = fwd or (lambda x: model(x)[0])
    res = {}
    for i in range(0, len(blocks), batch):
        chunk = blocks[i:i + batch]
        x = torch.tensor(np.stack([b for b, _ in chunk])[:, :-1], device=device)
        pred = fwd(x).argmax(-1).cpu().numpy()
        for r, (blk, spans) in enumerate(chunk):
            for s, e, tag in spans:
                ok = bool((pred[r, s - 1:e - 1] == blk[s:e]).all())
                c = res.setdefault(tag, [0, 0])
                c[0] += ok
                c[1] += 1
    return res
