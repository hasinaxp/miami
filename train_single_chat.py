"""
Single-turn chat fine-tuning: every example is one user message and one assistant reply, and the model
never sees an earlier turn, in training or when you talk to it.

  python3 train_single_chat.py prep               # download + tokenize the data (CPU only, ~4 GB)
  python3 train_single_chat.py                    # fine-tune (base: newest checkpoints_cooldown/*/cooled.model.pt)
  python3 train_single_chat.py chat               # talk to it (newest checkpoints_chat/chat*.pt)
  python3 train_single_chat.py epochs=1 lr_scale=0.05 base=checkpoints_cooldown/step30500/cooled.model.pt
settings are key=value (--key=value, --key value, bare --flag work too); see ChatConfig.

data (chat_data.py): all of HuggingFaceTB/smol-smoltalk (~460k, built for ~135M models) plus on-topic extras
  from smoltalk, ultrachat_200k, CodeFeedback and Magicoder for the scope: linux, python, c, ethics, economics,
  general computing / coding, and general talk. Only the first exchange of each conversation is used; a
  system prompt is folded into the question. Topics in `boost` (topic:n) are repeated n x per epoch; the
  val loss is logged overall and per topic (held-out extras).
case: the tokenizer lowercases (as in pretraining), so answers come back lowercase; decode restores sentence
  case, and in code blocks True/False/None (python) and NULL/EOF/FILE (c) are put back.
format (the tokenizer's own special tokens; text is lowercased by the tokenizer, as in pretraining):
  <|EOS|><|USER|> question <|ASSISTANT|> answer <|EOS|>
  The leading <|EOS|> plays the role it had in pretraining: what came before it is a different document.
  The model's document mask (attention never crosses an <|EOS|>) keeps packed examples apart, so several
  examples share a block of `context` tokens without seeing each other. That is the "no memory" part.
loss: only on the answer tokens and the closing <|EOS|>; the question is context, not a target.
special tokens: <|USER|> and <|ASSISTANT|> never occurred in pretraining, so weight decay shrank their
  embeddings to ~0. Before fine-tuning they are set to the mean embedding of "question:" / "answer:".
optimizer: the pretraining split (Muon for block matrices, AdamW for the rest) at lr_scale x the pretraining
  learning rates, fresh state; warmup, then linear decay to 0.
output (out_dir, default checkpoints_chat/):
  chat_latest.pt    full state every save_every steps; the same command resumes from it
  chat.pt           final weights + config + tokenizer only (what `chat` and run.py load)
  samples.jsonl     answers to SAMPLE_PROMPTS every sample_every steps; loss.png; eval.jsonl (per topic)
"""
import glob
import json
import os
import random
import re
import sys
from dataclasses import asdict, dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import pretrain
from chat_data import SPECIALS, _clean, prep
from tokenizer import Tokenizer

SAMPLE_PROMPTS = [
    "How do I find all files larger than 100 MB in a Linux directory?",
    "Write a Python function that checks whether a string is a palindrome.",
    "What is a pointer in C? Give a short example.",
    "Is it ever okay to lie to protect someone's feelings?",
    "Why does inflation happen?",
    "What is the difference between RAM and storage?",
    "Hi! Can you give me some tips for staying focused while studying?",
]

# the tokenizer lowercases everything; inside code blocks put back the case of common keywords
_CODE_FIX = {"python": {"true": "True", "false": "False", "none": "None"},
             "c": {"null": "NULL", "eof": "EOF", "file": "FILE"}}
_FENCE = re.compile(r"```(\w*)\n(.*?)(```|$)", re.S)


def truecase_prose(text):
    """sentence case outside code: fenced blocks and `inline code` stay as the model wrote them."""
    from tokenizer import truecase
    parts = re.split(r"(```.*?(?:```|$)|`[^`\n]*`)", text, flags=re.S)
    return "".join(p if p.startswith("`") else truecase(p) for p in parts)


def fix_code_case(text):
    def sub(m):
        lang, body = m.group(1).lower(), m.group(2)
        if lang in ("", "py", "python3") and re.search(r"^\s*(def|import|from|class|print)\b", body, re.M):
            lang = "python"
        lang = {"py": "python", "python3": "python", "h": "c"}.get(lang, lang)
        for lo, hi in _CODE_FIX.get(lang, {}).items():
            body = re.sub(rf"\b{lo}\b", hi, body)
        return f"```{m.group(1)}\n{body}{m.group(3)}"
    return _FENCE.sub(sub, text)


@dataclass
class ChatConfig:
    base: str = None            # pretrained weights; None = newest checkpoints_cooldown/*/cooled.model.pt
    tokenizer: str = "datasets/tokenizer16k_cosmo200.json"   # prep only; training uses the base's
    skip_sources: str = ""      # comma-separated sources to leave out (smol-smoltalk, smoltalk, ultrachat, ...)
    boost: str = "c:3,linux:2,ethics:2,economics:2"   # topic:times seen per epoch (thin topics; computing,
                                # python and talk are already 29%, 15%, 13% of the data)
    max_examples: int = None    # cap on training examples (quick tests)
    val_examples: int = 2000    # held-out examples for the val loss

    epochs: int = 2
    micro_batch: int = 8        # blocks of `context` tokens per forward pass
    grad_accum: int = 4
    lr_scale: float = 0.1       # x pretraining lrs (muon 0.02, adam 0.03, head 0.1)
    warmup: int = 100
    min_lr_frac: float = 0.0
    grad_clip: float = 1.0
    init_specials: bool = True  # <|USER|>/<|ASSISTANT|> embeddings from "question:"/"answer:"
    seed: int = 1337

    eval_every: int = 250       # val loss, overall and per topic
    sample_every: int = 500     # answers to SAMPLE_PROMPTS -> samples.jsonl
    plot_every: int = 50
    save_every: int = 500
    out_dir: str = "checkpoints_chat"
    compile: bool = True
    progress: bool = True
    resume: bool = True
    min_free_gb: float = 20.0   # refuse to train while the GPU is busy (the cooldown); force=true skips
    force: bool = False

    # chat / samples
    ckpt: str = None            # chat mode: weights to load; None = newest checkpoints_chat/chat*.pt
    max_new: int = 300
    temperature: float = 0.7
    top_k: int = 50
    rep_penalty: float = 1.1


# settings that may change between a run and its resumption
RESUME_IGNORE = {"eval_every", "plot_every", "save_every", "out_dir", "compile", "progress", "resume",
                 "min_free_gb", "force", "ckpt", "max_new", "temperature", "top_k", "rep_penalty", "tokenizer"}


def atomic_save(obj, path):
    torch.save(obj, path + ".tmp")
    with open(path + ".tmp", "rb+") as f:
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


# =============================================================================================== data
class Examples:
    """one split: example i = tokens[off[i]:off[i+1]], loss from position plen[i] on.
    topic: keep only examples of that topic (bit). boost: {bit: n}: an example appears n times (the largest n
    among its topics)."""

    def __init__(self, d, split, max_len, skip=(), limit=None, seed=0, topic=None, boost=None):
        tok, off, plen = d[f"{split}_tokens"], d[f"{split}_offsets"], d[f"{split}_plen"]
        src, names = d[f"{split}_source"], list(d[f"{split}_sources"])
        topics = d[f"{split}_topics"].astype(np.int64)
        lens = np.diff(off)
        keep = (lens <= max_len) & ~np.isin(src, [names.index(s) for s in skip if s in names])
        if topic is not None:
            keep &= (topics >> topic & 1).astype(bool)
        idx = np.flatnonzero(keep)
        if limit is not None and limit < len(idx):
            idx = np.sort(np.random.default_rng(seed).choice(idx, limit, replace=False))
        if boost:
            times = np.ones(len(idx), dtype=np.int64)
            for b, n in boost.items():
                times = np.where(topics[idx] >> b & 1, np.maximum(times, n), times)
            idx = np.repeat(idx, times)
        self.topics = topics[idx]
        self.tok, self.off, self.plen, self.idx = tok, off, plen, idx
        self.lens = lens[idx]
        self.dropped_long = int((lens > max_len).sum())

    def __len__(self):
        return len(self.idx)

    def get(self, j):
        i = self.idx[j]
        return self.tok[self.off[i]:self.off[i + 1]], int(self.plen[i])


def pack(lens, cap, seed, open_bins=32):
    """first fit over a window of open bins, in a seeded random order -> [[example index, ...], ...]"""
    order = np.random.default_rng(seed).permutation(len(lens))
    bins, room, done = [], [], []
    for j in order:
        n = int(lens[j])
        for b in range(len(bins)):
            if room[b] >= n:
                bins[b].append(int(j))
                room[b] -= n
                break
        else:
            if len(bins) == open_bins:              # close the fullest open bin
                b = int(np.argmin(room))
                done.append(bins.pop(b))
                room.pop(b)
            bins.append([int(j)])
            room.append(cap - n)
    done.extend(bins)
    random.Random(seed).shuffle(done)
    return done


def make_batch(ex, bins, T, eos, pad):
    """bins -> x (B, T), y (B, T) with -1 where there is no loss. Each block: <|EOS|> + whole examples + pad."""
    B = len(bins)
    blk = np.full((B, T + 1), pad, dtype=np.int64)
    lm = np.zeros((B, T + 1), dtype=bool)
    for r, b in enumerate(bins):
        blk[r, 0], pos = eos, 1
        for j in b:
            t, p = ex.get(j)
            blk[r, pos:pos + len(t)] = t
            lm[r, pos + p:pos + len(t)] = True
            pos += len(t)
    x = torch.from_numpy(blk[:, :-1])
    y = torch.from_numpy(np.where(lm[:, 1:], blk[:, 1:], -1))
    return x, y


# ============================================================================================== model
def newest(pattern):
    paths = glob.glob(pattern)
    return max(paths, key=os.path.getmtime) if paths else None


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    arch = ckpt.get("arch")
    if arch == "modelv2":
        from modelv2 import Config, Model
    else:
        from model import Config, Model
    cfg = Config(**ckpt["cfg"])
    model = Model(cfg)
    model.load_state_dict(ckpt["model"])
    tok = Tokenizer(vocab_size=cfg.vocab_size)
    tok.load(ckpt["tokenizer"])
    return model.to(device), cfg, tok, ckpt


def fwd(model, x, y=None):
    kw = {"block_mask": model.make_mask(x)} if hasattr(model, "make_mask") else {}
    return model(x, y, **kw)


def init_specials(model, tok):
    """<|USER|>, <|ASSISTANT|> -> mean embedding of the tokens of "question:" / "answer:"."""
    W = model.tok_emb.weight
    with torch.no_grad():
        for special, text in (("<|USER|>", "\nquestion:"), ("<|ASSISTANT|>", "\nanswer:")):
            i = tok.special_tokens[special]
            src = tok.encode(text, reflow_text=False)
            before = W[i].norm().item()
            W[i] = W[src].float().mean(0).to(W.dtype)
            print(f"  {special}: embedding norm {before:.2e} -> {W[i].norm().item():.2f} "
                  f"(from {[tok.token_str(t) for t in src]})")


@torch.no_grad()
def generate(model, tok, prompt, max_new=300, temperature=0.7, top_k=50, rep_penalty=1.1):
    """eager forward (bypasses the compiled one), no KV cache: fine for a few hundred tokens."""
    sp = tok.special_tokens
    eos = sp["<|EOS|>"]
    ids = tok.encode(f"<|EOS|><|USER|>{_clean(prompt)}<|ASSISTANT|>", reflow_text=False)
    ctx = model.cfg.context
    if len(ids) >= ctx:
        ids = ids[:1] + ids[-(ctx // 2):]
    banned = [sp[s] for s in SPECIALS if s != "<|EOS|>"]
    dev = next(model.parameters()).device
    idx = torch.tensor([ids], device=dev)
    out = []
    was_training = model.training
    model.eval()
    for _ in range(max_new):
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            kw = {"block_mask": model.make_mask(idx[:, -ctx:])} if hasattr(model, "make_mask") else {}
            logits = model.forward(idx[:, -ctx:], **kw)[0][0, -1].float()
        logits[banned] = -float("inf")
        if rep_penalty != 1.0 and out:
            seen = torch.tensor(sorted(set(out)), device=dev)
            l = logits[seen]
            logits[seen] = torch.where(l > 0, l / rep_penalty, l * rep_penalty)
        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            logits = logits / temperature
            if top_k:
                v = torch.topk(logits, min(top_k, logits.numel())).values[-1]
                logits[logits < v] = -float("inf")
            nxt = int(torch.multinomial(F.softmax(logits, -1), 1))
        if nxt == eos:
            break
        out.append(nxt)
        idx = torch.cat([idx, torch.tensor([[nxt]], device=dev)], 1)
    model.train(was_training)
    return fix_code_case(truecase_prose(tok.decode(out).strip()))


# ============================================================================================== train
def lr_mult(cc, step, total):
    if step < cc.warmup:
        return (step + 1) / cc.warmup
    p = (step - cc.warmup + 1) / max(1, total - cc.warmup)
    return 1.0 - (1.0 - cc.min_lr_frac) * min(1.0, p)


@torch.no_grad()
def evaluate(model, ex, bins, T, eos, pad, mb, device):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(bins), mb):
        x, y = make_batch(ex, bins[i:i + mb], T, eos, pad)
        k = int((y != -1).sum())
        with pretrain.amp:
            _, loss = fwd(model, x.to(device), y.to(device))
        tot += loss.item() * k
        n += k
    model.train()
    return tot / max(1, n)


def plot(train_hist, val_hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, len(train_hist) + 1), train_hist, lw=0.8, alpha=0.8, label="train (answer tokens)")
    if val_hist:
        ax.plot(*zip(*val_hist), "o-", ms=3, label="val (answer tokens)")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(path + ".tmp.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    os.replace(path + ".tmp.png", path)


def train(cc):
    device = pretrain.device
    if device == "cuda" and not cc.force:
        free, total_mem = torch.cuda.mem_get_info()
        if free / 2**30 < cc.min_free_gb:
            raise SystemExit(f"only {free / 2**30:.1f} of {total_mem / 2**30:.1f} GB GPU memory free; is the "
                             f"cooldown (or the main run) still going? force=true skips this check")
    base = cc.base or newest("checkpoints_cooldown/*/cooled.model.pt")
    if base is None:
        raise SystemExit("no checkpoints_cooldown/*/cooled.model.pt yet (cooldown not finished?); pass base=...")
    cc = replace(cc, base=base)
    torch.manual_seed(cc.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    model, cfg, tok, bck = load_model(base, device)
    T = cfg.context
    sp = tok.special_tokens
    eos, pad = sp["<|EOS|>"], sp["<|PAD|>"]
    assert cfg.eos_id == eos, "the base model must use the doc mask on <|EOS|> (examples are packed)"
    data_path = prep(bck["tokenizer"], cfg.vocab_size)
    d = np.load(data_path)
    names = list(d["topic_names"])
    skip = [s for s in cc.skip_sources.split(",") if s]
    boost = dict((t, int(n)) for t, _, n in (b.partition(":") for b in cc.boost.split(",") if b))
    unknown = set(boost) - set(names)
    if unknown:
        raise SystemExit(f"unknown topics {sorted(unknown)}; topics are {names}")
    tr = Examples(d, "train", T, skip, cc.max_examples, cc.seed, boost={names.index(t): n for t, n in boost.items()})
    va = Examples(d, "val", T, skip, cc.val_examples, cc.seed)
    tva = {t: Examples(d, "tval", T, limit=cc.val_examples // 4, seed=cc.seed, topic=b) for b, t in enumerate(names)}
    tva = {t: e for t, e in tva.items() if len(e)}
    tva_bins = {t: pack(e.lens, T, cc.seed + 20_000) for t, e in tva.items()}
    per_step = cc.micro_batch * cc.grad_accum
    bins0 = pack(tr.lens, T, cc.seed)
    steps_per_epoch = len(bins0) // per_step
    total = cc.epochs * steps_per_epoch
    val_bins = pack(va.lens, T, cc.seed + 10_000)
    fill = tr.lens.sum() / (len(bins0) * T)
    print(f"base {base} (step {bck.get('step')}) | {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")
    print(f"train {len(tr):,} examples ({tr.dropped_long:,} longer than {T} dropped), {tr.lens.sum():,} tokens "
          f"-> {len(bins0):,} blocks ({fill:.1%} full) | {steps_per_epoch:,} steps/epoch, {total:,} total | "
          f"val {len(va):,} examples")
    print("train examples per topic (after boosting): " + ", ".join(
        f"{t} {int((tr.topics >> b & 1).sum()):,}" for b, t in enumerate(names)) + f" | boost {boost}")

    out = cc.out_dir
    os.makedirs(out, exist_ok=True)
    latest = os.path.join(out, "chat_latest.pt")
    state = None
    if cc.resume and os.path.exists(latest):
        st = torch.load(latest, map_location="cpu", weights_only=False)
        old = {k: v for k, v in st["chat_cfg"].items() if k not in RESUME_IGNORE}
        new = {k: v for k, v in asdict(cc).items() if k not in RESUME_IGNORE}
        if old == new:
            state = st
        else:
            prev = os.path.join(out, "chat_latest.prev.pt")
            os.replace(latest, prev)
            print("settings changed, starting fresh; old run kept as", prev, "\n  " + "\n  ".join(
                f"{k}: {old.get(k)!r} -> {new.get(k)!r}" for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)))
    if state is None and cc.init_specials:
        print("initialising chat tokens:")
        init_specials(model, tok)

    tc = replace(pretrain.TrainConfig(), muon_lr=0.02 * cc.lr_scale, adam_lr=0.03 * cc.lr_scale,
                 head_lr=0.1 * cc.lr_scale, embed_lr=None, grad_clip=cc.grad_clip)
    if cc.compile:
        model.compile()
    opts = pretrain.make_optimizers(tc, model)
    step, train_hist, val_hist = 0, [], []
    if state is not None:
        model.load_state_dict(state["model"])
        for o, s in zip(opts, state["opt"]):
            o.load_state_dict(s)
        step, train_hist, val_hist = state["step"], state["train_hist"], [tuple(v) for v in state["val_hist"]]
        torch.set_rng_state(state["rng"]["cpu"])
        if device == "cuda" and state["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state(state["rng"]["cuda"])
        print(f"resuming from {latest} at step {step:,}/{total:,}")
        del state

    def save_full(path):
        atomic_save({"model": model.state_dict(), "opt": [o.state_dict() for o in opts], "cfg": asdict(cfg),
                     "chat_cfg": asdict(cc), "step": step, "tokenizer": bck["tokenizer"],
                     "train_hist": train_hist, "val_hist": val_hist, "arch": bck.get("arch"),
                     "rng": {"cpu": torch.get_rng_state(),
                             "cuda": torch.cuda.get_rng_state() if device == "cuda" else None}}, path)
        tqdm.write(f"saved {path} (step {step})")

    def save_weights(path):
        ck = {"model": model.state_dict(), "cfg": asdict(cfg), "step": step, "epoch": step // steps_per_epoch,
              "tokenizer": bck["tokenizer"], "chat_format": "<|EOS|><|USER|>{user}<|ASSISTANT|>{reply}<|EOS|>"}
        if bck.get("arch"):
            ck["arch"] = bck["arch"]
        atomic_save(ck, path)
        tqdm.write(f"saved {path} (weights only)")

    def do_eval():
        v = evaluate(model, va, val_bins, T, eos, pad, cc.micro_batch, device)
        tv = {t: evaluate(model, e, tva_bins[t], T, eos, pad, cc.micro_batch, device) for t, e in tva.items()}
        val_hist.append((step, v))
        with open(os.path.join(out, "eval.jsonl"), "a") as f:
            f.write(json.dumps({"step": step, "val_loss": v, "topics": tv}) + "\n")
        tqdm.write(f"step {step}/{total} | val loss {v:.4f} (answer tokens) | "
                   + " ".join(f"{t} {l:.3f}" for t, l in tv.items()))
        if cc.sample_every and step % cc.sample_every == 0:
            samples = {p: generate(model, tok, p, 200, cc.temperature, cc.top_k, cc.rep_penalty)
                       for p in SAMPLE_PROMPTS}
            with open(os.path.join(out, "samples.jsonl"), "a") as f:
                f.write(json.dumps({"step": step, "samples": samples}) + "\n")
            for p, a in list(samples.items())[:3]:
                tqdm.write(f"  > {p}\n    {a[:300]!r}")

    if step == 0:
        do_eval()           # the base model before fine-tuning, for comparison
    params = list(model.parameters())
    for epoch in range(step // steps_per_epoch, cc.epochs):
        bins = bins0 if epoch == 0 else pack(tr.lens, T, cc.seed + epoch)
        need = steps_per_epoch * per_step               # a re-pack can come out a few blocks short
        bins = (bins * (need // max(1, len(bins)) + 1))[:need]
        bar = tqdm(total=steps_per_epoch, initial=step - epoch * steps_per_epoch,
                   desc=f"epoch {epoch + 1}/{cc.epochs}", unit="step", disable=not cc.progress)
        for s in range(step - epoch * steps_per_epoch, steps_per_epoch):
            mult = lr_mult(cc, step, total)
            for o in opts:
                for g in o.param_groups:
                    g["lr"] = g["base_lr"] * mult
            batches = [make_batch(tr, bins[(s * cc.grad_accum + m) * cc.micro_batch:
                                          (s * cc.grad_accum + m + 1) * cc.micro_batch], T, eos, pad)
                       for m in range(cc.grad_accum)]
            n_tok = sum(int((y != -1).sum()) for _, y in batches)
            loss_sum = 0.0
            for x, y in batches:
                k = int((y != -1).sum())
                with pretrain.amp:
                    _, loss = fwd(model, x.to(device, non_blocking=True), y.to(device, non_blocking=True))
                (loss * (k / n_tok)).backward()          # mean over all answer tokens of the step
                loss_sum += loss.detach() * (k / n_tok)
            norm = torch.nn.utils.clip_grad_norm_(params, cc.grad_clip)
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)
            step += 1
            train_hist.append(loss_sum.item())
            bar.update(1)
            bar.set_postfix(loss=f"{train_hist[-1]:.4f}", lr=f"{mult:.2f}x", gnorm=f"{norm:.2f}")
            if step % cc.eval_every == 0 or step == total:
                do_eval()
            if cc.plot_every and (step % cc.plot_every == 0 or step == total):
                plot(train_hist, val_hist, os.path.join(out, "loss.png"))
            if cc.save_every and step % cc.save_every == 0 and step < total:
                save_full(latest)
        bar.close()

    save_weights(os.path.join(out, "chat.pt"))
    if os.path.exists(latest):
        os.remove(latest)
    return {"base": base, "steps": step, "val_loss": val_hist[-1][1] if val_hist else None,
            "val_loss_base": val_hist[0][1] if val_hist else None, "out": os.path.join(out, "chat.pt")}


# =============================================================================================== chat
def chat(cc):
    path = cc.ckpt or newest(os.path.join(cc.out_dir, "chat*.pt"))
    if path is None:
        raise SystemExit(f"nothing in {cc.out_dir}/ yet; pass ckpt=...")
    model, cfg, tok, ck = load_model(path, pretrain.device)
    model.eval()
    print(f"[{path} | step {ck.get('step')}] every message is answered on its own (no memory). Ctrl+D quits.")
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if q:
            print("bot>", generate(model, tok, q, cc.max_new, cc.temperature, cc.top_k, cc.rep_penalty))


if __name__ == "__main__":
    args = sys.argv[1:]
    mode = args.pop(0) if args and args[0] in ("prep", "chat", "train") else "train"
    cc, _ = pretrain.parse_overrides(args, ChatConfig())
    if mode == "prep":
        prep(cc.tokenizer)
    elif mode == "chat":
        chat(cc)
    else:
        print(train(cc))
