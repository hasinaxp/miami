"""
BPE tokenizer: train_from_file / encode / decode / save / load.

What changed vs the previous tokenizer (v1, archived as research/tokenizer_v1.py), and why (numbers: research/README.md):

1. Encoder strips information the decoder can put back (or that we do not care about):
   - case:    text is lowercased. The corpus is all lowercase, so v1's <|CAP|>/<|UPPER|> markers were
              ids the model never saw in training. decode(truecase=True) restores sentence case and "I".
   - wraps:   reflow() undoes hard line wrapping (the corpus ends every ~70-char line with "\n\n").
              A greedy wrapper only breaks when the next word does not fit, so a break where the next
              word *would* have fit is a real one (paragraph, heading, table row) and is kept as "\n".
              decode(wrap=70) re-wraps. v1 spent 13% of all tokens on "\n".
   - prefix:  a space is put at the start of the text and after every "\n" (removed again on decode),
              so a word is the same token at the start of a line as anywhere else
              (v1 had 3.7k duplicate pairs like "the" / " the").

2. Optional, OFF by default: two-stage "superword" BPE (after SuperBPE, Liu et al. 2025). It cuts tokens
   a further ~20% but made the LM worse at this scale (research/README.md, "LM quality"): with a small
   model and ~2M training tokens, phrase tokens like " of the" are too sparse to learn.
   stage 1: ordinary BPE inside pre-tokens (words, numbers, punctuation runs).
   stage 2: BPE continues over whole phrases, so frequent word sequences (" of the", ", and the")
            become single tokens. A token spans at most MAX_SPACES words and never crosses a
            sentence end ([.!?;:]) or a newline.

3. Richer vocab: BPE leaves many intermediate tokens that are almost never emitted (" unemploym" only
   exists to build " unemployment"). Training over-shoots the vocab and then repeatedly drops the
   least-used tokens. A dropped token is still built during merging (so later merges keep working) but
   is split back into its pieces if it survives to the output. The vocab is then all tokens that
   actually get used.
"""
import heapq
import json
import textwrap
import unicodedata
from collections import Counter, defaultdict

import regex as re
from tqdm import tqdm

# ---------------------------------------------------------------------------- alphabet / normalize
ALPHABET = ['\t', '\n', ' '] + [chr(c) for c in range(0x21, 0x7F) if not ('A' <= chr(c) <= 'Z')]
CHAR_TO_ID = {c: i for i, c in enumerate(ALPHABET)}

_UNI_MAP = str.maketrans({
    '\u2018': "'", '\u2019': "'", '\u201a': "'", '\u201b': "'", '\u2032': "'", '\u2039': "'", '\u203a': "'",
    '\u201c': '"', '\u201d': '"', '\u201e': '"', '\u201f': '"', '\u2033': '"', '\u00ab': '"', '\u00bb': '"',
    '\u2010': '-', '\u2011': '-', '\u2012': '-', '\u2013': '-', '\u2212': '-', '\u2043': '-',
    '\u2014': '--', '\u2015': '--',
    '\u2192': '->', '\u27f6': '->', '\u2794': '->', '\u279c': '->', '\u21a6': '|->',
    '\u2190': '<-', '\u27f5': '<-', '\u2194': '<->', '\u27f7': '<->',
    '\u21d2': '=>', '\u27f9': '=>', '\u21d0': '<=', '\u21d4': '<=>', '\u27fa': '<=>', '\u2191': '^',
    '\u2264': '<=', '\u2265': '>=', '\u2260': '!=', '\u2248': '~=', '\u2261': '===', '\u00d7': '*',
    '\u22c5': '*', '\u2217': '*', '\u00f7': '/', '\u2044': '/', '\u2215': '/', '\u00b1': '+/-',
    '\u221e': 'inf', '\u221a': 'sqrt', '\u2211': 'sum', '\u220f': 'prod', '\u2208': 'in',
    '\u2227': '&&', '\u2228': '||', '\u00ac': '!',
    '\u2026': '...', '\u2022': '*', '\u00b7': '*', '\u2219': '*', '\u25cf': '*', '\u25aa': '*',
    '\u00a9': '(c)', '\u00ae': '(R)', '\u2122': 'TM', '\u00a7': 'S',
    '\u20ac': 'EUR', '\u00a3': 'GBP', '\u00a5': 'JPY', '\u20b9': 'INR', '\u00a2': 'c',
    '\u00df': 'ss', '\u00e6': 'ae', '\u00c6': 'AE', '\u0153': 'oe', '\u0152': 'OE', '\u00f8': 'o', '\u00d8': 'O',
    '\u0142': 'l', '\u0141': 'L', '\u0111': 'd', '\u0110': 'D', '\u00f0': 'd', '\u00fe': 'th', '\u0131': 'i',
    '\u00a0': ' ', '\u2000': ' ', '\u2001': ' ', '\u2002': ' ', '\u2003': ' ', '\u2004': ' ', '\u2005': ' ',
    '\u2006': ' ', '\u2007': ' ', '\u2008': ' ', '\u2009': ' ', '\u200a': ' ', '\u202f': ' ', '\u205f': ' ',
    '\u3000': ' ', '\u2028': '\n', '\u2029': '\n', '\x0b': '\n', '\x0c': '\n',
    '\u200b': '', '\u200c': '', '\u200d': '', '\u2060': '', '\ufeff': '',
})
_DROP = re.compile(r'[^\t\n\x20-\x7E]+')


def normalize(text):
    """unicode -> ascii fold, lowercase. Anything still outside ALPHABET (emoji, CJK, ...) is dropped."""
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = text.translate(_UNI_MAP)
    text = unicodedata.normalize('NFKD', text)
    text = text.translate(_UNI_MAP)
    return _DROP.sub('', text).lower()


# ---------------------------------------------------------------------------- reflow / rewrap
_NL_RUN = re.compile(r'\n+')
_ENDS_CLAUSE = re.compile(r'[.?!:"\')\]0-9]$')
_STARTS_WORD = re.compile(r'[a-z(]')


def reflow(text, window=40):
    """Join hard-wrapped lines back into paragraphs. Lines are kept apart (one "\n") when the break
    was not a wrap: the next word would have fit on the line and the line ends a clause, or either
    line is a table row ("|"). Width is estimated locally (90th pct line length of nearby lines),
    since books in the corpus are wrapped at 60-75 columns."""
    lines = _NL_RUN.split(text)
    lens = [len(l) for l in lines]
    out = []
    for i, a in enumerate(lines):
        out.append(a)
        if i == len(lines) - 1:
            break
        b = lines[i + 1]
        if not a or not b or '|' in a or '|' in b:
            out.append('\n')
            continue
        near = sorted(x for x in lens[max(0, i - window):i + window] if x <= 80)
        width = near[int(len(near) * 0.9)] if near else 72
        first = b.split(' ', 1)[0]
        overflow = len(a) + 1 + len(first) > width
        mid_sentence = (len(a) >= 0.75 * width and not _ENDS_CLAUSE.search(a) and _STARTS_WORD.match(b))
        if overflow or mid_sentence:
            out.append('' if a.endswith('-') else ' ')   # "self-\ninterest" -> "self-interest"
        else:
            out.append('\n')
    return ''.join(out)


def rewrap(text, width=70, line_sep='\n\n'):
    """Inverse of reflow: greedy wrap every paragraph at `width`. line_sep="\n\n" gives the corpus layout."""
    paras = text.split('\n')
    lines = []
    for p in paras:
        lines.extend(textwrap.wrap(p, width=width, break_on_hyphens=False, break_long_words=False) or [''])
    return line_sep.join(lines)


_SENT_START = re.compile(r'(^|[.!?]["\')]*\s+|\n\s*)([a-z])')
_PRONOUN_I = re.compile(r"(?<![a-z'])i(?=('m|'ll|'d|'ve)?(?![a-z]))")


def truecase(text):
    """Cheap case recovery: sentence starts, line starts and the pronoun "i"."""
    text = _PRONOUN_I.sub('I', text)
    return _SENT_START.sub(lambda m: m.group(1) + m.group(2).upper(), text)


# ---------------------------------------------------------------------------- pre-tokenization
# on lowercased text with a space after every newline. Whitespace runs leave their last space for
# the next word (GPT-2 trick); newlines are their own pre-token.
_PATTERN = re.compile(
    r"""'(?:s|t|re|ve|m|ll|d)"""
    r"""| ?[a-z]+| ?[0-9]+| ?[^\sa-z0-9]+"""
    r"""|\n+|[^\S\n]+(?![^\s])|[^\S\n]+"""
)
_SENT_END = re.compile(r'[.!?;:]')


_NL_SPACE = re.compile(r'(\n+) ')


def add_prefix(text):
    """one space at the start and after every run of newlines (exactly invertible by strip_prefix)."""
    return ' ' + _NL_RUN.sub(lambda m: m.group(0) + ' ', text)


def strip_prefix(text):
    text = _NL_SPACE.sub(r'\1', text)
    return text[1:] if text.startswith(' ') else text


def pretokens(text):
    return _PATTERN.findall(text)


def units(pieces):
    """split a pre-token stream into superword units: a unit ends after a sentence-ending
    punctuation pre-token; newlines are units of their own."""
    cur = []
    for p in pieces:
        if p[0] == '\n':
            if cur:
                yield cur
                cur = []
            yield [p]
            continue
        cur.append(p)
        if _SENT_END.search(p):
            yield cur
            cur = []
    if cur:
        yield cur


# ---------------------------------------------------------------------------- bpe core
def apply_merges(ids, ranks):
    """ranks: (a, b) -> (rank, new_id). Repeatedly merge the lowest-rank pair."""
    if len(ids) < 2:
        return ids
    ids = list(ids)
    while True:
        best, best_r = None, None
        for i in range(len(ids) - 1):
            r = ranks.get((ids[i], ids[i + 1]))
            if r is not None and (best_r is None or r[0] < best_r[0]):
                best, best_r = (ids[i], ids[i + 1]), r
        if best is None:
            return ids
        a, b = best
        new = best_r[1]
        out, i, n = [], 0, len(ids)
        while i < n:
            if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                out.append(new)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
        if len(ids) < 2:
            return ids


def bpe_train(seqs, freqs, n_merges, next_id, strings, max_spaces=None, desc="bpe"):
    """Classic BPE with incremental pair counts. seqs are mutated in place.
    strings: id -> str, extended with every new token. max_spaces caps the words in one token.
    Returns the list of merges (a, b); merge k produces id next_id + k."""
    pair_counts = defaultdict(int)
    where = defaultdict(set)
    for w, seq in enumerate(seqs):
        f = freqs[w]
        for p in zip(seq, seq[1:]):
            pair_counts[p] += f
            where[p].add(w)

    banned = set()

    def allowed(p):
        if max_spaces is None:
            return True
        return strings[p[0]].count(' ') + strings[p[1]].count(' ') <= max_spaces

    heap = [(-c, p[0], p[1]) for p, c in pair_counts.items()]
    heapq.heapify(heap)
    merges = []
    pbar = tqdm(total=n_merges, desc=desc, unit="merge", leave=False)

    def push(p):
        if p not in banned:
            heapq.heappush(heap, (-pair_counts[p], p[0], p[1]))

    while len(merges) < n_merges:
        best = None
        while heap:
            neg, a, b = heapq.heappop(heap)
            p = (a, b)
            cur = pair_counts.get(p, 0)
            if cur != -neg or cur <= 0 or p in banned:
                continue
            if not allowed(p):
                banned.add(p)
                continue
            best = p
            break
        if best is None or pair_counts[best] < 2:
            break
        a, b = best
        new = next_id + len(merges)
        strings[new] = strings[a] + strings[b]
        merges.append(best)

        for w in list(where.get(best, ())):
            seq, f = seqs[w], freqs[w]
            out, i, n = [], 0, len(seq)
            while i < n:
                if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                    if out:
                        lp = (out[-1], a)
                        pair_counts[lp] -= f
                        push(lp)
                    if i + 2 < n:
                        rp = (b, seq[i + 2])
                        pair_counts[rp] -= f
                        push(rp)
                    out.append(new)
                    if len(out) > 1:
                        np1 = (out[-2], new)
                        pair_counts[np1] += f
                        where[np1].add(w)
                        push(np1)
                    if i + 2 < n:
                        np2 = (new, seq[i + 2])
                        pair_counts[np2] += f
                        where[np2].add(w)
                        push(np2)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seqs[w] = out
        pair_counts[best] = 0
        where.pop(best, None)
        pbar.update(1)
    pbar.close()
    return merges


# ---------------------------------------------------------------------------- tokenizer
class Tokenizer:
    SPECIAL_TOKENS = ['<|BOS|>', '<|EOS|>', '<|PAD|>', '<|UNK|>', '<|USER|>', '<|ASSISTANT|>']
    VERSION = 2

    def __init__(self, vocab_size=16384, stage1_frac=0.85, max_spaces=4, overtrain=0.15,
                 superword=False, prune=True, do_reflow=True, stage2_sample_chars=40_000_000,
                 overtrain_both=True):
        self.target_vocab = vocab_size
        self.stage1_frac = stage1_frac
        self.max_spaces = max_spaces
        self.overtrain = overtrain
        self.superword = superword
        self.prune = prune
        self.do_reflow = do_reflow
        self.stage2_sample_chars = stage2_sample_chars
        self.overtrain_both = overtrain_both
        self.n_base = len(ALPHABET) + len(self.SPECIAL_TOKENS)
        self.special_tokens = {t: len(ALPHABET) + i for i, t in enumerate(self.SPECIAL_TOKENS)}
        self._set_merges([], [], set())

    # ------------------------------------------------------------ internal tables
    def _set_merges(self, merges1, merges2, dead):
        """internal ids: alphabet, specials, stage-1 merges, stage-2 merges. External ids (what the
        model sees) are the live internal ids, renumbered densely in the same order."""
        self.merges1, self.merges2, self.dead = list(merges1), list(merges2), set(dead)
        self.strings = {i: c for i, c in enumerate(ALPHABET)}
        self.strings.update({i: t for t, i in self.special_tokens.items()})
        self.children = {}
        self.ranks1, self.ranks2 = {}, {}
        nid = self.n_base
        for table, ranks in ((self.merges1, self.ranks1), (self.merges2, self.ranks2)):
            for r, (a, b) in enumerate(table):
                self.strings[nid] = self.strings[a] + self.strings[b]
                self.children[nid] = (a, b)
                ranks[(a, b)] = (r, nid)
                nid += 1
        self.n_internal = nid
        live = [i for i in range(nid) if i not in self.dead]
        self.to_ext = {i: e for e, i in enumerate(live)}
        self.vocab = {e: self.strings[i] for i, e in self.to_ext.items()}
        self.vocab_size = len(live)
        self._expand_cache = {}
        self._cache1, self._cache2 = {}, {}

    def _expand(self, i):
        """internal id -> list of live internal ids (splits dead tokens)."""
        if i not in self.dead:
            return [i]
        r = self._expand_cache.get(i)
        if r is None:
            a, b = self.children[i]
            r = self._expand(a) + self._expand(b)
            self._expand_cache[i] = r
        return r

    # ------------------------------------------------------------ text pipeline
    def prepare(self, text, reflow_text=None):
        """raw text -> canonical string that gets tokenized."""
        text = normalize(text)
        if self.do_reflow if reflow_text is None else reflow_text:
            text = reflow(text)
        return add_prefix(text)

    def _stage1(self, piece):
        r = self._cache1.get(piece)
        if r is None:
            r = apply_merges([CHAR_TO_ID[c] for c in piece], self.ranks1)
            self._cache1[piece] = r
        return r

    def _encode_unit(self, unit):
        if len(unit) == 1:
            ids = self._stage1(unit[0])
        else:
            key = ''.join(unit)
            ids = self._cache2.get(key)
            if ids is not None:
                return ids
            ids = []
            for p in unit:
                ids.extend(self._stage1(p))
            if self.ranks2:
                ids = apply_merges(ids, self.ranks2)
            if len(self._cache2) > 2_000_000:
                self._cache2.clear()
            self._cache2[key] = ids
        return ids

    def _encode_internal(self, canon):
        out = []
        for unit in units(pretokens(canon)):
            for i in self._encode_unit(unit):
                out.extend(self._expand(i))
        return out

    # ------------------------------------------------------------ training
    def train_from_text(self, text):
        for t in self.SPECIAL_TOKENS:
            text = text.replace(t, ' ')
        canon = self.prepare(text)
        budget = self.target_vocab - self.n_base
        extra = int(budget * self.overtrain) if self.prune else 0
        n1 = int(budget * (self.stage1_frac if self.superword else 1.0))
        n2 = budget - n1
        if not self.superword:
            n1 += extra
        elif self.overtrain_both:     # spare slots in both stages, pruning decides who keeps them
            n1 += int(extra * self.stage1_frac)
            n2 += extra - int(extra * self.stage1_frac)
        else:
            n2 += extra

        strings = {i: c for i, c in enumerate(ALPHABET)}
        strings.update({i: t for t, i in self.special_tokens.items()})

        # ---- stage 1: BPE inside pre-tokens
        wf = Counter()
        for s in range(0, len(canon), 1 << 20):   # chunked: never hold all pre-tokens at once
            wf.update(pretokens(canon[s:s + (1 << 20)]))
        words = [w for w in wf if len(w) >= 2]
        seqs = [[CHAR_TO_ID[c] for c in w] for w in words]
        merges1 = bpe_train(seqs, [wf[w] for w in words], n1, self.n_base, strings, desc="stage 1")
        self._set_merges(merges1, [], set())

        # ---- stage 2: BPE across words inside units (on an evenly spread sample of the corpus)
        merges2 = []
        if self.superword and n2 > 0:
            uf = Counter(tuple(u) for u in units(self._sample_pieces(canon)) if len(u) > 1)
            ukeys = list(uf)
            seqs = [[i for p in u for i in self._stage1(p)] for u in ukeys]
            merges2 = bpe_train(seqs, [uf[u] for u in ukeys], n2, self.n_base + len(merges1), strings,
                                max_spaces=self.max_spaces, desc="stage 2")
            del seqs
        self._set_merges(merges1, merges2, set())

        # ---- prune: drop least-used tokens until the vocab fits
        if self.prune:
            self._prune(canon, self.target_vocab)

    def _sample_pieces(self, canon):
        if len(canon) <= self.stage2_sample_chars:
            return pretokens(canon)
        n_chunks = 200
        step = len(canon) // n_chunks
        size = self.stage2_sample_chars // n_chunks
        out = []
        for k in range(n_chunks):
            s = canon.rfind('\n', 0, k * step) + 1
            out.extend(pretokens(canon[s:s + size]))
        return out

    def _prune(self, canon, target):
        """usage-driven pruning. Counts come from the (sampled) corpus, encoded once with all tokens;
        each round splits the dead tokens and removes the least used live ones."""
        uf = Counter(tuple(u) for u in units(self._sample_pieces(canon)))
        enc = [(self._encode_unit(list(u)), f) for u, f in uf.items()]
        dead = set()
        rounds = 0
        while True:
            self.dead = dead
            self._expand_cache = {}
            counts = Counter()
            for ids, f in enc:
                for i in ids:
                    for j in self._expand(i):
                        counts[j] += f
            live = self.n_internal - len(dead)
            excess = live - target
            if excess <= 0:
                break
            cand = [i for i in range(self.n_base, self.n_internal) if i not in dead]
            cand.sort(key=lambda i: (counts[i], -i))
            k = max(1, min(excess, excess // 4 + 1))
            dead |= set(cand[:k])
            rounds += 1
        self._set_merges(self.merges1, self.merges2, dead)
        self.prune_rounds = rounds

    def train_from_file(self, file_path):
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            self.train_from_text(f.read())

    # ------------------------------------------------------------ encode / decode
    def encode(self, text, reflow_text=None):
        """reflow_text: None -> the tokenizer's setting (on for corpus text). Pass False for prompts
        that contain intentional single newlines."""
        atomic = self.special_tokens
        pattern = "(" + "|".join(re.escape(t) for t in atomic) + ")"
        ids = []
        for chunk in re.split(pattern, text):
            if not chunk:
                continue
            if chunk in atomic:
                ids.append(atomic[chunk])
                continue
            ids.extend(self.to_ext[i] for i in self._encode_internal(self.prepare(chunk, reflow_text)))
        return ids

    def decode(self, tokens, truecase_text=False, wrap=None):
        """wrap: e.g. 70 -> re-wrap paragraphs at 70 cols with the corpus' "\n\n" line separators."""
        text = ''.join(self.vocab.get(t, '') for t in tokens)
        text = strip_prefix(text)
        if wrap:
            text = rewrap(text, wrap)
        if truecase_text:
            text = truecase(text)
        return text

    def token_str(self, ext_id):
        return self.vocab[ext_id]

    # ------------------------------------------------------------ io
    def save(self, file_path):
        cfg = {k: getattr(self, k) for k in ('stage1_frac', 'max_spaces', 'overtrain', 'superword',
                                             'prune', 'do_reflow', 'stage2_sample_chars', 'overtrain_both')}
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump({'version': self.VERSION, 'vocab_size': self.vocab_size, 'config': cfg,
                       'merges1': self.merges1, 'merges2': self.merges2, 'dead': sorted(self.dead)}, f)

    def load(self, file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            try:
                d = json.load(f)
            except json.JSONDecodeError:
                raise ValueError(f"{file_path} is an old (v1) tokenizer file; it needs research/tokenizer_v1.py, "
                                 f"and checkpoints trained with it need retraining") from None
        assert d.get('version') == self.VERSION, f"{file_path} is not a v{self.VERSION} tokenizer file"
        for k, v in d['config'].items():
            setattr(self, k, v)
        self._set_merges([tuple(m) for m in d['merges1']], [tuple(m) for m in d['merges2']], d['dead'])
        assert self.vocab_size == d['vocab_size']
        self.target_vocab = self.vocab_size


if __name__ == "__main__":
    import sys
    tok = Tokenizer()
    tok.load(sys.argv[1] if len(sys.argv) > 1 else "datasets/tokenizer16k_v2.json")
    s = ("Before Adam Smith this apparatus of thought scarcely existed. Between his time and this it has\n\n"
         "been steadily enlarged and improved. Nor is there any branch of knowledge in the formation of\n\n"
         "which Englishmen can claim a more predominant part.")
    ids = tok.encode(s)
    print(len(ids), [tok.vocab[i] for i in ids])
    print(tok.decode(ids, truecase_text=True))
