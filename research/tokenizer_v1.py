import heapq
import unicodedata
from collections import Counter, defaultdict
import regex as re
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Base alphabet (building blocks of the vocab) - NOT bytes.
#   \t \n space, a-z, 0-9, ascii punctuation.  71 symbols.
#   Uppercase is not in the alphabet: it is factored out into <|CAP|> / <|UPPER|>.
# ---------------------------------------------------------------------------
ALPHABET = ['\t', '\n', ' '] + [chr(c) for c in range(0x21, 0x7F) if not ('A' <= chr(c) <= 'Z')]
CHAR_TO_ID = {c: i for i, c in enumerate(ALPHABET)}

# ---------------------------------------------------------------------------
# Unicode -> ascii folding. Applied before and after NFKD (NFKD would otherwise
# wreck things like '≠' into '=' + combining overlay).
# Anything still outside the alphabet afterwards (emoji, CJK, cyrillic, ...) is dropped.
# ---------------------------------------------------------------------------
_UNI_MAP = str.maketrans({
    # quotes
    '\u2018': "'", '\u2019': "'", '\u201a': "'", '\u201b': "'", '\u2032': "'", '\u2039': "'", '\u203a': "'",
    '\u201c': '"', '\u201d': '"', '\u201e': '"', '\u201f': '"', '\u2033': '"', '\u00ab': '"', '\u00bb': '"',
    # dashes / minus
    '\u2010': '-', '\u2011': '-', '\u2012': '-', '\u2013': '-', '\u2212': '-', '\u2043': '-',
    '\u2014': '--', '\u2015': '--',
    # arrows
    '\u2192': '->', '\u27f6': '->', '\u2794': '->', '\u279c': '->', '\u21a6': '|->',
    '\u2190': '<-', '\u27f5': '<-', '\u2194': '<->', '\u27f7': '<->',
    '\u21d2': '=>', '\u27f9': '=>', '\u21d0': '<=', '\u21d4': '<=>', '\u27fa': '<=>', '\u2191': '^',
    # math
    '\u2264': '<=', '\u2265': '>=', '\u2260': '!=', '\u2248': '~=', '\u2261': '===', '\u00d7': '*',
    '\u22c5': '*', '\u2217': '*', '\u00f7': '/', '\u2044': '/', '\u2215': '/', '\u00b1': '+/-',
    '\u221e': 'inf', '\u221a': 'sqrt', '\u2211': 'sum', '\u220f': 'prod', '\u2208': 'in',
    '\u2227': '&&', '\u2228': '||', '\u00ac': '!',
    # bullets / misc punctuation
    '\u2026': '...', '\u2022': '*', '\u00b7': '*', '\u2219': '*', '\u25cf': '*', '\u25aa': '*',
    '\u00a9': '(c)', '\u00ae': '(R)', '\u2122': 'TM', '\u00a7': 'S',
    # currency
    '\u20ac': 'EUR', '\u00a3': 'GBP', '\u00a5': 'JPY', '\u20b9': 'INR', '\u00a2': 'c',
    # latin letters NFKD doesn't decompose
    '\u00df': 'ss', '\u00e6': 'ae', '\u00c6': 'AE', '\u0153': 'oe', '\u0152': 'OE', '\u00f8': 'o', '\u00d8': 'O',
    '\u0142': 'l', '\u0141': 'L', '\u0111': 'd', '\u0110': 'D', '\u00f0': 'd', '\u00fe': 'th', '\u0131': 'i',
    # whitespace
    '\u00a0': ' ', '\u2000': ' ', '\u2001': ' ', '\u2002': ' ', '\u2003': ' ', '\u2004': ' ', '\u2005': ' ',
    '\u2006': ' ', '\u2007': ' ', '\u2008': ' ', '\u2009': ' ', '\u200a': ' ', '\u202f': ' ', '\u205f': ' ',
    '\u3000': ' ', '\u2028': '\n', '\u2029': '\n', '\x0b': '\n', '\x0c': '\n',
    '\u200b': '', '\u200c': '', '\u200d': '', '\u2060': '', '\ufeff': '',
})
_DROP = re.compile(r'[^\t\n\x20-\x7E]+')


def normalize(text):
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = text.translate(_UNI_MAP)
    text = unicodedata.normalize('NFKD', text)   # é -> e + combining (dropped), ﬁ -> fi, ² -> 2, fullwidth -> ascii
    text = text.translate(_UNI_MAP)
    return _DROP.sub('', text)


# pre-tokenizer on normalized (still cased) text. camelCase / PascalCase / ACRONYMWord are split
# so every letter-chunk is either lower, Capitalized, or ALLCAPS.
_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d|'S|'T|'RE|'VE|'M|'LL|'D"""
    r"""| ?(?:[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+)"""
    r"""| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


class Tokenizer:
    SPECIAL_TOKENS = [
        '<|BOS|>', '<|EOS|>', '<|PAD|>', '<|UNK|>', '<|USER|>', '<|ASSISTANT|>',
        '<|CAP|>',    # next letter is uppercase
        '<|UPPER|>',  # following letter run is uppercase (until a non-letter or another marker)
    ]

    def __init__(self, vocab_size=1000):
        self.vocab_size = vocab_size
        self.base_size = len(ALPHABET)
        self.vocab = {i: c for i, c in enumerate(ALPHABET)}
        self.merges = []
        self.merge_ranks = {}
        self.special_tokens = {t: self.base_size + i for i, t in enumerate(self.SPECIAL_TOKENS)}
        self.cap_id = self.special_tokens['<|CAP|>']
        self.upper_id = self.special_tokens['<|UPPER|>']
        self.merge_id_offset = self.base_size + len(self.SPECIAL_TOKENS)
        self._cache = {}
        self._register_special_tokens()

    def _register_special_tokens(self):
        self.vocab.update({token_id: token for token, token_id in self.special_tokens.items()})
        self.vocab_size = max(self.vocab_size, max(self.vocab) + 1)

    def _reset_vocab(self):
        self.vocab = {i: c for i, c in enumerate(ALPHABET)}
        self.merges = []
        self.merge_ranks = {}
        self._cache = {}
        self._register_special_tokens()

    # ---------------------------------------------------------------- chunking
    def _chunks(self, text):
        """normalized cased text -> yields (marker_id | None, lowercase chunk)"""
        n = len(text)
        for m in _PATTERN.finditer(text):
            s = m.group(0)
            low = s.lower()
            if s == low:
                yield None, s
                continue
            letters = [c for c in s if c.isalpha()]
            if len(letters) > 1 and all(c.isupper() for c in letters):
                nxt = text[m.end()] if m.end() < n else ''
                if nxt.islower():
                    # UPPER would bleed into the following unmarked lowercase letters -> per-letter CAP
                    buf = ''
                    for c in low:
                        if c.isalpha():
                            if buf:
                                yield None, buf
                                buf = ''
                            yield self.cap_id, c
                        else:
                            buf += c
                    if buf:
                        yield None, buf
                else:
                    yield self.upper_id, low
            else:
                yield self.cap_id, low

    # ---------------------------------------------------------------- bpe
    def _merge_ids(self, ids):
        if len(ids) < 2:
            return ids
        while True:
            best_pair, best_rank = None, None
            for i in range(len(ids) - 1):
                r = self.merge_ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_pair, best_rank = (ids[i], ids[i + 1]), r
            if best_pair is None:
                return ids
            id1, id2 = best_pair
            new_id = self.merge_id_offset + best_rank
            new_ids, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == id1 and ids[i + 1] == id2:
                    new_ids.append(new_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids

    def _encode_chunk(self, chunk):
        cached = self._cache.get(chunk)
        if cached is None:
            cached = self._merge_ids([CHAR_TO_ID[c] for c in chunk])
            self._cache[chunk] = cached
        return cached

    def train_from_text(self, text):
        for t in self.SPECIAL_TOKENS:
            text = text.replace(t, ' ')
        text = normalize(text)

        word_freq = Counter(chunk for _, chunk in self._chunks(text))

        self._reset_vocab()

        words, freqs = [], []
        for w, f in word_freq.items():
            if len(w) >= 2:
                words.append([CHAR_TO_ID[c] for c in w])
                freqs.append(f)

        pair_counts = {}
        pair_positions = defaultdict(set)
        for w, seq in enumerate(words):
            f = freqs[w]
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                pair_counts[p] = pair_counts.get(p, 0) + f
                pair_positions[p].add(w)

        heap = [(-c, p[0], p[1]) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        target = self.vocab_size - self.merge_id_offset
        pbar = tqdm(total=max(target, 0), desc="BPE training", unit="merge")

        while len(self.merges) < target:
            best_pair, best_freq = None, 0
            while heap:
                neg_c, a, b = heapq.heappop(heap)
                p = (a, b)
                cur = pair_counts.get(p, 0)
                if cur != -neg_c or cur <= 0:
                    continue
                best_pair, best_freq = p, cur
                break
            if best_pair is None or best_freq < 2:
                break

            id1, id2 = best_pair
            new_id = self.merge_id_offset + len(self.merges)
            self.vocab[new_id] = self.vocab[id1] + self.vocab[id2]
            self.merges.append((id1, id2))
            self.merge_ranks[(id1, id2)] = len(self.merges) - 1

            for w in list(pair_positions.get(best_pair, ())):
                seq, f = words[w], freqs[w]
                new_seq, i = [], 0
                while i < len(seq):
                    if i + 1 < len(seq) and seq[i] == id1 and seq[i + 1] == id2:
                        left = new_seq[-1] if new_seq else None
                        right = seq[i + 2] if i + 2 < len(seq) else None
                        if left is not None:
                            lp = (left, id1)
                            pair_counts[lp] = pair_counts.get(lp, 0) - f
                            heapq.heappush(heap, (-pair_counts[lp], lp[0], lp[1]))
                        if right is not None:
                            rp = (id2, right)
                            pair_counts[rp] = pair_counts.get(rp, 0) - f
                            heapq.heappush(heap, (-pair_counts[rp], rp[0], rp[1]))
                        new_seq.append(new_id)
                        if left is not None:
                            np1 = (left, new_id)
                            pair_counts[np1] = pair_counts.get(np1, 0) + f
                            pair_positions[np1].add(w)
                            heapq.heappush(heap, (-pair_counts[np1], np1[0], np1[1]))
                        if right is not None:
                            np2 = (new_id, right)
                            pair_counts[np2] = pair_counts.get(np2, 0) + f
                            pair_positions[np2].add(w)
                            heapq.heappush(heap, (-pair_counts[np2], np2[0], np2[1]))
                        i += 2
                    else:
                        new_seq.append(seq[i])
                        i += 1
                words[w] = new_seq

            pair_counts[best_pair] = 0
            pair_positions.pop(best_pair, None)
            pbar.update(1)
        pbar.close()

    def train_from_file(self, file_path):
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read()
        self.train_from_text(text)

    # ---------------------------------------------------------------- encode / decode
    def encode(self, text):
        atomic = self.special_tokens
        pattern = "(" + "|".join(re.escape(t) for t in sorted(atomic, key=len, reverse=True)) + ")"
        ids = []
        for chunk in re.split(pattern, text):
            if not chunk:
                continue
            if chunk in atomic:
                ids.append(atomic[chunk])
                continue
            for marker, piece in self._chunks(normalize(chunk)):
                if marker is not None:
                    ids.append(marker)
                ids.extend(self._encode_chunk(piece))
        return ids

    def decode(self, tokens):
        id_to_special = {v: k for k, v in self.special_tokens.items()}
        out = []
        mode, started = None, False   # mode: None | 'cap' | 'upper'
        for t in tokens:
            if t == self.cap_id:
                mode = 'cap'
                continue
            if t == self.upper_id:
                mode, started = 'upper', False
                continue
            if t in id_to_special:
                mode = None
                out.append(id_to_special[t])
                continue
            s = self.vocab.get(t)
            if s is None:
                continue
            if mode is None:
                out.append(s)
                continue
            for c in s:
                if mode == 'cap':
                    if c.isalpha():
                        c = c.upper()
                        mode = None
                elif mode == 'upper':
                    if c.isalpha():
                        c = c.upper()
                        started = True
                    elif started:
                        mode = None
                out.append(c)
        return "".join(out)

    # ---------------------------------------------------------------- io
    def save(self, file_path):
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(f"{self.vocab_size}\n")
            for id1, id2 in self.merges:
                f.write(f"{id1} {id2}\n")

    def load(self, file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.read().splitlines()
        self.vocab_size = int(lines[0])
        self._reset_vocab()
        for idx, line in enumerate(lines[1:]):
            if not line:
                continue
            a, b = map(int, line.split())
            new_id = self.merge_id_offset + idx
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
            self.merges.append((a, b))
            self.merge_ranks[(a, b)] = idx
        self._cache = {}
        self._register_special_tokens()


if __name__ == "__main__":
    tokenizer = Tokenizer(vocab_size=1000)
    tokenizer.train_from_file("dataset/sample.txt")

    text = """
Away, you fool! it more becomes a man
Than gilt his trophy: the breasts of Hecuba,
When she did suckle Hector, look'd not lovelier
Than Hector's forehead when it spit forth blood
At Grecian sword, contemning. Tell Valeria,
We are fit to bid her welcome.
    """
    tokens = tokenizer.encode(text)
    print(f"Encoded: {tokens}, length: {len(tokens)}, char-token compression: {len(text)/len(tokens):.2f}")
    decoded_text = tokenizer.decode(tokens)
    print(f"Decoded: {decoded_text}")

    code = "def getHTTPResponse(x):  # x → y, “quoted” — naïve café 🚀 你好\n    return MAX_SIZE ≤ x ≠ None"
    print(f"Normalized: {normalize(code)}")
    print(f"Roundtrip : {tokenizer.decode(tokenizer.encode(code))}")
