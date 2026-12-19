"""Vocab richness: % of word occurrences that get split inside, on the held-out 5 MB."""
import os, sys, regex as re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from bench import splits
from collections import Counter
_, held = splits()
WORD = re.compile(r'[a-z]+')

def split_rate(tok, ids, canon):
    bounds, pos = set(), 0
    for i in ids:
        pos += len(tok.vocab[i]); bounds.add(pos)
    tot = split = 0; types_split = Counter(); types = Counter()
    for m in WORD.finditer(canon):
        s, e = m.span(); tot += 1
        if any(b in bounds for b in range(s + 1, e)): split += 1
    return split / tot

for name in sys.argv[1:]:
    if name == 'v1_file':
        from tokenizer_v1 import Tokenizer as T1, normalize
        tok = T1(16384); tok.load(os.path.join(ROOT, 'datasets/tokenizer16k.txt'))
        canon = normalize(held)
    else:
        from tokenizer import Tokenizer
        tok = Tokenizer(); tok.load(os.path.join(ROOT, 'research/out', name + '.json'))
        canon = tok.prepare(held)
    ids = tok.encode(held)
    assert ''.join(tok.vocab[i] for i in ids) == canon
    whole = sum(1 for s in tok.vocab.values() if re.fullmatch(r' [a-z]+', s))
    print(f"{name:16s} words split: {split_rate(tok, ids, canon):.2%}   whole-word tokens ' word': {whole}")
