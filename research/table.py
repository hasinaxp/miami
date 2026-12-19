import json, glob, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
rows = [json.load(open(p)) for p in glob.glob(D + '/*.metrics.json')]
base = [r for r in rows if r['name'] == 'v1_file'][0]
print(f"{'name':16s} {'slice10':>10s} {'Δ':>7s} {'heldout':>9s} {'Δ':>7s} {'c/tok':>6s} {'tok/w':>6s} {'nl_toks':>7s} {'used':>6s} {'≤5use':>6s} {'renyi':>6s} {'multiw':>6s} roundtrip")
for r in sorted(rows, key=lambda r: -r['slice10']['tokens']):
    s, h = r['slice10'], r['heldout']
    print(f"{r['name']:16s} {s['tokens']:>10,} {s['tokens']/base['slice10']['tokens']-1:>+7.1%} {h['tokens']:>9,} "
          f"{h['tokens']/base['heldout']['tokens']-1:>+7.1%} {s['raw_chars_per_token']:6.2f} {s['tokens_per_word']:6.3f} "
          f"{s['newline_tokens']:>7,} {s['vocab_used']:>6} {s['vocab_used_le5']:>6} {s['renyi_2.5_eff']:6.3f} "
          f"{r.get('multiword_tokens', '-'):>6} {s['roundtrip_ok']}/{h['roundtrip_ok']}")
