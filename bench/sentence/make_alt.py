# make_alt.py OUT.tsv|OUTDIR/ train.parquet...: ALT Parallel Corpus (mutiyama/alt, alt-parallel) Thai side.
# Articles listed in ALT_TEST_JSONL (benchmark ids) are dropped. OUT.tsv: training documents; OUTDIR/: dev jsonl.
import sys, json, random, unicodedata, pyarrow.parquet as pq
import os
out = sys.argv[1]; files = sys.argv[2:]
as_json = out.endswith('/')
bench_file = os.environ.get('ALT_TEST_JSONL', '')
bench = {json.loads(l)['id'].split('-', 1)[1] for l in open(bench_file, encoding='utf-8')} if bench_file else set()
arts = {}
for f in files:
    for idx, r in enumerate(pq.read_table(f).to_pylist()):
        th = (r['translation'] or {}).get('th')
        if not th or not th.strip(): continue
        arts.setdefault(r['SNT.URLID'], []).append((idx, th.strip()))
overlap = bench & set(arts); print('articles', len(arts), 'overlap with benchmark', len(overlap))
for k in overlap: del arts[k]
def nows(s): return ''.join(c for c in s if not c.isspace())
def asr(s): return ''.join(c for c in nows(s) if not unicodedata.category(c).startswith('P'))
random.seed(7); n = 0
if as_json:
    os.makedirs(out, exist_ok=True)
    fs = {v: open(os.path.join(out, f'alt{v}.jsonl'), 'w', encoding='utf-8') for v in ['', '-nospace', '-asr']}
    for k in sorted(arts):
        ss = [t for _, t in sorted(arts[k])]
        for v, f in [('', lambda x: x), ('-nospace', nows), ('-asr', asr)]:
            parts = [f(x) for x in ss]
            parts = [p for p in parts if p.strip()]
            text = (' ' if v == '' else '').join(parts); ends = []; pos = 0
            for i, p in enumerate(parts):
                pos += len(p); ends.append(pos)
                if v == '' and i < len(parts) - 1: pos += 1
            fs[v].write(json.dumps({'id': k, 'text': text, 'ends': ends}, ensure_ascii=False) + '\n')
    print('dev articles', len(arts)); sys.exit()
with open(out, 'w', encoding='utf-8') as o:
    for k in sorted(arts):
        ss = [t for _, t in sorted(arts[k])]
        i = 0
        while i < len(ss):
            c = ss[i:i + random.choice([2, 3, 4, 5, 6, 8, 10])]; i += len(c)
            if len(c) < 2: continue
            o.write('\t'.join([s + ' ' for s in c[:-1]] + c[-1:]) + '\n')
            o.write('\t'.join(nows(s) for s in c) + '\n')
            o.write('\t'.join(asr(s) for s in c) + '\n'); n += len(c)
print('sentences', n)
