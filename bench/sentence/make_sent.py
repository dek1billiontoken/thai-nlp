# make_sent.py in.conllu out.tsv [devdir]: TUD sentences -> documents (tab-separated sentences),
# three variants each: as written, no whitespace, no whitespace and no punctuation.
import sys, random, unicodedata, json, os
src, out = sys.argv[1], sys.argv[2]
dev = sys.argv[3] if len(sys.argv) > 3 else None
docs, cur, fname = [], [], None
for line in open(src, encoding='utf-8'):
    if line.startswith('# filename'):
        f = line.split('=', 1)[1].strip()
        if f != fname and cur: docs.append(cur); cur = []
        fname = f
    elif line.startswith('# text'):
        cur.append(line.split('=', 1)[1].strip())
if cur: docs.append(cur)
random.seed(5)
reps = int(os.environ.get('REPS', '1'))
flat = [x for d in docs for x in d]
docs = []
for r in range(reps):
    random.shuffle(flat); docs.append(list(flat))
chunks = []
for d in docs:
    i = 0
    while i < len(d):
        n = random.choice([2, 2, 3, 3, 4, 5, 6, 8, 10])
        chunks.append(d[i:i + n]); i += n
def nows(s): return ''.join(c for c in s if not c.isspace())
def asr(s): return ''.join(c for c in nows(s) if not unicodedata.category(c).startswith('P'))
variants = {'': lambda ss: [s + ' ' for s in ss[:-1]] + ss[-1:], '-nospace': lambda ss: [nows(s) for s in ss], '-asr': lambda ss: [asr(s) for s in ss]}
if dev is None:
    with open(out, 'w', encoding='utf-8') as o:
        for c in chunks:
            for f in variants.values():
                o.write('\t'.join(f(c)) + '\n')
    print(len(docs), 'files', len(chunks), 'chunks', sum(map(len, chunks)), 'sentences')
else:
    for name, f in variants.items():
        with open(os.path.join(dev, f'tud{name}.jsonl'), 'w', encoding='utf-8') as o:
            for k, c in enumerate(chunks):
                ss = [x for x in f(c) if x.strip()]
                text = ''.join(ss); ends = []; p = 0
                for x in ss: p += len(x); ends.append(p)
                o.write(json.dumps({'id': f'tud-{k}', 'text': text, 'ends': ends}, ensure_ascii=False) + '\n')
    print('dev', len(chunks), 'docs')
