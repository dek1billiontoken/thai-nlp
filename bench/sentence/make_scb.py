# make_scb.py train.parquet OUT.tsv N: N one-sentence pairs of scb-mt-en-th-2020 (English side is one sentence)
# joined into training documents, three variants each.
import sys, re, random, unicodedata, pyarrow.parquet as pq
src, out, n_want = sys.argv[1], sys.argv[2], int(sys.argv[3])
t = pq.read_table(src).to_pylist()
multi = re.compile(r'[.!?]["\')\]]?\s+["\'(\[]?[A-Z0-9]')
one = []
for r in t:
    en, th = r['translation']['en'].strip(), r['translation']['th'].strip()
    if not th or not en or multi.search(en) or '\n' in th or '\t' in th: continue
    if not re.search(r'[.!?]["\')\]]?$', en): continue   # a full sentence
    th = th.replace('ํา', 'ำ')
    if len(th) < 8: continue
    one.append((r['subdataset'], th))
random.seed(11); random.shuffle(one)
from collections import Counter; print(len(one), Counter(s for s, _ in one).most_common())
one = [x for _, x in one[:n_want]]
def nows(s): return ''.join(c for c in s if not c.isspace())
def asr(s): return ''.join(c for c in nows(s) if not unicodedata.category(c).startswith('P'))
i = 0
with open(out, 'w', encoding='utf-8') as o:
    while i < len(one):
        c = one[i:i + random.choice([2, 3, 4, 5, 6, 8, 10])]; i += len(c)
        if len(c) < 2: continue
        o.write('\t'.join([s + ' ' for s in c[:-1]] + c[-1:]) + '\n')
        o.write('\t'.join(nows(s) for s in c) + '\n')
        o.write('\t'.join(asr(s) for s in c) + '\n')
