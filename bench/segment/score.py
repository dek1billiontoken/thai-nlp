# score.py BIN MODEL gold.conllu... : word P/R/F1 per file (spaces ignored)
import sys, subprocess, os
bin_, model = sys.argv[1], sys.argv[2]
def read(p):
    sents, cur = [], []
    for line in open(p, encoding='utf-8'):
        line = line.rstrip('\n')
        if not line.strip():
            if cur: sents.append(cur); cur = []
            continue
        if line.startswith('#'): continue
        c = line.split('\t')
        if '-' in c[0] or '.' in c[0]: continue
        cur.append(c[1])
        if 'SpaceAfter=No' not in (c[9] if len(c) > 9 else ''): cur.append(' ')
    if cur: sents.append(cur)
    return [[w for w in s] for s in sents]
def spans(ws):
    out, i = set(), 0
    for w in ws:
        w = ''.join(w.split())
        if not w: continue
        out.add((i, i + len(w))); i += len(w)
    return out
env = dict(os.environ)
if model != '-': env['THAI_NLP_SEG_MODEL'] = model
else: env.pop('THAI_NLP_SEG_MODEL', None)
for g in sys.argv[3:]:
    sents = read(g)
    texts = [''.join(s).strip() for s in sents]
    sents = [s if s[-1] != ' ' else s[:-1] for s in sents]
    r = subprocess.run([bin_, 'segment', '--sep', '\x1f', '-'], input='\n'.join(texts) + '\n', capture_output=True, text=True, env=env)
    outs = r.stdout.split('\n')
    tp = np_ = ng = 0
    for s, o in zip(sents, outs):
        gs = spans(s); ps = spans([w for w in o.split('\x1f')])
        tp += len(gs & ps); np_ += len(ps); ng += len(gs)
    P = tp / max(np_, 1); R = tp / max(ng, 1); F = 2 * P * R / max(P + R, 1e-9)
    print(f"{os.path.basename(g):24s} n={len(sents):6d} P={P:.4f} R={R:.4f} F1={F:.4f}")
