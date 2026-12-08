# Convert word-per-|-separated lines (VISTEC/wisesight) to minimal CoNLL-U.
import sys, re, gzip
src, out = sys.argv[1], sys.argv[2]
op = gzip.open if src.endswith('.gz') else open
tag = re.compile(r'<msp value="[^"]*">(.*?)</msp>|<ne>(.*?)</ne>|<[^>]+>')
def clean(w):
    return tag.sub(lambda m: m.group(1) or m.group(2) or '', w)
n = 0
with op(src, 'rt', encoding='utf-8') as f, open(out, 'w', encoding='utf-8') as o:
    for line in f:
        line = line.rstrip('\n')
        # tags may contain |; strip tags first, keep the | separators
        words = [clean(w) for w in tag.sub(lambda m: (m.group(1) or m.group(2) or ''), line).split('|')]
        toks = []
        for w in words:
            if w.strip() == '':
                if toks: toks[-1][1] = True
                continue
            toks.append([w.strip(), False])
        if not toks: continue
        for i, (w, sp) in enumerate(toks, 1):
            o.write(f"{i}\t{w}\t_\t_\t_\t_\t_\t_\t_\t{'_' if sp else 'SpaceAfter=No'}\n")
        o.write('\n'); n += 1
print(out, n, file=sys.stderr)
