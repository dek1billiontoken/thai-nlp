# sentscore.py DIR: boundary F1 of `thai-nlp sent` (THAI_NLP_SENT_MODEL) on every DIR/*.jsonl
# ({"text", "ends"} per document, the OpenThai2.0-NLP-Core-Benchmark sentseg format).
import json, subprocess, sys, glob, os
BIN = os.environ.get('THAI_NLP_BIN', 'thai-nlp')
d = sys.argv[1]
def nows(s): return ''.join(ch for ch in s if not ch.isspace())
for f in sorted(glob.glob(os.path.join(d, '*.jsonl'))):
    tp = np_ = ng = 0
    for line in open(f, encoding='utf-8'):
        doc = json.loads(line); text = doc['text']
        L = len(nows(text))
        gold, prev = set(), 0
        for e in doc['ends']:
            p = len(nows(text[:e]))
            if 0 < p < L: gold.add(p)
        r = subprocess.run([BIN, 'sent', '--json', '-'], input=text, capture_output=True, text=True)
        sents = json.loads(r.stdout)['sentences']
        pred, acc = set(), 0
        for s in sents:
            acc += len(nows(s))
            if 0 < acc < L: pred.add(acc)
        tp += len(gold & pred); np_ += len(pred); ng += len(gold)
    P = tp / max(np_, 1); R = tp / max(ng, 1)
    print(f"{os.path.basename(f):22s} P={100*P:5.1f} R={100*R:5.1f} F1={200*P*R/max(P+R,1e-9):5.1f}")
