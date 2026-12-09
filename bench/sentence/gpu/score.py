# score.py MODEL_DIR BENCH_DIR OUT.json: boundary F1 of a fine-tuned checkpoint on every BENCH_DIR/*.jsonl
# (the 12 sentence sets of OpenThai2.0-NLP-Core-Benchmark), at several thresholds, on a GPU.
import json, glob, os, torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
import sys
D = sys.argv[1]
tok = AutoTokenizer.from_pretrained(D)
model = AutoModelForTokenClassification.from_pretrained(D).cuda().eval()
BOS, EOS = tok.cls_token_id, tok.sep_token_id
WINDOW, MARGIN = 256, 48

@torch.no_grad()
def token_logits(text):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    n, w = len(ids), WINDOW - 2
    out = [0.0] * n
    start = 0
    while start < n:
        end = min(start + w, n)
        x = torch.tensor([[BOS] + ids[start:end] + [EOS]], device="cuda")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            lg = model(input_ids=x).logits[0, 1:-1, 0].float().tolist()
        lo = start if start == 0 else start + MARGIN
        hi = n if end == n else end - MARGIN
        for i in range(lo, hi):
            out[i] = lg[i - start]
        if end == n:
            break
        start = end - 2 * MARGIN
    return offs, out

def nows_len(s):
    return sum(1 for c in s if not c.isspace())

def split_points(offs, lg, thr, win):
    sc = [(-1e30 if s == e else z) for (s, e), z in zip(offs, lg)]
    n, pts = len(sc), []
    for i, z in enumerate(sc):
        if z <= thr or any(sc[j] >= z for j in range(max(0, i - win), i)) \
                or any(sc[j] > z for j in range(i + 1, min(n, i + win + 1))):
            continue
        pts.append(offs[i][1])
    return pts

res = {}
for f in sorted(glob.glob(os.path.join(sys.argv[2], "*.jsonl"))):
    docs = [json.loads(l) for l in open(f, encoding="utf-8")]
    cache = [(d, token_logits(d["text"])) for d in docs]
    name = os.path.basename(f)[:-6]
    for thr in (-2.0, -1.5, -1.0, -0.5, 0.0):
        tp = npred = ngold = 0
        for d, (offs, lg) in cache:
            text = d["text"]; L = nows_len(text)
            gold = {nows_len(text[:e]) for e in d["ends"]} - {0, L}
            pred = {nows_len(text[:p]) for p in split_points(offs, lg, thr, 4)} - {0, L}
            tp += len(gold & pred); npred += len(pred); ngold += len(gold)
        P, R = tp / max(npred, 1), tp / max(ngold, 1)
        res.setdefault(str(thr), {})[name] = round(200 * P * R / max(P + R, 1e-9), 1)
json.dump(res, open(sys.argv[3], "w"), indent=1)
for thr, r in res.items():
    sets = ("alt", "pud", "sukity", "opus100")
    m = lambda v: sum(r[x + v] for x in sets) / 4
    print(thr, "ALL12 %.2f | spaced %.1f nospace %.1f asr %.1f" % (sum(r.values()) / 12, m(""), m("-nospace"), m("-asr")), flush=True)
