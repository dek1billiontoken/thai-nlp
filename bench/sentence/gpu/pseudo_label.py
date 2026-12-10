# label FineWeb-2 Thai documents with a trained teacher: confident ends, confident non-ends, rest ignored
import os, sys, json, glob, math, time, torch, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForTokenClassification
# pseudo_label.py TEACHER_DIR OUT.jsonl N FINEWEB_SHARD.parquet TEST_SENTENCES.json
# Labels N FineWeb-2 Thai documents with a trained teacher for train.py (TN_PSEUDO_FILES).
TEACHER, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
SHARD, TESTS = sys.argv[4], sys.argv[5]
SKIP = 0
HI, LO, WIN, W, MARGIN = 0.5, -3.0, 4, 254, 48
tests = json.load(open(TESTS, encoding="utf-8"))
K = 16
bad = set()
for t in tests:
    t = "".join(t.split())
    for i in range(0, max(1, len(t) - K + 1)):
        if len(t) >= K: bad.add(t[i:i + K])
def thai_ratio(s):
    th = sum(1 for c in s if "฀" <= c <= "๿"); ns = sum(1 for c in s if not c.isspace())
    return th / max(ns, 1)
import re
BLOCK = re.compile(r"โป๊|โป้|เย็ด|เยด|หี|ควย|xxx|porn|sex|av|คาสิโน|บาคาร่า|สล็อต|แทงบอล|หวยออนไลน์|ufabet|เว็บพนัน|เครดิตฟรี|ยาเสียสาว|ยานอนหลับ", re.I)
def clean(t):
    if BLOCK.search(t): return False
    if max((len(x) for x in t.split()), default=0) > 250: return False
    return True
def overlaps(doc):
    t = "".join(doc.split())
    return any(t[i:i + K] in bad for i in range(0, len(t) - K + 1))
docs, seen, dropped = [], set(), 0
f = SHARD
pf = pq.ParquetFile(f); idx = 0
for b in pf.iter_batches(columns=["text"], batch_size=5000):
    for t in b.column(0).to_pylist():
        idx += 1
        if idx <= SKIP: continue
        t = t.strip()
        if not (200 <= len(t) <= 3000) or thai_ratio(t) < 0.6 or not clean(t): continue
        h = hash(t[:200])
        if h in seen: continue
        seen.add(h)
        if overlaps(t): dropped += 1; continue
        docs.append(t)
    if len(docs) >= N: break
docs = docs[:N]
print(f"{len(docs)} docs ({dropped} dropped for test overlap), read {idx}", flush=True)
tok = AutoTokenizer.from_pretrained(TEACHER)
model = AutoModelForTokenClassification.from_pretrained(TEACHER).cuda().eval().to(torch.bfloat16)
BOS, EOS, PAD = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
t0 = time.time()
with open(OUT, "w", encoding="utf-8") as out:
    for k0 in range(0, len(docs), 512):
        part = docs[k0:k0 + 512]
        enc = tok(part, add_special_tokens=False, return_offsets_mapping=True)
        wins = []  # (doc, start, end, lo, hi)
        for d, ids in enumerate(enc["input_ids"]):
            n, s = len(ids), 0
            while True:
                e = min(s + W, n)
                wins.append((d, s, e, s if s == 0 else s + MARGIN, n if e == n else e - MARGIN))
                if e == n: break
                s = e - 2 * MARGIN
        logits = [[0.0] * len(ids) for ids in enc["input_ids"]]
        wins.sort(key=lambda w: w[2] - w[1])
        for b0 in range(0, len(wins), 128):
            bw = wins[b0:b0 + 128]; m = max(e - s for _, s, e, _, _ in bw) + 2
            x = torch.full((len(bw), m), PAD); a = torch.zeros((len(bw), m), dtype=torch.long)
            for r, (d, s, e, _, _) in enumerate(bw):
                seq = [BOS] + enc["input_ids"][d][s:e] + [EOS]
                x[r, :len(seq)] = torch.tensor(seq); a[r, :len(seq)] = 1
            with torch.no_grad():
                lg = model(input_ids=x.cuda(), attention_mask=a.cuda()).logits[..., 0].float().cpu().tolist()
            for r, (d, s, e, lo, hi) in enumerate(bw):
                for i in range(lo, hi): logits[d][i] = lg[r][i - s + 1]
        for d, text in enumerate(part):
            if not all(math.isfinite(z) for z in logits[d]):
                continue  # bfloat16 overflow on a few odd documents: a NaN target would poison training
            offs = enc["offset_mapping"][d]; sc = [(-1e30 if s == e else z) for (s, e), z in zip(offs, logits[d])]
            n = len(sc); ends, unk, soft = [], [], []
            for i, z in enumerate(sc):
                if z > -6.0 and offs[i][1] < len(text.rstrip()) and offs[i][0] != offs[i][1]:
                    soft.append([offs[i][1], round(z, 2)])
                if z <= LO: continue
                peak = z > HI and not any(sc[j] >= z for j in range(max(0, i - WIN), i)) and not any(sc[j] > z for j in range(i + 1, min(n, i + WIN + 1)))
                p = offs[i][1]
                if p >= len(text.rstrip()): continue
                (ends if peak else unk).append(p)
            out.write(json.dumps({"text": text, "ends": ends, "unknown": unk, "soft": soft}, ensure_ascii=False) + "\n")
        print(f"{k0 + len(part)} labelled ({time.time()-t0:.0f}s)", flush=True)
