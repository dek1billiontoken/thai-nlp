# make_opus.py in.parquet out_dir name: OPUS-100 Thai side -> benchmark-style documents (10 sentences, one space),
# as written / nospace / asr. Same construction as the benchmark's build_testsets.py.
import sys, json, unicodedata, os
import pyarrow.parquet as pq

src, out, name = sys.argv[1:4]
th = [r["translation"]["th"] for r in pq.read_table(src).to_pylist()]
th = [t for t in th if t.strip()]

def join(sents):
    text, ends = "", []
    for k, s in enumerate(sents):
        s = s.strip()
        if k:
            text += " "
        text += s
        ends.append(len(text))
    return text, ends

DROP = {"nospace": lambda ch: ch.isspace(),
        "asr": lambda ch: ch.isspace() or unicodedata.category(ch).startswith("P")}

def derive(doc, drop):
    keep = [j for j, ch in enumerate(doc["text"]) if not drop(ch)]
    text = "".join(doc["text"][j] for j in keep)
    ends, k = [], 0
    for e in doc["ends"]:
        while k < len(keep) and keep[k] < e:
            k += 1
        if k and (not ends or ends[-1] < k):
            ends.append(k)
    if not ends or ends[-1] != len(text):
        ends = [x for x in ends if x < len(text)] + [len(text)]
    return {**doc, "text": text, "ends": ends}

docs = []
for i in range(0, len(th), 10):
    text, ends = join(th[i:i + 10])
    docs.append({"id": f"{name}-{i // 10:04d}", "text": text, "ends": ends, "register": "opus100"})
os.makedirs(out, exist_ok=True)
def dump(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
dump(os.path.join(out, f"{name}.jsonl"), docs)
for cond, drop in DROP.items():
    dump(os.path.join(out, f"{name}-{cond}.jsonl"), [derive(d, drop) for d in docs])
print(len(docs), "documents")
