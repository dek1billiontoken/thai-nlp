#!/bin/sh
# thai-nlp on the hard set -> $1/{sent,ner,seg}.jsonl
# needs: THAI_NLP_BIN, THAI_NLP_SENT_MODEL, THAI_NLP_SEG_BERT_MODEL (q8 files), PYTHON with torch+transformers,
#        NER_MODELS (dir with the three fine-tunes) and NER_COMMON (dir of common.py) for the NER ensemble
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$1; mkdir -p "$OUT"
python3 -c "import json;[print(json.loads(l)['text'].replace(chr(10),' ')) for l in open('$HERE/data/sent.jsonl')]" > "$OUT/sent.in"
"$THAI_NLP_BIN" sent --json --lines --file "$OUT/sent.in" > "$OUT/sent.out"
python3 - "$HERE/data/sent.jsonl" "$OUT/sent.out" > "$OUT/sent.jsonl" <<'PY'
import json, sys
g = [json.loads(l) for l in open(sys.argv[1])]; p = [json.loads(l) for l in open(sys.argv[2])]
assert len(g) == len(p)
for a, b in zip(g, p): print(json.dumps({"id": a["id"], "sentences": b["sentences"]}, ensure_ascii=False))
PY
python3 -c "import json;[print(json.loads(l)['text']) for l in open('$HERE/data/seg.jsonl')]" > "$OUT/seg.in"
"$THAI_NLP_BIN" seg-bert --json --file "$OUT/seg.in" > "$OUT/seg.out"
python3 - "$HERE/data/seg.jsonl" "$OUT/seg.out" > "$OUT/seg.jsonl" <<'PY'
import json, sys
g = [json.loads(l) for l in open(sys.argv[1])]; p = [json.loads(l) for l in open(sys.argv[2])]
assert len(g) == len(p)
for a, b in zip(g, p): print(json.dumps({"id": a["id"], "words": [w["text"] for w in b]}, ensure_ascii=False))
PY
"$PYTHON" -I "$HERE/run_ours_ner.py" "$OUT/ner.jsonl"
echo "written $OUT"
