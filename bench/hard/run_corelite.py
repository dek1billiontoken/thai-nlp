#!/usr/bin/env python3
"""OpenThai2.0-NLP-Core-Lite (pip `openthai2.0-nlp-core-lite`) on the hard set -> OUT_DIR/{sent,ner,seg}.jsonl"""
import json, sys
from pathlib import Path
import openthai_nlp_core_lite as cl

HERE = Path(__file__).resolve().parent
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)


def each(task):
    return [json.loads(l) for l in (HERE / "data" / f"{task}.jsonl").read_text(encoding="utf-8").splitlines()]


def write(task, rows):
    with (out / f"{task}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


write("sent", [{"id": r["id"], "sentences": cl.sent_tokenize(r["text"])} for r in each("sent")])
write("ner", [{"id": r["id"], "entities": [[e.start, e.end, e.label] for e in cl.ner(r["text"])]} for r in each("ner")])
write("seg", [{"id": r["id"], "words": [w for w in cl.tokenize(r["text"], keep_whitespace=False) if w.strip()]}
              for r in each("seg")])
print("written", out)
