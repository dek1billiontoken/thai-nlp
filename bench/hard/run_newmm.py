#!/usr/bin/env python3
"""PyThaiNLP newmm word segmentation on the hard set (reference) -> OUT_DIR/seg.jsonl"""
import json, sys
from pathlib import Path
from pythainlp.tokenize import word_tokenize

HERE = Path(__file__).resolve().parent
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
with (out / "seg.jsonl").open("w", encoding="utf-8") as f:
    for line in (HERE / "data" / "seg.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        words = [w for w in word_tokenize(r["text"], engine="newmm") if w.strip()]
        f.write(json.dumps({"id": r["id"], "words": words}, ensure_ascii=False) + "\n")
print("written", out)
