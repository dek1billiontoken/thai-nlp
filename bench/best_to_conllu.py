#!/usr/bin/env python3
"""BEST-2010 parquet (Hugging Face nectec/best2009, train split) -> CoNLL-U.

Holds out every 10th file (sorted by name) as test, so no article is split.
Writes best-train.conllu and best-test.conllu next to the input. Needs pyarrow.
BEST-2010 is CC BY-NC-SA 3.0 (NECTEC): non-commercial use only.
"""
import os
import re
import sys

import pyarrow.parquet as pq

src = sys.argv[1]
rows = pq.read_table(src).to_pylist()
files = sorted({r["fname"] for r in rows})
test_files = {f for i, f in enumerate(files) if i % 10 == 0}
outdir = os.path.dirname(os.path.abspath(src))
out = {k: open(os.path.join(outdir, f"best-{k}.conllu"), "w", encoding="utf-8")
       for k in ("train", "test")}
for r in rows:
    chars, begins = r["char"], r["is_beginning"]
    if chars and chars[-1] == "\n":
        chars, begins = chars[:-1], begins[:-1]
    if not "".join(chars).strip():
        continue
    words, cur = [], ""
    for c, b in zip(chars, begins):
        if b and cur:
            words.append(cur)
            cur = ""
        cur += c
    if cur:
        words.append(cur)
    toks = []
    for w in words:  # whitespace inside a word becomes its own token
        toks += [p for p in re.split(r"(\s+)", w) if p] if w.strip() and w.strip() != w else [w]
    f = out["test" if r["fname"] in test_files else "train"]
    for i, w in enumerate(toks, 1):
        f.write(f"{i}\t{w.replace(chr(9), ' ')}\t_\tX\t_\t_\t_\t_\t_\tSpaceAfter=No\n")
    f.write("\n")
