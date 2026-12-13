#!/usr/bin/env python3
"""Training rows from the hand-annotated news and Wikipedia sentences (CoNLL-U, UD Thai-TUD conventions).

    python prep_hand.py --bench-root $BENCH_ROOT --out data/hand_rows.jsonl hand/*.conllu

The sentences were written and annotated by hand for this project (see hand/README.md). A sentence is dropped when it
shares a run of 32 or more characters (whitespace removed) with any benchmark test text, or when 30% or more of its
16-character shingles occur there. This is stricter than prep_data.py's filter for TUD (64 characters). A zero-tolerance
filter would drop most sentences for sharing one common 16-character phrase such as a ministry's name. Each kept
sentence becomes one row with src "hand" and conv "tud", in the format of prep_data.py.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_data import Shingles, read_conllu, read_test_texts, sha256_file, test_text_files  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-run", type=int, default=32, help="drop a sentence sharing this many characters in a row")
    ap.add_argument("--max-frac", type=float, default=0.3, help="... or this fraction of its 16-character shingles")
    ap.add_argument("files", type=Path, nargs="+")
    a = ap.parse_args()

    sh = Shingles()
    tests = test_text_files(a.bench_root)
    if not tests:
        raise SystemExit(f"no benchmark test files under {a.bench_root}")
    for f in tests:
        for t in read_test_texts(f):
            sh.add(t)
    sh.freeze()

    kept = dropped = 0
    seen = set()
    with a.out.open("w", encoding="utf-8") as fo:
        for f in a.files:
            for r in read_conllu(f):
                frac, run = sh.match(r["text"])
                if frac >= a.max_frac or run >= a.max_run or r["text"] in seen:
                    dropped += 1
                    continue
                seen.add(r["text"])
                kept += 1
                fo.write(json.dumps(dict(id=f"hand-{r['sid']}", src="hand", conv="tud", text=r["text"], words=r["words"],
                                         upos=r["upos"], head=r["head"], deprel=r["deprel"], clause_end=r["clause_end"]),
                                    ensure_ascii=False) + "\n")
    prov = {"files": {f.name: sha256_file(f) for f in a.files},
            "test_files": {str(f.relative_to(a.bench_root)): sha256_file(f) for f in tests},
            "max_run": a.max_run, "max_frac": a.max_frac, "kept": kept, "dropped_overlap_or_duplicate": dropped}
    a.out.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"kept": kept, "dropped": dropped}), file=sys.stderr)


if __name__ == "__main__":
    main()
