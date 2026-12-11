#!/usr/bin/env python3
"""Raw Thai text -> words, UPOS, heads, deprels (+ clause units) with a trained checkpoint.

    python predict.py --ckpt runs/e5l/best_comp.pt --text "ฉันกินข้าวที่บ้าน" --convention short
    python predict.py --ckpt runs/e5l/best_comp.pt --input lines.txt --format conllu > out.conllu

--convention: tud | vistec | ws | khm | short (tud 0.6 + ws 0.4, Core-Lite's mix) | long (vistec) | minimal (khm)
              | all | a weighted mix such as "tud:0.5,vistec:0.5" (per-character probabilities are averaged).
--ckpt:       one checkpoint, or several separated by commas (a.pt,b.pt,c.pt): an ensemble that averages boundary / UPOS / head /
              relation / clause-end probabilities (each model runs its own encoder on the same text).
--format:     json (one object per input line) | conllu | words (words joined by '|').
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thai_rules import clause_units  # noqa: E402
from train_joint import load_parsers  # noqa: E402


def to_conllu(i: int, text: str, r: dict) -> str:
    lines = [f"# sent_id = {i}", f"# text = {text}"]
    n = len(r["words"])
    for k, (w, (a, z)) in enumerate(zip(r["words"], r["spans"])):
        nxt = r["spans"][k + 1][0] if k + 1 < n else len(text)
        misc = "_" if (k + 1 == n or text[z:nxt][:1].isspace()) else "SpaceAfter=No"
        lines.append("\t".join([str(k + 1), w, "_", r.get("upos", ["_"] * n)[k], "_", "_", str(r.get("head", ["_"] * n)[k]),
                                r.get("deprel", ["_"] * n)[k], "_", misc]))
    return "\n".join(lines) + "\n\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="checkpoint, or a comma-separated list for an ensemble")
    ap.add_argument("--text")
    ap.add_argument("--input", help="file with one text per line (default: stdin)")
    ap.add_argument("--convention", default="short")
    ap.add_argument("--thr", type=float, default=0.5, help="boundary probability threshold")
    ap.add_argument("--no-parse", action="store_true", help="word segmentation only")
    ap.add_argument("--format", choices=["json", "conllu", "words"], default="json")
    ap.add_argument("--clause-mode", choices=["tree", "head"], default="tree",
                    help="clause units from the predicted tree (README rules) or from the direct clause-end head")
    ap.add_argument("--device")
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    texts = [a.text] if a.text is not None else [l.rstrip("\n") for l in (open(a.input, encoding="utf-8") if a.input else sys.stdin)]
    texts = [t for t in texts if t.strip()]
    p = load_parsers(a.ckpt, a.device, a.bs)
    res = p.parse(texts, conv=a.convention, thr=a.thr, parse=not a.no_parse)
    for i, (t, r) in enumerate(zip(texts, res)):
        if not a.no_parse:
            if a.clause_mode == "tree":
                units = clause_units(r["upos"], r["head"], r["deprel"])
            else:
                ends = [k + 1 for k, e in enumerate(r["clause_end"]) if e] or [len(r["words"])]
                if ends[-1] != len(r["words"]):
                    ends.append(len(r["words"]))
                units = list(zip([0] + ends[:-1], ends))
            r["clauses"] = [t[r["spans"][x][0]:r["spans"][y - 1][1]] for x, y in units]
        if a.format == "words":
            print("|".join(r["words"]))
        elif a.format == "conllu":
            sys.stdout.write(to_conllu(i, t, r))
        else:
            print(json.dumps({"text": t, "convention": a.convention, **r}, ensure_ascii=False))


if __name__ == "__main__":
    main()
