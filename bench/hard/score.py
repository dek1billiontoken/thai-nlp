#!/usr/bin/env python3
"""Score systems on the hard set: python3 score.py SYSTEM_DIR [SYSTEM_DIR ...]

A system directory holds any of
  sent.jsonl {id, sentences: [str]}       boundary F1, whitespace ignored (as the sentseg benchmark)
  ner.jsonl  {id, entities: [[s, e, T]]}  exact-match entity F1
  seg.jsonl  {id, words: [str]}           share of constraints met ({..} kept whole, | split)
Results per domain and overall; one table per task."""
import json, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(p):
    return {r["id"]: r for r in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines()) if r}


def nows_len(s):
    return sum(1 for c in s if not c.isspace())


def sent_counts(gold, pred):
    t = gold["text"]
    L = nows_len(t)
    g = {nows_len(t[:e]) for e in gold["ends"]} - {0, L}
    p, acc = set(), 0
    for s in pred["sentences"]:
        acc += nows_len(s)
        if 0 < acc < L:
            p.add(acc)
    return len(g & p), len(p), len(g)


def ner_counts(gold, pred):
    g = {tuple(e) for e in gold["entities"]}
    p = {tuple(e) for e in pred["entities"]}
    return len(g & p), len(p), len(g)


def word_bounds(text, words):
    """Character offsets in `text` where the predicted words start or end (whitespace skipped)."""
    out, i = set(), 0
    for w in words:
        w = w.strip()
        if not w:
            continue
        j = text.find(w, i)
        if j < 0:
            raise ValueError(f"word {w!r} not found after {i} in {text!r}")
        out.update((j, j + len(w)))
        i = j + len(w)
    return out


def seg_counts(gold, pred):
    b = word_bounds(gold["text"], pred["words"])
    met = sum(1 for s in gold["split"] if s in b)
    met += sum(1 for a, e in gold["keep"] if not any(a < x < e for x in b))
    return met, len(gold["split"]) + len(gold["keep"])


def table(task, systems):
    gold = load(HERE / "data" / f"{task}.jsonl")
    doms = sorted({r["domain"] for r in gold.values()}) + ["all"]
    rows = []
    for sd in systems:
        f = Path(sd) / f"{task}.jsonl"
        if not f.exists():
            continue
        pred = load(f)
        acc = defaultdict(lambda: [0, 0, 0])
        for k, g in gold.items():
            c = {"sent": sent_counts, "ner": ner_counts, "seg": seg_counts}[task](g, pred[k])
            for d in (g["domain"], "all"):
                for i, v in enumerate(c):
                    acc[d][i] += v
        cells = []
        for d in doms:
            a = acc[d]
            if task == "seg":
                cells.append(100 * a[0] / max(a[1], 1))
            else:
                P, R = a[0] / max(a[1], 1), a[0] / max(a[2], 1)
                cells.append(200 * P * R / max(P + R, 1e-9))
        rows.append((Path(sd).name, cells))
    metric = {"sent": "boundary F1", "ner": "entity F1", "seg": "constraints met %"}[task]
    print(f"\n{task} ({metric}, {len(gold)} items)")
    print(f"{'system':28s}" + "".join(f"{d:>11s}" for d in doms))
    for name, cells in rows:
        print(f"{name:28s}" + "".join(f"{c:11.1f}" for c in cells))


if __name__ == "__main__":
    for task in ("sent", "ner", "seg"):
        table(task, sys.argv[1:])
