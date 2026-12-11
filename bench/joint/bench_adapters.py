#!/usr/bin/env python3
"""Evaluation adapters: run a checkpoint through each benchmark in its own expected format and score it with the
benchmark's own scoring code.

    python bench_adapters.py --ckpt runs/e5l/best_comp.pt --task dev      --dev-jsonl data/dev.jsonl --tud-dev data/raw/th_tud-ud-dev.conllu
    python bench_adapters.py --ckpt ... --task postag|depparse|conparse|clauseseg --ot2 <ot2 dir> [--limit N]
    python bench_adapters.py --ckpt ... --task wordseg --wordseg <WordSeg benchmark dir> [--limit N]
    python bench_adapters.py --ckpt ... --task all ...
    python bench_adapters.py --ckpt ... --task dev-syntax --ot2 <ot2 dir> --tud-dev data/raw/th_tud-ud-dev.conllu \
           --conventions "short;tud;tud:0.8,ws:0.2"      # UPOS / UAS / LAS / clause F1 per convention, from raw dev text

--ckpt may be a comma-separated list (a.pt,b.pt,c.pt): an ensemble (see train_joint.Ensemble).
--clause-rules official|ours: clause units from a predicted tree with the benchmark's own functions (build_testsets.edu_spans,
default) or with thai_rules.clause_units (identical on the gold TUD dev trees).

--limit N scores only the first N lines/sentences of every set (plumbing check); without it the benchmark's own
scorer runs on the whole benchmark. TEST SETS ARE FOR REPORTING ONLY: do not pick checkpoints, thresholds or
conventions with them (use --task dev for that). --convention is one setting for every set ("fixed setting");
--convention-map "tud=tud,pud=long,..." is the dev-calibrated setting and must be reported as such.
Outputs (benchmark file layouts) go to --out/<task>/<name>/.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from thai_rules import clause_units, tree_to_penn  # noqa: E402
from train_joint import align_words, load_parsers, read_jsonl  # noqa: E402

PURGE = ("benchmark", "bench", "scoring", "build_testsets", "thaiws", "fetch_sources", "score")


def import_bench(d: Path):
    """Each benchmark folder has its own benchmark.py / bench.py / scoring/: import one at a time."""
    for m in [m for m in sys.modules if m.split(".")[0] in PURGE]:
        del sys.modules[m]
    sys.path.insert(0, str(d))
    try:
        b = importlib.import_module("benchmark")
        bench = sys.modules.get("bench")
        sc = importlib.import_module("scoring.conllu") if (d / "scoring").exists() else None
        metrics = importlib.import_module("scoring.metrics") if (d / "scoring").exists() else None
        spans = importlib.import_module("scoring.eval_spans") if (d / "scoring").exists() else None
    finally:
        sys.path.remove(str(d))
    return b, bench, sc, metrics, spans


class Cache:
    """Parses every distinct text once; the benchmark callbacks are dictionary look-ups."""

    def __init__(self, parser, conv, thr=0.5):
        self.p, self.conv, self.thr, self.d, self.g = parser, conv, thr, {}, {}

    def fill(self, texts):
        todo = sorted({t for t in texts if t not in self.d})
        for t, r in zip(todo, self.p.parse(todo, conv=self.conv, thr=self.thr)):
            self.d[t] = r

    def fill_gold(self, pairs):  # (words, text)
        todo = [(tuple(w), t) for w, t in pairs if (tuple(w), t) not in self.g]
        todo = sorted(set(todo), key=lambda x: x[1])
        if todo:
            res = self.p.parse([t for _, t in todo], conv=self.conv, thr=self.thr, forced=[list(w) for w, _ in todo])
            for k, r in zip(todo, res):
                self.g[k] = r


# ------------------------------------------------------------------------------------------ POS / dependencies
def run_syntax(task, a, parser, cache):
    ot2 = Path(a.ot2) / ("postag" if task == "postag" else "depparse")
    b, bench, sc, metrics, _ = import_bench(ot2)
    sets = bench.SYN_SETS
    if not a.limit and not all((ot2 / "data" / "syntax" / f"{st}.conllu").exists() for st in sets):
        sys.modules["build_testsets"].prepare()  # the benchmark's own first-run download of `tudp`
    sets = [st for st in sets if (ot2 / "data" / "syntax" / f"{st}.conllu").exists()]
    gold = {st: sc.read_conllu(ot2 / "data" / "syntax" / f"{st}.conllu") for st in sets}
    if a.limit:
        gold = {st: g[: a.limit] for st, g in gold.items()}
    raw_texts = [s.text for g in gold.values() for s in g]
    cache.fill(raw_texts)
    text_of = {tuple(w.form for w in s.words): s.text for g in gold.values() for s in g}
    if a.mode in ("gold", "both"):
        cache.fill_gold([([w.form for w in s.words], s.text) for g in gold.values() for s in g])

    def fn(words):
        r = cache.g[(tuple(words), text_of[tuple(words)])]
        return [(h, d) for h, d in zip(r["head"], r["deprel"])] if task == "depparse" else list(r["upos"])

    def raw(text):
        r = cache.d[text]
        if task == "depparse":
            return [(w, h, d) for w, h, d in zip(r["words"], r["head"], r["deprel"])]
        return list(zip(r["words"], r["upos"]))

    folder = Path(a.out) / task / a.name
    use_gold, use_raw = a.mode in ("gold", "both"), a.mode in ("raw", "both")
    if not a.limit:
        b.write_outputs(folder, fn if use_gold else None, raw if use_raw else None)
        scores = b.scores_of(folder)
        return {"official_scorer": scores, "outputs": str(folder)}
    # subset: same file layout, same scoring functions
    res = {}
    for st, g in gold.items():
        for mode in (["gold"] if use_gold else []) + (["raw"] if use_raw else []):
            sents = []
            for s in g:
                if mode == "gold":
                    out = fn([w.form for w in s.words])
                    words = [sc.Word(form=w.form, misc=w.misc) for w in s.words]
                else:
                    items = raw(s.text)
                    spans = [x for x in cache.d[s.text]["spans"]]
                    words = sc.words_from_spans(s.text, spans)
                    out = [x[1:] if task == "depparse" else x[1] for x in items]
                for w, o in zip(words, out):
                    if task == "postag":
                        w.upos = o
                    else:
                        w.head, w.deprel = int(o[0]), str(o[1])
                sents.append(sc.Sentence(words, list(s.comments)))
            p = folder / "syntax" / f"{st}.{mode}.conllu"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes("".join(sc.format_sentence(x) for x in sents).encode("utf-8"))
            cnt = metrics.corpus_counts(g, sents, mode == "gold")
            res[f"{st}.{mode}"] = {k: round(v, 2) for k, v in metrics.summarize(cnt, mode == "gold").items()}
    return {"subset_scores": res, "outputs": str(folder)}


# ------------------------------------------------------------------------------------------ clauses
def official_rules(ot2):
    """(the clauseseg benchmark's own build_testsets module with clause_heads / edu_spans / edu_ends, its scoring.conllu)."""
    _, _, sc, _, _ = import_bench(Path(ot2) / "clauseseg")
    return sys.modules["build_testsets"], sc


def official_units(rules, r):
    """Our predicted tree as the benchmark's sentence object, then its edu_spans."""
    bt, sc = rules
    words = [sc.Word(form=w, upos=u, head=int(h), deprel=d) for w, u, h, d in zip(r["words"], r["upos"], r["head"], r["deprel"])]
    return bt.edu_spans(sc.Sentence(words, []))


def clause_pieces(text, r, mode, rules=None):
    n = len(r["words"])
    if n == 0:
        return [text]
    if mode == "tree":
        units = official_units(rules, r) if rules is not None else clause_units(r["upos"], r["head"], r["deprel"])
    else:
        ends = [k + 1 for k, e in enumerate(r["clause_end"]) if e]
        if not ends or ends[-1] != n:
            ends.append(n)
        units = list(zip([0] + ends[:-1], ends))
    return [text[r["spans"][x][0]:r["spans"][y - 1][1]] for x, y in units]


def run_clause(a, parser, cache):
    ot2 = Path(a.ot2) / "clauseseg"
    b, bench, sc, _, spans = import_bench(ot2)
    rules = (sys.modules["build_testsets"], sc) if a.clause_rules == "official" else None

    def fn(text):
        cache.fill([text]) if text not in cache.d else None
        return clause_pieces(text, cache.d[text], a.clause_mode, rules)

    folder = Path(a.out) / "clauseseg" / a.name
    if not a.limit:
        cache.fill([d["text"] for st in bench.EDU_SETS for d in bench.load_jsonl(bench.DATA / "clauses" / f"{st}.jsonl")])
        b.write_outputs(folder, fn)
        return {"official_scorer": b.scores_of(folder), "outputs": str(folder)}
    res = {}
    for st in bench.EDU_SETS:
        docs = bench.load_jsonl(bench.DATA / "clauses" / f"{st}.jsonl")[: a.limit]
        cache.fill([d["text"] for d in docs])
        cnt = []
        rows = []
        for d in docs:
            pos, ends = 0, []
            for piece in fn(d["text"]):
                k = d["text"].find(piece.strip(), pos)
                pos = k + len(piece.strip())
                ends.append(pos)
            rows.append({"id": d["id"], "ends": ends})
            cnt.append(spans.sentence_counts(d["text"], d["ends"], ends))
        p = folder / "clauses" / f"{st}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        s = spans.sentence_summary(cnt)
        res[st] = {k: round(v, 2) for k, v in s.items()}
    return {"subset_scores": res, "outputs": str(folder)}


# ------------------------------------------------------------------------------------------ constituency
def run_penn(a, parser, cache):
    ot2 = Path(a.ot2) / "conparse"
    b, bench, sc, _, _ = import_bench(ot2)
    gold = bench.load_jsonl(bench.DATA / "penn" / "tud.jsonl")
    if a.limit:
        gold = gold[: a.limit]
    cache.fill([g["text"] for g in gold])
    use_gold = a.mode in ("gold", "both")
    if use_gold:
        cache.fill_gold([(g["words"], g["text"]) for g in gold])
    text_of = {tuple(g["words"]): g["text"] for g in gold}

    def tree(r):
        return tree_to_penn(r["words"], r["upos"], r["head"], r["deprel"])

    def fn(words):
        return tree(cache.g[(tuple(words), text_of[tuple(words)])])

    def raw(text):
        return tree(cache.d[text])

    folder = Path(a.out) / "conparse" / a.name
    if not a.limit:
        b.write_outputs(folder, fn if use_gold else None, raw if a.mode in ("raw", "both") else None)
        return {"official_scorer": b.scores_of(folder), "outputs": str(folder), "note": "converter is NOT tud-ptb v3"}
    # subset: write the files, count brackets like bench.Penn on the sentences given
    gsent = {s.sent_id: s for s in sc.read_conllu(bench.DATA / "syntax" / "tud.conllu")}
    res = {}
    for mode in (["gold"] if use_gold else []) + (["raw"] if a.mode in ("raw", "both") else []):
        rows, tp = [], np.zeros(3)
        for g in gold:
            t = fn(g["words"]) if mode == "gold" else raw(g["text"])
            words, brs = bench.penn_brackets(t)
            rows.append({"sent_id": g["sent_id"], "words": words, "brackets": brs})
            if mode == "gold":
                pb, gb = {tuple(x) for x in brs}, {tuple(x) for x in g["brackets"]}
            else:
                pb = bench.Penn._to_chars(brs, bench._chars(words))
                gb = bench.Penn._to_chars(g["brackets"], bench._nows_spans(gsent[g["sent_id"]]))
            tp += [len(pb & gb), len(pb), len(gb)]
        P, R = tp[0] / max(tp[1], 1), tp[0] / max(tp[2], 1)
        res[mode] = {"precision": round(100 * P, 2), "recall": round(100 * R, 2), "f1": round(200 * P * R / max(P + R, 1e-9), 2)}
        p = folder / "penn" / f"tud.{mode}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {"subset_scores": res, "outputs": str(folder), "note": "converter is NOT tud-ptb v3"}


# ------------------------------------------------------------------------------------------ word segmentation
SEG_SETS = ["tud", "pud", "ws160", "vistec", "bestdd", "orchidndd", "khm"]


def run_wordseg(a, parser):
    wd = Path(a.wordseg)
    b, _, _, _, _ = import_bench(wd)
    thaiws = sys.modules["thaiws"]
    cmap = dict(x.split("=") for x in a.convention_map.split(",")) if a.convention_map else {}
    folder = Path(a.out) / "wordseg" / a.name
    folder.mkdir(parents=True, exist_ok=True)
    res = {}
    for st in SEG_SETS:
        rows = thaiws.load_set(st)
        if a.limit:
            rows = rows[: a.limit]
        conv = cmap.get(st, a.convention)
        out = parser.parse([r["text"] for r in rows], conv=conv, thr=a.thr, parse=False)
        preds = [{"id": r["id"], "tokens": o["words"]} for r, o in zip(rows, out)]
        (folder / f"{st}.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in preds), encoding="utf-8")
        res[st] = {"convention": conv, "word_f1": round(float(thaiws.f1(thaiws.word_counts(rows, preds).sum(0))), 2),
                   "boundary_f1": round(float(thaiws.f1(thaiws.boundary_counts(rows, preds).sum(0))), 2)}
    res["mean7"] = {k: round(float(np.mean([res[s][k] for s in SEG_SETS])), 2) for k in ("word_f1", "boundary_f1")}
    if not a.limit:
        print("running the benchmark's own evaluate() on the stored predictions", file=sys.stderr)
        res["official"] = b.evaluate(predictions=folder, name=a.name, save=False)
    return {"scores": res, "outputs": str(folder)}


# ------------------------------------------------------------------------------------------ dev (selection)
def run_dev(a, parser, cache):
    """TUD dev through the benchmark's scorer (raw text), and the segmentation dev sets through thaiws."""
    ot2 = Path(a.ot2)
    _, _, sc, metrics, _ = import_bench(ot2 / "depparse")
    gold = sc.read_conllu(a.tud_dev)
    if a.limit:
        gold = gold[: a.limit]
    res = {}
    for conv_name in (a.convention, "tud"):
        out = parser.parse([s.text for s in gold], conv=conv_name, thr=a.thr)
        sents = []
        for s, r in zip(gold, out):
            words = sc.words_from_spans(s.text, r["spans"])
            for w, u, h, d in zip(words, r["upos"], r["head"], r["deprel"]):
                w.upos, w.head, w.deprel = u, h, d
            sents.append(sc.Sentence(words, list(s.comments)))
        cnt = metrics.corpus_counts(gold, sents, False)
        res[f"tud-dev raw, convention={conv_name}"] = {k: round(v, 2) for k, v in metrics.summarize(cnt, False).items()}
        # clause units from the predicted tree vs from the gold tree (README rules), boundary F1 in characters
    # segmentation dev sets with the WordSeg benchmark's scorer
    if a.wordseg and a.dev_jsonl:
        _, _, _, _, _ = import_bench(Path(a.wordseg))
        thaiws = sys.modules["thaiws"]
        dev = read_jsonl(a.dev_jsonl)
        for c in ("vistec", "ws", "khm"):
            rows_in = [r for r in dev if r["conv"] == c][: a.limit or 10 ** 9]
            if not rows_in:
                continue
            rows = [{"id": i, "text": r["text"], "gold": [list(x) for x in align_words(r["text"], r["words"])]} for i, r in enumerate(rows_in)]
            out = parser.parse([r["text"] for r in rows], conv=c, thr=a.thr, parse=False)
            preds = [{"id": r["id"], "tokens": o["words"]} for r, o in zip(rows, out)]
            res[f"{c}-dev seg, convention={c}"] = {"lines": len(rows), "word_f1": round(float(thaiws.f1(thaiws.word_counts(rows, preds).sum(0))), 2),
                                                 "boundary_f1": round(float(thaiws.f1(thaiws.boundary_counts(rows, preds).sum(0))), 2)}
    return {"dev_scores": res}


def split_conventions(spec: str) -> list[str]:
    """'short,tud,tud:0.8,ws:0.2' or 'short;tud;tud:0.8,ws:0.2' -> ['short', 'tud', 'tud:0.8,ws:0.2'].
    With ';' it is a plain split; otherwise consecutive weighted parts ('name:weight') are one mixture."""
    if ";" in spec:
        return [x.strip() for x in spec.split(";") if x.strip()]
    out, mix = [], []
    for part in [x.strip() for x in spec.split(",") if x.strip()]:
        if ":" in part:
            mix.append(part)
            continue
        if mix:
            out.append(",".join(mix))
            mix = []
        out.append(part)
    if mix:
        out.append(",".join(mix))
    return out


def run_dev_syntax(a, parser, cache):
    """TUD dev from raw text for every convention in --conventions: UPOS / UAS / LAS F1 (the benchmark's scorer) and clause
    boundary F1 (gold units from the gold tree and predicted units from the predicted tree, both by --clause-rules).
    For choosing the segmentation convention for syntax on dev. Never run it on a test set."""
    if not a.ot2 or not a.tud_dev:
        raise SystemExit("--task dev-syntax needs --ot2 and --tud-dev")
    _, _, sc, metrics, _ = import_bench(Path(a.ot2) / "depparse")
    rules = official_rules(a.ot2)  # also gives the clauseseg scoring module (identical files)
    spans, bt = sys.modules["scoring.eval_spans"], rules[0]
    gold = sc.read_conllu(a.tud_dev)
    if a.limit:
        gold = gold[: a.limit]
    gold_c = rules[1].read_conllu(a.tud_dev)[: len(gold)]
    use_official = a.clause_rules == "official"

    def units_of_gold(s):
        if use_official:
            return bt.edu_ends(s)
        return [s.words[y - 1].end for _, y in clause_units([w.upos for w in s.words], [w.head for w in s.words], [w.deprel for w in s.words])]

    res = {}
    for conv in split_conventions(a.conventions):
        out = parser.parse([s.text for s in gold], conv=conv, thr=a.thr)
        sents, cnt_c = [], []
        for s, gs, r in zip(gold, gold_c, out):
            words = sc.words_from_spans(s.text, r["spans"])
            for w, u, h, d in zip(words, r["upos"], r["head"], r["deprel"]):
                w.upos, w.head, w.deprel = u, h, d
            sents.append(sc.Sentence(words, list(s.comments)))
            if r["words"]:
                units = official_units(rules, r) if use_official else clause_units(r["upos"], r["head"], r["deprel"])
                pred_ends = [r["spans"][y - 1][1] for _, y in units]
            else:
                pred_ends = [len(s.text)]
            cnt_c.append(spans.sentence_counts(s.text, units_of_gold(gs), pred_ends))
        sc_ = metrics.summarize(metrics.corpus_counts(gold, sents, False), False)
        cl = spans.sentence_summary(cnt_c)
        res[conv] = {**{k: round(v, 2) for k, v in sc_.items() if k != "words" and k != "sys_words"},
                     "clause_f1": round(cl["f1"], 2), "clause_p": round(cl["precision"], 2), "clause_r": round(cl["recall"], 2),
                     "sys_words": sc_["sys_words"], "gold_words": sc_["words"]}
    print(f"{'convention':28s} words_f1  upos_f1   uas_f1   las_f1  clause_f1", file=sys.stderr)
    for k, v in res.items():
        print(f"{k:28s} {v['words_f1']:8.2f} {v['upos_f1']:8.2f} {v['uas_f1']:8.2f} {v['las_f1']:8.2f} {v['clause_f1']:9.2f}", file=sys.stderr)
    return {"dev_syntax": res, "clause_rules": a.clause_rules, "sentences": len(gold)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint, or a comma-separated list for an ensemble")
    ap.add_argument("--task", required=True, choices=["dev", "dev-syntax", "postag", "depparse", "conparse", "clauseseg", "wordseg", "syntax", "all"])
    ap.add_argument("--ot2", help="folder with the OpenThai2.0-NLP-Core-Benchmark tasks (postag/, depparse/, ...)")
    ap.add_argument("--wordseg", help="the OpenThai2.0-WordSeg-Benchmark folder")
    ap.add_argument("--dev-jsonl")
    ap.add_argument("--tud-dev")
    ap.add_argument("--convention", default="short")
    ap.add_argument("--convention-map", default="", help="per set, e.g. tud=tud,pud=long (dev-calibrated setting)")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--mode", choices=["raw", "gold", "both"], default="raw")
    ap.add_argument("--clause-mode", choices=["tree", "head"], default="tree")
    ap.add_argument("--clause-rules", choices=["official", "ours"], default="official",
                    help="tree -> clause units with the benchmark's own functions (needs --ot2) or thai_rules.clause_units")
    ap.add_argument("--conventions", default="short,tud", help="dev-syntax: list, e.g. 'short,tud,tud:0.8,ws:0.2' or 'short;tud;tud:0.8,ws:0.2'")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="bench_out")
    ap.add_argument("--name", default="joint")
    ap.add_argument("--device")
    a = ap.parse_args()
    parser = load_parsers(a.ckpt, a.device)
    cache = Cache(parser, a.convention, a.thr)
    tasks = {"all": ["postag", "depparse", "conparse", "clauseseg", "wordseg"], "syntax": ["postag", "depparse", "conparse", "clauseseg"]}.get(a.task, [a.task])
    out = {}
    for t in tasks:
        if t == "dev":
            out[t] = run_dev(a, parser, cache)
        elif t == "dev-syntax":
            out[t] = run_dev_syntax(a, parser, cache)
        elif t in ("postag", "depparse"):
            out[t] = run_syntax(t, a, parser, cache)
        elif t == "conparse":
            out[t] = run_penn(a, parser, cache)
        elif t == "clauseseg":
            out[t] = run_clause(a, parser, cache)
        else:
            out[t] = run_wordseg(a, parser)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"results-{a.name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
