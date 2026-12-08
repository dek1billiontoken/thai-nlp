#!/usr/bin/env python3
"""Word segmentation accuracy and speed: thai-nlp vs PyThaiNLP engines and nlpo3.

Gold: a CoNLL-U file (e.g. UD_Thai-PUD th_pud-ud-test.conllu). The input text of
each sentence is its FORMs joined, with a space where SpaceAfter=No is absent.

Metrics (whitespace ignored, computed over non-space characters):
  boundary P/R/F1  - positions where a word ends
  word P/R/F1      - words whose (start, end) span matches gold exactly
Speed: segmentation time only (dictionary/model load reported separately),
over the corpus repeated --repeat times.

usage: compare.py GOLD.conllu [--repeat N] [--engines a,b,...] [--model SEG.model]

thai-nlp-learned needs --model, trained with  on
sentences that are NOT in GOLD.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_conllu(path):
    sents, toks = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                if toks:
                    sents.append(toks)
                    toks = []
                continue
            if line.startswith("#"):
                continue
            cols = line.split("\t")
            if "-" in cols[0] or "." in cols[0]:
                continue
            toks.append((cols[1], "SpaceAfter=No" not in cols[9]))
    if toks:
        sents.append(toks)
    return sents


def spans(tokens):
    """(start, end) spans over non-space characters, whitespace tokens dropped."""
    out, pos = [], 0
    for t in tokens:
        n = sum(1 for c in t if not c.isspace())
        if n:
            out.append((pos, pos + n))
            pos += n
    return out, pos


def score(gold_sents, pred_sents):
    tp_b = np_b = ng_b = tp_w = np_w = ng_w = mismatch = 0
    for g, p in zip(gold_sents, pred_sents):
        gs, glen = spans(g)
        ps, plen = spans(p)
        if glen != plen:  # engine changed the text (normalization); score what aligns
            mismatch += 1
        gb, pb = {e for _, e in gs}, {e for _, e in ps}
        tp_b += len(gb & pb); ng_b += len(gb); np_b += len(pb)
        gw, pw = set(gs), set(ps)
        tp_w += len(gw & pw); ng_w += len(gw); np_w += len(pw)

    def prf(tp, npred, ngold):
        p = tp / npred if npred else 0.0
        r = tp / ngold if ngold else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    return prf(tp_b, np_b, ng_b), prf(tp_w, np_w, ng_w), mismatch


def run_thai_nlp(texts, repeat, model=None):
    exe = os.path.join(ROOT, "target", "release", "examples", "segment")
    if not os.path.exists(exe):
        subprocess.run(["cargo", "build", "--release", "-q", "-p", "thai-nlp-core",
                        "--example", "segment"], cwd=ROOT, check=True)
    data = "\n".join(texts * repeat) + "\n"
    cmd = [exe] + (["--model", model] if model else [])
    r = subprocess.run(cmd, input=data, capture_output=True, text=True, check=True)
    stats = dict(kv.split("=") for kv in r.stderr.split())
    preds = [l.split("|") for l in r.stdout.split("\n")[: len(texts)]]
    return preds, float(stats["load_ms"]), float(stats["seg_ms"])


def run_python(make, texts, repeat):
    t0 = time.perf_counter()
    seg = make()
    seg(texts[0])  # force lazy dictionary / model load
    load_ms = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    for _ in range(repeat):
        preds = [seg(t) for t in texts]
    return preds, load_ms, (time.perf_counter() - t0) * 1e3


def engines():
    def pythainlp(engine):
        def make():
            from pythainlp.tokenize import word_tokenize
            return lambda t: word_tokenize(t, engine=engine, keep_whitespace=True)
        return make

    def nlpo3():
        import nlpo3 as n
        from pythainlp.corpus.common import thai_words  # noqa: F401
        import pythainlp.corpus as c
        path = os.path.join(os.path.dirname(c.__file__), "words_th.txt")
        n.load_dict(path, "pythainlp")
        return lambda t: n.segment(t, "pythainlp")

    def deepcut():
        import deepcut as d
        return d.tokenize

    return {
        "deepcut": deepcut,
        "pythainlp-newmm": pythainlp("newmm"),
        "pythainlp-longest": pythainlp("longest"),
        "pythainlp-mm": pythainlp("mm"),
        "pythainlp-attacut": pythainlp("attacut"),
        "nlpo3": nlpo3,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gold")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--model", help="learned segmenter model for thai-nlp-learned")
    ap.add_argument("--engines", default="thai-nlp," + ",".join(engines()))
    a = ap.parse_args()
    gold = read_conllu(a.gold)
    gold_tokens = [[f + (" " if sp else "") for f, sp in s] for s in gold]
    texts = ["".join(s).rstrip() for s in gold_tokens]
    nchars = sum(len(t) for t in texts)
    nbytes = sum(len(t.encode()) for t in texts)
    print(f"gold: {len(texts)} sentences, {sum(len(s) for s in gold)} words, "
          f"{nchars} chars; speed over x{a.repeat}\n")
    print(f"| engine | boundary F1 | word P | word R | word F1 | load ms | seg ms | MB/s | chars/s |")
    print(f"|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    table = engines()
    for name in a.engines.split(","):
        try:
            if name == "thai-nlp":
                preds, load, seg = run_thai_nlp(texts, a.repeat)
            elif name == "thai-nlp-learned":
                if not a.model:
                    raise RuntimeError("needs --model")
                preds, load, seg = run_thai_nlp(texts, a.repeat, a.model)
            else:
                preds, load, seg = run_python(table[name], texts, a.repeat)
        except Exception as e:  # engine not installed
            print(f"| {name} | skipped: {type(e).__name__}: {str(e)[:60]} |", file=sys.stderr)
            continue
        (bp, br, bf), (wp, wr, wf), mismatch = score(gold_tokens, preds)
        mbps = nbytes * a.repeat / (seg / 1e3) / 1e6
        cps = nchars * a.repeat / (seg / 1e3)
        note = f" ({mismatch} sents text changed)" if mismatch else ""
        print(f"| {name}{note} | {bf:.4f} | {wp:.4f} | {wr:.4f} | {wf:.4f} | {load:.1f} | "
              f"{seg:.1f} | {mbps:.2f} | {cps:,.0f} |")


if __name__ == "__main__":
    main()
