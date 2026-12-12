#!/usr/bin/env python3
"""Unlabelled Thai sentences from news and Wikipedia for self-training, with the benchmark-overlap filter.

    python prep_silver.py --bench-root $BENCH_ROOT --news fw_news.jsonl --wiki wiki_raw.txt --out silver_texts.jsonl

--news: FineWeb-2 tha_Thai pages from Thai news sites, one {"url", "text"} per line (ODC-By; the nine articles of
        UD_Thai-TDT are excluded by URL when the pages are collected).
--wiki: Thai Wikipedia plain text (CC BY-SA 4.0), one paragraph per line.
Each page or paragraph is cut at spaces and line breaks into sentence-like units of 60 to 300 characters (TUD train:
median 70, mean 89). A unit is dropped when any 16-character shingle of it (whitespace removed) occurs in any
benchmark test text (the same filter as prep_data.py, here with zero tolerance), when it is a duplicate, or when less
than 70% of its letters are Thai.
The output is one {"id", "src", "text"} per line, in a fixed random order (--seed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_data import Shingles, read_test_texts, sha256_file, test_text_files  # noqa: E402

THAI = re.compile(r"[฀-๿]")
LETTER = re.compile(r"[฀-๿A-Za-z]")
BAD = re.compile(r"https?://|www\.|@|\.com|\.co\.th|\{|\}|<|>|\|")
SPACES = re.compile(r"[ \t ​]+")


def units(text: str, lo: int = 60, hi: int = 300):
    """Cut a page into sentence-like units: whitespace-separated pieces joined until at least `lo` characters."""
    for line in text.split("\n"):
        pieces = [p for p in SPACES.split(line.strip()) if p]
        cur = ""
        for p in pieces:
            cur = f"{cur} {p}" if cur else p
            if len(cur) >= lo:
                if len(cur) <= hi:
                    yield cur
                cur = ""


def good(u: str) -> bool:
    if BAD.search(u):
        return False
    letters = LETTER.findall(u)
    return len(letters) >= 0.6 * len(u.replace(" ", "")) and len(THAI.findall(u)) >= 0.7 * max(1, len(letters))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--news", type=Path, required=True)
    ap.add_argument("--wiki", type=Path, required=True)
    ap.add_argument("--n-news", type=int, default=80000)
    ap.add_argument("--n-wiki", type=int, default=40000)
    ap.add_argument("--wiki-skip", type=int, default=2000,
                    help="skip the first lines of the Wikipedia dump (site pages)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    sh = Shingles()
    files = test_text_files(a.bench_root)
    for f in files:
        for t in read_test_texts(f):
            sh.add(t)
    sh.freeze()
    print(f"overlap filter: {len(files)} files, {sh.n_texts} test texts", file=sys.stderr)

    rng = random.Random(a.seed)
    seen: set[str] = set()
    stats = {"news": [0, 0, 0], "wiki": [0, 0, 0]}  # candidates, overlap-dropped, kept

    def collect(src: str, texts, want: int) -> list[dict]:
        pool = []
        for text in texts:
            for u in units(text):
                if not good(u):
                    continue
                key = hashlib.sha1(u.encode("utf-8")).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                pool.append(u)
            if len(pool) >= 5 * want:
                break
        rng.shuffle(pool)
        out = []
        for u in pool:
            stats[src][0] += 1
            frac, _ = sh.match(u)
            if frac > 0:
                stats[src][1] += 1
                continue
            out.append({"src": src, "text": u})
            if len(out) >= want:
                break
        stats[src][2] = len(out)
        return out

    news = (json.loads(l)["text"] for l in a.news.open(encoding="utf-8"))
    rows = collect("news", news, a.n_news)
    with a.wiki.open(encoding="utf-8") as fw:
        wiki = (l for i, l in enumerate(fw) if i >= a.wiki_skip)
        rows += collect("wiki", wiki, a.n_wiki)
    rng.shuffle(rows)
    with a.out.open("w", encoding="utf-8") as fo:
        for i, r in enumerate(rows):
            fo.write(json.dumps({"id": f"silver-{i}", **r}, ensure_ascii=False) + "\n")
    prov = {"script": "prep_silver.py", "args": {k: str(v) for k, v in vars(a).items()},
            "news_sha256": sha256_file(a.news), "wiki_sha256": sha256_file(a.wiki),
            "test_files": {str(f.relative_to(a.bench_root)): sha256_file(f) for f in files},
            "stats": {k: dict(zip(["checked", "dropped_overlap", "kept"], v)) for k, v in stats.items()}}
    prov_text = json.dumps(prov, indent=1, ensure_ascii=False) + "\n"
    a.out.with_suffix(".provenance.json").write_text(prov_text, encoding="utf-8")
    print(json.dumps(prov["stats"]), file=sys.stderr)


if __name__ == "__main__":
    main()
