#!/usr/bin/env python3
"""Build the training / dev jsonl for train_joint.py from the allowed sources only, with provenance.

Allowed sources (and nothing else):
  tud     UD Thai-TUD train + dev (CC BY-SA 4.0)                  words, UPOS, heads, deprels, clause ends
  vistec  VISTEC-TP-TH-2021 train split of OSKut (CC BY-SA 3.0)   words only (long convention)
  ws      Wisesight-1000 samples, tokenised (CC0 1.0)             words only (short convention), ws160 lines removed
  khm     khammoon-data llm_labelled/wangchan.jsonl, ONLY rows with license == "cc-by-sa-4.0" (5,014 docs; CC BY-SA 4.0)
          words only (minimal / morpheme convention)
Never read: BEST, ORCHID, LST20, khammoon NC rows / test / dev, UD Thai-PUD, UD Thai-TDT, any benchmark test file as
training data. The benchmark test files are read ONLY to build the overlap filter (16-character shingles).

    python prep_data.py --bench-root $BENCH_ROOT --out data
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import re
import ssl
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thai_rules import clause_units  # noqa: E402

SHINGLE = 16
UD_REV = "d4cb5fd3ee7331c9dad1b205ebdf3c59a21ce90f"          # UD_Thai-TUD revision used by the benchmark's test split
OSKUT_REV = "be9e16ac2dc94e2a4bdae562347cc8ecb38ae125"       # OSKut revision used by the benchmark's vistec test
WS_REV = "c6f339a893fddc7fcb2bda6b9dfea04843d12e3b"          # pythainlp/wisesight1000
KH_REV = "400ded8987db49d20ac532eb4947eb636b54ae08"          # typhoon-ai/khammoon-data
SOURCES = {
    "tud_train": dict(url=f"https://raw.githubusercontent.com/UniversalDependencies/UD_Thai-TUD/{UD_REV}/th_tud-ud-train.conllu",
                      licence="CC BY-SA 4.0", revision=UD_REV, sha256=None),
    "tud_dev": dict(url=f"https://raw.githubusercontent.com/UniversalDependencies/UD_Thai-TUD/{UD_REV}/th_tud-ud-dev.conllu",
                    licence="CC BY-SA 4.0", revision=UD_REV, sha256=None),
    "vistec_train": dict(url=f"https://raw.githubusercontent.com/mrpeerat/OSKut/{OSKUT_REV}/VISTEC-TP-TH-2021/train/VISTEC-TP-TH-2021_train_proprocessed.txt",
                         licence="CC BY-SA 3.0", revision=OSKUT_REV, sha256=None),
    "ws1000": dict(url=f"https://huggingface.co/datasets/pythainlp/wisesight1000/resolve/{WS_REV}/data/wisesight-1000-samples-tokenised.label.gz",
                   licence="CC0 1.0", revision=WS_REV,
                   sha256="207fa365153d420178519e102e9f32aae97c369a3ccbc492e2100a2af28ed665"),
    "khammoon_wangchan": dict(url=f"https://huggingface.co/datasets/typhoon-ai/khammoon-data/resolve/{KH_REV}/llm_labelled/wangchan.jsonl",
                              licence="per row; only cc-by-sa-4.0 rows are used", revision=KH_REV,
                              sha256="bd22db4ce095d55448a8eb48d9382f05aad4d112f26fee49faf3744095deca6d"),
}
WS = re.compile(r"\s+")
RUN = re.compile(r"\S+")
TAG = re.compile(r"<[^>]*>")


# ----------------------------------------------------------------------------- download
def _ctx():
    for v in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "GIT_SSL_CAINFO"):
        import os
        p = os.environ.get(v)
        if p and Path(p).exists():
            return ssl.create_default_context(cafile=p)
    if Path("/root/.ccr/ca-bundle.crt").exists():
        return ssl.create_default_context(cafile="/root/.ccr/ca-bundle.crt")
    return ssl.create_default_context()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def fetch(name: str, raw: Path) -> Path:
    """Download one pinned source into raw/ (skipped when present with the recorded SHA-256)."""
    info = SOURCES[name]
    dest = raw / Path(info["url"]).name
    if dest.exists() and (info["sha256"] is None or sha256_file(dest) == info["sha256"]):
        return dest
    raw.mkdir(parents=True, exist_ok=True)
    print(f"fetch {name}: {info['url']}", file=sys.stderr, flush=True)
    req = urllib.request.Request(info["url"], headers={"User-Agent": "thai-joint-prep"})
    h = hashlib.sha256()
    with urllib.request.urlopen(req, context=_ctx()) as r, dest.open("wb") as f:
        while c := r.read(1 << 20):
            f.write(c)
            h.update(c)
    if info["sha256"] and h.hexdigest() != info["sha256"]:
        raise SystemExit(f"{name}: SHA-256 differs from the pinned file ({h.hexdigest()})")
    info["sha256_seen"] = h.hexdigest()
    return dest


def stream_khammoon_sa(raw: Path) -> tuple[Path, str, dict]:
    """Stream the 533 MB llm_labelled/wangchan.jsonl once, keep only the cc-by-sa-4.0 rows (written to raw/), verify the
    SHA-256 of the whole stream. The NC rows are never written to disk."""
    info = SOURCES["khammoon_wangchan"]
    dest = raw / "khammoon_wangchan.cc-by-sa-4.0.jsonl"
    meta = raw / "khammoon_wangchan.cc-by-sa-4.0.meta.json"
    if dest.exists() and meta.exists():
        m = json.loads(meta.read_text())
        return dest, m["stream_sha256"], m["counts"]
    raw.mkdir(parents=True, exist_ok=True)
    print(f"stream khammoon: {info['url']} (533 MB, only cc-by-sa-4.0 rows are kept)", file=sys.stderr, flush=True)
    req = urllib.request.Request(info["url"], headers={"User-Agent": "thai-joint-prep"})
    h = hashlib.sha256()
    counts: dict[str, int] = {}
    buf = b""
    with urllib.request.urlopen(req, context=_ctx()) as r, dest.open("w", encoding="utf-8") as out:
        while True:
            c = r.read(1 << 22)
            if not c:
                break
            h.update(c)
            buf += c
            *lines, buf = buf.split(b"\n")
            for ln in lines:
                if ln.strip():
                    row = json.loads(ln)
                    lic = row.get("license", "?")
                    counts[lic] = counts.get(lic, 0) + 1
                    if lic == "cc-by-sa-4.0":
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        if buf.strip():
            row = json.loads(buf)
            lic = row.get("license", "?")
            counts[lic] = counts.get(lic, 0) + 1
            if lic == "cc-by-sa-4.0":
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    if info["sha256"] and h.hexdigest() != info["sha256"]:
        dest.unlink()
        raise SystemExit(f"khammoon: SHA-256 of the stream differs from the pinned file ({h.hexdigest()})")
    meta.write_text(json.dumps({"stream_sha256": h.hexdigest(), "counts": counts}))
    return dest, h.hexdigest(), counts


# ----------------------------------------------------------------------------- readers
def read_conllu(path: Path) -> list[dict]:
    sents, cur, com = [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            if cur:
                sents.append((com, cur))
            cur, com = [], []
        elif line.startswith("#"):
            com.append(line)
        else:
            c = line.split("\t")
            if "-" in c[0] or "." in c[0]:
                raise SystemExit(f"{path}: ranges / empty nodes not supported")
            cur.append(c)
    if cur:
        sents.append((com, cur))
    rows = []
    for com, toks in sents:
        sid = next((c.split("=", 1)[1].strip() for c in com if c.startswith("# sent_id")), "")
        text = "".join(t[1] + ("" if "SpaceAfter=No" in t[9] else " ") for t in toks).rstrip(" ")
        words = [t[1] for t in toks]
        assert all(not WS.search(w) for w in words), "whitespace inside a UD token"
        upos = [t[3] for t in toks]
        heads = [int(t[6]) for t in toks]
        deprels = [t[7].split(":")[0] for t in toks]
        ends = [0] * len(words)
        for _, b in clause_units(upos, heads, deprels):
            ends[b - 1] = 1
        rows.append(dict(sid=sid, text=text, words=words, upos=upos, head=heads, deprel=deprels, clause_end=ends))
    return rows


def words_of(tokens: list[str]) -> tuple[str, list[str]]:
    """Text = tokens joined; words = maximal non-whitespace runs (a space always separates words, never scored)."""
    return "".join(tokens), [m for t in tokens for m in RUN.findall(t)]


def chunk_tokens(tokens: list[str], max_chars: int) -> list[list[str]]:
    """Split a token list into pieces of <= max_chars characters, preferably at a space token."""
    out, cur, n = [], [], 0
    for t in tokens:
        cur.append(t)
        n += len(t)
        if n >= max_chars:
            k = None
            for j in range(len(cur) - 1, int(len(cur) * 0.5), -1):
                if not cur[j].strip():
                    k = j + 1
                    break
            if k is None or k >= len(cur):
                k = len(cur)
            out.append(cur[:k])
            cur = cur[k:]
            n = sum(len(x) for x in cur)
    if cur:
        out.append(cur)
    return [c for c in out if any(x.strip() for x in c)]


# ----------------------------------------------------------------------------- overlap filter
class Shingles:
    """Set of 16-character shingles (whitespace removed) over every benchmark test text; hashed to int64."""

    def __init__(self, k: int = SHINGLE):
        self.k = k
        self.parts: list[np.ndarray] = []
        self.lines: set[str] = set()
        self.arr: np.ndarray | None = None
        self.n_texts = 0

    def add(self, text: str):
        t = WS.sub("", text)
        if not t:
            return
        self.n_texts += 1
        self.lines.add(t)
        k = self.k
        if len(t) >= k:
            self.parts.append(np.fromiter((hash(t[i:i + k]) for i in range(len(t) - k + 1)), dtype=np.int64, count=len(t) - k + 1))

    def freeze(self):
        self.arr = np.unique(np.concatenate(self.parts)) if self.parts else np.zeros(0, np.int64)
        self.parts = []

    def match(self, text: str) -> tuple[float, int]:
        """(fraction of the text's shingles found in the test set, longest matching run in characters)."""
        t = WS.sub("", text)
        k = self.k
        if t in self.lines:
            return 1.0, len(t)
        if len(t) < k:
            return 0.0, 0
        h = np.fromiter((hash(t[i:i + k]) for i in range(len(t) - k + 1)), dtype=np.int64, count=len(t) - k + 1)
        pos = np.searchsorted(self.arr, h)
        pos[pos >= len(self.arr)] = len(self.arr) - 1
        hit = self.arr[pos] == h
        run = best = 0
        for x in hit:
            run = run + 1 if x else 0
            best = max(best, run)
        return float(hit.mean()), (best + k - 1) if best else 0


def test_text_files(root: Path) -> list[Path]:
    pats = ["meas/wordseg/bench/data/*.jsonl", "ot2/postag/data/syntax/*.txt", "ot2/depparse/data/syntax/*.txt",
            "ot2/conparse/data/syntax/*.txt", "ot2/conparse/data/penn/*.jsonl", "ot2/clauseseg/data/clauses/*.jsonl",
            "ot2/sentseg/data/sentences/*.jsonl", "ot2/ner/data/*.jsonl"]
    files = []
    for p in pats:
        files += sorted(root.glob(p))
    return files


def read_test_texts(path: Path):
    if path.suffix == ".txt":
        for line in path.read_text(encoding="utf-8").splitlines():
            yield line
    else:
        for line in path.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if isinstance(r.get("text"), str):
                    yield r["text"]


# ----------------------------------------------------------------------------- main
def split_of(key: str, pct: int) -> str:
    return "dev" if int(hashlib.sha1(key.encode("utf-8")).hexdigest(), 16) % 1000 < pct * 10 else "train"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--raw", type=Path, default=None, help="download folder (default OUT/raw)")
    ap.add_argument("--bench-root", type=Path, required=True,
                    help="folder that holds meas/wordseg/bench/data and ot2/<task>/data (the benchmark test files)")
    ap.add_argument("--max-chars", type=int, default=400, help="longest training piece, characters")
    ap.add_argument("--overlap-frac", type=float, default=0.3, help="drop a piece if this fraction of its 16-char shingles is in a test text")
    ap.add_argument("--overlap-run", type=int, default=64, help="... or if a run of this many characters is shared")
    ap.add_argument("--dev-vistec", type=int, default=3, help="percent of vistec lines held out as dev")
    ap.add_argument("--dev-ws", type=int, default=10)
    ap.add_argument("--dev-khm", type=int, default=5, help="percent of khammoon documents held out as dev")
    ap.add_argument("--min-chars", type=int, default=4, help="drop pieces with fewer non-space characters")
    a = ap.parse_args()
    raw = a.raw or a.out / "raw"
    a.out.mkdir(parents=True, exist_ok=True)
    prov: dict = {"script": "prep_data.py", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                  "created_thai_time": dt.datetime.now(dt.timezone(dt.timedelta(hours=7))).isoformat(timespec="seconds"),
                  "args": {k: str(v) for k, v in vars(a).items()}, "sources": {}, "filter": {}, "rows": {}}

    # 1. overlap filter over every benchmark test text
    sh = Shingles()
    files = test_text_files(a.bench_root)
    if not files:
        raise SystemExit(f"no benchmark test files under {a.bench_root}")
    prov["filter"]["test_files"] = {}
    for f in files:
        n0 = sh.n_texts
        for t in read_test_texts(f):
            sh.add(t)
        prov["filter"]["test_files"][str(f.relative_to(a.bench_root))] = {"texts": sh.n_texts - n0, "sha256": sha256_file(f)}
    sh.freeze()
    prov["filter"].update(shingle_chars=SHINGLE, test_texts=sh.n_texts, distinct_shingles=int(len(sh.arr)),
                          drop_if_fraction_ge=a.overlap_frac, drop_if_run_ge=a.overlap_run)
    print(f"overlap filter: {sh.n_texts} test texts, {len(sh.arr)} distinct {SHINGLE}-char shingles", file=sys.stderr)

    seen: set[tuple[str, str]] = set()
    stats: dict[str, dict] = {}

    def keep(src: str, text: str, st: dict, check_overlap=True) -> bool:
        nows = WS.sub("", text)
        st["pieces_in"] += 1
        if len(nows) < a.min_chars:
            st["too_short"] += 1
            return False
        if (src, nows) in seen:
            st["duplicate"] += 1
            return False
        seen.add((src, nows))
        if check_overlap:
            frac, run = sh.match(text)
            if frac >= a.overlap_frac or run >= a.overlap_run:
                st["overlap_dropped"] += 1
                if frac >= 1.0 or nows in sh.lines:
                    st["overlap_exact_line"] += 1
                return False
        st["kept"] += 1
        return True

    def new_stats():
        return dict(pieces_in=0, too_short=0, duplicate=0, overlap_dropped=0, overlap_exact_line=0, kept=0)

    rows_out: dict[str, list[dict]] = {"train": [], "dev": []}

    # 2. TUD
    for name, split in (("tud_train", "train"), ("tud_dev", "dev")):
        p = fetch(name, raw)
        prov["sources"][name] = {**SOURCES[name], "sha256": sha256_file(p), "file": p.name}
        st = stats[name] = new_stats()
        for r in read_conllu(p):
            # TUD dev is kept whole: it is only used for selection, never trained on
            if keep("tud", r["text"], st, check_overlap=(split == "train")):
                rows_out[split].append(dict(id=f"tud-{split}-{r['sid']}", src="tud", conv="tud", text=r["text"], words=r["words"],
                                            upos=r["upos"], head=r["head"], deprel=r["deprel"], clause_end=r["clause_end"]))

    # 3. VISTEC train (OSKut train split; dev carved from it)
    p = fetch("vistec_train", raw)
    prov["sources"]["vistec_train"] = {**SOURCES["vistec_train"], "sha256": sha256_file(p), "file": p.name}
    st = stats["vistec_train"] = new_stats()
    for i, line in enumerate(p.open(encoding="utf-8")):
        line = TAG.sub("", line.rstrip("\n"))
        if not line.strip():
            continue
        toks = line.split("|")
        for j, piece in enumerate(chunk_tokens(toks, a.max_chars)):
            text, words = words_of(piece)
            if keep("vistec", text, st):
                rows_out[split_of(text, a.dev_vistec)].append(dict(id=f"vistec-{i}-{j}", src="vistec", conv="vistec", text=text, words=words))

    # 4. Wisesight-1000 (ws160 test lines are removed by the overlap filter: they are in the benchmark's test texts)
    p = fetch("ws1000", raw)
    prov["sources"]["ws1000"] = {**SOURCES["ws1000"], "sha256": sha256_file(p), "file": p.name}
    st = stats["ws1000"] = new_stats()
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            for j, piece in enumerate(chunk_tokens(line.split("|"), a.max_chars)):
                text, words = words_of(piece)
                if keep("ws", text, st):
                    rows_out[split_of(text, a.dev_ws)].append(dict(id=f"ws-{i}-{j}", src="ws", conv="ws", text=text, words=words))

    # 5. khammoon, cc-by-sa-4.0 rows only
    p, sha, lic_counts = stream_khammoon_sa(raw)
    prov["sources"]["khammoon_wangchan"] = {**SOURCES["khammoon_wangchan"], "stream_sha256": sha, "rows_by_license_in_file": lic_counts,
                                            "file": p.name, "note": "labels = Qwen3-30B-A3B corrected by a model fine-tuned on human BEST dev labels (indirect NC link flagged by the khammoon authors)"}
    st = stats["khammoon_sa"] = new_stats()
    docs = 0
    for line in p.open(encoding="utf-8"):
        r = json.loads(line)
        assert r["license"] == "cc-by-sa-4.0"
        assert "".join(r["tokens"]) == r["text"]
        docs += 1
        split = split_of(r["id"], a.dev_khm)
        toks, cur = r["tokens"], []
        lines_t = []  # split documents at newlines (no gold word crosses a newline), as the benchmark does for its khm test
        for t in toks:
            if "\n" in t:
                pieces = re.split(r"(\n)", t)
                for q in pieces:
                    if q == "\n":
                        if cur:
                            lines_t.append(cur)
                        cur = []
                    elif q:
                        cur.append(q)
            else:
                cur.append(t)
        if cur:
            lines_t.append(cur)
        for j, lt in enumerate(lines_t):
            for k, piece in enumerate(chunk_tokens(lt, a.max_chars)):
                text, words = words_of(piece)
                if keep("khm", text, st):
                    rows_out[split].append(dict(id=f"khm-{r['id']}-{j}-{k}", src="khm", conv="khm", text=text, words=words))
    prov["sources"]["khammoon_wangchan"]["sa_documents"] = docs

    # 6. write
    prov["filter"]["stats"] = stats
    for split in ("train", "dev"):
        with (a.out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows_out[split]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        by: dict[str, dict] = {}
        for r in rows_out[split]:
            d = by.setdefault(r["src"], dict(rows=0, chars=0, words=0))
            d["rows"] += 1
            d["chars"] += len(WS.sub("", r["text"]))
            d["words"] += len(r["words"])
        prov["rows"][split] = by
    (a.out / "provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"rows": prov["rows"], "filter": stats}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
