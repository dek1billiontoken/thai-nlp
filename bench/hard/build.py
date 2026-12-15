#!/usr/bin/env python3
"""Turn the hand-written files in src/ into gold JSONL (data/).

src/sent.txt  domain<TAB>document, `||` at each sentence boundary  -> data/sent.jsonl {id, domain, text, ends}
src/ner.txt   domain<TAB>text with [TYPE:entity] marks              -> data/ner.jsonl  {id, domain, text, entities}
src/seg.txt   domain<TAB>text, {..} = one word, | = boundary        -> data/seg.jsonl  {id, domain, text, keep, split}
  keep:  [start, end] spans with no word boundary strictly inside
  split: offsets where a word boundary must be
Offsets count characters (Python str indices)."""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TYPES = {"PERSON", "ORGANIZATION", "LOCATION", "DATE", "TIME", "MONEY", "FACILITY", "URL", "PERCENT",
         "LEN", "AGO", "LAW", "PHONE", "EMAIL", "ZIP", "TEMPERATURE"}


def rows(name):
    for n, line in enumerate((HERE / "src" / name).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        dom, sep, body = line.partition("\t")
        if not sep or "\t" in body:
            sys.exit(f"{name}:{n}: need exactly one TAB")
        yield n, dom.strip(), body


def sent():
    for n, dom, body in rows("sent.txt"):
        parts = body.split("||")
        if len(parts) < 2 or any(not p.strip() for p in parts):
            sys.exit(f"sent.txt:{n}: empty sentence or no boundary")
        text, ends, pos = "", [], 0
        for p in parts[:-1]:
            text += p
            ends.append(len(text.rstrip()))
        text += parts[-1]
        ends.append(len(text.rstrip()))
        yield {"id": f"sent-{n:03d}", "domain": dom, "text": text, "ends": ends}


MARK = re.compile(r"\[([A-Z]+):([^\[\]]+?)\]")


def ner():
    for n, dom, body in rows("ner.txt"):
        text, ents, last = "", [], 0
        for m in MARK.finditer(body):
            text += body[last:m.start()]
            ty, ent = m.group(1), m.group(2)
            if ty not in TYPES:
                sys.exit(f"ner.txt:{n}: unknown type {ty}")
            ents.append([len(text), len(text) + len(ent), ty])
            text += ent
            last = m.end()
        text += body[last:]
        if "[" in text or "]" in text:
            sys.exit(f"ner.txt:{n}: unparsed mark")
        yield {"id": f"ner-{n:03d}", "domain": dom, "text": text, "entities": ents}


def seg():
    for n, dom, body in rows("seg.txt"):
        text, keep, split, open_at = "", [], [], None
        for ch in body:
            if ch == "{":
                if open_at is not None:
                    sys.exit(f"seg.txt:{n}: nested {{")
                open_at = len(text)
            elif ch == "}":
                if open_at is None:
                    sys.exit(f"seg.txt:{n}: unbalanced }}")
                keep.append([open_at, len(text)])
                open_at = None
            elif ch == "|":
                split.append(len(text))
            else:
                text += ch
        if open_at is not None:
            sys.exit(f"seg.txt:{n}: unbalanced {{")
        yield {"id": f"seg-{n:03d}", "domain": dom, "text": text, "keep": keep, "split": split}


def main():
    out = HERE / "data"
    out.mkdir(exist_ok=True)
    for name, fn in (("sent", sent), ("ner", ner), ("seg", seg)):
        items = list(fn())
        with (out / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        doms = {}
        for r in items:
            doms[r["domain"]] = doms.get(r["domain"], 0) + 1
        print(name, len(items), doms)


if __name__ == "__main__":
    main()
