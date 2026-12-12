"""Keep the sentences of a CoNLL-U file whose `# filename` comment starts with one of the given prefixes.

UD Thai-TUD dev names each sentence's source document. Its newspaper (tnc_NWRP) and Wikipedia (wiki) sentences are
the closest dev data to the news and Wikipedia text of the PUD and TDT test sets, without reading those test sets:

    python make_dev_subset.py data/raw/th_tud-ud-dev.conllu tud-dev-newswiki.conllu tnc_NWRP wiki
"""
import sys


def main():
    src, out, *prefixes = sys.argv[1:]
    if not prefixes:
        raise SystemExit("usage: make_dev_subset.py IN.conllu OUT.conllu PREFIX [PREFIX ...]")
    blocks = open(src, encoding="utf-8").read().strip().split("\n\n")
    kept = []
    for b in blocks:
        name = next((l.split("=", 1)[1].strip() for l in b.splitlines() if l.startswith("# filename")), "")
        if name.startswith(tuple(prefixes)):
            kept.append(b)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n\n".join(kept) + "\n\n")
    print(f"kept {len(kept)} of {len(blocks)} sentences")


if __name__ == "__main__":
    main()
