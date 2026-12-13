"""Check hand-written CoNLL-U files: 10 columns, ids 1..n, one root, heads in range, no cycles, TUD tag sets,
# text equal to the forms joined by SpaceAfter. Usage: python validate.py FILE [FILE ...]"""
import sys
UPOS = set("NOUN VERB ADV ADP AUX PRON SCONJ PROPN CCONJ ADJ DET NUM PUNCT PART SYM INTJ X".split())
DEPS = set("""nmod obj advmod compound acl nsubj case root obl mark aux conj cc advcl amod ccomp det nummod punct cop flat
clf fixed xcomp list dep orphan dislocated discourse appos csubj iobj parataxis expl vocative""".split())
def check(path):
    bad = 0; n = 0
    blocks = [b for b in open(path, encoding="utf-8").read().strip().split("\n\n") if b.strip()]
    for bi, b in enumerate(blocks):
        lines = b.splitlines(); errs = []
        text = next((l.split("=", 1)[1].strip() for l in lines if l.startswith("# text")), None)
        toks = [l.split("\t") for l in lines if l and not l.startswith("#")]
        if text is None: errs.append("no # text")
        if not toks: errs.append("no tokens")
        for i, t in enumerate(toks, 1):
            if len(t) != 10: errs.append(f"line {i}: {len(t)} columns"); continue
            if t[0] != str(i): errs.append(f"id {t[0]} != {i}")
            if not t[1] or " " in t[1]: errs.append(f"{i}: bad form {t[1]!r}")
            if t[3] not in UPOS: errs.append(f"{i}: upos {t[3]}")
            if t[7].split(":")[0] not in DEPS: errs.append(f"{i}: deprel {t[7]}")
            if not t[6].isdigit() or int(t[6]) > len(toks): errs.append(f"{i}: head {t[6]}")
            if t[6] == str(i): errs.append(f"{i}: self head")
        if errs: print(f"{path} #{bi+1}: {errs[:5]}"); bad += 1; continue
        heads = [int(t[6]) for t in toks]
        roots = [i for i, h in enumerate(heads, 1) if h == 0]
        if len(roots) != 1 or toks[roots[0]-1][7] != "root": errs.append(f"roots {roots}")
        if any(t[7] == "root" and t[6] != "0" for t in toks): errs.append("root deprel with head")
        for i in range(1, len(toks)+1):
            seen = set(); j = i
            while j != 0 and j not in seen: seen.add(j); j = heads[j-1]
            if j != 0: errs.append(f"cycle at {i}"); break
        joined = "".join(t[1] + ("" if "SpaceAfter=No" in t[9] else " ") for t in toks).rstrip(" ")
        if text is not None and joined != text: errs.append(f"text mismatch: {joined!r}")
        if errs: print(f"{path} #{bi+1}: {errs[:5]}"); bad += 1
        else: n += 1
    print(f"{path}: {n} ok, {bad} bad")
    return bad
sys.exit(1 if sum(check(p) for p in sys.argv[1:]) else 0)
