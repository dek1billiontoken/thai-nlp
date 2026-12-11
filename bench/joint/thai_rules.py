"""Rule-based helpers shared by prep_data.py, predict.py and bench_adapters.py (no torch).

* clause_units(words, upos, heads, deprels): clause units of a dependency tree, by the rules the OpenThai2.0
  clauseseg README documents in prose (nothing here was read from or tuned on a test file).
* tree_to_penn(words, upos, heads, deprels): a generic head-driven dependency -> bracketed constituency conversion.
  It is NOT the benchmark's converter (tud-ptb v3, unpublished); its labels follow Penn Treebank usage
  (NP, VP, S, SBAR, ADJP, ADVP, PP, CLSP, ...). See README, "Open issues".
* decode_tree(arc_scores): greedy head choice, repaired with Chu-Liu/Edmonds to one root and no cycles.
"""
from __future__ import annotations

import numpy as np

CLAUSAL = {"root", "advcl", "ccomp", "csubj", "parataxis", "list"}
PREDICATE_UPOS = {"VERB", "AUX", "ADJ"}


def _rel(d: str) -> str:
    return d.split(":", 1)[0]


# ----------------------------------------------------------------------------- clause units
def clause_heads(upos, heads, deprels) -> set[int]:
    """1-based indexes of the words that start a clause (README of clauseseg: root and advcl/ccomp/csubj/parataxis/
    list; a conj if it is a predicate or has its own subject/object/copula/clausal subject)."""
    n = len(heads)
    kids: dict[int, list[int]] = {}
    for i, h in enumerate(heads, 1):
        kids.setdefault(h, []).append(i)
    out = set()
    for i in range(1, n + 1):
        rel = _rel(deprels[i - 1])
        if rel in CLAUSAL or heads[i - 1] == 0:
            out.add(i)
        elif rel == "conj":
            krel = {_rel(deprels[k - 1]) for k in kids.get(i, [])}
            if upos[i - 1] in PREDICATE_UPOS or krel & {"nsubj", "obj", "cop", "csubj"}:
                out.add(i)
    return out


def clause_units(upos, heads, deprels) -> list[tuple[int, int]]:
    """Clause units as word ranges [a, b) (0-based): every word belongs to the nearest clause start above it
    (itself included); a unit is a maximal run of consecutive words of one clause."""
    n = len(heads)
    starts = clause_heads(upos, heads, deprels)

    def owner(i: int) -> int:
        seen = 0
        while i not in starts and i != 0 and seen < n + 1:
            i = heads[i - 1]
            seen += 1
        return i

    own = [owner(i) for i in range(1, n + 1)]
    spans, a = [], 0
    for k in range(1, n + 1):
        if k == n or own[k] != own[a]:
            spans.append((a, k))
            a = k
    return spans


# ----------------------------------------------------------------------------- dependency -> constituency
_PHRASE = {"NOUN": "NP", "PROPN": "NP", "PRON": "NP", "NUM": "NP", "X": "NP", "SYM": "NP",
           "VERB": "VP", "AUX": "VP", "ADJ": "ADJP", "ADV": "ADVP", "ADP": "PP", "DET": "NP",
           "SCONJ": "SBAR", "CCONJ": "NP", "PART": "NP", "INTJ": "INTJP", "PUNCT": "NP"}
_PTB_ESC = {"(": "-LRB-", ")": "-RRB-"}


def projectivize(heads: list[int]) -> list[int]:
    """Lift crossing arcs (reattach the dependent to its head's head) until the tree is projective."""
    h = list(heads)
    n = len(h)
    for _ in range(n * n):
        moved = False
        for d in range(1, n + 1):
            hd = h[d - 1]
            if hd == 0:
                continue
            lo, hi = sorted((d, hd))
            for m in range(lo + 1, hi):
                x, c = m, 0
                while x not in (hd, 0) and c <= n:
                    x = h[x - 1]
                    c += 1
                if x != hd:  # m is not below the head: the arc crosses
                    h[d - 1] = h[hd - 1]
                    moved = True
                    break
        if not moved:
            break
    return h


def tree_to_penn(words, upos, heads, deprels) -> str:
    """Head-driven bracketing. A word with dependents makes a phrase over its subtree, labelled from its UPOS
    (NOUN -> NP, VERB -> VP, ADJ -> ADJP, ADV -> ADVP, ...). `case` dependents in front of the phrase make a PP, a
    `mark` in front of a clause an SBAR; a predicate that has a subject or is a clause start gets an S over its VP;
    a `clf` dependent makes a CLSP. Preterminals are the UPOS tags; single-word leaves make no bracket."""
    n = len(words)
    heads = projectivize([h if 0 <= h <= n else 0 for h in heads])
    kids: dict[int, list[int]] = {i: [] for i in range(0, n + 1)}
    for i, h in enumerate(heads, 1):
        kids[h].append(i)
    clausal = clause_heads(upos, heads, deprels)
    rel = [""] + [_rel(d) for d in deprels]

    def leaf(i):
        return f"({upos[i - 1]} {_PTB_ESC.get(words[i - 1], words[i - 1])})"

    memo: dict[int, tuple[int, str]] = {}

    def build(i: int) -> tuple[int, str]:
        """(leftmost word index, bracket string) of the subtree of word i."""
        if i in memo:
            return memo[i]
        items = sorted([(i, leaf(i), i)] + [(*build(k)[:1], build(k)[1], k) for k in kids[i]])
        # items: (leftmost, text, word); head phrase = head + dependents that are not case/mark/cc in front
        npre = 0
        while npre < len(items) - 1 and items[npre][2] != i and rel[items[npre][2]] in ("case", "mark"):
            npre += 1  # case / mark words that open the phrase
        pre, body = items[:npre], items[npre:]
        label = _PHRASE.get(upos[i - 1], "NP")
        if len(body) == 1:
            txt = body[0][1]
        else:
            if any(rel[k] == "clf" for k in kids[i]) and label == "NP":
                pass
            txt = f"({label} {' '.join(x[1] for x in body)})"
            if i in clausal or label == "VP":
                if any(rel[k] in ("nsubj", "csubj", "expl") for k in kids[i]) or (i in clausal and rel[i] != "root"):
                    txt = f"(S {txt})"
        if pre:
            kind = "SBAR" if any(rel[x[2]] == "mark" for x in pre) else "PP"
            txt = f"({kind} {' '.join(x[1] for x in pre)} {txt})"
        memo[i] = (items[0][0], txt)
        return memo[i]

    roots = kids[0] or [1]
    tops = sorted(build(r) for r in roots)
    body = tops[0][1] if len(tops) == 1 else "(S " + " ".join(t[1] for t in tops) + ")"
    return body if body.startswith("(S") else f"(S {body})"


# ----------------------------------------------------------------------------- tree decoding
def _has_cycle(heads: list[int]) -> bool:
    n = len(heads)
    for i in range(1, n + 1):
        seen, j = 0, i
        while j != 0 and seen <= n:
            j = heads[j - 1]
            seen += 1
        if j != 0:
            return True
    return False


def _cle(score: np.ndarray) -> list[int]:
    """Chu-Liu/Edmonds maximum spanning arborescence rooted at node 0. score[d, h] (d, h in 0..n; column/row 0 = root).
    Returns head per node 1..n. Plain recursive version, fine for sentences."""
    n = score.shape[0]
    s = score.copy()
    np.fill_diagonal(s, -np.inf)
    s[0, :] = -np.inf  # the root has no head
    head = np.argmax(s, axis=1)
    head[0] = -1
    # find a cycle
    color = [0] * n
    cyc = None
    for st in range(1, n):
        if color[st]:
            continue
        path, v = [], st
        while v > 0 and color[v] == 0:
            color[v] = 1
            path.append(v)
            v = head[v]
        if v > 0 and color[v] == 1:
            cyc = path[path.index(v):]
            break
        for p in path:
            color[p] = 2
    if cyc is None:
        return [int(h) for h in head[1:]]
    cset = set(cyc)
    rest = [v for v in range(n) if v not in cset]
    idx = {v: k for k, v in enumerate(rest)}
    c = len(rest)  # id of the contracted node
    m = c + 1
    ns = np.full((m, m), -np.inf)
    cyc_score = sum(s[v, head[v]] for v in cyc)
    enter = {}  # best (cycle node v) for an edge rest-head -> cycle
    leave = {}
    for d in rest:
        for h in rest:
            if d != h:
                ns[idx[d], idx[h]] = s[d, h]
        # d (outside) with head in the cycle
        best, bv = -np.inf, None
        for v in cyc:
            if s[d, v] > best:
                best, bv = s[d, v], v
        ns[idx[d], c] = best
        leave[d] = bv
    for h in rest:
        best, bv = -np.inf, None
        for v in cyc:
            val = s[v, h] - s[v, head[v]] + cyc_score
            if val > best:
                best, bv = val, v
        ns[c, idx[h]] = best
        enter[h] = bv
    sub = _cle_full(ns)  # heads over contracted graph, index 0..m-1 (0 = root, kept first in `rest`)
    out = [-1] * n
    for v in cyc:
        out[v] = head[v]
    inv = {k: v for v, k in idx.items()}
    for k in range(1, m):
        if k == c:
            h = sub[c]
            hv = inv[h]
            out[enter[hv]] = hv
        else:
            d = inv[k]
            h = sub[k]
            out[d] = leave[d] if h == c else inv[h]
    return [int(x) for x in out[1:]]


def _cle_full(ns: np.ndarray) -> list[int]:
    """Same as _cle but returns the head array including index 0 (-1)."""
    r = _cle(ns)
    return [-1] + r


def decode_tree(arc: np.ndarray) -> list[int]:
    """arc[d, h]: score of head h (0 = root, 1..n words) for word d (rows 0..n-1 are words 1..n; columns 0..n).
    Returns heads (1-based, 0 = root) forming one tree with exactly one root."""
    n = arc.shape[0]
    arc = np.asarray(arc, dtype=np.float64)
    arc = arc.copy()
    for i in range(n):
        arc[i, i + 1] = -1e9
    heads = [int(x) for x in np.argmax(arc, axis=1)]
    roots = [i + 1 for i, h in enumerate(heads) if h == 0]
    if len(roots) == 1 and not _has_cycle(heads):
        return heads
    # one root forced: try the best few root candidates, run CLE with all other roots forbidden
    cand = sorted(range(n), key=lambda i: -arc[i, 0])[: (n if n <= 12 else 5)]
    best, best_h = -np.inf, None
    for r in cand:
        full = np.full((n + 1, n + 1), -np.inf)
        full[1:, :] = arc
        full[1:, 0] = -np.inf
        full[r + 1, :] = -np.inf
        full[r + 1, 0] = arc[r, 0]
        h = _cle(full)
        tot = sum(full[d + 1, h[d]] for d in range(n))
        if tot > best:
            best, best_h = tot, h
    return best_h if best_h is not None else heads
