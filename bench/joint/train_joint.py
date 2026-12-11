#!/usr/bin/env python3
"""Joint Thai word segmentation + UPOS + dependency parsing (+ clause ends) from raw text. Single file.

Architecture
  encoder (intfloat/multilingual-e5-large | xlm-roberta-large | any HF encoder with a fast tokenizer)
    -> every sub-word piece's hidden state is broadcast to its characters
    -> chars = proj(piece state) + char embedding + position-in-piece embedding -> 1-layer BiLSTM
    -> boundary heads: one logit per segmentation convention/corpus (tud, vistec, ws, khm), BCE, masked per example
    -> words (gold spans while training, predicted spans at inference) -> span vector
       [fwd state at last char ; bwd state at first char ; mean of char states] -> 1-layer word BiLSTM
    -> UPOS head, clause-end head, biaffine arc + label head (Dozat & Manning), all masked per example.

Losses are masked per example to the heads the example has labels for: a VISTEC line only trains the vistec boundary
head, a TUD sentence trains the tud boundary head, UPOS, arcs, labels and clause ends.

    python train_joint.py --train data/train.jsonl --dev data/dev.jsonl --out runs/e5l \
        --encoder intfloat/multilingual-e5-large --steps 12000 --bs 16 --accum 2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

CONVS = ["tud", "vistec", "ws", "khm"]
UPOS_TAGS = ["ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT",
             "SCONJ", "SYM", "VERB", "X"]
CONV_ALIASES = {"short": {"tud": 0.6, "ws": 0.4}, "long": {"vistec": 1.0}, "minimal": {"khm": 1.0},
                "all": {c: 1.0 for c in CONVS}}
WS = re.compile(r"\s+")


# ======================================================================================== helpers
def parse_conv(spec) -> dict[str, float]:
    """'tud' | 'short' | 'tud:0.6,ws:0.4' | 'all' -> normalised {convention: weight}."""
    if isinstance(spec, dict):
        w = dict(spec)
    elif spec in CONV_ALIASES:
        w = dict(CONV_ALIASES[spec])
    elif spec in CONVS:
        w = {spec: 1.0}
    else:
        w = {}
        for part in str(spec).split(","):
            k, _, v = part.partition(":")
            k = k.strip()
            if k in CONV_ALIASES:
                for kk, vv in CONV_ALIASES[k].items():
                    w[kk] = w.get(kk, 0) + vv * float(v or 1)
            else:
                if k not in CONVS:
                    raise ValueError(f"unknown convention {k!r}; use {CONVS}, {list(CONV_ALIASES)} or 'a:0.6,b:0.4'")
                w[k] = w.get(k, 0) + float(v or 1)
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


def align_words(text: str, words: list[str]) -> list[tuple[int, int]] | None:
    """Character spans of words in text (left to right, skipping whitespace); None if they do not fit."""
    spans, pos = [], 0
    for w in words:
        i = text.find(w, pos)
        if i < 0 or text[pos:i].strip():
            return None
        spans.append((i, i + len(w)))
        pos = i + len(w)
    return spans if not text[pos:].strip() else None


def char_id(c: str) -> int:
    o = ord(c)
    return o if o < 0x1000 else 0x1000 + (o % 1024)


N_CHARS = 0x1000 + 1024


def read_jsonl(p) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


# ======================================================================================== batching
class Batcher:
    """Turns examples into padded tensors. Used for training (labels) and inference (texts only)."""

    def __init__(self, tok, max_len: int, rel2id: dict[str, int] | None = None):
        self.tok, self.max_len, self.rel2id = tok, max_len, rel2id or {}
        self.upos2id = {t: i for i, t in enumerate(UPOS_TAGS)}

    def __call__(self, exs: list[dict]) -> dict:
        B = len(exs)
        enc = self.tok([e["text"] for e in exs], return_offsets_mapping=True, truncation=True, max_length=self.max_len)
        T = max(len(x) for x in enc["input_ids"])
        ids = torch.full((B, T), self.tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((B, T), dtype=torch.long)
        c2p_l, pos_l, cid_l, L_l = [], [], [], []
        for b, e in enumerate(exs):
            n = len(enc["input_ids"][b])
            ids[b, :n] = torch.tensor(enc["input_ids"][b])
            att[b, :n] = 1
            text, offs = e["text"], enc["offset_mapping"][b]
            c2p = np.zeros(len(text), dtype=np.int64)
            pos = np.zeros(len(text), dtype=np.int64)
            cov = np.zeros(len(text), dtype=bool)
            last_end = 0
            for p, (s, t) in enumerate(offs):
                if t > s:
                    c2p[s:t] = p
                    pos[s:t] = np.minimum(np.arange(t - s), 7)
                    cov[s:t] = True
                    last_end = max(last_end, t)
            rest = text[last_end:]  # chars after the last piece: invisible ones (spaces, ZWSP) are fine, anything else = truncated
            L = len(text) if all(c.isspace() or unicodedata.category(c) in ("Cf", "Zs", "Cc") for c in rest) else last_end
            prev = 1
            for c in range(L):
                if cov[c]:
                    prev = c2p[c]
                else:
                    c2p[c] = prev
            c2p_l.append(c2p[:L])
            pos_l.append(pos[:L])
            cid_l.append(np.array([char_id(c) for c in text[:L]], dtype=np.int64))
            L_l.append(L)
        Lc = max(max(L_l), 1)
        out = dict(input_ids=ids, attention_mask=att, n_chars=torch.tensor(L_l))
        for name, arrs, dt in (("char_piece", c2p_l, torch.long), ("char_pos", pos_l, torch.long), ("char_ids", cid_l, torch.long)):
            t = torch.zeros((B, Lc), dtype=dt)
            for b, a in enumerate(arrs):
                t[b, :len(a)] = torch.from_numpy(a)
            out[name] = t
        out["char_mask"] = (torch.arange(Lc)[None, :] < out["n_chars"][:, None])
        out["is_space"] = torch.zeros((B, Lc), dtype=torch.bool)
        for b, e in enumerate(exs):
            for c in range(L_l[b]):
                if e["text"][c].isspace():
                    out["is_space"][b, c] = True
        if "words" in exs[0] and exs[0].get("words") is not None:
            self._labels(exs, out, L_l, Lc)
        return out

    def _labels(self, exs, out, L_l, Lc):
        B = len(exs)
        bl = torch.full((B, Lc), -1, dtype=torch.long)  # -1 = no loss (spaces, unlabelled)
        conv = torch.full((B,), -1, dtype=torch.long)
        spans_all, ok = [], []
        for b, e in enumerate(exs):
            sp = align_words(e["text"], e["words"])
            if sp is None:
                raise ValueError(f"words do not fit the text of {e.get('id')}")
            complete = bool(sp) and sp[-1][1] <= L_l[b]
            keep = [s for s in sp if s[1] <= L_l[b]]
            spans_all.append(keep)
            ok.append(complete)
            starts = {a for a, _ in keep}
            for c in range(L_l[b]):
                if not e["text"][c].isspace():
                    bl[b, c] = 1 if c in starts else 0
            conv[b] = CONVS.index(e["conv"]) if e.get("conv") in CONVS else -1
        W = max(1, max(len(s) for s in spans_all))
        spans = torch.zeros((B, W, 2), dtype=torch.long)
        spans[:, :, 1] = 1
        wmask = torch.zeros((B, W), dtype=torch.bool)
        upos = torch.full((B, W), -1, dtype=torch.long)
        head = torch.full((B, W), -1, dtype=torch.long)
        rel = torch.full((B, W), -1, dtype=torch.long)
        clause = torch.full((B, W), -1, dtype=torch.long)
        for b, e in enumerate(exs):
            n = len(spans_all[b])
            if n:
                spans[b, :n] = torch.tensor(spans_all[b])
                wmask[b, :n] = True
            if "upos" in e and ok[b]:
                upos[b, :n] = torch.tensor([self.upos2id.get(u, self.upos2id["X"]) for u in e["upos"][:n]])
                head[b, :n] = torch.tensor(e["head"][:n])
                rel[b, :n] = torch.tensor([self.rel2id.get(r, 0) for r in e["deprel"][:n]])
                if "clause_end" in e:
                    clause[b, :n] = torch.tensor(e["clause_end"][:n])
        out.update(boundary=bl, conv=conv, spans=spans, word_mask=wmask, upos=upos, head=head, rel=rel, clause=clause)


# ======================================================================================== model
class Biaffine(nn.Module):
    def __init__(self, k: int, n_out: int = 1):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(k + 1, n_out, k + 1))
        nn.init.xavier_uniform_(self.W.view(k + 1, -1))

    def forward(self, d, h):  # d: (B,N,k), h: (B,M,k) -> (B,N,M,n_out)
        d = torch.cat([d, torch.ones_like(d[..., :1])], -1)
        h = torch.cat([h, torch.ones_like(h[..., :1])], -1)
        return torch.einsum("bnk,kol,bml->bnmo", d, self.W, h)


def mlp(i, o, p):
    return nn.Sequential(nn.Linear(i, o), nn.GELU(), nn.Dropout(p))


class JointModel(nn.Module):
    def __init__(self, enc, n_rel: int, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.enc = enc
        h = enc.config.hidden_size
        d, lh, wd, p = cfg["char_dim"], cfg["lstm"], cfg["word_dim"], cfg["drop"]
        self.proj = nn.Linear(h, d)
        self.cemb = nn.Embedding(N_CHARS, d)
        self.pemb = nn.Embedding(8, d)
        self.ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(p)
        self.clstm = nn.LSTM(d, lh, num_layers=1, batch_first=True, bidirectional=True)
        self.bound = nn.Linear(2 * lh, len(CONVS))
        self.span_proj = nn.Sequential(nn.Linear(4 * lh, wd), nn.GELU(), nn.Dropout(p))
        self.wlstm = nn.LSTM(wd, wd // 2, num_layers=cfg["word_layers"], batch_first=True, bidirectional=True) if cfg["word_layers"] else None
        self.upos = nn.Sequential(nn.Linear(wd, wd), nn.GELU(), nn.Dropout(p), nn.Linear(wd, len(UPOS_TAGS)))
        self.clause = nn.Linear(wd, 1)
        self.root = nn.Parameter(torch.zeros(wd))
        ak, rk = cfg["arc_dim"], cfg["rel_dim"]
        self.arc_d, self.arc_h = mlp(wd, ak, p), mlp(wd, ak, p)
        self.rel_d, self.rel_h = mlp(wd, rk, p), mlp(wd, rk, p)
        self.arc_bi, self.rel_bi = Biaffine(ak, 1), Biaffine(rk, n_rel)
        self.n_rel = n_rel

    # ---- stage 1: characters and boundaries
    def chars(self, b: dict):
        dt = b["input_ids"].device.type
        hid = self.enc(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state  # caller's autocast
        with torch.autocast(device_type=dt, enabled=False):  # the heads run in fp32
            hid = hid.float()
            idx = b["char_piece"].unsqueeze(-1).expand(-1, -1, hid.size(-1))
            pc = torch.gather(hid, 1, idx)
            x = self.ln(self.proj(pc) + self.cemb(b["char_ids"]) + self.pemb(b["char_pos"]))
            x = self.drop(x)
            lens = b["n_chars"].clamp(min=1).cpu()
            packed = pack_padded_sequence(x, lens, batch_first=True, enforce_sorted=False)
            H, _ = self.clstm(packed)
            H, _ = pad_packed_sequence(H, batch_first=True, total_length=x.size(1))
            H = self.drop(H)
            return H, self.bound(H)

    # ---- stage 2: words
    def words(self, H, spans, wmask):
        """H (B,Lc,2*lh); spans (B,W,2) char [a,b); returns contextual word vectors (B,W,wd)."""
        lh = H.size(-1) // 2
        a, e = spans[..., 0], spans[..., 1]
        Hf, Hb = H[..., :lh], H[..., lh:]
        fwd = torch.gather(Hf, 1, (e - 1).clamp(min=0).unsqueeze(-1).expand(-1, -1, lh))
        bwd = torch.gather(Hb, 1, a.unsqueeze(-1).expand(-1, -1, lh))
        cs = torch.cat([torch.zeros_like(H[:, :1]), H.cumsum(1)], 1)
        n = (e - a).clamp(min=1).unsqueeze(-1).to(H.dtype)
        mean = (torch.gather(cs, 1, e.unsqueeze(-1).expand(-1, -1, H.size(-1))) - torch.gather(cs, 1, a.unsqueeze(-1).expand(-1, -1, H.size(-1)))) / n
        w = self.span_proj(torch.cat([fwd, bwd, mean], -1))
        if self.wlstm is not None:
            lens = wmask.sum(1).clamp(min=1).cpu()
            packed = pack_padded_sequence(w, lens, batch_first=True, enforce_sorted=False)
            w, _ = self.wlstm(packed)
            w, _ = pad_packed_sequence(w, batch_first=True, total_length=wmask.size(1))
        return self.drop(w)

    def parser_reps(self, w, wmask):
        B, W, d = w.shape
        root = self.root.expand(B, 1, d)
        wr = torch.cat([root, w], 1)  # index 0 = root
        return dict(arc_d=self.arc_d(w), arc_h=self.arc_h(wr), rel_d=self.rel_d(w), rel_h=self.rel_h(wr))

    def arc_scores(self, r, wmask):
        s = self.arc_bi(r["arc_d"], r["arc_h"]).squeeze(-1)  # (B,W,W+1): dependent i, head j (0 = root)
        B, W, M = s.shape
        valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=s.device), wmask], 1)  # heads
        s = s.masked_fill(~valid[:, None, :], -1e4)
        eye = torch.zeros((W, M), dtype=torch.bool, device=s.device)
        eye[torch.arange(W), torch.arange(W) + 1] = True
        return s.masked_fill(eye[None], -1e4)

    def rel_scores(self, r, heads):
        """heads (B,W) 0..W; label logits (B,W,n_rel) for the given heads."""
        hsel = torch.gather(r["rel_h"], 1, heads.clamp(min=0).unsqueeze(-1).expand(-1, -1, r["rel_h"].size(-1)))
        d = torch.cat([r["rel_d"], torch.ones_like(r["rel_d"][..., :1])], -1)
        h = torch.cat([hsel, torch.ones_like(hsel[..., :1])], -1)
        t = torch.einsum("bnk,kol->bnol", d, self.rel_bi.W)
        return torch.einsum("bnol,bnl->bno", t, h)

    # ---- training loss
    def loss(self, b: dict, w: dict) -> tuple[torch.Tensor, dict]:
        H, blog = self.chars(b)
        conv = b["conv"]
        logs = {}
        total = H.new_zeros(())
        lab = b["boundary"]
        has_conv = (conv >= 0)
        if has_conv.any():
            sel = torch.gather(blog, 2, conv.clamp(min=0)[:, None, None].expand(-1, blog.size(1), 1)).squeeze(-1)
            m = (lab >= 0) & has_conv[:, None]
            l = F.binary_cross_entropy_with_logits(sel[m], lab[m].float())
            total = total + w["seg"] * l
            logs["seg"] = l.item()
        wm = b["word_mask"]
        has_w = (b["upos"] >= 0)
        if has_w.any():
            with torch.autocast(device_type=H.device.type, enabled=False):
                wv = self.words(H, b["spans"], wm)
                lm = has_w
                l = F.cross_entropy(self.upos(wv)[lm], b["upos"][lm])
                total = total + w["upos"] * l
                logs["upos"] = l.item()
                r = self.parser_reps(wv, wm)
                arc = self.arc_scores(r, wm)
                hm = lm & (b["head"] >= 0)
                la = F.cross_entropy(arc[hm], b["head"][hm])
                lr = F.cross_entropy(self.rel_scores(r, b["head"])[hm], b["rel"][hm])
                total = total + w["arc"] * la + w["rel"] * lr
                logs["arc"], logs["rel"] = la.item(), lr.item()
                cm = lm & (b["clause"] >= 0)
                if cm.any() and w["clause"] > 0:
                    lc = F.binary_cross_entropy_with_logits(self.clause(wv).squeeze(-1)[cm], b["clause"][cm].float())
                    total = total + w["clause"] * lc
                    logs["clause"] = lc.item()
        return total, logs


def build_model(encoder: str, n_rel: int, cfg: dict, pretrained: bool = True, local_dir: str | None = None):
    from transformers import AutoConfig, AutoModel
    if pretrained:
        enc = AutoModel.from_pretrained(encoder, add_pooling_layer=False) if "xlm" in encoder.lower() or "e5" in encoder.lower() else AutoModel.from_pretrained(encoder)
    else:
        enc = AutoModel.from_config(AutoConfig.from_pretrained(local_dir or encoder))
    return JointModel(enc, n_rel, cfg)


# ======================================================================================== inference
class Parser:
    """raw text -> words, UPOS, heads, deprels, clause ends. Used by training (dev), predict.py and bench_adapters.py."""

    def __init__(self, model: JointModel, tok, rel_names: list[str], device, max_len: int = 512, bs: int = 32,
                 amp: torch.dtype | None = None, max_chars: int = 700):
        self.m, self.tok, self.rels, self.dev, self.bs, self.amp, self.max_chars = model, tok, rel_names, device, bs, amp, max_chars
        self.batcher = Batcher(tok, max_len, {r: i for i, r in enumerate(rel_names)})

    @staticmethod
    def _split_long(text: str, n: int) -> list[tuple[int, str]]:
        """Pieces of <= n characters (cut at a space near the end); returns (offset, piece)."""
        if len(text) <= n:
            return [(0, text)]
        out, pos = [], 0
        while pos < len(text):
            if len(text) - pos <= n:
                out.append((pos, text[pos:]))
                break
            cut = text.rfind(" ", pos + n // 2, pos + n)
            cut = pos + n if cut < 0 else cut + 1
            out.append((pos, text[pos:cut]))
            pos = cut
        return out

    @staticmethod
    def _pieces(texts, forced, max_chars):
        pieces, owner, forced_sp = [], [], {}
        for i, t in enumerate(texts):
            if forced is not None:  # gold words given: no splitting, no boundary decision
                forced_sp[len(pieces)] = align_words(t, forced[i])
                if forced_sp[len(pieces)] is None:
                    raise ValueError(f"forced words do not fit the text: {t!r}")
                pieces.append(t)
                owner.append((i, 0))
                continue
            for off, p in Parser._split_long(t, max_chars):
                pieces.append(p)
                owner.append((i, off))
        return pieces, owner, forced_sp

    @staticmethod
    def _starts(starts, is_space, char_mask):
        """Word-start mask from the thresholded boundary mask (a non-space char after a space / at the start always starts a word)."""
        starts = starts & ~is_space & char_mask
        prev_sp = torch.cat([torch.ones_like(is_space[:, :1]), is_space[:, :-1]], 1)
        return (starts | (prev_sp & ~is_space)) & char_mask & ~is_space

    @staticmethod
    def _word_spans(starts, n_chars, idx, pieces, forced_sp):
        spans_l = []
        for j, k in enumerate(idx):
            if k in forced_sp:
                spans_l.append(forced_sp[k])
                continue
            L = int(n_chars[j])
            st = [c for c in range(L) if starts[j, c]]
            sp = []
            for q, a in enumerate(st):
                e = st[q + 1] if q + 1 < len(st) else L
                while e > a + 1 and pieces[k][e - 1].isspace():
                    e -= 1
                # a word ends at the next space too
                z = a
                while z < e and not pieces[k][z].isspace():
                    z += 1
                sp.append((a, z))
            spans_l.append(sp)
        return spans_l

    @staticmethod
    def _span_tensors(spans_l, dev):
        W = max(1, max(len(x) for x in spans_l))
        spans = torch.zeros((len(spans_l), W, 2), dtype=torch.long)
        spans[:, :, 1] = 1
        wmask = torch.zeros((len(spans_l), W), dtype=torch.bool)
        for j, sp in enumerate(spans_l):
            if sp:
                spans[j, :len(sp)] = torch.tensor(sp)
                wmask[j, :len(sp)] = True
        return spans.to(dev), wmask.to(dev), W

    @staticmethod
    def _merge(res, owner, n_texts, parse):
        # merge pieces of one text (only for lines longer than max_chars): later roots hang on the first root
        merged = [None] * n_texts
        for k, (i, off) in enumerate(owner):
            r = res[k]
            r["spans"] = [(a + off, z + off) for a, z in r["spans"]]
            if merged[i] is None:
                merged[i] = r
                continue
            m = merged[i]
            base = len(m["words"])
            if parse:
                root1 = m["head"].index(0) + 1 if 0 in m["head"] else 1
                m["head"] += [(h + base) if h else root1 for h in r["head"]]
                m["deprel"] += [("parataxis" if h == 0 else d) for h, d in zip(r["head"], r["deprel"])]
                m["upos"] += r["upos"]
                m["clause_end"][-1:] = [1]
                m["clause_end"] += r["clause_end"]
            m["words"] += r["words"]
            m["spans"] += r["spans"]
        return merged

    @torch.no_grad()
    def parse(self, texts: list[str], conv="short", thr: float = 0.5, parse: bool = True, forced: list[list[str]] | None = None) -> list[dict]:
        """One result per input text: words, spans (char offsets in the text), upos, head, deprel, clause_end."""
        from thai_rules import decode_tree
        cw = parse_conv(conv)
        pieces, owner, forced_sp = self._pieces(texts, forced, self.max_chars)
        order = sorted(range(len(pieces)), key=lambda k: len(pieces[k]))
        res = [None] * len(pieces)
        self.m.eval()
        for s in range(0, len(order), self.bs):
            idx = order[s:s + self.bs]
            exs = [{"text": pieces[k]} for k in idx]
            b = self.batcher(exs)
            b = {k: (v.to(self.dev) if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.autocast(device_type=self.dev.type, dtype=self.amp, enabled=self.amp is not None):
                H, blog = self.m.chars(b)
            p = torch.zeros_like(blog[..., 0])
            for c, wgt in cw.items():
                p = p + wgt * torch.sigmoid(blog[..., CONVS.index(c)])
            starts = self._starts(p >= thr, b["is_space"], b["char_mask"])
            spans_l = self._word_spans(starts, b["n_chars"], idx, pieces, forced_sp)
            spans, wmask, W = self._span_tensors(spans_l, self.dev)
            outs = [dict(words=[pieces[k][a:z] for a, z in sp], spans=sp) for k, sp in zip(idx, spans_l)]
            if parse:
                with torch.autocast(device_type=self.dev.type, enabled=False):
                    wv = self.m.words(H, spans, wmask)
                    up = self.m.upos(wv).argmax(-1).cpu()
                    cl = (torch.sigmoid(self.m.clause(wv).squeeze(-1)) >= 0.5).cpu()
                    r = self.m.parser_reps(wv, wmask)
                    arc = self.m.arc_scores(r, wmask).cpu().numpy()
                    heads = torch.zeros((len(idx), W), dtype=torch.long)
                    for j, sp in enumerate(spans_l):
                        n = len(sp)
                        if n:
                            heads[j, :n] = torch.tensor(decode_tree(arc[j, :n, :n + 1]))
                    rel = self.m.rel_scores(r, heads.to(self.dev)).argmax(-1).cpu()
                for j, o in enumerate(outs):
                    n = len(o["words"])
                    o["upos"] = [UPOS_TAGS[x] for x in up[j, :n].tolist()]
                    o["head"] = heads[j, :n].tolist()
                    o["deprel"] = [self.rels[x] for x in rel[j, :n].tolist()]
                    o["clause_end"] = cl[j, :n].int().tolist()
            for j, k in enumerate(idx):
                res[k] = outs[j]
        return self._merge(res, owner, len(texts), parse)


class Ensemble:
    """Several Parsers (may differ in encoder / tokenizer) run on the same texts and averaged before any decision:
    boundary probabilities per character (for the chosen convention, then --thr), UPOS distributions and clause-end
    probabilities per word, head distributions (softmax over heads per dependent; the tree is the one-root
    Chu-Liu/Edmonds decode of the log of the mean) and relation distributions for the decoded heads. All models stay
    loaded; each runs its own encoder on the same texts / words. Same `parse` signature as Parser."""

    def __init__(self, parsers: list[Parser]):
        self.ps = parsers
        self.bs, self.max_chars = parsers[0].bs, parsers[0].max_chars
        self.rels = sorted({r for p in parsers for r in p.rels}) if any(p.rels != parsers[0].rels for p in parsers) else list(parsers[0].rels)
        self.rmap = [torch.tensor([self.rels.index(r) for r in p.rels]) for p in parsers]

    @staticmethod
    def _pad(t, width):
        return t if t.size(1) == width else torch.cat([t, t.new_zeros((t.size(0), width - t.size(1)))], 1)

    @torch.no_grad()
    def parse(self, texts: list[str], conv="short", thr: float = 0.5, parse: bool = True, forced: list[list[str]] | None = None) -> list[dict]:
        from thai_rules import decode_tree
        cw = parse_conv(conv)
        M = len(self.ps)
        pieces, owner, forced_sp = Parser._pieces(texts, forced, self.max_chars)
        order = sorted(range(len(pieces)), key=lambda k: len(pieces[k]))
        res = [None] * len(pieces)
        for p in self.ps:
            p.m.eval()
        for s in range(0, len(order), self.bs):
            idx = order[s:s + self.bs]
            exs = [{"text": pieces[k]} for k in idx]
            Hs, bs_, probs = [], [], []
            for p in self.ps:
                b = p.batcher(exs)
                b = {k: (v.to(p.dev) if torch.is_tensor(v) else v) for k, v in b.items()}
                with torch.autocast(device_type=p.dev.type, dtype=p.amp, enabled=p.amp is not None):
                    H, blog = p.m.chars(b)
                q = torch.zeros_like(blog[..., 0])
                for c, wgt in cw.items():
                    q = q + wgt * torch.sigmoid(blog[..., CONVS.index(c)])
                Hs.append(H)
                bs_.append(b)
                probs.append(q.cpu())
            # a text cut by one tokenizer's length limit keeps the shortest length
            Wc = max(q.size(1) for q in probs)
            n_chars = torch.stack([b["n_chars"].cpu() for b in bs_]).min(0).values
            pm = sum(self._pad(q, Wc) for q in probs) / M
            is_space = self._pad(bs_[0]["is_space"].cpu(), Wc)
            char_mask = torch.arange(Wc)[None, :] < n_chars[:, None]
            starts = Parser._starts(pm >= thr, is_space, char_mask)
            spans_l = Parser._word_spans(starts, n_chars, idx, pieces, forced_sp)
            outs = [dict(words=[pieces[k][a:z] for a, z in sp], spans=sp) for k, sp in zip(idx, spans_l)]
            if parse:
                up = cl = arc = None
                reps = []
                for p, H in zip(self.ps, Hs):
                    spans, wmask, W = Parser._span_tensors(spans_l, p.dev)
                    with torch.autocast(device_type=p.dev.type, enabled=False):
                        wv = p.m.words(H, spans, wmask)
                        u = torch.softmax(p.m.upos(wv), -1).cpu()
                        c = torch.sigmoid(p.m.clause(wv).squeeze(-1)).cpu()
                        r = p.m.parser_reps(wv, wmask)
                        a_ = torch.softmax(p.m.arc_scores(r, wmask), -1).cpu()
                    up = u / M if up is None else up + u / M
                    cl = c / M if cl is None else cl + c / M
                    arc = a_ / M if arc is None else arc + a_ / M
                    reps.append(r)
                arc = np.log(np.maximum(arc.numpy().astype(np.float64), 1e-12))
                heads = torch.zeros((len(idx), W), dtype=torch.long)
                for j, sp in enumerate(spans_l):
                    n = len(sp)
                    if n:
                        heads[j, :n] = torch.tensor(decode_tree(arc[j, :n, :n + 1]))
                rel = None
                for p, r, rm in zip(self.ps, reps, self.rmap):
                    with torch.autocast(device_type=p.dev.type, enabled=False):
                        rp = torch.softmax(p.m.rel_scores(r, heads.to(p.dev)), -1).cpu()
                    full = torch.zeros(rp.shape[:-1] + (len(self.rels),))
                    full[..., rm] = rp
                    rel = full / M if rel is None else rel + full / M
                up, rel, cl = up.argmax(-1), rel.argmax(-1), cl >= 0.5
                for j, o in enumerate(outs):
                    n = len(o["words"])
                    o["upos"] = [UPOS_TAGS[x] for x in up[j, :n].tolist()]
                    o["head"] = heads[j, :n].tolist()
                    o["deprel"] = [self.rels[x] for x in rel[j, :n].tolist()]
                    o["clause_end"] = cl[j, :n].int().tolist()
            for j, k in enumerate(idx):
                res[k] = outs[j]
        return Parser._merge(res, owner, len(texts), parse)


def load_parsers(ckpts: str, device: str | None = None, bs: int = 32, max_chars: int = 700, bf16: bool = False):
    """`a.pt` -> Parser (unchanged behaviour); `a.pt,b.pt,...` -> Ensemble of the checkpoints."""
    paths = [c.strip() for c in ckpts.split(",") if c.strip()]
    if len(paths) == 1:
        return load_parser(paths[0], device, bs, max_chars, bf16)
    return Ensemble([load_parser(c, device, bs, max_chars, bf16) for c in paths])


def load_parser(ckpt: str, device: str | None = None, bs: int = 32, max_chars: int = 700, bf16: bool = False) -> Parser:
    """Rebuild a Parser from best_*.pt (the tokenizer and encoder config sit in <dir>/tokenizer)."""
    from transformers import AutoTokenizer
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    tokdir = Path(ckpt).parent / "tokenizer"
    tok = AutoTokenizer.from_pretrained(tokdir)
    model = build_model(ck["encoder"], ck["n_rel"], ck["cfg"], pretrained=False, local_dir=str(tokdir))
    miss, unexp = model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in ck["model"].items()}, strict=False)
    bad = [k for k in list(miss) + list(unexp) if "pooler" not in k]  # the unused pooler may differ between builds
    if bad:
        raise RuntimeError(f"checkpoint does not match the model: {bad[:5]}")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(dev).eval()
    return Parser(model, tok, ck["deprel"], dev, 512, bs=bs, amp=torch.bfloat16 if bf16 and dev.type == "cuda" else None, max_chars=max_chars)


# ======================================================================================== metrics
def nows_spans(text: str, spans):
    """Spans in the text with all whitespace removed (the scorers' alignment)."""
    offs, k = [], 0
    for ch in text:
        offs.append(k)
        if not ch.isspace():
            k += 1
    offs.append(k)
    return [(offs[a], offs[z]) for a, z in spans]


def prf(tp, ns, ng):
    p = tp / ns if ns else 0.0
    r = tp / ng if ng else 0.0
    return 100 * 2 * p * r / (p + r) if p + r else 0.0


def raw_scores(rows: list[dict], preds: list[dict]) -> dict:
    """Word F1 for every row; UPOS / UAS / LAS F1 for rows with a gold tree (CoNLL 2018 definitions, as the benchmark)."""
    tp = ns = ng = 0
    t = dict(upos=0, uas=0, las=0, words=0, ns=0, ng=0)
    for r, p in zip(rows, preds):
        gsp = align_words(r["text"], r["words"])
        gn = nows_spans(r["text"], gsp)
        pn = nows_spans(r["text"], p["spans"])
        g_idx = {s: i for i, s in enumerate(gn)}
        p2g = {j: g_idx[s] for j, s in enumerate(pn) if s in g_idx}
        tp += len(p2g)
        ns += len(pn)
        ng += len(gn)
        if "upos" in r and "upos" in p:
            t["ns"] += len(pn)
            t["ng"] += len(gn)
            t["words"] += len(p2g)
            for j, i in p2g.items():
                gh, gr = r["head"][i], r["deprel"][i].split(":")[0]
                ph = p["head"][j]
                ok = (ph == 0) if gh == 0 else (ph > 0 and p2g.get(ph - 1) == gh - 1)
                t["uas"] += ok
                t["las"] += ok and p["deprel"][j].split(":")[0] == gr
                t["upos"] += r["upos"][i] == p["upos"][j]
    out = {"word_f1": prf(tp, ns, ng)}
    if t["ng"]:
        out.update(upos_f1=prf(t["upos"], t["ns"], t["ng"]), uas_f1=prf(t["uas"], t["ns"], t["ng"]),
                   las_f1=prf(t["las"], t["ns"], t["ng"]), tud_word_f1=prf(t["words"], t["ns"], t["ng"]))
    return out


def evaluate_dev(parser: Parser, dev: list[dict], per_conv: int, convs=CONVS) -> dict:
    m: dict[str, float] = {}
    for c in convs:
        rows = [r for r in dev if r["conv"] == c][:per_conv]
        if not rows:
            continue
        has_tree = "upos" in rows[0]
        pred = parser.parse([r["text"] for r in rows], conv=c, parse=has_tree)
        s = raw_scores(rows, pred)
        m[f"seg_{c}"] = s["word_f1"]
        if has_tree:
            m.update(upos=s["upos_f1"], uas=s["uas_f1"], las=s["las_f1"])
    segs = [v for k, v in m.items() if k.startswith("seg_")]
    m["seg"] = float(np.mean(segs)) if segs else 0.0
    parts = [m["seg"]] + [m[k] for k in ("upos", "las") if k in m]
    m["comp"] = float(np.mean(parts))
    return m


# ======================================================================================== training
class MixSampler:
    """Infinite stream of examples: each micro-batch draws its examples from the sources by the --mix weights."""

    def __init__(self, rows: list[dict], mix: dict[str, float], seed: int):
        self.by = {}
        for r in rows:
            self.by.setdefault(r["src"], []).append(r)
        miss = [k for k in mix if k not in self.by]
        if miss:
            raise SystemExit(f"--mix names {miss} but the training file has {list(self.by)}")
        self.rng = random.Random(seed)
        self.names = [k for k in mix if mix[k] > 0]
        self.w = [mix[k] for k in self.names]
        self.perm = {k: [] for k in self.names}

    def draw(self, k: str) -> dict:
        if not self.perm[k]:
            self.perm[k] = list(range(len(self.by[k])))
            self.rng.shuffle(self.perm[k])
        return self.by[k][self.perm[k].pop()]

    def batch(self, n: int) -> list[dict]:
        return [self.draw(k) for k in self.rng.choices(self.names, self.w, k=n)]


def lr_lambda(step, warm, total):
    if step < warm:
        return (step + 1) / warm
    return max(0.0, (total - step) / max(1, total - warm))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default="intfloat/multilingual-e5-large")
    ap.add_argument("--steps", type=int, default=12000, help="optimizer steps")
    ap.add_argument("--bs", type=int, default=16, help="examples per micro-batch")
    ap.add_argument("--accum", type=int, default=2, help="micro-batches per optimizer step")
    ap.add_argument("--mix", default="tud=0.2,vistec=0.25,ws=0.05,khm=0.5", help="share of each source in a batch")
    ap.add_argument("--lr-enc", type=float, default=2e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.06, help="fraction of steps")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=512, help="max sub-word pieces")
    ap.add_argument("--char-dim", type=int, default=512)
    ap.add_argument("--lstm", type=int, default=256, help="char BiLSTM hidden size per direction")
    ap.add_argument("--word-dim", type=int, default=512)
    ap.add_argument("--word-layers", type=int, default=1)
    ap.add_argument("--arc-dim", type=int, default=256)
    ap.add_argument("--rel-dim", type=int, default=128)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--w-seg", type=float, default=1.0)
    ap.add_argument("--w-upos", type=float, default=1.0)
    ap.add_argument("--w-arc", type=float, default=1.0)
    ap.add_argument("--w-rel", type=float, default=1.0)
    ap.add_argument("--w-clause", type=float, default=0.3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--dev-max", type=int, default=1000, help="dev rows per convention (TUD dev is always whole)")
    ap.add_argument("--save-best", default="comp,seg,las", help="metrics that keep a best checkpoint: comp seg upos las seg_tud ...")
    ap.add_argument("--save-dtype", choices=["fp16", "bf16", "fp32"], default="fp16", help="dtype of the encoder weights in checkpoints")
    ap.add_argument("--precision", choices=["auto", "bf16", "fp32"], default="auto")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing in the encoder (saves memory)")
    ap.add_argument("--freeze-enc-steps", type=int, default=0, help="train only the heads for this many steps")
    ap.add_argument("--subset", default="", help="smoke test: rows per source, e.g. tud=300,vistec=300,ws=100,khm=200")
    ap.add_argument("--dev-subset", default="", help="smoke test: dev rows per source")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=20)
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    dev_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = None
    if a.precision == "bf16" or (a.precision == "auto" and dev_t.type == "cuda" and torch.cuda.is_bf16_supported()):
        amp = torch.bfloat16
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))

    train, dev = read_jsonl(a.train), read_jsonl(a.dev)
    for spec, name in ((a.subset, "train"), (a.dev_subset, "dev")):
        if spec:
            lim = {k: int(v) for k, v in (x.split("=") for x in spec.split(","))}
            rows = train if name == "train" else dev
            cnt, keep = {}, []
            for r in rows:
                if cnt.get(r["src"], 0) < lim.get(r["src"], 10 ** 9):
                    cnt[r["src"]] = cnt.get(r["src"], 0) + 1
                    keep.append(r)
            if name == "train":
                train = keep
            else:
                dev = keep
    rels = sorted({d.split(":")[0] for r in train + dev if "deprel" in r for d in r["deprel"]})
    if not rels:
        raise SystemExit("no dependency labels in the training file")
    (out / "vocab.json").write_text(json.dumps({"deprel": rels, "upos": UPOS_TAGS, "convs": CONVS}, ensure_ascii=False))
    print(f"train {len(train)} rows, dev {len(dev)} rows, {len(rels)} deprels, device {dev_t}, amp {amp}", flush=True)

    from transformers import AutoConfig, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.encoder)
    tok.save_pretrained(out / "tokenizer")
    AutoConfig.from_pretrained(a.encoder).save_pretrained(out / "tokenizer")
    cfg = dict(char_dim=a.char_dim, lstm=a.lstm, word_dim=a.word_dim, word_layers=a.word_layers, drop=a.drop,
               arc_dim=a.arc_dim, rel_dim=a.rel_dim)
    model = build_model(a.encoder, len(rels), cfg).to(dev_t)
    if a.grad_ckpt:
        model.enc.gradient_checkpointing_enable()
    n_enc = sum(p.numel() for p in model.enc.parameters())
    n_all = sum(p.numel() for p in model.parameters())
    print(f"parameters: encoder {n_enc / 1e6:.1f}M, heads {(n_all - n_enc) / 1e6:.1f}M", flush=True)

    enc_params = [p for n, p in model.named_parameters() if n.startswith("enc.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    nd = lambda n: n.endswith(".bias") or "LayerNorm" in n or ".ln." in n or n.startswith("ln.")  # noqa: E731
    groups = [
        dict(params=[p for n, p in model.named_parameters() if n.startswith("enc.") and not nd(n)], lr=a.lr_enc, weight_decay=a.wd),
        dict(params=[p for n, p in model.named_parameters() if n.startswith("enc.") and nd(n)], lr=a.lr_enc, weight_decay=0.0),
        dict(params=head_params, lr=a.lr_head, weight_decay=0.0),
    ]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8)
    warm = max(1, int(a.warmup * a.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, warm, a.steps))

    mix = {k: float(v) for k, v in (x.split("=") for x in a.mix.split(","))}
    sampler = MixSampler(train, mix, a.seed)
    batcher = Batcher(tok, a.max_len, {r: i for i, r in enumerate(rels)})
    parser = Parser(model, tok, rels, dev_t, a.max_len, bs=32, amp=amp)
    weights = dict(seg=a.w_seg, upos=a.w_upos, arc=a.w_arc, rel=a.w_rel, clause=a.w_clause)
    save_best = [s for s in a.save_best.split(",") if s]
    best = {k: -1.0 for k in save_best}
    log = (out / "log.jsonl").open("a")

    def save(name: str, step: int, metrics: dict):
        dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[a.save_dtype]
        sd = {k: (v.to(dt) if k.startswith("enc.") and v.is_floating_point() else v) for k, v in model.state_dict().items()}
        torch.save(dict(model=sd, cfg=cfg, encoder=a.encoder, deprel=rels, step=step, metrics=metrics,
                        n_rel=len(rels)), out / f"best_{name}.pt")

    t0 = time.time()
    run = {}
    model.train()
    for step in range(1, a.steps + 1):
        if a.freeze_enc_steps:
            for p in enc_params:
                p.requires_grad_(step > a.freeze_enc_steps)
        for _ in range(a.accum):
            b = batcher(sampler.batch(a.bs))
            b = {k: (v.to(dev_t) if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.autocast(device_type=dev_t.type, dtype=amp, enabled=amp is not None):
                loss, logs = model.loss(b, weights)
            (loss / a.accum).backward()
            for k, v in logs.items():
                run[k] = run.get(k, 0.0) + v / a.accum
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        if torch.isfinite(gn):
            opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if step % a.log_every == 0 or step == 1:
            el = time.time() - t0
            msg = {"step": step, "sec": round(el, 1), "lr": sched.get_last_lr()[0], **{k: round(v / (1 if step == 1 else a.log_every), 4) for k, v in run.items()}}
            print(json.dumps(msg), flush=True)
            log.write(json.dumps(msg) + "\n")
            log.flush()
            run = {}
        if step % a.eval_every == 0 or step == a.steps:
            m = evaluate_dev(parser, dev, a.dev_max)
            model.train()
            m = {k: round(v, 2) for k, v in m.items()}
            print(json.dumps({"step": step, "dev": m}), flush=True)
            log.write(json.dumps({"step": step, "dev": m}) + "\n")
            log.flush()
            for k in save_best:
                if k in m and m[k] > best[k]:
                    best[k] = m[k]
                    save(k, step, m)
                    print(f"  saved best_{k}.pt (step {step}, {k}={m[k]})", flush=True)
            (out / "best.json").write_text(json.dumps(best))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
