#!/usr/bin/env python3
"""Export the word-segmentation part of a joint checkpoint for the Rust `seg-bert` command, and write PyTorch reference
outputs to check the Rust port against.

    python export_seg.py runs/e5l/best_comp.pt out_dir [--ref texts.txt --ref-out ref.jsonl --convention short]

out_dir gets a Hugging Face encoder directory plus the segmentation head:
  config.json, tokenizer.json, model.safetensors   the encoder (float16), read by `thai-nlp bert-import`
  seg_head.safetensors                             proj, char / position embeddings, LayerNorm, char BiLSTM,
                                                   boundary head (float32)
  seg_head.json                                    conventions (head columns), max_len, max_chars, convention weights

With --ref, every line of texts.txt goes through the PyTorch Parser (float32, CPU). ref.jsonl then gets one record per
line with the words and each character's boundary probability for --convention.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_joint import CONVS, N_CHARS, load_parser, parse_conv  # noqa: E402

HEAD_KEYS = ["proj.weight", "proj.bias", "cemb.weight", "pemb.weight", "ln.weight", "ln.bias",
             "clstm.weight_ih_l0", "clstm.weight_hh_l0", "clstm.bias_ih_l0", "clstm.bias_hh_l0",
             "clstm.weight_ih_l0_reverse", "clstm.weight_hh_l0_reverse", "clstm.bias_ih_l0_reverse",
             "clstm.bias_hh_l0_reverse", "bound.weight", "bound.bias"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--ref", help="texts, one per line, for PyTorch reference outputs")
    ap.add_argument("--ref-out")
    ap.add_argument("--convention", default="short")
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    from safetensors.torch import save_file

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    tokdir = Path(a.ckpt).parent / "tokenizer"
    sd = ck["model"]
    enc = {k[len("enc."):]: v.to(torch.float16).contiguous() for k, v in sd.items()
           if k.startswith("enc.") and "pooler" not in k}
    save_file(enc, str(out / "model.safetensors"))
    head = {k: sd[k].float().contiguous() for k in HEAD_KEYS}
    assert head["cemb.weight"].shape[0] == N_CHARS and head["pemb.weight"].shape[0] == 8
    save_file(head, str(out / "seg_head.safetensors"))
    shutil.copy(tokdir / "config.json", out / "config.json")
    shutil.copy(tokdir / "tokenizer.json", out / "tokenizer.json")
    meta = {"conventions": CONVS, "max_len": 512, "max_chars": 700, "ln_eps": 1e-5,
            "aliases": {k: parse_conv(k) for k in ("short", "long", "minimal", "all")}}
    (out / "seg_head.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(enc)} encoder tensors, {len(head)} head tensors")

    if a.ref:
        parser = load_parser(a.ckpt, device="cpu", bs=8)
        texts = [x.rstrip("\n") for x in open(a.ref, encoding="utf-8") if x.strip()]
        cw = parse_conv(a.convention)
        probs = boundary_probs(parser, texts, cw)
        res = parser.parse(texts, conv=a.convention, thr=a.thr, parse=False)
        with open(a.ref_out, "w", encoding="utf-8") as f:
            for t, r, p in zip(texts, res, probs):
                f.write(json.dumps({"text": t, "words": r["words"], "probs": [round(x, 6) for x in p]},
                                   ensure_ascii=False) + "\n")
        print(f"wrote {a.ref_out}: {len(texts)} reference lines")


@torch.no_grad()
def boundary_probs(parser, texts, cw):
    """Per-character boundary probability of each text (one piece per text: texts must be <= max_chars)."""
    out = []
    for t in texts:
        assert len(t) <= parser.max_chars, "reference texts must not be split"
        b = parser.batcher([{"text": t}])
        _, blog = parser.m.chars(b)
        p = torch.zeros_like(blog[0, :, 0])
        for c, w in cw.items():
            p += w * torch.sigmoid(blog[0, :, CONVS.index(c)])
        out.append(p[: int(b["n_chars"][0])].tolist())
    return out


if __name__ == "__main__":
    main()
