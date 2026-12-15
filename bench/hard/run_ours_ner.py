#!/usr/bin/env python3
"""The 3-model NER ensemble (softmax averaged, BIO Viterbi, edges snapped) plus trim_edges, on CPU.
Env: NER_MODELS (dir with xlmrL_s1, xlmrL_s2, e5L_s1), NER_COMMON (dir of the training code's common.py)."""
import json, os, sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ["NER_COMMON"])
sys.path.insert(0, str(HERE.parent / "ner"))
from common import encode, decode  # noqa: E402
from trim import trim_all  # noqa: E402
from transformers import AutoTokenizer, AutoModelForTokenClassification  # noqa: E402

md = Path(os.environ["NER_MODELS"])
runs = ["xlmrL_s1", "xlmrL_s2", "e5L_s1"]
tok = AutoTokenizer.from_pretrained(md / runs[0])
models = [AutoModelForTokenClassification.from_pretrained(md / r).eval() for r in runs]
with open(sys.argv[1], "w", encoding="utf-8") as f, torch.no_grad():
    for line in (HERE / "data" / "ner.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        ids, spans, _ = encode(tok, {"text": r["text"]})
        x = torch.tensor([ids])
        p = sum(torch.softmax(m(input_ids=x).logits.float(), -1)[0].numpy() for m in models) / len(models)
        ents = trim_all(r["text"], decode(r["text"], spans, p, do_snap=True))
        f.write(json.dumps({"id": r["id"], "entities": ents}, ensure_ascii=False) + "\n")
