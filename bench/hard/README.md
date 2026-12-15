# Hard cases (hand-written)

A small set of hard Thai cases, written by hand for this repository. Nothing was copied from a dataset, test set or article. Every private name, phone number, address and company is invented. It is for regression checks and honest examples. **Never train or tune on it.** The models below were not changed after it was scored.

| file | items | what is marked |
|---|---:|---|
| `src/sent.txt` | 60 documents (chat, asr, news, meeting, mixed Thai–English, medical) | `\|\|` at each sentence boundary |
| `src/ner.txt` | 60 texts, 338 entities (sport, address, gov, finance, chat, health) | `[TYPE:text]`, ThaiNER v2.2 convention and types |
| `src/seg.txt` | 40 lines (brands/slang, place names, abbreviations, ambiguities) | `{kept whole}`, `\|` must split; only constraints any convention agrees on |

```bash
python3 build.py                       # src/ -> data/*.jsonl (gold)
sh run_ours.sh OUT/thai-nlp            # THAI_NLP_BIN, THAI_NLP_SENT_MODEL, THAI_NLP_SEG_BERT_MODEL, PYTHON, NER_MODELS, NER_COMMON
python3 run_corelite.py OUT/corelite   # pip install openthai2.0-nlp-core-lite
python3 run_newmm.py OUT/newmm         # PyThaiNLP, word segmentation only
python3 score.py OUT/thai-nlp OUT/corelite OUT/newmm
```

Systems:
- **thai-nlp:**
  - sentences: `thai-nlp-sent-large` (8-bit, Rust), ending sentences only at `seg-bert` word ends
  - entities: the 3-model ensemble with `trim_edges`
  - words: `thai-nlp-seg-large` (8-bit, Rust, `short` convention)
- **Core-Lite:** `openthai2.0-nlp-core-lite` 0.2.2, its default functions.

## Results (first and only scoring run)

| task | thai-nlp | Core-Lite | newmm |
|---|---:|---:|---:|
| sentence boundaries (F1) | 72.8 | **82.4** | |
| entities (F1) | **93.9** | 91.0 | |
| word constraints met (%) | 93.5 | **94.2** | 85.2 |

Per domain:

```
sent (boundary F1, 60 items)
system                              asr       chat    medical    meeting      mixed       news        all
thai-nlp                           73.5       63.6       64.3       77.8       76.2       84.2       72.8
corelite                           91.2       86.8       55.6       75.5       93.6       95.2       82.4

ner (entity F1, 60 items)
system                          address       chat    finance        gov     health      sport        all
thai-nlp                           96.9       86.7       95.7       95.8       92.6       92.9       93.9
corelite                           83.8       91.4       90.7       94.1       90.9       97.3       91.0

seg (constraints met %, 40 items)
system                           abbrev  ambiguousbrand_slang place_name        all
thai-nlp                           97.5       79.3       97.8       95.1       93.5
corelite                           97.5       93.1       95.6       90.2       94.2
newmm                              92.5       89.7       75.6       85.4       85.2
```

What the set shows:
- **Sentences: Core-Lite is clearly better on informal text without spaces** (chat, mixed Thai–English, speech).
  - Our precision is about the same as Core-Lite's (92.8 vs 94.0), but our recall is much lower (59.9 vs 73.3). We miss boundaries after particles such as นะ, คะ and มาก when no space follows.
  - The benchmark win (81.7 vs 78.6) comes from news, Wikipedia-style and OPUS text, so it does not carry over to chat.
  - Lowering the threshold would not fix this: on the development sets F1 barely moves between −2 and +1.
  - Fixing it needs training data in these registers.
- **Entities: thai-nlp is ahead**, most of all on addresses (96.9 vs 83.8).
- **Words: about even.**
  - thai-nlp-seg-large joins ambiguous pairs (ตากลม, แต่งบ, แต่งง, ไหมไหม) and splits มากว่า.
  - Core-Lite splits loanwords and place names (อิน|ฟลูเอนเซอร์, สี|ลม, แม่|สาย).
