# Word segmentation comparison

`compare.py` scores segmenters against a CoNLL-U gold file and times them.

```bash
python3 -m venv .venv && .venv/bin/pip install pythainlp nlpo3 attacut  # deepcut: separate venv (TensorFlow)
curl -sSfLO https://raw.githubusercontent.com/UniversalDependencies/UD_Thai-PUD/master/th_pud-ud-test.conllu
.venv/bin/python bench/compare.py th_pud-ud-test.conllu --repeat 5
```

thai-nlp is timed by `thai-nlp-core/examples/segment` (segmentation only); Python
engines in-process after a warm-up call. Load time = dictionary/model load.

## Results (2026-12-08)

UD Thai-PUD, 1,000 sentences / 22,330 words / 98,318 chars; Linux container,
CPU only; speed over the corpus x5 (AttaCut x1). PyThaiNLP 5.4.1, nlpo3 1.4.0.

| engine | boundary F1 | word P | word R | word F1 | load ms | MB/s | chars/s | peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **thai-nlp** | 0.8723 | 0.7053 | 0.6520 | 0.6776 | **17** | **21.5** | **7.3M** | **19 MB** |
| nlpo3 | 0.8739 | 0.7060 | 0.6535 | 0.6787 | 88 | 9.7 | 3.3M | 84 MB |
| pythainlp newmm | 0.8742 | 0.7065 | 0.6542 | 0.6793 | 347 | 2.35 | 0.80M | 90 MB |
| pythainlp longest | 0.8687 | 0.6940 | 0.6518 | 0.6722 | — | 0.32 | 0.11M | |
| pythainlp mm | 0.8315 | 0.6534 | 0.5649 | 0.6059 | — | 1.32 | 0.45M | |
| pythainlp attacut (neural) | **0.9457** | **0.8367** | **0.8635** | **0.8499** | 1170 | 0.13 | 0.045M | |

Notes:
- thai-nlp, nlpo3 and newmm use the same word list (thai-nlp adds ~13 starter
  words); the 0.002 F1 gap to newmm is tie-breaking between equally short paths.
  With PyThaiNLP's list alone thai-nlp scores 0.8722 boundary F1.
- longest/mm load times are omitted: they reuse the dictionary newmm loaded.
- PUD's word conventions (e.g. `การเปลี่ยน` as one word) favour a learned model;
  every dictionary engine loses ~17 word-F1 points to AttaCut here.

## Learned segmenter (`Segmenter`, `seg-train`)

Character-level Averaged Perceptron with dictionary and `newmm` features.
A model is always tested on text it was not trained on.

### 1. BEST-2010 (NECTEC), train on BEST, test on held-out BEST files

BEST's official test answers are not public, so 1 in 10 of the 506 train files
(by file, so no article is split) is held out: 133,348 train / 15,630 test lines.
AttaCut and DeepCut were trained on BEST too, possibly including these files,
which can only favour them.

```bash
curl -sSfLo best.parquet https://huggingface.co/api/datasets/nectec/best2009/parquet/best2009/train/0.parquet
python3 bench/best_to_conllu.py best.parquet   # writes best-train.conllu, best-test.conllu
cargo run --release -p thai-nlp-cli -- seg-train best-train.conllu best.model 10 22   # ~45 s
.venv/bin/python bench/compare.py best-test.conllu --model best.model --repeat 1 \
  --engines thai-nlp,thai-nlp-learned,pythainlp-newmm,nlpo3,pythainlp-attacut
```

| engine | boundary F1 | word P | word R | word F1 | load ms | MB/s | chars/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| **thai-nlp-learned** | **0.9863** | **0.9649** | **0.9722** | **0.9686** | 33 | 5.5 | 1.9M |
| pythainlp attacut | 0.9838 | 0.9583 | 0.9644 | 0.9613 | 1,128 | 0.20 | 0.069M |
| thai-nlp (dictionary) | 0.8776 | 0.7330 | 0.6509 | 0.6895 | 15 | **26.6** | **9.2M** |
| nlpo3 | 0.8783 | 0.7348 | 0.6485 | 0.6889 | 94 | 11.5 | 4.0M |
| pythainlp newmm | 0.8777 | 0.7338 | 0.6448 | 0.6864 | 454 | 2.8 | 0.96M |

DeepCut runs at ~1,300 chars/s, so it was scored on a 1-in-10 sample of the
held-out lines (1,563 lines), together with the two others on the same sample:

| engine (BEST sample) | boundary F1 | word P | word R | word F1 | chars/s |
|---|---:|---:|---:|---:|---:|
| deepcut | **0.9911** | **0.9750** | **0.9764** | **0.9757** | 1.3k |
| **thai-nlp-learned** | 0.9871 | 0.9657 | 0.9720 | 0.9688 | **1.77M** |
| pythainlp attacut | 0.9835 | 0.9581 | 0.9616 | 0.9598 | 69k |

DeepCut is the most accurate on BEST itself (its training corpus; these files
may be in its training set), but it is ~1,360x slower and falls behind
thai-nlp-learned on text it has not seen (PUD, below).

### 2. Cross-corpus: trained on BEST, tested on UD Thai-PUD (all 1,000 sentences)

The fairest comparison: every learned engine trained on BEST, none saw PUD.

| engine | boundary F1 | word P | word R | word F1 | MB/s | chars/s |
|---|---:|---:|---:|---:|---:|---:|
| **thai-nlp-learned** | **0.9485** | **0.8445** | **0.8755** | **0.8597** | **5.4** | **1.8M** |
| pythainlp attacut | 0.9457 | 0.8367 | 0.8635 | 0.8499 | 0.19 | 0.064M |
| deepcut | 0.9455 | 0.8350 | 0.8641 | 0.8493 | 0.003 | 0.001M |
| pythainlp newmm | 0.8742 | 0.7065 | 0.6542 | 0.6793 | 2.4 | 0.83M |

### 3. In-domain PUD: train and test on PUD

5-fold cross-validation over the 1,000 PUD sentences: word F1 0.9388 / 0.9315 /
0.9393 / 0.9361 / 0.9373 (mean **0.937**), boundary F1 0.973–0.978.

### License

BEST-2010 is CC BY-NC-SA 3.0 and PUD is CC BY-SA 3.0, so no trained model is
shipped with this MIT repository; `seg-train` makes one in under a minute.

## Multi-style segmenter (open data only)

Corpora split words differently (BEST: `ทำ|ให้`, `ต่าง|ๆ`; PUD: `การเปลี่ยน`; VISTEC keeps
social-media phrases whole), so mixing them in one plain model makes each worse on its own
test set. `seg-train "a=a.conllu,b=b.conllu"` gives every feature a shared and a per-corpus
(style) weight; the model then follows the chosen style and still learns from all the data.

```bash
# TUD (CC BY-SA 4.0): github.com/nlp-chula/TUD, TUD/{train,dev,test}.conllu
# VISTEC-TP-TH-2021 (CC BY-SA 3.0): github.com/mrpeerat/OSKut, VISTEC-TP-TH-2021/{train,test}/*_proprocessed.txt
# wisesight1000 (CC0): huggingface.co/datasets/pythainlp/wisesight1000
python3 bench/segment/conv.py VISTEC-TP-TH-2021_train_proprocessed.txt vistec-train.conllu
python3 bench/segment/conv.py VISTEC-TP-TH-2021_test_proprocessed.txt vistec-test.conllu
python3 bench/segment/conv.py wisesight-1000-samples-tokenised.label.gz ws1000.conllu
cat tud-train.conllu tud-dev.conllu > tudtd.conllu
thai-nlp seg-train "tud=tudtd.conllu,pud=th_pud-ud-test.conllu,vistec=vistec-train.conllu" seg.model 10 22
THAI_NLP_SEG_STYLE=tud python3 bench/segment/score.py thai-nlp seg.model tud-test.conllu ws1000.conllu
```

Word F1 on text not used for training (PUD: 5 folds of 200 sentences, the other 800 plus TUD
and VISTEC as training data; train ~1 min, 2.3M weights, 18.7 MB):

| test set | style `tud` | style `pud` | style `vistec` | PUD-only model | TUD+PUD plain | newmm |
|---|---:|---:|---:|---:|---:|---:|
| PUD 5-fold CV | | **0.954** | | 0.937 | 0.876 | 0.678 |
| TUD test (363) | **0.906** | 0.838 | 0.800 | 0.814 | 0.903 | 0.693 |
| VISTEC test (10,000) | 0.838 | 0.865 | **0.929** | 0.791 | 0.791 | 0.743 |
| wisesight1000 (993) | **0.841** | 0.836 | 0.827 | 0.806 | 0.828 | 0.738 |
| BEST held-out (15,630) | **0.850** | 0.843 | 0.805 | 0.823 | 0.852 | 0.690 |

Tried and dropped: adding VISTEC to a plain model (TUD test 0.903 -> 0.826), oversampling PUD
(trades PUD for BEST), more epochs or buckets (±0.005), and branching-entropy features from
200 MB of Thai Wikipedia (+0.003 on BEST for a 6 MB larger model). Segmenting takes ~1.6x the
time of a single-style model (twice the features). "TUD+PUD plain": PUD row from the same 5
folds, other rows trained on TUD train plus all of PUD.

## Sentence segmentation

Test data: `sentseg/data/sentences/*.jsonl` of
[OpenThai2.0-NLP-Core-Benchmark](https://huggingface.co/datasets/iapp/OpenThai2.0-NLP-Core-Benchmark)
(boundary F1, whitespace removed, document ends not counted: the benchmark's definition; our
scorer reproduces its "a sentence at every whitespace" row: ALT 25.05, PUD 35.87).

```bash
# training documents, three variants each (as written / no whitespace / no whitespace or punctuation)
REPS=3 python3 bench/sentence/make_sent.py tud-train.conllu tud.tsv        # random TUD sentences joined
ALT_TEST_JSONL=sentseg/data/sentences/alt.jsonl \
  python3 bench/sentence/make_alt.py alt.tsv alt-parallel/train-00000-of-00001.parquet   # mutiyama/alt
python3 bench/sentence/make_alt.py altdev/ alt-parallel/validation-00000-of-00001.parquet   # dev
python3 bench/sentence/make_scb.py scb/train-00000-of-00001.parquet scb.tsv 100000         # pythainlp/scb_mt_enth_2020
cat tud.tsv alt.tsv scb.tsv > train.tsv
thai-nlp sent-train train.tsv sentence.model 10 22 --clusters clusters-top50k.tsv --threshold -10
THAI_NLP_SENT_MODEL=sentence.model python3 bench/sentence/sentscore.py sentseg/data/sentences
```

| set | F1 | | set | F1 | | set | F1 |
|---|---:|---|---|---:|---|---|---:|
| alt | 67.2 | | alt-nospace | 57.0 | | alt-asr | 53.6 |
| pud | 60.0 | | pud-nospace | 38.7 | | pud-asr | 38.0 |
| sukity | 68.3 | | sukity-nospace | 48.2 | | sukity-asr | 46.3 |

ALT validation (dev, threshold sweep): as written 65.2 / 66.1 / 67.5 at threshold 0 / -5 / -10.
Without scb the dev score is higher (70.0) but sukity (chat, reviews, other registers) drops from
68.3 to 58.9, so scb stays. Still far below neural models (OpenThai2.0-NLP-Core-Lite 87.8 as written):
a linear model over `newmm` words cannot tell a clause-final space from a sentence-final one well.

### Transformer models (GPU)

Fine-tuned `intfloat/multilingual-e5-*` encoders with one logit per token (does a sentence end in
this token?), trained with `bench/sentence/gpu/train.py` on one NVIDIA L4 and run here by the Rust
encoder. Development sets (9): ALT validation (`make_alt.py`), UD Thai-TUD dev and OPUS-100 validation
(`make_opus.py`), each as written / no spaces / ASR-like. OPUS-100 test sets are rebuilt from
`Helsinki-NLP/opus-100` with `make_opus.py`; their SHA-256 match the benchmark's `checksums.json`.

```bash
# 1. labelled documents: the TUD/ALT/scb documents above (benchmark test sentences removed), Tatoeba,
#    synthetic documents (gen_synth.py, Qwen3-8B with vLLM), Wikipedia and wisesight paragraphs
TN_DATA_DIR=work TN_TRAIN_FILES=data/train.tsv,data/tatoeba_docs.tsv TN_SYNTH_FILES=data/synth.jsonl \
  TN_PARTIAL_FILES=data/wisesight_partial.tsv TN_MODEL=intfloat/multilingual-e5-large \
  TN_EPOCHS=2 TN_LR=2e-5 TN_OUT=large python bench/sentence/gpu/train.py
# 2. teacher labels on FineWeb-2 Thai, then the smaller model continues on them
python bench/sentence/gpu/pseudo_label.py large work/data/pseudo.jsonl 200000 \
  fineweb-2/data/tha_Thai/train/000_00000.parquet work/data/test_sentences.json
TN_PSEUDO_FILES=data/pseudo.jsonl TN_MODEL=base-stage1 TN_EPOCHS=1 TN_LR=2e-5 TN_OUT=base ... train.py
# 3. score on the 12 test sets, then import for Rust
python bench/sentence/gpu/score.py large sentseg/data/sentences large-test.json
thai-nlp bert-import large sentence-q8.model --keep corpus.txt --sentence --threshold -0.5 --window 4 --q8
```

| set | large | base | small (first student) |
|---|---|---|---|
| alt / nospace / asr | 91.9 / 90.0 / 87.0 | 92.0 / 88.3 / 85.1 | 90.6 / 85.4 / 83.1 |
| pud / nospace / asr | 90.7 / 86.7 / 85.7 | 89.2 / 83.2 / 82.4 | 88.1 / 79.0 / 77.5 |
| sukity / nospace / asr | 79.8 / 79.5 / 78.8 | 78.8 / 74.2 / 72.6 | 78.9 / 72.5 / 70.4 |
| opus100 / nospace / asr | 75.1 / 68.2 / 67.3 | 74.8 / 64.0 / 64.6 | 73.2 / 64.2 / 64.5 |
| mean of 12 | **81.7** | 79.1 | 77.3 |
| 8-bit Rust model | 397 MB | 138 MB | 46 MB |

Development mean: large 83.0 (threshold −0.5), base 80.9 (−1.0), small 79.2 (−1.0). The 8-bit Rust
models give the same F1 as the PyTorch checkpoints within 0.3 on ALT validation without spaces.

The small model is `multilingual-e5-small`: one epoch on the labelled data plus 200,000 teacher-labelled
FineWeb-2 documents with hard labels (development 76.0), then two epochs with 500,000 documents and the
teacher's probabilities as targets (`TN_SOFT=1`, development 78.8 then 79.2; test 77.3, the column
above). One more epoch on another 500,000 FineWeb-2 documents and 13,451 synthetic documents in the
styles it missed (poems, lyrics, chat, reviews, subtitles), labelled by the large model, raised
development to 79.7 and test to 77.5 (82.9 / 75.5 / 74.0 at threshold −1.0, chosen on development).
A six-layer model cut from the base one (every second layer) reached only 76.0 on development after
one epoch. The small model stays below OpenThai2.0-NLP-Core-Lite; the first student (77.3) is released
as `JonusNattapong/thai-nlp-sent-small` for its speed (the 77.5 one was not kept).

When continuing from a float16 checkpoint, load it in float32 (`train.py` does): recent transformers
releases keep the stored dtype, and training in float16 turns the loss into NaN at once. The teacher
also gives a non-finite logit on a few hundred of 500,000 web documents in bfloat16; `pseudo_label.py`
leaves those documents out.


## Joint word segmentation, POS, dependencies and clauses (research, Python)

`bench/joint/` trains one transformer for word segmentation, UPOS, dependency trees and clause ends, using only data
that may be used commercially. It is scored with the OpenThai2.0 benchmarks' own scorers.

Against OpenThai2.0-NLP-Core-Lite:
- **Word segmentation: wins**, mean word F1 86.28 vs 85.65.
- **POS: behind**, 74.54 vs 74.7.
- **LAS: behind**, 52.02 vs 52.8.
- **Clause F1: behind**, 70.35 vs 70.8.

It wins every task on UD Thai-TUD and loses on PUD and TDT. Constituency is not comparable. The test sets were looked
at twice, both disclosed. Full tables: [joint/RESULTS.md](joint/RESULTS.md). Nothing from `bench/joint/` is in the
Rust library yet.
