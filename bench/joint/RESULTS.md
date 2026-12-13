# Joint syntax results against OpenThai2.0-NLP-Core-Lite

Summary: the joint model **wins word segmentation** (look 2). After self-training (look 3) it also **wins clause
segmentation** (71.41 vs 70.8). **POS is a tie** (74.73 vs 74.7: Core-Lite publishes one decimal, so +0.03 is inside its
rounding) and **dependencies lose by 0.01 LAS** (52.79 vs 52.8). Every task wins on UD Thai-TUD; PUD and TDT stay behind.
Look 3 was the last look at the test sets; we stop here.

Core-Lite numbers are copied from its model card and the OpenThai2.0 benchmark READMEs; we did not rerun Core-Lite.
Our numbers come from the benchmarks' own scorers (`write_outputs` + `scores_of`, `benchmark.evaluate`).
The JSON files are in `results/`.

## Test-set looks (disclosed)

| Look | System | Settings chosen on dev before the look |
|---|---|---|
| 1 | one `intfloat/multilingual-e5-large` joint model | `--convention short` for every task |
| 2 | ensemble of three `FacebookAI/xlm-roberta-large` joint models (seeds 2, 3, 4) | syntax `--convention tud`, word segmentation `--convention short`, clause rules `official` |
| 3 | ensemble of three self-trained XLM-R large students (syntax only; see [PLAN-look3.md](PLAN-look3.md)) | everything fixed in the plan before any dev score; the dev gate (below) passed |

There were no other runs on any test file. Look 3 measured only POS, dependencies, clauses and constituency. Everything else (encoder, ensemble members, convention) was chosen on dev
(TUD dev from raw text and the dev splits in `data/dev.jsonl`). The word-segmentation win was already there in look 1
(85.78 vs 85.65), so look 2 did not pick it.

## Look 3: self-trained students vs Core-Lite

Three teachers (look-2 recipe) labelled 120,000 news and Wikipedia sentences; three students trained on TUD train plus
those silver labels plus 579 hand-annotated sentences ([hand/](hand/)). Plan, data and gate: [PLAN-look3.md](PLAN-look3.md).
Raw JSON: `results/test3-selftrain-syntax.json`.

| Task (mean raw F1 over TUD, PUD, TDT) | Look 2 | **Look 3** | Core-Lite | Result |
|---|---:|---:|---:|---|
| POS (UPOS) | 74.54 | **74.73** | 74.7 | tie (+0.03, inside Core-Lite's rounding) |
| Dependencies (LAS) | 52.02 | **52.79** | 52.8 | loss by 0.01 |
| Clause segmentation | 70.35 | **71.41** | 70.8 | **win (+0.61)** |

| Set | UPOS raw | UPOS gold acc | LAS raw | LAS gold | UAS raw | Clause F1 |
|---|---:|---:|---:|---:|---:|---:|
| TUD | 84.31 | 91.93 | 68.44 | 79.24 | 75.70 | 76.95 |
| PUD | 69.20 | 77.56 | 45.99 | 60.43 | 59.40 | 72.35 |
| TDT | 70.69 | 79.31 | 43.95 | 53.44 | 61.72 | 64.92 |

Self-training helped where it was meant to: PUD +0.53 UPOS and +1.23 LAS, TDT +0.13 UPOS and +1.12 LAS, all clause
sets up. Constituency: 45.40 raw bracket F1 (not comparable, see below).

### Dev gate (decided before the students were trained; TUD dev, raw text)

| System | Dev set | UPOS | LAS | Clause |
|---|---|---:|---:|---:|
| Teachers T (x3) | all 362 sentences | 83.32 | 66.21 | 76.91 |
| Students S (x3) | all 362 sentences | 83.30 | 66.49 | 78.22 |
| Teachers T | news + wiki (151 sentences) | 85.75 | 69.88 | 77.92 |
| Students S | news + wiki | 85.97 | 70.18 | 77.04 |

Rule 1 (S no more than 0.3 below T on full dev, UPOS and LAS): -0.02 and +0.28, passed. Rule 2 (S beats T on the
news + wiki mean of UPOS and LAS): 78.08 vs 77.82, passed.

## Look 2 vs Core-Lite (all tasks)

### Word segmentation (OpenThai2.0-WordSeg-Benchmark, word F1, one fixed convention for all sets)

| Set | Ours | Core-Lite (`short`) |
|---|---:|---:|
| tud | **91.00** | 90.3 |
| pud | **86.54** | 84.7 |
| ws160 | **88.99** | 88.3 |
| vistec | 84.79 | **87.9** |
| bestdd | **87.15** | 87.0 |
| orchidndd | 78.15 | **79.1** |
| khm | **87.36** | 82.3 |
| **mean of 7** | **86.28** | 85.65 |

### POS (UPOS)

| Set | Ours raw F1 | Core-Lite raw F1 | Ours gold acc | Core-Lite gold acc |
|---|---:|---:|---:|---:|
| TUD | **84.39** | 83.8 | 91.72 | **92.0** |
| PUD | **68.67** | 68.2 | 77.22 | **77.8** |
| TDT | 70.56 | **72.1** | **79.52** | 79.3 |
| **mean raw (headline)** | 74.54 | **74.7** | | |

### Dependencies (LAS)

| Set | Ours raw F1 | Core-Lite raw F1 | Ours gold | Core-Lite gold |
|---|---:|---:|---:|---:|
| TUD | **68.47** | 67.2 | **78.94** | 78.8 |
| PUD | 44.76 | **45.8** | 59.55 | **60.0** |
| TDT | 42.83 | **45.4** | 52.46 | **52.7** |
| **mean raw (headline)** | 52.02 | **52.8** | | |

### Clause segmentation (boundary F1, the benchmark's own `edu_spans` rules on our predicted trees)

| Set | Ours | Core-Lite |
|---|---:|---:|
| TUD | **76.06** | 73.1 |
| PUD | 70.75 | **71.8** |
| TDT | 64.24 | **67.5** |
| **mean** | 70.35 | **70.8** |

### Constituency: not comparable

Our score is 45.03 raw bracket F1; Core-Lite's is 79.4. The gold trees come from iApp's unpublished "tud-ptb v3"
converter, and we only have our own tree-to-Penn rules, so the two numbers measure different things. A fair comparison
needs the converter from iApp.

## Why PUD and TDT lose

The only syntax training data we may use is UD Thai-TUD; PUD and TDT are not allowed as training data. TUD dev
therefore tells us nothing about the PUD and TDT annotation and segmentation styles. One case shows it: on TUD dev, the
`tud` segmentation convention beat `short` (UPOS +1.0, LAS +1.7). Yet look 1 with `short` scored higher on TDT
(UPOS 72.91, LAS 44.77) than look 2 with `tud` (70.56, 42.83), even though look 2 used stronger models.

Look 3 tried self-training on news and Wikipedia text and narrowed the PUD and TDT gap by about one LAS point. What is
left untried is a segmentation convention that works for UD treebanks in general, not only TUD. Trying it would need a
fourth look at the test sets, which we will not take.

## Dev selection (TUD dev, raw text)

| System | Convention | Words F1 | UPOS | LAS | Clause |
|---|---|---:|---:|---:|---:|
| e5-large (look 1 model) | short | 87.63 | 79.70 | 59.39 | 72.06 |
| e5-large | tud | 88.63 | 80.68 | 61.07 | 71.73 |
| XLM-R large seed 2 | tud | 90.74 | 83.11 | 65.64 | 75.97 |
| e5-large x2 + XLM-R x1 | tud | 90.19 | 82.63 | 64.69 | 75.81 |
| XLM-R + e5-large seed 3 | tud | 90.71 | 83.22 | 65.68 | 76.14 |
| **XLM-R large x3 (chosen)** | short | 90.24 | 82.75 | 65.67 | 77.14 |
| **XLM-R large x3 (chosen)** | **tud** | **90.86** | **83.42** | **66.68** | **77.40** |

A weaker member pulls an ensemble down. Three equally strong members add +1.0 LAS and +1.4 clause F1 over one model.

## Reproduce

Data is in `prep_data.py`; sources, revisions, SHA-256 hashes and the test-overlap filter are in
`results/provenance.json`. Training ran on one Colab A100 40 GB, two runs at a time, at about 0.44 s/step each, so a
12,000-step run took about 90 minutes:

```
python train_joint.py --train data/train.jsonl --dev data/dev.jsonl --steps 12000 --bs 16 --accum 2 \
  --eval-every 1000 --save-best comp,seg,las,upos --mix tud=0.3,vistec=0.25,ws=0.05,khm=0.4 \
  --encoder FacebookAI/xlm-roberta-large --seed 2 --out runs/xlmr2        # and --seed 3, --seed 4
K=runs/xlmr2/best_comp.pt,runs/xlmr3/best_comp.pt,runs/xlmr4/best_comp.pt
python bench_adapters.py --ckpt $K --task syntax --mode both --ot2 $OT2 --convention tud --out outputs --name xens3
python bench_adapters.py --ckpt $K --task wordseg --ot2 $OT2 --wordseg $WS --convention short --out outputs --name xens3_seg
```

The look-2 checkpoints were not kept: they lived on a temporary Colab runtime that has been shut down. Retrain them
with the commands above. The look-3 teacher and student checkpoints (fp16) are in a private Hugging Face repository. Nothing here is in the Rust library yet.
