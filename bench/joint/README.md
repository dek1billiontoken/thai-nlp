# Joint Thai trainer: word segmentation (per convention) + UPOS + dependencies (+ clause ends)

Results against OpenThai2.0-NLP-Core-Lite, with every test-set look disclosed: [RESULTS.md](RESULTS.md).
`$BENCH_ROOT` below is a folder that holds the OpenThai2.0 benchmarks (`ot2/`) and the WordSeg benchmark (`meas/wordseg/bench/`);
`$OT2` and `$WS` are those two folders.

Files: `prep_data.py` (data + provenance), `train_joint.py` (model, training, `Parser`), `predict.py`, `bench_adapters.py`
(benchmark formats and scorers), `thai_rules.py` (clause units from a tree, tree -> Penn brackets, Chu-Liu/Edmonds).
Python 3.10+, `torch`, `transformers` (smoke test used torch 2.15 / transformers 5.27), `numpy`.

## Data (allowed sources only; nothing else is read as training data)
| key | source (pinned revision) | licence | convention / labels |
|---|---|---|---|
| tud | UD Thai-TUD train+dev (`d4cb5fd3`) | CC BY-SA 4.0 | short; UPOS, heads, deprels, clause ends (README rules) |
| vistec | VISTEC-TP-TH-2021, OSKut **train** split (`be9e16ac`), dev = 3% of lines | CC BY-SA 3.0 | long |
| ws | Wisesight-1000 tokenised (`c6f339a8`), dev = 10% | CC0 1.0 | short |
| khm | khammoon-data `llm_labelled/wangchan.jsonl`, rows with `license == cc-by-sa-4.0` only (5,014 docs) (`400ded89`), dev = 5% of docs | CC BY-SA 4.0 | minimal (morphemes) |

Never used: BEST, ORCHID, LST20, khammoon NC rows/dev/test, UD Thai-PUD, UD Thai-TDT, any benchmark test file as data.
The test files (WordSeg, postag, depparse, conparse, clauseseg, sentseg, ner under `--bench-root`) are read only to build the
overlap filter: every 16-character shingle (whitespace removed) of 85,455 test texts. A piece is dropped if >= 30% of its
shingles occur in a test text, or it shares a run of >= 64 characters, or equals a test line. Training texts are cut at
newlines and at <= 400 characters; exact duplicates inside a source are dropped. TUD dev is not filtered (selection only).

```
python prep_data.py --bench-root $BENCH_ROOT --out data     # ~1 min, 533 MB streamed once; keeps 130 MB
```
Writes `data/train.jsonl`, `data/dev.jsonl`, `data/provenance.json` (URLs, revisions, SHA-256, licences, per-stage counts, test-file hashes).

## Train (Colab L4)
```
pip install torch transformers numpy
python train_joint.py --train data/train.jsonl --dev data/dev.jsonl --out runs/e5l \
   --encoder intfloat/multilingual-e5-large --steps 12000 --bs 16 --accum 2 --eval-every 1000 --save-best comp,seg,las
```
bf16 autocast is automatic on CUDA (heads/LSTMs/biaffine run in fp32). Add `--grad-ckpt` if memory is tight.
Batches mix sources by `--mix` (default tud 0.2, vistec 0.25, ws 0.05, khm 0.5); each example only trains the heads it has labels for.
Dev metrics every `--eval-every` steps: `seg_<conv>` (word F1 with that convention's head on its own dev set), `seg` (mean), `upos`, `uas`, `las` (TUD dev, **raw text**, benchmark definitions), `comp` = mean(seg, upos, las).
`best_<metric>.pt` is written whenever a metric in `--save-best` improves (encoder weights fp16, ~1.2 GB each for e5-large; `--save-dtype`).
Never select on benchmark test sets.

**Estimated L4 time for e5-large (not measured; no GPU here):** ~143 chars/example in the default mix, ~60 word pieces; 12,000 steps x 32 sequences
~ 2.8k padded tokens/step -> ~5 TFLOP/step; at 0.5-0.8 s/step: **2-3 hours** plus ~10 min of dev evaluation. Peak memory ~12-16 GB (fp32 master weights + AdamW ~9 GB).
Measured on CPU for the smoke test (e5-small, 4 threads, a competing process on the machine): ~1.6 s/step at 8 examples.

## Predict
```
python predict.py --ckpt runs/e5l/best_comp.pt --input lines.txt --convention short --format json
python predict.py --ckpt runs/e5l/best_comp.pt --text "ฉันกินข้าวที่บ้าน" --convention long --format conllu
```
`--convention` = `tud | vistec | ws | khm | short (tud .6 + ws .4) | long | minimal | all | "tud:0.5,vistec:0.5"`; probabilities are averaged, `--thr` is the cut.
Output: words, spans, upos, head, deprel, clause_end, clauses (`--clause-mode tree|head`). Trees are one-root, cycle-free (Chu-Liu/Edmonds; checked against brute force).

## Benchmarks
```
python bench_adapters.py --ckpt runs/e5l/best_comp.pt --task dev --ot2 $OT2 --wordseg $WS --dev-jsonl data/dev.jsonl --tud-dev data/raw/th_tud-ud-dev.conllu
python bench_adapters.py --ckpt ... --task all --mode both --ot2 $OT2 --wordseg $WS --convention short --name e5l    # final report only
```
`--limit N` = plumbing check on the first N lines of each set. Without it, POS/dep/con/clause call the benchmark's own `write_outputs` + `scores_of`
(postag/depparse first run downloads `tudp` through the benchmark's own `prepare()`), and WordSeg writes `SET.jsonl` and calls `benchmark.evaluate(predictions=...)`.
`--convention` is one setting for all sets ("fixed", compare with Core-Lite 85.65); `--convention-map tud=tud,pud=long,...` is a dev-calibrated setting (compare with its unit rule 88.96) and must be reported as such.
Clause units come from the predicted tree by the clauseseg README rules; constituency from `thai_rules.tree_to_penn` (see open issues).

## Ensembles, clause rules, dev-syntax selection
- `--ckpt a.pt,b.pt,c.pt` (predict.py, bench_adapters.py): `train_joint.Ensemble`. Every model runs its own encoder/tokenizer on the same texts; averaged
  are (a) per-character boundary probabilities for the chosen `--convention` (then `--thr`), (b) UPOS softmax and clause-end probabilities on the resulting
  words, (c) head distributions (softmax over heads per dependent) -> one-root Chu-Liu/Edmonds on the log of the mean, then relation softmax for the decoded heads
  (relation label sets are merged by name). All models stay loaded (three fp16 600M models fit a 40 GB GPU). One checkpoint = the old `Parser`, output unchanged.
  An ensemble of one model twice can differ from the single model only where the tree repair (cycles / several roots) sees log-probabilities instead of logits.
- `--clause-rules official|ours` (bench_adapters.py, default `official`, needs `--ot2`): predicted trees go through the benchmark's own `build_testsets.edu_spans`
  (our tree wrapped as its `Sentence`); `ours` = `thai_rules.clause_units`. On the 362 gold TUD dev trees the two give identical clause heads and units (986 units each).
- `--task dev-syntax --conventions "short;tud;tud:0.8,ws:0.2"`: TUD dev from raw text, per convention: words F1, UPOS/UAS/LAS F1 (the benchmark's `scoring.metrics`) and clause
  boundary F1 (gold units from the gold tree vs predicted units from the predicted tree, `scoring.eval_spans`, same rules). Separate conventions with `;`, or with `,` when
  no mixture is adjacent to another. Dev only; also works with an ensemble and `--limit N`.
```
python bench_adapters.py --ckpt a.pt,b.pt,c.pt --task dev-syntax --ot2 $OT2 --tud-dev data/raw/th_tud-ud-dev.conllu --conventions "short;tud;tud:0.8,ws:0.2;tud:0.5,ws:0.5"
python bench_adapters.py --ckpt a.pt,b.pt,c.pt --task all --mode both --ot2 $OT2 --wordseg $WS --convention short --clause-rules official --name ens3   # final report only
```

## Export the word segmenter to Rust (`seg-bert`)

`export_seg.py` writes the encoder and the word-segmentation head of a checkpoint in the format that
`thai-nlp bert-import --seg` reads:
- `model.safetensors`: the encoder, fp16;
- `seg_head.safetensors`: character embeddings, the BiLSTM and the boundary layer, fp32;
- `config.json`, `tokenizer.json` and `seg_head.json`.

`--ref` also runs the PyTorch model on CPU over a text file and saves its words and probabilities, to check the Rust
port against.

```bash
python export_seg.py runs/e5l/best_comp.pt seg-export --ref dev_lines.txt --ref-out ref.jsonl --convention short
thai-nlp bert-import seg-export seg.q8.model --seg --q8          # or without --q8 for f32 weights
THAI_NLP_SEG_BERT_MODEL=seg.q8.model thai-nlp seg-bert --json --file dev_lines.txt
```

Check on the look-1 model (multilingual-E5-large, convention `short`):
- 305 dev lines: the Rust f32 model gives the same words as PyTorch on all 305 lines; the 8-bit model on 299 lines
  (word F1 99.90 against PyTorch).
- Test sets: the 8-bit model was run on four sets only to measure the rounding (no setting was chosen from them):

  | set | PyTorch (look 1) | Rust 8-bit | difference |
  |---|---:|---:|---:|
  | tud | 88.70 | 88.65 | -0.05 |
  | ws160 | 88.58 | 88.47 | -0.11 |
  | orchidndd | 77.51 | 77.55 | +0.04 |
  | pud | 86.18 | 86.21 | +0.03 |
