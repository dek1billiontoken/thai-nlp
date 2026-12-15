# NER test-set looks

ThaiNER v2.2 test (`thainer22-test`, OpenThai2.0-NLP-Core-Benchmark `ner`), scored with the benchmark's
own `benchmark.py --predictions`. Both looks use the same outputs of the 3-model ensemble (XLM-R-large
×2, multilingual-E5-large; softmax averaged, BIO Viterbi, edges snapped off Thai combining marks).

| look | what changed | all | not in train | three types | file |
|---|---|---:|---:|---:|---|
| 1 | published run | 88.60 | 88.46 | 90.61 | `results/test1.json` |
| 2 | + `trim_edges` | 89.95 | 89.80 | 91.43 | `results/test2-trim.json` |

`trim.py` is the Python mirror of `thai_nlp_core::ner_bert::trim_edges` (same checks in the same
order; its self-test uses the Rust unit test's cases). The rule came from the validation set only:
F1 87.55 → 90.12 there, 102 entities changed, none from right to wrong.
