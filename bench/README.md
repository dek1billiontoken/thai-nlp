# Word segmentation comparison

`compare.py` scores segmenters against a CoNLL-U gold file and times them.

```bash
python3 -m venv .venv && .venv/bin/pip install pythainlp nlpo3 attacut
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
