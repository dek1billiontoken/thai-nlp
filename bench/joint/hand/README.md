# Hand-annotated news and encyclopedia sentences

600 Thai sentences written and annotated for this project, in the conventions of UD Thai-TUD, as extra syntax
training data for look 3 (see [../PLAN-look3.md](../PLAN-look3.md)).

| File | Text type | Sentences |
|---|---|---:|
| `pol.conllu` | politics and government news | 100 |
| `eco.conllu` | economy and business news | 100 |
| `loc.conllu` | crime, courts, accidents and local news | 100 |
| `soc.conllu` | society, sports and entertainment news, with interview quotes | 100 |
| `his.conllu` | encyclopedia style: history, geography, biography | 100 |
| `sci.conllu` | encyclopedia style: science, technology, nature, culture | 100 |

How they were made:
- Written and annotated on 12–13 December 2026 by Claude agents, one per file, following [GUIDE.md](GUIDE.md). The
  annotators read only TUD train (`th_tud-ud-train.conllu`) and 60 sample sentences from it, and looked up how TUD
  splits and tags each uncertain word. No test set of any benchmark was opened.
- Facts, people and places are invented, or general knowledge told in new words. Each annotator checked that no
  sentence shares a long stretch with TUD train.
- Every file passes `python3 validate.py *.conllu`: 10 columns, one root, no cycles, TUD's UPOS and relation sets, and
  `# text` equal to the tokens joined by `SpaceAfter`.
- `../prep_hand.py` drops any sentence that shares 32 or more characters, or 30% of its 16-character shingles, with
  any benchmark test text (21 of 600 dropped, 579 kept).

Known limits: the annotators are a language model, so the trees contain errors, and TUD itself is not consistent on
dates, numbers with units, and how finely compounds are split. Where TUD's counts were close, the annotators chose one
analysis and kept it within their file.

License: MIT, like the rest of this repository.
