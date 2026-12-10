# Technical report: Thai sentence segmentation

- `report-en.pdf`: English
- `report-th.pdf`: Thai

Rebuild (XeLaTeX, TeX Gyre, Noto Sans Thai, TLWG Norasi/Loma fonts; matplotlib for the figures):

```bash
python docs/report/figures.py          # writes fig/en and fig/th
cd docs/report
xelatex report-en.tex && xelatex report-en.tex
xelatex report-th.tex && xelatex report-th.tex
```

All numbers come from the benchmark runs described in `bench/README.md`.
