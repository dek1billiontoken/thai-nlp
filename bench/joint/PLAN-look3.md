# Plan for a third test-set look (written before the look)

Looks 1 and 2 are described in [RESULTS.md](RESULTS.md). Look 2 won word segmentation and was behind Core-Lite on POS
(74.54 vs 74.7), dependencies (52.02 vs 52.8) and clauses (70.35 vs 70.8). It won every task on UD Thai-TUD and lost
on PUD and TDT. Those two treebanks are news and Wikipedia text, and the only syntax training data we may use is TUD.

This file fixes, before any new test-set run, what will be trained, how the system is chosen, and that the test sets
are scored once more. It is committed before the look.

## What changes: self-training on news and Wikipedia

1. Retrain the three teachers of look 2 with the same command and seeds: XLM-R large, seeds 2, 3 and 4. The look-2
   checkpoints were lost with their Colab runtime.
2. Collect 120,000 unlabelled sentence-like units with `prep_silver.py`:
   - 80,000 from Thai news pages in FineWeb-2;
   - 40,000 from Thai Wikipedia.

   Any unit that shares a 16-character shingle with any benchmark test text is dropped (zero tolerance). The nine
   articles of UD_Thai-TDT are excluded by URL.
3. The teacher ensemble labels these units with `predict.py`: words in the `tud` convention, UPOS, heads and
   relations.
4. Train three students (XLM-R large, seeds 2, 3 and 4) from the encoder's pretrained weights on the look-2 data plus
   the silver rows as a new source `silv`, with `--mix tud=0.2,silv=0.2,vistec=0.2,ws=0.05,khm=0.35`. Steps, batch,
   learning rates and all other settings are those of look 2.

Nothing else changes:
- syntax runs with `--convention tud` and word segmentation with `short`;
- the clause rules are the benchmark's own (`official`).

## How the system is chosen (TUD dev only, raw text)

Let T be the retrained teacher ensemble and S the student ensemble. Both are scored with `bench_adapters.py
--task dev-syntax --conventions tud` on two dev sets, and on nothing else:

- **all of TUD dev** (362 sentences);
- **the news and Wikipedia part of TUD dev**: the 151 sentences whose `# filename` starts with `tnc_NWRP` or `wiki`
  (3,026 words), cut with `make_dev_subset.py`. It is the closest dev data to the text of PUD and TDT and is taken
  from TUD dev alone. It measures the change of text type, not the annotation conventions of PUD and TDT.

S goes to the test sets only if both hold:

1. on all of TUD dev, S is at most 0.3 below T on UPOS F1 and on LAS F1 (S does not hurt TUD);
2. on the news and Wikipedia part, the mean of S's UPOS F1 and LAS F1 is above T's (self-training helps on the
   kind of text where look 2 lost).

Otherwise there is no third look, and this file records why. The second check was added on 12 December 2026,
before any teacher or student had been scored.

## The look

The chosen system is scored once on the POS, dependency and clause test sets (raw and gold words). All numbers are
reported as look 3 in RESULTS.md, whether they win or lose. No setting is changed after the look.

Word segmentation is not scored again: the README's word-segmentation result is that of the released Rust model
(look 1 in RESULTS.md), and look 3 does not change that model.
