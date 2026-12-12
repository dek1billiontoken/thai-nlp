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

Let T be the retrained teacher ensemble and S the student ensemble. Both are scored on TUD dev with `bench_adapters.py
--task dev-syntax --conventions tud`.

- If S is at most 0.3 below T on both UPOS F1 and LAS F1, S goes to the test sets. Self-training aims at news and
  Wikipedia text, which TUD dev barely measures. The rule therefore asks only that S does not hurt TUD.
- Otherwise there is no third look, and this file records why.

## The look

The chosen system is scored once on the POS, dependency and clause test sets (raw and gold words) and on the
word-segmentation benchmark. All numbers are reported as look 3 in RESULTS.md, whether they win or lose. No setting
is changed after the look.
