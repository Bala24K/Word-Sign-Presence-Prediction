# 07 — Evaluation (`demo/scripts/evaluate_predictions.py`, `src/wpp/metrics.py`, `src/wpp/splits.py`)

**Run:** `python demo/run_demo.py 8` → `sample_outputs/stage8_evaluation.txt`, `visualizations/eval_confusion_roc_threshold.png`. It uses **saved** out-of-fold predictions (`outputs/predictions/cv_oof_fold{0..4}.csv`).

## Code to open

- `src/wpp/splits.py`:
  - `assign_folds` (line 24) hashes the split key with MD5 (`_bucket`, line 20) → fit 70% / sel 10% / dev 20%. It never depends on row order.
  - protocol `pair`: key (sentence, query); `qgroup`: key query_id. The `source` split (broadcast) is defined in `train_contrastive.get_folds` (line 93).
  - `assign_cv_folds(df, k)` (line 42) rotates the dev band: in fold k, dev = [0.2k, 0.2k + 0.2) and sel = the next 0.1. Every pair is in dev exactly once; `pair_cv0` equals `pair` (`tests/test_splits.py`).
- `src/wpp/metrics.py`:
  - `binary_metrics` (line 36): confusion counts, accuracy, precision, recall, F1, macro-F1, AUC, PR-AUC;
  - `roc_auc` (line 7);
  - `best_threshold` (line 55): the accuracy-maximising cut, used **on sel only**.
- `scripts/cv_evaluate.py`: rebuilds both recipes in every fold and writes the OOF files.

## What you should see (real output)

```
TN 9,219   FP 3,457
FN 3,791   TP 8,925
accuracy 0.7146 | precision 0.7208 | recall 0.7019 | F1 0.7112 | macro-F1 (0.7112 + 0.7178)/2 = 0.7145 | ROC-AUC 0.8031
 fold  dev pairs  previous FINAL acc  candidate acc  candidate AUC
    0       5034               0.586          0.708          0.797
    1       4996               0.604          0.717          0.803
    2       5073               0.592          0.729          0.814
    3       5070               0.592          0.710          0.796
    4       5219               0.584          0.709          0.805
pooled: previous FINAL 0.591 | candidate 0.715 (AUC 0.803) | training-free A9 alone 0.543
difference +0.123; 95% CI by pair [0.116, 0.131], by whole query sign [0.093, 0.155]
threshold chosen on fold-0 SEL = 0.5207 -> dev 0.7078; best possible dev threshold would give 0.7155
pair 0.701 / source 0.669 / qgroup 0.611 (single model)   vs training-free A9 0.544 / 0.542 / 0.550
4-seed candidate, fold 0 only: acc 0.719, macro-F1 0.718, AUC 0.807
```

![](../visualizations/eval_confusion_roc_threshold.png)

## How to interpret it

- **Accuracy vs AUC.** Accuracy depends on one threshold. AUC measures ranking over all thresholds: the probability that a random positive outscores a random negative.
- **Macro-F1** averages the F1 of both classes. On balanced data it is close to accuracy.
- **Threshold selection.** Choosing on sel gives 0.708 on dev, against 0.716 if we had cheated by tuning on dev. The gap is the honest price of not using test data for decisions.
- **Pair vs qgroup vs source** answer different questions:
  - pair = new pairings of known videos, like the official sets;
  - source = news broadcasts never seen in training;
  - qgroup = signs never seen in training.

  The drops (−3 and about −9 points) quantify how much of the pair score depends on having seen the videos. They are not "worse models".
- **5-fold OOF vs fold 0.** Folds 1–4 never influenced any decision, so the pooled 0.715 is the cleaner estimate. The 4-seed 0.719 is fold 0 only.
- **Confidence intervals.** The by-query interval is wider because pairs of the same sign are correlated. It is the one to quote.
- **Rounding note.** The exact macro-F1 0.71452 rounds to 0.715 (some earlier reports printed 0.714). Fold 3's AUC 0.79647 rounds to 0.796.

## Evaluator questions

- *Why not report dev accuracy with the best dev threshold?* — "That would tune on the evaluation data. We choose on sel and report dev once."
- *Why five folds?* — "One dev fold is 20% of the data. Rotating covers every pair once and shows the spread (sd 0.009)."
- *Is the pair protocol optimistic?* — "It mirrors the official design (99.6% of val queries occur in train). We quantify the optimism with the source and qgroup splits."
- *Do you have an official score?* — "No. The val/test labels are hidden and the portal appears closed."
