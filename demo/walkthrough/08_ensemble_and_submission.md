# 08 — Ensemble, final prediction and submission (`scripts/fuse_candidates.py`, `scripts/fuse_alldata.py`)

**Run:** `python demo/run_demo.py 9` → `sample_outputs/stage9_10_ensemble_submission.txt`. It writes only `demo/sample_outputs/demo_submission_{val,test}_4seed.csv`; the official files are read, not written.

## Code to open

### `zmean(frames, col, ref_frames)` — fuse_candidates.py line 42

- **Purpose:** combine several models' scores.
- **Inside:** z = (score − mean of that model's sel scores) / sd; then the mean over models.
- **Why fixed sel statistics:** each model has its own scale. Fixed references mean a pair's score never depends on which other pairs are scored with it.
- **Consumed by:** the fusion.

### `fused(d, w)` — fuse_candidates.py line 93

- **Purpose:** combine components on one scale.
- **Inside:** each component → percentile by an `ECDF` (ensemble.py line 20) whose reference is that component's sel scores; weighted mean over the components present.
- **Missing components:** a pair without exemplars uses P1 alone (the weights are renormalised).

### Weight search and threshold — lines 100–106

- Every weight triple on a 0.25 simplex over (old system, P1, lex) is scored by **sel AUC**.
- The best is **old 0 / P1 0.75 / lex 0.25**. It is the same in all five CV folds.
- Then `best_threshold` on sel accuracy gives **0.4780** for the 4 seeds.

### `--apply` block — lines 118–137 (and `fuse_alldata.py` for the all-data candidate)

1. Read the official CSV with `load_split(sp, dedupe=False)` to keep every row and the order.
2. Score the unique pairs; merge the predictions back onto the original rows.
3. `validate_submission` (submission.py line 9): exact columns, row count, order, no missing values, only 0/1.

## Real output

```
old 0.00  P1 0.75  lex 0.25 -> sel AUC 0.8103   (old 0.25 P1 0.75 lex 0.00 -> 0.8090 ...)
Lt5GAA6MIuM_clip_26 / RDzJd8q6Ze: sigma +0.617 +0.641 +0.442 +0.542 -> z +0.24 +0.32 -0.57 -0.14 -> P1 -0.037
P1 -0.037 -> 0.472;  lex -0.188 -> 0.440;  fused 0.4642 >= 0.4780?  -> 0
test duplicate row u0z0W0CssbQ_clip_16 / Ez6ONNZgfC at rows 400 and 1101 -> both 0
validate_submission: OK | rows 1413 | values [0, 1] | positive rate 0.532 (val) / 0.517 (test)
byte-identical to the official submission_{val,test}_CANDIDATE_P1_4seed.csv: True
agreement: with FINAL 61.0% (val and test); with the 2-seed CANDIDATE_P1 90.5% (val) / 92.1% (test);
           with the all-data CANDIDATE_P1_ALLDATA_4seed 87.0% (val) / 85.8% (test)
```

The all-data files come from `fuse_alldata.py`: same weights, threshold set per split so that the predicted positive rate equals this 4seed file's (val 0.5322 → threshold 0.4368; test 0.5177 → 0.4387). Audit 12/12 PASS: `reports/alldata/ALLDATA_CANDIDATE.md`.

## How to interpret it

- **Why several seeds?** Each network ends in a different solution with partly independent mistakes; averaging cancels some of them. On fold 0: 1 → 2 seeds +0.7 points, 2 → 4 seeds +1.1 points [0.3, 1.9].
- **Why is the old DTW system no longer primary?**
  - On sel its fusion weight is 0 in every fold;
  - in 5-fold OOF it reaches 0.591 against 0.715.
  - It remains the documented baseline and its FINAL files are unchanged.
- **Three different results — never mix them:**
  - 2-seed candidate: 0.708 on fold 0 and **0.715 pooled 5-fold OOF**;
  - 4-seed candidate: **0.719 on fold 0 only**;
  - all-data candidate: same recipe, more data, **no internal measurement possible**.
- **Agreement is not accuracy.** It only shows how often two systems answer the same; val/test labels are hidden.

## Evaluator questions

- *How do you know the submission is in the right order?* — "We merge onto the official rows read without de-duplication, and `validate_submission` checks every ID position."
- *What happens with the duplicate test row?* — "It is kept in place and both copies get the same prediction."
- *Why a weighted percentile average and not a learned combiner?* — "A learned stacker looked 1.6 points better, but it was memorising recurring videos' label priors. The simple fusion is explainable and chosen on sel."
- *Which file would you submit?* — "The sel-calibrated 4-seed file is the measured one. The all-data file is the same recipe trained on more data; its gain is expected from the data trend but cannot be measured."
