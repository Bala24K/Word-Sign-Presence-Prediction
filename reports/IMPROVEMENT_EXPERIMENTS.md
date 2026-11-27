# Improvement experiments on top of the contrastive (P1) candidate

Date: 2026-11-19. All numbers are **internal** results on held-out folds of the labelled train CSV, **not official scores**. The FINAL system and FINAL submissions are unchanged (md5 checked). The earlier candidate files `submission_*_CANDIDATE_P1.csv` are also unchanged; a new candidate has a new name.

## 1. Summary

| # | Idea | What it means | Result | Adopt? |
|---|---|---|---|---|
| X1 | **More seeds** (4 instead of 2) | Train two more copies of the same network with different random starts and average them | Dev accuracy 0.708 → **0.719** (+1.1 points, 95% CI [0.3, 1.9]); AUC 0.797 → **0.807** (+0.010 [0.007, 0.014]); sel AUC 0.804 → 0.810 | **Yes** |
| X3 | **More training data** (fit+sel, 80%, instead of fit, 70%) | Train on more labelled pairs | Single model, dev AUC 0.782 → **0.799** (+0.017 [0.008, 0.026]); accuracy at a fixed 50% positive rate 0.701 → 0.709 (+0.8 [−0.5, 2.0]) | **Yes**, for a final retrain on all data (§4) |
| X6 | **Learned decision-maker** (stacking, nested CV) | A small neural network or logistic regression decides yes/no from all scores | Apparent +1.6 points, but most of it comes from **memorising recurring videos** (a label-prior shortcut). With fully unseen videos: +0.4 [0.0, 0.8] (scores only), +0.7 [0.2, 1.3] (with reliability features) | **No** (the shortcut would act on val/test too); the scores-only variant is a small optional gain |
| X2 | **Larger network** (12.1M instead of 4.0M parameters) | d = 384 and 6 layers instead of 256 and 4 | **Worse**: sel AUC 0.705, dev accuracy 0.628, dev AUC 0.694 (baseline 0.791 / 0.701 / 0.782) | No |
| X4 | **s-norm of the network score** | Normalise each score by how the query and sentence score against unrelated videos | Worse in **10 of 10** models: sel AUC −0.002 to −0.010, dev similar | No |
| X5 | **Speed test-time augmentation** | Also score the query played at 0.8× and 1.25× speed | No change (±0.001 AUC in all 10 models) | No |

**New candidate:** `outputs/submission_{val,test}_CANDIDATE_P1_4seed.csv`. It is the same recipe with 4 seeds; the weights chosen on sel are the same (P1 0.75, learned exemplars 0.25, old system 0).

- Pair-dev: accuracy **0.719**, macro-F1 0.718, AUC 0.807.
- Against FINAL on exemplar-eligible pairs: Δaccuracy +0.130 [0.113, 0.147], ΔAUC +0.186 [0.168, 0.202].
- Files: 1,413 rows each, validated; predicted positive rate 0.532 / 0.518. They agree with the 2-seed candidate on 91% (val) and 92% (test) of rows.

## 2. What works, and why

### 2.1 More seeds (X1)

- **Setup:** two more models (seeds 2 and 3) trained exactly like seeds 0 and 1, on fold 0 (= the original pair split).
- **Single models:** each new model alone reaches sel AUC 0.789, and dev accuracy 0.698 / 0.705 — the same as seeds 0 and 1 (0.701 each).
- **Ensemble:** averaging 4 instead of 2 (each z-scored with its own sel statistics) raises sel AUC 0.804 → 0.810. On dev it raises accuracy 0.708 → 0.719 and AUC 0.797 → 0.807. In the paired bootstrap the accuracy CI is [+0.3, +1.9] points, whether resampling pairs or whole queries.

**Why it helps:** each network ends in a slightly different solution and makes partly different mistakes. Averaging cancels some of those independent errors. Going from 1 to 2 seeds gave +0.7 points and 2 to 4 gives +1.1, so the benefit has not saturated.

**Limit:** measured on fold 0 only. Confirming across all 5 folds would need 8 more training runs (~5 h).

### 2.2 More training data (X3)

- **Setup:** one model trained on fit+sel (80% of labelled pairs) instead of fit (70%), keeping the last epoch. The baseline's best epoch was also the last, so nothing is lost by not selecting.
- **Evaluation:** sel is now training data, so the sel threshold is invalid. We therefore compare on dev without a sel threshold:
  - AUC (threshold-free) rises for every score type: head 0.753 → 0.769; embedding score with handedness view 0.782 → **0.799** (+0.017, CI [0.008, 0.026]); learned exemplars 0.750 → 0.765.
  - With the threshold set so that 50% of pairs are predicted present (label-free; dev base rate 0.506), accuracy is 0.701 → 0.709. The CI includes 0, because a single model is noisy.

**Why it matters:** 14% more labelled pairs gave a clear ranking gain, so the model is still data-limited. Training the final models on all labelled pairs (100%, another 25% more than 80%) should help further. That cannot be measured on our folds, since there is nothing left to test on; this experiment is the evidence that it is the right direction.

## 3. What does not work, and why

### 3.1 The learned decision-maker (stacking, X6), and the shortcut it found

**Setup.**

- The cross-validation gives every one of the 25,392 labelled pairs scores from models that never saw it.
- On those out-of-fold scores we trained logistic regression and a small MLP (2 × 32 units) with nested CV: train on 4 folds, choose the threshold by inner CV on those 4, test once on the 5th.
- Each score was first turned into a percentile using its own fold's sel distribution.
- Feature sets:
  - S1: the candidate's two inputs;
  - S2: all scores (A9, B3, every P1 view, learned exemplars, s-norm, speed);
  - S3: S2 plus "reliability" features — query/sentence length, hand-detection rates, cohort means, and their products with the P1 score.
- Label-count features (number of positive exemplars, a query's positive rate) were excluded from the start.

**First result (pair folds).**

| Stacker | Pooled accuracy | Δ vs candidate 0.715 (95% CI by query) |
|---|---|---|
| Logistic regression, S1 / S2 / S3 | 0.712 / 0.715 / 0.716 | −0.2 / +0.0 / +0.2 (all CIs include 0) |
| MLP, S1 | 0.718 | +0.3 [0.0, 0.6] |
| MLP, S2 | 0.722 | +0.8 [0.4, 1.2] |
| MLP, S3 | **0.730** | **+1.6 [1.1, 2.1]**, better in all 5 folds |

**Shortcut diagnosis.** In the pair protocol the same query and sentence videos occur in every fold. Video-level features can therefore act as a *fingerprint*, letting the stacker learn from other folds' labels that a particular video is usually labelled present. That is a label prior, not sign recognition, so we tested it directly:

| Diagnostic (MLP) | Accuracy | Reading |
|---|---|---|
| Reliability features only, no matching score, pair folds | **0.631** | far above chance: suspicious |
| Query features only, on unseen queries | 0.494 | chance: query properties do not predict presence |
| Sentence features only, on unseen sentences | 0.517 | about chance |
| Sentence length only, on unseen sentences | 0.499 | chance |
| All reliability features, unseen queries (sentences still shared) | 0.623 | the shared sentence's fingerprint carries it |
| All reliability features, unseen sentences (queries still shared) | 0.633 | the shared query's fingerprint carries it |

**Conclusion:** video properties do not predict presence for new videos. The 0.63 comes entirely from recognising videos seen with labels — **memorisation of label priors**.

**Strictest test.** The stacker is trained only on pairs where *neither* the query nor the sentence occurs in the test pairs (about half the training rows remain):

| Stacker | Accuracy | Δ vs candidate (95% CI by query) |
|---|---|---|
| Logistic regression, S1 | 0.715 | +0.0 [−0.2, 0.3] |
| MLP, S2 (scores only) | 0.719 | +0.4 [0.0, 0.8] |
| MLP, S3 (with reliability) | 0.721 | +0.7 [0.2, 1.3] |

**Decision: not adopted.**

- Most of the +1.6 was the memorisation shortcut; the genuine part is about +0.4 to +0.7.
- The official val/test pairs reuse the training videos (99.6% of val queries and 96% of val sentences occur in train). A stacker trained on all labels would therefore apply the same memorisation to val/test. Its output would partly reflect label priors, which is exactly the kind of annotation shortcut the project excludes.
- The scores-only MLP (S2) is a defensible small gain (+0.4, CI touching 0). It is not worth the loss of explainability compared with a weighted average and one threshold.
- **Lesson:** with recurring videos, a learned decision-maker must be validated with video-disjoint splits. Our pair folds alone would have overstated its gain by about 3×.

### 3.2 Larger network (X2)

- **Result:** 12.1M parameters (d = 384, 6 layers) against 4.0M. After 40 epochs: training-sample AUC 0.746 (baseline 0.914), sel AUC 0.683 for the classifier head and 0.705 for the embedding score (baseline 0.791), dev accuracy 0.628 (baseline 0.701).
- **Why:** the larger model learns more slowly. Its sel AUC at epochs 10 / 20 / 30 is 0.547 / 0.621 / 0.662, against 0.568 / 0.686 / 0.757 for the baseline. With the same 40-epoch schedule and learning rate it is still under-fitted at the end.
- **Interpretation:** it might catch up with a longer schedule or a tuned learning rate, but that costs 1.5–2× the compute per model. More seeds of the small model give a measured gain for the same compute. With about 18,000 training pairs, model size is not the bottleneck.

### 3.3 s-norm on the network score (X4)

- **Result:** it lowers sel AUC in all 10 models (−0.002 to −0.010) and dev AUC similarly. The query-only and sentence-only versions are worse still (about −0.02).
- **Why:** s-norm fixed a real problem for the training-free A9 score, whose raw costs were not comparable between videos. The contrastive network is *trained* to put matching pairs above non-matching ones across the whole batch, so its scores are already comparable between videos. Dividing by per-video statistics then mainly adds noise from the 64-video cohorts and removes some genuine signal.
- **Check:** our re-implementation of the network score matched the original within 0.0005, so this is not a bug.

### 3.4 Speed test-time augmentation (X5)

- **Result:** averaging or taking the maximum over the query played at 0.8×, 1× and 1.25× speed changes AUC by at most ±0.001 in all 10 models.
- **Why:** the training already applies random time-resampling, and the network pools over time with attention. It has therefore learned to be speed-invariant, so re-playing the query at another speed gives almost the same embedding.

## 4. Recommendation

1. **Use the 4-seed candidate** (`CANDIDATE_P1_4seed`): pair-dev 0.719 / AUC 0.807, chosen on sel, same weights as before.
2. **Next step with the best expected value:** retrain the 4 models on **all** labelled pairs for the final submission (X3 shows the data effect), keeping the same 40-epoch schedule and taking the last epoch.
   - There is no sel left for the threshold, so set it by the predicted positive rate that the sel-calibrated candidate uses (about 0.52 on val/test). X3 shows that a rate-based threshold loses nothing (0.701 vs 0.701 for the baseline model).
   - This final step cannot be measured internally, so it must be described as "same recipe, more data".
   - Cost: 4 × ~45 min.
   - **Done (2026-11-19):** `CANDIDATE_P1_ALLDATA_4seed`, audited 12/12 PASS. Details, exact threshold rule and reproduction commands: `reports/alldata/ALLDATA_CANDIDATE.md`.
3. **Do not adopt** stacking with video-level features, the larger network, s-norm on network scores, or speed TTA.

## 5. Reproduce

```bash
bash scripts/run_improve_queue.sh                    # X1 seeds 2,3; X2 big; X3 fit+sel (~3 h GPU)
for r in P1b_pair_s0_e40 P1b_pair_s1_e40 CV{1..4}_P1_s{0,1}_e40; do python scripts/extra_scores.py --run $r; done   # X4, X5
python scripts/stack_cv.py; python scripts/stack_diag.py; python scripts/stack_disjoint.py                          # X6
R="P1b_pair_s0_e40 P1b_pair_s1_e40 X1_pair_s2_e40 X1_pair_s3_e40"
python scripts/p1_infer_split.py --runs X1_pair_s2_e40 X1_pair_s3_e40
python scripts/fuse_candidates.py --p1 $R --score p1_sigma_handmax --lex $R --tag CANDIDATE_P1_4seed --apply val test
```

**Results files:**

- `reports/improve/`: `stacking.json`, `stacking_diagnostics.json`, `stacking_disjoint.json`, `seeds_4v2_bootstrap.json`, `fitsel_eval.json`, `*_extra.json`, logs;
- `reports/contrastive/fusion_CANDIDATE_P1_4seed.json`.

**Code:**

- `scripts/train_contrastive.py` gains `--train-on-sel` (backup in `reports/archive/pre_cv_2026-11-16/train_contrastive_after_cv.py`);
- new scripts: `extra_scores.py`, `stack_cv.py`, `stack_diag.py`, `stack_disjoint.py`, `run_improve_queue.sh`.
