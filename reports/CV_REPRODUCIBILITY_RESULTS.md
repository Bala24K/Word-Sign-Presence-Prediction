# Reproduction and 5-fold validation of the contrastive (P1) candidate

Date: 2026-11-17. All numbers are **internal** results on held-out folds of the labelled train CSV, **not official scores**. The FINAL system (`models/final_system.json`, `outputs/submission_*_FINAL.csv`) was not changed; its md5s were checked before and after.

## 1. Questions

1. **Reproduction.** If the candidate is rebuilt from scratch with the documented commands, do we get the same numbers?
2. **Validation on the whole labelled set.** The published 0.708 comes from a single dev fold (20% of the labelled pairs, 5,034 pairs). Does it hold on the other 80%, and in every part of the data?

## 2. Answers in one paragraph

Yes to both. Retraining the original seed-0 model from scratch reproduces it **bit for bit**: the same loss and sel AUC at all 40 epochs, and every score file differs by exactly 0. The fusion step replayed from saved scores writes val/test submissions that are **byte-identical** to `submission_*_CANDIDATE_P1.csv`.

In 5-fold cross-validation, every one of the **25,392 labelled pairs** is predicted once by models that never saw it. Both recipes are rebuilt from scratch in each fold, with every choice made on that fold's sel. On this pooled set the candidate reaches **accuracy 0.715 (macro-F1 0.714, AUC 0.803)**, against **0.591 (macro-F1 0.589)** for the FINAL recipe: **+12.3 points**. The 95% CI is [11.6, 13.1] when resampling pairs, and [9.3, 15.5] when resampling whole query signs.

The candidate wins in **all 5 folds** (0.708–0.729 against 0.584–0.604). The sel-based fusion picks **the same weights in every fold**: P1 0.75, learned exemplars 0.25, old system 0.

## 3. How it was done

### 3.1 Five folds that cover all data

The project's `pair` split hashes each (sentence, query) pair to a number u in [0, 1): dev is u < 0.2, sel is 0.2 ≤ u < 0.3, and fit is the rest. We rotate that band (`pair_cv0`–`pair_cv4` in `src/wpp/splits.py`):

- **dev:** u in [0.2k, 0.2k + 0.2);
- **sel:** the next 0.1;
- **fit:** the remaining 0.7.

Properties, all checked by `tests/test_splits.py`, including on the real train CSV:

- `pair_cv0` is exactly the original `pair` split, so fold 0 is the published experiment;
- across the 5 folds, every labelled pair is in dev exactly once;
- fold assignment does not depend on row order.

### 3.2 What is rebuilt in each fold (no reuse of another fold's choices)

| Recipe | Trained / chosen on fit and sel of fold k only |
|---|---|
| **FINAL** (as `final_system.py`) | A9 SDTW score (label-free; threshold on fit+sel as in `run_baseline.py`) + B3 exemplar score (exemplars from fit labels for sel, fit+sel for dev); ECDF fusion weight by sel AUC; fused threshold by sel accuracy; A9 fallback when a query has no positive exemplar |
| **CANDIDATE** (as `fuse_candidates.py`) | Two P1 models (seeds 0, 1; 40 epochs; best sel-AUC epoch) + learned-space exemplars; components: old fused score, P1 `sigma_handmax`, `lex_tta`; weights on a 0.25 simplex grid by sel AUC; threshold by sel accuracy |

- Fold 0 reuses the original runs. For folds 1–4: 8 new P1 models and 4 new B3 exemplar runs (`CV{k}_*`).
- Dev of each fold was scored once, after all choices.
- One deviation: the CV models always train all 40 epochs (patience 100). The original 40-epoch runs also completed all 40 epochs, so the recipe is the same; this only rules out the early-stopping failure documented in `CONTRASTIVE_EXPERIMENT_RESULTS.md` §3.1.
- FINAL check: the exemplar variant is fixed to B3, which the final system selected; we did not re-select between B3 and B4 per fold.

### 3.3 Fold 0 as a check of the evaluation code

Before any new fold was trained, `scripts/cv_evaluate.py` was run on fold 0. It must reproduce the published numbers, and it does exactly:

- FINAL: 0.5860 accuracy;
- CANDIDATE: 0.7078 accuracy, AUC 0.7970, weights 0 / 0.75 / 0.25.

A first version gave 0.5876 for FINAL because it chose the A9 threshold on sel instead of fit+sel. That was fixed to match the original, and fold 0 then matched.

## 4. Results

### 4.1 Reproduction

| Check | Result |
|---|---|
| Retrain `P1b_pair_s0_e40` from scratch with the original command (`R_P1b_pair_s0_e40`) | Bit-identical: per-epoch loss and sel AUC differ by 0.0 at all 40 epochs; dev accuracy 0.6790 = 0.6790; `scores_{sel,dev}` and `lex_dev` max abs difference 0. The checkpoint md5 differs only because the run name is stored inside. |
| Replay the candidate fusion from saved scores (`--tag REPLAY_check`) | `submission_{val,test}_REPLAY_check.csv` have the same md5 as `submission_{val,test}_CANDIDATE_P1.csv` |
| `cv_evaluate.py` on fold 0 | Reproduces FINAL 0.5860 and CANDIDATE 0.7078 / 0.7970 exactly |

**Meaning:** given the cached landmarks, the same GPU and software, and the same seed, the pipeline is deterministic. Anyone with the repository can regenerate the candidate exactly.

### 4.2 Five-fold out-of-fold validation (2 seeds; the actual candidate recipe)

| Fold | Dev pairs | FINAL acc | FINAL macro-F1 | CANDIDATE acc | CANDIDATE macro-F1 | CANDIDATE AUC | Weights old / P1 / lex |
|---|---|---|---|---|---|---|---|
| 0 (original dev) | 5,034 | 0.586 | 0.585 | 0.708 | 0.708 | 0.797 | 0 / 0.75 / 0.25 |
| 1 | 4,996 | 0.604 | 0.592 | 0.717 | 0.717 | 0.803 | 0 / 0.75 / 0.25 |
| 2 | 5,073 | 0.592 | 0.591 | 0.729 | 0.729 | 0.814 | 0 / 0.75 / 0.25 |
| 3 | 5,070 | 0.592 | 0.583 | 0.710 | 0.710 | 0.797 | 0 / 0.75 / 0.25 |
| 4 | 5,219 | 0.584 | 0.584 | 0.709 | 0.709 | 0.805 | 0 / 0.75 / 0.25 |
| **Mean ± sd** | | **0.592 ± 0.008** | 0.587 ± 0.004 | **0.715 ± 0.009** | 0.715 ± 0.009 | 0.803 | |
| **Pooled (all pairs)** | **25,392** | **0.591** | 0.589 | **0.715** | 0.714 | **0.803** | |

Other checks:

- **Ranking only (AUC on exemplar-eligible pairs, where FINAL has a single score scale):** FINAL 0.618–0.638 against CANDIDATE 0.799–0.817, in every fold.
- **Pooled precision / recall:** CANDIDATE 0.721 / 0.702; FINAL 0.610 / 0.510. The candidate's gain comes mostly from finding many more of the present signs.
- **A9 alone** (training-free reference), pooled: accuracy 0.543, AUC 0.566.
- **Paired difference, pooled:** Δaccuracy = **+0.123**, with 95% CI [0.116, 0.131] by pair and [0.093, 0.155] by query sign. The by-query interval is wider and more honest, because pairs of the same query are correlated. Both exclude 0 by a wide margin.

### 4.3 Seed stability (single P1 model, `sigma_handmax`, dev)

| Fold | Seed 0: sel AUC / dev acc / dev AUC | Seed 1: sel AUC / dev acc / dev AUC |
|---|---|---|
| 0 | 0.791 / 0.701 / 0.782 | 0.789 / 0.701 / 0.784 |
| 1 | 0.801 / 0.707 / 0.791 | 0.795 / 0.697 / 0.782 |
| 2 | 0.790 / 0.724 / 0.804 | 0.782 / 0.702 / 0.791 |
| 3 | 0.783 / 0.693 / 0.785 | 0.781 / 0.699 / 0.777 |
| 4 | 0.800 / 0.697 / 0.788 | 0.782 / 0.704 / 0.789 |

- Each of the 10 single models lands at 0.693–0.724 dev accuracy.
- The single-seed version of the whole recipe (`reports/cv/cv_summary_s0.json`) gives pooled accuracy 0.708 (AUC 0.793), +11.6 points over FINAL. The second seed adds about 0.7 points, consistent with the +0.7 measured on fold 0 alone.

## 5. What this means (in plain words)

- **The 0.708 was not luck of the split.** On four new splits that no design decision ever looked at, the same recipe gives 0.709–0.729. Pooled over all labelled data it gives 0.715.
- **The improvement is stable.** The spread across folds (sd 0.009) is about one-fourteenth of the gain (0.123).
- **The recipe makes the same choice every time.** Five independent selections on five different sel folds all chose P1 0.75, learned exemplars 0.25, old system 0. This shows the old training-free system adds no information once the contrastive model is trained, and that the fusion weights were not over-fitted to one sel fold.
- **The pipeline is exactly reproducible** from the cached landmarks.

## 6. What this does *not* show (limits)

- These are still internal folds of the official training CSV with the **pair protocol**, in which the same videos appear in training and evaluation pairs. That matches the official val/test design (99.6% of val queries and 96% of val sentences also occur in train), but it is not a test on new videos. The held-out-broadcast split (0.669 accuracy; `CONTRASTIVE_EXPERIMENT_RESULTS.md` §3) and the unseen-query split (0.611) remain the evidence for that.
- **No official val/test score exists;** the portal appears closed.
- Bit-identical reproduction holds on this machine (RTX 4060, PyTorch 2.11 + CUDA 12.8). Another GPU or library version may give small numeric differences, but should give the same picture.
- **Learned-exemplar pool:** in each fold it uses fit labels (for sel) and fit+sel labels (for dev). The submissions use all train labels, as the FINAL system's exemplars do.

## 7. Reproduce

```bash
python tests/test_splits.py            # or run every test_* function; 30 tests in total
bash scripts/run_cv_queue.sh cpu       # B3 exemplar runs for folds 1-4   (~8 min each, CPU)
bash scripts/run_cv_queue.sh gpu       # 8 P1 models + reproduction run    (~36 min each, RTX 4060)
python scripts/cv_evaluate.py          # per-fold + pooled; --seeds 0 for the single-seed version
bash scripts/build_candidate.sh        # rebuild/replay the candidate submissions end to end
```

**Outputs:**

- `reports/cv/fold{k}.json` and `reports/cv/cv_summary.json` (`_s0` = single seed);
- out-of-fold predictions in `outputs/predictions/cv_oof_fold{k}.csv`;
- logs in `reports/cv/logs/`.

**Code changed (backups in `reports/archive/pre_cv_2026-11-16/`):**

- `src/wpp/splits.py`: new `pair_cv*` protocols; `pair` and `qgroup` are unchanged;
- `scripts/train_contrastive.py` and `scripts/run_exemplar.py`: accept the new protocols;
- **new:** `scripts/cv_evaluate.py`, `scripts/run_cv_queue.sh`, `scripts/build_candidate.sh`, `tests/test_splits.py`.

**Compute:** about 6 h on one laptop GPU, plus 30 min CPU.

## Erratum (2026-11-19): two rounding errors

Rechecked against `reports/cv/cv_summary.json`; no result changed, only how two values were rounded above.

| Where | Printed | Exact value | Correct rounding |
|---|---|---|---|
| Summary and pooled table row: candidate macro-F1 | 0.714 | 0.71452 | **0.715** |
| Per-fold table, fold 3: candidate AUC | 0.797 | 0.79647 | **0.796** |

All later documents (study guide, technical report, deck, revision sheet, `demo/`) use the corrected values. The text above is left unchanged so the record stays traceable; see `reports/DOCUMENT_CHANGE_LOG.md`.
