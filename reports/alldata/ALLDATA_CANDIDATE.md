# All-data candidate: `CANDIDATE_P1_ALLDATA_4seed`

Date: 2026-11-19. Status: **trained, inferred, audited (12/12 checks PASS, `reports/alldata/AUDIT.json`)**.
This candidate **cannot be evaluated internally**: every labelled pair was used for training. No official score exists.

## 1. What it is

The same recipe as the validated 4-seed candidate (`CANDIDATE_P1_4seed`, fold-0 pair-dev accuracy 0.719, AUC 0.807), retrained on **all 25,392 unique labelled pairs** instead of the 70% fit fold.

| | Validated 4-seed candidate | All-data candidate |
|---|---|---|
| Training pairs per model | 17,857 (fit fold) | **25,392** (fit + sel + dev) |
| Models | P1b_pair_s0/s1_e40, X1_pair_s2/s3_e40 | ALL_P1_s0/s1/s2/s3_e40 |
| Hyperparameters | 40 epochs, AdamW 3e-4, wd 0.02, batch 32, EMA 0.999, BCE + 0.3 MIL-NCE | identical (audit check 1: no difference) |
| Checkpoint | best sel-AUC epoch (39 / 35 / 39 / 37) | last epoch (39); no held-out data left to select on |
| Feature normalisation | mean/std of the fit fold | identical tensors (fit rows come first; audit check 1) |
| Fusion | P1 0.75 + learned exemplars 0.25 (chosen on sel) | the same weights, read from `fusion_CANDIDATE_P1_4seed.json` |
| Threshold | 0.4780, chosen on sel accuracy | per split, **rate-matched** (§3) |

## 2. Training outcomes

All four runs completed 40/40 epochs without early stopping (patience set to 100), each on 25,392 pairs, 3,952,643 parameters.

| Run | Seed | Runtime | Final BCE / NCE | Checkpoint md5 |
|---|---|---|---|---|
| ALL_P1_s0_e40 | 0 | 3,090 s | 0.432 / 1.059 | 4010a0b6fccf5eb27fbd8b476653a1b0 |
| ALL_P1_s1_e40 | 1 | 3,253 s | 0.429 / 1.039 | 3fea913778613dca6fb50f673264ec39 |
| ALL_P1_s2_e40 | 2 | 3,121 s | 0.405 / 0.977 | 28cf3df3bcd58fb81dc38cf7df3967e8 |
| ALL_P1_s3_e40 | 3 | 3,162 s | 0.394 / 0.928 | 0386b7e1e951bd7b03204937cfae08dd |

The logs also print "sel AUC" 0.93–0.96 and "dev acc" 0.85–0.90. These are **in-sample training-fit diagnostics** (the models trained on those pairs), not evaluations. The evaluation JSONs carry an explicit `WARNING: IN-SAMPLE` key.

## 3. Threshold method (exact)

No labelled data is left to choose a threshold on, so the threshold transfers the **predicted positive rate** of the sel-calibrated 4-seed candidate:

1. For split `sp` ∈ {val, test}: `rate = mean(is_present)` of `outputs/predictions/candidate_CANDIDATE_P1_4seed_{sp}.csv` (unique pairs). val 0.5322, test 0.5177.
2. Sort the all-data fused scores of the same unique pairs (n = 1,413 val, 1,412 test) in decreasing order; `k = round(rate · n)`.
3. `t` = midpoint of the k-th and (k+1)-th largest score. val **0.43676**, test **0.43870**.
4. Predict 1 where fused ≥ t. Realised rate on unique pairs = target exactly; on test rows 0.5173 (the duplicate row).

Only predicted labels of another system enter; no ground truth. Code: `fuse_alldata.rate_threshold`.

**Why this is defensible** (`reports/alldata/calibration_check.json`):
- C2: in each CV fold, replacing the sel threshold with a rate transferred from the other folds changes OOF accuracy from 0.71458 to 0.71446 (mean of 5 folds).
- C3: fold-0 simulation with a model trained on fit+sel (sel then in-sample, as here): the rate-matched threshold gives dev accuracy 0.704, AUC 0.802, against 0.698 / 0.787 for the fit-only single-seed reference.
- Self-test: running `fuse_alldata.py --selftest` on the four validated models reproduces `submission_*_CANDIDATE_P1_4seed.csv` **byte-identically**, so the fusion code path is the validated one.

**Fusion reference.** Percentiles (ECDFs) and z-scores use each all-data model's own scores on the 2,501 sel pairs (score values only, no labels). These pairs are in-sample, so the scale is a training-fit scale; because the threshold is set by rate, this affects ranking only marginally (C3: under 1% of decisions change between reference choices).

## 4. Output files

| File | md5 |
|---|---|
| `outputs/submission_val_CANDIDATE_P1_ALLDATA_4seed.csv` | 6e2d409c74d040f84840443179903f58 |
| `outputs/submission_test_CANDIDATE_P1_ALLDATA_4seed.csv` | 4fe7eb9712afc6557607684a1c024767 |
| `outputs/predictions/candidate_CANDIDATE_P1_ALLDATA_4seed_{val,test}.csv` | fused scores + labels per unique pair |
| `outputs/predictions/ALL_P1_s{0..3}_e40_{scores,lex}_{sel,dev,val,test}.csv` | per-model components |
| `reports/alldata/fusion_CANDIDATE_P1_ALLDATA_4seed.json` | weights, thresholds, rates, agreement |
| `reports/alldata/AUDIT.json` | audit result |

Comparison with other systems (agreement is **not** accuracy; val/test labels are hidden):

| | val | test |
|---|---|---|
| Decision agreement with `CANDIDATE_P1_4seed` | 0.870 | 0.858 |
| Spearman score correlation with `CANDIDATE_P1_4seed` | 0.911 | 0.911 |
| Decision agreement with FINAL | 0.614 | 0.616 |
| Exemplar component available | 0.982 | 0.986 |

## 5. Audit (`python scripts/audit_alldata.py`, all PASS)

| # | Check | Result |
|---|---|---|
| 1 | Each run: train_on_all, correct seed, 25,392 pairs, 40 epochs, checkpoint epoch 39, hyperparameters identical to its validated counterpart, identical normalisation, no early stop | 4/4 PASS |
| 1 | 25,432 raw rows → 25,392 unique pairs, 0 conflicting duplicate labels | PASS |
| 2 | val/test CSVs contain only `sentence_id, query_id`; exemplar pool from train labels only | PASS |
| 3 | Fusion weights P1 0.75 / lex 0.25 = validated selection (old 0) | PASS |
| 4 | Thresholds recomputed independently; identical value and predictions | PASS |
| 5 | Edited inference scripts (`--pred-dir`) reproduce an existing model's val/test outputs byte-identically | PASS (4 files) |
| 6 | Official format: 1,413 rows, exact columns and order, only 0/1, no missing, test duplicate predicted identically | PASS |
| 7 | 21 protected files (FINAL, CANDIDATE_P1, CANDIDATE_P1_4seed, `final_system.json`, validated checkpoints, …) byte-identical | PASS |
| 8 | Fresh second inference run into `reports/alldata/audit_rerun/` byte-identical (36 files: all components, candidates, submissions) | PASS |

## 6. Limitations

- **No internal measurement.** The gain is an expectation from the data trend (X3: 70% → 80% training pairs raised single-model dev AUC by +0.017 [0.008, 0.026]), not a measured result. Describe it as "same recipe, more data".
- **Last epoch instead of best-sel epoch.** The validated runs' best epochs were 39 / 35 / 39 / 37; the best epoch's sel AUC exceeded the last epoch's by 0.00000 / 0.00027 / 0.00000 / 0.00013 (at most 0.0003). So the last epoch is practically what selection would pick, though not identical.
- **Patience.** The validated P1b runs used patience 8, the X1 runs patience 100, the all-data runs patience 100. No validated run ever early-stopped (all ran 40 epochs), so this setting had no effect; the audit lists it as the only non-hyperparameter difference.
- **Threshold by rate transfer.** It assumes the all-data candidate should predict "present" as often as the 4-seed candidate on the same pairs. If the all-data models rank better, their ideal rate may differ slightly.
- **In-sample fusion reference.** Percentile values are relative to training-fit sel scores, so the fused score is not comparable in scale to the 4-seed candidate's fused score (only the ranking and the rate are).
- **Which file to submit.** The 4-seed file is the one with a measured internal result (fold 0); the all-data file is expected to be at least as good but this cannot be shown. Both are kept.

## 7. Reproduce

```bash
cd wpp-isl
bash scripts/run_alldata_queue.sh                                     # training, 4 × ~53 min GPU (logs: reports/alldata/logs/)
bash scripts/reproduce_alldata_inference.sh                           # inference + fusion + threshold -> outputs/ (~10 min)
bash scripts/reproduce_alldata_inference.sh reports/alldata/audit_rerun   # fresh second run (audit)
.venv/Scripts/python scripts/p1_infer_split.py --runs P1b_pair_s0_e40 --pred-dir reports/alldata/regression_P1b
.venv/Scripts/python scripts/audit_alldata.py                         # -> reports/alldata/AUDIT.json, exit 0 = PASS
.venv/Scripts/python scripts/fuse_alldata.py --selftest --pred-dir outputs/predictions --out-dir reports/alldata/selftest   # optional code-path check
.venv/Scripts/python scripts/alldata_calibration_check.py             # threshold evidence C1–C3
```

Changed code (backups in `reports/archive/pre_alldata_2026-11-19/`): `train_contrastive.py` gains `--train-on-all` (and saves the epoch); `eval_contrastive.py`, `learned_exemplar.py`, `p1_infer_split.py` gain an optional `--pred-dir` (default behaviour unchanged, audit check 5). New: `run_alldata_queue.sh`, `reproduce_alldata_inference.sh`, `fuse_alldata.py`, `audit_alldata.py`, `alldata_calibration_check.py`.
