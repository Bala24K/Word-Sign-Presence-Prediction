# Project status — WSLP 2026 Task 3 (WPP)

_Last updated: 2026-11-19 (all-data candidate, documentation upgrade). Earlier: 2026-11-10 (independent final audit). Pre-audit copies: `reports/archive/final_system_2026-11-10/`._

**Audit result:** all 15 reproducibility checks pass (`reports/FINAL_REPRODUCIBILITY_AUDIT.md`). No final metric or prediction changed. Corrected: one false claim (fusion precision), one single-pair inference bug, one unverified citation. Disclosed: partial dev reuse for design decisions (dev numbers may be slightly optimistic), a minor calibration pool shift, non-bit-exact landmark re-extraction.

## New (2026-11-19, later): all-data candidate (`reports/alldata/ALLDATA_CANDIDATE.md`)
- The 4 P1 models of the 4-seed candidate were retrained with the identical recipe on **all 25,392 labelled pairs** (ALL_P1_s0–s3_e40, 40 epochs, last epoch).
- Fusion unchanged (P1 0.75, learned exemplars 0.25). Threshold per split by matching the 4-seed candidate's predicted positive rate (val 0.5322, test 0.5177), because no held-out labels remain.
- New files: `outputs/submission_{val,test}_CANDIDATE_P1_ALLDATA_4seed.csv` (validated format; agreement with the 4-seed candidate 87% / 86%).
- **Independent audit 12/12 PASS** (`reports/alldata/AUDIT.json`): configuration identical to the validated runs, no val/test labels used, threshold reproducible, fresh re-run byte-identical, 21 protected files unchanged.
- **Cannot be evaluated internally** (every labelled pair was training data). Describe it as "same recipe, more data"; the measured system remains the 4-seed candidate (fold 0: 0.719 / AUC 0.807).

## New (2026-11-19): improvement experiments (`reports/IMPROVEMENT_EXPERIMENTS.md`)
- **Adopted:** a 4-seed ensemble. Pair-dev accuracy 0.719, AUC 0.807 (2 seeds: 0.708 / 0.797; +1.1 [0.3, 1.9]).
  - New files: `outputs/submission_{val,test}_CANDIDATE_P1_4seed.csv`.
- **Evidence for retraining on all data:** training on fit+sel (80%) instead of fit (70%) raises single-model dev AUC by +0.017 [0.008, 0.026].
- **Not adopted:**
  - a larger network (under-fits; 0.628);
  - s-norm on network scores (worse in 10/10 models);
  - speed test-time augmentation (no change);
  - a learned decision-maker (stacking): its apparent +1.6 is mostly a video-fingerprint label prior; with fully unseen videos only +0.4 to +0.7 remains.

## New (2026-11-17): candidate reproduced exactly and validated on all labelled data
- **Exact reproduction:** a from-scratch retrain of the seed-0 model is bit-identical to the original (all 40 epochs, every score, difference 0). Replaying the fusion step writes val/test files byte-identical to `submission_*_CANDIDATE_P1.csv`.
- **5-fold out-of-fold validation:** every one of the 25,392 labelled pairs is predicted once by models that never saw it, and both recipes are rebuilt per fold with choices made on sel.
  - Candidate: accuracy **0.715**, macro-F1 0.715 (exactly 0.71452; earlier printed as 0.714), AUC 0.803; per fold 0.708–0.729.
  - FINAL recipe: **0.591** (per fold 0.584–0.604).
  - Δaccuracy +0.123; 95% CI [0.116, 0.131] by pair, [0.093, 0.155] by query.
  - Every fold selects the same fusion weights (P1 0.75, learned exemplars 0.25, old system 0).
- Details: `reports/CV_REPRODUCIBILITY_RESULTS.md`. Still internal; not official scores.

## New (2026-11-16): contrastive spotter, a much stronger candidate
A re-implementation of a contrastive (MIL-NCE) Siamese pose spotter, plus test-time mirror and handedness views, a 2-seed ensemble and learned-space exemplars, reaches **pair-dev accuracy 0.708, macro-F1 0.708, AUC 0.797** (all 5,034 pairs) against 0.586 for the final system below. Bootstrap on eligible pairs: Δacc +0.120 [0.103, 0.137]. On held-out broadcasts it reaches 0.669 (A9 0.542); on unseen signs 0.611 at 30 epochs (A9 0.550). Without the contrastive loss the same model stays at chance. Candidate files: `outputs/submission_{val,test}_CANDIDATE_P1.csv` (validated; the FINAL files are unchanged). Details: `reports/CONTRASTIVE_EXPERIMENT_RESULTS.md`. Our earlier claim that learned models fail because the input is too weak is **wrong**; the yes/no-only loss was the cause. The report, guide and deck were updated on 2026-11-19.

## Completed and verified
- **Data audit and leakage analysis:** val and test are unlabelled; see `split_leakage_report.md`. The annotation artifact (0.780 acc / 0.861 AUC with no video) is documented and **never used**.
- **Official baseline investigation:** `baseline_investigation.md`. Not reproduced: no weights, and it needs text labels.
- **Features:** 9,329/9,329 unique videos, 0 failures (`feature_verification.md`).
- **Training-free matching suite and ablations:** A1–A9, A9p.
- **Exemplar spotting:** B1, B2 (legacy shared-RNG sampling) and B3 (order-independent per-pair sampling; final component).
- **Final system** (`scripts/final_system.py`, `src/wpp/ensemble.py`, `models/final_system.json`):
  - ECDF fusion 0.25·A9p + 0.75·B3 with threshold 0.558;
  - A9 fallback when the query has no positive exemplar;
  - final calibration (exemplar variant, weight, thresholds) chosen on the pair **sel** fold only, with dev evaluated once; earlier design choices (A-series configuration, same-source exclusion) were partly dev-informed (audit finding F1).
- **Final submissions:** `outputs/submission_val_FINAL.csv` and `outputs/submission_test_FINAL.csv`.
  - 1,413 rows each, official columns and order, test duplicate kept, all 0/1;
  - the CLI re-run from scratch reproduces both files exactly (`reports/inference_audit.md`).
- **Tests:** 14 unit tests pass (`tests/test_matching.py`, `tests/test_final.py`).
- **Independent audit:** `scripts/audit_final.py` → `reports/audit_checks.json`; all 18 dev results recomputed exactly; final-system and CLI re-runs byte-identical; exemplar sets free of target, dev and same-source labels.

## Final metrics (held-out dev folds of train; NOT official scores)
| Setting | n | Acc | F1 | ROC-AUC |
|---|---|---|---|---|
| A9, qgroup (unseen queries; = fallback path) | 4,239 | 0.550 | 0.514 | 0.582 |
| Final policy, pair, all dev pairs | 5,034 | **0.586** | 0.563 | n/a (mixed score scales) |
| Fused w = 0.75, pair, exemplar-eligible pairs | 4,879 | 0.589 | 0.564 | **0.623** |
| Exemplar B3 alone, same 4,879 pairs | 4,879 | 0.581 | 0.521 | 0.610 |
| A9p alone, same 4,879 pairs | 4,879 | 0.546 | 0.458 | 0.571 |

Bootstrap, fused vs B3 (eligible pairs): ΔAUC +0.013 [0.008, 0.018] (significant); Δacc +0.008 [−0.001, 0.017] (**not** significant).

## Implemented but not fully verified
- Single-pair inference from raw videos (`--bundle models/final_system.json`): tested on demo pairs (known query, unknown query, uncached video). It re-extracts landmarks, so scores differ slightly from the batch file (not bit-identical); the label agreed on the demo pair.
- The SDTW matched interval is returned but never evaluated (no timing labels).

## Experimental (negative results, not adopted)
- Learned matcher L1 and MIL spotters L2/L3: underfit, below the baselines.
- B4, cosine exemplar windows: sel AUC 0.605 vs 0.613.
- Hand down-weighting (H_A7_handw0.5 / 0.25): calibration AUC up, dev AUC not.

- Supervisor-suggested augmentation (zoom, shear, side crop), 2026-11-10: implemented (`src/wpp/augment.py`, 9 tests) and tested on the learned MIL spotter (training) and on A9 (test time), plus MediaPipe on warped frames. **Not adopted**: no gain on sel; zoom is already cancelled exactly by our normalisation; raw-frame augmentation lowers query hand detection. See `reports/augmentation_experiment_results.md`.

## Future work
Better query hand landmarks; pretrained sign representations; a stronger fallback for unseen queries; localisation evaluation; official leaderboard submission (user action).

## Deliverables
| File | Description |
|---|---|
| `reports/WSLP_Weekly_Progress_Presentation.pptx` | 14-slide deck with speaker notes, rebuilt 2026-11-19 from the result JSONs (`tools/docs/build_deck.js`; previous version archived) |
| `reports/WSLP_2026_Technical_Report.md` / `.docx` | technical report, rewritten 2026-11-19 around the contrastive system (Section 17.1 threats to validity; Section 18 submission candidates) |
| `reports/PROJECT_STUDY_AND_PRESENTATION_GUIDE.md` / `_2026-11-19.docx` | study guide, Parts A–F + glossary: foundations, journey, current model, results, 14-slide script, 85 viva questions (the old `.docx` was open in Word and is unchanged) |
| `reports/REVISION_SHEET.md` | one-page revision sheet |
| `reports/DOCUMENT_CHANGE_LOG.md` | what changed in each document on 2026-11-19, and the rounding errata |
| `demo/` | hands-on code teaching and live demonstration system (10 stages, walkthroughs, panel plan) |
| `reports/alldata/ALLDATA_CANDIDATE.md`, `reports/alldata/AUDIT.json` | all-data candidate and its audit (12/12 PASS) |
| `reports/WEEKLY_PROGRESS_REPORT.md` | last week's supervisor report (unchanged) |
| `reports/inference_audit.md`, `reports/error_analysis.json` | submission audit and stratified error analysis |
| `reports/FINAL_REPRODUCIBILITY_AUDIT.md`, `reports/audit_checks.json` | independent audit (checks, findings, corrections) |
| `reports/DEMO_AND_VIVA_GUIDE.md` | entry point to `demo/` with commands verified 2026-11-19; viva bank moved to the study guide Part F |
| `outputs/submission_{val,test}_FINAL.csv` | historical training-free predictions (unchanged); provisional A9 files kept |
| `outputs/submission_{val,test}_CANDIDATE_P1_4seed.csv` | measured candidate (fold 0: 0.719 / AUC 0.807) |
| `outputs/submission_{val,test}_CANDIDATE_P1_ALLDATA_4seed.csv` | all-data candidate (same recipe, all labelled pairs; not measurable internally) |
