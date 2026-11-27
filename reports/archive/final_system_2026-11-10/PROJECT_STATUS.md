# Project status — WSLP 2026 Task 3 (WPP)

_Last updated: 2026-11-10 (final system and documentation). The previous version is in `reports/archive/weekly_2026-11-10/`._

## Completed and verified
- **Data audit and leakage analysis:** val and test are unlabelled; see `split_leakage_report.md`. The annotation artifact (0.780 acc / 0.861 AUC with no video) is documented and **never used**.
- **Official baseline investigation:** `baseline_investigation.md`. Not reproduced: no weights, and it needs text labels.
- **Features:** 9,329/9,329 unique videos, 0 failures (`feature_verification.md`).
- **Training-free matching suite and ablations:** A1–A9, A9p.
- **Exemplar spotting:** B1, B2 (legacy shared-RNG sampling) and B3 (order-independent per-pair sampling; final component).
- **Final system** (`scripts/final_system.py`, `src/wpp/ensemble.py`, `models/final_system.json`):
  - ECDF fusion 0.25·A9p + 0.75·B3 with threshold 0.558;
  - A9 fallback when the query has no positive exemplar;
  - all choices made on the pair **sel** fold; dev evaluated once.
- **Final submissions:** `outputs/submission_val_FINAL.csv` and `outputs/submission_test_FINAL.csv`.
  - 1,413 rows each, official columns and order, test duplicate kept, all 0/1;
  - the CLI re-run from scratch reproduces both files exactly (`reports/inference_audit.md`).
- **Tests:** 14 unit tests pass (`tests/test_matching.py`, `tests/test_final.py`).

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
- Single-pair inference from raw videos with `--bundle models/final_system.json`. The code path exists; the batch path is what was verified.
- The SDTW matched interval is returned but never evaluated (no timing labels).

## Experimental (negative results, not adopted)
- Learned matcher L1 and MIL spotters L2/L3: underfit, below the baselines.
- B4, cosine exemplar windows: sel AUC 0.605 vs 0.613.
- Hand down-weighting (H_A7_handw0.5 / 0.25): calibration AUC up, dev AUC not.

## Future work
Better query hand landmarks; pretrained sign representations; a stronger fallback for unseen queries; localisation evaluation; official leaderboard submission (user action).

## Deliverables
| File | Description |
|---|---|
| `reports/WSLP_Weekly_Progress_Presentation.pptx` | 13-slide supervisor deck with speaker notes (updated in place; backup archived) |
| `reports/WSLP_2026_Technical_Report.md` / `.docx` | final technical report (30 pages) |
| `reports/PROJECT_STUDY_AND_PRESENTATION_GUIDE.md` / `.docx` | beginner study guide (34 pages), 13-slide script, 40 viva questions |
| `reports/WEEKLY_PROGRESS_REPORT.md` | last week's supervisor report (unchanged) |
| `reports/inference_audit.md`, `reports/error_analysis.json` | submission audit and stratified error analysis |
| `outputs/submission_{val,test}_FINAL.csv` | final predictions; provisional A9 files kept |
