# Inference audit — final submissions

- Final bundle: `models/final_system.json` (A9 component `models/A9p_sdtw_cos_snorm_pair.baseline.json`, exemplar component `models/B3_exemplar_det_euclid.exemplar.json`)
- Policy: queries with ≥ 1 positive training exemplar → fused score 0.25·ECDF(A9) + 0.75·ECDF(exemplar) ≥ 0.5578; otherwise A9 fallback (raw A9 score ≥ 0.5545).
- ECDF references, fusion weight and thresholds were fitted on the pair-protocol `sel` fold only.

| Check | val | test |
|---|---|---|
| Input rows | 1413 | 1413 |
| Output rows | 1413 | 1413 |
| Positive predictions | 591 | 636 |
| Negative predictions | 822 | 777 |
| Fallback (A9) predictions | 25 | 20 |
| …of which unseen-query rows | 5 | 4 |
| Unseen-query rows in input | 5 | 4 |
| Missing component scores | 0 | 0 |
| Exact duplicate rows in input | 0 | 1 |
| Exact duplicate rows in output | 0 | 1 |
| Ensemble predictions | 1388 | 1393 |
| Format validation problems | 0 | 0 |
| CLI re-run from scratch reproduces the file exactly | yes | yes |

Columns are exactly `sentence_id,query_id,is_present`; row order equals the official CSV; the duplicated test pair
(`u0z0W0CssbQ_clip_16, Ez6ONNZgfC`) is kept in place; every value is 0/1. Fallback rows are listed with their method in
`outputs/predictions/F1_final_system_{val,test}.csv` (`method` column). Provisional A9 submissions are kept unchanged.

Re-run: `python scripts/predict.py --csv test --bundle models/final_system.json --out outputs/verify_submission_test_FINAL.csv`
