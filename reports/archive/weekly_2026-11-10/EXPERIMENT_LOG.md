# Experiment log

Each experiment's artifacts are in `reports/experiments/<name>/` (config.json, metrics.json), with predictions in `outputs/predictions/<name>_*.csv`.

| Date | Name | Config | Split / n | Result | Runtime | Notes |
|---|---|---|---|---|---|---|
| 2026-11-09 | extract smoke | holistic, 15 fps, 4 workers | 8 queries + 8 sentences | 16/16 ok; hand detection 90–100% | 19.5 s | |
| 2026-11-09 | extract bench | 8 vs 12 workers | 48 / 72 val sentences | 1.43 vs 1.19 videos/s | | 8 workers chosen |
| 2026-11-09 | matcher timing | numpy, D=100 | 10×30 pairs | sdtw 11.0, sliding 2.6, global 0.28 ms/pair | | led to the batched GPU SDTW |
| 2026-11-09 | smoke_sliding | sliding, qgroup | 63 pairs | pipeline ran end to end | 2.3 s | n too small to read |
| 2026-11-09 | extract phase 1 | holistic, 15 fps, 8 workers | 1,419 queries + 2,292 val/test sentences | 0 failures | 57 min | |
| 2026-11-09 | GPU SDTW check | batched torch vs numpy | 300 random pairs | max cost diff 2.5e-7 | 2.2 ms/pair (vs 11) | |
| 2026-11-09 | early_sdtw | raw SDTW, euclid, qgroup | dev 300 (partial features) | acc 0.443, AUC 0.503 | | **no signal** |
| 2026-11-09 | diagnose | sanity self-retrieval; feature subsets | 2,422 pairs | sanity AUC 0.994; subsets AUC 0.49–0.55 (body cosine best 0.546) | | pipeline correct; cross-domain gap |
| 2026-11-09 | probe_exemplar | windows W=12, s=4, cohort 64, pair | dev 652 | acc 0.531, AUC 0.557 | 114 s | weak |
| 2026-11-09 | overfit64 | match/simcnn | 64 pairs | train acc 1.0 | | pipeline OK |
| 2026-11-09 | early_simcnn_{pair,qgroup} | match/simcnn | dev 807 / 697 | AUC 0.497 / 0.511 | | no signal at ~3k pairs |
| 2026-11-09 | early_both_pair | simcnn + soft-SDTW head | dev 1,004 | AUC 0.515 | | |
| 2026-11-09 | early_mil_pair | MIL spotter, pair | dev 1,247 | acc 0.570, AUC 0.599 | | first signal |
| 2026-11-09 | p1_mil_* sweep | base / noqv / vel / d64 | dev 1,676–2,582 (growing during phase 2, not comparable) | AUC 0.588 / 0.596 / 0.548 / 0.523 | | velocity and d64 worse |
| 2026-11-09 | artifact reference (NOT a method) | sentence label balance from other train pairs, no video | pair dev 5,034 | acc 0.780, AUC 0.861 | | annotation shortcut; reported only |
| 2026-11-10 | extract phase 2 | holistic, 15 fps, 8 workers (user approved) | 5,611 new train sentences | 0 failures; total 9,329/9,329 | 81 min | verified by `verify_features.py` |
| 2026-11-10 | A1–A9 baselines | see `results_table.md`; threshold = max accuracy on fit+sel | qgroup dev 4,239 / pair dev 5,034 | best A9 SDTW cos + snorm(50): acc 0.550, AUC 0.582 | 1–8 min each | artifacts in `reports/experiments/A*` |
| 2026-11-10 | hand-detection probe | holistic on 2.8×sw upper-body crop at 512 px vs v1 | 20 queries | any-hand 0.56 → 0.61; HandLandmarker 0.54 | | not adopted |
| 2026-11-10 | L0 overfit | MIL | 64 pairs | acc 0.95 | <1 min | OK |
| 2026-11-10 | L1_match_q | simcnn, d128, 20 epochs max | qgroup dev 4,239 | acc 0.510, AUC 0.514 | ~3 min (early stop ep8) | train loss 0.693 → 0.680: underfits |
| 2026-11-10 | L2_mil_pair | MIL + query video | pair dev 5,034 | acc 0.527, AUC 0.535 | | early 0.599 (small subset) did not hold |
| 2026-11-10 | L3_mil_q | MIL + query video | qgroup dev 4,239 | acc 0.534, AUC 0.529 | | |
| 2026-11-10 | A9p_sdtw_cos_snorm_pair | A9 config, pair protocol | pair dev 5,034 | acc 0.544 (2,741/5,034), AUC 0.572, PR-AUC 0.580 | ~8 min | |
| 2026-11-10 | B1_exemplar_pair | W=12, stride 4, cohort 64, max 8 pos + 8 neg exemplars | pair dev 5,034 | acc 0.564, F1 0.538, AUC 0.590 | 415 s | 97% of dev pairs have ≥1 positive exemplar |
| 2026-11-10 | B2_exemplar_pair_exclsrc | B1 + exclude exemplars from same source video | pair dev 5,034 | **acc 0.570, F1 0.507, AUC 0.598** | 416 s | no source-video shortcut |
| 2026-11-10 | ensemble probe | rank average A9p + B2, equal weights, untuned | pair dev 5,034 | AUC 0.612 (score corr 0.079) | | AUC only; no threshold yet |
| 2026-11-10 | bugfix | test CSV duplicate row expanded merges (1,415 rows) | | `load_split` now always dedupes; existing test prediction files repaired to 1,413 rows | | |
