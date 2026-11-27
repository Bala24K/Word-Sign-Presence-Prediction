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
| 2026-11-10 | audit (final phase) | code and artifact review | | B2 not standalone-reproducible (shared RNG); B2 sel scores and exemplar counts not saved; fixed via `--pair-seeded` and new outputs | | |
| 2026-11-10 | B3_exemplar_det_euclid | B2 config + per-pair seeded sampling, seed 0 | pair dev 5,034 | acc 0.572, AUC 0.598; sel AUC 0.613 (eligible sel 0.626) | 665 s | final exemplar component |
| 2026-11-10 | B4_exemplar_det_cosine | B3 with cosine window distance | pair dev 5,034 | acc 0.569, AUC 0.589; sel AUC 0.605 (eligible 0.618) | 504 s | negative; rejected on sel |
| 2026-11-10 | F1_final_system | ECDF fusion of A9p + B3; w ∈ {0, .25, .5, .75, 1} chosen by eligible-sel AUC → 0.75; threshold 0.558 on sel; A9 fallback | pair dev: eligible 4,879 / all 5,034 | eligible acc 0.589, F1 0.564, AUC 0.623; all-dev acc 0.586; bootstrap vs B3: ΔAUC +0.013 [0.008, 0.018], Δacc +0.008 [−0.001, 0.017] | < 1 min | uses saved score files |
| 2026-11-10 | H_A7_handw0.5 / 0.25 | A7 (SDTW cosine) with hand weight 0.5 / 0.25 | qgroup dev 4,239 | calib AUC 0.560 / 0.564 (vs 0.554); dev AUC 0.570 / 0.567 (vs 0.570) | ~1 min each | negative; not adopted |
| 2026-11-10 | final CLI reproduction | `predict.py --bundle models/final_system.json` from cached features | val + test | both FINAL files reproduced byte-identically | ~10 min | `reports/inference_audit.md` |
| 2026-11-10 | error analysis | strata on F1 dev predictions | pair dev 5,034 | acc 0.494 / 0.541 / 0.604 for 1–2 / 3–5 / 6–8 positive exemplars; fallback 0.490 (n = 155) | | `reports/error_analysis.json` |
| 2026-11-10 | independent final audit | `scripts/audit_final.py`, `scripts/extraction_repro_check.py`; final-system + CLI re-runs | dev / val / test | 15/15 checks pass; 18 dev results reproduced exactly; FINAL csvs byte-identical; fixed single-pair bug, precision claim, citation; disclosed dev reuse (F1) | ~15 min | `reports/FINAL_REPRODUCIBILITY_AUDIT.md` |
| 2026-11-10 | AUG E3 raw-video study | MediaPipe on zoomed / sheared / side-cropped frames, 40 query + 40 sentence videos | train sample | query hand detection: zoom −3.8, crop −3.3/−3.7, shear 0.0, all three −13.3 points | ~4 min | no augmentation helps detection; `reports/augmentation_experiment_results.md` |
| 2026-11-10 | AUG E1 AUG_L3_* (16 runs) | MIL spotter (L3 setup) + zoom/shear/crop training augmentation, 8 configs × seeds 0, 1 | qgroup dev 4,239 | sel AUC best = none (0.517); dev AUC 0.518–0.525, all within seed spread; every run best at epoch 0 (underfit) | ~60 min | negative; not adopted |
| 2026-11-10 | AUG E2 A9 test-time augmentation | original + 3 augmented query copies, 8 configs × seeds 0, 1 + no-hand-drop control | qgroup sel 2,858 / dev 4,239 | sel ΔAUC ≤ +0.002 (CIs include 0); dev +0.004–0.007 for zoom configs, fully explained by dropped edge hands (control = baseline) | ~15 min | negative on sel; not adopted |
| 2026-11-12 | research | literature + WSLP 2026 proceedings review | | MIL-NCE Siamese pose spotter reported 72.7% blind test on identical data; BCE-only = chance | | `RESEARCH_LANDSCAPE.md` |
| 2026-11-12 | P1a_pair_s0 | contrastive Siamese spotter (BCE + 0.3 MIL-NCE), 30 epochs | pair dev 5,034 | head acc 0.638, AUC 0.717; embedding score 0.658 / 0.734 | ~35 min | `CONTRASTIVE_EXPERIMENT_RESULTS.md` |
| 2026-11-16 | P1a_pair_noNCE(_full)_s0 | same without MIL-NCE (9 epochs; full 30 epochs) | pair dev | AUC 0.486; full run 0.501 (loss stays at ln 2) | | ablation: contrastive loss is the cause |
| 2026-11-16 | test-time views | mirror average; handedness max | pair sel/dev | sel +0.011–0.020 (mirror), +0.005–0.006 (handedness) in all runs | | adopted (chosen on sel) |
| 2026-11-16 | P1a_pair_s1, P1a_source_s0, P1a_qgroup_s0 | seed 1; held-out-broadcast split; unseen queries | | 0.659 / 0.648 / 0.611 accuracy (A9: — / 0.542 / 0.550) | | robustness |
| 2026-11-16 | P1b_pair_s0_e40, P1b_pair_s1_e40 | 40 epochs | pair dev | 0.701 / 0.701 acc, AUC 0.782 / 0.784 | ~38 min each | adopted (sel 0.757 → 0.791) |
| 2026-11-16 | learned exemplars | exemplar query expansion in P1 space | pair | alone AUC ~0.74; in fusion +0.005 sel | | adopted |
| 2026-11-16 | candidate fusion | 2-seed e40 P1 (0.75) + learned exemplars (0.25); old system weight 0 (sel) | pair dev 5,034 | acc 0.708, macro-F1 0.708, AUC 0.797; vs final ΔAUC +0.176 [0.158, 0.192], Δacc +0.120 [0.103, 0.137] | | `outputs/submission_*_CANDIDATE_P1.csv` |
| 2026-11-16 | P1b_source_s0_e40 | 40 epochs, held-out broadcasts (rerun without early stopping) | source dev 5,368 | acc 0.669, AUC 0.734 (A9 0.542 / 0.564) | ~38 min | first attempt early-stopped at epoch 10 (kept, documented) |
| 2026-11-16 | hand detection study | upscaled / signer-crop MediaPipe on 80 queries | | no change; active-frame any-hand detection is 81% | ~4 min | P3 dropped |
| 2026-11-17 | reproduction R_P1b_pair_s0_e40 | from-scratch retrain with the original command | pair | bit-identical to P1b_pair_s0_e40 (histories, dev metrics, all score files max diff 0); fusion replay byte-identical to CANDIDATE_P1 | ~39 min | `CV_REPRODUCIBILITY_RESULTS.md` |
| 2026-11-17 | 5-fold CV (pair_cv0–4) | FINAL recipe (A9 + B3, per fold) vs CANDIDATE recipe (2-seed P1 + lex, per fold); 8 new P1 models, 4 new B3 runs | all 25,392 labelled pairs, out of fold | candidate acc 0.715 / mF1 0.714 / AUC 0.803 (folds 0.708–0.729); FINAL 0.591 (0.584–0.604); Δacc +0.123 [0.116, 0.131] by pair, [0.093, 0.155] by query; same weights chosen in all folds | ~6 h GPU | validated; `reports/cv/` |
| 2026-11-19 | X1 seeds 2, 3 (4-seed ensemble) | 2 more P1 e40 models, same fusion recipe | pair dev 5,034 | acc 0.708 -> 0.719 (+1.1 [0.3, 1.9]); AUC 0.797 -> 0.807; same weights on sel | ~45 min each | adopted: `submission_*_CANDIDATE_P1_4seed.csv` |
| 2026-11-19 | X3 train on fit+sel | 80% instead of 70% training pairs, last epoch | pair dev | single-model AUC 0.782 -> 0.799 (+0.017 [0.008, 0.026]); acc at rate 0.5: 0.701 -> 0.709 | ~44 min | supports a final retrain on all data |
| 2026-11-19 | X2 larger network | d 384, 6 layers (12.1M params) | pair dev | sel 0.705, dev acc 0.628, AUC 0.694 (baseline 0.791 / 0.701 / 0.782); under-fitted | ~42 min | not adopted |
| 2026-11-19 | X4 s-norm of P1 score | cohort z-normalisation, 10 models | sel/dev | worse in 10/10 (sel AUC -0.002 to -0.010) | ~2.5 min/model | not adopted |
| 2026-11-19 | X5 speed TTA | query at 0.8x/1.25x | sel/dev | no change (+-0.001) | | not adopted |
| 2026-11-19 | X6 stacking (nested CV, out-of-fold scores) | LR / MLP on all scores (+ reliability features) | 25,392 pairs | MLP+rel +1.6 [1.1, 2.1] on pair folds, but mostly a video-fingerprint label prior (reliability-only 0.631; chance on unseen videos); fully video-disjoint: +0.4 (scores) / +0.7 (with reliability) | ~30 min CPU | not adopted (shortcut risk on val/test) |
| 2026-11-19 | ALL_P1_s0–s3_e40 (all-data retrain) | same P1 e40 recipe, `--train-on-all`, seeds 0–3, last epoch | all 25,392 unique pairs (no held-out data) | 40/40 epochs each, 3,952,643 params; in-sample diagnostics only (no evaluation possible) | 3,090–3,253 s each | `reports/alldata/ALLDATA_CANDIDATE.md` |
| 2026-11-19 | CANDIDATE_P1_ALLDATA_4seed | fixed fusion P1 0.75 + lex 0.25; per-split rate-matched threshold (val 0.43676 @ rate 0.5322, test 0.43870 @ 0.5177) | val + test | not measurable internally; agreement with 4-seed candidate 0.870 / 0.858, Spearman 0.911; audit 12/12 PASS, fresh re-run byte-identical | ~10 min inference | `outputs/submission_*_CANDIDATE_P1_ALLDATA_4seed.csv`; `reports/alldata/AUDIT.json` |
| 2026-11-20 | Z quality (CPU) | jitter, shoulder-depth and bone-length tests of MediaPipe z | 800 train videos | z noise/signal 0.68 vs 0.37/0.34 (hands), 0.30 vs 0.14 (body); bone length: real z barely beats shuffled z (0.175 vs 0.181) | ~2 min CPU | `reports/z_experiment/Z_COORDINATE_EXPERIMENT.md` |
| 2026-11-20 | ZQ_{xy,hands,all}_s0_e15 (quick z test) | same recipe, 15 epochs, seed 0, patience 100; input x,y (100) / + hand z (142) / + all z (149) | fold-0 dev | dev AUC 0.610 / 0.597 / 0.587; all z vs xy -0.022 [-0.040, -0.006]; accuracy unchanged | 667-896 s each | z not adopted; `reports/z_experiment/z_compare_quick.json` |
| 2026-11-22 | Query preprocessing study (60 queries, 622 fold-0 dev pairs) | re-extracted variants A no-trim, C upper-body crop, D mirror, E 0.75x, F 1.25x, R re-encode control, B_cache control; fixed 4-seed candidate (threshold 0.4780) | fold-0 dev subset | noise floor 10-14 flips; no-trim 53 flips, AUC -0.012 [-0.038, 0.000]; crop = full frame in 59/60; no variant better beyond noise | ~6 min (225 s CPU extraction) | current pipeline kept; `reports/PREPROCESSING_DESIGN_JUSTIFICATION.md` |
