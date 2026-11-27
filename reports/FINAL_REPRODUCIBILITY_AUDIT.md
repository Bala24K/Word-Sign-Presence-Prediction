# Final reproducibility and technical audit

_Date: 2026-11-10. Environment: Windows 11, Git Bash, `.venv` (Python 3.13.2, mediapipe 1.2.2, torch 2.11.0+cu128), RTX 4060 Laptop GPU._
Machine-readable results are in `reports/audit_checks.json` (from `scripts/audit_final.py`) and `reports/extraction_repro_check.json`. Pre-audit copies of every deliverable are in `reports/archive/final_system_2026-11-10/`.

## 1. Checks that passed

| # | Check | Method | Result |
|---|---|---|---|
| 1 | Unit tests | `tests/test_matching.py`, `tests/test_final.py` | **14/14 pass** |
| 2 | Duplicate handling | raw vs deduplicated train | 25,432 → 25,392; 0 conflicting duplicate pairs |
| 3 | Fold disjointness | pair sets per fold | qgroup and pair: 0 pairs shared between fit/sel and dev |
| 4 | qgroup query isolation | query sets per fold | 0 dev queries in fit or sel |
| 5 | Fold determinism | re-assign on shuffled rows | identical folds (stable hash) |
| 6 | Exemplar safety | rebuilt all 7,535 sel + dev exemplar sets | 0 target sentences, 0 same-source clips, 0 dev labels, 0 wrong-side labels |
| 7 | Exemplar counts | rebuilt n_pos_ex vs saved B3 dev file | identical |
| 8 | Metric reproduction | 18 reported dev results recomputed from saved predictions with an independent implementation (pandas rank AUC, explicit confusion counts) | **all match exactly** (max diff 0.0; confusion matrices identical) |
| 9 | Threshold provenance | A9p (fit+sel), B3 (sel), fused (sel only) re-derived | all equal to the saved thresholds |
| 10 | ECDF references | bundle refs vs sel exemplar-eligible scores | identical: fixed before dev evaluation, reused unchanged at inference |
| 11 | Final-system re-run | `scripts/final_system.py` | `submission_{val,test}_FINAL.csv` and `models/final_system.json` **byte-identical** to the pre-audit copies |
| 12 | CLI reproduction | `predict.py --csv {val,test} --bundle models/final_system.json` from cached landmarks | val and test **byte-identical** (`outputs/verify2_*`, `outputs/demo_submission_val.csv`) |
| 13 | Submission integrity | `audit_final.py` + `wpp.submission.validate_submission` | 1,413 rows each; columns `sentence_id,query_id,is_present`; original order; only 0/1; 0 missing; test duplicate (`u0z0W0CssbQ_clip_16, Ez6ONNZgfC`) kept |
| 14 | No silent fallback | missing-feature guard + audit | 0 missing component scores; fallback rows are exactly the queries without positive exemplars (val 25 incl. 5 unseen, test 20 incl. 4 unseen) |
| 15 | Single-pair demo commands | run as written in `DEMO_AND_VIVA_GUIDE.md` | work; same label as the batch file for the demo pair |

MD5 of the final files: val `d714bba924d4f0ca96bec1ee2940652b`, test `48e70a1a5701fa1f8bad9a6c5385f2a5`.

## 2. Findings and corrections

| # | Finding | Severity | Action |
|---|---|---|---|
| F1 | **Partial reuse of dev for design decisions.** Only the final calibration was strictly sel-only. The A-series configuration choice (cosine + s-norm), the B1 → B2 switch (same-source exclusion) and the rejection of hand weighting used dev results; qgroup and pair dev folds also overlap. | moderate | Cannot be corrected without unseen labels. **Disclosed** in the report (abstract, Sections 6 and 16.1), the deck notes and limitations slide, and the guide. Dev metrics may be slightly optimistic. |
| F2 | **Calibration pool shift.** The sel ECDF reference uses fit-only exemplars (mean 6.79 positive exemplars); dev uses fit + sel (6.96); val/test use all train (7.13–7.16). | minor | Quantified: KS ≤ 0.029 (exemplar), ≤ 0.049 (A9); eligible positive rates dev 0.445, val 0.416, test 0.451. Disclosed; not corrected (refitting on dev would leak). |
| F3 | **False claim** in the report and guide: the fusion was said to be "never worse on any reported metric"; its precision is lower than exemplar alone (0.598 vs 0.605). | claim error | **Corrected** in the report (Section 14.3) and guide. |
| F4 | **Bug:** single-pair inference with a sentence video that is not in the feature cache would fail, because exemplar scoring read the target's features from the cache. The batch path (used for submissions) was unaffected. | bug | **Fixed** in `scripts/predict.py` (fresh target features are injected); tested with an uncached copy. Submissions unchanged (check 12). |
| F5 | **Unverified attribution:** the baseline reference named an author ("Železný, T. et al.") that was never verified. | citation | **Corrected** to the repository owner handle `zeleznyt`. |
| F6 | **Extraction is not bit-reproducible** from raw video (MediaPipe VIDEO mode carries tracking state between a worker's videos). | minor | Quantified on 4 videos: pose differences of 0.004–0.009 of the frame width, hand-detection agreement 97–100%, same frame counts. Disclosed; cached-feature scoring is exactly reproducible. |
| F7 | **Same-source exclusion depends on file names.** A renamed copy of a training broadcast is not recognised, so its exemplars are no longer excluded (in the test, the decision flipped from 0 to 1). | design limit | Documented in the report (Section 17) and demo guide; the demo uses original names. |
| F8 | Fallback rows in pair dev are a biased subset (74% positive); A9 accuracy there is 0.490 (n = 155). | limitation | Already disclosed; restated. |
| F9 | Minor documentation fixes: MIL per-query bias term added to the report; the "chance = 0.50" figure label was hidden behind bars (moved to the legend); axis titles added to all deck charts. | cosmetic | Fixed. |

**No final metric changed.** All final predictions are byte-identical before and after the audit.

## 3. Equation-vs-code verification (technical report)

| Report item | Code | Verdict |
|---|---|---|
| d_E = ‖a − b‖/√D; d_C = 1 − cos | `matching.dist_matrix` | matches |
| SDTW recursion, free start/end, ÷T_q, fallback rowmin | `matching.subsequence_dtw`, `matching_torch.sdtw_from_dist` | matches (unit test: GPU = numpy within 2.5e-7) |
| Sliding window α ∈ {0.75, 1, 1.33}, L clipped to T_s | `matching.sliding_window` | matches |
| s-norm g = −½[z_Q + z_S], K = 50 | `run_baseline.py` | matches |
| exemplar sim = max over windows of −z; score = mean P − mean N; ≤ 8 + 8; W = 12, stride 4, cohort 64 | `exemplar.py`, `run_exemplar.py` | matches |
| ECDF F(x) = share of reference ≤ x; fused = (1 − w)F_A + wF_E | `ensemble.ECDF`, `ensemble.fuse` | matches |
| trimming rule y < y_sh + 1.6·w_sh, margin 2, min 3 frames | `preprocess.active_range` | matches |

## 4. Checks that could not be performed

- **Official validation/test performance:** labels are hidden; only Codabench can score the submissions (a user action).
- **Unbiased estimate free of design-time dev reuse (F1):** would need a fresh labelled set.
- **Localisation accuracy** of the returned SDTW interval: no timing labels exist.
- **Bit-exact re-extraction of all 9,329 videos:** not attempted (about 2.3 h of CPU; the 4-video check shows small, non-zero differences).
- **Rendering on other machines:** documents were checked with Microsoft PowerPoint/Word 16 on this machine only.
