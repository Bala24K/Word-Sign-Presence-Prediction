# Weekly Progress Report

**Project:** Word/Sign Presence Prediction in Indian Sign Language (WSLP 2026, Shared Task 3)
**Student:** [Student name] · **Registration no.:** [Registration number] · **Department:** [Department]
**Supervisor:** [Project supervisor] · **Institution:** [Institution]
**Reporting period:** [Reporting week] (work logged 7–10 November 2026)

---

## 1. Objective

Develop and evaluate a system that, given a short isolated query sign video and a longer continuous sentence video in Indian Sign Language (ISL), predicts whether the query sign is present in the sentence (`is_present` ∈ {0, 1}). The objective for this period was a complete, reproducible, leakage-aware experimental pipeline with measured baseline results, rather than a final optimized model.

## 2. Summary of work completed

| Area | Status |
|---|---|
| Dataset audit (train, validation, test), split and leakage analysis | Completed |
| Investigation of the official WSLP 2026 baseline | Completed |
| Landmark feature extraction for all unique videos | Completed: 9,329 / 9,329 videos, 0 failures |
| Training-free temporal matching baselines and ablations | Completed: 11 configurations on full features |
| Exemplar-based spotting method | Completed: 2 configurations |
| Learned models (query-video matcher, multiple-instance spotter) | Implemented and evaluated; below the baselines |
| Inference command-line tool and official-format CSV output | Completed and verified; predictions are provisional |
| Unit tests for alignment and metric functions | 6 tests passing |

Implementation is complete for the pipeline stages listed above. **Research performance remains modest** (Section 7), and the task is not solved.

## 3. Dataset preparation and analysis

- **Training annotations:** 25,432 rows (12,716 positive, 12,716 negative) over 1,410 query videos and 7,857 sentence videos. Forty rows are exact duplicates, which leaves 25,392 unique pairs; no duplicate pair has conflicting labels.
- **Validation and test:** 1,413 pairs each (validation: 576 queries, 1,258 sentences; test: 555 queries, 1,266 sentences). The CSVs contain only `sentence_id, query_id`, so **no ground-truth labels are available**. The test file contains one exact duplicate row, which is kept so that row order is preserved in submissions.
- **Overlap:** 99.6% of validation queries and 96.4% of validation sentences also occur in training (test: 99.7% and 96.0%), yet no validation pair repeats a training pair. Video files sharing an ID across splits are byte-identical (MD5), giving 9,329 unique videos.
- **Leakage finding:** a score computed only from the labels of a sentence's *other* training pairs, without any video, reaches accuracy 0.780 and ROC-AUC 0.861 on held-out pairs. This is an artifact of annotation construction. It is excluded from all methods and is **not** a model result.

## 4. Methodology implemented

1. **Frame sampling:** about 15 fps (queries are recorded at about 25 fps, sentences at 30 fps).
2. **Landmarks:** MediaPipe Holistic Landmarker (mediapipe 1.2.2, Tasks API): 33 pose and 2 × 21 hand landmarks per frame.
3. **Preprocessing:** idle-frame trimming of query videos; linear interpolation of missing landmarks; body-frame normalization (origin at the shoulder midpoint, unit equal to shoulder width); wrist-relative hand shape scaled by wrist-to-middle-knuckle length.
4. **Representation:** 100 values per frame (14 body + 42 + 42 hand-shape + 2 hand-visibility flags). Each video becomes a sequence of length T × 100.
5. **Evaluation:** held-out folds of the training set (fit 70% / selection 10% / development 20%, assigned by stable hashing) under two protocols:
   - **qgroup:** split by query, so development queries are unseen;
   - **pair:** split by pair, which mirrors the official design.

   Thresholds are fitted on non-development folds only.

## 5. Algorithms investigated

- Global pooled matching (no temporal information)
- Sliding-window matching with linear time-stretching (×0.75, ×1, ×1.33)
- Subsequence Dynamic Time Warping (SDTW) with free start and end on the sentence axis, slope-constrained steps and length normalization; Euclidean and cosine frame distances
- Cohort score normalization (s-norm: z-normalization against 50 random cohort videos on both the query and sentence side)
- Exemplar-based spotting: comparison of the target sentence with other training sentences labelled for the same query, optionally excluding clips from the same source broadcast
- Learned models: a shared temporal-CNN matcher with a similarity-matrix CNN head (394,050 parameters) and a multiple-instance keyword spotter (768,781 parameters)

## 6. Experimental results

All values are measured on development folds; see `reports/results_table.md` and `reports/experiments/<name>/metrics.json`.

**qgroup protocol (unseen queries, n = 4,239)**

| Method | Accuracy | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Majority class / random | 0.494 / 0.501 | — | 0.500 | — |
| A1 global pooled | 0.511 | 0.450 | 0.522 | 0.531 |
| A2 sliding window | 0.527 | 0.510 | 0.542 | 0.556 |
| A3 SDTW (Euclidean) | 0.531 | 0.534 | 0.541 | 0.553 |
| A7 SDTW (cosine) | 0.548 | 0.547 | 0.570 | 0.569 |
| **A9 SDTW (cosine) + s-norm** | **0.550** | 0.514 | **0.582** | 0.577 |
| L1 learned matcher | 0.510 | 0.536 | 0.514 | 0.514 |
| L3 MIL spotter | 0.534 | 0.576 | 0.529 | 0.522 |

**pair protocol (official-like, n = 5,034)**

| Method | Accuracy | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| A9p SDTW (cosine) + s-norm | 0.544 | 0.461 | 0.572 | 0.580 |
| B1 exemplar spotting | 0.564 | 0.537 | 0.590 | 0.595 |
| **B2 exemplar, same-source excluded** | **0.570** | 0.507 | **0.598** | 0.598 |
| L2 MIL spotter | 0.527 | 0.546 | 0.535 | 0.524 |

*Preliminary:* an untuned equal-weight rank average of A9p and B2 gives ROC-AUC 0.612 on the pair development fold (`reports/ensemble_probe.json`). No threshold has been fitted, so no accuracy is claimed.

**Ablations** (SDTW, qgroup, ROC-AUC): normalized vs raw coordinates 0.541 vs 0.517; query trimming vs none 0.541 vs 0.531; cosine vs Euclidean 0.570 vs 0.541; s-norm 0.541 → 0.570 (Euclidean) and 0.570 → 0.582 (cosine).

Results from the two protocols are not directly comparable.

## 7. Challenges and observations

- **Cross-domain gap:** query videos are studio recordings of isolated, dictionary-style signs, while sentence videos are fast continuous news signing by different signers.
- **Landmark quality:** hands are detected in 32% (left) and 46% (right) of query-video frames, compared with 93% and 92% for sentence videos. An upper-body crop raised any-hand detection only from 0.56 to 0.61 in a 20-video probe.
- **Learned models:** both pass a small overfitting check (95–100% on 64 pairs) but underfit the full data (training loss 0.693 → 0.680) and remain below the training-free methods.
- Labels appear to be derived from the English translation, so a word may be present in the text without a matching visual sign.

## 8. Current limitations

- The best development accuracy is 0.550 (qgroup) and 0.570 (pair), only modestly above chance.
- No labelled validation or test data: all metrics are internal estimates.
- Submission files are provisional (A9 predictions); the ensemble is not yet calibrated.
- The official baseline was not reproduced (no released checkpoints; it requires text supervision absent from the WPP data).

## 9. Planned work for next week

1. Calibrate the A9 + B2 ensemble (weights and threshold on training folds), then evaluate it once on the development fold.
2. Investigate query hand-landmark quality and improved hand and pose features.
3. Refine temporal matching (feature weighting, window parameters).
4. Generate final official-format predictions and integrate the chosen method into the inference tool.
5. Draft the technical report.

## 10. Deliverables and artifact references

| Artifact | Location |
|---|---|
| Presentation (11 slides, with speaker notes) | `reports/WSLP_Weekly_Progress_Presentation.pptx` |
| Study and presentation guide | `reports/PROJECT_STUDY_AND_PRESENTATION_GUIDE.docx` / `.md` |
| Dataset, split and leakage reports | `reports/dataset_audit.md`, `reports/split_leakage_report.md`, `reports/feature_verification.md` |
| Official baseline investigation | `reports/baseline_investigation.md` |
| Results table and per-experiment configurations and metrics | `reports/results_table.md`, `reports/experiments/` |
| Figures (reproducible) | `reports/figures/presentation/` (generated by `scripts/make_report_figures.py`) |
| Source code | `src/wpp/`, `scripts/`, `tests/` |
| Provisional submissions | `outputs/submission_{val,test}_A9_PROVISIONAL.csv` |

**Sources:** WSLP 2026 task page (exploration-lab.github.io/WSLP-2026); Exploration-Lab/WSLP dataset (Hugging Face, CC BY-NC-ND 4.0); official baseline repository zeleznyt/T5_for_SLT, branch WSLP2026; MediaPipe Holistic Landmarker (Google).
