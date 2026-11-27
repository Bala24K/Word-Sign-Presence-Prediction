# Word/Sign Presence Prediction in Indian Sign Language: A Leakage-Aware Temporal Matching and Exemplar Fusion System for WSLP 2026 Task 3

**Technical Report — Final-Year B.Tech CSE Project**

[Student name] · [Registration number] · [Department], [Institution] · Supervisor: [Project supervisor] · November 2026

> **Evaluation notice.** The official validation and test labels of WSLP 2026 Task 3 are hidden. Every metric in this report is measured on held-out folds of the labelled training data, under the protocols defined in Section 6. No result here is an official leaderboard score.

---

# Abstract

Word/Sign Presence Prediction (WPP) asks whether a short, isolated query sign occurs in a longer video of continuous Indian Sign Language (ISL) signing. We present a complete, reproducible system for the WSLP 2026 Task 3 data, built on MediaPipe Holistic landmarks (9,329 of 9,329 unique videos processed) and 100-dimensional, body-normalised pose and hand-shape features.

We study training-free temporal matching:
- global pooling, sliding windows and subsequence dynamic time warping (SDTW) with slope constraints;
- cosine frame distance;
- cohort score normalisation (s-norm).

We also propose an exemplar-based spotting method that compares the target sentence with other training sentences labelled for the same query. Because the official labels are hidden, we evaluate under two leakage-aware protocols on the training data: *qgroup* (unseen queries) and *pair* (new pairings of known videos, mirroring the official design).

Results:
- For unseen queries, SDTW with cosine distance and s-norm (A9) reaches accuracy 0.550 and ROC-AUC 0.582 (n = 4,239).
- In the official-like pair setting, a calibrated fusion of A9 and exemplar spotting, with all weights and thresholds chosen on a selection fold only, reaches accuracy 0.589 and ROC-AUC 0.623 on the 4,879 exemplar-eligible development pairs.
- On all 5,034 pairs, with an A9 fallback for queries without training exemplars, accuracy is 0.586.
- The fusion's ROC-AUC gain over exemplar spotting alone is statistically reliable (+0.013, 95% bootstrap CI [0.008, 0.018]). Its accuracy gain is not (+0.008, CI [−0.001, 0.017]).

Two learned models, a Siamese-style matcher and a multiple-instance spotter, underfit and stay below the training-free methods. We also document an annotation-construction artifact that predicts held-out labels with 0.780 accuracy using no video at all; it is excluded from all methods. Absolute performance remains modest, dev results may be slightly optimistic because some earlier design choices were informed by dev, and we identify the domain gap and poor hand detection on query videos as the main bottlenecks.

---

# 1. Introduction and motivation

Sign languages are complete visual languages. Automatic sign language processing can support search, indexing and accessibility for Deaf communities, but it is harder than speech processing: signs are articulated by two hands, the body and the face simultaneously; they blend into one another in continuous signing (*coarticulation*); and labelled data for languages such as ISL are scarce.

WPP is a practical sub-problem. Given a dictionary-style example of a sign and a sentence video, decide whether the sign is used. A working WPP system would enable query-by-example video search ("find news clips that sign *election*"), without requiring a full sign-to-text translation model.

This project set out to build, for the WSLP 2026 Task 3 data, a system that is (i) fully reproducible, (ii) evaluated without leakage despite hidden official labels, and (iii) honest about what works and what does not. Our contributions are:

1. a dataset and leakage audit, including the identification of an annotation-construction artifact;
2. a resumable landmark-extraction pipeline and a normalised 100-dimensional feature representation;
3. a GPU-batched subsequence-DTW matching suite with cohort score normalisation and controlled ablations;
4. an exemplar-based spotting method and its calibrated fusion with temporal matching, including an explicit fallback for queries without training exemplars;
5. a negative result for two learned architectures, and reproducible, validated official-format predictions.

# 2. Problem formulation

Let a query video be represented as a sequence Q = (q₁, …, q_{T_q}) and a sentence video as S = (s₁, …, s_{T_s}), where each qᵢ, sⱼ ∈ ℝᴰ is a per-frame feature vector (D = 100) and typically T_q < T_s. The task is to learn or construct a function

f(Q, S) → ŷ ∈ {0, 1},

where y = 1 if the sign shown in Q occurs somewhere in S. Our systems compute a real-valued presence score g(Q, S) and predict ŷ = 1 if g(Q, S) ≥ τ, with τ chosen on training data. Optionally, the matching also returns an interval [a, b] of sentence frames where the best match occurs.

WPP differs from isolated sign recognition (ISLR), which maps one clip to one label from a closed vocabulary, and from sign language translation (SLT), which maps a sentence video to text. In WPP the position, duration and speed of the sign inside S are unknown, the query and sentence are signed by different people in different recording conditions, and the decision is pairwise.

# 3. Related work and the official baseline

**Sign spotting.** Prior work on spotting signs in continuous video, for example in British Sign Language, uses learned video embeddings with weak supervision from subtitles (Momeni et al., 2020 [13]; Varol et al., 2021 [14]). Our setting is smaller (25k labelled pairs, no subtitles), so we focus on landmark representations and alignment.

**Dynamic time warping.** DTW aligns two sequences by dynamic programming, and slope constraints restrict degenerate warpings (Sakoe and Chiba, 1978 [7]). *Subsequence* DTW relaxes the boundary conditions so that a short query can match any segment of a long sequence (Müller, 2007 [8]).

**Score normalisation.** z-norm and t-norm normalise verification scores by impostor statistics for the model side and the test side respectively (Auckenthaler et al., 2000 [9]). We use their average (s-norm).

**Learned matching.** Siamese networks share one encoder between two inputs (Bromley et al., 1993 [10]). Multiple-instance learning (MIL) learns from labels attached to bags of instances (Dietterich et al., 1997 [11]).

**Official WSLP 2026 baseline [3].** The organisers' baseline (repository `zeleznyt/T5_for_SLT`, branch `WSLP2026`, file `WSLP2026_BASELINE.md`) uses pose keypoints from the JSALT2024 pose-estimation pipeline [4]: MediaPipe 0.10.11 hand, pose and face landmarkers with a YOLO person crop. It trains two T5-style models: an SLT model on sentence clips (about 6 epochs on about 10% of SLT data) and an ISLR model on query clips (about 10 epochs). A pair is predicted present if the normalised predicted query word is a **substring** of the predicted translation. No checkpoints or baseline metrics are published, and the approach requires text supervision that the WPP CSVs do not contain. **We therefore did not reproduce it, and none of our numbers is a reproduction of it.** Our pipeline shares only the general idea of MediaPipe landmarks.

# 4. Dataset description and audit

The WSLP 2026 WPP data [2] (Hugging Face `Exploration-Lab/WSLP`, folder `Shared_task_WPP`, licence CC BY-NC-ND 4.0) contain the following, as audited by our scripts (`reports/dataset_audit.md`, `reports/split_leakage_report.md`):

| Split | Rows | Unique sentences | Unique queries | Labels |
|---|---|---|---|---|
| Train | 25,432 (25,392 after removing 40 exact duplicates) | 7,857 | 1,410 | yes: 12,716 positive / 12,716 negative |
| Validation | 1,413 | 1,258 | 576 | **hidden** |
| Test | 1,413 (one exact duplicate row) | 1,266 | 555 | **hidden** |

- Videos are 300 × 300 pixels. Query videos run at about 25 fps and sentence videos at 30 fps.
- Video files sharing an ID across splits are byte-identical (MD5), giving **9,329 unique videos** (1,419 queries, 7,910 sentences).
- 99.6% of validation queries and 96.4% of validation sentences also occur in training (test: 99.7% and 96.0%), but **no validation pair repeats a training pair**. The official sets are therefore new pairings of mostly familiar videos.
- Each query appears in about 18 training pairs on average, and each sentence in about 3.2. Labels belong to pairs, not videos.

# 5. Data leakage analysis

Pairs that share videos are not independent. We identified three leakage risks:

1. **Duplicate rows.** 40 duplicates, removed before any split, with no conflicting labels.
2. **Video reuse across folds.** A learned model can memorise a query video seen in training; this is handled by the qgroup protocol (Section 6).
3. **Annotation-structure artifact.** Most sentences carry roughly balanced positive and negative queries. A score computed only from the labels of a sentence's *other* training pairs, *without any video*, predicts held-out labels with **accuracy 0.780 and ROC-AUC 0.861** (pair protocol, n = 5,034). This is a property of dataset construction, not of sign recognition. **It is excluded from every method in this report and is not model performance.** All our scorers use video features only. The exemplar method uses labels of *other sentences for the same query*, never other labels of the target sentence.

# 6. Evaluation protocols

Labelled training pairs are split into **fit** (70%), **sel** (10%) and **dev** (20%) by a stable MD5 hash of a grouping key (`src/wpp/splits.py`), so folds never depend on row order:

| Protocol | Hash key | Dev queries seen in fit | Dev sentences seen in fit | Question answered |
|---|---|---|---|---|
| qgroup | query_id | 0% | 86.8% | generalisation to new signs |
| pair | (sentence_id, query_id) | 98.7% | 86.8% | new pairings of known videos (official-like) |

![Evaluation protocols](figures/presentation/fig_protocols.png)

**Rules.**
- Thresholds of training-free methods are fitted on fit + sel.
- Everything chosen for the exemplar method and the final fusion (variant, weight, thresholds) is chosen on sel only.
- Learned models use sel for early stopping.
- **For the final system, dev is used once, for reporting.** Earlier design choices (A-series configuration, same-source exclusion) were partly informed by dev results; see Section 16.1.

Results from the two protocols are not comparable with each other. Metrics: accuracy, precision, recall, F1, macro-F1, ROC-AUC, PR-AUC (average precision) and confusion matrices. Statistical uncertainty is estimated with a paired bootstrap (1,000 resamples [15]).

# 7. System architecture

```
raw video ─► decode, sample ~15 fps ─► MediaPipe Holistic ─► normalise / featurise (T × 100)
                                                                   │
            ┌──────────────────────────────────────────────────────┤
            ▼                                                      ▼
   A9: subsequence DTW (cosine) + s-norm               exemplar spotting (training sentences of the query)
            └──────────────► calibrated fusion (ECDF, w = 0.75) ◄──┘
                                       │
          query has ≥ 1 positive exemplar?  yes ─► fused score ≥ τ_f      no ─► A9 score ≥ τ_A9
```

Implementation: `src/wpp/` (data, extraction, preprocessing, matching, exemplars, ensemble, metrics, splits) and `scripts/` (experiment runners, final-system calibration, inference CLI). Extraction runs on CPU; matching runs on an NVIDIA RTX 4060 Laptop GPU (8 GB) with PyTorch 2.11.

# 8. MediaPipe landmark extraction

We use the MediaPipe **Holistic Landmarker** [6] (mediapipe 1.2.2 Tasks API, VIDEO mode, model `holistic_landmarker.task`). Frames are subsampled to about 15 fps (step = source fps / 15). For each kept frame we store 33 pose landmarks (x, y, z, visibility), 21 left-hand and 21 right-hand landmarks (x, y, z) and a 27-point face subset, with NaN where a part is not detected.

Extraction is resumable: one compressed file per unique video is written atomically, valid caches are skipped, and failures are logged to a JSONL manifest. With 8 worker processes on 16 logical CPU cores, all **9,329 videos were processed with 0 failures** (phase 1: 57 min; phase 2: 81 min).

Hands are detected in 93% and 92% of sentence frames, but only **32% (left) and 46% (right) of query frames**, because queries are wide full-body shots in which the hands are small.

![Hand detection rates](figures/presentation/fig_hand_detection.png)

# 9. Feature engineering and mathematical formulation

For frame t, let pₜ,ₖ ∈ ℝ² be pose landmark k and hₜ,ₖ^{(L)}, hₜ,ₖ^{(R)} ∈ ℝ² the hand landmarks (x, y only; monocular z is noisy). The preprocessing (`src/wpp/preprocess.py`) applies, in order:

1. **Idle-frame trimming (queries only).** Keep frames where at least one hand is detected and its wrist lies above y_sh + 1.6·w_sh (shoulder height plus 1.6 shoulder widths, in image coordinates), plus a 2-frame margin; no trimming if fewer than 3 frames qualify. Median query length falls from 57 to 34 frames.
2. **Interpolation.** Missing coordinates are linearly interpolated in time; leading and trailing gaps are held at the nearest value; a never-detected hand becomes zeros.
3. **Body frame.** With shoulder midpoint cₜ = (pₜ,₁₁ + pₜ,₁₂)/2 and scale σ = median over t of ‖pₜ,₁₁ − pₜ,₁₂‖, the 7 body points (nose, shoulders, elbows, wrists) become b̃ₜ,ₖ = (pₜ,ₖ − cₜ)/σ, giving 14 values.
4. **Hand shape.** For each hand, h̃ₜ,ₖ = (hₜ,ₖ − hₜ,₀)/ρ, where hₜ,₀ is the wrist and ρ = median over t of ‖hₜ,₉ − hₜ,₀‖ (wrist to middle-finger knuckle), giving 2 × 42 values.
5. **Visibility flags.** One binary value per hand indicating detection in frame t (before interpolation).

The resulting xₜ ∈ ℝ¹⁰⁰ is standardised per dimension, x′ₜ,d = (xₜ,d − μ_d)/σ_d, with μ, σ estimated from 300 training sentence videos (no labels).

![Real MediaPipe output and feature layout](figures/presentation/fig_landmarks.png)

![Feature vector layout](figures/presentation/fig_feature_vector.png)

# 10. Temporal matching algorithms

**Frame distances.** Euclidean d_E(a, b) = ‖a − b‖₂ / √D. Cosine d_C(a, b) = 1 − a·b / (‖a‖ ‖b‖).

**Global pooling (A1).** d(Q̄, S̄) on the time-averaged vectors. This discards all temporal structure.

**Sliding window (A2).** The query is linearly resampled to L = round(α·T_q), with α ∈ {0.75, 1, 1.33}. The window cost is c(j) = (1/L) Σᵢ d(q̃ᵢ, s_{j+i}), and the score is min over α and j of c(j).

**Subsequence DTW (A3–A9).** With frame-distance matrix Dᵢⱼ = d(qᵢ, sⱼ), the cumulative cost is:

- C(0, j) = D₀ⱼ (free start);
- C(i, j) = min{ C(i−1, j−1) + Dᵢⱼ,  C(i−1, j−2) + ½(Dᵢ,ⱼ₋₁ + Dᵢⱼ),  C(i−2, j−1) + Dᵢ₋₁,ⱼ + Dᵢⱼ };
- cost = min over j of C(T_q−1, j) / T_q (free end, normalised by query length).

The three steps restrict the local slope to [½, 2], in the spirit of Sakoe–Chiba constraints [7]. The weights keep about one distance unit per query frame. The start column of the optimal path is propagated, so the matched interval is returned. If the sentence is too short for the constraint, the cost falls back to (1/T_q) Σᵢ minⱼ Dᵢⱼ.

The recursion is vectorised over j and batched over pairs on the GPU (`matching_torch.py`). It agrees with the numpy reference to within 2.5 × 10⁻⁷ (unit test), at about 1–2 ms per pair.

![Subsequence DTW on a synthetic example](figures/presentation/fig_sdtw.png)

**Cohort score normalisation (A8, A9).** For a pair with raw cost c:
- the query is matched against K = 50 random cohort sentences, giving (μ_Q, σ_Q);
- the sentence is matched against 50 random cohort queries, giving (μ_S, σ_S).

The presence score is

g(Q, S) = −½ [ (c − μ_Q)/σ_Q + (c − μ_S)/σ_S ].

Cohorts are drawn from unlabelled videos.

# 11. Exemplar-based spotting

**Motivation.** The query (studio, dictionary signer) and the sentence (news broadcast) differ in signer, framing and hand visibility. The training set, however, contains other *news* sentences labelled for the same query.

**Method** (`src/wpp/exemplar.py`, `scripts/run_exemplar.py`). For target pair (S, q):

1. Collect positive exemplars P(q) and negative exemplars N(q) from training sentences labelled for q. Exclude S itself and every clip from the same source broadcast as S (*same-source exclusion*). Keep at most 8 of each, sampled with a generator seeded by the pair IDs, so a pair's exemplars do not depend on evaluation order.
2. Cut each exemplar E into windows w of W = 12 frames with stride 4.
3. For each window, compute its SDTW cost c(w, S) inside the target and z-normalise it with the window's mean and standard deviation over 64 cohort sentences: z(w, S) = (c(w, S) − μ_w)/σ_w.
4. sim(E, S) = max over windows of −z(w, S).
5. g_ex(S, q) = mean over E ∈ P(q) of sim(E, S) − mean over E ∈ N(q) of sim(E, S).

Exemplars for dev pairs come from fit + sel labels; exemplars for sel pairs (used to set the threshold) come from fit only; val/test use all training labels. The method needs labelled sentences for the query and **cannot be applied to queries absent from training**.

# 12. Learned approaches

- **Learned matcher (L1).** A shared (Siamese-style) temporal encoder: two linear layers plus four residual dilated 1-D convolution blocks (kernel 5, dilations 1, 2, 4, 1; d = 128). It computes the cosine-similarity matrix between query and sentence frames, and a small 2-D CNN pools over the query axis and takes the max over time. 394,050 parameters.
- **MIL spotter (L2, L3).** A sentence-frame encoder and a query representation (a per-query embedding plus a pooled query-video encoding), with a log-sum-exp soft maximum over time (temperature 0.2), a learned scale and a per-query bias term. 768,781 parameters.

Training uses binary cross-entropy, AdamW [12] (learning rate 10⁻³, weight decay 10⁻²), a one-cycle schedule, batch 64, bf16 autocast, early stopping on sel ROC-AUC (patience 5) and augmentation (query time-scaling 0.8–1.25, left–right mirroring, Gaussian noise). Leakage assertions guarantee no shared pairs between folds, and no shared queries under qgroup.

Both models pass an overfitting check (100% and 95.3% accuracy on 64 pairs) but underfit the full data. For example, L1's training loss went from 0.6934 to 0.6800 in 9 epochs before early stopping.

# 13. Experimental setup

| Item | Setting |
|---|---|
| Hardware | Windows 11, RTX 4060 Laptop (8 GB), 16 GB RAM, 16 logical cores |
| Software | Python 3.13.2, mediapipe 1.2.2, PyTorch 2.11.0+cu128, NumPy 2.5.4, OpenCV 5.0 |
| Features | holistic_v1, 15 fps, 100-d, standardised |
| Seeds | fold hash salt `wpp2026`; experiment seed 0 |
| Artifacts | `reports/experiments/<name>/{config,metrics}.json`, `outputs/predictions/` |

# 14. Results

## 14.1 qgroup protocol (unseen queries, n = 4,239)

| Method | Acc | Precision | Recall | F1 | Macro-F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Majority / random | 0.494 / 0.501 | — | — | — | — | 0.500 | — |
| A1 global pooling | 0.511 | 0.522 | 0.396 | 0.450 | 0.505 | 0.522 | 0.531 |
| A2 sliding window | 0.527 | 0.536 | 0.487 | 0.510 | 0.527 | 0.542 | 0.556 |
| A3 SDTW (Euclidean) | 0.531 | 0.537 | 0.531 | 0.534 | 0.531 | 0.541 | 0.553 |
| A7 SDTW (cosine) | 0.548 | 0.555 | 0.541 | 0.547 | 0.548 | 0.570 | 0.569 |
| **A9 SDTW (cosine) + s-norm** | **0.550** | 0.567 | 0.469 | 0.514 | 0.548 | **0.582** | 0.577 |
| L1 learned matcher | 0.510 | 0.515 | 0.558 | 0.536 | 0.509 | 0.514 | 0.514 |
| L3 MIL spotter | 0.534 | 0.534 | 0.625 | 0.576 | 0.530 | 0.529 | 0.522 |

![qgroup results](figures/presentation/fig_results_qgroup.png)

With n = 4,239, the standard error of A9's AUC is about 0.009 (Hanley–McNeil [16]), so A9 is clearly above chance. The qgroup setting is also the evaluation of the final system's **fallback path**, since every dev query there is unseen.

## 14.2 pair protocol (official-like)

Full pair-dev (n = 5,034):

| Method | Acc | Precision | Recall | F1 | Macro-F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| A9p (A9 under pair) | 0.544 | 0.574 | 0.385 | 0.461 | 0.533 | 0.572 | 0.580 |
| B1 exemplar | 0.564 | 0.579 | 0.501 | 0.537 | 0.562 | 0.590 | 0.595 |
| B2 exemplar, same-source excluded | 0.570 | 0.603 | 0.437 | 0.507 | 0.563 | 0.598 | 0.598 |
| B3 = B2 with order-independent sampling | 0.572 | 0.605 | 0.439 | 0.509 | 0.565 | 0.598 | 0.595 |
| L2 MIL spotter | 0.527 | 0.531 | 0.563 | 0.546 | 0.526 | 0.535 | 0.524 |
| **Final policy (fusion + A9 fallback)** | **0.586** | 0.604 | 0.528 | 0.563 | 0.585 | n/a | n/a |

Note (n/a): the final policy combines two score scales (fused percentile and raw A9 score), so a single ranking metric over all pairs is not defined. ROC-AUC is reported on the eligible subset below.

**Fair comparison on the same exemplar-eligible subset** (≥ 1 positive exemplar; n = 4,879; 155 pairs excluded):

| Method (same 4,879 pairs) | Acc | Precision | Recall | F1 | Macro-F1 | ROC-AUC | PR-AUC | Pred. positive rate |
|---|---|---|---|---|---|---|---|---|
| A9p alone | 0.546 | 0.565 | 0.385 | 0.458 | 0.534 | 0.571 | 0.572 | 0.339 |
| Exemplar B3 alone | 0.581 | 0.605 | 0.458 | 0.521 | 0.574 | 0.610 | 0.595 | 0.377 |
| Fused, w = 0.5 (equal) | 0.575 | 0.638 | 0.341 | 0.444 | 0.550 | 0.619 | 0.621 | 0.266 |
| **Fused, w = 0.75 (selected on sel)** | **0.589** | 0.598 | 0.534 | **0.564** | **0.588** | **0.623** | **0.621** | 0.445 |

Confusion matrix of the selected fusion on the eligible subset: TP 1,297, FP 872, TN 1,577, FN 1,133. Under the full policy: TP 1,343, FP 882, TN 1,607, FN 1,202.

![Same-subset comparison](figures/presentation/fig_final_comparison.png)

## 14.3 Calibration of the fusion

Because A9p and exemplar scores live on different scales, each is mapped to [0, 1] by its empirical CDF on the sel fold: F_A(·) and F_E(·). The fused score is

g_fused = (1 − w) F_A(g_A9) + w F_E(g_ex),   with w ∈ {0, 0.25, 0.5, 0.75, 1}.

The exemplar variant, w and the threshold τ_f were all chosen on sel:

- **Exemplar variant:** Euclidean (B3) over cosine (B4): sel AUC on exemplar-eligible pairs 0.626 vs 0.618 (all sel pairs: 0.613 vs 0.605).
- **Weight:** w = 0.75 had the best sel AUC (0.632; w = 0.5: 0.617; w = 1: 0.626).
- **Threshold:** τ_f = 0.558 maximises sel accuracy.

The ECDF reference makes each pair's score independent of the batch it is scored in. A fixed policy routes pairs without a positive exemplar to A9 with its own threshold.

![Weight selection](figures/presentation/fig_weight_selection.png)

**Is the gain real?** A paired bootstrap on the 4,879 eligible dev pairs (1,000 resamples) gives:

| Comparison | Δ ROC-AUC (95% CI) | Δ Accuracy (95% CI) |
|---|---|---|
| Fused vs exemplar alone | +0.013 [+0.008, +0.018] | +0.008 [−0.001, +0.017] |
| Fused vs A9p alone | +0.052 [+0.033, +0.070] | +0.043 [+0.026, +0.060] |

The fusion reliably improves ranking. Its accuracy gain over exemplar spotting alone is small and not statistically significant at the 95% level. We adopt the fusion because it was selected on sel and improves accuracy, recall, F1, macro-F1, ROC-AUC and PR-AUC on the eligible dev pairs; its precision is slightly lower (0.598 vs 0.605), because it predicts positive more often (0.445 vs 0.377). We state this uncertainty explicitly. The earlier untuned equal-weight rank average (dev AUC 0.612, `reports/ensemble_probe.json`) is superseded by this calibrated version.

![ROC curves of the best methods](figures/presentation/fig_roc.png)

# 15. Ablation studies

All ablations use SDTW under qgroup (dev ROC-AUC, n = 4,239), changing one component at a time.

| Component | Without | With |
|---|---|---|
| Spatial normalisation (A4 raw → A3) | 0.517 | 0.541 |
| Query idle-frame trimming (A5 → A3) | 0.531 | 0.541 |
| Cosine instead of Euclidean (A3 → A7) | 0.541 | 0.570 |
| s-norm, Euclidean (A3 → A8) | 0.541 | 0.570 |
| s-norm, cosine (A7 → A9) | 0.570 | 0.582 |

![Ablations](figures/presentation/fig_ablation.png)

**Two final improvement attempts (both negative):**
1. **Cosine distance inside exemplar windows (B4).** Hypothesis: the A-series cosine gain transfers to exemplars. Selection-fold AUC 0.605 vs 0.613 for Euclidean (eligible sel pairs: 0.618 vs 0.626), so it was not adopted (dev 0.589 vs 0.598 confirms).
2. **Down-weighting hand features** (hand weight 0.5 and 0.25 on the cosine-SDTW configuration, qgroup). Hypothesis: unreliable query hands add noise. Calibration-fold AUC improved (0.554 → 0.560 → 0.564), but held-out dev AUC did not (0.570 → 0.570 → 0.567). The gain did not transfer, so it was not adopted.

**Learned vs training-free.** L1 (0.514) and L3 (0.529) are below A9 (0.582) under qgroup; L2 (0.535) is below A9p (0.572) and B3 (0.598) under pair.

![Learned vs training-free](figures/presentation/fig_learned_vs_baseline.png)

# 16. Error analysis and limitations

Stratified final-system accuracy on pair-dev (`reports/error_analysis.json`):

| Stratum | n | Accuracy | Fused ROC-AUC |
|---|---|---|---|
| 0 positive exemplars (A9 fallback) | 155 | 0.490 | — |
| 1–2 positive exemplars | 411 | 0.494 | 0.535 |
| 3–5 positive exemplars | 462 | 0.541 | 0.574 |
| 6–8 positive exemplars | 4,006 | 0.604 | 0.644 |
| Query any-hand detection < 40% | 1,185 | 0.567 | 0.593 |
| Query any-hand detection 40–70% | 3,639 | 0.594 | 0.632 |
| Query any-hand detection > 70% | 210 | 0.562 | 0.647 |

Observations:
1. **More exemplars help strongly.** Accuracy rises from 0.494 to 0.604 as the number of positive exemplars grows.
2. **Poor query hand detection lowers ranking quality** (AUC 0.593 vs 0.632–0.647).
3. **Misses dominate.** False-negative rate 0.472 vs false-positive rate 0.354.
4. **The fallback path is weak.** On the 155 pair-dev pairs without exemplars (an unusual subset: 74% positive), A9 reaches only 0.490 accuracy (AUC 0.597). For genuinely unseen queries, the qgroup estimate (0.550) is more representative, but predictions for such queries are the least reliable part of the system.

![Domain gap between query and sentence videos](figures/presentation/fig_domain_gap.png)

## 16.1 Threats to validity (independent audit)

An independent audit (`scripts/audit_final.py`, results in `reports/audit_checks.json` and `reports/FINAL_REPRODUCIBILITY_AUDIT.md`) found the following.

1. **Partial reuse of dev for design decisions (moderate).** Only the final calibration (exemplar variant, fusion weight, thresholds) was chosen strictly on sel. Earlier choices were made after inspecting dev results: the A-series configuration (cosine + s-norm), the switch from B1 to B2 (same-source exclusion, adopted mainly as a leakage safeguard) and the rejection of hand down-weighting. The qgroup and pair dev folds also overlap in pairs. The reported dev metrics may therefore be **slightly optimistic**; no untouched labelled set exists to quantify this.
2. **Calibration pool shift (minor).** Sel scores (the ECDF reference) use exemplars from fit only (mean 6.79 positive exemplars per eligible pair). Dev uses fit + sel (6.96) and val/test use all training labels (7.13–7.16). The resulting score distributions differ little from the reference: two-sample Kolmogorov–Smirnov statistics of at most 0.029 (exemplar) and 0.049 (A9). Predicted positive rates are consistent (dev 0.445, val 0.416, test 0.451 on eligible pairs).
3. **No label leakage through exemplar construction.** Reconstructing all 7,535 sel and dev exemplar sets found zero cases of the target sentence, a same-source clip, a dev label or a wrong-side label entering an exemplar set. The *number* of exemplars alone carries no label signal (AUC 0.501 for positives, 0.517 for negatives). On the 3,471 eligible pairs with full 8 + 8 exemplar sets, where counts are constant, the fused ROC-AUC is still 0.643. The signal comes from the video comparison.
4. **Metric reproduction.** All 18 reported dev results were recomputed from the saved prediction files with an independent implementation (pandas rank-based AUC, explicit confusion counts); all match exactly. All thresholds were re-derived from the folds they are documented to use.
5. **Extraction reproducibility.** Scoring from cached landmarks is exactly reproducible. Re-extracting landmarks from raw videos is not bit-identical (MediaPipe VIDEO mode carries tracking state across a worker's videos): pose coordinates differ by 0.004–0.009 of the frame width, and hand-detection decisions agree on 97–100% of frames (4 videos tested).

**Limitations.**
- The domain gap between studio queries and news sentences remains the main obstacle.
- Labels appear to be derived from English translations, so a word may be "present" without a matching visible sign.
- No labelled validation or test data, so all numbers are internal estimates.
- Landmarks discard facial expression and mouthing, and fine finger detail when hands are small.
- The matched interval returned by SDTW is not evaluated, because there are no timing labels.
- Absolute accuracy (0.55–0.59) is modest: WPP is not solved.

# 17. Final inference strategy

The final system is stored as `models/final_system.json`, which references:
- the A9 component `models/A9p_sdtw_cos_snorm_pair.baseline.json` (standardisation statistics, cohort IDs, threshold 0.5545);
- the exemplar component `models/B3_exemplar_det_euclid.exemplar.json` (standardisation, cohort, window parameters, seed).

It also stores the policy: ECDF references, w = 0.75, τ_f = 0.5578 and min_pos = 1.

`scripts/predict.py --csv {val,test} --bundle models/final_system.json` recomputes both component scores from cached features, applies the policy, validates the output format and writes the submission. Single-pair inference from raw videos is also supported; it re-extracts landmarks, which are close to, but not bit-identical with, the cached features (Section 16.1). The sentence file name is used as its ID for same-source exclusion, so renamed copies of a training broadcast are not recognised as such.

| Check | Validation | Test |
|---|---|---|
| Input / output rows | 1,413 / 1,413 | 1,413 / 1,413 |
| Predicted positive / negative | 591 / 822 | 636 / 777 |
| Ensemble / A9-fallback rows | 1,388 / 25 | 1,393 / 20 |
| Unseen-query rows (all routed to fallback) | 5 | 4 |
| Missing component scores | 0 | 0 |
| Exact duplicate rows kept | 0 | 1 |
| CLI re-run from scratch reproduces the file | yes (identical) | yes (identical) |

Final files: `outputs/submission_val_FINAL.csv` and `outputs/submission_test_FINAL.csv` (columns `sentence_id,query_id,is_present`, official row order). Per-row methods are recorded in `outputs/predictions/F1_final_system_{val,test}.csv`. The audit is in `reports/inference_audit.md`.

# 18. Conclusion and future work

We built a reproducible, leakage-aware WPP system for the WSLP 2026 ISL data.

- Temporal alignment with subsequence DTW, cosine distance and s-norm gives a consistent signal for unseen query signs (accuracy 0.550, AUC 0.582).
- In the official-like setting, fusing it with in-domain exemplar spotting gives the best result: accuracy 0.586 on all dev pairs, and AUC 0.623 on exemplar-eligible pairs. The ranking gain is statistically reliable; the accuracy gain over exemplars alone is not.
- Learned models trained from scratch did not help at this scale.
- We documented an annotation artifact that must not be mistaken for model performance.

Future work, in order of expected value:
1. Improve query hand landmarks (higher-resolution hand crops, alternative detectors).
2. Use pretrained sign-language representations to reduce the domain gap.
3. Build a stronger fallback for queries without training exemplars.
4. Evaluate localisation once timing annotations exist.
5. Obtain official leaderboard scores.

# References

1. WSLP 2026 Shared Task, Task 3: Word/Sign Presence Prediction. https://exploration-lab.github.io/WSLP-2026/task/ (accessed November 2026).
2. Exploration-Lab. *WSLP* dataset, folder `Shared_task_WPP`. Hugging Face. https://huggingface.co/datasets/Exploration-Lab/WSLP (licence CC BY-NC-ND 4.0).
3. GitHub repository *T5_for_SLT* (owner `zeleznyt`), branch `WSLP2026`, including `WSLP2026_BASELINE.md` (official WSLP 2026 starting kit). https://github.com/zeleznyt/T5_for_SLT/tree/WSLP2026
4. JSALT2024 *PoseEstimation* pipeline (referenced by [3]). https://github.com/JSALT2024/PoseEstimation
5. arXiv:2507.01532, pose-based sign language translation study cited by the README of [3] as using that codebase.
6. Google AI Edge. MediaPipe Holistic Landmarker documentation. https://ai.google.dev/edge/mediapipe/solutions/vision/holistic_landmarker
7. H. Sakoe and S. Chiba. Dynamic programming algorithm optimization for spoken word recognition. *IEEE Trans. Acoustics, Speech, and Signal Processing*, 26(1):43–49, 1978.
8. M. Müller. *Information Retrieval for Music and Motion*, Chapter 4 (Dynamic Time Warping). Springer, 2007.
9. R. Auckenthaler, M. Carey and H. Lloyd-Thomas. Score normalization for text-independent speaker verification systems. *Digital Signal Processing*, 10(1–3):42–54, 2000.
10. J. Bromley, I. Guyon, Y. LeCun, E. Säckinger and R. Shah. Signature verification using a "Siamese" time delay neural network. *NIPS*, 1993.
11. T. G. Dietterich, R. H. Lathrop and T. Lozano-Pérez. Solving the multiple instance problem with axis-parallel rectangles. *Artificial Intelligence*, 89(1–2):31–71, 1997.
12. I. Loshchilov and F. Hutter. Decoupled weight decay regularization. *ICLR*, 2019.
13. L. Momeni, G. Varol, S. Albanie, T. Afouras and A. Zisserman. Watch, read and lookup: learning to spot signs from multiple supervisors. *ACCV*, 2020.
14. G. Varol, L. Momeni, S. Albanie, T. Afouras and A. Zisserman. Read and attend: temporal localisation in sign language videos. *CVPR*, 2021.
15. B. Efron and R. J. Tibshirani. *An Introduction to the Bootstrap*. Chapman & Hall, 1993.
16. J. A. Hanley and B. J. McNeil. The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1):29–36, 1982.

# Appendix A — Reproducing the results

```
python tests/test_matching.py && python tests/test_final.py               # 14 unit tests
python scripts/run_baseline.py --name A9_sdtw_cos_snorm --method sdtw --metric cosine --norm snorm --cohort 50
python scripts/run_baseline.py --name A9p_sdtw_cos_snorm_pair --method sdtw --metric cosine --norm snorm --cohort 50 --protocol pair
python scripts/run_exemplar.py --name B3_exemplar_det_euclid --protocol pair --exclude-same-source --pair-seeded
python scripts/final_system.py --exemplar-runs B3_exemplar_det_euclid B4_exemplar_det_cosine
python scripts/predict.py --csv test --bundle models/final_system.json --out outputs/verify_submission_test_FINAL.csv
```
