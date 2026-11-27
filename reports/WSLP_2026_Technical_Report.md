# Word/Sign Presence Prediction in Indian Sign Language: From Leakage-Aware Temporal Matching to a Contrastive Siamese Pose Spotter for WSLP 2026 Task 3

**Technical Report — Final-Year B.Tech CSE Project (second edition, 19 November 2026)**

[Student name] · [Registration number] · [Department], [Institution] · Supervisor: [Project supervisor] · November 2026

> **Evaluation notice.** The official validation and test labels of WSLP 2026 Task 3 are hidden, and the evaluation portal appears closed. Every metric in this report is measured on held-out folds of the labelled training data, under the protocols of Section 6. No result here is an official leaderboard score. "Fold 0" refers to the original pair split (5,034 dev pairs); "OOF" refers to 5-fold out-of-fold validation over all 25,392 labelled pairs.

> **Edition note.** The first edition (10 November 2026) described a training-free system (subsequence DTW + exemplar fusion) as final and concluded that learned models fail because the input is too weak. That conclusion was wrong: the missing ingredient was the training objective. This edition presents the contrastive spotter as the leading approach and keeps the training-free system as the documented baseline (Sections 10–12, labelled historical). The first edition is archived in `reports/archive/pre_docs_upgrade_2026-11-19/`.

---

# Abstract

Word/Sign Presence Prediction (WPP) asks whether a short, isolated query sign occurs in a longer video of continuous Indian Sign Language (ISL) signing. We present a reproducible system for the WSLP 2026 Task 3 data built on MediaPipe Holistic landmarks (9,329 of 9,329 unique videos) and 100-dimensional body-normalised pose and hand-shape features.

We first developed a training-free baseline: subsequence dynamic time warping (SDTW) with cosine distance and cohort score normalisation (A9), and an exemplar method that compares the target sentence with other training sentences labelled for the query, fused on calibrated percentiles. It reaches accuracy 0.586 on the official-like pair protocol (fold 0) and 0.591 in 5-fold out-of-fold validation. Our first neural models, trained with binary cross-entropy (BCE) only, stayed at chance.

Following a WSLP 2026 system paper, we re-implemented a Siamese pose encoder (4-layer Transformer, 3.95M parameters) trained with BCE plus a multiple-instance contrastive loss (MIL-NCE). In a controlled ablation, the same model without MIL-NCE stays at chance (dev AUC 0.501) while with it dev AUC reaches 0.72. Reading the decision from the embedding similarity at the best-matching moment, adding mirror and handedness test-time views, training for 40 epochs, averaging independently trained models and fusing with learned-space exemplars gives:

- **5-fold OOF (2 models): accuracy 0.715, macro-F1 0.715, ROC-AUC 0.803**, versus 0.591 for the training-free recipe (Δ +0.123, 95% CI [0.093, 0.155] resampling whole queries); the candidate wins in all five folds and the selection fold chooses the same fusion weights in every fold;
- fold 0 with four models: accuracy 0.719, ROC-AUC 0.807 (not yet confirmed by 5-fold validation);
- on a split holding out whole news broadcasts a single model reaches 0.669 (A9: 0.542), and on unseen query signs 0.611 (A9: 0.550).

Training is bit-identically reproducible on our hardware. We also report five rejected improvements, including a stacking model whose apparent gain came mostly from memorising recurring videos, and we document an annotation artefact (0.780 accuracy with no video) that no method uses. A final candidate retrains the validated recipe on all labelled pairs; its effect cannot be measured internally.

---

# 1. Introduction and motivation

Sign languages are complete visual languages. Automatic sign language processing can support search, indexing and accessibility for Deaf communities, but it is harder than speech processing: signs are articulated by two hands, the body and the face simultaneously; they blend into one another in continuous signing (*coarticulation*); and labelled data for languages such as ISL are scarce.

WPP is a practical sub-problem. Given a dictionary-style example of a sign and a sentence video, decide whether the sign is used. A working WPP system would enable query-by-example video search ("find news clips that sign *election*") without a full sign-to-text translation model.

This project set out to build, for the WSLP 2026 Task 3 data, a system that is (i) fully reproducible, (ii) evaluated without leakage despite hidden official labels, and (iii) honest about what works and what does not. Our contributions are:

1. a dataset and leakage audit, including the identification of an annotation-construction artefact;
2. a resumable landmark-extraction pipeline and a normalised 100-dimensional feature representation;
3. a training-free baseline: a GPU-batched subsequence-DTW suite with cohort score normalisation and ablations, exemplar spotting and calibrated fusion;
4. an independent implementation of a contrastive (MIL-NCE) Siamese pose spotter, a controlled demonstration that BCE-only training fails at chance while MIL-NCE succeeds, and test-time handedness views, seed ensembling and learned-space exemplars;
5. leakage-aware evaluation: pair, query-grouped and broadcast-held-out protocols, 5-fold out-of-fold validation over all labelled pairs, and a diagnosis of a video-fingerprint shortcut in learned score combination;
6. bit-identical reproducibility and validated official-format predictions, including an audited all-data retrain.

# 2. Problem formulation

Let a query video be represented as a sequence Q = (q₁, …, q_{T_q}) and a sentence video as S = (s₁, …, s_{T_s}), where each qᵢ, sⱼ ∈ ℝᴰ is a per-frame feature vector (D = 100) and typically T_q < T_s. The task is to construct a function

f(Q, S) → ŷ ∈ {0, 1},

where y = 1 if the sign shown in Q occurs somewhere in S. Our systems compute a real-valued presence score g(Q, S) and predict ŷ = 1 if g(Q, S) ≥ τ, with τ chosen on training data.

WPP differs from isolated sign recognition (ISLR), which maps one clip to one label from a closed vocabulary, and from sign language translation (SLT), which maps a sentence video to text. In WPP the position, duration and speed of the sign inside S are unknown, the query and sentence are signed by different people in different recording conditions, and the decision is pairwise.

# 3. Related work and the official baseline

**Sign spotting.** Prior work on spotting signs in continuous video, for example in British Sign Language, uses learned video embeddings with weak supervision from subtitles and dictionaries (Momeni et al., 2020 [13]; Varol et al., 2021 [14]). Momeni et al.'s idea of locating a dictionary sign in continuous signing and searching with that instance motivates our learned-space exemplars (Section 13.6).

**Dynamic time warping.** DTW aligns two sequences by dynamic programming, and slope constraints restrict degenerate warpings (Sakoe and Chiba, 1978 [7]). *Subsequence* DTW relaxes the boundary conditions so that a short query can match any segment of a long sequence (Müller, 2007 [8]).

**Score normalisation.** z-norm and t-norm normalise verification scores by impostor statistics (Auckenthaler et al., 2000 [9]). We use their average (s-norm).

**Learned matching.** Siamese networks share one encoder between two inputs (Bromley et al., 1993 [10]). Multiple-instance learning (MIL) learns from labels attached to bags of instances (Dietterich et al., 1997 [11]). Transformers model sequences with self-attention (Vaswani et al., 2017 [17]). MIL-NCE (Miech et al., 2020 [18]) is a contrastive objective for weakly aligned video, in which the positive similarity is taken over a bag of candidate positions.

**WSLP 2026 Task 3 systems.** Apurbo, Ali and Hasan [19] describe a Siamese pose encoder (MediaPipe after a YOLOv8-pose crop; 4-layer Transformer, d = 256, 2.86M parameters) with an explicit frame-to-frame cosine similarity map and multi-scale MIL pooling, trained with BCE + 0.3 × MIL-NCE. They report 72.69% accuracy (71.95 macro-F1) on the official blind test, 72.37% in pair-level cross-validation, and an ablation in which the model without MIL-NCE is at chance (accuracy 50.9%, AUC 0.51). No code was released. The shared-task findings paper [20] lists the official leaderboard; we do not compare our internal numbers with it.

**Official WSLP 2026 baseline [3].** The organisers' baseline (repository `zeleznyt/T5_for_SLT`, branch `WSLP2026`, file `WSLP2026_BASELINE.md`) uses pose keypoints from the JSALT2024 pose-estimation pipeline [4]: MediaPipe 0.10.11 hand, pose and face landmarkers with a YOLO person crop. It trains two T5-style models: an SLT model on sentence clips (about 6 epochs on about 10% of SLT data) and an ISLR model on query clips (about 10 epochs). A pair is predicted present if the normalised predicted query word is a **substring** of the predicted translation. No checkpoints or baseline metrics are published, and the approach requires text supervision that the WPP CSVs do not contain. **We therefore did not reproduce it, and none of our numbers is a reproduction of it.**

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

Pairs that share videos are not independent. We identified four leakage risks:

1. **Duplicate rows.** 40 duplicates, removed before any split, with no conflicting labels.
2. **Video reuse across folds.** A learned model can memorise a query or sentence video seen in training; quantified with the qgroup and source protocols (Section 6).
3. **Annotation-structure artefact.** Most sentences carry roughly balanced positive and negative queries. A score computed only from the labels of a sentence's *other* training pairs, *without any video*, predicts held-out labels with **accuracy 0.780 and ROC-AUC 0.861** (pair protocol, n = 5,034). This is a property of dataset construction, not of sign recognition. **It is excluded from every method and is not model performance.** All scorers use video features only; exemplar methods use labels of *other sentences for the same query*, never other labels of the target sentence.
4. **Video fingerprints in learned score combination.** A stacking model given video-level features (length, hand-detection rate) learned the label priors of recurring videos from other folds (Section 16.3). With recurring videos, any learned decision layer must be validated on video-disjoint splits.

# 6. Evaluation protocols

Labelled training pairs are split into **fit** (70%), **sel** (10%) and **dev** (20%) by a stable MD5 hash of a grouping key (`src/wpp/splits.py`), so folds never depend on row order:

| Protocol | Hash key | Dev queries seen in fit | Question answered |
|---|---|---|---|
| pair | (sentence_id, query_id) | 98.7% | new pairings of known videos (official-like) |
| qgroup | query_id | 0% | generalisation to new signs |
| source | sentence broadcast (prefix before `_clip_`), new salt, defined before any result | 98.8% (dev sentences seen: 0%) | generalisation to unseen news broadcasts |

![Evaluation protocols](figures/presentation/fig_protocols.png)

**5-fold out-of-fold validation.** The pair hash u ∈ [0, 1) is rotated: in fold k, dev = [0.2k, 0.2k + 0.2), sel = the next 0.1 (wrapping), fit = the rest (`pair_cv0`–`pair_cv4`). `pair_cv0` equals the original pair split, and every labelled pair is in dev exactly once (unit-tested in `tests/test_splits.py`). Models, exemplar pools, fusion weights and thresholds are rebuilt inside each fold.

**Rules.**
- Thresholds of training-free methods are fitted on fit + sel.
- Score types, training length, test-time views, fusion weights and thresholds of the exemplar and contrastive systems are chosen on sel only.
- Dev is evaluated after each sel-based choice; about 15 configurations were compared on sel for fold 0, so fold-0 dev may be slightly optimistic. Folds 1–4 of the cross-validation informed no decision.

Results from different protocols are not comparable with each other. Metrics: accuracy, precision, recall, F1, macro-F1, ROC-AUC, PR-AUC and confusion matrices. Uncertainty: paired bootstrap (1,000–2,000 resamples [15]) over pairs and, because pairs of one query are correlated, over whole queries.

# 7. System architecture

**Current system (contrastive spotter).**

```
raw video ─► decode, ~15 fps ─► MediaPipe Holistic ─► normalise / featurise (T × 100)
                                                            │
             query (Tq × 100) ──┐                           │
                                ├─► shared encoder (stem → temporal conv → +position +domain → 4-layer Transformer)
          sentence (Ts × 100) ──┘          │
                                           ▼
     σ = max_t <z_s[t], v_q>  in 4 mirror views ─► handedness score ─► z-mean over 4 models ─► P1
     learned-space exemplars (training sentences of the query, same safeguards) ─► lex
                                           ▼
          fused = 0.75·ECDF(P1) + 0.25·ECDF(lex)  (P1 only if no exemplar)  ─► threshold ─► 0/1
```

![Architecture of the contrastive spotter](figures/presentation/fig_p1_architecture.png)

**Historical system (first edition).**

```
features ─► A9: SDTW (cosine) + s-norm ─┐
features ─► exemplar spotting (B3) ─────┴─► ECDF fusion (w = 0.75) ─► policy (A9 fallback without exemplars)
```

Implementation: `src/wpp/` (data, extraction, preprocessing, matching, exemplars, contrastive model, ensemble, metrics, splits) and `scripts/` (training, evaluation, inference, audits). Extraction runs on CPU; matching and training run on an NVIDIA RTX 4060 Laptop GPU (8 GB) with PyTorch 2.11.

# 8. MediaPipe landmark extraction

We use the MediaPipe **Holistic Landmarker** [6] (mediapipe 1.2.2 Tasks API, VIDEO mode, model `holistic_landmarker.task`). Frames are subsampled to about 15 fps (step = source fps / 15). For each kept frame we store 33 pose landmarks (x, y, z, visibility), 21 left-hand and 21 right-hand landmarks (x, y, z) and a 27-point face subset, with NaN where a part is not detected.

Extraction is resumable: one compressed file per unique video is written atomically, valid caches are skipped, and failures are logged to a JSONL manifest. With 8 worker processes on 16 logical CPU cores, all **9,329 videos were processed with 0 failures** (phase 1: 57 min; phase 2: 81 min).

**Hand detection (corrected).** Over all frames, hands are detected in 93% and 92% of sentence frames but only 32% (left) and 46% (right) of query frames. These query figures include the resting frames before and after the sign. During signing (the trimmed frames), at least one hand is detected in 81% of query frames (right 74%, left 50%); when a hand is missing, its pose wrist is outside the frame 57% of the time, i.e. the hand is genuinely lowered (many signs are one-handed). Re-extraction with upscaled or signer-centred crops on 80 query videos did not change detection. Missing query hands are therefore a smaller bottleneck than the first edition stated.

![Hand detection rates (all frames)](figures/presentation/fig_hand_detection.png)

# 9. Feature engineering and mathematical formulation

For frame t, let pₜ,ₖ ∈ ℝ² be pose landmark k and hₜ,ₖ^{(L)}, hₜ,ₖ^{(R)} ∈ ℝ² the hand landmarks (x, y only; monocular z is noisy). The preprocessing (`src/wpp/preprocess.py`) applies, in order:

1. **Idle-frame trimming (queries only).** Keep frames where at least one hand is detected and its wrist lies above y_sh + 1.6·w_sh, plus a 2-frame margin; no trimming if fewer than 3 frames qualify. Median query length falls from 57 to 34 frames.
2. **Interpolation.** Missing coordinates are linearly interpolated in time; leading and trailing gaps are held at the nearest value; a never-detected hand becomes zeros.
3. **Body frame.** With shoulder midpoint cₜ and scale σ = median over t of the shoulder distance, the 7 body points (nose, shoulders, elbows, wrists) become b̃ₜ,ₖ = (pₜ,ₖ − cₜ)/σ, giving 14 values.
4. **Hand shape.** For each hand, h̃ₜ,ₖ = (hₜ,ₖ − hₜ,₀)/ρ, where hₜ,₀ is the wrist and ρ = median over t of the wrist–middle-knuckle distance, giving 2 × 42 values.
5. **Visibility flags.** One binary value per hand indicating detection in frame t (before interpolation).

The resulting xₜ ∈ ℝ¹⁰⁰ is standardised per dimension with training statistics: 300 training sentence videos for the training-free methods; the first 500 fit-fold sentences for the contrastive model (stored in each checkpoint). Face landmarks and velocity features are not used. The same features serve both systems.

![Feature vector layout](figures/presentation/fig_feature_vector.png)

# 10. Temporal matching algorithms (historical baseline)

**Frame distances.** Euclidean d_E(a, b) = ‖a − b‖₂ / √D. Cosine d_C(a, b) = 1 − a·b / (‖a‖ ‖b‖).

**Global pooling (A1).** d(Q̄, S̄) on the time-averaged vectors.

**Sliding window (A2).** The query is linearly resampled to L = round(α·T_q), α ∈ {0.75, 1, 1.33}; window cost c(j) = (1/L) Σᵢ d(q̃ᵢ, s_{j+i}); score = min over α and j.

**Subsequence DTW (A3–A9).** With Dᵢⱼ = d(qᵢ, sⱼ):

- C(0, j) = D₀ⱼ (free start);
- C(i, j) = min{ C(i−1, j−1) + Dᵢⱼ,  C(i−1, j−2) + ½(Dᵢ,ⱼ₋₁ + Dᵢⱼ),  C(i−2, j−1) + Dᵢ₋₁,ⱼ + Dᵢⱼ };
- cost = min over j of C(T_q−1, j) / T_q (free end).

The steps restrict the local slope to [½, 2] [7]. The recursion is vectorised over j and batched on the GPU (`matching_torch.py`), agreeing with the numpy reference within 2.5 × 10⁻⁷.

![Subsequence DTW on a synthetic example](figures/presentation/fig_sdtw.png)

**Cohort score normalisation (A8, A9).** With (μ_Q, σ_Q) from matching the query against 50 random cohort sentences and (μ_S, σ_S) from matching the sentence against 50 random cohort queries,

g(Q, S) = −½ [ (c − μ_Q)/σ_Q + (c − μ_S)/σ_S ].

# 11. Exemplar-based spotting (historical baseline)

For target pair (S, q) (`src/wpp/exemplar.py`, `scripts/run_exemplar.py`):

1. Collect positive exemplars P(q) and negative exemplars N(q) from training sentences labelled for q, excluding S and every clip from S's source broadcast; keep at most 8 of each, sampled per pair with a seeded generator.
2. Cut each exemplar into windows of 12 frames, stride 4.
3. z(w, S) = (c(w, S) − μ_w)/σ_w, the window's SDTW cost normalised over 64 cohort sentences.
4. sim(E, S) = max over windows of −z(w, S); g_ex = mean over P(q) − mean over N(q).

Exemplars for dev pairs come from fit + sel labels, for sel pairs from fit only, for val/test from all training labels. The method cannot be applied to queries absent from training.

**Historical final system.** Each score is mapped to a percentile by its ECDF on sel; g_fused = (1 − w)F_A(g_A9) + wF_E(g_ex) with w = 0.75 and threshold 0.558 chosen on sel; queries without a positive exemplar fall back to A9 with its own threshold (`models/final_system.json`, `scripts/final_system.py`, `src/wpp/ensemble.py`). Its files `outputs/submission_{val,test}_FINAL.csv` are unchanged.

# 12. BCE-only learned models (historical, negative result)

- **Learned matcher (L1).** A shared temporal encoder (two linear layers plus four residual dilated 1-D convolution blocks; d = 128), the query–sentence cosine-similarity matrix and a small 2-D CNN; 394,050 parameters.
- **MIL spotter (L2, L3).** A sentence-frame encoder and a query representation with a log-sum-exp soft maximum over time; 768,781 parameters.

Training used BCE only, AdamW (learning rate 10⁻³), a one-cycle schedule, early stopping on sel ROC-AUC (patience 5) and augmentation. Both models pass an overfitting check (100% and 95.3% on 64 pairs) but stay near chance on the full data (L1 training loss 0.6934 → 0.6800; qgroup AUC 0.514 / 0.529; pair 0.535). Sixteen further runs with zoom, shear and crop augmentation did not change this. The first edition attributed the failure to weak input; Section 16.2 shows that the objective was the cause.

# 13. The contrastive Siamese pose spotter (current approach)

Implementation: `src/wpp/contrastive.py` (`SpotEncoder`, `ContrastiveSpotter`, `mil_nce`) and `scripts/train_contrastive.py`; written from the description in [19] (no code was released) with our own additions (Section 13.8).

## 13.1 Shared encoder

For standardised frames xₜ ∈ ℝ¹⁰⁰ (query: domain 1, sentence: domain 0):

1. stem hₜ = W₂ GELU(W₁xₜ) (d = 256, dropout 0.1);
2. residual grouped temporal convolution (kernel 5, 8 groups): h ← h + LN(GELU(Conv1d(h)));
3. hₜ ← hₜ + pₜ + e_dom, with a learned positional embedding pₜ (up to 512 positions) and a learned domain embedding;
4. a 4-layer pre-norm Transformer encoder [17] (8 heads, feed-forward width 1,024, GELU) followed by LayerNorm;
5. unit-length frame embeddings z[t] = h[t]/‖h[t]‖ and an attention-pooled vector v = normalise(Σₜ softmaxₜ(u·hₜ) hₜ).

Padded frames are masked throughout. The full model has 3,952,643 parameters.

## 13.2 Alignment and interaction head (training signal)

A[t, i] = ⟨z_s[t], z_q[i]⟩ (cosine similarity map). Alignment trace aₜ = Σᵢ softmaxᵢ(βA[t, i]) A[t, i] with learned β (initialised at 10). MIL pooling features: for windows w ∈ {1, 5, 9, 17, 33}, the maximum over positions of the windowed mean of a; the mean of the top-5 values of a; the mean of a; and the global maximum of A. An interaction branch lets v_q cross-attend over z_s (context c) and appends [c, v_q, c ⊙ v_q, c − v_q]. An MLP (256 hidden units) outputs a presence logit ℓ.

## 13.3 Objective

L = L_BCE + 0.3 · L_NCE.

- **BCE with label smoothing 0.1** [22] on ℓ: targets 0.95 / 0.05.
- **MIL-NCE** [18]: over the P positive pairs of a batch, σᵢⱼ = maxₜ ⟨z_s,i[t], v_q,j⟩ (the bag of candidate positions gives the multiple-instance maximum). With temperature τ = 0.07, L_NCE = ½ [CE_rows(σ/τ) + CE_cols(σ/τ)] with targets on the diagonal. Off-diagonal entries are masked when query j equals row i's query or when (sentence i, query j) is a known positive pair according to the **fit-fold** labels.

## 13.4 Training

Batch 32; AdamW [12] (learning rate 3 × 10⁻⁴, weight decay 0.02); 5% linear warm-up then cosine decay to zero [21]; gradient clipping at norm 1; EMA of the weights (decay 0.999), which is evaluated and saved; bfloat16 autocast; caps of 64 query and 192 sentence frames. Augmentation per sampled pair: time resampling (query × 0.8–1.25, sentence × 0.9–1.1), joint left–right mirroring of both clips (p = 0.5), Gaussian noise (σ = 0.02 / 0.01), and articulator dropout (p = 0.1: one query hand and its flag set to zero). 40 epochs; the checkpoint with the best sel AUC is kept (validated runs: epochs 39, 35, 39 and 37). Seeds 0–3. About 36 minutes per model on the fit fold.

## 13.5 Inference views and seed ensemble

The decision score is the best-moment embedding similarity σ(q, s) = maxₜ ⟨z_s[t], v_q⟩ (chosen over the classifier head and the alignment score on sel). Four views are scored: plain (P), both clips mirrored (M), query mirrored (QM), sentence mirrored (SM); the **handedness score** is max((P + M)/2, (QM + SM)/2). For K models, each score is z-scored with the model's own fixed sel statistics and averaged: P1 = (1/K) Σₖ (σₖ − μₖ)/sₖ.

## 13.6 Learned-space exemplars

For pair (s, q), exemplars are selected exactly as in Section 11 (never s, never its broadcast, ≤ 8 positives and ≤ 8 negatives, allowed folds only; val/test use all training labels). In each exemplar E the sign is located at t* = argmaxₜ ⟨z_E[t], v_q⟩ and summarised as the normalised mean of z_E over t* ± 1. Then lex = mean over positives of maxₜ ⟨z_s[t], e⟩ − mean over negatives. Plain and mirrored versions are averaged and the K models are combined by z-mean.

## 13.7 Fusion and threshold

Each component is mapped to a percentile by its ECDF on sel; fused = 0.75 · F_P1(P1) + 0.25 · F_lex(lex), or F_P1(P1) when no exemplar exists. The weights were selected by sel AUC on a 0.25 simplex grid over {training-free system, P1, lex}; the training-free system received weight 0. For the fit-trained candidates the threshold maximises sel accuracy (4 models: 0.4780). For the all-data candidate see Section 18.

## 13.8 Relation to the published system

| Component | Paper [19] (as recorded in our notes) | This work |
|---|---|---|
| Input | MediaPipe after YOLOv8-pose crop | our MediaPipe Holistic 100-d features, no crop |
| Encoder | Siamese, 4-layer Transformer, d = 256, 2.86M parameters | shared stem + grouped conv + position/domain embeddings + 4-layer Transformer, d = 256, 3.95M parameters |
| Head | cosine similarity map, multi-scale MIL pooling | cosine map, soft alignment trace, windows 1–33, top-k/mean/max, cross-attention branch |
| Loss | BCE + 0.3 × MIL-NCE | BCE (smoothing 0.1) + 0.3 × MIL-NCE (τ = 0.07, known-positive masking) |
| Decision score | — | embedding similarity σ with handedness view (our choice, on sel) |
| Ensembling / exemplars | — | 4-seed z-mean; learned-space exemplars (our additions) |
| Not used by us | — | YOLO crop, face and velocity features |

# 14. Experimental setup

| Item | Setting |
|---|---|
| Hardware | Windows 11, RTX 4060 Laptop (8 GB), 16 GB RAM, 16 logical cores |
| Software | Python 3.13.2, mediapipe 1.2.2, PyTorch 2.11.0+cu128, NumPy 2.5.4, OpenCV 5.0 |
| Features | holistic_v1, 15 fps, 100-d, standardised |
| Seeds | fold hash salt `wpp2026`; model seeds 0–3 |
| Artifacts | `models/<run>.pt`, `reports/experiments/<run>/{config,metrics}.json`, `outputs/predictions/`, `reports/contrastive/`, `reports/cv/`, `reports/improve/`, `reports/alldata/` |

# 15. Results

## 15.1 Training-free baseline (historical)

**qgroup (unseen queries, n = 4,239):**

| Method | Acc | Macro-F1 | ROC-AUC |
|---|---|---|---|
| A1 global pooling | 0.511 | 0.505 | 0.522 |
| A2 sliding window | 0.527 | 0.527 | 0.542 |
| A3 SDTW (Euclidean) | 0.531 | 0.531 | 0.541 |
| A7 SDTW (cosine) | 0.548 | 0.548 | 0.570 |
| **A9 SDTW (cosine) + s-norm** | **0.550** | 0.548 | **0.582** |
| L1 learned matcher (BCE) | 0.510 | 0.509 | 0.514 |
| L3 MIL spotter (BCE) | 0.534 | 0.530 | 0.529 |

**pair, fold 0 (n = 5,034):** A9p 0.544 / AUC 0.572; B3 exemplar 0.572 / 0.598; L2 MIL spotter 0.527 / 0.535; **historical final policy 0.586** (macro-F1 0.585). On the 4,879 exemplar-eligible pairs the fusion reached 0.589 / AUC 0.623; its AUC gain over exemplars alone was significant (+0.013 [0.008, 0.018]), its accuracy gain was not (+0.008 [−0.001, 0.017]).

## 15.2 Contrastive spotter: development on fold 0

| Configuration (selected on sel) | sel AUC | Dev acc | Dev macro-F1 | Dev AUC |
|---|---|---|---|---|
| P1, 30 epochs, classifier head | 0.721 | 0.638 | 0.637 | 0.717 |
| P1, 30 epochs, σ + handedness view | 0.757 | 0.679 | 0.678 | 0.756 |
| P1, 40 epochs, σ + handedness view (seed 0) | 0.791 | 0.701 | 0.701 | 0.782 |
| 2 models + learned exemplars (CANDIDATE_P1) | 0.804 | 0.708 | 0.708 | 0.797 |
| **4 models + learned exemplars (CANDIDATE_P1_4seed)** | **0.810** | **0.719** | **0.718** | **0.807** |

![From training-free matching to the contrastive spotter (fold 0)](figures/presentation/fig_p1_progression.png)

Against the historical final system on the 4,879 eligible fold-0 pairs (paired bootstrap): 2 models Δacc +0.120 [0.103, 0.137], ΔAUC +0.176 [0.158, 0.192]; 4 models Δacc +0.130 [0.113, 0.147], ΔAUC +0.186 [0.168, 0.202]. Four vs two models: +1.1 accuracy points [0.3, 1.9], ΔAUC +0.010 [0.007, 0.014] (fold 0 only).

## 15.3 Five-fold out-of-fold validation (2-model recipe)

| Fold | Dev pairs | Historical recipe acc | Candidate acc | Candidate macro-F1 | Candidate AUC |
|---|---|---|---|---|---|
| 0 | 5,034 | 0.586 | 0.708 | 0.708 | 0.797 |
| 1 | 4,996 | 0.604 | 0.717 | 0.717 | 0.803 |
| 2 | 5,073 | 0.592 | 0.729 | 0.729 | 0.814 |
| 3 | 5,070 | 0.592 | 0.710 | 0.710 | 0.796 |
| 4 | 5,219 | 0.584 | 0.709 | 0.709 | 0.805 |
| **Pooled** | **25,392** | **0.591** | **0.715** | **0.715** | **0.803** |

Selected weights (historical / P1 / lex) = 0 / 0.75 / 0.25 in every fold. Pooled Δacc +0.123, 95% CI [0.116, 0.131] over pairs and [0.093, 0.155] over queries. Pooled precision / recall: 0.721 / 0.702 (historical 0.610 / 0.510). A9 alone: 0.543 / AUC 0.566. Single-model version: 0.708 / 0.793. All 10 single models: 0.693–0.724.

![Five-fold out-of-fold validation](figures/presentation/fig_p1_cv_folds.png)

## 15.4 Robustness

| Split (single model, σ + handedness) | Dev acc | Dev AUC | A9 acc / AUC |
|---|---|---|---|
| pair, 40 epochs | 0.701 | 0.782 | 0.544 / 0.572 |
| source (held-out broadcasts), 40 epochs | 0.669 | 0.734 | 0.542 / 0.564 |
| qgroup (unseen signs), 30 epochs, alignment score | 0.611 | 0.665 | 0.550 / 0.582 |

Held-out broadcasts cost about 3 points ([19] reports 2.7 for a sentence-grouped split). On unseen signs training AUC is 0.89 vs dev 0.67: the model partly memorises training queries but still exceeds A9.

![Robustness](figures/presentation/fig_p1_robustness.png)

# 16. Ablation studies

## 16.1 Training-free components (historical)

| Component (SDTW, qgroup dev ROC-AUC) | Without | With |
|---|---|---|
| Spatial normalisation | 0.517 | 0.541 |
| Query idle-frame trimming | 0.531 | 0.541 |
| Cosine instead of Euclidean | 0.541 | 0.570 |
| s-norm, Euclidean | 0.541 | 0.570 |
| s-norm, cosine | 0.570 | 0.582 |

Not adopted: cosine exemplar windows (sel AUC 0.605 vs 0.613); hand down-weighting (calibration gain did not transfer to dev).

## 16.2 The contrastive objective

Same model, data and seed for 30 epochs: **BCE only** — training loss 0.6931 (ln 2) throughout, training AUC 0.509, dev accuracy 0.499, dev AUC 0.501; **BCE + 0.3 × MIL-NCE** — training AUC 0.809, dev accuracy 0.638 (head) / 0.679 (σ + handedness), dev AUC 0.717 / 0.756. sel AUC remains flat for about 8 epochs before rising, which also explains why early stopping with short patience stopped earlier runs at epoch 0.

![Same model with and without MIL-NCE](figures/presentation/fig_p1_nce_ablation.png)

## 16.3 Test-time views, training length and improvement experiments

| Experiment (fold 0) | Result | Decision |
|---|---|---|
| σ vs classifier head (40 epochs) | sel 0.775 vs 0.764 | σ |
| mirror view; handedness view | sel 0.775 → 0.786 → 0.791 | handedness view |
| average of all four views (30 epochs) | sel 0.723 vs 0.751 | rejected |
| 40 vs 30 epochs | sel 0.757 → 0.791; dev 0.679 → 0.701 | 40 epochs |
| old training-free system in fusion | weight 0 (all folds) | dropped |
| X1: 4 vs 2 models | +1.1 points [0.3, 1.9] | adopted |
| X2: 12.1M-parameter model (d = 384, 6 layers) | sel 0.705, dev 0.628 / AUC 0.694 (baseline 0.791 / 0.701 / 0.782) | rejected (under-fits) |
| X3: training on fit + sel (80%) | single-model dev AUC 0.782 → 0.799 (+0.017 [0.008, 0.026]) | used for the all-data retrain |
| X4: s-norm of σ | worse in 10/10 models | rejected |
| X5: speed test-time augmentation | ±0.001 AUC | rejected |
| X6: stacking (logistic regression / MLP over all scores and video features, nested CV) | apparent +1.6 points; video features alone 0.631; video-disjoint training +0.4 [0.0, 0.8] to +0.7 [0.2, 1.3] | rejected (video-fingerprint label prior) |

X6 diagnostics: query features alone on unseen queries 0.494; sentence features alone on unseen sentences 0.517; so video properties do not predict presence for new videos, and the 0.63 came from recognising recurring videos.

# 17. Error analysis and limitations

**Historical error analysis** (training-free final policy, fold 0; `reports/error_analysis.json`): accuracy rose from 0.494 (1–2 positive exemplars) to 0.604 (6–8); the A9 fallback reached 0.490 on 155 pairs without exemplars, where the contrastive spotter reaches 0.61 (30-epoch model); misses dominated (FNR 0.472 vs FPR 0.354). The contrastive candidate shifts this balance: pooled recall 0.702 vs 0.510.

![Domain gap between query and sentence videos](figures/presentation/fig_domain_gap.png)

## 17.1 Threats to validity

1. **Internal evaluation only.** No official score exists; the portal appears closed.
2. **Pair protocol optimism.** Videos recur between training and evaluation pairs (as in the official sets); stricter splits are lower (source −3, qgroup about −9 points).
3. **Partial dev reuse on fold 0.** About 15 sel-based choices with dev read after each; folds 1–4 informed no decision and give 0.709–0.729.
4. **Four models measured on fold 0 only.** The 5-fold result is for two models.
5. **Re-implementation.** Built from a paper description; details may differ from the authors' system.
6. **Extraction reproducibility.** Scoring from cached landmarks is exactly reproducible; re-extracting landmarks from raw video is not bit-identical (MediaPipe tracking state), with pose differences of 0.004–0.009 of the frame width.
7. **Historical audit findings** (still valid for the training-free system): no label leakage through exemplar construction (7,535 exemplar sets checked), metrics recomputed exactly, minor calibration pool shift (`reports/FINAL_REPRODUCIBILITY_AUDIT.md`).

**Limitations.** Labels appear to be derived from English translations; landmarks discard face and mouthing; unseen signs remain hard; the best-moment location is not evaluated (no timing labels); determinism is specific to our hardware and software versions.

# 18. Final inference strategy and submission candidates

Three submission candidates exist; all have 1,413 rows per split in the official order with the duplicate test row kept, and all pass `validate_submission`.

| Candidate | Models | Threshold | Internal evidence | Files |
|---|---|---|---|---|
| FINAL (historical) | training-free A9p + B3 | 0.558, sel | 5-fold OOF 0.591 | `submission_*_FINAL.csv` |
| CANDIDATE_P1_4seed | 4 × P1 e40 on fit (70%) + learned exemplars | 0.4780, sel accuracy | fold-0 dev 0.719 / AUC 0.807; recipe with 2 seeds: 5-fold OOF 0.715 | `submission_*_CANDIDATE_P1_4seed.csv` |
| CANDIDATE_P1_ALLDATA_4seed | same 4 models retrained on all 25,392 pairs | rate-matched per split (val 0.4368 @ 0.532, test 0.4387 @ 0.517) | none possible (no held-out labels); audit 12/12 PASS | `submission_*_CANDIDATE_P1_ALLDATA_4seed.csv` |

**All-data retraining.** Seeds 0–3 were trained for 40 epochs with the identical recipe (`--train-on-all`), keeping the last epoch. Feature normalisation statistics are unchanged because the fit rows come first. Without a held-out sel fold the threshold is set so that each split's predicted positive rate equals the 4-seed candidate's: with k = round(rate · n), t is the midpoint of the k-th and (k+1)-th highest fused scores. A 5-fold check shows rate transfer costs nothing (OOF accuracy 0.71446 vs 0.71458 with sel thresholds), and the fusion code reproduces the 4-seed candidate byte-identically when run on the validated models. The all-data candidate agrees with the 4-seed candidate on 87.0% (val) / 85.8% (test) of decisions (Spearman 0.911 on scores); agreement with FINAL is 61%.

**Audit.** An independent script verifies the training configuration of every run against its validated counterpart, the absence of val/test labels, fusion weights, threshold reproducibility, unchanged behaviour of the edited inference scripts, the official format, 21 protected files, and a fresh second inference run (36 files byte-identical). All 12 checks pass.

**Recommendation.** The 4-seed candidate is the measured system. The all-data candidate uses the same validated recipe with 42% more training pairs (25,392 vs 17,857); X3 (+0.017 AUC from 70% to 80%) makes a gain likely but it cannot be shown internally. Both files are kept; the FINAL files are unchanged.

# 19. Conclusion and future work

We built a reproducible, leakage-aware WPP system for the WSLP 2026 ISL data. A training-free baseline (SDTW, s-norm, exemplars, calibrated fusion) showed a consistent but limited signal (0.591 OOF). An independent implementation of a contrastive Siamese pose spotter, trained with BCE + MIL-NCE, raised out-of-fold accuracy to 0.715 (macro-F1 0.715, AUC 0.803) with stable fold-wise behaviour and identical fusion choices in every fold, and remained well above the baseline on held-out broadcasts and unseen signs. A controlled ablation shows that the contrastive objective, not model capacity or input quality, was what our earlier learned models lacked. We also showed that a learned score combiner can exploit recurring-video label priors, and we rejected it.

Future work, in order of expected value:

1. Confirm the four-model gain with 5-fold validation.
2. Improve generalisation to unseen signs, e.g. with pretrained sign-language encoders.
3. Add face and mouthing cues and alternative hand landmarkers.
4. Evaluate localisation once timing annotations exist.
5. Obtain an official evaluation if a post-competition phase opens.

# References

1. WSLP 2026 Shared Task, Task 3: Word/Sign Presence Prediction. https://exploration-lab.github.io/WSLP-2026/task/ (accessed November 2026).
2. Exploration-Lab. *WSLP* dataset, folder `Shared_task_WPP`. Hugging Face. https://huggingface.co/datasets/Exploration-Lab/WSLP (licence CC BY-NC-ND 4.0).
3. GitHub repository *T5_for_SLT* (owner `zeleznyt`), branch `WSLP2026`, including `WSLP2026_BASELINE.md`. https://github.com/zeleznyt/T5_for_SLT/tree/WSLP2026
4. JSALT2024 *PoseEstimation* pipeline (referenced by [3]). https://github.com/JSALT2024/PoseEstimation
5. arXiv:2507.01532, pose-based sign language translation study cited by the README of [3].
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
17. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser and I. Polosukhin. Attention is all you need. *NeurIPS*, 2017.
18. A. Miech, J.-B. Alayrac, L. Smaira, I. Laptev, J. Sivic and A. Zisserman. End-to-end learning of visual representations from uncurated instructional videos. *CVPR*, 2020.
19. Apurbo, Ali and Hasan. Multiple-Instance Contrastive Alignment for Pose-Based Sign Spotting. *Proceedings of WSLP 2026*. https://aclanthology.org/2026.wslp-1.8/
20. Findings of the Shared Tasks at WSLP 2026. https://aclanthology.org/2026.wslp-1.2/
21. I. Loshchilov and F. Hutter. SGDR: Stochastic gradient descent with warm restarts. *ICLR*, 2017.
22. C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens and Z. Wojna. Rethinking the Inception architecture for computer vision. *CVPR*, 2016.

# Appendix A — Reproducing the results

```
python tests/test_matching.py; python tests/test_final.py; python tests/test_augment.py
python tests/test_contrastive.py; python tests/test_splits.py                     # 30 unit tests
# historical training-free system
python scripts/run_baseline.py --name A9p_sdtw_cos_snorm_pair --method sdtw --metric cosine --norm snorm --cohort 50 --protocol pair
python scripts/run_exemplar.py --name B3_exemplar_det_euclid --protocol pair --exclude-same-source --pair-seeded
python scripts/final_system.py --exemplar-runs B3_exemplar_det_euclid B4_exemplar_det_cosine
# contrastive candidate (2 models; 4-model version: add X1_pair_s2/s3_e40, see reports/IMPROVEMENT_EXPERIMENTS.md)
bash scripts/build_candidate.sh
# 5-fold out-of-fold validation
bash scripts/run_cv_queue.sh cpu; bash scripts/run_cv_queue.sh gpu; python scripts/cv_evaluate.py
# all-data candidate: training, inference, audit
bash scripts/run_alldata_queue.sh
bash scripts/reproduce_alldata_inference.sh
python scripts/audit_alldata.py
```
