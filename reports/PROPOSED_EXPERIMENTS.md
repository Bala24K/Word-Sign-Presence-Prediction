# Proposed experiments (for review, not yet implemented)

_Date: 2026-11-12. Ranked by expected value; the execution order (§6) starts with the cheapest. Common rules for every experiment:_

- **Splits.** Existing hash folds (`src/wpp/splits.py`): train only on **fit**, make every choice (epoch, threshold, weights, configuration) on **sel**, evaluate **dev once** at the end. Pair protocol is the headline (it mirrors the official sets); qgroup is reported as the unseen-sign bound.
- **Fresh confirmation split** for any experiment that beats the current system: hold out whole source broadcasts (the `sentence_id` prefix before `_clip_`) with a new hash salt, defined *before* any result is seen, because the old dev fold was partly reused (audit F1).
- **Never** use val/test labels (none exist) or per-sentence label counts (the label-balance artefact).
- **No changes** to `models/final_system.json`, `outputs/submission_*_FINAL.csv` or the cached `holistic_v1` features. New artefacts get new names.
- **Comparison.** Paired bootstrap (1,000 resamples, by pair and by query) against the final fusion on the same dev pairs.

---

## P1. Contrastive Siamese pose encoder with MIL-NCE (rank 1)

**Hypothesis.** Our learned models stayed at chance because BCE through a cosine similarity map gives almost no learning signal. Adding a multiple-instance contrastive loss (MIL-NCE) will move the learned matcher well above our training-free system, as reported for the same data (Apurbo et al. 2026: AUC 0.51 → 0.83, accuracy 50.9% → 72.6% on a pair split).

**Evidence.** [V] external ablation on identical data; [V] our own BCE-only runs reproduce their failure; [H] our 100-d features (no face, no velocity) suffice, because their ablation found those blocks within noise.

**Code changes** (new files; nothing existing overwritten):
1. `src/wpp/contrastive.py`: MIL-NCE loss. Per batch of B pairs, σᵢⱼ = maxₜ ⟨zₛⁱ[t], v_qʲ⟩ (best-matching sentence frame vs pooled query vector); symmetric InfoNCE over the positive rows, τ = 0.07. Mask off-diagonal entries where the query is labelled present for that sentence in **fit** labels, or is the same query.
2. `scripts/train_contrastive.py`: reuses `Pairs`, `collate` and `FeatureStore` from `train_model.py`; shared encoder (start with our existing `Encoder`, then a 4-layer d = 256 pre-norm Transformer); learned domain embedding (query vs sentence); cosine map + MIL window pooling (window widths 1, 5, 9, 17); loss BCE (label smoothing 0.1) + 0.3 × MIL-NCE; AdamW lr 3e-4, wd 0.02, batch 32, 30 epochs, cosine schedule with warm-up, EMA of the weights; **no early stopping at epoch 0**: select the epoch by sel AUC with patience ≥ 8; threshold on sel with the predicted positive rate constrained to [0.35, 0.65]. Augmentation on raw coordinates (mirror per pair, small rotation, scale, jitter, speed; `src/wpp/augment.py` already provides the geometry).
3. Unit tests: loss = log B for random embeddings; masking removes known positives; the gradient is non-zero.

**Stages.**
- P1a (minimal): our existing `PresenceModel` + MIL-NCE + new recipe. One run, pair protocol, seed 0.
- P1b (only if P1a beats chance clearly): Transformer encoder, MIL window pooling, 3 seeds.
- P1c: qgroup run (unseen signs) and the fresh broadcast-held-out split.

**Data.** Existing cached features only.

**Cost.** [H] 2–3M parameters, < 2 GB VRAM. Our MIL model ran 12–16 s per epoch; a d = 256 Transformer with up to 288 sentence frames is estimated at 40–90 s per epoch, so **20–45 min per 30-epoch run** (the paper reports about 30 min on a T4). P1a + P1b with 3 seeds ≈ 2.5–4 h in total, split into separately approved runs under 45 min each.

**Success criteria.** sel ROC-AUC ≥ 0.68 (vs 0.632 for the fusion on eligible sel); dev macro-F1 above 0.588 with a bootstrap CI that excludes 0; training-pair AUC clearly above chance (proof that it learns); consistent across 3 seeds (spread < 0.02 AUC).

**Leakage and evaluation risks.**
- In-batch negatives must exclude known positives from **fit** only, never sel/dev labels.
- Under pair splits the same videos recur, so the model could memorise clip identity. [V] The paper's sentence-grouped split costs only 2.7 points; we report qgroup and broadcast-held-out numbers to bound this.
- The threshold must be fitted on sel, never dev.

**Possible reasons for failure.** Their YOLO signer crop gives better query hands than our features (§P3 addresses this); differences in feature normalisation; implementation details not stated in the paper (no code found); our sel fold (10%) is small, so epoch selection is noisy.

---

## P2. Label-free domain normalisation for the training-free matcher (rank 4 by expected gain, run first by cost)

**Hypothesis.** Query frames are standardised with sentence-frame statistics. Standardising each domain with its own statistics, or whitening each domain (PCA whitening / CORAL), will improve A9 and B3 cosine matching without any labels.

**Evidence.** [V] the standardiser is fitted on 300 sentence videos only (`run_baseline.py`); [V] PCA whitening gave +18.85 points in WSLP 2026 one-shot ISL recognition; [H] the effect on SDTW spotting.

**Code changes.** A `--domain-norm {none, zscore, whiten, coral}` option in a *copy* of the A9 scorer (or a new `scripts/domain_norm_probe.py` reusing `aug_tta_a9.py`'s scoring loop); statistics from unlabelled frames of fit-fold videos only.

**Data / cost.** Cached features; [V] one A9 sel+dev pass took about 25 s after the cached 4-minute t-norm step; < 10 min in total for 4 variants.

**Protocol.** qgroup A9 (as in the augmentation TTA) and pair A9p; choose by sel AUC; dev once.

**Success.** sel ΔAUC ≥ +0.01 with a bootstrap CI excluding 0, confirmed on dev.

**Risks.** Statistics must not include dev or test videos if they are used for selection (they are unlabelled, so including them is transductive, not label leakage, but keep to fit for a clean claim). Whitening can amplify noise dimensions (for example the constant hand dimensions when a hand is missing); use shrinkage.

**Failure reasons.** s-norm already removes much of the per-query offset; cosine distance is already scale-invariant.

---

## P3. Better query hands: upper-body crop + upscaling before MediaPipe (rank 2)

**Hypothesis.** Query hands are missed because they are small in 300 × 300 full-body frames. Cropping the upper body (from our existing pose landmarks: shoulders and hips with a margin) and upscaling about 2× before MediaPipe raises query hand detection substantially. This improves A9, exemplar spotting and P1.

**Evidence.** [V] our 20-video upper-body crop: 56% → 61%; [V] the 0.72 system crops the signer before MediaPipe; [V] queries with < 40% hand detection have fused AUC 0.593 vs 0.632–0.647.

**Code changes.** `scripts/hand_detection_study.py` reusing `aug_video_study.py` (fresh landmarker per video, same 15 fps sampling): variants = original, upper-body crop, crop + 2× upscale, and optionally RTMW whole-body via `rtmlib` (new dependency, so it needs approval). Landmarks are mapped back to original image coordinates so `featurize` is unchanged. If successful, re-extract **queries only** into a new cache `holistic_v2_crop/query/` (sentences already have 92–93% detection).

**Data / cost.** Stage 1: 80 query videos × 3–4 variants ≈ 5 min CPU. Stage 2: 1,410 queries ≈ 10–15 min CPU with 8 workers. **Stage 2 regenerates query features (in a new folder), so it needs your explicit approval.**

**Protocol.** Stage 1 metric: hand-detection rate and landmark plausibility (wrist position vs pose wrist, hand size), with visual examples. Stage 2: A9p (pair) and A9 (qgroup) with v2 query features; choose on sel; dev once.

**Success.** Stage 1: ≥ +10 points mean query hand detection with plausible landmarks on ≥ 75% of videos. Stage 2: sel AUC ≥ +0.01.

**Risks.** None for labels. Crop boxes must be computed from the video alone (pose), not from any annotation.

**Failure reasons.** Missing hands may be motion blur or out-of-frame rather than small size; the crop may cut raised hands (use a generous top margin); better landmarks may not translate into better matching because of the domain gap.

---

## P4. Learned embeddings inside our existing spotting machinery (rank 3; depends on P1)

**Hypothesis.** Replacing the 100-d features with P1's per-frame embeddings inside our SDTW + s-norm (A9) and exemplar spotting (B3), then fusing with ECDF, beats P1's own classifier head, because exemplars compare news with news and SDTW enforces temporal order.

**Code changes.** A `--embed-ckpt` option in copies of the A9/B3 scorers: features = frozen P1 encoder outputs (computed once per video and cached under a new name); the rest of the pipeline unchanged; ECDF fusion re-fitted on sel.

**Data / cost.** One embedding pass over 9,329 videos (minutes on GPU) plus A9 (≈ 16 min full) and B3 (≈ 7–11 min).

**Protocol.** Pair; weights and threshold on sel; dev once; bootstrap vs P1 alone and vs the current fusion.

**Success.** dev AUC above max(P1, current fusion) with a CI excluding 0.

**Risks.** The encoder is trained on fit pairs. Exemplar sets for sel/dev must still exclude the target and same-broadcast clips (existing safeguards), and the encoder must not have seen sel/dev labels.

**Failure reasons.** P1's head may already capture what SDTW adds; s-norm statistics may not suit a learned space.

---

## P5. Pretrained ISL pose encoder probe: OpenHands INCLUDE ST-GCN (rank 5)

**Hypothesis.** A classifier pretrained on Indian isolated signs (INCLUDE, 263 classes, MediaPipe keypoints) produces window embeddings that are more signer- and domain-robust than raw landmarks, improving training-free spotting without any training on our data.

**Evidence.** [V] OpenHands releases INCLUDE checkpoints (Apache-2.0) using 27 MediaPipe Holistic keypoints, so our cached landmarks can be converted directly. [H] whether isolated-sign embeddings transfer to co-articulated sentence windows.

**Code changes.** `scripts/openhands_probe.py`: convert our `.npz` landmarks to the OpenHands 27-keypoint layout and normalisation; load `include_stgcn.zip` (possibly by re-implementing ST-GCN loading if the old library does not install on Python 3.13); embed sliding windows (16–32 frames, stride 4) of queries and sentences; score by max window cosine or SDTW over window embeddings; s-norm.

**Data / cost.** One small download (checkpoints are zip files in a GitHub release; size [U]). Setup risk is high: the library is unmaintained (estimated 0.5–1 day of integration). Compute: minutes.

**Protocol.** qgroup and pair A9-style scoring; sel AUC; dev once; also probe whitening (P2) of the embeddings.

**Success.** sel AUC ≥ A9's 0.551 (qgroup) + 0.02.

**Risks.** The licence is permissive, but the INCLUDE training data's terms should be cited. No label leakage (frozen external model). The DPC Indian-SL corpus includes ISH-News, so if the DPC checkpoint is used, its unlabelled pretraining may have seen our val/test videos: disclose this.

**Failure reasons.** A 263-sign vocabulary is far smaller than our 1,410 queries; classification features may discard the fine detail needed for unseen signs; version-compatibility problems.

---

## 6. Recommended execution order

| Order | Experiment | Cost | Why this position |
|---|---|---|---|
| 1 | P2 domain normalisation | < 10 min | almost free; also decides the input normalisation for P1 |
| 2 | P1a minimal MIL-NCE | ≈ 30 min (approval: single run < 45 min) | highest expected gain; tests the main hypothesis with little code |
| 3 | P3 stage 1 detection study | ≈ 5 min | measures landmarks directly before any re-extraction |
| 4 | P1b/P1c full encoder, 3 seeds + bounds | 2–3 h in separate runs (approval) | only if P1a learns |
| 5 | P3 stage 2 query re-extraction | ≈ 15 min (**approval needed**) | only if stage 1 meets its criterion |
| 6 | P4 embeddings in SDTW/exemplars | ≈ 30 min | only after P1 succeeds |
| 7 | P5 OpenHands probe | 0.5–1 day setup | lowest priority; run only if time remains |
