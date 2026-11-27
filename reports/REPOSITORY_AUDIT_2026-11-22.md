# Repository audit and experiment plan (Phase 1, 22 November 2026)

Read-only inspection before the weekend deliverables. Every statement below was checked against the code or a result file; file and line references are given so they can be re-checked.

## 1. Stages and the exact code responsible

| Stage | Entry point (executable) | Imported modules / functions |
|---|---|---|
| Annotation loading | (library) | `src/wpp/data.py`: `load_split` (de-duplicates `sentence_id, query_id`), `video_index` (maps (kind, id) → `.mp4`), `feature_path` |
| Landmark extraction | `scripts/extract_features.py` | `src/wpp/extract.py`: `process_one` → `extract_video` → MediaPipe `HolisticLandmarker` (Tasks API, `RunningMode.VIDEO`), `_arr` (NaN when not detected) → `np.savez_compressed` |
| Feature construction | (library, on the fly) | `src/wpp/features_cache.py`: `FeatureStore.get` → `src/wpp/preprocess.py`: `featurize` (`active_range`, `_interp`, `BODY_IDX`) |
| Folds | (library) | `src/wpp/splits.py`: `assign_folds` (md5 hash bands: dev 20%, sel 10%, fit 70%), `assign_cv_folds` (5 rotations) |
| Training | `scripts/train_contrastive.py` | `PairSet` (resample, mirror, noise, hand dropout), `wpp.contrastive.ContrastiveSpotter`, `mil_nce`, `constrained_threshold`; mirror from `scripts/train_model.py` |
| Scoring (sel/dev) | `scripts/eval_contrastive.py` | `scores` → σ (`sigma`), `align`, `head` |
| Scoring (val/test) | `scripts/p1_infer_split.py` | `eval_contrastive.scores`, `learned_exemplar.embed`, `scores_for`; four mirror views → `p1_sigma_handmax` |
| Exemplar component | `scripts/learned_exemplar.py` | `wpp.exemplar.select_exemplars` (excludes target sentence and its broadcast) |
| Fusion + threshold | `scripts/fuse_candidates.py` (4-seed), `scripts/fuse_alldata.py` (all-data) | `zmean` (sel statistics), `wpp.ensemble.ECDF`, `wpp.submission.validate_submission` |
| Cross-validation | `scripts/run_cv_queue.sh`, `scripts/cv_evaluate.py` | `pair_cv0..4` protocols |

**Facts that are easy to get wrong (all verified):**
- The deployed score is **σ = maxₜ⟨z_s[t], v_q⟩ from the encoder**, averaged over mirror views (`p1_sigma_handmax`), **not** the classifier head's logit. The head (`ContrastiveSpotter.head`) is trained (BCE) and used for checkpoint selection on sel, but the fusion reads `p1_sigma_handmax` (`fuse_alldata.py`, assertion `ref["score"] == "p1_sigma_handmax"`).
- The Transformer is **PyTorch's `nn.TransformerEncoder`** (`contrastive.py:21-23`), 4 pre-norm layers, trained from scratch; nothing is pretrained except MediaPipe.
- "Four models" = four separately trained seeds (`P1b_pair_s0/s1_e40`, `X1_pair_s2/s3_e40`); each has a 4-layer encoder. These are unrelated "fours".
- "Cropped query" in this project means **temporal idle-frame trimming** (`preprocess.active_range`), not a spatial crop. No spatial crop is applied anywhere in the deployed pipeline.
- Resolution: every sampled video is 300 × 300 (150 checked on 20 November).
- Standardisation: mean/std from the frames of the **first 500 fit sentences** (`train_contrastive.py`), stored in each checkpoint; nothing from sel/dev/val/test.
- Features are **not cached on disk**: landmarks are cached (`data/processed/features/holistic_v1/*.npz`, 811 MB); the 100-d features are recomputed in memory by `FeatureStore`.

## 2. Data (verified counts)

| Split | Rows | Unique pairs | Queries | Sentences | Labels |
|---|---|---|---|---|---|
| train | 25,432 | 25,392 | 1,410 | 7,857 | `is_present` |
| val | 1,413 | 1,413 | 576 | 1,258 | none |
| test | 1,413 | 1,412 | 555 | 1,266 | none |

## 3. Experiments already done that answer parts of this weekend's preprocessing question

| Question | Existing evidence | File |
|---|---|---|
| Does a signer crop / upscaling raise query hand detection? | 80 queries: orig 0.504 any-hand, 2× upscale 0.501, signer crop 0.501 (signer crop was identical to upscale because its box was clamped to ≥ 0.4 and usually reached the full frame) | `reports/contrastive/hand_detection_study.json`, `scripts/hand_detection_study.py` |
| Zoom / shear / side crop on raw frames | query hand detection −3.8 / 0.0 / −3.3 to −3.7 points; all three −13.3 | `reports/augmentation_experiment_results.md`, `scripts/aug_video_study.py` |
| Zoom etc. as training augmentation | no sel gain; zoom cancels exactly in shoulder-normalised features | same |
| Mirror | already used: training augmentation (p = 0.5 per pair) and inference (four mirror views, `p1_sigma_handmax`) | `train_contrastive.py`, `p1_infer_split.py` |
| Speed 0.8× / 1.25× | feature-level test-time augmentation: no change (±0.001) | `reports/EXPERIMENT_LOG.md` (X5) |
| Query-vs-sentence hand detection | all frames: query L 32% / R 46% vs sentence 93% / 92%; during signing (trimmed frames) any-hand 81% | `reports/contrastive/query_hand_detection_active_frames.json`, technical report §6 |
| Depth z | quick controlled test: adding z never helped; all z −0.022 AUC [−0.040, −0.006] | `reports/z_experiment/` |

**What is missing:** an *end-to-end* comparison in which each query variant is re-extracted from transformed video and scored by the *fixed, deployed* 4-seed candidate (same fusion, same threshold) on labelled held-out pairs, with the costs measured. The earlier studies measured detection only, or transformed features rather than video.

## 4. Experiment plan (small, isolated, label-safe)

- **Subset:** 60 query videos, stratified 3 (length tertile) × 2 (active-frame hand detection below/above median) × 10, `numpy` seed 0, drawn only from queries that have at least one positive and one negative pair in the fold-0 **dev** band (never seen as a pair by the fit-trained models). All dev pairs of those queries are scored.
- **Variants:** B_cache (cached landmarks, reference), B_orig (fresh re-extraction of the original file), A_notrim (B_orig without idle trimming), R_reenc (identity re-encode: codec control), C_crop (upper-body square crop, resized to 300 × 300), D_mirror (horizontal flip), E_slow (0.75×), F_fast (1.25×). Speed is changed by re-timing (same frames, frame rate × s; the extractor's 15 fps sampling then keeps 1/s as many frames); no interpolation, no aspect change.
- **Fixed:** the four validated fit-only checkpoints, the fusion weights (P1 0.75 / exemplar 0.25), ECDF references from the saved sel scores, threshold 0.4780, unchanged sentence features. Nothing is retrained or re-tuned.
- **Measured:** processing/extraction/feature/inference time, file size, frames, duration, pose/hand detection (all frames and active frames), score shifts, decision flips, accuracy / macro-F1 / AUC with a query-clustered bootstrap.
- **Cost estimate:** 6 extracted variants × 60 videos = 360 MediaPipe runs at ~1–3 s on CPU → about 5–10 min with 6 workers; scoring about 1–2 min on the GPU; disk < 200 MB. Cheap enough to run without further approval; nothing protected is touched.
- **Limitations known in advance:** 60 queries cannot establish generalisation; the models were trained on the current representation, so other variants are out-of-distribution for them.

## 5. Deliverable plan (within the 30-page limit)

| File | Content |
|---|---|
| `reports/WPP_ISL_PROJECT_REPORT_v1.0_2026-11-22.md` + `.docx` | main report, ≤ 30 pages, code walkthrough integrated |
| `reports/PREPROCESSING_DESIGN_JUSTIFICATION.md` | the 10 questions of the preprocessing task, answered from evidence |
| `reports/preprocessing_comparison/` | configuration, IDs, raw and summary CSVs, plots, frames, logs |
| `reports/SUPERVISOR_DEFENCE_QA.md` | viva / hostile-review questions with grounded answers |
| `reports/LEARNING_RESOURCES.md` | short verified video list |
