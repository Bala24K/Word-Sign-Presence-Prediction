# Word/Sign Presence Prediction for Indian Sign Language: a contrastive pose-based spotter and a controlled study of query preprocessing

**WSLP 2026 Shared Task 3 (WPP) · Project report · 22 November 2026**

All results in this report are **internal**: they are measured on the labelled training data with hash-based folds. The official validation and test labels are not available to us, and **no official score exists**. Every number is traceable to a file in the repository; the file is named where the number first appears.

<!-- toc -->

<!-- pagebreak -->

## Abstract

Word/Sign Presence Prediction (WPP) asks whether an isolated dictionary video of one Indian Sign Language (ISL) sign, the *query*, occurs anywhere in a longer continuous news video, the *sentence*.

**Method.** We extract body and hand landmarks with MediaPipe Holistic and turn every frame into 100 normalised numbers. A shared Transformer encoder (4 layers, 3.95 M parameters, trained from scratch) maps each frame into a 256-dimensional embedding space. The decision score is the best match between any sentence frame and the pooled query vector. The model is trained with binary cross-entropy plus a multiple-instance contrastive loss (MIL-NCE). The deployed system averages four independently trained seeds, uses mirror views to handle handedness, and fuses this score with a learned-space exemplar score.

**Results.** In 5-fold out-of-fold (OOF) validation over all 25,392 labelled pairs, the 2-seed system reaches accuracy 0.715, macro-F1 0.715 and ROC-AUC 0.803, against 0.591 for our earlier training-free system (Δ accuracy +0.123, 95% CI [0.093, 0.155] by query). Without the contrastive loss, the same network stays at chance (dev AUC 0.501).

**Preprocessing study.** A controlled study re-extracted 60 query videos under six preprocessing variants and scored them with the fixed deployed system on 622 labelled held-out pairs. No variant beat the current pipeline beyond the measured re-extraction noise. Removing the idle-frame trimming was the largest change and was negative (AUC −0.012). A crop that keeps hands and elbows equals the full frame in 59 of 60 videos.

## 1. Introduction, problem and objectives

### 1.1 The task

Each WPP item is a pair (`sentence_id`, `query_id`), and the system must output `is_present` ∈ {0, 1} (Figure 1).
- **A query** is a short studio recording of one sign, from a dictionary-style collection: about 4 s, 300 × 300 pixels.
- **A sentence** is a clip of continuous signing from a news broadcast.
- **The label is 1** if the query's sign is performed somewhere in the sentence, and 0 otherwise.

**This is sign spotting (search), not classification or translation:**
- **Not classification:** there is no fixed vocabulary of classes. Test queries can be signs never seen in training.
- **Not translation:** no sentence-level output is needed, only whether one sign occurs.
- **The hard part is time.** The sign occupies an unknown, short part of the sentence, is co-articulated with its neighbours, and is performed by a different signer, at a different speed and in a different domain (studio vs. news).

![Figure 1. One query sign is searched inside a longer sentence. The yellow column is where the learned similarity is highest (real model output for a positive dev pair; the bottom curve is the per-frame similarity to the pooled query vector, and its maximum is the decision score σ).](../demo/visualizations/model_similarity_maps.png){width=88%}

### 1.2 Objectives and scope

1. Build a WPP system that is clearly better than our earlier training-free baseline, with an honest internal evaluation.
2. Make it reproducible and auditable: fixed folds, saved predictions, byte-identical regeneration of submissions.
3. Explain and defend every design decision with code-level evidence, and test the query-preprocessing choices in a controlled experiment (Section 10).

**Out of scope:** official scores (no labels), temporal localisation (no timing labels), and translation.

## 2. Dataset and input/output formats

| Split | CSV | Rows | Unique pairs | Queries | Sentences | Labels |
|---|---|---|---|---|---|---|
| train | `data/raw/train/train_dataset_final.csv` | 25,432 | 25,392 | 1,410 | 7,857 | `is_present` |
| val | `data/raw/val/val_WPP.csv` | 1,413 | 1,413 | 576 | 1,258 | none |
| test | `data/raw/test/test_WPP.csv` | 1,413 | 1,412 | 555 | 1,266 | none |

**Annotations and videos:**
- **CSV columns:** `sentence_id, query_id[, is_present]`. Example training row: `vHvDLQyGrNQ_clip_10, KUos8ipkeL, 1`.
- **Duplicates:** `wpp.data.load_split` removes duplicate pairs. There are 40 in train, none with conflicting labels.
- **Balance:** the training labels are balanced (50.1% positive).
- **Video lookup:** `video_index()` maps (kind, id) to the `.mp4` path by searching every split folder.
- **Video format:** every video we sampled is 300 × 300 pixels.

**Stored landmarks** (one compressed NPZ per video, `data/processed/features/holistic_v1/{query,sentence}/<id>.npz`, 811 MB in total; see Section 3):

| Array | Shape | Content |
|---|---|---|
| `pose` | (T, 33, 4) | x, y, z, visibility per body landmark |
| `lh`, `rh` | (T, 21, 3) | x, y, z per hand landmark |
| `face` | (T, 27, 3) | a subset of the 478 face-mesh points (stored, not used by the model) |
| `fps`, `src_fps`, `n_src_frames` | scalars | sampling rate after sub-sampling, original rate, original frame count |

**Submission format:**
- The file has exactly `sentence_id, query_id, is_present`, with 1,413 rows in the official order and values in {0, 1}.
- `wpp.submission.validate_submission` checks all of this, plus identical predictions for the one duplicated test pair.

### 2.1 Project structure and execution flow

Figure 2 traces the real call graph, from CSV and video to the submission file.
- **Executable entry points** are the files under `scripts/`.
- **The library** is `src/wpp/`.

| Package or file | Role |
|---|---|
| `src/wpp/data.py`, `splits.py` | loading, de-duplication, video lookup, hash folds |
| `src/wpp/extract.py` | MediaPipe extraction |
| `src/wpp/preprocess.py`, `features_cache.py` | 100-number features, in-memory cache |
| `src/wpp/contrastive.py` | model and MIL-NCE loss |
| `src/wpp/exemplar.py`, `ensemble.py`, `submission.py`, `metrics.py` | exemplar selection, ECDF, validation, metrics |
| `scripts/train_contrastive.py`, `eval_contrastive.py`, `p1_infer_split.py`, `learned_exemplar.py`, `fuse_candidates.py`, `fuse_alldata.py` | training, scoring, fusion |

![Figure 2. Execution flow and call graph. Arrows follow the data; box text names the actual script and function.](report_figures/F1_pipeline_callgraph.png)

## 3. MediaPipe landmark extraction

**What happens** (`src/wpp/extract.py`, `extract_video`):
1. **Decode.** OpenCV opens the MP4 and reads frames in order.
2. **Sample.** A frame is kept whenever its index passes the next multiple of `step = src_fps / 15`, which gives about 15 frames per second. A 25 fps video keeps 3 frames in every 5.
3. **Detect.** Each kept frame is converted from BGR to RGB, wrapped as an `mp.Image`, and passed to `HolisticLandmarker.detect_for_video(image, timestamp_ms)`, with `timestamp = ts_base + round(i × 1000 / src_fps)`.
4. **Store.** Results are stacked into the arrays of Section 2 and saved with `np.savez_compressed` to a temporary file. The file is then renamed atomically, so a partly written file never counts as cached (`process_one`, `is_valid_cache`).

**VIDEO mode.** The landmarker runs in `RunningMode.VIDEO`. It tracks landmarks from one frame to the next, so the next detection can start from the previous one. That is why timestamps must increase strictly; `process_one` keeps a per-process clock that jumps 10 s between videos. Tracking makes the output depend slightly on the sequence of frames, so re-extracting a video is close to the cache but not bit-identical. Section 10 measures this.

**What MediaPipe returns:**

| Part | Points | Each point |
|---|---|---|
| Pose (BlazePose [24]) | 33 | x, y normalised to [0, 1] of image width/height (values outside [0, 1] are estimates beyond the frame); z = depth estimate relative to the hip midpoint, roughly on the x scale; visibility ∈ [0, 1] |
| Each hand (MediaPipe Hands [25]) | 21 | x, y as above; z = depth relative to the wrist |
| Face mesh | 478 | we store 27 (lips, brows, eyes, nose) |

**Hand point numbering:** 0 = wrist; 1–4 = thumb (4 = tip); 5–8 = index (5 = knuckle, MCP); 9–12 = middle; 13–16 = ring; 17–20 = little finger.

**The 7 pose points used:** 0 nose, 11/12 left/right shoulder, 13/14 elbows, 15/16 wrists (`BODY_IDX`).

![Figure 3a. All 33 MediaPipe pose landmarks on a real query frame (BCg3zE796A, frame 17); the 7 used by the model are highlighted. Points 23–32 (hips, legs, feet) lie outside the frame; MediaPipe still estimates them, with visibility 0.49–0.50 for the hips and at most 0.04 for the legs and feet. "L" is the signer's left, which appears on the right of the image.](report_figures/F7_pose33.png){width=92%}

**Missing detections.** If a part is not detected in a frame, `_arr` fills its rows with NaN. Nothing is invented at this stage.

**MediaPipe output vs. our features.** MediaPipe does **not** produce the 100 numbers. It produces 33 + 21 + 21 + 478 points with 3–4 values each; the 100-number vector is our feature engineering (Section 4).

**Hand detection is the weakest part of the input:**
- **Over all frames:** hands are found in 93% / 92% (left/right) of sentence frames, but only 32% / 46% of query frames.
- **During signing:** after idle trimming (Section 4), at least one hand is found in 81% of query frames (`reports/contrastive/query_hand_detection_active_frames.json`).
- **Why the gap is smaller than it looks:** the overall query figure includes the rest frames before and after the sign, when the hands are lowered and often out of view. Many signs are also one-handed.

![Figure 3. Hand detection rates in query and sentence videos (all frames, cached landmarks).](figures/presentation/fig_hand_detection.png){width=62%}

## 4. Feature engineering: from landmarks to 100 numbers per frame

`wpp.preprocess.featurize(h, FeatConfig(), is_query)` builds the model input. The default configuration is `normalize=True, hands_local=True, face=False, velocity=False, trim_query=True, trim_margin=2`. Figure 4 shows which landmark fills which column.

![Figure 4. Every landmark the model uses, on a real frame, labelled with its feature columns: body 7 × 2 = 14, left hand 21 × 2 = 42, right hand 21 × 2 = 42, two detection flags: 100.](../demo/visualizations/feature_overlay_labeled_query_BCg3zE796A_t17.png)

The steps, in execution order:

1. **Query idle trimming (`active_range`, queries only).**
   - Let *y_sh* be the median shoulder-midpoint height and *w_sh* the median shoulder width over the video.
   - A frame is active if a hand is detected and its wrist satisfies y < *y_sh* + 1.6 *w_sh*. Image y grows downwards, so the hand must be raised above a line 1.6 shoulder widths below the shoulders.
   - Keep the first to the last active frame, plus 2 frames on each side. If fewer than 3 frames are active, keep everything.
   - *Why:* dictionary videos start and end with the hands at rest, and those frames match nothing in a sentence.
   - *Effect:* median query length 57 → 34 frames; the controlled test is in Section 10.
2. **Select and keep x, y (`[..., :2]`).**
   - z is dropped here: MediaPipe's z is a single-camera depth estimate.
   - We measured z as 2–5× noisier than x/y in these videos. In a controlled training test, adding all z lowered dev AUC by 0.022 [0.040, 0.006] (`reports/z_experiment/`).
3. **Fill gaps (`_interp`).**
   - Per coordinate, missing frames are linearly interpolated over time from detected frames; the ends hold the nearest value.
   - A part never detected becomes all zeros.
4. **Body frame.**
   - The 7 body points are expressed relative to the shoulder midpoint (per frame) and divided by the median shoulder width (one number per video).
   - Result: 14 numbers that do not depend on where the signer stands or how large they appear.
5. **Hand frame.**
   - Each hand's 21 points minus its own wrist, divided by the median wrist-to-middle-knuckle distance (point 9) over the video.
   - Result: 42 numbers per hand describing hand *shape*, independent of hand position and size. Position is already in the body wrists (columns 10–13).
   - The wrist's own two numbers are therefore always 0.
6. **Detection flags.** One number per hand: 1 if MediaPipe really detected the hand in that frame, 0 if it was filled in. This tells the model which hand values are real.
7. **Safety.** `np.nan_to_num`, then `float32`.

**Worked example** (query `BCg3zE796A`, frame 17; values checked against the real output):
- **Body frame.** The shoulders are at (0.704, 0.460) and (0.305, 0.449), so their midpoint is (0.504, 0.454). The median shoulder width over the trimmed video is 0.429.
- **Nose (columns 0–1).** The nose at (0.498, 0.263) becomes ((0.498 − 0.504) / 0.429, (0.263 − 0.454) / 0.429) = **(−0.016, −0.446)**: just left of centre, about half a shoulder width above the shoulders.
- **Right index fingertip (point 8, columns 72–73).** It is (1.526, −1.114) hand lengths from the right wrist.

**Final shapes.** A query becomes X_q ∈ ℝ^(T_q × 100), with mean T_q ≈ 35 after trimming. A sentence becomes X_s ∈ ℝ^(T_s × 100).

**Standardisation** (`train_contrastive.py`):
- **Statistics:** the per-column mean and standard deviation (clamped ≥ 0.001) of all frames of the **first 500 unique fit sentences**.
- **Use:** they are stored in each checkpoint and applied to every input as (x − mean) / std.
- **No leakage:** no sel, dev, val or test video contributes.

**Caching:** landmarks are cached on disk. The 100-number features are recomputed in memory by `FeatureStore.get` (about 1 ms per video) and memoised per run. A configuration change therefore never reads stale features.

## 5. Model architecture

### 5.1 Encoder

`ContrastiveSpotter` (`src/wpp/contrastive.py`) has **3,952,643 parameters**. It contains one `SpotEncoder` with *shared* weights for both videos; only a learned *domain embedding* tells it which kind of video it is reading (0 = sentence, 1 = query). Figure 5 gives the shapes.

![Figure 5. SpotEncoder, step by step, with tensor shapes.](report_figures/F2_encoder_shapes.png)

**What each part does and why:**
- **Stem** (Linear 100→256, GELU [27], Dropout 0.1, Linear): maps the 100 numbers into a 256-dimensional working space.
- **Temporal convolution** (`Conv1d`, kernel 5, 8 groups, GELU, LayerNorm [28], residual):
  - Each frame sees ±2 neighbouring frames, which gives motion context cheaply before attention.
  - Padded frames are zeroed before the convolution.
- **Positional embedding** (`pos`, learned, up to 512 frames): attention by itself ignores order. A per-index vector, added to each frame, lets the model use temporal order.
- **Domain embedding** (`dom`): lets the shared encoder adapt to studio vs. news video.
- **Transformer** (`nn.TransformerEncoder`, 4 layers, pre-norm [29], 8 heads × 32 dims, feed-forward 1024, GELU):
  - Self-attention [17] lets every frame gather information from every other frame of the same video, weighted by learned relevance.
  - The `src_key_padding_mask` stops padding from being attended to.
  - It is **PyTorch's standard implementation** [30], trained from scratch. Nothing is pretrained apart from MediaPipe.
- **Outputs:**
  - Frame embeddings z = L2-normalise(h): unit vectors, so a dot product is a cosine similarity.
  - A pooled vector v = normalise(Σ_t w_t h_t), with attention-pooling weights w = softmax(Linear(h)) over valid frames.

Figure 6 shows real attention weights. Several frames attract attention from the whole clip; that is learned behaviour, not a design rule.

![Figure 6. Real self-attention weights (8 heads averaged) of model P1b_pair_s0_e40 for one 94-frame sentence, layers 1–4.](report_figures/F5_attention_real.png)

**"Four models" ≠ "four layers".**
- The deployed system has **four independently trained models**: seeds 0–3 (`P1b_pair_s0/s1_e40`, `X1_pair_s2/s3_e40`), averaged at inference.
- **Each** of them contains a **4-layer** Transformer encoder.
- The two "fours" are unrelated: one is an ensemble size, the other a depth.

### 5.2 Matching: from embeddings to a score

Figure 7 shows what happens after encoding.

![Figure 7. The matching head used in training, and the deployed decision score σ.](report_figures/F3_matching_head.png)

1. **Similarity matrix.** A = z_s z_qᵀ ∈ ℝ^(T_s × T_q) (code: `A = zs @ zq.transpose(1, 2)`). Each cell is the cosine similarity between sentence frame t and query frame j. A bright vertical band means a stretch of the sentence that resembles the whole query (Figure 1).
   - This is a matrix of **learned embedding** similarities, not a landmark heatmap.
2. **Soft alignment trace.**
   - For each sentence frame, a softmax **over query frames**: `softmax(-1)` over the T_q axis, sharpened by a learned inverse temperature e^s, initialised to 10.
   - It weights that frame's similarities: a[t] = Σ_j softmax_j(e^s A[t, j]) A[t, j].
   - The softmax runs over the query axis because the question for each sentence frame is "which part of the sign do I look like?". The result a ∈ ℝ^(T_s) is high where some part of the query is matched.
3. **Multi-scale multiple-instance pooling.**
   - Moving averages of a over windows of 1, 5, 9, 17 and 33 frames, each followed by a maximum over time. This gives "the best-matching stretch" at five durations, because a sign may last a few frames or a second.
   - Plus the mean of the top-5 values of a, the mean of a, and the global maximum of A: 8 numbers.
4. **Cross-attention** (`nn.MultiheadAttention`, 8 heads). The pooled query vector v_q attends over the sentence frames and returns c ∈ ℝ^256. The head receives [c, v_q, c ⊙ v_q, c − v_q] (1,024 numbers).
5. **Head MLP.** 1,032 → 256 → 1 gives a logit, trained with BCE.

**The deployed score is σ, not the head's logit:**
- σ = max_t ⟨z_s[t], v_q⟩: the best cosine match between any sentence frame and the pooled query (`eval_contrastive.scores`).
- **It was chosen on sel, not by hand.** For model P1b_pair_s0_e40, sel AUC is 0.764 for the head, 0.775 for σ, and **0.791 for σ with mirror views** (`reports/contrastive/P1b_pair_s0_e40_eval.json`).
- **The head is still essential in training:** its BCE loss trains the encoder, and its sel AUC selects the checkpoint epoch.

**Mirror views** (`p1_infer_split.py`):
- σ is computed four times: plain, both videos mirrored, only the query mirrored, only the sentence mirrored. Mirroring flips x and swaps the left- and right-hand blocks and flags (`train_model.mirror`).
- p1_sigma_handmax = max((plain + both) / 2, (query-mirrored + sentence-mirrored) / 2).
- *Why:* a signer may use the other dominant hand. The second term compares the two videos with their handedness reversed.

## 6. Contrastive learning and MIL-NCE

### 6.1 Why BCE alone was not enough

**The measured problem.** Trained with BCE only, for the full 30 epochs, the same network stays at chance: dev AUC 0.501 for the head, 0.528 for σ (`P1a_pair_noNCE_full_s0`). Adding MIL-NCE gives 0.717 for the head and **0.756 for σ with mirror views** (`P1a_pair_s0`), with everything else identical (Figure 8).

**Our explanation (a hypothesis consistent with the measurement):**
- A yes/no label gives one bit per pair, about a sentence of 50–200 frames.
- It never says *which* frames contain the sign, so the gradient is spread over every frame.
- The contrastive loss instead asks for the best-matching frame of a true pair to be closer than the best-matching frames of other pairs. That gives the encoder a direct, frame-level target.

![Figure 8. Contrastive-loss ablation (same model, 30 epochs): BCE only stays at chance; BCE + 0.3 · MIL-NCE learns.](figures/presentation/fig_p1_nce_ablation.png){width=70%}

### 6.2 The implementation, line by line (`mil_nce`, contrastive.py:85–101)

1. `P = nonzero(y > 0.5)`: only the **positive** pairs of the batch take part. If fewer than two exist, the loss is 0 for that batch, because a contrast needs at least one negative.
2. `sig[i, j] = max_t ⟨z_s,i[t], v_q,j⟩` (`einsum("itd,jd->ijt")`, padding masked, max over t):
   - the best match of positive sentence *i* against positive query *j*;
   - the diagonal holds the true pairs; the off-diagonal cells are *in-batch negatives*.
   - Taking the **maximum over time is the multiple-instance step.** The sentence is a "bag" of frames, and only its best frame has to match. This is the MIL-NCE idea of Miech et al. [18].
3. **Mask false negatives** (`bad[i, j]`). An off-diagonal cell is excluded if:
   - query *j* is the same sign ID as query *i*; or
   - (sentence *i*, query *j*) or (sentence *j*, query *i*) is a known positive in the **training labels** (`pos_pairs`, built from fit labels only).
   - *Why:* pushing apart a pair that truly matches would teach the wrong thing. Figure 9 shows a real case, where two query IDs are near-duplicates of the same sign.
4. `logits = sig / τ`, with τ = 0.07. Masked cells are set to −10⁴, so they vanish in the softmax. A small τ sharpens the softmax, so the closest negatives dominate the loss.
5. **Loss** = ½ [CE(logits, diagonal) + CE(logitsᵀ, diagonal)]. This is the InfoNCE form [26], computed in both directions: each sentence must pick its query, and each query its sentence.

![Figure 9. Real MIL-NCE computation for 8 positive training pairs (model P1b_pair_s0_e40). Left: σ_ij; masked cells are known or same-sign positives (pairs 0 and 1 share a query; sentences 0 and 1 are also labelled positive for query 2, a near-duplicate sign). Right: row softmax of σ/τ; the loss pushes probability onto the diagonal.](report_figures/F6_milnce_real.png)

### 6.3 Total objective

L = BCE(head logit, ỹ) + 0.3 · MIL-NCE, with label smoothing ỹ = 0.9 y + 0.05.
- **BCE** trains the head and gives every pair, including negatives, a signal.
- **MIL-NCE** shapes the embedding space that σ uses.
- **The 0.3 weight** is the script's default (`--nce-weight`). The only other value ever run was 0, for the ablation (28 of the run configurations use 0.3, two use 0). It was not tuned, and we do not claim it is optimal.

## 7. Training, inference and fusion

**Training** (`scripts/train_contrastive.py`; exact arguments in `reports/experiments/<run>/config.json`):

| Setting | Value |
|---|---|
| Optimiser | AdamW [12], learning rate 3·10⁻⁴, weight decay 0.02, gradient clipping 1.0 |
| Schedule | linear warm-up over 5% of steps, then cosine decay [21] |
| Precision | bfloat16 autocast on the GPU |
| Batch, epochs | 32 pairs, 40 epochs (validated runs); early-stopping patience 8 or 100, never triggered |
| Averaging | exponential moving average of weights (0.999); the EMA copy is evaluated and saved |
| Checkpoint | the epoch with the best sel AUC of the head (all-data runs: the last epoch) |
| Augmentation (`PairSet`, training only) | query resampled to 0.8–1.25× length, sentence 0.9–1.1×; both mirrored with p = 0.5 (one decision per pair); Gaussian noise σ = 0.02 / 0.01; one query hand blanked with p = 0.1 |
| Length caps | queries resampled to ≤ 64 frames, sentences to ≤ 192 (training and scoring) |
| Run time | about 37 min per model on one RTX 4060 laptop GPU |

**Exemplar component** (`scripts/learned_exemplar.py`):
1. For a pair (s, q), take up to 8 positive and 8 negative *training* sentences of the same query. The target sentence and every clip of its broadcast are excluded (`select_exemplars`).
2. In each exemplar, locate the sign at t* = argmax_t ⟨z_E[t], v_q⟩ and average z_E over t* ± 1. This gives an "instance" embedding of the sign as it looks in news video.
3. The score is the mean similarity of s to the positive instances minus the mean similarity to the negative instances.
- **Label pools:** sel pairs use fit labels; dev pairs use fit + sel; val/test use all training labels.
- **Availability:** about 98% of val/test pairs have exemplars.

**Fusion and threshold** (Figure 10; `fuse_candidates.py`):
1. **Seed ensemble.** Each model's p1_sigma_handmax is z-scored with that model's own sel mean and standard deviation, then the four are averaged. The same is done for the exemplar score.
2. **Percentiles.** Each component becomes a percentile through an ECDF of its sel scores, so the two components share a scale.
3. **Weights.** Chosen on a 0.25-step simplex grid by **sel AUC**. The result, P1 0.75 + exemplar 0.25, was the same in all 5 CV folds. The older training-free system received weight 0, so it plays no part.
4. **Threshold.** The fused percentile threshold that maximises **sel accuracy**: 0.4780 for the 4-seed candidate.

![Figure 10. Inference and fusion of the deployed 4-seed candidate.](report_figures/F4_fusion.png)

**Two submission candidates exist; their status differs:**

| Candidate | Models | Threshold | Internal evidence |
|---|---|---|---|
| `CANDIDATE_P1_4seed` | 4 seeds trained on the fit fold (70%) | 0.4780, chosen on sel | fold-0 dev: accuracy 0.719, AUC 0.807 |
| `CANDIDATE_P1_ALLDATA_4seed` | the same recipe trained on all 25,392 pairs, last epoch | rate-matched to the 4-seed file: val 0.43676, test 0.43870 | **none possible** (no held-out data); audit 12/12 PASS (`reports/alldata/AUDIT.json`) |

## 8. Evaluation methodology

### 8.1 Folds and protocols

`wpp.splits` assigns folds by hashing a key with md5 (salt `wpp2026`): dev 20%, sel 10%, fit 70%. The split is deterministic and order-independent.
- **Pair protocol (primary).** The key is (sentence, query). Videos recur across folds, as they do between the official train and val/test sets (99.6% of val/test queries also appear in train).
- **Query-grouped protocol.** The key is the query, so dev signs are unseen in training.
- **Source protocol.** Whole broadcasts are held out.
- **5-fold OOF.** `pair_cv0–4` rotates the dev band. Each fold trains 2 seeds on its fit part, chooses weights and threshold on its sel part, and predicts its dev part. The pooled dev predictions cover all 25,392 pairs exactly once.

**Leakage controls:**
- Thresholds, weights and checkpoints are chosen on sel only.
- Exemplars never use the target sentence or its broadcast.
- The MIL-NCE mask uses fit labels only.
- Standardisation uses fit sentences only.
- No val/test labels exist for us.

### 8.2 Metrics

- **Accuracy**, **precision**, **recall** and **F1** at the chosen threshold.
- **Macro-F1:** the mean of the F1 of each class, so it is robust if the classes are unbalanced.
- **ROC-AUC [16]:** the probability that a random positive pair scores above a random negative one; independent of the threshold.

**Confidence intervals** come from a paired bootstrap [15] that resamples **queries**, because pairs that share a query are correlated.

**Example of reading a metric:** AUC 0.80 means that, given one present and one absent pair, the system ranks the present one higher 80% of the time. It says nothing about the threshold, which accuracy does.

## 9. Results (existing validated benchmark)

| System | Protocol | Accuracy | Macro-F1 | AUC | Source |
|---|---|---|---|---|---|
| Earlier training-free system (FINAL) | 5-fold OOF, pooled | 0.591 | 0.589 | — | `reports/cv/cv_summary.json` |
| **Contrastive candidate, 2 seeds** | **5-fold OOF, pooled** | **0.715** | **0.715** | **0.803** | same |
| Contrastive candidate, 2 seeds | fold-0 dev | 0.708 | 0.708 | 0.797 | `reports/PROJECT_STATUS.md` |
| Contrastive candidate, 4 seeds | fold-0 dev | 0.719 | 0.718 | 0.807 | `reports/contrastive/fusion_CANDIDATE_P1_4seed.json` |
| Single model, σ with mirror views | held-out broadcasts | 0.669 | 0.669 | 0.734 | `P1b_source_s0_e40_eval.json` |
| Single model (30 epochs) | unseen signs (query-grouped) | 0.611 | 0.610 | 0.665 | `P1a_qgroup_s0_eval.json` |

**Main comparisons:**
- **Against the earlier system:** Δ accuracy +0.123, 95% CI [0.093, 0.155] by query.
- **Per fold:** accuracy 0.708–0.729, AUC 0.796–0.814 (Figure 11).
- **4 seeds vs. 2 on fold 0:** +1.1 accuracy points [0.3, 1.9]. This is measured on fold 0 only; the 5-fold OOF figures above are for the 2-seed system.

![Figure 11. Five-fold out-of-fold results per fold.](figures/presentation/fig_p1_cv_folds.png){width=70%}

**Rejected experiments, with the evidence:**

| Experiment | Result | Why rejected |
|---|---|---|
| Larger network (12.1 M parameters) | dev AUC 0.694 vs 0.782 | worse |
| s-norm of the network score | worse in 10 of 10 models | the network's scores are already comparable between videos |
| Speed test-time augmentation (0.8×/1.25×) | ±0.001 AUC | no effect |
| Stacking with video-level features | +1.6 points on pair folds, +0.4 when fully video-disjoint | learned a recurring-video shortcut |
| Zoom / shear / crop augmentation | no sel gain; worse hand detection on raw frames | no benefit |
| Adding depth z | −0.022 AUC (quick test, 15 epochs, one seed) | noisier than x, y |

## 10. Controlled study of query preprocessing

### 10.1 Question and design

**Question.** Is the current query preprocessing justified, compared with sensible alternatives? "Current" means: full frame, about 15 fps, MediaPipe, **temporal idle trimming**. There is no spatial crop anywhere in the pipeline.

**Subset.**
- 60 query videos, chosen deterministically (`numpy` seed 0).
- Stratified by length tertile × hand visibility during signing (below or above the median), 10 per stratum.
- Drawn from the queries that have at least one positive and one negative pair in the fold-0 **dev** band.
- Their 622 dev pairs (52.7% positive) were never training pairs for the fit-only models.

**Variants.** Each was re-extracted from a transformed video with a fresh landmarker, except A, which reuses B's landmarks:

| ID | Variant | Purpose |
|---|---|---|
| B | current (original file, fresh extraction) | reference |
| B_cache | the cached landmarks the system was evaluated on | control: re-extraction noise |
| R | identity re-encode with the experiment's encoder | control: encoder effect |
| A | B without idle trimming | tests trimming |
| C | upper-body square crop (nose, shoulders, elbows, wrists, hands, 10% margin), resized to 300 × 300 | tests a tighter view |
| D | horizontal mirror | robustness (a mirror can change meaning) |
| E / F | 0.75× / 1.25× speed by re-timing (same frames, frame rate × s; no interpolation, no aspect change) | robustness to speed |

**Fixed for every variant:**
- the four fit-only checkpoints, the mirror views and the exemplars (pool = fit + sel labels);
- the seed z-scores and ECDFs from the **saved** sel scores;
- the weights 0.75 / 0.25 and the threshold 0.4780;
- the cached sentence features.

Nothing was retrained or tuned.

**Pipeline check.** On B_cache, the experiment's scoring code reproduces the saved validated scores for all 622 pairs (largest difference in the fused score 0.0006; every decision identical; `scoring_sanity.json`).

### 10.2 Results

![Figure 12. The same source frame in every variant, with that variant's own MediaPipe landmarks (query V50N4KkxHX).](preprocessing_comparison/V1_variants_grid.png)

![Figure 13. (a) Hand detection over all frames; (b) AUC change vs. the current pipeline with 95% query-bootstrap CIs; (c) per-pair change in the fused score.](preprocessing_comparison/fig_results.png)

| Variant | Any hand, all frames | Any hand, frames used | Decisions changed (of 622) | Accuracy | AUC | Δ AUC [95% CI] | MediaPipe s/video |
|---|---|---|---|---|---|---|---|
| B current | 0.482 | 0.806 | — | 0.789 | 0.894 | — | 3.14 |
| B_cache (control) | — | 0.800 | 14 | 0.799 | 0.897 | +0.003 [−0.001, 0.011] | cached |
| R re-encode (control) | 0.476 | 0.799 | 10 | 0.793 | 0.893 | −0.001 [−0.006, 0.002] | 2.69 |
| A no trimming | 0.482 | 0.482 | **53** | 0.775 | 0.882 | **−0.012 [−0.038, 0.000]** | 3.14 |
| C upper-body crop | 0.476 | 0.797 | 12 | 0.796 | 0.894 | +0.001 [−0.004, 0.006] | 3.57 |
| D mirror | 0.474 | 0.799 | 33 | 0.794 | 0.890 | −0.004 [−0.015, 0.003] | 3.88 |
| E slow 0.75× | 0.482 | 0.824 | 22 | 0.789 | 0.891 | −0.003 [−0.014, 0.005] | 5.10 |
| F fast 1.25× | 0.478 | 0.782 | 12 | 0.802 | 0.897 | +0.004 [−0.001, 0.014] | 2.98 |

**Findings:**
1. **Noise floor.** Re-extracting identical video changes 10–14 decisions (the R and B_cache controls). Effects of this size are not evidence.
2. **Trimming is justified.**
   - Removing it changes 53 decisions, lowers AUC by about 0.012 (CI reaching zero) and accuracy by 1.5 points.
   - It also halves the share of frames with a detected hand (0.482 vs 0.806).
   - Figure 14 shows the mechanism on a real positive pair: with trimming, the matching band is sharper and σ is higher (0.811 vs 0.726).
3. **A spatial crop is pointless in this data.** The box needed to keep elbows, wrists and lowered hands is the **whole frame in 59 of 60 videos**, so C ≈ R in every measurement. This also explains the earlier null result of an 80-video signer-crop/upscale study.
4. **Mirror and speed** move scores (D: 33 decisions) but do not improve them. The system already handles both: mirror views at inference, mirror and speed augmentation in training.
   - F's +1.3-point accuracy (CI [0.3, 2.9]) is no larger than the B_cache control (+1.0), comes with no AUC gain, and is one of seven comparisons. We do not claim it.
5. **Detection failures come from the image.** Figure 15 shows motion blur and hands seen edge-on. The same frame can flip between detected and not detected under re-encoding alone, so re-framing does not fix them.
6. **Cost.**
   - Speed variants change extraction time in proportion to the frames kept (E: +62%; F: −5%).
   - Every transform needs a re-encode (about 0.15 s per video).
   - Scoring took 8–10 s per variant for 622 pairs on the GPU.

![Figure 14. Learned similarity matrix for one positive dev pair with and without idle trimming (model P1b_pair_s0_e40).](preprocessing_comparison/V4_similarity_trim.png){width=92%}

![Figure 15. Detection failures: frames inside the signing range of the three sampled queries with the lowest hand detection, in four variants.](preprocessing_comparison/V3_detection_failures.png){width=80%}

**Limitations of the study:**
- **Small sample:** 60 queries and one fold, so the intervals are wide.
- **Easier than average:** the sample is easier than full dev (0.79 vs 0.72 accuracy), because eligible queries have several dev pairs. Only the differences matter.
- **Out-of-distribution:** the models were trained on the current representation, so a different representation may be penalised for being unfamiliar rather than worse. A per-variant retrain would remove this; for trimming it is the next experiment.
- **Seen videos:** the models have seen these query *videos* in other training pairs.
- **No metadata:** no signer or background metadata exists, so neither could be stratified.

## 11. Test cases

| Test (file) | Input | Expected | Observed |
|---|---|---|---|
| `test_forward_shapes_and_padding_invariance` (contrastive) | random batches, extra padding | logits of shape (B,), unchanged by padding | pass |
| `test_mil_nce_random_is_near_log_n_and_masks_known_positives` | random embeddings, known-positive pairs | loss ≈ log n; masked pairs excluded | pass |
| `test_mil_nce_prefers_aligned_embeddings_and_has_gradient` | aligned vs. random embeddings | lower loss when aligned; finite gradient | pass |
| `test_zoom_is_exactly_cancelled_by_normalisation` (augment) | zoomed landmarks | identical features | pass |
| `test_every_pair_in_dev_exactly_once_and_folds_disjoint` (splits) | training CSV, 5 folds | every pair in exactly one dev band | pass |
| `test_exemplar_selection_excludes_target_and_source_and_is_deterministic` (final) | a pair and the label pool | never the target or its broadcast; same result twice | pass |
| `test_submission_validation_duplicate_rows_and_join_expansion` | malformed submissions | errors reported | pass |
| Experiment check B_cache vs. saved (`scoring_sanity.json`) | cached landmarks | saved fused scores | max diff 0.0006, 622/622 decisions equal |
| Default features unchanged after the z-switch code (`reports/z_experiment/`) | 300 videos | byte-identical arrays | identical |
| All-data audit (`scripts/audit_alldata.py`) | candidate files | 12 checks | 12/12 PASS |

All 30 unit tests pass (`for t in tests/test_*.py; do python $t; done`).

## 12. Discussion and limitations

**What made the difference:**
- **The contrastive loss**, not the input. The same features and network go from chance (BCE only) to 0.756 AUC with MIL-NCE.
- **This corrects our own earlier claim** that pose input was too weak for learned models.
- **The next gains came from cheap, well-understood steps:** mirror views, seeds and exemplars.

**Threats to validity:**
1. **Internal evaluation only.** Pair-protocol folds share videos, as the official split does. Unseen signs (0.611) and unseen broadcasts (0.669) are harder, and an official score could be lower.
2. **The all-data candidate cannot be measured.** It is expected to be at least as good as the 4-seed candidate (more data: +0.017 AUC from 70% → 80% data, X3), but this is not shown.
3. **No timing labels.** "Where the sign is" (the σ maximum) is an explanation aid, not a verified localisation.
4. **A re-implementation, not a reproduction.** We implemented the central idea of contrastive multiple-instance alignment [19] ourselves; we had no access to the authors' code.
5. **Labels probably derive from text.** An annotation shortcut exists (0.780 accuracy from text alignment); it was documented and **never used**.
6. **Some settings were not tuned:** the MIL-NCE weight 0.3, τ = 0.07, and the window scales.

## 13. Conclusion and future work

**Summary.** A Transformer encoder trained from scratch with MIL-NCE on 100 normalised landmark numbers per frame reaches 0.715 accuracy and 0.803 AUC in 5-fold internal validation, against 0.591 for our earlier system. The controlled preprocessing study supports the current query pipeline: full frame, idle trimming, original speed. Removing the trimming hurts, and the alternatives do not help beyond the noise floor.

**Next steps:**
1. 5-fold validation of the 4-seed gain.
2. A no-trimming *retrained* model, to separate representation from out-of-distribution effects.
3. A stronger hand detector for the 19% of signing frames without a hand.
4. Tuning the MIL-NCE weight and temperature.

## References

[1] WSLP 2026 Shared Task, Task 3: Word/Sign Presence Prediction. https://exploration-lab.github.io/WSLP-2026/task/
[2] Exploration-Lab. WSLP dataset, `Shared_task_WPP`. Hugging Face. https://huggingface.co/datasets/Exploration-Lab/WSLP
[6] Google AI Edge. MediaPipe Holistic Landmarker. https://ai.google.dev/edge/mediapipe/solutions/vision/holistic_landmarker
[12] I. Loshchilov, F. Hutter. Decoupled weight decay regularization. ICLR 2019. arXiv:1711.05101
[15] B. Efron, R. J. Tibshirani. An Introduction to the Bootstrap. Chapman & Hall, 1993.
[16] J. A. Hanley, B. J. McNeil. The meaning and use of the area under a ROC curve. Radiology 143(1):29–36, 1982.
[17] A. Vaswani et al. Attention is all you need. NeurIPS 2017. arXiv:1706.03762
[18] A. Miech, J.-B. Alayrac, L. Smaira, I. Laptev, J. Sivic, A. Zisserman. End-to-end learning of visual representations from uncurated instructional videos. CVPR 2020. arXiv:1912.06430
[19] Apurbo, Ali, Hasan. Multiple-Instance Contrastive Alignment for Pose-Based Sign Spotting. Proc. WSLP 2026. https://aclanthology.org/2026.wslp-1.8/
[21] I. Loshchilov, F. Hutter. SGDR: Stochastic gradient descent with warm restarts. ICLR 2017. arXiv:1608.03983
[23] C. Lugaresi et al. MediaPipe: A framework for building perception pipelines. arXiv:1906.08172
[24] V. Bazarevsky et al. BlazePose: On-device real-time body pose tracking. arXiv:2006.10204
[25] F. Zhang et al. MediaPipe Hands: On-device real-time hand tracking. arXiv:2006.10214
[26] A. van den Oord, Y. Li, O. Vinyals. Representation learning with contrastive predictive coding. arXiv:1807.03748
[27] D. Hendrycks, K. Gimpel. Gaussian error linear units (GELUs). arXiv:1606.08415
[28] J. L. Ba, J. R. Kiros, G. E. Hinton. Layer normalization. arXiv:1607.06450
[29] R. Xiong et al. On layer normalization in the Transformer architecture. ICML 2020. arXiv:2002.04745
[30] A. Paszke et al. PyTorch: An imperative style, high-performance deep learning library. NeurIPS 2019. arXiv:1912.01703

(Numbering follows the project's technical report, `reports/WSLP_2026_Technical_Report.md`, so references keep the same number across documents; entries not cited here are omitted.)

## Appendix A. Commands

```
# unit tests (30)
for t in tests/test_*.py; do .venv/Scripts/python $t; done
# landmarks (CPU) and one contrastive model (GPU, ~37 min)
.venv/Scripts/python scripts/extract_features.py
.venv/Scripts/python scripts/train_contrastive.py --name P1b_pair_s0_e40 --protocol pair --epochs 40 --patience 8 --seed 0
# 5-fold validation and candidate files
bash scripts/run_cv_queue.sh cpu; bash scripts/run_cv_queue.sh gpu; .venv/Scripts/python scripts/cv_evaluate.py
bash scripts/build_candidate.sh
# all-data candidate and audit
bash scripts/run_alldata_queue.sh; bash scripts/reproduce_alldata_inference.sh; .venv/Scripts/python scripts/audit_alldata.py
# preprocessing study (~6 min) and report figures
bash experiments/query_preprocessing/run_all.sh
.venv/Scripts/python experiments/report_figures/make_report_figures.py
# this report as DOCX
node tools/docs/md_to_docx_report.js reports/WPP_ISL_PROJECT_REPORT_v1.0_2026-11-22.md reports/WPP_ISL_PROJECT_REPORT_v1.0_2026-11-22.docx "WPP-ISL project report"
```

## Appendix B. Key configuration (`FeatConfig` and model)

| Item | Value | Where |
|---|---|---|
| Sampling | ~15 fps (`step = src_fps / 15`) | `extract.py` |
| Body points | 0, 11, 12, 13, 14, 15, 16 | `preprocess.BODY_IDX` |
| Trimming | wrist y < y_sh + 1.6 w_sh, margin 2, minimum 3 frames | `preprocess.active_range` |
| Feature size | 14 + 42 + 42 + 2 = 100 | `featurize` |
| Encoder | d = 256, 4 layers, 8 heads, FFN 1024, dropout 0.1, conv k = 5 / 8 groups, max length 512 | `contrastive.SpotEncoder` |
| MIL windows | 1, 5, 9, 17, 33; top-k = 5 | `ContrastiveSpotter.forward` |
| Loss | BCE (smoothing 0.1) + 0.3 · MIL-NCE (τ = 0.07) | `train_contrastive.py`, `mil_nce` |
| Fusion | P1 0.75 / exemplar 0.25; threshold 0.4780 | `reports/contrastive/fusion_CANDIDATE_P1_4seed.json` |
