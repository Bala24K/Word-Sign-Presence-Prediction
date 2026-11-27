<!-- titlepage -->

36b|FINAL YEAR PROJECT REPORT



28|Word/Sign Presence Prediction for Indian Sign Language

18|Session 2023-27


18|Name : Balaaditya Kamal
18|Section : A3
18|Roll no. : 002310501072
18|BCSE UG IV Sem-I

18|Submission Date: 22 November 2026
<!-- /titlepage -->

<!-- toc -->

<!-- pagebreak -->

## 1. Introduction, problem and objectives

### 1.1 The task and its motivation

Sign languages are complete natural languages with their own vocabulary and grammar, and Indian Sign Language (ISL) is used by a large Deaf community. Searching sign-language video for a particular word is still hard, because a signed word has no written form inside the video: to find it, a system has to recognise the movement itself. The WSLP 2026 Shared Task 3, *Word/Sign Presence Prediction* (WPP), turns this need into a well-defined problem.

Each item of the task is a pair of videos. The first, the *query*, is a short studio recording of one isolated ISL sign in the style of a dictionary entry (Figure 1). The second, the *sentence*, is a clip from an ISL news broadcast in which a signer produces continuous signing (Figure 2). The system must decide whether the query's sign is performed anywhere in the sentence, and its output for every (`sentence_id`, `query_id`) pair is a single binary label, `is_present`, which is 1 if the sign occurs and 0 if it does not.

![Figure 1. A real query video from the dataset (ID BCg3zE796A), shown as 8 frames spread over its 3.9 s. The signer starts and ends with the hands at rest; the sign itself occupies roughly 0.3–2.6 s. Green frames are the ones kept by our idle-frame trimming (Section 4); grey frames are discarded.](report_figures_v2/R1_query_frames.png)

The problem is therefore a form of *sign spotting*, that is, a search for one sign inside continuous signing. It differs from isolated sign classification, because there is no fixed list of classes and the queries at test time may be signs never seen during training. It also differs from translation, because no sentence-level output is required: only the presence of one sign matters.

Several properties of the data make the search difficult. The sign occupies a short and unknown part of the sentence, and it is co-articulated with the signs around it, so its start and end blend into its neighbours. It is also usually performed by a different person from the one in the query, at a different speed and in a different visual setting: the queries are recorded in a plain studio, while the sentences come from a news set with logos, inset pictures and captions. Figures 1 and 2 show this contrast on a real pair from the dataset.

![Figure 2. A real sentence video from the dataset (ID nXA9Qpj2z7E_clip_11), shown as 8 frames across the clip. The signer signs continuously; the news layout (logo, inset pictures, captions, black borders) differs from the studio queries. This sentence is labelled as containing the query sign of Figure 1.](report_figures_v2/R2_sentence_frames.png)

### 1.2 Objectives and scope

The project had three objectives. The first was to build a WPP system that is clearly better than our earlier training-free baseline and to measure it honestly with an internal validation protocol. The second was to make the system reproducible and auditable, so that every reported number and every submission file can be regenerated from the code. The third was to explain and defend each design decision with evidence from the code, including a controlled experiment on how query videos are preprocessed (Section 10).

Three things lie outside the scope of this work. Official scores cannot be reported, because the validation and test labels are not available to us; all results in this report are therefore internal (Section 8). Temporal localisation of the sign is not attempted, because the dataset has no timing labels, and translation is not part of the task.

## 2. Dataset and input/output formats

The data come from the WSLP 2026 release [1, 2]. Table 1 summarises the three splits.
- **Videos and labels.** The labelled training split contains 25,392 unique pairs built from 1,410 query videos and 7,857 sentence videos. Its labels are balanced: 50.1% of pairs are positive.
- **Duplicates.** `wpp.data.load_split` removes 40 duplicate training rows, none with conflicting labels.
- **No labels for val/test.** The validation and test splits contain only the two ID columns.
- **Video format.** Every video we inspected is 300 × 300 pixels. Queries are about 25 frames per second and sentences about 30.

**Table 1. Dataset splits (counts verified with `wpp.data.load_split`).**

| Split | CSV | Rows | Unique pairs | Queries | Sentences | Labels |
|---|---|---|---|---|---|---|
| train | `train_dataset_final.csv` | 25,432 | 25,392 | 1,410 | 7,857 | `is_present` |
| val | `val_WPP.csv` | 1,413 | 1,413 | 576 | 1,258 | none |
| test | `test_WPP.csv` | 1,413 | 1,412 | 555 | 1,266 | none |

Figure 3 shows more examples, one frame from each of four other queries and four other sentences.
- **The two video types look different.** Queries are recorded against a plain grey or white background, with one signer centred and facing the camera. Sentences come from news programmes, with a logo, inset images, captions and letter-box borders.
- **Signers differ** both between and within the two types.

These differences are part of why a model trained on raw pixels would struggle, and why we work with body and hand landmarks instead.

![Figure 3. Real frames from four other query videos (top) and four other sentence videos (bottom), with their dataset IDs; one middle frame per video. Queries are isolated studio recordings; sentences are news broadcasts with continuous signing.](report_figures_v2/R3_dataset_samples.png)

**Input/output formats:**
- **Annotation files.** CSVs with the columns `sentence_id, query_id[, is_present]`; example training row: `vHvDLQyGrNQ_clip_10, KUos8ipkeL, 1`.
- **Video lookup.** `wpp.data.video_index()` maps each ID to its `.mp4` file.
- **Landmark storage.** After extraction (Section 3), each video is stored as one compressed NPZ file in `data/processed/features/holistic_v1/`, with:
  - `pose` (T × 33 × 4: x, y, z, visibility);
  - `lh` and `rh` (T × 21 × 3 each);
  - `face` (T × 27 × 3, a subset of the face mesh that the model does not use);
  - the sampling metadata `fps`, `src_fps` and `n_src_frames`.
- **Submission files.** Exactly `sentence_id, query_id, is_present`, with 1,413 rows in the official order, checked by `wpp.submission.validate_submission`.

### 2.1 System overview and project structure

Figure 4 shows the whole system as a sequence of stages, each implemented by a specific module or script:
1. **Videos to landmarks.** `wpp.extract`.
2. **Landmarks to features.** `wpp.preprocess.featurize`, giving 100 numbers per frame.
3. **Scoring.** Four trained models (`wpp.contrastive.ContrastiveSpotter`, trained by `scripts/train_contrastive.py`) score each pair.
4. **Exemplar score.** `scripts/learned_exemplar.py` computes a second score from training examples.
5. **Fusion and submission.** The two scores are fused and thresholded (`scripts/fuse_candidates.py`), and the result is written as the submission CSV.

Folds for validation are assigned deterministically by `wpp.splits`.

![Figure 4. System pipeline. Each box names the module or script that implements the stage. Diagram drawn for this report; the editable source is reports/report_figures_v2/diagrams/D1_pipeline.drawio.](report_figures_v2/D1_pipeline.png){width=90%}

## 3. MediaPipe landmark extraction

### 3.1 How extraction works

Body and hand positions are obtained with Google's MediaPipe Holistic Landmarker [6, 23–25], run by `wpp.extract.extract_video`.
1. **Open and sample.** OpenCV opens the video and reads it frame by frame. To bring queries (about 25 fps) and sentences (about 30 fps) to the same time scale, the code keeps one frame every `src_fps / 15` source frames, about 15 frames per second.
2. **Detect.** Each kept frame is converted from OpenCV's BGR colour order to RGB and passed to the landmarker with a millisecond timestamp computed from its frame index.
3. **VIDEO mode.** The landmarker runs in *VIDEO mode*: it tracks the person from one frame to the next instead of detecting from scratch every time. This is why the timestamps must increase strictly.
4. **Store.** The results of all frames are stacked and saved to the NPZ file described in Section 2. The file is written to a temporary name first and then renamed, so an interrupted run never leaves a half-written file that looks complete.

**What the detector returns for each frame:**
- **Pose:** 33 body points (BlazePose [24]).
- **Hands:** 21 points for each hand (MediaPipe Hands [25]).
- **Face:** a 478-point face mesh, of which we store 27 points.

**Coordinates:**
- x and y are positions as fractions of the image width and height.
- z is the detector's estimate of depth, relative to the hips for the pose and to the wrist for the hands.
- Each pose point also has a visibility score between 0 and 1.

**Missing detections.** When a part (typically a hand) is not detected in a frame, its values are stored as NaN (not a number). Nothing is invented at this stage.

### 3.2 Actual detector output

Figures 5 and 6 show the real output of this extraction step on two dataset videos.
- **How they were made.** The detector was run with exactly the project's settings: the same model file, VIDEO mode, the same sampling. The results were drawn with MediaPipe's own drawing functions (`drawing_utils.draw_landmarks`) in their default style.
- **Panel (a)** is the unmodified frame.
- **Panel (b)** is everything the detector returned: the 33-point pose skeleton, both 21-point hands and the face-mesh contours.
- **Panel (c)** is the reduced set our preprocessing keeps: 7 pose points (nose, shoulders, elbows, wrists) and the two hands.
- **Frame alignment was checked numerically.** For these frames, the freshly detected coordinates agree with the stored NPZ values to within 0.008 of the image width for the pose and 0.021 for the hands (`mediapipe_output_check.json`). The small difference comes from VIDEO-mode tracking (Section 10).

![Figure 5. Actual MediaPipe Holistic output on query video BCg3zE796A, sampled frame 17 (t = 1.16 s): (a) original frame; (b) the detector's full output, drawn by MediaPipe's own utilities (pose 33 points, left hand 21, right hand 21, face 478); (c) the subset used by our features.](report_figures_v2/R4_mediapipe_query.png)

![Figure 6. Actual MediaPipe Holistic output on sentence video nXA9Qpj2z7E_clip_11, sampled frame 66 (t = 4.4 s); panels as in Figure 5.](report_figures_v2/R5_mediapipe_sentence.png)

### 3.3 How often hands are detected

Hand detection is the weakest part of the input. Over all frames of the cached data, a hand is found in about 93% of sentence frames but only 32% (left) and 46% (right) of query frames (Table 2). This difference is smaller than it first appears:
- Query videos begin and end with the hands lowered at rest, often out of view, and those frames count in the overall rate.
- Restricted to the frames in which the person is actually signing (after the trimming of Section 4), at least one hand is detected in 81% of query frames.
- Many signs use only one hand.

The remaining failures are mostly caused by motion blur and by hands seen edge-on (Section 10, Figure 20).

**Table 2. Hand detection rates (share of sampled frames; cached landmarks).**

| Video type | Left hand | Right hand | At least one hand |
|---|---|---|---|
| Sentence, all frames | 0.93 | 0.92 | — |
| Query, all frames | 0.32 | 0.46 | — |
| Query, signing frames only | 0.50 | 0.74 | 0.81 |

## 4. Feature preprocessing

The detector output is not used directly by the model. `wpp.preprocess.featurize` turns the landmarks of each frame into a vector of exactly 100 numbers, in the steps described below. The figures in this section are plotted from the real feature arrays of query BCg3zE796A.

### 4.1 Trimming idle frames (queries only)

A query video begins and ends with the signer at rest. Those frames carry no information about the sign and would match the resting moments of any sentence, so `active_range` removes them.
- **The rule.** A frame counts as active when the hand model has detected a hand whose wrist lies higher in the image than a line 1.6 median shoulder widths below the median shoulder midpoint.
- **What is kept.** Everything from the first to the last active frame, plus a margin of two frames on each side. If fewer than three frames qualify, the whole video is kept.
- **Sentences are never trimmed.**

Figure 8a shows the rule at work. For this signer the line lies below the bottom of the frame, so the trimming is driven by when the hands are detected. It keeps sampled frames 4–38 of 59, which are the green frames of Figure 1. Across the dataset, trimming reduces the median query length from 57 to 34 frames.

### 4.2 Body landmarks: shoulder-centred and scaled

**Selection.** Of the 33 pose points, the features keep 7: the nose, both shoulders, both elbows and both wrists (`BODY_IDX = [0, 11, 12, 13, 14, 15, 16]`). These carry the position of the head and arms. The hips, legs and feet lie outside the frame or are barely visible in these videos.

**Only x and y are kept**, and the depth value z is dropped:
- z is an estimate from a single camera.
- We measured it as two to five times noisier than x and y in these videos.
- In a controlled training test, adding it lowered dev AUC by 0.022 (`reports/z_experiment/`).

**Normalisation.** Each frame's body points are expressed relative to the midpoint of the two shoulders and divided by the shoulder width, using the median over the video. The result no longer depends on where the signer stands or how large they appear in the image.

Figure 7 compares the raw image coordinates of one frame with the resulting 14 feature values. In this frame the nose, at image position (0.498, 0.263), becomes (−0.016, −0.446): just left of the centre line and about half a shoulder width above the shoulders. The median shoulder width over the trimmed video is 0.429 of the image width.

![Figure 7. The 7 body landmarks of query BCg3zE796A, frame 17: (a) as returned by MediaPipe (fractions of the image size; y grows downwards); (b) the same points as feature columns 0–13, centred on the shoulder midpoint and measured in shoulder widths.](report_figures_v2/R6_body_norm.png)

### 4.3 Hand landmarks: wrist-relative and size-normalised

**Normalisation.** Each hand's 21 points are expressed relative to that hand's own wrist (point 0). They are then divided by the median distance from the wrist to the middle-finger knuckle (point 9) over the video.

**What the 42 numbers describe.** The shape of the hand, independent of where it is in the image and how large it appears (Figure 8b). The position of the hand is already carried by the body wrist points.

**A side effect.** The wrist's own two values are always zero.

![Figure 8. One right hand (query BCg3zE796A, frame 17): (a) as returned by MediaPipe in image coordinates; (b) the same hand as feature columns 56–97, measured from the wrist in units of hand length. The shape is unchanged; position and size are removed.](report_figures_v2/R7_hand_norm.png)

### 4.4 Missing values, detection flags and the final vector

**Filling gaps.** When a hand is missing in some frames, its coordinates are filled by linear interpolation in time between the nearest frames in which it was detected (`_interp`). Before the first detection and after the last, the nearest value is held. A hand that is never detected becomes zeros.

**Detection flags.** So that the model can tell real values from filled-in ones, two flags are added: one per hand, set to 1 in frames where MediaPipe actually detected that hand and to 0 otherwise.

Figure 9 follows the same signals through time:
- **(a)** the hand detections that drive the trimming;
- **(b)** a fingertip's detected positions and the interpolated gaps;
- **(c)** the resulting feature columns and the detection flag.

**The final vector.** Each frame has 7 × 2 body values, 21 × 2 values for each hand, and 2 flags: 14 + 42 + 42 + 2 = **100**. Finally, any remaining NaN is replaced by zero and the array is stored as 32-bit floats. A query therefore becomes a matrix of size T_q × 100 (about 35 frames on average after trimming), and a sentence a matrix of size T_s × 100.

![Figure 9. Landmark trajectories over query BCg3zE796A (yellow = frames kept by trimming): (a) wrist heights of the hands detected by the hand model, with the trimming line; (b) the right index fingertip, detected frames (dots) and interpolated values (dashed); (c) the corresponding model features and the right-hand detection flag.](report_figures_v2/R8_trajectories.png){width=88%}

### 4.5 Standardisation

Before entering the network, every column is standardised as (x − mean) / std. The statistics:
- are taken from all frames of the first 500 unique sentences of the training fold;
- are stored inside each model checkpoint;
- never use any validation, development or test video, so no information leaks from the evaluation data.

Landmarks are cached on disk; the 100-number features are recomputed in memory when needed (about 1 ms per video).

## 5. Model architecture

### 5.1 The encoder

Each model (`ContrastiveSpotter`, 3,952,643 parameters) contains one encoder, `SpotEncoder`, which reads a sequence of 100-number frames and turns every frame into a 256-dimensional embedding.
- **Shared weights.** The same encoder, with the same weights, reads both the query and the sentence, so the two end up in one common embedding space. A learned *domain embedding* tells it which kind of video it is reading.
- **Not pretrained.** The Transformer layers are PyTorch's standard `nn.TransformerEncoder` [17, 30], trained from scratch on our data.

Figure 10 shows the layers in order:
1. **Stem.** Maps the 100 numbers into a 256-dimensional working space.
2. **Temporal convolution** (kernel 5). Gives each frame information about its immediate neighbours (two frames on each side), which captures local motion cheaply.
3. **Position and domain embeddings.** A learned position embedding is added to each frame so the model can use temporal order, together with the domain embedding.
4. **Four Transformer layers** [17, 29]. In each, self-attention with 8 heads lets every frame collect information from every other frame of the same video, weighted by learned relevance. A feed-forward network then processes each frame. Padding frames are masked so they are never attended to.
5. **Two outputs:**
   - the **frame embeddings z**, scaled to unit length, so that a dot product between two of them is their cosine similarity;
   - a single **pooled vector v**, a weighted average of the frames with weights learned by an attention-pooling layer.

![Figure 10. The SpotEncoder, drawn from src/wpp/contrastive.py (lines 11–37). Editable source: diagrams/D2_encoder.drawio.](report_figures_v2/D2_encoder.png){width=72%}

Figure 11 shows the real attention weights of a trained model on one sentence. Several frames attract attention from the whole clip.

**Four models are not four layers.** The deployed system averages **four separately trained models** (random seeds 0–3), and **each** of them contains a **4-layer** encoder. The first four is the size of an ensemble; the second is the depth of each network.

![Figure 11. Real self-attention weights of model P1b_pair_s0_e40 for the 94 frames of sentence nXA9Qpj2z7E_clip_11 (8 heads averaged), one panel per Transformer layer.](report_figures_v2/R10_attention.png){width=80%}

### 5.2 Matching a query against a sentence

Once both videos are encoded, the model compares them frame by frame (Figure 12).
- **The similarity matrix** A = z_s z_qᵀ holds the cosine similarity between every sentence frame and every query frame.
  - Its rows are sentence frames and its columns query frames. A bright vertical band marks a stretch of the sentence that resembles the query.
  - It is a matrix of similarities between learned embeddings, not a picture of landmarks.
- **The alignment trace.** For each sentence frame, a softmax across the query frames, with a learned sharpness, weights that frame's similarities. This gives one *alignment trace* value per sentence frame, high where some part of the query is matched.
- **Multiple-instance pooling.** The trace is averaged over windows of 1, 5, 9, 17 and 33 frames, and the maximum of each average is taken. This measures the best-matching stretch at several durations, because a sign may last from a few frames to about two seconds. Three summary values (top-5 mean, mean, overall maximum) are added.
- **Cross-attention and the head.** A cross-attention layer lets the pooled query vector look over the sentence frames. A small classifier head turns all of this into a logit, trained with binary cross-entropy (BCE).

![Figure 12. The matching head used in training and the score used at inference. Editable source: diagrams/D3_matching.drawio.](report_figures_v2/D3_matching.png){width=88%}

**The deployed score is σ, not the head's output.**
- **Definition.** σ = maxₜ ⟨z_s[t], v_q⟩, the best cosine match between any sentence frame and the pooled query vector.
- **Why σ.** This choice was made on the selection data, not by hand: for model P1b_pair_s0_e40, the head reached a selection AUC of 0.764 against 0.791 for σ with mirror views.
- **The head still matters**, because its loss trains the encoder and its selection AUC chooses the training epoch.

**Mirror views.** σ is computed four times: as recorded, with both videos mirrored, with only the query mirrored, and with only the sentence mirrored. The largest average is kept, so that a signer who uses the other dominant hand can still match.

Figure 13 shows this computation on real data with the trained model. For a pair labelled present, a clear bright band appears and σ = 0.88. For a pair labelled absent, with the same query, the matrix stays dark and σ = 0.31.

![Figure 13. Actual model inference (P1b_pair_s0_e40) for query BCg3zE796A against a sentence labelled present (left) and one labelled absent (right); both pairs are held-out fold-0 development pairs. Top: similarity matrix A; bottom: similarity of each sentence frame to the pooled query vector, whose maximum is σ.](report_figures_v2/R9_similarity.png)

## 6. Contrastive learning and MIL-NCE

### 6.1 Why binary cross-entropy alone was not enough

Trained with BCE alone, the network did not learn (Table 3): after 30 epochs its development AUC was 0.501, no better than chance. Adding the contrastive loss described below, with everything else unchanged, raised it to 0.756.

**Our explanation**, which is consistent with this measurement but is an interpretation:
- A yes/no label for a whole sentence of 50–200 frames never says *which* frames contain the sign, so the learning signal is spread thinly over all of them.
- The contrastive loss instead asks that the best-matching frame of a true pair be closer than the best-matching frames of other pairs. That gives the encoder a direct, frame-level target.

**Table 3. Effect of the contrastive loss (same model, 30 epochs, fold-0 development pairs).**

| Training loss | Dev AUC (head) | Dev AUC (σ, mirror views) | Source |
|---|---|---|---|
| BCE only | 0.501 | 0.521 | `P1a_pair_noNCE_full_s0_eval.json` |
| BCE + 0.3 · MIL-NCE | 0.717 | 0.756 | `P1a_pair_s0_eval.json` |

### 6.2 The MIL-NCE loss as implemented

Figure 14 shows the workflow of one training step, following `wpp.contrastive.mil_nce` line by line:
1. **Select positives.** Only the positive pairs of the mini-batch take part. If there are fewer than two, the loss is zero for that batch, since at least one negative is needed for a comparison.
2. **Compute σ_ij.** For every positive sentence *i* and positive query *j*, σ_ij is the best match over the sentence frames. The diagonal holds the true pairs; the off-diagonal cells serve as negatives.
   - Taking the maximum over frames is the *multiple-instance* step: the sentence is treated as a bag of frames, of which only the best one needs to match.
3. **Mask false negatives.** An off-diagonal cell is masked if the two queries are the same sign, or if the training labels already say that sentence *i* contains query *j* (or the reverse). Treating a true match as a negative would teach the wrong thing.
4. **Apply the temperature.** The values are divided by τ = 0.07, which sharpens the softmax so the closest negatives dominate.
5. **Compute the loss** in both directions: each sentence must pick out its own query, and each query its own sentence. The result is the average of the two cross-entropies, the InfoNCE form [26].

The total training loss is L = BCE + 0.3 · MIL-NCE, with label smoothing 0.1 on the BCE targets. The weight 0.3 is the script's default and was not tuned; the only other value ever run was 0, in the ablation of Table 3.

![Figure 14. MIL-NCE workflow in one training step. Editable source: diagrams/D4_milnce.drawio.](report_figures_v2/D4_milnce.png){width=85%}

Figure 15 shows the matrix σ_ij computed by the trained model for eight real positive training pairs.
- **True pairs score higher:** the diagonal (bold) averages 0.764, against 0.455 for the unmasked off-diagonal cells.
- **Six cells are masked.** Pairs 0 and 1 share the same query. Sentences 0 and 1 are also labelled as containing query 2, a different query ID showing the same or a very similar sign.

This is a real instance of the false negatives the mask exists for.

![Figure 15. σ_ij computed by model P1b_pair_s0_e40 for 8 positive training pairs; "mask" marks cells excluded from the loss.](report_figures_v2/R11_milnce.png){width=72%}

## 7. Training, inference and fusion

**Training settings.** The models are trained by `scripts/train_contrastive.py` with the settings in Table 4. Data augmentation is applied only during training:
- the query is resampled to 0.8–1.25 times its length, and the sentence to 0.9–1.1 times;
- both videos are mirrored together with probability 0.5;
- a little noise is added;
- one query hand is occasionally blanked.

**Training produces a checkpoint whose head scored best on the selection fold.** Each model takes about 37 minutes on one laptop GPU.

**Table 4. Training settings (validated runs; exact values in `reports/experiments/<run>/config.json`).**

| Setting | Value |
|---|---|
| Optimiser | AdamW, learning rate 3·10⁻⁴, weight decay 0.02, gradient clipping 1.0 |
| Schedule | 5% linear warm-up, then cosine decay |
| Batch and length | 32 pairs; 40 epochs; early stopping never triggered |
| Weight averaging | exponential moving average (0.999); the averaged weights are evaluated and saved |
| Length caps | queries ≤ 64 frames, sentences ≤ 192 frames (resampled if longer) |
| Loss | BCE (label smoothing 0.1) + 0.3 · MIL-NCE (τ = 0.07) |

**Inference.** For each pair, each of the four models computes σ with the mirror views of Section 5.2.

**The exemplar score.** The system also uses a second, complementary score:
1. It takes up to eight positive and eight negative *training* sentences of the same query. The target sentence and every clip of its broadcast are excluded.
2. It locates the sign in each of them with the query vector.
3. It measures how much more the target sentence resembles the positive examples than the negative ones.

Because these examples come from news video, this score sees the sign as it looks in the sentence domain.

**Fusion and threshold.**
1. Each model's σ is standardised with that model's own selection statistics, and the four are averaged. The same is done for the exemplar score.
2. Both scores are converted to percentiles.
3. The two percentiles are combined as 0.75 × model + 0.25 × exemplar. The weights were chosen on the selection fold from a 0.25-step grid, and the same weights were chosen in all five validation folds.
4. The decision threshold, 0.4780, is the value that maximises selection accuracy.

**The all-data version.** A second version of the system retrains the same recipe on all labelled pairs and sets its threshold by matching the predicted positive rate. It cannot be evaluated internally, because no held-out data remain.

## 8. Evaluation methodology

**Folds.** Validation folds are assigned by hashing each pair's IDs (md5 with a fixed salt): 70% for training (fit), 10% for selection (sel: thresholds, weights, epochs) and 20% for development (dev: reporting). The assignment is deterministic and independent of row order.
- **Primary protocol: by pair.** Videos may recur across folds, as they do between the official training and test sets: 99.6% of val/test queries also appear in training.
- **Harder protocols.** Two further protocols hold out whole signs (query-grouped) and whole broadcasts (source).
- **Five-fold OOF.** Out-of-fold (OOF) validation rotates the development band five times, so every one of the 25,392 labelled pairs is predicted exactly once by models that never saw it.

**Leakage controls:**
- every choice is made on sel only;
- standardisation and the loss mask use training-fold data only;
- exemplars exclude the target sentence and its broadcast;
- no validation or test labels exist for us.

**Metrics.** We report:
- **accuracy;**
- **macro-F1**, the mean of the F1 scores of the two classes;
- **ROC-AUC [16]**, the probability that a randomly chosen present pair receives a higher score than a randomly chosen absent pair. It does not depend on the threshold: an AUC of 0.80 means the system ranks the present pair higher four times out of five.

Confidence intervals come from a bootstrap [15] that resamples whole queries, because pairs that share a query are not independent.

## 9. Results

Table 5 lists the validated internal results. The main result is the five-fold OOF evaluation of the two-seed system:
- **Overall:** accuracy 0.715, macro-F1 0.715, AUC 0.803, against 0.591 for our earlier training-free system.
- **Improvement:** +12.3 accuracy points, 95% confidence interval [9.3, 15.5] when resampling by query.
- **Per fold:** accuracy ranges from 0.708 to 0.729 and AUC from 0.796 to 0.814.

**The four-seed system was measured on fold 0 only.** Averaging four seeds instead of two improved accuracy by 1.1 points [0.3, 1.9] there, giving 0.719. The harder protocols show what to expect for unfamiliar material: 0.611 accuracy for signs never seen in training and 0.669 for broadcasts held out entirely.

**Table 5. Internal results (labelled training data; not official scores).**

| System | Protocol | Accuracy | Macro-F1 | AUC |
|---|---|---|---|---|
| Earlier training-free system | 5-fold OOF | 0.591 | 0.589 | — |
| **Contrastive system, 2 seeds** | **5-fold OOF** | **0.715** | **0.715** | **0.803** |
| Contrastive system, 2 seeds | fold-0 dev | 0.708 | 0.708 | 0.797 |
| Contrastive system, 4 seeds | fold-0 dev | 0.719 | 0.718 | 0.807 |
| Single model | held-out broadcasts | 0.669 | 0.669 | 0.734 |
| Single model (30 epochs) | unseen signs | 0.611 | 0.610 | 0.665 |

Several other ideas were tested and rejected on the selection data (Table 6). One of them is a lesson in validation: a stacking model that combined scores with video-level features appeared to gain 1.6 points. Most of that gain disappeared on video-disjoint folds. It had learned to recognise recurring videos rather than signs.

**Table 6. Experiments that were not adopted.**

| Experiment | Result | Reason |
|---|---|---|
| Larger network (12.1 M parameters) | dev AUC 0.694 vs 0.782 | worse |
| Score normalisation (s-norm) | worse in 10 of 10 models | network scores already comparable |
| Speed test-time augmentation | ±0.001 AUC | no effect |
| Stacking with video-level features | +1.6 points, but +0.4 on video-disjoint folds | shortcut |
| Zoom / shear / crop augmentation | no gain; lower hand detection | no benefit |
| Adding depth z | −0.022 AUC (quick test) | noisier than x, y |

## 10. Controlled study of query preprocessing

### 10.1 Design

**The question.** This study asked whether the current way of preprocessing query videos is justified. "Current" means: the full frame, about 15 fps, MediaPipe, and idle-frame trimming. There is no spatial crop anywhere in the pipeline.

**The sample.**
- 60 query videos, chosen deterministically (random seed 0) and stratified by length and by hand visibility.
- Each has at least one positive and one negative pair in the fold-0 development band; the 622 such pairs were never training pairs for the models used.

**The variants.** Each query was re-extracted from a transformed video, and then scored by the fixed deployed four-seed system: the same models, fusion and threshold 0.4780. The variants were:
- **B:** the current pipeline, re-extracted fresh;
- **B_cache:** the cached landmarks, as a control;
- **R:** an identity re-encode, as a control for video compression;
- **A:** B without idle trimming;
- **C:** a square upper-body crop that keeps the head, arms and hands;
- **D:** a horizontal mirror;
- **E and F:** 0.75× and 1.25× speed, made by re-timing the same frames without interpolation.

**A check of the scoring code.** On the cached landmarks, the experiment's code reproduces the saved validated scores for all 622 pairs, to within 0.0006, with every decision identical.

Figure 16 shows the same frame in each variant.

![Figure 16. The same source frame of query V50N4KkxHX in each re-extracted variant, with whether MediaPipe found each hand in that variant's own output.](report_figures_v2/S1_variants.png){width=85%}

### 10.2 Results

**The noise floor.** Re-extracting identical video already changes 10 to 14 of the 622 decisions (the B_cache and R controls), so differences of that size carry no information. Against this floor:
- **Hand detection does not improve with any variant** (Figure 17, Table 7).
- **The upper-body crop is effectively the full frame.** The box needed to keep the elbows, wrists and lowered hands covers the whole frame in 59 of the 60 videos, because the signer already fills the 300 × 300 picture.
- **Mirror and speed changes** move individual scores, but do not improve them (Figure 18). The system already handles both, through mirror views at inference and mirror and speed augmentation in training.
- **The fast variant's accuracy gain is not convincing.** It gains 1.3 accuracy points, but this is no larger than the B_cache control, comes with no AUC change, and is one of seven comparisons.

![Figure 17. Share of frames in which MediaPipe finds at least one hand, over all sampled frames and over the frames actually used after trimming, per variant.](report_figures_v2/S2_detection.png)

![Figure 18. Change in AUC relative to the current pipeline B, with 95% confidence intervals from a bootstrap over the 60 queries.](report_figures_v2/S3_auc.png)

**Removing the idle-frame trimming is the one consistently negative change:**
- 53 decisions change;
- AUC falls by about 0.012, with the interval reaching zero;
- accuracy falls by 1.5 points.

Figure 19 shows why on a real positive pair: with trimming, the match is concentrated and σ = 0.81; without it, the rest frames dilute the query representation and σ falls to 0.73.

**Table 7. Preprocessing variants (60 queries, 622 fold-0 development pairs, fixed system).**

| Variant | Hand found (frames used) | Decisions changed | Accuracy | AUC | Δ AUC [95% CI] | MediaPipe s / video |
|---|---|---|---|---|---|---|
| B current | 0.806 | — | 0.789 | 0.894 | — | 3.14 |
| B_cache (control) | 0.800 | 14 | 0.799 | 0.897 | +0.003 [−0.001, 0.011] | cached |
| R re-encode (control) | 0.799 | 10 | 0.793 | 0.893 | −0.001 [−0.006, 0.002] | 2.69 |
| A no trimming | 0.482 | 53 | 0.775 | 0.882 | −0.012 [−0.038, 0.000] | 3.14 |
| C upper-body crop | 0.797 | 12 | 0.796 | 0.894 | +0.001 [−0.004, 0.006] | 3.57 |
| D mirror | 0.799 | 33 | 0.794 | 0.890 | −0.004 [−0.015, 0.003] | 3.88 |
| E slow 0.75× | 0.824 | 22 | 0.789 | 0.891 | −0.003 [−0.014, 0.005] | 5.10 |
| F fast 1.25× | 0.782 | 12 | 0.802 | 0.897 | +0.004 [−0.001, 0.014] | 2.98 |

![Figure 19. Similarity matrix for a positive development pair (query V50N4KkxHX, sentence R7upLI1dYVk_clip_4) computed by model P1b_pair_s0_e40 with (a) and without (b) idle-frame trimming.](report_figures_v2/S5_trim_similarity.png)

**Detection failures come from the image itself.** Figure 20 shows frames, taken during signing, in which the current pipeline finds no hand. The causes are visible: a hand seen edge-on, and motion blur. The same frame can switch between detected and not detected under a nearly identical input, which is why re-framing the video does not solve the problem.

![Figure 20. Frames during signing in which the current pipeline finds no hand, for the three sampled queries with the lowest detection rate, shown in three re-extracted variants.](report_figures_v2/S4_failures.png){width=78%}

**Limitations.**
- **Small sample.** 60 queries and one fold, so the intervals are wide.
- **Easier than average.** The selected queries have several development pairs each, which makes the sample easier than average; only the differences between variants are meaningful.
- **Unfamiliar inputs.** The models were trained on the current representation, so a different representation may be penalised for being unfamiliar rather than worse. Retraining for each variant would remove this bias, and for trimming it is the next experiment.

## 11. Test cases

**Table 8. Test cases.**

| Test (file) | Input | Expected | Observed |
|---|---|---|---|
| `test_forward_shapes_and_padding_invariance` | random batches with extra padding | output shape (B,), unchanged by padding | pass |
| `test_mil_nce_random_is_near_log_n_and_masks_known_positives` | random embeddings, known positives | loss ≈ log n; masked pairs excluded | pass |
| `test_mil_nce_prefers_aligned_embeddings_and_has_gradient` | aligned vs random embeddings | lower loss when aligned; finite gradient | pass |
| `test_zoom_is_exactly_cancelled_by_normalisation` | zoomed landmarks | identical features | pass |
| `test_every_pair_in_dev_exactly_once_and_folds_disjoint` | training CSV, 5 folds | every pair in exactly one dev band | pass |
| `test_exemplar_selection_excludes_target_and_source_and_is_deterministic` | pair and label pool | never the target or its broadcast; repeatable | pass |
| `test_submission_validation_duplicate_rows_and_join_expansion` | malformed submissions | errors reported | pass |
| Scoring check (`scoring_sanity.json`) | cached landmarks | saved scores | max difference 0.0006; 622/622 decisions equal |
| MediaPipe alignment (`mediapipe_output_check.json`) | fresh detection vs cached file | same coordinates | differences ≤ 0.021 of image width |
| All-data audit (`scripts/audit_alldata.py`) | candidate files | 12 checks | 12/12 PASS |

All 30 unit tests pass.

## 12. Discussion and limitations

**What made the difference.** The decisive change in this project was the training objective, not the input.
- The same features and the same network went from chance to 0.756 AUC once the contrastive loss was added.
- This corrects our own earlier belief that pose landmarks were too weak an input for a learned model.
- The later gains came from simple, well-understood steps: mirror views, more seeds and the exemplar score.

The preprocessing study supports the current query pipeline: trimming helps, and none of the alternatives helps beyond the noise.

**Limitations:**
- **All evaluation is internal.** The pair protocol shares videos across folds, as the official split does, but unseen signs (0.611) and unseen broadcasts (0.669) are clearly harder, so an official score could be lower.
- **The all-data version cannot be measured internally.**
- **"Where the sign is" is not verified.** Without timing labels, the location of σ's maximum is an aid to explanation, not a verified localisation.
- **A re-implementation.** We implemented the central idea of contrastive multiple-instance alignment [19] ourselves, without the authors' code.
- **The labels probably derive from text.** An annotation shortcut from text alignment exists (0.780 accuracy); it was documented and never used.
- **Untuned settings.** Several values were never tuned: the loss weight, the temperature, the window sizes, the 15 fps sampling and the trimming threshold.

## 13. Conclusion and future work

A Transformer encoder trained from scratch with a multiple-instance contrastive loss, on 100 normalised landmark values per frame, reaches 0.715 accuracy and 0.803 AUC in five-fold internal validation, against 0.591 for our earlier system. Real MediaPipe output, real feature plots and real model outputs show what each stage does. A controlled experiment supports the current query preprocessing.

**Future work:**
1. Five-fold validation of the four-seed system.
2. A model retrained without trimming, to separate the effect of the representation from that of unfamiliar input.
3. A stronger hand detector, for the 19% of signing frames without a detected hand.
4. Tuning of the loss weight and temperature.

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
[29] R. Xiong et al. On layer normalization in the Transformer architecture. ICML 2020. arXiv:2002.04745
[30] A. Paszke et al. PyTorch: An imperative style, high-performance deep learning library. NeurIPS 2019. arXiv:1912.01703

## Appendix A. How every figure was produced

All figures come from the dataset, from the project's own code or from trained checkpoints. None is generated or illustrated by an AI tool.

| Figures | Source | Command |
|---|---|---|
| 1, 2, 3, 7, 8, 9 | real video frames; `featurize()` output; cached landmarks | `python experiments/report_figures_v2/data_and_features.py` |
| 5, 6 | MediaPipe run with the project's settings, drawn by MediaPipe's `drawing_utils` | `python experiments/report_figures_v2/mediapipe_output.py` |
| 11, 13, 15–20 | inference with checkpoint `P1b_pair_s0_e40`; preprocessing-study outputs | `python experiments/report_figures_v2/model_and_study.py` |
| 4, 10, 12, 14 | technical diagrams specified box by box; editable `.drawio` files | `python experiments/report_figures_v2/diagrams.py` |

Full-resolution MediaPipe output frames (original, full output, kept points) are saved in `reports/report_figures_v2/mediapipe_raw/`.

## Appendix B. Commands

```
for t in tests/test_*.py; do .venv/Scripts/python $t; done                 # 30 unit tests
.venv/Scripts/python scripts/extract_features.py                            # landmarks
.venv/Scripts/python scripts/train_contrastive.py --name P1b_pair_s0_e40 --protocol pair --epochs 40 --patience 8 --seed 0
bash scripts/run_cv_queue.sh cpu; bash scripts/run_cv_queue.sh gpu; .venv/Scripts/python scripts/cv_evaluate.py
bash experiments/query_preprocessing/run_all.sh                              # preprocessing study
node tools/docs/md_to_docx_report.js reports/WPP_ISL_PROJECT_REPORT_v1.1_2026-11-22.md reports/WPP_ISL_PROJECT_REPORT_v1.1_2026-11-22.docx "WPP-ISL project report"
```
