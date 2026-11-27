# Project Study and Presentation Guide

**Word/Sign Presence Prediction in Indian Sign Language — WSLP 2026, Task 3 (second edition, 19 November 2026)**

A ground-up guide to the concepts, code, results and presentation of this project. It is written so that you can understand, explain and defend every part of the work to a professor or an external examiner. Every number comes from a saved result file in the repository (`reports/experiments/`, `reports/contrastive/`, `reports/cv/`, `reports/improve/`, `reports/alldata/`), and every code reference was checked against the current code. The first edition (10 November 2026, training-free system only) is kept in `reports/archive/pre_docs_upgrade_2026-11-19/`.

> **What changed since the first edition.** The project's leading approach is no longer the training-free alignment + exemplar system. It is a learned **contrastive Siamese pose spotter** trained with BCE + **MIL-NCE**, combined with learned-space exemplars (pair-dev accuracy 0.719 with 4 seeds; 5-fold out-of-fold accuracy 0.715 with 2 seeds). The old system is still explained here, because it is part of the research story and its files still exist, but it is labelled **[HISTORICAL]**. The first edition's claim that "learned models fail because the input is too weak" was wrong; Part B explains why.

> **How to use this guide.** Part A (foundations) and Part C (current model) are the core. Part B tells the research story, Part D has all results, Part E prepares the presentation and Part F the viva. For the live demo see `reports/DEMO_AND_VIVA_GUIDE.md`; for a last-minute summary see `reports/REVISION_SHEET.md`. Recommended order: A → C → D → B → E → F → revision sheet.

**Status labels used throughout**

| Label | Meaning |
|---|---|
| **[CURRENT]** | part of the current leading system (contrastive spotter + learned exemplars) |
| **[HISTORICAL]** | built, measured and once the final system, now superseded (it still exists in the repository) |
| **[REJECTED]** | tested and deliberately not adopted, with the reason |
| **[NOT DONE]** | planned, proposed in a paper, or hypothetical; not implemented by us |

**Which numbers you may quote**

| Kind of number | Example | What it is |
|---|---|---|
| Fold-0 pair-dev | 4-seed candidate: accuracy 0.719, AUC 0.807 | one held-out 20% of the labelled training pairs (5,034 pairs) |
| 5-fold out-of-fold (OOF) | 2-seed candidate: accuracy 0.715, macro-F1 0.715, AUC 0.803 | every one of the 25,392 labelled pairs predicted once by models that never saw it |
| Official val/test score | **none** | the labels are hidden and the portal appears closed; never claim one |

Never mix the first two kinds in one comparison, and never call either of them an official or leaderboard score.

---

# Part A — Foundations

## A1. Indian Sign Language and sign spotting

### A1.1 What is Indian Sign Language?

Indian Sign Language (ISL) is the visual language used by Deaf communities in India. It is a complete language with its own grammar; it is **not** English or Hindi spelled with the hands. Meaning is carried by:

- **hand shape** (which fingers are bent or extended);
- **location** (where the hand is relative to the body: chest, chin, forehead);
- **movement** (path and speed of the hands);
- **orientation** (which way the palm faces);
- **non-manual signals** (facial expression, mouth shapes, head movement).

Because ISL word order and vocabulary differ from English, a word in the English translation of a sentence does not always correspond to one clearly visible sign in the video. This matters for the labels (A3.6).

### A1.2 What is sign spotting?

**Sign spotting** means finding *where* (or *whether*) a particular sign occurs inside a longer, continuous signing video. It resembles "keyword spotting" in speech: you are not transcribing everything, only looking for one item.

**Analogy.** Someone shows you a photo of one dance move and a video of a whole dance, and asks: "Did the dancer do this move at any point?" You do not need to name the dance or describe the whole video, only answer yes or no.

### A1.3 Why is temporal information important?

A video is a *sequence*. If you average all frames of a sentence into one vector, the short sign you are looking for (perhaps 10 of 75 frames) is diluted by everything else. Order also matters: two different signs can pass through similar hand positions in a different order. Our first experiments confirmed this: global averaging gives ROC-AUC 0.522, while temporal alignment gives up to 0.582 on the same data. The current neural model also keeps time: it produces one vector per frame and searches over time for the best match.

## A2. The WPP task formulation

WPP is the WSLP 2026 Task 3 formulation of sign spotting as a yes/no question:

- **Input:** a pair of videos: a *query* Q (one sign, signed in isolation, usually 2–4 seconds, a "dictionary" recording) and a *sentence* S (continuous signing from a news broadcast, around 5 seconds).
- **Output:** `is_present = 1` if the query sign occurs in the sentence, otherwise `0`.

*Example.* Query: the sign for "national". Sentence: a news signer saying "The ban would mean she can't compete in any national or other domestic events". Correct answer: 1. The same query paired with a weather report sentence would be 0.

**Formally.** Every system in this project computes a real-valued score g(Q, S) and predicts ŷ = 1 if g(Q, S) ≥ τ. The threshold τ is chosen on labelled training data (never on val/test).

### A2.1 How WPP differs from related tasks

| Task | Input | Output | Main difficulty |
|---|---|---|---|
| Isolated sign recognition (ISLR) | one short clip of one sign | a word label from a fixed vocabulary | telling similar signs apart |
| Sign spotting | a sign and a long video | where the sign occurs | searching in time |
| Sign language translation (SLT) | a sentence video | an English sentence | grammar, full understanding |
| **Presence prediction (WPP)** | (query clip, sentence clip) | 1 / 0 | search in time + cross-signer, cross-domain matching |

The official baseline solves WPP *indirectly*: it translates the sentence into English with one model, recognises the query word with another, and checks whether the word appears as a substring of the translation (A3.7). We compare the two videos directly.

**Professor:** *Is this just classification?* — "It's a pairwise decision with a hidden search over time. A normal classifier labels one clip; here we must find whether a short pattern appears anywhere inside a longer sequence, signed by a different person in a different setting."

### A2.2 Why landmarks instead of translating every video into English

**Analogy.** To check whether a song contains a melody, you compare the notes. You do not first write down the lyrics and search the text.

Translation needs a sign-to-English model trained with text labels. Our WPP data has no text labels, and no baseline checkpoints were released. Comparing body and hand movement directly needs no text at all.

## A3. Dataset and annotation structure

### A3.1 What is an annotation?

An **annotation** is one row of a CSV file. Each training row is:

```
sentence_id,query_id,is_present
vHvDLQyGrNQ_clip_10,KUos8ipkeL,1
```

- `query_id` (e.g. `KUos8ipkeL`): the file name of a query video. The IDs are 10 random characters and carry no hidden meaning (checked).
- `sentence_id` (e.g. `vHvDLQyGrNQ_clip_10`): the sentence video file name. The part before `_clip_` is the source YouTube broadcast; the number is the clip index within it.
- `is_present`: the **label**, 1 (present) or 0 (absent). It belongs to the *pair*, not to either video.

### A3.2 Why 25,432 pairs but only 1,410 query videos?

Because each video is reused in many pairs. On average a query video appears in about 18 pairs and a sentence video in about 3.2 pairs. One query (one sign) is checked against many sentences: some contain it, some do not. This is efficient for annotation, but it means pairs are **not independent**, which is the root of the leakage issues in A7.

| Quantity (train) | Value |
|---|---|
| Annotation rows | 25,432 (12,716 positive, 12,716 negative) |
| Exact duplicate rows | 40, leaving **25,392 unique pairs** (no conflicting labels) |
| Unique query videos | 1,410 |
| Unique sentence videos | 7,857 |
| Unique videos over all splits | 9,329 (byte-identical files shared across splits counted once) |

### A3.3 Train, validation and test splits; hidden labels

- **Train:** labelled; used to fit and tune methods.
- **Validation and test:** 1,413 rows each, with only `sentence_id, query_id`. **The labels are withheld by the organisers.** The test CSV contains one exact duplicate row (1,412 unique pairs); we keep it so submissions preserve the official row order.

### A3.4 Video reuse across splits

99.6% of validation queries and 96.4% of validation sentences also occur in training (test: 99.7% and 96.0%), but **no validation or test pair repeats a training pair**. The official sets are therefore *new pairings of mostly familiar videos*. This single fact explains several design decisions:

- the **pair** evaluation protocol mirrors it (A7.3);
- exemplar methods are possible, because almost every val/test query has labelled training sentences;
- a learned model may partly remember videos; we test how much with harder splits (Part D).

### A3.5 The annotation-structure shortcut (never used)

Most sentences come with roughly balanced positive and negative queries. If you only count a sentence's *other* training labels, with no video at all, you can predict a held-out pair's label with **78.0% accuracy (ROC-AUC 0.861)** under the pair protocol. That is a property of how the dataset was built, not sign recognition. We measured it to understand the data, and **no method uses it**. The organisers and the MIL-NCE paper document the same artefact. Presenting it as model performance would be dishonest.

### A3.6 Where the labels probably come from

Labels appear to be derived from the English text of the sentence: a pair is positive if the query's word occurs in the translation. So a word can be "present" without a clearly matching visible sign (ISL may use a different construction). This caps achievable accuracy and is one reason no system is near 100% without shortcuts.

### A3.7 The official baseline (verified, not reproduced)

The organisers' baseline (`zeleznyt/T5_for_SLT`, branch `WSLP2026`) uses MediaPipe keypoints and two T5-style models: one translates the sentence into English, the other recognises the query word; `is_present = 1` if the word is a substring of the translation. No trained checkpoints or metrics were published, and it needs text labels that the WPP data does not contain, so we did not reproduce it (`reports/baseline_investigation.md`).

## A4. MediaPipe and landmark extraction

### A4.1 Frames, FPS and sampling

A video is a sequence of still images called **frames**; **FPS** is how many are shown per second. Query videos are about 25 fps and sentence videos 30 fps, both 300 × 300 pixels. We keep frames at a step of source_fps / 15, so both kinds of video end up at about **15 fps** (`src/wpp/extract.py`, `extract_video`; the stored `fps` field is 15.0). One frame then means the same amount of time in both videos, and computation halves.

### A4.2 Landmarks and MediaPipe Holistic

A **landmark** is a named body point whose position a model estimates in each frame, for example "left wrist". Positions are (x, y) in image-normalised coordinates (0 = left/top edge, 1 = right/bottom edge).

**MediaPipe** is Google's library of ready-trained, real-time vision models. The **Holistic Landmarker** combines pose, hand and face models and labels the hands left and right consistently. We use it in VIDEO mode (tracking from frame to frame), mediapipe 1.2.2, Tasks API. Per kept frame we store 33 pose landmarks, 21 points per hand and a face subset, with NaN where a part is not detected; one `.npz` per video. **All 9,329 unique videos were extracted with 0 failures.**

![Real MediaPipe output for one frame of a sentence clip](figures/presentation/fig_landmarks.png)

### A4.3 Why not raw pixels?

Raw video is about 300 × 300 × 3 = 270,000 numbers per frame, most of them describing background, clothing and lighting, which differ between the studio query videos and the news sentence videos. Landmarks reduce each frame to 100 numbers that describe *the signing itself*. Extraction happens once (about 2.3 hours on 8 CPU workers in total), after which experiments run on the cached landmarks.

### A4.4 Missing hands: the corrected picture

The first edition said query hands are detected in only 32% (left) and 46% (right) of frames. Those figures are correct but **misleading**, because they count the resting frames before and after the sign. During the signing itself (the trimmed frames, A5.5) at least one hand is detected in **81%** of query frames (right 74%, left 50%), against about 92–93% on sentences. When a hand is missing, its pose wrist is outside the frame 57% of the time: the hand hangs at the signer's side. Many ISL signs are one-handed, so a missing left hand is often real absence, not a tracker failure (`reports/contrastive/query_hand_detection_active_frames.json`).

Two re-extraction attempts (an upscaled crop and a signer-centred crop on 80 query videos) did not change detection (any-hand 50.4% → 50.1% with 2× upscaling): the signer already fills the frame, so resolution is not the problem. Missing hands are a real but **smaller** bottleneck than first claimed; the model handles them with visibility flags and "articulator dropout" training (C7).

![Hand detection rates (all frames, including rest frames)](figures/presentation/fig_hand_detection.png)

## A5. Feature engineering and normalisation

### A5.1 The 100-dimensional frame vector (`src/wpp/preprocess.py`, `featurize`)

![Layout of the per-frame feature vector](figures/presentation/fig_feature_vector.png)

| Block | Size | Content |
|---|---|---|
| Body | 14 | 7 points (nose, 2 shoulders, 2 elbows, 2 wrists) × (x, y) in the shoulder frame |
| Left-hand shape | 42 | 21 points × (x, y), relative to the left wrist |
| Right-hand shape | 42 | 21 points × (x, y), relative to the right wrist |
| Hand-visible flags | 2 | 1 if that hand was detected in this frame, else 0 (index 98 = left, 99 = right) |

The depth coordinate z is ignored (single-camera depth is noisy). Face landmarks are stored but **not** used (`FeatConfig.face = False`), and velocity features are off (`velocity = False`). A video becomes a matrix X ∈ ℝ^{T×100}.

### A5.2 Body normalisation (worked example)

Signers stand at different distances and positions. We move the origin to the **midpoint of the shoulders** and divide by the **shoulder width** (median over the video): b̃ = (p − c)/σ.

*Example.* Left shoulder (0.40, 0.50), right shoulder (0.60, 0.50): midpoint (0.50, 0.50), width 0.20. A wrist at (0.55, 0.40) becomes ((0.55 − 0.50)/0.20, (0.40 − 0.50)/0.20) = (0.25, −0.5): "a quarter shoulder-width right of centre, half a shoulder-width above the shoulders", for any camera distance. Evidence (historical A-series): raw coordinates AUC 0.517 vs normalised 0.541.

### A5.3 Wrist-relative hand shape

For each hand we subtract the wrist from all 21 points and divide by the median wrist-to-middle-knuckle distance (landmark 9). The result describes the **hand shape** independently of where the hand is; the body block already records where the wrists are.

### A5.4 Interpolation

When MediaPipe misses a hand, values are NaN. **Linear interpolation** fills a gap with a straight line between neighbouring known values. *Example:* 0.30 at frame 4, missing at 5–6, 0.36 at frame 7 → 0.32 and 0.34. Leading and trailing gaps are held at the nearest value; a never-detected hand becomes zeros with flag 0. The flag is recorded **before** interpolation, so the model knows which values are real.

### A5.5 Idle-frame trimming (queries only)

Query videos start and end with the hands resting; those frames would match the resting parts of any sentence. We keep only frames where at least one hand is detected *and* raised above roughly mid-torso (wrist y < shoulder y + 1.6 × shoulder width), plus 2 frames of margin; if fewer than 3 frames qualify, nothing is trimmed (`preprocess.active_range`). Median query length drops from 57 to 34 frames. Evidence (historical): AUC 0.531 → 0.541.

### A5.6 Standardisation

Finally every dimension is z-scored: x′ = (x − μ)/σ. The contrastive model computes μ and σ from the frames of the first 500 training sentences of its fit fold (`train_contrastive.py`; σ floored at 0.001) and stores them inside the checkpoint, so inference uses exactly the training statistics. The historical SDTW methods used 300 training sentences.

### A5.7 Order of operations

1. Decode, keep frames at about 15 fps (`extract.py`).
2. MediaPipe Holistic per frame, NaN where not detected, one `.npz` per video.
3. Queries only: trim idle frames.
4. Interpolate pose; body block in the shoulder frame.
5. Each hand: visibility flag, interpolate, wrist-relative scaled shape.
6. Concatenate → 100 numbers per frame.
7. Standardise with training statistics (at model input).

**Differences between earlier and current preprocessing: none.** The contrastive model uses exactly the same cached `holistic_v1` features and `FeatConfig()` defaults as the training-free system. What changed is what happens *after* the features: training-time augmentation (C7) and test-time mirror views (C8).

### A5.8 What landmarks lose

Facial expressions and mouthing (not used), fine finger detail when hands are small or blurred, contact between hands and body, and anything MediaPipe fails to detect.

## A6. Temporal sequences and cross-signer variation

Three kinds of variation make the same sign look different in Q and S:

1. **Timing.** The sign can start anywhere in S and be faster or slower than in Q; in continuous signing it blends with its neighbours (**coarticulation**).
2. **Signer and handedness.** Different people, body sizes and dominant hands. A left-handed dictionary signer mirrors a right-handed news signer.
3. **Domain.** Studio dictionary recordings vs news broadcasts: framing, motion blur, signing speed, register.

How each method family handles them:

| Variation | Training-free system [HISTORICAL] | Contrastive spotter [CURRENT] |
|---|---|---|
| position in time | subsequence DTW free start/end | max over sentence frames of the similarity (MIL) |
| speed | DTW warping with slope limits | random time-resampling during training; attention |
| body size / position | shoulder normalisation | same normalisation + learned features |
| handedness | none | mirrored training pairs + handedness test-time view |
| domain gap | exemplars (news vs news) | learned domain embedding, contrastive training, learned exemplars |

## A7. Evaluation metrics and leakage-aware validation

### A7.1 The confusion matrix and the basic metrics

| | predicted 0 | predicted 1 |
|---|---|---|
| **truly 0** | TN (true negative) | FP (false positive) |
| **truly 1** | FN (false negative) | TP (true positive) |

- **Accuracy** = (TP + TN) / all.
- **Precision** = TP / (TP + FP): when we say "present", how often we are right.
- **Recall** = TP / (TP + FN): how many true positives we find.
- **F1** = 2PR / (P + R); **macro-F1** = mean of the F1 of class 1 and of class 0, treating both classes equally.

*Worked example (current 4-seed candidate, fold-0 pair-dev, n = 5,034):* precision 0.713, recall 0.743, F1 0.728, macro-F1 0.718, accuracy 0.719. The old system had precision 0.604 and recall 0.528: the new model mainly finds many more of the present signs.

Our dev sets are about balanced (base rate 0.506), so accuracy is informative, but we always report macro-F1 and AUC too.

### A7.2 Threshold, ROC-AUC, PR-AUC

A **threshold** turns a continuous score into 0/1. **ROC-AUC** is the probability that a randomly chosen positive pair gets a higher score than a randomly chosen negative pair (0.5 = random, 1.0 = perfect); it measures ranking over *all* thresholds. **PR-AUC** (average precision) focuses on the positive class. AUC and accuracy measure different things: a model can rank well but have a badly placed threshold. That is why the threshold is always chosen on a separate fold.

![ROC curves of the historical methods](figures/presentation/fig_roc.png)

### A7.3 Folds and protocols (`src/wpp/splits.py`)

Since validation labels are hidden, we split the **labelled training pairs** into three folds by a stable MD5 hash (never row order):

- **fit (70%):** train models, fit exemplar pools;
- **sel (10%):** choose epochs, score types, fusion weights and thresholds;
- **dev (20%):** reported once, as the measured result.

| Protocol | Split key | Dev queries seen in fit | Question answered |
|---|---|---|---|
| **pair** | (sentence, query) | 98.7% | new pairings of known videos (mirrors official val/test) |
| qgroup | query_id | 0% | does it work for new signs? |
| source | sentence broadcast (prefix before `_clip_`) | 98.8% (dev sentences seen: 0%) | does it work on news broadcasts never seen in training? |

Numbers from different protocols must not be compared directly.

### A7.4 Data leakage in this project

**Data leakage** is information that would not be available in real use sneaking into training or evaluation. Our safeguards:

1. **Duplicates** removed before splitting.
2. **Video reuse:** a learned model may memorise videos; measured with the source and qgroup splits.
3. **Annotation shortcut:** excluded from every method (A3.5).
4. **Exemplars:** never the target sentence, never a clip of the same broadcast, only labels from allowed folds (an audit rebuilt all 7,535 sel/dev exemplar sets of the historical system and found no violation; the learned exemplars use the same `select_exemplars` function).
5. **MIL-NCE mask** built from fit labels only (C6).
6. **Learned decision-maker (stacking):** found to memorise video "fingerprints" when videos recur; rejected (D7).

### A7.5 Five-fold out-of-fold validation (`pair_cv0` … `pair_cv4`)

A single dev fold is only 20% of the data. The pair hash gives every pair a number u in [0, 1); fold k uses dev = [0.2k, 0.2k + 0.2), sel = the next 0.1 (wrapping), fit = the rest. Across the five folds every labelled pair is in dev **exactly once**; `pair_cv0` is exactly the original pair split (tests in `tests/test_splits.py`). Everything (models, exemplars, weights, thresholds) is rebuilt inside each fold. Pooling the five dev folds gives an **out-of-fold (OOF)** prediction for all 25,392 pairs.

### A7.6 Confidence intervals with the bootstrap

The **paired bootstrap** resamples the evaluation pairs with replacement (1,000–2,000 times), recomputes the difference between two systems each time, and takes the middle 95% as a confidence interval. If it excludes 0, the difference is statistically reliable. Because pairs of the same query are correlated, we also resample **whole queries** (a cluster bootstrap); that interval is wider and more honest.

---

# Part B — Research and development journey

This part tells the story in the order it happened. Everything in B1–B6 is **[HISTORICAL]**: it was built, measured and once formed our final system (`models/final_system.json`, `outputs/submission_*_FINAL.csv`, both unchanged). It matters because (i) it is our baseline, (ii) several ideas carried over, and (iii) the way it failed pointed to the solution.

**Timeline (file dates in `reports/`):**

| Date (2026) | Step |
|---|---|
| 7–9 Nov | dataset and leakage audit; landmark extraction for all 9,329 videos |
| 9–10 Nov | training-free matching suite (A1–A9), exemplar spotting (B1–B3), calibrated fusion → FINAL system; learned models L1–L3 fail |
| 10 Nov | supervisor-suggested augmentation study (zoom, shear, crop): no gain |
| 12 Nov | literature review finds the WSLP 2026 MIL-NCE paper: BCE-only models are at chance there too |
| 12–16 Nov | our own re-implementation (P1): contrastive spotter, mirror/handedness views, 40 epochs, learned exemplars → CANDIDATE_P1 |
| 17 Nov | exact reproduction and 5-fold out-of-fold validation |
| 19 Nov | improvement experiments (4 seeds adopted; five ideas rejected); all-data retraining |

## B1. Training-free matching: distances, global and sliding windows [HISTORICAL]

Notation: Q = (q₁ … q_Tq), S = (s₁ … s_Ts), every frame a 100-number vector, Tq < Ts.

**Euclidean distance.** d(a, b) = √( Σₖ (aₖ − bₖ)² / D ), D = 100. *Example (D = 2):* a = (1, 2), b = (4, 6): √((9 + 16)/2) ≈ 3.54. Weakness: sensitive to overall magnitude.

**Cosine similarity and distance.** sim(a, b) = (a · b) / (‖a‖ ‖b‖), distance = 1 − sim. Here a · b = Σₖ aₖbₖ (the dot product) and ‖a‖ = √(Σₖ aₖ²) (the length). *Example:* a = (1, 2), b = (2, 4): sim = 10 / (√5 · √20) = 1, distance 0: they point the same way although b is twice as long. Cosine compares **pattern**, not size. It gave the largest single gain of the training-free system (AUC 0.541 → 0.570), and the same idea lives on in the neural model, whose frame embeddings have length 1 so that their dot product *is* a cosine similarity (C2).

**Global pooled matching (A1).** Average each video into one vector, compare once. Discards order and location; AUC 0.522 (qgroup).

**Sliding window (A2).** Resample the query to 0.75×, 1× and 1.33× its length, slide it along the sentence, keep the smallest mean frame distance: cost(j) = (1/L) Σᵢ d(qᵢ, s_{j+i}). AUC 0.542. Weakness: the speed change is uniform within a sign.

## B2. Dynamic Time Warping and subsequence DTW [HISTORICAL]

**Analogy.** Two people read the same sentence, one slowly and one fast. DTW lines up their words even though the timing differs, by stretching and squeezing time.

**Classic DTW.** C(i, j) = d(qᵢ, sⱼ) + min{C(i−1, j), C(i, j−1), C(i−1, j−1)}: the cheapest way to align the first i query frames with the first j sentence frames.

*Tiny example.* Q = (1, 3), S = (1, 1, 3), d = absolute difference: the optimal cost is 0 (1↔1, 1↔1, 3↔3); the repeated 1 is absorbed by warping.

**Subsequence DTW (SDTW).** We need the query to match **any part** of the sentence:

- **free start:** C(0, j) = d(q₀, sⱼ) for every j;
- **slope-constrained steps:** C(i, j) = min{ C(i−1, j−1) + Dᵢⱼ, C(i−1, j−2) + ½(Dᵢ,ⱼ₋₁ + Dᵢⱼ), C(i−2, j−1) + Dᵢ₋₁,ⱼ + Dᵢⱼ };
- **free end:** score = minⱼ C(Tq−1, j) / Tq.

Step (1,1) is a normal diagonal move; (1,2) spreads one query frame over two sentence frames (sentence slower; the ½ keeps about one cost unit per query frame); (2,1) squeezes two query frames into one (sentence faster). Code: `src/wpp/matching.py` (numpy) and `src/wpp/matching_torch.py` (GPU, unit-tested equal within 2.5 × 10⁻⁷).

```python
C[0] = D[0]                                         # free start: any sentence column
for i in range(1, Tq):
    c11 = C[i-1, j-1] + D[i, j]                     # diagonal step
    c12 = C[i-1, j-2] + 0.5*(D[i, j-1] + D[i, j])   # sentence slower
    c21 = C[i-2, j-1] + D[i-1, j] + D[i, j]         # sentence faster
    C[i] = min(c11, c12, c21)                       # (vectorised over j in the real code)
end = argmin(C[Tq-1]); score = C[Tq-1, end] / Tq    # free end, length-normalised
```

![Subsequence DTW on a synthetic example](figures/presentation/fig_sdtw.png)

**Score normalisation (s-norm).** Some queries look similar to everything. Compare a pair's cost c with the same query's costs against 50 random cohort sentences (mean μ_Q, standard deviation σ_Q) and the sentence's costs against 50 random cohort queries (μ_S, σ_S):

g = −½ [ (c − μ_Q)/σ_Q + (c − μ_S)/σ_S ].

The subscripts just say *whose* statistics they are (Q = this query's, S = this sentence's). The minus sign turns "low cost" into "high presence score". *Example:* c = 0.40 for a query that usually scores 0.50 ± 0.05 gives (0.40 − 0.50)/0.05 = −2: unusually good. Cohorts use unlabelled videos. AUC 0.570 → 0.582: method **A9** = SDTW + cosine + s-norm, the best training-free method for unseen queries (qgroup accuracy 0.550).

## B3. Exemplar-based spotting [HISTORICAL]

**Problem:** studio queries vs news sentences. **Idea:** compare the target sentence with *other news sentences* that training labels say contain (or do not contain) the query: same domain.

1. For query q, take up to 8 **positive exemplars** (training sentences labelled 1 for q) and up to 8 **negative exemplars**, never the target sentence and never a clip from its broadcast (same-source exclusion).
2. Cut each exemplar into 12-frame windows (stride 4).
3. SDTW each window inside the target; z-normalise against that window's costs on 64 random cohort sentences.
4. sim(E, S) = best (most negative) z-score among its windows, negated.
5. g_ex = mean over positives − mean over negatives.

Code: `src/wpp/exemplar.py`, `scripts/run_exemplar.py`; **B3** (order-independent per-pair sampling) was the final variant: pair-dev accuracy 0.572, AUC 0.598, the best single training-free method. It cannot work for a query with no labelled training sentences.

**Professor:** *Isn't using training labels cheating?* — "No. Like a nearest-neighbour classifier it uses labels of *other* sentences from allowed folds only, never the target's own label and never its broadcast."

## B4. The previous final system: calibrated fusion with fallback [HISTORICAL]

A9 and exemplar scores are almost uncorrelated (r = 0.08) but on different scales. Each score was converted into a **percentile** with an empirical CDF (ECDF) whose reference is the sel fold: F(x) = (number of reference scores ≤ x) / (size of reference). Then

g_fused = (1 − w)·F_A(g_A9) + w·F_E(g_ex),   w = 0.75 (chosen by sel AUC), threshold 0.558 (sel accuracy).

Queries without a positive exemplar fell back to A9 alone. Results on fold-0 pair-dev: accuracy **0.586** on all 5,034 pairs; 0.589 accuracy / 0.623 AUC on the 4,879 exemplar-eligible pairs. The AUC gain over exemplars alone was significant (+0.013 [0.008, 0.018]); the accuracy gain was not (+0.008 [−0.001, 0.017]). In 5-fold OOF validation the same recipe gives **0.591**.

The percentile fusion, the "weights and threshold chosen on sel only" rule and the ECDF code (`src/wpp/ensemble.py`) all **carry over** to the current system.

![Weight selection of the historical fusion on the sel fold](figures/presentation/fig_weight_selection.png)

## B5. Why the original system was limited

- **Hand-designed comparison.** DTW compares 100 hand-crafted numbers frame by frame. It cannot learn which differences matter (handshape) and which do not (signer style, blur, speed register).
- **Domain gap.** Studio vs news: A9 alone reached only 0.544 under pair.
- **Exemplars need labels and are slow.** About 7 minutes per run; useless for unseen queries.
- **Modest ceiling.** Around 59% accuracy, AUC 0.62, with several later tweaks (cosine exemplars, hand down-weighting) not transferring to held-out data.

## B6. Early learned models (L1–L3) and BCE-only underfitting [HISTORICAL]

Neural-network basics needed here:

- A **neural network** is a function with many adjustable numbers (**parameters**) trained to map inputs to outputs.
- An **embedding** is a learned vector such that similar things get similar vectors.
- A **loss function** measures how wrong predictions are. **Binary cross-entropy:** BCE = −[y log p + (1 − y) log(1 − p)]. For a 50/50 guess (p = 0.5) it equals ln 2 ≈ 0.693, so a loss stuck at 0.693 means "no better than a coin".
- The **learning rate** sets the size of each update; **AdamW** is the optimiser (Adam with decoupled weight decay).
- **Overfitting:** memorising training data and failing on new data. **Underfitting:** not fitting even the training data.

What we built (`src/wpp/model.py`, `scripts/train_model.py`):

- **L1 Siamese matcher** (394,050 parameters): a shared temporal-CNN encoder (2 linear layers + 4 residual dilated 1-D convolutions), the query × sentence cosine-similarity matrix, a small 2-D CNN looking for diagonal "match streaks", max over time.
- **L2/L3 MIL spotter** (768,781 parameters): a query-conditioned frame similarity pooled with a soft maximum over time (log-sum-exp).

Both passed the **overfit test** (100% and 95.3% on 64 pairs: the code works) but on 18,000 pairs the loss barely moved (L1: 0.6934 → 0.6800) and they stayed below the training-free methods (L1 AUC 0.514, L3 0.529, qgroup). Sixteen further runs with zoom/shear/crop augmentation (the supervisor's suggestion) also stayed at chance.

**Our first diagnosis (wrong):** "the input is too weak: missing query hands, a large domain gap, too little data; a bigger model would face the same problem."

## B7. The real cause: a yes/no loss gives no signal about *what* to compare

While reviewing the WSLP 2026 proceedings (12 November) we found a Task 3 system paper: Apurbo, Ali and Hasan, *Multiple-Instance Contrastive Alignment for Pose-Based Sign Spotting* (ACL Anthology 2026.wslp-1.8). Its ablation reports that **without the MIL-NCE contrastive loss their model is at chance** (accuracy 50.9%, AUC 0.51), and with it AUC 0.83. That was exactly our failure.

**Why BCE alone fails here.** At initialisation the embeddings are random, so every query looks equally (dis)similar to every sentence. The BCE gradient only says "this pair should score higher/lower"; it does not say *which* frames or features to bring together, and with a random similarity map almost any change helps as much as any other. The network finds no consistent direction and stays at the label prior. A **contrastive** loss instead says directly: "this sentence must be closer to *its* query than to the other queries in the batch", which builds a space in which similarity means sign identity. Once that space exists, the BCE head has something meaningful to read.

**We verified it on our own model** (D2): the same model, data and seed trained for the full 30 epochs without MIL-NCE stays at loss 0.6931 = ln 2, training AUC 0.51, dev AUC 0.501. With MIL-NCE: dev AUC 0.72.

![Same model with and without MIL-NCE](figures/presentation/fig_p1_nce_ablation.png)

**Lesson for the viva:** the bottleneck was the **training objective**, not model capacity or data quality alone. Our first edition's conclusion was wrong, and we say so openly.

## B8. From the paper to our implementation

No code was released with the paper, so everything in `src/wpp/contrastive.py` and `scripts/train_contrastive.py` is our own implementation, written from the paper's description and our own design decisions. Part C explains it; C13 lists exactly what came from the paper, what we added, and what we did not implement.

The development steps, each chosen on the **sel** fold (fold-0 dev numbers shown for reference):

| Step | sel AUC | dev accuracy | Why |
|---|---|---|---|
| P1, 30 epochs, classifier head | 0.721 | 0.638 | first working learned model |
| read the embedding similarity σ instead of the head | 0.731 | 0.658 | σ is what MIL-NCE optimises directly |
| + mirror view (average with the mirrored pair) | 0.751 | 0.678 | two in-distribution views reduce noise |
| + handedness view (max of same-hand / swapped-hand) | 0.757 | 0.679 | left-handed vs right-handed signers |
| train 40 instead of 30 epochs | 0.791 | 0.701 | the cosine schedule ended while the model still improved |
| 2 seeds + learned exemplars (CANDIDATE_P1) | 0.804 | 0.708 | independent errors cancel; news-domain view of the sign |
| 4 seeds (CANDIDATE_P1_4seed) | 0.810 | 0.719 | more independent errors cancel |

![From training-free matching to the contrastive spotter](figures/presentation/fig_p1_progression.png)

## B9. Ablations and rejected experiments (all **[REJECTED]** unless stated)

| Idea | What happened | Why |
|---|---|---|
| BCE-only learned models (L1–L3, 16 augmentation runs, P1 without MIL-NCE) | chance | no learning signal through a random similarity map (B7) |
| Zoom / shear / side-crop augmentation (supervisor suggestion) | no sel gain; worse hand detection on warped raw frames | zoom is exactly cancelled by our shoulder normalisation |
| Query re-extraction with upscaled / signer-centred crops | no change in hand detection | the signer already fills the frame |
| Cosine distance inside exemplar windows (B4) | sel AUC 0.605 vs 0.613 | the window z-normalisation already handles scale |
| Down-weighting hand features | calibration AUC up, dev AUC not | gain did not transfer to held-out data |
| Averaging all four mirror views | sel 0.723 vs 0.751 (30 epochs) | the swapped-hand view is usually wrong; only its maximum helps |
| Short early-stopping patience (5) | stopped every model at epoch 0 | the contrastive model is flat for about 8 epochs before improving |
| Keeping the old training-free system in the fusion | weight 0 chosen on sel in all 5 folds | its evidence is covered by the learned model |
| Larger network (12.1M parameters, d = 384, 6 layers) | worse: dev accuracy 0.628 vs 0.701 | learns more slowly; under-fitted after 40 epochs |
| s-norm on the network score | worse in 10/10 models | contrastive scores are already comparable across videos |
| Speed test-time augmentation (0.8×, 1.25×) | ±0.001 AUC | training already randomises speed |
| Learned decision-maker (stacking MLP) | apparent +1.6 points, mostly a video-fingerprint label prior | shortcut via recurring videos; only +0.4–0.7 with video-disjoint training |
| **Adopted:** 4 seeds instead of 2 | +1.1 points, CI [0.3, 1.9] (fold 0) | — |
| **Adopted for the final retrain:** more training data | single-model AUC +0.017 [0.008, 0.026] from 70% → 80% | the model is still data-limited |

## B10. How the research direction evolved (the story to tell)

1. **Understand the data first.** The audit found the annotation shortcut and the video reuse, which defined honest evaluation.
2. **Build strong, transparent baselines.** Training-free alignment showed there *is* a signal (AUC 0.58 for unseen signs).
3. **Exploit the structure honestly.** Exemplars use in-domain references without touching target labels → 0.586.
4. **A negative result that turned out to be informative.** Learned models stuck at ln 2. We first blamed the data.
5. **Literature check corrected us.** The paper's ablation showed the missing ingredient was the contrastive objective.
6. **Re-implement, then improve and stress-test.** Our own implementation, selected on sel, robust on harder splits, validated on all data by 5-fold CV, reproduced bit for bit.
7. **Test more ideas, adopt only what survives held-out checks.** One adopted (seeds), one used for the final retrain (data), five rejected with reasons.

---

# Part C — The current model and methodology [CURRENT]

Code: `src/wpp/contrastive.py` (model and loss), `scripts/train_contrastive.py` (training), `scripts/eval_contrastive.py` (score views on sel/dev), `scripts/learned_exemplar.py` (learned exemplars on sel/dev), `scripts/p1_infer_split.py` (val/test scores), `scripts/fuse_candidates.py` and `scripts/fuse_alldata.py` (fusion and threshold). "P1" is the experiment name of this model family.

## C1. Architecture overview: from input to prediction

![Architecture of the contrastive Siamese pose spotter (as implemented)](figures/presentation/fig_p1_architecture.png)

In one paragraph: the query and the sentence (each a T × 100 landmark matrix) go through **one shared encoder** that turns every frame into a 256-number vector of length 1 and also summarises the query into one pooled vector v_q. The **decision score** is the similarity between v_q and the best-matching sentence frame, σ = maxₜ ⟨z_s[t], v_q⟩. Training uses two losses: a classifier head that reads a frame-to-frame **cosine similarity map** with **multiple-instance (MIL) pooling** is trained with **BCE**, and the embeddings are trained with the contrastive **MIL-NCE** loss. At test time σ is computed in several mirror views, averaged over **4 independently trained models**, and fused with a **learned-space exemplar** score; a threshold gives 0/1.

**Step by step for one pair:**

1. Load both landmark sequences (A5); standardise with the statistics stored in the checkpoint.
2. Encode both with the shared encoder → query frame embeddings z_q, pooled query vector v_q, sentence frame embeddings z_s (C2–C3).
3. σ = maxₜ ⟨z_s[t], v_q⟩ in four mirror views → handedness score (C8).
4. Repeat for 4 models; z-score each with its own sel statistics; average (C9).
5. Learned-exemplar score for the same pair (C10).
6. Percentile fusion 0.75 / 0.25 and threshold → `is_present` (C11).

## C2. The shared (Siamese) encoder (`SpotEncoder`)

A **Siamese** network passes two inputs through the *same* encoder (shared weights) and compares the outputs. Sharing weights means query and sentence frames are mapped into **one common space**, so their similarity is meaningful, and every training pair teaches the encoder about both kinds of video.

For each frame vector xₜ (100 numbers, standardised):

1. **Stem** (a small two-layer network applied to each frame): hₜ = W₂ · GELU(W₁ xₜ), with dropout 0.1; d = 256. GELU is a smooth version of ReLU.
2. **Local temporal convolution** (a residual 1-D convolution over time, kernel 5, 8 channel groups): h ← h + LayerNorm(GELU(Conv1d(h))). Each frame now also "sees" its two neighbours on each side: short-range motion.
3. **Position and domain embeddings:** hₜ ← hₜ + pₜ + e_dom. pₜ is a **learned positional embedding** (one learned vector per frame index, up to 512) that tells the Transformer *when* a frame occurs; e_dom is a **learned domain embedding**, one vector for "sentence" (0) and one for "query" (1). The weights are shared, but this flag lets the encoder treat studio queries and news sentences slightly differently, which helps with the domain gap.
4. **Transformer** (4 layers, C3) → final LayerNorm.
5. **Unit-length frame embeddings:** z[t] = h[t] / ‖h[t]‖. Because every z has length 1, a dot product of two embeddings *is* their cosine similarity (B1).
6. **Attention pooling** (query summary): weights wₜ = softmax over t of (u · hₜ), with u a learned vector; v = normalise(Σₜ wₜ hₜ). The network learns which frames of the query matter most (the core of the sign rather than transitions).

Padding: videos in a batch have different lengths; a mask makes padded frames invisible to attention, pooling and the maximum.

**Size.** 3,952,643 parameters in total (`params` in `reports/experiments/P1b_pair_s0_e40/metrics.json`).

## C3. The Transformer and attention

A **Transformer layer** lets every frame look at every other frame of the same video and decide how much each one matters. For each frame the layer computes three vectors by learned linear maps: a **query** qᵢ ("what am I looking for?"), a **key** kⱼ ("what do I contain?") and a **value** vⱼ ("what do I pass on?"). (These attention "queries" have nothing to do with our query *videos*.)

Attention(Q, K, V) = softmax( Q Kᵀ / √d_k ) V

- Q Kᵀ: how well each frame's question matches each frame's content (a T × T table);
- dividing by √d_k (the vector size per head) keeps the numbers in a range where softmax is not saturated;
- softmax turns each row into weights that sum to 1;
- multiplying by V mixes the frames' content with those weights.

**Multi-head** attention does this 8 times in parallel with different learned maps (8 heads × 32 dimensions = 256), so different heads can track different things (for example hand shape vs movement path). Each layer is **pre-norm**: h ← h + MHA(LayerNorm(h)), then h ← h + FFN(LayerNorm(h)), where FFN is a two-layer network with 1,024 hidden units and GELU. The **residual** "h +" paths make deep networks train stably. We use 4 such layers (`nn.TransformerEncoderLayer(d=256, heads=8, 4·d, dropout 0.1, norm_first=True)`).

**Why a Transformer?** Sign recognition depends on context: the same hand position means different things depending on what comes before and after. Attention gives every frame access to the whole sequence; the convolution in C2 adds short-range motion detail.

## C4. The frame-to-frame similarity map (classifier branch)

For a pair, the cosine similarity of every sentence frame with every query frame:

A[t, i] = ⟨z_s[t], z_q[i]⟩,   a Ts × Tq table (values between −1 and 1).

If the sign occurs, a bright diagonal band appears where the sentence frames line up with the query frames. From A the model computes an **alignment trace**, one number per sentence frame:

aₜ = Σᵢ softmaxᵢ(β · A[t, i]) · A[t, i]

a "soft maximum" over query frames: for each sentence frame, how well does it match its best-fitting query frame(s)? β = exp(learned parameter), initialised at 10, controls how sharp the soft maximum is.

## C5. Multiple-instance learning and temporal pooling

In **multiple-instance learning (MIL)** a label belongs to a **bag** of instances, not to each instance. Here the bag is the sentence and the instances are its moments: label 1 means "at least one moment contains the sign", but we never know which. So the model must pool over time in a way that lets *one* good moment decide.

From the trace aₜ the classifier branch builds these features (`ContrastiveSpotter.forward`):

- **multi-scale window maxima:** for windows of w ∈ {1, 5, 9, 17, 33} frames, the mean of a over each window, then the maximum over positions. Short windows catch a brief sign, long windows a slow one;
- the mean of the top-5 values of a, the mean of a, and the global maximum of A;
- **interaction (cross-attention) branch:** v_q attends over the sentence frames, giving a context vector c; then [c, v_q, c ⊙ v_q, c − v_q] (⊙ = element-wise product).

An MLP (256 hidden units) maps all of this to one logit ℓ, and p = sigmoid(ℓ) is the head's presence probability.

**The decision score is also an MIL pooling:** σ(q, s) = maxₜ ⟨z_s[t], v_q⟩ takes the *best moment* in the sentence. "Multiple-instance" = we take the maximum over unknown positions.

## C6. The two losses: BCE and MIL-NCE

**BCE with label smoothing** (trains the head):

ỹ = y(1 − 0.1) + 0.5 · 0.1   (so 1 → 0.95, 0 → 0.05);   L_BCE = −[ỹ log p + (1 − ỹ) log(1 − p)].

Label smoothing stops the model from becoming over-confident on noisy labels (A3.6).

**MIL-NCE** (trains the embedding space; `mil_nce` in `contrastive.py`). Inside a batch of 32 pairs take the P positive pairs (about 16). For positive sentence i and positive query j:

σᵢⱼ = maxₜ ⟨z_s,i[t], v_q,j⟩   (the best moment of sentence i for query j)

This gives a P × P table whose diagonal holds the true pairs. Treat each row as a classification "which of these queries is mine?":

L_s→q = − (1/P) Σᵢ log [ exp(σᵢᵢ / τ) / Σⱼ exp(σᵢⱼ / τ) ],   τ = 0.07,

and symmetrically each column ("which sentence is mine?"); L_NCE = ½ (L_s→q + L_q→s). The temperature τ makes the softmax sharp, so the model is pushed hard to separate its own pair from near-misses.

**Masking (important for correctness):** an off-diagonal entry (i, j) is removed from the softmax if query j is the same query as row i's, or if (sentence i, query j) is a *known positive pair* according to the **fit-fold training labels**. Otherwise the loss would push apart a sentence and a query that genuinely match. The mask uses training labels only, never dev/val/test.

**Why it is called MIL-NCE.** NCE (noise-contrastive estimation / InfoNCE) is the "pick your partner among distractors" softmax; MIL because the similarity takes the maximum over the unknown time position (Miech et al., 2020, introduced MIL-NCE for video–text learning).

**Total loss:** L = L_BCE + 0.3 · L_NCE.

**Intuition with an analogy.** BCE alone is like grading a student only "right/wrong" on whether two photos show the same person, starting from a student who cannot see faces at all: the feedback never says *what* to look at. MIL-NCE is like showing the student one photo and sixteen candidates and saying "this one is the match": it forces them to discover the features that identify people.

## C7. Training procedure

| Setting | Value (validated recipe, `train_contrastive.py`) |
|---|---|
| Data | fit fold (70%) of the pair split, or of each CV fold; all-data retrain: all 25,392 unique pairs (C12) |
| Batch / epochs | 32 pairs, **40 epochs** |
| Optimiser | AdamW, learning rate 3 × 10⁻⁴, weight decay 0.02, gradient clipping at norm 1 |
| Schedule | linear warm-up over the first 5% of steps, then cosine decay to 0 |
| EMA | an exponential moving average of the weights (decay 0.999) is what is evaluated and saved |
| Precision | bfloat16 autocast on the GPU |
| Sequence caps | query ≤ 64 frames, sentence ≤ 192 frames (longer ones are resampled) |
| Checkpoint | epoch with the best sel AUC (validated runs: epochs 39, 35, 39, 37 of 40); all-data runs: last epoch |
| Seeds | 0, 1, 2, 3 (one model per seed) |
| Time | about 36–47 minutes per model on an RTX 4060 laptop GPU |

**Training augmentation** (`PairSet.__getitem__`), applied fresh every time a pair is drawn:

- time resampling: query × 0.8–1.25 of its length, sentence × 0.9–1.1 (speed variation);
- left–right mirroring of **both** clips together with probability 0.5 (one decision per pair, so a positive stays positive);
- small Gaussian noise (standard deviation 0.02 query, 0.01 sentence);
- **articulator dropout:** with probability 0.1 one query hand is blanked (shape and visibility flag set to 0), simulating a missed hand.

**Training dynamics.** sel AUC stays flat for about 8 epochs while the contrastive term organises the space, then rises steadily (figure in B7). This is why early stopping with short patience is dangerous (B9).

**Leakage checks inside the trainer:** assertions that fit, sel and dev share no pair (and, for the qgroup/source splits, no query/broadcast).

## C8. Inference: the decision score and test-time views

The classifier head is used during training, but the **decision score is σ** (C5), because it scored better than the head in every run (40 epochs, seed 0: sel AUC 0.775 vs 0.764) and is exactly what MIL-NCE optimises.

**Mirror and handedness views** (`eval_contrastive.py`, `p1_infer_split.py`). `mirror()` (`scripts/train_model.py`) flips x coordinates, swaps left/right body points and swaps the two hand blocks and flags. Four views per pair:

- P: plain; M: both clips mirrored; QM: only the query mirrored; SM: only the sentence mirrored.

handedness score = max( (P + M)/2, (QM + SM)/2 )

(P + M)/2 is the "same-hand" reading (the model saw mirrored pairs in training, so both are in-distribution); (QM + SM)/2 is the "swapped-hand" reading (a left-handed dictionary signer vs a right-handed news signer). Taking the **maximum** works; averaging all four views hurts (B9). In the code this score is the column `p1_sigma_handmax`.

## C9. The seed ensemble (`zmean` in `fuse_candidates.py`)

Four models trained identically except for the random seed. Their raw scores are on slightly different scales, so each model's score is z-scored with **its own fixed sel statistics** before averaging:

zₖ = (σₖ − μₖ) / sₖ,   P1 = (1/4) Σₖ zₖ

where μₖ and sₖ are the mean and standard deviation of model k's scores on the 2,501 sel pairs. Using fixed reference statistics (not the test file's own) means a pair's score never depends on which other pairs are scored with it. Why it helps: each network ends in a slightly different solution and makes partly different mistakes; averaging cancels some of them (1 → 2 seeds +0.7 points, 2 → 4 seeds +1.1 points on fold 0).

## C10. Learned-space exemplars (`learned_exemplar.py`, `p1_infer_split.py`)

The same "compare news with news" idea as B3, but in the learned embedding space ("dictionary → find it in news → search with that", after Momeni et al., 2020):

1. For pair (s, q), take q's positive (and negative) exemplar sentences with **exactly the B3 safeguards** (`wpp.exemplar.select_exemplars`): never s itself, never a clip from s's broadcast, at most 8 of each, deterministic per-pair sampling, and only labels from allowed folds (sel pairs: fit labels; dev pairs: fit + sel; val/test: all training labels).
2. In each exemplar E locate the sign: t* = argmaxₜ ⟨z_E[t], v_q⟩; the **instance embedding** e is the normalised mean of z_E over frames t* − 1 … t* + 1: "this sign as performed by a news signer".
3. sim(s, e) = maxₜ ⟨z_s[t], e⟩; lex = mean over positive instances − mean over negative instances (0 if none).
4. Average the plain and mirrored versions (`lex_tta`), then z-score and average over the 4 models like C9.

If a query has no positive exemplar (unseen or rare queries; about 1.5–2% of val/test pairs), lex is missing and the fusion uses the P1 score alone. This replaces the historical A9 fallback.

## C11. Fusion and threshold selection

**Fusion** (identical code path for both candidates): each component is turned into a percentile with an ECDF whose reference is that component's scores on the sel pairs, then

fused = 0.75 · F_P1(P1) + 0.25 · F_lex(lex)   (or F_P1(P1) alone when lex is missing).

The weights come from a simplex grid (step 0.25) over three components (old system, P1, lex), chosen by **sel AUC**. The old system got weight 0 in fold 0 and in all four other CV folds.

**Threshold, sel-calibrated candidate (`CANDIDATE_P1_4seed`):** the threshold that maximises accuracy on the sel fold: **0.4780**. On fold-0 dev this gives accuracy 0.719 at a predicted positive rate of 0.527 (true base rate 0.506). On val/test it predicts 53.2% / 51.8% positives.

**Threshold, all-data candidate (`CANDIDATE_P1_ALLDATA_4seed`):** see C12 — there is no held-out sel fold, so the threshold is fixed by matching the sel-calibrated candidate's predicted positive rate on each split.

## C12. All-data retraining and the rate-matched threshold

**Why retrain.** X3 showed the model is still data-limited (70% → 80% of the pairs: dev AUC +0.017). The final step therefore trains the same four models on **all 25,392 labelled pairs** (`scripts/run_alldata_queue.sh`, flag `--train-on-all`): seeds 0–3, 40 epochs, identical hyperparameters, and the last epoch is kept because nothing is left to select on (the validated runs' best epochs were 39 / 35 / 39 / 37 anyway).

**Two problems once every label is used for training:**

1. *No sel fold for the threshold.* Solution: the **rate-matched threshold** (`fuse_alldata.rate_threshold`). For each split, take the fraction of pairs the sel-calibrated 4-seed candidate predicts as present (val 0.5322, test 0.5177); with n unique pairs and k = round(rate · n), the threshold is the midpoint between the k-th and (k+1)-th highest fused scores. Result: val 0.43676, test 0.43870. Only predicted labels of another system are used, never ground truth.
2. *No independent reference for the percentiles.* The ECDFs and z-scores use the all-data models' own sel scores (values only). These pairs are now in-sample, so the fused score is on a different scale from the 4-seed candidate's; only ranking and rate are comparable.

**Evidence the rule is sound** (`reports/alldata/calibration_check.json`): in 5-fold CV, swapping each fold's sel threshold for a transferred rate changes mean OOF accuracy from 0.71458 to 0.71446; in a fold-0 simulation with fit+sel training the rate-matched threshold gave dev accuracy 0.704 (AUC 0.802). And running the same fusion code on the four validated models reproduces `CANDIDATE_P1_4seed` byte-identically (`fuse_alldata.py --selftest`).

**Analogy.** A teacher who marked last year's exam with a known pass mark gets a new, slightly different marking scheme. Without an answer key, the teacher keeps the same proportion of passes and ranks students with the new scheme.

## C13. Published paper vs our implementation

The paper is Apurbo, Ali and Hasan, *Multiple-Instance Contrastive Alignment for Pose-Based Sign Spotting*, WSLP 2026 (ACL Anthology 2026.wslp-1.8). The paper column below lists only what our literature notes (`reports/RESEARCH_LANDSCAPE.md`) record from it; we did not have the authors' code.

| Aspect | 1. Paper proposes | 2. We implemented | 3. We tested | 4. We adopted | 5. Not implemented by us |
|---|---|---|---|---|---|
| Pose input | MediaPipe after a YOLOv8-pose signer crop | our own MediaPipe Holistic 100-d features, no crop | crop / upscale re-extraction (no change in detection) | our features | YOLOv8 crop |
| Encoder | Siamese pose encoder, 4-layer Transformer, d = 256, 2.86M parameters | shared stem + grouped temporal conv + learned position + domain embedding + 4-layer pre-norm Transformer, d = 256, 8 heads, 3.95M parameters | d = 384 / 6 layers (worse) | d = 256, 4 layers | the paper's exact layer details are unknown to us |
| Similarity map + MIL pooling | explicit cosine similarity map, multi-scale MIL pooling | cosine map, soft alignment trace, windows 1–33, top-5, mean, max | inside the head | yes (head, training signal) | — |
| Loss | BCE + 0.3 × MIL-NCE | BCE (smoothing 0.1) + 0.3 × MIL-NCE, τ = 0.07, known-positive masking | without MIL-NCE (chance) | yes | — |
| Other components | face, velocity and cross-attention reported as within noise | cross-attention branch included; face and velocity not used | — | cross-attention kept (never ablated by us) | face and velocity features in P1 |
| Decision score | (classifier output, as we understand it) | embedding similarity σ instead of the head | head vs σ vs align | σ with handedness view | — |
| Test-time views, seeds, exemplars | not recorded in our notes | mirror + handedness views, 4-seed z-mean, learned-space exemplars | yes (D3–D5) | yes | — |
| Reported results | 72.69% accuracy on the official blind test; 72.37% pair-level OOF; 69.96% sentence-grouped | — | our OOF: 0.715 (2 seeds); our held-out broadcasts: 0.669 (1 seed) | — | official evaluation of our system |

**How to say it:** "We re-implemented the paper's central idea, a Siamese pose encoder trained with BCE plus MIL-NCE, from its description, because no code was released. Our implementation differs in input features, size and several components, and we added the embedding-similarity decision score, the handedness view, the seed ensemble and learned exemplars. Our numbers are our own internal results; we do not claim to have reproduced the paper's official score."

## C14. Reproducibility

- **Determinism.** Re-training the seed-0 model from scratch with the original command gives a **bit-identical** model: the same loss and sel AUC at all 40 epochs, and every score file differs by exactly 0. Re-running the fusion writes byte-identical submissions (`reports/CV_REPRODUCIBILITY_RESULTS.md`). This holds on our machine (RTX 4060, PyTorch 2.11 + CUDA 12.8); another GPU or library version may differ slightly.
- **Everything is a file.** Each run saves `models/<run>.pt` (weights, standardisation statistics, all arguments), `reports/experiments/<run>/{config,metrics}.json` (per-epoch history) and score CSVs in `outputs/predictions/`.
- **One-command rebuilds.** `scripts/build_candidate.sh` (2-seed candidate), `scripts/run_cv_queue.sh` + `scripts/cv_evaluate.py` (5-fold CV), `scripts/run_alldata_queue.sh` + `scripts/reproduce_alldata_inference.sh` (all-data candidate); `scripts/audit_alldata.py` checks the all-data candidate end to end.
- **Tests.** `tests/test_matching.py`, `test_final.py`, `test_augment.py`, `test_contrastive.py`, `test_splits.py`: 30 tests, run with `python tests/<file>.py`.

---

# Part D — Experimental results

All numbers are **internal** results on held-out folds of the labelled training CSV. **None is an official score.** "Fold 0" = the original pair split (dev = 5,034 pairs); "OOF" = 5-fold out-of-fold over all 25,392 pairs.

## D1. Baselines [HISTORICAL]

**qgroup protocol (unseen queries, n = 4,239):**

| ID | Method | Accuracy | ROC-AUC | Conclusion |
|---|---|---|---|---|
| A1 | global average | 0.511 | 0.522 | barely above chance: timing matters |
| A2 | sliding window | 0.527 | 0.542 | localisation helps |
| A3 | subsequence DTW (Euclidean) | 0.531 | 0.541 | ≈ sliding |
| A7 | SDTW + cosine | 0.548 | 0.570 | largest single gain |
| A9 | SDTW + cosine + s-norm | **0.550** | **0.582** | best training-free method for unseen queries |
| L1 / L3 | BCE-only learned matcher / MIL spotter | 0.510 / 0.534 | 0.514 / 0.529 | underfit |

**pair protocol (fold 0, n = 5,034):**

| Method | Accuracy | ROC-AUC |
|---|---|---|
| A9p (A9 under pair) | 0.544 | 0.572 |
| B3 exemplar spotting | 0.572 | 0.598 |
| L2 BCE-only MIL spotter | 0.527 | 0.535 |
| **Previous FINAL** (0.25·A9p + 0.75·B3, A9 fallback) | **0.586** | 0.623 (eligible pairs) |

**Ablations of the training-free system (qgroup ROC-AUC):** normalisation 0.517 → 0.541; idle trimming 0.531 → 0.541; cosine 0.541 → 0.570; s-norm 0.541 → 0.570 (Euclidean) and 0.570 → 0.582 (cosine).

![Ablations of the training-free system](figures/presentation/fig_ablation.png)

## D2. The contrastive-learning ablation [CURRENT, decisive]

Same model (3.95M parameters), same data, same seed, 30 epochs; only the MIL-NCE term differs (`P1a_pair_s0` vs `P1a_pair_noNCE_full_s0`):

| Training loss | Training-sample AUC | Dev accuracy | Dev ROC-AUC |
|---|---|---|---|
| BCE only | 0.509 | 0.499 | 0.501 |
| BCE + 0.3 × MIL-NCE (classifier head) | 0.809 | 0.638 | 0.717 |
| BCE + 0.3 × MIL-NCE (embedding score, handedness view) | — | 0.679 | 0.756 |

Without MIL-NCE the training loss stays at 0.6931 = ln 2 for all 30 epochs. This reproduces, on our own implementation, the paper's finding (its model without MIL-NCE: accuracy 50.9%, AUC 0.51).

## D3. Decision score and test-time augmentation (fold 0, seed 0, 40 epochs)

| Score (`P1b_pair_s0_e40`) | sel AUC | Dev accuracy | Dev ROC-AUC |
|---|---|---|---|
| classifier head | 0.764 | 0.679 | 0.753 |
| embedding similarity σ | 0.775 | 0.685 | 0.765 |
| σ, mirror view (P + M)/2 | 0.786 | 0.701 | 0.780 |
| **σ, handedness view** (selected on sel) | **0.791** | **0.701** | **0.782** |
| alignment score, handedness view | 0.786 | 0.697 | 0.780 |

Selection was by sel AUC; dev agrees. Speed test-time augmentation (query at 0.8× and 1.25×) changed AUC by at most ±0.001 in all 10 models tested **[REJECTED]**.

## D4. Training length and seeds

| Comparison (fold 0, handedness view) | sel AUC | Dev accuracy | Dev AUC |
|---|---|---|---|
| seed 0, 30 epochs | 0.757 | 0.679 | 0.756 |
| seed 0, 40 epochs | 0.791 | 0.701 | 0.782 |
| seed 1, 40 epochs | 0.789 | 0.701 | 0.784 |
| seeds 2 / 3, 40 epochs (single models) | 0.789 / 0.789 | 0.698 / 0.705 | — |
| 2-seed ensemble + learned exemplars (CANDIDATE_P1) | 0.804 | 0.708 | 0.797 |
| **4-seed ensemble + learned exemplars (CANDIDATE_P1_4seed)** | **0.810** | **0.719** | **0.807** |

4 vs 2 seeds, paired bootstrap on fold-0 dev: accuracy **+1.1 points, 95% CI [0.3, 1.9]** (by pair and by query), AUC +0.010 [0.007, 0.014]. **This 4-seed gain is measured on fold 0 only; it has not been confirmed by 5-fold cross-validation** (that would need 8 more training runs).

## D5. Exemplar fusion

| System (fold 0) | sel AUC | Dev accuracy | Dev AUC |
|---|---|---|---|
| learned exemplars alone (40 epochs) | about 0.74 | — | about 0.74 |
| historical Euclidean exemplars (B3) alone | 0.613 | 0.572 | 0.598 |
| 2-seed P1 alone | 0.799 | 0.708 | 0.792 |
| 2-seed P1 (0.75) + learned exemplars (0.25) | 0.804 | 0.708 | 0.797 |

Learned exemplars are much better than the historical ones and give a small **ranking** gain in the fusion (AUC +0.005); dev accuracy is unchanged. The old training-free system receives weight 0 once P1 is trained for 40 epochs (it helped the 30-epoch model slightly, +0.007 sel AUC).

**Against the previous FINAL system** (paired bootstrap, 4,879 exemplar-eligible fold-0 dev pairs):

| Candidate | Δ accuracy (95% CI) | Δ ROC-AUC (95% CI) |
|---|---|---|
| 2 seeds (CANDIDATE_P1) | +0.120 [0.103, 0.137] | +0.176 [0.158, 0.192] |
| 4 seeds (CANDIDATE_P1_4seed) | +0.130 [0.113, 0.147] | +0.186 [0.168, 0.202] |

## D6. Five-fold out-of-fold validation (2-seed recipe)

Every one of the 25,392 labelled pairs is predicted once by models that never saw it; both recipes are rebuilt from scratch in each fold with every choice made on that fold's sel (`reports/CV_REPRODUCIBILITY_RESULTS.md`, `reports/cv/cv_summary.json`).

| Fold | Dev pairs | Previous FINAL accuracy | Candidate accuracy | Candidate macro-F1 | Candidate AUC | Weights old / P1 / lex |
|---|---|---|---|---|---|---|
| 0 (original dev) | 5,034 | 0.586 | 0.708 | 0.708 | 0.797 | 0 / 0.75 / 0.25 |
| 1 | 4,996 | 0.604 | 0.717 | 0.717 | 0.803 | 0 / 0.75 / 0.25 |
| 2 | 5,073 | 0.592 | 0.729 | 0.729 | 0.814 | 0 / 0.75 / 0.25 |
| 3 | 5,070 | 0.592 | 0.710 | 0.710 | 0.796 | 0 / 0.75 / 0.25 |
| 4 | 5,219 | 0.584 | 0.709 | 0.709 | 0.805 | 0 / 0.75 / 0.25 |
| **Pooled** | **25,392** | **0.591** | **0.715** | **0.715** | **0.803** | identical in every fold |

- Paired difference, pooled: **+0.123** accuracy; 95% CI [0.116, 0.131] resampling pairs, [0.093, 0.155] resampling whole queries.
- Pooled precision / recall: candidate 0.721 / 0.702; previous FINAL 0.610 / 0.510.
- Training-free A9 alone, pooled: 0.543 accuracy, 0.566 AUC.
- Single-seed version of the whole recipe: pooled 0.708 (AUC 0.793).
- Each of the 10 single models lands at 0.693–0.724 dev accuracy.

![Five-fold out-of-fold validation](figures/presentation/fig_p1_cv_folds.png)

**What it means:** the fold-0 result was not luck of the split; the gain is stable (fold spread sd 0.009 vs a gain of 0.123); the fusion weights were not over-fitted to one sel fold. **What it does not mean:** it is still the pair protocol (videos recur, like the official sets) and still internal.

## D7. Robustness: how much is genuine spotting?

| Check (single P1 model, handedness view) | Dev accuracy | Dev AUC | A9 on the same split |
|---|---|---|---|
| pair split, 40 epochs | 0.701 | 0.782 | 0.544 / 0.572 |
| **held-out broadcasts** (source split, 40 epochs): dev sentences from broadcasts never seen in training | **0.669** | **0.734** | 0.542 / 0.564 |
| **unseen query signs** (qgroup, 30 epochs, alignment score) | **0.611** | **0.665** | 0.550 / 0.582 |

- Held-out broadcasts cost about 3 points: a small part of the pair-split score comes from having seen the sentence clips; most of it is genuine spotting. (The paper reports a similar 2.7-point gap.)
- Unseen signs are harder: training AUC 0.89 vs dev 0.67, so the model partly memorises the queries it trained on, yet still beats A9 by about 6 points.
- Rows without exemplars (rare queries) are scored by P1 instead of the old A9 fallback: on the 155 such fold-0 rows, accuracy 0.61 vs 0.49 (30-epoch model).

![Robustness on harder splits](figures/presentation/fig_p1_robustness.png)

## D8. Rejected improvement experiments, in numbers (fold 0) [REJECTED]

| # | Idea | Result | Reason |
|---|---|---|---|
| X2 | larger network, 12.1M parameters (d = 384, 6 layers) | sel 0.705, dev accuracy 0.628, AUC 0.694 (baseline 0.791 / 0.701 / 0.782); training AUC 0.746 vs 0.914 | learns more slowly; under-fitted in the same 40-epoch schedule |
| X4 | s-norm of the network score | worse in 10/10 models (sel −0.002 to −0.010) | contrastive scores are already comparable across videos; cohort noise |
| X5 | speed test-time augmentation | ±0.001 AUC | speed invariance already learned from training augmentation |
| X6 | learned decision-maker (stacking MLP on all scores + video "reliability" features) | apparent 0.730 (+1.6); reliability features alone 0.631; with fully video-disjoint training only +0.4 [0.0, 0.8] to +0.7 [0.2, 1.3] | memorises recurring videos' label priors: an annotation shortcut that would also act on val/test |

**X6 is the most instructive negative result.** Video-level features (length, hand-detection rate) act as a *fingerprint* of a video. Because the pair protocol reuses videos across folds, the stacker learned "this video is usually labelled present" from other folds. Diagnostics proved it: query features only on unseen queries 0.494; sentence features only on unseen sentences 0.517 (chance). Lesson: with recurring videos, a learned decision-maker must be validated on video-disjoint splits; our pair folds alone would have overstated its gain about threefold.

**X3, more training data [used for the final retrain]:** one model trained on fit + sel (80%) instead of fit (70%), last epoch: dev AUC 0.782 → **0.799** (+0.017 [0.008, 0.026]); at a fixed 50% predicted-positive rate, accuracy 0.701 → 0.709 (+0.8 [−0.5, 2.0], not significant for a single model).

## D9. All-data retraining and the new candidate

**What was done.** The four 4-seed models were retrained with the identical recipe on all 25,392 labelled pairs (`ALL_P1_s0–s3_e40`; 40/40 epochs each, 3,090–3,253 s, 3,952,643 parameters). Fusion weights stayed P1 0.75 / lex 0.25; the threshold was rate-matched per split (C12). Files: `outputs/submission_{val,test}_CANDIDATE_P1_ALLDATA_4seed.csv`.

| | val | test |
|---|---|---|
| threshold (rate-matched) | 0.4368 | 0.4387 |
| predicted positive rate | 0.532 | 0.517 |
| decision agreement with the 4-seed candidate | 0.870 | 0.858 |
| Spearman score correlation with the 4-seed candidate | 0.911 | 0.911 |
| decision agreement with FINAL | 0.614 | 0.616 |

**Audit: 12/12 checks PASS** (`scripts/audit_alldata.py` → `reports/alldata/AUDIT.json`): each run's configuration equals its validated counterpart; no val/test labels used; weights and thresholds reproduced independently; official format including the duplicate test row; 21 protected files byte-identical; a fresh second inference run byte-identical in all 36 files.

**What it is not.** Not measured. The training-log numbers (sel AUC 0.93–0.96, "dev" 0.85–0.90) are in-sample fit diagnostics. Agreement is not accuracy. Say: "same validated recipe, more data; the gain is expected from X3, not measured." Details: `reports/alldata/ALLDATA_CANDIDATE.md`.

## D10. Limitations

1. **Internal evaluation only.** No official val/test score exists; the evaluation portal appears closed.
2. **Pair protocol.** Videos recur between training and evaluation pairs, as in the official sets; the source and qgroup splits are the evidence for new videos, and they are 3 and about 9 points lower.
3. **Partial dev reuse.** Around 15 configurations were compared on sel, and dev was read after each sel-based choice, so fold-0 dev numbers may be slightly optimistic. The 5-fold OOF result (folds 1–4 never informed a decision) is the cleaner estimate.
4. **4 seeds measured on fold 0 only.** The 5-fold result is for 2 seeds.
5. **Unseen signs** remain hard (0.611): the model partly memorises training queries.
6. **Labels from text.** A word can be "present" without a clearly visible matching sign.
7. **Re-implementation.** Built from a paper without released code; details may differ from the authors' system.
8. **Landmark limits.** No face or mouthing, missing hands in some query frames, MediaPipe-only input.
9. **Determinism is hardware-specific.** Bit-identical on our RTX 4060 / PyTorch 2.11 setup only.

## D11. What the results demonstrate — and what they do not

**Demonstrated (internal):** a learned contrastive spotter trained with MIL-NCE is far stronger than training-free alignment and exemplar fusion on this data (+12.3 points OOF, CI excluding 0 by a wide margin); the contrastive loss is the decisive ingredient; the result is stable across folds, robust to held-out broadcasts, and exactly reproducible.

**Not demonstrated:** an official test score; solved WPP; generalisation to other sign languages, signers or recording setups; that the 4-seed gain holds in every fold; that the all-data retrain is better (expected, not measured); that we reproduced the paper.

**Context only (not a comparison):** the published official Task 3 leaderboard (findings paper 2026.wslp-1.2, macro-F1) lists 0.980 (an entry whose own paper flags evaluation identities that can inflate it), 0.720 (the MIL-NCE paper), 0.669, 0.605 and 0.546. Our numbers are internal estimates on different data, so **we do not place ourselves on that leaderboard**.

---

# Part E — Presentation preparation

The deck is `reports/WSLP_Weekly_Progress_Presentation.pptx` (14 slides, about 12 minutes; built by `node tools/docs/build_deck.js`, which reads its numbers from the saved result files). Full speaker notes are embedded in every slide; this part is the same script with the reasoning behind it.

## E1. Recommended narrative (the story in six sentences)

1. WPP asks whether a dictionary sign appears in a news sentence video: a search over time across signers and domains.
2. We first built a transparent, leakage-aware training-free system (alignment + exemplars): it works above chance, but plateaus around 59%.
3. Our early neural models were stuck at chance, and we initially blamed the data.
4. The literature showed the real cause, the training objective, and we confirmed it: with a contrastive MIL-NCE loss our own Siamese pose spotter learns; without it, it does not.
5. Our implementation, with test-time views, a seed ensemble and learned exemplars, reaches 0.715 accuracy in 5-fold out-of-fold validation (previous system 0.591), holds up on held-out broadcasts, and is exactly reproducible.
6. All numbers are internal; we state the limits openly (no official score, pair protocol, unseen signs harder).

## E2. Slide by slide

### Slide 1 — Title
**Say:** "This is WSLP 2026 Task 3, Word/Sign Presence Prediction for Indian Sign Language. Given a short video of one sign and a longer video of a signed sentence, we decide whether the sign appears in the sentence. I'll show how we went from training-free matching to a contrastive pose-spotting model, and how we evaluated it honestly." **Q:** *Is this an official task?* Yes: the WSLP 2026 shared task, with the organisers' Hugging Face dataset.

### Slide 2 — Problem and motivation
**Say:** "Searching sign-language video by example, for instance finding every news clip that uses a sign, without full translation, would help archives and accessibility. The difficulty: the sign can be anywhere in the sentence, at any speed, blended with its neighbours, and signed by a different person in a different setting." **Terms:** coarticulation. **Q:** *Why not a classifier per word?* 1,410 query signs with few examples each, and the sign is a small part of the sentence.

### Slide 3 — WPP formulation
**Say:** "The input is a pair, the output one bit. Every system computes a score g of Q and S and predicts present if the score passes a threshold chosen on training data. Unlike recognition or translation, we need a search over time." **Q:** *How is the threshold chosen?* On a selection fold of the labelled training pairs, never on validation or test.

### Slide 4 — Dataset and challenges
**Say:** "25,432 balanced training rows, 40 duplicates, so 25,392 unique pairs, built from only 1,410 query and 7,857 sentence videos. Validation and test labels are hidden. Almost all validation videos also appear in training, but no pairing does. And a no-video annotation shortcut reaches 78% — we document it and never use it." **Don't claim:** that 78% is anyone's model performance.

### Slide 5 — Preprocessing and landmarks
**Say:** "Every video becomes MediaPipe landmarks at 15 frames per second, then 100 numbers per frame: body in a shoulder-centred frame, each hand's shape relative to its wrist, and two visibility flags. During signing at least one query hand is detected in 81% of frames; our earlier 32/46% figures counted resting frames." **Q:** *Why not raw video?* Pixels mostly encode background and clothing, which differ between studio and news.

### Slide 6 — Initial approach and its limits
**Say:** "Our first system was training-free: subsequence DTW with cosine distance and score normalisation, plus exemplar spotting that compares the news sentence with other news sentences labelled for the query, fused on percentiles. It reached 58.6% on our main dev fold and 59.1% across all data. Our first neural models, trained with a plain yes/no loss, stayed at chance." **Q:** *What did you conclude then?* That the data was too weak — which turned out to be wrong.

### Slide 7 — The research insight: contrastive learning
**Say:** "A WSLP 2026 paper on the same task reported exactly our failure: without a contrastive MIL-NCE loss their model is at chance. We tested it on our own model. Same architecture, data and seed: with only the yes/no loss it stays at chance for 30 epochs; adding MIL-NCE, it learns. The yes/no loss never tells the network *what* to compare; the contrastive loss does." **Don't claim:** that we invented MIL-NCE or reproduced the paper.

### Slide 8 — Current architecture
**Say:** "One shared encoder processes the query and the sentence: a per-frame stem, a short temporal convolution, learned position and domain embeddings, and a 4-layer Transformer, giving one unit-length vector per frame and a pooled query vector. The decision score is the similarity between the query vector and the best-matching sentence frame. A classifier head with a cosine similarity map and multi-scale MIL pooling provides the BCE training signal." **Q:** *Why take the maximum over frames?* We don't know where the sign is: that is the multiple-instance assumption.

### Slide 9 — Training objective: BCE + MIL-NCE
**Say:** "In each batch of 32 pairs we take the positive pairs and build a table of similarities between every sentence and every query. MIL-NCE asks each sentence to be most similar to its own query among the others, and vice versa, with a temperature of 0.07. Pairs that training labels say are also positive are masked, so we never push real matches apart. The total loss is BCE plus 0.3 times MIL-NCE, trained for 40 epochs." **Q:** *Why the mask?* Without it, two genuinely matching items in a batch would be treated as negatives.

### Slide 10 — Experiments and ablations
**Say:** "Each step was chosen on the selection fold. Reading the embedding similarity instead of the head, the mirror and handedness views, 40 instead of 30 epochs, a second and then four seeds, and learned exemplars took us from 63.8% to 71.9% on the main dev fold. We also rejected ideas: a larger network, score normalisation, speed augmentation, and a stacking model that turned out to memorise recurring videos." **Q:** *Why reject the stacker if it scored higher?* Most of its gain was a video-fingerprint label prior, which is a shortcut, not spotting.

### Slide 11 — Evaluation methodology
**Say:** "Labelled pairs are split by a stable hash into fit, selection and dev. The pair protocol mirrors the official sets; held-out broadcasts and unseen signs are stricter tests. For the main claim we rotate the dev band five times, so every one of the 25,392 pairs is predicted once by models that never saw it, rebuilding everything inside each fold." **Q:** *Why five folds?* One dev fold is only 20% of the data; out-of-fold covers all of it and shows the spread.

### Slide 12 — Results and comparison
**Say:** "Across all five folds the contrastive candidate reaches 71.5% accuracy, macro-F1 0.715, AUC 0.803, against 59.1% for our previous system: plus 12.3 points, 95% interval 9.3 to 15.5 points even when resampling whole query signs. It wins in every fold, and every fold chooses the same fusion weights. With four seeds the main dev fold reaches 71.9%, measured on that fold only. On held-out broadcasts a single model still reaches 66.9%." **Don't claim:** an official score, or that the 4-seed number is 5-fold validated.

### Slide 13 — Limitations
**Say:** "All numbers are internal; the official labels are hidden and the portal appears closed. The pair protocol reuses videos like the official sets, and stricter splits are lower: 66.9% for new broadcasts, 61.1% for unseen signs. The 4-seed gain is from one fold. Labels probably come from text. And we re-implemented a paper without its code."

### Slide 14 — Conclusion and future work
**Say:** "We built a reproducible, leakage-aware WPP pipeline, found and fixed the real reason our neural models failed, and validated a contrastive pose spotter on all labelled data. The final candidates retrain the same recipe on all labelled pairs. Next: confirm four seeds across folds, improve unseen-sign generalisation, add face and mouthing cues, and obtain an official evaluation. Thank you."

## E3. What to say and what not to claim

| Say | Never say |
|---|---|
| "internal held-out folds of the labelled training data" | "our test accuracy", "our leaderboard score" |
| "5-fold out-of-fold accuracy 0.715 (2 seeds)" | "0.719 validated on all folds" |
| "we re-implemented the central idea of the MIL-NCE paper" | "we reproduced the paper" or "our own novel loss" |
| "the all-data retrain uses the same recipe with more data; its effect cannot be measured internally" | "the all-data model is better" |
| "the annotation shortcut reaches 0.78 without video; we never use it" | any sentence implying 0.78 is a result |
| "the earlier conclusion about weak input was wrong" | hiding the earlier negative result |
| "rejected: larger model, s-norm, speed TTA, stacking" | "everything we tried helped" |

## E4. How to explain the research progression

Use the "negative result that taught us something" framing: (1) a strong, honest baseline showed a real but limited signal; (2) neural models failing at exactly ln 2 was a diagnostic clue — a model that learns nothing, not a model that learns badly; (3) the literature check and a controlled ablation identified the cause (the objective); (4) the fix was tested with the same evaluation rules as before, then validated on all data. Professors value that the project corrected itself with evidence.

## E5. How to defend the main decisions

- **Why a Transformer, given that the first edition said it would not help?** The first edition's reasoning assumed the input was the bottleneck; the ablation shows the objective was. A Transformer gives every frame context; but we also showed a larger Transformer *under-fits* in our schedule, so we kept the 4-layer size.
- **Why the embedding score and not the classifier head?** Chosen on sel: better in every run, and it is the quantity the contrastive loss optimises.
- **Why the maximum, not the average, of mirror views?** The swapped-hand reading is usually wrong but occasionally exactly right; only the maximum captures that (averaging was worse on sel).
- **Why keep the fusion so simple (weighted percentiles + one threshold)?** It is explainable, selected on sel, identical in all folds, and the learned alternative (stacking) was shown to exploit a shortcut.
- **Why retrain on all data if you cannot measure it?** Going from 70% to 80% of the data gave a measured single-model AUC gain of +0.017 [0.008, 0.026]; the same recipe on 100% is the best-supported choice. We describe it honestly as unmeasured.
- **Why a rate-matched threshold for the all-data model?** There is no held-out fold left; matching the predicted positive rate of the sel-calibrated candidate is label-free, and on all five OOF folds such a transferred-rate threshold matched the sel threshold's accuracy (0.7145 vs 0.7146).

---

# Part F — Viva preparation: question bank

Each question has **Say** (a short answer to speak aloud), **Deeper** (the technical explanation if the examiner pushes) and, where useful, **Follow-ups** (what they are likely to ask next). Prioritise understanding: if you can explain the *Deeper* part in your own words, you will not need to memorise the *Say* part. All numbers are internal held-out results, never official scores. This is the project's single question bank; `reports/DEMO_AND_VIVA_GUIDE.md` refers here.

## F1. Basic project questions

**Q1. What problem are you solving?**
- *Say:* "Given a short video of one sign and a longer video of a signed sentence, we decide whether the sign appears anywhere in the sentence: a yes/no answer."
- *Deeper:* It is WSLP 2026 Task 3, Word/Sign Presence Prediction, on Indian Sign Language. The model outputs a score g(Q, S) and we predict 1 if g ≥ τ.
- *Follow-ups:* Why is it hard? (A6.) Who would use it? (Q4.)

**Q2. What is your final approach, in one sentence?**
- *Say:* "A Siamese pose encoder trained with a contrastive MIL-NCE loss scores how well the query matches its best moment in the sentence; four such models are averaged and fused with a learned-exemplar score."
- *Deeper:* MediaPipe landmarks → shared Transformer encoder → σ = maxₜ ⟨z_s[t], v_q⟩ with mirror/handedness views → 4-seed z-mean → 0.75 / 0.25 percentile fusion with learned exemplars → threshold.

**Q3. What is your best result?**
- *Say:* "In five-fold out-of-fold validation over all 25,392 labelled pairs, 71.5% accuracy, macro-F1 0.715, AUC 0.803, against 59.1% for our previous system. With four seeds, 71.9% on our main dev fold."
- *Deeper:* The 5-fold number is for the 2-seed recipe; the 4-seed number is fold 0 only. Neither is an official score.
- *Follow-ups:* Why not quote 0.719 as the headline? (Because it is one fold; the OOF number covers all data.)

**Q4. Where would this be useful?**
- *Say:* "Searching sign-language video archives by example — for instance finding news clips that use a particular sign — without a full translation system."
- *Deeper:* Because the model outputs a score per (sentence, query) pair, one query can be scored against many sentences and the results sorted, which is retrieval. We only evaluated the yes/no decision; retrieval metrics were never measured, so this is a use case, not a result.

**Q5. What did you build yourself?**
- *Say:* "The whole pipeline: data audit, landmark extraction, features, the training-free matching suite, exemplar spotting, our implementation of the contrastive spotter with its training, views, ensemble and learned exemplars, the evaluation protocols including 5-fold CV, and reproducibility audits."
- *Deeper:* The MIL-NCE idea comes from Miech et al. (2020) and its use for this task from the Apurbo et al. WSLP 2026 paper; no code was available, so the implementation is ours (C13).

**Q6. What are the submission files?**
- *Say:* "The previous system's `submission_*_FINAL.csv`, the sel-calibrated contrastive candidates `CANDIDATE_P1` and `CANDIDATE_P1_4seed`, and the all-data retrain `CANDIDATE_P1_ALLDATA_4seed`. All have 1,413 rows in the official format."
- *Deeper:* They are kept side by side and never overwritten; which to submit is a decision, not a measured fact for the all-data one (D9).

## F2. ISL and WPP questions

**Q7. How is WPP different from sign recognition and translation?**
- *Say:* "Recognition labels a single clip; translation turns a sentence into text. WPP compares two videos and must search inside the longer one for a short sign, at unknown position and speed."
- *Deeper:* Recognition (ISLR) maps a pre-cut clip to one of N known classes; translation (SLT) maps a whole sequence to text. WPP is pairwise verification: there is no class list, the sign occupies an unknown stretch of the sentence, and the sentence sign is coarticulated. That is why our score is a maximum over sentence time (multiple-instance learning).

**Q8. Why not translate the sentence into English and search the text?**
- *Say:* "That is the official baseline's approach, with two T5 models and a substring check. No trained weights were released, our data has no English text to train them, and translation errors would compound."
- *Deeper:* The baseline chains sign-to-text models and checks whether the query's word occurs in the translated sentence (`reports/baseline_investigation.md`). Without released weights and without any text in our training data it cannot be reproduced, so we report it as investigated, not as a number.

**Q9. What makes ISL signs hard to match across videos?**
- *Say:* "Different signers, dominant hands, speeds and recording settings, plus coarticulation: signs blend into their neighbours in continuous signing."
- *Deeper:* Our answers: normalisation (body size/position), time-resampling augmentation (speed), mirroring and the handedness view (dominant hand), the domain embedding and contrastive training (studio vs news).

**Q10. Are the labels always visually correct?**
- *Say:* "Probably not always. They seem to come from the English text, so a word can be 'present' even if the signer used a different construction."
- *Deeper:* Evidence: a model that never looks at the videos reaches 0.780 accuracy from the structure of the IDs and labels (the annotation shortcut, never used), which suggests labels follow text patterns. Our demo error case (true 1, all four models low) is consistent with this, though one case proves nothing. Label smoothing 0.1 keeps the model from becoming over-confident on such pairs.
- *Follow-ups:* How does that affect accuracy? It caps achievable accuracy; label smoothing reduces over-confidence on such noise.

**Q11. What is coarticulation?**
- *Say:* "In continuous signing the end of one sign blends into the start of the next, so a sign inside a sentence looks different from the same sign in isolation."
- *Deeper:* Consequence for the design: the dictionary query (isolated, studio) and the same sign inside a news sentence differ in speed, start and end handshape and size. We do not match templates exactly; we learn embeddings from real sentence occurrences (contrastive pairs), use time-resampling augmentation, and add learned exemplars that show the sign as news signers perform it.

## F3. Dataset and preprocessing questions

**Q12. What does one annotation contain?**
- *Say:* "A sentence ID, a query ID and a label saying whether the query sign is in that sentence. The label belongs to the pair."
- *Deeper:* Train columns: `sentence_id`, `query_id`, `is_present`; val/test only the two IDs. The same query can be 1 with one sentence and 0 with another (`BCg3zE796A`: 1 with `nXA9Qpj2z7E_clip_11`, 0 with `QZBfmttsurc_clip_15`). The part of the sentence ID before `_clip_` names the broadcast; the source protocol and the exemplar safeguard use it.

**Q13. Why 25,432 pairs but only 1,410 query videos?**
- *Say:* "Each video is reused in many pairs — a query in about 18, a sentence in about 3. That makes pairs dependent, which matters for leakage."
- *Deeper:* Of 25,432 rows, 25,392 pairs are unique. Because videos recur, a random pair split puts the same videos in training and dev. We therefore also report the qgroup and source protocols, and bootstrap by whole query (Q58).

**Q14. Do you have validation and test labels?**
- *Say:* "No, the organisers hide them. All our metrics come from held-out folds of the labelled training data."
- *Deeper:* The official val/test CSVs contain only `sentence_id` and `query_id` (verified by the all-data audit, check 2). Internally we hash pairs into fit 70% / sel 10% / dev 20% (17,857 / 2,501 / 5,034 pairs) and rotate the dev band for 5-fold out-of-fold validation. The portal appears closed, so no official score exists.

**Q15. What data problems did you find?**
- *Say:* "40 duplicate training rows with no conflicting labels, removed before splitting; one duplicate row in the test CSV, kept so the submission matches the official order; and an annotation shortcut that predicts 78% with no video, which we never use."
- *Deeper:* Duplicates: 25,432 to 25,392 rows with 0 conflicting labels. The test duplicate `u0z0W0CssbQ_clip_16` / `Ez6ONNZgfC` at rows 400 and 1101 always gets the same prediction. Shortcut: 0.780 accuracy / 0.861 AUC without video, documented in `reports/split_leakage_report.md` and never used as a feature.

**Q16. Why MediaPipe, and what does it give you?**
- *Say:* "It is free, fast and gives 33 body points and 21 points per hand per frame with consistent left and right hands. We sample at 15 frames per second."
- *Deeper:* MediaPipe Holistic gives per frame 33 pose landmarks and 21 landmarks per hand (missing when a hand is not detected). `src/wpp/extract.py`, `extract_video` (line 61), samples videos at 15 fps; all 9,329 videos were extracted with 0 failures and cached as `.npz`. 15 fps was a compromise between motion detail and sequence length; it was not ablated.

**Q17. How does a frame become 100 numbers?**
- *Say:* "14 for seven body points in a shoulder-centred frame, 42 for each hand's shape relative to its wrist, and 2 flags that say whether each hand was detected."
- *Deeper:* Origin = shoulder midpoint, unit = median shoulder width; hand points minus the wrist, divided by the wrist–middle-knuckle length; linear interpolation of gaps; flags recorded before interpolation; z-score standardisation with training statistics.

**Q18. Why trim idle frames of the query?**
- *Say:* "Queries start and end with resting hands, which would match the resting parts of any sentence. We keep frames where a hand is raised; median length drops from 57 to 34 frames."
- *Deeper:* `preprocess.active_range` (line 53): a frame is active when at least one wrist is detected and raised above shoulder level + 1.6 shoulder widths; we keep from the first to the last active frame plus 2 frames of margin. Only the query is trimmed. Demo example: 59 to 36 frames.

**Q19. How bad is missing-hand detection on queries?**
- *Say:* "Over whole videos 32% left and 46% right, but those include resting frames. During signing at least one hand is found in 81% of frames. Often the missing hand is genuinely down, because many signs are one-handed."
- *Deeper:* In active query frames any hand is detected 80.7% of the time (right 73.7%, left 49.7%). Gaps are linearly interpolated (`_interp`, line 38), and columns 98 and 99 flag whether each hand was really detected, so the model can tell measured from filled-in values. Training randomly blanks one query hand 10% of the time.
- *Follow-ups:* Did you try to fix it? Upscaled and signer-centred crops on 80 videos changed nothing; the signer already fills the frame. The model uses visibility flags and is trained with random hand dropout.

**Q20. Did preprocessing change between the old and the new system?**
- *Say:* "No. Both use the same cached features. The changes are in the model, the augmentation during training and the test-time views."
- *Deeper:* The same `featurize` (preprocess.py line 70) and the same cache feed both systems. The contrastive model additionally standardises each of the 100 columns with the fit fold's mean and standard deviation, stored in the checkpoint; the all-data models reuse exactly the same statistics (all-data audit, check 1).

## F4. Machine learning fundamentals

**Q21. What is a loss function, and what does 0.693 mean?**
- *Say:* "A loss measures how wrong predictions are. Binary cross-entropy for a 50/50 guess is ln 2 ≈ 0.693, so a loss stuck there means the model has learned nothing."
- *Deeper:* BCE = -[y log p + (1 - y) log(1 - p)]. For p = 0.5 this is ln 2 = 0.6931 whatever y is. Our BCE-only run stayed at 0.6931 for 30 epochs, meaning its output did not depend on the input. With label smoothing 0.1 the lowest achievable BCE is about 0.199, not 0; our all-data models end at 0.39-0.43.

**Q22. Overfitting vs underfitting?**
- *Say:* "Overfitting is memorising the training data and failing on new data; underfitting is not even fitting the training data. Our BCE-only models underfit; the contrastive model fits training data well (training AUC about 0.9) and generalises to 0.78 dev AUC."
- *Deeper:* You diagnose it by comparing training and held-out metrics. BCE-only: chance on both, so underfitting. Contrastive on unseen signs (qgroup): training AUC 0.89 vs dev 0.67, so partial overfitting to seen queries (Q78). Regularisers used: augmentation, weight decay 0.02, EMA, label smoothing, dropout 0.1.

**Q23. What is an embedding?**
- *Say:* "A learned vector representation where similar things are close. Our encoder turns each frame into a 256-number vector of length 1."
- *Deeper:* Each sentence frame becomes z_s[t], 256 numbers with length 1, so a dot product equals cosine similarity. The query is summarised as v_q, also of length 1. Code: `SpotEncoder.forward`, contrastive.py lines 43-53; the same encoder is called for both videos in `encode` (lines 69-72).

**Q24. Why train with an EMA of the weights?**
- *Say:* "The exponential moving average smooths the noisy step-to-step changes of the weights, which usually gives a slightly better and more stable model for evaluation."
- *Deeper:* w_EMA ← 0.999 w_EMA + 0.001 w after every step; the EMA weights are what we evaluate and save.

**Q25. What is AdamW and the cosine schedule?**
- *Say:* "AdamW adapts the step size per parameter and applies weight decay separately; the learning rate warms up over the first 5% of steps and then decays along a cosine curve to zero."
- *Deeper:* AdamW keeps running averages of each parameter's gradient and squared gradient to set a per-parameter step, and applies weight decay (0.02) directly to the weights. Learning rate 3e-4 with a 5% linear warm-up, then cosine decay to zero at the last step.
- *Follow-ups:* Why did 40 epochs beat 30? With a cosine schedule the rate reaches zero at the last epoch; at 30 epochs it decayed while the model was still improving.

**Q26. Why use several random seeds?**
- *Say:* "Each network ends in a different solution and makes partly different mistakes; averaging cancels some of them: plus 0.7 points for two seeds, plus 1.1 more for four, on the main dev fold."
- *Deeper:* Seeds change the initial weights, the batch order and the augmentation draws. Each model's scores are z-scored with its own sel mean and standard deviation and then averaged (`fuse_candidates.zmean`, line 42), because each model has its own scale. The 4-seed gain [0.3, 1.9] is measured on fold 0 only.

**Q27. What is label smoothing?**
- *Say:* "Training towards 0.95 and 0.05 instead of 1 and 0, which stops the model becoming over-confident, useful when labels are noisy."
- *Deeper:* With smoothing 0.1 the targets become 0.95 and 0.05. The model is never rewarded for outputting exactly 0 or 1, which limits over-confidence when some labels are wrong (Q10).

## F5. Siamese networks and Transformers

**Q28. What is a Siamese network and why use one here?**
- *Say:* "Two inputs pass through the same encoder with shared weights, so both land in one space where similarity is meaningful. Here the query and the sentence are both pose sequences, so one encoder fits naturally."
- *Deeper:* One `SpotEncoder` is called for both clips (`encode`, contrastive.py lines 69-72), with domain 0 for the sentence and 1 for the query. Sharing the weights puts both in one space, so the dot product between a sentence frame and the query vector is meaningful.
- *Follow-ups:* But studio and news videos differ — a learned domain embedding tells the shared encoder which kind of video it is reading.

**Q29. Explain attention in simple terms.**
- *Say:* "Each frame asks a question, every frame offers a key and a value; the frame takes a weighted mix of the values, weighted by how well its question matches each key. So each frame can use information from the whole video."
- *Deeper:* softmax(QKᵀ/√d_k)V, 8 heads of 32 dimensions; √d_k keeps the softmax from saturating.

**Q30. Why does a Transformer need positional embeddings?**
- *Say:* "Attention by itself ignores order; adding a learned vector per frame position tells it when each frame occurs."
- *Deeper:* Without position information, attention treats a video as an unordered set of frames. We add a learned vector per position (up to 512 frames) and a domain vector (0 = sentence, 1 = query) before the Transformer (contrastive.py line 48).

**Q31. What does the temporal convolution add?**
- *Say:* "A short local view — each frame sees two neighbours on each side — which captures fine motion before the Transformer looks globally."
- *Deeper:* A grouped 1-D convolution, kernel 5, 8 groups, over the 256-d stem output, added back residually. Kernel 5 at 15 fps covers about a third of a second. Grouping divides its parameter count by 8.

**Q32. How big is the model, and why not bigger?**
- *Say:* "About 4 million parameters. A 12-million version learned more slowly and was worse after the same 40 epochs: 62.8% vs 70.1% dev accuracy."
- *Deeper:* 3,952,643 parameters. The larger X2 model (d = 384, 6 layers, 12.1M) reached training AUC 0.746 vs 0.914 for ours after 40 epochs, so it was under-fitted rather than over-fitted. A longer schedule might help it, but we did not test that.

**Q33. What is attention pooling of the query?**
- *Say:* "Instead of averaging all query frames, the model learns a weight per frame and averages with those weights, so the core of the sign counts more than transitions."
- *Deeper:* A linear layer gives each query frame a score; softmax over the valid frames turns the scores into weights; v_q is the normalised weighted sum of the frame vectors (contrastive.py lines 51-52). The weights are learned only through the losses.

**Q34. Your first report said a Transformer would not help. What changed?**
- *Say:* "That argument assumed the input was the bottleneck. Our ablation showed the training objective was: with MIL-NCE the same kind of model learns. We corrected the claim."
- *Deeper:* Earlier BCE-only learned models (L1-L3) underfit, and we blamed the input. The ablation changed only the loss: the same model, data and seed without MIL-NCE stay at dev AUC 0.501; with it, 0.717 (head) and 0.756 (sigma). The wrong claim is corrected in `reports/PROJECT_STATUS.md`.

## F6. Contrastive learning and MIL-NCE

**Q35. What is contrastive learning?**
- *Say:* "Learning a representation by pulling matching pairs together and pushing non-matching pairs apart, instead of only predicting a label."
- *Deeper:* For an anchor i with similarities s_ij to all items in the batch: loss = -log[exp(s_ii/tau) / sum_j exp(s_ij/tau)]. The other items of the batch (batch size 32) act as negatives for free. Analogy: finding your friend in a crowd photo teaches you their face better than a yes/no question about one stranger.

**Q36. Explain MIL-NCE step by step.**
- *Say:* "In a batch, take the positive pairs. For every sentence and every query compute the best-moment similarity. Each sentence should be most similar to its own query among the others, and each query to its own sentence. It's a softmax classification over the batch with temperature 0.07."
- *Deeper:* σᵢⱼ = maxₜ ⟨z_s,i[t], v_q,j⟩; L = ½[CE over rows + CE over columns] of σ/τ with known positives masked; total L = BCE + 0.3·L_NCE.

**Q37. Why "MIL"?**
- *Say:* "Because we don't know where the sign is in the sentence: the similarity takes the maximum over all sentence frames, treating the sentence as a bag of possible moments."
- *Deeper:* In multiple-instance learning a bag is positive if at least one instance is. The sentence is a bag of frames; the maximum over t implements 'at least one'. In code: sigma at contrastive.py line 114, inside `mil_nce` (lines 101-124).

**Q38. Why does BCE alone fail while MIL-NCE works?**
- *Say:* "With random embeddings every pair looks equally similar, so the yes/no loss gives no consistent direction about what to compare. The contrastive loss directly says 'this sentence matches this query, not those', which builds a space where similarity means sign identity."
- *Deeper:* At the start the similarity map is noise for positives and negatives alike, so the BCE gradient through the head averages to almost zero: the model settles on predicting 0.5. The MIL-NCE gradient raises the specific matched pair relative to the rest of the batch, which gives a consistent direction; even so, the dev AUC stays flat for about 8 epochs while the space organises.
- *Follow-ups:* Evidence? Same model, data, seed: BCE only stays at loss 0.6931 and AUC 0.50 for 30 epochs; with MIL-NCE dev AUC 0.72.

**Q39. What is the temperature τ?**
- *Say:* "A divisor of the similarities before the softmax. A small value like 0.07 makes the softmax sharp, so the model is pushed hard to separate its own pair from near-misses."
- *Deeper:* The logits are sigma/tau (line 122). With tau = 0.07 a similarity difference of 0.1 becomes 1.4 in logit space, so small differences matter strongly. 0.07 is the usual value in the contrastive literature; we did not tune it.

**Q40. Why mask known positives?**
- *Say:* "If two sentences in a batch both contain the same query, or a sentence also contains another query in the batch, treating them as negatives would push genuine matches apart. We mask those cells using training labels only."
- *Deeper:* Lines 117-121: a cell (sentence i, query j) that is a known positive in the training labels is removed from the softmax denominator. Demo stage 6 shows a toy batch where masking drops the loss from 0.0242 to 0.0034, because a true match is no longer punished as a negative.

**Q41. Does MIL-NCE use validation or test data?**
- *Say:* "No. It only uses the positive pairs of the training batch and the training-fold labels for the mask."
- *Deeper:* The mask is built from the positive pairs of the training fold only (fit for the fold models; all labelled pairs for the all-data models). The val/test CSVs contain no labels at all, so there is nothing to leak.

**Q42. Where did the idea come from?**
- *Say:* "MIL-NCE was introduced by Miech et al. in 2020 for learning from videos and narrations. A WSLP 2026 system paper by Apurbo, Ali and Hasan applied it to this task. We re-implemented that idea from the paper's description."
- *Deeper:* Miech et al. (CVPR 2020) match a video clip to a bag of nearby narration sentences. Our version flips the bag: the sentence video is a bag of frames matched to one query. Apurbo et al. (WSLP 2026, 2026.wslp-1.8) report 72.69% on the official test set; our implementation differs in several details (Part C, C13).

## F7. Loss functions and optimisation

**Q43. Write down your total loss.**
- *Say:* "L = BCE with label smoothing 0.1 plus 0.3 times MIL-NCE with temperature 0.07."
- *Deeper:* BCE is applied to the head's logit for every pair in the batch; MIL-NCE is applied to the positive pairs of the batch. Code: train_contrastive.py lines 198-201. BCE trains the decision head; MIL-NCE shapes the embedding space that sigma reads.

**Q44. Why weight MIL-NCE by 0.3?**
- *Say:* "It is the weight reported in the paper; we did not tune it. Both terms matter: MIL-NCE builds the space, BCE trains the head."
- *Deeper:* 0.3 comes from the paper and was not tuned by us. Setting it to 0 is exactly the no-NCE ablation, which stays at chance.
- *Follow-ups:* Did you try 0? Yes: chance level.

**Q45. Why did early stopping nearly ruin training?**
- *Say:* "The contrastive model is flat for about 8 epochs while it organises the space, then improves. Short patience stopped runs at epoch 0; one 40-epoch run was stopped after 10 epochs. We now train all 40 epochs and keep the best sel epoch."
- *Deeper:* The validated P1b runs used patience 8, which never triggered at 40 epochs; the X1 and all-data runs used patience 100. The source-split run that stopped at epoch 10 was kept and documented, then rerun without early stopping (0.669). Figure `fig_p1_nce_ablation.png` shows the flat start.

**Q46. What augmentations do you use during training?**
- *Say:* "Random speed changes of query and sentence, mirroring both clips together half the time, small noise, and randomly blanking one query hand 10% of the time."
- *Deeper:* All four act only during training. Mirroring swaps the left/right hand blocks and flags and flips x; blanking a hand sets its values and flag to 'missing'. At test time we add mirror views instead (Q54).

**Q47. Why mirror both clips together?**
- *Say:* "Mirroring one clip only could turn a positive into a mismatch; mirroring both keeps the label true while showing the other handedness."
- *Deeper:* `mirror` in scripts/train_model.py line 39. If both clips are mirrored, a pair that was same-handed stays same-handed, so its label stays correct, while the model sees the other handedness.

**Q48. What hardware and time?**
- *Say:* "One RTX 4060 laptop GPU; about 36 minutes per model on 70% of the data, about 52 minutes on all of it."
- *Deeper:* Measured: 40 epochs took 3,090-3,253 s per model on all 25,392 pairs, about 75 s per epoch. Inference for 4 models on val, test and the sel references takes about 10 minutes on the GPU. All demo stages run on the CPU.

## F8. Temporal spotting and similarity maps

**Q49. What is the similarity map?**
- *Say:* "A table of cosine similarities between every sentence frame and every query frame. If the sign occurs, a bright diagonal band appears."
- *Deeper:* A[t, u] = <z_s[t], z_q[u]>, between -1 and 1, for sentence frame t and query frame u (computed in `forward`, contrastive.py lines 74-98). The demo figure `model_similarity_maps.png` shows the present and absent pair on one shared colour scale.

**Q50. How does the model turn the map into a decision?**
- *Say:* "The head computes a soft maximum over query frames for each sentence frame, averages that over windows of several lengths and takes the best window, plus a few summary values; an MLP outputs a logit. For the final decision we use the simpler embedding similarity at the best moment."
- *Deeper:* Trace a[t] = soft maximum over query frames u of A[t, u], with learned sharpness exp(sm_t) (about 5.6 after training); means over windows of 1, 5, 9, 17 and 33 frames, maximum over position; top-5 mean, overall mean and max; plus a cross-attention vector; an MLP over 1,032 inputs gives the logit. At 30 epochs the head reached AUC 0.717 vs 0.756 for sigma, so sigma is used.

**Q51. What is the decision score exactly?**
- *Say:* "σ = maxₜ of the dot product between the sentence frame embedding and the pooled query vector: how similar the best-matching moment is."
- *Deeper:* eval_contrastive.py: `scores` (line 37), einsum for sigma (line 46), handedness maximum (line 90). Demo: sigma 0.882 for the present pair (peak at frame 68, about 4.5 s) vs 0.313 for the absent pair.

**Q52. How does this relate to subsequence DTW?**
- *Say:* "Both search for the best location. DTW aligns frame by frame with fixed distances; our model learns the embedding, so the similarity is learned, and it handles speed through training augmentation and attention instead of explicit warping."
- *Deeper:* Subsequence DTW finds a minimum-cost warping path with fixed features and distances. Our sigma is one dot product per sentence frame after encoding; the Transformer's context gives each frame information about its neighbours, which replaces explicit warping. Training-free alignment (A9) reaches 0.543 out of fold vs 0.715.

**Q53. Can the model tell you where the sign is?**
- *Say:* "It gives the best-matching frame, which our explain script prints. But we never evaluated localisation, because there are no timing labels, so we don't claim it."
- *Deeper:* The arg-max over t gives a frame; in the demo all four models peak at about 4.5 s for the present pair. That is plausible but unverified: there are no timing labels, so we call it an explanation aid.

**Q54. What are the mirror and handedness views?**
- *Say:* "We also score the pair mirrored, and with only one clip mirrored, then take the larger of the same-hand and swapped-hand averages. It handles left- versus right-handed signers."
- *Deeper:* Views: P (plain), M (both mirrored), QM (query mirrored), SM (sentence mirrored). Score = max((P + M)/2, (QM + SM)/2) (eval_contrastive.py line 90). Chosen on sel: mirror +0.011 to +0.020 sel AUC, handedness +0.005 to +0.006 in every run. Averaging all four views was rejected.

## F9. Evaluation, cross-validation and leakage

**Q55. How did you evaluate without official labels?**
- *Say:* "We split the labelled training pairs into fit, selection and dev folds by a stable hash; models train on fit, every choice is made on sel, dev is reported."
- *Deeper:* `splits.assign_folds` (line 24) hashes the pair key with MD5 into fit 70% / sel 10% / dev 20%; the result never depends on row order or random seeds. Fold sizes: 17,857 / 2,501 / 5,034.

**Q56. What are the pair, qgroup and source protocols?**
- *Say:* "Pair splits individual pairs, so videos recur like in the official sets. qgroup keeps each query in one fold, so dev signs are unseen. Source keeps whole broadcasts out, so dev sentences come from new news videos."
- *Deeper:* Source split: defined in `train_contrastive.get_folds` (line 93); dev sentences 0% seen in training, dev queries 98.8% seen. Single model: pair 0.701, source 0.669, qgroup 0.611 (30 epochs).

**Q57. Explain your 5-fold out-of-fold validation.**
- *Say:* "We rotate the dev band of the hash five times, so every labelled pair is in dev exactly once. In each fold everything is rebuilt and chosen on that fold's selection set. Pooling the five dev folds gives a prediction for every pair from a model that never saw it."
- *Deeper:* `splits.assign_cv_folds` (line 42): in fold k the dev band is hash range [0.2k, 0.2k + 0.2) and sel the next 0.1. Folds 1-4 needed 8 new P1 models (2 seeds each) and 4 new B3 runs for the FINAL recipe (about 6 GPU hours). Pooled: 0.7146 accuracy, 0.71452 macro-F1, 0.8031 AUC.
- *Follow-ups:* Is fold 0 the same as before? Yes, `pair_cv0` equals the original split (unit-tested).

**Q58. Why also bootstrap by query?**
- *Say:* "Pairs of the same query are correlated, so resampling whole queries gives a wider, more honest interval: plus 9.3 to 15.5 points."
- *Deeper:* Paired bootstrap: resample units with replacement, recompute the accuracy difference between the two systems, take the 2.5th and 97.5th percentiles. By pair: [0.116, 0.131]; by whole query: [0.093, 0.155]. The query interval is the one to quote.

**Q59. How do you know the model isn't exploiting the annotation shortcut?**
- *Say:* "It sees only the two videos' landmarks, never other labels. The exemplar component uses labels of other sentences with the target and its broadcast excluded. And on held-out broadcasts it still reaches 66.9%."
- *Deeper:* The shortcut exploits ID and label statistics; our model receives only landmark sequences. Exemplars never use the target sentence, its broadcast, or labels outside the allowed folds (`select_exemplars`, exemplar.py line 87). On sentences from unseen broadcasts a single model still reaches 0.669.

**Q60. What leakage did you find in your own experiments?**
- *Say:* "A stacking model looked 1.6 points better but was memorising recurring videos' label priors; with video-disjoint training only 0.4–0.7 remained. We rejected it."
- *Deeper:* Video length and hand-detection rate act as fingerprints of a video. Diagnostics: reliability features alone 0.631; query features on unseen queries 0.494; sentence features on unseen sentences 0.517 (chance). So the gain came from recognising recurring videos.

**Q61. Were all choices made without dev?**
- *Say:* "Each choice was made on sel, but we read dev after each step, so fold-0 dev may be slightly optimistic. Folds 1–4 of the cross-validation never influenced any decision and give 0.709–0.729."
- *Deeper:* About 15 sel-based choices were made on fold 0 with dev read after each (technical report, 17.1, item 3). Folds 1-4 informed no decision: 0.717, 0.729, 0.710, 0.709.

**Q62. How is the threshold chosen?**
- *Say:* "For the measured candidates, the threshold that maximises accuracy on sel. For the all-data retrain there is no sel left, so we fix the predicted positive rate to that of the sel-calibrated candidate on each split."
- *Deeper:* `metrics.best_threshold` (line 55) on sel: 0.4780 (4 seeds), 0.5207 (2 seeds). On fold-0 dev, 0.5207 gives 0.7078, while the best possible dev threshold would give 0.7155: that gap is the honest price of not tuning on dev. All-data rule: C12.

## F10. Experimental results and ablations

**Q63. What is your most important ablation?**
- *Say:* "Removing MIL-NCE: the same model stays at chance. It shows the contrastive objective is the decisive ingredient."
- *Deeper:* P1a_pair_s0 vs P1a_pair_noNCE_full_s0: same architecture, data, seed and 30 epochs. Without MIL-NCE: loss stays at ln 2, dev AUC 0.501. With it: dev AUC 0.717 (head) / 0.756 (sigma). Figure: `fig_p1_nce_ablation.png`.

**Q64. How much did each step add on the main dev fold?**
- *Say:* "Classifier head 63.8%; embedding score with handedness view 67.9%; 40 epochs 70.1%; two seeds and learned exemplars 70.8%; four seeds 71.9%."
- *Deeper:* All on the same 5,034 fold-0 dev pairs, each step chosen on sel. The previous FINAL system reaches 0.586 on the same fold.

**Q65. Does the result hold beyond fold 0?**
- *Say:* "Yes, for the 2-seed recipe: 70.8 to 72.9% in all five folds, pooled 71.5%, and the same fusion weights in every fold."
- *Deeper:* Per fold: 0.708, 0.717, 0.729, 0.710, 0.709 (sd 0.009); AUC 0.796-0.814. The FINAL recipe gets 0.584-0.604, so the candidate wins in every fold.

**Q66. How robust is it on harder splits?**
- *Say:* "On news broadcasts never seen in training, a single model reaches 66.9% vs 54.2% for alignment; on unseen query signs 61.1% vs 55.0%."
- *Deeper:* Source: 5,368 dev pairs, AUC 0.734. qgroup: 4,239 dev pairs, AUC 0.665 (30 epochs). The gaps to the pair protocol (about -3 and -9 points) measure how much the pair score relies on having seen the videos.

**Q67. What does the learned-exemplar component add?**
- *Say:* "A small ranking gain, AUC plus 0.005, no accuracy change; it also gives a news-domain view of the sign. Alone it reaches about 0.74 AUC, far better than the old exemplars at 0.60."
- *Deeper:* Recipe in C10. It is available for about 98% of val/test pairs; when a query has no positive exemplar, the fusion uses the P1 score alone.

**Q68. Why was the old system dropped from the fusion?**
- *Say:* "The fusion weights are chosen on sel; once the model trains for 40 epochs, the old system gets weight 0 in all five folds. Its information is already covered."
- *Deeper:* Every weight triple on a 0.25 grid over (old, P1, lex) is scored by sel AUC. Best: 0 / 0.75 / 0.25 (sel AUC 0.8103); next: 0.25 / 0.75 / 0 (0.8090). The same choice in all five folds.

**Q69. Which ideas did not work?**
- *Say:* "A larger network, score normalisation of the network score, speed test-time augmentation, averaging all mirror views, and the stacking model. Earlier: augmentation and hand down-weighting."
- *Deeper:* Numbers in Part D, D8: larger network dev 0.628 (vs 0.701); s-norm worse in 10/10 models; speed TTA +/-0.001 AUC; stacking +1.6 apparent but +0.4 to +0.7 video-disjoint.

**Q70. Is the 4-seed improvement significant?**
- *Say:* "On fold 0, plus 1.1 points with a 95% interval of 0.3 to 1.9. It has not been confirmed across all five folds."
- *Deeper:* Paired bootstrap on fold-0 dev, the same interval whether resampling pairs or whole queries. Confirming it across all five folds would need 8 more training runs (about 5 hours of GPU time).

## F11. Limitations and future work

**Q71. What are the main limitations?**
- *Say:* "Internal evaluation only; the pair protocol reuses videos; unseen signs are harder; 4 seeds measured on one fold; labels probably from text; and a re-implementation without the authors' code."
- *Deeper:* Each limitation has a size: pair vs source vs qgroup -3 / -9 points; 4 seeds only on fold 0; partial dev reuse on fold 0; re-extraction not bit-identical. Full list: technical report Section 17.1.

**Q72. Can you claim generalisation?**
- *Say:* "Within this dataset: to new pairings, new broadcasts and, less well, new signs. Not to other sign languages, signers or recording setups, and not to the hidden official labels."
- *Deeper:* Single-model numbers: pair 0.701, source 0.669, qgroup 0.611. All come from one dataset (WSLP ISL news sentences and dictionary queries), so nothing is known about other data.

**Q73. What would you do next?**
- *Say:* "Confirm the 4-seed gain across folds, improve unseen-sign generalisation (for example with pretrained sign-language encoders), add face and mouthing cues, evaluate localisation if timing labels appear, and get an official evaluation."
- *Deeper:* Ordered by expected value per cost: the 5-fold 4-seed check is cheap (about 5 GPU hours) and removes a stated limitation; a pretrained encoder targets the biggest weakness (unseen signs) but needs much more work.

**Q74. Why is accuracy not higher than about 72%?**
- *Say:* "Text-derived labels, a large studio-vs-news gap, missing hands in some query frames and limited data. Going from 70% to 80% of the data still improved the model, so more data would likely help."
- *Deeper:* Data effect: 70% to 80% of the training pairs gave +0.017 AUC. The label-noise ceiling is unknown. The paper reports 72.69% on the official test with a similar approach: a different evaluation, but a similar level.

**Q75. Can you trust the all-data model without measuring it?**
- *Say:* "We can't measure it — every labelled pair was used for training. We trust the recipe, which is validated, and the data trend, which is measured; the model itself is checked for correct training, deterministic inference and format, and its decisions agree with the measured 4-seed candidate on 87% (val) and 86% (test) of pairs, with a score rank correlation of 0.91. The audit passed 12 of 12 checks."
- *Deeper:* What the audit checks (`reports/alldata/AUDIT.json`): every run's configuration equals its validated counterpart, 25,392 training pairs, 40 epochs, identical normalisation; no val/test labels; weights 0.75 / 0.25; threshold recomputed independently; official format; 21 protected files unchanged; a fresh inference run byte-identical. None of this measures accuracy.

## F12. Challenging, research-level questions

**Q76. Your OOF accuracy (0.715) is close to the paper's official test accuracy (72.69%). Are you equal to them?**
- *Say:* "No such claim. Ours is internal out-of-fold on the training CSV; theirs is on the hidden test set. Different data, different evaluation."
- *Deeper:* Two differences: the evaluation set (our labelled training pairs out of fold vs their hidden test set) and the implementation (C13). Comparable levels are encouraging, not evidence of equality.

**Q77. Isn't the pair protocol optimistic because videos recur?**
- *Say:* "It mirrors the official sets, where 99.6% of validation queries occur in training, so it estimates the official setting. But we also report held-out broadcasts (−3 points) and unseen signs (−9 points) so the optimism is quantified."
- *Deeper:* 99.6% of val queries occur in training, but no val pair repeats a training pair. The pair protocol reproduces that situation; the source and qgroup protocols remove it.

**Q78. Could the model be memorising query videos rather than spotting?**
- *Say:* "Partly: on unseen signs the training AUC is 0.89 against 0.67 dev. But it still beats alignment on unseen signs and on new broadcasts, so it is not only memorising."
- *Deeper:* A model that only memorised queries would be at chance on unseen signs; it reaches 0.611 (alignment 0.550). The training-vs-dev gap shows memorisation is part of the story, not all of it.

**Q79. Why is σ better than the trained head?**
- *Say:* "σ is what the contrastive loss optimises directly and has no extra parameters to overfit; the head is trained only by the noisier BCE signal."
- *Deeper:* At 30 epochs: head AUC 0.717, sigma 0.756. The head's MLP (1,032 inputs) learns only from BCE, which is the noisy signal that failed alone; sigma is exactly the quantity inside the MIL-NCE logits.

**Q80. Why does s-norm help DTW but hurt the network?**
- *Say:* "DTW costs aren't comparable between videos, so normalising fixes a real problem. The contrastive loss already ranks matching pairs above non-matching ones across the batch, so its scores are comparable, and normalisation mainly adds cohort noise."
- *Deeper:* X4: cohort s-norm on the network score was worse in 10 of 10 models (sel AUC -0.002 to -0.010).

**Q81. How would you test whether the fusion weights were overfitted?**
- *Say:* "We did: five independent sel folds all chose the same weights."
- *Deeper:* The grid is also coarse: 15 weight triples on a 0.25 simplex, so there is little room to over-fit. And folds 1-4 never influenced any decision.

**Q82. Why is the threshold rate-matched for the all-data model, and is that circular?**
- *Say:* "It isn't circular: it uses only the predicted labels of the sel-calibrated candidate, no ground truth. We checked on all five OOF folds that a rate transferred from other folds gives the same accuracy as the sel threshold, and on the validated models the rule reproduces the sel-calibrated submission byte for byte."
- *Deeper:* The rule (C12): rate = share of predicted positives of the 4-seed file on that split; k = round(rate x n); threshold = midpoint of the k-th and (k+1)-th highest fused scores. Evidence in `reports/alldata/calibration_check.json` (0.71446 vs 0.71458).
- *Follow-ups:* Weakness? It assumes the all-data model should predict the same share of positives; the threshold is per split, so a pair's decision depends on the other pairs in that split.

**Q83. Is bit-identical reproducibility realistic for GPU training?**
- *Say:* "On the same machine and software, yes: we retrained the seed-0 model and got identical losses and scores. On another GPU or library version small differences are expected."
- *Deeper:* The seed-0 retrain (R_P1b_pair_s0_e40) gave identical training histories and score files (maximum difference 0), and replaying the fusion gave byte-identical submissions. The all-data inference was also rerun from the checkpoints into a separate folder: all 36 files byte-identical.

**Q84. What would make this a publishable contribution?**
- *Say:* "The controlled demonstration that BCE-only training fails at ln 2 and MIL-NCE fixes it on an independent implementation, the handedness view, the stacking-shortcut analysis on recurring videos, and a fully reproducible, leakage-checked evaluation. An official test score would be needed for a leaderboard claim."
- *Deeper:* Each claim has its number: BCE-only 0.501 vs 0.717 / 0.756 AUC; handedness view +0.005 to +0.006 sel AUC in every run; stacking +1.6 apparent vs +0.4 to +0.7 video-disjoint; bit-identical retrain and audits.

**Q85. If you had one more week?**
- *Say:* "Run the 4-seed recipe in all five folds to confirm the gain, then try a pretrained sign encoder to attack the unseen-sign gap."
- *Deeper:* Eight more training runs at about 40 minutes each, plus refitting the fusion per fold. A pretrained sign encoder would first need checking for licence and training-data overlap.

---

# Appendix — Glossary, repository map and file names

## Glossary

| Term | Meaning |
|---|---|
| ISL / WPP | Indian Sign Language / Word-Sign Presence Prediction: is the query sign in the sentence? |
| Query / sentence | short isolated (dictionary) sign video / longer continuous (news) signing video |
| Annotation | one labelled (sentence, query) row |
| Landmark | an estimated body or hand point per frame |
| MediaPipe Holistic | Google model giving pose, hand and face landmarks |
| Interpolation / normalisation | filling missing values from neighbours / rescaling to remove position and scale |
| Cosine similarity | similarity of direction: a·b / (‖a‖‖b‖); equals the dot product for unit-length vectors |
| DTW / SDTW | Dynamic Time Warping / subsequence DTW with free start and end [HISTORICAL] |
| s-norm | z-scoring a score against random partner videos [HISTORICAL; rejected for P1] |
| Exemplar | a labelled training sentence used as a reference for a query |
| Siamese network | two inputs through one shared encoder |
| Embedding | a learned vector; here one 256-number unit vector per frame |
| Transformer / attention | layers in which every frame takes a weighted mix of all frames: softmax(QKᵀ/√d)V |
| Positional / domain embedding | learned vectors added to say *when* a frame is / whether it is a query or a sentence |
| Attention pooling | weighted average of frames with learned weights (gives v_q) |
| Similarity map | Ts × Tq table of cosine similarities between sentence and query frames |
| MIL | multiple-instance learning: a label for a bag (sentence) of instances (moments) |
| BCE | binary cross-entropy loss; ln 2 = 0.693 means "coin flip" |
| MIL-NCE | contrastive loss: each positive sentence must match its own query among the batch, with best-moment similarity |
| Temperature τ | divisor that sharpens the contrastive softmax (0.07) |
| Label smoothing | training towards 0.95 / 0.05 instead of 1 / 0 |
| EMA | exponential moving average of weights, used for evaluation |
| σ (decision score) | maxₜ ⟨z_s[t], v_q⟩, the best-moment similarity |
| Handedness view | max of same-hand and swapped-hand mirrored scores |
| Seed ensemble (z-mean) | average of models' scores, each z-scored with its own sel statistics |
| Learned exemplars | exemplar scores computed in the learned embedding space |
| ECDF / percentile fusion | convert scores to percentiles of a fixed reference, then take a weighted mean |
| fit / sel / dev | training / selection / development folds (70 / 10 / 20%) |
| pair / qgroup / source | split by pair / by query / by broadcast |
| OOF | out-of-fold: every pair predicted by a model that never saw it |
| Paired / cluster bootstrap | resampling pairs / whole queries to get confidence intervals |
| Data leakage | evaluation information leaking into training or selection |
| Annotation shortcut | the no-video 0.78-accuracy artefact; never used |
| Stacking | a second model that learns to combine scores [REJECTED] |
| Rate-matched threshold | threshold chosen to reproduce a given predicted-positive rate (all-data candidate) |

## Repository map (current)

| File | Role | Status |
|---|---|---|
| `src/wpp/data.py`, `extract.py`, `preprocess.py`, `features_cache.py` | CSV loading, MediaPipe extraction, 100-d features, cache | current (shared) |
| `src/wpp/contrastive.py` | `SpotEncoder`, `ContrastiveSpotter`, `mil_nce` | **current model** |
| `scripts/train_contrastive.py` | training (folds, augmentation, EMA, checkpoints; `--train-on-all`) | current |
| `scripts/eval_contrastive.py` | head / σ / align scores, mirror and handedness views on sel/dev | current |
| `scripts/learned_exemplar.py` | learned-space exemplars on sel/dev | current |
| `scripts/p1_infer_split.py` | val/test scores and learned exemplars | current |
| `scripts/fuse_candidates.py` | sel-chosen fusion weights and threshold; writes candidate submissions | current |
| `scripts/fuse_alldata.py` | fixed-weight fusion + rate-matched threshold for the all-data candidate | current |
| `scripts/explain_pair.py` | explains one val/test prediction step by step (demo) | current |
| `scripts/audit_alldata.py`, `reproduce_alldata_inference.sh`, `run_alldata_queue.sh` | all-data training, inference and audit | current |
| `src/wpp/splits.py`, `scripts/cv_evaluate.py`, `run_cv_queue.sh` | protocols incl. `pair_cv0–4`; 5-fold evaluation | current |
| `src/wpp/ensemble.py`, `metrics.py`, `submission.py`, `exemplar.py` | ECDF fusion, metrics, CSV validation, exemplar selection | current (shared) |
| `src/wpp/matching.py`, `matching_torch.py`, `scripts/run_baseline.py`, `run_exemplar.py`, `final_system.py`, `predict.py` | training-free system and its inference CLI | historical (still runs) |
| `src/wpp/model.py`, `scripts/train_model.py` | BCE-only learned models L1–L3 (also hosts `mirror` / `resample`) | historical / helpers |
| `scripts/extra_scores.py`, `stack_*.py` | X4/X5 and X6 experiments | rejected experiments |

## Submission files

| File | System | Threshold | Evidence |
|---|---|---|---|
| `outputs/submission_{val,test}_FINAL.csv` | previous training-free system | sel | fold 0: 0.586; OOF recipe 0.591 |
| `outputs/submission_{val,test}_CANDIDATE_P1.csv` | 2-seed P1 + learned exemplars (fit-trained) | sel (0.521) | fold 0: 0.708; OOF recipe 0.715 |
| `outputs/submission_{val,test}_CANDIDATE_P1_4seed.csv` | 4-seed P1 + learned exemplars (fit-trained) | sel (0.478) | fold 0: 0.719 |
| `outputs/submission_{val,test}_CANDIDATE_P1_ALLDATA_4seed.csv` | same recipe, 4 models retrained on all labelled pairs | rate-matched to the 4-seed candidate | not internally measurable (D9) |
