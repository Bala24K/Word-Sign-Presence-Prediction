# Project Study and Presentation Guide

**Word/Sign Presence Prediction in Indian Sign Language — WSLP 2026, Task 3**

A ground-up guide to the concepts, code, results and presentation of this project. Every number comes from the saved experiment files in `reports/experiments/` (verified on 10 November 2026). Where something is planned rather than done, the guide says so.

> **How to use this guide.** Read Chapters 1–6 to learn the concepts. Read Chapters 7–8 to understand *our* results and code. Use Chapter 9 to rehearse the talk, Chapter 10 to prepare for questions, and Chapter 11 the night before.

---

# Chapter 1 — Understanding the research problem

## 1.1 What is Indian Sign Language?

Indian Sign Language (ISL) is the visual language used by Deaf communities in India. It is a complete language with its own grammar; it is **not** English or Hindi spelled with the hands. Meaning is carried by:

- **hand shape** (which fingers are bent or extended);
- **location** (where the hand is relative to the body: chest, chin, forehead);
- **movement** (path and speed of the hands);
- **orientation** (which way the palm faces);
- **non-manual signals** (facial expression, mouth shapes, head movement).

Because ISL word order and vocabulary differ from English, a word in the English translation of a sentence does not always correspond to one clearly visible sign in the video. This matters later (Chapter 7).

## 1.2 What is sign spotting?

**Sign spotting** means finding *where* (or *whether*) a particular sign occurs inside a longer, continuous signing video. It resembles "keyword spotting" in speech: you are not transcribing everything, only looking for one item.

## 1.3 What is Word/Sign Presence Prediction (WPP)?

WPP is the WSLP 2026 Task 3 formulation of sign spotting as a yes/no question:

- **Input:** a pair of videos: a *query* (one sign, signed in isolation, usually 2–4 seconds) and a *sentence* (continuous signing, around 5 seconds).
- **Output:** `is_present = 1` if the query sign occurs in the sentence, otherwise `0`.

*Example.* Query: the sign for "national". Sentence: a news signer saying "The ban would mean she can't compete in any national or other domestic events". Correct answer: 1. The same query paired with a weather report sentence would be 0.

## 1.4 How WPP differs from related tasks

| Task | Input | Output | Main difficulty |
|---|---|---|---|
| Isolated sign recognition (ISLR) | one short clip of one sign | a word label from a fixed vocabulary | telling similar signs apart |
| Sign spotting | a sign and a long video | where the sign occurs | searching in time |
| Sign language translation (SLT) | a sentence video | an English sentence | grammar, full understanding |
| **Presence prediction (WPP)** | (query clip, sentence clip) | 1 / 0 | search in time + cross-signer matching |

The official baseline actually solves WPP *indirectly*: it translates the sentence to English with one model, recognises the query word with another, and checks whether the word appears as a substring of the translation (Chapter 2.8). We instead compare the two videos directly.

## 1.5 Why is temporal information important?

A video is a *sequence*. If you average all frames of a sentence into one vector, the short sign you are looking for (perhaps 10 of 75 frames) is diluted by everything else. Order also matters: two different signs can pass through similar hand positions in a different order. Our experiments confirm this: global averaging gives ROC-AUC 0.522, while temporal alignment gives up to 0.582 on the same data.

---

# Chapter 2 — Understanding the dataset

## 2.1 What is an annotation?

An **annotation** is one row of a CSV file that a human (or a script, on behalf of humans) produced to describe the data. Here, each training annotation row is:

```
sentence_id,query_id,is_present
vHvDLQyGrNQ_clip_10,KUos8ipkeL,1
```

## 2.2 query_id, sentence_id and is_present

- `query_id` (e.g. `KUos8ipkeL`): the file name of a query video, `KUos8ipkeL.mp4`. The IDs are 10 random characters and carry no hidden meaning (we checked).
- `sentence_id` (e.g. `vHvDLQyGrNQ_clip_10`): the sentence video file name. The part before `_clip_` is the source YouTube video, and the number is the clip index within it.
- `is_present`: the **label**, 1 (present) or 0 (absent). It belongs to the *pair*, not to either video.

## 2.3 Why 25,432 pairs but only 1,410 query videos?

Because each video is reused in many pairs. On average a query video appears in about 18 pairs and a sentence video in about 3.2 pairs. One query (one sign) is checked against many sentences: some contain it (positives), some do not (negatives). This is efficient for annotation, but it means pairs are **not independent**, which is the root of the leakage issues in 2.6.

Verified training statistics:

| Quantity | Value |
|---|---|
| Annotation rows | 25,432 (12,716 positive, 12,716 negative) |
| Exact duplicate rows | 40, leaving 25,392 unique pairs (no conflicting labels) |
| Unique query videos | 1,410 |
| Unique sentence videos | 7,857 |

## 2.4 Train, validation and test splits

- **Train:** labelled data used to fit and tune methods.
- **Validation:** normally used to compare methods during development.
- **Test:** used once, at the end, for the official ranking.

Here the validation and test CSVs (1,413 rows each) contain only `sentence_id, query_id`. **The labels are withheld by the organisers**, which is common in shared tasks so that nobody can tune on the test set. The test CSV also contains one exact duplicate row; we keep it so submissions preserve row order.

## 2.5 Why we evaluate on held-out training data

Since validation labels are hidden, we split the *labelled training pairs* into three folds:

- **fit (70%):** used to fit thresholds and train models;
- **sel (10%):** used for model selection, e.g. early stopping;
- **dev (20%):** reported once, as our measured result.

Folds are assigned by a hash of an ID string (`src/wpp/splits.py`), so they never depend on row order and are identical every run.

## 2.6 Data leakage, with examples from this project

**Data leakage** is when information that would not be available in real use sneaks into training or evaluation and makes results look better than they are. Examples here:

1. **Repeated videos.** If the same query video appears in both training and dev pairs, a learned model can memorise that video instead of learning to spot signs.
2. **Duplicate rows.** The 40 duplicated pairs could appear in both fit and dev. We remove duplicates *before* splitting.
3. **Annotation structure (the big one).** Most sentences come with roughly balanced positive and negative queries. If you only count a sentence's *other* training labels, with no video at all, you can predict a held-out pair's label with **78.0% accuracy (ROC-AUC 0.861)**. That is a property of how the dataset was built, not sign recognition. We measured it to understand the data, and **no method uses it**.

## 2.7 The qgroup and pair evaluation protocols

| | qgroup | pair |
|---|---|---|
| Split key | `query_id` | the (sentence, query) pair |
| Dev queries seen in fit | 0% | 98.7% |
| Dev sentences seen in fit | 86.8% | 86.8% |
| Question answered | Does the method work for **new signs**? | Does it work for **new pairings of familiar videos**? |
| Mirrors official val/test? | No (stricter) | Yes |

Official validation pairs re-use known videos (99.6% of validation queries and 96.4% of validation sentences appear in training) but never repeat a training pair. So **pair** mirrors the official setting, and **qgroup** is the stricter scientific test. Numbers from the two protocols must not be compared directly.

## 2.8 The official baseline (verified)

The organisers' baseline (`zeleznyt/T5_for_SLT`, branch `WSLP2026`) uses MediaPipe keypoints and two T5-style models: one translates the sentence into English, the other recognises the query word, and `is_present = 1` if the word is a substring of the translation. No trained checkpoints or metrics are published, and it needs text labels that the WPP data does not contain, so we did not reproduce it.

---

# Chapter 3 — Video processing and MediaPipe

## 3.1 Frames and FPS

A video is a sequence of still images called **frames**. **FPS** (frames per second) is how many frames are shown each second. Our query videos are about 25 fps and sentence videos 30 fps. Both are 300 × 300 pixels.

## 3.2 Sampling at about 15 fps

We keep roughly every second frame so both kinds of video end up at about 15 fps (`src/wpp/extract.py`: `step = source_fps / 15`). This halves the computation and makes one frame mean the same amount of time in both videos. A 5-second sentence becomes about 75 frames.

## 3.3 Landmarks

A **landmark** is a named point on the body whose position a model estimates in each frame, for example "left wrist" or "tip of the right index finger". Positions are given as (x, y) in image-normalised coordinates: x = 0 is the left edge, 1 is the right edge; y = 0 is the top, 1 is the bottom.

- **Pose landmarks:** 33 points on the body (nose, shoulders, elbows, wrists, hips…).
- **Hand landmarks:** 21 points per hand (the wrist, plus 4 joints on each of 5 fingers).

## 3.4 MediaPipe Holistic

**MediaPipe** is Google's library of ready-trained, real-time vision models. The **Holistic Landmarker** combines pose, hand and face models and keeps the hands consistently labelled left and right. We use it in VIDEO mode (it tracks from frame to frame), with mediapipe 1.2.2 and its Tasks API.

![Real MediaPipe output for one frame of a sentence clip](figures/presentation/fig_landmarks.png)

## 3.5 Feature vectors, and why not raw video

A **feature vector** is a list of numbers that describes something. Raw video is about 300 × 300 × 3 = 270,000 numbers per frame, most of them describing background, clothing and lighting, which differ between the studio query videos and the news sentence videos. Landmarks reduce each frame to 100 numbers that describe *the signing itself*. Extraction also happens once per video (about 81 minutes for 5,611 videos in the second phase), after which every experiment runs in seconds to minutes.

## 3.6 The 100-dimensional vector (verified in `src/wpp/preprocess.py`)

![Layout of the per-frame feature vector](figures/presentation/fig_feature_vector.png)

| Block | Size | Content |
|---|---|---|
| Body | 14 | 7 points (nose, 2 shoulders, 2 elbows, 2 wrists) × (x, y) |
| Left-hand shape | 42 | 21 points × (x, y), relative to the left wrist |
| Right-hand shape | 42 | 21 points × (x, y), relative to the right wrist |
| Hand-visible flags | 2 | 1 if that hand was detected in this frame, else 0 |

The depth coordinate z is ignored because single-camera depth estimates are noisy. Face landmarks are stored but **not** used in the default features.

## 3.7 Coordinate normalization (worked example)

Two signers stand at different distances from the camera, so raw coordinates differ even for the same sign. We move the origin to the **midpoint of the shoulders** and divide by the **shoulder width** (the median over the video).

*Example.* Left shoulder (0.40, 0.50), right shoulder (0.60, 0.50): midpoint (0.50, 0.50), width 0.20. A wrist at (0.55, 0.40) becomes ((0.55 − 0.50)/0.20, (0.40 − 0.50)/0.20) = (0.25, −0.5): "a quarter shoulder-width right of centre, half a shoulder-width above the shoulders", the same for any camera distance.

## 3.8 Wrist-relative hand representation

For each hand we subtract the wrist position from all 21 points, then divide by the median distance from the wrist to the middle-finger knuckle (landmark 9). The result describes the **hand shape** (which fingers are bent), independent of where the hand is; the body block already records where the wrists are.

## 3.9 Interpolation

When MediaPipe misses a hand in some frames, those values are missing (NaN, "not a number"). **Linear interpolation** fills a gap by drawing a straight line between the neighbouring known values.

*Example.* A wrist x-value is 0.30 at frame 4, missing at frames 5–6, and 0.36 at frame 7. Interpolation gives 0.32 and 0.34. Missing values at the start or end are held at the nearest known value. A hand that is never detected becomes zeros, and its visibility flag is 0.

## 3.10 Velocity features

**Velocity** is the change between consecutive frames: v_t = x_t − x_{t−1}. Our code can append velocities (100 → 200 numbers). We tested it in a learned-model variant during development, where it did not help, so it is off in all reported methods.

## 3.11 Idle-frame trimming

Query videos start and end with the signer's hands resting. Those frames would match the resting parts of any sentence. We keep only frames where at least one hand is detected *and* raised above roughly mid-torso (wrist y < shoulder y + 1.6 × shoulder width), plus 2 frames of margin. If fewer than 3 frames qualify, nothing is trimmed. Median query length drops from 57 to 34 frames.

## 3.12 The exact order of operations in our code

1. Decode the video and keep frames at about 15 fps (`extract.py`).
2. Run MediaPipe Holistic and store pose, hands and a face subset per frame, with NaN where not detected (`extract.py`, one `.npz` file per video).
3. For queries only, trim idle frames (`preprocess.active_range`).
4. Interpolate missing pose landmarks; compute the body block in the shoulder frame.
5. For each hand: record the per-frame visibility flag, interpolate, convert to a wrist-relative, scaled shape.
6. Concatenate into 100 numbers per frame.
7. At matching time, standardise every dimension (z-score using statistics from 300 training sentence videos, no labels).

## 3.13 What landmarks lose

Facial expressions and mouthing (not used), fine finger detail when hands are small or blurred, contact between hands and body, and anything MediaPipe fails to detect. On our query videos, hands are detected in only 32% (left) and 46% (right) of frames, versus 93% and 92% on sentences. This is a major limitation (Chapter 7).

---

# Chapter 4 — Temporal matching and mathematical foundations

Notation: a query is a sequence Q = (q₁ … q_Tq) and a sentence S = (s₁ … s_Ts), where every qᵢ and sⱼ is a 100-number vector and Tq < Ts.

## 4.1 Euclidean distance

**Problem:** how different are two frames? **Intuition:** straight-line distance between two points.

d(a, b) = √( Σₖ (aₖ − bₖ)² / D ), with D = 100 (we divide by D so the scale does not depend on the number of features).

*Example (D = 2).* a = (1, 2), b = (4, 6): √((9 + 16)/2) = √12.5 ≈ 3.54.

**Weakness:** sensitive to overall magnitude, for example a signer who moves more expansively.

## 4.2 Cosine similarity and cosine distance

sim(a, b) = (a · b) / (‖a‖ ‖b‖), and our cosine distance = 1 − sim(a, b).

Here a · b = Σₖ aₖbₖ (the dot product) and ‖a‖ = √(Σₖ aₖ²) (the length).

*Example.* a = (1, 2), b = (2, 4): sim = 10 / (√5 · √20) = 10/10 = 1, distance 0. They point the same way although b is twice as big. Cosine compares **pattern**, not size. In our experiments it gave the largest single improvement (ROC-AUC 0.541 → 0.570).

## 4.3 Global pooled matching (A1)

Average all frames of each video into one vector and compute one distance. It is fast but discards order and location, so the short sign is diluted. Result: ROC-AUC 0.522 (qgroup).

## 4.4 Sliding-window matching (A2)

**Problem:** the sign occupies only part of the sentence. **Intuition:** slide the query along the sentence and remember the best position.

Our implementation (`matching.sliding_window`) resamples the query to 0.75×, 1× and 1.33× its length (to allow faster or slower signing), then for every start position j computes the mean frame distance along the diagonal: cost(j) = (1/L) Σᵢ d(qᵢ, s_{j+i}). The answer is the smallest cost over all positions and scales.

*Example.* Query distances along three positions: position 0 → mean 0.9, position 1 → 0.4, position 2 → 0.8. Best = 0.4 at position 1.

**Weakness:** the speed change is uniform; real signing speeds up and slows down *within* a sign. Result: 0.542.

## 4.5 Dynamic Time Warping (DTW)

**Problem:** two performances of the same sign differ in local timing. **Intuition:** DTW finds the best way to "stretch" both sequences so that similar frames line up. It builds a table C where C(i, j) is the cheapest way to align the first i query frames with the first j sentence frames.

The classic recurrence is C(i, j) = d(qᵢ, sⱼ) + min{ C(i−1, j), C(i, j−1), C(i−1, j−1) }.

*Tiny example.* Q = (1, 3), S = (1, 1, 3), d = |a − b|:

| | s=1 | s=1 | s=3 |
|---|---|---|---|
| q=1 | 0 | 0 | 2 |
| q=3 | 2 | 2 | 0 |

Classic DTW total cost = 0 (1↔1, 1↔1, 3↔3): the repeated 1 is absorbed by warping. Plain frame-by-frame Euclidean matching cannot do that.

## 4.6 Subsequence DTW (what we actually use)

Classic DTW aligns the *whole* query with the *whole* sentence. We need the query to match **any part** of the sentence:

- **Free start:** the first query frame may align with any sentence frame: C(0, j) = d(q₀, sⱼ) for every j.
- **Free end:** the score is the best value in the last row: min over j of C(Tq−1, j).

Our implementation (`src/wpp/matching.py`, mirrored on GPU in `matching_torch.py`) also uses **slope-constrained steps** so a single frame cannot absorb a long stretch of the other sequence:

C(i, j) = min{ C(i−1, j−1) + d(i, j),  C(i−1, j−2) + ½[d(i, j−1) + d(i, j)],  C(i−2, j−1) + d(i−1, j) + d(i, j) }

- Step (1,1): normal diagonal move.
- Step (1,2): one query frame spans two sentence frames (sentence signed slower); the ½ keeps the cost at about one unit per query frame.
- Step (2,1): two query frames map onto one sentence frame (sentence signed faster).

The final score is divided by Tq so long and short queries are comparable. The code also keeps the **start column** of the best path, so it returns the matched interval (for example "frames 20–72" of the sentence). If a sentence is too short for the slope constraint, the code falls back to the mean of each query frame's best match. A unit test checks the GPU version against the numpy version (maximum difference 2.5 × 10⁻⁷).

![Subsequence DTW on a synthetic example](figures/presentation/fig_sdtw.png)

**Why SDTW suits a short query in a long sentence:** it searches over position (free start and end) *and* speed (warping) at the same time. **Weakness:** it still assumes the query and sentence frames are comparable, which fails when the signer, framing and hand detection differ greatly.

## 4.7 Score normalization (cohort / s-norm)

**Problem:** some queries produce small distances to *everything* (for example simple signs with little movement), so one global threshold is unfair. **Intuition:** judge a score relative to how that query (and that sentence) score against random partners.

Our implementation (`scripts/run_baseline.py`):

- **z-norm (query side):** match the query against 50 random **cohort** sentences, giving mean μ_q and standard deviation σ_q. Then z_q = (c − μ_q) / σ_q.
- **t-norm (sentence side):** match the sentence against 50 random cohort queries, giving μ_s, σ_s and z_s = (c − μ_s) / σ_s.
- **s-norm:** the average of the two, ½(z_q + z_s). The presence score is −(s-norm), so higher means more likely present.

*Example.* A raw cost c = 0.40. If the query usually scores 0.50 ± 0.05 against random sentences, then z_q = (0.40 − 0.50)/0.05 = −2, which is unusually good. The same 0.40 for a query that usually scores 0.42 ± 0.05 gives z_q = −0.4, nothing special.

The cohort uses unlabelled videos only. Result: 0.541 → 0.570 (Euclidean) and 0.570 → 0.582 (cosine, method **A9**).

## 4.8 Exemplar-based spotting (B1, B2)

**Problem:** query and sentence videos look very different (studio vs news). **Intuition:** instead of comparing the sentence with the studio query, compare it with *other news sentences* that training labels say contain (or do not contain) this query. These are in the same domain.

Our implementation (`src/wpp/exemplar.py`, `scripts/run_exemplar.py`):

1. For query q, collect up to 8 **positive exemplars** (training sentences labelled 1 for q) and up to 8 **negative exemplars** (labelled 0), never the target sentence itself.
2. Cut each exemplar into **windows** of 12 frames (0.8 s) every 4 frames.
3. For each window w, compute its SDTW cost inside the target sentence s, then z-normalise against that window's costs on 64 random cohort sentences (so windows that match everything, like rest poses, are neutralised).
4. Similarity of exemplar e to s = the best (most negative) z-score among its windows, negated.
5. score(q, s) = mean similarity to positives − mean similarity to negatives.

For dev pairs, exemplars come only from the fit and sel folds; the threshold is fitted on sel pairs scored with fit exemplars only.

**Same-source exclusion (B2):** clips from the same YouTube broadcast share signer, background and topic, which could make sentences look alike for reasons other than the sign. B2 drops exemplars from the same source video as the target. It *improved* slightly (AUC 0.590 → 0.598), so B1 was not relying on that shortcut.

**Strength:** in-domain comparison. **Weaknesses:** it needs labelled training sentences for the query, so it cannot be evaluated under qgroup and does not work for the 5 validation and 4 test queries that have no training pairs. It is also slower (about 7 minutes per run).

---

# Chapter 5 — Machine learning approaches

## 5.1 Neural networks, embeddings, losses and learning rates

A **neural network** is a function with many adjustable numbers (**parameters**) that is trained to map inputs to outputs. An **embedding** is a learned vector representing something (a frame, a video, a query word) such that similar things get similar vectors. A **loss function** measures how wrong the predictions are; we use **binary cross-entropy (BCE)**: −[y log p + (1 − y) log(1 − p)]. For a 50/50 guess (p = 0.5) it equals ln 2 ≈ 0.693, which is why a loss stuck near 0.693 means the model is learning almost nothing. The **learning rate** controls how big each parameter update is; we used 1 × 10⁻³ with the AdamW optimizer and a one-cycle schedule.

## 5.2 Temporal CNN

A **convolutional neural network (CNN)** applies small learned filters that slide over the input. A **temporal** (1-D) CNN slides along time, so each output frame summarises a short window of frames (motion). Our encoder (`src/wpp/model.py`, class `Encoder`) is two linear layers followed by 4 residual 1-D convolution blocks (kernel 5, dilations 1, 2, 4, 1, so later layers see wider time spans).

## 5.3 Siamese network: our learned matcher (L1)

A **Siamese** network passes two inputs through the *same* encoder (shared weights) and compares the outputs. Our `PresenceModel` does exactly that: query and sentence go through the same `Encoder`, we compute the cosine-similarity matrix between all query and sentence frames (Tq × Ts), and a small 2-D CNN (`SimCNN`) looks for diagonal "match streaks", pools over the query axis and takes the max over time. 394,050 parameters.

## 5.4 Multiple-instance learning: our MIL spotter (L2, L3)

In **multiple-instance learning (MIL)** a label is given to a **bag** of instances, not to each instance. Here the bag is a sentence and the instances are its frames: label 1 means "at least one moment contains the sign", but we never know which frames. Our `MILSpotter` encodes the sentence frames, builds a **query-conditioned** representation (a learned embedding per query ID plus an encoding of the query video), computes a similarity per frame, and pools with a soft maximum over time (log-sum-exp, temperature 0.2). 768,781 parameters.

## 5.5 Overfitting and underfitting

- **Overfitting:** the model memorises training data and fails on new data (training accuracy high, dev accuracy low).
- **Underfitting:** the model cannot fit even the training data (training loss stays high).

## 5.6 Why a tiny overfitting test can pass while the full run fails

The **overfit test** trains on just 64 pairs. A network with hundreds of thousands of parameters can memorise 64 examples. Ours reached 100% (matcher) and 95.3% (MIL), which proves the data loading, loss and optimisation code work. On 18,000 pairs memorisation is impossible, and the model must find a *general* pattern. If the pattern is weak (cross-domain signers, missing hands), the loss barely moves. For L1 it went from 0.6934 to 0.6800 in 9 epochs before early stopping. That is underfitting the real task, not a code bug.

---

# Chapter 6 — Understanding the evaluation metrics

## 6.1 The confusion matrix

| | predicted 0 | predicted 1 |
|---|---|---|
| **truly 0** | TN (true negative) | FP (false positive) |
| **truly 1** | FN (false negative) | TP (true positive) |

A9 on the qgroup dev set: TN = 1,327, FP = 768, FN = 1,138, TP = 1,006 (total 4,239).

![A9 confusion matrix](figures/presentation/fig_confusion_A9.png)

## 6.2 Accuracy, precision, recall, F1, macro-F1

Using A9's numbers:

- **Accuracy** = (TP + TN) / all = (1,006 + 1,327) / 4,239 = **0.550**.
- **Precision** = TP / (TP + FP) = 1,006 / 1,774 = **0.567**: when we say "present", we are right 56.7% of the time.
- **Recall** = TP / (TP + FN) = 1,006 / 2,144 = **0.469**: we find 46.9% of the true positives.
- **F1** = 2PR / (P + R) = **0.514**: the balance of precision and recall.
- **Macro-F1** = average of the F1 for class 1 and the F1 for class 0 = **0.548**: it treats both classes equally.

## 6.3 Why accuracy alone can mislead

If 90% of pairs were negative, always answering 0 would score 90% accuracy while finding nothing. Our dev sets are about balanced (49.4% majority-class accuracy on qgroup), so accuracy is informative here, but we always report precision, recall and F1 too.

## 6.4 Classification threshold

Our methods output a continuous **score**. A **threshold** turns it into 0/1 (score ≥ threshold → 1). We pick the threshold that maximises accuracy on non-dev folds, then apply it unchanged to dev. Changing the threshold trades precision against recall.

## 6.5 ROC-AUC

The **ROC curve** plots the true-positive rate against the false-positive rate as the threshold sweeps from high to low. **ROC-AUC** is the area under it, and it has a simple meaning: *the probability that a randomly chosen positive pair receives a higher score than a randomly chosen negative pair.* 0.5 = random, 1.0 = perfect. A9's 0.582 means a positive outranks a negative 58.2% of the time.

![ROC curves of the best methods](figures/presentation/fig_roc.png)

## 6.6 PR-AUC

Area under the precision–recall curve (we compute **average precision**). It focuses on the positive class. Random performance equals the positive rate (about 0.5 here).

## 6.7 Why AUC and accuracy measure different things

AUC measures **ranking quality over all thresholds**. Accuracy measures one chosen threshold. A method can rank well but have a poorly chosen threshold. This is why the untuned ensemble's AUC (0.612) cannot be converted into an accuracy claim: no threshold has been fitted.

---

# Chapter 7 — Understanding our actual experimental results

All runs below used the complete feature set. Runs named `early_*`, `p1_*`, `probe_*` and `smoke_*` were made while extraction was still running and are diagnostic only.

## 7.1 qgroup protocol (unseen queries, n = 4,239)

![qgroup results](figures/presentation/fig_results_qgroup.png)

| ID | What changed | Why we tried it | Accuracy | ROC-AUC | Conclusion |
|---|---|---|---|---|---|
| A1 | global average | simplest reference | 0.511 | 0.522 | barely above chance: timing matters |
| A2 | sliding window | localise the sign | 0.527 | 0.542 | localisation helps |
| A3 | subsequence DTW (Euclidean) | flexible speed | 0.531 | 0.541 | ≈ sliding; warping alone is not enough |
| A7 | SDTW + cosine | compare pattern, not size | 0.548 | 0.570 | largest single gain |
| A9 | SDTW + cosine + s-norm | per-query calibration | **0.550** | **0.582** | best for unseen queries |

**Justified conclusion:** temporal alignment with cosine distance and score normalisation extracts a consistent signal, well beyond noise (with n = 4,239, the standard error of the AUC is about 0.009). **Unjustified:** "the system recognises ISL signs" or "the problem is solved": 55% accuracy is modest.

## 7.2 pair protocol (official-like, n = 5,034)

![pair results](figures/presentation/fig_results_pair.png)

| ID | Method | Accuracy | ROC-AUC |
|---|---|---|---|
| A9p | A9 configuration under pair | 0.544 | 0.572 |
| B1 | exemplar spotting | 0.564 | 0.590 |
| B2 | exemplar, same-source excluded | **0.570** | **0.598** |

## 7.3 Why B2 wins under pair, and A9 under qgroup

B2 compares the sentence with other **news** sentences, which avoids the studio-vs-news domain gap. It needs training sentences labelled for the query, which exist under pair (and in the official setting, where 99.6% of validation queries are in training) but **not** under qgroup, where every dev query is new. A9 uses only the two videos, so it works for unseen queries and is the right method there.

## 7.4 Ablations

![Ablation results](figures/presentation/fig_ablation.png)

Each component helps when removed one at a time: normalisation (0.517 → 0.541), trimming (0.531 → 0.541), cosine (0.541 → 0.570) and s-norm (0.541 → 0.570 and 0.570 → 0.582).

## 7.5 Learned models

![Learned vs training-free](figures/presentation/fig_learned_vs_baseline.png)

L1 matcher 0.514 and L3 MIL 0.529 (qgroup); L2 MIL 0.535 (pair). All are below the training-free methods. **Conclusion:** with about 18,000 noisy cross-domain pairs, these models cannot learn the mapping from scratch. **Unjustified:** "deep learning does not work for WPP". Larger pretrained models or better features might.

## 7.6 Why we cannot claim 0.78 accuracy

The 0.780 / 0.861 result uses *no video*. It counts a sentence's other labels, exploiting how the dataset was built. It says nothing about sign recognition and would not hold for new sentences. Presenting it as model performance would be scientifically dishonest.

## 7.7 The untuned ensemble (0.612)

A9p and B2 scores are almost uncorrelated (r = 0.079), so they capture different evidence. Ranking pairs by the average of their percentile ranks gives ROC-AUC 0.612 on the pair dev fold (`reports/ensemble_probe.json`). Because no weights or threshold were fitted, this is a **preliminary ranking result**: it suggests combining is promising, but it is not a finished classifier and has no accuracy.

## 7.8 Hand detection: the main data limitation

![Hand detection rates](figures/presentation/fig_hand_detection.png)

![Domain gap between query and sentence videos](figures/presentation/fig_domain_gap.png)

---

# Chapter 8 — Explaining the implementation

## 8.1 Repository map

| File | Role | Central? |
|---|---|---|
| `src/wpp/data.py` | paths, CSV loading (removes duplicate pairs), video index, loading landmark files | central |
| `src/wpp/extract.py` | MediaPipe Holistic extraction per video, resumable, atomic writes | central |
| `src/wpp/preprocess.py` | trimming, interpolation, normalisation, 100-d features | central |
| `src/wpp/matching.py` | numpy: distances, subsequence DTW, sliding window, global | central |
| `src/wpp/matching_torch.py` | batched GPU subsequence DTW (same recursion, about 5× faster) | central |
| `src/wpp/exemplar.py` | window bank and exemplar similarities | central (B1/B2) |
| `src/wpp/model.py` | learned matcher and MIL spotter | auxiliary (negative result) |
| `src/wpp/metrics.py` | accuracy, F1, ROC-AUC, PR-AUC, threshold search | central |
| `src/wpp/splits.py` | hash-based qgroup / pair folds | central |
| `src/wpp/features_cache.py` | in-memory cache of featurised videos | helper |
| `scripts/extract_features.py` | runs extraction over all unique videos | central |
| `scripts/verify_features.py` | coverage and integrity report | helper |
| `scripts/run_baseline.py` | A-series experiments + val/test predictions | central |
| `scripts/run_exemplar.py` | B-series experiments | central |
| `scripts/train_model.py` | learned models, with leakage assertions | auxiliary |
| `scripts/predict.py` | inference CLI: single pair or official CSV | central |
| `scripts/summarize.py`, `make_report_figures.py`, `ensemble_probe.py` | tables, figures, ensemble probe | helpers |
| `tests/test_matching.py` | 6 unit tests (planted-query recovery, GPU = numpy, metrics) | helper |

## 8.2 Execution flow

```
extract_features.py ──► data/processed/features/holistic_v1/{query,sentence}/<id>.npz
        │
        ▼
preprocess.featurize ──► (T × 100) arrays ──► standardise (z-score)
        │
        ├─► run_baseline.py: subsequence DTW ──► (s-norm) ──► threshold on fit+sel ──► dev metrics + val/test CSVs
        ├─► run_exemplar.py: window bank ──► exemplar scores ──► threshold on sel ──► dev metrics + CSVs
        └─► train_model.py: learned models ──► early stopping on sel ──► dev metrics
                │
                ▼
predict.py --csv test --bundle models/A9_sdtw_cos_snorm.baseline.json ──► sentence_id,query_id,is_present
```

## 8.3 A key code fragment: the SDTW recursion

```python
C[0] = D[0]                                    # free start: any sentence column
for i in range(1, Tq):
    c11 = C[i-1, j-1] + D[i, j]                # diagonal step
    c12 = C[i-1, j-2] + 0.5*(D[i, j-1] + D[i, j])   # sentence slower
    c21 = C[i-2, j-1] + D[i-1, j] + D[i, j]         # sentence faster
    C[i] = min(c11, c12, c21)                  # (vectorised over j in the real code)
end = argmin(C[Tq-1]); score = C[Tq-1, end] / Tq   # free end, length-normalised
```

## 8.4 Verification already done

- Extraction coverage: 9,329/9,329 videos, 0 failures, all features finite.
- The inference CLI re-run reproduces the provisional test submission exactly (1,413 rows, same order, 100% identical labels).
- Leakage assertions in `train_model.py`: no shared pairs between folds; no shared queries under qgroup.

---

# Chapter 9 — Slide-by-slide presentation preparation

Timing target: about 8 minutes, roughly 45 seconds per slide; slides 6 and 8 deserve about a minute each.

## Slide 1 — Title

**Purpose:** introduce yourself and the task in one sentence. **Terms:** WSLP (Workshop on Sign Language Processing), shared task (a public competition with common data). **Script:** "Good morning. This week I'm reporting on WSLP 2026 Task 3, Word/Sign Presence Prediction for Indian Sign Language. Given a short video of one sign and a longer video of a full signed sentence, we decide whether that sign appears in the sentence. I'll cover the problem, data, pipeline, algorithms, results, limitations and next steps." **Transition:** "Let me first make the task concrete."
**Likely question:** *Is this an official competition?* Yes, WSLP 2026 Shared Task 3; the data is the organisers' Hugging Face dataset.

## Slide 2 — Problem statement

**Purpose:** show the input/output and why it is not ordinary classification. **Terms:** coarticulation (signs blend into each other), temporal search. **Script:** "The teal tiles are the query: one sign in isolation. The grey row is the sentence; somewhere inside, maybe, is the same sign: the orange tiles. We don't know where, how fast, or how it blends with neighbouring signs. The output is just 1 or 0. Unlike isolated recognition, which labels one clip, or translation, which produces a sentence, we need a search over time." **Transition:** "Here's the data we work with."
**Q:** *Why not just classify the sentence?* There are 1,410 possible query signs with few examples each, and the sign is a small part of the sentence; we need localisation.

## Slide 3 — Dataset

**Purpose:** show verified statistics and the pair structure. **Chart meaning:** the line diagram: each line is a labelled pair; videos are reused. **Script:** "Training has 25,432 annotated pairs, perfectly balanced, of which 40 are duplicates. But only 1,410 query videos and 7,857 sentence videos: each video appears in many pairs, so labels belong to pairs. Validation and test have 1,413 pairs each and no labels. Importantly, nearly all their videos also appear in training, but none of the pairings do." **Transition:** "Here's how we process these videos."
**Q:** *How do you evaluate without labels?* On held-out training folds (slide 7).

## Slide 4 — Architecture

**Purpose:** the end-to-end pipeline, with implemented and planned parts distinguished. **Script:** "Each video is decoded at about 15 fps, MediaPipe Holistic gives landmarks, and we turn each frame into 100 numbers. A video becomes a T-by-100 sequence. The matching stage compares query and sentence sequences and produces a score; a threshold learned on training data gives 1 or 0. Filled boxes are implemented and verified end to end; dashed ones are planned." **Transition:** "Let's look inside the feature step."
**Q:** *What does 'verified end to end' mean?* The CLI regenerated the test predictions from raw cached features and matched the saved file exactly.

## Slide 5 — Features

**Purpose:** explain landmarks and normalisation. **Image meaning:** real MediaPipe output for one sentence frame; the coloured points are the ones we use. **Script:** "Raw pixels depend on lighting and clothing, so we describe the signer with landmarks: 33 body points and 21 per hand. In order: sample at 15 fps; trim idle query frames; fill missing hand frames by interpolation; express the body relative to the shoulders, so camera distance doesn't matter; and describe each hand's shape relative to its wrist. That's 14 body, 42 per hand and 2 visibility flags: 100 numbers per frame. All 9,329 videos extracted with zero failures." **Transition:** "Now: how do we compare a short sequence with a long one?"
**Q:** *Why not the face?* Stored, not yet used; mouthing and expressions are a possible improvement.

## Slide 6 — Matching algorithms

**Purpose:** the six methods and the SDTW recurrence. **Figure meaning:** dark cells = small frame distance; the orange path is the best alignment; the shaded band is the matched interval. **Script:** "Global pooling averages away timing. A sliding window tries three speeds. Subsequence DTW aligns every query frame flexibly but lets the match start and end anywhere in the sentence, which is the free start and free end. Our steps stop one frame absorbing too much, and we divide by query length. Cosine distance compares pose patterns. S-norm judges each score against 50 random partners. Exemplar spotting compares the sentence with other training sentences labelled for this query." **Transition:** "Before results, how we evaluate honestly."
**Q:** *Why the ½?* So a slow-sentence step costs about one unit per query frame, keeping costs comparable across paths.

## Slide 7 — Evaluation and leakage

**Purpose:** explain the protocols and the artifact. **Script:** "We split labelled training pairs into fit, selection and dev folds. qgroup keeps each query in one fold, so dev signs are unseen: the strict test. pair splits individual pairs, which mirrors the official sets. On the right: using only a sentence's other labels, with no video, gives 78% accuracy. That's how the dataset was constructed, not sign recognition; we exclude it, and it is not our result." **Transition:** "Here are our measured results."
**Q:** *Couldn't you use it to win?* It might raise a leaderboard score, but it isn't sign language processing, and we would have to disclose it. That is the supervisor's call; we report it.

## Slide 8 — Results

**Purpose:** headline numbers per protocol. **Chart meaning:** teal = accuracy, orange = ROC-AUC; the axis starts at 0.45 and chance is 0.50. **Script:** "Under qgroup, global pooling is near chance; temporal methods are better; cosine gives the biggest jump; and s-norm adds a bit more. A9 reaches 55.0% accuracy and AUC 0.582. Under pair, exemplar spotting is best: B2, which excludes same-broadcast exemplars, reaches 57.0% and AUC 0.598. An untuned average of A9 and B2 ranks even better, at AUC 0.612, but that's preliminary: no threshold yet." **Transition:** "Which components matter, and what about deep learning?"
**Q:** *Is 0.582 significant?* Yes: the standard error is about 0.009 with 4,239 pairs, so it is roughly 9 standard errors above 0.5. But it is modest.

## Slide 9 — Ablations and learned models

**Purpose:** evidence for each design choice; an honest negative result. **Script:** "Removing one component at a time: normalisation, trimming, cosine and s-norm each help, and cosine most. Our learned models, a Siamese-style matcher and a multiple-instance spotter, can memorise 64 pairs, so the code works, but on full data the loss barely moves and they stay below the baselines." **Transition:** "Why are the numbers modest?"
**Q:** *Why did the learned model fail?* A weak, cross-domain signal; noisy query hands; training from scratch; possibly text-derived labels. It underfits rather than overfits.

## Slide 10 — Challenges

**Purpose:** show limitations were investigated. **Chart meaning:** the share of frames with a detected hand. **Script:** "Queries are studio dictionary signs; sentences are fast news signing by different people. On query videos, MediaPipe finds the left hand in only 32% of frames and the right in 46%, against over 90% on sentences. A crop only helped slightly. Absolute accuracy is about 55–57%, and with no official labels all numbers are internal estimates." **Transition:** "So what's next?"
**Q:** *How would you fix hand detection?* Higher-resolution hand crops, a different hand detector, or features less dependent on finger detail.

## Slide 11 — Next steps and conclusion

**Script:** "Done: data audit, full landmark extraction, the matching suite with ablations, learned models as a negative result, and an inference tool producing the official format. Next: calibrate the A9 + B2 combination, improve query hand features, refine matching, then final predictions and the report. In short: a reproducible, honest pipeline with a real but modest signal. Thank you."
**Q:** *What is your contribution?* A leakage-aware evaluation of WPP, a GPU subsequence-DTW matching pipeline with ablations, an exemplar method that exploits in-domain sentences, and identification of the annotation artifact.

---

# Chapter 10 — Viva and supervisor questions

1. **What problem are you solving?** Deciding whether an isolated ISL sign appears in a continuous signed sentence (binary output).
2. **How is it different from sign recognition?** Recognition labels a clip; we must search inside a longer video for a specific sign.
3. **Why MediaPipe?** Free, fast, runs on a laptop CPU, gives body and hand landmarks with consistent left/right labels, and is the same family of tools the official baseline uses.
4. **Why not raw video?** Pixels encode background, clothing and lighting, which differ between studio queries and news sentences; landmarks focus on the signing and make experiments fast.
5. **Why sample at 15 fps?** Halves the cost, and gives queries (25 fps) and sentences (30 fps) a common time scale.
6. **Why normalise coordinates?** Removes camera distance and position effects; the ablation shows 0.517 → 0.541 AUC.
7. **Why wrist-relative hands?** Separates hand shape from hand location; location is kept in the body block.
8. **Why trim idle frames?** Resting hands match any sentence's resting frames; trimming improved AUC 0.531 → 0.541.
9. **Why is temporal alignment needed?** The sign is a short, unknown part of the sentence and is signed at a different speed; global averaging (0.522) loses it.
10. **Why DTW instead of plain Euclidean matching?** DTW allows local speed changes by warping time; frame-by-frame comparison assumes identical timing.
11. **DTW vs subsequence DTW?** DTW aligns whole sequences; subsequence DTW has free start and end on the sentence, so the query can match any segment.
12. **Why slope-constrained steps?** To prevent degenerate paths where one frame matches a long stretch.
13. **Why cosine similarity?** It compares the direction (pattern) of pose vectors, ignoring scale differences between signers; it gave the largest gain.
14. **What is score normalisation for?** It makes scores comparable across queries and sentences by z-scoring against random cohort videos; it improved AUC to 0.582.
15. **Does the cohort use labels?** No, only unlabelled videos.
16. **What is exemplar spotting?** Comparing the target sentence with other training sentences labelled for the same query, which is an in-domain comparison.
17. **Why exclude same-source exemplars?** Clips from one broadcast share signer and topic; excluding them guards against a shortcut. The AUC slightly improved, so there was no such shortcut.
18. **What is data leakage?** Information unavailable at real prediction time influencing training or evaluation, inflating results.
19. **What leakage risks did you find?** Repeated videos across pairs, duplicate rows, and the annotation-structure artifact (0.780 accuracy with no video).
20. **Why do qgroup and pair give different results?** qgroup tests unseen signs; pair re-uses known videos in new pairings and allows exemplars. They answer different questions.
21. **Which protocol matches the official evaluation?** pair: 99.6% of validation queries are in training, with no repeated pairs.
22. **How did you choose thresholds?** By maximising accuracy on non-dev folds, then applying them unchanged to dev.
23. **Why report ROC-AUC as well as accuracy?** AUC measures ranking independent of the threshold; accuracy depends on one threshold.
24. **What does AUC 0.582 mean?** A random positive pair outranks a random negative pair 58.2% of the time.
25. **Why did the learned model underperform?** Weak cross-domain signal, noisy query hands and training from scratch on about 18k pairs: it underfit (loss 0.693 → 0.680).
26. **How do you know the training code is correct?** The 64-pair overfit test (95–100%), the leakage assertions and unit tests.
27. **Why is accuracy modest?** The domain gap, poor hand detection on queries (32%/46%), signer variation, and labels likely derived from English text.
28. **Why not reproduce the official baseline?** No released checkpoints; it needs translation and recognition text labels that the WPP data lacks.
29. **Is the ensemble result final?** No: AUC 0.612 is an untuned ranking result without a threshold.
30. **What are the main limitations?** Modest accuracy, no labelled validation/test, query landmark quality, exemplars unavailable for unseen queries.
31. **What would you improve next?** Calibrate the A9 + B2 ensemble, improve query hand features, learned feature weighting for SDTW, pretrained sign representations.
32. **What is your actual contribution?** A reproducible, leakage-aware WPP pipeline, a GPU subsequence-DTW suite with ablations, an exemplar spotting method, and documentation of a dataset artifact.
33. **How long does inference take?** Matching is about 1–2 ms per pair on GPU with cached features; landmark extraction dominates for new videos.
34. **Can it tell *where* the sign is?** Subsequence DTW returns a matched interval (start and end frame); it is not yet evaluated, because there is no ground-truth timing.

---

# Chapter 11 — Glossary and quick revision

## 11.1 Glossary

| Term | Meaning |
|---|---|
| ISL | Indian Sign Language |
| WPP | Word/Sign Presence Prediction: is the query sign in the sentence? |
| Query / sentence | short isolated sign video / long continuous signing video |
| Annotation | one labelled (sentence, query) row |
| Landmark | an estimated body or hand point per frame |
| MediaPipe Holistic | Google model giving pose, hand and face landmarks |
| FPS | frames per second |
| Feature vector | list of numbers describing a frame (here 100) |
| Interpolation | filling missing values from neighbours |
| Normalisation | rescaling to remove position and scale effects |
| Euclidean distance | straight-line distance between vectors |
| Cosine similarity | similarity of direction: a·b / (‖a‖‖b‖) |
| DTW | Dynamic Time Warping, elastic alignment of sequences |
| SDTW | Subsequence DTW, with free start and end in the longer sequence |
| Cohort / s-norm | z-scoring a score against random partner videos |
| Exemplar | a labelled training sentence used as a reference |
| qgroup / pair | split by query / split by pair |
| fit / sel / dev | training / selection / development folds |
| Data leakage | evaluation information leaking into training |
| Overfitting / underfitting | memorising / failing to fit |
| Siamese network | two inputs through one shared encoder |
| MIL | multiple-instance learning (bag labels) |
| BCE | binary cross-entropy loss |
| TP/TN/FP/FN | confusion-matrix cells |
| Precision / recall / F1 | correctness of positives / coverage of positives / their balance |
| ROC-AUC | probability a positive outranks a negative |
| PR-AUC | area under the precision–recall curve |
| Threshold | the cut-off turning a score into 0/1 |
| Ablation | removing one component to measure its effect |

## 11.2 One-page revision sheet

- **Task:** query sign + sentence video → present (1) or absent (0). Temporal search, cross-signer.
- **Data:** 25,432 train rows (balanced; 40 duplicates → 25,392), 1,410 queries, 7,857 sentences; val/test 1,413 pairs each, **unlabelled**; val/test videos mostly seen in training, pairings new.
- **Features:** MediaPipe Holistic at about 15 fps → trim (queries) → interpolate → shoulder-frame body + wrist-relative hands → **100 numbers per frame**; 9,329/9,329 videos, 0 failures.
- **Methods:** global < sliding ≈ SDTW < SDTW-cosine < **SDTW-cosine + s-norm (A9)**; **exemplar spotting (B2)** under pair.
- **Protocols:** qgroup = unseen queries (strict); pair = official-like. Do not compare across them.
- **Results:** A9 qgroup acc 0.550 / AUC 0.582 (n = 4,239); B2 pair acc 0.570 / AUC 0.598 (n = 5,034); untuned ensemble AUC 0.612 (preliminary, no threshold).
- **Ablations:** normalisation +0.024, trim +0.010, cosine +0.029, s-norm +0.029 / +0.012 AUC.
- **Learned models:** pass the overfit test, underfit the full data, below the baselines.
- **Never claim:** 0.780 accuracy (dataset artifact, no video).
- **Limitations:** domain gap, query hands detected in 32%/46% of frames, modest accuracy, no official labels.
- **Next:** calibrate the A9 + B2 ensemble; better hand features; final predictions; report.
