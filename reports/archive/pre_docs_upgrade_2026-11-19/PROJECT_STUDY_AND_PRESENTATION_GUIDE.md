# Project Study and Presentation Guide

**Word/Sign Presence Prediction in Indian Sign Language — WSLP 2026, Task 3**

A ground-up guide to the concepts, code, results and presentation of this project. Every number comes from the saved experiment files in `reports/experiments/` (verified on 10 November 2026, updated for the final system). Where something is planned rather than done, the guide says so. The full academic write-up is `reports/WSLP_2026_Technical_Report.docx`.

> **How to use this guide.** Start with **Part A**: 15 concept cards you must be able to explain, each with an analogy, the equation, our code and a professor question. Then use Part B as reference: Chapters 1–6 (concepts in depth), 7–8 (our results and code), 9 (slide-by-slide script), 10 (viva question bank) and 11 (glossary and one-page revision). For the live demo, see `reports/DEMO_AND_VIVA_GUIDE.md`.

---

# Part A — The 15 concepts you must be able to explain

Each card follows the same pattern: a simple **analogy**, the **technical idea**, the **equation**, **where it is in our code**, and a **likely professor question** with an answer you can say out loud. Learn these first; the later chapters give more detail.

## A1. What WPP actually asks us to solve

**Analogy.** Someone shows you a photo of one dance move and a video of a whole dance, and asks: "Did the dancer do this move at any point?" You do not need to name the dance or describe the whole video, only answer yes or no.

**Technical idea.** Input: a short query video Q (one isolated sign) and a longer sentence video S (continuous signing). Output: ŷ ∈ {0, 1}. The difficulty is that the sign's position, speed and appearance inside S are unknown, and the query and sentence are signed by different people in different studios.

**Equation.** Compute a score g(Q, S) and predict ŷ = 1 if g(Q, S) ≥ τ.

**Our code.** Every scorer in `scripts/run_baseline.py`, `scripts/run_exemplar.py` and `scripts/final_system.py` produces g; the threshold τ is chosen on training folds.

**Professor:** *Is this just classification?* — "It's a pairwise decision with a hidden search over time. A normal classifier labels one clip; here we must find whether a short pattern appears anywhere inside a longer sequence."

## A2. Why landmarks instead of translating every video into English

**Analogy.** To check whether a song contains a melody, you compare the notes. You do not first write down the lyrics and search the text.

**Technical idea.** Translation (the official baseline's route) needs a sign-to-English model trained with text labels. Our WPP data has no text labels, and no baseline checkpoints are released. Comparing body and hand movement directly needs no text at all.

**Equation.** No equation; this is a design choice: a video is turned into a T × 100 landmark matrix instead of a sentence.

**Our code.** `src/wpp/extract.py` (landmarks); `reports/baseline_investigation.md` (why the baseline could not be reproduced).

**Professor:** *Why not translate the video to English first?* — "The official baseline does that with two T5 models, but no weights are published and our data has no English text to train them. Translation errors would also compound. Landmark matching works directly on what we have."

## A3. What MediaPipe extracts

**Analogy.** Like a motion-capture suit, but estimated from an ordinary video: dots on the joints and fingertips.

**Technical idea.** MediaPipe Holistic gives, per frame, 33 body landmarks and 21 landmarks per hand, as (x, y) positions between 0 and 1 relative to the image, plus face points.

**Equation.** Frame t gives landmark positions pₜ,ₖ = (xₜ,ₖ, yₜ,ₖ).

**Our code.** `extract.py` runs the HolisticLandmarker at about 15 fps and stores one `.npz` per video (9,329 videos, 0 failures). Missing parts are stored as NaN.

**Professor:** *How reliable is it?* — "On sentence videos hands are found in about 92–93% of frames, but on query videos only 32% (left) and 46% (right), because the hands are small in the wide shots. That is one of our main limitations."

## A4. How a video becomes a T × 100 matrix

**Analogy.** A flip-book: each page (frame) is described by a list of 100 numbers, and the book becomes a table with one row per page.

**Technical idea.** Per frame we keep 7 body points (14 numbers), 21 points for each hand's shape (42 + 42) and 2 "hand visible" flags. A 5-second sentence at 15 fps gives about 75 rows.

**Equation.** X ∈ ℝ^{T×100}, with row xₜ = [body(14) | left hand(42) | right hand(42) | flags(2)].

**Our code.** `src/wpp/preprocess.py`, function `featurize`.

**Professor:** *Why throw away the z coordinate and the face?* — "Depth from a single camera is noisy, so we keep x and y. Face points are stored but not used yet; using mouthing is future work."

## A5. Why coordinate normalisation matters

**Analogy.** Comparing two people's handwriting after resizing both to the same size and centring them on the page.

**Technical idea.** Signers stand at different distances and positions. We move the origin to the midpoint of the shoulders and divide by shoulder width, and describe each hand relative to its own wrist.

**Equation.** b̃ₜ,ₖ = (pₜ,ₖ − cₜ)/σ with cₜ the shoulder midpoint and σ the median shoulder width; h̃ₜ,ₖ = (hₜ,ₖ − hₜ,wrist)/ρ.

**Our code.** `featurize` in `preprocess.py`. **Evidence:** raw coordinates AUC 0.517 vs normalised 0.541 (qgroup).

**Professor:** *What if the shoulders are not detected?* — "Pose detection is above 99% of frames; gaps are interpolated over time."

## A6. What cosine distance measures

**Analogy.** Two arrows can point in the same direction even if one is longer. Cosine asks "same direction?", not "same length?".

**Technical idea.** Cosine similarity compares the pattern of a pose vector, ignoring its overall size, so a more expansive signer still matches.

**Equation.** sim(a, b) = a·b / (‖a‖‖b‖); our distance is d = 1 − sim.

**Our code.** `matching.dist_matrix(..., metric="cosine")`. **Evidence:** the largest single gain, AUC 0.541 → 0.570.

**Professor:** *Why does cosine beat Euclidean?* — "Euclidean distance punishes differences in magnitude, for example a signer making bigger movements or standardised features with large values. Cosine only compares the shape of the pattern, which is what matters for the same sign by different people."

## A7. How Dynamic Time Warping (DTW) works

**Analogy.** Two people read the same sentence, one slowly and one fast. DTW lines up their words even though the timing differs, by stretching and squeezing time.

**Technical idea.** DTW builds a table where each cell is the cheapest way to align the first i query frames with the first j sentence frames; the best path through the table is the alignment.

**Equation.** Classic form: C(i, j) = d(qᵢ, sⱼ) + min{C(i−1, j), C(i, j−1), C(i−1, j−1)}.

**Our code.** `matching.subsequence_dtw` (numpy) and `matching_torch.sdtw_pairs` (GPU, identical results, unit-tested).

**Professor:** *Why not just compare frame by frame?* — "Frame-by-frame comparison assumes both signers have exactly the same timing. DTW allows local speed-ups and slow-downs."

## A8. Why subsequence DTW is the right tool here

**Analogy.** Finding a 3-second chorus somewhere inside a 5-minute song: the chorus can start anywhere.

**Technical idea.** Normal DTW forces the whole query to align with the whole sentence. Subsequence DTW gives a **free start** (any sentence frame) and a **free end** (the best value in the last row). Our slope-constrained steps stop one frame from soaking up a long stretch.

**Equation.** C(0, j) = d(q₀, sⱼ); C(i, j) = min{C(i−1, j−1) + Dᵢⱼ, C(i−1, j−2) + ½(Dᵢ,ⱼ₋₁ + Dᵢⱼ), C(i−2, j−1) + Dᵢ₋₁,ⱼ + Dᵢⱼ}; score = minⱼ C(T_q−1, j)/T_q.

**Our code.** Same functions; they also return the matched interval. **Evidence:** with cosine, SDTW is the basis of our best unseen-query method.

**Professor:** *What do the three steps mean?* — "A normal diagonal step; one query frame spread over two sentence frames when the sentence is slower; two query frames squeezed into one when it is faster. The ½ keeps every path's cost at about one unit per query frame."

## A9. What s-normalisation does

**Analogy.** A 70% exam score means more in a hard exam than in an easy one. We compare each score with how that student, and that exam, usually score.

**Technical idea.** Some queries look similar to everything. We compare a pair's distance with the same query's distances to 50 random sentences, and the sentence's distances to 50 random queries, and average the two z-scores.

**Equation.** g = −½[(c − μ_Q)/σ_Q + (c − μ_S)/σ_S].

**Our code.** `scripts/run_baseline.py --norm snorm --cohort 50` (cohorts use unlabelled videos). **Evidence:** AUC 0.570 → 0.582.

**Professor:** *Does the cohort use labels?* — "No, only unlabelled videos. It just measures how 'typical' a score is."

## A10. How exemplar spotting works

**Analogy.** Instead of comparing a news reader with a dictionary photo, you compare them with other news readers who are known to have used the word.

**Technical idea.** For query q, take up to 8 training sentences labelled "contains q" and up to 8 labelled "does not". Never use the target sentence itself, and never clips from the same broadcast. Cut each into 12-frame windows, find each window's best match inside the target (SDTW, normalised against 64 random sentences), then compare similarity to positives against similarity to negatives.

**Equation.** g_ex = mean_{E∈P} sim(E, S) − mean_{E∈N} sim(E, S), with sim(E, S) = max over windows w of −z(w, S).

**Our code.** `src/wpp/exemplar.py`, `scripts/run_exemplar.py` (B3 = final). **Evidence:** pair AUC 0.598, the best single method.

**Professor:** *Isn't using training labels cheating?* — "No. Like a nearest-neighbour classifier, it uses labels of *other* sentences from allowed folds only. An audit reconstructed all 7,535 exemplar sets and found no target label, no dev label and no same-broadcast clip."

## A11. How ECDF fusion combines two scores

**Analogy.** Combining a maths mark out of 100 and a chess rating out of 3,000: first convert both to percentiles ("better than 80% of people"), then average.

**Technical idea.** We convert each method's score to a percentile against the selection-fold scores (an empirical CDF), then take 25% A9 + 75% exemplar. The weight and threshold were chosen on the selection fold only.

**Equation.** g_fused = (1 − w)·F_A(g_A9) + w·F_E(g_ex), w = 0.75, predict 1 if g_fused ≥ 0.558.

**Our code.** `src/wpp/ensemble.py`; calibration in `scripts/final_system.py`. **Evidence:** eligible-pair AUC 0.623 vs 0.610 for exemplars alone (+0.013, 95% CI [0.008, 0.018]).

**Professor:** *Why is the ensemble better?* — "The two scores are almost uncorrelated (r = 0.08): A9 compares the query's movement directly, exemplars compare with other news signers. Combining different evidence ranks pairs more reliably. But the accuracy gain is only 0.8 points and not statistically significant."

## A12. Why we need an A9 fallback

**Analogy.** If you have no reference recordings of a word, you can only compare against the dictionary example itself.

**Technical idea.** Exemplar spotting needs training sentences labelled for the query. For queries never seen in training (5 in validation, 4 in test) or with no positive exemplar, the system uses A9 alone with its own threshold.

**Equation.** ŷ = [g_fused ≥ τ_f] if the query has ≥ 1 positive exemplar, else [g_A9 ≥ τ_A9].

**Our code.** `FinalPolicy.apply` in `ensemble.py`; each prediction records its method. **Evidence:** A9 for unseen queries (qgroup) gives accuracy 0.550; on 155 rare-query dev pairs it is at chance (0.490).

**Professor:** *What happens if the query sign has never been seen before?* — "The fallback A9 compares the query video directly with the sentence. Our qgroup evaluation, where every dev query is unseen, estimates about 55% accuracy. These predictions are the least reliable part of the system."

## A13. Why qgroup and pair evaluation differ

**Analogy.** qgroup is an exam with completely new questions; pair is an exam with familiar topics combined in new ways.

**Technical idea.** qgroup keeps all pairs of a query in one fold, so dev queries are unseen. pair splits individual pairs, so videos recur but pairings are new. That mirrors the official sets, where 99.6% of validation queries appear in training.

**Equation.** Fold = hash(query_id) for qgroup; fold = hash(sentence_id, query_id) for pair.

**Our code.** `src/wpp/splits.py`. **Evidence:** A9 gives 0.550 (qgroup) and 0.544 (pair); exemplars are only possible under pair.

**Professor:** *Can you compare 0.550 with 0.586?* — "No. They answer different questions on different dev sets. We compare methods within a protocol only."

## A14. Why the learned models underperformed

**Analogy.** A student who memorises 64 flashcards perfectly but cannot pass the real exam, because the real questions follow a pattern too subtle to learn from the material available.

**Technical idea.** Our Siamese matcher and multiple-instance (MIL) spotter memorise 64 pairs (95–100%), so the code works. On 18,000 noisy cross-domain pairs the training loss barely moves (0.693 → 0.680): they underfit.

**Equation.** Binary cross-entropy: −[y log p + (1 − y) log(1 − p)]; 0.693 = ln 2 means "no better than a coin".

**Our code.** `src/wpp/model.py`, `scripts/train_model.py`. **Evidence:** L1 0.514, L3 0.529 vs A9 0.582 AUC.

**Professor:** *Why not use a Transformer?* — "Our simpler learned models already underfit, so the bottleneck is not model capacity but weak, noisy input: missing query hands and a large signer and domain gap, with only about 18k labelled pairs. A Transformer trained from scratch would face the same problem. A pretrained sign-language encoder is the more promising direction."

## A15. What our results demonstrate — and what they do not

**Analogy.** A weather forecast that is right 59% of the time is better than a coin, but you would still carry an umbrella.

**Technical idea.** We demonstrate (i) a consistent, statistically clear signal above chance for unseen signs (AUC 0.582, standard error about 0.009), (ii) that in-domain exemplars plus calibrated fusion give the best official-like result (accuracy 0.586), and (iii) a reproducible, leakage-checked pipeline. We do **not** demonstrate a solved task, official leaderboard performance, or generalisation to other sign languages or recording setups.

**Equation.** AUC = P(score of a random positive > score of a random negative).

**Our code / evidence.** `reports/results_table.md`, `reports/FINAL_REPRODUCIBILITY_AUDIT.md`.

**Professor:** *Why is accuracy only around 59%?* — "Three reasons: the query and sentence videos come from very different domains, query hands are often not detected, and the labels seem to come from English text, so a word can be 'present' without a clearly matching sign. And remember, a no-video shortcut in the annotations would give 78%, which is exactly why we refuse to use it: it says nothing about sign recognition."


---

# Part B — Detailed reference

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

## 4.9 Calibrated fusion and the final inference policy

**Problem:** A9 and exemplar spotting see different evidence (their scores are almost uncorrelated, r = 0.08), so combining them might help. But their scores live on different scales: you cannot simply add them.

**Intuition:** convert each score into a *percentile*, i.e. "how high is this score compared with typical scores?", then average the percentiles.

**Maths.** The empirical cumulative distribution function (ECDF) of a reference set R is F(x) = (number of reference scores ≤ x) / |R|, a value between 0 and 1. We use the scores of the **sel** fold as the reference, for each method separately (F_A for A9, F_E for exemplars). The fused score is

g_fused = (1 − w)·F_A(g_A9) + w·F_E(g_ex),

and the pair is predicted present if g_fused ≥ τ_f.

*Example.* A pair's A9 score is higher than 40% of sel scores (F_A = 0.40), and its exemplar score is higher than 80% (F_E = 0.80). With w = 0.75: g = 0.25·0.40 + 0.75·0.80 = 0.70 ≥ 0.558, so we predict present.

**How w and τ_f were chosen.** We tried w ∈ {0, 0.25, 0.5, 0.75, 1} and picked the one with the best ROC-AUC on the **sel** fold (w = 0.75, sel AUC 0.632), then the threshold maximising sel accuracy (τ_f = 0.558). The dev fold was not looked at for these choices. Using a fixed reference (instead of ranking within the test file) means a pair's score never depends on which other pairs are in the batch.

**The policy (fallback).** Exemplar spotting needs positive training exemplars for the query. So:
- if the query has ≥ 1 positive exemplar (after excluding the target and its broadcast) → use the fused score;
- otherwise (for example the 5 validation and 4 test queries never seen in training) → use A9 alone with A9's own threshold.

Each prediction records which path was used. In the code this lives in `src/wpp/ensemble.py` (`ECDF`, `fuse`, `FinalPolicy`), calibrated by `scripts/final_system.py`.

**Strengths:** principled scale matching, no dev leakage, explicit fallback. **Weaknesses:** the fallback path (A9 alone) is weak; the weight was selected from only five candidates on one fold.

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

## 6.8 Confidence intervals with the bootstrap

A difference of 0.008 in accuracy could be luck. The **paired bootstrap** checks this: draw 4,879 pairs *with replacement* from the dev pairs, compute the difference between two methods on that resample, and repeat 1,000 times. The middle 95% of those differences is a 95% confidence interval (CI). If the CI contains 0, the difference is **not statistically significant**. "Paired" means both methods are evaluated on the same resampled pairs, which removes noise caused by easy or hard pairs.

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

## 7.7 The final system: calibrated ensemble with fallback

Earlier we only had an *untuned* rank average (AUC 0.612, no threshold). It has now been replaced by the calibrated fusion of Section 4.9, using **B3**, which is B2 with order-independent exemplar sampling (pair dev acc 0.572, AUC 0.598, practically identical to B2).

**Fair comparison on the same 4,879 dev pairs** that have at least one positive exemplar:

| Method | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| A9p alone | 0.546 | 0.458 | 0.571 |
| Exemplar B3 alone | 0.581 | 0.521 | 0.610 |
| Fused, equal weights (w = 0.5) | 0.575 | 0.444 | 0.619 |
| **Fused, w = 0.75 (selected on sel)** | **0.589** | **0.564** | **0.623** |

![Same-subset comparison](figures/presentation/fig_final_comparison.png)

![Weight selection on the sel fold](figures/presentation/fig_weight_selection.png)

**Did fusion genuinely help?** Paired bootstrap against exemplar spotting alone:
- ROC-AUC +0.013, 95% CI [+0.008, +0.018]: a **real ranking improvement** (the CI excludes 0);
- accuracy +0.008, 95% CI [−0.001, +0.017]: **not significant** (the CI includes 0).

Against A9p alone, both gains are clearly significant (AUC +0.052, accuracy +0.043).

**On all 5,034 pair-dev pairs** (155 of them use the A9 fallback), the final policy has accuracy **0.586**, F1 0.563, precision 0.604 and recall 0.528. **Justified claim:** "the calibrated ensemble is our best official-like system and ranks pairs better than either component." **Unjustified claim:** "the ensemble significantly improves accuracy over exemplar spotting."

## 7.9 Two last improvement attempts (both negative)

1. **Cosine distance inside exemplar windows (B4).** Cosine was the best change for A-series, so we tried it for exemplars. Its selection-fold AUC was lower (0.605 vs 0.613), so we kept Euclidean; dev agreed (0.589 vs 0.598).
2. **Down-weighting hands** (hand weight 0.5 and 0.25), because query hands are often missing. Calibration-fold AUC rose (0.554 → 0.564), but held-out dev did not (0.570 → 0.567). A gain that does not transfer to held-out data is not real, so we did not adopt it.

Reporting such negative results is part of honest research: it shows the final choices were tested, not assumed.

## 7.10 Error analysis

| Situation (pair-dev) | n | Accuracy |
|---|---|---|
| no positive exemplar (A9 fallback) | 155 | 0.490 |
| 1–2 positive exemplars | 411 | 0.494 |
| 3–5 positive exemplars | 462 | 0.541 |
| 6–8 positive exemplars | 4,006 | 0.604 |

More exemplars mean better predictions. Queries whose hands are detected in fewer than 40% of frames have lower ranking quality (AUC 0.593 vs about 0.63–0.65). The system misses positives more often than it raises false alarms (false-negative rate 0.47, false-positive rate 0.35). The fallback rows are the weakest part: on them A9 is at chance level.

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
| `src/wpp/ensemble.py` | ECDF, fusion and the final fallback policy | central (final system) |
| `src/wpp/submission.py` | checks the official CSV format (columns, rows, order, 0/1) | central |
| `src/wpp/metrics.py` | accuracy, F1, ROC-AUC, PR-AUC, threshold search | central |
| `src/wpp/splits.py` | hash-based qgroup / pair folds | central |
| `src/wpp/features_cache.py` | in-memory cache of featurised videos | helper |
| `scripts/extract_features.py` | runs extraction over all unique videos | central |
| `scripts/verify_features.py` | coverage and integrity report | helper |
| `scripts/run_baseline.py` | A-series experiments + val/test predictions | central |
| `scripts/run_exemplar.py` | B-series experiments | central |
| `scripts/train_model.py` | learned models, with leakage assertions | auxiliary |
| `scripts/final_system.py` | chooses the exemplar variant, weight and threshold on sel; evaluates dev once; writes FINAL submissions | central |
| `scripts/predict.py` | inference CLI: single pair or official CSV; `--bundle models/final_system.json` recomputes everything from features | central |
| `scripts/summarize.py`, `make_report_figures.py`, `ensemble_probe.py` | tables, figures, ensemble probe | helpers |
| `tests/test_matching.py`, `tests/test_final.py` | 14 unit tests (alignment, GPU = numpy, metrics, fusion, fallback, exemplar selection, duplicate rows, CSV validation) | helper |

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
final_system.py: A9p scores + B3 exemplar scores ──► ECDF fusion (w = 0.75, chosen on sel) ──► policy ──► FINAL CSVs
                │
                ▼
predict.py --csv test --bundle models/final_system.json ──► sentence_id,query_id,is_present (identical re-run)
```

## 8.3 Component summary cards

| Component | Problem it solves | Evidence it helps | Main limitation |
|---|---|---|---|
| MediaPipe landmarks | raw pixels encode background and clothing | enables all methods; 9,329/9,329 videos | query hands often missed (32%/46%) |
| Shoulder-frame normalisation | camera distance and position | AUC 0.517 → 0.541 | assumes shoulders are detected |
| Idle-frame trimming | resting frames match everything | 0.531 → 0.541 | can cut a sign that starts with low hands |
| Subsequence DTW | unknown position and speed | sliding 0.542 ≈ SDTW 0.541; essential with cosine | assumes comparable frames |
| Cosine distance | scale differences between signers | 0.541 → 0.570 (largest gain) | ignores magnitude information |
| s-norm | some queries match everything | 0.570 → 0.582 | needs 100 extra matches per pair |
| Exemplar spotting | studio-vs-news domain gap | pair 0.598 AUC (best single method) | needs training exemplars of the query |
| Calibrated fusion + policy | combine complementary evidence | AUC +0.013 over exemplar (CI > 0) | accuracy gain not significant; weak fallback |
| Learned models | learn the matching end to end | none: below baselines | underfit at this data scale |

## 8.4 A key code fragment: the SDTW recursion

```python
C[0] = D[0]                                    # free start: any sentence column
for i in range(1, Tq):
    c11 = C[i-1, j-1] + D[i, j]                # diagonal step
    c12 = C[i-1, j-2] + 0.5*(D[i, j-1] + D[i, j])   # sentence slower
    c21 = C[i-2, j-1] + D[i-1, j] + D[i, j]         # sentence faster
    C[i] = min(c11, c12, c21)                  # (vectorised over j in the real code)
end = argmin(C[Tq-1]); score = C[Tq-1, end] / Tq   # free end, length-normalised
```

## 8.5 Verification already done

- Extraction coverage: 9,329/9,329 videos, 0 failures, all features finite.
- The inference CLI re-run reproduces the provisional test submission exactly (1,413 rows, same order, 100% identical labels).
- Leakage assertions in `train_model.py`: no shared pairs between folds; no shared queries under qgroup.
- The final CLI run from scratch (`predict.py --bundle models/final_system.json`) reproduces `submission_val_FINAL.csv` and `submission_test_FINAL.csv` exactly (see `reports/inference_audit.md`).

---

# Chapter 9 — Slide-by-slide presentation preparation

The deck has 13 slides (about 9 minutes, roughly 40 seconds each; slides 6, 7, 9 and 11 deserve about a minute). Full speaker notes are also embedded in each slide of the PPTX.

## Slide 1 — Title

**Say:** "This is WSLP 2026 Task 3, Word/Sign Presence Prediction for Indian Sign Language. Given a short video of one sign and a longer video of a signed sentence, we decide whether the sign appears in the sentence. I'll cover the problem, data, pipeline, algorithms, honest evaluation, the final system and its limitations." **Q:** *Is this an official task?* Yes, the WSLP 2026 shared task, using the organisers' Hugging Face dataset.

## Slide 2 — Problem

**Terms:** coarticulation (signs blend), temporal search. **Say:** "The teal tiles are the query; the orange tiles show where the sign might be inside the sentence. We don't know where, how fast, or how it blends with neighbours. Unlike recognition or translation, we need a search over time." **Q:** *Why not a classifier per word?* 1,410 words with few examples each, and the sign is a small part of the sentence.

## Slide 3 — Dataset

**Say:** "25,432 training pairs, balanced, 40 duplicates; only 1,410 query and 7,857 sentence videos, so labels belong to pairs. Validation and test have 1,413 unlabelled pairs; nearly all their videos are in training, but no pairing is." **Q:** *How do you evaluate without labels?* On held-out training folds (slide 8).

## Slide 4 — Architecture

**Say:** "Videos become 15-fps landmark sequences of 100 numbers per frame. Two scorers, A9 alignment and exemplar spotting, are fused, and a policy falls back to A9 when the query has no training exemplars. Filled or solid boxes are implemented and verified; dashed is future work."

## Slide 5 — Features

**Say:** "MediaPipe gives 33 body and 21 points per hand. We trim idle query frames, interpolate missing hands, centre the body on the shoulders scaled by shoulder width, and describe each hand relative to its wrist: 100 numbers per frame. All 9,329 videos extracted, zero failures." **Q:** *Why not the face?* Stored, not yet used.

## Slide 6 — Temporal matching

**Say:** "Global pooling loses timing; a sliding window tries three speeds; subsequence DTW aligns elastically with a free start and end inside the sentence and slope limits. Cosine compares pose patterns; s-norm judges each score against 50 random partners." **Q:** *Why the ½ in the recurrence?* So slow-sentence steps cost about one unit per query frame.

## Slide 7 — Exemplar spotting

**Say:** "Our main problem is the studio-versus-news gap. So we compare the target sentence with other news sentences labelled for the same query: windows of positive exemplars should match it, negatives should not. We never use the target itself or its broadcast. Pair AUC 0.598, but it needs training exemplars." **Q:** *Is this leakage?* No: it uses labels of *other* sentences, from allowed folds only, like a nearest-neighbour classifier; never the target's own label or its other labels.

## Slide 8 — Evaluation and leakage

**Say:** "Fit, selection and dev folds by stable hashing. qgroup tests unseen signs; pair mirrors the official sets. A no-video artifact reaches 78% accuracy; we exclude it, and it is not our result." **Q:** *Why not use it?* It isn't sign recognition, and it would not generalise.

## Slide 9 — Results

**Chart:** teal = accuracy, orange = ROC-AUC; the axis starts at 0.45. **Say:** "For unseen queries, A9 is best: 55.0% accuracy, AUC 0.582. In the pair setting, on the same 4,879 pairs, the calibrated ensemble beats both components: 58.9% and AUC 0.623; on all 5,034 pairs, 58.6%." **Q:** *Why not compare 0.550 with 0.586?* Different protocols answer different questions.

## Slide 10 — Ablations and learned models

**Say:** "Each component helps; cosine helps most. The learned models memorise 64 pairs but underfit the full data. Two final tweaks, cosine exemplars and hand down-weighting, did not hold up on held-out data, so we did not adopt them."

## Slide 11 — Final method

**Say:** "If the query has positive exemplars, we fuse percentiles: 25% A9, 75% exemplar, with the weight and threshold chosen on the selection fold only. Otherwise we fall back to A9. The ranking gain over exemplars alone is significant (AUC +0.013, CI above zero); the accuracy gain is not. The submissions have 1,413 rows each and a fresh run reproduces them exactly." **Q:** *Why adopt it if accuracy isn't significantly better?* It was chosen without dev and ranks reliably better; accuracy, recall and F1 are higher, precision is slightly lower (0.598 vs 0.605), and we state the uncertainty openly.

## Slide 12 — Limitations

**Say:** "The domain gap; query hands detected in only 32% and 46% of frames; modest accuracy; a weak fallback on rare queries (49% on 155 pairs); no official labels." **Q:** *Biggest next step?* Better query hand landmarks.

## Slide 13 — Conclusion and contributions

**Say:** "Contributions: a leakage-aware audit, full landmark extraction, a GPU SDTW suite with ablations, exemplar spotting with calibrated fusion, and reproducible submissions. WPP is not solved, but the system is honest and reproducible. Thank you."

---

# Chapter 10 — Viva and supervisor questions

The same bank appears in `reports/DEMO_AND_VIVA_GUIDE.md`, together with the tested demo commands.

Answers are written to be spoken. Numbers come from held-out dev folds of the training data, never from official labels.

## A. Problem understanding

**Q1. What problem are you solving?** "Given a short video of one sign and a longer video of a signed sentence, we decide whether the sign appears anywhere in the sentence: a yes/no answer."
**Q2. How is that different from sign recognition?** "Recognition labels a single clip with a word. We must search inside a longer, continuous video, where the sign could be anywhere, at any speed, blended with neighbouring signs."
**Q3. Why not translate videos into English first?** "That's the official baseline's approach, with two T5 models and a substring check. No trained weights are published, our data has no English text to train them, and translation errors would compound. Comparing the movement directly needs no text."
**Q4. Where would this be useful?** "Searching sign-language video archives by example, for instance finding news clips that use a particular sign, without full translation."

## B. Dataset and annotations

**Q5. What does one annotation contain?** "A sentence ID, a query ID and a label saying whether the query sign is in that sentence. The label belongs to the pair, not to either video."
**Q6. Why 25,432 pairs but only 1,410 query videos?** "Each video is reused in many pairs: a query on average in about 18, a sentence in about 3. That's efficient for annotation but makes pairs dependent, which matters for leakage."
**Q7. Do you have validation and test labels?** "No, the organisers hide them. All our metrics come from held-out folds of the labelled training data."
**Q8. Were there data problems?** "40 duplicate training rows with no conflicting labels, removed before splitting, and one exact duplicate row in the test file, which we keep so the submission matches the official order."
**Q9. What did you notice about val/test?** "Almost all their videos also appear in training (99.6% of validation queries), but no pairing repeats. So the official sets test new combinations of familiar videos."

## C. Computer vision and MediaPipe

**Q10. Why MediaPipe?** "It's free, fast on a laptop CPU, gives body and hand landmarks with consistent left and right hands, and the official baseline uses the same family of tools."
**Q11. What exactly does it give you?** "Per frame, 33 body points and 21 points per hand, as positions in the image, plus face points."
**Q12. How well does it work on your data?** "Hands are found in about 92–93% of sentence frames but only 32% and 46% of query frames, because the query videos are wide shots with small hands. That's one of our main limitations."
**Q13. Did you try to fix the hand detection?** "We tested an upper-body crop on 20 query videos; detection only went from 56% to 61% of frames, so we didn't re-extract everything. Better hand detection is our top future-work item."
**Q14. Is the extraction reproducible?** "Scoring from the saved landmarks is exactly reproducible. Re-extracting from raw video gives very close but not bit-identical landmarks, about 1–3 pixels, because MediaPipe tracks across frames."

## D. Feature engineering

**Q15. How does a video become numbers?** "Each frame becomes 100 numbers: 14 for seven body points, 42 for each hand's shape and 2 'hand visible' flags. A video becomes a T-by-100 matrix."
**Q16. Why normalise coordinates?** "Signers stand at different distances and positions. Centring on the shoulders and dividing by shoulder width makes the numbers comparable; it improved AUC from 0.517 to 0.541."
**Q17. Why describe hands relative to the wrist?** "It separates hand shape from hand position. Position is already in the body part of the vector."
**Q18. What is idle-frame trimming?** "Query videos start and end with hands resting, which would match any sentence's resting frames. We keep only frames where a hand is raised; that improved AUC from 0.531 to 0.541."
**Q19. What information do landmarks lose?** "Facial expressions and mouthing, fine finger detail when hands are small, and anything MediaPipe fails to detect."

## E. Temporal matching and DTW

**Q20. Why do you need temporal alignment at all?** "The sign occupies a short, unknown part of the sentence. Averaging the whole video washes it out: global averaging only reaches AUC 0.522."
**Q21. How does DTW work, in one sentence?** "It finds the cheapest way to line up two sequences by stretching or squeezing time, so different signing speeds can still match."
**Q22. What's the difference between DTW and subsequence DTW?** "DTW aligns the whole query with the whole sentence. Subsequence DTW lets the match start and end anywhere in the sentence, which is what we need for a short sign inside a long sentence."
**Q23. What are the slope constraints for?** "They limit warping to between half and double speed, so one frame can't absorb a long stretch of the other video."
**Q24. Why does cosine distance outperform Euclidean?** "Cosine compares the pattern, the direction of the pose vector, and ignores its overall size. Different signers make movements of different sizes, so pattern similarity is more reliable. It gave our largest gain, 0.541 to 0.570."
**Q25. What does s-normalisation do?** "Some queries look similar to everything. We compare each score with how that query and that sentence score against 50 random partners, so we judge whether a match is unusually good. AUC 0.570 to 0.582."
**Q26. What is exemplar spotting?** "Instead of comparing the news sentence with the studio query video, we compare it with other news sentences that training labels say contain, or don't contain, this sign. Same domain, so the comparison is fairer."

## F. Machine learning

**Q27. What learned models did you try?** "A Siamese-style matcher that compares query and sentence through a shared encoder, and a multiple-instance spotter that looks for the best-matching moment in the sentence."
**Q28. Why did they underperform?** "They memorise 64 pairs perfectly, so the code works, but on the full data the loss barely moves from 0.693, which is coin-flip level. The visual signal is weak and noisy across domains, and 18,000 pairs aren't enough to learn it from scratch."
**Q29. Why not use a Transformer?** "Our smaller models already underfit; more capacity doesn't fix weak input. The promising direction is a pretrained sign-language encoder, not a bigger model trained from scratch."
**Q30. What is overfitting vs underfitting?** "Overfitting is memorising training data and failing on new data; underfitting is not even fitting the training data. Ours underfit."

## G. Evaluation and leakage

**Q31. How did you evaluate without official labels?** "We split the labelled training pairs into fit, selection and dev folds using a stable hash, and report dev results."
**Q32. What are qgroup and pair?** "qgroup puts every query in one fold, so dev signs are unseen. pair splits individual pairs, so videos recur in new combinations, like the official sets. They answer different questions, so we never compare numbers across them."
**Q33. How do you know the system isn't exploiting label leakage?** "Three checks. Our scorers use video features only. An audit rebuilt all 7,535 exemplar sets and found no target label, no dev label and no same-broadcast clip. And the number of exemplars alone predicts nothing (AUC about 0.50), while on pairs with full exemplar sets the AUC is still 0.643, so the signal comes from the video."
**Q34. What is the 0.78 shortcut?** "If you ignore the video and count a sentence's other labels in training, you can predict 78% correctly, because of how the annotations were built. It's not sign recognition, so we exclude it and never present it as our result."
**Q35. Were all your choices made without looking at dev?** "The final calibration was, using only the selection fold. Some earlier choices, like cosine plus s-norm and same-source exclusion, were made after seeing dev results, so our dev numbers may be slightly optimistic. We state that in the report."

## H. Experimental results

**Q36. What is your best result?** "For unseen signs, A9 with 55.0% accuracy and AUC 0.582. In the official-like setting, the calibrated ensemble with 58.6% accuracy on all 5,034 dev pairs, and AUC 0.623 on the pairs with exemplars."
**Q37. Why is accuracy only around 59%?** "The query and sentence videos come from very different domains, query hands are often not detected, and the labels likely come from English text, so a word can be 'present' without a clearly visible sign. The task is hard; we don't claim to have solved it."
**Q38. Is 0.582 really better than chance?** "Yes. With 4,239 dev pairs the standard error is about 0.009, so it's roughly nine standard errors above 0.5. But it's a modest effect."
**Q39. Why is the ensemble better?** "A9 and exemplars use different evidence and are almost uncorrelated, so combining them ranks pairs more reliably: AUC up 0.013, with a 95% confidence interval from 0.008 to 0.018. The accuracy gain of 0.8 points is not statistically significant, and precision is slightly lower."
**Q40. How were the ensemble weight and threshold chosen?** "On the selection fold only: five candidate weights, choosing 0.75 by selection-fold AUC, then the threshold that maximised selection-fold accuracy. Dev was evaluated once afterwards."
**Q41. What happens if the query sign has never been seen before?** "There are no training exemplars, so we fall back to A9 alone. Our qgroup results estimate about 55% accuracy there, and lower for rare queries; it's the least reliable part."

## I. Limitations and future work

**Q42. Can you claim the model generalises?** "Only within this dataset: to unseen query signs (qgroup) and to new pairings (pair). We can't claim it generalises to other sign languages, other signers or recording setups, or to the official test labels, which we haven't seen."
**Q43. What are the main limitations?** "The studio-versus-news domain gap, poor query hand detection, modest accuracy, a weak fallback for rare queries, internal evaluation only, and dev partly reused for design choices."
**Q44. What would you do next?** "Improve query hand landmarks, try pretrained sign-language representations to close the domain gap, build a stronger fallback for unseen queries, and evaluate localisation if timing labels become available."
**Q45. What is the actual contribution of this project?** "A reproducible, leakage-checked pipeline for this task: landmark features for all 9,329 videos, a GPU subsequence-DTW matching suite with ablations, an exemplar spotting method with calibrated fusion and an explicit fallback, an honest documentation of a dataset shortcut, and validated submission files that a fresh run reproduces exactly."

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
| ECDF | empirical CDF: share of reference scores below a value (a percentile) |
| Fusion / ensemble | combining two methods' scores into one |
| Fallback | the backup method used when the main one is not applicable |
| Bootstrap CI | confidence interval from resampling the evaluation data |

## 11.2 One-page revision sheet

- **Task:** query sign + sentence video → present (1) or absent (0). Temporal search, cross-signer.
- **Data:** 25,432 train rows (balanced; 40 duplicates → 25,392), 1,410 queries, 7,857 sentences; val/test 1,413 pairs each, **unlabelled**; val/test videos mostly seen in training, pairings new.
- **Features:** MediaPipe Holistic at about 15 fps → trim (queries) → interpolate → shoulder-frame body + wrist-relative hands → **100 numbers per frame**; 9,329/9,329 videos, 0 failures.
- **Methods:** global < sliding ≈ SDTW < SDTW-cosine < **SDTW-cosine + s-norm (A9)**; **exemplar spotting (B2/B3)** under pair; **final: calibrated fusion 0.25·A9 + 0.75·exemplar, with A9 fallback**.
- **Protocols:** qgroup = unseen queries (strict); pair = official-like. Do not compare across them.
- **Results:** A9 qgroup acc 0.550 / AUC 0.582 (n = 4,239); B3 pair acc 0.572 / AUC 0.598; **final system pair: acc 0.586 on all 5,034; acc 0.589 / AUC 0.623 on the 4,879 eligible pairs**; AUC gain over exemplars significant, accuracy gain not.
- **Ablations:** normalisation +0.024, trim +0.010, cosine +0.029, s-norm +0.029 / +0.012 AUC.
- **Learned models:** pass the overfit test, underfit the full data, below the baselines.
- **Never claim:** 0.780 accuracy (dataset artifact, no video).
- **Limitations:** domain gap, query hands detected in 32%/46% of frames, modest accuracy, no official labels.
- **Deliverables:** `outputs/submission_{val,test}_FINAL.csv` (validated; reproduced exactly by the CLI); technical report; this guide; the 13-slide deck.
- **Future:** better query hand landmarks; pretrained sign representations; a stronger fallback for unseen queries.
