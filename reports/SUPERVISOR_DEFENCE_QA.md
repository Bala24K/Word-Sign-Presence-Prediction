# Defence Q&A: questions a critical examiner may ask

Prepared on 22 November 2026, for a reviewer who will probe details and look for overclaims.

**Rules for every answer:**
- Give the number.
- Give the file the number comes from.
- Say plainly what was **not** tested.

An honest "we did not test that; here is what we did test" is safer than a confident guess. Every answer below was checked against the code or a result file. The main report is `reports/WPP_ISL_PROJECT_REPORT_v1.0_2026-11-22.md`; section numbers refer to it.

## A. Task and claims

**1. What exactly do you predict?** For each (sentence, query) pair, whether the query's sign occurs in the sentence: 0 or 1. There is one row per pair in the official CSV, and we output `is_present`.

**2. What is your headline result, precisely?** In 5-fold out-of-fold validation on the 25,392 labelled training pairs, the **2-seed** candidate has accuracy 0.715, macro-F1 0.715 and AUC 0.803 (`reports/cv/cv_summary.json`). It is internal, not official. The 4-seed system was measured on fold 0 only: 0.719 / 0.807.
- *Trap:* "So the submission scores 0.715?" → "No. The submission uses 4 seeds; 0.715 is the 2-seed 5-fold figure. No official score exists."

**3. Why not report test accuracy?** The val/test labels are not released to us, and the portal appears closed. We never had them, and nothing was tuned on val/test.

**4. Is 0.715 good?** It is +12.3 accuracy points over our earlier training-free system (0.591), 95% CI [9.3, 15.5] when resampling by query. We cannot compare it with other teams' official numbers, because those are on a different, labelled test set.

**5. What is the 0.780 people mention?** An annotation shortcut: the labels appear to be derived from text, and text alignment alone reaches 0.780. We documented it and **never used** it. It is not a result.

## B. Data and leakage

**6. How are the folds made?** md5 hash of the pair key with a fixed salt: 20% dev, 10% sel, 70% fit (`wpp.splits.assign_folds`). It is deterministic and independent of row order (tested in `test_order_independent`).

**7. The same videos appear in training and dev. Isn't that leakage?** The *pairs* are disjoint (asserted in `train_contrastive.py`); the *videos* recur. This mirrors the official split: 99.6% of val/test queries appear in train. We also report harder protocols:
- unseen signs: 0.611 accuracy (single model, 30 epochs);
- held-out broadcasts: 0.669.

**8. Where could leakage enter, and how is each point closed?**
- Thresholds, fusion weights and the checkpoint epoch are chosen on sel only.
- Standardisation uses fit sentences only.
- The MIL-NCE known-positive mask uses fit labels only.
- Exemplars exclude the target sentence and every clip of its broadcast (unit-tested).
- There are no val/test labels.

**9. Your stacking experiment gained +1.6 points. Why reject it?** Video-level features let it memorise recurring videos' labels. Its gain fell to +0.4 on fully video-disjoint folds, so it was a shortcut, not skill.

**10. Duplicates?** 40 duplicate training rows, none with conflicting labels, removed before any split (`load_split`).

## C. MediaPipe and features

**11. Which MediaPipe API?** The Tasks API `HolisticLandmarker` in `RunningMode.VIDEO`, model file `models/mediapipe/holistic_landmarker.task` (`src/wpp/extract.py`).

**12. What does VIDEO mode change?** Landmarks are tracked from frame to frame, which needs strictly increasing timestamps. As a result, re-extracting a video is close to the cache but not bit-identical. Measured: 10–14 of 622 decisions change (report §10).

**13. Why 15 fps?** Queries are about 25 fps and sentences about 30 fps. Sampling both to about 15 fps gives one frame the same duration in both and halves computation. **It was not ablated.**

**14. What are x, y, z and visibility?**
- x, y: positions as fractions of image width and height.
- z: MediaPipe's depth *estimate* (pose: relative to the hips; hands: relative to the wrist).
- Visibility: the model's confidence that a pose point is visible.

We store all of them and use x, y.

**15. Why did you discard z?** A single camera cannot measure depth, so z is a guess. We measured it:
- its frame-to-frame jitter relative to its movement is about 2× that of x/y (hands 0.68 vs 0.37/0.34; body 0.30 vs 0.14);
- for the shoulders it is about 5×.

In a controlled training test, adding all z lowered dev AUC by 0.022 [−0.040, −0.006] (`reports/z_experiment/`).
- *Honest limit:* that test was quick (15 epochs, one seed). The hand-z result is "no gain", not "proven harmful".

**16. Why 100 features?** 7 body points × 2 + 21 left-hand points × 2 + 21 right-hand points × 2 + 2 detection flags = 14 + 42 + 42 + 2. MediaPipe does not produce these 100 numbers; `featurize` does.

**17. "42 per hand" — you invented extra points?** No. It is MediaPipe's 21 points, each with x and y.

**18. Why only 7 of the 33 body points?** Nose, shoulders, elbows and wrists carry the arm and head position. Hips, legs and feet are outside the frame or barely visible in these videos (Figure 3a: visibility at most 0.04 for the legs). The hands come from the dedicated hand model, at full detail.

**19. Why measure hands from the wrist?** So the 42 numbers describe hand *shape*, independent of where the hand is. Position comes from the body wrists (columns 10–13).
- *Trap:* "Then two columns are always zero?" → "Yes, the wrist's own two. They are kept for a simple 21 × 2 layout; after standardisation they carry nothing, and the model ignores them."

**20. Why divide by the *median* shoulder width rather than each frame's?** One scale per video removes signer size and camera distance without injecting frame-to-frame jitter of the shoulder estimate into every coordinate. This is a design choice; it was not ablated.

**21. What happens when a hand is missing?** In storage it is NaN. In the features it is linearly interpolated from neighbouring detected frames, and its flag is set to 0, so the model knows the value is filled in. A hand never detected in the whole video becomes zeros with flag 0.

**22. Doesn't interpolation invent data?** It fills short gaps with a straight line between real detections and marks those frames with the flag. The alternatives (zeros or dropping frames) would create artificial jumps. Not ablated.

**23. Why are query hands detected so rarely (32% / 46%)?** Those figures include the rest frames, when the hands are lowered out of view. During signing, at least one hand is detected in 81% of frames. The remaining failures are motion blur and hands seen edge-on (report Figure 15). Cropping or upscaling does not help (§10; 80-video study).

**24. What does "cropped query" mean in your system?** Temporal idle-frame trimming, not a spatial crop. The full frame is always used.

**25. Why the 1.6 shoulder-width threshold?** It is a heuristic: "hand raised above roughly mid-torso". The number itself **was not tuned**. The evidence that the trimming step helps:
- an early AUC gain from 0.531 to 0.541 with the training-free system;
- the controlled test: removing trimming changes 53 of 622 decisions and lowers AUC by about 0.012.

**26. Why not trim sentences too?** The sign can be anywhere in a sentence, and sentence rest frames are rare and short. Trimming is meant for dictionary videos, which always start and end at rest.

## D. Model

**27. Did you write the Transformer?** No. It is PyTorch's `nn.TransformerEncoder` (4 pre-norm layers, 8 heads, feed-forward 1024), trained from scratch. Our code is the composition around it:
- stem, temporal convolution, positional and domain embeddings;
- attention pooling, normalisation, the matching head and MIL-NCE.

**28. Four models or four layers?** Both, and they are different. There are 4 separately trained models (seeds 0–3), averaged at inference. Each one has a 4-layer encoder.

**29. Why one shared encoder for query and sentence?** Both must land in the same embedding space for cosine similarity to be meaningful. A domain embedding (0 = sentence, 1 = query) lets the shared weights adapt to studio vs. news video.

**30. Why the temporal convolution before attention?** It gives each frame cheap local motion context (±2 frames) before global attention. It was not ablated.

**31. Why learned positional embeddings and not sinusoidal ones?** Learned embeddings are a standard choice; inputs are capped at 192 frames, well under the 512 available. It was not compared with sinusoidal.

**32. What is the similarity matrix?** A = z_s z_qᵀ: the cosine similarity of every sentence frame with every query frame, in the *learned* space. A bright vertical band means a sentence segment resembling the query. It is not a landmark heatmap.

**33. Why is the softmax over query frames?** For each sentence frame it asks which part of the sign that frame looks like. The weighted similarity gives a per-sentence-frame trace that is high where the sign is matched.

**34. Why window sizes 1, 5, 9, 17, 33?** A sign can last from a few frames to about 2 s at 15 fps. Several windows let the head see the best-matching stretch at several durations. They were not tuned.

**35. Your deployed score is σ, not the classifier. Why train the head?** σ was **selected on sel**: for P1b s0, sel AUC is 0.764 for the head vs 0.791 for σ with mirror views. The head's BCE loss still trains the encoder, and its sel AUC picks the checkpoint.

**36. Why the "handedness" max of two mirror averages?** A signer may use the other dominant hand. The first average compares the videos as recorded and fully mirrored. The second compares them with one side mirrored (handedness swapped). Taking the larger lets either orientation count.

**37. Parameters?** 3,952,643 per model. A 12.1 M model was worse (dev AUC 0.694 vs 0.782).

## E. Training and loss

**38. Why did BCE alone fail?** Measured: dev AUC 0.501 after 30 epochs, against 0.756 with MIL-NCE, everything else equal. Our explanation (a hypothesis): one yes/no label per long sentence never says which frames matter, while MIL-NCE gives a frame-level target.

**39. Explain MIL-NCE in your code.**
1. Only the positive pairs of a batch are used.
2. σ_ij is the best match of sentence i against query j.
3. Same-sign and known-positive off-diagonal cells are masked.
4. The logits are divided by τ = 0.07.
5. Cross-entropy with the diagonal as target, averaged in both directions.

If fewer than 2 positives are in the batch, the loss is 0.

**40. Why mask known positives?** Two different query IDs can be the same or a near-identical sign, and a sentence can contain both. Without the mask, the loss would push apart true matches; report Figure 9 shows a real case.

**41. Why τ = 0.07 and weight 0.3?** 0.07 is the common InfoNCE value; 0.3 is the script default. Only 0.3 and 0 (ablation) were ever run. **Neither was tuned**, so we do not claim they are optimal.

**42. Optimiser and schedule?** AdamW (3e-4, weight decay 0.02), 5% warm-up, cosine decay, gradient clipping 1.0, bf16, EMA 0.999 (the EMA copy is saved), batch 32, 40 epochs. About 37 minutes per model on an RTX 4060.

**43. Did early stopping change anything?** No validated run stopped early; all ran 40 epochs.

**44. Augmentation?** Training only: query speed 0.8–1.25×, sentence 0.9–1.1×, mirror with p = 0.5, small noise, one query hand blanked with p = 0.1.

## F. Inference, ensemble, threshold

**45. How are the 4 seeds combined?** Each model's score is z-scored with its own sel mean and standard deviation, then averaged, so a pair's score never depends on which other pairs are scored.

**46. What is the exemplar component?** It finds the query's sign in up to 8 positive and 8 negative *training* sentences and compares the target sentence with those news-domain instances. It is weighted 0.25, chosen on sel, and identical in all 5 folds.

**47. How is the threshold set?**
- **4-seed candidate:** the percentile threshold that maximises sel accuracy (0.4780).
- **All-data candidate:** no labelled data is left, so the threshold matches the 4-seed file's predicted positive rate per split (val 0.43676, test 0.43870).

**48. Is the all-data candidate better?** "Same recipe, more data; not measurable internally." More data helped before (+0.017 AUC from 70% → 80%), but we cannot show it for this file.

## G. Preprocessing study

**49. Did you prove your preprocessing is best?** No. On 60 queries (622 pairs), no alternative beat it beyond the noise floor; that is all we claim. Removing trimming was the only clear negative change (53 flips, about −0.012 AUC).

**50. Fast 1.25× had +1.3 accuracy with a CI above zero. Why not adopt it?**
- AUC did not change.
- The re-extraction control alone gives +1.0.
- It is one of seven comparisons without correction.
- The earlier full-dev speed test found ±0.001.

It deserves a check on full dev, not adoption.

**51. Isn't a transformed query unfair to models trained on the original?** Yes: those inputs are out-of-distribution. A drop may mean "unfamiliar" rather than "worse". We say this explicitly; retraining per variant is the next step, starting with no trimming.

**52. Why did the crop do nothing?** The box that keeps elbows, wrists and lowered hands is the full frame in 59 of 60 videos. The signer already fills the 300 × 300 frame.

**53. Why 60 videos?** It is a cheap, stratified, reproducible sample: 360 extractions in 225 s. It is not a benchmark, and we do not generalise from it.

## H. Limitations to state before you are asked

1. Internal evaluation only; no official score.
2. Unseen signs (0.611) are much harder than the pair protocol.
3. No timing labels, so "where the sign is" is an explanation aid only.
4. A re-implementation of a published idea [19], not a reproduction.
5. Several settings were never tuned: τ, the loss weight, window sizes, 15 fps, 1.6.

## Never say

- "Test accuracy 0.715" → "5-fold out-of-fold accuracy on the labelled training data".
- "The 4-seed system has 0.715" → that was 2 seeds; 4 seeds: 0.719 on fold 0.
- "We proved the preprocessing is optimal" → "no tested alternative beat it beyond noise; trimming helps".
- "z is useless" → "noisier than x/y; adding it did not help in a quick controlled test".
- "We reproduced the paper" → "we implemented its central idea ourselves".
- "The model localises the sign" → "σ's maximum is where it matches best; not verified without timing labels".
