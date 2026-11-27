# Demo and Viva Guide — WSLP 2026 Task 3 (Word/Sign Presence Prediction)

Every command below was run in this project's environment (Windows 11, Git Bash, `.venv` with Python 3.13.2) on 10 November 2026. The "expected output" blocks are the actual outputs from those runs.

---

# Part 1 — Live demonstration (about 5 minutes)

## Step 0. Open Git Bash in the project and activate the environment

```bash
cd /c/QuaternaryAnnum/WS-Presence-Prediction/wpp-isl
source .venv/Scripts/activate
which python
```

Expected:
```
/c/QuaternaryAnnum/WS-Presence-Prediction/wpp-isl/.venv/Scripts/python
```

**Say:** "This is the project's own virtual environment with MediaPipe and PyTorch."

## Step 1. Run the unit tests (about 10 seconds)

```bash
python tests/test_matching.py
python tests/test_final.py
```

Expected: 14 lines starting with `ok`, for example:
```
ok test_sdtw_finds_planted_query_and_interval
...
ok test_gpu_sdtw_matches_numpy
ok test_ecdf_monotone_and_bounded
...
ok test_submission_validation_duplicate_rows_and_join_expansion
```

**Say:** "These check the alignment algorithm (it finds a planted sign, and the GPU version equals the numpy version), the metrics, the fusion and fallback logic, exemplar selection (it never uses the target sentence or its broadcast), and the submission format checks."

## Step 2. Predict one query–sentence pair from raw videos (about 18 seconds)

```bash
python scripts/predict.py --bundle models/final_system.json \
  --query data/raw/val/val_query_videos/RDzJd8q6Ze.mp4 \
  --sentence data/raw/val/val_sentence_videos/val_sentence_videos/Lt5GAA6MIuM_clip_26.mp4 \
  --query-id RDzJd8q6Ze 2>/dev/null | grep "^{"
```

Expected (one JSON line):
```
{"is_present": 0, "method": "ensemble", "a9_score": -0.1717..., "exemplar_score": 0.1154..., "n_pos_exemplars": 8, "fused_score": 0.5204...}
```

**Say:** "The system extracts MediaPipe landmarks from both videos, computes the A9 alignment score and the exemplar score from 8 positive training exemplars, fuses them, and predicts 0 (absent). The method field shows that the ensemble path was used."

**Notes for questions.**
- The batch file predicts the same label (0) for this pair. The scores differ slightly (fused 0.555 in batch) because the demo re-extracts landmarks from the video, which is close to, but not bit-identical with, the cached landmarks (pose differences of about 0.004–0.009 of the frame width).
- `2>/dev/null` only hides MediaPipe's log messages.
- **Keep the original file names.** The sentence ID taken from the file name is used to exclude exemplars from the same broadcast. A renamed copy of this clip changed the decision to 1 in our test, because same-broadcast exemplars were no longer excluded. That is exactly why same-source exclusion exists.

## Step 3. Show the fallback for an unseen query (about 18 seconds)

```bash
python scripts/predict.py --bundle models/final_system.json \
  --query data/raw/val/val_query_videos/RDzJd8q6Ze.mp4 \
  --sentence data/raw/val/val_sentence_videos/val_sentence_videos/Lt5GAA6MIuM_clip_26.mp4 2>/dev/null | grep "^{"
```

Expected:
```
{"is_present": 0, "method": "A9_fallback", "a9_score": -0.1717..., "exemplar_score": 0.0, "n_pos_exemplars": 0, "fused_score": null}
```

**Say:** "Without a known query ID, the system has no training exemplars, so it falls back to A9 alone. That is what happens for the 5 validation and 4 test queries that never appear in training."

## Step 4. Batch inference on the whole validation CSV (about 5 minutes)

```bash
python scripts/predict.py --csv val --bundle models/final_system.json \
  --out outputs/demo_submission_val.csv 2>/dev/null | grep wrote
cmp outputs/demo_submission_val.csv outputs/submission_val_FINAL.csv && echo IDENTICAL
```

Expected:
```
wrote outputs\demo_submission_val.csv rows=1413 pos_rate=0.418 methods={'ensemble': 1388, 'A9_fallback': 25}
IDENTICAL
```

**Say:** "This recomputes every score from the cached landmarks and the saved model bundle, and reproduces our submitted validation file byte-for-byte."

*(If time is short, skip this step and show Step 6; the identical re-run is documented in the audit.)*

## Step 5. Inspect the predictions

```bash
head -4 outputs/submission_val_FINAL.csv
python -c "import pandas as pd; s=pd.read_csv('outputs/submission_val_FINAL.csv'); print(len(s), 'rows;', s.is_present.value_counts().to_dict())"
python -c "import pandas as pd; d=pd.read_csv('outputs/predictions/F1_final_system_val.csv'); print(d.method.value_counts().to_dict())"
```

Expected:
```
sentence_id,query_id,is_present
Lt5GAA6MIuM_clip_26,RDzJd8q6Ze,0
g4GfKC7z-2M_clip_3,dcELnU8MqZ,1
_kqmrJJkawM_clip_5,IICUpwCQT6,1
1413 rows; {0: 822, 1: 591}
{'ensemble': 1388, 'A9_fallback': 25}
```

**Say:** "The submission has exactly the official three columns and 1,413 rows in the original order. The detailed file records which method made each prediction."

## Step 6. Show the inference and reproducibility audits

```bash
cat reports/inference_audit.md
head -40 reports/FINAL_REPRODUCIBILITY_AUDIT.md
```

**Say:** "The audit checks row counts, order, binary labels, the preserved duplicate test row, missing scores, and that a fresh run reproduces the files exactly. The reproducibility audit also recomputes every reported metric from saved predictions."

---

# Part 2 — Professor question bank (45 questions)

Answers are written to be spoken. Numbers come from held-out dev folds of the training data, never from official labels.

## A. Problem understanding

1. **What problem are you solving?** "Given a short video of one sign and a longer video of a signed sentence, we decide whether the sign appears anywhere in the sentence: a yes/no answer."
2. **How is that different from sign recognition?** "Recognition labels a single clip with a word. We must search inside a longer, continuous video, where the sign could be anywhere, at any speed, blended with neighbouring signs."
3. **Why not translate videos into English first?** "That's the official baseline's approach, with two T5 models and a substring check. No trained weights are published, our data has no English text to train them, and translation errors would compound. Comparing the movement directly needs no text."
4. **Where would this be useful?** "Searching sign-language video archives by example, for instance finding news clips that use a particular sign, without full translation."

## B. Dataset and annotations

5. **What does one annotation contain?** "A sentence ID, a query ID and a label saying whether the query sign is in that sentence. The label belongs to the pair, not to either video."
6. **Why 25,432 pairs but only 1,410 query videos?** "Each video is reused in many pairs: a query on average in about 18, a sentence in about 3. That's efficient for annotation but makes pairs dependent, which matters for leakage."
7. **Do you have validation and test labels?** "No, the organisers hide them. All our metrics come from held-out folds of the labelled training data."
8. **Were there data problems?** "40 duplicate training rows with no conflicting labels, removed before splitting, and one exact duplicate row in the test file, which we keep so the submission matches the official order."
9. **What did you notice about val/test?** "Almost all their videos also appear in training (99.6% of validation queries), but no pairing repeats. So the official sets test new combinations of familiar videos."

## C. Computer vision and MediaPipe

10. **Why MediaPipe?** "It's free, fast on a laptop CPU, gives body and hand landmarks with consistent left and right hands, and the official baseline uses the same family of tools."
11. **What exactly does it give you?** "Per frame, 33 body points and 21 points per hand, as positions in the image, plus face points."
12. **How well does it work on your data?** "Hands are found in about 92–93% of sentence frames but only 32% and 46% of query frames, because the query videos are wide shots with small hands. That's one of our main limitations."
13. **Did you try to fix the hand detection?** "We tested an upper-body crop on 20 query videos; detection only went from 56% to 61% of frames, so we didn't re-extract everything. Better hand detection is our top future-work item."
14. **Is the extraction reproducible?** "Scoring from the saved landmarks is exactly reproducible. Re-extracting from raw video gives very close but not bit-identical landmarks, about 1–3 pixels, because MediaPipe tracks across frames."

## D. Feature engineering

15. **How does a video become numbers?** "Each frame becomes 100 numbers: 14 for seven body points, 42 for each hand's shape and 2 'hand visible' flags. A video becomes a T-by-100 matrix."
16. **Why normalise coordinates?** "Signers stand at different distances and positions. Centring on the shoulders and dividing by shoulder width makes the numbers comparable; it improved AUC from 0.517 to 0.541."
17. **Why describe hands relative to the wrist?** "It separates hand shape from hand position. Position is already in the body part of the vector."
18. **What is idle-frame trimming?** "Query videos start and end with hands resting, which would match any sentence's resting frames. We keep only frames where a hand is raised; that improved AUC from 0.531 to 0.541."
19. **What information do landmarks lose?** "Facial expressions and mouthing, fine finger detail when hands are small, and anything MediaPipe fails to detect."

## E. Temporal matching and DTW

20. **Why do you need temporal alignment at all?** "The sign occupies a short, unknown part of the sentence. Averaging the whole video washes it out: global averaging only reaches AUC 0.522."
21. **How does DTW work, in one sentence?** "It finds the cheapest way to line up two sequences by stretching or squeezing time, so different signing speeds can still match."
22. **What's the difference between DTW and subsequence DTW?** "DTW aligns the whole query with the whole sentence. Subsequence DTW lets the match start and end anywhere in the sentence, which is what we need for a short sign inside a long sentence."
23. **What are the slope constraints for?** "They limit warping to between half and double speed, so one frame can't absorb a long stretch of the other video."
24. **Why does cosine distance outperform Euclidean?** "Cosine compares the pattern, the direction of the pose vector, and ignores its overall size. Different signers make movements of different sizes, so pattern similarity is more reliable. It gave our largest gain, 0.541 to 0.570."
25. **What does s-normalisation do?** "Some queries look similar to everything. We compare each score with how that query and that sentence score against 50 random partners, so we judge whether a match is unusually good. AUC 0.570 to 0.582."
26. **What is exemplar spotting?** "Instead of comparing the news sentence with the studio query video, we compare it with other news sentences that training labels say contain, or don't contain, this sign. Same domain, so the comparison is fairer."

## F. Machine learning

27. **What learned models did you try?** "A Siamese-style matcher that compares query and sentence through a shared encoder, and a multiple-instance spotter that looks for the best-matching moment in the sentence."
28. **Why did they underperform?** "They memorise 64 pairs perfectly, so the code works, but on the full data the loss barely moves from 0.693, which is coin-flip level. The visual signal is weak and noisy across domains, and 18,000 pairs aren't enough to learn it from scratch."
29. **Why not use a Transformer?** "Our smaller models already underfit; more capacity doesn't fix weak input. The promising direction is a pretrained sign-language encoder, not a bigger model trained from scratch."
30. **What is overfitting vs underfitting?** "Overfitting is memorising training data and failing on new data; underfitting is not even fitting the training data. Ours underfit."

## G. Evaluation and leakage

31. **How did you evaluate without official labels?** "We split the labelled training pairs into fit, selection and dev folds using a stable hash, and report dev results."
32. **What are qgroup and pair?** "qgroup puts every query in one fold, so dev signs are unseen. pair splits individual pairs, so videos recur in new combinations, like the official sets. They answer different questions, so we never compare numbers across them."
33. **How do you know the system isn't exploiting label leakage?** "Three checks. Our scorers use video features only. An audit rebuilt all 7,535 exemplar sets and found no target label, no dev label and no same-broadcast clip. And the number of exemplars alone predicts nothing (AUC about 0.50), while on pairs with full exemplar sets the AUC is still 0.643, so the signal comes from the video."
34. **What is the 0.78 shortcut?** "If you ignore the video and count a sentence's other labels in training, you can predict 78% correctly, because of how the annotations were built. It's not sign recognition, so we exclude it and never present it as our result."
35. **Were all your choices made without looking at dev?** "The final calibration was, using only the selection fold. Some earlier choices, like cosine plus s-norm and same-source exclusion, were made after seeing dev results, so our dev numbers may be slightly optimistic. We state that in the report."

## H. Experimental results

36. **What is your best result?** "For unseen signs, A9 with 55.0% accuracy and AUC 0.582. In the official-like setting, the calibrated ensemble with 58.6% accuracy on all 5,034 dev pairs, and AUC 0.623 on the pairs with exemplars."
37. **Why is accuracy only around 59%?** "The query and sentence videos come from very different domains, query hands are often not detected, and the labels likely come from English text, so a word can be 'present' without a clearly visible sign. The task is hard; we don't claim to have solved it."
38. **Is 0.582 really better than chance?** "Yes. With 4,239 dev pairs the standard error is about 0.009, so it's roughly nine standard errors above 0.5. But it's a modest effect."
39. **Why is the ensemble better?** "A9 and exemplars use different evidence and are almost uncorrelated, so combining them ranks pairs more reliably: AUC up 0.013, with a 95% confidence interval from 0.008 to 0.018. The accuracy gain of 0.8 points is not statistically significant, and precision is slightly lower."
40. **How were the ensemble weight and threshold chosen?** "On the selection fold only: five candidate weights, choosing 0.75 by selection-fold AUC, then the threshold that maximised selection-fold accuracy. Dev was evaluated once afterwards."
41. **What happens if the query sign has never been seen before?** "There are no training exemplars, so we fall back to A9 alone. Our qgroup results estimate about 55% accuracy there, and lower for rare queries; it's the least reliable part."

## I. Limitations and future work

42. **Can you claim the model generalises?** "Only within this dataset: to unseen query signs (qgroup) and to new pairings (pair). We can't claim it generalises to other sign languages, other signers or recording setups, or to the official test labels, which we haven't seen."
43. **What are the main limitations?** "The studio-versus-news domain gap, poor query hand detection, modest accuracy, a weak fallback for rare queries, internal evaluation only, and dev partly reused for design choices."
44. **What would you do next?** "Improve query hand landmarks, try pretrained sign-language representations to close the domain gap, build a stronger fallback for unseen queries, and evaluate localisation if timing labels become available."
45. **What is the actual contribution of this project?** "A reproducible, leakage-checked pipeline for this task: landmark features for all 9,329 videos, a GPU subsequence-DTW matching suite with ablations, an exemplar spotting method with calibrated fusion and an explicit fallback, an honest documentation of a dataset shortcut, and validated submission files that a fresh run reproduces exactly."
