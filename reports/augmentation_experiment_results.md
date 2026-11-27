# Augmentation experiments: zoom, shear and side crop

_Date: 2026-11-10. Plan: `reports/augmentation_research_plan.md`. Raw results: `reports/augmentation/` and `reports/experiments/AUG_L3_*`. All numbers come from held-out folds of the labelled training data (no official labels exist). The final system and both submission files were **not changed** (MD5 checked after the experiments)._

## Bottom line

**None of the three augmentations should be retained.** No configuration improved the selection fold (sel) beyond noise in either system, and by the rule fixed before the experiments (choose on sel, read dev once), the decision is "no augmentation".

1. **Zoom is already built into our features.** Our normalisation divides by shoulder width and hand size and centres on the shoulders and wrist, so a zoom cancels **exactly**. This is proved, unit-tested, and confirmed on real videos (for 84% of sentence videos the features are bit-for-bit unchanged). The only thing a landmark-space zoom can do is push hands out of the frame.
2. **On real video frames (approach A), the augmentations make MediaPipe worse, not better.** On query videos, hand detection drops by 3.3–3.8 points for zoom and crop and by 13.3 points for all three combined. Shear is neutral. None of them helps with our main problem, missed query hands.
3. **The learned MIL spotter cannot benefit.** It underfits: every run, augmented or not, selected its first epoch, and AUC on the training data is no higher than on dev (about 0.52). Augmentation reduces overfitting, which is not the problem here. All 16 runs lie within the seed-to-seed spread.
4. **Training-free A9 with test-time augmentation:** sel AUC changed by at most +0.002 (95% CIs all include 0). On dev, configurations containing zoom gained +0.004 to +0.007 AUC. A control run shows this comes **entirely from zoom deleting query hands near the frame edge**, not from scale robustness, and it was not visible on sel. It is reported as an exploratory observation, not adopted.

## 1. What was tested

| Experiment | System | Where augmentation enters | Configurations | Seeds | Selection / report |
|---|---|---|---|---|---|
| E1 | Learned MIL spotter (exact setup of `L3_mil_q`, qgroup, 768,781 parameters) | Training samples (fit fold), on raw landmarks before featurisation, p = 0.5 each; existing time scaling, mirroring and noise kept | 8 | 0, 1 | early stopping and threshold on sel; dev once per run |
| E2 | Training-free A9 (SDTW + cosine + s-norm, qgroup) | Test time: original query + 3 augmented copies, s-normalised scores averaged | 8 | 0, 1 | sel AUC; threshold on sel; dev once |
| E3 | MediaPipe on warped frames (approach A) | Frames before landmark detection | 6 variants | n/a | 40 query + 40 sentence training videos |
| E4 | Landmark-space audit | Raw landmarks | 4 | n/a | 300 query + 300 sentence videos |

Parameter ranges were fixed before any run and never tuned: zoom 1.0–1.3× (signer-centred, ±0.05 jitter); horizontal shear |k| ≤ 0.2 (about 11°); side crop ≤ 15% of the width, resized back, never cutting past the signer's body and hands (2nd-percentile protection).

**Sanity checks.** The E1 baseline re-run reproduces the stored `L3_mil_q` result exactly (dev accuracy 0.5343, AUC 0.5289). The E2 baseline reproduces A9 exactly (dev AUC 0.5819, accuracy 0.5501).

## 2. E3: what really happens on video frames (approach A)

Hand-detection rate (share of frames), MediaPipe re-run on warped frames; the "orig" row uses the same fresh-landmarker procedure:

| Variant | Query left | Query right | Sentence left | Sentence right | Query videos worse / better (paired, > 1 point) |
|---|---|---|---|---|---|
| original | 0.321 | 0.410 | 0.929 | 0.897 | — |
| zoom 1.3× | 0.292 | 0.362 | 0.921 | 0.893 | 24 / 5 |
| shear 0.2 | 0.318 | 0.413 | 0.906 | 0.904 | 13 / 18 |
| crop left 15% | 0.310 | 0.355 | 0.926 | 0.872 | 26 / 4 |
| crop right 15% | 0.276 | 0.382 | 0.888 | 0.883 | 28 / 2 |
| all three | 0.246 | 0.218 | 0.895 | 0.822 | 36 / 2 |

- **No augmentation improves query hand detection**, the main weakness of the project. Zoom around the shoulders cuts off low or wide hands; crops remove hands near the edge.
- **Is the landmark-space version equivalent?** Geometrically, mostly yes: simulated detection rates are close to the real ones (for example zoom, query left 0.271 simulated vs 0.292 real). Hand landmark positions agree to a median of 0.002–0.010 of the frame width. At the feature level, however, the real re-detection differs from the simulation by more than the transform itself (query mean absolute feature difference 0.13–0.21, vs 0.035–0.09 for the simulated change). Re-running MediaPipe on the *unchanged* video already changes features by 0.049 (tracking noise, audit finding F6). So landmark-space augmentation reproduces the geometry but not MediaPipe's detection behaviour.

![Original and augmented frames with re-detected landmarks](augmentation/fig_augmentation_examples.png)

## 3. E4: landmark-space audit (training parameters, applied with p = 1)

| Augmentation | Videos | Features unchanged | Mean abs. feature change | Hand detections lost |
|---|---|---|---|---|
| zoom | query | 27% | 0.023 | 10.3% |
| zoom | sentence | **84%** | 0.002 | 0.4% |
| shear | query / sentence | 0% / 0% | 0.040 / 0.037 | 3.0% / 0.1% |
| crop | query / sentence | 1% / 0% | 0.028 / 0.024 | 2.9% / 0.2% |
| all three | query / sentence | 0% / 0% | 0.049 / 0.053 | 10.0% / 0.6% |

Zoom changes a video's features **only** when it pushes landmarks out of the frame. Query videos are wide shots with low hands, so this happens often there.

## 4. E1: learned MIL spotter (training augmentation)

Mean of 2 seeds (dev n = 4,239 pairs, qgroup = unseen query signs):

| Config | sel AUC | dev acc | dev P | dev R | dev F1 | dev ROC-AUC | dev PR-AUC | fit AUC (train) |
|---|---|---|---|---|---|---|---|---|
| **none** | **0.517** | 0.519 | 0.521 | 0.613 | 0.563 | 0.518 | 0.525 | 0.518 |
| zoom | 0.511 | 0.516 | 0.515 | 0.717 | 0.597 | 0.522 | 0.520 | 0.516 |
| shear | 0.511 | 0.512 | 0.516 | 0.594 | 0.552 | 0.520 | 0.524 | 0.518 |
| crop | 0.507 | 0.519 | 0.517 | 0.779 | 0.615 | 0.524 | 0.522 | 0.514 |
| zoom + shear | 0.511 | 0.518 | 0.529 | 0.454 | 0.481 | 0.524 | 0.523 | 0.519 |
| zoom + crop | 0.514 | 0.518 | 0.517 | 0.728 | 0.598 | 0.524 | 0.519 | 0.517 |
| shear + crop | 0.513 | 0.516 | 0.513 | 0.814 | 0.628 | 0.525 | 0.522 | 0.519 |
| all three | 0.516 | 0.518 | 0.524 | 0.520 | 0.522 | 0.525 | 0.522 | 0.514 |

- **Selection on sel picks "none".** Dev AUC differences (≤ 0.007) are smaller than the seed effect on the baseline alone (0.529 vs 0.508). F1 and recall swing widely because the threshold is chosen on a nearly flat score; they mean little here.
- **Why augmentation cannot help:** in all 16 runs the best sel epoch was **epoch 0**, training loss stayed at 0.687–0.690 (chance = 0.693), and AUC on unaugmented training pairs (0.51–0.53) equals dev. There is no train–dev gap to close. Augmentation adds variety to stop a model memorising its training data; this model cannot even fit it.
- Only 0.2–0.9% of hand detections were lost inside the augmented training draws (crop protection worked).

Full table: `reports/augmentation/learned_summary.csv`.

## 5. E2: training-free A9 with test-time augmentation

Mean of 2 seeds (sel n = 2,858; dev n = 4,239; qgroup):

| Config | sel AUC | dev acc | dev P | dev R | dev F1 | dev ROC-AUC | dev PR-AUC | query hand detections lost per copy |
|---|---|---|---|---|---|---|---|---|
| none (= A9) | 0.5513 | 0.550 | 0.575 | 0.424 | 0.488 | 0.5819 | 0.577 | 0% |
| zoom | 0.5528 | 0.558 | 0.603 | 0.373 | 0.461 | 0.5877 | 0.586 | 10.1% |
| shear | 0.5525 | 0.549 | 0.574 | 0.421 | 0.485 | 0.5829 | 0.578 | 3.0% |
| crop | 0.5511 | 0.550 | 0.591 | 0.356 | 0.445 | 0.5818 | 0.577 | 3.0% |
| zoom + shear | **0.5534** | 0.557 | 0.594 | 0.391 | 0.472 | 0.5862 | 0.586 | 10.4% |
| zoom + crop | 0.5510 | 0.559 | 0.602 | 0.376 | 0.463 | 0.5868 | 0.585 | 10.0% |
| shear + crop | 0.5515 | 0.553 | 0.597 | 0.359 | 0.448 | 0.5823 | 0.577 | 3.1% |
| all three | 0.5506 | 0.558 | 0.614 | 0.343 | 0.439 | 0.5859 | 0.584 | 9.9% |

Paired bootstrap (1,000 resamples; by pair and by whole query, `reports/augmentation/tta_bootstrap.json`):

- **sel:** every ΔAUC lies between −0.001 and +0.002, and every 95% CI includes 0, for both seeds. The best sel configuration (zoom + shear, +0.002 to +0.0024) is not distinguishable from no augmentation.
- **dev:** zoom alone +0.0069 [0.003, 0.011] (seed 0) and +0.0046 [0.000, 0.009] (seed 1); shear and crop alone ≈ 0.

**Control experiment (what causes the dev gain?).** The zoom TTA was re-run with the out-of-frame rule switched off (hands are never dropped; pure geometry). Result: **identical to no augmentation** (dev AUC 0.5819, sel 0.5513). The gain therefore comes entirely from deleting query hand detections that a 1.0–1.3× zoom would push out of the frame. These are mostly low or edge-of-frame hands in the wide query shots. It is a "drop unreliable query hands" effect, not robustness to scale. It also trades recall for precision (dev recall 0.424 → 0.373).

**Why it is not adopted.**
1. It did not improve sel (the fold designated for decisions), so adopting it would mean choosing on dev, which is exactly the dev reuse the earlier audit flagged (finding F1).
2. Eight configurations were compared on one dev fold; a +0.005 gain in one family is within what multiple comparisons can produce.
3. The mechanism is not the one the augmentation was meant to provide.

**If it is followed up**, it should be as an explicit, principled rule (for example, discarding query hand frames near the frame border) evaluated on a fresh split that no earlier decision has touched. One construction without leakage is to hold out whole source broadcasts (the part of `sentence_id` before `_clip_`) and all queries in them, using a hash with a new salt, before looking at any result.

![Augmentation results](augmentation/fig_augmentation_results.png)

## 6. Answers to the supervisor's questions

| Question | Answer |
|---|---|
| Does zoom improve robustness to signer scale? | Scale robustness is already exact in our features (shoulder-width and hand-size normalisation), so zoom adds nothing in landmark space. On raw frames it lowers query hand detection by 3.8 points. |
| Does shear help? | No. It is neutral for MediaPipe and neutral or slightly negative for both systems. |
| Does side crop help? | No. On raw frames it removes hands near the edge (query hand detection −3.3 to −3.7 points); in landmark space it has no effect on A9 and none on the learned model. |
| Combinations? | All three together damage query hand detection the most (−13.3 points on raw frames); no combination beats "none" on sel. |
| Raw-video or landmark augmentation? | Landmark space is the only affordable option (< 1 ms vs about 2.5 s per video), and it reproduces the geometry, but not MediaPipe's changed detection behaviour. Raw-video augmentation of all 9,329 videos would cost about 6.5 CPU-hours per copy and, from the 80-video sample, would make the hand landmarks worse. |
| Consistent across seeds? | The learned model's seed-to-seed spread (up to 0.021 AUC) is larger than any augmentation effect. The TTA pattern is consistent across both seeds but only on dev. |

## 7. Limitations of these experiments

- Two seeds per configuration (16 learned runs, 16 TTA runs, plus 3 control runs). Seed variance for the learned model is larger than the effects being measured.
- The learned experiments use one architecture (MIL spotter, qgroup). The Siamese matcher (L1) was not repeated; it underfits in the same way, so the same argument applies.
- Augmentation of the B3 exemplar bank (pair protocol) was not tested, because it is about 7 min per run and the A9 results gave no sel signal.
- The raw-video study covers 80 videos; its augmentation parameters were fixed at the upper end of the training ranges.
- Earlier design choices of the base system were partly dev-informed (audit finding F1); this does not change the conclusion here, since every decision in these experiments was made on sel.

## 8. How to reproduce

```bash
source .venv/Scripts/activate
python tests/test_augment.py                                  # 9 tests
python scripts/aug_landmark_audit.py                          # E4, ~10 s
python scripts/aug_video_study.py --n 40 --workers 8          # E3 extraction, ~4 min CPU
python scripts/aug_video_study.py --n 40 --analyse            # E3 tables + figure
bash scripts/run_augmentation_experiments.sh 0                # E1 seed 0, ~30 min
bash scripts/run_augmentation_experiments.sh 1                # E1 seed 1, ~30 min
python scripts/aug_tta_a9.py --seed 0; python scripts/aug_tta_a9.py --seed 1      # E2, ~5 min each (first run +4 min)
python scripts/aug_tta_a9.py --seed 0 --configs none zoom zoom+shear+crop --hand-oof-max 1.0 --tag _nodrop   # control
python scripts/aug_bootstrap.py; python scripts/summarize_augmentation.py
```
