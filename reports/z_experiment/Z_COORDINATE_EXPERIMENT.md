# Does MediaPipe's depth coordinate z help? (20 November 2026)

**Question.** MediaPipe gives every landmark three numbers, x, y and z. Our features use only x and y. Is that a loss?

**Short answer.** No. In a controlled quick experiment, adding z never helped; adding the body z made the model measurably worse (dev AUC −0.022, 95% CI [−0.040, −0.006]). A separate measurement shows why: z is two to five times noisier than x and y in our videos. Hand z carries a small amount of real depth information, but not enough to be useful to the model.

All numbers below are **internal** (fold-0 pair split of the labelled training data), not official scores.

## 1. What z is

- **Hand z**: depth of each finger point relative to the wrist, estimated from a single flat image; "roughly the same scale as x".
- **Body z**: depth relative to the hips, also estimated from one image.

A single camera cannot measure depth; MediaPipe guesses it from the shape of the hand or body in the picture. That guess is what we tested.

## 2. Measurement: how noisy is z? (CPU, no training)

800 training videos (400 query, 400 sentence; all 300 × 300 pixels, so x, y, z share one scale). Script: `scripts/z_quality_analysis.py`, result: `reports/z_experiment/z_quality.json`.

| Test | x | y | z |
|---|---|---|---|
| Frame-to-frame jitter ÷ real movement, hand points (wrist-relative) | 0.37 | 0.34 | **0.68** |
| Same, body points (shoulder frame) | 0.14 | 0.14 | **0.30** |
| Variation of the left-minus-right shoulder coordinate over a video (shoulder widths; the shoulders barely move relative to each other, so this is mostly error) | 0.037 | 0.030 | **0.171** |

**Bone-length test (hands).** A finger bone has a fixed length. If z were accurate, the 3-D bone length should vary less over a video than the 2-D length.

| Bone length computed from | Median variation (std / mean) |
|---|---|
| x, y | 0.198 |
| x, y, z (real z) | **0.175** |
| x, y, z with z shuffled across frames (control: same values, no link to the pose) | 0.181 |

Most of the improvement also appears with shuffled z, so it is a mechanical effect of adding any positive term. Real z beats shuffled z in 57% of 28,480 bone tracks: **hand z contains a little real depth signal, buried in noise.**

## 3. Training experiment (GPU)

Same model, same recipe, same seed, same split; only the input changes. 15 epochs, seed 0, early stopping off. Script: `scripts/run_z_quick.sh`; comparison: `scripts/z_compare.py --quick` → `reports/z_experiment/z_compare_quick.json`. Dev = 5,034 held-out pairs; thresholds chosen on sel only.

| Input | Numbers per frame | Dev AUC | Dev accuracy | Dev macro-F1 |
|---|---|---|---|---|
| **x, y** (our features) | 100 | **0.610** | 0.567 | 0.559 |
| x, y + hand z | 142 | 0.597 | 0.565 | 0.565 |
| x, y + hand z + body z | 149 | 0.587 | 0.566 | 0.561 |

Paired bootstrap over the same dev pairs (2,000 resamples):

| Comparison | Δ AUC [95% CI] | Δ accuracy [95% CI] | Reading |
|---|---|---|---|
| + hand z vs x, y | −0.013 [−0.029, +0.004] | −0.002 [−0.018, +0.014] | no gain; slightly worse, not significant |
| + all z vs x, y | **−0.022 [−0.040, −0.006]** | −0.001 [−0.020, +0.015] | **significantly worse ranking** |
| + all z vs + hand z | −0.010 [−0.025, +0.006] | +0.001 [−0.015, +0.017] | body z adds nothing |

The training curves (logs in `reports/z_experiment/logs/`) show the same order at every stage: x, y reached sel AUC 0.61 by epoch 11; the z variants were still at 0.58.

## 4. Why it is fine to discard z

1. **It is a guess, not a measurement.** With one camera, depth is inferred, and in our 300 × 300 videos the guess is 2–5× noisier than x and y.
2. **The useful part is already in x and y.** When a finger points towards the camera, its 2-D length shrinks; the model sees that foreshortening in x, y.
3. **It costs accuracy.** Extra noisy inputs give the model more to fit and no new signal: −0.022 AUC with all z.
4. **The literature does the same.** Many landmark-based sign-language systems use 2-D keypoints for single-camera video.

**One-sentence answer for the viva:** *"z is MediaPipe's guess of depth from a single camera; we measured it as two to five times noisier than x and y, and in a controlled experiment adding it made the model worse, not better (AUC −0.022 with all z), so we keep x and y."*

## 5. Limitations

- **Quick experiment.** 15 epochs and one seed, not the full 40-epoch recipe with several seeds. At 15 epochs the model is still early in learning (AUC about 0.61 vs 0.75 at 40 epochs). It detects large effects; a difference of about 0.01 is within run-to-run noise. The hand-z result is therefore "no gain", not "proven harmful".
- **Fold 0 only**, pair protocol.
- A full run (40 epochs, seeds 0 and 1, paired with the existing P1b runs) is prepared but not run: `bash scripts/run_z_queue.sh`, then `python scripts/z_compare.py` (about 3 GPU hours).

## 6. Code changes (opt-in; default behaviour unchanged)

| File | Change |
|---|---|
| `src/wpp/preprocess.py` | `FeatConfig(z_hands=False, z_body=False)`; when on, z is kept and normalised like x, y (hands: minus the wrist, ÷ hand size; body: minus the shoulder midpoint, ÷ shoulder width). Default tag and features unchanged (checked identical on 300 videos). |
| `scripts/train_contrastive.py` | `--z-hands`, `--z-body`; layout-aware mirror augmentation and hand dropout (z unchanged by a left-right mirror). The default layout still calls the original `mirror` (checked identical). |
| New | `scripts/z_quality_analysis.py`, `scripts/run_z_quick.sh`, `scripts/run_z_queue.sh`, `scripts/z_compare.py` |

Backups: `reports/archive/pre_z_experiment_2026-11-20/`. Unit tests pass. No existing model, prediction or submission was changed. A first attempt failed at start-up (mirror assumed 100 columns; logs in `logs/failed_first_attempt/`), and an interrupted 40-epoch attempt is kept in `abandoned_e40/` (not used).
