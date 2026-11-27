# Augmentation research plan: zoom, shear, side crop

_Date: 2026-11-10. Status: implemented and run; results are in `reports/augmentation_experiment_results.md`._

## 1. What the repository actually does (verified)

| Question | Answer (file) |
|---|---|
| Where are the existing augmentations? | Only in the learned-model trainer, `scripts/train_model.py`, class `Pairs.__getitem__`: time scaling of the query (0.8–1.25×, `resample`), left/right mirroring of query **and** sentence together (p = 0.5, `mirror`), Gaussian noise σ = 0.02 on the query. They act on already-normalised 100-d features, fit samples only. |
| Which models use them? | Only the learned models L1 (Siamese matcher) and L2/L3 (MIL spotter). They underperform the training-free methods. |
| What does the final system consume? | Cached MediaPipe landmarks → `preprocess.featurize` → standardised 100-d features → SDTW (A9) and exemplar spotting (B3) → ECDF fusion. **No training step**, so it never sees an augmentation. |
| Raw video or landmarks? | No model reads pixels. `src/wpp/extract.py` runs MediaPipe once per video (≈15 fps) and stores `.npz` landmarks in `data/processed/features/holistic_v1/`; `features_cache.FeatureStore` featurises them on demand. |
| Splits | `src/wpp/splits.py`: MD5-hash folds fit / sel / dev = 70 / 10 / 20, protocols qgroup (by query) and pair. |
| Fair baseline | For the learned models: `L3_mil_q` re-run with the same seed and code path (only the new augmentation switched off). For the training-free system: A9 with its saved standardiser and cohorts (`models/A9_sdtw_cos_snorm.baseline.json`). |

## 2. The key mathematical observation

`featurize` already normalises geometry:

- body points: (p − shoulder midpoint) / shoulder width;
- hand points: (p − wrist) / (wrist-to-middle-knuckle length).

A **zoom** (and the translation that goes with re-centring) maps every point p to s·p + t. Then

(s·p + t − (s·c + t)) / (s·σ) = (p − c) / σ,

so zoom **cancels exactly** in our features. The same holds for a side crop followed by padding: only a translation. Therefore, in landmark space, zoom can only change the features by pushing landmarks **out of the frame** (losing them), and the robustness it is meant to teach is already built into the representation. This is verified by a unit test (`test_zoom_is_exactly_cancelled_by_normalisation`) and on 600 real videos (`scripts/aug_landmark_audit.py`).

Shear and a crop that is **resized back to the square frame** (x stretched by 1/(1 − c), y unchanged) are *not* similarity transforms, so they do change the features.

## 3. Approach A vs approach B

| | A: augment raw frames, then run MediaPipe | B: transform the landmarks |
|---|---|---|
| Realism | Captures real effects: MediaPipe may detect hands better or worse on a zoomed or cut frame | Only geometry; cannot model changes in detection quality |
| Cost | MediaPipe ≈ 2.5 s per video per variant; ≈ 6.5 h of CPU per augmented copy of all 9,329 videos; online training augmentation impossible | < 1 ms per video; online or pre-drawn per epoch |
| Storage | a separate landmark cache per augmented copy | none |
| Risk | — | a naive coordinate transform could be wrongly assumed equivalent |

**Decision.** Both share one implementation of the geometry (`src/wpp/augment.py`: every augmentation is a 2 × 3 affine matrix that can be applied to landmarks *or*, via `warp_frame`, to frames). We use:

- **Approach A on a sample** (40 query + 40 sentence training videos × 6 variants, `scripts/aug_video_study.py`) to measure what really happens to MediaPipe detection, and whether approach B reproduces it;
- **Approach B for the experiments**, because it is the only affordable option for training and test-time augmentation. Where the sample study shows B is not equivalent to A, this is reported.

## 4. Implementation

- `src/wpp/augment.py`: `AugConfig` (independent probabilities and ranges), `zoom_matrix` (signer-centred, 1.0–1.3×, ±0.05 jitter, window kept inside the frame), `shear_matrix` (horizontal, |k| ≤ 0.2, about 11°), `crop_matrix` (up to 15% of the width from one side; `resize` or `pad` mode), crop protection (the crop edge never passes the 2nd percentile of the signer's body and hand x-positions minus a margin), visibility rule (a hand with more than 30% of its points outside the frame is marked undetected, so its flag becomes 0), seeded `numpy.random.Generator`.
- `scripts/train_model.py`: `--aug zoom shear crop`, `--aug-p`, range options, `--aug-pool`. Applied to fit samples only, on raw image coordinates **before** featurisation; the existing time scaling, mirroring and noise run afterwards, unchanged. For speed, 4 augmentation draws per fit video are pre-drawn (a draw may be the identity). Sel, dev, val and test always use the original cached features.
- `tests/test_augment.py`: 9 tests (matrix maths, exact zoom cancellation, shape and dtype, NaN handling, hand identity, out-of-frame hands, crop protection, seeding, frame–landmark consistency).

Original raw videos, cached features, the final-system bundle and the submissions are not modified. A pre-change copy of the trainer is in `reports/archive/pre_augmentation_2026-11-10/`.

## 5. Experimental design

1. **Learned MIL spotter (setup of `L3_mil_q`, qgroup)**: 8 configurations (none, zoom, shear, crop, the three pairs, all three), each augmentation p = 0.5, seeds 0 and 1 for every configuration. Early stopping and the threshold use **sel**; dev is reported once per run. Training versus dev gap: AUC on 3,000 unaugmented fit pairs.
2. **Training-free A9 (qgroup), test-time augmentation**: original query + 3 augmented copies, averaged s-normalised scores; the same 8 configurations. Selection by **sel** AUC; dev reported once.
3. **MediaPipe detection study** (approach A sample) and the landmark-space audit.

**Safeguards.** Choices are made on sel; dev is read once per configuration and not used to tune ranges (the ranges were fixed before any run). Earlier partial dev reuse (audit finding F1) still applies to the base system and is not hidden. No val/test labels exist or are used. If a configuration had looked promising on sel and dev, a fresh check would be needed, because 8 configurations are compared on one dev fold. Without new labels, the cleanest option is a new hash-based split of training *sentences* (for example, hashing `source video` with a different salt) that holds out whole broadcasts never used in any earlier decision.
