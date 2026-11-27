# Query preprocessing: design justification

22 November 2026. Evidence: the controlled experiment in `reports/preprocessing_comparison/` (run with `bash experiments/query_preprocessing/run_all.sh`), plus earlier studies cited by file. All metrics are **internal**: labelled fold-0 dev pairs of the training data, not official scores. The 60 queries are a small sample; nothing here establishes generalisation.

## 1. What preprocessing does the current system use?

"The cropped query" in this project means **temporal idle-frame trimming, not a spatial crop**. The full chain for a query video is:

1. **Decode and sample.** The full 300 × 300 frame, no spatial crop, at about 15 fps (`wpp.extract.extract_video`: keep a frame every `src_fps / 15` source frames).
2. **Landmarks.** MediaPipe Holistic (Tasks API, VIDEO mode) gives pose (33 points), each hand (21 points) and a 27-point face subset. A part that is not found is stored as NaN.
3. **Idle trimming, queries only** (`wpp.preprocess.active_range`). A frame is *active* if a hand is detected and its wrist is higher in the image than a line 1.6 median shoulder widths below the median shoulder midpoint. Keep the first to the last active frame, plus 2 frames on each side. If fewer than 3 frames are active, keep everything. Sentences are never trimmed.
4. **Features** (`featurize`): 7 body points in a shoulder-centred frame, two wrist-relative hands scaled by hand size, and 2 detection flags, giving 100 numbers per frame.

**Measured on the 60 sampled queries:**

| Property | Value |
|---|---|
| Video | 300 × 300 pixels, 25.05 fps on average, 98.6 frames, 3.9 s |
| Sampled frames | 58.6 per video; 35.2 after trimming |
| Pose detection (all frames) | 99.4% |
| Hand detection, all frames | left 29.9%, right 44.7%, any 48.2% |
| Hand detection, trimmed frames | any 80.6% |
| MediaPipe time | 3.1 s per video (CPU, 6 parallel workers) |
| Feature construction | 0.6 ms per video |
| Inference | 8.3 s for 622 pairs × 4 models × 4 mirror views on the GPU, including exemplars |

## 2. What alternatives were investigated?

| Variant | What it is | Why it was included | Status |
|---|---|---|---|
| A, no trimming | B's landmarks without `active_range` | tests the trimming step itself | new |
| C, upper-body crop | square box over nose, shoulders, elbows, wrists and hands, 10% margin, resized to 300 × 300 | tests whether a tighter view helps MediaPipe | new; complements the earlier 80-video signer-crop/upscale study |
| D, mirror | horizontal flip of every frame | robustness to handedness (a mirror can change a sign's meaning, so it is not assumed to be label-preserving) | new end-to-end; mirror views are already part of inference |
| E, slow 0.75× | same frames, frame rate × 0.75 (no interpolation; the extractor keeps 1/0.75 as many frames) | robustness to signing speed | new end-to-end; the earlier X5 test was feature-level |
| F, fast 1.25× | same frames, frame rate × 1.25 | same | new |
| R, re-encode | identity frames written with the same encoder as C/D/E/F | **control**: separates the encoder's effect from the transformation | new |
| B_cache | the cached landmarks the system was evaluated on | **control**: separates re-extraction noise from the variants | new |

**Not run, with reasons:**
- **Zoom, shear, side crop.** Already measured: on raw frames they lower query hand detection (zoom −3.8, crop −3.3/−3.7, all three −13.3 points; `reports/augmentation_experiment_results.md`).
- **Larger upscaling.** Already measured: no change on 80 queries (`reports/contrastive/hand_detection_study.json`).
- **A full-background variant.** Not distinct here: the current pipeline already uses the full frame.

## 3. Which alternatives improved detection?

None, in any meaningful way.

| Variant | Hand detection, all frames (any) | During signing (any) |
|---|---|---|
| B current | 0.482 | 0.806 |
| R re-encode | 0.476 | 0.799 |
| C crop | 0.476 | 0.797 |
| D mirror | 0.474 | 0.799 |
| E slow | 0.482 | 0.824 |
| F fast | 0.478 | 0.782 |

- **C was effectively not a crop.** The box needed to keep elbows, wrists and lowered hands in view covered **the whole frame in 59 of 60 videos** (side 1.0; the smallest was 0.945). The signer already fills these 300 × 300 videos. This also explains the earlier study's null result.
- **E's higher signing-time rate** comes from sampling more frames of the same signing, not from better detection per image: it equals B on all frames.
- **D swaps the left/right rates** (0.445 / 0.284 against 0.299 / 0.447), because MediaPipe labels hands by their side in the image.

## 4. Which alternatives improved matching?

The same 4 models, fusion and threshold were used throughout, on 622 dev pairs. The comparison is with B current; Figure c in `fig_results.png` shows each pair's score change.

**Noise floor.** Re-extracting the same video (B_cache against B) changes 14 of 622 decisions and moves the fused score by 0.012 on average. The identity re-encode (R) changes 10 decisions, by 0.011. **Anything at this size is noise.**

| Variant | Decisions changed | Mean |Δ fused score| |
|---|---|---|
| R re-encode (control) | 10 | 0.011 |
| C crop | 12 | 0.012 |
| F fast | 12 | 0.019 |
| B_cache (control) | 14 | 0.012 |
| E slow | 22 | 0.020 |
| D mirror | 33 | 0.034 |
| **A no trimming** | **53** | **0.040** |

## 5. Which alternatives improved prediction metrics?

95% confidence intervals come from a query-clustered bootstrap (2,000 resamples over the 60 queries).

| Variant | Accuracy | Macro-F1 | AUC | Δ AUC vs B [95% CI] | Δ accuracy vs B [95% CI] |
|---|---|---|---|---|---|
| B current | 0.789 | 0.788 | 0.894 | — | — |
| B_cache | 0.799 | 0.797 | 0.897 | +0.003 [−0.001, +0.011] | +1.0 [0.0, +2.3] |
| A no trimming | 0.775 | 0.774 | 0.882 | **−0.012 [−0.038, +0.000]** | −1.5 [−4.1, +0.6] |
| R re-encode | 0.793 | 0.791 | 0.893 | −0.001 [−0.006, +0.002] | +0.3 [−0.7, +1.6] |
| C crop | 0.796 | 0.794 | 0.894 | +0.001 [−0.004, +0.006] | +0.6 [−0.5, +2.2] |
| D mirror | 0.794 | 0.794 | 0.890 | −0.004 [−0.015, +0.003] | +0.5 [−1.1, +2.4] |
| E slow | 0.789 | 0.788 | 0.891 | −0.003 [−0.014, +0.005] | 0.0 [−1.5, +1.5] |
| F fast | 0.802 | 0.801 | 0.897 | +0.004 [−0.001, +0.014] | **+1.3 [+0.3, +2.9]** |

**Reading:**
- **No variant improves AUC.**
- **Removing the trimming is the largest and only consistently negative change**: about −0.012 AUC, with the CI reaching zero; 53 decisions change.
- **F's accuracy gain** (+1.3 points, CI just above zero) is no larger than the B_cache control (+1.0) and comes with no AUC change. With seven comparisons on 60 queries it is not convincing. The earlier full-dev speed test (X5) also found no change.
- **Absolute levels are high (0.79 / 0.89)** because the eligibility rule picked queries with several labelled dev pairs. Full fold-0 dev is 0.719 / 0.807. Only the *differences* are meaningful.

## 6. What were the computational costs?

| Variant | Write video (s) | MediaPipe (s) | Sampled frames | Video size (KB) | Landmark file (KB) |
|---|---|---|---|---|---|
| B current | 0 | 3.14 | 58.6 | 258 (original) | 189 |
| R / C / D | 0.11 / 0.16 / 0.17 | 2.69 / 3.57 / 3.88 | 58.6 | 248 / 248 / 240 | 162 / 214 / 233 |
| E slow | 0.15 | 5.10 | 78.0 | 248 | 306 |
| F fast | 0.15 | 2.98 | 47.0 | 248 | 179 |

- Times are per video, CPU wall clock, measured with 6 workers in parallel, so treat them as relative.
- The 360 extractions took 225 s.
- Scoring took 8–10 s per variant for 622 pairs on the GPU.
- Speed variants change cost roughly in proportion to the number of sampled frames.

## 7. Best trade-off

**The current pipeline (B) is the best trade-off:** full frame, no spatial crop, idle trimming, original speed.
- It is the cheapest: no re-encoding.
- No alternative beats it beyond the measured noise floor.
- Removing its distinctive step, trimming, makes results worse.

## 8. Evidence for the current choice

1. **Trimming helps.** Without it, 53 decisions change, AUC drops by about 0.012 and accuracy by 1.5 points.
   - Mechanism: `featurize` measures detection during signing as 0.806 against 0.482 over all frames, so trimming removes mostly rest frames.
   - Figure V4 shows it on a real positive pair: the trimmed query matches its sentence more sharply (σ 0.811 against 0.726 without trimming).
2. **A crop that keeps hands and elbows is the full frame in these videos** (59 of 60), so a spatial crop cannot help. An 80-video upscaling study also found no change.
3. **Mirroring and speed changes are absorbed by the system.**
   - Inference already averages mirror views (`p1_sigma_handmax`), and training uses mirror and speed augmentation (`PairSet`: mirror p = 0.5, query speed 0.8–1.25×).
   - So these variants move scores but do not improve them.
4. **Detection failures are caused by the image itself.** Figure V3 shows motion blur and hands seen edge-on, and the same frame can flip between detected and not detected under a tiny change (re-encoding). Re-framing does not fix this.

## 9. Limitations

- **Small sample.** 60 queries and 622 pairs; one fold; intervals are wide. Not a benchmark.
- **The sample is easier than average** (selected queries have several dev pairs), so absolute levels are inflated.
- **Out-of-distribution for the models.** The models were trained on the current representation, so a variant that differs from it could be penalised for being unfamiliar rather than worse. Retraining per variant would remove that bias but was out of scope (40 GPU-minutes per model and seed).
- **The models have seen the same query videos** in *other* training pairs (pair protocol), though never these pairs.
- **No signer or background metadata** exists, so these could not be stratified.
- **Seven comparisons**, with no correction for multiple testing; single nominal "significant" results should not be trusted.
- **The encoder (`mp4v`) differs from the originals' codec.** The R control measures this effect (10 decisions).

## 10. What to investigate next

1. **Retrain with variant inputs**, for trimming only: a no-trim model on fold 0 would show whether the −0.012 reflects the representation or only out-of-distribution input. About 40 minutes per seed.
2. **The F_fast accuracy signal**, on full fold-0 dev (5,034 pairs) with the cached pipeline; a feature-level 1.25× resample is cheap. X5 suggests no effect.
3. **A different detector for hands** (for example RTMPose whole-body), if hand detection during signing (80%) is to rise. Re-framing will not raise it.
