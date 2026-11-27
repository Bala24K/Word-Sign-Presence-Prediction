# 03 — From landmarks to the 100-number frame vector

**Run:** `python demo/run_demo.py 3` (part [5] of the output) and `python demo/run_demo.py 4`
**Output:** `stage3_video.txt` (part [5]), `stage4_features.txt`, `visualizations/features_BCg3zE796A_nXA9Qpj2z7E_clip_11.png`

## Code to open: `src/wpp/preprocess.py`

### `active_range(h, margin=2)` — lines 53–67 (queries only)

- **Purpose:** drop the idle frames before and after the sign.
- **In:** a `Holistic`.
- **Inside:**
  - shoulder midpoint height `sy` and median shoulder width `sw_med` (lines 55–59);
  - a frame is active if a wrist is detected **and** above `sy + 1.6·sw_med` (line 63);
  - keep the first to last active frame ± 2; if fewer than 3 frames are active, keep everything.
- **Out:** `(lo, hi)` frame range.
- **Why:** resting hands look the same in every video and would match the resting parts of any sentence. The median query length drops from 57 to 34 frames.
- **Point out:** in the demo, the query keeps frames 3..38 of 59.

### `_interp(x)` — lines 38–50

- **Purpose:** fill NaN frames by linear interpolation in time (`np.interp`). Leading and trailing gaps take the nearest value.
- **Out:** `(filled, valid_mask)`. The mask records which frames were really detected.
- **Point out:** the mask is computed **before** filling and becomes the visibility flag.

### `featurize(h, cfg, is_query)` — lines 70–115

1. Trim (queries).
2. Keep x, y only (z from one camera is noisy).
3. Interpolate the pose.
4. **Body block** (lines 81–85): the 7 points `BODY_IDX = [0, 11, 12, 13, 14, 15, 16]` (nose, shoulders, elbows, wrists), minus the shoulder midpoint, divided by the median shoulder width → 14 numbers.
5. **Hand blocks** (lines 91–105): interpolate; subtract the wrist (point 0); divide by the median wrist→middle-knuckle length (point 9) → 42 numbers per hand. This is the hand *shape*, independent of position; the position is already in the body block.
6. **Flags** (line 105): 1 where that hand was detected.
7. Concatenate → **(T, 100)**, never NaN (line 115).

- **Consumed by:** `FeatureStore.get` (`src/wpp/features_cache.py` line 19), which caches per video. That is the input of training and inference.
- **Why normalise:** signers stand at different distances and positions. After normalisation, "wrist half a shoulder-width above the shoulders" means the same in every video.

## Raw frames vs landmarks vs features

| Level | Example size (demo query) | Content |
|---|---|---|
| raw frames | 98 × 300 × 300 × 3 | pixels (background, clothing, lighting, signer) |
| landmarks | 59 × (33 × 4 + 2 × 21 × 3 + 27 × 3) | image positions of body and hand points, NaN if missing |
| model features | **35 × 100** | trimmed, interpolated, normalised body + hand shape + flags |
| model input | 35 × 100, z-scored | `(X − mean) / std` with statistics stored in the checkpoint |

## What you should see (real output, stage 4)

```
query    BCg3zE796A: X_q shape (35, 100)   sentence nXA9Qpj2z7E_clip_11: X_s shape (94, 100)
columns 0-13 body | 14-55 left-hand shape | 56-97 right-hand shape | 98 left flag | 99 right flag
left hand detected in 49% of query frames, right hand in 86%; sentence: 97% / 95%
```

![](../visualizations/features_BCg3zE796A_nXA9Qpj2z7E_clip_11.png)

**How to interpret it:**

- Query and sentence lengths differ (35 vs 94). The model handles this with padding masks, not by forcing equal lengths.
- The flag timelines show where hands were really seen.
- The cached query has 35 frames while the fresh extraction in stage 3 trimmed to 36. That is the same small re-extraction difference.

## Evaluator questions

- *Why wrist-relative hands?* — "It separates hand shape from hand position. Position is already in the body block."
- *What if a hand is never detected?* — "Its 42 values are zero and its flag is 0 in every frame, so the model knows it is missing."
- *Why not use the face?* — "The face points are stored but not used (`FeatConfig.face = False`). Mouthing is future work."
- *Did preprocessing change between the old and new system?* — "No. Both use exactly these features. The change is in the model."
