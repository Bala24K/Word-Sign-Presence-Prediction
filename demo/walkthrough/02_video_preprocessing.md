# 02 — From video to landmarks

**Run:** `python demo/run_demo.py 3` (about 10 s, CPU). Any video: `python demo/scripts/inspect_video.py --video path.mp4 --kind query`
**Output:** `demo/sample_outputs/stage3_video.txt`, `demo/visualizations/landmarks_query_BCg3zE796A.png`, `landmarks_sentence_nXA9Qpj2z7E_clip_11.png`

## Code to open: `src/wpp/extract.py`

### `extract_video(video_path, target_fps, ts_base)` — lines 61–92

1. **Purpose:** decode a video, keep frames at about 15 fps, run MediaPipe Holistic on each kept frame, and return the landmark arrays.
2. **Inputs:** a path to an `.mp4`; `target_fps = 15.0`; a start timestamp (VIDEO mode needs strictly increasing timestamps).
3. **Inside:**
   - OpenCV reads frames (line 71);
   - a frame is kept when its index passes `next_keep`, which advances by `step = src_fps / 15` (lines 67, 74–75);
   - the frame is converted BGR→RGB and passed to `detect_for_video` (line 80);
   - `_arr` (line 42) turns each landmark list into a fixed-size array, with **NaN when the part is not detected**.
4. **Output:** a dict with `pose (T, 33, 4)` (x, y, z, visibility), `lh (T, 21, 3)`, `rh (T, 21, 3)`, `face (T, 27, 3)`, `fps`, `src_fps`, `n_src_frames`.
5. **Consumed by:** `process_one` (line 98), which saves one `.npz` per video under `data/processed/features/holistic_v1/`. Later, `load_holistic` → `featurize`.
6. **Why:** about 15 fps makes 25-fps queries and 30-fps sentences comparable (one frame ≈ 67 ms in both) and halves the work. Landmarks remove background, clothing and lighting, which differ between studio and news.
7. **Point out:**
   - extraction ran **once** for all 9,329 videos (0 failures). Every experiment reads the cache;
   - re-extracting is close but not bit-identical. The demo prints a median difference of 0.001–0.003 frame widths for the 7 body points used, and hand detection agrees on 98% of frames.

## What you should see (real output)

```
query BCg3zE796A: 25.00 fps, 98 frames, 3.92 s, 300 x 300 pixels
kept 59 of 98 frames (step = 25.0/15 = 1.67); stored fps = 15.0
arrays: pose (59, 33, 4), left hand (59, 21, 3), right hand (59, 21, 3), face subset (59, 27, 3)
detected in: pose 100%, left hand 32%, right hand 51% of kept frames
sentence nXA9Qpj2z7E_clip_11: 29.97 fps, 188 frames, 6.27 s -> kept 94; left hand 97%, right hand 93%
```

![](../visualizations/landmarks_query_BCg3zE796A.png)

**How to interpret it:**

- In the overlay, frames t = 0, 46 and 58 have **no hands detected**: the signer's hands hang at her sides. That is real absence, not a tracker failure. It is why the query is trimmed (next step).
- Sentence hands are detected about 95% of the time; query hands much less, because of the rest frames.

## Evaluator questions

- *Why MediaPipe and not pixels?* — "Pixels mostly encode background and clothing, which differ between studio and news. Landmarks describe the signing."
- *Why 15 fps?* — "So a frame means the same time in 25- and 30-fps videos, and to halve the computation."
- *What happens when a hand is not detected?* — "Its values are NaN at extraction, and a flag records it. The next step interpolates and keeps the flag."
- *Is extraction reproducible?* — "Scoring from the cached landmarks is exact. Re-extraction is very close, but MediaPipe's tracking state makes it not bit-identical."
