# Official baseline investigation (2026-11-09)

Sources fetched: the task page; `zeleznyt/T5_for_SLT@WSLP2026` (README and `WSLP2026_BASELINE.md`); the HF dataset tree; `sample_submission.csv`; `JSALT2024/PoseEstimation`.

## What the official WPP baseline actually does (verified in WSLP2026_BASELINE.md)
1. Keypoints come from the JSALT2024 PoseEstimation pipeline: **MediaPipe 0.10.11** hand, pose and face landmarkers, YOLO person crop with `sign_space=4`, 512×512 crops, and 208-dim normalized features. They are stored as JSON with `pose_landmarks`, `left/right_hand_landmarks` and `face_landmarks`.
2. Two separate T5-style models, both on normalized pose sequences:
   - an SLT model on the sentence clip (about 6 epochs on about 10% of SLT data);
   - an ISLR model on the query clip (about 10 epochs).
3. `eval/make_wpp_submission.py` normalizes both strings and sets `is_present = 1` **if the predicted query word is a substring of the predicted translation**.
4. Output: `sentence_id,query_id,is_present`.
- **No checkpoints are published**; the docs only show placeholder paths. **No baseline metrics are published.** Task metrics are Accuracy, Precision, Recall and F1.
- The HF `Shared_task_WPP` folder holds Train/Validation/Test and `sample_submission.csv`. No precomputed keypoints are visible at the top level; subfolders were not expanded.

## Feasibility
| Option | Verdict |
|---|---|
| A. Reproduce the official baseline | Not practical. No weights; it needs SLT/ISLR text supervision that the WPP CSVs lack (no words or glosses); it targets Python 3.12 and mediapipe 0.10.11 (we have 3.13 and mediapipe 1.2.2). |
| B. Pose-based temporal matcher (SDTW) | **Chosen first.** No training, interpretable, and it localizes the match. |
| C. Pretrained video or sign embeddings | Large downloads and a domain gap. Deferred. |
| D. Compact query-conditioned learned model | **Chosen second.** 25k labelled pairs on cached pose features fits an 8 GB GPU. |

## Our extraction (similar in spirit to the official one, not identical)
MediaPipe **HolisticLandmarker** (Tasks API, mediapipe 1.2.2, VIDEO mode), no YOLO crop (videos are already 300×300 single-signer crops), frames subsampled to about 15 fps. Our results are **not** a reproduction of the official baseline.
