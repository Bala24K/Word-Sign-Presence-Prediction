# Word/Sign Presence Prediction for Indian Sign Language

Final-year project for the **WSLP 2026 Shared Task 3: Word/Sign Presence Prediction (WPP)**: given a video of one isolated Indian Sign Language sign (the *query*) and a video of continuous signing from a news broadcast (the *sentence*), predict whether the sign occurs in the sentence (`is_present` = 1 or 0).

## Approach

1. **Landmarks:** MediaPipe Holistic (VIDEO mode, ~15 frames/s) extracts body and hand landmarks (`src/wpp/extract.py`).
2. **Features:** each frame becomes 100 normalised numbers: 7 body points and 21 points per hand (x, y), plus 2 hand-detection flags; idle frames at the start and end of query videos are trimmed (`src/wpp/preprocess.py`).
3. **Model:** a shared Transformer encoder (4 layers, 3.95 M parameters, trained from scratch) embeds every frame; the score is the best cosine match between any sentence frame and the pooled query vector (`src/wpp/contrastive.py`).
4. **Training:** binary cross-entropy plus a multiple-instance contrastive loss (MIL-NCE) (`scripts/train_contrastive.py`).
5. **Inference:** 4 seeds × 4 mirror views, fused with a learned-space exemplar score; threshold chosen on a held-out selection fold (`scripts/fuse_candidates.py`).

## Results (internal, not official)

5-fold out-of-fold validation on the 25,392 labelled training pairs:

| System | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|
| Earlier training-free system | 0.591 | 0.589 | — |
| Contrastive system (2 seeds) | **0.715** | **0.715** | **0.803** |

Without the contrastive loss the same network stays at chance (dev AUC 0.501). The official validation/test labels are not public, so no official score is reported.

## Repository layout

| Path | Content |
|---|---|
| `src/wpp/` | library: data loading, extraction, features, model, folds, metrics |
| `scripts/` | training, evaluation, inference, fusion, audits |
| `experiments/` | controlled preprocessing study and report figures |
| `tests/` | unit tests (`for t in tests/test_*.py; do python $t; done`) |
| `demo/` | step-by-step demonstration scripts |
| `reports/` | project report, technical report, study guide, slides, experiment logs |
| `tools/docs/` | Markdown-to-Word and slide builders (Node.js) |

## Data and models (not included)

The WSLP dataset (videos and annotation CSVs) is not redistributed here: obtain it from the shared task ([task page](https://exploration-lab.github.io/WSLP-2026/task/), [dataset](https://huggingface.co/datasets/Exploration-Lab/WSLP)) and place it under `data/raw/`. Extracted landmarks (`data/processed/`), model checkpoints (`models/*.pt`) and generated outputs (`outputs/`) are also excluded because of their size; the scripts recreate them.

## Setup

Python 3.13, PyTorch 2.11 (CUDA 12.8), MediaPipe, OpenCV, NumPy, pandas, matplotlib. MediaPipe's `holistic_landmarker.task` model file goes in `models/mediapipe/`.

```
python scripts/extract_features.py                                   # landmarks
python scripts/train_contrastive.py --name P1b_pair_s0_e40 --protocol pair --epochs 40 --patience 8 --seed 0
bash scripts/run_cv_queue.sh cpu; bash scripts/run_cv_queue.sh gpu; python scripts/cv_evaluate.py
```

The full report is `reports/WPP_ISL_PROJECT_REPORT_v1.1_2026-11-22.md` (Word version alongside).
