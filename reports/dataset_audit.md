# Dataset audit report

- Generated: 2026-11-07T03:45:39  |  script v3.0
- Dataset root (read-only): `C:\TernaryAnnum\WS-Presence-Prediction\wpp-isl\data\raw`
- Splits found: **train**; not found: validation, test
- Result: **0 errors, 1 warnings, 6 notes** (details in section 2)
- Video sampling: 5 per source, evenly spaced over the name-sorted list (deterministic)

## 1. Summary

### 1.1 Available splits

| Split | Status | Annotation CSV | Video sources | Layout |
|---|---|---|---|---|
| train | PRESENT | train_dataset_final.csv | train_query_videos [dir]; train_sentence_videos [dir] | flat (files directly under root); unit 'train' |
| validation | NOT FOUND | - | - | - |
| test | NOT FOUND | - | - | - |

Splits marked NOT FOUND were not inferred, simulated or substituted.

### 1.2 Annotation files

| Split | File | Role | Rows | is_present 1 / 0 | Nulls sid/qid/label | Invalid labels | Unique sentences | Unique queries |
|---|---|---|---|---|---|---|---|---|
| train | train_dataset_final.csv | SELECTED | 25432 | 12716 / 12716 | 0/0/0 | 0 | 7857 | 1410 |

### 1.3 Duplicates (annotation rows)

| Split | File | Exact duplicate rows (extra copies) | Unique duplicated pairs | Rows in duplicated pairs | Redundant rows | Pairs with conflicting labels |
|---|---|---|---|---|---|---|
| train | train_dataset_final.csv | 40 | 39 | 79 | 40 | 0 |

### 1.4 Video sources (ZIP archives and extracted directories)

| Split | Kind | Source | Size | Video files | Extensions (non-junk) | Junk ignored | Nested | Associated column |
|---|---|---|---|---|---|---|---|---|
| train | dir | train_query_videos | 357.2 MiB | 1410 | .mp4:1410 | 0 | yes (depth 1) | query_id (name hint: query_id) |
| train | dir | train_sentence_videos | 3.4 GiB | 7857 | .mp4:7857 | 0 | yes (depth 1) | sentence_id (name hint: sentence_id) |

### 1.5 ID coverage (annotation vs video files)

| Split | Column | Unique ids in CSV | Source(s) | Ids with a video | MISSING video | Unreferenced videos |
|---|---|---|---|---|---|---|
| train | sentence_id | 7857 | train_sentence_videos | 7857 | 0 | 0 |
| train | query_id | 1410 | train_query_videos | 1410 | 0 | 0 |

### 1.6 Video metadata (deterministic sample)

| Split | Source | Decoded/sampled | Resolutions | FPS range | Frames min/median/max | Median file size |
|---|---|---|---|---|---|---|
| train | train_query_videos | 5/5 | {'300x300': 5} | 24.0-25.0 | 70 / 79 / 141 | 214.8 KiB |
| train | train_sentence_videos | 5/5 | {'300x300': 5} | 30.0-30.0 | 112 / 165 / 204 | 566.2 KiB |

### 1.7 Cross-split overlap (reported separately from leakage verdicts)

Splits with a selected annotation CSV: ['train']; excluded: none.

Not applicable: cross-split checks need at least two splits with a usable annotation CSV.

### 1.8 Environment

| Item | Value |
|---|---|
| Python | 3.13.2 (CPython) |
| Platform | Windows-11-10.0.26300-SP0 |
| Interpreter | C:\TernaryAnnum\WS-Presence-Prediction\wpp-isl\.venv\Scripts\python.exe |
| Virtual env active | True |
| CPU logical cores | 16 |
| RAM total / available | 15.7 GiB / 2.4 GiB |
| Free disk at dataset root | 133.8 GiB |
| Free disk at temp dir | 133.8 GiB |
| pkg: numpy | 2.5.4 |
| pkg: pandas | 3.1.1 |
| pkg: scipy | NOT installed |
| pkg: sklearn | NOT installed |
| pkg: matplotlib | NOT installed |
| pkg: cv2 | 5.0.0.93 |
| pkg: torch | NOT installed |
| pkg: mediapipe | NOT installed |
| pkg: ultralytics | NOT installed |
| pkg: psutil | 7.2.2 |
| nvidia-smi | NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 592.82 |

## 2. Warnings

### Splits

- **INFO** - No validation data found under the root; nothing was audited or inferred for it. Threshold tuning and cross-split leakage checks need validation data.
- **INFO** - No test data found under the root; nothing was audited or inferred for it. (Test labels may be hidden by the organisers anyway.)

### Data quality

- **WARN** - train/train_dataset_final.csv: 39 unique (sentence, query) pairs occur more than once (79 rows; 40 redundant rows; 40 are exact duplicate rows incl. label); 0 of these pairs have CONFLICTING labels.

### Video sources

- **INFO** - train/train_query_videos: extra nested level `train_query_videos/train_query_videos/` detected and handled (ids come from file stems, not from folders).
- **INFO** - train/train_sentence_videos: extra nested level `train_sentence_videos/train_sentence_videos/` detected and handled (ids come from file stems, not from folders).

### Leakage

- **INFO** - Only 1 split(s) with a usable annotation CSV: cross-split overlap/leakage checks were not possible. Within-split duplicates are reported in 1.3.

### Environment

- **INFO** - PyTorch is not installed (not needed for the audit; needed for the learned-model stage).


## 3. Details

### train

Layout: flat (files directly under root)

- `train_dataset_final.csv` columns: ['sentence_id', 'query_id', 'is_present']
- `train_query_videos` (dir): 1410 videos, total 357.2 MiB, first-level folders {'train_query_videos': 1410}, extension counts {'.mp4': 1410}
  - folders holding videos: {'train_query_videos': 1410}

| # | File | Size | WxH | FPS | Frames | Decoded |
|---|---|---|---|---|---|---|
| 0 | train_query_videos/A1PigQdMZh.mp4 | 214.8 KiB | 300x300 | 25.00 | 79 | yes |
| 352 | train_query_videos/MYAcqSEkss.mp4 | 222.6 KiB | 300x300 | 24.00 | 86 | yes |
| 704 | train_query_videos/aVUW39owl5.mp4 | 319.7 KiB | 300x300 | 25.00 | 141 | yes |
| 1057 | train_query_videos/nUbS1Uy15w.mp4 | 169.8 KiB | 300x300 | 25.00 | 75 | yes |
| 1409 | train_query_videos/zzPN6Gq8Un.mp4 | 179.0 KiB | 300x300 | 25.00 | 70 | yes |
- `train_sentence_videos` (dir): 7857 videos, total 3.4 GiB, first-level folders {'train_sentence_videos': 7857}, extension counts {'.mp4': 7857}
  - folders holding videos: {'train_sentence_videos': 7857}

| # | File | Size | WxH | FPS | Frames | Decoded |
|---|---|---|---|---|---|---|
| 0 | train_sentence_videos/-52TuynsPz0_clip_14.mp4 | 236.2 KiB | 300x300 | 29.97 | 132 | yes |
| 1964 | train_sentence_videos/GjIva5wRjy0_clip_7.mp4 | 566.2 KiB | 300x300 | 29.97 | 167 | yes |
| 3928 | train_sentence_videos/WPi2KGa6ZQc_clip_20.mp4 | 330.6 KiB | 300x300 | 29.97 | 112 | yes |
| 5892 | train_sentence_videos/k2rvApWvzGk_clip_5.mp4 | 802.3 KiB | 300x300 | 29.97 | 204 | yes |
| 7856 | train_sentence_videos/zzCYU45901s_clip_24.mp4 | 649.5 KiB | 300x300 | 29.97 | 165 | yes |

Note: frame counts come from container metadata and can be inexact; only the first frame was decoded.