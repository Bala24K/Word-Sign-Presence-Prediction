# Demo and Viva Guide — WSLP 2026 Task 3 (Word/Sign Presence Prediction)

Updated 19 November 2026. Every command below was run that day in this project's environment (Windows 11, `.venv`, CPU). The previous version (training-free system, 10 November) is archived in `reports/archive/pre_docs_upgrade_2026-11-19/DEMO_AND_VIVA_GUIDE.md`.

The full hands-on material lives in **`demo/`**:

| File | Use it for |
|---|---|
| `demo/README.md` | quick start (Git Bash and PowerShell), execution map, data flow |
| `demo/PANEL_DEMO_PLAN.md` | the minute-by-minute 12–14 minute panel demonstration, with fallbacks and "what not to say" |
| `demo/DEMONSTRATION_CHECKLIST.md` | the day-before checklist and the numbers to have ready |
| `demo/walkthrough/01`–`08` | code walkthroughs with verified line numbers |
| `demo/sample_outputs/*.txt` | captured real output of every stage (fallback if anything fails live) |
| `demo/visualizations/*.png` | figures produced by the stages |

---

# Part 1 — Live demonstration

## Step 0. Open a terminal in the project

```bash
cd /c/QuaternaryAnnum/WS-Presence-Prediction/wpp-isl        # Git Bash
.venv/Scripts/python demo/run_demo.py --list
```

PowerShell: replace `.venv/Scripts/python` with `.\.venv\Scripts\python.exe` and use backslashes in paths.

All demo stages run on the **CPU** (the GPU is hidden), read checkpoints only if their training has finished, and write only inside `demo/`.

## Requirements

**Software** (the project `.venv`, read from the installed packages on 19 November; the repository has **no** `requirements.txt`, so these versions are the reference):

| Package | Version |
|---|---|
| Python | 3.13.2 |
| torch | 2.11.0+cu128 (CUDA 12.8) |
| mediapipe | 1.2.2 (only needed for stage 3 and for raw-video predictions) |
| numpy / pandas | 2.5.4 / 3.1.1 |
| opencv | 5.0.0 |

**Hardware.** Training used one RTX 4060 laptop GPU. Every demo stage and `explain_pair.py --cpu` run on the CPU; a GPU is only needed to retrain or to rerun full val/test inference quickly.

**Data and model files** (none are created by the demo):

| Path | Content | Needed for |
|---|---|---|
| `data/raw/` (5.1 GB) | official CSVs and `.mp4` videos | stage 1 (CSVs), stage 3 and `--query-video/--sentence-video` (videos) |
| `data/processed/` (824 MB) | cached landmarks and the 100-d features of all 9,329 videos | stages 4–7 and all scoring |
| `models/*.pt` | checkpoints: `P1b_pair_s0/s1_e40`, `X1_pair_s2/s3_e40` (4seed), `ALL_P1_s0–s3_e40` (alldata) | stages 5 and 7 |
| `outputs/predictions/` | saved scores, OOF predictions, candidate scores | stages 7 (comparison), 8, 9 |

## Files the demo generates

Only inside `demo/`: `demo/sample_outputs/*.txt` (if you redirect output there), `demo/sample_outputs/demo_submission_{val,test}_4seed.csv` (stage 9), and the PNGs in `demo/visualizations/`. The official files in `outputs/` are read, never written.

## How to verify a submission file

Stage 9 calls the project's own validator (`wpp.submission.validate_submission`): exact columns `sentence_id, query_id, is_present`, 1,413 rows in the official order, only 0/1, no missing values, and identical predictions for the duplicated test row. It also prints whether the regenerated file is byte-identical to the official one. For the all-data files, `python scripts/audit_alldata.py` runs the same checks (check 6).

## How to explain one prediction

```bash
.venv/Scripts/python scripts/explain_pair.py --split val --row 0 --cpu                  # all-data system (default)
.venv/Scripts/python scripts/explain_pair.py --split val --row 0 --system 4seed --cpu   # measured 4-seed system
```

It prints, for each model, σ in the four views and the best-matching moment, then the seed ensemble, the exemplars, the percentiles, the fused score and the threshold, and finally checks the result against the saved candidate file (last run: all-data val row 0, fused 0.2947, `MATCH`). Talk through it in this order: views → handedness → seeds → exemplars → fusion → threshold.

## If the GPU is unavailable

Nothing in the demo changes: all stages already run on the CPU. Use `--cpu` for `explain_pair.py`. Scores differ from the saved GPU scores by about 0.001 (float32 vs bfloat16); the decisions shown in this guide are the same. Full val/test inference on the CPU is possible but slow; for the demo use the saved outputs.

## Common runtime errors (all observed in this project)

| Message | Cause | Fix |
|---|---|---|
| `<run> is not complete (still training or missing) - refusing to read its checkpoint` | the demo only loads finished runs (`metrics.json` must exist) | wait for training, or use `--system 4seed` |
| `Attempting to deserialize object on CUDA device 0 but torch.cuda.device_count() is 0` | a checkpoint saved on the GPU loaded on a CPU-only machine without `map_location` | use the demo scripts or `explain_pair.py --cpu` (fixed on 19 November to map to the CPU) |
| `UnicodeEncodeError: 'charmap' codec can't encode character` | the Windows console cannot print symbols such as ≈ or σ | set `PYTHONIOENCODING=utf-8` (Git Bash: `export PYTHONIOENCODING=utf-8`; PowerShell: `$env:PYTHONIOENCODING = "utf-8"`) |
| `EBUSY: resource busy or locked` when rebuilding a `.docx` | the document is open in Word | close Word, or write to another file name |
| `FileNotFoundError` for a `.npz` or `.mp4` | `data/processed` or `data/raw` missing or moved | restore the data folders listed above |

## Step 1. Unit tests (about 20 seconds)

```bash
for t in tests/test_*.py; do .venv/Scripts/python $t; done
```

Expected: only `ok` lines — 30 tests (augment 9, contrastive 3, final 8, matching 6, splits 4).

## Step 2. The ten stages

| Stage | Command | Live or saved | What it shows | Captured output |
|---|---|---|---|---|
| 1–2 | `demo/run_demo.py 1` | live (CSV) | 25,432 rows / 25,392 unique pairs, balanced; val/test unlabelled; 99.6% query reuse | `stage1_2_dataset.txt` |
| 3 | `demo/run_demo.py 3` | live (MediaPipe) | video → landmarks; overlay; query trimmed 59 → 36 frames | `stage3_video.txt` |
| 4 | `demo/run_demo.py 4` | live (cache) | the 100 numbers per frame; heatmap | `stage4_features.txt` |
| 5 | `demo/run_demo.py 5` | live (model, CPU) | tensor shapes step by step; trace equals `forward()` exactly; σ 0.882 (present) vs 0.313 (absent) | `stage5_model.txt` |
| 6 | `demo/run_demo.py 6` | live toy + saved logs | MIL-NCE on a toy table; BCE-only stays at 0.693 | `stage6_losses.txt` |
| 7 | `demo/run_demo.py 7` | **live inference** | 4 models × 4 views → ensemble → exemplars → fusion → PRESENT 0.9455 (true 1) | `stage7_prediction_clear_positive.txt` |
| 8 | `demo/run_demo.py 8` | saved OOF predictions | confusion matrix; 0.715 vs 0.591; CI [0.093, 0.155]; protocols | `stage8_evaluation.txt` |
| 9–10 | `demo/run_demo.py 9` | saved scores | fusion, threshold, submission regenerated **byte-identical** to the official 4-seed files | `stage9_10_ensemble_submission.txt` |

`demo/run_demo.py safe` runs every stage that needs no video decoding in about 40 s (last run: exit 0, no failures).

## Step 3. Predictions on demand

```bash
.venv/Scripts/python demo/scripts/run_pair_prediction.py --query-id BCg3zE796A --sentence-id QZBfmttsurc_clip_15   # held-out negative -> ABSENT 0.0199
.venv/Scripts/python demo/scripts/run_pair_prediction.py --split val --row 0                    # 4seed: ABSENT 0.4657 vs 0.4780
.venv/Scripts/python demo/scripts/run_pair_prediction.py --split val --row 0 --system alldata   # all-data: ABSENT 0.2955 vs 0.4368
.venv/Scripts/python demo/scripts/run_pair_prediction.py \
    --query-video data/raw/train/train_query_videos/train_query_videos/mTz5Z6IAQG.mp4 \
    --sentence-video data/raw/train/train_sentence_videos/train_sentence_videos/Zd0XOmUy4EE_clip_37.mp4   # real error: ABSENT 0.282, true 1
```

- Every live prediction prints the saved score of the same pair when it exists (differences ≤ 0.002, CPU float32 vs GPU bfloat16).
- `--system alldata` on a labelled training pair prints a warning: those models were trained on it.
- Always show the error case: it proves the examples are not cherry-picked.

## Step 4. Show the audits

| Audit | File | Result |
|---|---|---|
| training-free FINAL system | `reports/FINAL_REPRODUCIBILITY_AUDIT.md` | 15/15 |
| contrastive candidate, exact reproduction and 5-fold CV | `reports/CV_REPRODUCIBILITY_RESULTS.md` | bit-identical retrain; OOF 0.715 |
| all-data candidate | `reports/alldata/ALLDATA_CANDIDATE.md`, `reports/alldata/AUDIT.json` | 12/12 PASS; fresh re-run byte-identical |

## Historical: the training-free FINAL system CLI

Last verified on 10 November 2026 (not re-run on 19 November): it reproduces `submission_*_FINAL.csv` byte-identically (`reports/inference_audit.md`).

```bash
.venv/Scripts/python scripts/predict.py --csv test --bundle models/final_system.json --out outputs/verify_submission_test_FINAL.csv   # ~5 min; writes a verify_ copy, never the FINAL file
```

It is the documented baseline (5-fold OOF 0.591), not the recommended system.

---

# Part 2 — Viva preparation

The question bank is now in the study guide, **Part F (85 questions with model answers)**: `reports/PROJECT_STUDY_AND_PRESENTATION_GUIDE.md`. The one-page summary is `reports/REVISION_SHEET.md`.

## The ten questions most likely to come first

1. **What is the task?** — "Given a dictionary video of one sign and a news sentence video, decide whether the sign occurs in the sentence. Yes/no per pair."
2. **What is your best result?** — "5-fold out-of-fold accuracy 0.715, macro-F1 0.715, AUC 0.803 on the labelled training data, against 0.591 for our previous system. Not an official score."
3. **Why did the contrastive loss matter?** — "With BCE alone the same model stays at chance (dev AUC 0.501). MIL-NCE tells it which sentence frames to compare with the query; then it learns (0.717 head / 0.756 σ at 30 epochs)."
4. **How do you avoid leakage?** — "Deterministic hash folds; thresholds and weights chosen on sel only; exemplars never use the target sentence or its broadcast; val/test labels do not exist for us."
5. **Is the pair protocol optimistic?** — "It mirrors the official sets, where videos recur. Held-out broadcasts give 0.669, unseen signs 0.611, single model."
6. **What does the final score mean?** — "A ranking percentile, not a probability. In held-out data, pairs above 0.9 were present 98% of the time; near the threshold about 47%."
7. **Why four seeds?** — "Independent errors average out: fold 0 went from 0.708 to 0.719 (+1.1 [0.3, 1.9]). Measured on fold 0 only."
8. **What is the all-data candidate?** — "The same recipe retrained on all labelled pairs, threshold matched to the 4-seed file's predicted rate. Audited, but not measurable: say 'same recipe, more data'."
9. **What did not work?** — "A larger network, s-norm, speed TTA, and stacking, which learned recurring-video label priors (a shortcut)."
10. **Limitations?** — "Internal evaluation only; unseen signs remain hard; no localisation labels; re-implementation of a paper's idea, not a reproduction."

## Never say

- "Test accuracy 0.715" → "5-fold out-of-fold accuracy on the labelled training data".
- "0.780" as a result → it is the annotation shortcut, documented and never used.
- "The all-data model is better" → "same recipe, more data; not measurable internally".
- "We reproduced the paper" → "we implemented its central idea ourselves".
