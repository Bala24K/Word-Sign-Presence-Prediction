# WPP-ISL hands-on demonstration

Executable, step-by-step demonstration of the real project code: from a video file to a PRESENT / ABSENT decision. Every script reuses the project's own functions (`src/wpp/`, `scripts/`). Nothing here re-implements preprocessing, the model or the fusion. All printed numbers come from real runs; `sample_outputs/` holds the captured output of each stage.

## Quick start

| | Git Bash | PowerShell |
|---|---|---|
| go to the project | `cd /c/QuaternaryAnnum/WS-Presence-Prediction/wpp-isl` | `cd C:\QuaternaryAnnum\WS-Presence-Prediction\wpp-isl` |
| list the stages | `.venv/Scripts/python demo/run_demo.py --list` | `.\.venv\Scripts\python.exe demo\run_demo.py --list` |
| run one stage | `.venv/Scripts/python demo/run_demo.py 7` | `.\.venv\Scripts\python.exe demo\run_demo.py 7` |
| pass options to a stage | `.venv/Scripts/python demo/run_demo.py 7 -- --split val --row 5` | `.\.venv\Scripts\python.exe demo\run_demo.py 7 -- --split val --row 5` |
| run all safe stages (about 40 s) | `.venv/Scripts/python demo/run_demo.py safe` | `.\.venv\Scripts\python.exe demo\run_demo.py safe` |

Each script can also be run directly, e.g. `python demo/scripts/run_pair_prediction.py --help`.

## Stages and safety

| Stage | Script | Shows | Needs | Safe during training? |
|---|---|---|---|---|
| 1–2 | `scripts/inspect_dataset.py` | CSVs, labels, duplicates, video reuse, a real positive and negative pair | CSVs | yes (CPU) |
| 3 | `scripts/inspect_video.py` | video metadata, MediaPipe extraction, landmark overlay, `featurize` step by step | videos, MediaPipe model | yes (CPU, about 10 s) |
| 4 | `scripts/inspect_features.py` | the 100-d features, blocks, missing hands, heatmap | cached features | yes |
| 5 | `scripts/inspect_model.py` | the network traced tensor by tensor; similarity maps | a **complete** checkpoint | yes (CPU) |
| 6 | `scripts/loss_demo.py` | BCE and MIL-NCE: toy numbers (illustrative) + real training logs | logs | yes |
| 7 | `scripts/run_pair_prediction.py` | **live prediction** for any pair or any two videos | 4 complete checkpoints | yes on CPU (default); `--gpu` only when no training runs |
| 8 | `scripts/evaluate_predictions.py` | metrics, confusion matrix, ROC, threshold, 5-fold OOF, protocols | saved predictions | yes |
| 9–10 | `scripts/ensemble_and_submission.py` | seed ensemble, fusion, threshold, submission + validation | saved scores | yes |

**Safety rules built in** (`scripts/_common.py`):

- A checkpoint is loaded only if its run has finished, i.e. `reports/experiments/<run>/metrics.json` exists (written after the last epoch). A checkpoint that is still being trained is refused.
- `run_demo.py` hides the GPU (`CUDA_VISIBLE_DEVICES=""`) unless `--gpu` is passed.
- Outputs go only to `demo/visualizations/` and `demo/sample_outputs/`. Official submissions are only read. Stage 9–10 checks its regenerated files against them byte for byte.

**Systems.** `--system 4seed` (default) uses the four fit-trained, sel-calibrated models (`P1b_pair_s0/s1_e40`, `X1_pair_s2/s3_e40`). They are measured on fold 0 and available now. `--system alldata` uses `ALL_P1_s0–s3_e40`, the same recipe retrained on all labelled pairs. Training finished and was audited on 2026-11-19 (`reports/alldata/ALLDATA_CANDIDATE.md`); it has no held-out evaluation, so use it on val/test rows.

## Repository execution map

```
data/raw/{train,val,test}/*.csv  +  *.mp4 videos
        │  scripts/extract_features.py → src/wpp/extract.py:extract_video (MediaPipe Holistic, ~15 fps)
        ▼
data/processed/features/holistic_v1/{query,sentence}/<id>.npz      (raw landmarks, NaN = not detected)
        │  src/wpp/features_cache.py:FeatureStore.get → src/wpp/preprocess.py:featurize (trim, interpolate, normalise)
        ▼
X_q (Tq × 100), X_s (Ts × 100)
        │  scripts/train_contrastive.py  (PairSet → collate → ContrastiveSpotter → BCE + 0.3·mil_nce, EMA, checkpoint)
        ▼
models/<run>.pt   (weights + standardisation mean/std + all arguments)
        │  scripts/eval_contrastive.py (sel/dev scores, 4 mirror views)      scripts/learned_exemplar.py (sel/dev exemplars)
        │  scripts/p1_infer_split.py  (val/test scores + exemplars)
        ▼
outputs/predictions/<run>_scores_<split>.csv, <run>_lex_<split>.csv
        │  scripts/fuse_candidates.py (weights + threshold on sel)   or   scripts/fuse_alldata.py (fixed weights, rate-matched)
        ▼
outputs/submission_{val,test}_<TAG>.csv   (validated by src/wpp/submission.py:validate_submission)

evaluation: src/wpp/splits.py (pair / qgroup / source / pair_cv0–4), src/wpp/metrics.py, scripts/cv_evaluate.py
```

## The five most important files

| File | Why it matters | Open first |
|---|---|---|
| `src/wpp/preprocess.py` | video landmarks → the 100 numbers per frame | `featurize` (line 70), `active_range` (53), `_interp` (38) |
| `src/wpp/contrastive.py` | **the model and the contrastive loss** | `SpotEncoder.forward` (43–53), `ContrastiveSpotter.forward` (74–98), `mil_nce` (101–124) |
| `scripts/train_contrastive.py` | training recipe | `PairSet.__getitem__` (53), loss lines 198–201, EMA 205–209, checkpoint 215–218 |
| `scripts/eval_contrastive.py` + `scripts/learned_exemplar.py` | how a score is read at test time | `scores` (eval 37), handedness view (eval 90), `scores_for` (lex 63) |
| `scripts/fuse_candidates.py` | ensemble, fusion, threshold, submission | `zmean` (42), `fused` (93), weight search (103), threshold (106) |

## End-to-end data flow for one pair

```
query.mp4 ─► MediaPipe ─► featurize ─► X_q (Tq×100) ─┐                              ┌─► z_q (Tq×256), v_q (256)
                                                      ├─► standardise ─► SpotEncoder ┤   (same weights, domain flag 1 / 0)
sentence.mp4 ─► MediaPipe ─► featurize ─► X_s (Ts×100)┘                              └─► z_s (Ts×256)
      σ = max_t <z_s[t], v_q>   in 4 mirror views ─► handedness score  ─┐
      × 4 models, z-scored with each model's sel statistics, averaged ─► P1
      learned-space exemplars (training sentences of the query)       ─► lex
      fused = 0.75·ECDF(P1) + 0.25·ECDF(lex) ≥ threshold ?  ─► PRESENT / ABSENT
```

## Materials

- `walkthrough/01_problem_and_dataset.md` … `08_ensemble_and_submission.md`: the code walkthrough, one stage per file. Each file gives the code to open, a card for every function, what to run, what you should see, and the questions an evaluator may ask.
- `DEMONSTRATION_CHECKLIST.md`: what to check before the panel.
- `PANEL_DEMO_PLAN.md`: the 10–15 minute live demonstration, with a fallback for every step.
- `visualizations/`: figures produced by the scripts from real data.
- `sample_outputs/`: the captured output of every stage. This is the fallback if something cannot run live.

## Which numbers mean what (never mix them)

| Number | Meaning |
|---|---|
| accuracy 0.715, macro-F1 0.715 (0.71452), AUC 0.803 | 2-seed candidate recipe, **5-fold out-of-fold** over all 25,392 labelled pairs |
| accuracy 0.591 | previous FINAL (SDTW + exemplar) recipe, same 5-fold out-of-fold |
| accuracy 0.719, AUC 0.807 | 4-seed candidate, **fold-0 pair-dev only** (5,034 pairs) |
| 0.669 / 0.611 | single model on held-out broadcasts / unseen query signs |
| official val/test score | **none exists** (labels hidden) |
| a live prediction in stage 7 | one pair; for fold-0 dev pairs and the 4seed system it is a genuine held-out prediction |
