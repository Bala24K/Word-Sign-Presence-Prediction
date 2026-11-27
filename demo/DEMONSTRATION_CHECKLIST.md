# Demonstration checklist

## The day before

- [ ] `.venv/Scripts/python demo/run_demo.py safe` finishes with no "failed" line (about 40 s).
- [ ] `python tests/test_contrastive.py` and `python tests/test_splits.py` print only `ok` lines.
- [ ] `demo/visualizations/` contains: `landmarks_query_*.png`, `landmarks_sentence_*.png`, `features_*.png`, `model_similarity_maps.png`, `prediction_4seed_*.png`, `eval_confusion_roc_threshold.png`.
- [ ] `demo/sample_outputs/` contains one `.txt` per stage (fallback).
- [ ] The two demo videos play: `data/raw/train/train_query_videos/train_query_videos/BCg3zE796A.mp4` and `data/raw/train/train_sentence_videos/train_sentence_videos/nXA9Qpj2z7E_clip_11.mp4`.
- [ ] `python demo/scripts/run_pair_prediction.py --split val --row 0 --system alldata` runs (all-data models finished and audited on 2026-11-19; expected ABSENT, fused 0.2955 vs 0.4368).
- [ ] Official files unchanged (the stage 9 output says "byte-identical ... True").

## Things you must be able to explain without notes

- [ ] The four levels of data: frames → landmarks → 100-d features → standardised model input (walkthrough 03).
- [ ] Where the weights are shared (`encode`, contrastive.py lines 69–72) and why there is a domain embedding.
- [ ] The decision score σ and why it is a maximum over time (MIL).
- [ ] The MIL-NCE table, the temperature and the mask (walkthrough 05).
- [ ] Why BCE alone stays at 0.693.
- [ ] Mirror and handedness views, seed z-mean, learned exemplars, 0.75 / 0.25 fusion, threshold on sel.
- [ ] pair vs source vs qgroup; fold 0 vs 5-fold OOF; 2 seeds vs 4 seeds; no official score.

## Numbers to have ready (and their exact meaning)

| Number | Meaning |
|---|---|
| 0.715 / 0.715 / 0.803 | 2-seed candidate, 5-fold OOF accuracy / macro-F1 / AUC (macro-F1 exactly 0.71452) |
| 0.591 | previous FINAL recipe, 5-fold OOF accuracy |
| +0.123 [0.093, 0.155] | OOF accuracy gain, 95% CI resampling whole query signs |
| 0.719 / 0.807 | 4-seed candidate, fold-0 pair-dev only |
| 0.669 / 0.611 | single model: held-out broadcasts / unseen signs (30 epochs) |
| 0.501 vs 0.717 | dev AUC without vs with MIL-NCE (same model, data, seed) |
| 3,952,643 | model parameters |
| 0.4780 | 4-seed threshold, chosen on sel |

## During the demo

- [ ] Say whether each output is **live** (stages 3, 5, 7) or **from saved predictions** (stages 8–10).
- [ ] For live predictions, read the line "Held out from these models" or the warning before interpreting.
- [ ] Show one error case.
