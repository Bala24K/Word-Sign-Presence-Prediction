# 12–14 minute evaluation-panel demonstration

Open beforehand:
- one terminal in the project folder (Git Bash shown; PowerShell: replace `.venv/Scripts/python` with `.\.venv\Scripts\python.exe`);
- this file;
- `demo/visualizations/` in Explorer;
- `src/wpp/contrastive.py` in the editor.

Every command below was run on 19 November 2026; outputs are in `demo/sample_outputs/`.

| Time | What to show | Exact action | What appears | What to say | What it proves | Limitation to acknowledge |
|---|---|---|---|---|---|---|
| 0–1 | Problem | play the query `BCg3zE796A.mp4` and the sentence `nXA9Qpj2z7E_clip_11.mp4` (paths printed by stage 1) | the two videos | "Is this dictionary sign somewhere in this news sentence? Yes or no. That is a search over time, not translation." | the task is understood | labels come from text, so a word can be present without a clear sign |
| 1–3 | Dataset and input | `.venv/Scripts/python demo/run_demo.py 1` | columns, 25,432 rows / 25,392 unique, balanced, hidden val/test labels, 99.6% video reuse, the positive and negative pair | "Labels belong to pairs; videos recur. That defines how we evaluate." | data facts are real, not slides | no official labels: everything is internal |
| 3–5 | Preprocessing and features | `.venv/Scripts/python demo/run_demo.py 3` then open `visualizations/landmarks_query_BCg3zE796A.png` and `features_*.png` | 15-fps sampling, MediaPipe arrays, overlay with hands at rest undetected, trimming 59 → 36, X (36 × 100) | "Each frame becomes 100 numbers: shoulder-centred body, wrist-relative hand shapes, two visibility flags." | the real extraction code runs live | re-extraction is close but not bit-identical; experiments use the cache |
| 5–8 | Model | open `src/wpp/contrastive.py` at lines 43–53 and 74–98; run `.venv/Scripts/python demo/run_demo.py 5`; open `visualizations/model_similarity_maps.png` | tensor shapes step by step; "check vs forward: 0.00e+00"; similarity maps of the present vs absent pair | "One shared encoder, a 4-layer Transformer, unit-length frame embeddings. The decision is the similarity of the query vector to the best-matching sentence moment." | the explanation is the actual code, verified numerically | re-implementation of a paper's idea, not a reproduction |
| 8–9 | Why it learns | `.venv/Scripts/python demo/run_demo.py 6` (Part B) or open `reports/figures/presentation/fig_p1_nce_ablation.png` | BCE-only stays at 0.693 / AUC 0.50; with MIL-NCE the AUC rises after about 8 epochs | "The yes/no loss never says what to compare; the contrastive loss does." | the key research finding, from real logs | 30-epoch single-seed ablation |
| 9–11 | **Live inference** | `.venv/Scripts/python demo/run_demo.py 7`; then `.venv/Scripts/python demo/scripts/run_pair_prediction.py --query-id BCg3zE796A --sentence-id QZBfmttsurc_clip_15` | per-model views, ensemble, exemplars, fused 0.9455 → PRESENT (true 1); negative 0.0199 → ABSENT (true 0); figure with all 4 models peaking at about 4.5 s | "These pairs are from the held-out fold, so these models never saw them. The score is a percentile; in held-out data, pairs this high were present 98% of the time." | a genuine prediction from saved checkpoints | clear examples chosen by rule; show the error case too (`stage7_prediction_from_videos_error_case.txt`) |
| 11–13 | Evaluation | `.venv/Scripts/python demo/run_demo.py 8`; open `visualizations/eval_confusion_roc_threshold.png` | confusion matrix, 5-fold table, 0.715 vs 0.591, CI [0.093, 0.155], protocol comparison | "Every labelled pair predicted once by models that never saw it. Plus 12 points over our previous system, in every fold." | the headline number is real and robust | pair protocol reuses videos; unseen signs 0.611; 4 seeds measured on fold 0 only |
| 13–14 | Submission and conclusion | `.venv/Scripts/python demo/run_demo.py 9` | validation OK, duplicate row kept, "byte-identical to the official file: True" | "Reproducible end to end. Contributions: the objective finding, a validated contrastive spotter, honest evaluation." | the pipeline produces the official files exactly | no official score exists |

## Fallbacks

| If this fails | Do this |
|---|---|
| a script errors or is slow | show the matching file in `demo/sample_outputs/` (captured real output) and the PNG in `demo/visualizations/` |
| MediaPipe or video decoding (stage 3) | `stage3_video.txt` + the landmark PNGs; stage 4 works from the cached features only |
| no GPU / CUDA problem | nothing changes: every demo stage runs on the CPU by default |
| a checkpoint is missing or still training | stage 5/7 refuse to read it and say so; use `--system 4seed` (complete checkpoints) or the saved outputs |
| the display fails | narrate from `demo/sample_outputs/*.txt` (text only) |
| asked for a pair live | `--split val --row N` works for any of the 1,413 val rows (no label); `--query-id/--sentence-id` for training pairs (say whether it is held out: the script prints it) |

## What not to say

- "Test accuracy 0.715" → say "5-fold out-of-fold accuracy on the labelled training data".
- "0.719 validated" → say "fold 0, four seeds".
- "The model localises the sign" → say "the similarity peaks there; localisation was not evaluated".
- "We reproduced the paper" → say "we implemented its central idea ourselves".
- "The all-data model is better" → say "same recipe, more data; not measurable internally".
