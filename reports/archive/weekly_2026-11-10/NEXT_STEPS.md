# Next steps

Activate the environment: `cd wpp-isl && source .venv/Scripts/activate`

## State at checkpoint (2026-11-10)
- Features are complete and verified (9,329/9,329, 0 failures). **Do not re-extract.**
- No jobs are running. Every experiment in `EXPERIMENT_LOG.md` finished, with artifacts under `reports/experiments/` and `outputs/predictions/`.
- Best: qgroup **A9** (acc 0.550 / AUC 0.582); pair **B2** (acc 0.570 / AUC 0.598); untuned A9p+B2 rank average AUC 0.612.
- Provisional submission files: `outputs/submission_{val,test}_A9_PROVISIONAL.csv`.

## Remaining before final inference is ready (priority order)
1. **Calibrated ensemble (A9 + B2).** Make `run_exemplar.py` also save `sel` scores; fit logistic-regression weights and the threshold on `sel` (pair folds), evaluate once on dev, then write val/test predictions. Estimate: 20 min.
2. **Final submission.** Use the ensemble if it beats B2 on dev accuracy; otherwise use B2 with A9 as fallback for queries that have no train exemplars (5 val / 4 test queries). Refit thresholds on all train pairs.
3. **Wire B2/ensemble into `scripts/predict.py`.** Currently A9 baselines and `.pt` models are supported.
4. Final report `reports/FINAL_REPORT.md`: method, the two protocols, ablation table (`results_table.md`), the artifact finding, limitations.
5. Optional: tune exemplar W/stride/max-ex; cosine metric inside the exemplar SDTW; cohort 100 for A9.

## Commands
```bash
python tests/test_matching.py                # 6 tests
python scripts/summarize.py                  # rebuild results_table.md
python scripts/run_exemplar.py --name B2_exemplar_pair_exclsrc --protocol pair --exclude-same-source
python scripts/predict.py --csv test --bundle models/A9_sdtw_cos_snorm.baseline.json --out outputs/submission_test_A9.csv
```

## Known issues and decisions
- Learned models (simcnn matcher, MIL) underfit and stay below A9 and B2. They are kept as negative results.
- The annotation artifact (sentence label balance, AUC 0.86 with no video) is **not used**. Exploiting it is the user's call.
- Fixed: duplicate test row was expanding merges; `load_split` now always dedupes.

## Rebuilding the presentation package (no experiments are re-run)
```bash
python scripts/make_report_figures.py                       # figures from saved artifacts
PPTX_SKILL_DIR=<pptx skill dir> NODE_PATH=tools/docs/node_modules node tools/docs/build_deck.js
NODE_PATH=tools/docs/node_modules node tools/docs/md_to_docx.js reports/PROJECT_STUDY_AND_PRESENTATION_GUIDE.md reports/PROJECT_STUDY_AND_PRESENTATION_GUIDE.docx
# then open the .docx in Word once and update the table of contents (right-click > Update Field)
```
- Before presenting: fill the title-slide placeholders (name, registration number, department, supervisor, institution, week) in the PPTX and the weekly report.
- Pass `PPTX_SKILL_DIR` only to re-apply theme colours; without it the deck still builds with the same hard-coded colours.
- Gotcha: pptxgenjs lines with negative width or height make PowerPoint reject the file even though validation passes. `build_deck.js` flips lines instead.
