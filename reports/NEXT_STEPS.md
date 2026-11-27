# Next steps

Activate the environment: `cd wpp-isl && source .venv/Scripts/activate`

## State (2026-11-10)
- The project deliverables are complete: final system, FINAL submissions, technical report, 13-slide deck and study guide.
- No jobs are running. Do not re-extract features (9,329/9,329 done).

## Supervisor demo
Follow `reports/DEMO_AND_VIVA_GUIDE.md` (all commands tested; batch val inference takes about 4.5 min, a single pair about 18 s).

## Things the user must do personally
1. Fill the placeholders (name, registration number, department, supervisor, institution, dates) on slide 1, on the technical report title page and in `WEEKLY_PROGRESS_REPORT.md`.
2. Submit `outputs/submission_test_FINAL.csv` (and val, if required) to Codabench. Submission is an external action, not done here.
3. If your institution has strict rules about showing dataset frames (CC BY-NC-ND 4.0), review slide 12 and the report figure `fig_domain_gap.png`.

## Reproduce
```bash
python tests/test_matching.py && python tests/test_final.py
python scripts/audit_final.py                                # independent audit -> reports/audit_checks.json
python scripts/final_system.py --exemplar-runs B3_exemplar_det_euclid B4_exemplar_det_cosine   # calibration + FINAL csvs
python scripts/predict.py --csv test --bundle models/final_system.json --out outputs/verify_submission_test_FINAL.csv
python scripts/write_inference_audit.py && python scripts/error_analysis.py && python scripts/summarize.py
python scripts/make_report_figures.py
PPTX_SKILL_DIR=<pptx skill dir> NODE_PATH=tools/docs/node_modules node tools/docs/build_deck.js
NODE_PATH=tools/docs/node_modules node tools/docs/md_to_docx.js reports/WSLP_2026_Technical_Report.md reports/WSLP_2026_Technical_Report.docx "WSLP 2026 Task 3 · Technical report"
NODE_PATH=tools/docs/node_modules node tools/docs/md_to_docx.js reports/PROJECT_STUDY_AND_PRESENTATION_GUIDE.md reports/PROJECT_STUDY_AND_PRESENTATION_GUIDE.docx
# open each .docx in Word once and update the table of contents
```

## Future research (if continued)
1. Query hand landmarks: hand-crop re-detection or another detector (the probe gave 0.56 → 0.61).
2. Pretrained sign or pose representations to reduce the studio-vs-news gap.
3. Stronger fallback for queries without exemplars (A9 is at chance on rare queries, n = 155).
4. Weighted multi-exemplar scoring: performance rises steeply with the number of exemplars.

## Known gotchas
- pptxgenjs lines need non-negative width/height (`build_deck.js` flips them); otherwise PowerPoint rejects the file.
- In Git Bash heredocs, avoid backslashes in inline Python; use script files.
- Windows console (cp1252) cannot print some Unicode characters; the scripts write UTF-8 files instead.
