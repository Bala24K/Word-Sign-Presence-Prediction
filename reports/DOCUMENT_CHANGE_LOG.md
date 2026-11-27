# Document change log — 19 November 2026

This log covers the upgrade of the study, presentation, viva, demo and report documents, plus the documents touched by the all-data candidate. **No model code, training configuration, prediction or submission CSV was changed by the documentation work.** All numbers in the new documents were re-read from the result files (JSON/CSV) in the repository; nothing was copied forward unchecked.

Backups of every overwritten document: `reports/archive/pre_docs_upgrade_2026-11-19/`.

## 0. Inventory before editing (Phase 1, state on 19 November before any change)

| Document | Purpose | Status found | What had to change |
|---|---|---|---|
| `reports/PROJECT_STUDY_AND_PRESENTATION_GUIDE.md` / `.docx` | beginner study guide, slide script, viva bank | **substantially outdated**: described the training-free SDTW + exemplar system as the final model; 13-slide script; 45 questions | restructure into Parts A–F; current contrastive model as main; history kept and labelled |
| `reports/DEMO_AND_VIVA_GUIDE.md` | live demo commands, viva bank | **substantially outdated**: demo of the FINAL CLI only (10 November) | demo of the current pipeline; verified commands; requirements, errors, fallback |
| `reports/WSLP_2026_Technical_Report.md` / `.docx` | technical report | **substantially outdated**: training-free system as the result; claim that learned models fail because the input is weak | rewrite around the contrastive system, 5-fold validation, ablation, limitations |
| `reports/WSLP_Weekly_Progress_Presentation.pptx` | supervisor deck with notes | **substantially outdated**: 13 slides on the training-free system | 14 slides following the requested 13-point story, figures from the JSONs |
| `reports/PROJECT_STATUS.md` | project status | **partially outdated**: contrastive results present, but deliverables table, date and one rounding wrong | all-data section, deliverables, rounding |
| `reports/EXPERIMENT_LOG.md` | chronological experiment table | current up to the improvement experiments | add the all-data rows |
| `reports/IMPROVEMENT_EXPERIMENTS.md` | X1–X6 experiments | current; all-data retrain listed as a next step | mark the retrain as done |
| `reports/CV_REPRODUCIBILITY_RESULTS.md` | exact reproduction and 5-fold CV | current, two rounding errors | erratum |
| `reports/CONTRASTIVE_EXPERIMENT_RESULTS.md` | contrastive experiments of 16–17 November | current as a dated record; prints macro-F1 0.714 | none (dated record; erratum in §2 applies) |
| Scripts: `src/wpp/contrastive.py`, `preprocess.py`, `extract.py`, `splits.py`, `metrics.py`, `scripts/train_contrastive.py`, `eval_contrastive.py`, `learned_exemplar.py`, `p1_infer_split.py`, `fuse_candidates.py` | implementation | source of truth | read only; line numbers cited in the guide and `demo/walkthrough/` |

## 1. Documents changed

| Document | Change | Backup |
|---|---|---|
| `reports/PROJECT_STUDY_AND_PRESENTATION_GUIDE.md` | Rewritten. Parts A (foundations), B (journey, with [HISTORICAL] / [REJECTED] markers), C (current model, with code references), D (results, with fold-0 vs 5-fold and 2- vs 4-seed separated), E (14-slide script), F (85 viva questions), glossary and repository map. Includes C12 / D9 on the all-data candidate. | yes |
| `reports/PROJECT_STUDY_AND_PRESENTATION_GUIDE_2026-11-19.docx` | **New file name.** The old `.docx` was open in Word (locked), so it was not overwritten; the new DOCX was written beside it. Replace the old file manually after closing Word, if wanted. | old file untouched |
| `reports/WSLP_2026_Technical_Report.md` / `.docx` | Rewritten around the contrastive system: method, 5-fold validation, robustness, ablation, rejected experiments, threats to validity (17.1), submission candidates (18), references [1–22]. | yes |
| `reports/WSLP_Weekly_Progress_Presentation.pptx` | Rebuilt as 14 slides with speaker notes; figures and numbers read from the JSONs by `tools/docs/build_deck.js`; closing slide names both candidates. Rendered and checked slide by slide. | yes (pptx and build script) |
| `reports/DEMO_AND_VIVA_GUIDE.md` | Rewritten as the entry point to `demo/`; every command re-run on 19 November except the historical FINAL CLI (dated 10 November). Viva bank moved to the guide Part F. | yes |
| `reports/REVISION_SHEET.md` | New one-page sheet. | new |
| `reports/PROJECT_STATUS.md` | New all-data section; macro-F1 rounding corrected; deliverables table updated; date. | yes |
| `reports/EXPERIMENT_LOG.md` | Two rows: all-data training, all-data candidate. | yes |
| `reports/IMPROVEMENT_EXPERIMENTS.md` | §4 marks the all-data retrain as done, with a link. | yes |
| `reports/CV_REPRODUCIBILITY_RESULTS.md` | Erratum section appended (original text unchanged). | yes |
| `reports/alldata/ALLDATA_CANDIDATE.md` | New: all-data candidate, threshold rule, audit, limitations, reproduction. | new |
| `reports/figures/presentation/fig_p1_*.png` | Five new figures (`scripts/make_p1_figures.py`). | new |
| `demo/` | New hands-on teaching and demonstration system. | new |
| `tests/test_splits.py` | Added a `__main__` runner so it can be run like the other test files (tests unchanged). | yes |
| `scripts/explain_pair.py` | Explanation tool written during this upgrade. Fixed `--cpu` on machines without a GPU (`map_location`); retested CPU-only: all-data val row 0 reproduces the saved score (0.2947, MATCH). Not model code. | yes |

**Second pass (later on 19 November)**, after checking each phase against the task:
- Guide Part F: a *Deeper* explanation was added to the 75 questions that had only a spoken answer, so all 85 now have both; Q48 corrected (all-data training took about 52 minutes per model, not 47).
- `DEMO_AND_VIVA_GUIDE.md`: added requirements (software versions, hardware, data and model files), generated files, how to verify a submission, how to explain a prediction, the no-GPU fallback, and common runtime errors.
- This log: inventory (§0), documents left unchanged (§5), facts not verified (§6).

## 2. Errata (rounding and labelling errors found in earlier documents)

| Value | Was | Correct | Source checked |
|---|---|---|---|
| 5-fold OOF macro-F1 of the candidate | 0.714 | **0.715** (exact 0.71452) | `reports/cv/cv_summary.json` |
| Fold 3 candidate AUC | 0.797 | **0.796** (exact 0.79647) | `reports/cv/cv_summary.json` |
| Pooled FINAL macro-F1 (draft revision sheet) | 0.587 (the per-fold mean) | **0.589** (pooled) | `reports/cv/cv_summary.json` |
| 4-seed predicted positive rate on fold-0 dev (draft) | 0.506 (this is the base rate) | **0.527** | recomputed from saved scores and threshold 0.4780 |
| Pose re-extraction difference (draft demo) | "max 0.12–0.26" (all 33 body points, incl. unused legs) | median 0.0028 / 95th percentile 0.0142 (query), 0.0013 / 0.0082 (sentence), over the 7 body points the features use | `demo/scripts/inspect_video.py` |

The first two are now noted in `CV_REPRODUCIBILITY_RESULTS.md`; the other three only existed in drafts of this upgrade. The macro-F1 0.714 also appears in `CONTRASTIVE_EXPERIMENT_RESULTS.md` (line 7), left unchanged as a dated record.

## 3. Discrepancies documented rather than resolved

- **Checkpoint epoch.** The validated models keep the best-sel epoch (39 / 35 / 39 / 37); the all-data models keep the last epoch (39). The validated checkpoints do not store their epoch, so the demo prints "best sel AUC (not stored)".
- **All-data threshold.** The specification asked for a rate around 0.52; this was implemented literally per split (val 0.5322, test 0.5177) and the evidence for the rule is in `reports/alldata/calibration_check.json`.
- **Landmark re-extraction is not bit-identical** to the cached features (MediaPipe tracking state); experiments use the cache, and the demo says so.

## 4. Final consistency audit

| Check | Result |
|---|---|
| Placeholders (`<<…>>`, TODO, TBD) in new documents | none |
| Stale "0.714", "13-slide", "45 questions", "0.587" | none (remaining "0.714…" strings are exact values such as 0.71446) |
| Image links in guide and report | all resolve |
| Numbers re-read from JSON: 0.7146 / 0.71452 / 0.8031, 0.591 / 0.589, +0.123 [0.093, 0.155], fold-0 4-seed 0.7187 / 0.807, thresholds 0.4780 / 0.4368 / 0.4387 | match |
| Unit tests | 30/30 pass |
| `demo/run_demo.py safe` | exit 0, no failures |
| Protected files (21: FINAL, CANDIDATE_P1, CANDIDATE_P1_4seed, `final_system.json`, validated checkpoints) | byte-identical |
| All-data audit | 12/12 PASS |
| AI attribution in any new file | none |

## 5. Documents intentionally left unchanged

Dated records that describe what was known at the time; changing them would rewrite history. The current documents above supersede them where they disagree.

| Document | Why unchanged |
|---|---|
| `reports/CONTRASTIVE_EXPERIMENT_RESULTS.md` | dated record of 16–17 November (rounding note in §2) |
| `reports/FINAL_REPRODUCIBILITY_AUDIT.md`, `reports/inference_audit.md`, `reports/audit_checks.json` | audit of the training-free FINAL system, still valid for it |
| `reports/WEEKLY_PROGRESS_REPORT.md` | last week's report, as submitted |
| `reports/RESEARCH_LANDSCAPE.md`, `PERFORMANCE_BOTTLENECK_ANALYSIS.md`, `PROPOSED_EXPERIMENTS.md`, `RECOMMENDED_NEXT_STEPS.md`, `NEXT_STEPS.md` | planning documents of 10–12 November; they contain the input-bottleneck hypothesis that the ablation later disproved (explained in guide Q34 and Part B) |
| `reports/baseline_investigation.md`, `dataset_audit.md`, `feature_verification.md`, `split_leakage_report.md`, `results_table.md`, `augmentation_*.md` | data and baseline facts, still correct |
| all model code, configurations, predictions and submission CSVs | out of scope by rule |

## 6. Facts that could not be verified

- **The published paper's architecture details.** Only what our literature notes record is used (guide C13); we had no code from the authors.
- **That labels come from English text.** This is an inference from the annotation shortcut, stated as "probably" everywhere.
- **That the official portal is closed.** We say "appears closed".
- **The FINAL CLI run.** It was not re-run on 19 November (last verified 10 November; dated in the demo guide).
- **Visual layout of the two regenerated `.docx` files.** They were generated by the same converter as before but not opened (Word had the guide open); the deck was rendered and checked slide by slide.
- **Localisation.** "The best moment is where the sign is" cannot be verified without timing labels; always stated as an explanation aid.

## 7. Recommended study order

1. **Guide Part A**: the foundations (what the task is, landmarks, embeddings, losses, evaluation).
2. **Guide Part C**: the current model, with `demo/walkthrough/01`–`08` open beside it, running each stage.
3. **Guide Part D**: the results and what each number means.
4. **Guide Part B**: the journey (why the earlier systems failed); read once.
5. **Guide Part E**: the 14-slide script, with the deck open.
6. **Guide Part F**: the viva questions; answer aloud, then compare.
7. **`reports/REVISION_SHEET.md`**: the night before, and once more before the viva.
