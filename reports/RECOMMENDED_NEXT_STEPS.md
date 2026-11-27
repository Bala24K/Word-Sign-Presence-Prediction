# Recommended next steps

_Date: 2026-11-12. Based on `RESEARCH_LANDSCAPE.md`, `PERFORMANCE_BOTTLENECK_ANALYSIS.md` and `PROPOSED_EXPERIMENTS.md`. Nothing has been implemented; the final system and submissions are untouched._

## The recommendation in four answers

**1. The most promising direction: contrastive training of a small Siamese pose encoder (MIL-NCE).**
A peer-reviewed WSLP 2026 Task 3 paper on exactly our data reports 72.7% accuracy on the official blind test with a 2.86M-parameter pose model, and shows the model is at chance *without* the contrastive loss (AUC 0.51 → 0.83 with it). Our own learned models used BCE only and failed in the same way. Our final system is at about 0.59 accuracy (internal pair dev), so this is the only direction with evidence of a gain larger than 10 points. [V for the paper's numbers; H for whether we reproduce them.]

**2. What to implement first:**
1. **P2**, label-free per-domain normalisation of the training-free matcher (minutes; sets the input normalisation).
2. **P1a**, adding MIL-NCE and the paper's training recipe to our *existing* Siamese `PresenceModel` (one run of about 30 min). This tests the central hypothesis with minimal code.
3. **P3 stage 1**, a detection study of upper-body crop + upscaling on 80 query videos (5 min). It measures hand landmarks directly before anything is re-extracted.

**3. Unlikely to be worth our time:**
- more zoom / shear / crop augmentation (tested: no gain on sel; worse detection on raw frames);
- further tuning of SDTW, s-norm, window sizes or fusion weights (the plateau is the representation, not these knobs);
- larger or deeper models trained with BCE only (chance in our runs and in the published ablation);
- RGB models (BSL I3D, Uni-Sign RGB): another language, heavy re-processing, a non-commercial licence for Uni-Sign;
- Soft-DTW or Drop-DTW in the training-free matcher (small expected gain);
- adding face, velocity or geometry features (within noise in the published ablation);
- WiLoR/HaMeR hand meshes (non-commercial licence, heavy, 3D detail not needed);
- anything that uses per-sentence label counts (the label-balance artefact).

**4. Experiments that could realistically give a meaningful improvement:**

| Experiment | Realistic outcome | Confidence |
|---|---|---|
| P1 MIL-NCE encoder | dev accuracy 0.65–0.72 (published 0.726 on a pair split) | medium: strong external evidence; our features and implementation details may differ |
| P4 learned embeddings in SDTW/exemplars + fusion | a few points on top of P1 | low–medium |
| P3 cropped query re-extraction | +0.01–0.03 AUC for training-free methods; possibly more for P1 | low–medium |
| P2 domain normalisation | 0 to +0.01 AUC | low, but almost free |
| P5 OpenHands probe | uncertain | low |

## Decisions needed from you

1. **Approval for P1 training runs** (each under 45 min; about 2.5–4 h in total if P1a succeeds and P1b/P1c follow).
2. **Approval for P3 stage 2**: re-extracting the 1,410 query videos into a *new* cache folder (`holistic_v2_crop`). The existing features stay untouched, but this is a feature regeneration, which earlier instructions excluded.
3. **New dependencies** only if needed: `onnxruntime-gpu` + `rtmlib` for an RTMW comparison in P3; the OpenHands checkpoint download for P5.
4. **Codabench.** The WSLP 2026 papers say the evaluation portal closed before they were written. Please check whether a post-competition submission phase exists; if it does not, the official score of our submission (or of any improved system) cannot be obtained.

## Corrections our existing documents will need

Do not edit until P1a has run, but plan for it:
- The technical report, study guide (A14, Q28, Q29) and deck say the learned models failed because the input is too weak, and that a Transformer "would face the same problem". External evidence on the same data contradicts this: the failure is better explained by the BCE-only objective. After P1a, replace this with the measured result either way.
- Add the WSLP 2026 leaderboard context (the 0.720 macro-F1 system; the 0.98 entry flagged by the organisers) to the related-work section, clearly separated from our internal dev numbers.
- Cite the independent confirmation of our two data findings (query hands missing; the label-balance artefact) by the organisers and two other teams.

## Evaluation discipline for everything above

- fit for training, sel for every decision, dev once; a fresh broadcast-held-out split for any headline claim;
- seeds: at least 3 for any model that is adopted; report the spread;
- keep the current final system as the comparison baseline, unchanged;
- distinguish internal dev results from the official leaderboard in every document.
