# Last-minute revision sheet — WSLP 2026 Task 3 (WPP, ISL)

**One page. All numbers internal (held-out folds of the labelled training CSV), never official. Details: `PROJECT_STUDY_AND_PRESENTATION_GUIDE.md`.**

**Task.** Query sign video Q + sentence video S → `is_present` 1/0. Score g(Q, S) ≥ τ, τ chosen on training folds. Hard because: unknown position/speed, coarticulation, different signers and hands, studio-vs-news gap.

**Data.** 25,432 train rows → **25,392 unique pairs** (40 duplicates, no conflicts), balanced; 1,410 query + 7,857 sentence videos (pairs dependent). Val/test 1,413 rows each, **labels hidden** (test has 1 duplicate row, kept). 99.6% of val queries occur in train, no pair repeats. **Annotation shortcut 0.780 without video: never used.**

**Features (unchanged since the start).** MediaPipe Holistic, ~15 fps, 9,329/9,329 videos. 100 numbers/frame = body 14 (shoulder-centred, shoulder-width units) + 2 × 42 wrist-relative hand shapes + 2 visibility flags; idle query frames trimmed (57 → 34); gaps interpolated; standardised. Query hands during signing: ≥ 1 hand in **81%** of frames (old 32/46% counted rest frames).

**History [HISTORICAL].** A9 = subsequence DTW + cosine + s-norm (unseen signs 0.550 / AUC 0.582). B3 exemplars (news vs news). FINAL = 0.25·A9 + 0.75·B3 percentile fusion → **0.586** fold 0, **0.591** 5-fold. BCE-only neural models: loss stuck at **ln 2 = 0.693** → chance. First conclusion "input too weak" was **wrong**.

**Insight.** WSLP 2026 paper (Apurbo, Ali & Hasan): without MIL-NCE → chance. Our own ablation: same model/data/seed, BCE only dev AUC **0.501**; BCE + MIL-NCE **0.717** (head) / **0.756** (σ). BCE never says *what* to compare; contrastive loss does.

**Current model [CURRENT].** Shared (Siamese) encoder: stem → grouped temporal conv (k = 5) → + learned position + domain embedding → 4-layer pre-norm Transformer (d = 256, 8 heads) → unit-length frame vectors z; attention-pooled query vector v_q. 3.95M parameters.
- **Decision score** σ = maxₜ ⟨z_s[t], v_q⟩ (best moment = MIL).
- **Head (training signal):** cosine map A = z_s z_qᵀ → soft alignment trace → multi-scale window maxima (1–33 frames) + cross-attention → BCE.
- **MIL-NCE:** positives in a batch; σᵢⱼ table; each sentence picks its query and vice versa; τ = 0.07; known positives masked (fit labels only). **L = BCE (smoothing 0.1) + 0.3·MIL-NCE.**
- **Training:** batch 32, AdamW 3e-4, wd 0.02, warm-up + cosine, EMA 0.999, 40 epochs, augment (speed, mirror both, noise, drop one query hand 10%); flat ~8 epochs then rises.
- **Inference:** handedness view max((P+M)/2, (QM+SM)/2); 4 seeds z-scored with own sel stats and averaged; learned-space exemplars (same safeguards as B3); fused = 0.75·ECDF(P1) + 0.25·ECDF(lex); old system weight 0 (all folds).

**Results.**

| What | Accuracy | Macro-F1 | AUC |
|---|---|---|---|
| **5-fold OOF, 2 seeds** (all 25,392 pairs) | **0.715** | **0.715** | **0.803** |
| 5-fold OOF, previous FINAL recipe | 0.591 | 0.589 | — |
| Fold 0, 4 seeds (CANDIDATE_P1_4seed) | 0.719 | 0.718 | 0.807 |
| Held-out broadcasts, 1 model | 0.669 | — | 0.734 |
| Unseen signs (qgroup), 1 model, 30 ep. | 0.611 | — | 0.665 |

Δ OOF accuracy **+0.123**, 95% CI [0.093, 0.155] by query; wins in all 5 folds (0.708–0.729); same weights every fold. 4 vs 2 seeds +1.1 [0.3, 1.9], **fold 0 only**. Note: earlier reports printed macro-F1 0.714; the exact value 0.71452 rounds to 0.715.

**Rejected.** Larger model (0.628), s-norm on σ (10/10 worse), speed TTA (±0.001), averaging all 4 views, stacking (+1.6 apparent = video-fingerprint label prior; +0.4–0.7 video-disjoint). Earlier: augmentation, crop re-extraction, hand down-weighting, cosine exemplars.

**All-data candidate.** Same 4-model recipe retrained on all 25,392 pairs (40 epochs, last epoch). Threshold rate-matched to the 4-seed file per split (val 0.4368 @ 53.2%, test 0.4387 @ 51.8%). Agreement with 4-seed 87% / 86%, Spearman 0.91. Audit 12/12 PASS, re-run byte-identical. **Not measurable** — say "same recipe, more data".

**Never claim.** An official/leaderboard score · 0.780 as performance · 4-seed result as 5-fold validated · that we reproduced the paper · that the all-data model is measured better.

**Limitations.** Internal only; pair protocol reuses videos; unseen signs harder; labels from text; re-implementation without code; determinism hardware-specific.
