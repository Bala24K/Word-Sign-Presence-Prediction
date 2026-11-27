# Performance bottleneck analysis

_Date: 2026-11-12. Built only from existing saved results (`reports/error_analysis.json`, `reports/experiments/*`, `reports/augmentation/*`) and published papers; no new experiment was run. **[V]** = measured or verified, **[H]** = hypothesis._

## Where we stand

| System | Protocol | Accuracy | Macro-F1 | ROC-AUC | Source |
|---|---|---|---|---|---|
| Our final fusion (eligible pairs) | pair dev, n = 4,879 | 0.589 | 0.588 | 0.623 | [V] `F1_final_system` |
| Our final policy (all pairs) | pair dev, n = 5,034 | 0.586 | — | — | [V] |
| Our A9 (unseen queries) | qgroup dev, n = 4,239 | 0.550 | 0.548 | 0.582 | [V] |
| Our learned matcher / MIL (BCE only) | qgroup / pair dev | 0.51–0.53 | — | 0.51–0.54 | [V] L1–L3 |
| Johnny et al. 2025 (BCE, joint encoder) | official test | 0.617 | 0.584 | — | [V] paper |
| Apurbo et al. 2026, **with MIL-NCE** | official blind test | **0.727** | **0.720** | — | [V] paper |
| Apurbo et al. 2026, with MIL-NCE | 80:20 pair split | 0.726 | 0.723 | 0.83 | [V] paper |
| Apurbo et al. 2026, **without MIL-NCE** | 80:20 pair split | 0.509 | 0.498 | 0.51 | [V] paper |

Our dev numbers are internal and theirs come from a different (but similar, pair-level) split, so the comparison is indicative, not exact. Still, the gap of more than 10 points is far larger than any difference between protocols. [H]

## Bottleneck 1: the representation and training objective (largest, newly identified)

- **[V]** Our learned models used BCE only. In all 16 augmentation runs and in L1–L3 the best selection epoch was epoch 0, the training loss stayed at 0.687–0.690 (chance = 0.693), and training-pair AUC equalled dev (about 0.52). This is the same failure the 0.72 paper reports when MIL-NCE is removed (AUC 0.51).
- **[V]** Our `PresenceModel` already has most of their architecture: a shared (Siamese) encoder, a frame-to-frame cosine similarity map and a pooling head. What is missing is the **contrastive term**, which explicitly arranges the embedding space so that a query and the matching window of a positive sentence are close. Their training recipe also differs: 30 epochs at lr 3e-4 with cosine decay, an exponential moving average of the weights, label smoothing, and a threshold constrained to a positive rate of 0.35–0.65.
- **[H]** BCE alone gives a nearly flat gradient through a cosine map at initialisation (random embeddings make every pair look equally similar), so the model never leaves chance. MIL-NCE supplies a direct signal: "this query should be closer to *its* positive sentence than to other sentences in the batch".
- **Consequence.** Our report's statement that "the bottleneck is weak input, so a larger learned model would fail too" is not supported. It should be revised once the contrastive experiment has been run (see `RECOMMENDED_NEXT_STEPS.md`).

## Bottleneck 2: missing query hands

- **[V]** Hand detection in cached features: query 32% (left) and 41–46% (right) of frames, against 92–93% for sentences. Another WSLP 2026 team independently measured hands missing in 49.3% of query clips vs 2.8% of sentence clips.
- **[V]** Effect on our system (fused AUC on pair dev): queries with < 40% any-hand detection 0.593 (n = 1,185), 40–70% 0.632 (n = 3,639), > 70% 0.647 (n = 210).
- **[V]** The augmentation study showed that zooming or cropping whole frames makes detection worse, while our earlier 20-video upper-body crop raised it from 56% to 61%. The 0.72 system crops the signer with a person detector before MediaPipe; its detection rates are not reported.
- **[V]** A test-time "zoom" that only removed query hands near the frame edge raised A9 dev AUC by +0.005 (not seen on sel). Unreliable edge hands seem to add noise. [H]
- **[H]** The query videos are 300 × 300 full-body shots, so each hand covers only about 20–30 pixels; MediaPipe's palm detector then works at the edge of its range. Cropping to the upper body and upscaling about 2× is the cheapest fix to test.

## Bottleneck 3: studio-to-news domain gap

- **[V]** Queries are studio dictionary clips (grey background, full body, slow citation form, resting frames); sentences are news clips (upper body, co-articulated, faster). Median query length is 57 frames (34 after trimming), sentences about 70.
- **[V]** Our training-free features are standardised with statistics from **sentence frames only** (`run_baseline.py`, 300 sentence videos), so query frames are z-scored with the wrong mean and variance. No label-free domain alignment (per-domain standardisation, CORAL, whitening) has been tried.
- **[V]** Exemplar spotting, which compares news with news, is our best single method (pair AUC 0.598 vs 0.572 for A9p). This is direct evidence that the domain gap costs performance.

## Bottleneck 4: dependence on training exemplars (pair setting)

| Positive exemplars available | n | Accuracy | Fused AUC |
|---|---|---|---|
| 0 (A9 fallback) | 155 | 0.490 | — |
| 1–2 | 411 | 0.494 | 0.535 |
| 3–5 | 462 | 0.541 | 0.574 |
| 6–8 | 4,006 | 0.604 | 0.644 |

**[V]** With few exemplars the system is at chance. A learned encoder would generalise across queries instead of relying on per-query exemplars. [H]

## Bottleneck 5 (smaller): short sentences and error asymmetry

- **[V]** Fused AUC by sentence length: < 4 s 0.597, 4–6 s 0.621, > 6 s 0.665.
- **[V]** False-negative rate 0.47 vs false-positive rate 0.35: the system misses signs more often than it imagines them.
- **[H]** The labels come from English words in the transcript; a word may be "present" without a clearly isolated sign (for example, it is absorbed into a compound or omitted in ISL grammar). This caps achievable accuracy, but the 0.72 result shows the cap is well above our level.

## What is *not* a bottleneck (tested)

| Idea | Result | Source |
|---|---|---|
| Zoom / shear / side-crop augmentation | no sel gain; worse detection on raw frames | [V] `augmentation_experiment_results.md` |
| Hand down-weighting | calibration gain not reproduced on dev | [V] H_A7 |
| Cosine distance inside exemplar windows | worse on sel | [V] B4 |
| More features (face, velocity, geometry) | within noise in the 0.72 paper's ablation | [V] |
| Larger or deeper models trained with BCE only | chance in our runs and theirs | [V] |

## Evaluation-validity constraints (affect how gains must be measured)

- **[V]** The dev fold was partly reused for earlier design choices (audit finding F1), and a minor calibration pool shift exists (F2).
- **[V]** Val/test labels are hidden; the official portal appears closed.
- **[V]** A label-balance property fixes most blind rows without a model; no experiment may use per-sentence label counts.
- **[H]** For a new model family, a fresh held-out split that no earlier decision has seen (whole source broadcasts held out with a new hash salt) is the cleanest way to report its gain.
