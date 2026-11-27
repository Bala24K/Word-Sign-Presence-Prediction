# Contrastive spotter experiments: what works, what does not, and why

_Date: 2026-11-16. Follows `RECOMMENDED_NEXT_STEPS.md` (direction P1). All numbers are internal held-out folds of the labelled training data; **none is an official score**. The previous final system (`models/final_system.json`, `outputs/submission_*_FINAL.csv`) was **not modified**; new candidate files have new names._

> **Update 2026-11-17: reproduced and validated on all labelled data** (`CV_REPRODUCIBILITY_RESULTS.md`).
> - A from-scratch retrain is bit-identical to the original run.
> - In 5-fold out-of-fold validation over all 25,392 labelled pairs, the candidate recipe reaches accuracy 0.715, macro-F1 0.714 and AUC 0.803 (per fold 0.708–0.729), against 0.591 for the FINAL recipe.
> - The sel-chosen fusion weights are identical in all 5 folds.

## 1. Summary

| System (pair protocol, all 5,034 dev pairs) | sel AUC | Dev accuracy | Dev macro-F1 | Dev ROC-AUC |
|---|---|---|---|---|
| Previous final system (A9p + B3 fusion, A9 fallback) | 0.632* | 0.586 | — | 0.623* |
| P1 contrastive spotter, 30 epochs, classifier head (seed 0) | 0.721 | 0.638 | 0.637 | 0.717 |
| P1, 30 epochs, embedding score + handedness view (seed 0) | 0.757 | 0.679 | 0.678 | 0.756 |
| P1, **40 epochs**, embedding score + handedness view (seed 0) | 0.791 | 0.701 | 0.701 | 0.782 |
| P1, 40 epochs, two-seed ensemble | 0.799 | 0.708 | 0.708 | 0.792 |
| **Candidate: 40-epoch two-seed P1 (0.75) + learned exemplars (0.25)** | **0.804** | **0.708** | **0.708** | **0.797** |

\* exemplar-eligible pairs (4,879).

Paired bootstrap on the 4,879 exemplar-eligible dev pairs, candidate vs previous final system: **ΔAUC +0.176 [0.158, 0.192]**, **Δaccuracy +0.120 [0.103, 0.137]**.

All design choices (training length, score type, test-time views, fusion weights, thresholds) were made on the **sel** fold. Robustness checks: a full-length ablation, a second seed, unseen queries (qgroup), and a **new split holding out whole broadcasts**, defined before any result was seen.

## 2. What works, and why

### 2.1 The contrastive objective (MIL-NCE): the decisive change

**What.** One shared Transformer encoder (3.95M parameters; 4 layers, 256-dimensional, 8 attention heads) maps every query frame and every sentence frame to a 256-number vector of length 1, with a learned "query vs sentence" domain embedding. A query is also summarised by an attention-pooled vector v_q. Training adds a **multiple-instance contrastive loss** to the usual yes/no loss:

- inside a batch of 32 pairs, take the positive pairs (about 16);
- for sentence i and query j, the similarity is σᵢⱼ = maxₜ ⟨z_s,i[t], v_q,j⟩: the best-matching moment in the sentence (the "multiple-instance" part, because we don't know where the sign is);
- the loss asks each sentence to be most similar to *its own* query, and each query to its own sentence, among the others in the batch (a softmax over σ/0.07);
- pairs known from **fit** labels to be positive, and repeats of the same query, are never pushed apart.

**Why it matters (measured).** The same model, data and seed trained for the full 30 epochs **without** this term stays at chance the whole time: training loss 0.6931 (= ln 2, a coin flip) from start to finish, training AUC 0.51, dev AUC 0.501. **With** it: training AUC 0.81–0.90, dev AUC 0.72–0.78.

The explanation: a yes/no loss alone gives the network almost no signal about *what* to compare, because with random embeddings every pair looks equally similar through the similarity map. The contrastive term directly teaches "these two clips show the same sign; those do not", which builds a space where similarity means sign identity. This is why all our earlier learned models (L1–L3, and the 16 augmentation runs) failed: they used the yes/no loss only. It matches the published ablation on the same data (Apurbo et al., WSLP 2026).

**Training dynamics.** sel AUC stays flat for about 8 epochs while the contrastive term arranges the space, then rises steadily. Early stopping with patience 5, as in our old trainer, would have stopped every model at epoch 0.

### 2.2 Training long enough (40 instead of 30 epochs)

With a cosine learning-rate schedule, the rate decays to zero at the last epoch. At 30 epochs it decays while the model is still improving. At the same epoch number, the 40-epoch run is already ahead (epoch 24: sel AUC 0.732 vs 0.713), and it plateaus near epoch 33–39 (classifier-head sel AUC 0.764 vs 0.721). Effect on the selected score: sel 0.757 → 0.791, dev accuracy 0.679 → 0.701 (seed 0). It also removed most of the difference between seeds: seed 1 reaches 0.789 / 0.701, against 0.757 / 0.659 at 30 epochs.

### 2.3 Reading the decision from the embedding similarity

The similarity σ = maxₜ ⟨z_s[t], v_q⟩ scores better than the trained classifier head in every run (40 epochs, seed 0: sel 0.775 vs 0.764). It is the quantity the contrastive loss optimises directly. Chosen on sel.

### 2.4 Test-time mirroring and the handedness view

- **Mirror view:** average the score of the pair and of the left-right mirrored pair (both clips mirrored). Two views of the same evidence reduce noise; the model was trained with mirrored pairs, so both views are in-distribution. 40 epochs, seed 0: sel 0.775 → 0.786.
- **Handedness view:** also score with only the query mirrored and with only the sentence mirrored, and keep the larger of the "same-hand" and "swapped-hand" averages. This covers a left-handed dictionary signer matched with a right-handed news signer. A further +0.003 to +0.006 sel AUC in all four pair runs; dev roughly equal or slightly better. Averaging all four views instead *hurts* (sel 0.723 vs 0.751 at 30 epochs): the swapped-hand view is usually wrong and only occasionally the right match, so only the maximum is useful.

### 2.5 Exemplar query expansion in the learned space

For a query, take its positive training sentences (same safeguards as B3: never the target sentence, never a clip from the same broadcast, only folds allowed for the pair being scored). In each one, find the frame most similar to v_q; that frame's embedding is "this sign as performed in news". Then search the target sentence with those news-style instances (minus negatives found the same way). This is the "dictionary → find it in news → search with that" idea of Momeni et al. (2020).

- On its own (40 epochs): sel AUC 0.74, dev 0.74 (the old Euclidean exemplar method: about 0.61).
- In the fusion: sel 0.799 → 0.804, dev AUC 0.792 → 0.797; dev accuracy unchanged (0.708). A small ranking gain.

### 2.6 Seed ensemble

Two independently trained models, each z-scored with its own fixed sel statistics and then averaged: sel 0.791 / 0.789 (single seeds) → 0.799; dev accuracy 0.701 / 0.701 → 0.708. Two models make different mistakes, and averaging cancels part of them.

## 3. Robustness: how much of the gain is real spotting?

| Check | Split | Score | Dev accuracy | Dev AUC | Training-free reference (A9) |
|---|---|---|---|---|---|
| main (30 epochs) | pair (official-like) | P1 seed 0, handedness view | 0.679 | 0.756 | A9p 0.544 / 0.572 |
| main (40 epochs) | pair | P1 seed 0 / seed 1 | 0.701 / 0.701 | 0.782 / 0.784 | — |
| **held-out broadcasts** (30 epochs) | source (new split; dev sentences from broadcasts never seen in training) | P1 seed 0, handedness view | **0.648** | **0.709** | A9 0.542 / 0.564 |
| **held-out broadcasts** (40 epochs) | source | P1 seed 0, handedness view | **0.669** | **0.734** | A9 0.542 / 0.564 |
| **unseen query signs** (30 epochs) | qgroup | P1 seed 0, align + handedness view | **0.611** | **0.665** | A9 0.550 / 0.582 |
| ablation, full 30 epochs | pair | same model, no contrastive loss | 0.499 | 0.501 | — |

- **Held-out broadcasts** cost about 3 points relative to the pair split at 30 epochs (the published paper reports 2.7). A small part of the pair-split score comes from having seen the sentence clips in training; most of it is genuine spotting. The model still beats the training-free A9 by about 10 points there.
- **Unseen signs** are harder: training AUC 0.89 vs dev 0.67, so the model partly memorises the queries it was trained on. P1 still beats A9 by about 6 points. In the candidate system, rows without exemplars (rare or unseen queries) are scored by P1 instead of A9: on the 155 such pair-dev rows, accuracy is 0.61 vs 0.49 for the old fallback (30-epoch model).

### 3.1 Held-out broadcasts with the 40-epoch recipe, and an early-stopping pitfall

With 40 epochs the held-out-broadcast result is accuracy 0.669, AUC 0.734 (sel 0.741). That is 3.2 points below the pair split (0.701 / 0.782), the same gap as at 30 epochs, and 12.7 points above A9. The improvement from longer training therefore also holds where no dev sentence was seen in training.

**Pitfall found and fixed.** The first 40-epoch attempt on this split was stopped after 10 epochs by early stopping (patience 8), with sel AUC near 0.55 and training AUC 0.54, because the contrastive model can stay flat for about 10 epochs before it starts improving. The run was repeated with early stopping disabled; the best-sel-AUC epoch is still selected. The default patience is now 15. The stopped run is kept as `P1b_source_s0_e40_earlystopped` for transparency.

## 4. What does not work (tested)

| Idea | Result | Why |
|---|---|---|
| Yes/no (BCE) loss only, any architecture | chance (L1–L3, 16 augmentation runs, P1 without MIL-NCE for the full 30 epochs) | no learning signal through a random similarity map |
| The old training-free system in the fusion, once P1 is trained for 40 epochs | weight 0 chosen on sel | its evidence is already covered by the stronger learned model (it still helped the 30-epoch model slightly, +0.007 sel) |
| Zoom / shear / side-crop augmentation | no sel gain; worse hand detection on raw frames | zoom is already cancelled exactly by our normalisation |
| Query re-extraction with an upscaled or signer-centred crop | no change in detection (the crop covered the whole frame for all 80 videos; 2× upscaling 50.4% → 50.1% any-hand) | the signer already fills the query frame; resolution is not the problem |
| Averaging all four mirror views | worse (sel 0.723 vs 0.751) | swapped-hand views are usually wrong; only the maximum helps |
| Short early-stopping patience (5) | stopped every earlier model at epoch 0 | the contrastive model needs about 8 epochs before it improves |

**A corrected diagnosis: missing query hands.** Our reports said query hands are detected in only 32% (left) and 46% (right) of frames. That counts resting frames. **During signing (the trimmed frames), at least one hand is detected in 81% of frames: right hand 74%, left 50%.** When a hand is missing, its pose wrist is outside the frame 57% of the time: the hand hangs at the signer's side. Many ISL signs are one-handed, so a missing left hand is often real absence, not a tracker failure. Missing hands are a smaller bottleneck than we claimed (`reports/contrastive/query_hand_detection_active_frames.json`, `hand_detection_study.json`).

## 5. Candidate submission (new files; FINAL files untouched)

`outputs/submission_val_CANDIDATE_P1.csv`, `outputs/submission_test_CANDIDATE_P1.csv` (identical copies of `submission_*_e40ens2_old_p1hand_lex.csv`; the selected weight of the old system is 0).

- 1,413 rows each, official columns and order, test duplicate kept, all 0/1 (`validate_submission` passes).
- Predicted positive rate 0.476 (val) / 0.465 (test). Agreement with the FINAL files 62%.
- The P1 models were trained on the **fit** fold only (70% of training pairs), so these predictions come from exactly the models that were evaluated. Retraining on all labelled pairs would probably help slightly but could not be evaluated; that is a deliberate trade-off.
- Learned exemplars for val/test use all training labels as the pool, with the same safeguards.
- The official evaluation portal appears closed (see `RESEARCH_LANDSCAPE.md`), so these files cannot currently be scored officially.

## 6. Reproduce

```bash
source .venv/Scripts/activate
python tests/test_contrastive.py                                                         # 3 tests
for s in 0 1; do
  python scripts/train_contrastive.py --name P1b_pair_s${s}_e40 --protocol pair --seed $s --epochs 40   # ~38 min each
  python scripts/eval_contrastive.py  --name P1b_pair_s${s}_e40          # score types, mirror views, bootstrap
  python scripts/learned_exemplar.py  --ckpt P1b_pair_s${s}_e40          # learned exemplars (sel/dev)
done
python scripts/p1_infer_split.py --runs P1b_pair_s0_e40 P1b_pair_s1_e40                  # val/test scores
python scripts/fuse_candidates.py --p1 P1b_pair_s0_e40 P1b_pair_s1_e40 --score p1_sigma_handmax \
    --lex P1b_pair_s0_e40 P1b_pair_s1_e40 --tag e40ens2_old_p1hand_lex --apply val test
# robustness: --protocol source / qgroup; ablation: --nce-weight 0 --patience 100
```

## 7. Limitations

- Internal folds only. The dev fold was read after each sel-based choice (about 15 configurations compared on sel), so dev numbers may be slightly optimistic. The held-out-broadcast split (§3) is the cleanest check.
- Two seeds per configuration.
- The method is re-implemented from a paper without released code, so details may differ.
- Each model takes about 38 minutes to train on the RTX 4060. The laptop slept during one run; it resumed without effect on the results.
