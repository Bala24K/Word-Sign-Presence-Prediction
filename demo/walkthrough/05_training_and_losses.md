# 05 — Training: BCE + MIL-NCE (`scripts/train_contrastive.py`, `src/wpp/contrastive.py`)

**Run:** `python demo/run_demo.py 6` → `sample_outputs/stage6_losses.txt`. **Part A** uses illustrative toy numbers; **Part B** shows real logged training histories.

## Execution order of one training run

1. `main()` (line 119): parse arguments; `torch.manual_seed(seed)`.
2. Folds: `get_folds(tr, protocol)` (line 93) → fit / sel / dev. `assert`s check that no pair is shared between folds. With `--train-on-all`, fit = all 25,392 pairs (lines 164–166).
3. `pos_pairs` (line 167): the set of positive (sentence, query) pairs **from the training labels only**. It is used for the MIL-NCE mask.
4. Standardisation statistics (lines 176–177): mean and std of the frames of the first 500 training sentences, stored in the checkpoint.
5. `PairSet` (line 38) + `collate` (line 72): batches of 32 pairs, padded, with augmentation in `__getitem__` (lines 53–70):
   - query speed × 0.8–1.25 and sentence × 0.9–1.1;
   - mirror **both** clips with probability 0.5;
   - noise of 0.02 / 0.01;
   - `_drop_hand`: blank one query hand with probability 0.1.
6. Optimiser and schedule: AdamW, learning rate 3e-4, weight decay 0.02 (line 185); 5% warm-up, then cosine to 0 (line 187).
7. Per batch (lines 194–210):
   - forward with `return_emb=True` → logit, z_s, mask, v_q;
   - **loss** (lines 198–201);
   - backward; gradient clipping at 1.0 (line 203);
   - step;
   - **EMA** update (lines 205–209): a smoothed copy of the weights, decay 0.999.
8. Per epoch: score the sel fold with the EMA model → sel AUC (lines 211–212). **Save the checkpoint when sel AUC improves** (line 215; all-data runs save every epoch and keep the last).
9. After training: threshold on sel, dev metrics once, `config.json` and `metrics.json` (with the per-epoch history).

## The two losses (lines 198–201)

```python
yt = y * (1 - a.smooth) + 0.5 * a.smooth                       # label smoothing 0.1: 1 -> 0.95, 0 -> 0.05
lb = F.binary_cross_entropy_with_logits(logit.float(), yt)     # BCE on the classifier head
ln = mil_nce(zs.float(), sm, vq.float(), y, sids, qids, pos_pairs, a.tau)
loss = lb + a.nce_weight * ln                                  # nce_weight = 0.3, tau = 0.07
```

### `mil_nce(zs, sm, vq, y, sids, qids, pos_pairs, tau)` — contrastive.py lines 101–124

1. **Purpose:** each positive sentence in the batch must be most similar to its *own* query, and each query to its own sentence.
2. **Inputs:** `zs` B×Ts×256, `sm` B×Ts mask, `vq` B×256, labels `y` (B), IDs, the training positive set, τ.
3. **Inside:**
   - keep the P positive rows (line 110);
   - `sig[i, j] = max_t <z_s,i[t], v_q,j>` (line 114) → a P×P table; the max over t is the multiple-instance part;
   - mask (lines 117–121): off-diagonal cells where query j is the same query as row i, or (sentence i, query j) is a known training positive;
   - cross-entropy of `sig / τ` (masked, line 122) over rows and over columns, averaged (line 124).
4. **Output:** a scalar loss. It is 0 if a batch has fewer than 2 positives.
5. **Consumed by:** `loss.backward()`; gradients flow into the shared encoder.
6. **Why:** it gives the encoder a direct signal about **what** makes two clips the same sign.
7. **Point out:** the mask uses training labels only. Without it, real matches inside a batch would be pushed apart.

## Why BCE alone failed and MIL-NCE fixed it

- **BCE only:** at the start, the embeddings are random, so every pair looks equally similar through the similarity map. The gradient only says "this pair should score higher or lower", and no consistent direction emerges. The loss stays at ln 2 = 0.693, which means "coin flip".
- **MIL-NCE:** "this sentence matches *this* query, not those 15 others in the batch." That forces features that identify the sign. Once such a space exists, the BCE head has something to read.
- With random embeddings, MIL-NCE starts at about ln(number of positives). The toy example shows ln 3 = 1.0986; the real logs start at about 2.5 (about 16 positives per batch).

## What you should see (real output)

**Part A (illustrative):** the hand-computed MIL-NCE equals `mil_nce(...)` exactly: 0.0242. Masking the hard negative (s2, q0) lowers it to 0.0034.

**Part B (real logs):** the same model, data and seed for 30 epochs; only `nce_weight` differs.

```
  epoch |  with MIL-NCE: bce   nce   sel AUC |  BCE only: bce    sel AUC
     1  |            0.6936 2.534  0.516  |        0.6936   0.508
     9  |            0.6925 2.147  0.557  |        0.6932   0.496
    13  |            0.6659 2.019  0.620  |        0.6932   0.489
    30  |            0.5667 1.539  0.721  |        0.6931   0.507
  final dev: with MIL-NCE acc 0.637 AUC 0.717 (head) | BCE only acc 0.499 AUC 0.501
```

![](../../reports/figures/presentation/fig_p1_nce_ablation.png)

**How to interpret it:**

- With MIL-NCE, sel AUC is flat for about 8 epochs, then rises. This is why early stopping with short patience was dangerous: it stopped earlier models at epoch 0.
- BCE alone never leaves ln 2.
- The 40-epoch validated runs kept their best-sel epoch: 39, 35, 39, 37 (last epoch within 0.0004 AUC).

## Real hyperparameters (`reports/experiments/P1b_pair_s0_e40/config.json`)

batch 32 · lr 3e-4 · weight decay 0.02 · d 256 · 4 layers · dropout 0.1 · nce_weight 0.3 · τ 0.07 · smoothing 0.1 · EMA 0.999 · 40 epochs · about 36 min on the RTX 4060 (fit fold) or about 47 min (all data)

## Evaluator questions

- *Why two losses?* — "MIL-NCE builds the embedding space; BCE trains the head that reads the similarity map. Without MIL-NCE the model stays at chance."
- *What is τ?* — "A divisor that sharpens the softmax. 0.07 pushes hard to separate the true pair from near-misses."
- *Why EMA?* — "Averaged weights are smoother and evaluate more stably than the raw last step."
- *How is the checkpoint chosen?* — "The epoch with the best AUC on the sel fold, never dev. In all-data runs there is no sel, so the last of 40 epochs is kept."
- *Could MIL-NCE leak labels?* — "It uses only training-batch positives, and the training-fold labels for the mask."
