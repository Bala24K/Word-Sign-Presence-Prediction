# 04 — The neural network (`src/wpp/contrastive.py`)

**Run:** `python demo/run_demo.py 5` (CPU, about 12 s) → `sample_outputs/stage5_model.txt`, `visualizations/model_similarity_maps.png`
The script calls the model's **own** sub-modules in the same order as `forward()`, and checks that the result equals `model(...)`. The check prints `max |difference| = 0.00e+00`.

## Architecture as implemented (shapes for the demo pair, batch B = 1)

```
X_q (1×35×100) ──┐                                         ┌── z_q (1×35×256), v_q (1×256)
                 ├─ standardise ─ SpotEncoder (SAME weights) ┤
X_s (1×94×100) ──┘   stem → conv → +pos +dom → Transformer  └── z_s (1×94×256)
                                                                   │
  decision score (inference):  σ = max_t <z_s[t], v_q>   ◄─────────┤
  classifier head (training):  A = z_s z_qᵀ (1×94×35) → trace a (1×94) → MIL window maxima (8) ┐
                               cross-attention c (256) → [c, v_q, c⊙v_q, c−v_q] (1024)          ├→ MLP → logit
  MIL-NCE (training):          σ_ij table over the positives of a batch                          ┘
```

![](../../reports/figures/presentation/fig_p1_architecture.png)

Parameter counts (printed by the script; total **3,952,643**):

| Part | Parameters |
|---|---|
| stem | 91,648 |
| conv + LayerNorm | 41,728 |
| position table | 131,072 |
| domain table | 512 |
| 4 Transformer layers | **3,159,040** |
| norm + pooling | 769 |
| cross-attention | 263,168 |
| head | 264,705 |

## Component cards

### `SpotEncoder.forward(x, lens, domain)` — lines 43–53 (shared by query and sentence)

| Line | Enters | Operation | Leaves | Why |
|---|---|---|---|---|
| 45 | lengths | `mask = arange(T) < lens`: which frames are real (not padding) | B×T bool | videos in a batch have different lengths |
| 46 | B×T×100 | `stem`: Linear 100→256, GELU, Dropout, Linear 256→256, applied to each frame | B×T×256 | lift the 100 hand-made numbers into a learned 256-d space |
| 47 | B×T×256 | residual `Conv1d(256, 256, k=5, groups=8)` + GELU + LayerNorm | B×T×256 | each frame sees frames t−2..t+2: short-range **motion** |
| 48 | B×T×256 | `+ pos[:T]` (learned vector per frame index) `+ dom.weight[domain]` (0 = sentence, 1 = query) | B×T×256 | attention has no notion of order without `pos`; `dom` lets one shared encoder treat studio queries and news sentences slightly differently |
| 49 | B×T×256 | `tf`: 4 pre-norm Transformer layers (8 heads, FFN 1,024), `src_key_padding_mask=~mask`, then LayerNorm | B×T×256 | every frame can use the context of the whole video |
| 50 | B×T×256 | `z = normalize(h) * mask`: unit length | B×T×256 | dot product of unit vectors = **cosine similarity** |
| 51–52 | B×T×256 | `w = softmax(pool(h))`, `v = normalize(Σ w·h)` | v: B×256 | **attention pooling**: one summary vector of the query, weighted towards the frames that matter |

**Self-attention in one sentence:** for each frame, softmax(QKᵀ/√d)·V mixes information from all frames, weighted by learned relevance. 8 heads × 32 dimensions can track different aspects (shape, path). Pre-norm with residual connections keeps 4 layers stable.

**Siamese = the same `self.enc` object** is called twice in `encode()` (lines 69–72): `self.enc(q, ql, 1)` and `self.enc(s, sl, 0)`. Only the domain flag differs. This puts queries and sentences in **one** space, so their similarity means something.

### `ContrastiveSpotter.forward(q, ql, s, sl)` — lines 74–98 (the classifier branch)

| Line | Enters | Operation | Leaves | Why |
|---|---|---|---|---|
| 76 | z_s B×Ts×256, z_q B×Tq×256 | `A = zs @ zq.transpose(1, 2)` | B×Ts×Tq | **frame-to-frame cosine similarity map** |
| 77–78 | A | soft-max over query frames with sharpness `exp(sm_t)` (learned; 5.6 after training), weighted sum of A | trace `a`: B×Ts | for each sentence frame: how well it matches its best query frame(s) |
| 81–85 | a | for windows w ∈ {1, 5, 9, 17, 33}: windowed mean (a `conv1d` with a ones kernel), then **max over time** | 5 numbers | **multi-scale MIL pooling**: the sign is somewhere; one good window decides. Short windows catch a quick sign, long ones a slow one |
| 87–89 | a, A | top-5 mean, mean of a, global max of A | 3 numbers | summary statistics of the alignment |
| 92–94 | v_q, z_s | `xattn(vq, zs, zs)` → c; `[c, v_q, c*v_q, c−v_q]` | 1024 | **interaction branch**: the query vector looks over the sentence frames |
| 95 | 8 + 1024 | `head`: Linear 1032→256, GELU, Dropout, Linear 256→1 | logit B | the trained presence logit (trained with BCE) |

### The decision score used at inference: σ = maxₜ ⟨z_s[t], v_q⟩

It is not a line in `forward()`. It is computed from the embeddings in `scripts/eval_contrastive.py`, `scores()` line 46: `einsum("btd,bd->bt", zs, vq)...max(-1)`. It is also exactly the quantity MIL-NCE trains (contrastive.py line 114). It is chosen over the head **on sel**: for seed 0 at 40 epochs, sel AUC 0.775 vs 0.764.

## What you should see (real output)

```
[3] cosine similarity map A = z_s · z_qᵀ : 1x94x35  (values +0.33 .. +0.91)          ← present pair
[5] MIL pooling: window maxima for widths (1, 5, 9, 17, 33) = 0.839 0.835 0.824 0.761 0.719
[7] head MLP -> logit +3.489 (p = 0.970); check vs model.forward: 0.00e+00
[8] DECISION SCORE σ = +0.882 at sentence frame 68 (~4.5 s)
    ... absent pair (same query): A values +0.02 .. +0.38; logit -3.680 (p = 0.025); σ = +0.313
```

![](../visualizations/model_similarity_maps.png)

**How to interpret it:**

- Same colour scale in both panels. The present pair is bright almost everywhere, with the strongest band around frames 60–70. The absent pair is uniformly dark.
- The map is **not a crisp diagonal**: the learned space makes whole stretches of the sentence resemble the query. The decision only needs the maximum, which is the MIL assumption.
- Honest caveat: no timing labels exist, so we never evaluated *where* the sign is. The "best frame" is an explanation aid, not a validated localisation.

## Published paper vs this code

| | Paper (Apurbo, Ali & Hasan, WSLP 2026; from our notes) | This implementation |
|---|---|---|
| Input | MediaPipe after a YOLOv8 crop | our 100-d MediaPipe features, no crop |
| Encoder | 4-layer Transformer, d = 256, 2.86M parameters | stem + grouped conv + pos + domain + 4-layer Transformer, d = 256, 3.95M parameters |
| Head | cosine map + multi-scale MIL pooling | the same idea plus a soft alignment trace and a cross-attention branch |
| Loss | BCE + 0.3 · MIL-NCE | the same weighting, τ = 0.07, label smoothing 0.1, known-positive masking |
| Decision | — | σ (embedding score) + handedness view + 4 seeds + learned exemplars (our additions) |

No code was released. The implementation is ours, and we do not claim to reproduce the paper's results.

## Evaluator questions

- *Where exactly is the weight sharing?* — "`encode()` calls the same `self.enc` for both inputs. Only the domain index differs."
- *Why unit-length embeddings?* — "So that dot products are cosine similarities, the same comparison as the old system but learned."
- *What does the Transformer add over the convolution?* — "The convolution sees ±2 frames. Attention sees the whole clip, so context decides what a pose means."
- *Why max over time?* — "We don't know where the sign is (multiple-instance learning). One matching moment is enough."
- *Why is the decision not the head's probability?* — "On sel, σ ranked better in every run. It is what the contrastive loss optimises directly, and it has no extra parameters to overfit."
- *Why the domain embedding if the weights are shared?* — "Studio and news videos differ systematically. A learned offset lets the shared encoder compensate without separate encoders."
