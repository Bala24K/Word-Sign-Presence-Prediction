"""Stage 5: the neural network, traced tensor by tensor on one real pair (CPU, complete checkpoint only).

  python demo/scripts/inspect_model.py                               # validated seed-0 model, the demo's pair
  python demo/scripts/inspect_model.py --run P1b_pair_s1_e40 --query Q --sentence S

It calls the model's OWN sub-modules (model.enc.stem, model.enc.conv, model.enc.tf, model.xattn, model.head ...)
in the same order as SpotEncoder.forward and ContrastiveSpotter.forward (src/wpp/contrastive.py), prints every
shape, and checks that the hand-traced result equals the model's own forward() output. Writes
demo/visualizations/model_similarity_maps.png (cosine similarity maps + alignment traces for a positive and a
negative pair of the same query).
"""
from __future__ import annotations

import argparse

from _common import VIS, banner, example_pairs, load_model

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.preprocess import FeatConfig  # noqa: E402

torch.set_grad_enabled(False)


def sh(t):
    return "x".join(map(str, tuple(t.shape)))


def encode_traced(enc, x, lens, domain, verbose):
    """Mirror of SpotEncoder.forward (contrastive.py lines 43-53) using the module's own layers."""
    T = x.shape[1]
    mask = torch.arange(T)[None] < lens[:, None]
    h = enc.stem(x)
    if verbose: print(f"   stem (Linear 100->256, GELU, Linear 256->256) : {sh(x)} -> {sh(h)}")
    c = enc.conv((h * mask[..., None]).transpose(1, 2)).transpose(1, 2)
    h = h + enc.conv_norm(F.gelu(c))
    if verbose: print(f"   + residual grouped Conv1d(k=5, groups=8), LayerNorm : {sh(h)}   (each frame now sees t-2..t+2)")
    h = h + enc.pos[:T][None] + enc.dom.weight[domain][None, None]
    if verbose: print(f"   + learned position pos[:{T}] {sh(enc.pos[:T])} + domain embedding dom[{domain}] ({'query' if domain else 'sentence'})")
    h = enc.norm(enc.tf(h, src_key_padding_mask=~mask))
    if verbose: print(f"   4-layer Transformer (self-attention, 8 heads) + LayerNorm : {sh(h)}")
    z = F.normalize(h, dim=-1) * mask[..., None]
    w = enc.pool(h).squeeze(-1).masked_fill(~mask, -1e4).softmax(-1)
    v = F.normalize((w[..., None] * h).sum(1), dim=-1)
    if verbose:
        print(f"   z = h / ||h||  (unit-length frame embeddings) : {sh(z)};  ||z[0,0]|| = {z[0, 0].norm():.3f}")
        print(f"   attention pooling: weights w {sh(w)} (sum {w.sum():.3f}, largest on frame {int(w.argmax())}) -> v {sh(v)}")
    return z, v, mask, w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default="P1b_pair_s0_e40")
    ap.add_argument("--query"); ap.add_argument("--sentence")
    a = ap.parse_args()
    model, ck = load_model(a.run, "cpu")
    ex = example_pairs()
    pairs = [(a.sentence, a.query, None)] if a.query else [ex["clear_pos"], ex["clear_neg"]]
    banner(f"STAGE 5 · {a.run}: ContrastiveSpotter (src/wpp/contrastive.py)")
    tot = sum(p.numel() for p in model.parameters())
    for name, mod in [("enc.stem", model.enc.stem), ("enc.conv + conv_norm", torch.nn.ModuleList([model.enc.conv, model.enc.conv_norm])),
                      ("enc.pos (position table)", None), ("enc.dom (domain table)", model.enc.dom), ("enc.tf (4 Transformer layers)", model.enc.tf),
                      ("enc.norm + enc.pool", torch.nn.ModuleList([model.enc.norm, model.enc.pool])), ("xattn (cross-attention)", model.xattn),
                      ("head (MLP)", model.head)]:
        n = model.enc.pos.numel() if mod is None else sum(p.numel() for p in mod.parameters())
        print(f"  {name:32s} {n:>9,d} parameters")
    print(f"  {'sm_t (soft-max sharpness)':32s} {1:>9,d}   -> total {tot:,} parameters; trained args: d={ck['args']['d']}, layers={ck['args']['layers']}, "
          f"epoch kept={ck.get('epoch', 'best sel AUC (not stored)')}")
    store = FeatureStore(FeatConfig()); mu, sd = ck["mean"], ck["std"]
    maps = []
    for k, (s, q, y) in enumerate(pairs):
        xq = torch.from_numpy(store.get("query", q))[None]; xs = torch.from_numpy(store.get("sentence", s))[None]
        ql, sl = torch.tensor([xq.shape[1]]), torch.tensor([xs.shape[1]])
        xq, xs = (xq - mu) / sd, (xs - mu) / sd
        v = k == 0
        banner(f"pair {k + 1}: query {q} + sentence {s}" + (f"   (true label {y})" if y is not None else ""))
        print(f"input (standardised): query {sh(xq)}, sentence {sh(xs)}")
        print("[1] SHARED encoder on the query (domain 1):"); zq, vq, qm, wq = encode_traced(model.enc, xq, ql, 1, v)
        print("[2] the SAME encoder (same weights) on the sentence (domain 0):"); zs, vs, sm, _ = encode_traced(model.enc, xs, sl, 0, v)
        zq2, vq2, _ = model.enc(xq, ql, 1); zs2, _, _ = model.enc(xs, sl, 0)
        print(f"    check vs SpotEncoder.forward: max |difference| = {max((zq - zq2).abs().max(), (zs - zs2).abs().max(), (vq - vq2).abs().max()):.2e}")
        A = zs @ zq.transpose(1, 2)
        print(f"[3] cosine similarity map A = z_s · z_qᵀ : {sh(A)}  (sentence frames x query frames; values {A.min():+.2f} .. {A.max():+.2f})")
        a_ = (A.masked_fill(~qm[:, None, :], -1e4) * model.sm_t.exp()).softmax(-1).mul(A).sum(-1)
        print(f"[4] alignment trace a_t = soft-max over query frames (sharpness exp(sm_t) = {model.sm_t.exp():.1f}) : {sh(a_)}; best frame {int(a_.argmax())}")
        feats = []
        for w in model.scales:
            ker = torch.ones(1, 1, w); smf = sm.float()
            num = F.conv1d((a_ * smf)[:, None], ker, padding=w // 2)[:, 0]; den = F.conv1d(smf[:, None], ker, padding=w // 2)[:, 0].clamp_min(1)
            feats.append((num / den).max(-1).values)
        top = a_.topk(min(5, a_.shape[1]), -1).values
        feats += [top.clamp_min(-1).mean(-1), a_.mean(-1), A.flatten(1).max(-1).values]
        mil = torch.stack(feats, -1)
        print(f"[5] MIL pooling: window maxima for widths {model.scales} = {" ".join(f"{v:.3f}" for v in mil[0, :5].tolist())}"
              f"\n    + top-5 mean {mil[0, 5]:.3f}, mean {mil[0, 6]:.3f}, global max of A {mil[0, 7]:.3f} -> {sh(mil)}")
        c, attn = model.xattn(vq[:, None], zs, zs, key_padding_mask=~sm)
        c = c[:, 0]
        x = torch.cat([mil, c, vq, c * vq, c - vq], -1)
        print(f"[6] interaction: v_q cross-attends over z_s -> c {sh(c)}; [c, v_q, c*v_q, c-v_q] -> head input {sh(x)} = 8 + 4x256")
        logit = model.head(x)[:, 0]; ref = model(xq, ql, xs, sl)
        print(f"[7] head MLP -> logit {logit.item():+.3f} (p = sigmoid = {torch.sigmoid(logit).item():.3f}); check vs model.forward: {abs(logit - ref).item():.2e}")
        trace = (zs[0] @ vq[0])
        sig = trace.max().item()
        print(f"[8] DECISION SCORE (used at inference) σ = max_t <z_s[t], v_q> = {sig:+.3f} at sentence frame {int(trace.argmax())} "
              f"(~{int(trace.argmax()) / 15:.1f} s)  — plain view only; Stage 7 adds mirror views, 4 models and exemplars")
        maps.append((A[0].numpy(), trace.numpy(), q, s, y, sig))
    fig, axes = plt.subplots(2, len(maps), figsize=(6 * len(maps), 6.2), gridspec_kw={"height_ratios": [3, 1]}, squeeze=False)
    for j, (A, tr, q, s, y, sig) in enumerate(maps):
        ax = axes[0, j]; im = ax.imshow(A.T, aspect="auto", cmap="viridis", vmin=-0.2, vmax=1.0)  # one shared scale for every panel
        ax.set_title(f"{'present' if y == 1 else 'absent' if y == 0 else ''} pair: query {q}\nsentence {s}", fontsize=9, loc="left")
        ax.set_ylabel("query frame"); fig.colorbar(im, ax=ax, fraction=0.04, label="cosine similarity")
        ax2 = axes[1, j]; ax2.plot(tr, color="#00897B"); ax2.axvline(int(np.argmax(tr)), color="#C7782A", ls="--")
        ax2.set_xlim(0, len(tr) - 1); ax2.set_ylim(-0.3, 1.0); ax2.set_xlabel("sentence frame (15 per second)")
        ax2.set_ylabel("<z_s[t], v_q>"); ax2.text(0.01, 0.85, f"σ = max = {sig:+.2f}", transform=ax2.transAxes, fontsize=9)
    fig.subplots_adjust(wspace=0.45)
    fig.suptitle(f"{a.run}: frame-to-frame cosine similarity maps (top) and per-frame similarity to the pooled query vector (bottom)",
                 fontsize=10, x=0.01, ha="left")
    out = VIS / "model_similarity_maps.png"; fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"\nfigure -> {out.relative_to(VIS.parents[1])}")


if __name__ == "__main__":
    main()
