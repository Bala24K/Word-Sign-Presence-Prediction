"""Figures for reports/WPP_ISL_PROJECT_REPORT.md that are not already in the repository.

Diagrams are drawn from the code (shapes and names checked against src/wpp/*.py and scripts/*.py); F5 and F6 are
COMPUTED with the validated checkpoint P1b_pair_s0_e40 on real training data (no illustrative numbers).

  F1_pipeline_callgraph.png   end-to-end flow with the executable scripts and the functions they call
  F2_encoder_shapes.png       SpotEncoder, tensor shapes at each step (contrastive.py:11-37)
  F3_matching_head.png        ContrastiveSpotter.forward after encoding (contrastive.py:58-82) and the deployed sigma path
  F4_fusion.png               inference: 4 seeds x 4 mirror views -> z-mean -> ECDF -> 0.75/0.25 -> threshold
  F5_attention_real.png       real self-attention weights (layer 1, head-averaged) for one sentence
  F6_milnce_real.png          real MIL-NCE logit matrix for 8 positive training pairs, with the masks

  python experiments/report_figures/make_report_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "reports" / "report_figures"; OUT.mkdir(parents=True, exist_ok=True)
NAVY, TEAL, ORANGE, GREY, RED, GREEN = "#24324f", "#0a8a7b", "#c7682a", "#5b6b82", "#b03a48", "#3d6b4a"


def box(ax, x, y, w, h, text, color, fs=8.5, tc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.01", fc=color, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, wrap=True)


def arrow(ax, x0, y0, x1, y1, txt=None):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.1))
    if txt:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.012, txt, fontsize=7, color="#333", ha="center")


def canvas(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_axis_off()
    return fig, ax


def f1():
    fig, ax = canvas(13, 6.0)
    cols = [0.01, 0.21, 0.41, 0.61, 0.81]; w = 0.175
    heads = ["1. Data", "2. Landmarks (offline, CPU)", "3. Features (in memory)", "4. Train / score (GPU)", "5. Fuse + submit"]
    for x, t in zip(cols, heads):
        ax.text(x + w / 2, 0.955, t, ha="center", fontsize=10, fontweight="bold", color=NAVY)
    F = 7.6
    box(ax, cols[0], 0.68, w, 0.22, "data/raw/{train,val,test}/*.csv\nsentence_id, query_id\n[, is_present] (train only)\n25,392 / 1,413 / 1,412 unique pairs", NAVY, F)
    box(ax, cols[0], 0.40, w, 0.22, "data/raw/*/*_videos/*.mp4\n300 x 300, 25-30 fps\nquery = one dictionary sign\nsentence = news clip", NAVY, F)
    box(ax, cols[0], 0.12, w, 0.22, "wpp.data: load_split (dedupe),\nvideo_index (id -> path)\nwpp.splits.assign_folds\n(md5 hash bands)", GREY, F)
    box(ax, cols[1], 0.62, w, 0.28, "scripts/extract_features.py\n-> wpp.extract.process_one\n-> extract_video\nOpenCV decode, keep ~15 fps\nMediaPipe HolisticLandmarker\n(Tasks API, VIDEO mode)", TEAL, F)
    box(ax, cols[1], 0.26, w, 0.30, "holistic_v1/{query,sentence}/<id>.npz\npose (T,33,4) x,y,z,visibility\nlh, rh (T,21,3)\nface (T,27,3)\nfps, src_fps, n_src_frames\nNaN = not detected", GREEN, F)
    box(ax, cols[2], 0.56, w, 0.34, "FeatureStore.get\n-> preprocess.featurize\nactive_range (query idle trim)\n_interp (fill gaps)\nbody: 7 points, shoulder frame\nhands: minus wrist, / hand size\n+ 2 detection flags", TEAL, F)
    box(ax, cols[2], 0.26, w, 0.24, "X_q (Tq, 100), X_s (Ts, 100)\nfloat32, NaN-free\nstandardised with mean/std of\nthe first 500 fit sentences", GREEN, F)
    box(ax, cols[3], 0.68, w, 0.22, "train_contrastive.py\nPairSet: resample, mirror,\nnoise, hand dropout\nBCE + 0.3 MIL-NCE, 40 epochs", ORANGE, F)
    box(ax, cols[3], 0.40, w, 0.22, "eval_contrastive.py (sel/dev)\np1_infer_split.py (val/test)\nsigma in 4 mirror views\n-> p1_sigma_handmax", ORANGE, F)
    box(ax, cols[3], 0.12, w, 0.22, "learned_exemplar.py\nexemplar sentences of q\n(not the target or its\nbroadcast) -> lex_tta", ORANGE, F)
    box(ax, cols[4], 0.56, w, 0.34, "fuse_candidates.py (4-seed)\nfuse_alldata.py (all-data)\nzmean over 4 seeds\n-> ECDF percentiles\n-> 0.75 P1 + 0.25 lex\n-> threshold", RED, F)
    box(ax, cols[4], 0.26, w, 0.24, "submission.validate_submission\noutputs/submission_{val,test}_*.csv\nsentence_id, query_id,\nis_present", RED, F)
    for (c, y0, y1) in [(0, 0.51, 0.76), (1, 0.41, 0.73), (2, 0.38, 0.79), (2, 0.38, 0.51), (3, 0.51, 0.73), (3, 0.23, 0.66)]:
        arrow(ax, cols[c] + w + 0.004, y0, cols[c + 1] - 0.004, y1)
    for (c, y0, y1) in [(1, 0.62, 0.56), (2, 0.56, 0.50), (4, 0.56, 0.50)]:
        arrow(ax, cols[c] + w / 2, y0, cols[c] + w / 2, y1)
    ax.text(0.5, 0.04, "Teal/orange/red = executable scripts and the functions they call; green = stored or in-memory data; "
            "grey = library helpers used by every stage.", ha="center", fontsize=8, color="#444")
    fig.savefig(OUT / "F1_pipeline_callgraph.png", dpi=150, facecolor="white"); plt.close(fig)


def f2():
    fig, ax = canvas(12.5, 4.6)
    steps = [("input X\n(B, T, 100)\nstandardised", NAVY), ("stem\nLinear 100->256\nGELU, Dropout 0.1\nLinear 256->256\n(B, T, 256)", TEAL),
             ("+ temporal conv\nConv1d k=5, groups=8\nGELU, LayerNorm\nresidual add\n(B, T, 256)", TEAL),
             ("+ position pos[:T]\n(learned, max 512)\n+ domain dom[0/1]\n(0 sentence, 1 query)\n(B, T, 256)", TEAL),
             ("nn.TransformerEncoder\n4 layers, pre-norm\n8 heads x 32 dims\nFFN 1024, GELU\npadding mask\n(B, T, 256)", ORANGE),
             ("LayerNorm -> h\n(B, T, 256)", GREY)]
    x = 0.01; w = 0.112
    for i, (t, c) in enumerate(steps):
        box(ax, x, 0.38, w, 0.42, t, c, fs=7.6)
        if i < len(steps) - 1:
            arrow(ax, x + w + 0.003, 0.59, x + w + 0.017, 0.59)
        x += w + 0.02
    box(ax, 0.80, 0.62, 0.19, 0.26, "frame embeddings\nz = normalize(h) * mask\n(B, T, 256), unit length", GREEN, fs=8.2)
    box(ax, 0.80, 0.14, 0.19, 0.34, "attention pooling\nw = softmax(Linear(h))\nover valid frames\nv = normalize(sum w*h)\n(B, 256)", GREEN, fs=8.2)
    arrow(ax, 0.773, 0.66, 0.797, 0.75); arrow(ax, 0.773, 0.50, 0.797, 0.32)
    ax.text(0.01, 0.20, "One encoder with shared weights encodes both videos; only the domain embedding differs.\n"
            "Masked (padded) frames are excluded from conv input, attention, z and pooling.\n"
            "PyTorch provides Linear, Conv1d, LayerNorm, TransformerEncoder(Layer); the composition is project code.",
            fontsize=8.5, color="#333", va="top")
    ax.text(0.5, 0.95, "SpotEncoder (src/wpp/contrastive.py lines 11-37): what happens to a video of T frames", ha="center",
            fontsize=11, fontweight="bold", color=NAVY)
    fig.savefig(OUT / "F2_encoder_shapes.png", dpi=150, facecolor="white"); plt.close(fig)


def f3():
    fig, ax = canvas(12.5, 5.4)
    ax.text(0.5, 0.96, "After encoding: the matching head (contrastive.py lines 58-82) and the deployed score sigma", ha="center",
            fontsize=11, fontweight="bold", color=NAVY)
    box(ax, 0.01, 0.62, 0.14, 0.22, "z_s (B, Ts, 256)\nz_q (B, Tq, 256)\nv_q (B, 256)", GREEN)
    box(ax, 0.19, 0.62, 0.16, 0.22, "A = z_s z_q^T\n(B, Ts, Tq)\ncosine of every\nsentence/query frame pair", TEAL)
    box(ax, 0.39, 0.62, 0.18, 0.22, "soft alignment trace\na[t] = sum_j softmax_j(A[t,j] x e^s)\n x A[t,j]   (B, Ts)\ne^s learned, init 10", TEAL)
    box(ax, 0.61, 0.62, 0.17, 0.22, "MIL pooling of a:\nwindow means w = 1,5,9,17,33\n-> max over t (5)\ntop-5 mean, mean,\nglobal max of A (3)", TEAL)
    box(ax, 0.61, 0.30, 0.17, 0.22, "cross-attention\nc = MHA(v_q; z_s, z_s)\n8 heads -> (B, 256)\n[c, v_q, c*v_q, c-v_q]\n(B, 1024)", TEAL)
    box(ax, 0.82, 0.46, 0.17, 0.26, "head MLP\nconcat 8 + 1024 = 1032\nLinear 1032->256, GELU,\nDropout, Linear 256->1\n-> logit (B)\ntrained with BCE", GREY)
    box(ax, 0.17, 0.17, 0.42, 0.24, "DEPLOYED SCORE (inference): sigma = max_t <z_s[t], v_q>  (eval_contrastive.scores)\n"
        "computed in 4 views: plain, both mirrored, query mirrored, sentence mirrored\n"
        "p1_sigma_handmax = max( (plain + mirror)/2 , (q-mirror + s-mirror)/2 )", ORANGE, fs=7.8)
    for a in [(0.15, 0.73, 0.19, 0.73), (0.35, 0.73, 0.39, 0.73), (0.57, 0.73, 0.61, 0.73), (0.78, 0.73, 0.82, 0.64), (0.78, 0.41, 0.82, 0.52),
              (0.15, 0.66, 0.61, 0.45), (0.08, 0.62, 0.17, 0.33)]:
        arrow(ax, *a)
    ax.text(0.01, 0.07, "Why sigma and not the head: the fusion selected on sel uses p1_sigma_handmax (asserted in scripts/fuse_alldata.py). "
            "The head is still used during training (BCE loss, and its sel AUC picks the checkpoint).", fontsize=8.3, color="#333")
    fig.savefig(OUT / "F3_matching_head.png", dpi=150, facecolor="white"); plt.close(fig)


def f4():
    fig, ax = canvas(12.5, 3.8)
    ax.text(0.5, 0.93, "Inference and fusion of the 4-seed candidate (scripts/fuse_candidates.py; all-data: scripts/fuse_alldata.py)",
            ha="center", fontsize=11, fontweight="bold", color=NAVY)
    items = [("pair (s, q)\nfeatures", NAVY), ("4 models (seeds)\nP1b s0, s1\nX1 s2, s3", ORANGE), ("each: sigma in\n4 mirror views\n-> handmax", ORANGE),
             ("z-score with that\nmodel's sel mean/std\n-> mean of 4 = P1", TEAL), ("ECDF vs sel scores\n-> percentile p_P1", TEAL),
             ("fused = 0.75 p_P1\n+ 0.25 p_lex\n(p_P1 alone if\nno exemplar)", RED), ("threshold\n0.4780 (4-seed, sel)\nall-data: rate-\nmatched 0.4368/0.4387", RED)]
    x = 0.01; w = 0.125
    for i, (t, c) in enumerate(items):
        box(ax, x, 0.42, w, 0.36, t, c, fs=8.2)
        if i < len(items) - 1:
            arrow(ax, x + w, 0.60, x + w + 0.017, 0.60)
        x += w + 0.017
    box(ax, 0.43, 0.06, 0.29, 0.24, "learned-space exemplars (lex): positive/negative\ntraining sentences of the same query, located with\nv_q, compared with s; z-mean over 4 models -> ECDF -> p_lex", GREEN, fs=8.2)
    arrow(ax, 0.72, 0.20, 0.735, 0.42)
    fig.savefig(OUT / "F4_fusion.png", dpi=150, facecolor="white"); plt.close(fig)


def f5_f6():
    import torch
    import torch.nn.functional as F
    from wpp.contrastive import ContrastiveSpotter
    from wpp.data import load_split
    from wpp.features_cache import FeatureStore
    from wpp.preprocess import FeatConfig
    from wpp.splits import assign_folds
    ck = torch.load(ROOT / "models" / "P1b_pair_s0_e40.pt", weights_only=False, map_location="cpu"); a = ck["args"]
    m = ContrastiveSpotter(ck["din"], a["d"], a["layers"], 8, a["dropout"], interaction=not a["no_interaction"]).eval(); m.load_state_dict(ck["model"])
    st = FeatureStore(FeatConfig()); enc = m.enc
    # F5: real attention of layer 1 for the demo sentence
    s_id = "nXA9Qpj2z7E_clip_11"
    x = (torch.from_numpy(st.get("sentence", s_id))[None] - ck["mean"]) / ck["std"]; T = x.shape[1]
    with torch.no_grad():
        mask = torch.ones(1, T, dtype=torch.bool)
        h = enc.stem(x); h = h + enc.conv_norm(F.gelu(enc.conv(h.transpose(1, 2)).transpose(1, 2)))
        h = h + enc.pos[:T][None] + enc.dom.weight[0][None, None]
        L0 = enc.tf.layers[0]; y = L0.norm1(h)
        _, Wt = L0.self_attn(y, y, y, need_weights=True, average_attn_weights=True)
        Wt4 = []
        hh = h
        for L in enc.tf.layers:
            y = L.norm1(hh); _, w_ = L.self_attn(y, y, y, need_weights=True, average_attn_weights=True); Wt4.append(w_[0].numpy())
            hh = L(hh, src_key_padding_mask=~mask)
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.9))
    for i, (a_, w_) in enumerate(zip(ax, Wt4)):
        im = a_.imshow(w_, cmap="magma", vmin=0, vmax=np.quantile(w_, 0.99), origin="upper")
        a_.set_title(f"layer {i + 1} (8 heads averaged)", fontsize=9); a_.set_xlabel("attended frame (key)", fontsize=8)
        a_.set_ylabel("frame being updated (query)", fontsize=8); a_.tick_params(labelsize=7)
    fig.colorbar(im, ax=ax, fraction=0.015, label="attention weight (rows sum to 1)")
    fig.suptitle(f"Real self-attention weights of model P1b_pair_s0_e40 on sentence {s_id} ({T} frames)", fontsize=10)
    fig.savefig(OUT / "F5_attention_real.png", dpi=140, facecolor="white", bbox_inches="tight"); plt.close(fig)

    # F6: real MIL-NCE logits for 8 positive FIT pairs; include two pairs sharing a query to show the mask
    tr = load_split("train"); tr["fold"] = assign_folds(tr, "pair"); fit = tr[(tr.fold == "fit") & (tr.is_present == 1)]
    rng = np.random.default_rng(3); vc = fit.query_id.value_counts(); qd = vc[vc >= 2].index[0]
    two = fit[fit.query_id == qd].sort_values("sentence_id").iloc[:2]
    rest = fit[~fit.query_id.isin([qd])].drop_duplicates("query_id").iloc[rng.choice(400, 6, replace=False)]
    B = __import__("pandas").concat([two, rest]).reset_index(drop=True)
    pos_pairs = set(zip(tr.sentence_id[(tr.fold == "fit") & (tr.is_present == 1)], tr.query_id[(tr.fold == "fit") & (tr.is_present == 1)]))
    with torch.no_grad():
        Z, M, Vq = [], [], []
        for s, q in zip(B.sentence_id, B.query_id):
            xs = (torch.from_numpy(st.get("sentence", s))[None] - ck["mean"]) / ck["std"]; xq = (torch.from_numpy(st.get("query", q))[None] - ck["mean"]) / ck["std"]
            z, _, mk = enc(xs[:, :192], torch.tensor([min(192, xs.shape[1])]), 0); _, v, _ = enc(xq[:, :64], torch.tensor([min(64, xq.shape[1])]), 1)
            Z.append(z[0]); M.append(mk[0]); Vq.append(v[0])
        Tm = max(len(z) for z in Z); zs = torch.zeros(8, Tm, 256); sm = torch.zeros(8, Tm, dtype=torch.bool)
        for i, z in enumerate(Z):
            zs[i, :len(z)] = z; sm[i, :len(z)] = True
        v = torch.stack(Vq)
        sig = torch.einsum("itd,jd->ijt", zs, v).masked_fill(~sm[:, None, :], -1e4).max(-1).values.numpy()
    n = 8; bad = np.zeros((n, n), bool); ps, pq = list(B.sentence_id), list(B.query_id)
    for i in range(n):
        for j in range(n):
            if i != j and (pq[j] == pq[i] or (ps[i], pq[j]) in pos_pairs or (ps[j], pq[i]) in pos_pairs):
                bad[i, j] = True
    logits = sig / 0.07
    lg = np.where(bad, -np.inf, logits); p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    im = ax[0].imshow(sig, cmap="viridis", vmin=sig.min(), vmax=sig.max())
    for i in range(n):
        for j in range(n):
            ax[0].text(j, i, "masked" if bad[i, j] else f"{sig[i, j]:.2f}", ha="center", va="center", fontsize=7,
                       color="white" if not bad[i, j] else "#ff8080", fontweight="bold" if i == j else None)
    ax[0].set_xlabel("query j (pooled v_q)"); ax[0].set_ylabel("positive sentence i"); ax[0].set_title("sigma_ij = max_t <z_si[t], v_qj> (diagonal = true pairs)", fontsize=9)
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    im2 = ax[1].imshow(p, cmap="Greens", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            ax[1].text(j, i, f"{p[i, j]:.2f}", ha="center", va="center", fontsize=7, color="black")
    ax[1].set_xlabel("query j"); ax[1].set_title("row softmax of sigma / tau (tau = 0.07), masked cells removed\nloss = cross-entropy with the diagonal as target (and the same over columns)", fontsize=9)
    fig.colorbar(im2, ax=ax[1], fraction=0.046)
    loss = 0.5 * (-np.log(np.diag(p)).mean() + -np.log(np.diag(np.exp(np.where(bad, -np.inf, logits).T - np.where(bad, -np.inf, logits).T.max(1, keepdims=True)) /
                                                           np.exp(np.where(bad, -np.inf, logits).T - np.where(bad, -np.inf, logits).T.max(1, keepdims=True)).sum(1, keepdims=True))).mean())
    fig.suptitle(f"Real MIL-NCE computation (model P1b_pair_s0_e40, 8 positive fit pairs; pairs 0 and 1 share query {qd}, so they are masked as negatives "
                 f"of each other); symmetric loss = {loss:.3f}", fontsize=9)
    fig.savefig(OUT / "F6_milnce_real.png", dpi=140, facecolor="white", bbox_inches="tight"); plt.close(fig)
    print("masked cells:", int(bad.sum()), "loss", round(float(loss), 3), "diag mean sigma", round(float(np.diag(sig).mean()), 3),
          "offdiag mean", round(float(sig[~np.eye(n, dtype=bool) & ~bad].mean()), 3))


POSE_NAMES = ["nose", "L eye inner", "L eye", "L eye outer", "R eye inner", "R eye", "R eye outer", "L ear", "R ear",
              "mouth L", "mouth R", "L shoulder", "R shoulder", "L elbow", "R elbow", "L wrist", "R wrist", "L pinky",
              "R pinky", "L index", "R index", "L thumb", "R thumb", "L hip", "R hip", "L knee", "R knee", "L ankle",
              "R ankle", "L heel", "R heel", "L foot index", "R foot index"]   # MediaPipe pose landmark order


def f7():
    """All 33 MediaPipe pose landmarks on a real query frame, the 7 used by the model highlighted."""
    import cv2
    from wpp.data import load_holistic, video_index
    from wpp.preprocess import BODY_IDX
    q, t = "BCg3zE796A", 17
    h = load_holistic("query", q, "holistic_v1")
    cap = cv2.VideoCapture(str(video_index()[("query", q)])); fps = cap.get(5); step = max(1.0, fps / 15.0)
    frames, i, nxt = [], 0, 0.0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i + 1e-6 >= nxt:
            nxt += step; frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        i += 1
    img = frames[t]; H, W = img.shape[:2]; p = h.pose[t]
    fig = plt.figure(figsize=(12, 5.6)); ax = fig.add_axes([0.0, 0.02, 0.5, 0.92]); ax.imshow(img); ax.set_axis_off()
    inside = []
    for k in range(33):
        x, y, vis = p[k, 0] * W, p[k, 1] * H, p[k, 3]
        if 0 <= p[k, 0] <= 1 and 0 <= p[k, 1] <= 1:
            inside.append(k); used = k in BODY_IDX
            ax.scatter(x, y, s=55 if used else 18, color=ORANGE if used else "#9fb3c8", edgecolor="white", lw=0.6, zorder=3)
            ax.annotate(str(k), (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7.5 if used else 6,
                        color="white", fontweight="bold" if used else None,
                        bbox=dict(facecolor=ORANGE if used else NAVY, edgecolor="none", pad=0.8, alpha=0.85))
    ax.set_title(f"query {q}, frame {t}: pose points inside the frame (orange = used by the model)", fontsize=9)
    tx = fig.add_axes([0.52, 0.02, 0.47, 0.92]); tx.set_axis_off(); tx.set_xlim(0, 3); tx.set_ylim(12, 0)
    for k, nm in enumerate(POSE_NAMES):
        c, r = divmod(k, 11)
        used = k in BODY_IDX; out = k not in inside
        tx.text(c + 0.02, r + 0.5, f"{k:>2} {nm}" + ("  (outside)" if out else ""), fontsize=8.2, family="monospace",
                color=ORANGE if used else ("#888" if out else "#222"), fontweight="bold" if used else None, va="center")
    tx.set_title("MediaPipe pose landmark index (BlazePose topology); grey = outside the frame here", fontsize=9, loc="left")
    fig.savefig(OUT / "F7_pose33.png", dpi=150, facecolor="white"); plt.close(fig)
    outside = [k for k in range(33) if k not in inside]
    print("pose points outside the frame:", outside, "| visibility of 23-32:", np.round(p[23:33, 3], 2).tolist())


if __name__ == "__main__":
    import sys as _s
    if len(_s.argv) > 1 and _s.argv[1] == "f7":
        f7()
    else:
        f1(); f2(); f3(); f4(); f5_f6(); f7(); print("figures ->", OUT)
