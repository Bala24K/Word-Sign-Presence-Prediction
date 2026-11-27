"""Model-output figures (actual inference with the validated checkpoint P1b_pair_s0_e40) and readable versions of
the preprocessing-study figures (from reports/preprocessing_comparison/*.csv).

  R9_similarity.png      A = z_s z_q^T and the trace <z_s[t], v_q> for one present and one absent fold-0 dev pair
  R10_attention.png      self-attention weights of layers 1-4 (8 heads averaged) for one sentence
  R11_milnce.png         sigma_ij for 8 positive fit pairs with the MIL-NCE masks (values printed)
  S1_variants.png        the same source frame in six preprocessing variants (2 x 3)
  S2_detection.png       hand detection per variant
  S3_auc.png             AUC change vs the current pipeline with 95% query-bootstrap CIs

  python experiments/report_figures_v2/model_and_study.py
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import NAVY, NEG_SENTENCE, ORANGE, OUT, PAGE_W, QUERY, ROOT, SENTENCE, TEAL, kept_indices, plt, read_frames, save
from wpp.contrastive import ContrastiveSpotter
from wpp.data import load_split
from wpp.features_cache import FeatureStore
from wpp.preprocess import FeatConfig
from wpp.splits import assign_folds

REP = ROOT / "reports" / "preprocessing_comparison"


def model():
    ck = torch.load(ROOT / "models" / "P1b_pair_s0_e40.pt", weights_only=False, map_location="cpu"); a = ck["args"]
    m = ContrastiveSpotter(ck["din"], a["d"], a["layers"], 8, a["dropout"], interaction=not a["no_interaction"]).eval()
    m.load_state_dict(ck["model"])
    return m, ck


def std(x, ck):
    return (torch.from_numpy(x)[None] - ck["mean"]) / ck["std"]


def similarity(m, ck, st):
    xq = std(st.get("query", QUERY), ck)
    fig, ax = plt.subplots(2, 2, figsize=(PAGE_W, 4.9), gridspec_kw=dict(height_ratios=[2.2, 1], hspace=0.45, wspace=0.28))
    out = {}
    for c, (sid, lab) in enumerate(((SENTENCE, "present pair (label 1)"), (NEG_SENTENCE, "absent pair (label 0)"))):
        xs = std(st.get("sentence", sid), ck)
        with torch.no_grad():
            zq, vq, _ = m.enc(xq, torch.tensor([xq.shape[1]]), 1); zs, _, _ = m.enc(xs, torch.tensor([xs.shape[1]]), 0)
        A = (zs[0] @ zq[0].T).numpy(); tr = (zs[0] @ vq[0]).numpy(); t = int(tr.argmax())
        im = ax[0, c].imshow(A.T, aspect="auto", origin="lower", cmap="viridis", vmin=-0.2, vmax=1.0)
        ax[0, c].set_title(f"{lab}\nsentence {sid}", fontsize=9.5)
        ax[0, c].set_xlabel("sentence frame", fontsize=9); ax[0, c].set_ylabel("query frame", fontsize=9)
        ax[1, c].plot(tr, color=TEAL, lw=1.6); ax[1, c].axvline(t, color=ORANGE, ls="--", lw=1.2)
        ax[1, c].set_ylim(-0.2, 1.0); ax[1, c].set_xlim(0, len(tr) - 1)
        ax[1, c].text(0.02, 0.86, f"sigma = max = {tr.max():.2f}", transform=ax[1, c].transAxes, fontsize=9)
        ax[1, c].set_xlabel("sentence frame (15 per second)", fontsize=9); ax[1, c].set_ylabel("<z_s[t], v_q>", fontsize=9)
        out[sid] = round(float(tr.max()), 3)
    cb = fig.colorbar(im, ax=ax[0, :], fraction=0.03, pad=0.02); cb.set_label("cosine similarity", fontsize=9)
    save(fig, "R9_similarity.png")
    return out


def attention(m, ck, st):
    enc = m.enc; xs = std(st.get("sentence", SENTENCE), ck); T = xs.shape[1]; mask = torch.ones(1, T, dtype=torch.bool)
    W = []
    with torch.no_grad():
        h = enc.stem(xs); h = h + enc.conv_norm(F.gelu(enc.conv(h.transpose(1, 2)).transpose(1, 2)))
        h = h + enc.pos[:T][None] + enc.dom.weight[0][None, None]
        for L in enc.tf.layers:
            y = L.norm1(h); _, w = L.self_attn(y, y, y, need_weights=True, average_attn_weights=True); W.append(w[0].numpy())
            h = L(h, src_key_padding_mask=~mask)
    fig, ax = plt.subplots(2, 2, figsize=(PAGE_W, 5.6), gridspec_kw=dict(hspace=0.35, wspace=0.3))
    for i, (a, w) in enumerate(zip(ax.ravel(), W)):
        im = a.imshow(w, cmap="magma", vmin=0, vmax=np.quantile(w, 0.99))
        a.set_title(f"layer {i + 1}", fontsize=10); a.set_xlabel("attended frame", fontsize=9); a.set_ylabel("updated frame", fontsize=9)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("attention weight (each row sums to 1)", fontsize=9)
    save(fig, "R10_attention.png")


def milnce(m, ck, st):
    enc = m.enc
    tr = load_split("train"); tr["fold"] = assign_folds(tr, "pair"); fit = tr[(tr.fold == "fit") & (tr.is_present == 1)]
    rng = np.random.default_rng(3); vc = fit.query_id.value_counts(); qd = vc[vc >= 2].index[0]
    two = fit[fit.query_id == qd].sort_values("sentence_id").iloc[:2]
    rest = fit[~fit.query_id.isin([qd])].drop_duplicates("query_id").iloc[rng.choice(400, 6, replace=False)]
    B = pd.concat([two, rest]).reset_index(drop=True)
    pos = set(zip(fit.sentence_id, fit.query_id))
    with torch.no_grad():
        Z, V = [], []
        for s, q in zip(B.sentence_id, B.query_id):
            xs = std(st.get("sentence", s), ck)[:, :192]; xq = std(st.get("query", q), ck)[:, :64]
            z, _, _ = enc(xs, torch.tensor([xs.shape[1]]), 0); _, v, _ = enc(xq, torch.tensor([xq.shape[1]]), 1)
            Z.append(z[0]); V.append(v[0])
    n = 8; sig = np.array([[float((Z[i] @ V[j]).max()) for j in range(n)] for i in range(n)])
    bad = np.array([[i != j and (B.query_id[j] == B.query_id[i] or (B.sentence_id[i], B.query_id[j]) in pos
                                 or (B.sentence_id[j], B.query_id[i]) in pos) for j in range(n)] for i in range(n)])
    fig, a = plt.subplots(figsize=(PAGE_W * 0.72, 4.3))
    im = a.imshow(np.where(bad, np.nan, sig), cmap="viridis", vmin=0.2, vmax=1.0)
    for i in range(n):
        for j in range(n):
            a.text(j, i, "mask" if bad[i, j] else f"{sig[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                   color="#b03a48" if bad[i, j] else ("white" if sig[i, j] < 0.75 else "black"),
                   fontweight="bold" if i == j else None)
    a.set_xticks(range(n)); a.set_yticks(range(n))
    a.set_xlabel("query j  (pooled vector v_q)", fontsize=9.5); a.set_ylabel("positive sentence i", fontsize=9.5)
    cb = fig.colorbar(im, ax=a, fraction=0.046); cb.set_label("sigma_ij = max_t <z_s,i[t], v_q,j>", fontsize=9)
    save(fig, "R11_milnce.png")
    off = ~np.eye(n, dtype=bool) & ~bad
    return {"masked": int(bad.sum()), "diag_mean": round(float(np.diag(sig).mean()), 3), "offdiag_mean": round(float(sig[off].mean()), 3)}


def study():
    S = pd.read_csv(REP / "summary.csv"); S = S.set_index("variant")
    lab = {"B_orig": "B current", "A_notrim": "A no trimming", "R_reenc": "R re-encode", "C_crop": "C crop",
           "D_mirror": "D mirror", "E_slow": "E slow 0.75x", "F_fast": "F fast 1.25x", "B_cache": "B cache"}
    vs = ["B_orig", "R_reenc", "C_crop", "D_mirror", "E_slow", "F_fast"]
    fig, a = plt.subplots(figsize=(PAGE_W, 2.8)); x = np.arange(len(vs)); w = 0.38
    a.bar(x - w / 2, S.loc[vs, "all_frames_any_hand_rate"], w, color="#9fb3c8", label="all sampled frames")
    a.bar(x + w / 2, S.loc[vs, "used_any_hand_rate"], w, color=TEAL, label="frames used by the model (after trimming)")
    for i, v in enumerate(vs):
        a.text(i + w / 2, S.loc[v, "used_any_hand_rate"] + 0.015, f"{S.loc[v, 'used_any_hand_rate']:.2f}", ha="center", fontsize=8.5)
    a.set_xticks(x, [lab[v] for v in vs], fontsize=9); a.set_ylim(0, 1); a.set_ylabel("share of frames with a hand", fontsize=9)
    a.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=2)
    save(fig, "S2_detection.png")
    vv = ["B_cache", "R_reenc", "A_notrim", "C_crop", "D_mirror", "E_slow", "F_fast"]
    d = S.loc[vv, "d_auc_vs_B_orig"].astype(float).to_numpy()
    ci = np.array([eval(c) for c in S.loc[vv, "ci_auc"]])
    fig, a = plt.subplots(figsize=(PAGE_W, 3.0))
    y = np.arange(len(vv))[::-1]
    a.errorbar(d, y, xerr=[d - ci[:, 0], ci[:, 1] - d], fmt="o", color=NAVY, capsize=4, ms=6)
    a.axvline(0, color="#999", lw=1)
    a.set_yticks(y, [lab[v] + (" (control)" if v in ("B_cache", "R_reenc") else "") for v in vv], fontsize=9)
    a.set_xlabel("AUC difference vs B current (95% CI, bootstrap over the 60 queries)", fontsize=9)
    save(fig, "S3_auc.png")
    # variants grid
    from wpp.data import video_index
    q = "V50N4KkxHX"; OUTP = ROOT / "outputs" / "preprocessing_comparison"
    fig, ax = plt.subplots(2, 3, figsize=(PAGE_W, 4.7), gridspec_kw=dict(wspace=0.05, hspace=0.25))
    names = {"B_orig": "B current", "R_reenc": "R re-encoded", "C_crop": "C upper-body crop", "D_mirror": "D mirrored",
             "E_slow": "E slow 0.75x", "F_fast": "F fast 1.25x"}
    zb = np.load(OUTP / "landmarks" / "B_orig" / f"{q}.npz"); src = kept_indices(int(zb["n_src_frames"]), float(zb["src_fps"]))[18]
    for a, v in zip(ax.ravel(), vs):
        path = video_index()[("query", q)] if v == "B_orig" else OUTP / "videos" / v / f"{q}.mp4"
        frames, fps = read_frames(path); z = np.load(OUTP / "landmarks" / v / f"{q}.npz")
        keep = kept_indices(len(frames), fps); t = int(np.argmin([abs(i - src) for i in keep]))
        a.imshow(cv2.cvtColor(frames[keep[t]], cv2.COLOR_BGR2RGB)); a.set_axis_off()
        L, R = np.isfinite(z["lh"][t, 0, 0]), np.isfinite(z["rh"][t, 0, 0])
        a.set_title(f"{names[v]}\nhands found: L {'yes' if L else 'no'}, R {'yes' if R else 'no'}", fontsize=9)
    save(fig, "S1_variants.png")


def failures():
    """S4: frames inside the signing range where the current pipeline finds no hand (lowest-detection sampled
    queries), shown as the original frame and the same frame in two re-extracted variants."""
    from wpp.data import Holistic, load_holistic, video_index
    from wpp.preprocess import active_range
    OUTP = ROOT / "outputs" / "preprocessing_comparison"
    Sq = pd.read_csv(REP / "selected_queries.csv"); worst = Sq.sort_values("active_any_hand").query_id.iloc[:3].tolist()
    vs = [("B_orig", "B current"), ("C_crop", "C crop"), ("E_slow", "E slow 0.75x")]
    fig, ax = plt.subplots(3, 3, figsize=(PAGE_W, 6.9), gridspec_kw=dict(wspace=0.05, hspace=0.32))
    for r, q in enumerate(worst):
        zb = np.load(OUTP / "landmarks" / "B_orig" / f"{q}.npz")
        hb = Holistic(zb["pose"], zb["lh"], zb["rh"], zb["face"], float(zb["fps"]), float(zb["src_fps"]), int(zb["n_src_frames"]))
        lo, hi = active_range(load_holistic("query", q, "holistic_v1"))
        miss = [t for t in range(lo, min(hi, hb.T)) if not np.isfinite(hb.lh[t, 0, 0]) and not np.isfinite(hb.rh[t, 0, 0])]
        t0 = miss[len(miss) // 2] if miss else (lo + hi) // 2
        src = kept_indices(int(zb["n_src_frames"]), float(zb["src_fps"]))[t0]
        for c, (v, nm) in enumerate(vs):
            path = video_index()[("query", q)] if v == "B_orig" else OUTP / "videos" / v / f"{q}.mp4"
            frames, fps = read_frames(path); z = np.load(OUTP / "landmarks" / v / f"{q}.npz")
            keep = kept_indices(len(frames), fps); t = int(np.argmin([abs(i - src) for i in keep]))
            a = ax[r, c]; a.imshow(cv2.cvtColor(frames[keep[t]], cv2.COLOR_BGR2RGB)); a.set_axis_off()
            L, R = np.isfinite(z["lh"][t, 0, 0]), np.isfinite(z["rh"][t, 0, 0])
            a.set_title(f"{q} - {nm}\nhands found: L {'yes' if L else 'no'}, R {'yes' if R else 'no'}", fontsize=8.5)
    save(fig, "S4_failures.png")
    return worst


def trim_similarity(m, ck, st):
    """S5: A = z_s z_q^T for the positive dev pair (V50N4KkxHX, its first positive dev sentence) with and without
    idle trimming."""
    from wpp.data import load_holistic
    from wpp.preprocess import featurize
    q = "V50N4KkxHX"; P = pd.read_csv(REP / "selected_dev_pairs.csv", dtype=str)
    sid = P[(P.query_id == q) & (P.is_present == "1")].sentence_id.iloc[0]
    h = load_holistic("query", q, "holistic_v1"); xs = std(st.get("sentence", sid), ck)
    fig, ax = plt.subplots(1, 2, figsize=(PAGE_W, 2.9), gridspec_kw=dict(wspace=0.3))
    res = {}
    for a, (trim, nm) in zip(ax, ((True, "(a) with idle trimming"), (False, "(b) without trimming"))):
        xq = std(featurize(h, FeatConfig(trim_query=trim), is_query=True), ck)
        with torch.no_grad():
            zq, vq, _ = m.enc(xq, torch.tensor([xq.shape[1]]), 1); zs, _, _ = m.enc(xs, torch.tensor([xs.shape[1]]), 0)
        A = (zs[0] @ zq[0].T).numpy(); sig = float((zs[0] @ vq[0]).max())
        im = a.imshow(A.T, aspect="auto", origin="lower", cmap="viridis", vmin=-0.2, vmax=1.0)
        a.set_title(f"{nm}: {xq.shape[1]} query frames, sigma = {sig:.2f}", fontsize=9.5)
        a.set_xlabel("sentence frame", fontsize=9); a.set_ylabel("query frame", fontsize=9); res[str(trim)] = round(sig, 3)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("cosine similarity", fontsize=9)
    save(fig, "S5_trim_similarity.png")
    return {"sentence": sid, "sigma": res}


def main():
    import json
    m, ck = model(); st = FeatureStore(FeatConfig())
    info = {"sigma": similarity(m, ck, st)}; attention(m, ck, st); info["milnce"] = milnce(m, ck, st); study()
    info["failures"] = failures(); info["trim"] = trim_similarity(m, ck, st)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
