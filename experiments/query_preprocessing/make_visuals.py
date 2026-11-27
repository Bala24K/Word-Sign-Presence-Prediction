"""Step 5: visual evidence from real dataset frames (no generated imagery).

  V1 variants_grid.png       the same source frame in every variant, with that variant's MediaPipe landmarks
  V2 timeline_<id>.png       per sampled frame: hand detected (L/R) and the trimmed (active) range, per variant
  V3 detection_failures.png  frames where the current pipeline misses a hand, next to the other variants
  V4 similarity_trim.png     learned similarity matrix A = z_s z_q^T for one positive dev pair, with and without
                             idle-frame trimming (model P1b_pair_s0_e40)

  python experiments/query_preprocessing/make_visuals.py
"""
from __future__ import annotations

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import OUT, REP, ROOT, SPEED  # noqa: E402
from wpp.data import load_holistic  # noqa: E402
from wpp.preprocess import FeatConfig, active_range, featurize  # noqa: E402

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
BODY_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
VARS = ["B_orig", "R_reenc", "C_crop", "D_mirror", "E_slow", "F_fast"]
NAME = {"B_orig": "B current (original file)", "R_reenc": "R re-encoded (control)", "C_crop": "C upper-body crop",
        "D_mirror": "D mirrored", "E_slow": "E slow 0.75x", "F_fast": "F fast 1.25x"}


def frames_of(path):
    cap = cv2.VideoCapture(str(path)); out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release(); return out, cap


def kept_index(n_frames, fps):
    """Source-frame index of every sampled frame (same rule as the extractor)."""
    step = max(1.0, fps / 15.0); idx, nxt = [], 0.0
    for i in range(n_frames):
        if i + 1e-6 >= nxt:
            nxt += step; idx.append(i)
    return idx


def lm(v, q):
    return np.load(OUT / "landmarks" / v / f"{q}.npz")


def vpath(v, q, S):
    return S.set_index("query_id").path[q] if v == "B_orig" else OUT / "videos" / v / f"{q}.mp4"


def draw(ax, img, z, t, mirrored=False):
    H, W = img.shape[:2]; ax.imshow(img); ax.set_axis_off()
    pose = z["pose"][t]
    for a, b in BODY_EDGES:
        if np.isfinite(pose[[a, b], :2]).all():
            ax.plot(pose[[a, b], 0] * W, pose[[a, b], 1] * H, color="#3b4a6b", lw=2)
    for hand, col in ((z["lh"][t], "#0a8a7b"), (z["rh"][t], "#c7682a")):
        if np.isfinite(hand[0, 0]):
            for a, b in HAND_EDGES:
                ax.plot(hand[[a, b], 0] * W, hand[[a, b], 1] * H, color=col, lw=1.2)
    L, R = np.isfinite(z["lh"][t, 0, 0]), np.isfinite(z["rh"][t, 0, 0])
    return L, R


def same_frame(v, q, S, src_i):
    fr, _ = frames_of(vpath(v, q, S)); z = lm(v, q)
    idx = kept_index(len(fr), float(z["src_fps"]))
    t = int(np.argmin([abs(i - src_i) for i in idx]))
    return fr[idx[t]], z, t


def main():
    S = pd.read_csv(REP / "selected_queries.csv"); X = pd.read_csv(REP / "raw_extraction.csv")
    # V1: representative query = median active-hand detection within the "medium" length tertile
    med = S[S.len_tertile == "medium"].sort_values("active_any_hand").iloc[len(S[S.len_tertile == "medium"]) // 2].query_id
    h = load_holistic("query", med, "holistic_v1"); lo, hi = active_range(h)
    zb = lm("B_orig", med); idxb = kept_index(int(zb["n_src_frames"]), float(zb["src_fps"]))
    src_i = idxb[(lo + hi) // 2]
    fig, ax = plt.subplots(1, 6, figsize=(18, 3.6))
    for a, v in zip(ax, VARS):
        img, z, t = same_frame(v, med, S, src_i)
        L, R = draw(a, img, z, t)
        a.set_title(f"{NAME[v]}\nsampled frame {t}/{z['pose'].shape[0]}  L:{'yes' if L else 'no'} R:{'yes' if R else 'no'}", fontsize=8.5)
    fig.suptitle(f"Figure V1. Query {med}: the same source frame ({src_i}) in each variant, with that variant's own MediaPipe landmarks",
                 fontsize=10); fig.tight_layout(); fig.savefig(REP / "V1_variants_grid.png", dpi=130, facecolor="white"); plt.close(fig)

    # V2: timeline of detections per variant for the same query
    fig, ax = plt.subplots(len(VARS), 1, figsize=(11, 5.2), sharex=False)
    for a, v in zip(ax, VARS):
        z = lm(v, med); T = z["pose"].shape[0]
        from wpp.data import Holistic
        hv = Holistic(z["pose"], z["lh"], z["rh"], z["face"], float(z["fps"]), float(z["src_fps"]), int(z["n_src_frames"]))
        l0, h0 = active_range(hv)
        a.axvspan(l0 - 0.5, h0 - 0.5, color="#ffe9a8", label="kept by idle trimming")
        a.scatter(np.flatnonzero(np.isfinite(z["lh"][:, 0, 0])), np.ones(int(np.isfinite(z["lh"][:, 0, 0]).sum())), s=9, color="#0a8a7b", marker="s")
        a.scatter(np.flatnonzero(np.isfinite(z["rh"][:, 0, 0])), np.zeros(int(np.isfinite(z["rh"][:, 0, 0]).sum())), s=9, color="#c7682a", marker="s")
        a.set_yticks([0, 1], ["R", "L"], fontsize=7); a.set_ylim(-0.7, 1.7); a.set_xlim(-1, 80)
        a.set_ylabel(NAME[v].split(" (")[0], rotation=0, ha="right", va="center", fontsize=8); a.tick_params(axis="x", labelsize=7)
    ax[-1].set_xlabel("sampled frame index (~15 fps of the file's own frame rate)", fontsize=8)
    ax[0].legend(loc="upper right", fontsize=7, frameon=False)
    fig.suptitle(f"Figure V2. Query {med}: hand detected per sampled frame (squares) and the frames kept by idle trimming (yellow)", fontsize=9.5)
    fig.tight_layout(); fig.savefig(REP / "V2_timeline.png", dpi=130, facecolor="white"); plt.close(fig)

    # V3: detection failures - lowest active-hand detection query; frame inside the active range where B misses a hand
    worst = S.sort_values("active_any_hand").query_id.iloc[:3].tolist(); fig, ax = plt.subplots(3, 4, figsize=(12, 9.3))
    for r, q in enumerate(worst):
        hq = load_holistic("query", q, "holistic_v1"); lo, hi = active_range(hq); zq = lm("B_orig", q)
        miss = [t for t in range(lo, min(hi, zq["pose"].shape[0])) if not np.isfinite(zq["lh"][t, 0, 0]) and not np.isfinite(zq["rh"][t, 0, 0])]
        t0 = miss[len(miss) // 2] if miss else (lo + hi) // 2
        src = kept_index(int(zq["n_src_frames"]), float(zq["src_fps"]))[t0]
        for c, v in enumerate(["B_orig", "C_crop", "D_mirror", "E_slow"]):
            img, z, t = same_frame(v, q, S, src); L, R = draw(ax[r, c], img, z, t)
            ax[r, c].set_title(f"{q} · {NAME[v].split(' (')[0]}\nL:{'yes' if L else 'no'} R:{'yes' if R else 'no'}", fontsize=8.5)
    fig.suptitle("Figure V3. Detection failures: the three sampled queries with the lowest hand detection during signing.\n"
                 "A frame inside the signing range where the current pipeline finds no hand, shown in four variants.", fontsize=10)
    fig.tight_layout(); fig.savefig(REP / "V3_detection_failures.png", dpi=120, facecolor="white"); plt.close(fig)

    # V4: similarity matrix with / without trimming for one positive pair of the representative query
    from wpp.contrastive import ContrastiveSpotter
    from wpp.features_cache import FeatureStore
    P = pd.read_csv(REP / "selected_dev_pairs.csv", dtype=str); s_id = P[(P.query_id == med) & (P.is_present == "1")].sentence_id.iloc[0]
    ck = torch.load(ROOT / "models" / "P1b_pair_s0_e40.pt", weights_only=False, map_location="cpu"); a = ck["args"]
    m = ContrastiveSpotter(ck["din"], a["d"], a["layers"], 8, a["dropout"], interaction=not a["no_interaction"]).eval(); m.load_state_dict(ck["model"])
    xs = FeatureStore(FeatConfig()).get("sentence", s_id)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a_, (trim, nm) in zip(ax, ((True, "B current: idle frames trimmed"), (False, "A: no idle trimming"))):
        xq = featurize(h, FeatConfig(trim_query=trim), is_query=True)
        with torch.no_grad():
            q = ((torch.from_numpy(xq)[None] - ck["mean"]) / ck["std"]); s = ((torch.from_numpy(xs)[None] - ck["mean"]) / ck["std"])
            zq, vq, _ = m.enc(q, torch.tensor([q.shape[1]]), 1); zs, _, _ = m.enc(s, torch.tensor([s.shape[1]]), 0)
            A = (zs[0] @ zq[0].T).numpy(); sig = float((zs[0] @ vq[0]).max())
        im = a_.imshow(A.T, aspect="auto", cmap="viridis", vmin=-0.4, vmax=1.0, origin="lower")
        a_.set_xlabel("sentence frame (t_s)"); a_.set_ylabel("query frame (t_q)")
        a_.set_title(f"{nm}\nquery frames {xq.shape[0]}, sigma = max_t <z_s[t], v_q> = {sig:.3f}", fontsize=9)
    fig.colorbar(im, ax=ax, label="cosine similarity of L2-normalised frame embeddings")
    fig.suptitle(f"Figure V4. Learned similarity matrix A = z_s z_q^T (model P1b_pair_s0_e40) for positive dev pair "
                 f"sentence {s_id} / query {med}", fontsize=9.5, y=1.06)
    fig.savefig(REP / "V4_similarity_trim.png", dpi=130, facecolor="white", bbox_inches="tight"); plt.close(fig)
    print("V1-V4 written for representative query", med, "and failures", worst)


if __name__ == "__main__":
    main()
