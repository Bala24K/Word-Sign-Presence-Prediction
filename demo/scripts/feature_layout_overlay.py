"""One picture of the 100 numbers per frame: which landmark each number comes from.

  python demo/scripts/feature_layout_overlay.py                    # demo query sign BCg3zE796A
  python demo/scripts/feature_layout_overlay.py --kind query --id BCg3zE796A --t 20

Uses the CACHED landmarks (the ones every experiment used) and the project's own featurize(); CPU only.
Output: demo/visualizations/feature_layout_<kind>_<id>_t<frame>.png

Layout of the 100 columns (wpp.preprocess.featurize with the default FeatConfig):
   0-13  body: 7 points (nose, shoulders, elbows, wrists) x (x, y), shoulder-centred, / shoulder width
  14-55  left hand: 21 MediaPipe points x (x, y), minus the wrist, / wrist-to-middle-knuckle length
  56-97  right hand: the same
  98-99  flags: 1 if that hand was really detected in this frame, 0 if filled in
"""
from __future__ import annotations

import argparse

from _common import VIS, video_path
from inspect_video import BODY_EDGES, HAND_EDGES, kept_frames, metadata

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from wpp.data import load_holistic  # noqa: E402
from wpp.preprocess import BODY_IDX, FeatConfig, active_range, featurize  # noqa: E402

BODY_NAMES = ["nose", "L shoulder", "R shoulder", "L elbow", "R elbow", "L wrist", "R wrist"]
C_BODY, C_LH, C_RH, C_FLAG = "#4a5a78", "#0a8a7b", "#c7782a", "#8a8a8a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="query", choices=["query", "sentence"])
    ap.add_argument("--id", default="BCg3zE796A")
    ap.add_argument("--t", type=int, help="frame index (default: the trimmed frame with both hands most spread)")
    a = ap.parse_args()

    h = load_holistic(a.kind, a.id, "holistic_v1")
    cfg = FeatConfig()
    X = featurize(h, cfg, is_query=(a.kind == "query"))
    lo, hi = active_range(h, cfg.trim_margin) if a.kind == "query" else (0, h.T)
    both = np.isfinite(h.lh[lo:hi, 0, 0]) & np.isfinite(h.rh[lo:hi, 0, 0])
    if a.t is None:
        cand = np.flatnonzero(both) if both.any() else np.arange(hi - lo)
        t = lo + int(cand[len(cand) // 2])
    else:
        t = a.t
    row = X[t - lo]

    path = video_path(a.kind, a.id)
    fps, *_ = metadata(path)
    frames = kept_frames(path, fps)
    if len(frames) != h.T:
        print(f"note: video gives {len(frames)} sampled frames, cache has {h.T}; using nearest frame")
    img = cv2.cvtColor(frames[min(t, len(frames) - 1)], cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    fig = plt.figure(figsize=(16, 10), dpi=110)
    gs = fig.add_gridspec(2, 3, height_ratios=[3.2, 1.3], width_ratios=[1.5, 1, 1], hspace=0.28, wspace=0.18)
    fig.suptitle(f"The 100 numbers the model sees for one frame  ({a.kind} {a.id}, frame {t}; "
                 f"trimmed frames {lo}-{hi - 1} of {h.T})", fontsize=14, fontweight="bold")

    # --- panel 1: video frame with landmarks -------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(img); ax.set_axis_off()
    ax.set_title("1. MediaPipe landmarks on the video frame", loc="left", fontsize=11)
    pose = h.pose[t]
    for i, j in BODY_EDGES:
        ax.plot(pose[[i, j], 0] * W, pose[[i, j], 1] * H, color=C_BODY, lw=2.5)
    for n, k in enumerate(BODY_IDX):
        x, y = pose[k, 0] * W, pose[k, 1] * H
        ax.scatter(x, y, s=60, color=C_BODY, edgecolor="white", zorder=4)
        off = {2: (-75, 25), 6: (-75, -30)}.get(n, (6, -6))   # shoulder and wrist can overlap in 2-D: spread labels
        ax.annotate(f"{BODY_NAMES[n]}\ncols {2 * n}-{2 * n + 1}", (x, y), xytext=off, textcoords="offset points",
                    fontsize=7.5, color="white", bbox=dict(facecolor=C_BODY, edgecolor="none", pad=1.5, alpha=0.85),
                    arrowprops=dict(arrowstyle="-", color="white", lw=0.8) if n in (2, 6) else None)
    for hand, col, name in ((h.lh[t], C_LH, "left hand"), (h.rh[t], C_RH, "right hand")):
        if not np.isfinite(hand[0, 0]):
            continue
        for i, j in HAND_EDGES:
            ax.plot(hand[[i, j], 0] * W, hand[[i, j], 1] * H, color=col, lw=1.2)
        ax.scatter(hand[:, 0] * W, hand[:, 1] * H, s=14, color=col, edgecolor="white", lw=0.5, zorder=4)

    # --- panels 2 and 3: each hand in its own coordinates (what columns 14-97 contain) -------------------
    for c, (base, col, name) in enumerate(((14, C_LH, "left hand"), (56, C_RH, "right hand"))):
        ax = fig.add_subplot(gs[0, 1 + c])
        pts = row[base:base + 42].reshape(21, 2)
        flag = row[98 + c]
        for i, j in HAND_EDGES:
            ax.plot(pts[[i, j], 0], pts[[i, j], 1], color=col, lw=1.5)
        ax.scatter(pts[:, 0], pts[:, 1], s=40, color=col, edgecolor="white", zorder=3)
        for k in range(21):
            ax.annotate(str(k), pts[k], xytext=(3, 3), textcoords="offset points", fontsize=7, color="#222")
        ax.axhline(0, color="#ccc", lw=0.8, zorder=0); ax.axvline(0, color="#ccc", lw=0.8, zorder=0)
        ax.invert_yaxis(); ax.set_aspect("equal")
        ax.set_title(f"{2 + c}. {name}: cols {base}-{base + 41}\n21 points x (x, y) = 42 numbers; flag col {98 + c} = {flag:.0f}",
                     loc="left", fontsize=10)
        ax.set_xlabel("wrist = (0, 0); unit = wrist-to-middle-knuckle length\n"
                      "0 wrist · 4 thumb tip · 8 index tip · 12 middle · 16 ring · 20 little", fontsize=8)
        ax.tick_params(labelsize=7)

    # --- panel 4: the 100-number vector itself ------------------------------------------------------------
    ax = fig.add_subplot(gs[1, :])
    cols = [C_BODY] * 14 + [C_LH] * 42 + [C_RH] * 42 + [C_FLAG] * 2
    ax.bar(np.arange(100), row, color=cols, width=0.85)
    ax.axhline(0, color="#999", lw=0.6)
    for x0, x1, lab, c in ((0, 13, "body 7 pts x 2 = 14", C_BODY), (14, 55, "left hand 21 pts x 2 = 42", C_LH),
                           (56, 97, "right hand 21 pts x 2 = 42", C_RH), (98, 99, "flags 2", C_FLAG)):
        ax.axvspan(x0 - 0.5, x1 + 0.5, color=c, alpha=0.07)
        ax.text((x0 + x1) / 2, 1.02, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9,
                color=c, fontweight="bold")
    ax.set_xlim(-1, 100); ax.set_xticks([0, 13, 14, 55, 56, 97, 98, 99]); ax.tick_params(labelsize=8)
    ax.set_xlabel("column of the frame vector  (14 + 42 + 42 + 2 = 100)", fontsize=9)
    ax.set_ylabel("value", fontsize=9)
    ax.set_title("4. The actual 100 numbers for this frame (before the training-set standardisation)", loc="left",
                 fontsize=11, pad=18)

    out = VIS / f"feature_layout_{a.kind}_{a.id}_t{t}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"frame {t}: X shape {X.shape}; both hands detected: {bool(both[t - lo])}")
    print(f"wrist columns (should be 0): left {row[14:16]}, right {row[56:58]}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
