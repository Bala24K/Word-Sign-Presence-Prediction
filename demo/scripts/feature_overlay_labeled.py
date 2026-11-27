"""One overlay image: every landmark the model uses, drawn on the real video frame and labelled with the
feature columns it fills, plus the sum 14 + 42 + 42 + 2 = 100.

  python demo/scripts/feature_overlay_labeled.py                  # demo query sign BCg3zE796A, frame 17
  python demo/scripts/feature_overlay_labeled.py --id BCg3zE796A --t 20

Cached landmarks (the ones every experiment used); CPU only.
Output: demo/visualizations/feature_overlay_labeled_<kind>_<id>_t<frame>.png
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
from matplotlib.patches import Rectangle  # noqa: E402
from wpp.data import load_holistic  # noqa: E402
from wpp.preprocess import BODY_IDX, FeatConfig, active_range  # noqa: E402

BODY_NAMES = ["nose", "L shoulder", "R shoulder", "L elbow", "R elbow", "L wrist", "R wrist"]
HAND_NAMES = ["wrist", "thumb 1", "thumb 2", "thumb 3", "thumb tip", "index 1", "index 2", "index 3", "index tip",
              "middle 1", "middle 2", "middle 3", "middle tip", "ring 1", "ring 2", "ring 3", "ring tip",
              "little 1", "little 2", "little 3", "little tip"]
C_BODY, C_LH, C_RH, C_FLAG = "#3b4a6b", "#0a8a7b", "#c7682a", "#6f6f6f"
LBL = dict(fontsize=7, color="white", ha="center", va="center")


def label(ax, xy, text, color, off, fs=7):
    ax.annotate(text, xy, xytext=off, textcoords="offset points", fontsize=fs, color="white", ha="center",
                va="center", bbox=dict(facecolor=color, edgecolor="none", pad=1.2, alpha=0.92),
                arrowprops=dict(arrowstyle="-", color=color, lw=0.7), zorder=6)


def hand_panel(ax, tax, img, hand, base, color, name, other=None):
    """Zoomed crop around one hand, points numbered 0-20; key below with each point's 2 columns."""
    import matplotlib.patheffects as pe
    H, W = img.shape[:2]
    px, py = hand[:, 0] * W, hand[:, 1] * H
    cx, cy = px.mean(), py.mean(); half = max(np.ptp(px), np.ptp(py)) * 0.7 + 8
    x0, x1 = int(max(0, cx - half)), int(min(W, cx + half)); y0, y1 = int(max(0, cy - half)), int(min(H, cy + half))
    ax.imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_axis_off()
    if other is not None and np.isfinite(other[0, 0]):          # the other hand, faint, for context
        for i, j in HAND_EDGES:
            ax.plot(other[[i, j], 0] * W, other[[i, j], 1] * H, color="white", lw=0.6, alpha=0.35)
    for i, j in HAND_EDGES:
        ax.plot(px[[i, j]], py[[i, j]], color=color, lw=1.8)
    ax.scatter(px, py, s=38, color=color, edgecolor="white", lw=0.9, zorder=5)
    for k in range(21):
        d = np.array([px[k] - cx, py[k] - cy]); n = np.linalg.norm(d)
        d = d / n if n > 1e-6 else np.array([0.0, -1.0])
        ax.annotate(str(k), (px[k], py[k]), xytext=(d[0] * 10, -d[1] * 10), textcoords="offset points",
                    fontsize=9, fontweight="bold", color=color, ha="center", va="center", zorder=6,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    ax.set_title(f"{name}: 21 points × (x, y) = 42 → columns {base}–{base + 41}", fontsize=11,
                 color=color, fontweight="bold", loc="left")
    tax.set_axis_off(); tax.set_xlim(0, 3); tax.set_ylim(7, 0)
    for k in range(21):
        c, r = divmod(k, 7)
        tax.text(c + 0.02, r + 0.5, f"{k:>2} {HAND_NAMES[k]:<10} {base + 2 * k},{base + 2 * k + 1}",
                 family="monospace", fontsize=8.5, va="center", color="#222")
        tax.add_patch(Rectangle((c, r + 0.12), 0.97, 0.76, color=color, alpha=0.10 if k % 2 else 0.18, lw=0))
    tax.set_title("point  name        columns (x, y)", fontsize=8.5, loc="left", color="#555", family="monospace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="query", choices=["query", "sentence"])
    ap.add_argument("--id", default="BCg3zE796A")
    ap.add_argument("--t", type=int, default=None)
    a = ap.parse_args()

    h = load_holistic(a.kind, a.id, "holistic_v1")
    lo, hi = active_range(h, FeatConfig().trim_margin) if a.kind == "query" else (0, h.T)
    both = np.flatnonzero(np.isfinite(h.lh[lo:hi, 0, 0]) & np.isfinite(h.rh[lo:hi, 0, 0]))
    t = a.t if a.t is not None else lo + int(both[len(both) // 2])
    if not (np.isfinite(h.lh[t, 0, 0]) and np.isfinite(h.rh[t, 0, 0])):
        raise SystemExit(f"frame {t}: both hands must be detected for this picture; try another --t")
    path = video_path(a.kind, a.id)
    fps, *_ = metadata(path)
    frames = kept_frames(path, fps)
    img = cv2.cvtColor(frames[min(t, len(frames) - 1)], cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    fig = plt.figure(figsize=(18, 12.5), dpi=115)
    gs = fig.add_gridspec(3, 3, width_ratios=[1.05, 1, 1], height_ratios=[1, 0.42, 0.17], wspace=0.08, hspace=0.12)
    fig.suptitle(f"Every landmark the model uses, and the feature columns it fills   "
                 f"({a.kind} video {a.id}, frame {t})", fontsize=15, fontweight="bold", y=0.985)

    # ---- full frame: body points (columns 0-13) + both hands in outline -----------------------------------
    ax = fig.add_subplot(gs[0:2, 0]); ax.imshow(img); ax.set_axis_off()
    pose = h.pose[t]
    for i, j in BODY_EDGES:
        ax.plot(pose[[i, j], 0] * W, pose[[i, j], 1] * H, color=C_BODY, lw=3)
    for hand, col in ((h.lh[t], C_LH), (h.rh[t], C_RH)):
        for i, j in HAND_EDGES:
            ax.plot(hand[[i, j], 0] * W, hand[[i, j], 1] * H, color=col, lw=1)
        ax.scatter(hand[:, 0] * W, hand[:, 1] * H, s=8, color=col, zorder=4)
    offs = {0: (0, 28), 1: (60, -18), 2: (-62, -26), 3: (45, 22), 4: (-45, 22), 5: (55, 28), 6: (-60, 30)}
    for n, k in enumerate(BODY_IDX):
        xy = (pose[k, 0] * W, pose[k, 1] * H)
        ax.scatter(*xy, s=70, color=C_BODY, edgecolor="white", lw=1.2, zorder=5)
        label(ax, xy, f"{BODY_NAMES[n]}: {2 * n},{2 * n + 1}", C_BODY, offs[n], fs=8)
    ax.set_title("Body: 7 points × (x, y) = 14 numbers → columns 0–13", fontsize=10.5, color=C_BODY,
                 fontweight="bold", loc="left")
    for hand, col, nm in ((h.lh[t], C_LH, "left hand → zoom"), (h.rh[t], C_RH, "right hand → zoom")):
        px, py = hand[:, 0] * W, hand[:, 1] * H
        ax.add_patch(Rectangle((px.min() - 6, py.min() - 6), np.ptp(px) + 12, np.ptp(py) + 12, fill=False,
                               edgecolor=col, lw=1.5, ls="--"))

    # ---- zoomed hands (columns 14-55 and 56-97) ------------------------------------------------------------
    hand_panel(fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]), img, h.lh[t], 14, C_LH, "Left hand", other=h.rh[t])
    hand_panel(fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2]), img, h.rh[t], 56, C_RH, "Right hand", other=h.lh[t])

    # ---- the sum -------------------------------------------------------------------------------------------
    ax = fig.add_subplot(gs[2, :]); ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 1)
    parts = [(14, C_BODY, "body\n7 pts × 2 = 14\ncols 0–13"), (42, C_LH, "left hand\n21 pts × 2 = 42\ncols 14–55"),
             (42, C_RH, "right hand\n21 pts × 2 = 42\ncols 56–97"), (2, C_FLAG, "")]
    x = 0
    for w, c, txt in parts:
        ax.add_patch(Rectangle((x, 0.18), w - 0.25, 0.64, color=c))
        if txt:
            ax.text(x + w / 2, 0.5, txt, ha="center", va="center", color="white", fontsize=10, fontweight="bold")
        x += w
    ax.annotate("2 flags: hand detected?\n(1 = yes, 0 = filled in)  cols 98, 99", (99, 0.5), xytext=(91, 1.15),
                textcoords="data", fontsize=9, color=C_FLAG, ha="center", arrowprops=dict(arrowstyle="-", color=C_FLAG))
    ax.text(50, -0.25, "14 + 42 + 42 + 2 = 100 numbers per frame     "
            "(x, y only: depth z dropped · 7 of 33 body points · face not used · hands measured from their own wrist)",
            ha="center", va="center", fontsize=11, fontweight="bold", color="#222")

    out = VIS / f"feature_overlay_labeled_{a.kind}_{a.id}_t{t}.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
