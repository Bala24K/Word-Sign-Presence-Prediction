"""Shared helpers for the v1.1 report figures (22 Nov 2026).

Every figure is generated from real data: dataset video frames, MediaPipe output produced by the project's own
extraction settings, the cached landmark files, the project's featurize(), or the trained checkpoints.
Figures are sized for an A4 page (6.5 in wide) with text of at least 9 pt at the printed size.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
OUT = ROOT / "reports" / "report_figures_v2"; OUT.mkdir(parents=True, exist_ok=True)
PAGE_W = 6.5                       # inches, printed width of a full-width figure
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 9, "figure.dpi": 100, "savefig.dpi": 220,
                     "font.family": "DejaVu Sans"})
NAVY, TEAL, ORANGE, GREY, RED, GREEN = "#24324f", "#0a8a7b", "#c7682a", "#5b6b82", "#b03a48", "#3d6b4a"

QUERY = "BCg3zE796A"               # demo query (fold-0 dev positive pair with the sentence below)
SENTENCE = "nXA9Qpj2z7E_clip_11"
NEG_SENTENCE = "QZBfmttsurc_clip_15"   # fold-0 dev negative pair with the same query


def read_frames(path):
    import cv2
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0; fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)                 # BGR
    cap.release()
    return fr, fps


def kept_indices(n, fps, target=15.0):
    """Source-frame indices kept by src/wpp/extract.py (step = fps / 15)."""
    step = max(1.0, fps / target); idx, nxt = [], 0.0
    for i in range(n):
        if i + 1e-6 >= nxt:
            nxt += step; idx.append(i)
    return idx


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", name)
