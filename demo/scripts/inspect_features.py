"""Stage 4: the model's input features, loaded exactly as training loads them (wpp.features_cache.FeatureStore).

  python demo/scripts/inspect_features.py                     # the demo's positive pair
  python demo/scripts/inspect_features.py --query BCg3zE796A --sentence nXA9Qpj2z7E_clip_11

CPU only, reads cached files. Prints shapes, the meaning of every block of the 100 numbers, one frame vector,
missing-hand representation and the standardisation used by the model; writes
demo/visualizations/features_<query>_<sentence>.png (heatmaps of both matrices + hand-flag timelines).
"""
from __future__ import annotations

import argparse

from _common import VIS, banner, example_pairs, load_model

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.preprocess import FeatConfig  # noqa: E402

BLOCKS = [("body: 7 points x (x, y), shoulder frame", 0, 14), ("left-hand shape: 21 x (x, y), wrist-relative", 14, 56),
          ("right-hand shape: 21 x (x, y), wrist-relative", 56, 98), ("left-hand flag", 98, 99), ("right-hand flag", 99, 100)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--query"); ap.add_argument("--sentence")
    a = ap.parse_args()
    s, q, _ = example_pairs()["clear_pos"]
    q, s = a.query or q, a.sentence or s
    store = FeatureStore(FeatConfig())
    xq, xs = store.get("query", q), store.get("sentence", s)
    banner("STAGE 4 · model input features (FeatureStore.get -> preprocess.featurize on the cached landmarks)")
    print(f"query    {q}: X_q shape {xq.shape}  ({xq.shape[0]} frames after idle trimming, ~{xq.shape[0] / 15:.1f} s)")
    print(f"sentence {s}: X_s shape {xs.shape}  ({xs.shape[0]} frames, ~{xs.shape[0] / 15:.1f} s)")
    print("(the cached landmarks can trim a frame differently from a fresh re-extraction)")
    print("lengths differ per video; the model pads a batch to the longest and masks the padding.\n")
    for name, lo, hi in BLOCKS:
        print(f"  columns {lo:3d}-{hi - 1:3d}  {name:48s} query mean {xq[:, lo:hi].mean():+.3f}  sentence mean {xs[:, lo:hi].mean():+.3f}")
    t = int(np.argmax(xq[:, 98] + xq[:, 99]))
    print(f"\nquery frame {t} as 100 numbers (rounded):")
    for name, lo, hi in BLOCKS[:3]:
        print(f"  {name.split(':')[0]:16s}: {" ".join(f"{v:+.2f}" for v in xq[t, lo:hi][:14])}{' ...' if hi - lo > 14 else ''}")
    print(f"  flags (L, R)    : {xq[t, 98]:.0f} {xq[t, 99]:.0f}")
    miss = np.flatnonzero(xq[:, 98] == 0)
    if len(miss):
        f = miss[0]
        print(f"\nmissing left hand in query frame {f}: flag = {xq[f, 98]:.0f}; its 42 shape values are interpolated from neighbours "
              f"(first values {" ".join(f"{v:+.2f}" for v in xq[f, 14:18])}), or all 0 if the hand never appears in the video.")
    print(f"left hand detected in {xq[:, 98].mean():.0%} of query frames, right hand in {xq[:, 99].mean():.0%};"
          f" sentence: {xs[:, 98].mean():.0%} / {xs[:, 99].mean():.0%}")
    try:
        _, ck = load_model("P1b_pair_s0_e40")
        mu, sd = ck["mean"].numpy(), ck["std"].numpy()
        z = (xs - mu) / sd
        print(f"\nmodel input = (X - mean) / std with the statistics stored in the checkpoint (first 500 training sentences):"
              f"\n  standardised sentence: mean {z.mean():+.3f}, std {z.std():.3f} (roughly 0 and 1: the statistics come from other videos, so one video is not exactly standard)")
    except SystemExit as e:
        print(e)
    fig = plt.figure(figsize=(11, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[4, 1], width_ratios=[max(len(xq), 20), len(xs)])
    for k, (x, title) in enumerate(((xq, f"query {q} ({len(xq)} frames)"), (xs, f"sentence {s} ({len(xs)} frames)"))):
        ax = fig.add_subplot(gs[0, k]); v = np.clip(x[:, :98], -3, 3)
        ax.imshow(v.T, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest")
        for b in (14, 56):
            ax.axhline(b - 0.5, color="k", lw=0.8)
        ax.set_yticks([7, 35, 77]); ax.set_yticklabels(["body", "left hand", "right hand"] if k == 0 else ["", "", ""])
        ax.set_title(title, fontsize=10, loc="left"); ax.set_xticks([])
        ax2 = fig.add_subplot(gs[1, k]); ax2.step(range(len(x)), x[:, 98] + 1.2, where="mid", color="#00897B", label="left flag")
        ax2.step(range(len(x)), x[:, 99], where="mid", color="#C7782A", label="right flag")
        ax2.set_yticks([0.5, 1.7]); ax2.set_yticklabels(["R", "L"] if k == 0 else ["", ""]); ax2.set_xlabel("frame (15 per second)")
    fig.suptitle("Model input features: columns = frames, rows = the 98 coordinates (flags below)", x=0.01, ha="left", fontsize=11)
    out = VIS / f"features_{q}_{s}.png"; fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"\nheatmap -> {out.relative_to(VIS.parents[1])}")


if __name__ == "__main__":
    main()
