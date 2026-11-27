"""Dataset sample frames and feature-preprocessing plots, from real videos and the project's own featurize().

  R1_query_frames.png      one query video over time (rest -> sign -> rest), frame times and trimming status
  R2_sentence_frames.png   one sentence video over time (continuous signing, news layout)
  R3_dataset_samples.png   four other queries and four other sentences (one frame each), with IDs
  R6_body_norm.png         the 7 body landmarks of one frame: image coordinates vs shoulder-normalised features
  R7_hand_norm.png         one hand: image coordinates vs wrist-relative, size-normalised features
  R8_trajectories.png      landmark trajectories over the query video: raw detections, interpolation, trimming

  python experiments/report_figures_v2/data_and_features.py
"""
from __future__ import annotations

import cv2
import numpy as np

from common import NAVY, ORANGE, PAGE_W, QUERY, SENTENCE, TEAL, GREY, kept_indices, plt, read_frames, save
from wpp.data import load_holistic, load_split, video_index
from wpp.preprocess import BODY_IDX, FeatConfig, _interp, active_range, featurize

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
BODY_NAMES = ["nose", "L shoulder", "R shoulder", "L elbow", "R elbow", "L wrist", "R wrist"]


def rgb(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)


def strip(kind, vid, n, name, title, mark_trim):
    frames, fps = read_frames(video_index()[(kind, vid)])
    h = load_holistic(kind, vid, "holistic_v1"); keep = kept_indices(len(frames), fps)
    lo, hi = active_range(h) if mark_trim else (0, h.T)
    sel = np.linspace(0, len(keep) - 1, n).round().astype(int)
    cols = 4; rows = int(np.ceil(n / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(PAGE_W, 1.75 * rows + 0.35), gridspec_kw=dict(wspace=0.05, hspace=0.28))
    for a, j in zip(ax.ravel(), sel):
        a.imshow(rgb(frames[keep[j]])); a.set_xticks([]); a.set_yticks([])
        lab = f"{keep[j] / fps:.1f} s"
        if mark_trim:
            inside = lo <= j < hi
            lab += "\nsigning (kept)" if inside else "\nrest (trimmed)"
            for s in a.spines.values():
                s.set_edgecolor(TEAL if inside else "#bbbbbb"); s.set_linewidth(2.5)
        a.set_title(lab, fontsize=9.5)
    for a in ax.ravel()[len(sel):]:
        a.set_axis_off()
    fig.suptitle(title, fontsize=10.5, color=NAVY, y=0.995)
    save(fig, name)
    return len(frames) / fps, len(frames), fps


def samples():
    tr = load_split("train"); rng = np.random.default_rng(7)
    qs = sorted(set(tr.query_id) - {QUERY}); ss = sorted(set(tr.sentence_id) - {SENTENCE})
    qs = list(rng.choice(qs, 4, replace=False)); ss = list(rng.choice(ss, 4, replace=False))
    fig, ax = plt.subplots(2, 4, figsize=(PAGE_W, 4.3), gridspec_kw=dict(wspace=0.05, hspace=0.5))
    for r, (kind, ids) in enumerate((("query", qs), ("sentence", ss))):
        for a, v in zip(ax[r], ids):
            frames, fps = read_frames(video_index()[(kind, v)])
            a.imshow(rgb(frames[len(frames) // 2])); a.set_xticks([]); a.set_yticks([])
            a.set_title(kind + "\n" + (v.replace("_clip_", "\nclip ") if kind == "sentence" else v), fontsize=8.5)
    save(fig, "R3_dataset_samples.png")
    return qs, ss


def body_norm():
    h = load_holistic("query", QUERY, "holistic_v1"); lo, hi = active_range(h); t = 17
    x = featurize(h, FeatConfig(), is_query=True)[t - lo]
    raw = h.pose[t, BODY_IDX, :2]; feat = x[:14].reshape(7, 2)
    fig, ax = plt.subplots(1, 2, figsize=(PAGE_W, 3.0))
    for a, P, ttl, xl, yl in ((ax[0], raw, "(a) MediaPipe output", "x (fraction of image width)", "y (fraction of image height)"),
                              (ax[1], feat, "(b) Feature columns 0-13", "x (shoulder widths)", "y (shoulder widths)")):
        for i, j in ((1, 2), (1, 3), (3, 5), (2, 4), (4, 6)):
            a.plot(P[[i, j], 0], P[[i, j], 1], color=GREY, lw=1.5)
        a.scatter(P[:, 0], P[:, 1], color=ORANGE, s=30, zorder=3)
        offs = {0: (5, 4), 1: (5, 5), 2: (-8, -14), 3: (-10, 8), 4: (5, 6), 5: (5, 5), 6: (5, 6)}
        for k, nm in enumerate(BODY_NAMES):
            a.annotate(nm, P[k], xytext=offs[k], textcoords="offset points", fontsize=8.5,
                       ha="right" if k in (2, 3) else "left")
        a.invert_yaxis(); a.set_title(ttl, fontsize=10); a.set_xlabel(xl, fontsize=9); a.set_ylabel(yl, fontsize=9)
        a.set_aspect("equal", adjustable="datalim"); a.grid(alpha=0.3)
    ax[1].axhline(0, color="#999", lw=0.8); ax[1].axvline(0, color="#999", lw=0.8)
    save(fig, "R6_body_norm.png")
    sw = np.linalg.norm(h.pose[lo:hi, 11, :2] - h.pose[lo:hi, 12, :2], axis=-1)
    return {"frame": t, "median_shoulder_width": float(np.median(sw)), "nose_feature": feat[0].round(3).tolist()}


def hand_norm():
    h = load_holistic("query", QUERY, "holistic_v1"); lo, hi = active_range(h); t = 17
    x = featurize(h, FeatConfig(), is_query=True)[t - lo]
    raw = h.rh[t, :, :2]; feat = x[56:98].reshape(21, 2)
    fig, ax = plt.subplots(1, 2, figsize=(PAGE_W, 3.0), gridspec_kw=dict(wspace=0.38))
    for a, P, ttl, xl in ((ax[0], raw, "(a) MediaPipe output", "x (fraction of image width)"),
                          (ax[1], feat, "(b) Feature columns 56-97", "x (hand lengths from the wrist)")):
        for i, j in HAND_EDGES:
            a.plot(P[[i, j], 0], P[[i, j], 1], color=TEAL, lw=1.3)
        a.scatter(P[:, 0], P[:, 1], color=TEAL, s=18, zorder=3)
        for k, nm, off in ((0, "0 wrist", (18, 4)), (4, "4 thumb tip", (10, -26)), (8, "8 index tip", (-30, 22)), (9, "9 middle knuckle", (-10, 24))):
            a.annotate(nm, P[k], xytext=off, textcoords="offset points", fontsize=8.5, color="#222",
                       arrowprops=dict(arrowstyle="->", color="#222", lw=0.8))
        a.invert_yaxis(); a.set_title(ttl, fontsize=10); a.set_xlabel(xl, fontsize=9); a.grid(alpha=0.3)
        a.set_aspect("equal", adjustable="datalim")
    ax[0].set_ylabel("y (fraction of image height)", fontsize=9); ax[1].set_ylabel("y (hand lengths)", fontsize=9)
    ax[1].axhline(0, color="#999", lw=0.8); ax[1].axvline(0, color="#999", lw=0.8)
    save(fig, "R7_hand_norm.png")


def trajectories():
    h = load_holistic("query", QUERY, "holistic_v1"); lo, hi = active_range(h); T = h.T
    x_full = featurize(h, FeatConfig(trim_query=False), is_query=True)      # same features, all frames (to show trimming)
    t = np.arange(T) / float(h.fps)
    L = dict(fontsize=8, frameon=True, framealpha=0.95, edgecolor="#ccc")
    fig, ax = plt.subplots(3, 1, figsize=(PAGE_W, 6.0), sharex=True, gridspec_kw=dict(hspace=0.42))
    for a in ax:
        a.axvspan(lo / h.fps, (hi - 0.001) / h.fps, color="#fff1c2")
    # (a) hand-model wrist height, exactly what active_range tests
    sy = np.nanmedian((h.pose[:, 11, 1] + h.pose[:, 12, 1]) / 2)
    sw = np.nanmedian(np.linalg.norm(h.pose[:, 11, :2] - h.pose[:, 12, :2], axis=-1))
    for hand, nm, c in ((h.lh, "left-hand wrist (hand model)", TEAL), (h.rh, "right-hand wrist (hand model)", ORANGE)):
        d = np.isfinite(hand[:, 0, 1]); ax[0].scatter(t[d], hand[d, 0, 1], s=12, color=c, label=nm, zorder=3)
    ax[0].axhline(sy + 1.6 * sw, color=NAVY, ls="--", lw=1, label="trimming line  y_sh + 1.6 w_sh")
    ax[0].invert_yaxis(); ax[0].set_ylabel("y in image\n(up = higher)", fontsize=9)
    ax[0].set_title("(a) Hand detections tested by active_range (yellow = frames kept)", fontsize=10, loc="left")
    ax[0].legend(loc="lower right", **L)
    det = np.isfinite(h.rh[:, 0, 0]); filled, _ = _interp(h.rh[:, :, :2].astype(np.float32))
    ax[1].plot(t, filled[:, 8, 0], color=GREY, lw=1.2, ls="--", label="after interpolation (_interp)")
    ax[1].scatter(t[det], h.rh[det, 8, 0], color=ORANGE, s=14, zorder=3, label="detected by MediaPipe")
    ax[1].set_ylabel("x in image", fontsize=9)
    ax[1].set_title("(b) Right index fingertip: detected frames and filled gaps", fontsize=10, loc="left")
    ax[1].legend(loc="lower right", **L)
    ax[2].plot(t, x_full[:, 13], color=ORANGE, lw=1.6, label="right wrist y (col. 13, shoulder widths)")
    ax[2].plot(t, x_full[:, 72], color=TEAL, lw=1.6, label="right index tip x (col. 72, hand lengths)")
    ax[2].step(t, x_full[:, 99], where="mid", color=NAVY, lw=1, label="right-hand flag (col. 99)")
    ax[2].set_ylabel("feature value", fontsize=9); ax[2].set_xlabel("time (s); 15 sampled frames per second", fontsize=9)
    ax[2].set_title("(c) The same signals as model features", fontsize=10, loc="left")
    ax[2].legend(loc="upper right", **L); ax[2].set_ylim(-1.0, 4.4)
    save(fig, "R8_trajectories.png")
    return {"T": T, "trim": [int(lo), int(hi)], "fps": float(h.fps), "right_hand_detected_frames": int(det.sum()),
            "trim_line_y": float(sy + 1.6 * sw)}


def main():
    import json
    info = {"query_strip": strip("query", QUERY, 8, "R1_query_frames.png", f"Query video {QUERY}: one isolated sign, 8 frames across the clip", True),
            "sentence_strip": strip("sentence", SENTENCE, 8, "R2_sentence_frames.png", f"Sentence video {SENTENCE}: continuous signing in a news broadcast", False)}
    info["samples"] = samples(); info["body"] = body_norm(); hand_norm(); info["traj"] = trajectories()
    print(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    main()
