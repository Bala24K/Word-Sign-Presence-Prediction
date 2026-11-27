"""Approach A (raw-video augmentation): does zoom / shear / side crop applied to the *frames*
change what MediaPipe detects, and is the landmark-space version (approach B) equivalent?

For a fixed random sample of training query and sentence videos, each video is processed
with a fresh MediaPipe HolisticLandmarker (VIDEO mode, ~15 fps, same frame sampling as
src/wpp/extract.py) in several variants: original frames and frames warped with fixed
augmentation parameters. Nothing in data/ is modified; landmarks go to
outputs/augmentation/video_study/. Labels are never read.

  python scripts/aug_video_study.py --n 24 --workers 8        # extraction (CPU)
  python scripts/aug_video_study.py --analyse                  # summary + figure
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wpp.augment import (IDENTITY, apply_points, compose, crop_matrix, shear_matrix,  # noqa: E402
                         transform_holistic, warp_frame, zoom_matrix)
from wpp.data import Holistic, load_holistic, load_split, video_index  # noqa: E402

OUT = ROOT / "outputs" / "augmentation" / "video_study"
REPORT = ROOT / "reports" / "augmentation"


def variants(h: Holistic) -> dict:
    """Fixed, moderately strong parameters (the upper end of the training ranges)."""
    sh = (h.pose[:, 11, :2] + h.pose[:, 12, :2]) / 2
    cx, cy = np.nanmedian(sh, 0) if np.isfinite(sh).any() else (0.5, 0.5)
    z = 1.3
    cx, cy = float(np.clip(cx, 0.5 / z, 1 - 0.5 / z)), float(np.clip(cy, 0.5 / z, 1 - 0.5 / z))
    Z = zoom_matrix(z, cx, cy)
    return {"orig": (IDENTITY, None),
            "zoom1.3": (Z, None),
            "shear0.2": (shear_matrix(0.2), None),
            "cropL0.15": (crop_matrix(0.15, "left"), None),
            "cropR0.15": (crop_matrix(0.15, "right"), None),
            "all3": (compose(Z, shear_matrix(0.2), crop_matrix(0.15, "left")), None)}


def run_one(task):
    kind, vid, path, name, M, strip = task
    out = OUT / f"{kind}__{vid}__{name}.npz"
    if out.exists():
        return {"kind": kind, "id": vid, "variant": name, "status": "cached"}
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    from wpp.extract import FACE_IDX, MODEL, _arr
    t0 = time.time()
    opts = vision.HolisticLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)),
                                            running_mode=vision.RunningMode.VIDEO)
    lm = vision.HolisticLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1.0, src_fps / 15.0)
    pose, lh, rh, face = [], [], [], []
    i, nxt = 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i + 1e-6 >= nxt:
            nxt += step
            rgb = cv2.cvtColor(warp_frame(frame, np.asarray(M), strip), cv2.COLOR_BGR2RGB)
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)),
                                    int(round(i * 1000.0 / src_fps)))
            pose.append(_arr(r.pose_landmarks, 33, 4)); lh.append(_arr(r.left_hand_landmarks, 21, 3))
            rh.append(_arr(r.right_hand_landmarks, 21, 3)); face.append(_arr(r.face_landmarks, 478, 3)[FACE_IDX])
        i += 1
    cap.release(); lm.close()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, pose=np.stack(pose), lh=np.stack(lh), rh=np.stack(rh), face=np.stack(face),
                        fps=np.float32(src_fps / step), src_fps=np.float32(src_fps), n_src_frames=np.int32(i),
                        M=np.asarray(M))
    return {"kind": kind, "id": vid, "variant": name, "status": "ok", "sec": time.time() - t0}


def load(kind, vid, name) -> Holistic:
    z = np.load(OUT / f"{kind}__{vid}__{name}.npz")
    return Holistic(z["pose"], z["lh"], z["rh"], z["face"], float(z["fps"]), float(z["src_fps"]), int(z["n_src_frames"]))


def sample_ids(n, seed=0):
    tr = load_split("train")
    r = np.random.default_rng(seed)
    q = sorted(r.choice(sorted(tr.query_id.unique()), n, replace=False))
    s = sorted(r.choice(sorted(tr.sentence_id.unique()), n, replace=False))
    return [("query", v) for v in q] + [("sentence", v) for v in s]


def analyse(n):
    from wpp.preprocess import FeatConfig, featurize
    items = sample_ids(n)
    rows = []
    for kind, vid in items:
        base = load(kind, vid, "orig")
        cached = load_holistic(kind, vid, "holistic_v1")
        V = variants(cached)
        for name, (M, strip) in V.items():
            if not (OUT / f"{kind}__{vid}__{name}.npz").exists():
                continue
            real = load(kind, vid, name)                     # MediaPipe on warped frames
            sim, _ = transform_holistic(base, M, strip)        # landmark-space simulation
            r = {"kind": kind, "id": vid, "variant": name, "T": real.T}
            for hn in ("lh", "rh"):
                r[f"{hn}_det_real"] = float(np.isfinite(getattr(real, hn)[:, 0, 0]).mean())
                r[f"{hn}_det_sim"] = float(np.isfinite(getattr(sim, hn)[:, 0, 0]).mean())
            r["pose_det_real"] = float(np.isfinite(real.pose[:, 11, 0]).mean())
            # geometric equivalence: landmark error between real and simulated (frame-width units)
            if real.T == sim.T:
                errs = []
                for a, b in ((real.pose[:, [0, 11, 12, 13, 14, 15, 16], :2], sim.pose[:, [0, 11, 12, 13, 14, 15, 16], :2]),
                             (real.lh[..., :2], sim.lh[..., :2]), (real.rh[..., :2], sim.rh[..., :2])):
                    d = np.linalg.norm(a - b, axis=-1)
                    errs.append(d[np.isfinite(d)])
                r["body_err"] = float(np.median(errs[0])) if len(errs[0]) else None
                he = np.concatenate(errs[1:])
                r["hand_err"] = float(np.median(he)) if len(he) else None
                fa = featurize(real, FeatConfig(), kind == "query"); fb = featurize(sim, FeatConfig(), kind == "query")
                f0 = featurize(base, FeatConfig(), kind == "query")
                if fa.shape == fb.shape:
                    r["feat_diff_real_vs_sim"] = float(np.abs(fa - fb).mean())
                if fa.shape == f0.shape:
                    r["feat_diff_real_vs_orig"] = float(np.abs(fa - f0).mean())
                if fb.shape == f0.shape:
                    r["feat_diff_sim_vs_orig"] = float(np.abs(fb - f0).mean())
            if name == "orig" and real.T == cached.T:   # noise floor: fresh re-run vs cached features
                fc = featurize(cached, FeatConfig(), kind == "query")
                if fc.shape == featurize(real, FeatConfig(), kind == "query").shape:
                    r["feat_diff_orig_vs_cache"] = float(np.abs(featurize(real, FeatConfig(), kind == "query") - fc).mean())
            rows.append(r)
    import pandas as pd
    df = pd.DataFrame(rows)
    REPORT.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORT / "video_study_rows.csv", index=False)
    agg = df.groupby(["kind", "variant"]).agg(
        n=("id", "count"), lh_real=("lh_det_real", "mean"), rh_real=("rh_det_real", "mean"),
        lh_sim=("lh_det_sim", "mean"), rh_sim=("rh_det_sim", "mean"), pose_real=("pose_det_real", "mean"),
        body_err=("body_err", "median"), hand_err=("hand_err", "median"),
        feat_real_vs_sim=("feat_diff_real_vs_sim", "mean"), feat_real_vs_orig=("feat_diff_real_vs_orig", "mean"),
        feat_sim_vs_orig=("feat_diff_sim_vs_orig", "mean"), feat_orig_vs_cache=("feat_diff_orig_vs_cache", "mean"))
    order = ["orig", "zoom1.3", "shear0.2", "cropL0.15", "cropR0.15", "all3"]
    agg = agg.reindex([(k, v) for k in ("query", "sentence") for v in order]).round(4)
    # paired change in hand detection vs the original run (same fresh-landmarker procedure)
    o = df[df.variant == "orig"].set_index(["kind", "id"])
    df["hand_det_real"] = (df.lh_det_real + df.rh_det_real) / 2
    deltas = []
    for (k, v), g in df.groupby(["kind", "variant"]):
        if v == "orig":
            continue
        base_det = (o.loc[[(k, i) for i in g.id], "lh_det_real"].to_numpy() + o.loc[[(k, i) for i in g.id], "rh_det_real"].to_numpy()) / 2
        d = g.hand_det_real.to_numpy() - base_det
        deltas.append({"kind": k, "variant": v, "mean_delta_hand_det": float(d.mean()),
                       "n_better": int((d > 0.01).sum()), "n_worse": int((d < -0.01).sum()), "n": len(d)})
    summary = {"n_per_kind": n, "aggregate": json.loads(agg.reset_index().to_json(orient="records")),
               "paired_hand_detection_change": deltas}
    (REPORT / "video_study_summary.json").write_text(json.dumps(summary, indent=2))
    print(agg.to_string()); print(pd.DataFrame(deltas).round(3).to_string())
    figure(items)


def figure(items):
    """Original vs augmented frames with the MediaPipe landmarks found on each warped frame."""
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    idx = video_index()
    pick = [next(i for i in items if i[0] == "query"), next(i for i in items if i[0] == "sentence")]
    names = ["orig", "zoom1.3", "shear0.2", "cropL0.15", "cropR0.15", "all3"]
    fig, axes = plt.subplots(2, len(names), figsize=(2.3 * len(names), 5.0))
    for r, (kind, vid) in enumerate(pick):
        cached = load_holistic(kind, vid, "holistic_v1")
        V = variants(cached)
        cap = cv2.VideoCapture(str(idx[(kind, vid)]))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
        ok, frame = cap.read(); cap.release()
        fps_src = cached.src_fps; t_idx = int((n // 2) / max(1.0, fps_src / 15.0))
        for c, name in enumerate(names):
            M, strip = V[name]
            img = cv2.cvtColor(warp_frame(frame, M, strip), cv2.COLOR_BGR2RGB)
            ax = axes[r, c]; ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
            real = load(kind, vid, name)
            t = min(t_idx, real.T - 1)
            for hand, col in ((real.lh, "#e8a33d"), (real.rh, "#3dbbe8")):
                if np.isfinite(hand[t, 0, 0]):
                    ax.scatter(hand[t, :, 0] * img.shape[1], hand[t, :, 1] * img.shape[0], s=4, c=col)
            p = real.pose[t, [0, 11, 12, 13, 14, 15, 16], :2]
            ax.scatter(p[:, 0] * img.shape[1], p[:, 1] * img.shape[0], s=8, c="#ffffff", edgecolors="k", linewidths=0.4)
            ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
            if r == 0:
                ax.set_title(name, fontsize=9)
        axes[r, 0].set_ylabel(kind, fontsize=9)
    fig.suptitle("Raw-video augmentation: MediaPipe landmarks re-detected on each warped frame "
                 "(white = body, orange = left hand, blue = right hand)", fontsize=9)
    fig.tight_layout()
    REPORT.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORT / "fig_augmentation_examples.png", dpi=150)
    print("wrote", REPORT / "fig_augmentation_examples.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24, help="videos per kind")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    if a.analyse:
        return analyse(a.n)
    idx = video_index()
    tasks = []
    for kind, vid in sample_ids(a.n):
        V = variants(load_holistic(kind, vid, "holistic_v1"))
        tasks += [(kind, vid, str(idx[(kind, vid)]), name, M.tolist(), strip) for name, (M, strip) in V.items()]
    t0 = time.time()
    with Pool(a.workers) as p:
        for k, r in enumerate(p.imap_unordered(run_one, tasks), 1):
            if k % 24 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} done, {time.time()-t0:.0f}s", flush=True)
    print("extraction finished")


if __name__ == "__main__":
    main()
