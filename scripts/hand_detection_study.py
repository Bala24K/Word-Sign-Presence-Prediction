"""Experiment P3, stage 1: can cropping / upscaling raise MediaPipe hand detection on QUERY videos?

Variants (fresh HolisticLandmarker per video, same ~15 fps sampling as src/wpp/extract.py):
  orig      : 300 x 300 frames as stored (re-run, so the comparison uses the same procedure)
  up2       : whole frame upscaled to 600 x 600 (resolution only)
  signer600 : square crop around the signer (union of upper-body pose points and wrists over the
              whole video from the cached landmarks, + 25% margin, extended upward to the head),
              resized to 600 x 600; landmarks are mapped back to original image coordinates.
The crop box is computed from the video's own cached pose (no labels).
Outputs: outputs/hand_study/<variant>/query/<id>.npz (same format as holistic_v1),
         reports/contrastive/hand_detection_study.json

  python scripts/hand_detection_study.py --n 80 --workers 4
  python scripts/hand_detection_study.py --all --variant signer600 --workers 8   # stage 2 (all queries)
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
from wpp.data import load_holistic, load_split, video_index  # noqa: E402

OUT = ROOT / "outputs" / "hand_study"
UPPER = [0, 11, 12, 13, 14, 15, 16, 23, 24]


def crop_box(kind, vid, margin=0.25):
    """Square box (x0, y0, side) in normalised coords around the signer's upper body + hands."""
    h = load_holistic(kind, vid, "holistic_v1")
    pts = [h.pose[:, UPPER, :2].reshape(-1, 2), h.lh[..., :2].reshape(-1, 2), h.rh[..., :2].reshape(-1, 2)]
    p = np.concatenate(pts); p = p[np.isfinite(p).all(1)]
    if len(p) < 10:
        return 0.0, 0.0, 1.0
    lo, hi = np.quantile(p, 0.01, 0), np.quantile(p, 0.99, 0)
    side = float(max(hi - lo) * (1 + 2 * margin))
    side = min(max(side, 0.4), 1.0)
    c = (lo + hi) / 2
    c[1] -= 0.05 * side                     # bias upward so the head and raised hands stay in
    x0 = float(np.clip(c[0] - side / 2, 0, 1 - side)); y0 = float(np.clip(c[1] - side / 2, 0, 1 - side))
    return x0, y0, side


def run_one(task):
    kind, vid, path, variant, box, out_dir = task
    out = Path(out_dir) / kind / f"{vid}.npz"
    if out.exists():
        return {"id": vid, "variant": variant, "status": "cached"}
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    from wpp.extract import FACE_IDX, MODEL, _arr
    lm = vision.HolisticLandmarker.create_from_options(vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)), running_mode=vision.RunningMode.VIDEO))
    cap = cv2.VideoCapture(str(path)); src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1.0, src_fps / 15.0); i, nxt = 0, 0.0
    x0, y0, side = box
    R = {"pose": [], "lh": [], "rh": [], "face": []}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i + 1e-6 >= nxt:
            nxt += step
            H, W = frame.shape[:2]
            if variant == "orig":
                img, sx, sy, ox, oy = frame, 1.0, 1.0, 0.0, 0.0
            elif variant == "up2":
                img = cv2.resize(frame, (W * 2, H * 2), interpolation=cv2.INTER_CUBIC); sx = sy = 1.0; ox = oy = 0.0
            else:
                a, b, s = int(round(x0 * W)), int(round(y0 * H)), int(round(side * W))
                img = cv2.resize(frame[b:b + s, a:a + s], (600, 600), interpolation=cv2.INTER_CUBIC)
                sx = sy = s / W; ox, oy = a / W, b / H
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                             data=np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))),
                                    int(round(i * 1000.0 / src_fps)))
            for key, lms, n, d in (("pose", r.pose_landmarks, 33, 4), ("lh", r.left_hand_landmarks, 21, 3),
                                   ("rh", r.right_hand_landmarks, 21, 3), ("face", r.face_landmarks, 478, 3)):
                arr = _arr(lms, n, d)
                arr[:, 0] = arr[:, 0] * sx + ox; arr[:, 1] = arr[:, 1] * sy + oy   # back to original coords
                R[key].append(arr[FACE_IDX] if key == "face" else arr)
        i += 1
    cap.release(); lm.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, **{k: np.stack(v) for k, v in R.items()}, fps=np.float32(src_fps / step),
                        src_fps=np.float32(src_fps), n_src_frames=np.int32(i), crop_box=np.array(box, np.float32))
    tmp.replace(out)
    return {"id": vid, "variant": variant, "status": "ok"}


def det(path):
    z = np.load(path)
    return float(np.isfinite(z["lh"][:, 0, 0]).mean()), float(np.isfinite(z["rh"][:, 0, 0]).mean()), z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--all", action="store_true"); ap.add_argument("--variant", default=None)
    a = ap.parse_args()
    idx = video_index(); tr = load_split("train")
    allq = sorted(set(tr.query_id) | set(load_split("val").query_id) | set(load_split("test").query_id))
    if a.all:
        ids, variants = allq, [a.variant]
        out_root = ROOT / "data" / "processed" / "features" / f"holistic_v2_{a.variant}"
    else:
        ids = sorted(np.random.default_rng(1).choice(sorted(tr.query_id.unique()), a.n, replace=False))
        variants = a.variant and [a.variant] or ["orig", "up2", "signer600"]
        out_root = None
    tasks = []
    for v in variants:
        od = out_root if out_root else OUT / v
        for q in ids:
            tasks.append(("query", q, str(idx[("query", q)]), v, crop_box("query", q) if v == "signer600" else (0, 0, 1), str(od)))
    t0 = time.time()
    with Pool(a.workers) as p:
        for k, _ in enumerate(p.imap_unordered(run_one, tasks), 1):
            if k % 50 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} {time.time()-t0:.0f}s", flush=True)
    if a.all:
        print("done:", out_root); return
    rows = []
    for q in ids:
        r = {"id": q}
        for v in variants:
            lh, rh, z = det(OUT / v / "query" / f"{q}.npz"); r[f"{v}_lh"], r[f"{v}_rh"] = lh, rh
            r[f"{v}_any"] = float((np.isfinite(z["lh"][:, 0, 0]) | np.isfinite(z["rh"][:, 0, 0])).mean())
        c = load_holistic("query", q, "holistic_v1")
        r["cache_lh"], r["cache_rh"] = float(np.isfinite(c.lh[:, 0, 0]).mean()), float(np.isfinite(c.rh[:, 0, 0]).mean())
        # plausibility: wrist from hand model vs pose wrist (should be close if the hand is real)
        z = np.load(OUT / "signer600" / "query" / f"{q}.npz")
        d = []
        for hk, pw in (("lh", 15), ("rh", 16)):
            ok = np.isfinite(z[hk][:, 0, 0]) & np.isfinite(z["pose"][:, pw, 0])
            if ok.any():
                d.append(np.linalg.norm(z[hk][ok, 0, :2] - z["pose"][ok, pw, :2], axis=-1))
        r["signer600_wrist_gap_median"] = float(np.median(np.concatenate(d))) if d else None
        rows.append(r)
    import pandas as pd
    df = pd.DataFrame(rows)
    summ = {"n": len(df), "mean": df.drop(columns="id").mean().round(4).to_dict(),
            "videos_better_signer600_vs_orig": int(((df.signer600_lh + df.signer600_rh) > (df.orig_lh + df.orig_rh) + 0.02).sum()),
            "videos_worse_signer600_vs_orig": int(((df.signer600_lh + df.signer600_rh) < (df.orig_lh + df.orig_rh) - 0.02).sum())}
    (ROOT / "reports" / "contrastive").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "contrastive" / "hand_detection_study.json").write_text(json.dumps(summ, indent=2))
    df.to_csv(ROOT / "reports" / "contrastive" / "hand_detection_study_rows.csv", index=False)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
