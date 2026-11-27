"""Step 2: write each transformed query video, run MediaPipe Holistic on it, save the landmarks, measure costs.

Per (query, variant):
  1. transform: B_orig uses the original file as is; the others are written with OpenCV's 'mp4v' encoder
     (R_reenc = identity, so the encoder's own effect can be separated from the transformation);
  2. extract: a FRESH HolisticLandmarker (VIDEO mode) per video, same ~15 fps frame sampling and the same
     NaN-when-missing arrays as src/wpp/extract.py (functions _arr, FACE_IDX, MODEL reused); timestamps from the
     file's own frame rate;
  3. C_crop landmarks are mapped back to original-frame coordinates (x * side + x0), so features are comparable.
Outputs: outputs/preprocessing_comparison/{videos,landmarks}/<variant>/<id>.{mp4,npz};
         reports/preprocessing_comparison/raw_extraction.csv

  python experiments/query_preprocessing/run_extraction.py --workers 6
"""
from __future__ import annotations

import argparse
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from common import EXTRACT_VARIANTS, OUT, REP, SPEED, TARGET_FPS, UPPER_NOHIP


def crop_box(qid):
    """Square box (x0, y0, side), normalised, around nose/shoulders/elbows/wrists and both hands over the whole
    video, from the video's own cached landmarks (label-free). 0.5-99.5% quantiles + 10% margin, kept inside the
    frame. No minimum size (the earlier study's clamp to >= 0.4 made its crop equal to the full frame)."""
    from wpp.data import load_holistic
    h = load_holistic("query", qid, "holistic_v1")
    p = np.concatenate([h.pose[:, UPPER_NOHIP, :2].reshape(-1, 2), h.lh[..., :2].reshape(-1, 2), h.rh[..., :2].reshape(-1, 2)])
    p = p[np.isfinite(p).all(1)]
    lo, hi = np.quantile(p, 0.005, 0), np.quantile(p, 0.995, 0)
    side = float(min(1.0, max(hi - lo) * 1.2))
    c = (lo + hi) / 2
    x0 = float(np.clip(c[0] - side / 2, 0, 1 - side)); y0 = float(np.clip(c[1] - side / 2, 0, 1 - side))
    return x0, y0, side


def write_variant(src, dst, variant, box):
    import cv2
    cap = cv2.VideoCapture(str(src)); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(3)), int(cap.get(4))
    out_fps = fps * SPEED.get(variant, 1.0)
    wr = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (W, H))
    x0, y0, side = box
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if variant == "D_mirror":
            fr = cv2.flip(fr, 1)
        elif variant == "C_crop":
            a, b, s = int(round(x0 * W)), int(round(y0 * H)), int(round(side * W))
            fr = cv2.resize(fr[b:b + s, a:a + s], (W, H), interpolation=cv2.INTER_CUBIC if s < W else cv2.INTER_AREA)
        wr.write(fr); n += 1
    cap.release(); wr.release()
    return n


def extract(path, box=None):
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    from wpp.extract import FACE_IDX, MODEL, _arr
    lm = vision.HolisticLandmarker.create_from_options(vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)), running_mode=vision.RunningMode.VIDEO))
    cap = cv2.VideoCapture(str(path)); src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1.0, src_fps / TARGET_FPS); i, nxt = 0, 0.0
    R = {"pose": [], "lh": [], "rh": [], "face": []}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i + 1e-6 >= nxt:
            nxt += step
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                             data=np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))),
                                    int(round(i * 1000.0 / src_fps)))
            for key, lms, n, d in (("pose", r.pose_landmarks, 33, 4), ("lh", r.left_hand_landmarks, 21, 3),
                                   ("rh", r.right_hand_landmarks, 21, 3), ("face", r.face_landmarks, 478, 3)):
                arr = _arr(lms, n, d)
                if box is not None:                       # crop -> original frame coordinates
                    x0, y0, side = box
                    arr[:, 0] = arr[:, 0] * side + x0; arr[:, 1] = arr[:, 1] * side + y0
                R[key].append(arr[FACE_IDX] if key == "face" else arr)
        i += 1
    cap.release(); lm.close()
    return {k: np.stack(v) for k, v in R.items()}, src_fps, step, i


def run_one(task):
    qid, src, variant = task
    import cv2
    vdir, ldir = OUT / "videos" / variant, OUT / "landmarks" / variant
    vdir.mkdir(parents=True, exist_ok=True); ldir.mkdir(parents=True, exist_ok=True)
    row = {"query_id": qid, "variant": variant}
    try:
        box = crop_box(qid) if variant == "C_crop" else (0.0, 0.0, 1.0)
        t0 = time.perf_counter()
        if variant == "B_orig":
            path = src
        else:
            path = vdir / f"{qid}.mp4"; write_variant(src, path, variant, box)
        row["transform_sec"] = time.perf_counter() - t0
        cap = cv2.VideoCapture(str(path))
        row.update(file_bytes=int(path.stat().st_size) if hasattr(path, "stat") else 0, fps=cap.get(5), n_frames=int(cap.get(7)),
                   width=int(cap.get(3)), height=int(cap.get(4)), fourcc=int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace"))
        cap.release()
        row["duration_s"] = row["n_frames"] / row["fps"]
        t1 = time.perf_counter()
        R, src_fps, step, n = extract(path, box if variant == "C_crop" else None)
        row["extract_sec"] = time.perf_counter() - t1
        out = ldir / f"{qid}.npz"
        np.savez_compressed(out, **R, fps=np.float32(src_fps / step), src_fps=np.float32(src_fps), n_src_frames=np.int32(n),
                            crop_box=np.array(box, np.float32))
        row.update(status="ok", T_sampled=int(R["pose"].shape[0]), landmark_bytes=int(out.stat().st_size),
                   pose_rate=float(np.isfinite(R["pose"][:, 0, 0]).mean()), lh_rate=float(np.isfinite(R["lh"][:, 0, 0]).mean()),
                   rh_rate=float(np.isfinite(R["rh"][:, 0, 0]).mean()),
                   any_hand_rate=float((np.isfinite(R["lh"][:, 0, 0]) | np.isfinite(R["rh"][:, 0, 0])).mean()),
                   crop_x0=box[0], crop_y0=box[1], crop_side=box[2])
    except Exception as e:  # recorded, never hidden
        row.update(status="fail", error=repr(e)[:300])
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    from pathlib import Path
    S = pd.read_csv(REP / "selected_queries.csv")
    tasks = [(q, Path(p), v) for v in EXTRACT_VARIANTS for q, p in zip(S.query_id, S.path)]
    t0 = time.time(); rows = []
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(r)
            if k % 30 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} done, {time.time() - t0:.0f}s, failures {sum(x['status'] != 'ok' for x in rows)}", flush=True)
    D = pd.DataFrame(rows).sort_values(["variant", "query_id"])
    D.to_csv(REP / "raw_extraction.csv", index=False)
    print(f"total wall time {time.time() - t0:.0f}s with {a.workers} workers")


if __name__ == "__main__":
    main()
