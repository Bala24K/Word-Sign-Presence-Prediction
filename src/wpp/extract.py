
from __future__ import annotations

import json
import os
import time
import traceback

import cv2
import numpy as np

from .data import ROOT, feature_path

MODEL = ROOT / "models" / "mediapipe" / "holistic_landmarker.task"
# Reduced face subset: nose tip, eyebrows, eye corners/lids, lip contour.
FACE_IDX = [1, 70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
            33, 133, 362, 263, 159, 145, 386, 374,
            61, 291, 0, 17, 13, 14, 78, 308]
REQUIRED = ("pose", "lh", "rh", "face", "fps", "src_fps", "n_src_frames")

_landmarker = None


def _get_landmarker():
    global _landmarker
    if _landmarker is None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        opts = vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)),
            running_mode=vision.RunningMode.VIDEO,
        )
        _landmarker = vision.HolisticLandmarker.create_from_options(opts)
        _landmarker._mp = mp  # keep module handle
    return _landmarker


def _arr(lms, n, dims):
    out = np.full((n, dims), np.nan, np.float32)
    if lms:
        for i, lm in enumerate(lms[:n]):
            v = [lm.x, lm.y, lm.z]
            if dims == 4:
                v.append(getattr(lm, "visibility", 1.0) or 0.0)
            out[i] = v
    return out


def is_valid_cache(path) -> bool:
    try:
        with np.load(path) as z:
            return all(k in z.files for k in REQUIRED) and z["pose"].shape[0] > 0
    except Exception:
        return False


def extract_video(video_path: str, target_fps: float, ts_base: int) -> dict:
    """Decode video, run holistic on frames subsampled to ~target_fps."""
    lm = _get_landmarker()
    mp = lm._mp
    cap = cv2.VideoCapture(str(video_path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1.0, src_fps / target_fps) if target_fps > 0 else 1.0
    pose, lh, rh, face = [], [], [], []
    i, next_keep = 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i + 1e-6 >= next_keep:
            next_keep += step
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            # timestamps must strictly increase across calls of this landmarker
            ts = ts_base + int(round(i * 1000.0 / src_fps))
            r = lm.detect_for_video(img, ts)
            pose.append(_arr(r.pose_landmarks, 33, 4))
            lh.append(_arr(r.left_hand_landmarks, 21, 3))
            rh.append(_arr(r.right_hand_landmarks, 21, 3))
            f = _arr(r.face_landmarks, 478, 3)
            face.append(f[FACE_IDX])
        i += 1
    cap.release()
    if not pose:
        raise RuntimeError("no frames decoded")
    return dict(pose=np.stack(pose), lh=np.stack(lh), rh=np.stack(rh), face=np.stack(face),
                fps=np.float32(src_fps / step), src_fps=np.float32(src_fps),
                n_src_frames=np.int32(i))


_ts_clock = [0]


def process_one(args) -> dict:
    kind, vid, path, version, target_fps = args
    out = feature_path(kind, vid, version)
    if out.exists() and is_valid_cache(out):
        return {"kind": kind, "id": vid, "status": "cached"}
    t0 = time.time()
    try:
        # A fresh VIDEO-mode landmarker requires monotonic timestamps; keep a per-process clock.
        d = extract_video(path, target_fps, _ts_clock[0])
        _ts_clock[0] += int(d["n_src_frames"] * 1000.0 / float(d["src_fps"])) + 10_000
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + f".tmp{os.getpid()}.npz")
        np.savez_compressed(tmp, **d)
        os.replace(tmp, out)
        T = d["pose"].shape[0]
        return {"kind": kind, "id": vid, "status": "ok", "T": int(T), "sec": time.time() - t0,
                "pose_rate": float(np.isfinite(d["pose"][:, 0, 0]).mean()),
                "lh_rate": float(np.isfinite(d["lh"][:, 0, 0]).mean()),
                "rh_rate": float(np.isfinite(d["rh"][:, 0, 0]).mean())}
    except Exception as e:  # record and continue
        return {"kind": kind, "id": vid, "status": "fail", "error": repr(e),
                "trace": traceback.format_exc()[-500:]}


def write_config(version: str, target_fps: float):
    p = feature_path("x", "x", version).parents[1] / "feature_config.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "version": version, "extractor": "mediapipe HolisticLandmarker (Tasks API, VIDEO mode)",
        "model": MODEL.name, "target_fps": target_fps,
        "arrays": {"pose": "(T,33,4) x,y,z,visibility image-normalized",
                   "lh": "(T,21,3)", "rh": "(T,21,3)",
                   "face": f"(T,{len(FACE_IDX)},3) subset idx {FACE_IDX}"},
        "missing": "NaN when part not detected",
    }, indent=2))
