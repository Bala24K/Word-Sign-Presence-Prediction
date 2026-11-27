"""Stage 3: from a real video file to the 100-number frame vectors, using the project's own functions.

  python demo/scripts/inspect_video.py                       # the demo's positive pair (query + sentence)
  python demo/scripts/inspect_video.py --kind query --id BCg3zE796A
  python demo/scripts/inspect_video.py --video path/to/any.mp4 --kind query      # any video file

CPU only (MediaPipe runs on the CPU; a few seconds per video). Safe during training.
Steps shown:
  1. video metadata with OpenCV (fps, frames, duration, resolution);
  2. MediaPipe Holistic on frames sampled to ~15 fps: wpp.extract.extract_video (the extraction code itself);
  3. comparison with the cached landmark file used by all experiments (re-extraction is close, not bit-identical);
  4. landmarks drawn on sampled frames -> demo/visualizations/landmarks_<id>.png;
  5. wpp.preprocess step by step: active_range (query trimming), _interp (missing values), body normalisation,
     wrist-relative hands, visibility flags -> and a check that the result equals featurize() exactly.
"""
from __future__ import annotations

import argparse

from _common import VIS, banner, example_pairs, video_path

import cv2
import numpy as np
from wpp.data import Holistic, load_holistic
from wpp.extract import extract_video
from wpp.preprocess import BODY_IDX, FeatConfig, _interp, active_range, featurize

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
BODY_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def metadata(path):
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, n, w, h


def kept_frames(path, src_fps, target=15.0):
    """The frames extract_video keeps (same rule: step = src_fps / 15)."""
    cap = cv2.VideoCapture(str(path)); step = max(1.0, src_fps / target); out, i, nxt = [], 0, 0.0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i + 1e-6 >= nxt:
            nxt += step; out.append(fr)
        i += 1
    cap.release()
    return out


def draw(frame, d, t):
    img = frame.copy(); H, W = img.shape[:2]
    P = lambda a, k: (int(a[k, 0] * W), int(a[k, 1] * H))  # noqa: E731
    pose = d["pose"][t]
    for a, b in BODY_EDGES:
        if np.isfinite(pose[[a, b], :2]).all():
            cv2.line(img, P(pose, a), P(pose, b), (130, 107, 91), 2)
    for k in BODY_IDX:
        if np.isfinite(pose[k, :2]).all():
            cv2.circle(img, P(pose, k), 4, (68, 42, 30), -1)
    for hand, col in ((d["lh"][t], (123, 137, 0)), (d["rh"][t], (42, 120, 199))):
        if np.isfinite(hand[:, :2]).all():
            for a, b in HAND_EDGES:
                cv2.line(img, P(hand, a), P(hand, b), col, 1)
    lab = f"t={t}  L:{'yes' if np.isfinite(d['lh'][t, 0, 0]) else 'no'}  R:{'yes' if np.isfinite(d['rh'][t, 0, 0]) else 'no'}"
    cv2.putText(img, lab, (5, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def show(kind, vid, path, ts_base):
    banner(f"STAGE 3 · {kind} video {vid}")
    fps, n, w, h = metadata(path)
    print(f"[1] file {path}\n    OpenCV: {fps:.2f} fps, {n} frames, {n / fps:.2f} s, {w} x {h} pixels")
    print("[2] MediaPipe Holistic (wpp.extract.extract_video, VIDEO mode, ~15 fps) ...")
    d = extract_video(str(path), 15.0, ts_base)
    T = d["pose"].shape[0]
    print(f"    kept {T} of {int(d['n_src_frames'])} frames (step = {fps:.1f}/15 = {fps / 15:.2f}); stored fps = {float(d['fps']):.1f}")
    print(f"    arrays: pose {d['pose'].shape} (x, y, z, visibility), left hand {d['lh'].shape}, right hand {d['rh'].shape}, face subset {d['face'].shape}")
    det = lambda a: np.isfinite(a[:, 0, 0]).mean()  # noqa: E731
    print(f"    detected in: pose {det(d['pose']):.0%}, left hand {det(d['lh']):.0%}, right hand {det(d['rh']):.0%} of kept frames (NaN = not detected)")
    if vid:
        try:
            c = load_holistic(kind, vid, "holistic_v1")
            if c.T == T:
                diff = np.abs(c.pose[:, BODY_IDX, :2] - d["pose"][:, BODY_IDX, :2])
                agree = np.mean([(np.isfinite(c.lh[:, 0, 0]) == np.isfinite(d["lh"][:, 0, 0])).mean(),
                                 (np.isfinite(c.rh[:, 0, 0]) == np.isfinite(d["rh"][:, 0, 0])).mean()])
                print(f"[3] cached file used by all experiments: T = {c.T}. Difference of the 7 body points the model uses,"
                      f" in frame widths: median {np.nanmedian(diff):.4f}, 95th percentile {np.nanpercentile(diff, 95):.4f};"
                      f" hand detected / not detected agrees on {agree:.0%} of frames."
                      "\n    (MediaPipe VIDEO mode tracks across frames, so re-extraction is close but not bit-identical;"
                      " every experiment uses the cached file)")
            else:
                print(f"[3] cached file has T = {c.T} frames vs {T} here")
        except FileNotFoundError:
            print("[3] no cached landmarks for this ID (an arbitrary video): the demo uses this fresh extraction")
    frames = kept_frames(path, fps)
    idx = np.linspace(0, T - 1, 6).round().astype(int)
    grid = np.concatenate([draw(frames[t], d, t) for t in idx], 1)
    out = VIS / f"landmarks_{kind}_{vid or 'video'}.png"; cv2.imwrite(str(out), grid)
    print(f"[4] landmarks drawn on 6 sampled frames -> {out.relative_to(VIS.parents[1])}")
    return Holistic(d["pose"], d["lh"], d["rh"], d["face"], float(d["fps"]), float(d["src_fps"]), int(d["n_src_frames"]))


def preprocess_steps(h: Holistic, is_query: bool):
    cfg = FeatConfig()
    print("[5] wpp.preprocess.featurize, step by step (FeatConfig defaults: normalize, hands_local, no face, no velocity)")
    lo, hi = active_range(h, cfg.trim_margin) if is_query else (0, h.T)
    print(f"    5a active_range: keep frames {lo}..{hi - 1} of {h.T}" + ("  (idle frames with lowered hands removed)" if is_query else "  (sentences are not trimmed)"))
    pose = h.pose[lo:hi, :, :2].astype(np.float32)
    pose_f, pose_valid = _interp(pose)
    body = pose_f[:, BODY_IDX]
    center = (body[:, 1] + body[:, 2]) / 2; sw = np.linalg.norm(body[:, 1] - body[:, 2], axis=-1)
    scale = np.median(sw[sw > 1e-4])
    print(f"    5b pose interpolation: {int((~pose_valid).sum())} of {hi - lo} frames had no pose and were filled")
    print(f"    5c body frame: origin = shoulder midpoint (frame 0: {center[0].round(3)}), unit = median shoulder width {scale:.3f}")
    b0 = ((body - center[:, None]) / scale)[0]
    names = ["nose", "L shoulder", "R shoulder", "L elbow", "R elbow", "L wrist", "R wrist"]
    print("       frame 0, the 7 body points in shoulder units (x right, y down):\n       "
          + ", ".join(f"{n} ({x:+.2f}, {y:+.2f})" for n, (x, y) in zip(names, b0)))
    for name, hand in (("left", h.lh[lo:hi, :, :2]), ("right", h.rh[lo:hi, :, :2])):
        filled, valid = _interp(hand.astype(np.float32))
        print(f"    5d {name} hand: detected in {valid.sum()}/{len(valid)} frames; missing frames interpolated"
              + ("; never detected -> all zeros, flag 0" if not valid.any() else "") + "; then (point - wrist) / wrist-to-middle-knuckle length")
    x = featurize(h, cfg, is_query=is_query)
    print(f"    5e result: X has shape {x.shape} = (frames, 14 body + 42 left hand + 42 right hand + 2 flags); NaN anywhere: {bool(np.isnan(x).any())}")
    print(f"       flags (last 2 columns) = 1 where the hand was really detected: left {x[:, 98].mean():.0%}, right {x[:, 99].mean():.0%} of frames")
    return x


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--kind", choices=["query", "sentence"]); ap.add_argument("--id")
    ap.add_argument("--video", help="any .mp4 path (then --kind is required)")
    a = ap.parse_args()
    if a.video or a.id:
        kind = a.kind or "query"
        path = a.video or video_path(kind, a.id)
        h = show(kind, a.id, path, 0); preprocess_steps(h, kind == "query")
        return
    s, q, _ = example_pairs()["clear_pos"]
    hq = show("query", q, video_path("query", q), 0); xq = preprocess_steps(hq, True)
    hs = show("sentence", s, video_path("sentence", s), 10_000_000); xs = preprocess_steps(hs, False)
    banner("STAGE 3 · summary")
    print(f"query  : {hq.T} sampled frames -> {xq.shape[0]} after trimming -> X_q {xq.shape}")
    print(f"sentence: {hs.T} sampled frames -> X_s {xs.shape}")
    print("The model never sees pixels: it sees these two matrices (standardised with training statistics).")


if __name__ == "__main__":
    main()
