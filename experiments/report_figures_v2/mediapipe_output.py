"""Genuine MediaPipe Holistic output, drawn with MediaPipe's OWN drawing utilities, on real dataset frames.

The detector is configured exactly as in src/wpp/extract.py (model file models/mediapipe/holistic_landmarker.task,
RunningMode.VIDEO, frames sampled at ~15 fps, millisecond timestamps from the source frame index). The video is run
from its first frame up to the shown frame, so VIDEO-mode tracking state is the same as in a normal extraction.
Drawing: mediapipe.tasks.python.vision.drawing_utils.draw_landmarks with the default MediaPipe styles
(pose connections, hand connections, face-mesh contours). No landmark is drawn by hand.

Also written: the numeric check against the cached NPZ for the same frame (frame alignment) and the raw output
frames as PNG "screenshots" in reports/report_figures_v2/mediapipe_raw/.

  python experiments/report_figures_v2/mediapipe_output.py
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from common import NAVY, OUT, PAGE_W, QUERY, SENTENCE, kept_indices, plt, read_frames, save
from wpp.data import load_holistic, video_index
from wpp.extract import MODEL
from wpp.preprocess import BODY_IDX

UPSCALE = 3                        # draw on a 900 x 900 copy so lines stay sharp in print (coordinates unchanged)


def run_detector(path, upto_sampled):
    """Run the project's detector configuration on the video until sampled frame `upto_sampled`; return
    (BGR frame, result) of that frame."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    lm = vision.HolisticLandmarker.create_from_options(vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)), running_mode=vision.RunningMode.VIDEO))
    frames, fps = read_frames(path); keep = kept_indices(len(frames), fps)
    res = None
    for j, i in enumerate(keep[:upto_sampled + 1]):
        rgb = cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)
        res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)),
                                  int(round(i * 1000.0 / fps)))
    lm.close()
    return frames[keep[upto_sampled]], res, keep[upto_sampled], fps


def draw_full(img, r):
    """Everything the detector returned, drawn by MediaPipe's own utilities and default styles."""
    from mediapipe.tasks.python.vision import drawing_styles as ds, drawing_utils as du
    from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections as FC
    from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarksConnections as HC
    from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarksConnections as PC
    out = img.copy()
    if r.face_landmarks:
        du.draw_landmarks(out, r.face_landmarks, FC.FACE_LANDMARKS_CONTOURS, landmark_drawing_spec=None,
                          connection_drawing_spec=ds.get_default_face_mesh_contours_style())
    if r.pose_landmarks:
        du.draw_landmarks(out, r.pose_landmarks, PC.POSE_LANDMARKS, landmark_drawing_spec=ds.get_default_pose_landmarks_style())
    for hand in (r.left_hand_landmarks, r.right_hand_landmarks):
        if hand:
            du.draw_landmarks(out, hand, HC.HAND_CONNECTIONS, ds.get_default_hand_landmarks_style(),
                              ds.get_default_hand_connections_style())
    return out


def draw_retained(img, r):
    """Only what preprocessing keeps: 7 pose points (nose, shoulders, elbows, wrists) and both 21-point hands,
    drawn with the same MediaPipe utility (a subset of the same detector output)."""
    from mediapipe.tasks.python.vision import drawing_utils as du
    from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarksConnections as HC
    out = img.copy()
    if r.pose_landmarks:
        pts = [r.pose_landmarks[k] for k in BODY_IDX]              # order: 0 nose,1 L sh,2 R sh,3 L el,4 R el,5 L wr,6 R wr
        from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarksConnections as PC
        conn = [PC.Connection(a, b) for a, b in ((1, 2), (1, 3), (3, 5), (2, 4), (4, 6))]
        du.draw_landmarks(out, pts, conn, du.DrawingSpec(color=(255, 255, 255), thickness=3, circle_radius=5),
                          du.DrawingSpec(color=(255, 255, 255), thickness=3))
    for hand, col in ((r.left_hand_landmarks, (0, 138, 255)), (r.right_hand_landmarks, (231, 217, 0))):
        if hand:
            du.draw_landmarks(out, hand, HC.HAND_CONNECTIONS, du.DrawingSpec(color=col, thickness=2, circle_radius=3),
                              du.DrawingSpec(color=col, thickness=2))
    return out


def counts(r):
    return {"pose": len(r.pose_landmarks or []), "left_hand": len(r.left_hand_landmarks or []),
            "right_hand": len(r.right_hand_landmarks or []), "face": len(r.face_landmarks or [])}


def check_cache(kind, vid, t, r):
    c = load_holistic(kind, vid, "holistic_v1")
    det = np.array([[p.x, p.y] for p in r.pose_landmarks]) if r.pose_landmarks else None
    d = {"frame": t, "cached_T": c.T}
    if det is not None:
        d["pose_max_abs_diff_vs_cache"] = float(np.nanmax(np.abs(det[BODY_IDX] - c.pose[t, BODY_IDX, :2])))
    for nm, hand, ch in (("left", r.left_hand_landmarks, c.lh), ("right", r.right_hand_landmarks, c.rh)):
        if hand and np.isfinite(ch[t, 0, 0]):
            d[f"{nm}_hand_max_abs_diff_vs_cache"] = float(np.max(np.abs(np.array([[p.x, p.y] for p in hand]) - ch[t, :, :2])))
        else:
            d[f"{nm}_hand"] = f"detected now: {bool(hand)}, in cache: {bool(np.isfinite(ch[t, 0, 0]))}"
    return d


def figure(kind, vid, t, name, title):
    path = video_index()[(kind, vid)]
    frame, r, src_i, fps = run_detector(path, t)
    big = cv2.resize(frame, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
    full, kept = draw_full(big, r), draw_retained(big, r)
    raw = OUT / "mediapipe_raw"; raw.mkdir(exist_ok=True)
    for tag, im in (("original", big), ("full_output", full), ("retained", kept)):
        cv2.imwrite(str(raw / f"{kind}_{vid}_f{t}_{tag}.png"), im)
    n = counts(r)
    fig, ax = plt.subplots(1, 3, figsize=(PAGE_W, 2.55), gridspec_kw=dict(wspace=0.04))
    caps = ["(a) Original frame", "(b) MediaPipe output", "(c) Points we keep"]
    for a, im, cap in zip(ax, (big, full, kept), caps):
        a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); a.set_axis_off(); a.set_title(cap, fontsize=10)
    fig.suptitle(title, fontsize=10.5, color=NAVY, y=1.0)
    save(fig, name)
    info = {"kind": kind, "id": vid, "sampled_frame": t, "source_frame": src_i, "time_s": round(src_i / fps, 2),
            "detected_counts": n, "cache_check": check_cache(kind, vid, t, r)}
    return info


def main():
    info = [figure("query", QUERY, 17, "R4_mediapipe_query.png", f"Query video {QUERY}, sampled frame 17"),
            figure("sentence", SENTENCE, 66, "R5_mediapipe_sentence.png", f"Sentence video {SENTENCE}, sampled frame 66")]
    (OUT / "mediapipe_output_check.json").write_text(json.dumps(info, indent=2)); print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
