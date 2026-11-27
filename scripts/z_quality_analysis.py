"""How much real information does MediaPipe's depth coordinate z carry in our videos? (CPU only, cached landmarks)

Three measurements, each for x, y and z separately, on a fixed sample of training videos (every video is
300 x 300 pixels, so x, y and z share one scale: MediaPipe gives z "roughly on the scale of x"):

  1. Noise-to-signal ratio. noise = median |second difference| over consecutive frames (frame-to-frame jitter,
     which real hand motion at ~15 fps rarely produces); signal = standard deviation over the video.
     Higher ratio = more of the coordinate's variation is jitter.
  2. Bone-length constancy (hands). A finger bone has a fixed physical length. If z were accurate, the 3-D
     length sqrt(dx^2 + dy^2 + dz^2) would vary LESS over a video than the 2-D length (2-D shrinks when a finger
     points at the camera). Coefficient of variation (std / mean) per bone and video, 2-D vs 3-D.
     Control: adding ANY extra positive term lowers the CV a little, so 3-D is also computed with the same z
     values shuffled across frames (same distribution, no link to the pose); only real-z beating shuffled-z
     shows that z carries geometric information.
  3. Shoulder depth. The two shoulders barely move in depth relative to each other while signing, so the
     variation of z(left shoulder) - z(right shoulder) over a video is mostly estimation noise; compared with
     the same quantity for x and y, in units of shoulder width.

  python scripts/z_quality_analysis.py            # -> reports/z_experiment/z_quality.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wpp.data import load_holistic, load_split  # noqa: E402

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20)]
BODY = {"L shoulder": 11, "R shoulder": 12, "L elbow": 13, "R elbow": 14, "L wrist": 15, "R wrist": 16}
N_PER_KIND = 400


def nsr(x):
    """x: (T, D) one coordinate of D points over consecutive valid frames -> noise/signal per point."""
    if len(x) < 5:
        return None
    noise = np.median(np.abs(x[2:] - 2 * x[1:-1] + x[:-2]), axis=0)
    sig = x.std(0)
    ok = sig > 1e-6
    return (noise[ok] / sig[ok]) if ok.any() else None


def longest_valid_run(valid):
    best, cur, start, bs = 0, 0, 0, 0
    for i, v in enumerate(valid):
        cur = cur + 1 if v else 0
        if cur == 1:
            start = i
        if cur > best:
            best, bs = cur, start
    return bs, best


def main():
    tr = load_split("train")
    vids = [("query", v) for v in sorted(tr.query_id.unique())[:N_PER_KIND]] + \
           [("sentence", v) for v in sorted(tr.sentence_id.unique())[:N_PER_KIND]]
    hand_nsr = {a: [] for a in "xyz"}; body_nsr = {a: [] for a in "xyz"}
    rng = np.random.default_rng(0)
    cv2d, cv3d, cv3s = [], [], []; sh = {a: [] for a in "xyz"}; z_range = {"hand": [], "hand_x": [], "body": [], "body_x": []}
    for kind, v in vids:
        h = load_holistic(kind, v, "holistic_v1")
        for hand in (h.lh, h.rh):
            valid = np.isfinite(hand[:, 0, 0])
            s, n = longest_valid_run(valid)
            if n < 8:
                continue
            seg = hand[s:s + n].astype(np.float64)
            rel = seg - seg[:, :1]                                  # wrist-relative, as in the features
            for i, a in enumerate("xyz"):
                r = nsr(rel[:, 1:, i])
                if r is not None:
                    hand_nsr[a].append(np.median(r))
            z_range["hand"].append(np.median(rel[:, 1:, 2].std(0))); z_range["hand_x"].append(np.median(rel[:, 1:, 0].std(0)))
            for i, j in HAND_EDGES:
                d = seg[:, j] - seg[:, i]
                l2, l3 = np.linalg.norm(d[:, :2], axis=1), np.linalg.norm(d, axis=1)
                ls = np.sqrt(l2 ** 2 + rng.permutation(d[:, 2]) ** 2)        # control: z shuffled over frames
                if l2.mean() > 1e-4:
                    cv2d.append(l2.std() / l2.mean()); cv3d.append(l3.std() / l3.mean()); cv3s.append(ls.std() / ls.mean())
        pose = h.pose[..., :3].astype(np.float64)
        valid = np.isfinite(pose[:, 11, 0]) & np.isfinite(pose[:, 12, 0])
        s, n = longest_valid_run(valid)
        if n >= 8:
            seg = pose[s:s + n]
            sw = np.median(np.linalg.norm(seg[:, 11, :2] - seg[:, 12, :2], axis=1))
            mid = (seg[:, 11] + seg[:, 12]) / 2
            pts = (seg[:, list(BODY.values())] - mid[:, None]) / sw
            for i, a in enumerate("xyz"):
                r = nsr(pts[:, :, i])
                if r is not None:
                    body_nsr[a].append(np.median(r))
                sh[a].append(((seg[:, 11, i] - seg[:, 12, i]) / sw).std())
            z_range["body"].append(np.median(pts[:, :, 2].std(0))); z_range["body_x"].append(np.median(pts[:, :, 0].std(0)))
    cv2d, cv3d, cv3s = np.array(cv2d), np.array(cv3d), np.array(cv3s)
    med = lambda d: {a: round(float(np.median(v)), 4) for a, v in d.items()}  # noqa: E731
    res = {
        "sample": {"videos": len(vids), "per_kind": N_PER_KIND, "rule": "first N sorted train query / sentence IDs",
                   "resolution": "300x300 (checked on a sample of 150 videos)"},
        "1_noise_to_signal_hands_wrist_relative": med(hand_nsr) | {"n_hand_segments": len(hand_nsr["z"])},
        "1_noise_to_signal_body_shoulder_frame": med(body_nsr) | {"n_videos": len(body_nsr["z"])},
        "2_bone_length_cv": {"median_cv_2d": round(float(np.median(cv2d)), 4), "median_cv_3d": round(float(np.median(cv3d)), 4),
                             "median_cv_3d_shuffled_z_control": round(float(np.median(cv3s)), 4),
                             "share_3d_more_constant_than_2d": round(float((cv3d < cv2d).mean()), 4),
                             "share_3d_more_constant_than_shuffled_control": round(float((cv3d < cv3s).mean()), 4),
                             "n_bone_tracks": int(len(cv2d))},
        "3_shoulder_difference_std_in_shoulder_widths": med(sh),
        "spread_std_over_video": {"hand_z_vs_x (frame widths)": [round(float(np.median(z_range["hand"])), 4),
                                                                 round(float(np.median(z_range["hand_x"])), 4)],
                                  "body_z_vs_x (shoulder widths)": [round(float(np.median(z_range["body"])), 4),
                                                                    round(float(np.median(z_range["body_x"])), 4)]},
    }
    out = ROOT / "reports" / "z_experiment" / "z_quality.json"; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2)); print(f"-> {out}")


if __name__ == "__main__":
    main()
