"""How reproducible is landmark extraction? Re-extract a few videos in a fresh process and compare with the cache.
Output: reports/extraction_repro_check.json"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from wpp.data import load_holistic, video_index
from wpp.preprocess import FeatConfig, featurize
from predict import holistic_from_video
idx = video_index(); out = []
items = [("query", "RDzJd8q6Ze"), ("query", "a1on2dQfP4"), ("sentence", "Lt5GAA6MIuM_clip_26"), ("sentence", "-8tmH7kTQEs_clip_17")]
for kind, vid in items:
    fresh = holistic_from_video(str(idx[(kind, vid)])); cached = load_holistic(kind, vid, "holistic_v1")
    same_T = fresh.T == cached.T
    pose_diff = float(np.nanmean(np.abs(fresh.pose[..., :2] - cached.pose[..., :2]))) if same_T else None
    hand_det_agree = float(((np.isfinite(fresh.rh[:, 0, 0]) == np.isfinite(cached.rh[:, 0, 0])) &
                            (np.isfinite(fresh.lh[:, 0, 0]) == np.isfinite(cached.lh[:, 0, 0]))).mean()) if same_T else None
    a, b = featurize(fresh, FeatConfig(), kind == "query"), featurize(cached, FeatConfig(), kind == "query")
    out.append({"kind": kind, "id": vid, "frames_equal": bool(same_T), "bit_identical_pose": bool(same_T and np.array_equal(fresh.pose, cached.pose, equal_nan=True)),
                "mean_abs_pose_xy_diff": pose_diff, "hand_detection_agreement": hand_det_agree,
                "featurized_shapes": [list(a.shape), list(b.shape)],
                "featurized_mean_abs_diff": float(np.abs(a - b).mean()) if a.shape == b.shape else None})
(ROOT / "reports/extraction_repro_check.json").write_text(json.dumps(out, indent=2))
for o in out: print(o)
