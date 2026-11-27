"""Landmark-space audit on real videos: what does each augmentation (training parameters, p = 1)
do to the features and to hand visibility? Output: reports/augmentation/landmark_audit.json"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from wpp.augment import AugConfig, augment_holistic
from wpp.data import load_holistic, load_split
from wpp.preprocess import FeatConfig, featurize

tr = load_split("train"); r = np.random.default_rng(0)
items = [("query", v) for v in r.choice(sorted(tr.query_id.unique()), 300, replace=False)] + \
        [("sentence", v) for v in r.choice(sorted(tr.sentence_id.unique()), 300, replace=False)]
H = {k: load_holistic(*k, "holistic_v1") for k in items}
cfg = FeatConfig(); out = {}
for name in ["zoom", "shear", "crop", "zoom+shear+crop"]:
    aug = AugConfig.from_names(name.split("+"), p=1.0); rng = np.random.default_rng(1)
    for kind in ("query", "sentence"):
        same, diffs, lost, body_oof = 0, [], [], []
        ks = [k for k in items if k[0] == kind]
        for k in ks:
            h = H[k]; f0 = featurize(h, cfg, kind == "query")
            ha, info = augment_holistic(h, aug, rng); f = featurize(ha, cfg, kind == "query")
            if f.shape == f0.shape:
                d = np.abs(f - f0).mean(); diffs.append(d); same += d < 1e-4
            b = info["lh_det_before"] + info["rh_det_before"]; a_ = info["lh_det_after"] + info["rh_det_after"]
            lost.append((b - a_) / b if b > 0 else 0.0); body_oof.append(info["body_oof"])
        out[f"{name}|{kind}"] = {"n": len(ks), "features_unchanged_share": same / len(ks),
                                 "mean_abs_feature_change": float(np.mean(diffs)),
                                 "hand_detections_lost_share": float(np.mean(lost)),
                                 "videos_losing_any_hand_frames": float(np.mean(np.array(lost) > 0)),
                                 "body_points_out_of_frame": float(np.mean(body_oof))}
        print(name, kind, {k: round(v, 4) for k, v in out[f"{name}|{kind}"].items()})
(ROOT / "reports/augmentation/landmark_audit.json").write_text(json.dumps(out, indent=2))
