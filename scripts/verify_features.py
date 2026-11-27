"""Verify cached features against annotation CSVs: coverage per split/kind,
shapes, temporal lengths, detection rates, featurized finiteness, failures.
Writes reports/feature_verification.md."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wpp.data import MANIFESTS, feature_path, load_holistic, split_ids  # noqa: E402
from wpp.extract import is_valid_cache  # noqa: E402
from wpp.preprocess import FeatConfig, featurize  # noqa: E402

V = "holistic_v1"
lines = ["# Feature verification (holistic_v1)\n", "| Split | Kind | IDs in CSV | Valid feature file | Missing | Invalid/corrupt |",
         "|---|---|---|---|---|---|"]
stats = {}
for sp in ("train", "val", "test"):
    ids = split_ids(sp)
    for kind in ("query", "sentence"):
        miss, bad = [], []
        for v in ids[kind]:
            p = feature_path(kind, v, V)
            if not p.exists():
                miss.append(v)
            elif not is_valid_cache(p):
                bad.append(v)
        lines.append(f"| {sp} | {kind} | {len(ids[kind])} | {len(ids[kind]) - len(miss) - len(bad)} | {len(miss)} | {len(bad)} |")
        if miss or bad:
            lines.append(f"|  | examples | | | {miss[:3]} | {bad[:3]} |")

cfg = FeatConfig()
for kind in ("query", "sentence"):
    files = sorted((ROOT / "data/processed/features" / V / kind).glob("*.npz"))
    T, Tf, lh, rh, pose, nonfinite, dims, fps = [], [], [], [], [], 0, Counter(), Counter()
    for f in files:
        h = load_holistic(kind, f.stem, V)
        T.append(h.T); fps[round(h.fps, 1)] += 1
        pose.append(np.isfinite(h.pose[:, 0, 0]).mean()); lh.append(np.isfinite(h.lh[:, 0, 0]).mean())
        rh.append(np.isfinite(h.rh[:, 0, 0]).mean())
        x = featurize(h, cfg, kind == "query"); Tf.append(len(x)); dims[x.shape[1]] += 1
        nonfinite += int(~np.isfinite(x).all())
    T, Tf = np.array(T), np.array(Tf)
    stats[kind] = {"files": len(files), "T_min/med/max": [int(T.min()), int(np.median(T)), int(T.max())],
                   "featurized_T_min/med/max": [int(Tf.min()), int(np.median(Tf)), int(Tf.max())],
                   "feature_dims": dict(dims), "stored_fps": {str(k): v for k, v in fps.items()},
                   "pose_detect_rate_mean": float(np.mean(pose)), "lh_rate_mean": float(np.mean(lh)),
                   "rh_rate_mean": float(np.mean(rh)), "videos_no_hands_at_all": int(sum((a == 0) & (b == 0) for a, b in zip(lh, rh))),
                   "videos_with_nonfinite_features": nonfinite}
fails = [json.loads(l) for l in open(MANIFESTS / f"extract_{V}.jsonl") if '"fail"' in l]
lines += ["\n## Per-kind statistics\n", "```json", json.dumps(stats, indent=2), "```",
          f"\n## Extraction failures in manifest: {len(fails)}"] + [f"- {f['kind']} {f['id']}: {f['error']}" for f in fails]
out = ROOT / "reports" / "feature_verification.md"
out.write_text("\n".join(lines) + "\n")
print(out.read_text())
