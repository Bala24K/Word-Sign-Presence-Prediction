"""Shared helpers for the demo scripts. Reuses the project's own code (src/wpp, scripts/); nothing here
re-implements preprocessing, the model or the fusion.

Safety rules built in:
  * checkpoints are only loaded if they are COMPLETE (the matching reports/experiments/<run>/metrics.json exists,
    which train_contrastive.py writes only after the last epoch) - a checkpoint being trained is never read;
  * everything runs on the CPU unless --gpu is passed explicitly;
  * outputs go to demo/visualizations and demo/sample_outputs only.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "demo"
VIS = DEMO / "visualizations"
OUT = DEMO / "sample_outputs"
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

P = ROOT / "outputs" / "predictions"
KEY = ["sentence_id", "query_id"]
VALIDATED_4SEED = ["P1b_pair_s0_e40", "P1b_pair_s1_e40", "X1_pair_s2_e40", "X1_pair_s3_e40"]
ALLDATA_4SEED = [f"ALL_P1_s{s}_e40" for s in range(4)]


def banner(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def run_complete(run: str) -> bool:
    """True only if training of `run` has finished (metrics.json is written after the final epoch)."""
    return (ROOT / "models" / f"{run}.pt").exists() and (ROOT / "reports" / "experiments" / run / "metrics.json").exists()


def load_model(run: str, device: str = "cpu"):
    """Load a COMPLETE contrastive checkpoint. Returns (model, ckpt dict)."""
    import torch
    from wpp.contrastive import ContrastiveSpotter
    if not run_complete(run):
        raise SystemExit(f"{run} is not complete (still training or missing) - refusing to read its checkpoint")
    ck = torch.load(ROOT / "models" / f"{run}.pt", weights_only=False, map_location=device)
    a = ck["args"]
    m = ContrastiveSpotter(ck["din"], a["d"], a["layers"], 8, a["dropout"], interaction=not a["no_interaction"]).to(device).eval()
    m.load_state_dict(ck["model"])
    return m, ck


def system_runs(name: str) -> list[str]:
    runs = {"4seed": VALIDATED_4SEED, "alldata": ALLDATA_4SEED}[name]
    missing = [r for r in runs if not run_complete(r)]
    if missing:
        raise SystemExit(f"system '{name}' not ready: {missing} not complete yet (training still running?). "
                         f"Use --system 4seed until training has finished.")
    return runs


def example_pairs():
    """Deterministic demonstration pairs from the fold-0 DEV fold (never seen by the fit-trained models).

    clear_pos / clear_neg: the same query sign with one present and one absent sentence, both decided correctly
    and with large margins by the 2-seed candidate (out-of-fold file cv_oof_fold0.csv). error: a wrongly
    predicted positive of the same kind of model, so the demo also shows a failure. Chosen by a fixed rule,
    not by hand: these are deliberately clear examples, not typical ones.
    """
    d = pd.read_csv(P / "cv_oof_fold0.csv")
    d["margin"] = d.cand_score - 0.5207417033186725          # 2-seed candidate threshold (fusion json)
    ok = d[(d.cand_pred == d.is_present)]
    pos = ok[ok.is_present == 1].sort_values("margin", ascending=False)
    neg = ok[ok.is_present == 0].sort_values("margin")
    both = sorted(set(pos.query_id.head(400)) & set(neg.query_id.head(400)))
    q = both[0]
    cp = pos[pos.query_id == q].iloc[0]; cn = neg[neg.query_id == q].iloc[0]
    err = d[(d.is_present == 1) & (d.cand_pred == 0)].sort_values("margin").iloc[len(d[(d.is_present == 1) & (d.cand_pred == 0)]) // 2]
    return {"clear_pos": (cp.sentence_id, cp.query_id, 1), "clear_neg": (cn.sentence_id, cn.query_id, 0),
            "error": (err.sentence_id, err.query_id, 1)}


def video_path(kind: str, vid: str):
    from wpp.data import video_index
    return video_index().get((kind, vid))
