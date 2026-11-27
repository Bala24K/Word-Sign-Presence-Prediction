"""Step 1: deterministic, stratified subset of 60 query videos and their labelled fold-0 DEV pairs.

Eligible: queries with at least one positive and one negative pair in the fold-0 pair-protocol dev band
(pairs the validated fit-only models never trained on). Strata: query length tertile (sampled frames in the
cached landmarks) x active-frame any-hand detection (below / above the median), 10 queries each, numpy seed 0.
Only training labels of dev pairs are read, and only for the final evaluation; nothing is tuned on them.

  python experiments/query_preprocessing/select_subset.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import N_PER_STRATUM, REP, SEED
from wpp.data import load_holistic, load_split, video_index
from wpp.preprocess import active_range
from wpp.splits import assign_folds


def main():
    REP.mkdir(parents=True, exist_ok=True)
    tr = load_split("train"); tr["fold"] = assign_folds(tr, "pair")
    dev = tr[tr.fold == "dev"]
    g = dev.groupby("query_id").is_present.agg(["sum", "count"])
    elig = sorted(g[(g["sum"] >= 1) & (g["count"] - g["sum"] >= 1)].index)
    idx = video_index(); rows = []
    for q in elig:
        h = load_holistic("query", q, "holistic_v1")
        lo, hi = active_range(h)
        anyh = np.isfinite(h.lh[lo:hi, 0, 0]) | np.isfinite(h.rh[lo:hi, 0, 0])
        rows.append({"query_id": q, "T_cached": h.T, "src_fps": float(h.src_fps), "n_src_frames": int(h.n_src_frames),
                     "duration_s": h.n_src_frames / h.src_fps, "active_any_hand": float(anyh.mean()),
                     "n_dev_pairs": int(g.loc[q, "count"]), "n_dev_pos": int(g.loc[q, "sum"]), "path": str(idx[("query", q)])})
    E = pd.DataFrame(rows)
    E["len_tertile"] = pd.qcut(E.T_cached.rank(method="first"), 3, labels=["short", "medium", "long"])
    med = E.active_any_hand.median()
    E["hand_vis"] = np.where(E.active_any_hand <= med, "low", "high")
    rng = np.random.default_rng(SEED); pick = []
    for (lt, hv), grp in E.groupby(["len_tertile", "hand_vis"], observed=True):
        ids = sorted(grp.query_id)
        pick += list(rng.choice(ids, min(N_PER_STRATUM, len(ids)), replace=False))
    S = E[E.query_id.isin(pick)].sort_values("query_id").reset_index(drop=True)
    pairs = dev[dev.query_id.isin(S.query_id)][["sentence_id", "query_id", "is_present"]].reset_index(drop=True)
    S.to_csv(REP / "selected_queries.csv", index=False); pairs.to_csv(REP / "selected_dev_pairs.csv", index=False)
    cfg = {"seed": SEED, "eligible_queries": len(E), "selected_queries": len(S), "dev_pairs": len(pairs),
           "dev_pos_rate": round(float(pairs.is_present.mean()), 4), "hand_vis_median_split": round(float(med), 4),
           "length_tertile_bounds_T": [int(x) for x in np.quantile(E.T_cached, [1 / 3, 2 / 3])],
           "strata_counts": S.groupby(["len_tertile", "hand_vis"], observed=True).size().astype(int).to_dict().__repr__(),
           "signer_identity": "not available in the dataset (no metadata); not stratified",
           "background_framing": "no metadata; all sampled videos are 300x300 studio recordings"}
    (REP / "subset_config.json").write_text(json.dumps(cfg, indent=2)); print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
