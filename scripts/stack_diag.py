"""Shortcut diagnostics for the stacking result (stack_cv.py).

Worry: in the pair protocol the same query and sentence videos recur in every fold. Video-level features
(length, hand-detection rate, cohort mean) can act as a FINGERPRINT of a video, letting the stacker learn
"this query / sentence is usually labelled present" from the other folds' labels - the annotation shortcut
we exclude. Tests:
  D1 reliability features only (no matching score at all): accuracy far above 0.5 => fingerprinting.
  D2 the same stackers with outer folds GROUPED BY QUERY (test queries never in the stacker's training rows)
  D3 grouped by SENTENCE.
A stacker gain that survives D2 and D3 is a real "when to trust which score" effect; one that vanishes was
a label prior. Component scores are the same out-of-fold scores as in stack_cv.py.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from stack_cv import KEY, P, REL, S2, boot_q, fold_table, nested, video_stats  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.metrics import binary_metrics  # noqa: E402
from wpp.preprocess import FeatConfig  # noqa: E402


def grp(ids, salt):
    return np.array([int(hashlib.md5(f"{salt}|{v}".encode()).hexdigest()[:8], 16) % 5 for v in ids])


def main():
    cache = P / "stack_table_oof.csv"
    if cache.exists():
        T = pd.read_csv(cache)
    else:
        store = FeatureStore(FeatConfig())
        a9 = pd.read_csv(P / "A9p_sdtw_cos_snorm_pair_train_folds.csv")[KEY + ["is_present", "score"]].rename(columns={"score": "a9"})
        vs = {"q": video_stats(sorted(a9.query_id.unique()), "query", store),
              "s": video_stats(sorted(a9.sentence_id.unique()), "sentence", store)}
        T = pd.concat([fold_table(k, a9, store, vs) for k in range(5)], ignore_index=True)
        cand = pd.concat([pd.read_csv(P / f"cv_oof_fold{k}.csv") for k in range(5)])[KEY + ["cand_pred", "cand_score"]]
        T = T.merge(cand, on=KEY, validate="one_to_one"); T.to_csv(cache, index=False)
    y = T.y.to_numpy(); res = {}
    orig_fold = T.fold.copy()
    setups = [("D1_rel_only_pairfolds", REL, False, None),
              ("D2_S2_mlp_querygrouped", S2, False, "q"), ("D2_S3_mlp_querygrouped", S2 + REL, True, "q"),
              ("D3_S2_mlp_sentgrouped", S2, False, "s"), ("D3_S3_mlp_sentgrouped", S2 + REL, True, "s")]
    for name, cols, inter, g in setups:
        T["fold"] = orig_fold if g is None else grp(T.query_id if g == "q" else T.sentence_id, "stackdiag")
        _, pred, _ = nested(T, cols, "mlp", inter)
        # reference: candidate accuracy on the same rows (unchanged; grouping only changes the stacker's training)
        m = binary_metrics(y, pred)
        res[name] = {"acc": m["accuracy"], "macro_f1": m["macro_f1"],
                     "delta_vs_candidate": boot_q(y, pred, T.cand_pred.to_numpy(), T.query_id.to_numpy())}
        print(f"{name:26s} acc={m['accuracy']:.4f}  delta vs candidate {res[name]['delta_vs_candidate']}", flush=True)
    T["fold"] = orig_fold
    (ROOT / "reports" / "improve" / "stacking_diagnostics.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
