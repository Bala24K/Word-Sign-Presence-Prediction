"""Paired bootstrap of TTA configurations vs no augmentation (A9, qgroup), on sel and dev.
Two resampling units: pairs, and whole queries (pairs sharing a query are dependent).
Output: reports/augmentation/tta_bootstrap.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from wpp.metrics import roc_auc
OUT = ROOT / "reports/augmentation"; res = {}
for seed in (0, 1):
    df = pd.read_csv(OUT / f"tta_a9_scores_s{seed}.csv")
    for fold in ("sel", "dev"):
        d = df[df.fold == fold].reset_index(drop=True); y = d.is_present.to_numpy()
        qs = d.query_id.to_numpy(); uq = np.unique(qs); groups = {q: np.flatnonzero(qs == q) for q in uq}
        rng = np.random.default_rng(0)
        for c in [c[6:] for c in d.columns if c.startswith("score_") and c != "score_none"]:
            a, b = d[f"score_{c}"].to_numpy(), d["score_none"].to_numpy()
            obs = roc_auc(y, a) - roc_auc(y, b)
            dp, dq = [], []
            for _ in range(1000):
                i = rng.integers(0, len(y), len(y)); dp.append(roc_auc(y[i], a[i]) - roc_auc(y[i], b[i]))
                j = np.concatenate([groups[q] for q in rng.choice(uq, len(uq))]); dq.append(roc_auc(y[j], a[j]) - roc_auc(y[j], b[j]))
            res[f"s{seed}|{fold}|{c}"] = {"delta_auc": obs, "ci_pairs": list(np.percentile(dp, [2.5, 97.5])),
                                         "ci_queries": list(np.percentile(dq, [2.5, 97.5]))}
            r = res[f"s{seed}|{fold}|{c}"]
            print(f"s{seed} {fold} {c:16s} dAUC={obs:+.4f} pairCI=[{r['ci_pairs'][0]:+.4f},{r['ci_pairs'][1]:+.4f}] queryCI=[{r['ci_queries'][0]:+.4f},{r['ci_queries'][1]:+.4f}]")
(OUT / "tta_bootstrap.json").write_text(json.dumps(res, indent=2))
