"""Preliminary, untuned ensemble probe: equal-weight rank average of A9p (SDTW cosine+s-norm, pair)
and B2 (exemplar, same-source excluded, pair) dev scores. Reports ROC-AUC only - no threshold is
fitted, so no accuracy is claimed. Output: reports/ensemble_probe.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from wpp.metrics import roc_auc
P = ROOT / "outputs" / "predictions"
a = pd.read_csv(P / "A9p_sdtw_cos_snorm_pair_train_folds.csv"); a = a[a.fold == "dev"][["sentence_id", "query_id", "is_present", "score"]]
b = pd.read_csv(P / "B2_exemplar_pair_exclsrc_dev.csv")[["sentence_id", "query_id", "score"]]
m = a.merge(b, on=["sentence_id", "query_id"], suffixes=("_a9p", "_b2"))
ens = m.score_a9p.rank(pct=True) + m.score_b2.rank(pct=True)
res = {"protocol": "pair", "dev_n": len(m), "score_correlation": float(np.corrcoef(m.score_a9p, m.score_b2)[0, 1]),
       "auc_a9p": roc_auc(m.is_present, m.score_a9p.to_numpy()), "auc_b2": roc_auc(m.is_present, m.score_b2.to_numpy()),
       "auc_rank_average": roc_auc(m.is_present, ens.to_numpy()), "note": "untuned, no threshold; AUC only"}
(ROOT / "reports" / "ensemble_probe.json").write_text(json.dumps(res, indent=2)); print(res)
