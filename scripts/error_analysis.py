"""Stratified error analysis of the final system on pair-dev (saved predictions only).
Output: reports/error_analysis.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from wpp.data import load_holistic
from wpp.metrics import roc_auc
d = pd.read_csv(ROOT / "outputs/predictions/F1_final_system_dev.csv", dtype={"sentence_id": str, "query_id": str})
qrate = {q: float((np.isfinite(load_holistic("query", q, "holistic_v1").lh[:, 0, 0]) |
                   np.isfinite(load_holistic("query", q, "holistic_v1").rh[:, 0, 0])).mean()) for q in d.query_id.unique()}
slen = {s: load_holistic("sentence", s, "holistic_v1").T for s in d.sentence_id.unique()}
d["q_hand_rate"] = d.query_id.map(qrate); d["sent_len"] = d.sentence_id.map(slen)
d["correct"] = (d.pred == d.is_present).astype(int)
out = {}
def strat(name, col, bins, labels):
    g = pd.cut(d[col], bins=bins, labels=labels, include_lowest=True)
    rows = []
    for lab in labels:
        x = d[g == lab]
        if len(x) == 0: continue
        el = x[x.method != "A9_fallback"]
        rows.append({"bin": lab, "n": len(x), "accuracy": float(x.correct.mean()), "pos_rate": float(x.is_present.mean()),
                     "auc_eligible_fused": roc_auc(el.is_present, el.final_score.to_numpy()) if el.is_present.nunique() == 2 else None})
    out[name] = rows
strat("by_n_positive_exemplars", "n_pos_ex", [-0.5, 0.5, 2.5, 5.5, 8.5], ["0 (fallback)", "1-2", "3-5", "6-8"])
strat("by_query_any_hand_detection_rate", "q_hand_rate", [0, 0.4, 0.7, 1.0], ["<40%", "40-70%", ">70%"])
strat("by_sentence_length_frames", "sent_len", [0, 60, 90, 1000], ["<60 (<4 s)", "60-90", ">90 (>6 s)"])
out["error_types_full_dev"] = {"false_positive_rate": float(((d.pred == 1) & (d.is_present == 0)).sum() / (d.is_present == 0).sum()),
                               "false_negative_rate": float(((d.pred == 0) & (d.is_present == 1)).sum() / (d.is_present == 1).sum())}
(ROOT / "reports/error_analysis.json").write_text(json.dumps(out, indent=2))
for k, v in out.items(): print(k, v)
