"""Independent audit of the final system from saved artifacts (no model re-runs).
Writes reports/audit_checks.json. Metrics are recomputed with code independent of src/wpp/metrics.py
(pandas rank-based AUC, explicit confusion counts) and compared with the saved metrics.json files."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wpp.data import load_split  # noqa: E402
from wpp.exemplar import select_exemplars  # noqa: E402
from wpp.metrics import best_threshold  # noqa: E402
from wpp.splits import assign_folds  # noqa: E402

P, E = ROOT / "outputs" / "predictions", ROOT / "reports" / "experiments"
KEY = ["sentence_id", "query_id"]
OUT = {}
rd = lambda f: pd.read_csv(f, dtype={"sentence_id": str, "query_id": str})  # noqa: E731


def auc_rank(y, s):
    """Mann-Whitney AUC via pandas average ranks (independent implementation)."""
    y = np.asarray(y).astype(bool); r = pd.Series(np.asarray(s, float)).rank(method="average").to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def basic(y, p):
    y, p = np.asarray(y).astype(int), np.asarray(p).astype(int)
    tp = int(((y == 1) & (p == 1)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
    return {"n": len(y), "accuracy": (tp + tn) / len(y), "precision": pr, "recall": rc,
            "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


# 1) metric reproduction --------------------------------------------------------------------
def saved(name):
    return json.loads((E / name / "metrics.json").read_text())["dev"]


rep = {}
sources = {n: ("train_folds", "fold") for n in ["A1_global", "A2_sliding", "A3_sdtw", "A4_sdtw_raw", "A5_sdtw_notrim",
                                                "A7_sdtw_cos", "A8_sdtw_snorm", "A9_sdtw_cos_snorm", "A9p_sdtw_cos_snorm_pair"]}
sources |= {n: ("dev", None) for n in ["B1_exemplar_pair", "B2_exemplar_pair_exclsrc", "B3_exemplar_det_euclid",
                                       "B4_exemplar_det_cosine", "L1_match_q", "L2_mil_pair", "L3_mil_q"]}
for n, (suffix, foldcol) in sources.items():
    d = rd(P / f"{n}_{suffix}.csv")
    if foldcol:
        d = d[d[foldcol] == "dev"]
    s = saved(n); b = basic(d.is_present, d.pred); a = auc_rank(d.is_present, d.score)
    diffs = {k: abs(b[k] - s[k]) for k in ["accuracy", "precision", "recall", "f1"]} | {"roc_auc": abs(a - s["roc_auc"])}
    conf_ok = all(b[k] == s["confusion"][k] for k in ["tp", "fp", "tn", "fn"])
    rep[n] = {"n": b["n"], "n_matches": b["n"] == s["n"], "max_abs_diff": max(diffs.values()), "confusion_matches": conf_ok}
f1 = rd(P / "F1_final_system_dev.csv"); sF = json.loads((E / "F1_final_system" / "metrics.json").read_text())
b = basic(f1.is_present, f1.pred)
rep["F1_final_system(full policy)"] = {"n": b["n"], "n_matches": b["n"] == sF["dev"]["n"],
                                       "max_abs_diff": max(abs(b[k] - sF["dev"][k]) for k in ["accuracy", "precision", "recall", "f1"]),
                                       "confusion_matches": all(b[k] == sF["dev"]["confusion"][k] for k in ["tp", "fp", "tn", "fn"])}
el = f1[f1.method != "A9_fallback"]
rep["F1_final_system(eligible)"] = {"n": len(el), "auc_diff": abs(auc_rank(el.is_present, el.final_score) - sF["dev_eligible_selected"]["roc_auc"]),
                                    "acc_diff": abs(basic(el.is_present, el.pred)["accuracy"] - sF["dev_eligible_selected"]["accuracy"])}
OUT["metric_reproduction"] = rep

# 2) splits and duplicates -------------------------------------------------------------------
raw = load_split("train", dedupe=False); tr = load_split("train")
sp = {"raw_rows": len(raw), "dedup_rows": len(tr), "conflicting_duplicate_pairs": int(raw.groupby(KEY).is_present.nunique().gt(1).sum())}
for proto in ("qgroup", "pair"):
    f = assign_folds(tr, proto); pairs = {k: set(zip(tr.sentence_id[f == k], tr.query_id[f == k])) for k in ("fit", "sel", "dev")}
    q = {k: set(tr.query_id[f == k]) for k in ("fit", "sel", "dev")}
    sp[proto] = {"fold_sizes": f.value_counts().to_dict(),
                 "pair_overlap_fit_dev": len(pairs["fit"] & pairs["dev"]), "pair_overlap_sel_dev": len(pairs["sel"] & pairs["dev"]),
                 "query_overlap_fit_dev": len(q["fit"] & q["dev"]), "query_overlap_sel_dev": len(q["sel"] & q["dev"]),
                 "deterministic": bool((assign_folds(tr.sample(frac=1, random_state=1), proto).sort_index() == f).all())}
OUT["splits"] = sp

# 3) exemplar construction: no target label / dev label / same-source can enter ----------------
f = assign_folds(tr, "pair"); fit, sel, dev = (tr[f == k] for k in ("fit", "sel", "dev"))
def idx(lab):
    pos, neg = defaultdict(list), defaultdict(list)
    for s, q, y in zip(lab.sentence_id, lab.query_id, lab.is_present):
        (pos if y == 1 else neg)[q].append(s)
    return pos, neg
dev_labels = set(zip(dev.sentence_id, dev.query_id))
viol = {"target_in_exemplars": 0, "same_source_in_exemplars": 0, "exemplar_pair_from_dev": 0, "exemplar_pair_label_wrong_side": 0}
checked = 0
for evaldf, labdf in ((sel, fit), (dev, pd.concat([fit, sel]))):
    pos, neg = idx(labdf); lab_set = {(s, q): y for s, q, y in zip(labdf.sentence_id, labdf.query_id, labdf.is_present)}
    for s, q in zip(evaldf.sentence_id, evaldf.query_id):
        Pq, Nq = select_exemplars(s, q, pos, neg, 8, 0, True)
        checked += 1
        src = s.rsplit("_clip_", 1)[0]
        for e, want in [(e, 1) for e in Pq] + [(e, 0) for e in Nq]:
            viol["target_in_exemplars"] += e == s
            viol["same_source_in_exemplars"] += e.rsplit("_clip_", 1)[0] == src
            viol["exemplar_pair_from_dev"] += (e, q) in dev_labels
            viol["exemplar_pair_label_wrong_side"] += lab_set.get((e, q)) != want
b3dev = rd(P / "B3_exemplar_det_euclid_dev.csv")
pos, neg = idx(pd.concat([fit, sel]))
recount = [len(select_exemplars(s, q, pos, neg, 8, 0, True)[0]) for s, q in zip(b3dev.sentence_id, b3dev.query_id)]
OUT["exemplar_construction"] = viol | {"pairs_checked": checked, "n_pos_ex_reconstructed_matches_saved": bool((np.array(recount) == b3dev.n_pos_ex.to_numpy()).all())}

# 4) structural-signal check: does the number of exemplars alone predict the label? ------------
d = f1.merge(b3dev[KEY + ["n_neg_ex"]], on=KEY)
e2 = d[d.method != "A9_fallback"]
full = e2[(e2.n_pos_ex == 8) & (e2.n_neg_ex == 8)]
OUT["count_signal"] = {
    "auc_n_pos_ex_alone_eligible": auc_rank(e2.is_present, e2.n_pos_ex), "auc_n_neg_ex_alone_eligible": auc_rank(e2.is_present, e2.n_neg_ex),
    "auc_n_pos_minus_n_neg_eligible": auc_rank(e2.is_present, e2.n_pos_ex - e2.n_neg_ex),
    "count_controlled_subset_n": len(full), "count_controlled_pos_rate": float(full.is_present.mean()),
    "count_controlled_auc_exemplar": auc_rank(full.is_present, full.ex), "count_controlled_auc_fused": auc_rank(full.is_present, full.final_score),
    "count_controlled_acc_policy": float((full.pred == full.is_present).mean()),
    "fallback_subset_pos_rate": float(d[d.method == "A9_fallback"].is_present.mean())}

# 5) calibration consistency: sel reference vs dev/val/test score distributions ----------------
def ks(a, b):
    a, b = np.sort(a), np.sort(b); x = np.r_[a, b]
    return float(np.max(np.abs(np.searchsorted(a, x, "right") / len(a) - np.searchsorted(b, x, "right") / len(b))))
b3 = {k: rd(P / f"B3_exemplar_det_euclid_{k}.csv") for k in ("sel", "dev", "val", "test")}
a9 = rd(P / "A9p_sdtw_cos_snorm_pair_train_folds.csv"); a9s = {k: a9[a9.fold == k] for k in ("sel", "dev")}
a9s |= {k: rd(P / f"A9p_sdtw_cos_snorm_pair_{k}.csv") for k in ("val", "test")}
cal = {}
ref_ex = b3["sel"][b3["sel"].n_pos_ex >= 1].score.to_numpy(); ref_a9 = a9s["sel"].merge(b3["sel"][b3["sel"].n_pos_ex >= 1][KEY], on=KEY).score.to_numpy()
for k in ("sel", "dev", "val", "test"):
    x = b3[k][b3[k].n_pos_ex.fillna(0) >= 1]
    cal[k] = {"exemplar_eligible_n": len(x), "exemplar_mean": float(x.score.mean()), "exemplar_std": float(x.score.std()),
              "mean_n_pos_ex": float(x.n_pos_ex.mean()), "share_with_8_pos_ex": float((x.n_pos_ex == 8).mean()),
              "ks_exemplar_vs_sel_ref": ks(x.score.to_numpy(), ref_ex), "a9_mean": float(a9s[k].score.mean()),
              "ks_a9_vs_sel_ref": ks(a9s[k].score.to_numpy(), ref_a9)}
fd = pd.concat([rd(P / f"F1_final_system_{k}.csv").assign(split=k) for k in ("val", "test")])
cal["fused_positive_rate"] = {"dev_eligible": float(el.pred.mean()), **{k: float(fd[(fd.split == k) & (fd.method != "A9_fallback")].is_present.mean()) for k in ("val", "test")}}
OUT["calibration_consistency"] = cal

# 6) threshold provenance -------------------------------------------------------------------
calib = a9[a9.fold != "dev"]
th = {"A9p_threshold_saved": json.loads((E / "A9p_sdtw_cos_snorm_pair" / "config.json").read_text())["threshold"],
      "A9p_threshold_recomputed_fit+sel": best_threshold(calib.is_present.to_numpy(), calib.score.to_numpy(), "accuracy"),
      "B3_threshold_saved": json.loads((E / "B3_exemplar_det_euclid" / "config.json").read_text())["threshold"],
      "B3_threshold_recomputed_sel": best_threshold(b3["sel"].is_present.to_numpy(), b3["sel"].score.to_numpy(), "accuracy")}
fsel = a9s["sel"][KEY + ["is_present", "score"]].rename(columns={"score": "a9"}).merge(b3["sel"][KEY + ["score", "n_pos_ex"]].rename(columns={"score": "ex"}), on=KEY)
fsel = fsel[fsel.n_pos_ex >= 1]
from wpp.ensemble import ECDF  # noqa: E402
fz = 0.25 * ECDF(fsel.a9)(fsel.a9) + 0.75 * ECDF(fsel.ex)(fsel.ex)
th["fused_threshold_saved"] = sF["fused_threshold"]; th["fused_threshold_recomputed_sel_only"] = best_threshold(fsel.is_present.to_numpy(), fz, "accuracy")
pol = json.loads((ROOT / "models" / "final_system.json").read_text())["policy"]
th["bundle_ecdf_refs_equal_sel_eligible_scores"] = bool(np.allclose(sorted(pol["ref_a9"]), np.sort(fsel.a9)) and np.allclose(sorted(pol["ref_ex"]), np.sort(fsel.ex)))
OUT["thresholds"] = th

# 7) submission integrity ---------------------------------------------------------------------
sub = {}
for k in ("val", "test"):
    s = pd.read_csv(ROOT / f"outputs/submission_{k}_FINAL.csv", dtype=str); o = load_split(k, dedupe=False)
    sub[k] = {"rows": len(s), "columns": list(s.columns), "order_matches": bool((s[KEY].values == o[KEY].values).all()),
              "binary_only": set(s.is_present.unique()) <= {"0", "1"}, "missing": int(s.isna().sum().sum()),
              "duplicates_in_input": int(o.duplicated().sum()), "duplicates_in_output_pairs": int(s[KEY].duplicated().sum()),
              "md5": hashlib.md5((ROOT / f"outputs/submission_{k}_FINAL.csv").read_bytes()).hexdigest()}
OUT["submissions"] = sub
(ROOT / "reports" / "audit_checks.json").write_text(json.dumps(OUT, indent=2, default=float))
print(json.dumps(OUT, indent=1, default=float))
