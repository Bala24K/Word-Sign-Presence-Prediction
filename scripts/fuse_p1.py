"""Experiment P4-lite: ECDF fusion of the contrastive spotter (P1) with the current final fusion.

Components on the pair protocol:
  F_old = the final system's fused score  0.25*F_A9(a9) + 0.75*F_EX(ex)  (rebuilt for sel with
          the same ECDF references, i.e. sel exemplar-eligible scores, exactly as final_system.py)
  F_P1  = ECDF of the P1 embedding score (reference = sel scores)
  fused = w*F_P1 + (1-w)*F_old  on exemplar-eligible rows;  P1 alone on fallback rows.
w in {0, 0.25, 0.5, 0.75, 1} chosen by sel AUC (eligible rows); threshold by sel accuracy.
Dev is evaluated once. The existing final system is not modified.

  python scripts/fuse_p1.py --p1 P1a_pair_s0 --score p1_sigma
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wpp.ensemble import ECDF, fuse  # noqa: E402
from wpp.metrics import best_threshold, binary_metrics, roc_auc  # noqa: E402

KEY = ["sentence_id", "query_id"]
P = ROOT / "outputs" / "predictions"


def boot(y, sa, pa, sb, pb, n=1000):
    r = np.random.default_rng(0); da, dc = [], []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        da.append(roc_auc(y[i], sa[i]) - roc_auc(y[i], sb[i])); dc.append((pa[i] == y[i]).mean() - (pb[i] == y[i]).mean())
    return {"d_auc": roc_auc(y, sa) - roc_auc(y, sb), "ci_auc": list(np.percentile(da, [2.5, 97.5])),
            "d_acc": float((pa == y).mean() - (pb == y).mean()), "ci_acc": list(np.percentile(dc, [2.5, 97.5]))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--p1", required=True); ap.add_argument("--score", default="p1_sigma")
    a = ap.parse_args()
    bundle = json.loads((ROOT / "models" / "final_system.json").read_text())
    a9 = pd.read_csv(P / "A9p_sdtw_cos_snorm_pair_train_folds.csv")[KEY + ["fold", "is_present", "score"]].rename(columns={"score": "a9"})
    ex_sel = pd.read_csv(P / "B3_exemplar_det_euclid_sel.csv")
    exc = "score" if "score" in ex_sel else [c for c in ex_sel.columns if c.startswith("ex")][0]
    ex_sel = ex_sel[KEY + [exc, "n_pos_ex"]].rename(columns={exc: "ex"})
    sel = a9[a9.fold == "sel"].merge(ex_sel, on=KEY, validate="one_to_one").merge(
        pd.read_csv(P / f"{a.p1}_scores_sel.csv")[KEY + [a.score]], on=KEY, validate="one_to_one")
    dev = pd.read_csv(P / "F1_final_system_dev.csv").merge(
        pd.read_csv(P / f"{a.p1}_scores_dev.csv")[KEY + [a.score]], on=KEY, validate="one_to_one")
    min_pos = bundle["policy"].get("min_pos", 1)
    sel_el = sel[sel.n_pos_ex >= min_pos]
    ea, ee = ECDF(sel_el.a9.to_numpy()), ECDF(sel_el.ex.to_numpy())
    w_old = bundle["policy"]["w_ex"]
    sel_old = fuse(ea(sel_el.a9.to_numpy()), ee(sel_el.ex.to_numpy()), w_old)
    dev_el = dev[dev.method == "ensemble"]
    dev_old = dev_el.final_score.to_numpy()
    # sanity: the rebuilt sel fused score uses the same references as the bundle
    assert np.allclose(fuse(ea(dev_el.a9.to_numpy()), ee(dev_el.ex.to_numpy()), w_old), dev_old, atol=1e-6)
    ep = ECDF(sel_el[a.score].to_numpy())
    ys = sel_el.is_present.to_numpy()
    table = {}
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        f = fuse(sel_old, ep(sel_el[a.score].to_numpy()), w)
        table[w] = {"sel_auc": roc_auc(ys, f), "thr": best_threshold(ys, f, "accuracy")}
    w_best = max(table, key=lambda w: round(table[w]["sel_auc"], 4))
    yd = dev_el.is_present.to_numpy()
    out = {"p1_run": a.p1, "score": a.score, "selection_table_sel": {str(k): v for k, v in table.items()}, "w_p1_selected": w_best}
    s_new = fuse(dev_old, ep(dev_el[a.score].to_numpy()), w_best); p_new = (s_new >= table[w_best]["thr"]).astype(int)
    s_p1 = ep(dev_el[a.score].to_numpy()); p_p1 = (s_p1 >= table[1.0]["thr"]).astype(int)
    p_old = dev_el.pred.to_numpy()
    out["dev_eligible"] = {"n": len(yd), "fused_selected": binary_metrics(yd, p_new, s_new),
                           "p1_alone": binary_metrics(yd, p_p1, s_p1), "final_system": binary_metrics(yd, p_old, dev_old)}
    out["bootstrap_fused_vs_final"] = boot(yd, s_new, p_new, dev_old, p_old)
    out["bootstrap_fused_vs_p1"] = boot(yd, s_new, p_new, s_p1, p_p1)
    # all dev pairs: fallback rows (no positive exemplar) use P1 alone with the w=1 threshold
    fb = dev[dev.method != "ensemble"]
    pf = (ep(fb[a.score].to_numpy()) >= table[1.0]["thr"]).astype(int)
    ya = np.concatenate([yd, fb.is_present.to_numpy()]); pa = np.concatenate([p_new, pf])
    out["dev_all_pairs"] = {"n": len(ya), "accuracy_new_policy": float((pa == ya).mean()),
                            "accuracy_final_policy": float((np.concatenate([p_old, fb.pred.to_numpy()]) == ya).mean()),
                            "fallback_n": len(fb), "fallback_acc_p1": float((pf == fb.is_present.to_numpy()).mean()),
                            "fallback_acc_final": float((fb.pred == fb.is_present).mean())}
    (ROOT / "reports" / "contrastive" / f"fusion_{a.p1}.json").write_text(json.dumps(out, indent=2, default=float))
    print("sel table", {k: round(v["sel_auc"], 4) for k, v in table.items()}, "-> w_p1 =", w_best)
    for k, v in out["dev_eligible"].items():
        if isinstance(v, dict):
            print(f"{k:15s} acc={v['accuracy']:.4f} macroF1={v.get('macro_f1', float('nan')):.4f} auc={v['roc_auc']:.4f}")
    print("fused vs final", out["bootstrap_fused_vs_final"]); print("fused vs p1", out["bootstrap_fused_vs_p1"])
    print("all pairs", out["dev_all_pairs"])


if __name__ == "__main__":
    main()
