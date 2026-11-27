"""Calibrate + evaluate the final system (A9p + exemplar fusion with A9 fallback) and write the
final official-format submissions.

  python scripts/final_system.py --exemplar-runs B3_exemplar_det_euclid B4_exemplar_det_cosine

Protocol: pair (official-like). Everything that is *chosen* - the exemplar variant, the fusion weight
and the fused threshold - is chosen on the `sel` fold only. The `dev` fold is used once, for reporting.
Inputs are saved, label-free score files of earlier runs (A9p and the exemplar runs); see
reports/experiments/<run>/config.json for how each was produced.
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
from wpp.data import load_split  # noqa: E402
from wpp.ensemble import ECDF, FinalPolicy, fuse  # noqa: E402
from wpp.metrics import best_threshold, binary_metrics, roc_auc  # noqa: E402
from wpp.submission import validate_submission  # noqa: E402

P = ROOT / "outputs" / "predictions"
E = ROOT / "reports" / "experiments"
KEY = ["sentence_id", "query_id"]
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]


def cfg(run):
    return json.loads((E / run / "config.json").read_text())


def load_a9(run):
    tf = pd.read_csv(P / f"{run}_train_folds.csv", dtype={"sentence_id": str, "query_id": str})
    return tf[["sentence_id", "query_id", "is_present", "fold", "score"]].rename(columns={"score": "a9"})


def load_ex(run, fold):
    d = pd.read_csv(P / f"{run}_{fold}.csv", dtype={"sentence_id": str, "query_id": str})
    return d[KEY + ["score", "n_pos_ex"]].rename(columns={"score": "ex"})


def paired_bootstrap(y, s1, p1, s2, p2, n=1000, seed=0):
    """95% CI of (method1 - method2) for ROC-AUC and accuracy, resampling pairs."""
    rng = np.random.default_rng(seed); y = np.asarray(y); N = len(y)
    dauc, dacc = [], []
    for _ in range(n):
        i = rng.integers(0, N, N)
        dauc.append(roc_auc(y[i], s1[i]) - roc_auc(y[i], s2[i]))
        dacc.append((p1[i] == y[i]).mean() - (p2[i] == y[i]).mean())
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"delta_auc_point": float(roc_auc(y, s1) - roc_auc(y, s2)), "delta_auc_ci95": q(dauc),
            "delta_acc_point": float((p1 == y).mean() - (p2 == y).mean()), "delta_acc_ci95": q(dacc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a9-run", default="A9p_sdtw_cos_snorm_pair")
    ap.add_argument("--exemplar-runs", nargs="+", required=True)
    ap.add_argument("--name", default="F1_final_system")
    ap.add_argument("--min-pos", type=int, default=1)
    a = ap.parse_args()

    a9 = load_a9(a.a9_run); a9_thr = cfg(a.a9_run)["threshold"]
    assert cfg(a.a9_run)["protocol"] == "pair"
    sel_a9, dev_a9 = a9[a9.fold == "sel"], a9[a9.fold == "dev"]

    # 1) choose the exemplar variant on sel (eligible pairs), never on dev
    variants = {}
    for r in a.exemplar_runs:
        assert cfg(r)["protocol"] == "pair" and cfg(r).get("pair_seeded") and cfg(r).get("exclude_same_source")
        s = sel_a9.merge(load_ex(r, "sel"), on=KEY, how="inner", validate="one_to_one")
        assert len(s) == len(sel_a9)
        el = s[s.n_pos_ex >= a.min_pos]
        variants[r] = {"sel_auc_eligible": roc_auc(el.is_present, el.ex.to_numpy()), "sel_eligible_n": len(el)}
    ex_run = max(variants, key=lambda r: variants[r]["sel_auc_eligible"])
    ex_thr = cfg(ex_run)["threshold"]
    sel = sel_a9.merge(load_ex(ex_run, "sel"), on=KEY, validate="one_to_one")
    dev = dev_a9.merge(load_ex(ex_run, "dev"), on=KEY, validate="one_to_one")
    assert len(dev) == len(dev_a9)
    sel_el = sel[sel.n_pos_ex >= a.min_pos]
    ea, ee = ECDF(sel_el.a9), ECDF(sel_el.ex)

    # 2) choose the fusion weight (sel AUC) and the fused threshold (sel accuracy)
    sel_table = {}
    for w in WEIGHTS:
        f = fuse(ea(sel_el.a9), ee(sel_el.ex), w)
        sel_table[w] = {"sel_auc": roc_auc(sel_el.is_present, f),
                        "sel_threshold": best_threshold(sel_el.is_present.to_numpy(), f, "accuracy")}
        sel_table[w]["sel_acc"] = float(((f >= sel_table[w]["sel_threshold"]) == sel_el.is_present).mean())
    w_best = max(WEIGHTS, key=lambda w: (round(sel_table[w]["sel_auc"], 4), -abs(w - 0.5)))
    policy = FinalPolicy(a9_thr, w_best, sel_table[w_best]["sel_threshold"], sel_el.a9.to_numpy(), sel_el.ex.to_numpy(), a.min_pos)

    # 3) one-shot dev evaluation
    el = dev.n_pos_ex >= a.min_pos
    de = dev[el]
    y = de.is_present.to_numpy()
    comp = {}
    s_a9, p_a9 = de.a9.to_numpy(), (de.a9.to_numpy() >= a9_thr).astype(int)
    s_ex, p_ex = de.ex.to_numpy(), (de.ex.to_numpy() >= ex_thr).astype(int)
    comp["A9p_alone"] = binary_metrics(y, p_a9, s_a9)
    comp["exemplar_alone"] = binary_metrics(y, p_ex, s_ex)
    fused_dev = {w: fuse(ea(de.a9), ee(de.ex), w) for w in WEIGHTS}
    for w in WEIGHTS:
        comp[f"fused_w{w}"] = binary_metrics(y, (fused_dev[w] >= sel_table[w]["sel_threshold"]).astype(int), fused_dev[w])
    s_sel_cfg = fused_dev[w_best]; p_sel_cfg = (s_sel_cfg >= policy.fused_threshold).astype(int)
    fs, fp, fm = policy.apply(dev.a9, dev.ex, dev.n_pos_ex)
    full = binary_metrics(dev.is_present, fp)
    fb = ~el.to_numpy()
    res = {
        "protocol": "pair", "a9_run": a.a9_run, "exemplar_run_selected": ex_run, "exemplar_variants_sel": variants,
        "selection_table_sel": {str(k): v for k, v in sel_table.items()}, "w_ex_selected": w_best,
        "fused_threshold": policy.fused_threshold, "a9_threshold": a9_thr, "exemplar_threshold": ex_thr,
        "dev_eligible_n": int(el.sum()), "dev_total_n": len(dev), "dev_fallback_n": int(fb.sum()),
        "dev_eligible_comparison": comp,
        "dev_eligible_selected": binary_metrics(y, p_sel_cfg, s_sel_cfg),
        "bootstrap_selected_vs_exemplar": paired_bootstrap(y, s_sel_cfg, p_sel_cfg, s_ex, p_ex),
        "bootstrap_selected_vs_A9p": paired_bootstrap(y, s_sel_cfg, p_sel_cfg, s_a9, p_a9),
        "dev": full,  # full pair-dev coverage under the final policy (fallback included)
        "dev_fallback_rows_A9": binary_metrics(dev.is_present[fb], (dev.a9[fb] >= a9_thr).astype(int), dev.a9[fb].to_numpy())
        if fb.sum() > 1 else None,
        "fallback_path_unseen_queries_qgroup": json.loads((E / "A9_sdtw_cos_snorm" / "metrics.json").read_text())["dev"],
    }
    pd.DataFrame({**{k: dev[k] for k in KEY + ["is_present", "a9", "ex", "n_pos_ex"]},
                  "final_score": fs, "pred": fp, "method": fm}).to_csv(P / f"{a.name}_dev.csv", index=False)

    # 4) final val/test predictions from the saved label-free component scores
    audit = {}
    for sp in ("val", "test"):
        orig = load_split(sp, dedupe=False)
        A = pd.read_csv(P / f"{a.a9_run}_{sp}.csv", dtype={"sentence_id": str, "query_id": str})
        X = pd.read_csv(P / f"{ex_run}_{sp}.csv", dtype={"sentence_id": str, "query_id": str})
        for d in (A, X):
            assert len(d) == len(orig) and (d[KEY].values == orig[KEY].values).all(), "row order mismatch"
        missing = int(A.score.isna().sum() + X.score.isna().sum())
        if A.score.isna().any():
            raise SystemExit(f"{sp}: missing A9 scores - refusing to fabricate predictions")
        fs, fp, fm = policy.apply(A.score, X.score, X.n_pos_ex.fillna(0))
        det = orig.assign(a9_score=A.score, ex_score=X.score, n_pos_ex=X.n_pos_ex, final_score=fs, is_present=fp, method=fm)
        det.to_csv(P / f"{a.name}_{sp}.csv", index=False)
        sub = det[["sentence_id", "query_id", "is_present"]]
        probs = validate_submission(sub, orig)
        assert not probs, probs
        sub.to_csv(ROOT / "outputs" / f"submission_{sp}_FINAL.csv", index=False)
        unseen = ~orig.query_id.isin(load_split("train").query_id)
        audit[sp] = {"input_rows": len(orig), "output_rows": len(sub), "positives": int(fp.sum()), "negatives": int((fp == 0).sum()),
                     "method_counts": pd.Series(fm).value_counts().to_dict(), "fallback_rows": int((fm == "A9_fallback").sum()),
                     "fallback_rows_unseen_query": int(((fm == "A9_fallback") & unseen.values).sum()),
                     "unseen_query_rows": int(unseen.sum()), "missing_component_scores": missing,
                     "exact_duplicate_rows_in_input": int(orig.duplicated().sum()),
                     "exact_duplicate_rows_in_output": int(sub.duplicated().sum()), "validation_problems": probs}
    bundle = {"type": "final_system", "protocol_calibrated": "pair", "a9_bundle": f"models/{a.a9_run}.baseline.json",
              "exemplar_bundle": f"models/{ex_run}.exemplar.json", "policy": policy.to_dict(),
              "selection": "exemplar variant + fusion weight by sel ROC-AUC (exemplar-eligible pairs); thresholds on sel"}
    (ROOT / "models" / "final_system.json").write_text(json.dumps(bundle))
    res["inference_audit"] = audit
    (E / a.name).mkdir(parents=True, exist_ok=True)
    (E / a.name / "metrics.json").write_text(json.dumps(res, indent=2))
    (E / a.name / "config.json").write_text(json.dumps(vars(a) | {"protocol": "pair", "threshold": policy.fused_threshold,
                                                                  "w_ex": w_best, "exemplar_run": ex_run}, indent=2))
    print(json.dumps({k: res[k] for k in ["exemplar_variants_sel", "selection_table_sel", "w_ex_selected", "dev_eligible_n",
                                          "dev_fallback_n"]}, indent=1))
    for k, v in comp.items():
        print(f"  dev-eligible {k:16s} acc={v['accuracy']:.4f} f1={v['f1']:.4f} auc={v['roc_auc']:.4f}")
    print("selected", {k: round(res['dev_eligible_selected'][k], 4) for k in ['accuracy', 'f1', 'roc_auc']})
    print("bootstrap vs exemplar", res["bootstrap_selected_vs_exemplar"])
    print("bootstrap vs A9p", res["bootstrap_selected_vs_A9p"])
    print("FULL dev (policy)", {k: round(full[k], 4) for k in ['n', 'accuracy', 'f1', 'roc_auc'] if k in full})
    print(json.dumps(audit, indent=1))


if __name__ == "__main__":
    main()
