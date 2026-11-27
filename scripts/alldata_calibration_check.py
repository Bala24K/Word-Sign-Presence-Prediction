"""Evidence for the all-data threshold rule (no val/test labels are read; val/test have none).

After training on every labelled pair there is no held-out fold to choose a threshold on. The rule
(documented in reports/IMPROVEMENT_EXPERIMENTS.md section 4) is: threshold the all-data fused score so that
its predicted positive rate on each split equals the rate of the SEL-CALIBRATED 4-seed candidate on that
same split. This script checks, on labelled training folds only:

  C1 how stable the sel-calibrated candidate's predicted positive rate is across the 5 OOF folds, and how
     close it is to each fold's true base rate (is the rate a stable property of the recipe?);
  C2 on every OOF fold: accuracy with the sel threshold vs accuracy with a threshold set purely by the rate
     the sel threshold produced on the OTHER four folds (does a transferred rate lose accuracy?);
  C3 fold-0 simulation of the all-data situation with the fit+sel model X3 (its sel fold is in-sample, like
     sel for an all-data model): fuse X3's P1 + lex scores with the fixed 0.75/0.25 weights,
       ECDF/z references = its IN-SAMPLE sel scores (code-identical to fuse_candidates.py), or
                         = its unlabelled dev scores (out-of-sample, label-free),
     and threshold by matching the rate of the sel-calibrated single-seed fit-only candidate on dev.

  python scripts/alldata_calibration_check.py      -> reports/alldata/calibration_check.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from fuse_candidates import zmean  # noqa: E402
from wpp.ensemble import ECDF  # noqa: E402
from wpp.metrics import best_threshold, binary_metrics, roc_auc  # noqa: E402

KEY = ["sentence_id", "query_id"]
P = ROOT / "outputs" / "predictions"
W = {"p1": 0.75, "lex": 0.25}


def rate_threshold(score, rate):
    """Threshold t such that mean(score >= t) is as close as possible to `rate` (top-k with k = round(rate*n))."""
    s = np.sort(np.asarray(score, float))[::-1]
    k = int(round(rate * len(s)))
    if k <= 0:
        return float(s[0] + 1e-9)
    if k >= len(s):
        return float(s[-1])
    return float((s[k - 1] + s[k]) / 2) if s[k - 1] != s[k] else float(s[k - 1])


def fuse_with(ref, d, wts=W):
    E = {c: ECDF(ref[c].dropna().to_numpy()) for c in wts}
    num = np.zeros(len(d)); den = np.zeros(len(d))
    for c, w in wts.items():
        v = d[c].to_numpy(dtype=float); ok = ~np.isnan(v)
        num[ok] += w * E[c](v[ok]); den[ok] += w
    return np.where(den > 0, num / np.maximum(den, 1e-12), 0.5)


def comps(run, fold, ref_fold):
    sc = pd.read_csv(P / f"{run}_scores_{fold}.csv"); sr = pd.read_csv(P / f"{run}_scores_{ref_fold}.csv")
    lx = pd.read_csv(P / f"{run}_lex_{fold}.csv"); lr = pd.read_csv(P / f"{run}_lex_{ref_fold}.csv")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d = sc[KEY + ["is_present"]].assign(p1=zmean([sc], "p1_sigma_handmax", [sr]))
        d = d.merge(lx[KEY].assign(lex=zmean([lx], "lex_tta", [lr])), on=KEY, validate="one_to_one")
    return d


def main():
    out = {}
    # ---- C1 / C2: per-fold OOF candidate (sel-calibrated 2-seed recipe)
    F = [pd.read_csv(P / f"cv_oof_fold{k}.csv") for k in range(5)]
    c1 = []
    for k, f in enumerate(F):
        c1.append({"fold": k, "pred_pos_rate": float(f.cand_pred.mean()), "base_rate": float(f.is_present.mean()),
                   "acc_sel_threshold": float((f.cand_pred == f.is_present).mean())})
    out["C1_oof_rates"] = c1
    r = np.array([x["pred_pos_rate"] for x in c1])
    out["C1_summary"] = {"pred_rate_mean": float(r.mean()), "pred_rate_sd": float(r.std(ddof=1)),
                         "pred_rate_range": [float(r.min()), float(r.max())]}
    c2 = []
    for k, f in enumerate(F):
        rate = float(np.mean([x["pred_pos_rate"] for j, x in enumerate(c1) if j != k]))
        t = rate_threshold(f.cand_score.to_numpy(), rate)
        p = (f.cand_score.to_numpy() >= t).astype(int)
        c2.append({"fold": k, "transferred_rate": rate, "realised_rate": float(p.mean()),
                   "acc_rate_threshold": float((p == f.is_present).mean()), "acc_sel_threshold": c1[k]["acc_sel_threshold"]})
    out["C2_rate_transfer"] = c2
    out["C2_summary"] = {"mean_acc_sel": float(np.mean([x["acc_sel_threshold"] for x in c2])),
                         "mean_acc_rate": float(np.mean([x["acc_rate_threshold"] for x in c2]))}

    # ---- C3: fold-0 simulation with the fit+sel model (sel in-sample)
    base = "P1b_pair_s0_e40"; x3 = "X3_pair_fitsel_s0_e40"
    bsel, bdev = comps(base, "sel", "sel"), comps(base, "dev", "sel")
    fs = fuse_with(bsel, bsel); thr = best_threshold(bsel.is_present.to_numpy(), fs, "accuracy")
    fd = fuse_with(bsel, bdev); yd = bdev.is_present.to_numpy(); pb = (fd >= thr).astype(int)
    target = float(pb.mean())
    c3 = {"reference_candidate_fit_only_1seed": {"sel_threshold": thr, "dev_pred_rate": target,
                                                 **{k: v for k, v in binary_metrics(yd, pb, fd).items() if k in ("accuracy", "macro_f1", "roc_auc")}}}
    for refname, ref_fold in (("ref_in_sample_sel", "sel"), ("ref_unlabelled_dev", "dev")):
        ref = comps(x3, ref_fold, ref_fold); d = comps(x3, "dev", ref_fold)
        assert (d[KEY].values == bdev[KEY].values).all()
        f = fuse_with(ref, d); t = rate_threshold(f, target); p = (f >= t).astype(int)
        m = binary_metrics(yd, p, f)
        # what the in-sample sel threshold would have done (shows why it must NOT be used)
        fsel = fuse_with(ref, comps(x3, "sel", ref_fold)); tin = best_threshold(comps(x3, "sel", ref_fold).is_present.to_numpy(), fsel, "accuracy")
        pin = (f >= tin).astype(int)
        c3[refname] = {"rate_matched": {"threshold": t, "pred_rate": float(p.mean()), "accuracy": m["accuracy"],
                                        "macro_f1": m["macro_f1"], "roc_auc": m["roc_auc"]},
                       "in_sample_sel_threshold_for_contrast": {"threshold": tin, "pred_rate": float(pin.mean()),
                                                                "accuracy": float((pin == yd).mean())}}
    a = (fuse_with(comps(x3, "sel", "sel"), comps(x3, "dev", "sel")) >= c3["ref_in_sample_sel"]["rate_matched"]["threshold"])
    b = (fuse_with(comps(x3, "dev", "dev"), comps(x3, "dev", "dev")) >= c3["ref_unlabelled_dev"]["rate_matched"]["threshold"])
    c3["agreement_between_references"] = float((a == b).mean())
    out["C3_fold0_simulation"] = c3
    o = ROOT / "reports" / "alldata"; o.mkdir(parents=True, exist_ok=True)
    (o / "calibration_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
