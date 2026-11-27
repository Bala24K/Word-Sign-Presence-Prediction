"""Fusion + threshold for the ALL-DATA 4-seed candidate (no held-out fold exists any more).

Fusion: identical to scripts/fuse_candidates.py for the validated 4-seed candidate
  * P1 ensemble  = z-mean over the 4 runs of p1_sigma_handmax, each run z-scored with ITS OWN sel statistics;
  * lex ensemble = z-mean over the 4 runs of lex_tta (learned-space exemplars, exemplar pool = all training labels);
  * each component -> percentile with an ECDF whose reference is the component's sel scores;
  * fused = weighted mean of the available percentiles with the weights SELECTED for the validated candidate
    (read from reports/contrastive/fusion_CANDIDATE_P1_4seed.json and asserted to be old 0 / p1 0.75 / lex 0.25;
    weight 0 on "old" means the A9/B3 system has no influence, so it is not loaded).
  For all-data models the sel pairs were TRAINING pairs: the references are in-sample. Only score VALUES are
  used (never labels), and reports/alldata/calibration_check.json (C3) shows the reference choice changes
  <1% of decisions; but no number computed on sel/dev for these models is an evaluation.

Threshold (no labels involved): the sel-calibrated threshold of the validated 4-seed candidate produced a
predicted positive rate r_split on each official split (outputs/predictions/candidate_CANDIDATE_P1_4seed_<split>.csv,
unique pairs). The all-data threshold for that split is the score that gives the same rate:
  t_split = midpoint between the k-th and (k+1)-th largest fused scores, k = round(r_split * n_unique_pairs).
Rationale + checks: reports/alldata/calibration_check.json (C1, C2) and reports/IMPROVEMENT_EXPERIMENTS.md section 7.

  python scripts/fuse_alldata.py                         # writes the candidate submissions (refuses to change them)
  python scripts/fuse_alldata.py --pred-dir D --out-dir E # audit re-run from re-computed component scores
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from fuse_candidates import zmean  # noqa: E402
from wpp.data import load_split  # noqa: E402
from wpp.ensemble import ECDF  # noqa: E402
from wpp.submission import validate_submission  # noqa: E402

KEY = ["sentence_id", "query_id"]
P = ROOT / "outputs" / "predictions"
RUNS = [f"ALL_P1_s{s}_e40" for s in range(4)]
SELFTEST_RUNS = ["P1b_pair_s0_e40", "P1b_pair_s1_e40", "X1_pair_s2_e40", "X1_pair_s3_e40"]
TAG = "CANDIDATE_P1_ALLDATA_4seed"
REF_TAG = "CANDIDATE_P1_4seed"
# the validated reference candidate files the target rates come from (must be unchanged)
REF_MD5 = {"val": "18d9cc0ad31616818391a512ba32b6f4", "test": "c2fa20551515ffc12967dbe774694c65"}


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def rate_threshold(score, rate):
    s = np.sort(np.asarray(score, float))[::-1]
    k = int(round(rate * len(s)))
    if k <= 0:
        return float(s[0] + 1e-9)
    if k >= len(s):
        return float(s[-1])
    return float((s[k - 1] + s[k]) / 2) if s[k - 1] != s[k] else float(s[k - 1])


def components(runs, split, pdir):
    sc = [pd.read_csv(pdir / f"{r}_scores_{split}.csv") for r in runs]
    sr = [pd.read_csv(pdir / f"{r}_scores_sel.csv") for r in runs]
    lx = [pd.read_csv(pdir / f"{r}_lex_{split}.csv") for r in runs]
    lr = [pd.read_csv(pdir / f"{r}_lex_sel.csv") for r in runs]
    for d in sc[1:] + lx:
        assert (d[KEY].values == sc[0][KEY].values).all()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN lex rows (no exemplars) -> NaN
        return sc[0][KEY].assign(p1=zmean(sc, "p1_sigma_handmax", sr), lex=zmean(lx, "lex_tta", lr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", default=str(P)); ap.add_argument("--out-dir", default=None)
    ap.add_argument("--selftest", action="store_true",
                    help="code check: run this exact procedure on the VALIDATED fit-only 4-seed runs (needs --out-dir); "
                         "it must reproduce the sel-calibrated candidate's predictions")
    a = ap.parse_args()
    runs = SELFTEST_RUNS if a.selftest else RUNS
    assert not a.selftest or a.out_dir, "--selftest needs --out-dir"
    pdir = Path(a.pred_dir)
    audit = a.out_dir is not None
    odir = Path(a.out_dir) if audit else ROOT / "outputs"; odir.mkdir(parents=True, exist_ok=True)
    cdir = odir if audit else P
    ref = json.loads((ROOT / "reports" / "contrastive" / f"fusion_{REF_TAG}.json").read_text())
    w = ref["selected_weights"]
    assert w == {"old": 0.0, "p1": 0.75, "lex": 0.25}, w
    assert ref["score"] == "p1_sigma_handmax"
    W = {"p1": w["p1"], "lex": w["lex"]}
    if a.selftest:
        assert ref["p1_runs"] == runs and ref["lex_runs"] == runs
    for r in runs:  # only all-data checkpoints, trained to the last of 40 epochs
        ck = json.loads((ROOT / "reports" / "experiments" / r / "config.json").read_text())
        assert a.selftest or (ck["train_on_all"] and ck["epochs"] == 40), r
    sel = components(runs, "sel", pdir)
    E = {c: ECDF(sel[c].dropna().to_numpy()) for c in W}

    def fused(d):
        num = np.zeros(len(d)); den = np.zeros(len(d))
        for c, wc in W.items():
            v = d[c].to_numpy(dtype=float); ok = ~np.isnan(v)
            num[ok] += wc * E[c](v[ok]); den[ok] += wc
        return np.where(den > 0, num / np.maximum(den, 1e-12), 0.5)

    out = {"tag": TAG, "selftest": a.selftest, "runs": runs, "weights": W, "weights_source": f"reports/contrastive/fusion_{REF_TAG}.json",
           "threshold_rule": "per split: rate of the sel-calibrated 4-seed candidate on the same unique pairs; "
                             "t = midpoint of k-th/(k+1)-th largest fused score, k = round(rate * n)",
           "ecdf_reference": "the all-data models' own scores on the 2,501 sel pairs (IN-SAMPLE; values only, no labels)"}
    for sp in ("val", "test"):
        rf = P / f"candidate_{REF_TAG}_{sp}.csv"
        assert md5(rf) == REF_MD5[sp], f"reference candidate file changed: {rf}"
        refd = pd.read_csv(rf)
        d = components(runs, sp, pdir)
        uniq = load_split(sp)
        assert (d[KEY].values == uniq[KEY].values).all() and (refd[KEY].values == uniq[KEY].values).all()
        rate = float(refd.is_present.mean())
        d["score"] = fused(d)
        thr = rate_threshold(d.score.to_numpy(), rate)
        d["is_present"] = (d.score >= thr).astype(int)
        orig = load_split(sp, dedupe=False)
        sub = orig[KEY].merge(d[KEY + ["is_present"]], on=KEY, how="left", validate="many_to_one")
        probs = validate_submission(sub, orig)
        assert not probs, probs
        target = odir / f"submission_{sp}_{TAG}.csv"
        if target.exists() and not audit:
            old = pd.read_csv(target)
            if not old.equals(sub):
                raise SystemExit(f"{target} exists with DIFFERENT content - refusing to overwrite")
        sub.to_csv(target, index=False)
        d.to_csv(cdir / f"candidate_{TAG}_{sp}.csv", index=False)
        prev = pd.read_csv(ROOT / "outputs" / f"submission_{sp}_{REF_TAG}.csv")
        fin = pd.read_csv(ROOT / "outputs" / f"submission_{sp}_FINAL.csv")
        out[sp] = {"n_rows": len(sub), "n_unique_pairs": len(d), "target_rate": rate, "threshold": thr,
                   "realised_rate_unique": float(d.is_present.mean()), "realised_rate_rows": float(sub.is_present.mean()),
                   "lex_available": float(d.lex.notna().mean()),
                   "agreement_with_4seed_candidate": float((sub.is_present.values == prev.is_present.values).mean()),
                   "agreement_with_FINAL": float((sub.is_present.values == fin.is_present.values).mean()),
                   "spearman_score_vs_4seed_candidate": float(pd.Series(d.score).rank().corr(pd.Series(refd.score).rank())),
                   "md5": md5(target)}
        if a.selftest:
            out[sp]["selftest_identical_to_candidate"] = bool((sub.is_present.values == prev.is_present.values).all())
            out[sp]["selftest_max_abs_score_diff"] = float(np.abs(d.score.values - refd.score.values).max())
            print("SELFTEST", sp, out[sp]["selftest_identical_to_candidate"], out[sp]["selftest_max_abs_score_diff"])
        print(f"{sp}: wrote {target} rows={len(sub)} rate target={rate:.4f} realised={out[sp]['realised_rate_unique']:.4f} "
              f"thr={thr:.4f} agree(4seed)={out[sp]['agreement_with_4seed_candidate']:.3f} md5={out[sp]['md5']}")
    rep = (odir if audit else ROOT / "reports" / "alldata") / f"fusion_{TAG}.json"
    rep.parent.mkdir(parents=True, exist_ok=True); rep.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
