"""Independent reproducibility audit of CANDIDATE_P1_ALLDATA_4seed. Read-only: compares files, writes one report.

Prerequisites (see reports/alldata/ALLDATA_CANDIDATE.md):
  bash scripts/run_alldata_queue.sh                                     # training (done once)
  bash scripts/reproduce_alldata_inference.sh                           # first inference run
  bash scripts/reproduce_alldata_inference.sh reports/alldata/audit_rerun   # fresh second run
  .venv/Scripts/python scripts/p1_infer_split.py --runs P1b_pair_s0_e40 --pred-dir reports/alldata/regression_P1b
  python scripts/audit_alldata.py  -> reports/alldata/AUDIT.json  (exit code 1 if any check fails)
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from fuse_alldata import REF_TAG, RUNS, TAG, rate_threshold  # noqa: E402
from wpp.data import CSV, load_split  # noqa: E402
from wpp.submission import COLUMNS, validate_submission  # noqa: E402

P = ROOT / "outputs" / "predictions"; A = ROOT / "reports" / "alldata"
RERUN = A / "audit_rerun"; REG = A / "regression_P1b"
KEY = ["sentence_id", "query_id"]
VALIDATED = {0: "P1b_pair_s0_e40", 1: "P1b_pair_s1_e40", 2: "X1_pair_s2_e40", 3: "X1_pair_s3_e40"}
HP = ["protocol", "epochs", "bs", "lr", "wd", "d", "layers", "dropout", "nce_weight", "tau", "smooth", "ema", "no_interaction"]


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main():
    R, ok = {}, True

    def check(name, cond, detail):
        nonlocal ok
        R[name] = {"pass": bool(cond), "detail": detail}; ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name}: {detail if not isinstance(detail, dict) else json.dumps(detail)[:300]}")

    # ---- 1 training data and configuration
    raw = load_split("train", dedupe=False); tr = load_split("train")
    n_unique = len(tr)
    conflicts = int((raw.groupby(KEY).is_present.nunique() > 1).sum())
    ref_ck = torch.load(ROOT / "models" / f"{VALIDATED[0]}.pt", weights_only=False)
    models = {}
    for s, run in enumerate(RUNS):
        cfg = json.loads((ROOT / "reports" / "experiments" / run / "config.json").read_text())
        met = json.loads((ROOT / "reports" / "experiments" / run / "metrics.json").read_text())
        vcfg = json.loads((ROOT / "reports" / "experiments" / VALIDATED[s] / "config.json").read_text())
        log = (A / "logs" / f"{run}.log").read_text(errors="replace")
        fit_n = int(re.search(r"fit=(\d+)", log).group(1))
        ck = torch.load(ROOT / "models" / f"{run}.pt", weights_only=False)
        hp_diff = {k: (cfg[k], vcfg[k]) for k in HP if cfg[k] != vcfg[k]}
        models[run] = {"md5": md5(ROOT / "models" / f"{run}.pt"), "seed": cfg["seed"], "validated_counterpart": VALIDATED[s],
                       "train_pairs": fit_n, "epochs_run": len(met["history"]), "checkpoint_epoch": ck.get("epoch"),
                       "runtime_s": cfg["runtime_s"], "hyperparameter_differences": hp_diff,
                       "other_arg_differences": {k: (cfg.get(k), vcfg.get(k)) for k in ("patience", "train_on_all", "train_on_sel")
                                                 if cfg.get(k) != vcfg.get(k)},
                       "same_normalisation_as_validated": bool(torch.equal(ck["mean"], ref_ck["mean"]) and torch.equal(ck["std"], ref_ck["std"])),
                       "final_epoch_in_sample_sel_auc": met["history"][-1]["sel_auc"], "params": met["params"]}
        good = (cfg["train_on_all"] and cfg["seed"] == s and fit_n == n_unique and len(met["history"]) == 40
                and ck.get("epoch") == 39 and not hp_diff and ck["args"]["train_on_all"] and models[run]["same_normalisation_as_validated"]
                and "early stop" not in log)
        check(f"1_training_{run}", good, models[run])
    check("1_unique_labelled_pairs", n_unique == 25392 and conflicts == 0,
          {"raw_rows": len(raw), "unique_pairs": n_unique, "conflicting_duplicate_labels": conflicts})

    # ---- 2 no val/test labels anywhere
    cols = {sp: list(pd.read_csv(CSV[sp], nrows=5).columns) for sp in ("val", "test")}
    src = {f: (ROOT / "scripts" / f).read_text() for f in ("p1_infer_split.py", "fuse_alldata.py")}
    pool_from_train = 'tr = load_split("train")' in src["p1_infer_split.py"] and "zip(tr.sentence_id, tr.query_id, tr.is_present)" in src["p1_infer_split.py"]
    check("2_no_val_test_labels", all("is_present" not in c for c in cols.values()) and pool_from_train,
          {"official_val_test_columns": cols, "exemplar_pool_built_from": "train labels only (p1_infer_split.py)",
           "threshold_inputs": "predicted labels of the sel-calibrated 4-seed candidate (no ground truth)",
           "training": "train split only (train_contrastive.py loads load_split('train'))"})

    # ---- 3 fusion weights
    fj = json.loads((A / f"fusion_{TAG}.json").read_text())
    vj = json.loads((ROOT / "reports" / "contrastive" / f"fusion_{REF_TAG}.json").read_text())
    check("3_fusion_weights", fj["weights"] == {"p1": 0.75, "lex": 0.25} and vj["selected_weights"] == {"old": 0.0, "p1": 0.75, "lex": 0.25},
          {"alldata": fj["weights"], "validated_selected": vj["selected_weights"], "score": vj["score"]})

    # ---- 4 threshold derivation reproducible
    thr = {}
    for sp in ("val", "test"):
        c = pd.read_csv(P / f"candidate_{TAG}_{sp}.csv"); r = pd.read_csv(P / f"candidate_{REF_TAG}_{sp}.csv")
        rate = float(r.is_present.mean()); t = rate_threshold(c.score.to_numpy(), rate)
        pred = (c.score >= t).astype(int)
        thr[sp] = {"target_rate": rate, "recomputed_threshold": t, "reported_threshold": fj[sp]["threshold"],
                   "realised_rate": float(pred.mean()), "predictions_match": bool((pred.values == c.is_present.values).all())}
    check("4_threshold_reproducible", all(abs(v["recomputed_threshold"] - v["reported_threshold"]) < 1e-12 and v["predictions_match"]
                                          for v in thr.values()), thr)

    # ---- 6 official format
    fmt = {}
    for sp in ("val", "test"):
        sub = pd.read_csv(ROOT / "outputs" / f"submission_{sp}_{TAG}.csv", dtype={"sentence_id": str, "query_id": str})
        orig = load_split(sp, dedupe=False)
        dup = orig.duplicated(KEY, keep=False)
        dup_consistent = bool(sub[dup.values].groupby(KEY).is_present.nunique().le(1).all()) if dup.any() else True
        probs = validate_submission(sub, orig)
        fmt[sp] = {"rows": len(sub), "columns": list(sub.columns), "problems": probs, "duplicate_rows": int(dup.sum()),
                   "duplicates_predicted_identically": dup_consistent, "values": sorted(map(int, sub.is_present.unique())),
                   "missing": int(sub.is_present.isna().sum()), "md5": md5(ROOT / "outputs" / f"submission_{sp}_{TAG}.csv")}
    check("6_official_format", all(v["rows"] == 1413 and v["columns"] == COLUMNS and not v["problems"] and v["duplicates_predicted_identically"]
                                   and v["values"] in ([0, 1],) and v["missing"] == 0 for v in fmt.values()), fmt)

    # ---- 7 protected files unchanged
    before = json.loads((A / "protected_md5_before.json").read_text())
    changed = {f: (m, md5(ROOT / f)) for f, m in before.items() if md5(ROOT / f) != m}
    check("7_protected_files_byte_identical", not changed, {"n_checked": len(before), "changed": changed})

    # ---- 5 + 8 deterministic inference: fresh re-run byte-identical
    pairs = []
    for run in RUNS:
        for f in ("sel", "dev", "val", "test"):
            pairs += [(P / f"{run}_scores_{f}.csv", RERUN / f"{run}_scores_{f}.csv"), (P / f"{run}_lex_{f}.csv", RERUN / f"{run}_lex_{f}.csv")]
    for sp in ("val", "test"):
        pairs += [(P / f"candidate_{TAG}_{sp}.csv", RERUN / f"candidate_{TAG}_{sp}.csv"),
                  (ROOT / "outputs" / f"submission_{sp}_{TAG}.csv", RERUN / f"submission_{sp}_{TAG}.csv")]
    diff = [str(a.relative_to(ROOT)) for a, b in pairs if not b.exists() or md5(a) != md5(b)]
    check("8_fresh_rerun_byte_identical", not diff, {"files_compared": len(pairs), "different_or_missing": diff,
                                                    "rerun_dir": str(RERUN.relative_to(ROOT))})
    # regression: the --pred-dir edit of the inference scripts does not change outputs of an existing model
    reg = [(P / f"{VALIDATED[0]}_{k}_{sp}.csv", REG / f"{VALIDATED[0]}_{k}_{sp}.csv") for k in ("scores", "lex") for sp in ("val", "test")]
    rdiff = [str(a.relative_to(ROOT)) for a, b in reg if not b.exists() or md5(a) != md5(b)]
    check("5_inference_scripts_unchanged_behaviour", not rdiff, {"files_compared": len(reg), "different_or_missing": rdiff})

    out = {"overall_pass": ok, "checks": R, "models": models,
           "outputs": {sp: fmt[sp]["md5"] for sp in fmt}}
    (A / "AUDIT.json").write_text(json.dumps(out, indent=2))
    print("OVERALL", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
