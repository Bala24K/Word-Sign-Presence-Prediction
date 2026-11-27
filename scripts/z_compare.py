"""Compare x,y features with x,y,z features: same recipe, same seeds, same fold-0 pair split.

  xy        : P1b_pair_s{0,1}_e40   (100 numbers per frame; the validated runs)
  xy+hand z : Z_hands_s{0,1}_e40    (142)
  xy+all z  : Z_all_s{0,1}_e40      (149)

Everything is read from the files train_contrastive.py wrote (outputs/predictions/<run>_{sel,dev}.csv and
reports/experiments/<run>/metrics.json). Thresholds are chosen on sel only (the same constrained rule as training);
dev is never used for any choice. Paired bootstrap over the 5,034 dev pairs (2,000 resamples) for each difference.

  python scripts/z_compare.py           # full: 40 epochs, seeds 0 and 1 -> reports/z_experiment/z_compare.json
  python scripts/z_compare.py --quick   # quick: ZQ_{xy,hands,all}_s0_e15, 15 epochs, seed 0
                                        #        -> reports/z_experiment/z_compare_quick.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from train_contrastive import constrained_threshold  # noqa: E402
from wpp.metrics import binary_metrics, roc_auc  # noqa: E402

P = ROOT / "outputs" / "predictions"
VARIANTS = {"xy": "P1b_pair_s{}_e40", "xy+hand z": "Z_hands_s{}_e40", "xy+all z": "Z_all_s{}_e40"}
DIMS = {"xy": 100, "xy+hand z": 142, "xy+all z": 149}
SEEDS = [0, 1]
KEY = ["sentence_id", "query_id"]


def load(run):
    sel, dev = pd.read_csv(P / f"{run}_sel.csv"), pd.read_csv(P / f"{run}_dev.csv")
    m = json.loads((ROOT / "reports" / "experiments" / run / "metrics.json").read_text())
    assert abs(roc_auc(dev.is_present.to_numpy(), dev.score.to_numpy()) - m["dev"]["roc_auc"]) < 1e-9, run
    return sel, dev, m


def boot(y, sa, pa, sb, pb, n=2000, seed=0):
    rng = np.random.default_rng(seed); da, dc = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        da.append(roc_auc(y[i], sa[i]) - roc_auc(y[i], sb[i])); dc.append((pa[i] == y[i]).mean() - (pb[i] == y[i]).mean())
    r = lambda v: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    return {"d_auc": round(float(roc_auc(y, sa) - roc_auc(y, sb)), 4), "ci_auc": r(da),
            "d_acc": round(float((pa == y).mean() - (pb == y).mean()), 4), "ci_acc": r(dc)}


def main():
    global VARIANTS, SEEDS
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); quick = ap.parse_args().quick
    if quick:
        VARIANTS = {"xy": "ZQ_xy_s{}_e15", "xy+hand z": "ZQ_hands_s{}_e15", "xy+all z": "ZQ_all_s{}_e15"}; SEEDS = [0]
    runs, ref = {}, None
    for v, pat in VARIANTS.items():
        for s in SEEDS:
            sel, dev, m = load(pat.format(s))
            if ref is None:
                ref = (sel[KEY].copy(), dev[KEY].copy())
            assert sel[KEY].equals(ref[0]) and dev[KEY].equals(ref[1]), "row order differs"
            runs[(v, s)] = (sel, dev, m)
    y = ref and runs[("xy", 0)][1].is_present.to_numpy(); ysel = runs[("xy", 0)][0].is_present.to_numpy()

    out = {"protocol": "fold-0 pair split: fit 17,857 / sel 2,501 / dev 5,034; dev is held out", "single_model": {},
           "two_seed_ensemble": {}, "paired_vs_xy": {}}
    scores = {}
    for (v, s), (sel, dev, m) in runs.items():
        out["single_model"][f"{v} seed {s}"] = {"numbers_per_frame": DIMS[v], "dev_auc": round(m["dev"]["roc_auc"], 4),
                                                "dev_acc": round(m["dev"]["accuracy"], 4), "dev_macro_f1": round(m["dev"]["macro_f1"], 4),
                                                "best_sel_auc": round(m["best_sel_auc"], 4), "epochs_run": len(m["history"])}
        scores[(v, s)] = (sel.score.to_numpy(), dev.score.to_numpy(), dev.pred.to_numpy())
    ens = {}
    for v in (VARIANTS if len(SEEDS) > 1 else []):   # 2-seed ensemble: mean of scores standardised with each run's sel statistics
        zs = [(scores[(v, s)][0] - scores[(v, s)][0].mean()) / scores[(v, s)][0].std() for s in SEEDS]
        zd = [(scores[(v, s)][1] - scores[(v, s)][0].mean()) / scores[(v, s)][0].std() for s in SEEDS]
        es, ed = np.mean(zs, 0), np.mean(zd, 0)
        t = constrained_threshold(ysel, es); pd_ = (ed >= t).astype(int)
        ens[v] = (ed, pd_)
        bm = binary_metrics(y, pd_, ed)
        out["two_seed_ensemble"][v] = {"dev_auc": round(bm["roc_auc"], 4), "dev_acc": round(bm["accuracy"], 4),
                                       "dev_macro_f1": round(bm["macro_f1"], 4), "threshold_from_sel": round(t, 4)}
    for v in ("xy+hand z", "xy+all z"):
        for s in SEEDS:
            a, b = scores[(v, s)], scores[("xy", s)]
            out["paired_vs_xy"][f"{v} seed {s}"] = boot(y, a[1], a[2], b[1], b[2])
        if ens:
            out["paired_vs_xy"][f"{v} 2-seed ensemble"] = boot(y, *ens[v], *ens["xy"])
    if ens:
        out["paired_vs_xy"]["xy+all z vs xy+hand z, 2-seed ensemble"] = boot(y, *ens["xy+all z"], *ens["xy+hand z"])
    else:
        a, b = scores[("xy+all z", 0)], scores[("xy+hand z", 0)]
        out["paired_vs_xy"]["xy+all z vs xy+hand z, seed 0"] = boot(y, a[1], a[2], b[1], b[2])
        out["protocol"] += "; QUICK: 15 epochs, seed 0 only, no early stopping (not the 40-epoch recipe)"
        del out["two_seed_ensemble"]
    dst = ROOT / "reports" / "z_experiment" / ("z_compare_quick.json" if quick else "z_compare.json"); dst.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2)); print(f"-> {dst}")


if __name__ == "__main__":
    main()
