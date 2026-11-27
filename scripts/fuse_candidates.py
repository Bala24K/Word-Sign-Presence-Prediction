"""ECDF fusion of several pair-protocol scorers, weights chosen on sel only.

Components (each turned into a percentile with an ECDF whose reference is its sel scores):
  old : the current final system's fused score (A9p + B3), rebuilt on sel exactly as final_system.py
  p1  : a contrastive-spotter score column (e.g. p1_sigma_tta), possibly averaged over several runs
  lex : learned-space exemplar score (lex_tta), optional
Weights on a simplex grid (step 0.25 by default); a row missing a component (no exemplars) uses
the remaining components with renormalised weights. Choice: max sel AUC; threshold: max sel accuracy.
Dev is scored once and compared with the final system by paired bootstrap.

  python scripts/fuse_candidates.py --p1 P1a_pair_s0 --score p1_sigma_tta --lex P1a_pair_s0 --tag s0
"""
from __future__ import annotations

import argparse
import itertools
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
    return {"d_auc": roc_auc(y, sa) - roc_auc(y, sb), "ci_auc": [float(x) for x in np.percentile(da, [2.5, 97.5])],
            "d_acc": float((pa == y).mean() - (pb == y).mean()), "ci_acc": [float(x) for x in np.percentile(dc, [2.5, 97.5])]}


def zmean(frames, col, ref_frames):
    """Seed ensemble: z-score each run with ITS SEL statistics (fixed, label-free), then average,
    so a pair's score never depends on which other pairs are being scored."""
    z = []
    for d, r in zip(frames, ref_frames):
        z.append((d[col] - r[col].mean()) / r[col].std())
    return np.nanmean(np.vstack(z), 0) if len(z) > 1 else frames[0][col].to_numpy()


def load_p1(runs, score, fold, path=None):
    dfs = [pd.read_csv((path or P) / f"{r}_scores_{fold}.csv") for r in runs]
    refs = [pd.read_csv(P / f"{r}_scores_sel.csv") for r in runs]
    for d in dfs[1:]:
        assert (d[KEY].values == dfs[0][KEY].values).all()
    return dfs[0][KEY].assign(p1=zmean(dfs, score, refs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1", nargs="+", required=True); ap.add_argument("--score", default="p1_sigma_tta")
    ap.add_argument("--lex", nargs="*", default=[]); ap.add_argument("--no-old", action="store_true")
    ap.add_argument("--step", type=float, default=0.25); ap.add_argument("--tag", required=True)
    ap.add_argument("--apply", nargs="*", default=[], help="write candidate submissions for these splits")
    a = ap.parse_args()
    b = json.loads((ROOT / "models" / "final_system.json").read_text())["policy"]
    a9 = pd.read_csv(P / "A9p_sdtw_cos_snorm_pair_train_folds.csv")[KEY + ["fold", "is_present", "score"]].rename(columns={"score": "a9"})
    ex = pd.read_csv(P / "B3_exemplar_det_euclid_sel.csv")[KEY + ["score", "n_pos_ex"]].rename(columns={"score": "ex"})
    sel = a9[a9.fold == "sel"].merge(ex, on=KEY, validate="one_to_one")
    dev = pd.read_csv(P / "F1_final_system_dev.csv")
    el = sel.n_pos_ex >= b["min_pos"]
    ea, ee = ECDF(sel.a9[el].to_numpy()), ECDF(sel.ex[el].to_numpy())
    sel["old"] = np.where(el, fuse(ea(sel.a9.to_numpy()), ee(sel.ex.to_numpy()), b["w_ex"]), np.nan)
    dev["old"] = np.where(dev.method == "ensemble", dev.final_score, np.nan)
    for fold, d in (("sel", sel), ("dev", dev)):
        p1 = load_p1(a.p1, a.score, fold)
        d2 = d.merge(p1, on=KEY, validate="one_to_one")
        if a.lex:
            lx = [pd.read_csv(P / f"{r}_lex_{fold}.csv") for r in a.lex]
            lref = [pd.read_csv(P / f"{r}_lex_sel.csv") for r in a.lex]
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                lex = lx[0][KEY].assign(lex=zmean(lx, "lex_tta", lref))
            d2 = d2.merge(lex, on=KEY, validate="one_to_one")
        if fold == "sel":
            sel = d2
        else:
            dev = d2
    comps = (["old"] if not a.no_old else []) + ["p1"] + (["lex"] if a.lex else [])
    E = {c: ECDF(sel[c].dropna().to_numpy()) for c in comps}

    def fused(d, w):
        num = np.zeros(len(d)); den = np.zeros(len(d))
        for c, wc in zip(comps, w):
            v = d[c].to_numpy(); ok = ~np.isnan(v)
            num[ok] += wc * E[c](v[ok]); den[ok] += wc
        return np.where(den > 0, num / np.maximum(den, 1e-12), 0.5)

    grid = np.arange(0, 1 + 1e-9, a.step)
    cands = [w for w in itertools.product(grid, repeat=len(comps)) if abs(sum(w) - 1) < 1e-9]
    ys = sel.is_present.to_numpy()
    table = [{"w": dict(zip(comps, map(float, w))), "sel_auc": roc_auc(ys, fused(sel, w))} for w in cands]
    best = max(table, key=lambda r: round(r["sel_auc"], 4))
    w = [best["w"][c] for c in comps]
    fs = fused(sel, w); thr = best_threshold(ys, fs, "accuracy")
    fd = fused(dev, w); yd = dev.is_present.to_numpy(); pd_ = (fd >= thr).astype(int)
    elig = (dev.method == "ensemble").to_numpy()
    out = {"tag": a.tag, "components": comps, "p1_runs": a.p1, "score": a.score, "lex_runs": a.lex,
           "selected_weights": best["w"], "sel_auc": best["sel_auc"], "threshold": float(thr),
           "selection_table": sorted(table, key=lambda r: -r["sel_auc"])[:8],
           "dev_all": binary_metrics(yd, pd_, fd), "final_all_acc": float((dev.pred == dev.is_present).mean()),
           "dev_eligible": binary_metrics(yd[elig], pd_[elig], fd[elig]),
           "final_eligible": binary_metrics(yd[elig], dev.pred.to_numpy()[elig], dev.final_score.to_numpy()[elig]),
           "bootstrap_vs_final_eligible": boot(yd[elig], fd[elig], pd_[elig], dev.final_score.to_numpy()[elig], dev.pred.to_numpy()[elig]),
           "fallback_rows": {"n": int((~elig).sum()), "acc_new": float((pd_[~elig] == yd[~elig]).mean()),
                             "acc_final": float((dev.pred.to_numpy()[~elig] == yd[~elig]).mean())}}
    for sp in a.apply:   # label-free application with the sel-fixed weights, ECDFs and threshold
        from wpp.data import load_split
        from wpp.submission import validate_submission
        fo = pd.read_csv(P / f"F1_final_system_{sp}.csv")
        d = fo[KEY].drop_duplicates().reset_index(drop=True)
        d = d.merge(fo.drop_duplicates(KEY).assign(old=lambda x: np.where(x.method == "ensemble", x.final_score, np.nan))[KEY + ["old"]], on=KEY)
        d = d.merge(load_p1(a.p1, a.score, sp), on=KEY, validate="one_to_one")
        if a.lex:
            lx = [pd.read_csv(P / f"{r}_lex_{sp}.csv") for r in a.lex]
            lref = [pd.read_csv(P / f"{r}_lex_sel.csv") for r in a.lex]
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                d = d.merge(lx[0][KEY].assign(lex=zmean(lx, "lex_tta", lref)), on=KEY, validate="one_to_one")
        d["score"] = fused(d, w); d["is_present"] = (d.score >= thr).astype(int)
        orig = load_split(sp, dedupe=False)
        sub = orig[KEY].merge(d[KEY + ["is_present"]], on=KEY, how="left")
        probs = validate_submission(sub, orig)
        assert not probs, probs
        sub.to_csv(ROOT / "outputs" / f"submission_{sp}_{a.tag}.csv", index=False)
        d.to_csv(P / f"candidate_{a.tag}_{sp}.csv", index=False)
        out[f"{sp}_pred_pos_rate"] = float(d.is_present.mean())
        out[f"{sp}_agreement_with_FINAL"] = float((sub.is_present.to_numpy() == pd.read_csv(ROOT / "outputs" / f"submission_{sp}_FINAL.csv").is_present.to_numpy()).mean())
        print(f"wrote outputs/submission_{sp}_{a.tag}.csv rows={len(sub)} pos_rate={out[f'{sp}_pred_pos_rate']:.3f} "
              f"agreement_with_FINAL={out[f'{sp}_agreement_with_FINAL']:.3f}")
    (ROOT / "reports" / "contrastive" / f"fusion_{a.tag}.json").write_text(json.dumps(out, indent=2))
    d = out["dev_all"]
    print(f"[{a.tag}] w={best['w']} sel_auc={best['sel_auc']:.4f} | DEV all n={d['n']} acc={d['accuracy']:.4f} "
          f"macroF1={d['macro_f1']:.4f} auc={d['roc_auc']:.4f} (final acc {out['final_all_acc']:.4f}) | "
          f"eligible acc={out['dev_eligible']['accuracy']:.4f} auc={out['dev_eligible']['roc_auc']:.4f} | "
          f"vs final {out['bootstrap_vs_final_eligible']}")


if __name__ == "__main__":
    main()
