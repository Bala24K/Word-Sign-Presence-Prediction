"""5-fold out-of-fold validation of the FINAL system recipe and the CANDIDATE (P1) recipe.

Folds: protocol pair_cv{k} (src/wpp/splits.py). pair_cv0 is exactly the project's `pair` split, so fold 0
reuses the original runs and must reproduce the published dev numbers (a check of this script).
In EVERY fold both recipes are rebuilt from scratch with that fold's labels only:
  FINAL recipe     : A9p (label-free SDTW score; threshold on sel) + B3 exemplar score (fit labels for sel,
                     fit+sel for dev); ECDF fusion weight in {0,.25,.5,.75,1} by sel AUC on exemplar-eligible
                     pairs; fused threshold by sel accuracy; A9 fallback when no positive exemplar.
                     (Exactly final_system.py, except the exemplar variant is fixed to B3, which F1 selected.)
  CANDIDATE recipe : old fused score + 2-seed P1 sigma_handmax + learned exemplars (lex_tta); simplex grid
                     step 0.25 by sel AUC; threshold by sel accuracy (exactly fuse_candidates.py).
Dev of fold k is touched once. Pooling the 5 dev folds gives a prediction for every labeled pair.
Never writes submissions, models/final_system.json or anything outside reports/cv and outputs/predictions/cv_*.

  python scripts/cv_evaluate.py            # all folds whose runs exist, then the pooled summary
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wpp.data import load_split  # noqa: E402
from wpp.ensemble import ECDF, fuse  # noqa: E402
from wpp.metrics import best_threshold, binary_metrics, roc_auc  # noqa: E402
from wpp.splits import assign_folds  # noqa: E402

KEY = ["sentence_id", "query_id"]
P = ROOT / "outputs" / "predictions"
OUT = ROOT / "reports" / "cv"
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
SCORE = "p1_sigma_handmax"


SEEDS = [0, 1]  # --seeds 0 gives an interim single-seed evaluation (outputs get a _s0 suffix)


def runs_for(k):
    if k == 0:
        return {"b3": "B3_exemplar_det_euclid", "p1": [f"P1b_pair_s{s}_e40" for s in SEEDS]}
    return {"b3": f"CV{k}_B3_exemplar", "p1": [f"CV{k}_P1_s{s}_e40" for s in SEEDS]}


def available(k):
    r = runs_for(k)
    need = [P / f"{r['b3']}_{f}.csv" for f in ("sel", "dev")]
    need += [P / f"{x}_{t}_{f}.csv" for x in r["p1"] for t in ("scores", "lex") for f in ("sel", "dev")]
    return all(p.exists() for p in need)


def zmean(frames, col, refs):
    z = [(d[col] - r[col].mean()) / r[col].std() for d, r in zip(frames, refs)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.vstack(z), 0)


def fold_eval(k, a9_all):
    r = runs_for(k)
    tr = a9_all.copy()
    tr["fold"] = assign_folds(tr, f"pair_cv{k}").to_numpy()
    sel, dev = (tr[tr.fold == f].reset_index(drop=True) for f in ("sel", "dev"))
    for name, d in (("sel", sel), ("dev", dev)):
        ex = pd.read_csv(P / f"{r['b3']}_{name}.csv")[KEY + ["score", "n_pos_ex"]].rename(columns={"score": "ex"})
        p1 = [pd.read_csv(P / f"{x}_scores_{name}.csv") for x in r["p1"]]
        p1r = [pd.read_csv(P / f"{x}_scores_sel.csv") for x in r["p1"]]
        lx = [pd.read_csv(P / f"{x}_lex_{name}.csv") for x in r["p1"]]
        lxr = [pd.read_csv(P / f"{x}_lex_sel.csv") for x in r["p1"]]
        for f in p1[1:] + lx:
            assert (f[KEY].values == p1[0][KEY].values).all(), "row order mismatch between runs"
        comp = p1[0][KEY].assign(p1=zmean(p1, SCORE, p1r), lex=zmean(lx, "lex_tta", lxr))
        m = d.merge(ex, on=KEY, validate="one_to_one").merge(comp, on=KEY, validate="one_to_one")
        assert len(m) == len(d), (name, len(m), len(d))
        if name == "sel":
            sel = m
        else:
            dev = m
    ys, yd = sel.is_present.to_numpy(), dev.is_present.to_numpy()

    # ---- FINAL recipe (final_system.py logic, rebuilt on this fold's sel) ----
    cal = tr[tr.fold.isin(["fit", "sel"])]  # as run_baseline.py: A9 threshold on fit+sel (score itself is label-free)
    a9_thr = best_threshold(cal.is_present.to_numpy(), cal.a9.to_numpy(), "accuracy")
    el_s = (sel.n_pos_ex >= 1).to_numpy(); el_d = (dev.n_pos_ex >= 1).to_numpy()
    ea, ee = ECDF(sel.a9[el_s].to_numpy()), ECDF(sel.ex[el_s].to_numpy())
    tab = {}
    for w in WEIGHTS:
        f = fuse(ea(sel.a9[el_s].to_numpy()), ee(sel.ex[el_s].to_numpy()), w)
        tab[w] = (roc_auc(ys[el_s], f), best_threshold(ys[el_s], f, "accuracy"))
    w_old = max(WEIGHTS, key=lambda w: (round(tab[w][0], 4), -abs(w - 0.5)))
    old_thr = tab[w_old][1]
    for d, el in ((sel, el_s), (dev, el_d)):
        d["old"] = np.where(el, fuse(ea(d.a9.to_numpy()), ee(d.ex.to_numpy()), w_old), np.nan)
    old_pred = np.where(el_d, dev.old.to_numpy() >= old_thr, dev.a9.to_numpy() >= a9_thr).astype(int)

    # ---- CANDIDATE recipe (fuse_candidates.py logic) ----
    comps = ["old", "p1", "lex"]
    E = {c: ECDF(sel[c].dropna().to_numpy()) for c in comps}

    def fused(d, w):
        num = np.zeros(len(d)); den = np.zeros(len(d))
        for c, wc in zip(comps, w):
            v = d[c].to_numpy(); ok = ~np.isnan(v)
            num[ok] += wc * E[c](v[ok]); den[ok] += wc
        return np.where(den > 0, num / np.maximum(den, 1e-12), 0.5)

    grid = np.arange(0, 1 + 1e-9, 0.25)
    cands = [w for w in itertools.product(grid, repeat=3) if abs(sum(w) - 1) < 1e-9]
    table = [(w, roc_auc(ys, fused(sel, w))) for w in cands]
    w_c, sel_auc_c = max(table, key=lambda t: round(t[1], 4))
    fs = fused(sel, w_c); c_thr = best_threshold(ys, fs, "accuracy")
    cand_score = fused(dev, w_c); cand_pred = (cand_score >= c_thr).astype(int)

    a9_pred = (dev.a9.to_numpy() >= a9_thr).astype(int)
    res = {"fold": k, "runs": r, "n_sel": len(sel), "n_dev": len(dev), "dev_eligible_frac": float(el_d.mean()),
           "final_recipe": {"w_ex": w_old, "a9_threshold": float(a9_thr), "fused_threshold": float(old_thr),
                            "dev_all": binary_metrics(yd, old_pred),
                            "dev_eligible": binary_metrics(yd[el_d], old_pred[el_d], dev.old.to_numpy()[el_d])},
           "candidate_recipe": {"weights": dict(zip(comps, map(float, w_c))), "sel_auc": sel_auc_c, "threshold": float(c_thr),
                                "dev_all": binary_metrics(yd, cand_pred, cand_score),
                                "dev_eligible": binary_metrics(yd[el_d], cand_pred[el_d], cand_score[el_d])},
           "A9_alone": binary_metrics(yd, a9_pred, dev.a9.to_numpy())}
    oof = dev[KEY + ["is_present", "a9", "ex", "n_pos_ex", "old", "p1", "lex"]].assign(
        fold=k, final_pred=old_pred, cand_score=cand_score, cand_pred=cand_pred, a9_pred=a9_pred)
    return res, oof


def boot(y, pa, pb, groups=None, n=2000, seed=0):
    """95% CI of accuracy(a) - accuracy(b); resampling pairs, or whole groups (queries) if given."""
    rng = np.random.default_rng(seed); ca = (pa == y).astype(float); cb = (pb == y).astype(float)
    if groups is None:
        idx = [rng.integers(0, len(y), len(y)) for _ in range(n)]
        d = [ca[i].mean() - cb[i].mean() for i in idx]
    else:
        g = pd.factorize(groups)[0]; G = g.max() + 1
        sa, sb, cnt = np.bincount(g, ca, G), np.bincount(g, cb, G), np.bincount(g, None, G)
        d = []
        for _ in range(n):
            w = np.bincount(rng.integers(0, G, G), minlength=G)
            d.append((w @ sa - w @ sb) / (w @ cnt))
    return {"point": float(ca.mean() - cb.mean()), "ci95": [float(x) for x in np.percentile(d, [2.5, 97.5])]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--folds", nargs="*", type=int, default=list(range(5)))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    a = ap.parse_args()
    SEEDS[:] = a.seeds; sfx = "" if a.seeds == [0, 1] else "_s" + "".join(map(str, a.seeds))
    OUT.mkdir(parents=True, exist_ok=True)
    a9 = pd.read_csv(P / "A9p_sdtw_cos_snorm_pair_train_folds.csv")[KEY + ["is_present", "score"]].rename(columns={"score": "a9"})
    tr = load_split("train")
    assert len(a9.merge(tr[KEY], on=KEY)) == len(a9)
    done, oofs = [], []
    for k in a.folds:
        if not available(k):
            print(f"fold {k}: runs missing - skipped"); continue
        res, oof = fold_eval(k, a9)
        (OUT / f"fold{k}{sfx}.json").write_text(json.dumps(res, indent=2))
        oof.to_csv(P / f"cv_oof_fold{k}{sfx}.csv", index=False)
        done.append(res); oofs.append(oof)
        f, c = res["final_recipe"]["dev_all"], res["candidate_recipe"]["dev_all"]
        print(f"fold {k}: n={res['n_dev']} FINAL acc={f['accuracy']:.4f} mF1={f['macro_f1']:.4f} | "
              f"CAND acc={c['accuracy']:.4f} mF1={c['macro_f1']:.4f} auc={c['roc_auc']:.4f} w={res['candidate_recipe']['weights']} "
              f"| A9 acc={res['A9_alone']['accuracy']:.4f} | FINAL w_ex={res['final_recipe']['w_ex']}")
    if not done:
        return
    O = pd.concat(oofs, ignore_index=True)
    y = O.is_present.to_numpy()
    per = lambda key, m: [r[key]["dev_all"][m] for r in done]  # noqa: E731
    summ = {"seeds": a.seeds, "folds_done": [r["fold"] for r in done], "n_pairs_out_of_fold": len(O),
            "pooled": {"final": binary_metrics(y, O.final_pred.to_numpy()),
                       "candidate": binary_metrics(y, O.cand_pred.to_numpy(), O.cand_score.to_numpy()),
                       "A9_alone": binary_metrics(y, O.a9_pred.to_numpy(), O.a9.to_numpy())},
            "per_fold": {m: {"final": per("final_recipe", m), "candidate": per("candidate_recipe", m)}
                         for m in ("accuracy", "macro_f1")},
            "per_fold_candidate_auc": per("candidate_recipe", "roc_auc"),
            "per_fold_final_eligible_auc": [r["final_recipe"]["dev_eligible"]["roc_auc"] for r in done],
            "per_fold_candidate_eligible_auc": [r["candidate_recipe"]["dev_eligible"]["roc_auc"] for r in done],
            "candidate_weights": [r["candidate_recipe"]["weights"] for r in done],
            "final_w_ex": [r["final_recipe"]["w_ex"] for r in done],
            "delta_acc_candidate_minus_final": {"by_pair": boot(y, O.cand_pred.to_numpy(), O.final_pred.to_numpy()),
                                                "by_query": boot(y, O.cand_pred.to_numpy(), O.final_pred.to_numpy(), O.query_id.to_numpy())}}
    for m in ("accuracy", "macro_f1"):
        for s in ("final", "candidate"):
            v = np.array(summ["per_fold"][m][s]); summ["per_fold"][m][f"{s}_mean_sd"] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
    (OUT / f"cv_summary{sfx}.json").write_text(json.dumps(summ, indent=2))
    pf, pc = summ["pooled"]["final"], summ["pooled"]["candidate"]
    print(f"POOLED out-of-fold n={len(O)}: FINAL acc={pf['accuracy']:.4f} mF1={pf['macro_f1']:.4f} | "
          f"CAND acc={pc['accuracy']:.4f} mF1={pc['macro_f1']:.4f} auc={pc['roc_auc']:.4f}")
    print("delta acc", summ["delta_acc_candidate_minus_final"])


if __name__ == "__main__":
    main()
