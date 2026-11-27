"""Exemplar-based spotting (see src/wpp/exemplar.py).

  python scripts/run_exemplar.py --name B2_exemplar_pair_exclsrc --protocol pair --exclude-same-source
  python scripts/run_exemplar.py --name B3_exemplar_det_euclid --protocol pair --exclude-same-source --pair-seeded

Exemplars for sel pairs come from `fit` labels only and set the threshold; dev pairs use fit+sel
labels; val/test use all train labels (no val/test labels exist). The evaluated pair's own label,
the target sentence itself and (optionally) clips of the same source video are never used.
`--pair-seeded` makes exemplar subsampling a function of the pair ids only (order independent,
reproducible by scripts/predict.py); without it the legacy shared-RNG behaviour (B1/B2) is used.
Outputs: outputs/predictions/<name>_{sel,dev,val,test}.csv (score, n_pos_ex, n_neg_ex),
reports/experiments/<name>/{config,metrics}.json and models/<name>.exemplar.json (bundle).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wpp.data import load_split  # noqa: E402
from wpp.exemplar import WindowBank, select_exemplars  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.matching import Standardizer  # noqa: E402
from wpp.metrics import best_threshold, binary_metrics, roc_auc  # noqa: E402
from wpp.preprocess import FeatConfig  # noqa: E402
from wpp.splits import assign_folds  # noqa: E402


def label_index(lab_df):
    pos, neg = defaultdict(list), defaultdict(list)
    for s, q, y in zip(lab_df.sentence_id, lab_df.query_id, lab_df.is_present):
        (pos if y == 1 else neg)[q].append(s)
    return pos, neg


def exemplar_scores(eval_df, lab_df, bank, max_ex, rng, use_neg=True, excl_src=False, seed=0, pair_seeded=False):
    """Score each (sentence, query) in eval_df with exemplars drawn from lab_df.
    score = mean sim to positive exemplars - mean sim to negative exemplars (0 for an empty side)."""
    pos, neg = label_index(lab_df)
    plan, n_pos, n_neg = [], [], []
    for s, q in zip(eval_df.sentence_id, eval_df.query_id):
        P, N = select_exemplars(s, q, pos, neg, max_ex, seed, excl_src, rng=None if pair_seeded else rng)
        plan.append((P, N if use_neg else [])); n_pos.append(len(P)); n_neg.append(len(N))
    bank.prepare([e for P, N in plan for e in P + N])
    flat = [(e, s) for (P, N), s in zip(plan, eval_df.sentence_id) for e in P + N]
    sims = bank.sims(flat) if flat else np.array([])
    out, k = np.zeros(len(plan)), 0
    for i, (P, N) in enumerate(plan):
        sp = sims[k:k + len(P)]; k += len(P)
        sn = sims[k:k + len(N)]; k += len(N)
        out[i] = (sp.mean() if len(sp) else 0.0) - (sn.mean() if len(sn) else 0.0)
    return out, np.array(n_pos), np.array(n_neg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--protocol", default="pair", choices=["pair", "qgroup"] + [f"pair_cv{k}" for k in range(5)])
    ap.add_argument("--W", type=int, default=12)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--cohort", type=int, default=64)
    ap.add_argument("--max-ex", type=int, default=8)
    ap.add_argument("--metric", default="euclid", choices=["euclid", "cosine"])
    ap.add_argument("--no-neg", action="store_true")
    ap.add_argument("--exclude-same-source", action="store_true", help="drop exemplars from the same source video")
    ap.add_argument("--pair-seeded", action="store_true", help="order-independent per-pair exemplar sampling")
    ap.add_argument("--velocity", action="store_true")
    ap.add_argument("--predict", nargs="*", default=["val", "test"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time(); rng = np.random.default_rng(a.seed)
    cfg = FeatConfig(velocity=a.velocity)
    store = FeatureStore(cfg)
    tr = load_split("train"); tr["fold"] = assign_folds(tr, a.protocol)
    tr = tr[store.available(tr)].reset_index(drop=True)
    sents = sorted(set(tr.sentence_id))
    std_ids = [str(x) for x in rng.choice(sents, min(300, len(sents)), replace=False)]
    std = Standardizer.fit([store.get("sentence", s) for s in std_ids])
    get = lambda k, v: std(store.get(k, v))  # noqa: E731
    cohort = [str(x) for x in rng.choice(sents, min(a.cohort, len(sents)), replace=False)]
    bank = WindowBank(get, cohort, a.W, a.stride, metric=a.metric)
    fit, sel, dv = (tr[tr.fold == f].reset_index(drop=True) for f in ("fit", "sel", "dev"))
    print(f"available labeled pairs {len(tr)}: fit={len(fit)} sel={len(sel)} dev={len(dv)}")
    kw = dict(use_neg=not a.no_neg, excl_src=a.exclude_same_source, seed=a.seed, pair_seeded=a.pair_seeded)

    s_sel, np_sel, nn_sel = exemplar_scores(sel, fit, bank, a.max_ex, rng, **kw)
    s_dev, np_dev, nn_dev = exemplar_scores(dv, pd.concat([fit, sel]), bank, a.max_ex, rng, **kw)
    thr = best_threshold(sel.is_present.to_numpy(), s_sel, "accuracy")
    has = np_dev > 0
    res = {"dev": binary_metrics(dv.is_present, s_dev >= thr, s_dev),
           "dev_with_pos_exemplar": binary_metrics(dv.is_present[has], s_dev[has] >= thr, s_dev[has]),
           "dev_frac_with_pos_exemplar": float(has.mean()),
           "sel": binary_metrics(sel.is_present, s_sel >= thr, s_sel),
           "sel_auc": roc_auc(sel.is_present.to_numpy(), s_sel)}
    pred_dir = ROOT / "outputs" / "predictions"; pred_dir.mkdir(parents=True, exist_ok=True)
    sel.assign(score=s_sel, pred=(s_sel >= thr).astype(int), n_pos_ex=np_sel, n_neg_ex=nn_sel).to_csv(
        pred_dir / f"{a.name}_sel.csv", index=False)
    dv.assign(score=s_dev, pred=(s_dev >= thr).astype(int), n_pos_ex=np_dev, n_neg_ex=nn_dev).to_csv(
        pred_dir / f"{a.name}_dev.csv", index=False)
    for sp in a.predict:
        df = load_split(sp); m = store.available(df); sub = df[m].reset_index(drop=True)
        sc, npos, nneg = exemplar_scores(sub, tr, bank, a.max_ex, rng, **kw)
        sub = sub.assign(score=sc, is_present=(sc >= thr).astype(int), n_pos_ex=npos, n_neg_ex=nneg)
        full = load_split(sp, dedupe=False).merge(sub, on=["sentence_id", "query_id"], how="left")
        assert len(full) == len(load_split(sp, dedupe=False))
        full.to_csv(pred_dir / f"{a.name}_{sp}.csv", index=False)
        res[f"{sp}_pred_pos_rate"] = float(sub.is_present.mean())
        res[f"{sp}_frac_with_pos_exemplar"] = float((npos > 0).mean())
        res[f"{sp}_missing_features"] = int((~m).sum())
    exp = ROOT / "reports" / "experiments" / a.name; exp.mkdir(parents=True, exist_ok=True)
    (exp / "config.json").write_text(json.dumps(vars(a) | {"threshold": thr, "runtime_s": time.time() - t0,
                                                           "feat_config": cfg.tag()}, indent=2))
    (exp / "metrics.json").write_text(json.dumps(res, indent=2))
    (ROOT / "models" / f"{a.name}.exemplar.json").write_text(json.dumps({
        "type": "exemplar", "protocol_used_for_threshold": a.protocol, "W": a.W, "stride": a.stride,
        "max_ex": a.max_ex, "metric": a.metric, "use_neg": not a.no_neg, "exclude_same_source": a.exclude_same_source,
        "pair_seeded": a.pair_seeded, "seed": a.seed, "threshold": thr,
        "feat_config": {"velocity": a.velocity}, "std_mean": std.mean.tolist(), "std_std": std.std.tolist(),
        "cohort_sentences": cohort, "exemplar_labels": "all train pairs at inference time"}))
    d, h = res["dev"], res["dev_with_pos_exemplar"]
    print(f"[{a.name}] DEV n={d['n']} acc={d['accuracy']:.4f} f1={d['f1']:.4f} auc={d['roc_auc']:.4f} | "
          f"with-pos-ex ({res['dev_frac_with_pos_exemplar']:.2f}) acc={h['accuracy']:.4f} auc={h['roc_auc']:.4f} | "
          f"sel_auc={res['sel_auc']:.4f} {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
