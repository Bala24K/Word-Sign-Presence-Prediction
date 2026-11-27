"""Training-free temporal matching baseline + evaluation + val/test predictions.

Example:
  python scripts/run_baseline.py --name sdtw_snorm --method sdtw --norm snorm
Labels are used only to (a) pick the threshold on calibration folds (fit+sel)
and (b) score the held-out dev fold. Val/test predictions use no labels.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wpp.data import load_split  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.matching import Standardizer, match  # noqa: E402
from wpp.metrics import best_threshold, binary_metrics  # noqa: E402
from wpp.preprocess import FeatConfig  # noqa: E402
from wpp.splits import assign_folds  # noqa: E402


def distances(pairs, feats, method, metric):
    """pairs: list of (qid, sid). Returns cost, start, end arrays."""
    Q = [feats("query", q) for q, _ in pairs]
    S = [feats("sentence", s) for _, s in pairs]
    if method == "sdtw":
        import torch
        from wpp.matching_torch import sdtw_pairs
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        return sdtw_pairs(Q, S, metric, device=dev)
    out = np.array([match(q, s, method, metric) for q, s in zip(Q, S)], dtype=np.float64)
    return out[:, 0], out[:, 1].astype(int), out[:, 2].astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--method", default="sdtw", choices=["sdtw", "sliding", "global"])
    ap.add_argument("--metric", default="euclid", choices=["euclid", "cosine"])
    ap.add_argument("--norm", default="none", choices=["none", "znorm", "tnorm", "snorm"])
    ap.add_argument("--cohort", type=int, default=100)
    ap.add_argument("--protocol", default="qgroup", choices=["qgroup", "pair"])
    ap.add_argument("--raw", action="store_true", help="disable spatial normalization")
    ap.add_argument("--no-trim", action="store_true")
    ap.add_argument("--velocity", action="store_true")
    ap.add_argument("--face", action="store_true")
    ap.add_argument("--hand-weight", type=float, default=1.0)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--predict", nargs="*", default=["val", "test"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t_start = time.time()
    rng = np.random.default_rng(a.seed)

    cfg = FeatConfig(normalize=not a.raw, trim_query=not a.no_trim, velocity=a.velocity, face=a.face)
    store = FeatureStore(cfg)

    tr = load_split("train")
    tr["fold"] = assign_folds(tr, a.protocol)
    tr = tr[store.available(tr)].reset_index(drop=True)
    if a.max_pairs and len(tr) > a.max_pairs:
        tr = tr.sample(a.max_pairs, random_state=a.seed).reset_index(drop=True)
    print(f"labeled pairs with features: {len(tr)}  folds={tr.fold.value_counts().to_dict()}")

    # unlabeled standardization stats from a sample of sentence frames
    sent_pool = sorted(set(tr.sentence_id))
    sample = rng.choice(sent_pool, min(300, len(sent_pool)), replace=False)
    raw0 = [store.get("sentence", s) for s in sample]
    D = raw0[0].shape[1]
    w = np.ones(D, np.float32)
    w[14:14 + 84] = a.hand_weight
    std = Standardizer.fit(raw0, w)
    feats = lambda k, v: std(store.get(k, v))  # noqa: E731

    pred_sets = {}
    for sp in a.predict:
        df = load_split(sp)
        m = store.available(df)
        print(f"{sp}: {m.sum()}/{len(df)} rows have features")
        pred_sets[sp] = df[m].reset_index(drop=True)

    all_pairs = list(zip(tr.query_id, tr.sentence_id))
    for df in pred_sets.values():
        all_pairs += list(zip(df.query_id, df.sentence_id))
    t0 = time.time()
    cost, st, en = distances(all_pairs, feats, a.method, a.metric)
    t_match = time.time() - t0
    print(f"matched {len(all_pairs)} pairs in {t_match:.1f}s ({t_match/len(all_pairs)*1e3:.2f} ms/pair)")

    score = -cost.astype(np.float64)
    if a.norm != "none":
        qids = sorted({q for q, _ in all_pairs}); sids = sorted({s for _, s in all_pairs})
        all_s = sorted(set(sent_pool) | set().union(*[set(d.sentence_id) for d in pred_sets.values()]))
        all_q = sorted(set(tr.query_id) | set().union(*[set(d.query_id) for d in pred_sets.values()]))
        coh_s = list(rng.choice(all_s, min(a.cohort, len(all_s)), replace=False))
        coh_q = list(rng.choice(all_q, min(a.cohort, len(all_q)), replace=False))
        stats = {}
        t0 = time.time()
        if a.norm in ("znorm", "snorm"):
            cp = [(q, s) for q in qids for s in coh_s]
            c, _, _ = distances(cp, feats, a.method, a.metric)
            c = c.reshape(len(qids), len(coh_s))
            stats["q"] = {q: (c[i].mean(), c[i].std() + 1e-6) for i, q in enumerate(qids)}
        if a.norm in ("tnorm", "snorm"):
            cp = [(q, s) for s in sids for q in coh_q]
            c, _, _ = distances(cp, feats, a.method, a.metric)
            c = c.reshape(len(sids), len(coh_q))
            stats["s"] = {s: (c[i].mean(), c[i].std() + 1e-6) for i, s in enumerate(sids)}
        print(f"cohort normalization ({a.norm}) {time.time()-t0:.1f}s")
        zs = []
        for (q, s), d in zip(all_pairs, cost):
            parts = []
            if "q" in stats:
                mu, sd = stats["q"][q]; parts.append((d - mu) / sd)
            if "s" in stats:
                mu, sd = stats["s"][s]; parts.append((d - mu) / sd)
            zs.append(np.mean(parts))
        score = -np.array(zs)

    n_tr = len(tr)
    tr["score"], tr["start"], tr["end"] = score[:n_tr], st[:n_tr], en[:n_tr]
    calib = tr[tr.fold != "dev"]; dev = tr[tr.fold == "dev"]
    thr = best_threshold(calib.is_present.to_numpy(), calib.score.to_numpy(), "accuracy")
    res = {"calib": binary_metrics(calib.is_present, calib.score >= thr, calib.score),
           "dev": binary_metrics(dev.is_present, dev.score >= thr, dev.score)}
    # trivial references on dev
    res["dev_majority"] = binary_metrics(dev.is_present, np.full(len(dev), int(calib.is_present.mean() >= 0.5)))
    res["dev_random"] = binary_metrics(dev.is_present, rng.integers(0, 2, len(dev)))

    exp = ROOT / "reports" / "experiments" / a.name
    pred_dir = ROOT / "outputs" / "predictions"
    exp.mkdir(parents=True, exist_ok=True); pred_dir.mkdir(parents=True, exist_ok=True)
    tr["pred"] = (tr.score >= thr).astype(int)
    tr.to_csv(pred_dir / f"{a.name}_train_folds.csv", index=False)
    off = n_tr
    for sp, df in pred_sets.items():
        n = len(df)
        df = df.assign(score=score[off:off + n], is_present=(score[off:off + n] >= thr).astype(int),
                       start=st[off:off + n], end=en[off:off + n])
        off += n
        full = load_split(sp, dedupe=False)
        full = full.merge(df[["sentence_id", "query_id", "score", "is_present", "start", "end"]],
                          on=["sentence_id", "query_id"], how="left")
        full.to_csv(pred_dir / f"{a.name}_{sp}.csv", index=False)
        res[f"{sp}_pred_pos_rate"] = float(df.is_present.mean())
        res[f"{sp}_missing_features"] = int(full.is_present.isna().sum())

    config = vars(a) | {"feat_config": cfg.tag(), "threshold": thr, "feature_dim": int(D),
                        "match_ms_per_pair": t_match / len(all_pairs) * 1e3,
                        "runtime_s": time.time() - t_start}
    (exp / "config.json").write_text(json.dumps(config, indent=2, default=str))
    bundle = {"type": "baseline", "method": a.method, "metric": a.metric, "norm": a.norm,
              "feat_config": {"normalize": cfg.normalize, "trim_query": cfg.trim_query,
                              "velocity": cfg.velocity, "face": cfg.face},
              "std_mean": std.mean.tolist(), "std_std": std.std.tolist(), "std_w": std.w.tolist(),
              "threshold": thr,
              "cohort_sentences": [str(x) for x in coh_s] if a.norm != "none" else [],
              "cohort_queries": [str(x) for x in coh_q] if a.norm != "none" else []}
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "models" / f"{a.name}.baseline.json").write_text(json.dumps(bundle))
    (exp / "metrics.json").write_text(json.dumps(res, indent=2))
    d = res["dev"]
    print(f"[{a.name}] thr={thr:.4f} DEV n={d['n']} acc={d['accuracy']:.4f} f1={d['f1']:.4f} "
          f"P={d['precision']:.4f} R={d['recall']:.4f} auc={d['roc_auc']:.4f} | calib acc={res['calib']['accuracy']:.4f}")


if __name__ == "__main__":
    main()
