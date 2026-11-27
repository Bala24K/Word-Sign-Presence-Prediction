"""Augmentation for the *training-free* matcher: test-time augmentation (TTA) of the query in A9.

A9 (SDTW + cosine + s-norm) has no training step, so a training-set augmentation cannot
change it. The only place zoom / shear / side crop can enter is at scoring time: score the
original query plus K augmented copies against the sentence and average the s-normalised
scores. The query's z-norm statistics are recomputed for each augmented copy against the
same 50 cohort sentences; the sentence-side t-norm statistics are unchanged.

Protocol: qgroup (unseen queries), the exact A9 standardiser and cohorts from
models/A9_sdtw_cos_snorm.baseline.json. Selection uses the sel fold only (AUC); the threshold
is fitted on sel for every configuration (including the no-augmentation baseline), then
applied once to dev. Val/test are not touched; no submission or final-system file changes.

  python scripts/aug_tta_a9.py --seed 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wpp.augment import AugConfig, augment_holistic  # noqa: E402
from wpp.data import load_holistic, load_split  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.matching import Standardizer  # noqa: E402
from wpp.matching_torch import sdtw_pairs  # noqa: E402
from wpp.metrics import best_threshold, binary_metrics  # noqa: E402
from wpp.preprocess import FeatConfig, featurize  # noqa: E402
from wpp.splits import assign_folds  # noqa: E402

CONFIGS = ["none", "zoom", "shear", "crop", "zoom+shear", "zoom+crop", "shear+crop", "zoom+shear+crop"]
OUT = ROOT / "reports" / "augmentation"


def qseed(q, cfg, seed):
    return int(hashlib.md5(f"{q}|{cfg}|{seed}".encode()).hexdigest()[:8], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=3, help="augmented copies per query (plus the original)")
    ap.add_argument("--configs", nargs="*", default=CONFIGS)
    ap.add_argument("--hand-oof-max", type=float, default=0.3,
                    help="control: 1.0 never drops out-of-frame hands (pure geometry)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    b = json.loads((ROOT / "models" / "A9_sdtw_cos_snorm.baseline.json").read_text())
    std = Standardizer(np.array(b["std_mean"]), np.array(b["std_std"]), np.array(b["std_w"]))
    cfg = FeatConfig()
    store = FeatureStore(cfg)
    tr = load_split("train"); tr["fold"] = assign_folds(tr, "qgroup")
    tr = tr[store.available(tr) & tr.fold.isin(["sel", "dev"])].reset_index(drop=True)
    coh_s, coh_q = b["cohort_sentences"], b["cohort_queries"]
    S = lambda v: std(store.get("sentence", v))  # noqa: E731
    qids, sids = sorted(tr.query_id.unique()), sorted(tr.sentence_id.unique())
    print(f"sel+dev pairs {len(tr)}, queries {len(qids)}, sentences {len(sids)}")

    # sentence-side t-norm statistics (independent of query augmentation): compute once
    t0 = time.time()
    cache = OUT / "tta_tnorm_cache.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True); tstats = dict(zip(z["sids"], z["stats"]))
    else:
        Qc = [std(store.get("query", q)) for q in coh_q]
        c, _, _ = sdtw_pairs([Qc[j] for _ in sids for j in range(len(coh_q))],
                             [S(s) for s in sids for _ in coh_q], "cosine", device=dev)
        c = c.reshape(len(sids), len(coh_q))
        tstats = {s: (c[i].mean(), c[i].std() + 1e-6) for i, s in enumerate(sids)}
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(cache, sids=np.array(sids), stats=np.array([tstats[s] for s in sids]))
    print(f"t-norm stats {time.time()-t0:.0f}s")
    Sc = [S(s) for s in coh_s]
    y = tr.is_present.to_numpy()
    sel_m, dev_m = (tr.fold == "sel").to_numpy(), (tr.fold == "dev").to_numpy()
    holo = {q: load_holistic("query", q, "holistic_v1") for q in qids}
    out_rows, results = {}, {}
    for name in a.configs:
        t0 = time.time()
        aug = None if name == "none" else AugConfig.from_names(name.split("+"), p=1.0, hand_oof_max=a.hand_oof_max)
        variants = {q: [store.get("query", q)] for q in qids}
        lost = []
        if aug is not None:
            for q in qids:
                rng = np.random.default_rng(qseed(q, name, a.seed))
                for _ in range(a.k):
                    ha, info = augment_holistic(holo[q], aug, rng)
                    before = info.get("lh_det_before", 0) + info.get("rh_det_before", 0)
                    after = info.get("lh_det_after", 0) + info.get("rh_det_after", 0)
                    lost.append((before - after) / before if before > 0 else 0.0)
                    variants[q].append(featurize(ha, cfg, is_query=True))
        nv = len(variants[qids[0]])
        scores = np.zeros(len(tr))
        for v in range(nv):
            Qv = {q: std(variants[q][v]) for q in qids}
            c, _, _ = sdtw_pairs([Qv[q] for q in tr.query_id], [S(s) for s in tr.sentence_id], "cosine", device=dev)
            cc, _, _ = sdtw_pairs([Qv[q] for q in qids for _ in coh_s], [Sc[j] for _ in qids for j in range(len(coh_s))],
                                  "cosine", device=dev)
            cc = cc.reshape(len(qids), len(coh_s))
            qst = {q: (cc[i].mean(), cc[i].std() + 1e-6) for i, q in enumerate(qids)}
            zq = np.array([(d - qst[q][0]) / qst[q][1] for q, d in zip(tr.query_id, c)])
            zs = np.array([(d - tstats[s][0]) / tstats[s][1] for s, d in zip(tr.sentence_id, c)])
            scores += -0.5 * (zq + zs) / nv
        thr = best_threshold(y[sel_m], scores[sel_m], "accuracy")
        res = {"sel": binary_metrics(y[sel_m], scores[sel_m] >= thr, scores[sel_m]),
               "dev": binary_metrics(y[dev_m], scores[dev_m] >= thr, scores[dev_m]),
               "threshold": float(thr), "n_variants": nv,
               "mean_hand_detection_lost_per_copy": float(np.mean(lost)) if lost else 0.0,
               "sec": time.time() - t0}
        results[name] = res
        out_rows[name] = scores
        print(f"[TTA {name:16s}] sel auc={res['sel']['roc_auc']:.4f} acc={res['sel']['accuracy']:.4f} | "
              f"dev auc={res['dev']['roc_auc']:.4f} acc={res['dev']['accuracy']:.4f} | "
              f"hand lost {res['mean_hand_detection_lost_per_copy']:.3f} | {res['sec']:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"tta_a9_results_s{a.seed}{a.tag}.json").write_text(json.dumps(results, indent=2))
    tr.assign(**{f"score_{k}": v for k, v in out_rows.items()}).to_csv(OUT / f"tta_a9_scores_s{a.seed}{a.tag}.csv", index=False)


if __name__ == "__main__":
    main()
