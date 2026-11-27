"""X6 learned decision-maker ("stacking") on the out-of-fold component scores, with nested CV.

Data: for each CV fold k, the dev pairs of that fold scored by fold-k components (models that never saw them).
Each score is turned into a percentile with the ECDF of ITS OWN fold's sel scores (label-free reference),
so scores from different folds' models are on one scale. Missing (no exemplar) -> 0.5.
Outer loop: stacker trained on the dev rows of the 4 other folds, applied once to fold k.
Threshold: chosen on inner out-of-fold predictions of the 4 training folds (never on fold k).
Label-count features (n positive exemplars, query positive rate) are deliberately EXCLUDED (annotation
shortcut). Compared against the per-fold candidate recipe (reports/cv/cv_summary.json, pooled acc 0.7146).

Feature sets
  S1 cand2 : P1 handedness score + learned exemplars (the candidate's own two inputs)
  S2 scores: + A9, B3 exemplar, P1 head / align / mirror views, s-norm, speed TTA, per seed averaged
  S3 +rel  : + reliability: query/sentence length, query/sentence hand-detection rates, cohort means,
             and products of the P1 score with the reliability features
Models: logistic regression (L2) and a small MLP (2 x 32, dropout, weight decay); both in PyTorch.

  python scripts/stack_cv.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from cv_evaluate import runs_for  # noqa: E402
from wpp.ensemble import ECDF  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.metrics import best_threshold, binary_metrics, roc_auc  # noqa: E402
from wpp.preprocess import FeatConfig  # noqa: E402
from wpp.splits import assign_folds  # noqa: E402

KEY = ["sentence_id", "query_id"]
P = ROOT / "outputs" / "predictions"
P1C = ["p1_head", "p1_sigma", "p1_align", "p1_sigma_tta", "p1_align_tta", "p1_sigma_handmax", "p1_align_handmax"]
LXC = ["lex_plain", "lex_mirror", "lex_tta"]
EXC = ["sn_both", "speed_mean"]
REL_RAW = ["q_cohort_mean", "s_cohort_mean"]


def video_stats(ids, kind, store):
    out = {}
    for v in ids:
        x = store.get(kind, v)
        out[v] = (np.log(len(x)), float((x[:, -2] + x[:, -1] > 0).mean()), float(x[:, -1].mean()), float(x[:, -2].mean()))
    return out


def fold_table(k, a9_all, store, vstats):
    r = runs_for(k)
    tr = a9_all.copy(); tr["fold"] = assign_folds(tr, f"pair_cv{k}").to_numpy()
    tabs = {}
    for f in ("sel", "dev"):
        d = tr[tr.fold == f][KEY + ["is_present", "a9"]].reset_index(drop=True)
        ex = pd.read_csv(P / f"{r['b3']}_{f}.csv")[KEY + ["score"]].rename(columns={"score": "ex"})
        d = d.merge(ex, on=KEY, validate="one_to_one")
        for i, run in enumerate(r["p1"]):
            sc = pd.read_csv(P / f"{run}_scores_{f}.csv")[KEY + P1C]
            lx = pd.read_csv(P / f"{run}_lex_{f}.csv")[KEY + LXC]
            xt = pd.read_csv(P / f"{run}_extra_{f}.csv")[KEY + EXC + REL_RAW]
            m = sc.merge(lx, on=KEY).merge(xt, on=KEY)
            d = d.merge(m.rename(columns={c: f"{c}__s{i}" for c in P1C + LXC + EXC + REL_RAW}), on=KEY, validate="one_to_one")
        tabs[f] = d
    sel, dev = tabs["sel"], tabs["dev"]
    feats = pd.DataFrame(index=dev.index)
    for c in ["a9", "ex"] + P1C + LXC + EXC + REL_RAW:
        cols = [c] if c in ("a9", "ex") else [f"{c}__s{i}" for i in range(len(r["p1"]))]
        pct = []
        for col in cols:  # percentile w.r.t. this fold's sel distribution of the same model's score
            e = ECDF(sel[col].dropna().to_numpy()); v = dev[col].to_numpy(dtype=float)
            p = np.full(len(v), 0.5); ok = ~np.isnan(v); p[ok] = e(v[ok]); pct.append(p)
        feats[c] = np.mean(pct, 0)
    qs = dev.query_id.map(lambda q: vstats["q"][q]); ss = dev.sentence_id.map(lambda s: vstats["s"][s])
    for j, n in enumerate(["len", "hand_any", "hand_r", "hand_l"]):
        feats[f"q_{n}"] = [t[j] for t in qs]; feats[f"s_{n}"] = [t[j] for t in ss]
    feats["y"] = dev.is_present.to_numpy(); feats["fold"] = k
    for c in KEY:
        feats[c] = dev[c].to_numpy()
    return feats


S1 = ["p1_sigma_handmax", "lex_tta"]
S2 = S1 + ["a9", "ex", "p1_head", "p1_sigma", "p1_align", "p1_sigma_tta", "p1_align_tta", "p1_align_handmax",
           "lex_plain", "lex_mirror", "sn_both", "speed_mean"]
REL = ["q_len", "s_len", "q_hand_any", "s_hand_any", "q_hand_r", "q_hand_l", "s_hand_r", "s_hand_l",
       "q_cohort_mean", "s_cohort_mean"]


def design(df, cols, inter):
    X = df[cols].to_numpy(dtype=np.float32)
    if inter:
        p = df["p1_sigma_handmax"].to_numpy(dtype=np.float32)[:, None]
        X = np.hstack([X, p * df[REL].to_numpy(dtype=np.float32)])
    return X


def train(X, y, kind, seed=0, epochs=300):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.from_numpy((X - mu) / sd); yt = torch.from_numpy(y.astype(np.float32))
    if kind == "lr":
        net = torch.nn.Linear(X.shape[1], 1); wd = 1e-3
    else:
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 32), torch.nn.ReLU(), torch.nn.Dropout(0.2),
                                  torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(32, 1)); wd = 1e-2
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2 if kind == "lr" else 3e-3, weight_decay=wd)
    for _ in range(epochs):  # full batch
        net.train(); opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xt).squeeze(-1), yt)
        loss.backward(); opt.step()
    net.eval()

    def predict(Xn):
        with torch.no_grad():
            return net(torch.from_numpy((Xn - mu) / sd)).squeeze(-1).numpy().astype(np.float64)
    return predict, net


def nested(T, cols, kind, inter):
    oof = np.zeros(len(T)); pred = np.zeros(len(T), int); info = []
    for k in sorted(T.fold.unique()):
        trn, tst = T[T.fold != k], T[T.fold == k]
        # inner OOF over the 4 training folds -> threshold (fold k never used)
        inner = np.zeros(len(trn))
        for j in sorted(trn.fold.unique()):
            a, b = trn.fold != j, trn.fold == j
            f, _ = train(design(trn[a], cols, inter), trn.y[a].to_numpy(), kind)
            inner[b.to_numpy()] = f(design(trn[b], cols, inter))
        thr = best_threshold(trn.y.to_numpy(), inner, "accuracy")
        f, net = train(design(trn, cols, inter), trn.y.to_numpy(), kind)
        s = f(design(tst, cols, inter)); m = (T.fold == k).to_numpy()
        oof[m] = s; pred[m] = (s >= thr).astype(int)
        if kind == "lr":
            info.append(dict(zip(cols + ([f"p1x{c}" for c in REL] if inter else []), net.weight.detach().numpy()[0].round(3).tolist())))
    return oof, pred, info


def boot_q(y, pa, pb, g, n=2000):
    rng = np.random.default_rng(0); ca, cb = (pa == y).astype(float), (pb == y).astype(float)
    gi = pd.factorize(g)[0]; G = gi.max() + 1
    sa, sb, cnt = np.bincount(gi, ca, G), np.bincount(gi, cb, G), np.bincount(gi, None, G)
    d = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, G, G), minlength=G); d.append((w @ sa - w @ sb) / (w @ cnt))
    return {"point": float(ca.mean() - cb.mean()), "ci95_by_query": [float(x) for x in np.percentile(d, [2.5, 97.5])]}


def main():
    store = FeatureStore(FeatConfig())
    a9 = pd.read_csv(P / "A9p_sdtw_cos_snorm_pair_train_folds.csv")[KEY + ["is_present", "score"]].rename(columns={"score": "a9"})
    vstats = {"q": video_stats(sorted(a9.query_id.unique()), "query", store),
              "s": video_stats(sorted(a9.sentence_id.unique()), "sentence", store)}
    T = pd.concat([fold_table(k, a9, store, vstats) for k in range(5)], ignore_index=True)
    cand = pd.concat([pd.read_csv(P / f"cv_oof_fold{k}.csv") for k in range(5)])[KEY + ["cand_pred", "cand_score"]]
    T = T.merge(cand, on=KEY, validate="one_to_one")
    y = T.y.to_numpy()
    res = {"n": len(T), "candidate_recipe": binary_metrics(y, T.cand_pred.to_numpy(), T.cand_score.to_numpy())}
    print(f"candidate recipe (per-fold weighted average): acc={res['candidate_recipe']['accuracy']:.4f} auc={res['candidate_recipe']['roc_auc']:.4f}")
    for name, cols, inter in (("S1_cand2", S1, False), ("S2_scores", S2, False), ("S3_scores_rel", S2 + REL, True)):
        for kind in ("lr", "mlp"):
            oof, pred, info = nested(T, cols, kind, inter)
            m = binary_metrics(y, pred, oof)
            per = [float((pred[T.fold == k] == y[T.fold == k]).mean()) for k in range(5)]
            res[f"{name}_{kind}"] = {"pooled": m, "per_fold_acc": per,
                                     "delta_vs_candidate": boot_q(y, pred, T.cand_pred.to_numpy(), T.query_id.to_numpy()),
                                     "lr_weights_per_fold": info[:1] if info else None}
            print(f"{name:14s} {kind:3s}: acc={m['accuracy']:.4f} mF1={m['macro_f1']:.4f} auc={m['roc_auc']:.4f} "
                  f"folds={[round(x, 3) for x in per]} delta={res[f'{name}_{kind}']['delta_vs_candidate']}", flush=True)
    out = ROOT / "reports" / "improve"; out.mkdir(parents=True, exist_ok=True)
    (out / "stacking.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
