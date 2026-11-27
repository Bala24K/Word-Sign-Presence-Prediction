"""Two label-free test-time ideas for a trained P1 model, computed from cached embeddings.

  X4 s-norm of the P1 score: the same score normalisation used for A9, applied to the neural score.
     For a pair (q, s) with similarity c (sigma_handmax):
        g = 1/2 [ (c - mu_Q)/sd_Q + (c - mu_S)/sd_S ]
     mu_Q, sd_Q = mean / sd of q's similarity to a fixed cohort of 64 random training sentences;
     mu_S, sd_S = mean / sd of s's similarity to a fixed cohort of 64 random training queries.
     (No minus sign: here higher similarity = better, unlike the A9 cost.) No labels are used.
  X5 speed test-time augmentation: re-embed the query played at 0.8x and 1.25x speed (time resampling)
     and average / max the handedness score over the three speeds. Signers sign at different speeds.

sigma(q, s) = max_t <z_s[t], v_q>; the handedness view = max(mean(plain, both-mirrored),
mean(query-mirrored, sentence-mirrored)), exactly as eval_contrastive.py (checked: max abs diff reported).
Writes outputs/predictions/<run>_extra_{sel,dev}.csv.

  python scripts/extra_scores.py --run P1b_pair_s0_e40
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from learned_exemplar import embed  # noqa: E402
from train_contrastive import get_folds  # noqa: E402
from train_model import mirror, resample  # noqa: E402
from wpp.contrastive import ContrastiveSpotter  # noqa: E402
from wpp.data import load_split  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.metrics import roc_auc  # noqa: E402
from wpp.preprocess import FeatConfig  # noqa: E402

P = ROOT / "outputs" / "predictions"
SPEEDS = (0.8, 1.25)


def sig(Z, V, sids, qids):
    return np.array([float((Z[s].astype(np.float32) @ V[q]).max()) for s, q in zip(sids, qids)])


def handmax(Z, Zm, V, Vm, sids, qids):
    return np.maximum((sig(Z, V, sids, qids) + sig(Zm, Vm, sids, qids)) / 2,
                      (sig(Z, Vm, sids, qids) + sig(Zm, V, sids, qids)) / 2)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True)
    ap.add_argument("--cohort", type=int, default=64)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ROOT / "models" / f"{a.run}.pt", weights_only=False); args = ck["args"]
    model = ContrastiveSpotter(ck["din"], args["d"], args["layers"], 8, args["dropout"],
                               interaction=not args["no_interaction"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    store = FeatureStore(FeatConfig())
    tr = load_split("train"); tr["fold"] = get_folds(tr, args["protocol"]); tr = tr[store.available(tr)].reset_index(drop=True)
    sents = sorted(tr.sentence_id.unique()); qs = sorted(tr.query_id.unique())
    rng = np.random.default_rng(12345)  # fixed, label-free cohorts
    coh_s = [str(x) for x in rng.choice(sents, a.cohort, replace=False)]
    coh_q = [str(x) for x in rng.choice(qs, a.cohort, replace=False)]
    E = lambda arrs, dom, cap: embed(model, arrs, dom, ck["mean"], ck["std"], dev, cap)  # noqa: E731
    Z = {s: z for s, (z, _) in zip(sents, E([store.get("sentence", s) for s in sents], 0, 192))}
    Zm = {s: z for s, (z, _) in zip(sents, E([mirror(store.get("sentence", s)) for s in sents], 0, 192))}
    qraw = {q: store.get("query", q) for q in qs}
    V = {q: v for q, (_, v) in zip(qs, E([qraw[q] for q in qs], 1, 64))}
    Vm = {q: v for q, (_, v) in zip(qs, E([mirror(qraw[q]) for q in qs], 1, 64))}
    Vsp = {}
    for f in SPEEDS:
        sp = [resample(qraw[q], max(3, int(round(len(qraw[q]) / f)))) for q in qs]
        Vsp[f] = ({q: v for q, (_, v) in zip(qs, E(sp, 1, 64))}, {q: v for q, (_, v) in zip(qs, E([mirror(x) for x in sp], 1, 64))})

    def hm_all(sids, qids):
        return handmax(Z, Zm, V, Vm, sids, qids)

    # cohort statistics (per query over cohort sentences, per sentence over cohort queries)
    need_q = sorted(set(tr[tr.fold.isin(["sel", "dev"])].query_id)); need_s = sorted(set(tr[tr.fold.isin(["sel", "dev"])].sentence_id))
    qstat = {}
    for q in need_q:
        v = hm_all(coh_s, [q] * len(coh_s)); qstat[q] = (v.mean(), v.std() + 1e-6)
    sstat = {}
    for s in need_s:
        v = hm_all([s] * len(coh_q), coh_q); sstat[s] = (v.mean(), v.std() + 1e-6)

    summary = {}
    for fold in ("sel", "dev"):
        d = tr[tr.fold == fold].reset_index(drop=True)
        S, Q = d.sentence_id.tolist(), d.query_id.tolist()
        c = hm_all(S, Q)
        mq = np.array([qstat[q][0] for q in Q]); sq = np.array([qstat[q][1] for q in Q])
        ms = np.array([sstat[s][0] for s in S]); ss = np.array([sstat[s][1] for s in S])
        spd = [c] + [handmax(Z, Zm, Vsp[f][0], Vsp[f][1], S, Q) for f in SPEEDS]
        out = d[["sentence_id", "query_id", "is_present"]].assign(
            hm=c, sn_both=0.5 * ((c - mq) / sq + (c - ms) / ss), sn_q=(c - mq) / sq, sn_s=(c - ms) / ss,
            speed_mean=np.mean(spd, 0), speed_max=np.max(spd, 0),
            q_cohort_mean=mq, s_cohort_mean=ms)
        ref = pd.read_csv(P / f"{a.run}_scores_{fold}.csv")
        assert (ref[["sentence_id", "query_id"]].values == out[["sentence_id", "query_id"]].values).all()
        out.to_csv(P / f"{a.run}_extra_{fold}.csv", index=False)
        y = out.is_present.to_numpy()
        summary[fold] = {"max_abs_diff_vs_eval_handmax": float(np.abs(ref.p1_sigma_handmax - c).max()),
                         **{f"auc_{k}": roc_auc(y, out[k].to_numpy()) for k in ("hm", "sn_both", "sn_q", "sn_s", "speed_mean", "speed_max")}}
    (ROOT / "reports" / "improve").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "improve" / f"{a.run}_extra.json").write_text(json.dumps(summary, indent=2))
    print(a.run, json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
