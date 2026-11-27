"""Evaluate a P1 checkpoint: head score vs embedding-only scores, and paired bootstrap
against the final system on the same pair-dev rows.

  python scripts/eval_contrastive.py --name P1a_pair_s0

Embedding scores (no classifier head):
  sigma   = max_t <z_s[t], v_q>            (the MIL-NCE similarity)
  align   = max_t softmax-weighted <z_s[t], z_q>  (alignment trace maximum)
Selection of the score type and thresholds use sel only; dev is reported.
Output: reports/contrastive/<name>_eval.json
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

from train_model import mirror  # noqa: E402
from train_contrastive import PairSet, collate, constrained_threshold, get_folds  # noqa: E402
from wpp.contrastive import ContrastiveSpotter  # noqa: E402
from wpp.data import load_split  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.metrics import binary_metrics, roc_auc  # noqa: E402
from wpp.preprocess import FeatConfig  # noqa: E402
from wpp.splits import assign_folds  # noqa: E402


@torch.no_grad()
def scores(model, df, feats, mean, std, dev):
    out = {"head": [], "sigma": [], "align": []}
    for q, ql, s, sl, _, _, _ in torch.utils.data.DataLoader(PairSet(df, feats, False), 128, collate_fn=collate):
        q = ((q - mean) / std).to(dev); s = ((s - mean) / std).to(dev); ql, sl = ql.to(dev), sl.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logit, zs, sm, vq = model(q, ql, s, sl, return_emb=True)
            zq, _, qm = model.enc(q, ql, 1)
        zs, vq, zq = zs.float(), vq.float(), zq.float()
        out["head"].append(logit.float().cpu())
        out["sigma"].append(torch.einsum("btd,bd->bt", zs, vq).masked_fill(~sm, -1e4).max(-1).values.cpu())
        A = (zs @ zq.transpose(1, 2)).masked_fill(~qm[:, None, :], -1e4)
        a = (A * model.sm_t.exp()).softmax(-1).mul(A.clamp_min(-1)).sum(-1).masked_fill(~sm, -1e4)
        out["align"].append(a.max(-1).values.cpu())
    return {k: torch.cat(v).numpy().astype(np.float64) for k, v in out.items()}


def boot(y, a, b, n=1000, seed=0, groups=None):
    rng = np.random.default_rng(seed); da, dc = [], []
    pa, pb = a[1], b[1]; sa, sb = a[0], b[0]
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        da.append(roc_auc(y[i], sa[i]) - roc_auc(y[i], sb[i]))
        dc.append(((pa[i] == y[i]).mean()) - ((pb[i] == y[i]).mean()))
    return {"d_auc": float(roc_auc(y, sa) - roc_auc(y, sb)), "ci_auc": list(np.percentile(da, [2.5, 97.5])),
            "d_acc": float((pa == y).mean() - (pb == y).mean()), "ci_acc": list(np.percentile(dc, [2.5, 97.5]))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True)
    ap.add_argument("--pred-dir", default=None, help="write CSVs + json here instead of the default locations (audit re-runs)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ROOT / "models" / f"{a.name}.pt", weights_only=False)
    args = ck["args"]
    model = ContrastiveSpotter(ck["din"], args["d"], args["layers"], 8, args["dropout"],
                               interaction=not args["no_interaction"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    store = FeatureStore(FeatConfig())
    tr = load_split("train"); tr["fold"] = get_folds(tr, args["protocol"])
    tr = tr[store.available(tr)].reset_index(drop=True)
    sel, dv = (tr[tr.fold == f].reset_index(drop=True) for f in ("sel", "dev"))
    need = {("query", v) for d in (sel, dv) for v in d.query_id} | {("sentence", v) for d in (sel, dv) for v in d.sentence_id}
    feats = {k: store.get(*k) for k in sorted(need)}
    S, D = scores(model, sel, feats, ck["mean"], ck["std"], dev), scores(model, dv, feats, ck["mean"], ck["std"], dev)
    # test-time mirroring: score the left-right mirrored pair too and average (both clips mirrored together)
    fm = {k: mirror(v) for k, v in feats.items()}
    Sm, Dm = scores(model, sel, fm, ck["mean"], ck["std"], dev), scores(model, dv, fm, ck["mean"], ck["std"], dev)
    # handedness: mirror only the query (a left-handed query signer vs a right-handed news signer)
    fq = {k: (mirror(v) if k[0] == "query" else v) for k, v in feats.items()}
    fs = {k: (mirror(v) if k[0] == "sentence" else v) for k, v in feats.items()}
    Sq, Dq = scores(model, sel, fq, ck["mean"], ck["std"], dev), scores(model, dv, fq, ck["mean"], ck["std"], dev)
    Ss, Ds = scores(model, sel, fs, ck["mean"], ck["std"], dev), scores(model, dv, fs, ck["mean"], ck["std"], dev)
    for k in ("sigma", "align"):
        S[f"{k}_handmax"] = np.maximum((S[k] + Sm[k]) / 2, (Sq[k] + Ss[k]) / 2)
        D[f"{k}_handmax"] = np.maximum((D[k] + Dm[k]) / 2, (Dq[k] + Ds[k]) / 2)
        S[f"{k}_4view"] = (S[k] + Sm[k] + Sq[k] + Ss[k]) / 4; D[f"{k}_4view"] = (D[k] + Dm[k] + Dq[k] + Ds[k]) / 4
    for k in ("head", "sigma", "align"):
        S[f"{k}_tta"] = (S[k] + Sm[k]) / 2; D[f"{k}_tta"] = (D[k] + Dm[k]) / 2
    ys, yd = sel.is_present.to_numpy(), dv.is_present.to_numpy()
    res = {"name": a.name, "protocol": args["protocol"], "by_score": {}}
    if args.get("train_on_all"):
        res["WARNING"] = "IN-SAMPLE: this checkpoint was trained on ALL labelled pairs (train_on_all); sel/dev metrics here are training-fit diagnostics, not evaluations."
    for k in S:
        thr = constrained_threshold(ys, S[k])
        res["by_score"][k] = {"sel_auc": roc_auc(ys, S[k]), "threshold": thr,
                              "dev": binary_metrics(yd, D[k] >= thr, D[k])}
    pdir = Path(a.pred_dir) if a.pred_dir else ROOT / "outputs" / "predictions"; pdir.mkdir(parents=True, exist_ok=True)
    sel.assign(**{f"p1_{k}": v for k, v in S.items()}).to_csv(pdir / f"{a.name}_scores_sel.csv", index=False)
    dv.assign(**{f"p1_{k}": v for k, v in D.items()}).to_csv(pdir / f"{a.name}_scores_dev.csv", index=False)
    best = max(res["by_score"], key=lambda k: res["by_score"][k]["sel_auc"])
    res["selected_on_sel"] = best
    if args["protocol"] == "pair":
        fin = pd.read_csv(ROOT / "outputs/predictions/F1_final_system_dev.csv")
        m = dv.assign(p1=D[best]).merge(fin[["sentence_id", "query_id", "final_score", "pred", "method", "ex"]],
                                         on=["sentence_id", "query_id"], how="inner")
        assert len(m) == len(dv), (len(m), len(dv))
        thr = res["by_score"][best]["threshold"]
        y = m.is_present.to_numpy()
        p1 = (m.p1.to_numpy(), (m.p1.to_numpy() >= thr).astype(int))
        # all dev pairs: final policy prediction (mixed score scales -> AUC on eligible rows only)
        res["vs_final_all_pairs_acc"] = {"p1_acc": float((p1[1] == y).mean()), "final_acc": float((m.pred == y).mean())}
        el = (m.method == "ensemble").to_numpy()
        res["vs_final_eligible"] = boot(y[el], (p1[0][el], p1[1][el]), (m.final_score.to_numpy()[el], m.pred.to_numpy()[el]))
        res["vs_final_eligible"]["n"] = int(el.sum())
        res["score_correlation_with_final"] = float(np.corrcoef(p1[0][el], m.final_score.to_numpy()[el])[0, 1])
    out = pdir if a.pred_dir else ROOT / "reports" / "contrastive"; out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}_eval.json").write_text(json.dumps(res, indent=2))
    for k, v in res["by_score"].items():
        print(f"{k:6s} sel_auc={v['sel_auc']:.4f} | dev acc={v['dev']['accuracy']:.4f} auc={v['dev']['roc_auc']:.4f} "
              f"macroF1={v['dev'].get('macro_f1', float('nan')):.4f}")
    print("selected on sel:", best)
    for k in ("vs_final_all_pairs_acc", "vs_final_eligible", "score_correlation_with_final"):
        if k in res:
            print(k, res[k])


if __name__ == "__main__":
    main()
