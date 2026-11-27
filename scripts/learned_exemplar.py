"""Experiment P4: exemplar query expansion in the learned (P1) embedding space.

Idea (dictionary -> find it in news -> search with that):
  1. For target pair (s, q), take q's exemplar sentences from the allowed label pool
     (sel pairs: fit labels; dev pairs: fit + sel labels), never s itself and never a clip from
     s's broadcast (same safeguards and sampling as B3: wpp.exemplar.select_exemplars).
  2. In each positive exemplar E, locate the sign: t* = argmax_t <z_E[t], v_q>; the instance
     embedding e is the normalised mean of z_E over t*-1..t*+1 (a news-domain view of the sign).
  3. sim(s, e) = max_t <z_s[t], e>; ex = mean over positive instances - mean over negative ones
     (negative exemplars are located the same way).
Scores are written per pair; fusion with the P1 score and the old system is chosen on sel.

  python scripts/learned_exemplar.py --ckpt P1a_pair_s0
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from train_contrastive import get_folds, resample  # noqa: E402
from train_model import mirror  # noqa: E402
from wpp.contrastive import ContrastiveSpotter  # noqa: E402
from wpp.data import load_split  # noqa: E402
from wpp.exemplar import select_exemplars  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.metrics import roc_auc  # noqa: E402
from wpp.preprocess import FeatConfig  # noqa: E402


@torch.no_grad()
def embed(model, arrs, domain, mean, std, dev, cap, bs=256):
    out = []
    for b in range(0, len(arrs), bs):
        chunk = [resample(x, cap) if len(x) > cap else x for x in arrs[b:b + bs]]
        L = max(len(x) for x in chunk)
        X = np.zeros((len(chunk), L, chunk[0].shape[1]), np.float32)
        for i, x in enumerate(chunk):
            X[i, :len(x)] = x
        x = ((torch.from_numpy(X) - mean) / std).to(dev); lens = torch.tensor([len(c) for c in chunk], device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            z, v, m = model.enc(x, lens, domain)
        z, v = z.float().cpu().numpy(), v.float().cpu().numpy()
        for i, c in enumerate(chunk):
            out.append((z[i, :len(c)].astype(np.float16), v[i]))
    return out


def instance(zE, vq):
    t = int(np.argmax(zE.astype(np.float32) @ vq))
    e = zE[max(0, t - 1):t + 2].astype(np.float32).mean(0)
    return e / (np.linalg.norm(e) + 1e-8)


def scores_for(df, pos, neg, Z, V, max_ex=8):
    out = np.full(len(df), np.nan); npos = np.zeros(len(df), int)
    for i, (s, q) in enumerate(zip(df.sentence_id, df.query_id)):
        P, N = select_exemplars(s, q, pos, neg, max_ex, 0, True)
        npos[i] = len(P)
        if not P:
            continue
        vq = V[q]; zs = Z[s].astype(np.float32)
        sp = [float((zs @ instance(Z[e], vq)).max()) for e in P]
        sn = [float((zs @ instance(Z[e], vq)).max()) for e in N]
        out[i] = np.mean(sp) - (np.mean(sn) if sn else 0.0)
    return out, npos


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pred-dir", default=None, help="write CSVs + json here instead of the default locations (audit re-runs)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ROOT / "models" / f"{a.ckpt}.pt", weights_only=False); args = ck["args"]
    model = ContrastiveSpotter(ck["din"], args["d"], args["layers"], 8, args["dropout"],
                               interaction=not args["no_interaction"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    store = FeatureStore(FeatConfig())
    tr = load_split("train"); tr["fold"] = get_folds(tr, args["protocol"]); tr = tr[store.available(tr)].reset_index(drop=True)
    sents = sorted(tr.sentence_id.unique()); qs = sorted(tr.query_id.unique())
    res_all = {}
    for view in ("plain", "mirror"):
        tf = (lambda x: mirror(x)) if view == "mirror" else (lambda x: x)
        Zl = embed(model, [tf(store.get("sentence", s)) for s in sents], 0, ck["mean"], ck["std"], dev, 192)
        Vl = embed(model, [tf(store.get("query", q)) for q in qs], 1, ck["mean"], ck["std"], dev, 64)
        Z = {s: z for s, (z, _) in zip(sents, Zl)}; V = {q: v for q, (_, v) in zip(qs, Vl)}
        for fold, pool in (("sel", ["fit"]), ("dev", ["fit", "sel"])):
            lab = tr[tr.fold.isin(pool)]
            pos, neg = defaultdict(list), defaultdict(list)
            for s, q, y in zip(lab.sentence_id, lab.query_id, lab.is_present):
                (pos if y == 1 else neg)[q].append(s)
            d = tr[tr.fold == fold].reset_index(drop=True)
            sc, npos = scores_for(d, pos, neg, Z, V)
            res_all.setdefault(fold, d[["sentence_id", "query_id", "is_present"]].copy())
            res_all[fold][f"lex_{view}"] = sc; res_all[fold]["lex_npos"] = npos
            el = ~np.isnan(sc)
            print(f"{view:6s} {fold}: eligible {el.mean():.3f}  AUC(eligible) {roc_auc(d.is_present.to_numpy()[el], sc[el]):.4f}", flush=True)
    pdir = Path(a.pred_dir) if a.pred_dir else ROOT / "outputs" / "predictions"; pdir.mkdir(parents=True, exist_ok=True)
    summary = {}
    if args.get("train_on_all"):
        summary["WARNING"] = "IN-SAMPLE: this checkpoint was trained on ALL labelled pairs (train_on_all); sel/dev metrics here are training-fit diagnostics, not evaluations."
    for fold, d in res_all.items():
        d["lex_tta"] = (d.lex_plain + d.lex_mirror) / 2
        d.to_csv(pdir / f"{a.ckpt}_lex_{fold}.csv", index=False)
        el = d.lex_tta.notna()
        summary[fold] = {"eligible": float(el.mean()),
                         **{f"auc_{k}": roc_auc(d.is_present[el].to_numpy(), d[k][el].to_numpy()) for k in ("lex_plain", "lex_mirror", "lex_tta")}}
    ((pdir if a.pred_dir else ROOT / "reports" / "contrastive") / f"{a.ckpt}_lex.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
