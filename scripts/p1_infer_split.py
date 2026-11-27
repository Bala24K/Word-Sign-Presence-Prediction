"""Label-free scoring of the official val/test pairs with trained P1 checkpoints.

Writes, per checkpoint and split:
  outputs/predictions/<run>_scores_<split>.csv   (p1_sigma_handmax and the other P1 scores)
  outputs/predictions/<run>_lex_<split>.csv      (learned-space exemplar score, exemplar pool = all
                                                  training labels, same safeguards as B3)
Nothing here reads val/test labels (there are none). The existing FINAL submissions are untouched.

  python scripts/p1_infer_split.py --runs P1a_pair_s0 P1a_pair_s1 --splits val test
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from eval_contrastive import scores  # noqa: E402
from learned_exemplar import embed, scores_for  # noqa: E402
from train_model import mirror  # noqa: E402
from wpp.contrastive import ContrastiveSpotter  # noqa: E402
from wpp.data import load_split  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.preprocess import FeatConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--pred-dir", default=None, help="write CSVs here instead of outputs/predictions (audit re-runs)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pdir = Path(a.pred_dir) if a.pred_dir else ROOT / "outputs" / "predictions"; pdir.mkdir(parents=True, exist_ok=True)
    store = FeatureStore(FeatConfig())
    tr = load_split("train")
    pos, neg = defaultdict(list), defaultdict(list)
    for s, q, y in zip(tr.sentence_id, tr.query_id, tr.is_present):
        (pos if y == 1 else neg)[q].append(s)
    splits = {sp: load_split(sp) for sp in a.splits}          # de-duplicated pairs
    need = set()
    for d in splits.values():
        need |= {("query", v) for v in d.query_id} | {("sentence", v) for v in d.sentence_id}
    feats = {k: store.get(*k) for k in sorted(need)}
    views = {"plain": feats, "mirror": {k: mirror(v) for k, v in feats.items()},
             "qm": {k: (mirror(v) if k[0] == "query" else v) for k, v in feats.items()},
             "sm": {k: (mirror(v) if k[0] == "sentence" else v) for k, v in feats.items()}}
    sents = sorted(set(tr.sentence_id) | {v for d in splits.values() for v in d.sentence_id})
    qs = sorted({v for d in splits.values() for v in d.query_id})
    for run in a.runs:
        ck = torch.load(ROOT / "models" / f"{run}.pt", weights_only=False); args = ck["args"]
        model = ContrastiveSpotter(ck["din"], args["d"], args["layers"], 8, args["dropout"],
                                   interaction=not args["no_interaction"]).to(dev).eval()
        model.load_state_dict(ck["model"])
        for sp, d in splits.items():
            V = {k: scores(model, d, f, ck["mean"], ck["std"], dev) for k, f in views.items()}
            out = d[["sentence_id", "query_id"]].copy()
            for k in ("sigma", "align"):
                out[f"p1_{k}"] = V["plain"][k]
                out[f"p1_{k}_tta"] = (V["plain"][k] + V["mirror"][k]) / 2
                out[f"p1_{k}_handmax"] = np.maximum((V["plain"][k] + V["mirror"][k]) / 2, (V["qm"][k] + V["sm"][k]) / 2)
            out.to_csv(pdir / f"{run}_scores_{sp}.csv", index=False)
        lex = {}
        for view in ("plain", "mirror"):
            tf = (lambda x: mirror(x)) if view == "mirror" else (lambda x: x)
            Zl = embed(model, [tf(store.get("sentence", s)) for s in sents], 0, ck["mean"], ck["std"], dev, 192)
            Vl = embed(model, [tf(store.get("query", q)) for q in qs], 1, ck["mean"], ck["std"], dev, 64)
            Z = {s: z for s, (z, _) in zip(sents, Zl)}; Vq = {q: v for q, (_, v) in zip(qs, Vl)}
            for sp, d in splits.items():
                lex[(sp, view)] = scores_for(d, pos, neg, Z, Vq)
        for sp, d in splits.items():
            o = d[["sentence_id", "query_id"]].copy()
            o["lex_plain"], o["lex_npos"] = lex[(sp, "plain")]; o["lex_mirror"] = lex[(sp, "mirror")][0]
            o["lex_tta"] = (o.lex_plain + o.lex_mirror) / 2
            o.to_csv(pdir / f"{run}_lex_{sp}.csv", index=False)
            print(f"{run} {sp}: {len(d)} pairs; lex eligible {o.lex_tta.notna().mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
