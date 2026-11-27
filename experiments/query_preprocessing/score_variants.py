"""Step 3: score every query variant with the FIXED, validated 4-seed candidate on the selected labelled dev pairs.

Fixed: the four fit-only checkpoints, mirror views (p1_sigma_handmax), learned-space exemplars (pool = fit + sel
labels, exactly as for dev in scripts/learned_exemplar.py), seed z-scoring and ECDF references from the SAVED sel
score files, fusion weights P1 0.75 / exemplar 0.25 and threshold 0.4780 (reports/contrastive/fusion_CANDIDATE_P1_4seed.json).
Sentence features are the cached ones and never change. Nothing is trained or tuned here.

Sanity check: variant B_cache (cached landmarks = the representation the system was evaluated on) must reproduce
the fused scores rebuilt from the saved per-run dev files.

  python experiments/query_preprocessing/score_variants.py
"""
from __future__ import annotations

import json
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from common import FUSION_JSON, OUT, REP, ROOT, RUNS, SCORE_VARIANTS
from eval_contrastive import scores
from fuse_alldata import components
from learned_exemplar import embed, scores_for
from train_contrastive import get_folds
from train_model import mirror
from wpp.contrastive import ContrastiveSpotter
from wpp.data import Holistic, load_holistic, load_split
from wpp.ensemble import ECDF
from wpp.exemplar import select_exemplars
from wpp.features_cache import FeatureStore
from wpp.preprocess import FeatConfig, active_range, featurize

P = ROOT / "outputs" / "predictions"
KEY = ["sentence_id", "query_id"]


def load_lm(variant, q):
    if variant == "B_cache":
        return load_holistic("query", q, "holistic_v1")
    z = np.load(OUT / "landmarks" / ("B_orig" if variant == "A_notrim" else variant) / f"{q}.npz")
    return Holistic(z["pose"], z["lh"], z["rh"], z["face"], float(z["fps"]), float(z["src_fps"]), int(z["n_src_frames"]))


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    S = pd.read_csv(REP / "selected_queries.csv"); pairs = pd.read_csv(REP / "selected_dev_pairs.csv", dtype={"sentence_id": str, "query_id": str})
    fj = json.loads(FUSION_JSON.read_text()); W = {k: v for k, v in fj["selected_weights"].items() if k != "old"}; THR = fj["threshold"]
    assert W == {"p1": 0.75, "lex": 0.25} and fj["p1_runs"] == RUNS and fj["score"] == "p1_sigma_handmax"
    store = FeatureStore(FeatConfig())
    # exemplar pool for dev pairs = fit + sel labels (as in learned_exemplar.py)
    tr = load_split("train"); tr["fold"] = get_folds(tr, "pair")
    lab = tr[tr.fold.isin(["fit", "sel"])]; pos, neg = defaultdict(list), defaultdict(list)
    for s, q, y in zip(lab.sentence_id, lab.query_id, lab.is_present):
        (pos if y == 1 else neg)[q].append(s)
    need_s = set(pairs.sentence_id)
    for s, q in zip(pairs.sentence_id, pairs.query_id):
        P_, N_ = select_exemplars(s, q, pos, neg, 8, 0, True); need_s |= set(P_) | set(N_)
    need_s = sorted(need_s)
    sfeat = {("sentence", s): store.get("sentence", s) for s in need_s}

    # query features per variant (+ timing and active-frame detection)
    qfeat, frows = {}, []
    for v in SCORE_VARIANTS:
        cfg = FeatConfig(trim_query=(v != "A_notrim"))
        for q in S.query_id:
            h = load_lm(v, q)
            t0 = time.perf_counter(); x = featurize(h, cfg, is_query=True); ft = time.perf_counter() - t0
            lo, hi = active_range(h) if v != "A_notrim" else (0, h.T)
            lh, rh = np.isfinite(h.lh[lo:hi, 0, 0]), np.isfinite(h.rh[lo:hi, 0, 0])
            qfeat[(v, q)] = x
            frows.append({"variant": v, "query_id": q, "feature_sec": ft, "T_features": x.shape[0], "D_features": x.shape[1],
                          "feature_bytes": x.nbytes, "used_lh_rate": float(lh.mean()), "used_rh_rate": float(rh.mean()),
                          "used_any_hand_rate": float((lh | rh).mean()), "used_both_hand_rate": float((lh & rh).mean())})
    F = pd.DataFrame(frows); F.to_csv(REP / "raw_features.csv", index=False)

    raw = {v: pairs.copy() for v in SCORE_VARIANTS}; inf_time = defaultdict(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sel = components(RUNS, "sel", P)
    refs_p1 = [pd.read_csv(P / f"{r}_scores_sel.csv").p1_sigma_handmax for r in RUNS]
    refs_lx = [pd.read_csv(P / f"{r}_lex_sel.csv").lex_tta for r in RUNS]
    for ri, r in enumerate(RUNS):
        ck = torch.load(ROOT / "models" / f"{r}.pt", weights_only=False, map_location="cpu"); a = ck["args"]   # mean/std stay on CPU, as in the original scripts
        m = ContrastiveSpotter(ck["din"], a["d"], a["layers"], 8, a["dropout"], interaction=not a["no_interaction"]).to(dev).eval()
        m.load_state_dict(ck["model"])
        Zv = {}
        for view in ("plain", "mirror"):                 # sentence embeddings: identical for every variant
            tf = mirror if view == "mirror" else (lambda x: x)
            Zl = embed(m, [tf(sfeat[("sentence", s)]) for s in need_s], 0, ck["mean"], ck["std"], dev, 192)
            Zv[view] = {s: z for s, (z, _) in zip(need_s, Zl)}
        for v in SCORE_VARIANTS:
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            f = dict(sfeat); f.update({("query", q): qfeat[(v, q)] for q in S.query_id})
            views = {"plain": f, "mirror": {k: mirror(x) for k, x in f.items()},
                     "qm": {k: (mirror(x) if k[0] == "query" else x) for k, x in f.items()},
                     "sm": {k: (mirror(x) if k[0] == "sentence" else x) for k, x in f.items()}}
            V = {k: scores(m, pairs, ff, ck["mean"], ck["std"], dev)["sigma"] for k, ff in views.items()}
            hm = np.maximum((V["plain"] + V["mirror"]) / 2, (V["qm"] + V["sm"]) / 2)
            lx = {}
            for view in ("plain", "mirror"):
                tf = mirror if view == "mirror" else (lambda x: x)
                Vl = embed(m, [tf(qfeat[(v, q)]) for q in S.query_id], 1, ck["mean"], ck["std"], dev, 64)
                Vq = {q: vv for q, (_, vv) in zip(S.query_id, Vl)}
                lx[view] = scores_for(pairs, pos, neg, Zv[view], Vq)[0]
            if dev == "cuda":
                torch.cuda.synchronize()
            inf_time[v] += time.perf_counter() - t0
            raw[v][f"sigma_hm_{ri}"] = hm
            raw[v][f"p1z_{ri}"] = (hm - refs_p1[ri].mean()) / refs_p1[ri].std()
            raw[v][f"lexz_{ri}"] = ((lx["plain"] + lx["mirror"]) / 2 - refs_lx[ri].mean()) / refs_lx[ri].std()
        print(f"{r}: scored {len(SCORE_VARIANTS)} variants", flush=True)

    E = {c: ECDF(sel[c].dropna().to_numpy()) for c in W}
    out = []
    for v in SCORE_VARIANTS:
        d = raw[v]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            d["p1"] = np.nanmean(d[[f"p1z_{i}" for i in range(4)]].to_numpy(), 1)
            d["lex"] = np.nanmean(d[[f"lexz_{i}" for i in range(4)]].to_numpy(), 1)
        pp = E["p1"](d.p1.to_numpy()); lv = d.lex.to_numpy(); ok = ~np.isnan(lv)
        pl = np.where(ok, E["lex"](np.where(ok, lv, 0)), np.nan)
        d["fused"] = np.where(ok, (W["p1"] * pp + W["lex"] * np.nan_to_num(pl)) / (W["p1"] + W["lex"]), pp)
        d["pred"] = (d.fused >= THR).astype(int); d["variant"] = v
        out.append(d)
    R = pd.concat(out, ignore_index=True); R.to_csv(REP / "raw_pair_scores.csv", index=False)

    # sanity: B_cache vs the saved validated files
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        saved = components(RUNS, "dev", P)
    pp = E["p1"](saved.p1.to_numpy()); lv = saved.lex.to_numpy(); ok = ~np.isnan(lv)
    saved["fused"] = np.where(ok, (W["p1"] * pp + W["lex"] * E["lex"](np.where(ok, lv, 0))) / (W["p1"] + W["lex"]), pp)
    chk = raw["B_cache"].merge(saved[KEY + ["fused", "p1"]], on=KEY, suffixes=("", "_saved"))
    sanity = {"n": len(chk), "max_abs_fused_diff": float((chk.fused - chk.fused_saved).abs().max()),
              "max_abs_p1z_diff": float((chk.p1 - chk.p1_saved).abs().max()),
              "decision_agreement": float(((chk.fused >= THR) == (chk.fused_saved >= THR)).mean()),
              "threshold": THR, "device": dev, "inference_sec_per_variant_4_models": {k: round(v, 2) for k, v in inf_time.items()},
              "n_pairs": len(pairs), "n_exemplar_sentences_embedded": len(need_s)}
    (REP / "scoring_sanity.json").write_text(json.dumps(sanity, indent=2)); print(json.dumps(sanity, indent=2))


if __name__ == "__main__":
    main()
