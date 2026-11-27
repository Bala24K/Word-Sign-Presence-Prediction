"""Explain one prediction of a contrastive (P1) candidate, step by step (read-only; writes nothing).

For one (sentence, query) row of the official val or test CSV it shows:
  1. each model's similarity sigma = max_t <z_s[t], v_q> in the four mirror views and the handedness score;
  2. WHERE in the sentence the best-matching moment is (frame index and seconds, plain view, per model);
  3. the seed ensemble (each model z-scored with its own sel statistics, then averaged);
  4. the learned-space exemplar score (from the saved file; it needs all training exemplars, so it is not recomputed);
  5. the fused percentile score, the threshold and the decision;
and checks that the recomputed P1 scores and the decision equal the saved candidate files.

  python scripts/explain_pair.py --split val --row 0                    # all-data candidate (default)
  python scripts/explain_pair.py --split test --row 7 --system 4seed    # sel-calibrated 4-seed candidate
  python scripts/explain_pair.py --split val --row 0 --cpu              # no GPU needed (scores differ ~1e-3: fp32 vs bf16)
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from eval_contrastive import scores  # noqa: E402
from fuse_alldata import RUNS as ALL_RUNS, SELFTEST_RUNS, components  # noqa: E402
from train_model import mirror  # noqa: E402
from wpp.contrastive import ContrastiveSpotter  # noqa: E402
from wpp.data import load_split  # noqa: E402
from wpp.ensemble import ECDF  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.preprocess import FeatConfig  # noqa: E402

P = ROOT / "outputs" / "predictions"
SYSTEMS = {
    "alldata": dict(runs=ALL_RUNS, tag="CANDIDATE_P1_ALLDATA_4seed", fusion=ROOT / "reports/alldata/fusion_CANDIDATE_P1_ALLDATA_4seed.json"),
    "4seed": dict(runs=SELFTEST_RUNS, tag="CANDIDATE_P1_4seed", fusion=ROOT / "reports/contrastive/fusion_CANDIDATE_P1_4seed.json"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val"); ap.add_argument("--row", type=int, default=0,
                                                                                    help="row index in the de-duplicated split")
    ap.add_argument("--system", choices=list(SYSTEMS), default="alldata"); ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    cfg = SYSTEMS[a.system]; runs = cfg["runs"]
    dev = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    d = load_split(a.split); row = d.iloc[[a.row]].reset_index(drop=True)
    s_id, q_id = row.sentence_id[0], row.query_id[0]
    store = FeatureStore(FeatConfig())
    feats = {("query", q_id): store.get("query", q_id), ("sentence", s_id): store.get("sentence", s_id)}
    views = {"plain": feats, "mirror": {k: mirror(v) for k, v in feats.items()},
             "qm": {k: (mirror(v) if k[0] == "query" else v) for k, v in feats.items()},
             "sm": {k: (mirror(v) if k[0] == "sentence" else v) for k, v in feats.items()}}
    Ts, Tq = len(feats[("sentence", s_id)]), len(feats[("query", q_id)])
    print(f"\n=== {a.split} row {a.row}: sentence {s_id} ({Ts} frames at ~15 fps = {Ts / 15:.1f} s), "
          f"query {q_id} ({Tq} frames after idle trimming)   system: {cfg['tag']}  device: {dev}")
    print("\n1-2) per model: sigma in each view, handedness score, best-matching moment (plain view)")
    hm = {}
    for r in runs:
        ck = torch.load(ROOT / "models" / f"{r}.pt", weights_only=False, map_location=dev); ar = ck["args"]
        m = ContrastiveSpotter(ck["din"], ar["d"], ar["layers"], 8, ar["dropout"], interaction=not ar["no_interaction"]).to(dev).eval()
        m.load_state_dict(ck["model"])
        V = {k: scores(m, row, f, ck["mean"], ck["std"], dev)["sigma"][0] for k, f in views.items()}
        hm[r] = max((V["plain"] + V["mirror"]) / 2, (V["qm"] + V["sm"]) / 2)
        with torch.no_grad():  # where: per-frame similarity of the sentence to the pooled query vector
            q = (torch.from_numpy(feats[("query", q_id)])[None] - ck["mean"]) / ck["std"]
            s = (torch.from_numpy(feats[("sentence", s_id)])[None] - ck["mean"]) / ck["std"]
            q, s = q[:, :64] if Tq <= 64 else q, s
            _, vq, _ = m.enc(q.to(dev).float(), torch.tensor([q.shape[1]], device=dev), 1)
            zs, _, _ = m.enc(s.to(dev).float(), torch.tensor([s.shape[1]], device=dev), 0)
            trace = (zs[0] @ vq[0]).float().cpu().numpy()
        t = int(trace.argmax())
        print(f"  {r:18s} plain {V['plain']:+.3f} mirror {V['mirror']:+.3f} q-mirr {V['qm']:+.3f} s-mirr {V['sm']:+.3f}"
              f" -> handedness {hm[r]:+.3f} | best moment frame {t} (~{t / 15:.1f} s of {Ts / 15:.1f} s)")
    if Ts > 192 or Tq > 64:
        print("  note: this video is longer than the model's cap (192 / 64 frames) and is resampled for scoring;"
              " the 'best moment' above uses the full-length sequence")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        comp = components(runs, a.split, P); sel = components(runs, "sel", P)
    saved = [pd.read_csv(P / f"{r}_scores_{a.split}.csv").p1_sigma_handmax[a.row] for r in runs]
    refs = [pd.read_csv(P / f"{r}_scores_sel.csv").p1_sigma_handmax for r in runs]
    z = [(hm[r] - rf.mean()) / rf.std() for r, rf in zip(runs, refs)]
    print("\n3) seed ensemble: z-scores " + ", ".join(f"{v:+.2f}" for v in z) + f"  -> mean {np.mean(z):+.3f}"
          f"   (saved: {comp.p1[a.row]:+.3f}; max |recomputed - saved| sigma = {max(abs(hm[r] - s) for r, s in zip(runs, saved)):.4f})")
    lx = pd.read_csv(P / f"{runs[0]}_lex_{a.split}.csv")
    npos = int(lx.lex_npos[a.row]); lex = comp.lex[a.row]
    print(f"\n4) learned-space exemplars: {npos} positive training exemplars of this query found "
          f"(never this sentence or its broadcast); ensemble lex z = {lex:+.3f}" if npos else
          "\n4) learned-space exemplars: none available for this query -> the fused score uses the P1 percentile only")
    fj = json.loads(cfg["fusion"].read_text())
    W = fj.get("weights") or {k: v for k, v in fj["selected_weights"].items() if k != "old"}
    thr = fj[a.split]["threshold"] if a.system == "alldata" else fj["threshold"]
    E = {c: ECDF(sel[c].dropna().to_numpy()) for c in W}
    pp = float(E["p1"](comp.p1[a.row])); pl = float(E["lex"](lex)) if not np.isnan(lex) else None
    fused = (W["p1"] * pp + W["lex"] * pl) / (W["p1"] + W["lex"]) if pl is not None else pp
    pred = int(fused >= thr)
    print(f"\n5) percentiles: P1 {pp:.3f}" + (f", lex {pl:.3f}" if pl is not None else "") +
          f"  -> fused = {W['p1']}*P1 + {W['lex']}*lex = {fused:.4f};  threshold {thr:.4f}  ->  is_present = {pred}")
    cand = pd.read_csv(P / f"candidate_{cfg['tag']}_{a.split}.csv")
    ok = abs(cand.score[a.row] - fused) < 1e-12 and cand.is_present[a.row] == pred
    print(f"   check against {('candidate_' + cfg['tag'] + '_' + a.split + '.csv')}: score {cand.score[a.row]:.4f}, "
          f"is_present {cand.is_present[a.row]}  ->  {'MATCH' if ok else 'MISMATCH'}")


if __name__ == "__main__":
    main()
