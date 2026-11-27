"""Stages 9-10: seed ensemble, exemplar fusion, threshold, and submission generation - from SAVED per-model scores.
CPU only; reads files; writes ONLY to demo/sample_outputs/. Safe during training.

  python demo/scripts/ensemble_and_submission.py                    # 4seed system (sel-calibrated), val + test
  python demo/scripts/ensemble_and_submission.py --system alldata   # after the all-data candidate exists

Shows, with the project's own functions (fuse_candidates.zmean logic, wpp.ensemble.ECDF, wpp.submission):
  1. why the old DTW system gets weight 0 (the selection table chosen on sel);
  2. the seed ensemble for the first 3 val pairs, number by number;
  3. fusion with learned exemplars and the threshold -> 0/1;
  4. the submission: original row order, the duplicate test row, validation, and a byte-for-byte comparison with the
     official candidate file (which is only read, never written);
  5. how the submission candidates differ (agreement between files) - not accuracy, since val/test labels are hidden.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings

from _common import KEY, OUT, P, ROOT, banner, system_runs

import numpy as np
import pandas as pd
from fuse_alldata import components, rate_threshold
from wpp.data import load_split
from wpp.ensemble import ECDF
from wpp.submission import validate_submission

W = {"p1": 0.75, "lex": 0.25}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--system", choices=["4seed", "alldata"], default="4seed")
    a = ap.parse_args()
    runs = system_runs(a.system)
    tag = "CANDIDATE_P1_4seed" if a.system == "4seed" else "CANDIDATE_P1_ALLDATA_4seed"
    fj = json.loads((ROOT / "reports/contrastive/fusion_CANDIDATE_P1_4seed.json").read_text())
    banner(f"STAGE 9 · ensemble and fusion ({a.system}: {', '.join(runs)})")
    print("[1] fusion weights were chosen on the sel fold by AUC (fuse_candidates.py); top of the selection table:")
    for r in fj["selection_table"][:4]:
        print(f"    old {r['w']['old']:.2f}  P1 {r['w']['p1']:.2f}  lex {r['w']['lex']:.2f}  -> sel AUC {r['sel_auc']:.4f}")
    print("    -> the old SDTW/exemplar system gets weight 0: once the network is trained, it adds no information on sel"
          " (same choice in all 5 CV folds).")
    split = "val"
    sc = [pd.read_csv(P / f"{r}_scores_{split}.csv") for r in runs]; ref = [pd.read_csv(P / f"{r}_scores_sel.csv") for r in runs]
    print(f"\n[2] seed ensemble for the first 3 {split} pairs: z_k = (sigma_k - mean_k(sel)) / sd_k(sel), P1 = mean_k z_k")
    for i in range(3):
        zs = [(d.p1_sigma_handmax[i] - r.p1_sigma_handmax.mean()) / r.p1_sigma_handmax.std() for d, r in zip(sc, ref)]
        raw = " ".join(f"{d.p1_sigma_handmax[i]:+.3f}" for d in sc)
        print(f"    {sc[0].sentence_id[i]:>22s} / {sc[0].query_id[i]}: sigma {raw} -> z {' '.join(f'{z:+.2f}' for z in zs)} -> P1 {np.mean(zs):+.3f}")
    print("    why z-score first? each model's scores live on a slightly different scale; fixed sel statistics put them on"
          " one scale without letting a pair's score depend on the other pairs being scored.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sel = components(runs, "sel", P)
    E = {c: ECDF(sel[c].dropna().to_numpy()) for c in W}

    def fused(d):
        num = np.zeros(len(d)); den = np.zeros(len(d))
        for c, w in W.items():
            v = d[c].to_numpy(float); ok = ~np.isnan(v); num[ok] += w * E[c](v[ok]); den[ok] += w
        return num / den
    banner("STAGE 10 · predictions and submission files (written only to demo/sample_outputs/)")
    for split in ("val", "test"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            d = components(runs, split, P)
        d["score"] = fused(d)
        if a.system == "4seed":
            thr, how = fj["threshold"], "sel-calibrated threshold from fusion_CANDIDATE_P1_4seed.json"
        else:
            rate = pd.read_csv(P / f"candidate_CANDIDATE_P1_4seed_{split}.csv").is_present.mean()
            thr, how = rate_threshold(d.score.to_numpy(), rate), f"rate-matched: {split} positive rate of the 4seed candidate = {rate:.4f}"
        d["is_present"] = (d.score >= thr).astype(int)
        if split == "val":
            print(f"[3] {split}: first 3 pairs  (P1 and lex percentiles vs sel, fused = 0.75*P1 + 0.25*lex)")
            for i in range(3):
                pp = E["p1"](d.p1[i]); pl = E["lex"](d.lex[i]) if not np.isnan(d.lex[i]) else float("nan")
                print(f"    P1 {d.p1[i]:+.3f} -> {pp:.3f};  lex {d.lex[i]:+.3f} -> {pl:.3f};  fused {d.score[i]:.4f} >= {thr:.4f}?  -> {int(d.is_present[i])}")
            print(f"    pairs without any exemplar use the P1 percentile alone: {int(d.lex.isna().sum())} of {len(d)}")
        orig = load_split(split, dedupe=False)
        sub = orig[KEY].merge(d[KEY + ["is_present"]], on=KEY, how="left", validate="many_to_one")
        dup = orig[orig.duplicated(KEY, keep=False)]
        print(f"\n[4] {split}: {len(orig)} official rows, {len(d)} unique pairs scored; threshold {thr:.4f} ({how})")
        if len(dup):
            print(f"    duplicate row in the official CSV (kept in place; both copies get the same prediction):\n"
                  + sub.loc[dup.index].to_string())
        probs = validate_submission(sub, orig)
        print(f"    validate_submission: {'OK' if not probs else probs} | columns {list(sub.columns)} | rows {len(sub)} | values {sorted(map(int, sub.is_present.unique()))}"
              f" | predicted positive rate {sub.is_present.mean():.3f}")
        out = OUT / f"demo_submission_{split}_{a.system}.csv"; sub.to_csv(out, index=False)
        off = ROOT / "outputs" / f"submission_{split}_{tag}.csv"
        if off.exists():
            same = hashlib.md5(out.read_bytes()).hexdigest() == hashlib.md5(off.read_bytes()).hexdigest()
            print(f"    wrote {out.relative_to(ROOT)}; byte-identical to the official {off.name}: {same}")
        for other in ("FINAL", "CANDIDATE_P1", "CANDIDATE_P1_4seed", "CANDIDATE_P1_ALLDATA_4seed"):
            f = ROOT / "outputs" / f"submission_{split}_{other}.csv"
            if f.exists() and other != tag:
                print(f"    agreement with {f.name:42s}: {(pd.read_csv(f).is_present.to_numpy() == sub.is_present.to_numpy()).mean():.1%}")
    print("\nAgreement only says how often two systems give the same answer; it is NOT accuracy (val/test labels are hidden).")


if __name__ == "__main__":
    main()
