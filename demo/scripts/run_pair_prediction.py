"""Stage 7: LIVE inference for one (query, sentence) pair with the full candidate system.

  # a pair from the official val/test CSV (no labels exist):
  python demo/scripts/run_pair_prediction.py --split val --row 0
  # a labelled training pair by IDs (fold-0 dev pairs were never seen by the 4seed system's models):
  python demo/scripts/run_pair_prediction.py --query-id BCg3zE796A --sentence-id nXA9Qpj2z7E_clip_11
  # any two video files (landmarks are extracted live with MediaPipe; IDs = file names):
  python demo/scripts/run_pair_prediction.py --query-video path/q.mp4 --sentence-video path/s.mp4
  options: --system 4seed (default; sel-calibrated, available now) | alldata (all-data models; trained and audited 2026-11-19)
           --gpu (only when no training is running; default CPU)

What it computes, with the project's own functions:
  1. features: cached (FeatureStore) or freshly extracted (wpp.extract.extract_video + preprocess.featurize);
  2. per model: sigma = max_t <z_s[t], v_q> in 4 mirror views (eval_contrastive.scores) -> handedness score;
  3. seed ensemble: z-score with each model's sel statistics, average  (= fuse_candidates.zmean);
  4. learned-space exemplars live (learned_exemplar.embed / scores_for, select_exemplars safeguards) with the label
     pool the system uses for this kind of pair;
  5. percentile fusion 0.75 / 0.25 with the sel ECDFs and the system's threshold -> PRESENT / ABSENT;
  6. an honest reading of the score: how often fold-0 dev pairs with a similar fused score were truly present;
  7. a figure demo/visualizations/prediction_<sentence>_<query>.png and, for val/test rows, a check against the
     saved candidate file (CPU float32 vs GPU bfloat16 can differ by ~1e-3).
"""
from __future__ import annotations

import argparse
import json
import warnings
from collections import defaultdict
from pathlib import Path

from _common import OUT, P, ROOT, VIS, banner, load_model, system_runs

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from eval_contrastive import scores  # noqa: E402
from fuse_alldata import components  # noqa: E402
from learned_exemplar import embed, scores_for  # noqa: E402
from train_model import mirror  # noqa: E402
from wpp.data import Holistic, load_split  # noqa: E402
from wpp.ensemble import ECDF  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.preprocess import FeatConfig, featurize  # noqa: E402
from wpp.splits import assign_folds  # noqa: E402

torch.set_grad_enabled(False)
W = {"p1": 0.75, "lex": 0.25}


def system_info(name, split):
    if name == "4seed":
        fj = json.loads((ROOT / "reports/contrastive/fusion_CANDIDATE_P1_4seed.json").read_text())
        assert fj["selected_weights"] == {"old": 0.0, "p1": 0.75, "lex": 0.25}
        return fj["threshold"], "sel-calibrated threshold (max sel accuracy)", "CANDIDATE_P1_4seed"
    fj = json.loads((ROOT / "reports/alldata/fusion_CANDIDATE_P1_ALLDATA_4seed.json").read_text())
    sp = split if split in ("val", "test") else "val"
    note = f"rate-matched threshold of the {sp} split" + ("" if split in ("val", "test") else " (pair is not from val/test: val threshold used)")
    return fj[sp]["threshold"], note, "CANDIDATE_P1_ALLDATA_4seed"


def calibration_table(runs):
    """Fold-0 dev pairs (held out from the fit-trained 4seed models): fused score -> observed positive rate."""
    f = OUT / "calibration_4seed_fold0dev.csv"
    if f.exists():
        return pd.read_csv(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sel, dev = components(runs, "sel", P), components(runs, "dev", P)
    y = pd.read_csv(P / f"{runs[0]}_scores_dev.csv").is_present.to_numpy()
    E = {c: ECDF(sel[c].dropna().to_numpy()) for c in W}
    num = np.zeros(len(dev)); den = np.zeros(len(dev))
    for c, w in W.items():
        v = dev[c].to_numpy(float); ok = ~np.isnan(v); num[ok] += w * E[c](v[ok]); den[ok] += w
    fused = num / den
    bins = np.linspace(0, 1, 11); k = np.clip(np.digitize(fused, bins) - 1, 0, 9)
    t = pd.DataFrame({"bin_lo": bins[k], "y": y}).groupby("bin_lo").agg(n=("y", "size"), present_rate=("y", "mean")).reset_index()
    t.attrs["acc"] = float(((fused >= 0.4780425329868053) == y).mean())
    t.to_csv(f, index=False)
    print(f"  (built {f.name}: fold-0 dev accuracy of this recomputation at threshold 0.4780 = {t.attrs['acc']:.4f}; reported 0.7187)")
    return t


def features_from_video(path, kind, ts):
    from wpp.extract import extract_video
    d = extract_video(str(path), 15.0, ts)
    h = Holistic(d["pose"], d["lh"], d["rh"], d["face"], float(d["fps"]), float(d["src_fps"]), int(d["n_src_frames"]))
    return featurize(h, FeatConfig(), is_query=(kind == "query"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"]); ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--query-id"); ap.add_argument("--sentence-id")
    ap.add_argument("--query-video"); ap.add_argument("--sentence-video")
    ap.add_argument("--system", choices=["4seed", "alldata"], default="4seed"); ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if a.gpu and torch.cuda.is_available() else "cpu"
    runs = system_runs(a.system)
    store = FeatureStore(FeatConfig())
    tr = load_split("train"); tr["fold"] = assign_folds(tr, "pair").to_numpy()
    if a.split:
        r = load_split(a.split).iloc[a.row]; s_id, q_id, src = r.sentence_id, r.query_id, f"{a.split} row {a.row}"
    elif a.query_video:
        q_id, s_id, src = Path(a.query_video).stem, Path(a.sentence_video).stem, "video files"
    elif a.query_id and a.sentence_id:
        s_id, q_id, src = a.sentence_id, a.query_id, "IDs"
    else:
        from _common import example_pairs
        s_id, q_id, _ = example_pairs()["clear_pos"]; src = "default demo pair: fold-0 dev positive"
    banner(f"STAGE 7 · live prediction  query {q_id}  sentence {s_id}  ({src})  system {a.system}  device {dev}")
    if a.query_video:
        print("[1] extracting landmarks with MediaPipe (CPU) ...")
        feats = {("query", q_id): features_from_video(a.query_video, "query", 0),
                 ("sentence", s_id): features_from_video(a.sentence_video, "sentence", 10_000_000)}
    else:
        feats = {("query", q_id): store.get("query", q_id), ("sentence", s_id): store.get("sentence", s_id)}
        print("[1] cached features (the same files used by training and evaluation)")
    xq, xs = feats[("query", q_id)], feats[("sentence", s_id)]
    print(f"    query {xq.shape[0]} frames (~{xq.shape[0] / 15:.1f} s), sentence {xs.shape[0]} frames (~{xs.shape[0] / 15:.1f} s), 100 numbers per frame")

    lab = tr[(tr.sentence_id == s_id) & (tr.query_id == q_id)]
    if len(lab):
        fold, y = lab.fold.iloc[0], int(lab.is_present.iloc[0])
        seen = a.system == "alldata" or fold != "dev"
        print(f"    this is a LABELLED training pair (true is_present = {y}, pair fold '{fold}'). "
              + ("WARNING: the models were trained on it - not a fair test." if seen else "Held out from these models (fold-0 dev)."))
        pool_folds = ["fit", "sel"] if (a.system == "4seed" and fold == "dev") else ["fit"] if (a.system == "4seed" and fold == "sel") else ["fit", "sel", "dev"]
    else:
        y, pool_folds = None, ["fit", "sel", "dev"]
        print("    no label for this pair (val/test or a new pair): the prediction cannot be checked against ground truth")
    pool = tr[tr.fold.isin(pool_folds)]
    pos, neg = defaultdict(list), defaultdict(list)
    for s, q, l in zip(pool.sentence_id, pool.query_id, pool.is_present):
        (pos if l == 1 else neg)[q].append(s)

    row = pd.DataFrame({"sentence_id": [s_id], "query_id": [q_id]})
    views = {"plain": feats, "mirror": {k: mirror(v) for k, v in feats.items()},
             "qm": {k: (mirror(v) if k[0] == "query" else v) for k, v in feats.items()},
             "sm": {k: (mirror(v) if k[0] == "sentence" else v) for k, v in feats.items()}}
    print("\n[2] per model: sigma in 4 views -> handedness score;  [3] z-score with the model's own sel statistics")
    zs_list, lex_list, traces, Amap = [], [], [], None
    for k, run in enumerate(runs):
        m, ck = load_model(run, dev)
        V = {kk: scores(m, row, f, ck["mean"], ck["std"], dev)["sigma"][0] for kk, f in views.items()}
        hm = max((V["plain"] + V["mirror"]) / 2, (V["qm"] + V["sm"]) / 2)
        ref = pd.read_csv(P / f"{run}_scores_sel.csv").p1_sigma_handmax
        z = (hm - ref.mean()) / ref.std(); zs_list.append(z)
        print(f"    {run:16s} plain {V['plain']:+.3f} mirror {V['mirror']:+.3f} q-mirr {V['qm']:+.3f} s-mirr {V['sm']:+.3f}"
              f" | same-hand {(V['plain'] + V['mirror']) / 2:+.3f} swapped {(V['qm'] + V['sm']) / 2:+.3f} -> {hm:+.3f} | z {z:+.2f}")
        q_t = (torch.from_numpy(xq)[None] - ck["mean"]) / ck["std"]; s_t = (torch.from_numpy(xs)[None] - ck["mean"]) / ck["std"]
        zq, vq, _ = m.enc(q_t.to(dev), torch.tensor([xq.shape[0]], device=dev), 1)
        zsn, _, _ = m.enc(s_t.to(dev), torch.tensor([xs.shape[0]], device=dev), 0)
        traces.append((zsn[0] @ vq[0]).cpu().numpy())
        if k == 0:
            Amap = (zsn[0] @ zq[0].T).cpu().numpy()
        # [4] learned-space exemplars for this pair (plain + mirrored), same code as p1_infer_split / learned_exemplar
        lv = []
        for tf in (lambda x: x, mirror):
            P_, N_ = [], []
            from wpp.exemplar import select_exemplars
            P_, N_ = select_exemplars(s_id, q_id, pos, neg, 8, 0, True)
            need = [s_id] + P_ + N_
            arrs = [tf(feats[("sentence", s_id)])] + [tf(store.get("sentence", e)) for e in P_ + N_]
            Z = {sid: zz for sid, (zz, _) in zip(need, embed(m, arrs, 0, ck["mean"], ck["std"], dev, 192))}
            Vq = {q_id: embed(m, [tf(xq)], 1, ck["mean"], ck["std"], dev, 64)[0][1]}
            sc, npos = scores_for(row, pos, neg, Z, Vq)
            lv.append(sc[0])
        lex_raw = np.mean(lv) if not np.isnan(lv[0]) else np.nan
        lref = pd.read_csv(P / f"{run}_lex_sel.csv").lex_tta
        lex_list.append((lex_raw - lref.mean()) / lref.std())
    p1 = float(np.mean(zs_list))
    print(f"    ensemble P1 = mean of z = {p1:+.3f}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lex = float(np.nanmean(lex_list)) if not all(np.isnan(lex_list)) else float("nan")
        sel = components(runs, "sel", P)
    print(f"\n[4] learned-space exemplars: {len(P_)} positive + {len(N_)} negative training sentences of this query "
          f"(label pool: {'+'.join(pool_folds)}; never this sentence or its broadcast)")
    print(f"    lex (z-scored, mean over models) = {lex:+.3f}" if not np.isnan(lex) else "    no positive exemplar -> P1 only")

    E = {c: ECDF(sel[c].dropna().to_numpy()) for c in W}
    pp = float(E["p1"](p1)); pl = float(E["lex"](lex)) if not np.isnan(lex) else None
    fused = (W["p1"] * pp + W["lex"] * pl) / (W["p1"] + W["lex"]) if pl is not None else pp
    thr, thr_note, tag = system_info(a.system, a.split)
    pred = int(fused >= thr)
    banner(f"RESULT:  {'PRESENT' if pred else 'ABSENT'}   (fused score {fused:.4f} vs threshold {thr:.4f}: {thr_note})")
    print(f"  percentiles vs the 2,501 sel pairs: P1 {pp:.3f}" + (f", exemplars {pl:.3f}" if pl is not None else "")
          + f"  ->  fused = 0.75*P1 + 0.25*lex = {fused:.4f}")
    print(f"  without exemplars the fused score would be {pp:.4f} -> {'PRESENT' if pp >= thr else 'ABSENT'};"
          f" (model 1: plain-view sigma {traces[0].max():+.3f}; the handedness score above combines all four views)")
    cal = calibration_table(system_runs("4seed"))
    b = cal[cal.bin_lo <= fused].iloc[-1]
    print(f"  how to read the score: among fold-0 dev pairs (held out from the 4seed models) with a fused score in"
          f" [{b.bin_lo:.1f}, {b.bin_lo + 0.1:.1f}), {b.present_rate:.0%} were truly present (n = {int(b.n)})."
          + ("" if a.system == "4seed" else " (reference from the 4seed system; the all-data system has no held-out calibration)"))
    print("  the score is a ranking percentile, not a calibrated probability; near the threshold the decision is uncertain.")
    if y is not None:
        print(f"  true label: {y}  ->  {'correct' if pred == y else 'WRONG'}")
    if a.split:
        c = pd.read_csv(P / f"candidate_{tag}_{a.split}.csv").iloc[a.row]
        print(f"  saved candidate file: score {c.score:.4f}, is_present {int(c.is_present)} -> |difference| {abs(c.score - fused):.4f}"
              f" ({'same decision' if int(c.is_present) == pred else 'DIFFERENT decision (borderline; CPU fp32 vs GPU bf16)'})")
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1.2, 1.6, 1]})
    im = ax[0].imshow(Amap.T, aspect="auto", cmap="viridis", vmin=-0.2, vmax=1.0)
    ax[0].set_title(f"cosine similarity map ({runs[0]}, plain view)", fontsize=9, loc="left"); ax[0].set_xlabel("sentence frame"); ax[0].set_ylabel("query frame")
    fig.colorbar(im, ax=ax[0], fraction=0.05)
    for k, t in enumerate(traces):
        ax[1].plot(t, lw=1.5, label=runs[k], color=["#00897B", "#C7782A", "#1E2A44", "#8A96A8"][k])
    best = int(np.argmax(np.mean(traces, 0))); ax[1].axvline(best, color="#B23A48", ls="--")
    ax[1].set_ylim(-0.3, 1.0)  # fixed scale: comparable across pairs
    ax[1].set_title(f"per-frame similarity to the query (maximum of the mean at ~{best / 15:.1f} s)", fontsize=9, loc="left")
    ax[1].set_xlabel("sentence frame (15 per second)"); ax[1].legend(fontsize=7, frameon=False)
    labels = ["P1 percentile", "exemplar percentile", "fused"]; vals = [pp, pl if pl is not None else 0, fused]
    ax[2].barh(labels, vals, color=["#00897B", "#C7782A", "#1E2A44"]); ax[2].axvline(thr, color="#B23A48", ls="--")
    ax[2].set_xlim(0, 1.15); ax[2].set_title(f"{'PRESENT' if pred else 'ABSENT'} (threshold {thr:.3f})", fontsize=10, loc="left")
    for i, v_ in enumerate(vals):
        ax[2].text(v_ + 0.02, i, f"{v_:.3f}", va="center", fontsize=9, color="#1B2333", zorder=3, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    fig.subplots_adjust(wspace=0.55)
    out = VIS / f"prediction_{a.system}_{s_id}_{q_id}.png"; fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"\nfigure -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
