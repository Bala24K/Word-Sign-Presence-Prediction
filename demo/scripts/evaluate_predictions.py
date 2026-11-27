"""Stage 8: evaluation, computed from SAVED out-of-fold predictions (CPU only, safe during training).

  python demo/scripts/evaluate_predictions.py

Data: outputs/predictions/cv_oof_fold{0..4}.csv - for every labelled pair, the prediction of the 2-seed candidate
recipe and of the previous FINAL recipe, both built from models / choices that never saw that pair
(scripts/cv_evaluate.py). Shows:
  1. confusion matrix and every metric computed by hand, checked against wpp.metrics.binary_metrics;
  2. pooled and per-fold 5-fold OOF results (candidate vs previous FINAL vs training-free A9);
  3. threshold selection: accuracy as a function of the threshold on fold-0 dev, with the threshold that sel chose;
  4. ROC curves (candidate vs A9);
  5. the protocol comparison: pair vs held-out broadcasts vs unseen signs (single models, saved eval files);
  6. the 4-seed fold-0 result, kept separate from the 5-fold numbers.
Figures: demo/visualizations/eval_confusion_roc_threshold.png
"""
from __future__ import annotations

import json

from _common import P, ROOT, VIS, banner

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from wpp.metrics import binary_metrics, roc_auc  # noqa: E402


def roc_curve(y, s):
    o = np.argsort(-s); y = y[o]
    tpr = np.r_[0, np.cumsum(y) / y.sum()]; fpr = np.r_[0, np.cumsum(1 - y) / (1 - y).sum()]
    return fpr, tpr


def main():
    D = pd.concat([pd.read_csv(P / f"cv_oof_fold{k}.csv") for k in range(5)], ignore_index=True)
    y = D.is_present.to_numpy(); pc = D.cand_pred.to_numpy(); sc = D.cand_score.to_numpy()
    banner("STAGE 8 · evaluation from saved out-of-fold predictions (25,392 labelled pairs, each predicted once)")
    tp = int(((pc == 1) & (y == 1)).sum()); tn = int(((pc == 0) & (y == 0)).sum()); fp = int(((pc == 1) & (y == 0)).sum()); fn = int(((pc == 0) & (y == 1)).sum())
    print("[1] confusion matrix, 2-seed candidate, pooled OOF:")
    print(f"                 predicted 0   predicted 1\n      truly 0     TN {tn:6,d}     FP {fp:6,d}\n      truly 1     FN {fn:6,d}     TP {tp:6,d}")
    acc = (tp + tn) / len(y); prec = tp / (tp + fp); rec = tp / (tp + fn); f1 = 2 * prec * rec / (prec + rec)
    p0, r0 = tn / (tn + fn), tn / (tn + fp); f10 = 2 * p0 * r0 / (p0 + r0)
    print(f"    accuracy  (TP+TN)/N          = {acc:.4f}\n    precision TP/(TP+FP)         = {prec:.4f}\n    recall    TP/(TP+FN)         = {rec:.4f}"
          f"\n    F1 (class 1)                 = {f1:.4f}\n    macro-F1 = (F1_1 + F1_0)/2   = ({f1:.4f} + {f10:.4f})/2 = {(f1 + f10) / 2:.4f}"
          f"\n    ROC-AUC (ranking, threshold-free) = {roc_auc(y, sc):.4f}")
    m = binary_metrics(y, pc, sc)
    print(f"    check with wpp.metrics.binary_metrics: accuracy {m['accuracy']:.4f}, macro-F1 {m['macro_f1']:.4f}, AUC {m['roc_auc']:.4f}"
          "\n    (macro-F1 0.71452 rounds to 0.715; some earlier reports printed 0.714)")

    print("\n[2] 5-fold out-of-fold results (every number from models/choices that never saw the pair):")
    rows = []
    for k in range(5):
        d = D[D.fold == k]
        rows.append([k, len(d), (d.final_pred == d.is_present).mean(), (d.cand_pred == d.is_present).mean(),
                     roc_auc(d.is_present.to_numpy(), d.cand_score.to_numpy())])
    t = pd.DataFrame(rows, columns=["fold", "dev pairs", "previous FINAL acc", "candidate acc", "candidate AUC"])
    print(t.round(3).to_string(index=False))
    print(f"  pooled: previous FINAL {(D.final_pred == D.is_present).mean():.3f} | candidate {acc:.3f} (AUC {roc_auc(y, sc):.3f}) | "
          f"training-free A9 alone {(D.a9_pred == D.is_present).mean():.3f}")
    cv = json.loads((ROOT / "reports/cv/cv_summary.json").read_text())["delta_acc_candidate_minus_final"]
    print(f"  difference +{cv['by_pair']['point']:.3f}; 95% CI by pair {np.round(cv['by_pair']['ci95'], 3).tolist()}, "
          f"by whole query sign {np.round(cv['by_query']['ci95'], 3).tolist()} (wider: pairs of one query are correlated)")

    f0 = json.loads((ROOT / "reports/cv/fold0.json").read_text())
    thr = f0["candidate_recipe"]["threshold"]; d0 = D[D.fold == 0]
    grid = np.linspace(0.05, 0.95, 181)
    accs = [((d0.cand_score >= g) == d0.is_present).mean() for g in grid]
    print(f"\n[3] threshold selection: chosen on fold-0 SEL (max sel accuracy) = {thr:.4f}; on fold-0 dev that gives "
          f"{((d0.cand_score >= thr) == d0.is_present).mean():.4f}; the best possible dev threshold would give {max(accs):.4f}"
          f" (at {grid[int(np.argmax(accs))]:.3f})\n    -> choosing on sel loses only a little, and using dev to choose would be cheating.")

    print("\n[4] ROC curves (candidate vs training-free A9): see the figure written at the end")
    print("\n[5] protocols answer different questions (single P1 model, handedness view; saved eval files):")
    ev = lambda n, k="sigma_handmax": json.loads((ROOT / f"reports/contrastive/{n}_eval.json").read_text())["by_score"][k]["dev"]  # noqa: E731
    a9 = lambda n: json.loads((ROOT / f"reports/experiments/{n}/metrics.json").read_text())["dev"]["accuracy"]  # noqa: E731
    for name, run, key, ref in (("pair: new pairings of seen videos (official-like)", "P1b_pair_s0_e40", "sigma_handmax", a9("A9p_sdtw_cos_snorm_pair")),
                                ("source: sentences from unseen broadcasts", "P1b_source_s0_e40", "sigma_handmax", 0.542),
                                ("qgroup: unseen query signs (30-epoch model)", "P1a_qgroup_s0", "align_handmax", a9("A9_sdtw_cos_snorm"))):
        e = ev(run, key)
        print(f"    {name:52s} acc {e['accuracy']:.3f}  AUC {e['roc_auc']:.3f}   (training-free A9: {ref:.3f})")
    print("    numbers from different protocols are NOT comparable as 'better/worse': they measure different generalisation.")
    f4 = json.loads((ROOT / "reports/contrastive/fusion_CANDIDATE_P1_4seed.json").read_text())["dev_all"]
    print(f"\n[6] separate experiment, fold 0 only: 4-seed candidate acc {f4['accuracy']:.3f}, macro-F1 {f4['macro_f1']:.3f}, AUC {f4['roc_auc']:.3f}"
          "\n    (not 5-fold validated; do not mix with the 5-fold 2-seed numbers above). No official val/test score exists.")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    cm = np.array([[tn, fp], [fn, tp]]); ax[0].imshow(cm, cmap="Greens")
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, f"{['TN', 'FP', 'FN', 'TP'][2 * i + j]}\n{cm[i, j]:,}", ha="center", va="center", fontsize=11,
                       color="white" if cm[i, j] > cm.max() / 2 else "#1B2333")
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["predicted 0", "predicted 1"]); ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(["truly 0", "truly 1"])
    ax[0].set_title("confusion matrix, 2-seed candidate, 5-fold OOF", fontsize=10, loc="left")
    for s_, lab, col in ((sc, f"candidate (AUC {roc_auc(y, sc):.3f})", "#00897B"), (D.a9.to_numpy(), f"training-free A9 (AUC {roc_auc(y, D.a9.to_numpy()):.3f})", "#8A96A8")):
        f_, t_ = roc_curve(y, s_); ax[1].plot(f_, t_, color=col, lw=2, label=lab)
    ax[1].plot([0, 1], [0, 1], ":", color="#5B6B82"); ax[1].set_xlabel("false-positive rate"); ax[1].set_ylabel("true-positive rate")
    ax[1].legend(frameon=False, fontsize=9, loc="lower right"); ax[1].set_title("ROC curves, pooled OOF (25,392 pairs)", fontsize=10, loc="left")
    ax[2].plot(grid, accs, color="#00897B"); ax[2].axvline(thr, color="#C7782A", ls="--", label=f"chosen on sel: {thr:.3f}")
    ax[2].set_xlabel("threshold on the fused score"); ax[2].set_ylabel("fold-0 dev accuracy"); ax[2].legend(frameon=False, fontsize=9)
    ax[2].set_title("threshold selection (fold 0)", fontsize=10, loc="left")
    out = VIS / "eval_confusion_roc_threshold.png"; fig.savefig(out, dpi=140, bbox_inches="tight"); plt.close(fig)
    print(f"\nfigure -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
