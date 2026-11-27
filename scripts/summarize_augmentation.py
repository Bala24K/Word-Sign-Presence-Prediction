"""Tables + figure for the augmentation experiments.
Outputs: reports/augmentation/{learned_summary.csv, tta_summary.csv, fig_augmentation_results.png}"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "reports/augmentation"
CFG = ["none", "zoom", "shear", "crop", "zoom+shear", "zoom+crop", "shear+crop", "zoom+shear+crop"]
K = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
rows = []
for c in CFG:
    for s in (0, 1, 2):
        p = ROOT / f"reports/experiments/AUG_L3_{c.replace('+', '_')}_s{s}/metrics.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text()); st = m["aug_stats"]
        r = {"config": c, "seed": s, "sel_auc": m["sel"]["roc_auc"], "fit_auc_unaug": m["fit_sample_unaugmented"]["roc_auc"],
             "epochs": len(m["history"]), "best_epoch": int(np.argmax([h["sel_auc"] for h in m["history"]])),
             "final_train_loss": m["history"][-1]["loss"],
             "hand_det_lost_in_aug_draws": (1 - st["hand_frames_after"] / st["hand_frames_before"]) if st.get("hand_frames_before") else 0.0}
        r |= {f"dev_{k}": m["dev"][k] for k in K}
        rows.append(r)
L = pd.DataFrame(rows); L.to_csv(OUT / "learned_summary.csv", index=False)
agg = L.groupby("config", sort=False).agg(n_seeds=("seed", "count"), sel_auc=("sel_auc", "mean"), sel_auc_sd=("sel_auc", "std"),
      **{f"dev_{k}": (f"dev_{k}", "mean") for k in K}, dev_auc_sd=("dev_roc_auc", "std"),
      fit_auc=("fit_auc_unaug", "mean"), epochs=("epochs", "mean"), hand_lost=("hand_det_lost_in_aug_draws", "mean")).reindex(CFG)
print("LEARNED (MIL, qgroup) mean over seeds\n", agg.round(4).to_string())
agg.round(4).to_csv(OUT / "learned_summary_mean.csv")
T = []
for s in (0, 1):
    r = json.loads((OUT / f"tta_a9_results_s{s}.json").read_text())
    for c, v in r.items():
        T.append({"config": c, "seed": s, "sel_auc": v["sel"]["roc_auc"], "sel_acc": v["sel"]["accuracy"],
                  **{f"dev_{k}": v["dev"][k] for k in K}, "hand_lost": v["mean_hand_detection_lost_per_copy"]})
T = pd.DataFrame(T); T.to_csv(OUT / "tta_summary.csv", index=False)
tagg = T.groupby("config", sort=False).mean(numeric_only=True).drop(columns="seed").reindex(CFG)
print("\nTTA (A9, qgroup) mean over seeds\n", tagg.round(4).to_string()); tagg.round(4).to_csv(OUT / "tta_summary_mean.csv")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
x = np.arange(len(CFG)); w = 0.38
for ax, df, title, base in ((axes[0], L, "Learned MIL spotter (training augmentation)", None),
                            (axes[1], T, "Training-free A9 (test-time augmentation)", None)):
    g = df.groupby("config", sort=False)
    for j, (col, lab, colr) in enumerate((("sel_auc", "sel (used for selection)", "#2a7f8f"), ("dev_roc_auc", "dev (reported once)", "#e07b39"))):
        mu = g[col].mean().reindex(CFG); lo = g[col].min().reindex(CFG); hi = g[col].max().reindex(CFG)
        ax.bar(x + (j - 0.5) * w, mu, w, color=colr, label=lab)
        ax.errorbar(x + (j - 0.5) * w, mu, yerr=[mu - lo, hi - mu], fmt="none", ecolor="k", lw=0.8, capsize=2)
        ax.axhline(mu.iloc[0], color=colr, ls="--", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(CFG, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("ROC-AUC"); ax.set_title(title, fontsize=10)
    v = pd.concat([g["sel_auc"].min(), g["dev_roc_auc"].min()]).min(); V = pd.concat([g["sel_auc"].max(), g["dev_roc_auc"].max()]).max()
    ax.set_ylim(v - 0.01, V + 0.008)
axes[0].legend(fontsize=8, loc="upper right")
fig.suptitle("Augmentation experiments, qgroup protocol (bars = mean over seeds, whiskers = seed range, dashed = no augmentation)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig_augmentation_results.png", dpi=150); print("figure written")
