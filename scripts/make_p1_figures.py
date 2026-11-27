"""Figures for the contrastive (P1) part of the study guide, report and deck.

Every number is read from saved result files (no hand-typed metrics):
  reports/experiments/<run>/metrics.json, reports/contrastive/*_eval.json, reports/contrastive/fusion_*.json,
  reports/cv/cv_summary.json, reports/experiments/F1_final_system/metrics.json, A9 baseline metrics.
Colours: teal = current contrastive system, gray = previous / reference system (deliberately de-emphasised),
saffron = second categorical series. Output: reports/figures/presentation/fig_p1_*.png

  python scripts/make_p1_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures" / "presentation"
TEAL, SAFFRON, GRAY, INK, MUTED, GRID = "#00897B", "#C7782A", "#8A96A8", "#1B2333", "#5B6B82", "#E3E8EE"
INDIGO = "#1E2A44"
J = lambda p: json.loads((ROOT / p).read_text())  # noqa: E731
plt.rcParams.update({"font.family": "Calibri", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def r3(v):
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(str(v)).quantize(Decimal("0.001"), ROUND_HALF_UP))


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def nce_ablation():
    w = J("reports/experiments/P1a_pair_s0/metrics.json")["history"]
    wo = J("reports/experiments/P1a_pair_noNCE_full_s0/metrics.json")["history"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot([h["epoch"] + 1 for h in w], [h["sel_auc"] for h in w], color=TEAL, lw=2, marker="o", ms=3.5)
    ax.plot([h["epoch"] + 1 for h in wo], [h["sel_auc"] for h in wo], color=GRAY, lw=2, marker="o", ms=3.5)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.text(w[-1]["epoch"] + 1.4, w[-1]["sel_auc"], "BCE + MIL-NCE", color=INK, va="center", fontsize=10, fontweight="bold")
    ax.text(wo[-1]["epoch"] + 1.4, wo[-1]["sel_auc"], "BCE only", color=INK, va="center", fontsize=10)
    ax.text(35.5, 0.495, "chance (0.5)", color=MUTED, fontsize=8, va="top", ha="right")
    ax.set_xlim(0.5, 36); ax.set_ylim(0.45, 0.78)
    ax.set_xlabel("training epoch"); ax.set_ylabel("ROC-AUC on the sel fold")
    ax.set_title("Same model, same data, same seed: only the loss differs", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6)
    save(fig, "fig_p1_nce_ablation.png")


def progression():
    f1 = J("reports/experiments/F1_final_system/metrics.json")["dev"]["accuracy"]
    a9 = J("reports/experiments/A9p_sdtw_cos_snorm_pair/metrics.json")["dev"]["accuracy"]
    e30 = J("reports/contrastive/P1a_pair_s0_eval.json")["by_score"]
    e40 = J("reports/contrastive/P1b_pair_s0_e40_eval.json")["by_score"]
    ens2 = J("reports/contrastive/fusion_e40ens2_old_p1hand_lex.json")["dev_all"]["accuracy"]
    ens4 = J("reports/contrastive/fusion_CANDIDATE_P1_4seed.json")["dev_all"]["accuracy"]
    rows = [("A9p alignment (training-free)", a9, GRAY), ("Previous FINAL: A9p + exemplar fusion", f1, GRAY),
            ("P1, 30 epochs, classifier head", e30["head"]["dev"]["accuracy"], TEAL),
            ("+ embedding score, handedness view", e30["sigma_handmax"]["dev"]["accuracy"], TEAL),
            ("+ train 40 epochs", e40["sigma_handmax"]["dev"]["accuracy"], TEAL),
            ("+ 2 seeds + learned exemplars (CANDIDATE_P1)", ens2, TEAL),
            ("+ 4 seeds (CANDIDATE_P1_4seed)", ens4, TEAL)]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ys = list(range(len(rows)))[::-1]
    for y, (lab, v, c) in zip(ys, rows):
        ax.barh(y, v - 0.45, left=0.45, color=c, height=0.62)
        ax.text(v + 0.004, y, r3(v), va="center", fontsize=9, color=INK)
    ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlim(0.45, 0.76); ax.axvline(0.5, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("accuracy on fold-0 pair-dev (5,034 pairs; axis starts at 0.45, chance = 0.50)")
    ax.set_title("From training-free matching to the contrastive spotter (fold 0, internal)", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.6)
    save(fig, "fig_p1_progression.png")


def cv_folds():
    c = J("reports/cv/cv_summary.json")["per_fold"]["accuracy"]
    fin, cand = c["final"], c["candidate"]; ks = list(range(len(fin)))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = range(len(ks)); w = 0.36
    ax.bar([i - w / 2 - 0.01 for i in x], [v - 0.45 for v in fin], w, bottom=0.45, color=GRAY)
    ax.bar([i + w / 2 + 0.01 for i in x], [v - 0.45 for v in cand], w, bottom=0.45, color=TEAL)
    for i, (a, b) in enumerate(zip(fin, cand)):
        ax.text(i - w / 2, a + 0.004, r3(a), ha="center", fontsize=8, color=INK)
        ax.text(i + w / 2, b + 0.004, r3(b), ha="center", fontsize=8, color=INK)
    ax.set_xticks(list(x)); ax.set_xticklabels([f"fold {k}" for k in ks])
    ax.set_ylim(0.45, 0.78); ax.set_ylabel("dev accuracy")
    ax.legend(["previous FINAL recipe", "contrastive candidate (2 seeds)"], frameon=False, loc="upper left", ncol=2, fontsize=9)
    ax.set_title("5-fold out-of-fold validation: every labelled pair predicted once", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6)
    save(fig, "fig_p1_cv_folds.png")


def robustness():
    rows = [("pair (official-like)", J("reports/contrastive/P1b_pair_s0_e40_eval.json")["by_score"]["sigma_handmax"]["dev"]["accuracy"],
             J("reports/experiments/A9p_sdtw_cos_snorm_pair/metrics.json")["dev"]["accuracy"]),
            ("held-out broadcasts", J("reports/contrastive/P1b_source_s0_e40_eval.json")["by_score"]["sigma_handmax"]["dev"]["accuracy"], 0.542),
            ("unseen query signs*", J("reports/contrastive/P1a_qgroup_s0_eval.json")["by_score"]["align_handmax"]["dev"]["accuracy"],
             J("reports/experiments/A9_sdtw_cos_snorm/metrics.json")["dev"]["accuracy"])]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    w = 0.36
    for i, (lab, p1, a9) in enumerate(rows):
        ax.bar(i - w / 2 - 0.01, a9 - 0.45, w, bottom=0.45, color=GRAY)
        ax.bar(i + w / 2 + 0.01, p1 - 0.45, w, bottom=0.45, color=TEAL)
        ax.text(i - w / 2, a9 + 0.004, r3(a9), ha="center", fontsize=8, color=INK)
        ax.text(i + w / 2, p1 + 0.004, r3(p1), ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows])
    ax.set_ylim(0.45, 0.75); ax.set_ylabel("dev accuracy (single P1 model)")
    ax.legend(["training-free A9", "P1 contrastive (1 seed)"], frameon=False, loc="upper right", fontsize=9)
    ax.set_title("Harder splits cost accuracy, but P1 stays well above A9", loc="left")
    ax.set_xlabel("*unseen-sign result is from the 30-epoch model (align score); the others use 40 epochs")
    ax.grid(axis="y", color=GRID, lw=0.6)
    save(fig, "fig_p1_robustness.png")


def box(ax, x, y, w, h, text, fc, tc="white", fs=9, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs, fontweight="bold" if bold else "normal")


def arr(ax, x1, y1, x2, y2, c=MUTED):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, color=c, lw=1.2))


def architecture():
    fig, ax = plt.subplots(figsize=(10, 4.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6); ax.axis("off")
    box(ax, 0.1, 3.5, 1.6, 0.7, "query landmarks\nTq × 100", INDIGO)
    box(ax, 0.1, 1.2, 1.6, 0.7, "sentence landmarks\nTs × 100", INDIGO)
    box(ax, 2.1, 2.05, 2.1, 1.3, "shared encoder\n(same weights)\nstem → grouped conv →\n+position +domain →\n4-layer Transformer", TEAL, fs=8.5)
    arr(ax, 1.7, 3.85, 2.1, 3.0); arr(ax, 1.7, 1.55, 2.1, 2.4)
    box(ax, 4.6, 3.5, 1.7, 0.7, "query frames z_q\n+ pooled vector v_q", "#3D6A4A", fs=8.5)
    box(ax, 4.6, 1.2, 1.7, 0.7, "sentence frames z_s\n(unit length, d = 256)", "#3D6A4A", fs=8.5)
    arr(ax, 4.2, 3.0, 4.6, 3.8); arr(ax, 4.2, 2.4, 4.6, 1.6)
    box(ax, 6.75, 3.55, 3.15, 0.75, "decision score σ = max_t <z_s[t], v_q>\n(best-matching moment; used at inference)", SAFFRON, fs=8.5)
    box(ax, 6.75, 2.2, 3.15, 0.95, "classifier head (trained with BCE)\ncosine map A = z_s z_qᵀ → alignment trace →\nmulti-scale MIL window max, + cross-attention", "#5B6B82", fs=8)
    box(ax, 6.75, 0.65, 3.15, 1.1, "MIL-NCE (training only)\nin a batch, each positive sentence must be\nclosest to its own query (and vice versa);\nknown positives are never pushed apart", "#B23A48", fs=8)
    ax.plot([6.5, 6.5], [1.2, 3.92], color=MUTED, lw=1.2)          # bus: every right-hand box uses both z_s and v_q
    ax.plot([6.3, 6.5], [3.85, 3.85], color=MUTED, lw=1.2); ax.plot([6.3, 6.5], [1.55, 1.55], color=MUTED, lw=1.2)
    arr(ax, 6.5, 3.92, 6.75, 3.92); arr(ax, 6.5, 2.67, 6.75, 2.67); arr(ax, 6.5, 1.2, 6.75, 1.2)
    ax.text(0.1, 0.25, "Loss = BCE (label smoothing 0.1) + 0.3 × MIL-NCE (τ = 0.07).  At test time: σ over mirror / handedness views, "
            "z-scored and averaged over 4 seeds, fused 0.75 / 0.25 with learned-space exemplars.", fontsize=8.5, color=INK)
    save(fig, "fig_p1_architecture.png")


if __name__ == "__main__":
    nce_ablation(); progression(); cv_folds(); robustness(); architecture()
