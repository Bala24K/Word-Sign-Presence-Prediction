"""Generate report/presentation figures from saved experiment artifacts.

All numbers are read from reports/experiments/*/metrics.json, outputs/predictions/*.csv
and cached features - nothing is typed in by hand.
Output: reports/figures/presentation/*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wpp.data import load_holistic, video_index  # noqa: E402
from wpp.matching import dist_matrix, subsequence_dtw  # noqa: E402
from wpp.metrics import roc_auc  # noqa: E402

OUT = ROOT / "reports" / "figures" / "presentation"
OUT.mkdir(parents=True, exist_ok=True)
EXP = ROOT / "reports" / "experiments"
PRED = ROOT / "outputs" / "predictions"

INK, MUTED, GRID = "#1B2333", "#5B6B82", "#E3E8EE"
TEAL, SAFFRON, INDIGO, RED = "#00897B", "#C7782A", "#1E2A44", "#B23A48"
plt.rcParams.update({"font.family": "Calibri", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "figure.facecolor": "white"})


def M(name):
    return json.loads((EXP / name / "metrics.json").read_text())["dev"]


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


def bars(ax, labels, acc, auc, title):
    x = np.arange(len(labels)); w = 0.38
    b1 = ax.bar(x - w / 2 - 0.01, acc, w, color=TEAL, label="Accuracy")
    b2 = ax.bar(x + w / 2 + 0.01, auc, w, color=SAFFRON, label="ROC-AUC")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002, f"{b.get_height():.3f}", ha="center",
                va="bottom", fontsize=9, color=INK)
    ax.axhline(0.5, color=MUTED, lw=1, ls="--", label="chance = 0.50")
    ax.set_xticks(x, labels); ax.set_ylim(0.45, 0.63); ax.set_title(title, loc="left")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, loc="upper left", ncol=3)
    ax.set_ylabel("score (axis starts at 0.45)")


# 1-2. Results per protocol --------------------------------------------------------------
q = [("A1\nglobal", "A1_global"), ("A2\nsliding", "A2_sliding"), ("A3\nSDTW", "A3_sdtw"),
     ("A7\nSDTW-cos", "A7_sdtw_cos"), ("A9\nSDTW-cos\n+s-norm", "A9_sdtw_cos_snorm")]
fig, ax = plt.subplots(figsize=(7.5, 3.8))
bars(ax, [a for a, _ in q], [M(b)["accuracy"] for _, b in q], [M(b)["roc_auc"] for _, b in q],
     f"qgroup protocol (unseen queries) - dev n = {M('A9_sdtw_cos_snorm')['n']:,}")
save(fig, "fig_results_qgroup.png")
p = [("A9p\nSDTW-cos+s-norm", "A9p_sdtw_cos_snorm_pair"), ("B1\nexemplar", "B1_exemplar_pair"),
     ("B2\nexemplar\n(same-source excl.)", "B2_exemplar_pair_exclsrc")]
fig, ax = plt.subplots(figsize=(6, 3.8))
bars(ax, [a for a, _ in p], [M(b)["accuracy"] for _, b in p], [M(b)["roc_auc"] for _, b in p],
     f"pair protocol (official-like) - dev n = {M('B2_exemplar_pair_exclsrc')['n']:,}")
save(fig, "fig_results_pair.png")

# 3. Ablations (ROC-AUC, qgroup) --------------------------------------------------------
abl = [("Spatial normalization", "A4_sdtw_raw", "A3_sdtw", "raw", "normalized"),
       ("Query idle-frame trim", "A5_sdtw_notrim", "A3_sdtw", "no trim", "trim"),
       ("Distance metric", "A3_sdtw", "A7_sdtw_cos", "Euclidean", "cosine"),
       ("Score norm. (Euclid)", "A3_sdtw", "A8_sdtw_snorm", "none", "s-norm"),
       ("Score norm. (cosine)", "A7_sdtw_cos", "A9_sdtw_cos_snorm", "none", "s-norm")]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for i, (lab, a, b, la, lb) in enumerate(abl):
    va, vb = M(a)["roc_auc"], M(b)["roc_auc"]
    ax.plot([va, vb], [i, i], color=GRID, lw=3, zorder=1)
    ax.scatter([va], [i], s=70, color=MUTED, zorder=2); ax.scatter([vb], [i], s=70, color=TEAL, zorder=3)
    ax.text(va - 0.002, i + 0.22, f"{la} {va:.3f}", ha="right", fontsize=9, color=MUTED)
    ax.text(vb + 0.002, i + 0.22, f"{lb} {vb:.3f}", ha="left", fontsize=9, color=INK)
ax.set_yticks(range(len(abl)), [a[0] for a in abl]); ax.set_ylim(len(abl) - 0.4, -0.6); ax.set_xlim(0.50, 0.60)
ax.set_xlabel("dev ROC-AUC (qgroup, n = 4,239)"); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title("Ablations: grey = without, teal = with the component", loc="left")
save(fig, "fig_ablation.png")

# 4. Learned vs best baseline -------------------------------------------------------------
rows = [("qgroup", "L1 learned matcher", "L1_match_q"), ("qgroup", "L3 MIL spotter", "L3_mil_q"),
        ("qgroup", "A9 best baseline", "A9_sdtw_cos_snorm"), ("pair", "L2 MIL spotter", "L2_mil_pair"),
        ("pair", "A9p baseline", "A9p_sdtw_cos_snorm_pair"), ("pair", "B2 exemplar", "B2_exemplar_pair_exclsrc")]
fig, axs = plt.subplots(1, 2, figsize=(8, 3.0), sharex=True)
for ax, proto in zip(axs, ("qgroup", "pair")):
    rr = [r for r in rows if r[0] == proto]
    vals = [M(r[2])["roc_auc"] for r in rr]
    cols = [MUTED if r[1].startswith("L") else TEAL for r in rr]
    ax.barh(range(len(rr)), vals, color=cols, height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(rr)), [r[1] for r in rr]); ax.invert_yaxis(); ax.set_xlim(0.45, 0.63)
    ax.axvline(0.5, color=MUTED, ls="--", lw=1); ax.set_title(f"{proto} protocol", loc="left")
    ax.set_xlabel("dev ROC-AUC (axis starts at 0.45)")
fig.suptitle("Learned models (grey) vs training-free methods (teal)", x=0.01, ha="left", fontweight="bold", color=INK)
fig.tight_layout()
save(fig, "fig_learned_vs_baseline.png")

# 5. Confusion matrix of A9 --------------------------------------------------------------
c = M("A9_sdtw_cos_snorm")["confusion"]
mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
fig, ax = plt.subplots(figsize=(3.8, 3.4))
ax.imshow(mat, cmap="Greens", vmin=0, vmax=mat.max() * 1.6)
for (i, j), v in np.ndenumerate(mat):
    nm = [["TN", "FP"], ["FN", "TP"]][i][j]
    ax.text(j, i, f"{nm}\n{v:,}", ha="center", va="center", fontsize=12, color=INK)
ax.set_xticks([0, 1], ["pred 0", "pred 1"]); ax.set_yticks([0, 1], ["true 0", "true 1"])
ax.set_title("A9 confusion matrix (qgroup dev)", loc="left"); ax.spines[:].set_visible(False)
save(fig, "fig_confusion_A9.png")

# 6. ROC curves from saved dev predictions -----------------------------------------------
def roc(y, s):
    o = np.argsort(-s); y = np.asarray(y)[o]
    tpr = np.r_[0, np.cumsum(y) / y.sum()]; fpr = np.r_[0, np.cumsum(1 - y) / (1 - y).sum()]
    return fpr, tpr
a9 = pd.read_csv(PRED / "A9_sdtw_cos_snorm_train_folds.csv"); a9 = a9[a9.fold == "dev"]
b2 = pd.read_csv(PRED / "B2_exemplar_pair_exclsrc_dev.csv")
fig, ax = plt.subplots(figsize=(4.2, 4))
for df, lab, col in [(a9, "A9 (qgroup)", TEAL), (b2, "B2 (pair)", SAFFRON)]:
    f, t = roc(df.is_present.to_numpy(), df.score.to_numpy())
    ax.plot(f, t, color=col, lw=2, label=f"{lab}  AUC {roc_auc(df.is_present, df.score.to_numpy()):.3f}")
ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1, label="chance  AUC 0.500")
ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate"); ax.legend(frameon=False, loc="lower right")
ax.set_title("ROC curves on dev folds", loc="left"); ax.set_aspect("equal")
save(fig, "fig_roc.png")

# 7. Hand detection rates (from feature_verification statistics, recomputed) ----------
def det_rates(kind):
    fs = sorted((ROOT / "data/processed/features/holistic_v1" / kind).glob("*.npz"))
    lh = [np.isfinite(np.load(f)["lh"][:, 0, 0]).mean() for f in fs]
    rh = [np.isfinite(np.load(f)["rh"][:, 0, 0]).mean() for f in fs]
    return np.mean(lh), np.mean(rh), len(fs)
ql, qr, nq = det_rates("query"); sl, sr, ns = det_rates("sentence")
fig, ax = plt.subplots(figsize=(5, 2.8))
x = np.arange(2); w = 0.36
for k, (vals, col, lab) in enumerate([((ql, sl), TEAL, "left hand"), ((qr, sr), SAFFRON, "right hand")]):
    bb = ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=col, label=lab)
    for b in bb:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.0%}", ha="center", fontsize=9)
ax.set_xticks(x, [f"query videos (n={nq:,})", f"sentence videos (n={ns:,})"]); ax.set_ylim(0, 1.08)
ax.set_ylabel("frames with hand detected"); ax.legend(frameon=False, ncol=2, loc="upper left")
ax.set_title("MediaPipe hand detection rate", loc="left")
save(fig, "fig_hand_detection.png")
(OUT / "hand_detection.json").write_text(json.dumps({"query_lh": ql, "query_rh": qr, "sent_lh": sl, "sent_rh": sr,
                                                     "n_query": nq, "n_sentence": ns}, indent=2))

# 8. Landmark skeleton of a real sentence frame (landmarks only, no pixels) ----------
POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (0, 11), (0, 12)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
sid = sorted((ROOT / "data/processed/features/holistic_v1/sentence").glob("*.npz"))[123].stem
h = load_holistic("sentence", sid, "holistic_v1")
t = int(np.argmax(np.isfinite(h.lh[:, 0, 0]) & np.isfinite(h.rh[:, 0, 0]) & (h.rh[:, 0, 1] < 0.75)))
fig, ax = plt.subplots(figsize=(4, 4))
P = h.pose[t, :, :2]
for a, b in POSE_EDGES:
    ax.plot(P[[a, b], 0], P[[a, b], 1], color=MUTED, lw=2)
ax.scatter(P[[0, 11, 12, 13, 14, 15, 16], 0], P[[0, 11, 12, 13, 14, 15, 16], 1], color=INDIGO, s=30, zorder=3,
           label="7 body points used")
for hand, col, lab in [(h.lh[t], TEAL, "left hand (21)"), (h.rh[t], SAFFRON, "right hand (21)")]:
    for a, b in HAND_EDGES:
        ax.plot(hand[[a, b], 0], hand[[a, b], 1], color=col, lw=1.2)
    ax.scatter(hand[:, 0], hand[:, 1], color=col, s=9, zorder=3, label=lab)
F = h.face[t, :, :2]; ax.scatter(F[:, 0], F[:, 1], color=GRID, s=6, label="face subset (stored, unused)")
ax.invert_yaxis(); ax.set_aspect("equal"); ax.axis("off")
ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=2)
ax.set_title(f"Real MediaPipe output, frame {t} of a sentence clip", loc="left", fontsize=10)
save(fig, "fig_landmarks.png")

# 9. SDTW illustration (synthetic, planted query) ----------------------------------------
rng = np.random.default_rng(3)
qs = np.cumsum(rng.normal(size=(14, 3)), 0)
tt = np.linspace(0, 13, 22); stretched = np.stack([np.interp(tt, np.arange(14), qs[:, d]) for d in range(3)], 1)
s = np.cumsum(rng.normal(size=(60, 3)), 0) * 0.8; s[25:47] = stretched + rng.normal(0, 0.15, stretched.shape)
D = dist_matrix(qs.astype(np.float32), s.astype(np.float32))
cost, st, en = subsequence_dtw(D)
# backtrack path for drawing (same recursion as matching.subsequence_dtw)
Tq, Ts = D.shape; C = np.full((Tq, Ts), np.inf); C[0] = D[0]; bp = np.zeros((Tq, Ts), int)
for i in range(1, Tq):
    for j in range(1, Ts):
        cands = [C[i - 1, j - 1] + D[i, j], C[i - 1, j - 2] + 0.5 * (D[i, j - 1] + D[i, j]) if j >= 2 else np.inf,
                 C[i - 2, j - 1] + D[i - 1, j] + D[i, j] if i >= 2 else np.inf]
        bp[i, j] = int(np.argmin(cands)); C[i, j] = min(cands)
i, j = Tq - 1, int(np.argmin(C[-1])); path = [(i, j)]
while i > 0:
    k = bp[i, j]; i, j = (i - 1, j - 1) if k == 0 else ((i - 1, j - 2) if k == 1 else (i - 2, j - 1)); path.append((i, j))
path = np.array(path[::-1])
fig, ax = plt.subplots(figsize=(7.5, 2.6))
ax.imshow(D, cmap="Greys", aspect="auto")
ax.plot(path[:, 1], path[:, 0], color=SAFFRON, lw=2.5, label="best warping path")
ax.axvspan(st - 0.5, en + 0.5, color=TEAL, alpha=0.12, label=f"matched interval: frames {st}-{en}")
ax.set_xlabel("sentence frame j (60 frames)"); ax.set_ylabel("query frame i (14)")
ax.set_title("Subsequence DTW: free start and free end on the sentence axis (synthetic example)", loc="left")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=9)
save(fig, "fig_sdtw.png")

# 10. Feature vector layout ----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 1.3))
segs = [("body 14\n7 pts x (x,y)", 14, INDIGO), ("left-hand shape 42\n21 pts x (x,y)", 42, TEAL),
        ("right-hand shape 42\n21 pts x (x,y)", 42, SAFFRON), ("", 2, MUTED)]
x0 = 0
for lab, n, col in segs:
    ax.barh(0, n, left=x0, color=col, edgecolor="white", linewidth=2, height=0.6)
    if lab:
        ax.text(x0 + n / 2, 0, lab, ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    x0 += n
ax.annotate("2 hand-\nvisible flags", (99, 0.3), (104, 0.35), fontsize=8.5, color=MUTED, va="center")
ax.set_xlim(0, 112); ax.axis("off"); ax.set_title("Per-frame feature vector: 100 numbers", loc="left")
save(fig, "fig_feature_vector.png")

# 11. Evaluation protocols -----------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(8, 2.4))
for ax, (title, desc, col) in zip(axs, [("qgroup", "split by query_id:\nevery dev query is unseen in fit", TEAL),
                                         ("pair", "split by (sentence, query) pair:\nvideos recur, pairings are new", SAFFRON)]):
    ax.barh(0, 70, color=MUTED, height=0.5); ax.barh(0, 10, left=70, color=INDIGO, height=0.5)
    ax.barh(0, 20, left=80, color=col, height=0.5)
    for x, t_ in [(35, "fit 70%"), (75, "sel 10%"), (90, "dev 20%")]:
        ax.text(x, 0, t_, ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    ax.text(0, -0.55, desc, fontsize=9, color=INK, va="top"); ax.set_title(title, loc="left")
    ax.set_xlim(0, 100); ax.set_ylim(-1.3, 0.5); ax.axis("off")
save(fig, "fig_protocols.png")

# 12. Domain-gap montage (real frames, positive pair) -------------------------------------
try:
    import cv2
    idx = video_index()
    tr = pd.read_csv(ROOT / "data/raw/train/train_dataset_final.csv")
    r = tr[tr.is_present == 1].sample(1, random_state=1).iloc[0]
    rows_ = []
    for kind, v, n in [("query", r.query_id, 6), ("sentence", r.sentence_id, 6)]:
        cap = cv2.VideoCapture(str(idx[(kind, v)])); N = int(cap.get(7)); fr = []
        for tt_ in np.linspace(0, N - 1, n).astype(int):
            cap.set(1, tt_); ok, f = cap.read(); fr.append(cv2.cvtColor(cv2.resize(f, (160, 160)), cv2.COLOR_BGR2RGB))
        rows_.append(np.hstack(fr))
    fig, axs = plt.subplots(2, 1, figsize=(7.5, 2.9))
    for ax, im, lab in zip(axs, rows_, ["query video (isolated dictionary-style sign)",
                                        "sentence video (continuous news signing) - labelled positive"]):
        ax.imshow(im); ax.axis("off"); ax.set_title(lab, loc="left", fontsize=10)
    fig.text(0.01, -0.02, "Frames: WSLP 2026 dataset (Exploration-Lab, CC BY-NC-ND 4.0), shown for academic illustration.",
             fontsize=7.5, color=MUTED)
    save(fig, "fig_domain_gap.png")
except Exception as e:  # pragma: no cover
    print("montage skipped:", e)

# 13-14. Final system: same-subset comparison and weight selection --------------------------
F = json.loads((EXP / "F1_final_system" / "metrics.json").read_text())
cmpd = F["dev_eligible_comparison"]
lab = [("A9p\nalone", cmpd["A9p_alone"]), ("exemplar B3\nalone", cmpd["exemplar_alone"]),
       (f"ensemble\nw = {F['w_ex_selected']}", F["dev_eligible_selected"])]
fig, ax = plt.subplots(figsize=(6, 3.8))
bars(ax, [l for l, _ in lab], [d["accuracy"] for _, d in lab], [d["roc_auc"] for _, d in lab],
     f"Same exemplar-eligible pair-dev subset (n = {F['dev_eligible_n']:,})")
ax.set_ylim(0.45, 0.66)
save(fig, "fig_final_comparison.png")
ws = sorted(float(k) for k in F["selection_table_sel"])
fig, ax = plt.subplots(figsize=(6, 3.4))
sel_auc = [F["selection_table_sel"][str(w) if str(w) in F["selection_table_sel"] else f"{w}"]["sel_auc"] for w in ws]
dev_auc = [cmpd[f"fused_w{w}"]["roc_auc"] for w in ws]
ax.plot(ws, sel_auc, "-o", color=TEAL, lw=2, label="sel fold (used for selection)")
ax.plot(ws, dev_auc, "--o", color=MUTED, lw=1.5, label="dev fold (reported only, not used)")
ax.axvline(F["w_ex_selected"], color=SAFFRON, lw=1.5); ax.text(F["w_ex_selected"] + 0.02, min(sel_auc + dev_auc), "selected", color=SAFFRON, fontsize=9)
ax.set_xticks(ws, ["0\nA9p only", "0.25", "0.5", "0.75", "1\nexemplar only"]); ax.set_xlabel("exemplar weight w")
ax.set_ylabel("ROC-AUC (eligible pairs)"); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left"); ax.set_title("Fusion weight chosen on sel only", loc="left")
save(fig, "fig_weight_selection.png")
