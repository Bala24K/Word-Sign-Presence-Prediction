"""Step 4: summary table, paired comparisons (query-clustered bootstrap) and plots.

Reference for every comparison: B_orig (the current pipeline, re-extracted fresh in this experiment, so every variant
shares the same extraction procedure). B_cache (the cached landmarks the system was evaluated on) is reported too.
Bootstrap resamples QUERIES (60), not pairs, because pairs of one query are correlated. 2,000 resamples, seed 0.

  python experiments/query_preprocessing/analyse.py
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import REP, SCORE_VARIANTS  # noqa: E402
from wpp.metrics import binary_metrics, roc_auc  # noqa: E402

REF = "B_orig"
LABEL = {"B_cache": "B cache (reference)", "B_orig": "B current (fresh)", "A_notrim": "A no idle trim",
         "R_reenc": "R re-encode (control)", "C_crop": "C upper-body crop", "D_mirror": "D mirror",
         "E_slow": "E slow 0.75x", "F_fast": "F fast 1.25x"}


def qboot(df_a, df_b, n=2000, seed=0):
    qs = df_a.query_id.unique(); rng = np.random.default_rng(seed)
    ga = {q: g for q, g in df_a.groupby("query_id")}; gb = {q: g for q, g in df_b.groupby("query_id")}
    da, dc = [], []
    for _ in range(n):
        s = rng.choice(qs, len(qs), replace=True)
        A = pd.concat([ga[q] for q in s]); B = pd.concat([gb[q] for q in s])
        y = A.is_present.to_numpy()
        da.append(roc_auc(y, A.fused.to_numpy()) - roc_auc(y, B.fused.to_numpy()))
        dc.append((A.pred.to_numpy() == y).mean() - (B.pred.to_numpy() == y).mean())
    return [round(float(x), 4) for x in np.percentile(da, [2.5, 97.5])], [round(float(x), 4) for x in np.percentile(dc, [2.5, 97.5])]


def main():
    R = pd.read_csv(REP / "raw_pair_scores.csv", dtype={"sentence_id": str, "query_id": str})
    X = pd.read_csv(REP / "raw_extraction.csv"); F = pd.read_csv(REP / "raw_features.csv")
    sanity = json.loads((REP / "scoring_sanity.json").read_text())
    ref = R[R.variant == REF].reset_index(drop=True)
    rows = []
    for v in SCORE_VARIANTS:
        d = R[R.variant == v].reset_index(drop=True)
        assert (d[["sentence_id", "query_id"]].values == ref[["sentence_id", "query_id"]].values).all()
        y = d.is_present.to_numpy(); bm = binary_metrics(y, d.pred.to_numpy(), d.fused.to_numpy())
        ex = X[X.variant == ("B_orig" if v in ("A_notrim", "B_cache") else v)]
        fe = F[F.variant == v]
        r = {"variant": v, "label": LABEL[v], "n_videos": int(fe.shape[0]),
             "extract_ok": int((ex.status == "ok").sum()) if v != "B_cache" else "cached", "n_pairs": len(d),
             "accuracy": round(bm["accuracy"], 4), "macro_f1": round(bm["macro_f1"], 4), "auc": round(bm["roc_auc"], 4),
             "pred_pos_rate": round(float(d.pred.mean()), 4),
             "flips_vs_B_orig": int((d.pred != ref.pred).sum()),
             "mean_abs_fused_shift": round(float((d.fused - ref.fused).abs().mean()), 4),
             "mean_p1z_shift": round(float((d.p1 - ref.p1).mean()), 4),
             "mean_abs_p1z_shift": round(float((d.p1 - ref.p1).abs().mean()), 4),
             "used_any_hand_rate": round(float(fe.used_any_hand_rate.mean()), 4),
             "T_features_mean": round(float(fe.T_features.mean()), 1),
             "feature_ms_per_video": round(1000 * float(fe.feature_sec.mean()), 2),
             "inference_s_622pairs_4models": sanity["inference_sec_per_variant_4_models"][v]}
        if v != "B_cache":
            r.update({"all_frames_pose_rate": round(float(ex.pose_rate.mean()), 4), "all_frames_lh_rate": round(float(ex.lh_rate.mean()), 4),
                      "all_frames_rh_rate": round(float(ex.rh_rate.mean()), 4), "all_frames_any_hand_rate": round(float(ex.any_hand_rate.mean()), 4),
                      "transform_s_per_video": round(float(ex.transform_sec.mean()), 3), "extract_s_per_video": round(float(ex.extract_sec.mean()), 3),
                      "extract_s_total": round(float(ex.extract_sec.sum()), 1), "video_kb_mean": round(float(ex.file_bytes.mean()) / 1024, 1),
                      "landmark_kb_mean": round(float(ex.landmark_bytes.mean()) / 1024, 1), "frames_mean": round(float(ex.n_frames.mean()), 1),
                      "fps_mean": round(float(ex.fps.mean()), 2), "duration_s_mean": round(float(ex.duration_s.mean()), 3),
                      "T_sampled_mean": round(float(ex.T_sampled.mean()), 1)})
        if v != REF:
            ci_auc, ci_acc = qboot(d, ref)
            r.update({"d_auc_vs_B_orig": round(bm["roc_auc"] - roc_auc(y, ref.fused.to_numpy()), 4), "ci_auc": ci_auc,
                      "d_acc_vs_B_orig": round(bm["accuracy"] - float((ref.pred == y).mean()), 4), "ci_acc": ci_acc})
        rows.append(r)
    Sm = pd.DataFrame(rows); Sm.to_csv(REP / "summary.csv", index=False)
    (REP / "summary.json").write_text(Sm.to_json(orient="records", indent=2))
    print(Sm[["variant", "accuracy", "macro_f1", "auc", "flips_vs_B_orig", "mean_abs_fused_shift", "used_any_hand_rate",
              "d_auc_vs_B_orig", "ci_auc", "d_acc_vs_B_orig", "ci_acc"]].to_string())

    # ---- plots ---------------------------------------------------------------------------------------------
    vs = [v for v in SCORE_VARIANTS if v != "B_cache"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(len(vs)); w = 0.27
    for k, (col, c, nm) in enumerate((("all_frames_lh_rate", "#0a8a7b", "left hand"), ("all_frames_rh_rate", "#c7682a", "right hand"),
                                      ("all_frames_any_hand_rate", "#3b4a6b", "any hand"))):
        ax[0].bar(x + (k - 1) * w, Sm.set_index("variant").loc[vs, col], w, color=c, label=nm)
    ax[0].set_xticks(x, [LABEL[v].split(" (")[0] for v in vs], rotation=35, ha="right", fontsize=8)
    ax[0].set_ylabel("share of sampled frames"); ax[0].set_title("a) MediaPipe hand detection (all frames)", loc="left", fontsize=10)
    ax[0].legend(fontsize=8, frameon=False); ax[0].set_ylim(0, 0.6)
    vv = [v for v in SCORE_VARIANTS if v != REF]
    d_auc = Sm.set_index("variant").loc[vv, "d_auc_vs_B_orig"].to_numpy()
    ci = np.array(Sm.set_index("variant").loc[vv, "ci_auc"].tolist())
    ax[1].errorbar(d_auc, np.arange(len(vv)), xerr=[d_auc - ci[:, 0], ci[:, 1] - d_auc], fmt="o", color="#3b4a6b", capsize=3)
    ax[1].axvline(0, color="#999", lw=0.8); ax[1].set_yticks(np.arange(len(vv)), [LABEL[v] for v in vv], fontsize=8)
    ax[1].invert_yaxis(); ax[1].set_xlabel("AUC difference vs B current (95% CI, query bootstrap)")
    ax[1].set_title("b) Prediction quality (fixed system, 622 dev pairs)", loc="left", fontsize=10)
    shifts = [(R[R.variant == v].fused.to_numpy() - ref.fused.to_numpy()) for v in vv]
    ax[2].boxplot(shifts, orientation="horizontal", tick_labels=[LABEL[v] for v in vv], showfliers=True, flierprops=dict(markersize=2))
    ax[2].axvline(0, color="#999", lw=0.8); ax[2].invert_yaxis(); ax[2].tick_params(axis="y", labelsize=8)
    ax[2].set_xlabel("fused score minus B current (threshold 0.478)")
    ax[2].set_title("c) Matching-score change per pair", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(REP / "fig_results.png", dpi=140, facecolor="white"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    cost = Sm[Sm.variant != "B_cache"].set_index("variant")
    ax.barh([LABEL[v] for v in cost.index], cost.transform_s_per_video, color="#c7682a", label="write transformed video")
    ax.barh([LABEL[v] for v in cost.index], cost.extract_s_per_video, left=cost.transform_s_per_video, color="#3b4a6b", label="MediaPipe extraction")
    ax.invert_yaxis(); ax.set_xlabel("seconds per query video (CPU, 6 parallel workers)"); ax.legend(fontsize=8, frameon=False)
    ax.set_title("Processing cost per video", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(REP / "fig_cost.png", dpi=140, facecolor="white"); plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
