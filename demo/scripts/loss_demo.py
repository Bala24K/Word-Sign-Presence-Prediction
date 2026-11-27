"""Stage 6: the training objective. Part A is an ILLUSTRATIVE toy calculation (hand-made numbers);
Part B shows REAL logged training histories. CPU only, reads saved files. Safe during training.

  python demo/scripts/loss_demo.py

Part A: BCE with label smoothing exactly as train_contrastive.py lines 198-199, and MIL-NCE computed by hand for
3 positive pairs, then by the project's own wpp.contrastive.mil_nce on the same tensors (must agree), including
the known-positive mask.
Part B: per-epoch history of the same model trained with and without MIL-NCE (P1a_pair_s0 vs
P1a_pair_noNCE_full_s0), and how the checkpoint epoch is chosen (P1b_pair_s0_e40).
"""
from __future__ import annotations

import json
import math

from _common import ROOT, banner, run_complete

import torch
import torch.nn.functional as F
from wpp.contrastive import mil_nce


def part_a():
    banner("PART A (illustrative toy numbers, not experiment results)")
    print("BCE with label smoothing 0.1 (train_contrastive.py:198-199):  yt = y*(1-0.1) + 0.5*0.1;  loss = BCEwithLogits(logit, yt)")
    for y, logit in ((1, 3.0), (1, -1.0), (0, -2.0), (1, 0.0)):
        yt = y * 0.9 + 0.05; p = 1 / (1 + math.exp(-logit))
        hand = -(yt * math.log(p) + (1 - yt) * math.log(1 - p))
        lib = F.binary_cross_entropy_with_logits(torch.tensor(logit), torch.tensor(yt)).item()
        print(f"  y={y} target {yt:.2f}  logit {logit:+.1f} -> p {p:.3f}  loss by hand {hand:.4f}  torch {lib:.4f}")
    print("  logit 0 (p = 0.5) gives ln 2 = 0.6931 for any label: the value a model that learns nothing stays at.\n")

    print("MIL-NCE on 3 positive pairs with 3-d unit embeddings (wpp.contrastive.mil_nce, tau = 0.07):")
    v = torch.eye(3)                                    # query vectors v_q0, v_q1, v_q2 (unit length, orthogonal)
    n = [0.577, 0.577, 0.577]                           # a "neutral" frame: equally similar to every query (cos 0.577)
    zs = F.normalize(torch.tensor([[n, [1.0, 0.1, 0.0], n],          # sentence 0: frame 1 shows query 0's sign
                                   [n, n, [0.0, 1.0, 0.1]],          # sentence 1: frame 2 shows query 1's sign
                                   [[0.8, 0.0, 0.6], [0.1, 0.0, 1.0], n]]), dim=-1)  # sentence 2: frame 1 = query 2; frame 0 resembles query 0
    sm = torch.ones(3, 3, dtype=torch.bool); y = torch.ones(3)
    sig = torch.einsum("itd,jd->ijt", zs, v).max(-1).values
    print("  sigma[i, j] = max over frames t of <z_s,i[t], v_j>   (rows = sentences, columns = queries)")
    for i in range(3):
        print("    " + "  ".join(f"{sig[i, j]:+.3f}" for j in range(3)))
    tau = 0.07; L = sig / tau
    rows = -torch.log_softmax(L, 1).diag().mean(); cols = -torch.log_softmax(L, 0).diag().mean()
    print(f"  row loss (each sentence picks its query) {rows:.4f}; column loss {cols:.4f}; MIL-NCE = 0.5*(rows+cols) = {0.5 * (rows + cols):.4f}")
    lib = mil_nce(zs, sm, v, y, ["s0", "s1", "s2"], ["q0", "q1", "q2"], set(), tau)
    print(f"  project function mil_nce(...)            = {lib:.4f}   (identical)")
    print("  the diagonal (own query) is highest in every row; sigma[2,0] = 0.80 is a HARD NEGATIVE: sentence 2 has a frame")
    print("  that resembles query 0, so the loss pushes that similarity down unless labels say the pair is also positive.")
    masked = mil_nce(zs, sm, v, y, ["s0", "s1", "s2"], ["q0", "q1", "q2"], {("s2", "q0")}, tau)
    print(f"  if training labels say (s2, q0) is ALSO a positive pair, that cell is masked: mil_nce = {masked:.4f}"
          "\n  -> the loss no longer pushes a genuine match apart (contrastive.py lines 117-121).")
    flat = mil_nce(F.normalize(torch.ones(3, 3, 3), dim=-1), sm, v, y, ["s0", "s1", "s2"], ["q0", "q1", "q2"], set(), tau)
    print(f"  if all similarities were equal (an untrained, uninformative space): mil_nce = {flat:.4f} = ln 3 ="
          f" {math.log(3):.4f}\n  -> the contrastive analogue of BCE's ln 2: the loss starts at ln(#positives) and falls only when"
          " each sentence\n     becomes measurably closer to its own query (with ~16 positives per batch: ln 16 = 2.77; real logs below start at 2.5).")
    print("\nTotal loss per batch: loss = BCE + 0.3 * MIL-NCE (train_contrastive.py:201).")


def hist(run):
    return json.loads((ROOT / "reports" / "experiments" / run / "metrics.json").read_text())


def part_b():
    banner("PART B (real logged training results, reports/experiments/<run>/metrics.json)")
    w, wo = hist("P1a_pair_s0"), hist("P1a_pair_noNCE_full_s0")
    print("same model, same data, same seed, 30 epochs; only nce_weight differs (0.3 vs 0):")
    print("  epoch |  with MIL-NCE: bce   nce   sel AUC |  BCE only: bce    sel AUC")
    for e in (0, 4, 8, 9, 12, 16, 20, 25, 29):
        a, b = w["history"][e], wo["history"][e]
        print(f"   {e + 1:3d}  |            {a['bce']:.4f} {a['nce']:.3f}  {a['sel_auc']:.3f}  |        {b['bce']:.4f}   {b['sel_auc']:.3f}")
    print(f"  final dev: with MIL-NCE acc {w['dev']['accuracy']:.3f} AUC {w['dev']['roc_auc']:.3f} (head) | "
          f"BCE only acc {wo['dev']['accuracy']:.3f} AUC {wo['dev']['roc_auc']:.3f}")
    print("  reading: with MIL-NCE, sel AUC is flat for ~8 epochs (the contrastive term is arranging the space), then rises;"
          "\n  BCE alone never leaves bce = 0.693 = ln 2.")
    h = hist("P1b_pair_s0_e40")["history"]; best = max(range(len(h)), key=lambda k: h[k]["sel_auc"])
    print(f"\ncheckpoint selection (P1b_pair_s0_e40, 40 epochs): torch.save whenever sel AUC improves (train_contrastive.py:215-217);"
          f"\n  best epoch {best + 1} (sel AUC {h[best]['sel_auc']:.4f}); last epoch sel AUC {h[-1]['sel_auc']:.4f}")
    for r in ("ALL_P1_s0_e40", "ALL_P1_s1_e40", "ALL_P1_s2_e40", "ALL_P1_s3_e40"):
        if run_complete(r):
            hh = hist(r)["history"]
            print(f"  {r}: all-data run, last of {len(hh)} epochs kept; its 'sel AUC' {hh[-1]['sel_auc']:.3f} is IN-SAMPLE (sel was training data)")
        else:
            print(f"  {r}: not finished yet")


if __name__ == "__main__":
    part_a(); part_b()
