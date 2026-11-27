
from __future__ import annotations

import numpy as np


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    if y.all() or (~y).all():
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = np.asarray(s)[order]
    # average ranks for ties
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    npos, nneg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    if not y.any():
        return float("nan")
    o = np.argsort(-np.asarray(s), kind="mergesort")
    yt = y[o]
    prec = np.cumsum(yt) / np.arange(1, len(yt) + 1)
    return float(prec[yt].mean())


def binary_metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray | None = None) -> dict:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    p0 = tn / (tn + fn) if tn + fn else 0.0
    r0 = tn / (tn + fp) if tn + fp else 0.0
    f10 = 2 * p0 * r0 / (p0 + r0) if p0 + r0 else 0.0
    out = {"n": len(y), "pos_rate": float(y.mean()), "accuracy": (tp + tn) / len(y),
           "precision": p, "recall": r, "f1": f1, "macro_f1": (f1 + f10) / 2,
           "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn}}
    if score is not None:
        out["roc_auc"] = roc_auc(y, score)
        out["pr_auc"] = average_precision(y, score)
    return out


def best_threshold(y: np.ndarray, score: np.ndarray, objective: str = "accuracy") -> float:
   
    s = np.asarray(score); y = np.asarray(y).astype(int)
    o = np.argsort(-s); ss, yy = s[o], y[o]
    tp = np.cumsum(yy); fp = np.cumsum(1 - yy)
    P, N = yy.sum(), len(yy) - yy.sum()
    if objective == "f1":
        val = 2 * tp / (tp + fp + P)
    else:
        val = (tp + (N - fp)) / len(yy)
    # only cut between distinct values
    valid = np.r_[ss[1:] != ss[:-1], True]
    k = int(np.argmax(np.where(valid, val, -1)))
    return float((ss[k] + ss[k + 1]) / 2) if k + 1 < len(ss) else float(ss[k] - 1e-6)
