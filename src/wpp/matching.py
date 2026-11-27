
from __future__ import annotations

import numpy as np


class Standardizer:


    def __init__(self, mean: np.ndarray, std: np.ndarray, weights: np.ndarray | None = None):
        self.mean, self.std = mean.astype(np.float32), np.maximum(std, 1e-3).astype(np.float32)
        self.w = np.ones_like(self.mean) if weights is None else weights.astype(np.float32)

    @classmethod
    def fit(cls, arrays: list[np.ndarray], weights=None) -> "Standardizer":
        x = np.concatenate(arrays, 0)
        return cls(x.mean(0), x.std(0), weights)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std * np.sqrt(self.w)


def dist_matrix(q: np.ndarray, s: np.ndarray, metric: str = "euclid") -> np.ndarray:
    """(Tq, Ts) frame distance matrix."""
    if metric == "cosine":
        qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-6)
        sn = s / (np.linalg.norm(s, axis=1, keepdims=True) + 1e-6)
        return 1.0 - qn @ sn.T
    d2 = (q * q).sum(1)[:, None] + (s * s).sum(1)[None, :] - 2 * q @ s.T
    return np.sqrt(np.maximum(d2, 0) / q.shape[1])


def subsequence_dtw(D: np.ndarray) -> tuple[float, int, int]:

    Tq, Ts = D.shape
    INF = np.float32(1e9)
    C = np.full((Tq, Ts), INF, np.float32)
    S = np.zeros((Tq, Ts), np.int32)       # start column of the best path
    C[0] = D[0]
    S[0] = np.arange(Ts)
    for i in range(1, Tq):
        cand = [np.full(Ts, INF, np.float32) for _ in range(3)]
        st = [np.zeros(Ts, np.int32) for _ in range(3)]
        # (1,1)
        cand[0][1:] = C[i - 1, :-1] + D[i, 1:]
        st[0][1:] = S[i - 1, :-1]
        # (1,2): one query row over two sentence cols
        if Ts > 2:
            cand[1][2:] = C[i - 1, :-2] + 0.5 * (D[i, 1:-1] + D[i, 2:])
            st[1][2:] = S[i - 1, :-2]
        # (2,1): two query rows over one sentence col
        if i >= 2:
            cand[2][1:] = C[i - 2, :-1] + D[i - 1, 1:] + D[i, 1:]
            st[2][1:] = S[i - 2, :-1]
        c = np.stack(cand)
        k = c.argmin(0)
        C[i] = np.take_along_axis(c, k[None], 0)[0]
        S[i] = np.take_along_axis(np.stack(st), k[None], 0)[0]
    end = int(C[-1].argmin())
    cost = float(C[-1, end])
    if cost >= INF / 2:  # sentence too short for slope constraint: fall back to free DTW-like min
        return float(D.min(1).mean()), 0, Ts - 1
    return cost / Tq, int(S[-1, end]), end


def _resample(x: np.ndarray, L: int) -> np.ndarray:
    T = len(x)
    if T == L:
        return x
    t = np.linspace(0, T - 1, L)
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (t - lo)[:, None]
    return x[lo] * (1 - w) + x[hi] * w


def sliding_window(q: np.ndarray, s: np.ndarray, scales=(0.75, 1.0, 1.33), metric="euclid"
                   ) -> tuple[float, int, int]:

    best = (np.inf, 0, len(s) - 1)
    for sc in scales:
        L = max(2, min(len(s), int(round(len(q) * sc))))
        qr = _resample(q, L)
        D = dist_matrix(qr, s, metric)               # (L, Ts)
        n = len(s) - L + 1
        idx = np.arange(L)[:, None] + np.arange(n)[None, :]
        cost = D[np.arange(L)[:, None], idx].mean(0)
        j = int(cost.argmin())
        if cost[j] < best[0]:
            best = (float(cost[j]), j, j + L - 1)
    return best


def match(q: np.ndarray, s: np.ndarray, method: str = "sdtw", metric: str = "euclid"):
    if method == "sdtw":
        return subsequence_dtw(dist_matrix(q, s, metric))
    if method == "sliding":
        return sliding_window(q, s, metric=metric)
    if method == "global":  # pooled-mean reference (no temporal localization)
        return float(dist_matrix(q.mean(0, keepdims=True), s.mean(0, keepdims=True), metric)[0, 0]), 0, len(s) - 1
    raise ValueError(method)
