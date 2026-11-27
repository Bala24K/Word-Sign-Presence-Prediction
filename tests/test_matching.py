"""Unit tests for alignment and metrics. Run: python -m pytest tests -q  (or python tests/test_matching.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wpp.matching import dist_matrix, sliding_window, subsequence_dtw  # noqa: E402
from wpp.metrics import best_threshold, binary_metrics, roc_auc  # noqa: E402

rng = np.random.default_rng(0)


def _embed(stretch=1.0):
    q = rng.normal(size=(20, 8)).astype(np.float32)
    t = np.linspace(0, 19, int(20 * stretch))
    qs = np.stack([np.interp(t, np.arange(20), q[:, d]) for d in range(8)], 1)
    s = rng.normal(size=(100, 8)).astype(np.float32)
    s[40:40 + len(qs)] = qs
    return q, s, 40, 40 + len(qs) - 1


def test_sdtw_finds_planted_query_and_interval():
    for st in (0.7, 1.0, 1.6):
        q, s, a, b = _embed(st)
        cost, start, end = subsequence_dtw(dist_matrix(q, s))
        assert abs(start - a) <= 2 and abs(end - b) <= 2, (st, start, end, a, b)
        neg = rng.normal(size=(100, 8)).astype(np.float32)
        assert cost < subsequence_dtw(dist_matrix(q, neg))[0]


def test_sdtw_exact_match_zero_cost():
    q, s, a, b = _embed(1.0)
    assert subsequence_dtw(dist_matrix(q, s))[0] < 1e-3


def test_sdtw_short_sentence_no_nan():
    q = rng.normal(size=(30, 4)).astype(np.float32)
    s = rng.normal(size=(5, 4)).astype(np.float32)
    c, _, _ = subsequence_dtw(dist_matrix(q, s))
    assert np.isfinite(c)


def test_sliding_window_locates():
    q, s, a, b = _embed(1.0)
    c, st, en = sliding_window(q, s)
    assert abs(st - a) <= 1 and c < 1e-3


def test_metrics():
    y = np.array([0, 0, 1, 1]); s = np.array([0.1, 0.4, 0.35, 0.8])
    assert abs(roc_auc(y, s) - 0.75) < 1e-9
    thr = best_threshold(y, s)
    m = binary_metrics(y, s >= thr, s)
    assert m["accuracy"] == 0.75 and m["confusion"]["tp"] + m["confusion"]["fn"] == 2


def test_gpu_sdtw_matches_numpy():
    try:
        import torch
        from wpp.matching_torch import sdtw_pairs
    except ImportError:
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Q = [rng.normal(size=(int(rng.integers(10, 40)), 6)).astype(np.float32) for _ in range(40)]
    S = [rng.normal(size=(int(rng.integers(40, 120)), 6)).astype(np.float32) for _ in range(40)]
    c, a, e = sdtw_pairs(Q, S, device=dev)
    for i in range(40):
        rc, ra, re_ = subsequence_dtw(dist_matrix(Q[i], S[i]))
        assert abs(rc - c[i]) < 1e-4 and ra == a[i] and re_ == e[i]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
