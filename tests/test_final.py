"""Tests for score fusion, fallback policy, exemplar selection and submission validation.
Run: python -m pytest tests -q   (or python tests/test_final.py)"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wpp.ensemble import ECDF, FinalPolicy, fuse  # noqa: E402
from wpp.exemplar import select_exemplars  # noqa: E402
from wpp.submission import validate_submission  # noqa: E402


def test_ecdf_monotone_and_bounded():
    e = ECDF(np.array([3.0, 1.0, 2.0, np.nan]))
    x = np.array([-10, 1, 1.5, 2, 3, 10])
    p = e(x)
    assert np.all(np.diff(p) >= 0) and p.min() == 0 and p.max() == 1
    assert abs(e(2.0) - 2 / 3) < 1e-12


def test_fuse_weights():
    a, b = np.array([0.2, 0.8]), np.array([1.0, 0.0])
    assert np.allclose(fuse(a, b, 0.0), a) and np.allclose(fuse(a, b, 1.0), b)
    assert np.allclose(fuse(a, b, 0.5), [0.6, 0.4])
    try:
        fuse(a, b, 1.5); assert False
    except ValueError:
        pass


def _policy(w=0.5):
    return FinalPolicy(a9_threshold=0.0, w_ex=w, fused_threshold=0.5,
                       ref_a9=np.linspace(-1, 1, 101), ref_ex=np.linspace(-1, 1, 101))


def test_policy_fallback_when_no_positive_exemplar():
    pol = _policy()
    fused, pred, method = pol.apply(a9_score=[0.3, -0.3, 0.9], ex_score=[-0.9, 0.9, np.nan], n_pos_ex=[0, 0, 3])
    assert list(method) == ["A9_fallback", "A9_fallback", "A9_fallback"]  # 3rd: NaN exemplar score -> fallback
    assert list(pred) == [1, 0, 1]                                         # decided by A9 threshold 0.0
    assert np.isnan(fused).all()


def test_policy_ensemble_when_eligible():
    pol = _policy()
    fused, pred, method = pol.apply(a9_score=[0.8, -0.8], ex_score=[0.8, -0.8], n_pos_ex=[2, 5])
    assert list(method) == ["ensemble", "ensemble"] and list(pred) == [1, 0]
    assert fused[0] > 0.5 > fused[1]


def test_policy_refuses_missing_a9_score():
    try:
        _policy().apply([np.nan], [0.1], [1]); assert False
    except ValueError:
        pass


def test_policy_roundtrip():
    pol = _policy(0.75)
    pol2 = FinalPolicy.from_dict(pol.to_dict())
    args = ([0.1, -0.2, 0.5], [0.3, 0.0, -0.4], [1, 0, 2])
    assert all(np.array_equal(np.nan_to_num(x), np.nan_to_num(y)) for x, y in zip(pol.apply(*args)[:2], pol2.apply(*args)[:2]))


def test_exemplar_selection_excludes_target_and_source_and_is_deterministic():
    pos = defaultdict(list, {"q": ["vidA_clip_1", "vidA_clip_2", "vidB_clip_1"] + [f"v{i}_clip_0" for i in range(20)]})
    neg = defaultdict(list, {"q": ["vidC_clip_1"]})
    P, N = select_exemplars("vidA_clip_1", "q", pos, neg, max_ex=8, seed=0, excl_src=True)
    assert "vidA_clip_1" not in P and "vidA_clip_2" not in P and len(P) == 8 and N == ["vidC_clip_1"]
    assert (P, N) == select_exemplars("vidA_clip_1", "q", pos, neg, max_ex=8, seed=0, excl_src=True)
    P2, _ = select_exemplars("vidA_clip_1", "q", pos, neg, max_ex=8, seed=0, excl_src=False)
    assert "vidA_clip_1" not in P2
    assert select_exemplars("x_clip_1", "unseen", pos, neg, 8, 0, True) == ([], [])


def test_submission_validation_duplicate_rows_and_join_expansion():
    orig = pd.DataFrame({"sentence_id": ["s1", "s2", "s2", "s3"], "query_id": ["a", "b", "b", "c"]})
    good = orig.assign(is_present=[0, 1, 1, 0])
    assert validate_submission(good, orig) == []
    # a naive merge of predictions on a duplicated key expands rows: must be caught
    preds = good.copy()
    expanded = orig.merge(preds, on=["sentence_id", "query_id"], how="left")
    assert len(expanded) == 6 and validate_submission(expanded, orig)
    assert validate_submission(good.assign(is_present=[0, 1, np.nan, 0]), orig)
    assert validate_submission(good.assign(is_present=[0, 2, 1, 0]), orig)
    assert validate_submission(good.iloc[[1, 0, 2, 3]].reset_index(drop=True), orig)
    assert validate_submission(good.assign(extra=1), orig)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
