"""Tests for the 5-fold rotation of the pair protocol (src/wpp/splits.py).
Run: python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wpp.splits import CV_PROTOCOLS, assign_folds  # noqa: E402


def _toy(n=4000):
    r = np.random.default_rng(0)
    return pd.DataFrame({"sentence_id": [f"s{i}_clip_{r.integers(9)}" for i in range(n)],
                         "query_id": [f"q{r.integers(300)}" for _ in range(n)]})


def test_cv0_equals_pair():
    df = _toy()
    assert (assign_folds(df, "pair_cv0") == assign_folds(df, "pair")).all()


def test_every_pair_in_dev_exactly_once_and_folds_disjoint():
    df = _toy()
    F = pd.DataFrame({p: assign_folds(df, p) for p in CV_PROTOCOLS})
    assert ((F == "dev").sum(1) == 1).all()          # out-of-fold coverage of every pair
    assert ((F == "sel").sum(1) <= 1).all()
    for p in CV_PROTOCOLS:                            # roughly 70/10/20
        frac = F[p].value_counts(normalize=True)
        assert abs(frac["dev"] - 0.2) < 0.03 and abs(frac["sel"] - 0.1) < 0.03


def test_order_independent():
    df = _toy()
    sh = df.sample(frac=1, random_state=1)
    for p in CV_PROTOCOLS:
        assert (assign_folds(sh, p).sort_index() == assign_folds(df, p)).all()


def test_real_train_split_if_available():
    try:
        from wpp.data import load_split
        tr = load_split("train")
    except Exception:
        return
    F = pd.DataFrame({p: assign_folds(tr, p) for p in CV_PROTOCOLS})
    assert ((F == "dev").sum(1) == 1).all()
    assert (F["pair_cv0"] == assign_folds(tr, "pair")).all()


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
