"""Deterministic internal evaluation splits of the labeled train CSV.

Official val/test CSVs are unlabeled, so measured metrics come from held-out
train pairs. Two protocols:
  * query-grouped (`qgroup`): every query_id goes to exactly one fold
    -> measures generalization to unseen query signs (strict).
  * pair-random (`pair`): random pairs; videos recur across folds. This mirrors
    the official val/test design (99.6% of val queries and 96% of val sentences
    occur in train, but no pair overlaps).
Fold = stable hash of the grouping key, so splits never depend on row order.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def _bucket(key: str, salt: str = "wpp2026") -> float:
    return int(hashlib.md5(f"{salt}:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def assign_folds(df: pd.DataFrame, protocol: str = "qgroup", dev_frac=0.2, sel_frac=0.1) -> pd.Series:
    """Return a Series in {'fit','sel','dev'}."""
    if protocol == "qgroup":
        keys = df.query_id
    elif protocol == "pair":
        keys = df.sentence_id + "|" + df.query_id
    else:
        raise ValueError(protocol)
    u = keys.map(_bucket).to_numpy()
    return pd.Series(np.where(u < dev_frac, "dev", np.where(u < dev_frac + sel_frac, "sel", "fit")),
                     index=df.index)
