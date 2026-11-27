
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def _bucket(key: str, salt: str = "wpp2026") -> float:
    return int(hashlib.md5(f"{salt}:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def assign_folds(df: pd.DataFrame, protocol: str = "qgroup", dev_frac=0.2, sel_frac=0.1) -> pd.Series:
    """Return a Series in {'fit','sel','dev'}."""
    if protocol.startswith("pair_cv"):
        return assign_cv_folds(df, int(protocol[len("pair_cv"):]))
    if protocol == "qgroup":
        keys = df.query_id
    elif protocol == "pair":
        keys = df.sentence_id + "|" + df.query_id
    else:
        raise ValueError(protocol)
    u = keys.map(_bucket).to_numpy()
    return pd.Series(np.where(u < dev_frac, "dev", np.where(u < dev_frac + sel_frac, "sel", "fit")),
                     index=df.index)


CV_PROTOCOLS = [f"pair_cv{k}" for k in range(5)]


def assign_cv_folds(df: pd.DataFrame, k: int) -> pd.Series:

    if not 0 <= k < 5:
        raise ValueError(k)
    u = (df.sentence_id + "|" + df.query_id).map(_bucket).to_numpy()
    v = (u - 0.2 * k) % 1.0  # rotate so that this fold's dev band starts at 0
    return pd.Series(np.where(v < 0.2, "dev", np.where(v < 0.3, "sel", "fit")), index=df.index)
