
from __future__ import annotations

import pandas as pd

COLUMNS = ["sentence_id", "query_id", "is_present"]


def validate_submission(sub: pd.DataFrame, original: pd.DataFrame) -> list[str]:

    problems = []
    if list(sub.columns) != COLUMNS:
        problems.append(f"columns {list(sub.columns)} != {COLUMNS}")
        return problems
    if len(sub) != len(original):
        problems.append(f"row count {len(sub)} != {len(original)} (duplicate expansion or dropped rows?)")
        return problems
    same = (sub["sentence_id"].astype(str).values == original["sentence_id"].astype(str).values) & \
           (sub["query_id"].astype(str).values == original["query_id"].astype(str).values)
    if not same.all():
        problems.append(f"{int((~same).sum())} rows out of order / changed ids")
    if sub["is_present"].isna().any():
        problems.append(f"{int(sub['is_present'].isna().sum())} missing predictions")
    elif not set(pd.unique(sub["is_present"])) <= {0, 1}:
        problems.append(f"non-binary values {sorted(set(pd.unique(sub['is_present'])))}")
    return problems
