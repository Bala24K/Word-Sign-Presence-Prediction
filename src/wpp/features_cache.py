
from __future__ import annotations

import numpy as np

from .data import feature_path, load_holistic
from .preprocess import FeatConfig, featurize


class FeatureStore:
    def __init__(self, cfg: FeatConfig, version: str = "holistic_v1"):
        self.cfg, self.version = cfg, version
        self._c: dict[tuple[str, str], np.ndarray] = {}

    def has(self, kind: str, vid: str) -> bool:
        p = feature_path(kind, vid, self.version)
        return p.exists()

    def get(self, kind: str, vid: str) -> np.ndarray:
        k = (kind, vid)
        if k not in self._c:
            self._c[k] = featurize(load_holistic(kind, vid, self.version), self.cfg, is_query=(kind == "query"))
        return self._c[k]

    def available(self, df, ):
        
        qs = {v: self.has("query", v) for v in df.query_id.unique()}
        ss = {v: self.has("sentence", v) for v in df.sentence_id.unique()}
        return df.query_id.map(qs).to_numpy() & df.sentence_id.map(ss).to_numpy()
