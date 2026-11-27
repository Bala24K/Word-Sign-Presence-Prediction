
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class ECDF:
    def __init__(self, reference: np.ndarray):
        ref = np.asarray(reference, dtype=np.float64)
        ref = ref[np.isfinite(ref)]
        if len(ref) == 0:
            raise ValueError("empty ECDF reference")
        self.ref = np.sort(ref)

    def __call__(self, x) -> np.ndarray:
        """Fraction of reference scores <= x, in [0, 1]."""
        return np.searchsorted(self.ref, np.asarray(x, dtype=np.float64), side="right") / len(self.ref)


def fuse(p_a9: np.ndarray, p_ex: np.ndarray, w_ex: float) -> np.ndarray:
    """Weighted percentile average; w_ex = 0 -> A9 only, 1 -> exemplar only."""
    if not 0.0 <= w_ex <= 1.0:
        raise ValueError("w_ex must be in [0, 1]")
    return (1.0 - w_ex) * np.asarray(p_a9) + w_ex * np.asarray(p_ex)


@dataclass
class FinalPolicy:
    a9_threshold: float               # threshold of the A9 component on its raw score scale
    w_ex: float                       # selected exemplar weight
    fused_threshold: float            # threshold on the fused percentile score
    ref_a9: np.ndarray = field(repr=False)
    ref_ex: np.ndarray = field(repr=False)
    min_pos: int = 1

    def __post_init__(self):
        self._ea, self._ee = ECDF(self.ref_a9), ECDF(self.ref_ex)

    def apply(self, a9_score, ex_score, n_pos_ex):
        """Returns (final_score, prediction, method) arrays. final_score is the fused percentile for
        exemplar-eligible pairs and NaN for fallback pairs (whose decision uses the raw A9 score)."""
        a9 = np.asarray(a9_score, dtype=np.float64)
        ex = np.asarray(ex_score, dtype=np.float64)
        npos = np.asarray(n_pos_ex)
        if np.isnan(a9).any():
            raise ValueError("A9 score missing for some pairs - refusing to guess")
        eligible = (npos >= self.min_pos) & np.isfinite(ex)
        fused = np.full(len(a9), np.nan)
        fused[eligible] = fuse(self._ea(a9[eligible]), self._ee(ex[eligible]), self.w_ex)
        pred = np.where(eligible, fused >= self.fused_threshold, a9 >= self.a9_threshold).astype(int)
        name = "ensemble" if 0 < self.w_ex < 1 else ("exemplar" if self.w_ex == 1 else "A9")
        method = np.where(eligible, name, "A9_fallback")
        return fused, pred, method

    def to_dict(self):
        return {"a9_threshold": self.a9_threshold, "w_ex": self.w_ex, "fused_threshold": self.fused_threshold,
                "min_pos": self.min_pos, "ref_a9": [float(x) for x in np.sort(self.ref_a9)],
                "ref_ex": [float(x) for x in np.sort(self.ref_ex)]}

    @classmethod
    def from_dict(cls, d):
        return cls(d["a9_threshold"], d["w_ex"], d["fused_threshold"], np.array(d["ref_a9"]), np.array(d["ref_ex"]),
                   d.get("min_pos", 1))
