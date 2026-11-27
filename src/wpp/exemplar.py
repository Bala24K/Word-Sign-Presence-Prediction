
from __future__ import annotations

import numpy as np

from .matching_torch import sdtw_pairs


def windows(x: np.ndarray, W: int, st: int) -> list[np.ndarray]:
    if len(x) <= W:
        return [x]
    return [x[a:a + W] for a in range(0, len(x) - W + 1, st)]


class WindowBank:


    def __init__(self, get, cohort_ids: list[str], W=12, st=4, device="cuda", metric="euclid"):
        self.get, self.W, self.st, self.device, self.metric = get, W, st, device, metric
        self.cohort = [get("sentence", c) for c in cohort_ids]
        self.cohort_ids = set(cohort_ids)
        self.win: dict[str, list[np.ndarray]] = {}
        self.stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def prepare(self, sids: list[str], batch=8192):
        todo = [s for s in dict.fromkeys(sids) if s not in self.stats]
        Qs, owner = [], []
        for s in todo:
            ws = windows(self.get("sentence", s), self.W, self.st)
            self.win[s] = ws
            for w in ws:
                Qs.append(w); owner.append(s)
        if not Qs:
            return
        K = len(self.cohort)
        for b in range(0, len(Qs), max(1, batch // K)):
            chunk = Qs[b: b + max(1, batch // K)]
            c, _, _ = sdtw_pairs([w for w in chunk for _ in range(K)], self.cohort * len(chunk),
                                 metric=self.metric, batch=2048, device=self.device)
            c = c.reshape(len(chunk), K)
            for j, w in enumerate(chunk):
                s = owner[b + j]
                mu, sd = self.stats.get(s, ([], []))
                self.stats[s] = (list(mu) + [c[j].mean()], list(sd) + [c[j].std() + 1e-6])
        for s in todo:
            mu, sd = self.stats[s]
            self.stats[s] = (np.array(mu, np.float32), np.array(sd, np.float32))

    def sims(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        
        Qs, Ss, idx = [], [], []
        for i, (e, t) in enumerate(pairs):
            tgt = self.get("sentence", t)
            for w in self.win[e]:
                Qs.append(w); Ss.append(tgt); idx.append(i)
        c, _, _ = sdtw_pairs(Qs, Ss, metric=self.metric, batch=2048, device=self.device)
        idx = np.array(idx)
        out = np.full(len(pairs), -np.inf, np.float32)
        z = np.concatenate([(c[idx == i] - self.stats[e][0]) / self.stats[e][1]
                            for i, (e, _) in enumerate(pairs)]) if len(pairs) else np.array([])
        # z is ordered like idx since idx is grouped by pair
        np.maximum.at(out, idx, -z)
        return out


def pair_rng(seed: int, sentence_id: str, query_id: str) -> np.random.Generator:
   
    import hashlib
    h = int(hashlib.md5(f"{seed}|{sentence_id}|{query_id}".encode()).hexdigest()[:16], 16)
    return np.random.default_rng(h)


def select_exemplars(s: str, q: str, pos: dict, neg: dict, max_ex: int, seed: int, excl_src: bool,
                     rng: np.random.Generator | None = None) -> tuple[list[str], list[str]]:

    src = s.rsplit("_clip_", 1)[0]
    ok = (lambda e: e != s and e.rsplit("_clip_", 1)[0] != src) if excl_src else (lambda e: e != s)
    P = [e for e in pos.get(q, []) if ok(e)]
    N = [e for e in neg.get(q, []) if ok(e)]
    r = rng if rng is not None else pair_rng(seed, s, q)
    if len(P) > max_ex:
        P = list(r.choice(sorted(P), max_ex, replace=False))
    if len(N) > max_ex:
        N = list(r.choice(sorted(N), max_ex, replace=False))
    return P, N
