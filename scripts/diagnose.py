"""Quick diagnostics: sanity self-retrieval + feature-subset AUCs on available labeled pairs."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from wpp.data import load_split
from wpp.features_cache import FeatureStore
from wpp.preprocess import FeatConfig
from wpp.matching import Standardizer
from wpp.matching_torch import sdtw_pairs
from wpp.metrics import roc_auc
rng = np.random.default_rng(0)
store = FeatureStore(FeatConfig())
tr = load_split("train"); tr = tr[store.available(tr)].reset_index(drop=True)
Q = [store.get("query", q) for q in tr.query_id]; S = [store.get("sentence", s) for s in tr.sentence_id]
std = Standardizer.fit(S[:300]); Qz = [std(q) for q in Q]; Sz = [std(s) for s in S]
y = tr.is_present.to_numpy()
# 1) sanity: segment of sentence i as query vs sentence i (pos) and random sentence (neg), with noise
segs, pos, neg = [], [], []
for i in range(300):
    s = Sz[i]
    if len(s) < 40: continue
    a = rng.integers(0, len(s) - 25); segs.append(s[a:a+25] + rng.normal(0, .3, (25, s.shape[1])).astype(np.float32)); pos.append(s); neg.append(Sz[(i + 7) % len(Sz)])
cp, _, _ = sdtw_pairs(segs, pos); cn, _, _ = sdtw_pairs(segs, neg)
print("sanity self-retrieval AUC", roc_auc(np.r_[np.ones(len(cp)), np.zeros(len(cn))], -np.r_[cp, cn]))
def auc_for(cols, metric="euclid", Qs=Qz, Ss=Sz):
    c, _, _ = sdtw_pairs([q[:, cols] for q in Qs], [s[:, cols] for s in Ss], metric)
    return roc_auc(y, -c)
D = Qz[0].shape[1]; body = list(range(14)); hands = list(range(14, 98)); wr = list(range(10, 14))
for name, cols in [("all", list(range(D))), ("body", body), ("wrists", wr), ("hands_shape", hands)]:
    print(name, "euclid", round(auc_for(cols), 4), "cosine", round(auc_for(cols, "cosine"), 4))
# global stats
print("n", len(y), "pos", y.mean(), "query T med", np.median([len(q) for q in Q]), "sent T med", np.median([len(s) for s in S]))
# length-only signals
print("AUC sentence length", roc_auc(y, np.array([len(s) for s in S])), "query length", roc_auc(y, np.array([len(q) for q in Q])))
