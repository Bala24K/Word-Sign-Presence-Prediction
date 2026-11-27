"""Inference CLI.

Single pair (raw videos; landmarks are extracted on the fly):
  python scripts/predict.py --query q.mp4 --sentence s.mp4 --bundle models/sdtw_snorm.baseline.json
  python scripts/predict.py --query q.mp4 --sentence s.mp4 --bundle models/simcnn_q.pt
Batch over an official CSV (uses cached features; extract them first):
  python scripts/predict.py --csv test --bundle models/X.pt --out outputs/submission_test.csv
Output CSV format = official sample_submission: sentence_id,query_id,is_present
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wpp.data import Holistic, load_split  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.preprocess import FeatConfig, featurize  # noqa: E402


_TS = [0]


def holistic_from_video(path: str) -> Holistic:
    from wpp.extract import extract_video
    d = extract_video(path, 15.0, _TS[0])  # VIDEO-mode landmarker needs increasing timestamps
    _TS[0] += int(d["n_src_frames"] * 1000.0 / float(d["src_fps"])) + 10_000
    return Holistic(d["pose"], d["lh"], d["rh"], d["face"], float(d["fps"]), float(d["src_fps"]),
                    int(d["n_src_frames"]))


class BaselinePredictor:
    def __init__(self, path):
        self.b = json.loads(Path(path).read_text())
        self.cfg = FeatConfig(**self.b["feat_config"])
        self.mean, self.std = np.array(self.b["std_mean"], np.float32), np.array(self.b["std_std"], np.float32)
        self.w = np.sqrt(np.array(self.b["std_w"], np.float32))
        self.store = FeatureStore(self.cfg)

    def z(self, x):
        return (x - self.mean) / self.std * self.w

    def _dist(self, Q, S):
        from wpp.matching import match
        if self.b["method"] == "sdtw":
            import torch
            from wpp.matching_torch import sdtw_pairs
            return sdtw_pairs(Q, S, self.b["metric"], device="cuda" if torch.cuda.is_available() else "cpu")
        r = np.array([match(q, s, self.b["method"], self.b["metric"]) for q, s in zip(Q, S)])
        return r[:, 0], r[:, 1].astype(int), r[:, 2].astype(int)

    def score(self, Q, S):
        """Q, S: lists of featurized (unstandardized) arrays. Returns score, start, end."""
        Q = [self.z(q) for q in Q]; S = [self.z(s) for s in S]
        c, st, en = self._dist(Q, S)
        norm = self.b["norm"]
        if norm == "none":
            return -c, st, en
        parts = []
        if norm in ("znorm", "snorm"):
            cs = [self.z(self.store.get("sentence", v)) for v in self.b["cohort_sentences"]]
            k = len(cs)
            cc = self._dist([q for q in Q for _ in range(k)], cs * len(Q))[0].reshape(len(Q), k)
            parts.append((c - cc.mean(1)) / (cc.std(1) + 1e-6))
        if norm in ("tnorm", "snorm"):
            cq = [self.z(self.store.get("query", v)) for v in self.b["cohort_queries"]]
            k = len(cq)
            cc = self._dist(cq * len(S), [s for s in S for _ in range(k)])[0].reshape(len(S), k)
            parts.append((c - cc.mean(1)) / (cc.std(1) + 1e-6))
        return -np.mean(parts, 0), st, en

    @property
    def threshold(self):
        return self.b["threshold"]


class ModelPredictor:
    def __init__(self, path):
        import torch
        from wpp.model import MILSpotter, PresenceModel
        ck = torch.load(path, weights_only=False, map_location="cpu")
        a = ck["args"]
        self.cfg = FeatConfig(velocity=a.get("velocity", False))
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.qvocab = ck.get("qvocab", {})
        if a.get("arch") == "mil":
            self.m = MILSpotter(ck["din"], len(self.qvocab), a["d"], a["layers"], 0.0,
                                use_video=not a.get("no_qvideo", False)).to(self.dev)
        else:
            self.m = PresenceModel(ck["din"], a["d"], a["layers"], tuple(a["heads"]), p=0.0).to(self.dev)
        self.m.load_state_dict(ck["model"]); self.m.eval()
        self.mean, self.std = ck["mean"], ck["std"]
        thr_file = ROOT / "reports" / "experiments" / a["name"] / "config.json"
        self.threshold = json.loads(thr_file.read_text())["threshold"] if thr_file.exists() else 0.0

    def score(self, Q, S, qids=None):
        sys.path.insert(0, str(ROOT / "scripts"))
        from train_model import Pairs, predict
        import pandas as pd
        feats = {}
        for i, (q, s) in enumerate(zip(Q, S)):
            feats[("query", str(i))] = q; feats[("sentence", str(i))] = s
        df = pd.DataFrame({"query_id": [str(i) for i in range(len(Q))], "sentence_id": [str(i) for i in range(len(Q))]})
        ds = Pairs(df, feats, False)
        if qids is not None:  # MIL model: per-query embedding by ID (unknown IDs -> index 0 fallback)
            ds.qi = [self.qvocab.get(v, 0) for v in qids]
        sc = predict(self.m, ds, self.mean, self.std, self.dev)
        n = np.full(len(Q), -1)
        return sc, n, n


class FinalSystemPredictor:
    """A9 (s-norm SDTW) + exemplar spotting fused with a calibrated policy; A9 fallback when the query
    has no positive training exemplar. Recomputes both component scores from cached features."""

    def __init__(self, path):
        from wpp.ensemble import FinalPolicy
        self.b = json.loads(Path(path).read_text())
        self.a9 = BaselinePredictor(ROOT / self.b["a9_bundle"])
        self.ex = json.loads((ROOT / self.b["exemplar_bundle"]).read_text())
        self.policy = FinalPolicy.from_dict(self.b["policy"])
        self.cfg = self.a9.cfg
        self.threshold = None  # decisions are made per pair by the policy

    def exemplar_scores(self, sentence_ids, query_ids, target_feats=None):
        """target_feats: optional {sentence_id: featurized array} for target sentences that are not in the
        feature cache (e.g. a new video given on the command line). They override the cache for that id."""
        import pandas as pd
        sys.path.insert(0, str(ROOT / "scripts"))
        from run_exemplar import exemplar_scores
        from wpp.exemplar import WindowBank
        from wpp.matching import Standardizer
        e = self.ex
        store = FeatureStore(FeatConfig(velocity=e["feat_config"]["velocity"]))
        for sid, feat in (target_feats or {}).items():
            store._c[("sentence", sid)] = feat
        std = Standardizer(np.array(e["std_mean"]), np.array(e["std_std"]))
        get = lambda k, v: std(store.get(k, v))  # noqa: E731
        bank = WindowBank(get, e["cohort_sentences"], e["W"], e["stride"], metric=e["metric"])
        lab = load_split("train"); lab = lab[store.available(lab)]
        df = pd.DataFrame({"sentence_id": list(sentence_ids), "query_id": list(query_ids)})
        sc, npos, _ = exemplar_scores(df, lab, bank, e["max_ex"], None, e["use_neg"], e["exclude_same_source"],
                                      e["seed"], pair_seeded=True)
        return sc, npos

    def predict_ids(self, Q, S, sentence_ids, query_ids, inject_targets=False):
        a9, _, _ = self.a9.score(Q, S)
        tf = {sid: s for sid, s in zip(sentence_ids, S)} if inject_targets else None
        ex, npos = self.exemplar_scores(sentence_ids, query_ids, tf)
        fused, pred, method = self.policy.apply(a9, ex, npos)
        return a9, ex, npos, fused, pred, method


def load_predictor(path):
    if str(path).endswith(".pt"):
        return ModelPredictor(path)
    if json.loads(Path(path).read_text()).get("type") == "final_system":
        return FinalSystemPredictor(path)
    return BaselinePredictor(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True, help="models/*.baseline.json or models/*.pt")
    ap.add_argument("--query"); ap.add_argument("--sentence")
    ap.add_argument("--query-id", help="known query ID of the query video (final system: selects training exemplars; MIL: embedding)")
    ap.add_argument("--csv", choices=["val", "test", "train"])
    ap.add_argument("--out")
    a = ap.parse_args()
    P = load_predictor(a.bundle)
    if a.query and a.sentence and isinstance(P, FinalSystemPredictor):
        q = featurize(holistic_from_video(a.query), P.cfg, is_query=True)
        s = featurize(holistic_from_video(a.sentence), P.cfg, is_query=False)
        sid = Path(a.sentence).stem  # exemplar spotting needs the sentence id (source exclusion) and the query id
        qid = a.query_id or "__unknown__"
        a9, ex, npos, fused, pred, method = P.predict_ids([q], [s], [sid], [qid], inject_targets=True)
        print(json.dumps({"is_present": int(pred[0]), "method": str(method[0]), "a9_score": float(a9[0]),
                          "exemplar_score": None if not np.isfinite(ex[0]) else float(ex[0]), "n_pos_exemplars": int(npos[0]),
                          "fused_score": None if np.isnan(fused[0]) else float(fused[0])}))
        return
    if a.query and a.sentence:
        q = featurize(holistic_from_video(a.query), P.cfg, is_query=True)
        s = featurize(holistic_from_video(a.sentence), P.cfg, is_query=False)
        sc, st, en = (P.score([q], [s], [a.query_id]) if isinstance(P, ModelPredictor) and a.query_id
                      else P.score([q], [s]))
        out = {"score": float(sc[0]), "threshold": P.threshold, "is_present": int(sc[0] >= P.threshold)}
        if st[0] >= 0:
            out["interval_15fps_frames"] = [int(st[0]), int(en[0])]
            out["interval_seconds"] = [round(int(st[0]) / 15, 2), round((int(en[0]) + 1) / 15, 2)]
        print(json.dumps(out))
        return
    df = load_split(a.csv, dedupe=False)
    store = FeatureStore(P.cfg)
    m = store.available(df)
    if not m.all():
        print(f"WARNING {int((~m).sum())} rows lack cached features -> predicted 0")
    sub = df[m]
    Qf = [store.get("query", v) for v in sub.query_id]; Sf = [store.get("sentence", v) for v in sub.sentence_id]
    if isinstance(P, FinalSystemPredictor):
        if not m.all():
            raise SystemExit("missing features: refusing to silently predict 0 for the final system")
        a9, ex, npos, fused, pred, method = P.predict_ids(Qf, Sf, list(sub.sentence_id), list(sub.query_id))
        df["is_present"] = pred.astype(int)
        out = Path(a.out or ROOT / "outputs" / f"submission_{a.csv}.csv")
        from wpp.submission import validate_submission
        probs = validate_submission(df[["sentence_id", "query_id", "is_present"]], load_split(a.csv, dedupe=False))
        if probs:
            raise SystemExit(f"invalid submission: {probs}")
        df[["sentence_id", "query_id", "is_present"]].to_csv(out, index=False)
        import pandas as pd
        print(f"wrote {out} rows={len(df)} pos_rate={df.is_present.mean():.3f} methods={pd.Series(method).value_counts().to_dict()}")
        return
    sc, _, _ = P.score(Qf, Sf, list(sub.query_id)) if isinstance(P, ModelPredictor) else P.score(Qf, Sf)
    df["is_present"] = 0
    df.loc[m, "is_present"] = (np.asarray(sc) >= P.threshold).astype(int)
    out = Path(a.out or ROOT / "outputs" / f"submission_{a.csv}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df[["sentence_id", "query_id", "is_present"]].to_csv(out, index=False)
    print(f"wrote {out} rows={len(df)} pos_rate={df.is_present.mean():.3f}")


if __name__ == "__main__":
    main()
