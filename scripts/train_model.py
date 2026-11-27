"""Train the compact presence model on cached pose features.

Examples:
  python scripts/train_model.py --name overfit --overfit 64 --epochs 60
  python scripts/train_model.py --name simcnn_q --protocol qgroup --heads simcnn
  python scripts/train_model.py --name aug_q --arch mil --aug zoom shear crop --aug-p 0.5
Geometric augmentations (--aug zoom/shear/crop, src/wpp/augment.py) are applied to the
raw image-space landmarks of *fit* samples only, before featurization; sel/dev/val/test
always use the original cached features.
Model selection (early stopping, threshold) uses the `sel` fold; `dev` is
reported once at the end. Val/test predictions are label-free.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wpp.augment import AugConfig, augment_holistic  # noqa: E402
from wpp.data import Holistic, load_holistic, load_split  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.metrics import best_threshold, binary_metrics, roc_auc  # noqa: E402
from wpp.model import MILSpotter, PresenceModel  # noqa: E402
from wpp.preprocess import FeatConfig, featurize  # noqa: E402
from wpp.splits import assign_folds  # noqa: E402

BODY_SWAP = [0, 2, 1, 4, 3, 6, 5]


def mirror(x: np.ndarray) -> np.ndarray:
    """Left/right mirror for normalized features [body14 | lh42 | rh42 | mask2 | (vel...)]."""
    D0 = 100
    base = x[:, :D0]
    body = base[:, :14].reshape(-1, 7, 2)[:, BODY_SWAP].copy(); body[..., 0] *= -1
    lh = base[:, 14:56].reshape(-1, 21, 2).copy(); rh = base[:, 56:98].reshape(-1, 21, 2).copy()
    lh[..., 0] *= -1; rh[..., 0] *= -1
    out = np.concatenate([body.reshape(len(x), -1), rh.reshape(len(x), -1), lh.reshape(len(x), -1),
                          base[:, 99:100], base[:, 98:99]], 1)
    if x.shape[1] > D0:
        out = np.concatenate([out, mirror(x[:, D0:])], 1)
    return out


def resample(x, L):
    t = np.linspace(0, len(x) - 1, L)
    lo = np.floor(t).astype(int); hi = np.minimum(lo + 1, len(x) - 1); w = (t - lo)[:, None]
    return (x[lo] * (1 - w) + x[hi] * w).astype(np.float32)


class Pairs(torch.utils.data.Dataset):
    def __init__(self, df, feats, train, max_q=64, max_s=192, qvocab=None, holo=None, aug=None,
                 feat_cfg=None, aug_seed=0, aug_pool=4):
        self.q, self.s = df.query_id.tolist(), df.sentence_id.tolist()
        # optional geometric augmentation on raw landmarks (training samples only)
        self.holo, self.aug, self.feat_cfg = holo, aug, feat_cfg
        self.aug_rng = np.random.default_rng(aug_seed)
        self.aug_stats = {"pool_items": 0, "augmented": 0, "hand_frames_before": 0.0, "hand_frames_after": 0.0}
        self.pool = {}
        if train and aug is not None and aug.active:
            # Pre-draw `aug_pool` independent augmentation draws per fit video (a draw may be the
            # identity, with probability prod(1 - p)); training samples one of them each time.
            for k in sorted(holo):
                h, variants = holo[k], []
                for _ in range(aug_pool):
                    ha, info = augment_holistic(h, aug, self.aug_rng)
                    st = self.aug_stats; st["pool_items"] += 1
                    if ha is h:
                        variants.append(feats[k]); continue
                    st["augmented"] += 1
                    st["hand_frames_before"] += info["lh_det_before"] + info["rh_det_before"]
                    st["hand_frames_after"] += info["lh_det_after"] + info["rh_det_after"]
                    variants.append(featurize(ha, feat_cfg, is_query=(k[0] == "query")))
                self.pool[k] = variants
        self.qi = [qvocab.get(v, 0) for v in self.q] if qvocab else [0] * len(self.q)
        self.y = df.is_present.to_numpy(np.float32) if "is_present" in df else np.zeros(len(df), np.float32)
        self.feats, self.train, self.max_q, self.max_s = feats, train, max_q, max_s

    def __len__(self):
        return len(self.q)

    def _geo(self, kind, vid):
        if not (self.train and self.pool):
            return self.feats[(kind, vid)]
        v = self.pool[(kind, vid)]
        return v[int(self.aug_rng.integers(len(v)))]

    def __getitem__(self, i):
        q = self._geo("query", self.q[i]); s = self._geo("sentence", self.s[i])
        if self.train:
            rng = np.random
            q = resample(q, max(4, int(len(q) * rng.uniform(0.8, 1.25))))
            if rng.rand() < 0.5:
                q, s = mirror(q), mirror(s)
            q = q + rng.normal(0, 0.02, q.shape).astype(np.float32)
        if len(q) > self.max_q:
            q = resample(q, self.max_q)
        if len(s) > self.max_s:
            s = resample(s, self.max_s)
        return q, s, self.y[i], self.qi[i]


def collate(batch):
    def pad(arrs):
        L = max(len(a) for a in arrs)
        x = np.zeros((len(arrs), L, arrs[0].shape[1]), np.float32)
        for i, a in enumerate(arrs):
            x[i, : len(a)] = a
        return torch.from_numpy(x), torch.tensor([len(a) for a in arrs])
    q, ql = pad([b[0] for b in batch]); s, sl = pad([b[1] for b in batch])
    return q, ql, s, sl, torch.tensor([b[2] for b in batch]), torch.tensor([b[3] for b in batch])


@torch.no_grad()
def predict(model, ds, mean, std, dev, bs=128):
    model.eval()
    dl = torch.utils.data.DataLoader(ds, bs, shuffle=False, collate_fn=collate)
    out = []
    for q, ql, s, sl, _, qi in dl:
        q = ((q - mean) / std).to(dev); s = ((s - mean) / std).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            out.append(model(q, ql.to(dev), s, sl.to(dev), qi.to(dev)).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--protocol", default="qgroup", choices=["qgroup", "pair"])
    ap.add_argument("--arch", default="match", choices=["match", "mil"])
    ap.add_argument("--no-qvideo", action="store_true", help="mil: query-ID embedding only")
    ap.add_argument("--heads", nargs="+", default=["simcnn"])
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--velocity", action="store_true")
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--overfit", type=int, default=0, help="train+eval on N fit pairs (pipeline check)")
    ap.add_argument("--predict", nargs="*", default=["val", "test"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aug", nargs="*", default=[], choices=["zoom", "shear", "crop"],
                    help="geometric augmentations on raw landmarks of fit samples")
    ap.add_argument("--aug-p", type=float, default=0.5, help="probability of each enabled augmentation")
    ap.add_argument("--zoom-max", type=float, default=1.3)
    ap.add_argument("--shear-max", type=float, default=0.2)
    ap.add_argument("--crop-max", type=float, default=0.15)
    ap.add_argument("--crop-mode", default="resize", choices=["resize", "pad"])
    ap.add_argument("--aug-pool", type=int, default=4, help="pre-drawn augmentation variants per fit video")
    a = ap.parse_args()
    t_start = time.time()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = FeatConfig(velocity=a.velocity)
    store = FeatureStore(cfg)
    tr = load_split("train")
    tr["fold"] = assign_folds(tr, a.protocol)
    tr = tr[store.available(tr)].reset_index(drop=True)
    pred_sets = {}
    for sp in a.predict:
        df = load_split(sp)
        pred_sets[sp] = df[store.available(df)].reset_index(drop=True)
    allq = sorted(set(load_split("train").query_id) | {v for sp in ("val", "test") for v in load_split(sp).query_id})
    qvocab = {v: i for i, v in enumerate(allq)}
    fit, sel, dv = (tr[tr.fold == f].reset_index(drop=True) for f in ("fit", "sel", "dev"))
    # leakage guards: unique pairs across folds; qgroup -> disjoint query sets
    pairs = lambda d: set(zip(d.sentence_id, d.query_id))  # noqa: E731
    assert not (pairs(fit) & pairs(dv)) and not (pairs(fit) & pairs(sel)) and not (pairs(sel) & pairs(dv))
    if a.protocol == "qgroup":
        assert not (set(fit.query_id) & set(dv.query_id)) and not (set(fit.query_id) & set(sel.query_id))
    print(f"leakage check ok: dev queries seen in fit {np.mean(dv.query_id.isin(fit.query_id)):.3f}, "
          f"dev sentences seen in fit {np.mean(dv.sentence_id.isin(fit.sentence_id)):.3f}")
    if a.overfit:
        fit = fit.sample(a.overfit, random_state=a.seed).reset_index(drop=True); sel = dv = fit
    print(f"fit={len(fit)} sel={len(sel)} dev={len(dv)} " + " ".join(f"{k}={len(v)}" for k, v in pred_sets.items()))

    need = set()
    for df in [fit, sel, dv, *pred_sets.values()]:
        need |= {("query", v) for v in df.query_id} | {("sentence", v) for v in df.sentence_id}
    t0 = time.time()
    feats = {k: store.get(*k) for k in sorted(need)}
    print(f"featurized {len(feats)} videos in {time.time()-t0:.1f}s")
    fr = np.concatenate([feats[("sentence", s)] for s in fit.sentence_id.unique()[:500]], 0)
    mean = torch.from_numpy(fr.mean(0)); std = torch.from_numpy(np.maximum(fr.std(0), 1e-3))

    aug = AugConfig.from_names(a.aug, a.aug_p, zoom_range=(1.0, a.zoom_max), shear_max=a.shear_max,
                               crop_max=a.crop_max, crop_mode=a.crop_mode) if a.aug else None
    holo = None
    if aug is not None:
        t0 = time.time(); holo = {}
        for k in sorted({("query", v) for v in fit.query_id} | {("sentence", v) for v in fit.sentence_id}):
            h = load_holistic(*k, store.version)
            holo[k] = Holistic(h.pose, h.lh, h.rh, h.face[:, :0], h.fps, h.src_fps, h.n_src_frames)
        print(f"loaded raw landmarks of {len(holo)} fit videos for augmentation in {time.time()-t0:.1f}s; {aug}")
    ds_fit = Pairs(fit, feats, train=not a.no_aug and not a.overfit, qvocab=qvocab, holo=holo, aug=aug,
                   feat_cfg=cfg, aug_seed=a.seed + 1000, aug_pool=a.aug_pool)
    dl = torch.utils.data.DataLoader(ds_fit, a.bs, shuffle=True, collate_fn=collate, num_workers=0, drop_last=False)
    if a.arch == "mil":
        model = MILSpotter(len(mean), len(qvocab), a.d, a.layers, a.dropout, use_video=not a.no_qvideo).to(dev)
    else:
        model = PresenceModel(len(mean), a.d, a.layers, tuple(a.heads), p=a.dropout).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl), pct_start=0.1)
    lossf = torch.nn.BCEWithLogitsLoss()
    exp = ROOT / "reports" / "experiments" / a.name; exp.mkdir(parents=True, exist_ok=True)
    ckpt = ROOT / "models" / f"{a.name}.pt"
    best, bad, hist = -1.0, 0, []
    ds_sel = Pairs(sel, feats, False, qvocab=qvocab)
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tl = 0.0
        for q, ql, s, sl, y, qi in dl:
            q = ((q - mean) / std).to(dev); s = ((s - mean) / std).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                logit = model(q, ql.to(dev), s, sl.to(dev), qi.to(dev))
            loss = lossf(logit.float(), y.to(dev))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tl += loss.item() * len(y)
        ps = predict(model, ds_sel, mean, std, dev)
        auc = roc_auc(sel.is_present.to_numpy(), ps)
        acc = ((ps >= 0) == sel.is_present.to_numpy()).mean()
        hist.append({"epoch": ep, "loss": tl / len(ds_fit), "sel_auc": auc, "sel_acc@0": float(acc), "sec": time.time() - t0})
        print(f"ep{ep:02d} loss={tl/len(ds_fit):.4f} sel_auc={auc:.4f} sel_acc={acc:.4f} {time.time()-t0:.1f}s", flush=True)
        if auc > best:
            best, bad = auc, 0
            torch.save({"model": model.state_dict(), "mean": mean, "std": std, "args": vars(a),
                        "din": len(mean), "feat_config": cfg.tag(), "qvocab": qvocab}, ckpt)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop"); break
    if dev == "cuda":
        print(f"peak VRAM {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
    model.load_state_dict(torch.load(ckpt, weights_only=False)["model"])
    ps = predict(model, ds_sel, mean, std, dev)
    thr = best_threshold(sel.is_present.to_numpy(), ps, "accuracy")
    t0 = time.time(); pd_ = predict(model, Pairs(dv, feats, False, qvocab=qvocab), mean, std, dev); t_inf = time.time() - t0
    fit_eval = fit.sample(min(3000, len(fit)), random_state=0).reset_index(drop=True)
    pf = predict(model, Pairs(fit_eval, feats, False, qvocab=qvocab), mean, std, dev)
    res = {"fit_sample_unaugmented": binary_metrics(fit_eval.is_present, pf >= thr, pf),
           "aug_config": None if aug is None else aug.tag(), "aug_stats": ds_fit.aug_stats,
           "sel": binary_metrics(sel.is_present, ps >= thr, ps),
           "dev": binary_metrics(dv.is_present, pd_ >= thr, pd_),
           "dev_at_0": binary_metrics(dv.is_present, pd_ >= 0, pd_),
           "params": nparam, "infer_ms_per_pair_cached_feats": t_inf / max(len(dv), 1) * 1e3, "history": hist}
    pred_dir = ROOT / "outputs" / "predictions"; pred_dir.mkdir(parents=True, exist_ok=True)
    dv.assign(score=pd_, pred=(pd_ >= thr).astype(int)).to_csv(pred_dir / f"{a.name}_dev.csv", index=False)
    for sp, df in pred_sets.items():
        sc = predict(model, Pairs(df, feats, False, qvocab=qvocab), mean, std, dev)
        df = df.assign(score=sc, is_present=(sc >= thr).astype(int))
        full = load_split(sp, dedupe=False).merge(df[["sentence_id", "query_id", "score", "is_present"]],
                                                   on=["sentence_id", "query_id"], how="left")
        full.to_csv(pred_dir / f"{a.name}_{sp}.csv", index=False)
        res[f"{sp}_pred_pos_rate"] = float(df.is_present.mean())
        res[f"{sp}_missing_features"] = int(full.is_present.isna().sum())
    (exp / "config.json").write_text(json.dumps(vars(a) | {"threshold": thr, "feat_config": cfg.tag(),
                                                           "runtime_s": time.time() - t_start}, indent=2))
    (exp / "metrics.json").write_text(json.dumps(res, indent=2))
    d = res["dev"]
    print(f"[{a.name}] params={nparam} thr={thr:.3f} DEV n={d['n']} acc={d['accuracy']:.4f} f1={d['f1']:.4f} "
          f"P={d['precision']:.4f} R={d['recall']:.4f} auc={d['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
