"""Experiment P1: contrastive Siamese pose spotter (BCE + MIL-NCE).

  python scripts/train_contrastive.py --name P1a_pair_s0 --protocol pair --seed 0
  python scripts/train_contrastive.py --name P1_noNCE --nce-weight 0      # ablation

Training uses the fit fold only (labels of fit pairs also build the MIL-NCE mask).
The epoch and the threshold are chosen on sel; dev is scored once at the end.
Val/test are not scored by default (--predict val test writes label-free predictions).
The final system and its submissions are not touched.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

from train_model import mirror, resample  # noqa: E402
from wpp.contrastive import ContrastiveSpotter, mil_nce  # noqa: E402
from wpp.data import load_split  # noqa: E402
from wpp.features_cache import FeatureStore  # noqa: E402
from wpp.metrics import binary_metrics, roc_auc  # noqa: E402
from wpp.preprocess import FeatConfig  # noqa: E402
from wpp.splits import assign_folds  # noqa: E402


# Feature layout: coordinates per body point / per hand point. (2, 2) = the default x, y layout (100 columns),
# handled by the original train_model.mirror. The z experiment (--z-hands / --z-body) sets 3 for the extended parts.
LAYOUT = {"cb": 2, "ch": 2}


def _blocks():
    cb, ch = LAYOUT["cb"], LAYOUT["ch"]
    b, h = 7 * cb, 21 * ch
    return cb, ch, b, h          # body columns, hand columns; layout = body | lh | rh | flag_l, flag_r


def mirror_any(x):
    """Left/right mirror for any layout; identical to train_model.mirror for the default layout."""
    cb, ch, b, h = _blocks()
    if (cb, ch) == (2, 2):
        return mirror(x)
    body = x[:, :b].reshape(-1, 7, cb)[:, [0, 2, 1, 4, 3, 6, 5]].copy(); body[..., 0] *= -1   # z unchanged by a mirror
    lh = x[:, b:b + h].reshape(-1, 21, ch).copy(); rh = x[:, b + h:b + 2 * h].reshape(-1, 21, ch).copy()
    lh[..., 0] *= -1; rh[..., 0] *= -1
    f = b + 2 * h
    return np.concatenate([body.reshape(len(x), -1), rh.reshape(len(x), -1), lh.reshape(len(x), -1),
                           x[:, f + 1:f + 2], x[:, f:f + 1]], 1)


class PairSet(torch.utils.data.Dataset):
    def __init__(self, df, feats, train, max_q=64, max_s=192, art_drop=0.1):
        self.q, self.s = df.query_id.tolist(), df.sentence_id.tolist()
        self.y = df.is_present.to_numpy(np.float32) if "is_present" in df else np.zeros(len(df), np.float32)
        self.feats, self.train, self.max_q, self.max_s, self.art_drop = feats, train, max_q, max_s, art_drop

    def __len__(self):
        return len(self.q)

    def _drop_hand(self, x):
        # articulator dropout: blank one hand (shape + visibility flag) as if undetected
        x = x.copy(); h = np.random.randint(2)
        _, _, nb, nh = _blocks()                         # default: 14, 42 -> columns 14-55 / 56-97, flags 98 / 99
        x[:, nb + nh * h:nb + nh * (h + 1)] = 0; x[:, nb + 2 * nh + h] = 0
        return x

    def __getitem__(self, i):
        q = self.feats[("query", self.q[i])]; s = self.feats[("sentence", self.s[i])]
        if self.train:
            r = np.random
            q = resample(q, max(4, int(len(q) * r.uniform(0.8, 1.25))))
            s = resample(s, max(8, int(len(s) * r.uniform(0.9, 1.1))))
            if r.rand() < 0.5:                       # one mirror decision per pair
                q, s = mirror_any(q), mirror_any(s)
            q = q + r.normal(0, 0.02, q.shape).astype(np.float32)
            s = s + r.normal(0, 0.01, s.shape).astype(np.float32)
            if r.rand() < self.art_drop:
                q = self._drop_hand(q)
        if len(q) > self.max_q:
            q = resample(q, self.max_q)
        if len(s) > self.max_s:
            s = resample(s, self.max_s)
        return q, s, self.y[i], self.s[i], self.q[i]


def collate(batch):
    def pad(arrs):
        L = max(len(a) for a in arrs)
        x = np.zeros((len(arrs), L, arrs[0].shape[1]), np.float32)
        for i, a in enumerate(arrs):
            x[i, :len(a)] = a
        return torch.from_numpy(x), torch.tensor([len(a) for a in arrs])
    q, ql = pad([b[0] for b in batch]); s, sl = pad([b[1] for b in batch])
    return q, ql, s, sl, torch.tensor([b[2] for b in batch]), [b[3] for b in batch], [b[4] for b in batch]


@torch.no_grad()
def predict(model, ds, mean, std, dev, bs=128):
    model.eval(); out = []
    for q, ql, s, sl, _, _, _ in torch.utils.data.DataLoader(ds, bs, shuffle=False, collate_fn=collate):
        q = ((q - mean) / std).to(dev); s = ((s - mean) / std).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            out.append(model(q, ql.to(dev), s, sl.to(dev)).float().cpu())
    return torch.cat(out).numpy()


def get_folds(tr, protocol):
    """pair / qgroup: the project's existing hash folds. source: a NEW split, defined before
    any result was seen, that holds out whole source broadcasts (sentence_id prefix before
    '_clip_') with a fresh salt; fit/sel/dev = 70/10/20 of broadcasts."""
    if protocol != "source":
        return assign_folds(tr, protocol)
    import hashlib
    src = tr.sentence_id.str.rsplit("_clip_", n=1).str[0]
    u = src.map(lambda v: int(hashlib.md5(f"wslp-source-2026-11-12|{v}".encode()).hexdigest()[:8], 16) / 2**32)
    return np.where(u < 0.2, "dev", np.where(u < 0.3, "sel", "fit"))


def constrained_threshold(y, s, lo=0.35, hi=0.65):
    """Accuracy-maximising threshold whose predicted positive rate stays in [lo, hi]."""
    order = np.sort(np.unique(s))
    cand = (order[:-1] + order[1:]) / 2 if len(order) > 1 else order
    best, thr = -1, float(np.median(s))
    for t in cand[:: max(1, len(cand) // 2000)]:
        p = s >= t; r = p.mean()
        if lo <= r <= hi:
            a = (p == y).mean()
            if a > best:
                best, thr = a, float(t)
    return thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--protocol", default="pair", choices=["pair", "qgroup", "source"] + [f"pair_cv{k}" for k in range(5)])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--nce-weight", type=float, default=0.3)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--smooth", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--patience", type=int, default=15)  # the contrastive model can stay flat for ~10 epochs
    ap.add_argument("--no-interaction", action="store_true")
    ap.add_argument("--predict", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-on-sel", action="store_true",
                    help="data-size experiment: train on fit+sel, keep the LAST epoch (sel is no longer held out; "
                         "its metrics and the sel threshold are then contaminated - evaluate dev threshold-free)")
    ap.add_argument("--train-on-all", action="store_true",
                    help="final all-data retrain: train on fit+sel+dev (every unique labelled pair), keep the LAST "
                         "epoch. Nothing is held out: all sel/dev/fit metrics printed by this run are IN-SAMPLE.")
    ap.add_argument("--z-hands", action="store_true", help="experiment: add MediaPipe depth z of the hand points")
    ap.add_argument("--z-body", action="store_true", help="experiment: add MediaPipe depth z of the 7 body points")
    a = ap.parse_args()
    t_start = time.time()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = FeatConfig(z_hands=a.z_hands, z_body=a.z_body); store = FeatureStore(cfg)   # default: x, y only
    LAYOUT.update(cb=3 if a.z_body else 2, ch=3 if a.z_hands else 2)
    tr = load_split("train"); tr["fold"] = get_folds(tr, a.protocol)
    tr = tr[store.available(tr)].reset_index(drop=True)
    fit, sel, dv = (tr[tr.fold == f].reset_index(drop=True) for f in ("fit", "sel", "dev"))
    pairs = lambda d: set(zip(d.sentence_id, d.query_id))  # noqa: E731
    assert not (pairs(fit) & pairs(dv)) and not (pairs(fit) & pairs(sel)) and not (pairs(sel) & pairs(dv))
    if a.protocol == "qgroup":
        assert not (set(fit.query_id) & set(dv.query_id)) and not (set(fit.query_id) & set(sel.query_id))
    if a.protocol == "source":
        src = lambda d: set(d.sentence_id.str.rsplit("_clip_", n=1).str[0])  # noqa: E731
        assert not (src(fit) & src(dv)) and not (src(fit) & src(sel)) and not (src(sel) & src(dv))
        print(f"source split: dev queries seen in fit {dv.query_id.isin(fit.query_id).mean():.3f}, "
              f"dev sentences seen in fit {dv.sentence_id.isin(fit.sentence_id).mean():.3f}", flush=True)
    if a.train_on_sel:
        fit = pd.concat([fit, sel], ignore_index=True)
    if a.train_on_all:  # fit first, so the normalisation statistics (first 500 fit sentences) are unchanged
        fit = pd.concat([fit, sel, dv], ignore_index=True)
        assert len(set(zip(fit.sentence_id, fit.query_id))) == len(fit) == len(tr)
    pos_pairs = set(zip(fit.sentence_id[fit.is_present == 1], fit.query_id[fit.is_present == 1]))  # training labels only
    pred_sets = {sp: (lambda d: d[store.available(d)].reset_index(drop=True))(load_split(sp)) for sp in a.predict}
    print(f"[{a.name}] protocol={a.protocol} fit={len(fit)} sel={len(sel)} dev={len(dv)}", flush=True)

    need = set()
    for df in [fit, sel, dv, *pred_sets.values()]:
        need |= {("query", v) for v in df.query_id} | {("sentence", v) for v in df.sentence_id}
    t0 = time.time(); feats = {k: store.get(*k) for k in sorted(need)}
    print(f"featurized {len(feats)} videos in {time.time()-t0:.0f}s", flush=True)
    fr = np.concatenate([feats[("sentence", s)] for s in fit.sentence_id.unique()[:500]], 0)
    mean = torch.from_numpy(fr.mean(0)); std = torch.from_numpy(np.maximum(fr.std(0), 1e-3))

    model = ContrastiveSpotter(len(mean), a.d, a.layers, 8, a.dropout, interaction=not a.no_interaction).to(dev)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    nparam = sum(p.numel() for p in model.parameters())
    dl = torch.utils.data.DataLoader(PairSet(fit, feats, True), a.bs, shuffle=True, collate_fn=collate, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.epochs * len(dl); warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1, (k + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, k / total))))
    ds_sel = PairSet(sel, feats, False)
    exp = ROOT / "reports" / "experiments" / a.name; exp.mkdir(parents=True, exist_ok=True)
    ckpt = ROOT / "models" / f"{a.name}.pt"
    best, bad, hist = -1.0, 0, []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); sb = sn = 0.0; n = 0
        for q, ql, s, sl, y, sids, qids in dl:
            q = ((q - mean) / std).to(dev); s = ((s - mean) / std).to(dev); y = y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                logit, zs, sm, vq = model(q, ql.to(dev), s, sl.to(dev), return_emb=True)
            yt = y * (1 - a.smooth) + 0.5 * a.smooth
            lb = F.binary_cross_entropy_with_logits(logit.float(), yt)
            ln = mil_nce(zs.float(), sm, vq.float(), y, sids, qids, pos_pairs, a.tau) if a.nce_weight > 0 else torch.zeros((), device=dev)
            loss = lb + a.nce_weight * ln
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            sb += lb.item() * len(y); sn += float(ln) * len(y); n += len(y)
        ps = predict(ema, ds_sel, mean, std, dev)
        auc = roc_auc(sel.is_present.to_numpy(), ps)
        hist.append({"epoch": ep, "bce": sb / n, "nce": sn / n, "sel_auc": auc, "sec": time.time() - t0})
        print(f"ep{ep:02d} bce={sb/n:.4f} nce={sn/n:.4f} sel_auc={auc:.4f} {time.time()-t0:.0f}s", flush=True)
        if auc > best or a.train_on_sel or a.train_on_all:
            best, bad = max(auc, best), 0
            torch.save({"model": ema.state_dict(), "mean": mean, "std": std, "args": vars(a), "din": len(mean),
                        "epoch": ep}, ckpt)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop"); break
    ema.load_state_dict(torch.load(ckpt, weights_only=False)["model"])
    ps = predict(ema, ds_sel, mean, std, dev)
    thr = constrained_threshold(sel.is_present.to_numpy(), ps)
    pd_ = predict(ema, PairSet(dv, feats, False), mean, std, dev)
    fit_eval = fit.sample(min(3000, len(fit)), random_state=0).reset_index(drop=True)
    pf = predict(ema, PairSet(fit_eval, feats, False), mean, std, dev)
    res = {"params": nparam, "threshold": thr, "best_sel_auc": best,
           "fit_sample": binary_metrics(fit_eval.is_present, pf >= thr, pf),
           "sel": binary_metrics(sel.is_present, ps >= thr, ps),
           "dev": binary_metrics(dv.is_present, pd_ >= thr, pd_), "history": hist}
    pred_dir = ROOT / "outputs" / "predictions"; pred_dir.mkdir(parents=True, exist_ok=True)
    dv.assign(score=pd_, pred=(pd_ >= thr).astype(int)).to_csv(pred_dir / f"{a.name}_dev.csv", index=False)
    sel.assign(score=ps, pred=(ps >= thr).astype(int)).to_csv(pred_dir / f"{a.name}_sel.csv", index=False)
    for sp, df in pred_sets.items():
        sc = predict(ema, PairSet(df, feats, False), mean, std, dev)
        df.assign(score=sc, is_present=(sc >= thr).astype(int)).to_csv(pred_dir / f"{a.name}_{sp}.csv", index=False)
    (exp / "config.json").write_text(json.dumps(vars(a) | {"runtime_s": time.time() - t_start}, indent=2))
    (exp / "metrics.json").write_text(json.dumps(res, indent=2))
    d = res["dev"]
    print(f"[{a.name}] params={nparam} best_sel_auc={best:.4f} thr={thr:.3f} | DEV n={d['n']} acc={d['accuracy']:.4f} "
          f"macroF1={d.get('macro_f1', float('nan')):.4f} auc={d['roc_auc']:.4f} | fit auc={res['fit_sample']['roc_auc']:.4f} "
          f"| {time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
