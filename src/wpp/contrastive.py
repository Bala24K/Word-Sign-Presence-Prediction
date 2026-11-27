
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpotEncoder(nn.Module):
    def __init__(self, din, d=256, layers=4, heads=8, p=0.1, max_len=512):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(din, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d))
        self.conv = nn.Conv1d(d, d, 5, padding=2, groups=8)
        self.conv_norm = nn.LayerNorm(d)
        self.pos = nn.Parameter(torch.zeros(max_len, d))
        nn.init.normal_(self.pos, std=0.02)
        self.dom = nn.Embedding(2, d)                    # 0 = sentence, 1 = query
        nn.init.normal_(self.dom.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, p, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.pool = nn.Linear(d, 1)

    def forward(self, x, lens, domain: int):
        T = x.shape[1]
        mask = torch.arange(T, device=x.device)[None] < lens[:, None]          # (B,T) valid
        h = self.stem(x)
        h = h + self.conv_norm(F.gelu(self.conv((h * mask[..., None]).transpose(1, 2)).transpose(1, 2)))
        h = h + self.pos[:T][None] + self.dom.weight[domain][None, None]
        h = self.norm(self.tf(h, src_key_padding_mask=~mask))
        z = F.normalize(h, dim=-1) * mask[..., None]
        w = self.pool(h).squeeze(-1).masked_fill(~mask, -1e4).softmax(-1)
        v = F.normalize((w[..., None] * h).sum(1), dim=-1)
        return z, v, mask


class ContrastiveSpotter(nn.Module):
    def __init__(self, din, d=256, layers=4, heads=8, p=0.1, scales=(1, 5, 9, 17, 33),
                 interaction=True):
        super().__init__()
        self.enc = SpotEncoder(din, d, layers, heads, p)
        self.scales, self.interaction = scales, interaction
        self.sm_t = nn.Parameter(torch.tensor(math.log(10.0)))   # inverse temperature of the soft max
        if interaction:
            self.xattn = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        n_align = len(scales) + 3
        self.head = nn.Sequential(nn.Linear(n_align + (4 * d if interaction else 0), 256), nn.GELU(),
                                  nn.Dropout(p), nn.Linear(256, 1))

    def encode(self, q, ql, s, sl):
        zq, vq, qm = self.enc(q, ql, 1)
        zs, vs, sm = self.enc(s, sl, 0)
        return zq, vq, qm, zs, sm

    def forward(self, q, ql, s, sl, qidx=None, return_emb=False):
        zq, vq, qm, zs, sm = self.encode(q, ql, s, sl)
        A = zs @ zq.transpose(1, 2)                                          # (B,Ts,Tq)
        Aq = A.masked_fill(~qm[:, None, :], -1e4)
        a = (Aq * self.sm_t.exp()).softmax(-1).mul(A).sum(-1)                # (B,Ts) trace
        smf = sm.float()
        feats = []
        for w in self.scales:                                                # MIL window means
            k = torch.ones(1, 1, w, device=a.device)
            num = F.conv1d((a * smf)[:, None], k, padding=w // 2)[:, 0]
            den = F.conv1d(smf[:, None], k, padding=w // 2)[:, 0].clamp_min(1)
            feats.append((num / den).masked_fill(~sm, -1e4).max(-1).values)
        kk = 5
        top = a.masked_fill(~sm, -1e4).topk(min(kk, a.shape[1]), -1).values
        feats += [top.clamp_min(-1).mean(-1), (a * smf).sum(-1) / smf.sum(-1).clamp_min(1),
                  A.masked_fill(~(sm[:, :, None] & qm[:, None, :]), -1e4).flatten(1).max(-1).values]
        x = torch.stack(feats, -1)
        if self.interaction:
            c, _ = self.xattn(vq[:, None], zs, zs, key_padding_mask=~sm)
            c = c[:, 0]
            x = torch.cat([x, c, vq, c * vq, c - vq], -1)
        logit = self.head(x)[:, 0]
        if return_emb:
            return logit, zs, sm, vq
        return logit


def mil_nce(zs, sm, vq, y, sids, qids, pos_pairs: set, tau: float = 0.07):

    P = torch.nonzero(y > 0.5).flatten()
    if len(P) < 2:
        return zs.new_zeros(())
    z, m, v = zs[P], sm[P], vq[P]
    sig = torch.einsum("itd,jd->ijt", z, v).masked_fill(~m[:, None, :], -1e4).max(-1).values   # (P,P)
    ps = [sids[i] for i in P.tolist()]; pq = [qids[i] for i in P.tolist()]
    n = len(P)
    bad = torch.zeros(n, n, dtype=torch.bool, device=zs.device)
    for i in range(n):
        for j in range(n):
            if i != j and (pq[j] == pq[i] or (ps[i], pq[j]) in pos_pairs or (ps[j], pq[i]) in pos_pairs):
                bad[i, j] = True
    logits = (sig / tau).masked_fill(bad, -1e4)
    tgt = torch.arange(n, device=zs.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt))
