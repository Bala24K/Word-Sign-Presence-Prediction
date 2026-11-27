
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .matching_torch import sdtw_from_dist


class ConvBlock(nn.Module):
    def __init__(self, d, k=5, dil=1, p=0.1):
        super().__init__()
        self.conv = nn.Conv1d(d, d, k, padding=dil * (k // 2), dilation=dil)
        self.norm = nn.GroupNorm(1, d)
        self.drop = nn.Dropout(p)

    def forward(self, x, mask):  # x (B,d,T), mask (B,1,T)
        return x + self.drop(F.gelu(self.norm(self.conv(x * mask)))) * mask


class Encoder(nn.Module):
    def __init__(self, din, d=128, layers=4, p=0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(din, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d))
        self.blocks = nn.ModuleList([ConvBlock(d, 5, 2 ** (i % 3), p) for i in range(layers)])
        self.out = nn.Linear(d, d)

    def forward(self, x, lens):  # x (B,T,din)
        mask = (torch.arange(x.shape[1], device=x.device)[None] < lens[:, None]).float()
        h = self.inp(x).transpose(1, 2)
        m = mask[:, None]
        for b in self.blocks:
            h = b(h, m)
        return self.out(h.transpose(1, 2)), mask


class SimCNN(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, c, 3, padding=1), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=2, dilation=2), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1), nn.GELU())
        self.fc = nn.Linear(2 * c, 1)

    def forward(self, sim, qmask, smask):  # sim (B,Tq,Ts)
        m = (qmask[:, :, None] * smask[:, None, :])[:, None]
        h = self.net(sim[:, None] * m)                         # (B,c,Tq,Ts)
        # pool over query axis by mean (whole query must match), then max over sentence time
        qm = qmask[:, None, :, None]
        hq = (h * qm).sum(2) / qm.sum(2).clamp_min(1)          # (B,c,Ts)
        neg = (1 - smask[:, None, :]) * -1e4
        hmax = (hq + neg).max(-1).values
        hmean = (hq * smask[:, None]).sum(-1) / smask.sum(-1, keepdim=True).clamp_min(1)
        return self.fc(torch.cat([hmax, hmean], -1))[:, 0]


class PresenceModel(nn.Module):
    def __init__(self, din, d=128, layers=4, heads=("simcnn",), gamma=0.1, p=0.1):
        super().__init__()
        self.enc = Encoder(din, d, layers, p)
        self.heads = heads
        self.logit_scale = nn.Parameter(torch.tensor(2.3))  # exp -> ~10
        if "simcnn" in heads:
            self.simcnn = SimCNN()
        if "sdtw" in heads:
            self.gamma = gamma
            self.a = nn.Parameter(torch.tensor(10.0))
            self.b = nn.Parameter(torch.tensor(5.0))

    def forward(self, q, ql, s, sl, qidx=None, return_sim=False):
        eq, qm = self.enc(q, ql)
        es, sm = self.enc(s, sl)
        sim = F.normalize(eq, dim=-1) @ F.normalize(es, dim=-1).transpose(1, 2)  # (B,Tq,Ts)
        logit = torch.zeros(q.shape[0], device=q.device)
        if "simcnn" in self.heads:
            logit = logit + self.simcnn(sim * self.logit_scale.exp() / 10, qm, sm)
        if "sdtw" in self.heads:
            cost = sdtw_from_dist((1 - sim).float(), ql, sl, gamma=self.gamma)
            logit = logit + self.b - self.a * cost
        return (logit, sim) if return_sim else logit


class MILSpotter(nn.Module):


    def __init__(self, din, n_queries, d=128, layers=4, p=0.1, use_video=True, pool_t=0.2):
        super().__init__()
        self.enc = Encoder(din, d, layers, p)
        self.qenc = Encoder(din, d, 2, p) if use_video else None
        self.emb = nn.Embedding(n_queries, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.qbias = nn.Embedding(n_queries, 1)
        nn.init.zeros_(self.qbias.weight)
        self.pool_t = pool_t
        self.scale = nn.Parameter(torch.tensor(5.0))
        self.b = nn.Parameter(torch.tensor(0.0))

    def query_rep(self, q, ql, qidx):
        r = self.emb(qidx)
        if self.qenc is not None:
            h, m = self.qenc(q, ql)
            r = r + (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp_min(1)
        return F.normalize(r, dim=-1)

    def forward(self, q, ql, s, sl, qidx=None, return_sim=False):
        es, sm = self.enc(s, sl)
        es = F.normalize(es, dim=-1)
        r = self.query_rep(q, ql, qidx)
        sim = torch.einsum("btd,bd->bt", es, r)                       # (B,T)
        sim = sim.masked_fill(sm == 0, -1e4)
        pooled = self.pool_t * torch.logsumexp(sim / self.pool_t, -1)  # soft max over time
        logit = self.scale * pooled + self.b + self.qbias(qidx)[:, 0]
        return (logit, sim) if return_sim else logit
