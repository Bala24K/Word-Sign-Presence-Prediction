
from __future__ import annotations

import numpy as np
import torch

INF = 1e9


def pad_batch(arrs: list[np.ndarray], device) -> tuple[torch.Tensor, torch.Tensor]:
    L = max(len(a) for a in arrs)
    D = arrs[0].shape[1]
    x = np.zeros((len(arrs), L, D), np.float32)
    for i, a in enumerate(arrs):
        x[i, : len(a)] = a
    return torch.from_numpy(x).to(device), torch.tensor([len(a) for a in arrs], device=device)


def frame_dist(q: torch.Tensor, s: torch.Tensor, metric: str = "euclid") -> torch.Tensor:
    """q (B,Tq,D), s (B,Ts,D) -> (B,Tq,Ts)."""
    if metric == "cosine":
        qn = torch.nn.functional.normalize(q, dim=-1)
        sn = torch.nn.functional.normalize(s, dim=-1)
        return 1 - qn @ sn.transpose(1, 2)
    d2 = (q * q).sum(-1, keepdim=True) + (s * s).sum(-1)[:, None, :] - 2 * q @ s.transpose(1, 2)
    return torch.sqrt(d2.clamp_min(0) / q.shape[-1] + 1e-8)


def sdtw_from_dist(D: torch.Tensor, qlen: torch.Tensor, slen: torch.Tensor, gamma: float = 0.0):

    B, Tq, Ts = D.shape
    col = torch.arange(Ts, device=D.device)
    D = D.masked_fill(col[None, None, :] >= slen[:, None, None], INF)
    big = torch.full((B, 1), INF, device=D.device, dtype=D.dtype)
    big2 = torch.full((B, 2), INF, device=D.device, dtype=D.dtype)
    rows = [D[:, 0]]
    starts = [col.expand(B, Ts).clone()] if gamma == 0 else None
    out_cost = torch.empty(B, device=D.device, dtype=D.dtype)
    out_cost[:] = INF
    if gamma == 0:
        out_s = torch.zeros(B, dtype=torch.long, device=D.device)
        out_e = torch.zeros(B, dtype=torch.long, device=D.device)

    def finish(i, C, S):
        sel = qlen == i + 1
        if sel.any():
            c, e = C[sel].min(-1)
            out_cost[sel] = c / (i + 1)
            if gamma == 0:
                out_e[sel] = e
                out_s[sel] = S[sel].gather(1, e[:, None])[:, 0]

    finish(0, rows[0], starts[0] if starts else None)
    for i in range(1, Tq):
        prev = rows[i - 1]
        c11 = torch.cat([big, prev[:, :-1]], 1) + D[:, i]
        c12 = torch.cat([big2, prev[:, :-2]], 1) + 0.5 * (torch.cat([big, D[:, i, :-1]], 1) + D[:, i])
        if i >= 2:
            c21 = torch.cat([big, rows[i - 2][:, :-1]], 1) + D[:, i - 1] + D[:, i]
        else:
            c21 = torch.full_like(c11, INF)
        cand = torch.stack([c11, c12, c21], 0)
        if gamma == 0:
            C, k = cand.min(0)
            p1 = starts[i - 1]
            s11 = torch.cat([p1[:, :1], p1[:, :-1]], 1)
            s12 = torch.cat([p1[:, :1], p1[:, :1], p1[:, :-2]], 1)
            p2 = starts[i - 2] if i >= 2 else p1
            s21 = torch.cat([p2[:, :1], p2[:, :-1]], 1)
            S = torch.stack([s11, s12, s21], 0).gather(0, k[None])[0]
            starts.append(S)
        else:
            C = -gamma * torch.logsumexp(-cand / gamma, 0)
            S = None
        C = C.clamp_max(INF)
        rows.append(C)
        finish(i, C, S)
    if gamma == 0:
        return out_cost, out_s, out_e
    return out_cost


@torch.no_grad()
def sdtw_pairs(Q: list[np.ndarray], S: list[np.ndarray], metric="euclid", batch=256, device="cuda"):

    n = len(Q)
    order = np.argsort([len(q) * 1000 + len(s) for q, s in zip(Q, S)])
    cost = np.empty(n, np.float32); st = np.empty(n, np.int64); en = np.empty(n, np.int64)
    for b in range(0, n, batch):
        idx = order[b: b + batch]
        q, ql = pad_batch([Q[i] for i in idx], device)
        s, sl = pad_batch([S[i] for i in idx], device)
        D = frame_dist(q, s, metric)
        c, a, e = sdtw_from_dist(D, ql, sl)
        # sentences shorter than the slope constraint allows -> fallback (mean row-min)
        bad = c * ql >= INF / 4  # c is already divided by Tq
        if bad.any():
            Dm = D.masked_fill(torch.arange(D.shape[2], device=device)[None, None] >= sl[:, None, None], INF)
            rowmin = Dm.min(-1).values
            mask = torch.arange(D.shape[1], device=device)[None] < ql[:, None]
            c = torch.where(bad, (rowmin * mask).sum(1) / ql, c)
        cost[idx] = c.cpu().numpy(); st[idx] = a.cpu().numpy(); en[idx] = e.cpu().numpy()
    return cost, st, en
