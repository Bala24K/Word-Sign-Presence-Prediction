"""Tests for the contrastive spotter and MIL-NCE loss (src/wpp/contrastive.py).
Run: python tests/test_contrastive.py"""
import math, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wpp.contrastive import ContrastiveSpotter, mil_nce  # noqa: E402


def _batch(B=6, Tq=10, Ts=20, D=100):
    torch.manual_seed(0)
    return (torch.randn(B, Tq, D), torch.tensor([10, 8, 6, 10, 9, 7]), torch.randn(B, Ts, D),
            torch.tensor([20, 15, 12, 20, 18, 10]))


def test_forward_shapes_and_padding_invariance():
    q, ql, s, sl = _batch()
    m = ContrastiveSpotter(100, d=32, layers=1, heads=4).eval()
    logit, zs, sm, vq = m(q, ql, s, sl, return_emb=True)
    assert logit.shape == (6,) and zs.shape == (6, 20, 32) and vq.shape == (6, 32) and torch.isfinite(logit).all()
    s2 = s.clone(); s2[1, 15:] = 99.0          # garbage in padded frames must not matter
    q2 = q.clone(); q2[2, 6:] = -50.0
    assert torch.allclose(m(q2, ql, s2, sl), logit, atol=1e-5)


def test_mil_nce_random_is_near_log_n_and_masks_known_positives():
    torch.manual_seed(1)
    n, T, d = 8, 5, 16
    zs = torch.nn.functional.normalize(torch.randn(n, T, d), dim=-1) * 0.01
    vq = torch.nn.functional.normalize(torch.randn(n, d), dim=-1)
    sm = torch.ones(n, T, dtype=torch.bool); y = torch.ones(n)
    sids = [f"s{i}" for i in range(n)]; qids = [f"q{i}" for i in range(n)]
    l = mil_nce(zs, sm, vq, y, sids, qids, set(), tau=1.0)
    assert abs(l.item() - math.log(n)) < 0.05
    # if every off-diagonal pair is a known positive, nothing remains to contrast -> loss 0
    allpos = {(s, q) for s in sids for q in qids}
    assert mil_nce(zs, sm, vq, y, sids, qids, allpos).item() < 1e-6
    # same query in two rows is masked too
    q2 = ["qA"] * n
    assert mil_nce(zs, sm, vq, y, sids, q2, set()).item() < 1e-6
    # fewer than two positive rows -> zero
    assert mil_nce(zs, sm, vq, torch.tensor([1.] + [0.] * (n - 1)), sids, qids, set()).item() == 0


def test_mil_nce_prefers_aligned_embeddings_and_has_gradient():
    torch.manual_seed(2)
    n, T, d = 6, 7, 16
    vq = torch.nn.functional.normalize(torch.randn(n, d), dim=-1)
    zs = torch.nn.functional.normalize(torch.randn(n, T, d), dim=-1)
    good = zs.clone(); good[torch.arange(n), 3] = vq          # one matching frame per sentence
    sm = torch.ones(n, T, dtype=torch.bool); y = torch.ones(n)
    ids = [f"x{i}" for i in range(n)]
    assert mil_nce(good, sm, vq, y, ids, ids, set()) < mil_nce(zs, sm, vq, y, ids, ids, set())
    z = zs.clone().requires_grad_(True)
    mil_nce(z, sm, vq, y, ids, ids, set()).backward()
    assert z.grad.abs().sum() > 0


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
