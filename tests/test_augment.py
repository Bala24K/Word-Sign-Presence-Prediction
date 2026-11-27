"""Tests for the zoom / shear / side-crop augmentations (src/wpp/augment.py).
Run: python -m pytest tests -q   (or python tests/test_augment.py)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wpp.augment import (AugConfig, apply_points, augment_holistic, compose, crop_matrix,  # noqa: E402
                         sample_ops, shear_matrix, transform_holistic, warp_frame, zoom_matrix)
from wpp.data import Holistic  # noqa: E402
from wpp.preprocess import FeatConfig, featurize  # noqa: E402


def synthetic(T=40, seed=0, lh_missing=(), rh_x=0.62):
    """A plausible signer in the centre of the frame with moving hands."""
    r = np.random.default_rng(seed)
    pose = np.full((T, 33, 4), np.nan, np.float32)
    pose[:, :, 3] = 1
    base = {0: (0.5, 0.25), 11: (0.6, 0.42), 12: (0.4, 0.42), 13: (0.66, 0.58), 14: (0.34, 0.58),
            15: (0.62, 0.50), 16: (0.38, 0.50)}
    for k, (x, y) in base.items():
        pose[:, k, 0] = x + 0.01 * r.standard_normal(T)
        pose[:, k, 1] = y + 0.01 * r.standard_normal(T)
        pose[:, k, 2] = 0
    t = np.linspace(0, 2 * np.pi, T)

    def hand(cx, cy):
        h = np.zeros((T, 21, 3), np.float32)
        ang = np.linspace(0, np.pi, 21)
        h[:, :, 0] = cx + 0.04 * np.cos(ang)[None] + 0.03 * np.sin(t)[:, None]
        h[:, :, 1] = cy - 0.05 * np.sin(ang)[None] + 0.02 * np.cos(t)[:, None]
        h[:, 0, :2] = np.stack([cx + 0.03 * np.sin(t), cy + 0.02 * np.cos(t)], 1)
        return h
    lh, rh = hand(0.62, 0.45), hand(rh_x, 0.45)
    rh[:, :, 0] = 1.0 - rh[:, :, 0]                      # right hand on the other side
    lh[list(lh_missing)] = np.nan
    face = np.full((T, 27, 3), 0.5, np.float32)
    return Holistic(pose, lh, rh, face, 15.0, 30.0, 2 * T)


def test_identity_is_noop():
    h = synthetic()
    out, info = augment_holistic(h, AugConfig(), np.random.default_rng(0))
    assert out is h and info["ops"] == {}


def test_matrices():
    p = np.array([[0.4, 0.3], [0.5, 0.5]])
    # zoom maps its centre to the frame centre and scales distances by z
    q = apply_points(p, zoom_matrix(1.25, 0.4, 0.3))
    assert np.allclose(q[0], [0.5, 0.5]) and np.allclose(q[1] - q[0], 1.25 * (p[1] - p[0]))
    # shear leaves y and the reference row unchanged
    q = apply_points(p, shear_matrix(0.2, 0.5))
    assert np.allclose(q[:, 1], p[:, 1]) and np.allclose(q[1], p[1]) and np.isclose(q[0, 0], 0.4 - 0.04)
    # resize crop maps the crop edge to 0 (left) / 1 (right)
    assert np.isclose(apply_points(np.array([[0.1, 0.5]]), crop_matrix(0.1, "left"))[0, 0], 0)
    assert np.isclose(apply_points(np.array([[0.9, 0.5]]), crop_matrix(0.1, "right"))[0, 0], 1)
    assert np.allclose(crop_matrix(0.1, "left", "pad"), np.eye(2, 3))
    # composition order: first argument applied first
    M = compose(zoom_matrix(2, 0.5, 0.5), shear_matrix(0.1))
    assert np.allclose(apply_points(p, M), apply_points(apply_points(p, zoom_matrix(2, 0.5, 0.5)), shear_matrix(0.1)))


def test_zoom_is_exactly_cancelled_by_normalisation():
    """Key property: a uniform zoom that keeps landmarks in frame does not change the features."""
    h = synthetic()
    cfg = FeatConfig()
    for z, cx, cy in [(1.1, 0.5, 0.45), (1.3, 0.48, 0.43)]:
        hz, info = transform_holistic(h, zoom_matrix(z, cx, cy))
        assert info["lh_det_after"] == info["lh_det_before"]
        for q in (False, True):
            assert np.allclose(featurize(hz, cfg, q), featurize(h, cfg, q), atol=1e-4)


def test_shear_and_crop_change_features_but_keep_shape():
    h = synthetic()
    f0 = featurize(h, FeatConfig())
    for M in (shear_matrix(0.2), crop_matrix(0.1, "left")):
        ha, _ = transform_holistic(h, M)
        f = featurize(ha, FeatConfig())
        assert f.shape == f0.shape and f.dtype == np.float32 and np.isfinite(f).all()
        assert not np.allclose(f, f0, atol=1e-3)
        assert np.allclose(f[:, 98:], f0[:, 98:])          # visibility flags unchanged (no hand lost)


def test_out_of_frame_hand_is_dropped_and_flag_cleared():
    h = synthetic()
    # zoom strongly around the left of the frame: the right-side hand leaves the frame
    hz, info = transform_holistic(h, zoom_matrix(2.0, 0.25, 0.45))
    assert info["lh_det_after"] < info["lh_det_before"]
    f = featurize(hz, FeatConfig())
    assert np.isfinite(f).all() and f[:, 98].max() == 0 and f[:, 99].min() == 1


def test_missing_frames_stay_missing_and_hand_identity_preserved():
    h = synthetic(lh_missing=range(5, 10))
    ha, _ = transform_holistic(h, shear_matrix(0.1))
    assert np.isnan(ha.lh[5:10]).all() and np.isfinite(ha.lh[:5]).all()
    # left hand stays the left hand: its x-ordering relative to the right hand is unchanged
    assert (np.nanmean(ha.lh[:, 0, 0]) > np.nanmean(ha.rh[:, 0, 0])) == \
        (np.nanmean(h.lh[:, 0, 0]) > np.nanmean(h.rh[:, 0, 0]))


def test_crop_protection_keeps_signing_region():
    h = synthetic()
    cfg = AugConfig(p_crop=1.0, crop_max=0.45, crop_mode="pad")
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = sample_ops(h, cfg, rng)
        ha, info = transform_holistic(h, s["M"], s["strip"])
        assert info["lh_det_after"] == info["lh_det_before"] and info["rh_det_after"] == info["rh_det_before"]
        assert info["body_oof"] <= 0.03
    # without protection, a 45% crop does cut into the signer
    cfg2 = AugConfig(p_crop=1.0, crop_max=0.45, crop_mode="pad", crop_protect=False)
    lost = [transform_holistic(h, s["M"], s["strip"])[1]["body_oof"]
            for s in (sample_ops(h, cfg2, rng) for _ in range(50))]
    assert max(lost) > 0.1


def test_reproducible_with_seed_and_config_switches():
    h = synthetic()
    cfg = AugConfig.from_names(["zoom", "shear", "crop"], p=1.0)
    a, ia = augment_holistic(h, cfg, np.random.default_rng(7))
    b, ib = augment_holistic(h, cfg, np.random.default_rng(7))
    assert ia["ops"] == ib["ops"] and np.allclose(np.nan_to_num(a.lh), np.nan_to_num(b.lh))
    assert set(ia["ops"]) == {"zoom", "shear", "crop"}
    only = AugConfig.from_names(["shear"], p=1.0)
    assert only.p_zoom == 0 and only.p_crop == 0 and only.p_shear == 1
    _, i2 = augment_holistic(h, only, np.random.default_rng(1))
    assert set(i2["ops"]) == {"shear"}
    try:
        AugConfig.from_names(["rotate"]); assert False
    except ValueError:
        pass


def test_warp_frame_matches_landmark_transform():
    """A bright dot moved by warp_frame lands where apply_points says it should."""
    img = np.zeros((300, 300, 3), np.uint8)
    p = np.array([0.4, 0.35])
    img[int(p[1] * 300) - 1:int(p[1] * 300) + 2, int(p[0] * 300) - 1:int(p[0] * 300) + 2] = 255
    for M in (zoom_matrix(1.3, 0.5, 0.45), shear_matrix(0.2), crop_matrix(0.12, "right")):
        out = warp_frame(img, M)
        ys, xs = np.nonzero(out[..., 0] > 100)
        q = apply_points(p[None], M)[0] * 300
        assert abs(xs.mean() - q[0]) < 2.0 and abs(ys.mean() - q[1]) < 2.0
    out = warp_frame(img, np.eye(2, 3), strip=(0.0, 0.5))
    assert out[:, :150].max() == 0


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
