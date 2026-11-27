
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

from .data import Holistic

BODY_IDX = [0, 11, 12, 13, 14, 15, 16]
IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


@dataclass(frozen=True)
class AugConfig:
    p_zoom: float = 0.0
    zoom_range: tuple[float, float] = (1.0, 1.3)   # 1.3 = signer enlarged by 30%
    zoom_jitter: float = 0.05                      # random shift of the zoom centre
    p_shear: float = 0.0
    shear_max: float = 0.2                         # |k| <= 0.2 (about 11 degrees)
    p_crop: float = 0.0
    crop_max: float = 0.15                         # remove up to 15% of the width
    crop_mode: str = "resize"                      # "resize" (crop + stretch back) or "pad"
    crop_protect: bool = True                      # never cut into the signing region
    protect_quantile: float = 0.02
    protect_margin: float = 0.02
    hand_oof_max: float = 0.3

    @property
    def active(self) -> bool:
        return max(self.p_zoom, self.p_shear, self.p_crop) > 0

    def tag(self) -> str:
        return "_".join(f"{k}{v}" for k, v in asdict(self).items())

    @classmethod
    def from_names(cls, names, p: float = 0.5, **kw) -> "AugConfig":
        """names: subset of {"zoom", "shear", "crop"} enabled with probability p each."""
        names = set(names)
        bad = names - {"zoom", "shear", "crop"}
        if bad:
            raise ValueError(f"unknown augmentation(s): {sorted(bad)}")
        return replace(cls(**kw), p_zoom=p * ("zoom" in names), p_shear=p * ("shear" in names),
                       p_crop=p * ("crop" in names))


# ----------------------------------------------------------------- affine maps
def zoom_matrix(z: float, cx: float, cy: float) -> np.ndarray:
    """Zoom in by z around (cx, cy): the window of side 1/z centred there fills the frame."""
    return np.array([[z, 0.0, 0.5 - z * cx], [0.0, z, 0.5 - z * cy]])


def shear_matrix(k: float, y0: float = 0.5) -> np.ndarray:
    """Horizontal shear x' = x + k (y - y0); y unchanged."""
    return np.array([[1.0, k, -k * y0], [0.0, 1.0, 0.0]])


def crop_matrix(c: float, side: str, mode: str = "resize") -> np.ndarray:
    """Remove fraction c of the width from one side.

    resize: the remaining (1 - c) x 1 region is stretched back to the square frame
            (anisotropic: x is scaled by 1/(1 - c), y is unchanged).
    pad:    coordinates are unchanged; the strip is blacked out (see ``removed_strip``).
    """
    if side not in ("left", "right"):
        raise ValueError(side)
    if mode == "pad" or c <= 0:
        return IDENTITY.copy()
    s = 1.0 / (1.0 - c)
    return np.array([[s, 0.0, -c * s if side == "left" else 0.0], [0.0, 1.0, 0.0]])


def compose(*ms: np.ndarray) -> np.ndarray:
    """compose(M1, M2, M3) applies M1 first, then M2, then M3."""
    out = np.eye(3)
    for m in ms:
        out = np.vstack([m, [0, 0, 1]]) @ out
    return out[:2]


def apply_points(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    """pts (..., 2+) -> transformed copy (x, y replaced; other columns kept; NaN stays NaN)."""
    out = pts.copy()
    x, y = pts[..., 0], pts[..., 1]
    out[..., 0] = M[0, 0] * x + M[0, 1] * y + M[0, 2]
    out[..., 1] = M[1, 0] * x + M[1, 1] * y + M[1, 2]
    return out


def outside(pts: np.ndarray, strip: tuple[float, float] | None = None) -> np.ndarray:
    """Boolean (...): point outside the unit square or inside a removed strip [x0, x1]."""
    x, y = pts[..., 0], pts[..., 1]
    o = ~((x >= 0) & (x <= 1) & (y >= 0) & (y <= 1))
    if strip is not None:
        o |= (x >= strip[0]) & (x <= strip[1])
    return o & np.isfinite(x)


# ----------------------------------------------------------- parameter sampling
def _signing_x(h: Holistic, M: np.ndarray) -> np.ndarray:
    """x coordinates (after M) of all detected body and hand points (the signing region)."""
    pts = [apply_points(h.pose[:, BODY_IDX, :2], M), apply_points(h.lh[..., :2], M),
           apply_points(h.rh[..., :2], M)]
    xs = np.concatenate([p[..., 0].ravel() for p in pts])
    return xs[np.isfinite(xs)]


def sample_ops(h: Holistic, cfg: AugConfig, rng: np.random.Generator) -> dict:
    """Draw one set of augmentation parameters for a video. Returns a dict with the
    final matrix M, the removed strip (pad mode) and the individual parameters."""
    ops, Ms, strip = {}, [], None
    if rng.random() < cfg.p_zoom:
        z = rng.uniform(*cfg.zoom_range)
        sh = (h.pose[:, 11, :2] + h.pose[:, 12, :2]) / 2
        cx, cy = (np.nanmedian(sh, 0) if np.isfinite(sh).any() else np.array([0.5, 0.5]))
        cx += rng.uniform(-cfg.zoom_jitter, cfg.zoom_jitter)
        cy += rng.uniform(-cfg.zoom_jitter, cfg.zoom_jitter)
        lo, hi = 0.5 / z, 1 - 0.5 / z           
        cx, cy = float(np.clip(cx, lo, hi)), float(np.clip(cy, lo, hi))
        ops["zoom"] = {"z": float(z), "cx": cx, "cy": cy}
        Ms.append(zoom_matrix(z, cx, cy))
    if rng.random() < cfg.p_shear:
        k = rng.uniform(-cfg.shear_max, cfg.shear_max)
        ops["shear"] = {"k": float(k)}
        Ms.append(shear_matrix(k))
    if rng.random() < cfg.p_crop:
        c = rng.uniform(0, cfg.crop_max)
        side = "left" if rng.random() < 0.5 else "right"
        if cfg.crop_protect:
            xs = _signing_x(h, compose(*Ms) if Ms else IDENTITY)
            if len(xs):
                if side == "left":
                    lim = np.quantile(xs, cfg.protect_quantile) - cfg.protect_margin
                else:
                    lim = 1 - (np.quantile(xs, 1 - cfg.protect_quantile) + cfg.protect_margin)
                c = float(min(c, max(0.0, lim)))
        ops["crop"] = {"c": float(c), "side": side, "mode": cfg.crop_mode}
        Ms.append(crop_matrix(c, side, cfg.crop_mode))
        if cfg.crop_mode == "pad" and c > 0:
            strip = (0.0, c) if side == "left" else (1 - c, 1.0)
    M = compose(*Ms) if Ms else IDENTITY.copy()
    return {"M": M, "strip": strip, "ops": ops}


# ------------------------------------------------------------------- application
def transform_holistic(h: Holistic, M: np.ndarray, strip=None, hand_oof_max: float = 0.3):
    """Apply M to all landmarks; mark mostly cut-off hands as not detected.

    Returns (new Holistic, info) where info reports how much signing information was lost.
    """
    pose = apply_points(h.pose, M)
    face = apply_points(h.face, M)
    info = {}
    hands = []
    for name, hand in (("lh", h.lh), ("rh", h.rh)):
        t = apply_points(hand, M)
        det = np.isfinite(hand[:, 0, 0])
        frac = outside(t[..., :2], strip).mean(1)         
        drop = det & (frac > hand_oof_max)
        t[drop] = np.nan
        info[f"{name}_det_before"] = float(det.mean()) if len(det) else 0.0
        info[f"{name}_det_after"] = float((det & ~drop).mean()) if len(det) else 0.0
        hands.append(t)
    body_pts = pose[:, BODY_IDX, :2]
    info["body_oof"] = float(outside(body_pts, strip).sum() / max(np.isfinite(body_pts[..., 0]).sum(), 1))
    return Holistic(pose, hands[0], hands[1], face, h.fps, h.src_fps, h.n_src_frames), info


def augment_holistic(h: Holistic, cfg: AugConfig, rng: np.random.Generator):
    """Sample parameters and apply them. Returns (augmented Holistic, info incl. params)."""
    s = sample_ops(h, cfg, rng)
    if not s["ops"]:
        return h, {"ops": {}}
    out, info = transform_holistic(h, s["M"], s["strip"], cfg.hand_oof_max)
    info["ops"] = s["ops"]
    return out, info


def warp_frame(frame: np.ndarray, M: np.ndarray, strip=None) -> np.ndarray:
    """Apply the normalised-coordinate affine M to an image (H, W, C) for raw-video augmentation."""
    import cv2
    H, W = frame.shape[:2]
    S = np.diag([W, H, 1.0])
    Mp = (S @ np.vstack([M, [0, 0, 1]]) @ np.linalg.inv(S))[:2]
    out = cv2.warpAffine(frame, Mp, (W, H), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if strip is not None:
        out[:, int(round(strip[0] * W)):int(round(strip[1] * W))] = 0
    return out
