
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .data import Holistic

BODY_IDX = [0, 11, 12, 13, 14, 15, 16]
# indices into the stored 27-point face subset: lips (19..26) and brows (1..10)
FACE_SUB = [19, 20, 21, 22, 2, 4, 7, 9]


@dataclass(frozen=True)
class FeatConfig:
    normalize: bool = True       # body-frame + hand-local normalization (False = raw image coords)
    hands_local: bool = True
    face: bool = False
    velocity: bool = False       # append temporal first differences
    trim_query: bool = True      # trim idle frames of isolated query signs
    trim_margin: int = 2
    z_hands: bool = False        # experiment only: also use MediaPipe's depth z for the hand points
    z_body: bool = False         # experiment only: also use MediaPipe's depth z for the 7 body points

    def tag(self) -> str:
        return "_".join(f"{k}{int(v)}" for k, v in asdict(self).items()
                        if not (k in ("z_hands", "z_body") and not v))   # default tag unchanged


def _interp(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

    T = x.shape[0]
    flat = x.reshape(T, -1)
    valid = np.isfinite(flat).all(1)
    out = flat.copy()
    if valid.sum() == 0:
        return np.zeros_like(x), valid
    if valid.sum() < T:
        t = np.arange(T)
        for d in range(flat.shape[1]):
            out[:, d] = np.interp(t, t[valid], flat[valid, d])
    return out.reshape(x.shape), valid


def active_range(h: Holistic, margin: int = 2) -> tuple[int, int]:

    pose = h.pose[..., :2]
    sh_mid = (pose[:, 11] + pose[:, 12]) / 2
    sw = np.linalg.norm(pose[:, 11] - pose[:, 12], axis=-1)
    sw_med = np.nanmedian(sw) if np.isfinite(sw).any() else 0.2
    sy = np.nanmedian(sh_mid[:, 1]) if np.isfinite(sh_mid).any() else 0.5
    act = np.zeros(h.T, bool)
    for hand in (h.lh, h.rh):
        wy = hand[:, 0, 1]
        act |= np.isfinite(wy) & (wy < sy + 1.6 * sw_med)
    if act.sum() < 3:
        return 0, h.T
    idx = np.flatnonzero(act)
    return max(0, idx[0] - margin), min(h.T, idx[-1] + 1 + margin)


def featurize(h: Holistic, cfg: FeatConfig, is_query: bool = False) -> np.ndarray:

    lo, hi = active_range(h, cfg.trim_margin) if (is_query and cfg.trim_query) else (0, h.T)
    if cfg.z_hands or cfg.z_body:
        assert cfg.normalize and cfg.hands_local and not cfg.face, "z experiment defined for the default pipeline only"
    pose = h.pose[lo:hi, :, :3 if cfg.z_body else 2].astype(np.float32)
    lh = h.lh[lo:hi, :, :3 if cfg.z_hands else 2].astype(np.float32)
    rh = h.rh[lo:hi, :, :3 if cfg.z_hands else 2].astype(np.float32)
    face = h.face[lo:hi, :, :2].astype(np.float32)

    pose, _ = _interp(pose)
    body = pose[:, BODY_IDX]
    parts = []
    if cfg.normalize:
        center = (body[:, 1] + body[:, 2]) / 2            # with z_body: (x, y, z) of the shoulder midpoint
        sw = np.linalg.norm(body[:, 1, :2] - body[:, 2, :2], axis=-1)   # shoulder width in the image plane
        scale = np.median(sw[sw > 1e-4]) if (sw > 1e-4).any() else 0.25
        parts.append(((body - center[:, None]) / scale).reshape(len(body), -1))
    else:
        center, scale = np.zeros((len(body), 2), np.float32), 1.0
        parts.append(body.reshape(len(body), -1))

    masks = []
    for hand in (lh, rh):
        filled, valid = _interp(hand)
        if cfg.normalize and cfg.hands_local:
            rel = filled - filled[:, :1]
            size = np.linalg.norm(rel[:, 9, :2], axis=-1)  # wrist -> middle MCP (image plane)
            s = np.median(size[size > 1e-4]) if (size > 1e-4).any() else 1.0
            feat = rel / s
        elif cfg.normalize:
            feat = (filled - center[:, None]) / scale
            if not valid.any():
                feat = np.zeros_like(filled)
        else:
            feat = filled
        parts.append(feat.reshape(len(feat), -1))
        masks.append(valid.astype(np.float32)[:, None])
    if cfg.face:
        f, _ = _interp(face[:, FACE_SUB])
        nose = face[:, 0]
        nose, _ = _interp(nose[:, None])
        parts.append(((f - nose) / scale).reshape(len(f), -1) if cfg.normalize else f.reshape(len(f), -1))
    x = np.concatenate(parts + masks, axis=1)
    if cfg.velocity:
        v = np.diff(x, axis=0, prepend=x[:1])
        x = np.concatenate([x, v * 3.0], axis=1)
    return np.nan_to_num(x).astype(np.float32)
