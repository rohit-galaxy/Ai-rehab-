"""Resampling, normalisation and geometric helpers for pose_v2.

`normalize_window` is the exact transform the browser applies before inference
(`frontend/src/ai/poseSchema.ts`), so keep the two in lockstep.
"""

from __future__ import annotations

import numpy as np

from ml.schema import BODY_JOINTS, FPS, L_HIP, L_SHOULDER, MIRROR_PERM, R_HIP, R_SHOULDER

MIN_TORSO = 1e-3


def resample(arr: np.ndarray, src_fps: float, dst_fps: float = FPS, kind: str = "linear") -> np.ndarray:
    """Resample along axis 0. `kind="nearest"` is for label arrays."""
    if abs(src_fps - dst_fps) < 1e-6 or len(arr) < 2:
        return arr
    t_src = np.arange(len(arr)) / src_fps
    n_dst = int(np.floor(t_src[-1] * dst_fps + 1e-9)) + 1
    t_dst = np.arange(n_dst) / dst_fps
    if kind == "nearest":
        idx = np.clip(np.round(t_dst * src_fps).astype(int), 0, len(arr) - 1)
        return arr[idx]
    flat = arr.reshape(len(arr), -1).astype(np.float64)
    out = np.empty((n_dst, flat.shape[1]))
    for c in range(flat.shape[1]):
        out[:, c] = np.interp(t_dst, t_src, flat[:, c])
    return out.reshape((n_dst,) + arr.shape[1:]).astype(arr.dtype)


def mirror(landmarks: np.ndarray) -> np.ndarray:
    """Horizontal flip: swaps left/right landmarks and reflects x around 0.5."""
    out = landmarks[:, MIRROR_PERM].copy()
    out[..., 0] = 1.0 - out[..., 0]
    return out


def normalize_window(landmarks: np.ndarray, aspect: float) -> np.ndarray:
    """(T, 33, 4) image coords -> (T, 17, 4) body-centric features.

    x is rescaled by the frame aspect so angles are undistorted, each frame is centred
    on its hip midpoint, and the window is scaled by its median torso length.
    Visibility passes through unchanged.
    """
    lm = landmarks.astype(np.float32).copy()
    lm[..., 0] *= aspect
    hip = (lm[:, L_HIP, :3] + lm[:, R_HIP, :3]) / 2
    sho = (lm[:, L_SHOULDER, :3] + lm[:, R_SHOULDER, :3]) / 2
    torso = np.linalg.norm((sho - hip)[:, :2], axis=-1)
    scale = max(float(np.median(torso)), MIN_TORSO)
    body = lm[:, BODY_JOINTS]
    body[..., :3] = (body[..., :3] - hip[:, None, :]) / scale
    return body


def angle_at(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle at vertex b (degrees) for (..., 2) arrays; matches `angleAt` in geometry.ts."""
    v1, v2 = a - b, c - b
    dot = (v1 * v2).sum(-1)
    mag = np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1)
    cos = np.clip(np.divide(dot, mag, out=np.zeros_like(dot), where=mag > 0), -1, 1)
    return np.degrees(np.arccos(cos))


def angle_from_vertical(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    return np.degrees(np.abs(np.arctan2(d[..., 0], d[..., 1])))
