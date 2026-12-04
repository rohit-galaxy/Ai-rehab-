"""Exercise-agnostic hand-crafted features for the LightGBM baseline.

Angles for both body sides are computed so the model has to recognise the
exercise itself, like the neural models, instead of being told which joints matter.
"""

from __future__ import annotations

import numpy as np

from ml.data.normalize import angle_at, angle_from_vertical, normalize_window
from ml.schema import BODY_JOINTS, Clip

B = {lm: i for i, lm in enumerate(BODY_JOINTS)}
SIDES = {"l": dict(sh=11, el=13, wr=15, hip=23, kn=25, an=27), "r": dict(sh=12, el=14, wr=16, hip=24, kn=26, an=28)}

FRAME_FEATURES = [
    *(f"{n}_{s}" for s in "lr" for n in ("knee", "hip", "shoulder", "elbow", "leg_vert", "wrist_y", "ankle_y", "vis")),
    "trunk_vert", "torso_horiz",
]


def frame_features(body: np.ndarray) -> np.ndarray:
    """body: (T, 17, 4) normalised -> (T, len(FRAME_FEATURES))."""
    p = body[..., :2]
    cols = []
    for s in "lr":
        j = {k: B[v] for k, v in SIDES[s].items()}
        cols += [
            angle_at(p[:, j["hip"]], p[:, j["kn"]], p[:, j["an"]]),
            angle_at(p[:, j["sh"]], p[:, j["hip"]], p[:, j["kn"]]),
            angle_at(p[:, j["hip"]], p[:, j["sh"]], p[:, j["el"]]),
            angle_at(p[:, j["sh"]], p[:, j["el"]], p[:, j["wr"]]),
            angle_from_vertical(p[:, j["hip"]], p[:, j["an"]]),
            p[:, j["wr"], 1],
            p[:, j["an"], 1],
            body[:, [j["sh"], j["el"], j["wr"], j["hip"], j["kn"], j["an"]], 3].mean(1),
        ]
    sho = (p[:, B[11]] + p[:, B[12]]) / 2
    cols.append(angle_from_vertical(sho, np.zeros_like(sho)))
    # Lying vs standing: angle of the torso from horizontal.
    cols.append(90 - cols[-1])
    return np.stack(cols, axis=1).astype(np.float32)


def window_features(body: np.ndarray) -> np.ndarray:
    f = frame_features(body)
    vel = np.abs(np.diff(f, axis=0)).mean(0)
    return np.concatenate([f.mean(0), f.std(0), f.min(0), f.max(0), f.max(0) - f.min(0), f[-1] - f[0], vel])


def clip_frame_features(clip: Clip, context: int = 15) -> np.ndarray:
    """Per-frame features with centred rolling context, for the phase classifier."""
    body = normalize_window(clip.landmarks, clip.aspect)
    f = frame_features(body)
    t = len(f)
    vel = np.gradient(f, axis=0)
    pad = context // 2
    fp = np.pad(f, ((pad, pad), (0, 0)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(fp, context, axis=0)[:t]
    return np.concatenate([f, vel, win.mean(-1), win.std(-1), f - win.min(-1), win.max(-1) - f], axis=1)
