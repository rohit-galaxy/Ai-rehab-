"""Sliding-window PyTorch dataset over pose_v2 clips, with label masking and augmentation."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from ml.data.normalize import normalize_window
from ml.schema import BODY_JOINTS, EXERCISE_INDEX, FAULTS, MIRROR_PERM, N_BODY, UNKNOWN, Clip

BODY_MIRROR = [BODY_JOINTS.index(MIRROR_PERM[j]) for j in BODY_JOINTS]


def window_labels(clip: Clip, a: int, length: int, min_fault_frames: int) -> dict[str, np.ndarray]:
    t = clip.n_frames
    idx = np.clip(np.arange(a, a + length), 0, t - 1)
    pad = np.arange(a, a + length) >= t
    phase = clip.phase[idx].astype(np.int64)
    active = clip.active[idx].astype(np.float32)
    phase[pad] = UNKNOWN
    active[pad] = UNKNOWN
    score_frames = clip.score[idx][~pad]
    known = score_frames[~np.isnan(score_frames)]
    score = np.float32(known.mean()) if len(known) >= length // 4 else np.float32(np.nan)
    if clip.faults_known:
        bits = clip.faults[idx][~pad]
        counts = np.array([((bits >> i) & 1).sum() for i in range(len(FAULTS))])
        faults = (counts >= min_fault_frames).astype(np.float32)
    else:
        faults = np.full(len(FAULTS), UNKNOWN, np.float32)
    return {"phase": phase, "active": active, "score": np.array(score, np.float32), "faults": faults}


def features(clip: Clip, a: int, length: int) -> np.ndarray:
    idx = np.clip(np.arange(a, a + length), 0, clip.n_frames - 1)
    return normalize_window(clip.landmarks[idx], clip.aspect)


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """x: (T, 17, 4) normalised. Rotation, mirroring, jitter and joint dropout."""
    x = x.copy()
    if rng.random() < 0.5:
        x = x[:, BODY_MIRROR]
        x[..., 0] *= -1
    th = np.radians(rng.normal(0, 6))
    c, s = np.cos(th), np.sin(th)
    xy = x[..., :2].copy()
    x[..., 0] = c * xy[..., 0] - s * xy[..., 1]
    x[..., 1] = s * xy[..., 0] + c * xy[..., 1]
    x[..., :3] *= rng.uniform(0.9, 1.1)
    x[..., :3] += rng.normal(0, 0.015, x[..., :3].shape)
    if rng.random() < 0.3:
        joints = rng.choice(N_BODY, size=int(rng.integers(1, 4)), replace=False)
        x[:, joints, 3] *= rng.uniform(0, 0.4)
        x[:, joints, :3] += rng.normal(0, 0.1, (x.shape[0], len(joints), 3))
    return x


class WindowDataset(Dataset):
    def __init__(self, clips: list[Clip], length: int = 64, stride: int = 16, min_fault_frames: int = 4,
                 train: bool = False, seed: int = 0):
        self.clips = clips
        self.length = length
        self.min_fault_frames = min_fault_frames
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.index: list[tuple[int, int]] = []
        for ci, c in enumerate(clips):
            last = max(0, c.n_frames - length)
            starts = list(range(0, last + 1, stride))
            if starts[-1] != last:
                starts.append(last)
            self.index += [(ci, a) for a in starts]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        ci, a = self.index[i]
        clip = self.clips[ci]
        x = features(clip, a, self.length)
        if self.train:
            x = augment(x, self.rng)
        y = window_labels(clip, a, self.length, self.min_fault_frames)
        return {
            "x": torch.from_numpy(np.ascontiguousarray(x, np.float32)),
            "exercise": torch.tensor(EXERCISE_INDEX[clip.exercise_id]),
            "phase": torch.from_numpy(y["phase"]),
            "active": torch.from_numpy(y["active"]),
            "score": torch.from_numpy(y["score"]),
            "faults": torch.from_numpy(y["faults"]),
        }
