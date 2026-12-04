from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ml.data.dataset import WindowDataset
from ml.schema import Clip


def device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def subsample_subjects(clips: list[Clip], fraction: float, seed: int) -> list[Clip]:
    """Label-scarcity experiments drop whole subjects, never windows, to avoid optimistic results."""
    if fraction >= 1:
        return clips
    subjects = sorted({c.subject_id for c in clips})
    rng = np.random.default_rng(seed)
    keep = set(rng.choice(subjects, size=max(1, round(len(subjects) * fraction)), replace=False))
    return [c for c in clips if c.subject_id in keep]


def loader(clips: list[Clip], window: dict, batch_size: int, train: bool, seed: int, max_windows: int | None = None) -> DataLoader:
    ds = WindowDataset(clips, window["length"], window["stride"], window["min_fault_frames"], train=train, seed=seed)
    if max_windows and len(ds) > max_windows:
        idx = np.random.default_rng(seed).choice(len(ds), max_windows, replace=False)
        ds = Subset(ds, idx.tolist())
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=0, drop_last=train and len(ds) > batch_size)
