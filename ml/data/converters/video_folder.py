"""Your own recordings: a folder of videos plus a labels CSV.

labels.csv columns: video, subject_id, exercise_id, side, view, and optionally
rep_starts / rep_ends (semicolon-separated frame numbers) and score (0-1).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ml.data.extract_pose import extract_cached
from ml.data.normalize import resample
from ml.schema import FPS, PHASE_INDEX, UNKNOWN, Clip


def _frames(cell) -> list[int]:
    return [int(x) for x in str(cell).split(";") if str(x).strip().isdigit()]


def convert(root: Path, cfg: dict) -> list[Clip]:
    labels = pd.read_csv(root / cfg.get("labels", "labels.csv"))
    clips: list[Clip] = []
    for _, r in labels.iterrows():
        lms, fps, aspect = extract_cached(root / r["video"], root / "mediapipe_cache")
        t = len(lms)
        starts, ends = _frames(r.get("rep_starts", "")), _frames(r.get("rep_ends", ""))
        if starts and len(starts) == len(ends):
            phase = np.full(t, PHASE_INDEX["rest"], np.int8)
            active = np.zeros(t, np.int8)
            for a, b in zip(starts, ends):
                phase[a:b + 1], active[a:b + 1] = UNKNOWN, 1
        else:
            phase, active = np.full(t, UNKNOWN, np.int8), np.full(t, UNKNOWN, np.int8)
        score = np.full(t, float(r["score"]) if "score" in r and pd.notna(r["score"]) else np.nan, np.float32)
        clips.append(Clip(
            clip_id=f"own_{Path(r['video']).stem}", dataset="video_folder", subject_id=str(r["subject_id"]),
            exercise_id=r["exercise_id"], landmarks=resample(lms, fps, FPS), side=r.get("side", "left"),
            view=r.get("view", "side"), aspect=aspect, phase=resample(phase, fps, FPS, "nearest"),
            active=resample(active, fps, FPS, "nearest"), score=resample(score, fps, FPS, "nearest"),
            meta={"source": "mediapipe"},
        ))
    return clips
