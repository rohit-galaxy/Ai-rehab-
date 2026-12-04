"""REHAB24-6 (Cernek et al., 2024; Zenodo record 13305826).

10 subjects x 6 exercises, recorded by two RGB cameras with per-repetition
segmentation and correct/incorrect labels. We re-run MediaPipe on the RGB videos.

Expected layout (override paths/columns in ml/params.yaml if the release differs):
    <root>/videos/Ex<k>/<video_id>-Camera17-30fps.mp4             (horizontal camera)
    <root>/videos/Ex<k>/<video_id>-Camera18-30fps-transposed.mp4  (vertical camera, orthogonal view)
    <root>/Segmentation.csv  with one row per repetition (';'-separated)
Each camera becomes its own clip; both share the subject, so they land in the same split.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ml.data.converters import require_columns
from ml.data.extract_pose import extract_cached
from ml.data.normalize import resample
from ml.schema import FPS, PHASE_INDEX, UNKNOWN, Clip

EXERCISE_MAP = {
    1: ("shoulder_abduction", "front"),  # arm abduction: overlaps an app exercise
    2: ("arm_vw", "front"),
    3: ("push_ups", "side"),
    4: ("hip_abduction", "front"),  # leg abduction: overlaps an app exercise
    5: ("leg_lunge", "side"),
    6: ("squat", "side"),
}

DEFAULT_COLUMNS = {
    "video": "video_id",
    "subject": "person_id",
    "exercise": "exercise_id",
    "start": "first_frame",
    "end": "last_frame",
    "correct": "correctness",
}


def convert(root: Path, cfg: dict) -> list[Clip]:
    cols = {**DEFAULT_COLUMNS, **cfg.get("columns", {})}
    seg = pd.read_csv(root / cfg.get("segmentation", "Segmentation.csv"), sep=None, engine="python")
    require_columns(seg, cols, "REHAB24-6")
    video_dir = root / cfg.get("videos", "videos")
    cache = root / "mediapipe_cache"
    clips: list[Clip] = []
    for video_id, reps in seg.groupby(cols["video"]):
        paths = sorted(video_dir.glob(f"**/{video_id}[-.]*.mp4")) or sorted(video_dir.glob(f"**/{video_id}.*"))
        paths = [p for p in paths if cfg.get("camera_match", "") in p.name]
        for path in paths:
            _clip_from(path, video_id, reps, cols, cache, clips)
    return clips


def _view(orientation: str, camera17: bool) -> str:
    """Camera 18 is orthogonal to camera 17, so front<->side swap; half-profile counts as front."""
    o = str(orientation).strip().lower()
    cam17 = "side" if o in ("side", "profile") else "front"
    return cam17 if camera17 else ("front" if cam17 == "side" else "side")


def _clip_from(path: Path, video_id, reps, cols: dict, cache: Path, clips: list[Clip]) -> None:
    if True:
        ex_id, _ = EXERCISE_MAP[int(reps[cols["exercise"]].iloc[0])]
        orient = reps["cam17_orientation"].iloc[0] if "cam17_orientation" in reps else "front"
        view = _view(orient, "Camera17" in path.name)
        lms, fps, aspect = extract_cached(path, cache)
        t = len(lms)
        phase = np.full(t, PHASE_INDEX["rest"], np.int8)
        active = np.zeros(t, np.int8)
        score = np.full(t, np.nan, np.float32)
        for _, r in reps.iterrows():
            a, b = int(r[cols["start"]]), min(int(r[cols["end"]]), t - 1)
            # Segmentation gives rep extent but not the moving/hold/returning split.
            phase[a:b + 1] = UNKNOWN
            active[a:b + 1] = 1
            score[a:b + 1] = float(r[cols["correct"]])
        clips.append(Clip(
            clip_id=f"rehab24_{path.stem}", dataset="rehab24_6", subject_id=f"rehab24_{reps[cols['subject']].iloc[0]}",
            exercise_id=ex_id, landmarks=resample(lms, fps, FPS), side=_moving_side(lms), view=view, aspect=aspect,
            phase=resample(phase, fps, FPS, "nearest"), active=resample(active, fps, FPS, "nearest"),
            score=resample(score, fps, FPS, "nearest"), meta={"source": "mediapipe", "video": path.name},
        ))


def _moving_side(lms: np.ndarray) -> str:
    """The limb with more wrist+ankle motion is the exercising side."""
    left = lms[:, [15, 27], :2].std(axis=0).sum()
    right = lms[:, [16, 28], :2].std(axis=0).sum()
    return "left" if left >= right else "right"
