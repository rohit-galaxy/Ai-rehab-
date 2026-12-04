"""KIMORE (Capecci et al., 2019): low-back rehab exercises with clinical quality scores.

78 subjects (healthy experts/non-experts, back pain, Parkinson's, stroke) x 5 exercises.
Each subject/exercise folder has Kinect v2 joints and, in the full release, RGB video.
The clinical total score (TS, 0-50) becomes the per-frame quality target.

Expected layout:
    <root>/<group>/<subgroup>/<subject>/Es<k>/Raw/JointPosition*.csv
    <root>/<group>/<subgroup>/<subject>/Es<k>/Raw/*.avi|*.mp4   (optional RGB)
    <root>/<group>/<subgroup>/<subject>/Es<k>/Label/ClinicalAssessment*.xlsx
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ml.data.extract_pose import extract_cached
from ml.data.kinect import kinect_to_mediapipe
from ml.data.normalize import resample
from ml.schema import FPS, UNKNOWN, Clip

EXERCISE_MAP = {
    1: "shoulder_flexion",  # lifting of the arms: overlaps an app exercise
    2: "lateral_tilt",
    3: "trunk_rotation",
    4: "pelvis_rotation",
    5: "squat",
}
KINECT_FPS = 30.0
TS_MAX = 50.0


def _score(label_dir: Path, k: int) -> float:
    files = list(label_dir.glob("ClinicalAssessment*.xls*"))
    if not files:
        return float("nan")
    df = pd.read_excel(files[0])
    col = next((c for c in df.columns if "TS" in str(c) and str(k) in str(c)), None)
    return float(df[col].iloc[0]) / TS_MAX if col is not None else float("nan")


def _kinect_joints(raw: Path) -> np.ndarray | None:
    files = sorted(raw.glob("JointPosition*.csv"))
    if not files:
        return None
    vals = pd.read_csv(files[0], header=None).dropna(axis=1, how="all").to_numpy(np.float32)
    # Rows hold 25 joints x (x, y, z, tracking_state).
    return vals.reshape(len(vals), 25, -1)[..., :3]


def convert(root: Path, cfg: dict) -> list[Clip]:
    prefer_rgb = cfg.get("prefer_rgb", True)
    clips: list[Clip] = []
    for es in sorted(root.glob("**/Es[1-5]")):
        k = int(es.name[2])
        subject = es.parent.name
        group = es.parent.parent.name
        raw = es / "Raw"
        videos = sorted([*raw.glob("*.mp4"), *raw.glob("*.avi")])
        if prefer_rgb and videos:
            lms, fps, aspect = extract_cached(videos[0], root / "mediapipe_cache")
            source = "mediapipe"
        else:
            joints = _kinect_joints(raw)
            if joints is None:
                continue
            lms, fps, aspect, source = kinect_to_mediapipe(joints), KINECT_FPS, 1.0, "kinect"
        lms = resample(lms, fps, FPS)
        t = len(lms)
        s = _score(es / "Label", k)
        clips.append(Clip(
            clip_id=f"kimore_{group}_{subject}_es{k}", dataset="kimore", subject_id=f"kimore_{subject}",
            exercise_id=EXERCISE_MAP[k], landmarks=lms, side="left", view="front", aspect=aspect,
            # Continuous recordings with no rep segmentation: only the clip-level score is known.
            active=np.full(t, UNKNOWN, np.int8), score=np.full(t, s, np.float32),
            meta={"source": source, "group": group},
        ))
    return clips
