"""UI-PRMD (Vakanski et al., 2018): 10 rehab movements, 10 subjects, correct vs incorrect.

Skeleton-only (Kinect v2 + Vicon), already segmented into single repetitions.
Converted through the Kinect projection, so every clip carries `source="kinect"`.

Expected layout:
    <root>/Segmented Movements/Kinect/Positions/m01_s01_e01_positions.txt
    <root>/Incorrect Segmented Movements/Kinect/Positions/m01_s01_e01_positions_inc.txt
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ml.data.kinect import KINECT_V2, kinect_to_mediapipe
from ml.schema import Clip

MOVEMENTS = {
    1: ("deep_squat", "front"), 2: ("hurdle_step", "front"), 3: ("inline_lunge", "front"),
    4: ("side_lunge", "front"), 5: ("sit_to_stand", "side"), 6: ("standing_active_slr", "side"),
    7: ("shoulder_abduction", "front"),  # overlaps an app exercise
    8: ("standing_shoulder_extension", "side"), 9: ("shoulder_ir_er", "front"),
    10: ("standing_shoulder_scaption", "front"),
}
PATTERN = re.compile(r"m(\d+)_s(\d+)_e(\d+)_positions(_inc)?\.txt")
# UI-PRMD Kinect files list the first 22 Kinect v2 joints.
JOINTS = KINECT_V2[:22]


def convert(root: Path, cfg: dict) -> list[Clip]:
    clips: list[Clip] = []
    for path in sorted(root.glob("**/Kinect/Positions/*.txt")):
        m = PATTERN.match(path.name)
        if not m:
            continue
        mov, subj, ep, inc = int(m[1]), int(m[2]), int(m[3]), bool(m[4])
        vals = np.loadtxt(path, delimiter=",", dtype=np.float32)
        joints = vals.reshape(len(vals), len(JOINTS), 3)
        ex_id, view = MOVEMENTS[mov]
        lms = kinect_to_mediapipe(joints, JOINTS, view=view)
        t = len(lms)
        clips.append(Clip(
            clip_id=f"uiprmd_m{mov:02d}_s{subj:02d}_e{ep:02d}{'_inc' if inc else ''}", dataset="ui_prmd",
            subject_id=f"uiprmd_s{subj:02d}", exercise_id=ex_id, landmarks=lms, side="left", view=view, aspect=1.0,
            active=np.ones(t, np.int8), score=np.full(t, 0.0 if inc else 1.0, np.float32),
            meta={"source": "kinect", "fps_assumed": 30},
        ))
    return clips
