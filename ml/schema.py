"""The `pose_v2` contract shared by converters, training, ONNX export and the browser.

Any change here must be mirrored in `frontend/src/ai/poseSchema.ts` and bumps FEATURE_VERSION.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FEATURE_VERSION = "pose_v2"
FPS = 30.0
N_LANDMARKS = 33
# x, y, z, visibility as produced by MediaPipe PoseLandmarker.
N_CHANNELS = 4

# BlazePose indices.
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_HEEL, R_HEEL = 29, 30
L_FOOT, R_FOOT = 31, 32

# Body joints fed to the models; face and hand landmarks are too noisy to help.
BODY_JOINTS: list[int] = [
    NOSE,
    L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST,
    L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE, L_HEEL, R_HEEL, L_FOOT, R_FOOT,
]
N_BODY = len(BODY_JOINTS)

# Left/right swap over all 33 landmarks, used for mirroring.
MIRROR_PERM: list[int] = list(range(N_LANDMARKS))
for _l, _r in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
               (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]:
    MIRROR_PERM[_l], MIRROR_PERM[_r] = _r, _l

# Skeleton graph over BODY_JOINTS positions (used by ST-GCN).
_EDGES_LM = [
    (NOSE, L_SHOULDER), (NOSE, R_SHOULDER), (L_SHOULDER, R_SHOULDER),
    (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
    (L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP), (L_HIP, R_HIP),
    (L_HIP, L_KNEE), (L_KNEE, L_ANKLE), (L_ANKLE, L_HEEL), (L_HEEL, L_FOOT), (L_ANKLE, L_FOOT),
    (R_HIP, R_KNEE), (R_KNEE, R_ANKLE), (R_ANKLE, R_HEEL), (R_HEEL, R_FOOT), (R_ANKLE, R_FOOT),
]
BODY_EDGES: list[tuple[int, int]] = [(BODY_JOINTS.index(a), BODY_JOINTS.index(b)) for a, b in _EDGES_LM]

# The app's exercises come first so their class ids are stable across dataset additions.
APP_EXERCISES: list[str] = [
    "straight_leg_raise", "heel_slides", "mini_squat", "shoulder_flexion",
    "shoulder_abduction", "hip_abduction", "glute_bridge", "bird_dog",
]
# Extra classes contributed by public datasets; only used as auxiliary targets.
EXTRA_EXERCISES: list[str] = [
    "arm_abduction", "arm_vw", "push_ups", "leg_abduction", "leg_lunge", "squat",
    "lateral_tilt", "trunk_rotation", "pelvis_rotation", "standing_shoulder_extension",
    "standing_shoulder_scaption", "deep_squat", "hurdle_step", "inline_lunge",
    "side_lunge", "sit_to_stand", "standing_active_slr", "shoulder_ir_er", "other",
]
EXERCISES: list[str] = APP_EXERCISES + EXTRA_EXERCISES
EXERCISE_INDEX = {e: i for i, e in enumerate(EXERCISES)}

# Frame phases; the engine's `waiting` collapses into `rest`.
PHASES: list[str] = ["rest", "moving", "hold", "returning"]
PHASE_INDEX = {p: i for i, p in enumerate(PHASES)}

# Must match the `FormRule.id`s in frontend/src/exercises/definitions so cues stay wired.
FAULTS: list[str] = [
    "knee_bent", "trunk_lean", "too_deep", "elbow_bent", "feet_too_far",
    "heel_lifted", "arm_not_raised", "incomplete_rom",
]
FAULT_INDEX = {f: i for i, f in enumerate(FAULTS)}

UNKNOWN = -1


@dataclass
class Clip:
    """One recording in pose_v2. Per-frame label arrays use UNKNOWN / NaN where a dataset has no label."""

    clip_id: str
    dataset: str
    subject_id: str
    exercise_id: str
    landmarks: np.ndarray  # (T, 33, 4) float32, MediaPipe image-normalised coordinates
    side: str = "left"
    view: str = "side"
    aspect: float = 16 / 9
    fps: float = FPS
    phase: np.ndarray | None = None  # (T,) int8 PHASE_INDEX or UNKNOWN
    active: np.ndarray | None = None  # (T,) int8 1 inside a rep, 0 at rest, UNKNOWN
    faults: np.ndarray | None = None  # (T,) int32 bitmask over FAULTS
    faults_known: bool = False
    score: np.ndarray | None = None  # (T,) float32 quality in [0, 1], NaN if unknown
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        t = self.landmarks.shape[0]
        self.landmarks = self.landmarks.astype(np.float32, copy=False)
        if self.phase is None:
            self.phase = np.full(t, UNKNOWN, np.int8)
        if self.active is None:
            self.active = np.where(self.phase >= 0, (self.phase != PHASE_INDEX["rest"]).astype(np.int8), UNKNOWN).astype(np.int8)
        if self.faults is None:
            self.faults = np.zeros(t, np.int32)
        if self.score is None:
            self.score = np.full(t, np.nan, np.float32)

    @property
    def n_frames(self) -> int:
        return int(self.landmarks.shape[0])

    def validate(self) -> None:
        t = self.n_frames
        assert self.landmarks.shape == (t, N_LANDMARKS, N_CHANNELS), self.landmarks.shape
        for name in ("phase", "active", "faults", "score"):
            arr = getattr(self, name)
            assert arr.shape == (t,), f"{self.clip_id}: {name} has shape {arr.shape}, expected ({t},)"
        assert self.exercise_id in EXERCISE_INDEX, f"unknown exercise {self.exercise_id}"
        assert self.side in ("left", "right") and self.view in ("side", "front")


def faults_to_mask(names: list[str]) -> int:
    m = 0
    for n in names:
        m |= 1 << FAULT_INDEX[n]
    return m


def mask_to_faults(mask: int) -> list[str]:
    return [f for i, f in enumerate(FAULTS) if mask & (1 << i)]
