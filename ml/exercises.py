"""Python mirror of frontend/src/exercises/definitions, used by the rules baseline and synthetic data.

Angles are computed on aspect-corrected image coordinates exactly like `computeAngle` in engine.ts.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ml.data.normalize import angle_at, angle_from_vertical

JOINT_LM = {
    "left": {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "knee": 25, "ankle": 27, "heel": 29, "footIndex": 31},
    "right": {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24, "knee": 26, "ankle": 28, "heel": 30, "footIndex": 32},
}


def opposite(side: str) -> str:
    return "right" if side == "left" else "left"


@dataclass(frozen=True)
class AngleSpec:
    kind: str  # "joint" | "vertical"
    joints: tuple[str, ...]


# Rule signature: (angles at this frame, raw landmarks (33,4), side, aspect) -> True when the form is WRONG.
RuleFn = Callable[[dict[str, float], np.ndarray, str, float], bool]


@dataclass(frozen=True)
class Rule:
    id: str
    fault: RuleFn
    phases: tuple[str, ...] = ("moving", "hold", "returning")


@dataclass(frozen=True)
class ExerciseSpec:
    id: str
    view: str
    angles: dict[str, AngleSpec]
    rep_angle: str
    start: float
    target: float
    hold_seconds: float
    rules: list[Rule] = field(default_factory=list)
    posture: str = "standing"


def _arm_not_raised(_a, lms, side, aspect) -> bool:
    o = JOINT_LM[opposite(side)]
    p = lms[:, :2] * np.array([aspect, 1.0])
    return float(angle_at(p[o["hip"]], p[o["shoulder"]], p[o["elbow"]])) < 140


def _heel_lifted(_a, lms, side, _aspect) -> bool:
    j = JOINT_LM[side]
    return float(lms[j["ankle"], 1]) < float(lms[j["hip"], 1]) - 0.06


J = lambda *names: AngleSpec("joint", names)  # noqa: E731
V = lambda a, b: AngleSpec("vertical", (a, b))  # noqa: E731

SPECS: dict[str, ExerciseSpec] = {
    s.id: s
    for s in [
        ExerciseSpec("straight_leg_raise", "side", {"hip": J("shoulder", "hip", "knee"), "knee": J("hip", "knee", "ankle")},
                     "hip", 175, 145, 3, [Rule("knee_bent", lambda a, *_: a["knee"] < 160)], "supine"),
        ExerciseSpec("heel_slides", "side", {"knee": J("hip", "knee", "ankle")},
                     "knee", 170, 100, 2, [Rule("heel_lifted", _heel_lifted)], "supine"),
        ExerciseSpec("mini_squat", "side", {"knee": J("hip", "knee", "ankle"), "trunk": V("shoulder", "hip")},
                     "knee", 170, 140, 2,
                     [Rule("trunk_lean", lambda a, *_: a["trunk"] > 35), Rule("too_deep", lambda a, *_: a["knee"] < 100)]),
        ExerciseSpec("shoulder_flexion", "side",
                     {"shoulder": J("hip", "shoulder", "elbow"), "elbow": J("shoulder", "elbow", "wrist"), "trunk": V("shoulder", "hip")},
                     "shoulder", 20, 150, 2,
                     [Rule("elbow_bent", lambda a, *_: a["elbow"] < 145), Rule("trunk_lean", lambda a, *_: a["trunk"] > 15)]),
        ExerciseSpec("shoulder_abduction", "front",
                     {"shoulder": J("hip", "shoulder", "elbow"), "elbow": J("shoulder", "elbow", "wrist"), "trunk": V("shoulder", "hip")},
                     "shoulder", 20, 90, 2,
                     [Rule("elbow_bent", lambda a, *_: a["elbow"] < 145), Rule("trunk_lean", lambda a, *_: a["trunk"] > 12)]),
        ExerciseSpec("hip_abduction", "front",
                     {"leg": V("hip", "ankle"), "knee": J("hip", "knee", "ankle"), "trunk": V("shoulder", "hip")},
                     "leg", 3, 25, 2,
                     [Rule("knee_bent", lambda a, *_: a["knee"] < 160), Rule("trunk_lean", lambda a, *_: a["trunk"] > 15)]),
        ExerciseSpec("glute_bridge", "side", {"hip": J("shoulder", "hip", "knee"), "knee": J("hip", "knee", "ankle")},
                     "hip", 130, 165, 3, [Rule("feet_too_far", lambda a, *_: a["knee"] > 130)], "supine"),
        ExerciseSpec("bird_dog", "side", {"hip": J("shoulder", "hip", "knee"), "knee": J("hip", "knee", "ankle")},
                     "hip", 95, 160, 3,
                     [Rule("knee_bent", lambda a, *_: a["knee"] < 150), Rule("arm_not_raised", _arm_not_raised, ("hold",))],
                     "quadruped"),
    ]
}


def compute_angles(spec: ExerciseSpec, lms: np.ndarray, side: str, aspect: float) -> dict[str, np.ndarray]:
    """lms: (T, 33, 4). Returns {angle_name: (T,)} in degrees."""
    p = lms[..., :2] * np.array([aspect, 1.0], dtype=np.float32)
    j = JOINT_LM[side]
    out: dict[str, np.ndarray] = {}
    for name, a in spec.angles.items():
        pts = [p[:, j[n]] for n in a.joints]
        out[name] = angle_at(*pts) if a.kind == "joint" else angle_from_vertical(*pts)
    return out
