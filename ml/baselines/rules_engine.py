"""Offline port of `ExerciseEngine` (frontend/src/exercises/engine.ts).

It is the bottom rung of the baseline ladder: the neural model has to beat this
on the same frozen test set before it is allowed out of shadow mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ml.exercises import SPECS, JOINT_LM, compute_angles
from ml.schema import FAULT_INDEX, PHASE_INDEX, Clip

REST_BELOW = 0.2
MOVE_ABOVE = 0.35
HOLD_EXIT_BELOW = 0.85
MIN_VISIBILITY = 0.6
FAULT_FRAMES = 4


@dataclass
class RulesOutput:
    phase: np.ndarray  # (T,) PHASE_INDEX, rest while not visible
    faults: np.ndarray  # (T,) bitmask of active (debounced) faults
    reps: list[dict] = field(default_factory=list)  # {start, end, correct, faults, max_progress}

    @property
    def rep_count(self) -> int:
        return len(self.reps)

    @property
    def form_score(self) -> float:
        return 0.0 if not self.reps else sum(r["correct"] for r in self.reps) / len(self.reps)


def run_rules(clip: Clip, exercise_id: str | None = None) -> RulesOutput:
    """Replays the engine frame by frame. `exercise_id` lets callers force a spec (the engine has no recognition)."""
    spec = SPECS[exercise_id or clip.exercise_id]
    lms = clip.landmarks
    side = clip.side
    angles = compute_angles(spec, lms, side, clip.aspect)
    joints = {n for a in spec.angles.values() for n in a.joints}
    vis = lms[:, [JOINT_LM[side][n] for n in joints], 3].mean(axis=1)
    progress = (angles[spec.rep_angle] - spec.start) / (spec.target - spec.start)

    t_total = clip.n_frames
    phase_out = np.zeros(t_total, np.int8)
    fault_out = np.zeros(t_total, np.int32)
    hold_frames = spec.hold_seconds * clip.fps
    state, hold_start, hold_ok = "waiting", 0, False
    rep_start, rep_faults, rep_max = 0, set(), 0.0
    streak = {r.id: 0 for r in spec.rules}
    reps: list[dict] = []

    for t in range(t_total):
        if vis[t] < MIN_VISIBILITY:
            streak = dict.fromkeys(streak, 0)
            phase_out[t] = PHASE_INDEX["rest" if state in ("waiting", "rest") else state]
            continue
        p = float(progress[t])
        rep_max = max(rep_max, p)
        if state in ("waiting", "rest"):
            if p < REST_BELOW:
                state = "rest"
            elif state == "rest" and p > MOVE_ABOVE:
                state, rep_start, rep_faults, rep_max, hold_ok = "moving", t, set(), p, False
        elif state == "moving":
            if p >= 1:
                state, hold_start, hold_ok = "hold", t, hold_frames == 0
            elif p < REST_BELOW:
                # The engine's `partial` event: the movement never reached the target.
                fault_out[rep_start:t] |= 1 << FAULT_INDEX["incomplete_rom"]
                state = "rest"
        elif state == "hold":
            if not hold_ok and t - hold_start >= hold_frames:
                hold_ok = True
            if p < HOLD_EXIT_BELOW:
                state = "returning"
        elif state == "returning":
            if p >= 1 and not hold_ok:
                state, hold_start = "hold", t
            elif p < REST_BELOW:
                faults = sorted(rep_faults)
                reps.append({"start": rep_start, "end": t, "correct": not faults and hold_ok,
                             "faults": faults, "hold_ok": hold_ok, "max_progress": rep_max})
                state = "rest"

        frame_angles = {k: float(v[t]) for k, v in angles.items()}
        mask = 0
        for rule in spec.rules:
            failing = state in rule.phases and rule.fault(frame_angles, lms[t], side, clip.aspect)
            streak[rule.id] = streak[rule.id] + 1 if failing else 0
            if streak[rule.id] >= FAULT_FRAMES:
                mask |= 1 << FAULT_INDEX[rule.id]
                rep_faults.add(rule.id)
        phase_out[t] = PHASE_INDEX["rest" if state == "waiting" else state]
        fault_out[t] = mask

    return RulesOutput(phase=phase_out, faults=fault_out, reps=reps)
