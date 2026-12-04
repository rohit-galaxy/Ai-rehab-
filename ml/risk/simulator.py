"""Documented patient simulator. There is no public dataset of this kind, so every number
downstream is on SIMULATED patients and must be reported as such (see the model card).

Each patient has latent motivation that decays or recovers; pain follows a recovery curve plus
flare-ups; bad pain days and low motivation raise dropout. Dropout stops all activity.
"""

from __future__ import annotations

import numpy as np

from app.ai.risk import Day


def simulate_patient(rng: np.random.Generator, n_days: int) -> tuple[list[Day], int]:
    """Returns (days, surgery_day_at_start)."""
    motivation = rng.beta(4, 2)
    drift = rng.normal(-0.004, 0.01)
    skill = rng.uniform(45, 85)
    pain_base = rng.uniform(4, 7)
    surgery0 = int(rng.integers(3, 30))
    flare_until, dropped = -1, False
    days: list[Day] = []
    for t in range(n_days):
        recovery = pain_base * np.exp(-(surgery0 + t) / 35)
        if rng.random() < 0.04:
            flare_until = t + int(rng.integers(2, 5))
        flare = 2.5 if t <= flare_until else 0.0
        pain = float(np.clip(recovery + flare + rng.normal(0, 0.7), 0, 10))
        motivation = float(np.clip(motivation + drift + rng.normal(0, 0.03) - (0.03 if pain > 6.5 else 0), 0.02, 0.98))
        if not dropped and (motivation < 0.18 and rng.random() < 0.25):
            dropped = True
        if dropped:
            days.append(Day())
            continue
        does = rng.random() < motivation
        if not does:
            days.append(Day())
            continue
        form = float(np.clip(rng.normal(skill + 0.15 * t, 10), 10, 100))
        before = int(round(np.clip(pain + rng.normal(0, 0.5), 0, 10)))
        after = int(round(np.clip(pain + rng.normal(0.6, 0.6) + (0.5 if form < 50 else 0), 0, 10)))
        days.append(Day(done=rng.random() < 0.85, session=True, form=form, pain_before=before, pain_after=after))
    return days, surgery0


def dropout_label(days: list[Day], t: int, horizon: int = 7) -> int | None:
    """1 if the patient does nothing in days t+1..t+horizon. None when the future isn't observed."""
    future = days[t + 1:t + 1 + horizon]
    if len(future) < horizon:
        return None
    return int(not any(d.session for d in future))
