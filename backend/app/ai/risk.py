"""Dropout-risk features and serving. Feature code is shared with ml/risk (imported there via PYTHONPATH=backend)
so training and serving cannot drift apart.

Model artifact (ml/artifacts/risk_model.txt + risk_calibration.json) is optional: without it
or without lightgbm installed, a transparent rule score is used and flagged as such.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

NAN = float("nan")
FEATURES = ["adh7", "adh14", "missed_run", "streak", "sessions14", "form_mean7", "form_trend", "pain_mean7",
            "pain_last", "pain_slope7", "pain_rising", "days_since_surgery", "pain_gain"]
ARTIFACT_DIR = Path(__file__).resolve().parents[3] / "ml" / "artifacts"
HORIZON_DAYS = 7


@dataclass
class Day:
    done: bool = False  # completed the prescribed programme
    session: bool = False  # did anything
    form: float | None = None  # mean form score 0-100
    pain_before: int | None = None
    pain_after: int | None = None


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else NAN


def _slope(ys: list[float]) -> float:
    n = len(ys)
    if n < 2:
        return 0.0
    mx, my = (n - 1) / 2, sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def features(days: list[Day], surgery_day: int = 14) -> list[float]:
    """`days` is oldest -> newest and ends today (today excluded from adherence if empty). Returns FEATURES."""
    last7, last14 = days[-7:], days[-14:]
    scored14 = last14[:-1] if last14 and not last14[-1].done else last14
    scored7 = last7[:-1] if last7 and not last7[-1].done else last7
    adh = lambda ds: sum(d.done for d in ds) / len(ds) if ds else 0.0  # noqa: E731
    missed = 0
    for d in reversed(scored14):
        if d.done:
            break
        missed += 1
    streak = 0
    for d in reversed(days):
        if not d.done:
            if d is days[-1]:
                continue
            break
        streak += 1
    forms7 = [d.form for d in last7 if d.form is not None]
    forms_prev = [d.form for d in days[-14:-7] if d.form is not None]
    pains = [float(d.pain_after) for d in last7 if d.pain_after is not None]
    gains = [d.pain_after - d.pain_before for d in last7 if d.pain_after is not None and d.pain_before is not None]
    tail = pains[-3:]
    rising = float(len(tail) == 3 and tail[0] < tail[1] < tail[2])
    return [adh(scored7), adh(scored14), float(missed), float(streak), float(sum(d.session for d in last14)),
            _mean(forms7), (_mean(forms7) - _mean(forms_prev)) if forms7 and forms_prev else NAN, _mean(pains),
            pains[-1] if pains else NAN, _slope(pains), rising, float(surgery_day), _mean(gains)]


def rule_score(f: list[float]) -> float:
    """Transparent fallback: roughly P(no session in next 7 days) from recent behaviour."""
    x = dict(zip(FEATURES, f))
    z = -1.0 + 0.55 * x["missed_run"] - 2.0 * x["adh7"] + (0.6 if x["pain_rising"] else 0.0)
    return 1 / (1 + math.exp(-z))


class RiskModel:
    def __init__(self, booster=None, calibration: dict | None = None):
        self.booster, self.cal = booster, calibration

    @classmethod
    def load(cls, directory: Path = ARTIFACT_DIR) -> "RiskModel":
        try:
            import lightgbm as lgb

            booster = lgb.Booster(model_file=str(directory / "risk_model.txt"))
            cal = json.loads((directory / "risk_calibration.json").read_text())
            return cls(booster, cal)
        except Exception:  # missing lightgbm or artifact: serve the rule score instead of failing
            return cls()

    @property
    def kind(self) -> str:
        return "lightgbm" if self.booster is not None else "rules"

    def _calibrate(self, p: float) -> float:
        xs, ys = self.cal["x"], self.cal["y"]
        if p <= xs[0]:
            return ys[0]
        for a, b, ya, yb in zip(xs, xs[1:], ys, ys[1:]):
            if p <= b:
                return ya + (yb - ya) * (p - a) / (b - a) if b > a else yb
        return ys[-1]

    def predict(self, f: list[float]) -> tuple[float, list[tuple[str, float]]]:
        """Returns (calibrated dropout probability, top feature contributions in log-odds)."""
        if self.booster is None:
            return rule_score(f), []
        raw = float(self.booster.predict([f])[0])
        contrib = self.booster.predict([f], pred_contrib=True)[0][:-1]  # TreeSHAP, last entry is the bias
        top = sorted(zip(FEATURES, (float(c) for c in contrib)), key=lambda kv: -abs(kv[1]))[:4]
        return self._calibrate(raw), top


_model: RiskModel | None = None


def get_risk_model() -> RiskModel:
    global _model
    if _model is None:
        _model = RiskModel.load()
    return _model


def build_days(db, patient, n: int = 14) -> tuple[list[Day], int]:
    """Daily records ending today from the sessions table, plus days since surgery."""
    from datetime import timedelta

    from sqlalchemy import select
    from sqlalchemy.orm import selectinload

    from app.adherence import today
    from app.models import PatientProfile, Session as RehabSession

    end = today()
    start = end - timedelta(days=n - 1)
    rows = list(db.scalars(select(RehabSession).where(RehabSession.patient_id == patient.id, RehabSession.session_date >= start,
                                                      RehabSession.session_date <= end).options(selectinload(RehabSession.exercises))))
    by_day: dict = {}
    for s in rows:
        by_day.setdefault(s.session_date, []).append(s)
    days = []
    for i in range(n):
        ss = by_day.get(start + timedelta(days=i), [])
        forms = [e.form_score for s in ss for e in s.exercises if e.reps_done > 0]
        after = [s.pain_after for s in ss if s.pain_after is not None]
        before = [s.pain_before for s in ss if s.pain_before is not None]
        days.append(Day(done=any(s.completed for s in ss), session=bool(ss), form=_mean(forms) if forms else None,
                        pain_before=before[-1] if before else None, pain_after=after[-1] if after else None))
    profile = db.get(PatientProfile, patient.id)
    since = (end - profile.surgery_date).days if profile and profile.surgery_date else 30
    return days, since
