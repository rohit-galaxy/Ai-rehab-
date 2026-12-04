import math
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session as DB

from app.config import get_settings
from app.models import Assignment, Session, User
from app.schemas import AdherenceDay, AdherenceOut, PainPoint

# Share of prescribed reps (sets x reps) that counts an exercise as done.
COMPLETION_RATIO = 0.8


def clinic_tz() -> ZoneInfo:
    return ZoneInfo(get_settings().timezone)


def local_date(dt: datetime) -> date:
    if dt.tzinfo is None:
        return dt.date()
    return dt.astimezone(clinic_tz()).date()


def today() -> date:
    return datetime.now(clinic_tz()).date()


def active_assignments(db: DB, patient_id: int) -> list[Assignment]:
    stmt = (
        select(Assignment)
        .where(Assignment.patient_id == patient_id, Assignment.active.is_(True))
        .order_by(Assignment.position, Assignment.id)
    )
    return list(db.scalars(stmt))


def is_session_complete(reps_by_exercise: dict[str, int], assignments: list[Assignment]) -> bool:
    if not assignments:
        return False
    return all(
        reps_by_exercise.get(a.exercise_id, 0) >= math.ceil(COMPLETION_RATIO * a.sets * a.reps)
        for a in assignments
    )


def is_rising(values: list[int], window: int = 3) -> bool:
    """True when the last `window` values strictly increase."""
    tail = values[-window:]
    return len(tail) == window and all(b > a for a, b in zip(tail, tail[1:]))


def compute_adherence(db: DB, patient: User, days: int = 30, end: date | None = None) -> AdherenceOut:
    end = end or today()
    start = end - timedelta(days=days - 1)
    # Days before the patient joined are not counted as missed.
    first_day = max(start, local_date(patient.created_at))

    sessions = list(
        db.scalars(
            select(Session)
            .where(Session.patient_id == patient.id, Session.session_date >= start, Session.session_date <= end)
            .order_by(Session.started_at)
        )
    )
    by_day: dict[date, list[Session]] = {}
    for s in sessions:
        by_day.setdefault(s.session_date, []).append(s)

    calendar: list[AdherenceDay] = []
    d = first_day
    while d <= end:
        day_sessions = by_day.get(d, [])
        if any(s.completed for s in day_sessions):
            status = "done"
        elif day_sessions:
            status = "partial"
        else:
            status = "missed"
        calendar.append(AdherenceDay(date=d, status=status))
        d += timedelta(days=1)

    # Today is still in progress, so an empty today doesn't count against the patient.
    scored = calendar
    if calendar and calendar[-1].date == today() and calendar[-1].status != "done":
        scored = calendar[:-1]
    completed = sum(1 for c in scored if c.status == "done")
    eligible = len(scored)

    streak = 0
    for c in reversed(calendar):
        if c.status == "done":
            streak += 1
        elif c is calendar[-1] and c.date == today():
            continue
        else:
            break

    missed_run = 0
    for c in reversed(scored):
        if c.status == "done":
            break
        missed_run += 1

    pain = [
        PainPoint(date=s.session_date, pain_before=s.pain_before, pain_after=s.pain_after) for s in sessions
    ]
    pain_after_values = [p.pain_after for p in pain if p.pain_after is not None]
    form_scores = [e.form_score for s in sessions for e in s.exercises if e.reps_done > 0]

    return AdherenceOut(
        days=days,
        eligible_days=eligible,
        completed_days=completed,
        adherence_pct=round(100 * completed / eligible, 1) if eligible else 0.0,
        current_streak=streak,
        missed_in_a_row=missed_run,
        calendar=calendar,
        pain=pain,
        pain_rising=is_rising(pain_after_values),
        avg_form_score=round(sum(form_scores) / len(form_scores), 1) if form_scores else None,
    )
