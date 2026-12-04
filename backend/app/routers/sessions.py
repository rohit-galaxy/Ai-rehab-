from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.adherence import active_assignments, is_session_complete, local_date
from app.db import get_db
from app.models import Exercise, Session as RehabSession, SessionExercise, User
from app.schemas import SessionIn, SessionOut
from app.security import require_patient

router = APIRouter(prefix="/sessions", tags=["sessions"])


@router.post("", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
def create_session(
    body: SessionIn, db: Session = Depends(get_db), patient: User = Depends(require_patient)
) -> RehabSession:
    ids = {e.exercise_id for e in body.exercises}
    known = set(db.scalars(select(Exercise.id).where(Exercise.id.in_(ids)))) if ids else set()
    unknown = ids - known
    if unknown:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Unknown exercises: {sorted(unknown)}")

    started = body.started_at if body.started_at.tzinfo else body.started_at.replace(tzinfo=timezone.utc)
    reps_by_ex: dict[str, int] = {}
    for e in body.exercises:
        reps_by_ex[e.exercise_id] = reps_by_ex.get(e.exercise_id, 0) + e.reps_done

    session = RehabSession(
        patient_id=patient.id,
        started_at=started,
        ended_at=body.ended_at or datetime.now(timezone.utc),
        session_date=local_date(started),
        pain_before=body.pain_before,
        pain_after=body.pain_after,
        completed=is_session_complete(reps_by_ex, active_assignments(db, patient.id)),
        exercises=[
            SessionExercise(
                exercise_id=e.exercise_id,
                side=e.side,
                reps_done=e.reps_done,
                reps_correct=min(e.reps_correct, e.reps_done),
                sets_done=e.sets_done,
                form_score=e.form_score,
                max_progress=e.max_progress,
                error_counts=e.error_counts,
            )
            for e in body.exercises
        ],
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session
