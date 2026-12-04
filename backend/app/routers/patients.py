from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.adherence import active_assignments, compute_adherence, today
from app.db import get_db
from app.models import PatientProfile, Session as RehabSession, User
from app.schemas import AdherenceOut, PatientSummaryOut, PlanItem, SessionOut, TodayPlanOut
from app.security import require_patient, require_physio

router = APIRouter(tags=["patients"])


@router.get("/me/plan/today", response_model=TodayPlanOut)
def today_plan(db: Session = Depends(get_db), patient: User = Depends(require_patient)) -> TodayPlanOut:
    d = today()
    items = [
        PlanItem(
            assignment_id=a.id,
            exercise_id=a.exercise_id,
            name_en=a.exercise.name_en,
            name_ta=a.exercise.name_ta,
            region=a.exercise.region,
            sets=a.sets,
            reps=a.reps,
            params={**a.exercise.default_params, **a.params_override, "sets": a.sets, "targetReps": a.reps},
        )
        for a in active_assignments(db, patient.id)
    ]
    todays = list(
        db.scalars(
            select(RehabSession).where(RehabSession.patient_id == patient.id, RehabSession.session_date == d)
        )
    )
    return TodayPlanOut(
        date=d,
        exercises=items,
        completed_today=any(s.completed for s in todays),
        sessions_today=len(todays),
    )


@router.get("/me/history", response_model=list[SessionOut])
def history(
    limit: int = Query(30, ge=1, le=200),
    db: Session = Depends(get_db),
    patient: User = Depends(require_patient),
) -> list[RehabSession]:
    stmt = (
        select(RehabSession)
        .where(RehabSession.patient_id == patient.id)
        .options(selectinload(RehabSession.exercises))
        .order_by(RehabSession.started_at.desc())
        .limit(limit)
    )
    return list(db.scalars(stmt))


@router.get("/me/adherence", response_model=AdherenceOut)
def my_adherence(
    days: int = Query(30, ge=1, le=365),
    db: Session = Depends(get_db),
    patient: User = Depends(require_patient),
) -> AdherenceOut:
    return compute_adherence(db, patient, days)


@router.get("/physio/patients", response_model=list[PatientSummaryOut])
def physio_patients(db: Session = Depends(get_db), physio: User = Depends(require_physio)) -> list[PatientSummaryOut]:
    rows = db.execute(
        select(User, PatientProfile)
        .join(PatientProfile, PatientProfile.user_id == User.id)
        .where(PatientProfile.physio_id == physio.id)
        .order_by(User.name)
    ).all()
    out: list[PatientSummaryOut] = []
    for user, profile in rows:
        adh = compute_adherence(db, user, 14)
        last_pain = db.scalar(
            select(RehabSession.pain_after)
            .where(RehabSession.patient_id == user.id, RehabSession.pain_after.is_not(None))
            .order_by(RehabSession.started_at.desc())
            .limit(1)
        )
        out.append(
            PatientSummaryOut(
                id=user.id,
                name=user.name,
                phone=user.phone,
                surgery_type=profile.surgery_type,
                adherence_pct=adh.adherence_pct,
                missed_in_a_row=adh.missed_in_a_row,
                last_pain=last_pain,
                pain_rising=adh.pain_rising,
            )
        )
    return out


@router.get("/physio/patients/{patient_id}/adherence", response_model=AdherenceOut)
def physio_patient_adherence(
    patient_id: int,
    days: int = Query(30, ge=1, le=365),
    db: Session = Depends(get_db),
    physio: User = Depends(require_physio),
) -> AdherenceOut:
    owned = db.scalar(
        select(func.count())
        .select_from(PatientProfile)
        .where(PatientProfile.user_id == patient_id, PatientProfile.physio_id == physio.id)
    )
    patient = db.get(User, patient_id)
    if not owned or patient is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Patient not found")
    return compute_adherence(db, patient, days)
