import threading
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, status

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import ratelimit
from app.ai import coach, report, risk
from app.ai.llm_client import LLMClient, get_llm
from app.db import get_db
from app.models import AlertEvent, ChatMessage, ModelPredictionLog, PatientProfile, User, utcnow
from app.schemas import AlertOut, ChatIn, ChatOut, MonitoringOut, ReportOut, RiskFactor, RiskOut, ShadowStatsIn, ShadowSummary
from app.security import require_patient, require_physio

router = APIRouter(prefix="/ai", tags=["ai"])

# At most two LLM generations at once; a slow local model must not starve the API.
_llm_slots = threading.BoundedSemaphore(2)


@router.post("/chat", response_model=ChatOut)
def chat(body: ChatIn, db: Session = Depends(get_db), patient: User = Depends(require_patient),
         llm: LLMClient = Depends(get_llm)) -> ChatOut:
    if not ratelimit.chat_user.hit(str(patient.id)):
        raise ratelimit.too_many()
    if not _llm_slots.acquire(blocking=False):
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Coach is busy, try again in a moment")
    try:
        r = coach.respond(db, patient, body.message, llm, body.pain)
    finally:
        _llm_slots.release()
    return ChatOut(reply=r.reply, sources=r.sources, guardrail=r.guardrail, latency_ms=r.latency_ms)


@router.post("/shadow", status_code=status.HTTP_204_NO_CONTENT)
def log_shadow(body: ShadowStatsIn, db: Session = Depends(get_db), patient: User = Depends(require_patient)) -> None:
    db.add(ModelPredictionLog(patient_id=patient.id, **body.model_dump()))
    db.commit()


def _owned_patient(db: Session, physio: User, patient_id: int) -> User:
    owned = db.scalar(select(PatientProfile).where(PatientProfile.user_id == patient_id, PatientProfile.physio_id == physio.id))
    patient = db.get(User, patient_id)
    if owned is None or patient is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Patient not found")
    return patient


@router.get("/physio/patients/{patient_id}/report", response_model=ReportOut)
def patient_report(patient_id: int, db: Session = Depends(get_db), physio: User = Depends(require_physio),
                   llm: LLMClient = Depends(get_llm)) -> ReportOut:
    r = report.generate(db, _owned_patient(db, physio, patient_id), llm)
    return ReportOut(summary=r.summary, concerns=r.concerns, suggestions=r.suggestions, source=r.source)


@router.get("/physio/alerts", response_model=list[AlertOut])
def alerts(db: Session = Depends(get_db), physio: User = Depends(require_physio)) -> list[AlertEvent]:
    ids = select(PatientProfile.user_id).where(PatientProfile.physio_id == physio.id)
    return list(db.scalars(select(AlertEvent).where(AlertEvent.patient_id.in_(ids), AlertEvent.resolved.is_(False))
                           .order_by(AlertEvent.id.desc()).limit(50)))


@router.get("/physio/patients/{patient_id}/risk", response_model=RiskOut)
def patient_risk(patient_id: int, db: Session = Depends(get_db), physio: User = Depends(require_physio)) -> RiskOut:
    patient = _owned_patient(db, physio, patient_id)
    days, since = risk.build_days(db, patient)
    model = risk.get_risk_model()
    p, top = model.predict(risk.features(days, since))
    level = "high" if p >= 0.5 else "medium" if p >= 0.25 else "low"
    return RiskOut(dropout_probability=round(p, 3), level=level, model=model.kind, horizon_days=risk.HORIZON_DAYS,
                   factors=[RiskFactor(feature=f, effect=round(c, 3)) for f, c in top])


@router.get("/physio/monitoring", response_model=MonitoringOut)
def monitoring(db: Session = Depends(get_db), physio: User = Depends(require_physio)) -> MonitoringOut:
    mine = select(PatientProfile.user_id).where(PatientProfile.physio_id == physio.id)
    logs = list(db.scalars(select(ModelPredictionLog).where(ModelPredictionLog.patient_id.in_(mine))))
    groups: dict[tuple[str, str], list[ModelPredictionLog]] = {}
    for g in logs:
        groups.setdefault((g.exercise_id, g.model_version), []).append(g)
    shadow = []
    for (ex, ver), rows in sorted(groups.items()):
        w = sum(r.windows for r in rows) or 1
        shadow.append(ShadowSummary(
            exercise_id=ex, model_version=ver, runs=len(rows), windows=w,
            exercise_mismatch_rate=sum(r.exercise_mismatch for r in rows) / w,
            fault_disagreement_per_window=sum(sum(r.fault_disagreements.values()) for r in rows) / w,
            mean_latency_ms=sum(r.mean_latency_ms * r.windows for r in rows) / w,
            mean_visibility=sum(r.mean_visibility * r.windows for r in rows) / w))
    cut = utcnow() - timedelta(days=7)

    def vis(recent: bool) -> float | None:
        sel = [r for r in logs if r.windows and ((_aware(r.created_at) >= cut) == recent)]
        return sum(r.mean_visibility for r in sel) / len(sel) if sel else None

    now, before = vis(True), vis(False)
    chat = db.scalar(select(func.count()).select_from(ChatMessage).where(ChatMessage.role == "assistant", ChatMessage.patient_id.in_(mine))) or 0
    hits = db.scalar(select(func.count()).select_from(ChatMessage).where(ChatMessage.guardrail.is_not(None), ChatMessage.patient_id.in_(mine))) or 0
    lat = db.scalar(select(func.avg(ChatMessage.latency_ms)).where(ChatMessage.role == "assistant", ChatMessage.patient_id.in_(mine)))
    return MonitoringOut(shadow=shadow, visibility_drift=None if now is None or before is None else now - before,
                         chat_messages=chat, guardrail_hits=hits, mean_chat_latency_ms=lat)


def _aware(dt):
    from datetime import timezone

    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
