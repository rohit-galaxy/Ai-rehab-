"""Tools the coach may call. Every answer about the patient must come from these, not model memory."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.adherence import active_assignments, compute_adherence
from app.ai import rag
from app.models import Session as RehabSession, User

TOOL_SPECS = [
    {"type": "function", "function": {"name": "get_today_plan", "description": "The patient's assigned exercises with sets and reps.",
                                      "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "get_adherence", "description": "Adherence, streak, pain trend and average form score over recent days.",
                                      "parameters": {"type": "object", "properties": {"days": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "get_last_session", "description": "Details of the patient's most recent session.",
                                      "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "search_protocols", "description": "Search rehab guidance for how to do exercises, safety and routines.",
                                      "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]


def get_today_plan(db: Session, patient: User, **_) -> dict:
    return {"exercises": [{"exercise": a.exercise.name_en, "sets": a.sets, "reps": a.reps} for a in active_assignments(db, patient.id)]}


def get_adherence(db: Session, patient: User, days: int = 14, **_) -> dict:
    a = compute_adherence(db, patient, max(1, min(int(days), 90)))
    return {"days": a.days, "adherence_pct": a.adherence_pct, "current_streak": a.current_streak, "missed_in_a_row": a.missed_in_a_row,
            "pain_rising": a.pain_rising, "avg_form_score": a.avg_form_score}


def get_last_session(db: Session, patient: User, **_) -> dict:
    s = db.scalar(select(RehabSession).where(RehabSession.patient_id == patient.id).options(selectinload(RehabSession.exercises))
                  .order_by(RehabSession.started_at.desc()).limit(1))
    if s is None:
        return {"session": None}
    return session_facts(s)


def session_facts(s: RehabSession) -> dict:
    return {
        "date": str(s.session_date), "completed": s.completed, "pain_before": s.pain_before, "pain_after": s.pain_after,
        "exercises": [{"exercise": e.exercise_id, "side": e.side, "reps_done": e.reps_done, "reps_correct": e.reps_correct,
                       "sets_done": e.sets_done, "form_score": round(e.form_score), "errors": e.error_counts} for e in s.exercises],
    }


def search_protocols(db: Session, patient: User, query: str = "", **_) -> dict:
    return {"passages": [{"source": h.title, "text": h.text} for h in rag.search(db, query, k=3)]}


REGISTRY = {f.__name__: f for f in (get_today_plan, get_adherence, get_last_session, search_protocols)}


def call(name: str, db: Session, patient: User, args: dict) -> dict:
    fn = REGISTRY.get(name)
    if fn is None:
        return {"error": f"unknown tool {name}"}
    try:
        return fn(db, patient, **(args or {}))
    except TypeError as e:
        return {"error": str(e)}
