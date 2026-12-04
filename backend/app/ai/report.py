"""Physio-facing summaries: JSON-schema-constrained SLM output, checked for faithfulness, template fallback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.adherence import compute_adherence
from app.ai.llm_client import LLMClient, LLMUnavailable
from app.ai.tools import session_facts
from app.models import Session as RehabSession, User

SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "concerns": {"type": "array", "items": {"type": "string"}},
        "suggestions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "concerns", "suggestions"],
}
NUM = re.compile(r"\d+(?:\.\d+)?")
PROMPT = ("You write a short clinical-style summary for a physiotherapist from the JSON facts of a patient's rehab data. "
          "Use ONLY numbers and exercises present in the facts. Do not diagnose. Fill summary, concerns and suggestions.")


@dataclass
class Report:
    summary: str
    concerns: list[str]
    suggestions: list[str]
    source: str  # "llm" | "template"
    unfaithful_numbers: list[str]


def numbers_in(obj) -> set[str]:
    """Every number that appears in the facts, as written and rounded (so '85' matches 85.0)."""
    out: set[str] = set()
    for tok in NUM.findall(json.dumps(obj, default=str)):
        v = float(tok)
        out |= {tok, str(int(v)) if v == int(v) else tok, f"{v:.1f}", str(round(v))}
    return out


def unfaithful_numbers(text: str, facts) -> list[str]:
    """Numbers in `text` that are not in `facts`. Dates are in the facts as strings, so their digits count too."""
    allowed = numbers_in(facts)
    return [n for n in NUM.findall(text) if n not in allowed and str(int(float(n))) not in allowed]


def build_facts(db: Session, patient: User, days: int = 14) -> dict:
    a = compute_adherence(db, patient, days)
    sessions = list(db.scalars(select(RehabSession).where(RehabSession.patient_id == patient.id).options(selectinload(RehabSession.exercises))
                               .order_by(RehabSession.started_at.desc()).limit(3)))
    return {
        "patient": patient.name,
        "window_days": days,
        "adherence_pct": a.adherence_pct, "completed_days": a.completed_days, "eligible_days": a.eligible_days,
        "missed_in_a_row": a.missed_in_a_row, "current_streak": a.current_streak, "pain_rising": a.pain_rising,
        "avg_form_score": a.avg_form_score,
        "recent_sessions": [session_facts(s) for s in sessions],
    }


def template_report(f: dict) -> Report:
    concerns = []
    if f["missed_in_a_row"] >= 2:
        concerns.append(f"Missed {f['missed_in_a_row']} days in a row.")
    if f["pain_rising"]:
        concerns.append("Post-exercise pain has risen across recent sessions.")
    if f["avg_form_score"] is not None and f["avg_form_score"] < 60:
        concerns.append(f"Average form score is low at {f['avg_form_score']}.")
    form = f", average form score {f['avg_form_score']}" if f["avg_form_score"] is not None else ""
    summary = (f"{f['patient']} completed {f['completed_days']} of {f['eligible_days']} days "
               f"({f['adherence_pct']}% adherence) in the last {f['window_days']} days{form}.")
    sug = ["Review exercise form by video call."] if any("form" in c for c in concerns) else []
    if f["pain_rising"]:
        sug.append("Consider adjusting the programme and checking the wound and swelling.")
    return Report(summary, concerns, sug, "template", [])


def generate(db: Session, patient: User, llm: LLMClient, days: int = 14) -> Report:
    facts = build_facts(db, patient, days)
    try:
        raw = llm.chat([{"role": "system", "content": PROMPT}, {"role": "user", "content": json.dumps(facts, default=str)}], schema=SCHEMA)
        data = json.loads(raw.content)
        text = " ".join([data["summary"], *data["concerns"], *data["suggestions"]])
    except (LLMUnavailable, ValueError, KeyError):
        return template_report(facts)
    bad = unfaithful_numbers(text, facts)
    if bad:
        fallback = template_report(facts)
        fallback.unfaithful_numbers = bad
        return fallback
    return Report(data["summary"], data["concerns"], data["suggestions"], "llm", [])
