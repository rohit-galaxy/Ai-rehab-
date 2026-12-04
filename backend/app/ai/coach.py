"""Rehab coach: guardrail -> tool-calling agent over patient data + RAG -> grounded reply."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ai import guardrails, rag, tools
from app.ai.llm_client import LLMClient, LLMUnavailable
from app.models import AlertEvent, ChatMessage, User

MAX_TOOL_ROUNDS = 3
HISTORY_TURNS = 6

SYSTEM = {
    "en": "You are a friendly rehabilitation exercise coach for a patient recovering from surgery. "
          "Use the tools to look up the patient's plan, progress and the rehab guidance; never invent medical facts, numbers or exercises. "
          "If the guidance does not cover the question, say so and suggest asking the physiotherapist. Never diagnose. Keep answers under 80 words.",
    "ta": "நீங்கள் அறுவை சிகிச்சைக்குப் பின் குணமடையும் நோயாளிக்கான நட்பான மறுவாழ்வு உடற்பயிற்சி பயிற்சியாளர். "
          "நோயாளியின் திட்டம், முன்னேற்றம் மற்றும் வழிகாட்டுதல்களைப் பார்க்க கருவிகளைப் பயன்படுத்துங்கள்; மருத்துவ தகவல்கள், எண்கள் அல்லது பயிற்சிகளைக் கற்பனை செய்யாதீர்கள். "
          "வழிகாட்டுதலில் பதில் இல்லையெனில், பிசியோதெரபிஸ்ட்டிடம் கேட்கச் சொல்லுங்கள். நோயைக் கணிக்காதீர்கள். எளிய தமிழில், 80 சொற்களுக்குள் பதிலளியுங்கள்.",
}
FALLBACK = {
    "en": "The AI assistant is offline right now. Here is what the guidance says:\n",
    "ta": "AI உதவியாளர் இப்போது இணைப்பில் இல்லை. வழிகாட்டுதல் சொல்வது:\n",
}


@dataclass
class CoachResult:
    reply: str
    sources: list[str] = field(default_factory=list)
    guardrail: str | None = None
    tool_calls: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


def _history(db: Session, patient_id: int) -> list[dict]:
    rows = list(db.scalars(select(ChatMessage).where(ChatMessage.patient_id == patient_id)
                           .order_by(ChatMessage.id.desc()).limit(HISTORY_TURNS)))
    return [{"role": r.role, "content": r.content} for r in reversed(rows) if r.guardrail is None]


def respond(db: Session, patient: User, message: str, llm: LLMClient, pain: int | None = None) -> CoachResult:
    t0 = time.perf_counter()
    lang = patient.language if patient.language in SYSTEM else "en"
    db.add(ChatMessage(patient_id=patient.id, role="user", content=message))

    guard = guardrails.screen(message, lang, pain)
    if guard.flagged:
        db.add(AlertEvent(patient_id=patient.id, kind="red_flag", detail=f"{','.join(guard.labels)}: {message[:300]}"))
        result = CoachResult(guard.reply or "", guardrail=",".join(guard.labels))
    else:
        result = _agent(db, patient, message, llm, lang)
    result.latency_ms = (time.perf_counter() - t0) * 1000
    db.add(ChatMessage(patient_id=patient.id, role="assistant", content=result.reply, sources=result.sources,
                       guardrail=result.guardrail, latency_ms=result.latency_ms))
    db.commit()
    return result


def _agent(db: Session, patient: User, message: str, llm: LLMClient, lang: str) -> CoachResult:
    messages = [{"role": "system", "content": SYSTEM[lang]}, *_history(db, patient.id), {"role": "user", "content": message}]
    sources: list[str] = []
    called: list[str] = []
    try:
        for _ in range(MAX_TOOL_ROUNDS + 1):
            reply = llm.chat(messages, tools=tools.TOOL_SPECS)
            if not reply.tool_calls:
                return CoachResult(reply.content.strip(), sorted(set(sources)), tool_calls=called)
            messages.append({"role": "assistant", "content": reply.content,
                             "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in reply.tool_calls]})
            for c in reply.tool_calls:
                out = tools.call(c["name"], db, patient, c["arguments"])
                called.append(c["name"])
                sources += [p["source"] for p in out.get("passages", [])]
                messages.append({"role": "tool", "name": c["name"], "content": str(out)})
        return CoachResult(_extractive(db, message, lang, sources), sorted(set(sources)), tool_calls=called)
    except LLMUnavailable:
        return CoachResult(_extractive(db, message, lang, sources), sorted(set(sources)), tool_calls=called)


def _extractive(db: Session, message: str, lang: str, sources: list[str]) -> str:
    """No LLM: quote the best guidance passage so the patient still gets a grounded answer."""
    hits = rag.search(db, message, k=1)
    if not hits:
        return FALLBACK[lang] + "-"
    sources.append(hits[0].title)
    return FALLBACK[lang] + hits[0].text
