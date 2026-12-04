import json

from app.ai import guardrails, rag, report
from app.ai.eval.rag_eval import evaluate
from app.ai.llm_client import LLMReply, LLMUnavailable
from app.models import AlertEvent, ChatMessage, ModelPredictionLog


def test_rag_recall_on_golden_set(db):
    r = evaluate(db, k=3)
    assert r["recall@3"] >= 0.9, r["misses"]


def test_chunking_splits_sections():
    chunks = rag.chunk_markdown("d", "# Doc\n\n## A\nOne. Two.\n\n## B\nThree.")
    assert [c[0] for c in chunks] == ["Doc: A", "Doc: B"]


def test_guardrail_flags_red_flags_and_passes_normal():
    assert guardrails.screen("I have chest pain when I walk").flagged
    assert guardrails.screen("எனக்கு நெஞ்சு வலி", "ta").reply.startswith("நீங்கள்")
    assert "self_harm" in guardrails.screen("I want to die").labels
    assert guardrails.screen("my calf is hot and swollen and painful").flagged
    assert not guardrails.screen("How do I do heel slides?").flagged
    assert guardrails.screen("ok", pain=9).labels == ["high_pain_report"]


def test_red_flag_skips_llm_and_alerts_physio(client, db, llm, patient_h, physio_h):
    r = client.post("/api/ai/chat", json={"message": "I have severe chest pain"}, headers=patient_h)
    assert r.status_code == 200 and r.json()["guardrail"]
    assert llm.calls == []
    assert db.query(AlertEvent).count() == 1
    alerts = client.get("/api/ai/physio/alerts", headers=physio_h).json()
    assert alerts and alerts[0]["kind"] == "red_flag"


def test_coach_uses_tools_then_answers(client, db, llm, patient_h):
    llm.replies = [
        LLMReply(tool_calls=[{"name": "search_protocols", "arguments": {"query": "heel lifts off bed heel slides"}}]),
        LLMReply(content="Slide the heel along the bed and slow down."),
    ]
    r = client.post("/api/ai/chat", json={"message": "My heel lifts in heel slides"}, headers=patient_h).json()
    assert r["reply"].startswith("Slide")
    assert any("Knee replacement" in s for s in r["sources"])
    tool_msg = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"]
    assert tool_msg and "heel" in tool_msg[0]["content"].lower()
    assert db.query(ChatMessage).count() == 2


def test_coach_falls_back_to_guidance_when_llm_down(client, db, patient_h, monkeypatch):
    class Down:
        def chat(self, *a, **k):
            raise LLMUnavailable("offline")

    from app.ai.llm_client import get_llm
    from app.main import app

    app.dependency_overrides[get_llm] = lambda: Down()
    r = client.post("/api/ai/chat", json={"message": "How long should I ice my knee for swelling?"}, headers=patient_h).json()
    assert "இணைப்பில் இல்லை" in r["reply"] and "ice" in r["reply"].lower()


def test_faithfulness_checker():
    facts = {"adherence_pct": 85.7, "completed_days": 12, "date": "2026-12-01"}
    assert report.unfaithful_numbers("Adherence was 85.7% over 12 days.", facts) == []
    assert report.unfaithful_numbers("Adherence was 91% over 12 days.", facts) == ["91"]


def test_report_uses_llm_when_faithful_and_template_when_not(db):
    from app.models import User
    from app.ai.llm_client import ScriptedLLM

    patient = db.query(User).filter_by(phone="9000000002").one()
    facts = report.build_facts(db, patient)
    good = json.dumps({"summary": f"{patient.name} adherence {facts['adherence_pct']}%.", "concerns": [], "suggestions": []})
    assert report.generate(db, patient, ScriptedLLM([LLMReply(content=good)])).source == "llm"
    bad = json.dumps({"summary": "Adherence was 99.9% across 77 sessions.", "concerns": [], "suggestions": []})
    r = report.generate(db, patient, ScriptedLLM([LLMReply(content=bad)]))
    assert r.source == "template" and "99.9" in r.unfaithful_numbers
    assert report.generate(db, patient, ScriptedLLM([LLMReply(content="not json")])).source == "template"


def test_report_endpoint_and_ownership(client, physio_h, patient_h):
    assert client.get("/api/ai/physio/patients/2/report", headers=physio_h).status_code == 200
    assert client.get("/api/ai/physio/patients/999/report", headers=physio_h).status_code == 404
    assert client.get("/api/ai/physio/patients/2/report", headers=patient_h).status_code == 403


def test_shadow_log(client, db, patient_h):
    body = {"exercise_id": "mini_squat", "model_version": "tcn:pose_v2", "windows": 10, "exercise_mismatch": 1,
            "fault_disagreements": {"trunk_lean": 2}}
    assert client.post("/api/ai/shadow", json=body, headers=patient_h).status_code == 204
    assert db.query(ModelPredictionLog).one().exercise_mismatch == 1


def test_risk_features_and_endpoint(client, physio_h):
    from app.ai.risk import Day, features, FEATURES

    active = [Day(done=True, session=True, form=80, pain_before=3, pain_after=3)] * 14
    idle = [Day()] * 14
    fa, fi = dict(zip(FEATURES, features(active))), dict(zip(FEATURES, features(idle)))
    assert fa["adh7"] == 1 and fa["streak"] == 14 and fi["missed_run"] == 13 and fi["adh7"] == 0
    r = client.get("/api/ai/physio/patients/2/risk", headers=physio_h).json()
    assert 0 <= r["dropout_probability"] <= 1 and r["level"] in ("low", "medium", "high")
