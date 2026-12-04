import pytest
from pydantic import ValidationError

from app import ratelimit
from app.config import Settings
from app.models import ModelPredictionLog, PatientProfile, Role, User
from app.security import hash_password


@pytest.fixture(autouse=True)
def _reset_limits():
    for lim in (ratelimit.login_ip, ratelimit.login_failures, ratelimit.chat_user):
        lim.reset()


def test_secret_guard_blocks_weak_secret_outside_dev():
    with pytest.raises(ValidationError):
        Settings(env="prod", jwt_secret="change-me-in-production")
    with pytest.raises(ValidationError):
        Settings(env="prod", jwt_secret="short")
    assert Settings(env="prod", jwt_secret="x" * 40).env == "prod"
    assert Settings(env="dev").env == "dev"


def test_login_locks_out_after_repeated_failures(client):
    for _ in range(5):
        assert client.post("/api/auth/login", json={"phone": "9000000002", "password": "bad"}).status_code == 401
    assert client.post("/api/auth/login", json={"phone": "9000000002", "password": "patient123"}).status_code == 429


def test_chat_rate_limit(client, patient_h, llm):
    codes = [client.post("/api/ai/chat", json={"message": "hi"}, headers=patient_h).status_code for _ in range(25)]
    assert 429 in codes


def test_shadow_payload_is_capped(client, patient_h):
    ok = {"exercise_id": "squat", "model_version": "v1", "windows": 3, "exercise_mismatch": 0}
    assert client.post("/api/ai/shadow", json=ok, headers=patient_h).status_code == 204
    assert client.post("/api/ai/shadow", json=ok | {"exercise_id": "x" * 500}, headers=patient_h).status_code == 422
    big = {f"f{i}": 1 for i in range(50)}
    assert client.post("/api/ai/shadow", json=ok | {"fault_disagreements": big}, headers=patient_h).status_code == 422
    assert client.post("/api/ai/shadow", json=ok | {"mean_visibility": 7}, headers=patient_h).status_code == 422


def test_monitoring_only_counts_own_patients(client, db, patient_h, physio_h):
    client.post("/api/ai/shadow", json={"exercise_id": "squat", "model_version": "v1", "windows": 4, "exercise_mismatch": 0}, headers=patient_h)
    other = User(role=Role.physio, name="Other", phone="9000000099", password_hash=hash_password("otherphysio1"))
    db.add(other)
    db.commit()
    mine = client.get("/api/ai/physio/monitoring", headers=physio_h).json()
    assert sum(s["windows"] for s in mine["shadow"]) == 4
    r = client.post("/api/auth/login", json={"phone": "9000000099", "password": "otherphysio1"})
    theirs = client.get("/api/ai/physio/monitoring", headers={"Authorization": f"Bearer {r.json()['access_token']}"}).json()
    assert theirs["shadow"] == []
