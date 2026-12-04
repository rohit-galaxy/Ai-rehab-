import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.ai import rag
from app.ai.llm_client import LLMReply, ScriptedLLM, get_llm
from app.db import Base, get_db
from app.main import app
from app.seed import seed_demo, seed_exercises


@pytest.fixture()
def db():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)() as s:
        seed_exercises(s)
        s.flush()
        seed_demo(s)
        s.commit()
        rag.ingest(s)
        yield s


@pytest.fixture()
def llm():
    return ScriptedLLM([])


@pytest.fixture()
def client(db, llm):
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_llm] = lambda: llm
    yield TestClient(app)
    app.dependency_overrides.clear()


def login(client, phone, password):
    r = client.post("/api/auth/login", json={"phone": phone, "password": password})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture()
def patient_h(client):
    return login(client, "9000000002", "patient123")


@pytest.fixture()
def physio_h(client):
    return login(client, "9000000001", "physio123")


__all__ = ["LLMReply"]
