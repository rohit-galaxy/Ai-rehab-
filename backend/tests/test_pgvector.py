"""Runs only against a real Postgres with pgvector: TEST_POSTGRES_URL=postgresql+psycopg://... pytest"""

import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.ai import rag

URL = os.environ.get("TEST_POSTGRES_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_POSTGRES_URL not set")


def test_pgvector_ingest_and_dense_ranking():
    engine = create_engine(URL)  # schema comes from `alembic upgrade head`
    with sessionmaker(bind=engine)() as db:
        n = rag.ingest(db)
        filled = db.execute(text("select count(embedding_vec) from chunks")).scalar()
        assert filled == n > 0
        chunks = list(db.query(rag.Chunk).order_by(rag.Chunk.id))
        qv = rag.get_embedder().embed(["knee swelling and ice"], query=True)[0]
        ranks = rag._pgvector_rank(db, qv, chunks, len(chunks))
        assert ranks is not None and len(ranks) == n
        top = rag.search(db, "knee swelling and ice", k=1)[0]
        assert "welling" in top.title or "ice" in top.text.lower()
