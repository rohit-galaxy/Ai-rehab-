"""ai tables: chunks, chat messages, prediction logs, alerts (+ pgvector column on Postgres)

Revision ID: c1a2b3d4e5f6
Revises: b05549b43e6d
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "c1a2b3d4e5f6"
down_revision: Union[str, Sequence[str], None] = "b05549b43e6d"
branch_labels = None
depends_on = None

EMBED_DIM = 384  # multilingual-e5-small


def upgrade() -> None:
    op.create_table(
        "chunks",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("doc_id", sa.String(80), nullable=False, index=True),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("lang", sa.String(8), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("embedding", sa.JSON(), nullable=False),
        sa.Column("embedder", sa.String(80), nullable=False),
    )
    op.create_table(
        "chat_messages",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("patient_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("sources", sa.JSON(), nullable=False),
        sa.Column("guardrail", sa.String(32)),
        sa.Column("latency_ms", sa.Float()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "model_prediction_logs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("patient_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True),
        sa.Column("exercise_id", sa.String(64), nullable=False, index=True),
        sa.Column("model_version", sa.String(80), nullable=False),
        sa.Column("windows", sa.Integer(), nullable=False),
        sa.Column("exercise_mismatch", sa.Integer(), nullable=False),
        sa.Column("fault_disagreements", sa.JSON(), nullable=False),
        sa.Column("mean_score", sa.Float(), nullable=False),
        sa.Column("mean_latency_ms", sa.Float(), nullable=False),
        sa.Column("mean_visibility", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "alert_events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("patient_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("detail", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("resolved", sa.Boolean(), nullable=False),
    )
    if op.get_bind().dialect.name == "postgresql":
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")
        op.execute(f"ALTER TABLE chunks ADD COLUMN embedding_vec vector({EMBED_DIM})")
        op.execute("CREATE INDEX chunks_embedding_vec_idx ON chunks USING hnsw (embedding_vec vector_cosine_ops)")


def downgrade() -> None:
    for t in ("alert_events", "model_prediction_logs", "chat_messages", "chunks"):
        op.drop_table(t)
