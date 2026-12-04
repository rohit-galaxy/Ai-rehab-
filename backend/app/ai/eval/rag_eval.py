"""Retrieval quality on the golden set: recall@k and MRR. `python -m app.ai.eval.rag_eval`."""
import json
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.ai import rag
from app.db import Base

GOLDEN = Path(__file__).with_name("golden_rag.json")


def evaluate(db, k: int = 3, embedder=None, reranker=None) -> dict:
    items = json.loads(GOLDEN.read_text())
    hits_at_k, rr = 0, 0.0
    misses = []
    for it in items:
        docs = [h.doc_id for h in rag.search(db, it["q"], k, embedder, reranker)]
        if it["doc"] in docs:
            hits_at_k += 1
            rr += 1 / (docs.index(it["doc"]) + 1)
        else:
            misses.append(it["q"])
    n = len(items)
    return {"n": n, f"recall@{k}": hits_at_k / n, "mrr": rr / n, "misses": misses}


def main() -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine)() as db:
        rag.ingest(db)
        print(json.dumps({k: evaluate(db, k) for k in (1, 3)}, indent=2))


if __name__ == "__main__":
    main()
