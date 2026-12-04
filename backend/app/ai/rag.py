"""Hybrid retrieval: BM25 + dense embeddings fused with reciprocal rank fusion, optional reranker.

Pure Python so the slim backend image needs no numpy/torch. The default embedder is an
offline hashing embedder (deterministic, for tests and air-gapped use); set
EMBEDDER=sentence-transformers to use multilingual-e5-small (handles Tamil).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Chunk

CORPUS_DIR = Path(__file__).parent / "corpus"
TOKEN = re.compile(r"[\w\u0B80-\u0BFF]+", re.UNICODE)
STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "is", "it", "for", "with", "as", "if", "do", "my", "i", "can", "how", "what"}


def tokenize(text: str) -> list[str]:
    return [t for t in (w.lower() for w in TOKEN.findall(text)) if t not in STOP]


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], query: bool = False) -> list[list[float]]: ...


class HashingEmbedder:
    """Signed feature hashing of word unigrams + bigrams + char trigrams. Lexical, but stable and offline."""

    name = "hashing-512"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        feats += [w[i:i + 3] for w in toks for i in range(max(1, len(w) - 2))]
        v = [0.0] * self.dim
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed(self, texts: list[str], query: bool = False) -> list[list[float]]:
        return [self._vec(t) for t in texts]


class SentenceTransformerEmbedder:
    name = "intfloat/multilingual-e5-small"

    def __init__(self):
        from sentence_transformers import SentenceTransformer  # optional heavy dependency

        self.model = SentenceTransformer(self.name)

    def embed(self, texts: list[str], query: bool = False) -> list[list[float]]:
        prefix = "query: " if query else "passage: "
        return self.model.encode([prefix + t for t in texts], normalize_embeddings=True).tolist()


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        import os

        _embedder = SentenceTransformerEmbedder() if os.environ.get("EMBEDDER") == "sentence-transformers" else HashingEmbedder()
    return _embedder


def chunk_markdown(doc_id: str, md: str, max_words: int = 120) -> list[tuple[str, str]]:
    """Split on `## ` sections; long sections split on sentences. Returns (title, text)."""
    lines = md.strip().splitlines()
    doc_title = lines[0].lstrip("# ").strip()
    sections: list[tuple[str, list[str]]] = []
    for line in lines[1:]:
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif line.strip() and sections:
            sections[-1][1].append(line.strip())
    out = []
    for heading, body in sections:
        sentences = re.split(r"(?<=[.!?])\s+", " ".join(body))
        cur: list[str] = []
        for s in sentences:
            if cur and sum(len(x.split()) for x in cur) + len(s.split()) > max_words:
                out.append((f"{doc_title}: {heading}", " ".join(cur)))
                cur = []
            cur.append(s)
        if cur:
            out.append((f"{doc_title}: {heading}", " ".join(cur)))
    return out


def ingest(db: Session, corpus_dir: Path = CORPUS_DIR, embedder: Embedder | None = None) -> int:
    """Idempotent: rebuilds all chunks from the corpus files."""
    emb = embedder or get_embedder()
    db.query(Chunk).delete()
    rows = []
    for path in sorted(corpus_dir.glob("*.md")):
        rows += [(path.stem, t, x) for t, x in chunk_markdown(path.stem, path.read_text())]
    vectors = emb.embed([f"{t}. {x}" for _, t, x in rows])
    for (doc_id, title, text), vec in zip(rows, vectors):
        db.add(Chunk(doc_id=doc_id, title=title, lang="en", text=text, embedding=vec, embedder=emb.name))
    db.commit()
    return len(rows)


@dataclass
class Hit:
    chunk_id: int
    doc_id: str
    title: str
    text: str
    score: float


def bm25_scores(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    toks = [tokenize(d) for d in docs]
    avg = sum(len(t) for t in toks) / max(1, len(toks))
    df: Counter = Counter()
    for t in toks:
        df.update(set(t))
    n = len(docs)
    scores = []
    for t in toks:
        tf = Counter(t)
        s = 0.0
        for q in set(tokenize(query)):
            if q in tf:
                idf = math.log(1 + (n - df[q] + 0.5) / (df[q] + 0.5))
                s += idf * tf[q] * (k1 + 1) / (tf[q] + k1 * (1 - b + b * len(t) / avg))
        scores.append(s)
    return scores


def _rank(scores: list[float]) -> dict[int, int]:
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return {i: r for r, i in enumerate(order) if scores[i] > 0}


def search(db: Session, query: str, k: int = 3, embedder: Embedder | None = None, reranker=None, rrf_k: int = 60) -> list[Hit]:
    chunks = list(db.scalars(select(Chunk).order_by(Chunk.id)))
    if not chunks:
        return []
    emb = embedder or get_embedder()
    qv = emb.embed([query], query=True)[0]
    dense = [sum(a * b for a, b in zip(qv, c.embedding)) if len(c.embedding) == len(qv) else 0.0 for c in chunks]
    sparse = bm25_scores(query, [f"{c.title}. {c.text}" for c in chunks])
    rd, rs = _rank(dense), _rank(sparse)
    fused = {i: (1 / (rrf_k + rd[i]) if i in rd else 0.0) + (1 / (rrf_k + rs[i]) if i in rs else 0.0) for i in set(rd) | set(rs)}
    top = sorted(fused, key=lambda i: -fused[i])[: max(k * 3, k) if reranker else k]
    hits = [Hit(chunks[i].id, chunks[i].doc_id, chunks[i].title, chunks[i].text, fused[i]) for i in top]
    if reranker:
        scores = reranker.score(query, [h.text for h in hits])
        hits = [h for _, h in sorted(zip(scores, hits), key=lambda p: -p[0])][:k]
    return hits


class CrossEncoderReranker:
    """bge-reranker-v2-m3 cross-encoder (optional heavy dependency: sentence-transformers)."""

    def __init__(self, name: str = "BAAI/bge-reranker-v2-m3"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, t) for t in texts])]
