"""Vector store access.

Everything else in the codebase talks to the vector store through the small surface
in this module, so the backend is a one-setting swap:

- `numpy` (default) - a vectors file and a chunks file, brute-force cosine search.
  At tens of thousands of chunks a matrix-vector product is a few milliseconds, the
  index is two files a serverless function can ship read-only, and there is nothing
  to run. Past ~1M chunks it wants an ANN index (pgvector/HNSW).
- `chroma` persists to a directory on disk, with an HNSW index.
- `pgvector` stores vectors in PostgreSQL (`VECTOR_BACKEND=pgvector`, `DATABASE_URL`).
  The realistic production answer: backups, replication and access control come
  from a database you already operate.

A note on the distance metric: Chroma defaults to squared L2. We explicitly ask for
cosine, because our embeddings are unit-normalised and cosine is what the embedding
model was trained against. PGVector defaults to cosine already.
"""

from __future__ import annotations

import gzip
import json
import threading
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from app.config import get_settings
from app.embeddings import get_embeddings


def _backend() -> str:
    return get_settings().vector_backend.lower()


def _pg() -> bool:
    return _backend() == "pgvector"


def matches(metadata: dict, where: dict) -> bool:
    """Metadata filter: equality, or membership when given a list or {"$in": [...]}.

    The numpy store and BM25 apply filters with this; Chroma and pgvector apply the
    same semantics natively, so every retriever sees the same corpus slice.
    """
    for key, expected in where.items():
        actual = metadata.get(key)
        if isinstance(expected, dict):  # e.g. {"$in": [...]}
            values = expected.get("$in")
            if values is not None and actual not in values:
                return False
        elif isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def chroma_where(where: dict) -> dict:
    """Chroma rejects multi-key filters; it wants them wrapped in `$and`."""
    return where if len(where) <= 1 else {"$and": [{k: v} for k, v in where.items()]}


class NumpyStore:
    """Brute-force cosine search over unit vectors held in one float16 matrix.

    Duck-types the slice of the LangChain VectorStore API the pipeline uses. Loaded
    once per process and reloaded only when the files change on disk.
    """

    _cache: dict[str, tuple[float, tuple]] = {}
    _lock = threading.Lock()

    def __init__(self, directory: Path, embeddings: Embeddings | None = None):
        self.directory = directory
        self.embeddings = embeddings

    @property
    def _files(self) -> tuple[Path, Path]:
        return self.directory / "vectors.npy", self.directory / "chunks.json.gz"

    def _load(self) -> tuple[np.ndarray, list[str], list[str], list[dict]]:
        vectors_path, chunks_path = self._files
        if not chunks_path.exists():
            return np.zeros((0, 0), np.float16), [], [], []
        mtime = chunks_path.stat().st_mtime
        key = str(self.directory)
        with self._lock:
            cached = self._cache.get(key)
            if cached is None or cached[0] != mtime:
                raw = json.loads(gzip.decompress(chunks_path.read_bytes()))
                data = (np.load(vectors_path), raw["ids"], raw["texts"], raw["metadatas"])
                self._cache[key] = (mtime, data)
            return self._cache[key][1]

    def _save(self, vectors, ids, texts, metadatas) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        vectors_path, chunks_path = self._files
        np.save(vectors_path, np.asarray(vectors, dtype=np.float16))
        chunks_path.write_bytes(gzip.compress(json.dumps(
            {"ids": ids, "texts": texts, "metadatas": metadatas}).encode()))

    def all(self, where: dict | None = None):
        _, ids, texts, metas = self._load()
        keep = [i for i, m in enumerate(metas) if not where or matches(m, where)]
        return [ids[i] for i in keep], [texts[i] for i in keep], [dict(metas[i]) for i in keep]

    def add_documents(self, documents: list[Document], ids: list[str]) -> None:
        new = np.asarray(self.embeddings.embed_documents([d.page_content for d in documents]),
                         dtype=np.float16)
        vectors, old_ids, texts, metas = self._load()
        replaced = set(ids)  # deterministic ids: re-adding a chunk replaces it
        keep = [i for i, cid in enumerate(old_ids) if cid not in replaced]
        base = vectors[keep] if len(keep) else np.zeros((0, new.shape[1]), np.float16)
        self._save(
            np.vstack([base, new]),
            [old_ids[i] for i in keep] + list(ids),
            [texts[i] for i in keep] + [d.page_content for d in documents],
            [metas[i] for i in keep] + [dict(d.metadata) for d in documents],
        )

    def delete(self, ids: list[str]) -> None:
        vectors, old_ids, texts, metas = self._load()
        drop = set(ids)
        keep = [i for i, cid in enumerate(old_ids) if cid not in drop]
        self._save(vectors[keep], [old_ids[i] for i in keep], [texts[i] for i in keep],
                   [metas[i] for i in keep])

    def delete_collection(self) -> None:
        for path in self._files:
            path.unlink(missing_ok=True)

    def similarity_search_with_relevance_scores(
        self, query: str, k: int = 4, filter: dict | None = None
    ) -> list[tuple[Document, float]]:
        vectors, ids, texts, metas = self._load()
        if not ids:
            return []
        q = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        scores = vectors.astype(np.float32) @ q
        if filter:
            allowed = np.array([matches(m, filter) for m in metas])
            scores = np.where(allowed, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [
            (Document(page_content=texts[i], metadata=dict(metas[i])), float(scores[i]))
            for i in top if np.isfinite(scores[i])
        ]


def get_vectorstore(embeddings: Embeddings | None = None) -> VectorStore:
    return _store(embeddings or get_embeddings())


def _store(embeddings: Embeddings | None = None) -> VectorStore:
    """The raw store. No embedding function is needed to read metadata or delete,
    so stats and maintenance never require an API key."""
    settings = get_settings()
    if _backend() == "numpy":
        return NumpyStore(settings.index_dir, embeddings)
    if _pg():
        from langchain_postgres import PGVector

        if not settings.database_url:
            raise RuntimeError("VECTOR_BACKEND=pgvector needs DATABASE_URL")
        return PGVector(
            embeddings=embeddings,
            connection=settings.database_url,
            collection_name=settings.collection_name,
            embedding_length=settings.vector_dimensions,
            use_jsonb=True,
        )

    from langchain_chroma import Chroma

    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def all_chunks(where: dict | None = None) -> tuple[list[str], list[str], list[dict]]:
    """(ids, texts, metadatas) for every stored chunk, optionally filtered by
    metadata equality. Used for stats, deletes and rebuilding the BM25 index."""
    settings = get_settings()
    if _backend() == "numpy":
        return _store().all(where)
    if _pg():
        from sqlalchemy import create_engine, text

        _store()  # creates the tables on first use
        engine = create_engine(settings.database_url)
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT e.id, e.document, e.cmetadata FROM langchain_pg_embedding e "
                    "JOIN langchain_pg_collection c ON e.collection_id = c.uuid "
                    "WHERE c.name = :name ORDER BY e.id"
                ),
                {"name": settings.collection_name},
            ).all()
        engine.dispose()
        rows = [
            r for r in rows
            if not where or matches(r[2] or {}, where)
        ]
        return [r[0] for r in rows], [r[1] for r in rows], [dict(r[2] or {}) for r in rows]

    if not settings.chroma_dir.exists():
        return [], [], []
    raw = _store().get(where=chroma_where(where) if where else None,
                       include=["documents", "metadatas"])
    return (
        raw.get("ids") or [],
        raw.get("documents") or [],
        [dict(m or {}) for m in (raw.get("metadatas") or [])],
    )


def collection_stats(where: dict | None = None) -> dict:
    """Counts and per-source breakdown, without needing an API key."""
    _, _, metadatas = all_chunks(where)
    sources: dict[str, int] = {}
    for meta in metadatas:
        name = meta.get("source", "unknown")
        sources[name] = sources.get(name, 0) + 1
    return {"chunks": len(metadatas), "sources": dict(sorted(sources.items()))}


def delete_by_source(source: str) -> int:
    """Remove every chunk originating from one file. Used when a file changes."""
    ids, _, _ = all_chunks(where={"source": source})
    if ids:
        _store().delete(ids=ids)
    return len(ids)


def reset_collection() -> None:
    """Drop the whole collection. `ingest --rebuild` uses this."""
    if _backend() == "chroma" and not get_settings().chroma_dir.exists():
        return
    _store().delete_collection()
