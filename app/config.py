"""Typed, .env-driven configuration.

Everything tunable lives here so that no magic constants end up scattered through
the pipeline. Change a value in .env, not in the code.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- credentials -------------------------------------------------------
    google_api_key: str = Field(default="", description="Gemini Developer API key")

    # --- embeddings ----------------------------------------------------------
    # "local" = bge-small-en-v1.5 on onnxruntime (free, no quota, 384 dims) |
    # "gemini" = gemini-embedding-001 (free tier: 100 texts/minute)
    embedding_backend: str = "local"

    # --- models ------------------------------------------------------------
    # Gemini model IDs move fast. Run `python -m app.cli check` to list the
    # models your key can actually reach today.
    chat_model: str = "gemini-3.1-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    # gemini-embedding-001 supports 128-3072; 768 is the documented sweet spot
    # and keeps the on-disk index small.
    embedding_dimensions: int = 768
    temperature: float = 0.0
    # The eval judge. A different, larger model reduces self-preference - but on the
    # free tier every other model allows ~20 requests/day, so it defaults to
    # CHAT_MODEL. Set it on a paid key. Empty = CHAT_MODEL.
    judge_model: str = ""
    # Raise on LLM failures instead of degrading (rerank -> fusion order, etc.).
    # The eval turns this on; serving keeps the graceful fallbacks.
    strict_llm: bool = False

    # --- chunking ----------------------------------------------------------
    # gemini-embedding-001 caps input at 2048 tokens. 1200 characters is
    # ~300 tokens, comfortably inside the limit with room for long words.
    chunk_size: int = 1200
    chunk_overlap: int = 200

    # --- retrieval ---------------------------------------------------------
    retrieval_k: int = 5
    # Chroma cosine "relevance score" is 1 - distance, so higher is better.
    # Below this, a chunk is treated as noise and dropped by the grader.
    relevance_threshold: float = 0.35

    # "hybrid" (dense + BM25, fused) | "dense" | "lexical"
    retrieval_mode: str = "hybrid"
    # Candidates fetched from EACH retriever before fusion and reranking.
    # Retrieval is a recall problem: fetch wide here, narrow later.
    candidate_k: int = 20
    rrf_k: int = 60
    dense_weight: float = 1.0
    lexical_weight: float = 1.0

    # --- reranking ---------------------------------------------------------
    # "llm" (one Gemini call, no extra deps) | "cross-encoder" (needs torch) | "none"
    rerank_backend: str = "llm"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Reranked scores are 0-1 but mean something different from cosine relevance,
    # so they get their own floor. 0.3 == a score of 3/10 from the LLM reranker.
    rerank_threshold: float = 0.4  # chosen from the dev refusal sweep: eval/threshold.json

    # --- chunking strategy (Phase 4 experiments) ----------------------------
    # "recursive" (natural boundaries) | "fixed" (blind fixed-size slices)
    chunk_strategy: str = "recursive"
    # Parent-document retrieval: >0 embeds small chunks but hands the model the
    # surrounding parent chunk of this many characters. 0 = off.
    parent_chunk_size: int = 0
    # Prepend "<title> | <section> | p.<n>" to each chunk before embedding.
    contextual_headers: bool = True  # chosen: see README results

    # --- Phase 6 retrieval extras (off until the eval says they help) -------
    # HyDE: embed a hypothetical answer instead of the question for dense search.
    hyde: bool = False
    # Agentic retrieval: after grading, an LLM critique checks the context covers the
    # whole question and proposes searches for missing parts, up to this many rounds.
    agentic_retries: int = 0
    # Resolve follow-ups against the conversation before retrieval.
    query_rewrite: bool = True
    # Client-side pacing of LLM calls (free tier: 15/min for flash-lite). 0 = off.
    llm_requests_per_minute: float = 0
    llm_max_retries: int = 2
    llm_timeout_seconds: float = 25.0

    # --- vector store backend (Phase 5) -------------------------------------
    # "numpy" (two files, brute force) | "chroma" (local HNSW) | "pgvector" (DATABASE_URL)
    vector_backend: str = "numpy"
    database_url: str = ""

    # --- serving / hardening (Phase 5) --------------------------------------
    # Comma-separated. "*" is fine on localhost, narrow it anywhere public.
    allowed_origins: str = "*"
    # Requests per minute per client IP on /ask*, /ingest. 0 = unlimited.
    rate_limit_per_minute: int = 30
    # When set, /ingest requires `Authorization: Bearer <token>`.
    admin_token: str = ""
    # Document-level access control: JSON {"<token>": ["group", ...]}. Callers with
    # no token see `acl: public` documents only.
    user_tokens: str = ""
    # Semantic answer cache: reuse an answer when a new standalone question embeds
    # this close to a cached one. 0 disables.
    answer_cache_similarity: float = 0.97
    # USD per million tokens, for the cost estimate in responses. 0 = tokens only.
    # gemini-3.1-flash-lite paid-tier list prices (aistudio.google.com/docs/pricing,
    # Nov 2026 - verify). The free tier costs $0; this prices the same traffic on paid.
    input_cost_per_mtok: float = 0.25
    output_cost_per_mtok: float = 1.50

    # --- paths -------------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "corpus" / "financebench"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    parsed_cache_dir: Path = PROJECT_ROOT / "data" / "parsed"
    manifest_path: Path = PROJECT_ROOT / "data" / "manifest.json"
    lexical_index_path: Path = PROJECT_ROOT / "data" / "lexical.npz"
    collection_name: str = "knowledge_base"

    # --- ingestion ---------------------------------------------------------
    embed_batch_size: int = 50
    max_retries: int = 5

    @property
    def vector_dimensions(self) -> int:
        if self.embedding_backend == "local":
            from app.local_embeddings import DIMENSIONS

            return DIMENSIONS
        return self.embedding_dimensions

    def require_api_key(self) -> str:
        if not self.google_api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your key "
                "from https://aistudio.google.com/apikey"
            )
        return self.google_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
