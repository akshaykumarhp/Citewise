"""Local embeddings: BAAI/bge-small-en-v1.5 on onnxruntime, no API calls.

Why not Gemini for this corpus? Its free tier embeds 100 texts per minute, and the
FinanceBench corpus is tens of thousands of chunks - an hour per index build, and
every chunking experiment needs a rebuild. Locally it is a couple of minutes, free,
and the deployed demo embeds queries without touching any quota.

bge is asymmetric like Gemini's task types: queries get an instruction prefix,
passages don't. Output is CLS-pooled and L2-normalised, so cosine == dot product.

Deliberately not `fastembed`: two libraries (`onnxruntime`, `tokenizers`) and ~30
lines replace it and its eight transitive dependencies, which matters inside a
serverless bundle.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings

from app.config import PROJECT_ROOT

REPO = "Qdrant/bge-small-en-v1.5-onnx-Q"  # int8-quantised ONNX export, 66 MB
MODEL_DIR = PROJECT_ROOT / "models" / "bge-small-en-v1.5"
FILES = ("model_optimized.onnx", "tokenizer.json")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_TOKENS = 512
DIMENSIONS = 384


def ensure_model(directory: Path = MODEL_DIR) -> Path:
    """Download the model files once. The deploy bundle ships them pre-fetched."""
    if not all((directory / f).exists() for f in FILES):
        from huggingface_hub import snapshot_download

        snapshot_download(REPO, allow_patterns=list(FILES), local_dir=directory)
    return directory


class LocalEmbeddings(Embeddings):
    _lock = threading.Lock()
    _session = None
    _tokenizer = None

    def _load(self):
        with self._lock:
            if LocalEmbeddings._session is None:
                import onnxruntime
                from tokenizers import Tokenizer

                directory = ensure_model()
                tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
                tokenizer.enable_truncation(MAX_TOKENS)
                tokenizer.enable_padding()
                LocalEmbeddings._tokenizer = tokenizer
                LocalEmbeddings._session = onnxruntime.InferenceSession(
                    str(directory / "model_optimized.onnx"),
                    providers=["CPUExecutionProvider"],
                )
        return LocalEmbeddings._session, LocalEmbeddings._tokenizer

    def _embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        session, tokenizer = self._load()
        inputs = {i.name for i in session.get_inputs()}
        out = []
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer.encode_batch(texts[start : start + batch_size])
            feed = {
                "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
            }
            hidden = session.run(None, {k: v for k, v in feed.items() if k in inputs})[0]
            cls = hidden[:, 0]
            out.append(cls / np.linalg.norm(cls, axis=1, keepdims=True))
        return np.vstack(out) if out else np.zeros((0, DIMENSIONS), dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._embed([QUERY_PREFIX + text])[0].tolist()
