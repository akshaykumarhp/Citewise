"""Vercel entrypoint: the FastAPI app as one Python function.

Everything it reads is shipped in the bundle, read-only: the numpy vector index
(data/index), the BM25 arrays (data/lexical.npz) and the bge-small ONNX model
(models/). Nothing is written at runtime, so there is no /tmp copying.
"""

from app.api import app  # noqa: F401
