"""Vercel entrypoint: the FastAPI app as a serverless function.

The deploy bundle is read-only and Chroma opens its SQLite file for writing, so
the prebuilt index is copied to /tmp once per cold start.
"""

import os
import shutil
from pathlib import Path

_src = Path(__file__).resolve().parent.parent / "data" / "chroma"
_dst = Path("/tmp/chroma")
if not _dst.exists():
    shutil.copytree(_src, _dst)
os.environ.setdefault("CHROMA_DIR", str(_dst))

from app.api import app  # noqa: E402,F401
