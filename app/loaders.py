"""Document loaders.

Hand-written rather than imported from langchain-community (which is being sunset)
for two reasons:

1. Owning the loader means owning the metadata. Page numbers are what make real
   citations possible ("policy.pdf, p. 12") instead of vague ones ("policy.pdf").
2. Understanding what a Document actually is - text plus metadata - is the first
   thing worth learning about RAG.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import re
from pathlib import Path

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".md", ".markdown", ".txt", ".rst"}


def file_hash(path: Path) -> str:
    """Content hash, used by the ingestion manifest to skip unchanged files."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


# "Item 7. Management's Discussion..." - the 10-K section structure. A table of
# contents page lists every item, so a page naming more than two is not a heading.
_ITEM_RE = re.compile(r"^\s*item\s+(\d{1,2}[a-c]?)\s*[.:\-\u2014]?\s+([A-Za-z][^\n]{3,70})",
                      re.IGNORECASE | re.MULTILINE)


def normalise_whitespace(text: str) -> str:
    """pypdf renders table cells as "value \\n \\n value"; a 10-K page can be a third
    whitespace. Collapse it: fewer tokens to embed, index and pay for, same content."""
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{2,}", "\n", text).strip()


def _pdf_pages(path: Path) -> list[str]:
    """Page texts, cached by content hash: parsing 12k pages takes minutes, and every
    chunking experiment would otherwise pay it again."""
    from app.config import get_settings

    cache = get_settings().parsed_cache_dir / f"{file_hash(path)}.json.gz"
    if cache.exists():
        return json.loads(gzip.decompress(cache.read_bytes()))
    from pypdf import PdfReader

    pages = [(page.extract_text() or "") for page in PdfReader(str(path)).pages]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(gzip.compress(json.dumps(pages).encode()))
    return pages


def _load_pdf(path: Path) -> list[Document]:
    docs: list[Document] = []
    section = ""
    for i, raw in enumerate(_pdf_pages(path), start=1):
        text = normalise_whitespace(raw)
        items = _ITEM_RE.findall(text)
        if 0 < len(items) <= 2:
            number, title = items[0]
            section = f"Item {number.upper()}. {title.strip()}"
        if not text:
            # Scanned/image-only page. Phase 6 would OCR this.
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={"source": path.name, "path": str(path), "page": i,
                          "section": section},
            )
        )
    if not docs:
        logger.warning("%s produced no extractable text (scanned PDF?)", path.name)
    return docs


def _load_docx(path: Path) -> list[Document]:
    import docx  # python-docx

    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    # Tables are frequently where the actual answers live in business documents.
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    text = "\n".join(parts).strip()
    if not text:
        return []
    return [
        Document(
            page_content=text,
            metadata={"source": path.name, "path": str(path), "page": 1},
        )
    ]


def _load_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [
        Document(
            page_content=text,
            metadata={"source": path.name, "path": str(path), "page": 1},
        )
    ]


_LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".md": _load_text,
    ".markdown": _load_text,
    ".txt": _load_text,
    ".rst": _load_text,
}


def load_file(path: Path) -> list[Document]:
    """Load one file into a list of Documents (one per page for PDFs)."""
    suffix = path.suffix.lower()
    loader = _LOADERS.get(suffix)
    if loader is None:
        raise ValueError(f"Unsupported file type: {suffix}")
    docs = loader(path)
    digest = file_hash(path)
    extra = _sidecar(path.parent).get(path.name, {})
    for d in docs:
        d.metadata["file_hash"] = digest
        d.metadata.update(extra)
        d.metadata.setdefault("acl", "public")
    return docs


def _sidecar(directory: Path) -> dict[str, dict]:
    """Optional `documents.json` beside the files: per-file metadata (title,
    company, period, `acl` group) attached to every chunk of that file."""
    path = directory / "documents.json"
    return json.loads(path.read_text()) if path.exists() else {}


def discover_files(data_dir: Path) -> list[Path]:
    """Every supported file under data_dir, recursively, in stable order."""
    if not data_dir.exists():
        return []
    return sorted(
        p
        for p in data_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_SUFFIXES
        and not p.name.startswith(".")
        and p.name != "documents.json"
    )
