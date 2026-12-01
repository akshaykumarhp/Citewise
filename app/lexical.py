"""BM25 lexical index.

Dense retrieval fails hardest exactly where precision matters most: exact
identifiers, product codes, error codes, version numbers, surnames, acronyms.
An embedding of "ISO-27001" lands near "information security standard" — which is
semantically right and operationally useless when the user typed the code because
they want the passage containing that code.

BM25 is the opposite failure mode: it cannot match "vacation" to "annual leave",
but it will find "ISO-27001" every single time. Running both and fusing the
rankings covers each one's blind spot. That is the whole argument for hybrid search.

**Index lifecycle.** BM25 needs the full corpus to compute term statistics, so it
cannot be built incrementally the way the vector store is. Instead it is rebuilt
from the Chroma collection after any ingest that wrote chunks. That is cheap —
no embedding calls, just tokenising and counting — and it guarantees the lexical
and dense indexes never disagree about what is in the corpus.

The index persists as plain numpy arrays plus gzipped JSON chunks (no pickle), so
it loads in milliseconds and never breaks on a library upgrade.
"""

from __future__ import annotations

import gzip
import json
import logging
import re
from pathlib import Path

import numpy as np
from langchain_core.documents import Document

from app.config import get_settings

logger = logging.getLogger(__name__)

# Keeps compound identifiers whole: "iso-27001", "v1.2.3", "gemini-embedding-001".
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
_SPLIT_RE = re.compile(r"[-_./]")


# Function words, plus the instruction boilerplate analyst questions carry ("give a
# response", "please answer", "rely on the details shown"). On FinanceBench they made
# up most of each query and pulled BM25 toward any chunk with ordinary prose.
STOPWORDS = frozenset("""
a about above after all also an and any are as at be been before being below between
both but by can could did do does doing during each few for from further had has have
having he her here hers him his how i if in into is it its itself just me more most my
no nor not now of off on once only or other our out over own same she should so some
such than that the their theirs them then there these they this those through to too
under until up very was we were what when where which while who whom why will with
would you your yours
answer answers question questions please give provide response respond calculate
compute using use used based basing rely relying primarily shown details detail
information within statement statements following help assume need we us
""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase, drop stopwords, keep compound identifiers whole, and also emit
    their parts.

    Emitting both forms means a query for `27001` matches a document containing
    `ISO-27001`, and a query for the full code still scores higher because it
    matches the compound token too.
    """
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(text.lower()):
        if match in STOPWORDS:
            continue
        tokens.append(match)
        if _SPLIT_RE.search(match):
            tokens.extend(p for p in _SPLIT_RE.split(match) if p)
    return tokens


class LexicalIndex:
    """A BM25 index over the same chunks the vector store holds.

    Term weights are precomputed at build time into a term -> (docs, weights)
    postings layout, so a query is a few numpy slices and loading is `np.load` -
    no re-tokenising the corpus on every cold start, which matters on serverless.
    Scoring is Okapi BM25 with Lucene's always-positive idf.
    """

    K1 = 1.5
    B = 0.75

    def __init__(self, ids: list[str], texts: list[str], metadatas: list[dict],
                 _arrays: dict | None = None):
        self.ids = ids
        self.texts = texts
        self.metadatas = metadatas
        if _arrays is not None:
            terms = gzip.decompress(_arrays["vocab"].tobytes()).decode().split("\n")
            self.vocab = {t: i for i, t in enumerate(terms)}
            self.indptr = _arrays["indptr"]
            self.doc_ids = _arrays["doc_ids"]
            self.weights = _arrays["weights"]
            return

        from collections import Counter

        counts = [Counter(tokenize(t)) for t in texts]
        lengths = np.array([sum(c.values()) for c in counts], dtype=np.float32)
        avgdl = float(lengths.mean()) if len(lengths) else 0.0
        postings: dict[str, list[tuple[int, int]]] = {}
        for doc, counter in enumerate(counts):
            for term, tf in counter.items():
                postings.setdefault(term, []).append((doc, tf))

        n = len(texts)
        self.vocab = {t: i for i, t in enumerate(postings)}
        indptr, doc_ids, weights = [0], [], []
        for term_postings in postings.values():
            docs = np.array([d for d, _ in term_postings])
            tf = np.array([f for _, f in term_postings], dtype=np.float32)
            idf = np.log1p((n - len(docs) + 0.5) / (len(docs) + 0.5))
            norm = self.K1 * (1 - self.B + self.B * lengths[docs] / avgdl)
            doc_ids.append(docs)
            weights.append(idf * tf * (self.K1 + 1) / (tf + norm))
            indptr.append(indptr[-1] + len(docs))
        self.indptr = np.array(indptr, dtype=np.int64)
        self.doc_ids = np.concatenate(doc_ids or [np.zeros(0)]).astype(np.int32)
        self.weights = np.concatenate(weights or [np.zeros(0)]).astype(np.float16)

    def __len__(self) -> int:
        return len(self.ids)

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.ids), dtype=np.float32)
        for term in tokenize(query):  # repeated terms count again, as in Okapi
            t = self.vocab.get(term)
            if t is not None:
                lo, hi = self.indptr[t], self.indptr[t + 1]
                np.add.at(scores, self.doc_ids[lo:hi], self.weights[lo:hi])
        return scores

    def search(self, query: str, k: int = 20,
               allowed: np.ndarray | None = None) -> list[tuple[Document, float]]:
        """Top-k by BM25 score, highest first. Zero-scoring documents are dropped.

        `allowed` is an optional boolean mask applied before ranking, so a
        metadata filter can't leave fewer than k results when matches exist.
        """
        if not self.ids:
            return []
        scores = self.scores(query)
        if allowed is not None:
            scores = np.where(allowed, scores, 0.0)
        top = np.argsort(-scores)[:k]
        # A document sharing no terms with the query scores 0. That is not a weak
        # match, it is a non-match, and it must not reach fusion.
        return [
            (Document(page_content=self.texts[i], metadata=dict(self.metadatas[i])),
             float(scores[i]))
            for i in top if scores[i] > 0
        ]

    # -- persistence --------------------------------------------------------

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        chunks = gzip.compress(json.dumps(
            {"ids": self.ids, "texts": self.texts, "metadatas": self.metadatas}
        ).encode())
        with path.open("wb") as fh:  # a handle, so numpy doesn't append ".npz"
            # Vocab as gzipped UTF-8 lines: a fixed-width unicode array of 77k terms
            # is 26 MB of padding.
            vocab = gzip.compress("\n".join(self.vocab).encode())
            np.savez_compressed(
                fh, vocab=np.frombuffer(vocab, dtype=np.uint8), indptr=self.indptr,
                doc_ids=self.doc_ids, weights=self.weights,
                chunks=np.frombuffer(chunks, dtype=np.uint8),
            )

    @classmethod
    def load(cls, path: Path) -> "LexicalIndex | None":
        if not path.exists():
            return None
        try:
            with np.load(path) as data:
                arrays = {k: data[k] for k in data.files}
            raw = json.loads(gzip.decompress(arrays.pop("chunks").tobytes()))
            return cls(raw["ids"], raw["texts"], raw["metadatas"], _arrays=arrays)
        except Exception:  # noqa: BLE001 - corrupt or old format means "rebuild"
            logger.warning("lexical index at %s is unreadable - re-run ingest", path)
            return None


def build_from_vectorstore() -> LexicalIndex:
    """Rebuild the lexical index from whatever is currently in the vector store.

    Reads documents and metadata only — no embedding function needed, so this
    never requires an API key.
    """
    from app.vectorstore import all_chunks

    ids, texts, metadatas = all_chunks()
    return LexicalIndex(ids=ids, texts=texts, metadatas=metadatas)


def rebuild_index() -> int:
    """Rebuild and persist. Returns the number of documents indexed."""
    settings = get_settings()
    index = build_from_vectorstore()
    index.save(settings.lexical_index_path)
    logger.info("rebuilt lexical index: %d documents", len(index))
    return len(index)


_cached: LexicalIndex | None = None
_cached_mtime: float | None = None


def get_lexical_index() -> LexicalIndex | None:
    """Load the persisted index, reloading if it changed on disk."""
    global _cached, _cached_mtime
    settings = get_settings()
    path = settings.lexical_index_path
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    if _cached is None or _cached_mtime != mtime:
        _cached = LexicalIndex.load(path)
        _cached_mtime = mtime
    return _cached


def reset_cache() -> None:
    """Drop the in-process cache. Tests and `--rebuild` use this."""
    global _cached, _cached_mtime
    _cached = None
    _cached_mtime = None
