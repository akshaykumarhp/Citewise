"""Evaluation harness: prove it works, and measure every change.

    python -m app.cli eval --split dev                     # tune on this
    python -m app.cli eval --split test                    # report this, once
    python -m app.cli eval --retrieval-only --rerank none  # no LLM calls at all
    python -m app.cli eval --set agentic_retries=1 --name agent
    python -m app.cli eval --gate                          # fail if below eval/baseline.json

Questions live in `eval/questions.jsonl` (built by scripts/build_questions.py): 240
over the FinanceBench corpus, typed, split dev/test. Scores are reported **per
type**, because the average hides exactly the questions a system fails on.

Retrieval metrics are computed on the ranked list *before* grading:

- page_hit@k   a chunk from the gold filing AND an evidence page is in the top k
- doc_recall@k fraction of the gold filings present in the top k (multi-doc: both?)
- MRR / nDCG   on page-level relevance (doc-level where no evidence page is given)

Answer metrics:

- correct      numeric gold answers are checked by parsing numbers out of the answer
               (scale-insensitive, 2% tolerance) - no judge needed, no judge bias.
               Text answers, unanswerable and ambiguous questions use the LLM judge
               against the reference answer.
- faithful     judge: is every claim supported by the excerpts it cites?
- abstained    refused (by the relevance gate, or in the answer's own words)

Latency is per question, end to end, *excluding* time spent waiting on the
client-side free-tier rate limiter. Cost is tokens x configured list prices.

Runs checkpoint every finished question to `eval/reports/<name>.rows.jsonl`;
`--resume` continues after a quota error instead of starting over.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.prompts import ChatPromptTemplate

from app.config import PROJECT_ROOT, get_settings

QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.jsonl"
REPORTS_DIR = PROJECT_ROOT / "eval" / "reports"
BASELINE_PATH = PROJECT_ROOT / "eval" / "baseline.json"
TYPES = ["numbers_tables", "single_fact", "multi_step", "multi_doc", "multi_turn",
         "unanswerable", "ambiguous"]
# A metric may drop this much below the baseline before the gate fails - room for
# judge noise, not for regressions.
GATE_TOLERANCE = 0.02

JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You grade a question-answering system over company filings. It must "
            "answer ONLY from the context it was given, citing it, and must decline "
            "when the context does not contain the answer.\n\n"
            "Score each field:\n"
            "- faithfulness (0, 0.5, 1): 1 if every factual claim in ANSWER is "
            "supported by CONTEXT; 0.5 if a minor claim is unsupported; 0 if any "
            "substantive claim is unsupported. A refusal is faithful.\n"
            "- correctness (0, 0.5, 1): does ANSWER agree with REFERENCE on the "
            "substance (numbers within rounding, same conclusion)? If REFERENCE is "
            "'UNANSWERABLE', 1 only if ANSWER declines. If REFERENCE starts with "
            "'AMBIGUOUS', 1 only if ANSWER points out the ambiguity - asking which one "
            "is meant, or answering each reading separately and clearly labelled.\n"
            "- refused (true/false): does ANSWER decline, saying the documents don't "
            "contain the information?\n\n"
            'Output ONLY JSON: {{"faithfulness": x, "correctness": x, "refused": true|false}}',
        ),
        (
            "human",
            "QUESTION: {question}\n\nREFERENCE: {reference}\n\nCONTEXT:\n{context}\n\n"
            "ANSWER:\n{answer}\n\nJSON:",
        ),
    ]
)


@dataclass
class EvalConfig:
    name: str = ""
    mode: str | None = None
    rerank_backend: str | None = None
    candidate_k: int | None = None
    k: int | None = None
    retrieval_only: bool = False
    # Settings to override for the run, e.g. {"agentic_retries": 1}.
    overrides: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        s = get_settings()
        extra = "".join(f"_{k}={v}" for k, v in sorted(self.overrides.items()))
        return (f"{self.mode or s.retrieval_mode}-{self.rerank_backend or s.rerank_backend}"
                f"-k{self.k or s.retrieval_k}{extra}" + ("-retrieval" if self.retrieval_only
                                                          else ""))


def load_questions(path: Path = QUESTIONS_PATH, split: str = "all",
                   types: list[str] | None = None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows
            if (split == "all" or r.get("split") == split)
            and (not types or r.get("type") in types)]


# --- numeric answers -----------------------------------------------------------

_NUM = re.compile(r"(\()?-?\$?\s*(\d[\d,]*\.?\d*|\.\d+)\s*(%|percent)?\)?\s*"
                  r"(thousand|million|billion|trillion|[kmb]n?\b)?", re.IGNORECASE)
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "mn": 1e6,
          "billion": 1e9, "b": 1e9, "bn": 1e9, "trillion": 1e12}


def parse_numbers(text: str) -> list[float]:
    """Numbers in an answer, minus citation markers and bare years - "[2]" and
    "FY2018" are not candidate answers, and would otherwise match small golds."""
    out = []
    text = re.sub(r"\[\d+\]", " ", text or "")
    text = re.sub(r"\b(FY|Q[1-4]\s*)?(19[89]\d|20[0-4]\d)\b(?![.,]\d)", " ", text)
    for neg, digits, _pct, scale in _NUM.findall(text):
        try:
            value = float(digits.replace(",", ""))
        except ValueError:
            continue
        out.append(-value if neg else value)
        if scale:
            out.append(out[-1] * _SCALE.get(scale.lower(), 1))
    return out


def number_matches(gold: str, answer: str, tolerance: float = 0.02) -> bool:
    """Does any number in `answer` equal the gold number, up to rounding and units?

    Scale-insensitive on purpose: "$1,577 million", "1.577 billion" and "1577"
    (from a table headed "in millions") are all the same answer.
    """
    golds = parse_numbers(gold)
    if not golds:
        return False
    g = abs(golds[0])
    for n in parse_numbers(answer):
        for scale in (1, 1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9):
            # Sign-insensitive: "(370)", "-370" and "a decrease of 370" agree.
            if abs(abs(n) * scale - g) <= max(tolerance * g, 0.051):
                return True
    return False


# --- retrieval metrics -----------------------------------------------------------


def retrieval_metrics(retrieved: list[tuple[str, int]], sources: list[str],
                      pages: list[int]) -> dict[str, float]:
    """Page-level relevance when evidence pages are known, else document-level."""
    gold_docs = set(sources)
    pages_set = set(pages)
    rels = [1 if s in gold_docs and (not pages_set or p in pages_set) else 0
            for s, p in retrieved]
    first = next((i for i, r in enumerate(rels, start=1) if r), None)
    dcg = sum(r / math.log2(i + 1) for i, r in enumerate(rels, start=1))
    idcg = sum(r / math.log2(i + 1) for i, r in enumerate(sorted(rels, reverse=True), 1))
    found = {s for s, _ in retrieved}
    return {
        "hit": float(first is not None),
        "doc_recall": len(gold_docs & found) / len(gold_docs),
        "rr": 1.0 / first if first else 0.0,
        "ndcg": dcg / idcg if idcg else 0.0,
    }


# --- judge -----------------------------------------------------------------------


def _parse_judge(raw: Any) -> dict[str, Any]:
    from app.graph import _text

    text = _text(raw)
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start : end + 1])
        return {
            "faithfulness": float(data.get("faithfulness", 0)),
            "correctness": float(data.get("correctness", 0)),
            "refused": bool(data.get("refused", False)),
        }
    except (json.JSONDecodeError, ValueError, TypeError):
        return {}


def judge(question: str, reference: str, context: str, answer: str) -> dict[str, Any]:
    from app.graph import get_llm

    judge_model = get_settings().judge_model
    llm = get_llm(model=judge_model) if judge_model else get_llm()
    response = (JUDGE_PROMPT | llm).invoke(
        {"question": question, "reference": reference, "context": context or "(none)",
         "answer": answer}
    )
    return _parse_judge(response)


def cited_context(answer: str, kept: list) -> str:
    """Only the excerpts the answer cites, keeping their [n] numbers.

    Faithfulness means "supported by the source it cites", so the judge must not
    see uncited excerpts - a claim tagged [2] but only backed by [4] should fail.
    """
    from app.retrieval import format_context

    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return "\n\n".join(
        format_context([c]).replace("[1]", f"[{i}]", 1)
        for i, c in enumerate(kept, start=1) if i in cited
    )


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q / 100 * len(ordered)) - 1))]


# --- runner ------------------------------------------------------------------------


def evaluate_one(item: dict, config: EvalConfig) -> dict[str, Any]:
    from app.graph import (
        _initial_state,
        get_graph,
        get_retrieval_graph,
        rate_limit_wait,
        usage_summary,
    )

    usage = UsageMetadataCallbackHandler()
    waited = rate_limit_wait()
    started = time.perf_counter()
    graph = get_retrieval_graph() if config.retrieval_only else get_graph()
    state = graph.invoke(
        _initial_state(
            item["question"], item.get("history"), k=config.k, mode=config.mode,
            candidate_k=config.candidate_k, rerank_backend=config.rerank_backend,
        ),
        config={"callbacks": [usage]},
    )
    ms = (time.perf_counter() - started - (rate_limit_wait() - waited)) * 1000
    retrieved, kept = state.get("retrieved", []), state.get("kept", [])
    answerable = bool(item.get("sources"))
    row: dict[str, Any] = {
        "id": item["id"], "type": item["type"], "split": item.get("split"),
        "answerable": answerable,
        "search_query": state.get("search_query"),
        "retrieved": [(c.source, c.page) for c in retrieved],
        "scores": [round(c.score, 4) for c in retrieved],
        "kept": [(c.source, c.page) for c in kept],
        "ms": round(ms, 1),
    }
    if answerable:
        row.update(retrieval_metrics(row["retrieved"], item["sources"], item.get("pages", [])))
        gold = set(item["sources"])
        row["context_precision"] = (sum(s in gold for s, _ in row["kept"]) / len(kept)
                                    if kept else 0.0)

    if config.retrieval_only:
        row["abstained"] = not kept
        row["usage"] = usage_summary(usage)
        return row

    row["answer"] = answer = state.get("answer", "")
    if kept:
        reference = item.get("answer") or "UNANSWERABLE"
        verdict = judge(item["question"], reference, cited_context(answer, kept), answer)
    else:  # structural refusal: nothing to judge
        verdict = {"faithfulness": 1.0, "correctness": 0.0 if answerable else 1.0,
                   "refused": True}
    row.update(verdict)
    row["usage"] = usage_summary(usage)
    row["abstained"] = not kept or bool(verdict.get("refused"))
    if item.get("numeric") and answer:
        golds = item.get("numbers") or [item["answer"]]
        row["correctness"] = float(all(number_matches(g, answer) for g in golds))
        row["graded_by"] = "numeric"
    else:
        row["graded_by"] = "judge"
    return row


def _summarise(rows: list[dict]) -> dict[str, Any]:
    answerable = [r for r in rows if r["answerable"]]
    return {
        "n": len(rows),
        "page_hit": _mean([r["hit"] for r in answerable]),
        "doc_recall": _mean([r["doc_recall"] for r in answerable]),
        "mrr": _mean([r["rr"] for r in answerable]),
        "ndcg": _mean([r["ndcg"] for r in answerable]),
        "context_precision": _mean([r.get("context_precision") for r in answerable]),
        "correct": _mean([r.get("correctness") for r in rows]),
        "faithful": _mean([r.get("faithfulness") for r in rows if not r["abstained"]]),
        "abstention": _mean([float(r["abstained"]) for r in rows
                             if r.get("type") == "unanswerable"]),
        "false_refusals": _mean([float(r["abstained"]) for r in answerable]),
    }


def run(config: EvalConfig, questions: list[dict], progress=None,
        resume: bool = False) -> dict:
    settings = get_settings()
    saved = {k: getattr(settings, k)
             for k in [*config.overrides, "answer_cache_similarity", "strict_llm",
                       "llm_max_retries"]}
    for key, value in config.overrides.items():
        setattr(settings, key, value)
    # A quota error mid-run must stop it (checkpoint intact, --resume later), not
    # quietly turn reranking off for the rest of the questions.
    settings.strict_llm = True
    settings.llm_max_retries = 6  # ride out per-minute 429s; serving fails fast instead
    # The cache would answer repeated questions without retrieving anything.
    settings.answer_cache_similarity = 0.0
    from app import graph as graph_mod

    graph_mod._graph = graph_mod._retrieval_graph = None  # rebuild with the overrides

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint = REPORTS_DIR / f"{config.label}.rows.jsonl"
    done: dict[str, dict] = {}
    if resume and checkpoint.exists():
        done = {r["id"]: r for r in map(json.loads, checkpoint.read_text().splitlines())}
    elif checkpoint.exists():
        checkpoint.unlink()

    say = progress or (lambda _m: None)
    rows = []
    try:
        with checkpoint.open("a") as fh:
            for i, item in enumerate(questions, start=1):
                if item["id"] in done:
                    rows.append(done[item["id"]])
                    continue
                say(f"[{i}/{len(questions)}] {config.label}: {item['question'][:60]}")
                row = evaluate_one(item, config)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                rows.append(row)
    finally:
        for key, value in saved.items():
            setattr(settings, key, value)
        graph_mod._graph = graph_mod._retrieval_graph = None

    ms = [r["ms"] for r in rows]
    tokens = [r["usage"]["total_tokens"] for r in rows]
    costs = [r["usage"]["cost_usd"] for r in rows]
    return {
        "label": config.label,
        "retrieval_only": config.retrieval_only,
        "config": {"mode": config.mode or settings.retrieval_mode,
                   "rerank": config.rerank_backend or settings.rerank_backend,
                   "k": config.k or settings.retrieval_k, **config.overrides},
        "index": {k: getattr(settings, k) for k in (
            "chunk_strategy", "chunk_size", "chunk_overlap", "parent_chunk_size",
            "contextual_headers", "embedding_backend", "chat_model", "judge_model")},
        "summary": _summarise(rows) | {
            "latency_ms_p50": percentile(ms, 50), "latency_ms_p95": percentile(ms, 95),
            "tokens_per_query": round(sum(tokens) / len(tokens)) if tokens else 0,
            "usd_per_query": round(sum(costs) / len(costs), 6) if costs else 0.0,
        },
        "by_type": {t: _summarise([r for r in rows if r["type"] == t])
                    for t in TYPES if any(r["type"] == t for r in rows)},
        "rows": rows,
    }


# --- threshold sweep -------------------------------------------------------------


def threshold_sweep(rows: list[dict], steps: int = 20) -> list[dict]:
    """Refusal trade-off from recorded scores, without re-running anything.

    The gate refuses when no retrieved chunk scores at least t. For each t:
    correct_refusals = share of unanswerable questions refused, false_refusals =
    share of answerable questions refused.
    """
    # Ambiguous questions have no single gold source but should NOT be refused.
    unanswerable = [max(r["scores"], default=0) for r in rows
                    if not r["answerable"] and r.get("type", "unanswerable") == "unanswerable"]
    answerable = [max(r["scores"], default=0) for r in rows if r["answerable"]]
    out = []
    for i in range(steps + 1):
        t = round(i / steps, 3)
        out.append({
            "threshold": t,
            "correct_refusals": _mean([float(s < t) for s in unanswerable]),
            "false_refusals": _mean([float(s < t) for s in answerable]),
        })
    return out


def sweep_svg(points: list[dict], chosen: float | None = None) -> str:
    """A small dependency-free line chart: refusal rates vs threshold."""
    w, h, pad = 560, 300, 44

    def xy(t, v):
        return pad + t * (w - 2 * pad), h - pad - v * (h - 2 * pad)

    def line(key, colour):
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in
                       (xy(p["threshold"], p[key] or 0) for p in points))
        return f'<polyline fill="none" stroke="{colour}" stroke-width="2.5" points="{pts}"/>'

    grid = "".join(
        f'<line x1="{pad}" x2="{w - pad}" y1="{xy(0, v)[1]:.1f}" y2="{xy(0, v)[1]:.1f}" '
        f'stroke="#8884" /><text x="{pad - 8}" y="{xy(0, v)[1] + 4:.1f}" '
        f'text-anchor="end">{int(v * 100)}%</text>' for v in (0, .25, .5, .75, 1))
    ticks = "".join(f'<text x="{xy(t, 0)[0]:.1f}" y="{h - pad + 18}" text-anchor="middle">'
                    f'{t:.1f}</text>' for t in (0, .2, .4, .6, .8, 1))
    mark = ""
    if chosen is not None:
        x = xy(chosen, 0)[0]
        mark = (f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{pad}" y2="{h - pad}" stroke="#888" '
                f'stroke-dasharray="4 4"/><text x="{x + 4:.1f}" y="{pad + 12}">chosen '
                f'{chosen:.2f}</text>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'font-family="system-ui, sans-serif" font-size="12" fill="#777">'
        f'{grid}{ticks}{mark}{line("correct_refusals", "#2f7d4f")}'
        f'{line("false_refusals", "#c0392b")}'
        f'<text x="{w / 2}" y="{h - 6}" text-anchor="middle">relevance threshold</text>'
        f'<text x="{w - pad}" y="{pad - 24}" text-anchor="end" fill="#2f7d4f">'
        f'unanswerable refused</text><text x="{w - pad}" y="{pad - 10}" text-anchor="end" '
        f'fill="#c0392b">answerable refused</text></svg>'
    )


# --- persistence and gate ------------------------------------------------------------


def save(report: dict, directory: Path = REPORTS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{report['label']}.json"
    path.write_text(json.dumps(report, indent=1))
    return path


GATED = ["page_hit", "doc_recall", "mrr", "correct", "faithful", "abstention"]


def gate_failures(report: dict, baseline: dict) -> list[str]:
    """Metrics that dropped below the committed baseline (lower = worse for all of
    these). `false_refusals` is gated the other way. Unmeasured metrics don't fail."""
    failures = []
    now, base = report["summary"], baseline.get("summary", {})
    for metric in GATED:
        if now.get(metric) is not None and base.get(metric) is not None \
                and now[metric] < base[metric] - GATE_TOLERANCE:
            failures.append(f"{metric} {now[metric]:.3f} < baseline {base[metric]:.3f}")
    if now.get("false_refusals") is not None and base.get("false_refusals") is not None \
            and now["false_refusals"] > base["false_refusals"] + GATE_TOLERANCE:
        failures.append(f"false_refusals {now['false_refusals']:.3f} > baseline "
                        f"{base['false_refusals']:.3f}")
    return failures
