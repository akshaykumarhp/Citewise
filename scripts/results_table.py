"""Render eval reports into the README results tables and docs/refusal_tradeoff.svg.

    python scripts/results_table.py

Every experiment is one saved report in eval/reports/<name>.json. The README block
between the `results:start` / `results:end` markers is regenerated from them, so the
table can't drift from the numbers that produced it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.evaluate import sweep_svg, threshold_sweep  # noqa: E402

REPORTS = ROOT / "eval" / "reports"
README = ROOT / "README.md"
SVG = ROOT / "docs" / "refusal_tradeoff.svg"

# (report name, what changed) - in the order the experiments build on each other.
RETRIEVAL_EXPERIMENTS = [
    ("mode-lexical", "BM25 alone"),
    ("chunk-recursive", "Hybrid (dense + BM25, RRF), recursive 1,200-char chunks"),
    ("mode-dense", "Dense alone (bge-small)"),
    ("chunk-contextual", "Hybrid + contextual headers (title, 10-K section, page) embedded"),
    ("chunk-contextual-dense", "Dense + contextual headers"),
    ("chunk-small2big", "Hybrid + contextual + small-to-big (embed 800, read 2,400)"),
    ("rerank-llm", "Hybrid + LLM reranker, 20 candidates per retriever → 5 ¹"),
    ("rerank-llm-dense", "Dense + LLM reranker ¹"),
]
TARGETED = [
    ("rewrite-off", "Multi-turn follow-ups, query rewriting **off**"),
    ("rewrite-on", "Multi-turn follow-ups, query rewriting **on**"),
    ("agent-off", "Multi-doc + multi-step, single retrieval pass"),
    ("agent-on", "Multi-doc + multi-step, LangGraph critique → search-again agent"),
]


def load(name: str) -> dict | None:
    path = REPORTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def fmt(v, pct: bool = True) -> str:
    if v is None:
        return "–"
    return f"{v:.0%}" if pct else f"{v:.2f}"


def retrieval_table(rows) -> list[str]:
    out = ["| Experiment (dev split) | page hit@5 | doc recall@5 | MRR | n |",
           "|---|---:|---:|---:|---:|"]
    for name, what in rows:
        r = load(name)
        if r:
            s = r["summary"]
            out.append(f"| {what} | {fmt(s['page_hit'])} | {fmt(s['doc_recall'])} | "
                       f"{fmt(s['mrr'], False)} | {s['n']} |")
        else:
            out.append(f"| {what} | *pending* | | | |")
    return out


def final_table(r: dict) -> list[str]:
    s = r["summary"]
    out = [
        "| Question type | n | page hit@5 | correct | faithful | refused when it should | "
        "refused when it shouldn't |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t, ts in r["by_type"].items():
        out.append(f"| {t.replace('_', ' ')} | {ts['n']} | {fmt(ts['page_hit'])} | "
                   f"{fmt(ts['correct'])} | {fmt(ts['faithful'])} | {fmt(ts['abstention'])} | "
                   f"{fmt(ts['false_refusals'])} |")
    out.append(f"| **all** | **{s['n']}** | **{fmt(s['page_hit'])}** | **{fmt(s['correct'])}** "
               f"| **{fmt(s['faithful'])}** | **{fmt(s['abstention'])}** | "
               f"**{fmt(s['false_refusals'])}** |")
    out += [
        "",
        f"Latency p50 **{s['latency_ms_p50'] / 1000:.1f}s**, p95 "
        f"**{s['latency_ms_p95'] / 1000:.1f}s** per question (end to end, excluding "
        f"free-tier rate-limit waits) · **{s['tokens_per_query']:,} tokens** and "
        f"**${s['usd_per_query']:.4f}** per question at paid-tier list prices "
        f"($0 on the free tier) · model `{r['index']['chat_model']}`.",
    ]
    return out


def main() -> None:
    lines = ["<!-- results:start -->"]
    final = load("test")
    if not final:
        lines += ["### Held-out test set", "",
                  "*Pending: the free Gemini tier allows 500 calls a day and the full test "
                  "run needs ~300. `scripts/run_pending.sh` finishes it after the quota "
                  "resets and regenerates this section.*", ""]
    if final:
        lines += ["### Held-out test set", "",
                  f"{final['summary']['n']} questions, never used for tuning. Configuration: "
                  f"`{json.dumps(final['config'])}` on the `{final['index']['chunk_strategy']}` "
                  "index.", ""] + final_table(final) + [""]
    lines += ["### What each change bought (dev split, reranking off unless stated)", ""]
    lines += retrieval_table(RETRIEVAL_EXPERIMENTS) + [
        "",
        "Rows without ¹ make no LLM calls (reranking and query rewriting off), so the 9 "
        "multi-turn questions score ~0 in them. ¹ Recursive index, query rewriting on.",
        "",
        "BM25 was the surprise: alone it finds the evidence page 14% of the time, and fused "
        "with equal weight it pulls hybrid *below* dense alone. Filtering stopwords and the "
        "questions' instruction boilerplate (\"assume you are a public equities analyst... "
        "rely on the balance sheet\") lifted hybrid from 36% to 39% and BM25 from 12% to 14% "
        "(matched runs, rewriting on), but dense still wins - filings share most of their "
        "vocabulary across companies and years. Hybrid stays in production because it hands "
        "the reranker the union of both candidate lists.",
        "",
    ]
    lines += ["### Targeted experiments (dev split, retrieval only)", ""]
    lines += retrieval_table(TARGETED) + [""]

    sweep_source = load("rerank-llm")
    if sweep_source:
        points = threshold_sweep(sweep_source["rows"])
        chosen = json.loads((ROOT / "eval" / "threshold.json").read_text())["threshold"] \
            if (ROOT / "eval" / "threshold.json").exists() else None
        SVG.parent.mkdir(exist_ok=True)
        SVG.write_text(sweep_svg(points, chosen))
        lines += ["### Refusal trade-off: choosing the relevance threshold", "",
                  "![Correct vs false refusals by threshold](docs/refusal_tradeoff.svg)", "",
                  "| threshold | unanswerable refused | answerable refused |",
                  "|---:|---:|---:|"]
        lines += [f"| {p['threshold']:.2f} | {fmt(p['correct_refusals'])} | "
                  f"{fmt(p['false_refusals'])} |" for p in points if p["threshold"] <= 0.8
                  and round(p["threshold"] * 20) % 2 == 0]
        lines.append("")
    lines.append("<!-- results:end -->")

    text = README.read_text()
    start, end = text.index("<!-- results:start -->"), text.index("<!-- results:end -->")
    README.write_text(text[:start] + "\n".join(lines) + text[end + len("<!-- results:end -->"):])
    print("README results updated")


if __name__ == "__main__":
    main()
