# 📎 Citewise — Grounded RAG Knowledge Assistant

*Answers with receipts.* Ask questions over **84 real SEC filings** (10-Ks, 10-Qs, 8-Ks,
earnings releases from 32 companies) and get answers that are cited to the page, or an
honest refusal when the filings don't say.

**Live demo:** https://citewise-api.vercel.app — free-tier Gemini: about 150 questions a day; it says so when the quota is spent.

Built with LangGraph, Gemini, local bge-small embeddings, numpy/BM25 hybrid search,
FastAPI and OpenTelemetry. Deployed as a single Vercel function.

## Results

Measured on [FinanceBench](https://github.com/patronus-ai/financebench) — 150
human-written analyst questions over long, table-heavy filings, several years per
company (near-duplicates by construction) — plus 90 harder cases written for this
project: cross-document comparisons, multi-turn follow-ups, unanswerable and
ambiguous questions. 240 questions, split 50/50 into **dev** (tuned on) and **test**
(reported once). Numeric answers are checked by parsing numbers, not by an LLM.

<!-- results:start -->
### Held-out test set

125 questions, never used for tuning. Configuration: `{"mode": "hybrid", "rerank": "llm", "k": 5, "llm_requests_per_minute": 14}` on the `recursive` index.

| Question type | n | page hit@5 | correct | faithful | refused when it should | refused when it shouldn't |
|---|---:|---:|---:|---:|---:|---:|
| numbers tables | 25 | 64% | 64% | 100% | – | 36% |
| single fact | 25 | 68% | 76% | 100% | – | 32% |
| multi step | 25 | 48% | 64% | 100% | – | 32% |
| multi doc | 14 | 86% | 14% | 100% | – | 86% |
| multi turn | 11 | 73% | 64% | 100% | – | 36% |
| unanswerable | 15 | – | 100% | – | 100% | – |
| ambiguous | 10 | – | 90% | 100% | – | – |
| **all** | **125** | **65%** | **67%** | **100%** | **100%** | **41%** |

Latency p50 **2.7s**, p95 **40.0s** per question (end to end, excluding free-tier rate-limit waits) · **11,398 tokens** and **$0.0035** per question at paid-tier list prices ($0 on the free tier) · model `gemini-3.1-flash-lite`.

### What each change bought (dev split, reranking off unless stated)

| Experiment (dev split) | page hit@5 | doc recall@5 | MRR | n |
|---|---:|---:|---:|---:|
| BM25 alone | 14% | 45% | 0.11 | 115 |
| Hybrid (dense + BM25, RRF), recursive 1,200-char chunks | 33% | 63% | 0.21 | 115 |
| Dense alone (bge-small) | 39% | 76% | 0.25 | 115 |
| Hybrid + contextual headers (title, 10-K section, page) embedded | 37% | 69% | 0.25 | 115 |
| Dense + contextual headers | 46% | 80% | 0.27 | 115 |
| Hybrid + contextual + small-to-big (embed 800, read 2,400) | 29% | 68% | 0.19 | 115 |
| Hybrid + LLM reranker, 20 candidates per retriever → 5 ¹ | 61% | 86% | 0.51 | 115 |
| Dense + LLM reranker ¹ | *pending* | | | |

Rows without ¹ make no LLM calls (reranking and query rewriting off), so the 9 multi-turn questions score ~0 in them. ¹ Recursive index, query rewriting on.

BM25 was the surprise: alone it finds the evidence page 14% of the time, and fused with equal weight it pulls hybrid *below* dense alone. Filtering stopwords and the questions' instruction boilerplate ("assume you are a public equities analyst... rely on the balance sheet") lifted hybrid from 36% to 39% and BM25 from 12% to 14% (matched runs, rewriting on), but dense still wins - filings share most of their vocabulary across companies and years. Hybrid stays in production because it hands the reranker the union of both candidate lists.

### Targeted experiments (dev split, retrieval only)

| Experiment (dev split) | page hit@5 | doc recall@5 | MRR | n |
|---|---:|---:|---:|---:|
| Multi-turn follow-ups, query rewriting **off** | 0% | 11% | 0.00 | 9 |
| Multi-turn follow-ups, query rewriting **on** | 89% | 89% | 0.72 | 9 |
| Multi-doc + multi-step, single retrieval pass | 61% | 84% | 0.47 | 31 |
| Multi-doc + multi-step, LangGraph critique → search-again agent | 81% | 100% | 0.69 | 31 |

### Refusal trade-off: choosing the relevance threshold

![Correct vs false refusals by threshold](docs/refusal_tradeoff.svg)

| threshold | unanswerable refused | answerable refused |
|---:|---:|---:|
| 0.00 | 0% | 0% |
| 0.10 | 100% | 20% |
| 0.20 | 100% | 21% |
| 0.30 | 100% | 21% |
| 0.40 | 100% | 21% |
| 0.50 | 100% | 27% |
| 0.60 | 100% | 27% |
| 0.70 | 100% | 27% |
| 0.80 | 100% | 41% |

<!-- results:end -->

**How far to trust the judge.** Text answers, refusals and ambiguity are graded by an
LLM judge. `eval/judge_labels.csv` holds 30 judged answers for a human to label;
`python -m app.cli judge-agreement` reports agreement and Cohen's kappa once they are
filled in. Until then, treat judge-graded rows as indicative.

## What it does

```
question ─► rewrite follow-up ─► dense (bge-small) ┐
                                 BM25             ─┴► RRF fusion ─► LLM rerank ─► relevance gate
          ┌──────────────── critique: is anything missing? ◄─────────────────────────┘
          └► search again for the missing company / year (bounded) ──► Gemini, [n] citations
```

- **Hybrid retrieval.** Dense embeddings miss exact figures and identifiers; BM25
  misses paraphrase. Both run; their rankings are fused with reciprocal rank fusion.
- **LLM reranking.** Twenty candidates scored against the question in one call.
- **Honest refusals.** If nothing clears the relevance gate, the model is never
  called. The threshold was chosen from the trade-off curve above, not guessed.
- **Contextual retrieval.** Each chunk is embedded with its filing, 10-K section
  and page, so "net sales rose 4%" knows whose and which year.
- **Agentic search for multi-document questions.** A LangGraph critique step checks
  that the context covers every company and year asked about, and searches for
  what's missing.
- **Query rewriting.** Follow-ups ("and the year before?") are rewritten into
  standalone queries before retrieval.
- **Document-level access control.** Every chunk carries its document's `acl`
  group; the server maps the caller's token to groups and filters both retrievers,
  `/stats` and the answer cache. In the demo, **Analyst** view unlocks the
  financial-sector filings (JPMorgan, AmEx, PayPal, Block).
- **Production plumbing.** p50/p95 latency and $/query at `/metrics`, OpenTelemetry
  spans per pipeline step (any OTLP backend, including Langfuse), JSON logs with
  request ids, per-IP rate limits, semantic answer cache, incremental ingestion that
  re-embeds only changed files and unindexes deleted ones, and prompt-injection
  guardrails on retrieved text.

## Run it

Requires Python 3.11+. A free Gemini key is enough: embeddings run locally.

```bash
make setup              # venv + dependencies + .env  (add GOOGLE_API_KEY to .env)
make fetch              # download the 84 FinanceBench filings (~200 MB)
make index              # parse, chunk, embed, index (~40 min on a laptop CPU)
make serve              # API + web demo on http://localhost:8000
```

```bash
make ask Q="What was 3M's FY2018 capital expenditure?"
make debug Q="..."      # every retrieval stage: dense, BM25, fusion, rerank
make smoke              # offline end-to-end checks, no key, no network
make test               # unit tests
```

## Evaluate

```bash
make eval               # dev split: retrieval, answers, judge (paced for the free tier)
make eval-test          # held-out test split - the reported numbers
make eval-gate          # CI gate: retrieval on dev with no LLM calls, vs eval/baseline.json
make results            # regenerate the tables above from eval/reports/
python -m app.cli eval --set agentic_retries=1 --name agent-on --types multi_doc
python -m app.cli sweep eval/reports/rerank-llm.json      # refusal trade-off
```

Runs checkpoint after every question (`--resume` continues after a quota error).
CI rebuilds the index and fails a pull request if any retrieval metric drops more
than 0.02 below the committed baseline.

## Deploy

The public demo is one Vercel Python function: FastAPI plus the web page, with the
index (`data/index`, `data/lexical.npz`) and the int8 ONNX embedding model shipped
read-only in the bundle. No database, no GPU, no paid tier.

```bash
make deploy             # builds the index with index.env settings, then vercel deploy --prod
```

`docker compose up` runs the production-shaped alternative: PostgreSQL + pgvector,
the API, and the Streamlit UI.

## Documentation

- [`PROJECT_NOTES.md`](./PROJECT_NOTES.md) — file map, decision log, configuration,
  limitations, changelog
- [`plan.md`](./plan.md) — objectives and roadmap

Corpus and questions: FinanceBench © Patronus AI, CC-BY-NC-4.0.
