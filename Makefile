.PHONY: setup check fetch questions index ingest stats ask debug chat serve ui smoke test lint eval eval-test eval-gate baseline results deploy clean

# The venv locally, whatever python is on PATH in CI.
PY ?= $(shell test -x .venv/bin/python && echo .venv/bin/python || echo python)
# Chunking settings of the production index - chosen by the experiments in README.
INDEX_ENV = $(shell cat index.env)

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements-dev.txt
	@test -f .env || (cp .env.example .env && echo ">> Created .env - add your GOOGLE_API_KEY")

check:
	$(PY) -m app.cli check

# Download the FinanceBench corpus (84 SEC filings, ~200 MB of PDFs).
fetch:
	$(PY) scripts/fetch_financebench.py

# Rebuild eval/questions.jsonl from FinanceBench + the hand-written hard cases.
questions:
	$(PY) scripts/build_questions.py

# Build the production index (data/index, data/lexical.npz) with the chosen settings.
index:
	env $(INDEX_ENV) $(PY) -m app.cli ingest

# Index whatever DATA_DIR points at, with the current .env settings.
ingest:
	$(PY) -m app.cli ingest --verbose

stats:
	$(PY) -m app.cli stats

# usage: make ask Q="What was 3M's FY2018 capital expenditure?"
ask:
	$(PY) -m app.cli ask "$(Q)" --verbose

# usage: make debug Q="..."  - shows every retrieval stage
debug:
	$(PY) -m app.cli debug "$(Q)"

chat:
	$(PY) -m app.cli chat

# API + web demo on :8000 (docs at /docs)
serve:
	$(PY) -m app.cli serve --reload

# Streamlit UI on :8501. Needs `make serve` running in another terminal.
ui:
	.venv/bin/streamlit run ui/streamlit_app.py

# Full offline end-to-end check: no API key, no network, no tokens.
smoke:
	$(PY) scripts/smoke_test.py

test:
	$(PY) -m pytest tests/ -q

lint:
	$(PY) -m ruff check app ui scripts tests api

# Full evaluation (retrieval + answers + judge) on the dev split. Uses the LLM.
eval:
	$(PY) -m app.cli eval --split dev --set llm_requests_per_minute=14

# The reported numbers: the held-out test split, once.
eval-test:
	$(PY) -m app.cli eval --split test --name test --set llm_requests_per_minute=14

# CI gate: retrieval on dev with reranking off - no LLM calls, no key needed.
# Fails if any metric drops more than 0.02 below eval/baseline.json.
eval-gate:
	$(PY) -m app.cli eval --split dev --retrieval-only --rerank none --set query_rewrite=false --name gate --gate

# Re-record the gate's baseline after an intended change.
baseline:
	$(PY) -m app.cli eval --split dev --retrieval-only --rerank none --set query_rewrite=false --name gate --save-baseline

# Regenerate the results table and refusal chart in docs/ from eval/reports.
results:
	$(PY) scripts/results_table.py

# Production deploy to Vercel (the function ships data/index, data/lexical.npz and the model).
deploy: index
	vercel deploy --prod

clean:
	rm -rf data/chroma data/index data/lexical.npz data/manifest.json eval/reports
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
