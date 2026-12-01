# The production-shaped stack (docker compose: postgres+pgvector, API, Streamlit UI).
# The public demo runs on Vercel instead; see vercel.json.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

COPY app ./app
COPY api ./api
COPY ui ./ui
COPY web ./web
COPY scripts ./scripts
COPY eval/questions.jsonl ./eval/questions.jsonl
COPY Makefile index.env ./

EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
