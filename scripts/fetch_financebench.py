"""Download the FinanceBench corpus: every 10-K / 10-Q / earnings PDF its questions use.

    python scripts/fetch_financebench.py          # -> corpus/financebench/

FinanceBench (Patronus AI, CC-BY-NC-4.0) is 150 human-written questions over real
SEC filings, with answers and evidence page numbers. The PDFs are long (100-300
pages), table-heavy, and come in several years per company - exactly the
near-duplicate, multi-section mess that toy corpora hide.

Writes `documents.json` beside the PDFs: per-file metadata the loader attaches to
every chunk (company, period, type, sector) plus the `acl` group used by
document-level access control. The PDFs themselves are gitignored.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

RAW = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
OUT = Path(__file__).resolve().parent.parent / "corpus" / "financebench"

# Demo access control: financial-sector filings are visible to the `analysts`
# group only; everything else is public. Arbitrary, but it exercises the filter
# on real documents, and the eval runs with every group so scores are unaffected.
RESTRICTED_SECTORS = {"Financials"}


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - fixed host
        return response.read()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    questions = fetch(f"{RAW}/data/financebench_open_source.jsonl")
    (OUT / "questions.jsonl").write_bytes(questions)
    info = {
        d["doc_name"]: d
        for d in map(json.loads, fetch(f"{RAW}/data/financebench_document_information.jsonl")
                     .decode().splitlines())
    }

    needed = sorted({json.loads(line)["doc_name"] for line in questions.decode().splitlines()})
    documents = {}
    for i, name in enumerate(needed, start=1):
        path = OUT / f"{name}.pdf"
        if not path.exists():
            print(f"[{i}/{len(needed)}] {name}", file=sys.stderr)
            path.write_bytes(fetch(f"{RAW}/pdfs/{name}.pdf"))
        d = info.get(name, {})
        documents[path.name] = {
            "company": d.get("company", name.split("_")[0]),
            "doc_type": d.get("doc_type", ""),
            "period": d.get("doc_period", ""),
            "sector": d.get("gics_sector", ""),
            "title": f"{d.get('company', name)} {d.get('doc_type', '').upper()} "
                     f"{d.get('doc_period', '')}".strip(),
            "acl": "analysts" if d.get("gics_sector") in RESTRICTED_SECTORS else "public",
        }
    (OUT / "documents.json").write_text(json.dumps(documents, indent=1, sort_keys=True))
    print(f"{len(documents)} documents in {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
