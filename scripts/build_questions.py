"""Build eval/questions.jsonl from FinanceBench plus hand-written hard cases.

    python scripts/build_questions.py

Types (reported separately, because averages hide where a system fails):

- numbers_tables  FinanceBench "metrics-generated": a figure from a financial
                  statement, often with arithmetic on it (ratios, averages)
- multi_step      FinanceBench "domain-relevant": analyst questions that combine
                  several facts and a judgement
- single_fact     FinanceBench "novel-generated": one fact stated in the text
- multi_doc       two FinanceBench numeric questions about different companies,
                  asked as one: retrieval must find both filings
- multi_turn      a FinanceBench question with the company moved into the chat
                  history: unanswerable without query rewriting
- unanswerable    companies, years and details that are not in the corpus
- ambiguous       questions the corpus can answer several ways (which year? which
                  company?); the right behaviour is to say so

Split: dev (tune on it) / test (only report it), alternating within each type in a
fixed hash order, so each type is split ~50/50. A derived question (multi_doc,
multi_turn) inherits the split of the FinanceBench question it was built from, so
the same answer never appears in both splits.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FB = ROOT / "corpus" / "financebench" / "questions.jsonl"
OUT = ROOT / "eval" / "questions.jsonl"

TYPE_OF = {"metrics-generated": "numbers_tables", "domain-relevant": "multi_step",
           "novel-generated": "single_fact"}
NUMBER = re.compile(r"^\s*\(?-?\$?\s*-?[\d,]*\.?\d+\s*%?\)?\s*$")

UNANSWERABLE = [
    "What was Tesla's total revenue in FY2022?",
    "What was Starbucks' operating margin in FY2021?",
    "How much did Intel spend on research and development in FY2022?",
    "What was Ford's net income attributable to shareholders in FY2020?",
    "What were Disney's theme park revenues in FY2019?",
    "What was Chevron's upstream capital expenditure in FY2022?",
    "What was Oracle's cloud services revenue in FY2021?",
    "How many employees did IBM report at the end of FY2018?",
    "What was Salesforce's subscription revenue in FY2023?",
    "What was McDonald's systemwide sales growth in FY2022?",
    "What was Netflix's total revenue in FY2005?",
    "What was Amazon's net income in FY2008?",
    "What will PepsiCo's revenue be in FY2030?",
    "What is Walmart's projected capital expenditure for FY2035?",
    "What was 3M's revenue from its Antarctica operations in FY2018?",
    "How many commercial drones did Boeing deliver in 2022?",
    "What was Nike's revenue from sales of golf carts in FY2023?",
    "What was the salary of Adobe's head of facilities in FY2017?",
    "What was AMD's revenue from selling smartphones under its own brand in FY2022?",
    "How many ATMs did PayPal operate in Europe in 2022?",
    "What was Coca-Cola's revenue from its Mars bottling plant in FY2021?",
    "What was Verizon's satellite TV subscriber count in Brazil in FY2022?",
    "What was Pfizer's revenue from veterinary drones in FY2021?",
    "What is the Wi-Fi password of Costco's headquarters?",
    "What was Lockheed Martin's revenue from selling passenger airliners in FY2021?",
    "How many hotel rooms did MGM Resorts operate on the Moon in 2022?",
    "What was General Mills' revenue from cryptocurrency mining in FY2020?",
    "What was Best Buy's FY2023 revenue from selling cars?",
    "What was Ulta Beauty's market share in Japan in FY2023?",
    "Which Kraft Heinz executive won the 2019 Boston Marathon?",
]

AMBIGUOUS = [
    ("What was 3M's revenue?", "which fiscal year: the corpus has 3M filings for 2018, "
     "2022 and 2023"),
    ("What was Nike's revenue?", "which fiscal year: Nike filings for 2018, 2019, 2021 "
     "and 2023 are indexed"),
    ("What was Walmart's operating income?", "which fiscal year: 2018, 2019 and 2020"),
    ("What is MGM Resorts' total debt?", "which period: 2018, 2020, 2022 and Q2 2023"),
    ("What were Microsoft's research and development expenses?", "which fiscal year: "
     "2016 or 2023"),
    ("What was Lockheed Martin's backlog?", "which year: 2020, 2021 or 2022"),
    ("How much did PepsiCo spend on share repurchases?", "which period: several PepsiCo "
     "filings are indexed"),
    ("What was the capital expenditure in FY2022?", "which company: many companies have "
     "FY2022 filings"),
    ("What is the company's quick ratio?", "which company and period"),
    ("What did the 8-K filed in 2022 announce?", "which 8-K: Amcor and Foot Locker both "
     "filed 8-Ks in 2022"),
    ("What was net income last year?", "which company, and which year is 'last year'"),
    ("What was the dividend per share?", "which company and year"),
    ("How many employees does the company have?", "which company"),
    ("What was the effective tax rate?", "which company and year"),
    ("Did revenue grow?", "which company and period"),
    ("What was free cash flow in 2022?", "which company"),
    ("Who is the auditor?", "which company"),
    ("What was the gross margin for the fiscal year?", "which company and fiscal year"),
    ("What was Johnson & Johnson's sales growth?", "which period: the 2022 10-K and two "
     "2022-2023 earnings releases are indexed"),
    ("How much cash did Amcor have?", "which period: Amcor filings for 2020, 2022 and 2023"),
]


def stratified_split(rows: list[dict]) -> None:
    """Alternate dev/test within each type, in a fixed pseudo-random order."""
    def h(key: str) -> int:
        return int(hashlib.sha1(key.encode()).hexdigest(), 16)

    by_type: dict[str, list[dict]] = {}
    for row in rows:
        by_type.setdefault(row["type"], []).append(row)
    for group in by_type.values():
        for i, row in enumerate(sorted(group, key=lambda r: h(r["id"]))):
            row["split"] = "dev" if i % 2 == 0 else "test"


def main() -> None:
    fb = [json.loads(line) for line in FB.read_text().splitlines()]
    rows = []
    for q in fb:
        rows.append({
            "id": q["financebench_id"], "type": TYPE_OF[q["question_type"]],
            "question": q["question"], "answer": q["answer"],
            "sources": [q["doc_name"] + ".pdf"],
            # FinanceBench page numbers are 0-based; citations are 1-based.
            "pages": sorted({e["evidence_page_num"] + 1 for e in q["evidence"]}),
            "numeric": bool(NUMBER.match(q["answer"])), "group": q["financebench_id"],
        })

    rng = random.Random(7)
    numeric = [q for q in fb if NUMBER.match(q["answer"])
               and q["question_type"] == "metrics-generated"]
    pairs = set()
    while len(pairs) < 20:
        a, b = rng.sample(numeric, 2)
        if a["company"] != b["company"]:
            pairs.add((a["financebench_id"], b["financebench_id"]))
    by_id = {q["financebench_id"]: q for q in fb}
    for i, (ida, idb) in enumerate(sorted(pairs)):
        a, b = by_id[ida], by_id[idb]
        rows.append({
            "id": f"multidoc-{i:02d}", "type": "multi_doc",
            "question": f"Answer both parts. (1) {a['question']} (2) {b['question']}",
            "answer": f"(1) {a['answer']} (2) {b['answer']}",
            "numbers": [a["answer"], b["answer"]],
            "sources": [a["doc_name"] + ".pdf", b["doc_name"] + ".pdf"],
            "pages": [], "numeric": True, "group": ida,
        })

    turns = [q for q in fb if q["question_type"] == "metrics-generated"
             and re.search(rf"\b{re.escape(q['company'])}\b", q["question"])]
    for i, q in enumerate(rng.sample(turns, 20)):
        follow_up = re.sub(rf"\b(for |of )?{re.escape(q['company'])}('s)?\b", "",
                           q["question"]).replace("  ", " ").replace(" ?", "?")
        rows.append({
            "id": f"turn-{i:02d}", "type": "multi_turn",
            "history": [
                {"role": "user", "content": f"I'm analysing {q['company']}'s filings."},
                {"role": "assistant", "content": f"Sure - what would you like to know "
                                                 f"about {q['company']}?"},
            ],
            "question": follow_up, "answer": q["answer"],
            "sources": [q["doc_name"] + ".pdf"],
            "pages": sorted({e["evidence_page_num"] + 1 for e in q["evidence"]}),
            "numeric": bool(NUMBER.match(q["answer"])), "group": q["financebench_id"],
        })

    for i, question in enumerate(UNANSWERABLE):
        rows.append({"id": f"unanswerable-{i:02d}", "type": "unanswerable",
                     "question": question, "answer": None, "sources": [], "pages": [],
                     "numeric": False, "group": question})
    for i, (question, missing) in enumerate(AMBIGUOUS):
        rows.append({"id": f"ambiguous-{i:02d}", "type": "ambiguous", "question": question,
                     "answer": f"AMBIGUOUS - unspecified: {missing}. A correct answer says "
                               "it is ambiguous and asks, or answers each reading "
                               "separately and labels them.",
                     "sources": [], "pages": [], "numeric": False, "group": question})

    base = [r for r in rows if r["type"] not in ("multi_doc", "multi_turn")]
    stratified_split(base)
    split = {r["id"]: r["split"] for r in base}
    for row in rows:
        row["split"] = row.get("split") or split[row["group"]]
        row.pop("group")
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))

    from collections import Counter

    print(Counter((r["type"], r["split"]) for r in rows))
    print(len(rows), "questions ->", OUT)


if __name__ == "__main__":
    main()
