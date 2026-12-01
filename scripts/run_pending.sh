#!/bin/sh
# Finish the evaluations that need the LLM, within the free tier's daily quota.
#
#   scripts/run_pending.sh        # exit 0 = all done, 2 = quota ran out, run again tomorrow
#
# Idempotent: finished reports are skipped, interrupted ones resume from their
# checkpoint. Order = priority: the held-out test numbers first.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python

ev() {
    name=$1; shift
    if [ -f "eval/reports/$name.json" ]; then echo "have   $name"; return 0; fi
    if "$@" --name "$name" --resume --set llm_requests_per_minute=14 >/dev/null 2>eval/reports/$name.err; then
        rm -f "eval/reports/$name.err"; echo "done   $name"
    else
        echo "STOPPED $name (quota or error - see eval/reports/$name.err)"; exit 2
    fi
}

EVAL="$PY -m app.cli eval"
# Held-out test split, deployed configuration (production index in data/index).
ev test $EVAL --split test
# Targeted experiments on the dev split, retrieval only.
ev rewrite-off $EVAL --split dev --retrieval-only --rerank llm --types multi_turn --set query_rewrite=false
ev rewrite-on  $EVAL --split dev --retrieval-only --rerank llm --types multi_turn --set query_rewrite=true
ev agent-off   $EVAL --split dev --retrieval-only --rerank llm --types multi_doc,multi_step
ev agent-on    $EVAL --split dev --retrieval-only --rerank llm --types multi_doc,multi_step --set agentic_retries=1

# LLM-free: the small-to-big variant, once its index is built.
if [ -f data/variants/small2big/lexical.npz ]; then
    ev chunk-small2big scripts/with_variant.sh small2big $EVAL --split dev --retrieval-only --rerank none --set query_rewrite=false
fi

[ -f eval/judge_labels.csv ] || $PY -m app.cli judge-sample eval/reports/test.json >/dev/null
$PY scripts/results_table.py
echo "all evaluations complete"
