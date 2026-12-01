#!/bin/sh
# Build one chunking variant's index into data/variants/<name>/.
#   scripts/build_variant.sh <name> [SETTING=value ...]
# e.g. scripts/build_variant.sh fixed CHUNK_STRATEGY=fixed
set -e
name=$1; shift
dir=data/variants/$name
mkdir -p "$dir"
printf '%s\n' "$@" > "$dir/settings.env"
env DATA_DIR=corpus/financebench INDEX_DIR=$dir/index MANIFEST_PATH=$dir/manifest.json \
    LEXICAL_INDEX_PATH=$dir/lexical.npz "$@" .venv/bin/python -m app.cli ingest
