#!/bin/sh
# Run a command against one chunking variant's index (built by build_variant.sh).
#   scripts/with_variant.sh contextual .venv/bin/python -m app.cli eval --name chunk-contextual ...
set -e
name=$1; shift
dir=data/variants/$name
exec env INDEX_DIR=$dir/index LEXICAL_INDEX_PATH=$dir/lexical.npz MANIFEST_PATH=$dir/manifest.json \
    $(cat "$dir/settings.env") "$@"
