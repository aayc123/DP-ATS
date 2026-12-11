#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
runtime="${PREFILL_PYTHON:-python3}"
"$runtime" results.py prepare
for mode in dp-fast sentence-rag llmlingua2; do
    bash ../../run.sh "$mode" --data-dir "$PWD" --repeats 1 > "$mode.log" 2>&1
done
"$runtime" results.py summarize
