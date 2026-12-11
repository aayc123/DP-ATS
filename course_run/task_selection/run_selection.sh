#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
runtime="${PREFILL_PYTHON:-python3}"
export TOKENIZERS_PARALLELISM=false
"$runtime" select_tasks.py prepare
for mode in topk dp-fast; do
    bash ../run.sh "$mode" --data-dir "$PWD/screen" --repeats 1 > "screen/$mode.log" 2>&1
done
"$runtime" select_tasks.py shortlist
if [[ -s holdout/inputs.jsonl ]]; then
    for mode in full topk dp-ref dp-fast; do
        bash ../run.sh "$mode" --data-dir "$PWD/holdout" --repeats 1 > "holdout/$mode.log" 2>&1
    done
    "$runtime" select_tasks.py report
fi
