#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
for mode in full dp-ref topk dp-fast; do
    bash run.sh "$mode" > "$mode.log" 2>&1
done
"${PREFILL_PYTHON:-python3}" summarize.py
