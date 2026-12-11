#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
runtime="${PREFILL_PYTHON:-python3}"
export TOKENIZERS_PARALLELISM=false
"$runtime" evaluate.py prepare
for split in screen holdout secondary; do
    if [[ "$split" == secondary ]]; then
        "$runtime" evaluate.py prepare-secondary
    fi
    for mode in dp-fast sentence-rag llmlingua2; do
        bash ../../run.sh "$mode" --data-dir "$PWD/$split" --repeats 1 > "$split/$mode.log" 2>&1
    done
    if [[ "$split" == screen ]]; then
        "$runtime" evaluate.py select
    elif [[ "$split" == holdout ]]; then
        "$runtime" evaluate.py report
    else
        "$runtime" evaluate.py report-secondary
    fi
done
