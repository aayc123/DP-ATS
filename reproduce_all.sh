#!/usr/bin/env bash
# One-click reproduction & full verification script for the Speculative Prefill course project.
#
# Usage:
#   bash reproduce_all.sh --verify-only      # Zero-GPU: formal DP proof + CPU scaling/perf + full data audit + figures (~2 min)
#   bash reproduce_all.sh --audit-only       # Zero-GPU fast check: formal DP proof + full data audit + figures (~20 sec)
#   CUDA_VISIBLE_DEVICES=3 bash reproduce_all.sh --full
#                                            # End-to-end single-H800 full reproduction + CPU profile + audit + figures
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
COURSE="$ROOT/course_run"
PYTHON="$(command -v "${PREFILL_PYTHON:-python3}")"
PYTHON="$("$PYTHON" -c 'import sys; print(sys.executable)')"
export PREFILL_PYTHON="$PYTHON"
unset PYTHONOPTIMIZE
PIN_CPU="${PREFILL_PIN_CPU:-$("$PYTHON" -c 'import os; cores=os.sched_getaffinity(0); print(36 if 36 in cores else min(cores))')}"
MODE="${1:---audit-only}"

case "$MODE" in
    --full|--audit-only|--verify-only) ;;
    *) echo "Unknown mode: $MODE" >&2; exit 2 ;;
esac
echo "[1/5] Environment check: Python=$PYTHON, Mode=$MODE"
"$PYTHON" --version

if [[ "$MODE" == "--full" ]]; then
    : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to one idle H800 GPU index (e.g. 0 or 3)}"
    export CUDA_VISIBLE_DEVICES
    export PREFILL_TARGET="${PREFILL_TARGET:-$ROOT/models/Qwen2.5-7B-Instruct}"
    export LONGBENCH_DATA="${LONGBENCH_DATA:-$ROOT/longbench/data}"
    PREFILL_TARGET="$(realpath -e "$PREFILL_TARGET")"
    LONGBENCH_DATA="$(realpath -e "$LONGBENCH_DATA")"
    if [[ -n "${PREFILL_DRAFT:-}" ]]; then
        PREFILL_DRAFT="$(realpath -e "$PREFILL_DRAFT")"
        export PREFILL_DRAFT
    fi
    (cd "$PREFILL_TARGET" && sha256sum -c "$COURSE/target.sha256")
    (cd "$LONGBENCH_DATA" && sha256sum -c "$COURSE/longbench.sha256")
    echo "[2/5] Running full GPU benchmarks on CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES ..."

    echo "  -> (a) Primary Qasper & HotpotQA 128-run suite + smoke verification"
    "$PYTHON" "$COURSE/prepare.py"
    bash "$COURSE/run.sh" dp-fast --smoke > "$COURSE/smoke.log" 2>&1
    bash "$COURSE/suite.sh"

    echo "  -> (b) 6-task screening & 2-task holdout (LCC 16Q + MultiFieldQA-ZH 16Q)"
    bash "$COURSE/task_selection/run_selection.sh"

    echo "  -> (c) LCC 16Q external baselines (Sentence RAG / LLMLingua-2 / Optimized DP)"
    bash "$COURSE/task_selection/external_baselines/run.sh"

    echo "  -> (d) QA F1 screening, 2Wiki holdout, and MultiFieldQA-EN 8Q (all 6 methods)"
    bash "$COURSE/task_selection/qa_f1/run.sh"
    for m in full topk dp-ref; do
        bash "$COURSE/run.sh" "$m" \
            --data-dir "$COURSE/task_selection/qa_f1/secondary" \
            --repeats 1 > "$COURSE/task_selection/qa_f1/secondary/${m}.log" 2>&1
    done
fi

(cd "$COURSE" && sha256sum -c fingerprints.sha256)

echo "[3/5] Running formal & exhaustive DP equivalence verification (SymPy + 2,200 exhaustive + 500 property tests) ..."
"$PYTHON" "$COURSE/analysis/verify_dp_equivalence.py" > /dev/null

if [[ "$MODE" == "--verify-only" || "$MODE" == "--full" ]]; then
    echo "[4/5] Running pinned-CPU DP scaling curve (n=64..1833) and Linux perf microarchitecture profile (CPU $PIN_CPU) ..."
    "$PYTHON" "$COURSE/analysis/profile_dp_cpu.py" --cpu "$PIN_CPU"
else
    echo "[4/5] Skipping heavy CPU scaling/perf rerun in --audit-only mode (using saved cpu_perf_profile.json)."
fi

echo "[5/5] Running full dataset/result audit and regenerating all report figures ..."
"$PYTHON" "$COURSE/analysis/verify_all_data.py"
"$PYTHON" "$COURSE/analysis/generate_figures.py"

echo "ALL CHECKS & ARTIFACTS VERIFIED SUCCESSFULLY."
