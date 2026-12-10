#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:---audit-only}" in
  --audit-only) ;;
  *) echo "Usage: bash reproduce_all.sh [--audit-only]" >&2; exit 2 ;;
esac
unset PYTHONOPTIMIZE
runtime="${PREFILL_PYTHON:-python3}"
"$runtime" course_run/analysis/verify_dp_equivalence.py
"$runtime" course_run/analysis/verify_all_data.py
"$runtime" course_run/analysis/generate_figures.py
