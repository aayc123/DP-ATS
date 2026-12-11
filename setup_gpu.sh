#!/usr/bin/env bash
# Install the measured Python stack and vLLM source overlay in a dedicated venv.
set -euo pipefail
cd "$(dirname "$0")"
python - <<'PY'
import sys
if sys.prefix == sys.base_prefix or sys.version_info[:2] != (3, 10):
    raise SystemExit("Activate a dedicated Python 3.10 venv before running setup_gpu.sh")
PY
python -m pip install -r requirements-gpu.txt
vendor="$PWD/course_run/task_selection/external_baselines/vendor"
python -m pip install --upgrade --no-deps --target "$vendor" \
    faiss-cpu==1.8.0.post1 llmlingua==0.2.2 peft==0.14.0
python - <<'PY'
from importlib.metadata import distribution
from pathlib import Path
import shutil
import sys
pkg = distribution("vllm")
assert pkg.version == "0.6.3.post1"
for src in sorted(Path("course_run/vllm_overlay/vllm").rglob("*.py")):
    dst = Path(pkg.locate_file(src.relative_to("course_run/vllm_overlay"))).resolve()
    if not dst.is_relative_to(Path(sys.prefix).resolve()) or not dst.is_file():
        raise SystemExit(f"Unexpected vLLM installation path: {dst}")
    shutil.copyfile(src, dst)
    print(dst)
PY
python -m nltk.downloader -e punkt_tab
python -c 'import tiktoken; tiktoken.get_encoding("cl100k_base")'
