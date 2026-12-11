"""CPU scaling benchmark and Linux perf microarchitecture profiling for DP solvers.

Compares the original pure-Python O(n^2*k) DP solver (reference_selection.py)
against the prefix-max vectorized NumPy O(n*k) solver (token_selection.py)
using strictly identical synthetic chunk score vectors on a pinned CPU core.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from time import perf_counter

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

ANALYSIS_DIR = Path(__file__).resolve().parent
COURSE_RUN = ANALYSIS_DIR.parent
sys.path.insert(0, str(COURSE_RUN))

from reference_selection import DPChunkSelection
sys.path.insert(0, str(COURSE_RUN / "speculative_prefill/vllm_patch/worker"))
from token_selection import _dp_select_numpy

SEED = 20261205
PENALTY = 0.05


def run_worker(solver: str, n: int, budget: int, iters: int) -> None:
    """Dedicated entry point invoked under `perf stat`."""
    rng = np.random.default_rng(SEED + n)
    scores = rng.random(n)
    scores_list = scores.tolist()
    if solver == "dp-ref":
        for _ in range(iters):
            out = DPChunkSelection._dp_select(scores_list, budget, PENALTY)
            assert len(out) == budget
    elif solver == "dp-fast":
        for _ in range(iters):
            out = _dp_select_numpy(scores, budget, PENALTY)
            assert len(out) == budget
    else:
        raise ValueError(solver)


def parse_perf_stat(stderr_text: str) -> dict:
    """Parse `perf stat -x ,` CSV output into structured numeric counters."""
    metrics = {}
    for line in stderr_text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        raw_val, unit, event = parts[0], parts[1], parts[2]
        if not event or raw_val in ("", "<not supported>", "<not counted>"):
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        clean_event = re.sub(r"[^a-zA-Z0-9_]+", "_", event).strip("_")
        metrics[clean_event] = val
    return metrics


def profile_with_perf(cpu: int, n: int, budget: int, ref_iters: int, fast_iters: int) -> dict:
    events = [
        "task-clock",
        "context-switches",
        "cpu-migrations",
        "page-faults",
        "cycles",
        "instructions",
        "branches",
        "branch-misses",
        "cache-references",
        "cache-misses",
        "L1-dcache-loads",
        "L1-dcache-load-misses",
    ]
    profiles = {}
    for solver, iters in (("dp-ref", ref_iters), ("dp-fast", fast_iters)):
        cmd = [
            "taskset", "-c", str(cpu),
            "perf", "stat", "-x", ",", "-e", ",".join(events),
            sys.executable, str(Path(__file__).resolve()),
            "--worker", solver, "--n", str(n), "--budget", str(budget), "--iters", str(iters),
        ]
        t0 = perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        wall_s = perf_counter() - t0
        raw = parse_perf_stat(proc.stderr)
        # Normalize per single DP solve call (note: includes Python startup once across `iters`,
        # so we also subtract an empty-iters baseline below for pure-solve delta).
        profiles[solver] = {
            "iters": iters,
            "wall_s_total": wall_s,
            "raw_counters": raw,
        }

    # Measure Python/NumPy import overhead (iters=0) to isolate pure DP work
    base_cmd = [
        "taskset", "-c", str(cpu),
        "perf", "stat", "-x", ",", "-e", ",".join(events),
        sys.executable, str(Path(__file__).resolve()),
        "--worker", "dp-fast", "--n", str(n), "--budget", str(budget), "--iters", "0",
    ]
    base_proc = subprocess.run(base_cmd, capture_output=True, text=True, check=True)
    base_raw = parse_perf_stat(base_proc.stderr)

    summary = {}
    for solver in ("dp-ref", "dp-fast"):
        iters = profiles[solver]["iters"]
        raw = profiles[solver]["raw_counters"]
        per_call = {}
        for k, v in raw.items():
            delta = max(0.0, v - base_raw.get(k, 0.0))
            per_call[k] = delta / iters
        cycles = per_call.get("cycles", 0.0)
        instr = per_call.get("instructions", 0.0)
        branches = per_call.get("branches", 0.0)
        br_miss = per_call.get("branch_misses", 0.0)
        cache_ref = per_call.get("cache_references", 0.0)
        cache_miss = per_call.get("cache_misses", 0.0)
        l1d_loads = per_call.get("L1_dcache_loads", 0.0)
        l1d_miss = per_call.get("L1_dcache_load_misses", 0.0)
        summary[solver] = {
            "iters": iters,
            "per_call_counters": per_call,
            "cpi": (cycles / instr) if instr > 0 else None,
            "ipc": (instr / cycles) if cycles > 0 else None,
            "branch_miss_rate_pct": (100.0 * br_miss / branches) if branches > 0 else None,
            "branch_mpki": (1000.0 * br_miss / instr) if instr > 0 else None,
            "llc_miss_rate_pct": (100.0 * cache_miss / cache_ref) if cache_ref > 0 else None,
            "llc_mpki": (1000.0 * cache_miss / instr) if instr > 0 else None,
            "l1d_miss_rate_pct": (100.0 * l1d_miss / l1d_loads) if l1d_loads > 0 else None,
            "l1d_mpki": (1000.0 * l1d_miss / instr) if instr > 0 else None,
            "task_clock_ms_per_call": per_call.get("task_clock", 0.0),
        }

    return {
        "n_chunks": n,
        "budget": budget,
        "approx_tokens": n * 32,
        "penalty": PENALTY,
        "pinned_cpu": cpu,
        "startup_baseline_counters": base_raw,
        "solvers": summary,
        "instruction_reduction_ratio": (
            summary["dp-ref"]["per_call_counters"]["instructions"]
            / max(1.0, summary["dp-fast"]["per_call_counters"]["instructions"])
        ),
        "cycle_reduction_ratio": (
            summary["dp-ref"]["per_call_counters"]["cycles"]
            / max(1.0, summary["dp-fast"]["per_call_counters"]["cycles"])
        ),
    }


def benchmark_scaling(cpu: int) -> list[dict]:
    os.sched_setaffinity(0, {cpu})
    cases = [
        (64, 20, 7, 15),       # ~2k tokens
        (128, 39, 5, 15),      # ~4k tokens
        (256, 77, 3, 11),      # ~8k tokens
        (512, 154, 3, 11),     # ~16k tokens
        (1024, 308, 1, 7),     # ~32k tokens
        (1833, 549, 1, 7),     # ~58k tokens
    ]
    rows = []
    # Warm up NumPy path once
    _dp_select_numpy(np.random.default_rng(SEED).random(64), 20, PENALTY)
    for n, budget, ref_reps, fast_reps in cases:
        rng = np.random.default_rng(SEED + n)
        scores = rng.random(n)
        scores_list = scores.tolist()
        ref_times = []
        ref_out = None
        for _ in range(ref_reps):
            t0 = perf_counter()
            ref_out = DPChunkSelection._dp_select(scores_list, budget, PENALTY)
            ref_times.append((perf_counter() - t0) * 1000.0)
        fast_times = []
        fast_out = None
        for _ in range(fast_reps):
            t0 = perf_counter()
            fast_out = _dp_select_numpy(scores, budget, PENALTY)
            fast_times.append((perf_counter() - t0) * 1000.0)
        assert ref_out == fast_out, f"Mismatch at n={n}, budget={budget}"
        ref_med = median(ref_times)
        fast_med = median(fast_times)
        row = {
            "n_chunks": n,
            "budget": budget,
            "approx_tokens": n * 32,
            "ref_p50_ms": round(ref_med, 4),
            "fast_p50_ms": round(fast_med, 4),
            "speedup": round(ref_med / fast_med, 2),
            "indices_equal": True,
            "scores_sha256": hashlib.sha256(scores.tobytes()).hexdigest(),
        }
        rows.append(row)
        print(f"SCALE n={n:4d} k={budget:3d} (~{n*32:5d} tok): "
              f"ref={ref_med:9.3f} ms, fast={fast_med:7.3f} ms, speedup={ref_med/fast_med:6.1f}x", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", type=int, default=36)
    parser.add_argument("--worker", choices=("dp-ref", "dp-fast"))
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--budget", type=int, default=154)
    parser.add_argument("--iters", type=int, default=1)
    args = parser.parse_args()

    if args.worker is not None:
        run_worker(args.worker, args.n, args.budget, args.iters)
        return

    scaling = benchmark_scaling(args.cpu)
    with (ANALYSIS_DIR / "dp_scaling.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(scaling[0]))
        writer.writeheader()
        writer.writerows(scaling)

    # Profile at n=512, budget=154 (~16k tokens, matching HotpotQA / MultiFieldQA-EN upper bound):
    # 2 iterations of dp-ref (~2.8s) vs 100 iterations of dp-fast (~1.6s) for clean steady-state PMU counts
    perf_data = profile_with_perf(args.cpu, n=512, budget=154, ref_iters=2, fast_iters=100)
    out = {
        "cpu_model": next(
            s.split(":", 1)[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        "pinned_cpu": args.cpu,
        "python": sys.version,
        "numpy": np.__version__,
        "scaling": scaling,
        "perf_profile_16k": perf_data,
    }
    (ANALYSIS_DIR / "cpu_perf_profile.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        f"PERF (n=512, k=154): instr ratio={perf_data['instruction_reduction_ratio']:.1f}x, "
        f"cycle ratio={perf_data['cycle_reduction_ratio']:.1f}x",
        flush=True,
    )


if __name__ == "__main__":
    main()
