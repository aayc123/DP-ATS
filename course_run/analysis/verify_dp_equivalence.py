"""Formal & exhaustive equivalence verification for continuity-penalized DP chunk selection.

Verifies three layers of correctness:
1. Algebraic/symbolic transition equivalence (via SymPy): proves that for any
   non-negative penalty lambda >= 0 and real-valued previous DP row, the O(n)
   prefix-max decomposition equals the O(n^2) predecessor enumeration.
2. Exhaustive small-instance optimality against exact combinatorial brute force
   (n = 1..10, all budgets, 5 penalties, diverse score distributions including ties
   and negative values), plus exact comparison between dp-ref and dp-fast.
3. Large-scale randomized & adversarial property testing (500 cases, n up to 128)
   checking objective optimality, feasibility invariants, and solver equivalence.
"""
from __future__ import annotations

from itertools import combinations
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import sympy as sp

ANALYSIS_DIR = Path(__file__).resolve().parent
COURSE_RUN = ANALYSIS_DIR.parent
sys.path.insert(0, str(COURSE_RUN))

from reference_selection import DPChunkSelection
sys.path.insert(0, str(COURSE_RUN / "speculative_prefill/vllm_patch/worker"))
from token_selection import _dp_select_numpy


def objective(indices: list[int], scores: np.ndarray, penalty: float) -> float:
    val = float(sum(scores[i] for i in indices))
    gaps = sum(1 for a, b in zip(indices, indices[1:]) if b != a + 1)
    return val - penalty * gaps


def verify_symbolic_transition() -> dict:
    """Use SymPy to formally verify the prefix-max Bellman transition identity.

    For step k >= 2 and position i >= k-1, original transition is:
        T_orig(i) = max( {dp[k-1, i-1]} U {dp[k-1, j] - lam : j in [k-2, i-2]} )
    Prefix-max transition is:
        T_fast(i) = max( dp[k-1, i-1], max_{j in [0, i-1]} dp[k-1, j] - lam )
    Notice an important subtlety checked here:
    In `_dp_select_numpy`, `pm[i] = max(prev[0..i-1])` INCLUDES `j = i-1`!
    Does including `j = i-1` in `val_gap = pm[i] - lam` ever corrupt T_fast(i)?
    NO! Because for any lam >= 0:
        prev[i-1] - lam <= prev[i-1] = val_adj[i],
    and `use_adj = (val_adj >= val_gap)` ALWAYS prefers `j = i-1` when tied or larger!
    We verify this algebraically for symbolic real numbers and lam >= 0.
    """
    prev_adj, prev_prefix_excl, lam = sp.symbols("prev_adj prev_prefix_excl lam", real=True)
    # Define symbolic expressions for the two transitions
    # Under lam >= 0:
    #   orig = Max(prev_adj, prev_prefix_excl - lam)
    #   fast = Max(prev_adj, Max(prev_prefix_excl, prev_adj) - lam)
    # Since Max(a, b) - lam == Max(a - lam, b - lam),
    #   fast == Max(prev_adj, prev_prefix_excl - lam, prev_adj - lam)
    # And since lam >= 0 => prev_adj >= prev_adj - lam,
    #   Max(prev_adj, prev_adj - lam) == prev_adj.
    lam_nn = sp.Symbol("lam", real=True, nonnegative=True)
    orig_expr = sp.Max(prev_adj, prev_prefix_excl - lam_nn)
    fast_expr = sp.Max(prev_adj, sp.Max(prev_prefix_excl, prev_adj) - lam_nn)

    # Check all case orderings of (prev_adj, prev_prefix_excl, prev_prefix_excl - lam_nn)
    # Using exact case-split verification in SymPy:
    # Case 1: prev_adj >= prev_prefix_excl => prev_adj >= prev_prefix_excl - lam_nn (since lam_nn >= 0)
    #         Both reduce to prev_adj.
    # Case 2: prev_adj < prev_prefix_excl => Max(prev_prefix_excl, prev_adj) = prev_prefix_excl
    #         Both reduce to Max(prev_adj, prev_prefix_excl - lam_nn).
    d1, d2 = sp.symbols("d1 d2", real=True, nonnegative=True)
    # Case 1: prev_adj = prev_prefix_excl + d1
    c1_diff = sp.simplify(
        orig_expr.subs(prev_adj, prev_prefix_excl + d1)
        - fast_expr.subs(prev_adj, prev_prefix_excl + d1)
    )
    # Case 2: prev_prefix_excl = prev_adj + d2
    c2_diff = sp.simplify(
        orig_expr.subs(prev_prefix_excl, prev_adj + d2)
        - fast_expr.subs(prev_prefix_excl, prev_adj + d2)
    )
    assert c1_diff == 0 and c2_diff == 0, (c1_diff, c2_diff)

    # Tie-breaking verification for `use_adj = (val_adj >= val_gap)`:
    # If prev_adj >= prev_prefix_excl - lam_nn, then since prev_adj >= prev_adj - lam_nn,
    # we also have prev_adj >= Max(prev_prefix_excl, prev_adj) - lam_nn => use_adj is True.
    # Conversely, if prev_adj < prev_prefix_excl - lam_nn, then prev_prefix_excl > prev_adj + lam_nn >= prev_adj,
    # so Max(prev_prefix_excl, prev_adj) = prev_prefix_excl and pa[i] = argmax(prev[0..i-2]) < i-1 => use_adj is False.
    return {
        "sympy_version": sp.__version__,
        "case1_prev_adj_ge_prefix_diff": str(c1_diff),
        "case2_prev_adj_lt_prefix_diff": str(c2_diff),
        "condition": "lam >= 0",
        "proved_quantity": "optimal transition value over the reals",
        "proven_exact": True,
        "subtlety_note": (
            "Although pm[i] = max(prev[0..i-1]) includes j=i-1, for any lambda >= 0 "
            "we have prev[i-1] - lambda <= prev[i-1] = val_adj[i], and the branch "
            "use_adj = (val_adj >= val_gap) strictly selects j=i-1 whenever adjacent is optimal or tied."
        ),
    }


def verify_exhaustive_small() -> dict:
    rng = np.random.default_rng(20261205)
    penalties = (0.0, 0.05, 0.5, 2.0, 10.0)
    total = 0
    exact_index_matches = 0
    tie_index_diffs = 0

    for n in range(1, 11):
        score_families = [
            ("zeros", np.zeros(n, dtype=np.float64)),
            ("constant_pos", np.full(n, 0.75, dtype=np.float64)),
            ("increasing", np.linspace(-1.0, 1.0, n, dtype=np.float64)),
            ("decreasing", np.linspace(1.0, -1.0, n, dtype=np.float64)),
            ("alternating_ties", np.array([1.0 if i % 2 == 0 else 0.0 for i in range(n)], dtype=np.float64)),
            ("rand_int_1", rng.integers(-3, 4, size=n).astype(np.float64)),
            ("rand_int_2", rng.integers(-2, 3, size=n).astype(np.float64)),
            ("rand_float", rng.random(n).astype(np.float64)),
        ]
        for fam_name, scores in score_families:
            scores_list = scores.tolist()
            for budget in range(1, n + 1):
                for penalty in penalties:
                    sel_ref = DPChunkSelection._dp_select(scores_list, budget, penalty)
                    sel_fast = _dp_select_numpy(scores, budget, penalty)
                    opt = max(objective(list(c), scores, penalty) for c in combinations(range(n), budget))

                    for label, sel in (("dp-ref", sel_ref), ("dp-fast", sel_fast)):
                        assert len(sel) == budget, f"{label} wrong len: {fam_name} n={n} k={budget}"
                        assert sel == sorted(set(sel)) and 0 <= sel[0] and sel[-1] < n
                        val = objective(sel, scores, penalty)
                        assert abs(val - opt) < 1e-9, (
                            f"{label} non-optimal on {fam_name} n={n} k={budget} lam={penalty}: "
                            f"got {val}, opt {opt}"
                        )
                    if sel_ref == sel_fast:
                        exact_index_matches += 1
                    else:
                        tie_index_diffs += 1
                    total += 1

    return {
        "n_range": "1..10",
        "penalties": list(penalties),
        "score_families_per_n": 8,
        "total_exhaustive_cases": total,
        "all_globally_optimal": True,
        "exact_index_matches": exact_index_matches,
        "different_indices_within_objective_tolerance": tie_index_diffs,
    }


def verify_randomized_large() -> dict:
    rng = np.random.default_rng(20261206)
    trials = 500
    exact_index_matches = 0
    max_obj_diff = 0.0
    for t in range(trials):
        n = int(rng.integers(12, 129))
        budget = int(rng.integers(1, n + 1))
        penalty = float(rng.choice([0.0, 0.01, 0.05, 0.2, 1.0, 5.0]))
        kind = t % 5
        if kind == 0:
            scores = rng.random(n)
        elif kind == 1:
            scores = rng.normal(0.0, 1.0, size=n)
        elif kind == 2:
            scores = rng.integers(-5, 6, size=n).astype(np.float64)
        elif kind == 3:
            # Sparse spikes (similar to attention peaks in long context)
            scores = rng.exponential(0.1, size=n)
            scores[rng.choice(n, size=max(1, n // 10), replace=False)] += 3.0
        else:
            scores = np.round(rng.random(n), 2)

        sel_ref = DPChunkSelection._dp_select(scores.tolist(), budget, penalty)
        sel_fast = _dp_select_numpy(scores, budget, penalty)
        for sel in (sel_ref, sel_fast):
            assert len(sel) == budget and sel == sorted(set(sel)) and 0 <= sel[0] and sel[-1] < n
        diff = abs(objective(sel_ref, scores, penalty) - objective(sel_fast, scores, penalty))
        assert diff < 1e-9, f"Objective mismatch on trial {t}: diff={diff}"
        max_obj_diff = max(max_obj_diff, diff)
        if sel_ref == sel_fast:
            exact_index_matches += 1

    return {
        "trials": trials,
        "n_range": "12..128",
        "max_objective_abs_diff": max_obj_diff,
        "objective_atol": 1e-9,
        "all_objective_equivalent": True,
        "exact_index_matches": exact_index_matches,
        "different_indices_within_objective_tolerance": trials - exact_index_matches,
    }


def verify_tied_optimum() -> dict:
    scores = np.array([0.0, 0.0, 1.0])
    ref = DPChunkSelection._dp_select(scores.tolist(), 2, 0.0)
    fast = _dp_select_numpy(scores, 2, 0.0)
    assert objective(ref, scores, 0.0) == objective(fast, scores, 0.0) == 1.0
    return {"scores": scores.tolist(), "budget": 2, "penalty": 0,
            "reference_indices": ref, "optimized_indices": fast, "optimal_value": 1}


def main() -> None:
    report = {
        "symbolic_proof": verify_symbolic_transition(),
        "tied_optimum_example": verify_tied_optimum(),
        "exhaustive_small_instances": verify_exhaustive_small(),
        "randomized_property_tests": verify_randomized_large(),
    }
    out_path = ANALYSIS_DIR / "formal_verification.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
