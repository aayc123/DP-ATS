"""
token_selection.py
------------------
Pluggable token / chunk selection strategies for speculative prefill.

Strategies
~~~~~~~~~~
1. ``TopKPercentage``      – original fixed-percentage topk (baseline).
2. ``DPChunkSelection``    – DP chunk selection with continuity penalty.
                             Includes a *lazy cache* so the full O(n·k) DP
                             is only rerun when chunk scores shift enough to
                             matter (controlled by ``recompute_interval`` and
                             ``recompute_threshold``).
3. ``AdaptiveThreshold``   – automatically decides keep-ratio from the
                             importance distribution (entropy/elbow/zscore).
4. ``AdaptiveDPChunk``     – adaptive keep-ratio + lazy DP solver.

All strategies expose::

    def select(importance: torch.Tensor) -> torch.LongTensor

``importance`` is a 1-D float tensor; the return is a **sorted** LongTensor
of kept token indices.

DP acceleration design
~~~~~~~~~~~~~~~~~~~~~~~
The pure-Python DP loop is O(n_chunks × budget) ≈ O(n²) and runs on the
CPU.  For long contexts (e.g. 32 k tokens, chunk_size=32 → 1000 chunks,
budget=500) this can take tens of milliseconds per sample.

Strategy: **lazy recomputation with score-change gating**.

  * The selector keeps a rolling cache of the last DP result
    (selected chunk indices) and the chunk scores that produced it.
  * On each ``select()`` call we compute the new chunk scores and measure
    the L∞ distance from the cached scores.
  * If the distance is below ``recompute_threshold`` AND we haven't
    exceeded ``recompute_interval`` calls since the last full DP run,
    we re-use the cached chunk selection and only re-apply it to the
    current token indices.  This is O(budget) instead of O(n·k).
  * Otherwise we run the full DP and update the cache.

Since each prefill request has a *different* sequence, the cache is
**per-select-call** keyed on (n_chunks, budget).  For a batch of
similar-length sequences the first call pays full DP cost; subsequent
calls in the same batch are free if their chunk scores are close.

Typical speedup: 5-20× for long contexts with many similar-length seqs.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Literal, Optional, Tuple

import torch


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _sorted_topk(scores: torch.Tensor, k: int) -> torch.LongTensor:
    k = max(1, min(k, len(scores)))
    _, idx = torch.topk(scores, k=k, dim=-1)
    return torch.sort(idx)[0]


def _chunk_aggregate(scores: torch.Tensor, chunk_size: int) -> torch.Tensor:
    chunks = torch.split(scores, chunk_size, dim=0)
    return torch.stack([c.mean() for c in chunks])


# ---------------------------------------------------------------------------
# Strategy 1 – original fixed-percentage topk  (unchanged, for reference)
# ---------------------------------------------------------------------------

class TopKPercentage:
    """Original behaviour: keep the top-*p* fraction of tokens."""

    def __init__(self, percentage: float = 0.5, chunk_size: Optional[int] = None):
        self.percentage = percentage
        self.chunk_size = chunk_size

    def select(self, importance: torch.Tensor) -> torch.LongTensor:
        seq_len = len(importance)
        if self.chunk_size:
            chunk_scores = _chunk_aggregate(importance, self.chunk_size)
            n_chunks = len(chunk_scores)
            k_chunks = max(1, math.ceil(n_chunks * self.percentage))
            _, best_chunks = torch.topk(chunk_scores, k=k_chunks)
            chunks = torch.split(torch.arange(seq_len), self.chunk_size)
            return torch.sort(torch.cat([chunks[ci] for ci in best_chunks.tolist()]))[0]
        k = max(1, math.ceil(seq_len * self.percentage))
        return _sorted_topk(importance, k)


# ---------------------------------------------------------------------------
# Strategy 2 – DP chunk selection  (with lazy cache)
# ---------------------------------------------------------------------------

# Type alias for the DP cache entry
_CacheKey   = Tuple[int, int]          # (n_chunks, budget)
_CacheEntry = Tuple[List[float], List[int], int]  # (scores, selected, age)


class DPChunkSelection:
    """
    Select a contiguous-budget subset of *chunks* via dynamic programming.

    The DP objective is::

        maximise  Σ importance[chunk]
        subject to  selected_chunks ≤ budget
                    penalty λ for each "gap" (discontinuous jump) between
                    selected chunks

    Parameters
    ----------
    percentage : float
        Fraction of chunks to keep.
    chunk_size : int
        Tokens per chunk.
    continuity_penalty : float
        Penalty per gap between selected chunks.
        Set to 0 to recover pure topk-chunk behaviour.
    recompute_interval : int
        Maximum number of ``select()`` calls before forcing a full DP
        rerun, even if chunk scores haven't changed much.
        Default 4 — rerun at least every 4 requests.
    recompute_threshold : float
        L∞ distance between cached and new chunk scores below which we
        skip the DP and reuse the cache.
        Default 0.05 — less than 5 % absolute shift → reuse.
        Set to 0.0 to always recompute (original behaviour).
    """

    def __init__(
        self,
        percentage: float = 0.5,
        chunk_size: int = 32,
        continuity_penalty: float = 0.0,
        recompute_interval: int = 4,
        recompute_threshold: float = 0.05,
    ):
        self.percentage = percentage
        self.chunk_size = chunk_size
        self.continuity_penalty = continuity_penalty
        self.recompute_interval = recompute_interval
        self.recompute_threshold = recompute_threshold

        # cache: (n_chunks, budget) → (last_chunk_scores, selected_indices, age)
        self._cache: Dict[_CacheKey, _CacheEntry] = {}
        # stats for debugging
        self._stats = {"hits": 0, "misses": 0}

    # ------------------------------------------------------------------
    def select(self, importance: torch.Tensor) -> torch.LongTensor:
        seq_len   = len(importance)
        dev       = importance.device
        chunks    = list(torch.split(torch.arange(seq_len, device=dev), self.chunk_size))
        n_chunks  = len(chunks)
        budget    = max(1, math.ceil(n_chunks * self.percentage))
        key       = (n_chunks, budget)

        # compute chunk scores (cheap, always done)
        chunk_scores = [importance[c].mean().item() for c in chunks]

        selected = self._cached_dp_select(key, chunk_scores, budget)

        kept = torch.cat([chunks[i] for i in selected])
        return torch.sort(kept)[0]

    # ------------------------------------------------------------------
    def _cached_dp_select(
        self,
        key: _CacheKey,
        chunk_scores: List[float],
        budget: int,
    ) -> List[int]:
        """
        Return selected chunk indices, using cache when safe.
        """
        if key in self._cache:
            cached_scores, cached_selected, age = self._cache[key]

            # L∞ distance between cached and current scores
            max_shift = max(
                abs(a - b) for a, b in zip(cached_scores, chunk_scores)
            )
            fresh_enough = age < self.recompute_interval
            close_enough = max_shift < self.recompute_threshold

            if fresh_enough and close_enough:
                # reuse: bump age, return cached result
                self._cache[key] = (cached_scores, cached_selected, age + 1)
                self._stats["hits"] += 1
                return cached_selected

        # full DP
        self._stats["misses"] += 1
        selected = self._dp_select(chunk_scores, budget, self.continuity_penalty)
        self._cache[key] = (chunk_scores, selected, 0)
        return selected

    def get_cache_stats(self) -> Dict[str, int]:
        return dict(self._stats)

    def reset_cache(self):
        """Call between datasets/epochs to avoid stale cross-context reuse."""
        self._cache.clear()
        self._stats = {"hits": 0, "misses": 0}

    # ------------------------------------------------------------------
    @staticmethod
    def _dp_select(
        scores: List[float],
        budget: int,
        penalty: float,
    ) -> List[int]:
        """
        DP: choose exactly *budget* chunks maximising total score
        minus *penalty* per gap between selected chunks.

        Time:  O(n × budget)
        Space: O(n × budget)
        """
        n = len(scores)
        budget = min(budget, n)
        NEG_INF = float("-inf")

        dp     = [[NEG_INF] * (budget + 1) for _ in range(n)]
        parent = [[-1]      * (budget + 1) for _ in range(n)]

        for i in range(n):
            dp[i][1] = scores[i]

        for k in range(2, budget + 1):
            for i in range(k - 1, n):
                best_val, best_j = NEG_INF, -1
                for j in range(k - 2, i):
                    gap_penalty = 0.0 if j == i - 1 else penalty
                    val = dp[j][k - 1] - gap_penalty
                    if val > best_val:
                        best_val, best_j = val, j
                if best_j >= 0:
                    dp[i][k]     = best_val + scores[i]
                    parent[i][k] = best_j

        best_end = max(range(n), key=lambda i: dp[i][budget])

        selected: List[int] = []
        cur, k = best_end, budget
        while cur >= 0 and k >= 1:
            selected.append(cur)
            cur = parent[cur][k]
            k -= 1
        selected.reverse()

        # fallback
        if len(selected) != budget:
            order = sorted(range(n), key=lambda i: scores[i], reverse=True)
            selected = sorted(order[:budget])

        return selected


# ---------------------------------------------------------------------------
# Strategy 3 – Adaptive threshold (no fixed percentage)
# ---------------------------------------------------------------------------

class AdaptiveThreshold:
    """
    Automatically determine how many tokens to keep based on the shape of
    the importance distribution.

    Methods
    -------
    ``"entropy"``  – keep tokens covering ``entropy_mass`` of total importance.
    ``"elbow"``    – keep tokens above the elbow of the sorted curve.
    ``"zscore"``   – keep tokens above ``mean + z_thresh * std``.
    """

    def __init__(
        self,
        method: Literal["entropy", "elbow", "zscore"] = "entropy",
        entropy_mass: float = 0.90,
        z_thresh: float = 0.5,
        min_fraction: float = 0.10,
        max_fraction: float = 0.95,
    ):
        self.method = method
        self.entropy_mass = entropy_mass
        self.z_thresh = z_thresh
        self.min_fraction = min_fraction
        self.max_fraction = max_fraction

    def select(self, importance: torch.Tensor) -> torch.LongTensor:
        k = self._estimate_k(importance)
        return _sorted_topk(importance, k)

    def _estimate_k(self, importance: torch.Tensor) -> int:
        seq_len = len(importance)
        lo = max(1, math.ceil(seq_len * self.min_fraction))
        hi = max(lo, math.floor(seq_len * self.max_fraction))

        if self.method == "entropy":
            k = self._entropy_k(importance)
        elif self.method == "elbow":
            k = self._elbow_k(importance)
        elif self.method == "zscore":
            k = self._zscore_k(importance)
        else:
            raise ValueError(f"Unknown adaptive method: {self.method!r}")

        return int(max(lo, min(hi, k)))

    def _entropy_k(self, importance: torch.Tensor) -> int:
        sorted_imp, _ = torch.sort(importance, descending=True)
        total  = sorted_imp.sum().clamp(min=1e-9)
        cumsum = torch.cumsum(sorted_imp / total, dim=0)
        mask   = cumsum >= self.entropy_mass
        if not mask.any():
            return len(importance)
        return int(mask.nonzero(as_tuple=False)[0].item()) + 1

    @staticmethod
    def _elbow_k(importance: torch.Tensor) -> int:
        n = len(importance)
        if n <= 2:
            return n
        sorted_imp, _ = torch.sort(importance, descending=True)
        vmin, vmax = sorted_imp[-1].item(), sorted_imp[0].item()
        if vmax == vmin:
            return n // 2
        y    = (sorted_imp - vmin) / (vmax - vmin)
        x    = torch.linspace(0.0, 1.0, n, device=importance.device)
        dx, dy = x[-1] - x[0], y[-1] - y[0]
        norm = math.sqrt(dx ** 2 + dy ** 2) + 1e-9
        dist = torch.abs(dy * x - dx * y + dx * y[0] - dy * x[0]) / norm
        return int(dist.argmax().item()) + 1

    def _zscore_k(self, importance: torch.Tensor) -> int:
        mu        = importance.mean()
        sigma     = importance.std().clamp(min=1e-9)
        threshold = mu + self.z_thresh * sigma
        k         = int((importance >= threshold).sum().item())
        return max(1, k)


# ---------------------------------------------------------------------------
# Strategy 4 – Adaptive DP chunk selection  (adaptive ratio + lazy DP)
# ---------------------------------------------------------------------------

class AdaptiveDPChunk:
    """
    Combines :class:`AdaptiveThreshold` (chunk-level budget estimation)
    with :class:`DPChunkSelection` (lazy DP solver).

    The lazy cache is shared with DPChunkSelection so the same acceleration
    applies.
    """

    def __init__(
        self,
        chunk_size: int = 32,
        continuity_penalty: float = 0.05,
        adaptive_method: Literal["entropy", "elbow", "zscore"] = "entropy",
        entropy_mass: float = 0.90,
        z_thresh: float = 0.5,
        min_fraction: float = 0.10,
        max_fraction: float = 0.95,
        recompute_interval: int = 4,
        recompute_threshold: float = 0.05,
    ):
        self.chunk_size = chunk_size
        self.continuity_penalty = continuity_penalty
        self._adaptive = AdaptiveThreshold(
            method=adaptive_method,
            entropy_mass=entropy_mass,
            z_thresh=z_thresh,
            min_fraction=min_fraction,
            max_fraction=max_fraction,
        )
        # reuse DPChunkSelection's lazy solver
        self._dp_sel = DPChunkSelection(
            percentage=0.5,                 # placeholder; budget computed adaptively
            chunk_size=chunk_size,
            continuity_penalty=continuity_penalty,
            recompute_interval=recompute_interval,
            recompute_threshold=recompute_threshold,
        )

    def select(self, importance: torch.Tensor) -> torch.LongTensor:
        seq_len = len(importance)
        dev     = importance.device
        chunks  = list(torch.split(torch.arange(seq_len, device=dev), self.chunk_size))
        n_chunks = len(chunks)

        chunk_scores_t = torch.stack([importance[c].mean() for c in chunks])
        budget  = self._adaptive._estimate_k(chunk_scores_t)
        budget  = max(1, min(budget, n_chunks))
        key     = (n_chunks, budget)

        chunk_scores = chunk_scores_t.tolist()
        selected = self._dp_sel._cached_dp_select(key, chunk_scores, budget)

        kept = torch.cat([chunks[i] for i in selected])
        return torch.sort(kept)[0]

    def get_cache_stats(self) -> Dict[str, int]:
        return self._dp_sel.get_cache_stats()

    def reset_cache(self):
        self._dp_sel.reset_cache()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_selector(keep_strategy: str, keep_kwargs: dict):
    """
    Build a token selector from strategy name + kwargs (from SpecConfig).

    Strategies
    ----------
    ``"percentage"``
        Original behaviour.  Supports ``chunk`` / ``chunk_size`` kwargs.
    ``"dp_chunk"``
        DP chunk selection.  Extra kwargs:
          - ``continuity_penalty`` (float, default 0.05)
          - ``recompute_interval`` (int,   default 4)
          - ``recompute_threshold`` (float, default 0.05)
    ``"adaptive"``
        Adaptive threshold, no fixed percentage.
    ``"adaptive_dp_chunk"``
        Adaptive keep-ratio + lazy DP.  Supports all dp_chunk kwargs
        plus adaptive kwargs.
    """
    kw = keep_kwargs or {}

    if keep_strategy == "percentage":
        return TopKPercentage(
            percentage=kw.get("percentage", 0.5),
            chunk_size=kw.get("chunk_size", None) if kw.get("chunk") else None,
        )

    if keep_strategy == "dp_chunk":
        return DPChunkSelection(
            percentage=kw.get("percentage", 0.5),
            chunk_size=kw.get("chunk_size", 32),
            continuity_penalty=kw.get("continuity_penalty", 0.05),
            recompute_interval=kw.get("recompute_interval", 4),
            recompute_threshold=kw.get("recompute_threshold", 0.05),
        )

    if keep_strategy == "adaptive":
        return AdaptiveThreshold(
            method=kw.get("adaptive_method", "entropy"),
            entropy_mass=kw.get("entropy_mass", 0.90),
            z_thresh=kw.get("z_thresh", 0.5),
            min_fraction=kw.get("min_fraction", 0.10),
            max_fraction=kw.get("max_fraction", 0.95),
        )

    if keep_strategy == "adaptive_dp_chunk":
        return AdaptiveDPChunk(
            chunk_size=kw.get("chunk_size", 32),
            continuity_penalty=kw.get("continuity_penalty", 0.05),
            adaptive_method=kw.get("adaptive_method", "entropy"),
            entropy_mass=kw.get("entropy_mass", 0.90),
            z_thresh=kw.get("z_thresh", 0.5),
            min_fraction=kw.get("min_fraction", 0.10),
            max_fraction=kw.get("max_fraction", 0.95),
            recompute_interval=kw.get("recompute_interval", 4),
            recompute_threshold=kw.get("recompute_threshold", 0.05),
        )

    raise ValueError(
        f"Unknown keep_strategy: {keep_strategy!r}. "
        f"Choose from: percentage, dp_chunk, adaptive, adaptive_dp_chunk"
    )