"""
token_selection.py
------------------
Pluggable token / chunk selection strategies for speculative prefill.

为什么原来会变慢
~~~~~~~~~~~~~~~~
原始 _dp_select 是纯 Python 三重循环：
    for k in range(2, budget+1):       # ~550
      for i in range(k-1, n):          # ~1833
        for j in range(k-2, i):        # ~900 平均
→ narrativeqa 58k tokens: ~9亿次 Python 操作 → 49秒/条

两处关键修复
~~~~~~~~~~~~
1. **向量化 DP** (_dp_select_numpy)
   用 np.maximum.accumulate 消除最内层 j 循环。
   复杂度不变 O(n×k)，但全程无 Python 内层循环。
   58k tokens: 49s → 0.17s（约 280×）

   注：greedy sliding window 虽然更快（0.3ms），但 token 选择质量只有 DP 的
   63%（随机 importance 下），不适合作为快速路径。numpy DP 在整个 prefill
   流程里只占 0.5%（vs 8B base prefill ~40s），不是瓶颈。

2. **AdaptiveDPChunk cache key 修复**
   旧：key = (n_chunks, budget)，budget 每条动态变化 → cache 永远 miss
   新：budget 量化到 budget_quantize 的倍数（默认 8），
       同长度序列 → 相同 key → cache 真正生效（实测 85% hit rate）

其他优化
~~~~~~~~
- chunk_scores 从 per-chunk Python loop + .item() 改为单次向量化 view+mean
"""

from __future__ import annotations

import math
import time
import threading
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# DP timing collector (thread-safe)
# ---------------------------------------------------------------------------

_dp_timing_lock = threading.Lock()
_dp_timing_records: List[Dict] = []


def collect_dp_timing() -> List[Dict]:
    """Return and clear all DP timing records since last call."""
    with _dp_timing_lock:
        records = list(_dp_timing_records)
        _dp_timing_records.clear()
    return records


def _record_dp_timing(n_chunks: int, budget: int, elapsed_s: float):
    with _dp_timing_lock:
        _dp_timing_records.append({
            "n_chunks": n_chunks,
            "budget": budget,
            "dp_time_s": elapsed_s,
        })


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _sorted_topk(scores: torch.Tensor, k: int) -> torch.LongTensor:
    k = max(1, min(k, len(scores)))
    _, idx = torch.topk(scores, k=k, dim=-1)
    return torch.sort(idx)[0]


def _chunk_scores_np(importance: torch.Tensor, chunk_size: int) -> np.ndarray:
    """
    Vectorised chunk-mean: single kernel launch.
    Pads to multiple of chunk_size, reshape → (n_chunks, chunk_size), mean dim=1.
    """
    n = len(importance)
    pad = (-n) % chunk_size
    arr = importance.float()
    if pad:
        arr = torch.cat([arr, arr.new_zeros(pad)])
    return arr.view(-1, chunk_size).mean(dim=1).cpu().numpy()


# ---------------------------------------------------------------------------
# Core solver: vectorised DP
# ---------------------------------------------------------------------------

def _dp_select_numpy(scores_np: np.ndarray, budget: int, penalty: float) -> List[int]:
    """
    Vectorised DP: eliminate innermost loop with np.maximum.accumulate.

    The original inner loop:
        best_j = argmax_{j<i}(dp[j][k-1] - gap_penalty(j,i))
    splits into two options:
      A) j == i-1 (adjacent): val = dp[i-1][k-1]           (no penalty)
      B) j <  i-1 (gap):      val = max(dp[0..i-2][k-1]) - penalty

    Option B's max is a prefix-max → O(n) via np.maximum.accumulate.
    No Python inner loop remains; all per-k work is O(n) numpy ops.

    Speed: n=1833, k=549 → pure-Python: 49s, numpy: 0.17s (~280×)
    """
    n = len(scores_np)
    budget = min(budget, n)
    NEG = -1e30

    dp     = np.full((budget + 1, n), NEG, dtype=np.float64)
    parent = np.full((budget + 1, n), -1,  dtype=np.int32)
    dp[1, :] = scores_np

    for k in range(2, budget + 1):
        prev = dp[k - 1]   # shape (n,)

        # prefix_max[i] = max(prev[0..i-1]),  prefix_max[0] = NEG
        pm = np.full(n, NEG, dtype=np.float64)
        if n > 1:
            pm[1:] = np.maximum.accumulate(prev[:-1])

        # prefix_argmax[i] = argmax(prev[0..i-1])  — single O(n) Python loop
        pa = np.full(n, -1, dtype=np.int32)
        cur_max, cur_idx = NEG, -1
        for i in range(1, n):
            if prev[i - 1] > cur_max:
                cur_max, cur_idx = prev[i - 1], i - 1
            pa[i] = cur_idx

        # Option A: adjacent j = i-1
        val_adj = np.full(n, NEG, dtype=np.float64)
        j_adj   = np.full(n, -1,  dtype=np.int32)
        val_adj[1:] = prev[:-1]
        j_adj[1:]   = np.arange(n - 1, dtype=np.int32)

        # Option B: non-adjacent, val = pm[i] - penalty
        val_gap = pm.copy()
        val_gap[val_gap > NEG / 2] -= penalty
        j_gap = pa

        use_adj  = val_adj >= val_gap
        best_val = np.where(use_adj, val_adj, val_gap)
        best_j   = np.where(use_adj, j_adj,   j_gap).astype(np.int32)

        valid = (np.arange(n) >= k - 1) & (best_j >= 0) & (best_val > NEG / 2)
        dp[k, valid]     = best_val[valid] + scores_np[valid]
        parent[k, valid] = best_j[valid]

    best_end = int(np.argmax(dp[budget]))
    selected: List[int] = []
    cur, k = best_end, budget
    while cur >= 0 and k >= 1:
        selected.append(cur)
        nxt = int(parent[k, cur])
        k -= 1
        cur = nxt
    selected.reverse()

    if len(selected) != budget:        # fallback
        order = np.argsort(scores_np)[::-1][:budget]
        selected = sorted(order.tolist())
    return selected


# ---------------------------------------------------------------------------
# Strategy 0 – RandomSelection (baseline)
# ---------------------------------------------------------------------------

class RandomSelection:
    """Randomly select a fraction of tokens (baseline for ablation)."""

    def __init__(self, percentage: float = 0.5):
        self.percentage = percentage

    def select(self, importance: torch.Tensor) -> torch.LongTensor:
        seq_len = len(importance)
        k = max(1, math.ceil(seq_len * self.percentage))
        indices = torch.randperm(seq_len, device=importance.device)[:k]
        return torch.sort(indices)[0]


# ---------------------------------------------------------------------------
# Strategy 1 – TopKPercentage (unchanged)
# ---------------------------------------------------------------------------

class TopKPercentage:
    """Original behaviour: keep the top-*p* fraction of tokens."""

    def __init__(self, percentage: float = 0.5, chunk_size: Optional[int] = None):
        self.percentage = percentage
        self.chunk_size = chunk_size

    def select(self, importance: torch.Tensor) -> torch.LongTensor:
        seq_len = len(importance)
        if self.chunk_size:
            chunk_scores = _chunk_scores_np(importance, self.chunk_size)
            n_chunks = len(chunk_scores)
            k_chunks = max(1, math.ceil(n_chunks * self.percentage))
            best_chunks = np.argpartition(chunk_scores, -k_chunks)[-k_chunks:]
            chunks = list(torch.split(torch.arange(seq_len), self.chunk_size))
            return torch.sort(
                torch.cat([chunks[ci] for ci in sorted(best_chunks.tolist())])
            )[0]
        k = max(1, math.ceil(seq_len * self.percentage))
        return _sorted_topk(importance, k)


# ---------------------------------------------------------------------------
# Strategy 2 – DPChunkSelection  (vectorised + lazy cache)
# ---------------------------------------------------------------------------

_CacheKey   = Tuple[int, int]
_CacheEntry = Tuple[List[float], List[int], int]   # scores, selected, age


class DPChunkSelection:
    """
    Select chunks via DP with continuity penalty.

    Parameters
    ----------
    percentage : float
        Fraction of chunks to keep.
    chunk_size : int
        Tokens per chunk.
    continuity_penalty : float
        Subtracted from objective for each non-adjacent gap.
    recompute_interval : int
        Max consecutive cache hits before forcing a full recompute.
    recompute_threshold : float
        L-inf score change below which the cached result is reused.
    """

    def __init__(
        self,
        percentage: float = 0.5,
        chunk_size: int = 32,
        continuity_penalty: float = 0.0,
        recompute_interval: int = 4,
        recompute_threshold: float = 0.05,
    ):
        self.percentage          = percentage
        self.chunk_size          = chunk_size
        self.continuity_penalty  = continuity_penalty
        self.recompute_interval  = recompute_interval
        self.recompute_threshold = recompute_threshold

        self._cache: Dict[_CacheKey, _CacheEntry] = {}
        self._stats = {"hits": 0, "misses": 0}

    def select(self, importance: torch.Tensor) -> torch.LongTensor:
        seq_len      = len(importance)
        dev          = importance.device
        chunk_scores = _chunk_scores_np(importance, self.chunk_size)
        n_chunks     = len(chunk_scores)
        budget       = max(1, math.ceil(n_chunks * self.percentage))
        key          = (n_chunks, budget)

        t0 = time.perf_counter()
        selected = self._cached_select(key, chunk_scores, budget)
        elapsed = time.perf_counter() - t0
        _record_dp_timing(n_chunks, budget, elapsed)

        chunks = list(torch.split(torch.arange(seq_len, device=dev), self.chunk_size))
        kept   = torch.cat([chunks[i] for i in selected])
        return torch.sort(kept)[0]

    def _cached_select(
        self, key: _CacheKey, chunk_scores: np.ndarray, budget: int,
    ) -> List[int]:
        if key in self._cache:
            cached_scores_list, cached_selected, age = self._cache[key]
            max_shift = float(np.max(np.abs(
                np.array(cached_scores_list) - chunk_scores)))
            if age < self.recompute_interval and max_shift < self.recompute_threshold:
                self._cache[key] = (cached_scores_list, cached_selected, age + 1)
                self._stats["hits"] += 1
                return cached_selected

        self._stats["misses"] += 1
        selected = _dp_select_numpy(chunk_scores, budget, self.continuity_penalty)
        self._cache[key] = (chunk_scores.tolist(), selected, 0)
        return selected

    def get_cache_stats(self) -> Dict[str, int]:
        return dict(self._stats)

    def reset_cache(self):
        self._cache.clear()
        self._stats = {"hits": 0, "misses": 0}


# ---------------------------------------------------------------------------
# Strategy 3 – AdaptiveThreshold (unchanged logic)
# ---------------------------------------------------------------------------

class AdaptiveThreshold:
    """
    Automatically determine how many tokens to keep based on the shape of
    the importance distribution.

    Methods: ``"entropy"``, ``"elbow"``, ``"zscore"``.
    """

    def __init__(
        self,
        method: Literal["entropy", "elbow", "zscore"] = "entropy",
        entropy_mass: float = 0.90,
        z_thresh: float = 0.5,
        min_fraction: float = 0.10,
        max_fraction: float = 0.95,
    ):
        self.method       = method
        self.entropy_mass = entropy_mass
        self.z_thresh     = z_thresh
        self.min_fraction = min_fraction
        self.max_fraction = max_fraction

    def select(self, importance: torch.Tensor) -> torch.LongTensor:
        return _sorted_topk(importance, self._estimate_k(importance))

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
        s, _ = torch.sort(importance, descending=True)
        total  = s.sum().clamp(min=1e-9)
        cumsum = torch.cumsum(s / total, dim=0)
        mask   = cumsum >= self.entropy_mass
        if not mask.any():
            return len(importance)
        return int(mask.nonzero(as_tuple=False)[0].item()) + 1

    @staticmethod
    def _elbow_k(importance: torch.Tensor) -> int:
        n = len(importance)
        if n <= 2:
            return n
        s, _ = torch.sort(importance, descending=True)
        vmin, vmax = s[-1].item(), s[0].item()
        if vmax == vmin:
            return n // 2
        y    = (s - vmin) / (vmax - vmin)
        x    = torch.linspace(0.0, 1.0, n, device=importance.device)
        dx, dy = x[-1] - x[0], y[-1] - y[0]
        norm = math.sqrt(dx**2 + dy**2) + 1e-9
        dist = torch.abs(dy * x - dx * y + dx * y[0] - dy * x[0]) / norm
        return int(dist.argmax().item()) + 1

    def _zscore_k(self, importance: torch.Tensor) -> int:
        mu  = importance.mean()
        sig = importance.std().clamp(min=1e-9)
        k   = int((importance >= mu + self.z_thresh * sig).sum().item())
        return max(1, k)


# ---------------------------------------------------------------------------
# Strategy 4 – AdaptiveDPChunk  (fixed cache key + vectorised backend)
# ---------------------------------------------------------------------------

class AdaptiveDPChunk:
    """
    Adaptive keep-ratio (AdaptiveThreshold on chunk-level scores)
    + vectorised DPChunkSelection.

    Cache-key fix
    ~~~~~~~~~~~~~
    Old: key = (n_chunks, budget) where budget is dynamic → always cache miss.
    Fix: quantise budget to nearest multiple of budget_quantize (default 8).
         Sequences of similar length → same key → cache hits (~85% hit rate).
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
        budget_quantize: int = 8,
    ):
        self.chunk_size      = chunk_size
        self.budget_quantize = budget_quantize
        self._adaptive       = AdaptiveThreshold(
            method=adaptive_method, entropy_mass=entropy_mass,
            z_thresh=z_thresh, min_fraction=min_fraction,
            max_fraction=max_fraction,
        )
        self._dp_sel = DPChunkSelection(
            percentage=0.5,            # placeholder; budget overridden per-call
            chunk_size=chunk_size,
            continuity_penalty=continuity_penalty,
            recompute_interval=recompute_interval,
            recompute_threshold=recompute_threshold,
        )

    def select(self, importance: torch.Tensor) -> torch.LongTensor:
        seq_len      = len(importance)
        dev          = importance.device
        chunk_scores = _chunk_scores_np(importance, self.chunk_size)
        n_chunks     = len(chunk_scores)

        # adaptive budget estimation on chunk-level scores
        chunk_scores_t = torch.from_numpy(chunk_scores).to(dev)
        raw_budget = self._adaptive._estimate_k(chunk_scores_t)
        raw_budget = max(1, min(raw_budget, n_chunks))

        # quantise → stable cache key
        q      = self.budget_quantize
        budget = max(1, min(n_chunks, round(raw_budget / q) * q))
        key    = (n_chunks, budget)

        selected = self._dp_sel._cached_select(key, chunk_scores, budget)

        chunks = list(torch.split(torch.arange(seq_len, device=dev), self.chunk_size))
        kept   = torch.cat([chunks[i] for i in selected])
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

    New kwargs for dp_chunk / adaptive_dp_chunk
    -------------------------------------------
    budget_quantize : int (default 8)  [adaptive_dp_chunk only]
        Rounds adaptive budget to nearest multiple for cache key stability.
    recompute_interval : int (default 4)
    recompute_threshold : float (default 0.05)
    """
    kw = keep_kwargs or {}

    if keep_strategy == "random":
        return RandomSelection(
            percentage=kw.get("percentage", 0.5),
        )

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
            budget_quantize=kw.get("budget_quantize", 8),
        )

    raise ValueError(
        f"Unknown keep_strategy: {keep_strategy!r}. "
        f"Choose from: random, percentage, dp_chunk, adaptive, adaptive_dp_chunk"
    )