"""Generate publication-quality figures for the Speculative Prefill course report."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.dpi"] = 300

ANALYSIS_DIR = Path(__file__).resolve().parent
COURSE_RUN = ANALYSIS_DIR.parent
FIG_DIR = COURSE_RUN / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_master() -> dict:
    return json.loads((ANALYSIS_DIR / "master_audit.json").read_text())


def fig1_showcase_pareto(master: dict) -> None:
    """Dual-panel Pareto comparison on LCC (16Q) and MultiFieldQA-EN (8Q)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))

    # Build LCC 6-method points: Full / Top-K / dp-ref from holdout; RAG / LLMLingua-2 / dp-fast from external_baselines
    lcc_hold = {r["mode"]: r for r in master["lcc_and_holdout"]["holdout_summary"] if r["task"] == "lcc"}
    lcc_tb = {r["method"]: r for r in master["lcc_and_holdout"]["external_baselines"]}
    lcc_pts = [
        ("完整输入 (Full)", lcc_hold["full"]["ttft_p50_ms"], lcc_hold["full"]["quality"], "#5c6bc0", "s", (42, -16)),
        ("Top-K 选块", lcc_hold["topk"]["ttft_p50_ms"], lcc_hold["topk"]["quality"], "#78909c", "^", (42, -26)),
        ("原版 DP", lcc_hold["dp-ref"]["ttft_p50_ms"], lcc_hold["dp-ref"]["quality"], "#ef5350", "D", (46, 8)),
        ("Sentence RAG", lcc_tb["sentence-rag"]["ttft_p50_ms"], lcc_tb["sentence-rag"]["es"], "#ffa726", "o", (-85, 14)),
        ("LLMLingua-2", lcc_tb["llmlingua2"]["ttft_p50_ms"], lcc_tb["llmlingua2"]["es"], "#ab47bc", "v", (14, -8)),
        ("优化 DP (本方案)", lcc_tb["dp-fast"]["ttft_p50_ms"], lcc_tb["dp-fast"]["es"], "#2e7d32", "*", (-22, 18)),
    ]

    qa_map = {r["method"]: r for r in master["qa_f1"]["multifieldqa_en_all6"]}
    qa_pts = [
        ("完整输入 (Full)", qa_map["full"]["ttft_p50_ms"], qa_map["full"]["f1"], "#5c6bc0", "s", (-10, -28)),
        ("Top-K 选块", qa_map["topk"]["ttft_p50_ms"], qa_map["topk"]["f1"], "#78909c", "^", (12, -8)),
        ("原版 DP", qa_map["dp-ref"]["ttft_p50_ms"], qa_map["dp-ref"]["f1"], "#ef5350", "D", (12, 4)),
        ("Sentence RAG", qa_map["sentence-rag"]["ttft_p50_ms"], qa_map["sentence-rag"]["f1"], "#ffa726", "o", (-14, -28)),
        ("LLMLingua-2", qa_map["llmlingua2"]["ttft_p50_ms"], qa_map["llmlingua2"]["f1"], "#ab47bc", "v", (-88, 12)),
        ("优化 DP (本方案)", qa_map["dp-fast"]["ttft_p50_ms"], qa_map["dp-fast"]["f1"], "#2e7d32", "*", (14, -4)),
    ]

    configs = [
        (axes[0], lcc_pts, "(a) LCC 代码补全（16 题）", "编辑相似度 ES ↑（满分 100）", (95, 605), (18, 82)),
        (axes[1], qa_pts, "(b) MultiFieldQA-EN 英文问答（8 题）", "答案 F1 ↑（满分 100）", (190, 505), (50, 77)),
    ]
    for idx_ax, (ax, pts, title, ylabel, xlim, ylim) in enumerate(configs):
        for name, x, y, color, marker, offset in pts:
            size = 240 if "优化 DP" in name else 95
            ax.scatter(x, y, c=color, marker=marker, s=size, edgecolors="black", linewidths=0.8, zorder=5)
            weight = "bold" if "优化 DP" in name else "normal"
            need_arrow = (idx_ax == 0 and any(k in name for k in ("完整输入", "Top-K", "原版 DP", "优化 DP")))
            ax.annotate(
                f"{name}\n({x:.1f} ms, {y:.2f})",
                (x, y),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.5,
                fontweight=weight,
                color=color if "优化 DP" in name else "#222222",
                arrowprops=dict(arrowstyle="-", color="#666666", lw=0.75) if need_arrow else None,
            )
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("首 Token 延迟 TTFT P50 ↓（ms，越靠左越快）", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.text(
            0.97, 0.94, "↖ 越靠左上：越快且越准",
            transform=ax.transAxes, ha="right", fontsize=8.5, color="#2e7d32", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#e8f5e9", edgecolor="#81c784", alpha=0.92),
        )

    fig.suptitle("单卡 H800（Qwen2.5-7B + 0.5B，30% 保留率）双任务质量—延迟帕累托对比", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_showcase_pareto.png", bbox_inches="tight")
    plt.close(fig)


def fig2_cross_layer_bottleneck(master: dict) -> None:
    """Four-workload TTFT P50 comparison highlighting CPU DP bottleneck reversal."""
    qh = {(r["task"], r["mode"]): r for r in master["qasper_hotpotqa"]["summary"]}
    lcc = {r["mode"]: r for r in master["lcc_and_holdout"]["holdout_summary"] if r["task"] == "lcc"}
    qa = {r["method"]: r for r in master["qa_f1"]["multifieldqa_en_all6"]}

    tasks = ["LCC 代码补全\n(2.2k–9.8k)", "Qasper 论文问答\n(3.4k–6.9k)", "MultiFieldQA-EN\n(4.7k–14.9k)", "HotpotQA 多跳问答\n(9.4k–15.9k)"]
    full_vals = [lcc["full"]["ttft_p50_ms"], qh[("qasper", "full")]["ttft_p50_ms"], qa["full"]["ttft_p50_ms"], qh[("hotpotqa", "full")]["ttft_p50_ms"]]
    topk_vals = [lcc["topk"]["ttft_p50_ms"], qh[("qasper", "topk")]["ttft_p50_ms"], qa["topk"]["ttft_p50_ms"], qh[("hotpotqa", "topk")]["ttft_p50_ms"]]
    dpref_vals = [lcc["dp-ref"]["ttft_p50_ms"], qh[("qasper", "dp-ref")]["ttft_p50_ms"], qa["dp-ref"]["ttft_p50_ms"], qh[("hotpotqa", "dp-ref")]["ttft_p50_ms"]]
    dpref_cpu = [lcc["dp-ref"]["dp_p50_ms"], qh[("qasper", "dp-ref")]["dp_p50_ms"], qa["dp-ref"]["dp_p50_ms"], qh[("hotpotqa", "dp-ref")]["dp_p50_ms"]]
    dpfast_vals = [lcc["dp-fast"]["ttft_p50_ms"], qh[("qasper", "dp-fast")]["ttft_p50_ms"], qa["dp-fast"]["ttft_p50_ms"], qh[("hotpotqa", "dp-fast")]["ttft_p50_ms"]]
    dpfast_cpu = [lcc["dp-fast"]["dp_p50_ms"], qh[("qasper", "dp-fast")]["dp_p50_ms"], qa["dp-fast"]["dp_p50_ms"], qh[("hotpotqa", "dp-fast")]["dp_p50_ms"]]

    x = np.arange(len(tasks))
    w = 0.20

    fig, (ax, parts) = plt.subplots(2, 1, figsize=(11.8, 8.2), sharex=True)
    for offset, values, name, color in [
        (-1.5, full_vals, "完整输入", "#5c6bc0"),
        (-0.5, topk_vals, "Top-K", "#90a4ae"),
        (0.5, dpref_vals, "原版 DP", "#ef5350"),
        (1.5, dpfast_vals, "优化 DP", "#388e3c"),
    ]:
        bars = ax.bar(x + offset*w, values, w, label=name, color=color)
        ax.bar_label(bars, fmt="%.0f", fontsize=8)
    ax.set_ylabel("首 token 延迟 P50 (ms)")
    ax.set_title("四项负载的端到端延迟与逐请求分项计时")
    ax.legend()
    folders = ["task_selection/holdout", ".", "task_selection/qa_f1/secondary", "."]
    task_keys = ["lcc", "qasper", "multifieldqa_en", "hotpotqa"]
    for j, (mode, label, cpu) in enumerate([
        ("dp-ref", "原版 DP", dpref_cpu), ("dp-fast", "优化 DP", dpfast_cpu)
    ]):
        residual = []
        for folder, task in zip(folders, task_keys):
            path = COURSE_RUN / folder / f"results-{mode}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            residual.append(np.median([r["ttft_ms"] - r["dp_ms"] for r in rows
                                       if r["task"] == task and r["role"] == "test"]))
        for col, values, component, color in [
            (0, cpu, "CPU 求解", ("#c62828", "#2e7d32")[j]),
            (1, residual, "其余 TTFT", ("#ffab91", "#9ccc65")[j]),
        ]:
            bars = parts.bar(x + (2*j + col - 1.5)*w, values, w,
                             label=f"{label} · {component}", color=color)
            parts.bar_label(bars, fmt="%.1f", fontsize=8)
    parts.set_ylabel("逐请求分项耗时 P50 (ms)")
    parts.set_xticks(x, tasks)
    parts.legend(ncol=2)
    for panel in (ax, parts):
        panel.margins(y=0.15)
        panel.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_cross_layer_bottleneck.png", bbox_inches="tight")
    plt.close(fig)


def fig3_cpu_scaling_perf(master: dict) -> None:
    """Left: log-log DP solver scaling curve; Right: perf stat microarchitecture reductions at 16k."""
    prof = master["cpu_perf_profile"]
    scaling = prof["scaling"]
    perf16k = prof["perf_profile_16k"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    ns = [r["n_chunks"] for r in scaling]
    ref_ms = [r["ref_p50_ms"] for r in scaling]
    fast_ms = [r["fast_p50_ms"] for r in scaling]
    speedups = [r["speedup"] for r in scaling]

    ax1.loglog(ns, ref_ms, "o-", color="#e53935", linewidth=2.2, markersize=7, label="原版纯 Python DP — O(n²k)")
    ax1.loglog(ns, fast_ms, "s-", color="#2e7d32", linewidth=2.2, markersize=7, label="优化前缀最大值 NumPy DP — O(nk)")
    for n, r_v, f_v, sp in zip(ns, ref_ms, fast_ms, speedups):
        ax1.annotate(f"{sp:.1f}×", (n, np.sqrt(r_v * f_v)), ha="center", va="center",
                     fontsize=8.5, fontweight="bold", color="#1565c0",
                     bbox=dict(boxstyle="round,pad=0.18", facecolor="#e3f2fd", edgecolor="#90caf9", alpha=0.9))
    ax1.set_title("(a) CPU 求解器耗时随分块规模的扩展曲线（单核绑核）", fontsize=11, fontweight="bold")
    ax1.set_xlabel("分块数 n（chunk_size=32，对应 2k–58k tokens）", fontsize=9.8)
    ax1.set_ylabel("单次求解耗时 P50 ↓（ms，对数尺度）", fontsize=9.8)
    ax1.set_xticks(ns)
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=9)

    # Right: perf stat per-call hardware counter comparison (normalized ratio: dp-ref / dp-fast)
    c_ref = perf16k["solvers"]["dp-ref"]["per_call_counters"]
    c_fast = perf16k["solvers"]["dp-fast"]["per_call_counters"]
    items = [
        ("指令总数\n(Instructions)", c_ref["instructions"], c_fast["instructions"]),
        ("时钟周期\n(Cycles)", c_ref["cycles"], c_fast["cycles"]),
        ("分支指令\n(Branches)", c_ref["branches"], c_fast["branches"]),
        ("分支预测失误\n(Branch Misses)", c_ref["branch_misses"], c_fast["branch_misses"]),
        ("L1D 加载\n(L1D Loads)", c_ref["L1_dcache_loads"], c_fast["L1_dcache_loads"]),
        ("L1D 未命中\n(L1D Misses)", c_ref["L1_dcache_load_misses"], c_fast["L1_dcache_load_misses"]),
    ]
    labels = [it[0] for it in items]
    ratios = [it[1] / max(1.0, it[2]) for it in items]
    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, ratios, color="#1976d2", edgecolor="black", linewidth=0.6, height=0.58)
    for bar, ratio, (_, vr, vf) in zip(bars, ratios, items):
        ax2.text(ratio + 2.0, bar.get_y() + bar.get_height() / 2,
                 f"{ratio:.1f}× 降幅\n({vr/1e6:.1f}M → {vf/1e6:.2f}M)",
                 va="center", ha="left", fontsize=8.3, fontweight="bold", color="#0d47a1")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(ratios) * 1.42)
    ax2.set_xlabel("硬件事件削减倍数（原版 DP / 优化 DP，越大越好）", fontsize=9.8)
    ax2.set_title("(b) 16k-Token 规模 (n=512, k=154) Linux perf 硬件计数器对比", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("CPU 执行层深度剖析：算法降阶 O(n²k)→O(nk) 与 NumPy 向量化的微体系结构收益", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_cpu_scaling_perf.png", bbox_inches="tight")
    plt.close(fig)


def fig4_per_question_paired() -> None:
    """Paired per-question quality comparison on LCC (16Q) and MultiFieldQA-EN (8Q)."""
    lcc_rows = list(csv.DictReader((COURSE_RUN / "task_selection/external_baselines/paired.csv").open()))
    qa_rows = [json.loads(s) for s in (COURSE_RUN / "task_selection/qa_f1/secondary/answers.jsonl").read_text().splitlines() if s.strip()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # LCC 16 questions
    idx1 = np.arange(len(lcc_rows))
    w = 0.27
    ax1.bar(idx1 - w, [float(r["sentence-rag"]) for r in lcc_rows], w, label="Sentence RAG", color="#ffa726", edgecolor="black", linewidth=0.4)
    ax1.bar(idx1, [float(r["llmlingua2"]) for r in lcc_rows], w, label="LLMLingua-2", color="#ab47bc", edgecolor="black", linewidth=0.4)
    ax1.bar(idx1 + w, [float(r["dp-fast"]) for r in lcc_rows], w, label="优化 DP", color="#2e7d32", edgecolor="black", linewidth=0.4)
    ax1.set_xticks(idx1)
    ax1.set_xticklabels([f"Q{i+1}" for i in range(len(lcc_rows))], fontsize=8.5)
    ax1.set_ylabel("编辑相似度 ES ↑", fontsize=10)
    ax1.set_ylim(0, 120)
    ax1.set_title("(a) LCC 代码补全逐题对比", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", ncol=3, fontsize=8.3, frameon=True)

    # MultiFieldQA-EN 8 questions
    idx2 = np.arange(len(qa_rows))
    ax2.bar(idx2 - w, [float(r["sentence-rag_f1"]) for r in qa_rows], w, label="Sentence RAG", color="#ffa726", edgecolor="black", linewidth=0.4)
    ax2.bar(idx2, [float(r["llmlingua2_f1"]) for r in qa_rows], w, label="LLMLingua-2", color="#ab47bc", edgecolor="black", linewidth=0.4)
    ax2.bar(idx2 + w, [float(r["dp-fast_f1"]) for r in qa_rows], w, label="优化 DP", color="#2e7d32", edgecolor="black", linewidth=0.4)
    ax2.set_xticks(idx2)
    ax2.set_xticklabels([f"Q{i+1}" for i in range(len(qa_rows))], fontsize=9)
    ax2.set_ylabel("答案 F1 ↑", fontsize=10)
    ax2.set_ylim(0, 120)
    ax2.set_title("(b) MultiFieldQA-EN 逐题对比", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper center", ncol=3, fontsize=8.3, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_per_question_paired.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    master = load_master()
    fig1_showcase_pareto(master)
    fig2_cross_layer_bottleneck(master)
    fig3_cpu_scaling_perf(master)
    fig4_per_question_paired()
    print("Generated 4 figures in", FIG_DIR)


if __name__ == "__main__":
    main()
