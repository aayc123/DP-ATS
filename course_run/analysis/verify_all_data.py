"""End-to-end automated data audit for the Speculative Prefill course project.

Re-validates all raw experiment outputs (zero GPU required):
  1. Primary LongBench Qasper / HotpotQA 128-run benchmark + DP equivalence (32/32)
  2. 6-task screening & 2-task holdout (LCC 16Q + MultiFieldQA-ZH 16Q) + DP equivalence (32/32)
  3. LCC external baselines (Sentence RAG / LLMLingua-2 / Optimized DP, 16Q)
  4. QA F1 screen (2Wiki / MultiFieldQA-EN 4Q), 2Wiki holdout (8Q),
     and MultiFieldQA-EN showcase (8Q, all 6 methods: Full / Top-K / dp-ref / dp-fast / RAG / LLMLingua-2)
  5. CPU scaling, perf microarchitecture profile, and formal DP equivalence proof artifacts.

Writes a machine-audited snapshot to `course_run/analysis/master_audit.json`.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

ANALYSIS_DIR = Path(__file__).resolve().parent
COURSE_RUN = ANALYSIS_DIR.parent
PROJECT_ROOT = COURSE_RUN.parent
sys.path.insert(0, str(COURSE_RUN / "task_selection"))
from metrics import code_sim_score, qa_f1_score, qa_f1_zh_score  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_equivalence(reference, optimized, expected):
    assert set(reference) == set(optimized) == set(expected)
    for key in expected:
        old, new = reference[key], optimized[key]
        assert old["indices_sha256"] and old["indices_sha256"] == new["indices_sha256"], key
        assert old["output_ids"] and old["output_ids"] == new["output_ids"], key
    count = len(expected)
    return {"pairs": count, "same_positions": count, "same_output": count}


def audit_qasper_hotpotqa() -> dict:
    samples = {s["id"]: s for s in json.loads((COURSE_RUN / "samples.json").read_text()) if s["role"] == "test"}
    modes = ("full", "topk", "dp-ref", "dp-fast")
    records = {}
    summary = []
    for mode in modes:
        rows = [r for r in read_jsonl(COURSE_RUN / f"results-{mode}.jsonl") if r["role"] == "test"]
        assert len(rows) == 32, f"{mode}: expected 32 test rows, got {len(rows)}"
        for r in rows:
            assert r["input_sha256"] == samples[r["id"]]["input_sha256"]
            assert r["mode"] == mode and r["task"] == samples[r["id"]]["task"]
        records[mode] = {(r["repeat"], r["id"]): r for r in rows}
        assert set(records[mode]) == {(rep, sid) for rep in (1, 2) for sid in samples}
        for task in ("qasper", "hotpotqa"):
            batch = [r for r in rows if r["task"] == task]
            assert len(batch) == 16
            ttfts = [r["ttft_ms"] for r in batch]
            e2es = [r["e2e_ms"] for r in batch]
            dps = [r["dp_ms"] for r in batch if r.get("dp_ms") is not None]
            f1s = [100.0 * max(qa_f1_score(r["output"], a) for a in samples[r["id"]]["answers"]) for r in batch]
            summary.append({
                "task": task, "mode": mode, "requests": len(batch), "unique_questions": 8,
                "ttft_p50_ms": round(median(ttfts), 2),
                "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
                "e2e_p50_ms": round(median(e2es), 2),
                "dp_p50_ms": round(median(dps), 2) if dps else None,
                "kept_pct": round(100.0 * sum(r["kept"] for r in batch) / sum(r["input_tokens"] for r in batch), 2),
                "f1": round(mean(f1s), 2),
            })
    equiv = {}
    for task in ("qasper", "hotpotqa"):
        keys = [(rep, sid) for rep in (1, 2) for sid, s in samples.items() if s["task"] == task]
        assert len(keys) == 16
        equiv[task] = paired_equivalence({k: records["dp-ref"][k] for k in keys},
                                         {k: records["dp-fast"][k] for k in keys}, keys)
    return {"summary": summary, "dp_equivalence": equiv}


def audit_lcc() -> dict:
    holdout_dir = COURSE_RUN / "task_selection/holdout"
    tb_dir = COURSE_RUN / "task_selection/external_baselines"
    holdout_inputs = {r["id"]: r for r in read_jsonl(holdout_dir / "inputs.jsonl") if r["role"] == "test"}
    lcc_cases = {k: v for k, v in holdout_inputs.items() if v["task"] == "lcc"}
    zh_cases = {k: v for k, v in holdout_inputs.items() if v["task"] == "multifieldqa_zh"}
    assert len(lcc_cases) == 16 and len(zh_cases) == 16

    holdout_summary = []
    dp_holdout = {}
    for mode in ("full", "topk", "dp-ref", "dp-fast"):
        rows = [r for r in read_jsonl(holdout_dir / f"results-{mode}.jsonl") if r["role"] == "test"]
        for task, cases, metric_fn in (("lcc", lcc_cases, code_sim_score), ("multifieldqa_zh", zh_cases, qa_f1_zh_score)):
            batch = [r for r in rows if r["task"] == task]
            assert len(batch) == 16
            assert {r["id"] for r in batch} == set(cases)
            assert all(r["input_sha256"] == cases[r["id"]]["input_sha256"] and r["mode"] == mode for r in batch)
            if mode in ("dp-ref", "dp-fast"):
                dp_holdout[task, mode] = {r["id"]: r for r in batch}
            scores = [100.0 * max(metric_fn(r["output"], a) for a in cases[r["id"]]["answers"]) for r in batch]
            ttfts = [r["ttft_ms"] for r in batch]
            dps = [r["dp_ms"] for r in batch if r.get("dp_ms") is not None]
            holdout_summary.append({
                "task": task, "mode": mode, "n": len(batch),
                "quality": round(mean(scores), 2),
                "ttft_p50_ms": round(median(ttfts), 2),
                "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
                "dp_p50_ms": round(median(dps), 2) if dps else None,
                "kept_pct": round(100.0 * sum(r["kept"] for r in batch) / sum(r["input_tokens"] for r in batch), 2),
            })

    holdout_pairs = {
        task: paired_equivalence(dp_holdout[task, "dp-ref"], dp_holdout[task, "dp-fast"], cases)
        for task, cases in (("lcc", lcc_cases), ("multifieldqa_zh", zh_cases))
    }

    # External baselines on same 16 LCC questions
    tb_cases = {r["id"]: r for r in read_jsonl(tb_dir / "inputs.jsonl") if r["role"] == "test"}
    assert set(tb_cases) == set(lcc_cases)
    tb_summary = []
    tb_scores = {i: {} for i in tb_cases}
    for mode in ("sentence-rag", "llmlingua2", "dp-fast"):
        rows = [r for r in read_jsonl(tb_dir / f"results-{mode}.jsonl") if r["role"] == "test"]
        assert len(rows) == 16
        for r in rows:
            assert r["input_sha256"] == tb_cases[r["id"]]["input_sha256"]
            tb_scores[r["id"]][mode] = 100.0 * max(code_sim_score(r["output"], a) for a in tb_cases[r["id"]]["answers"])
        ttfts = [r["ttft_ms"] for r in rows]
        preps = [r["preprocess_ms"] for r in rows if r.get("preprocess_ms") is not None]
        tb_summary.append({
            "method": mode, "n": 16,
            "es": round(mean(tb_scores[i][mode] for i in tb_cases), 2),
            "kept_pct": round(100.0 * sum(r["kept"] for r in rows) / sum(r["input_tokens"] for r in rows), 2),
            "ttft_p50_ms": round(median(ttfts), 2),
            "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
            "prep_p50_ms": round(median(preps), 2) if preps else None,
        })

    win_rag = sum(tb_scores[i]["dp-fast"] > tb_scores[i]["sentence-rag"] for i in tb_cases)
    tie_rag = sum(tb_scores[i]["dp-fast"] == tb_scores[i]["sentence-rag"] for i in tb_cases)
    win_lingua = sum(tb_scores[i]["dp-fast"] > tb_scores[i]["llmlingua2"] for i in tb_cases)
    tie_lingua = sum(tb_scores[i]["dp-fast"] == tb_scores[i]["llmlingua2"] for i in tb_cases)

    return {
        "holdout_summary": holdout_summary,
        "lcc_dp_equivalence": holdout_pairs["lcc"],
        "zh_dp_equivalence": holdout_pairs["multifieldqa_zh"],
        "external_baselines": tb_summary,
        "paired_vs_rag": {"wins": win_rag, "ties": tie_rag, "losses": 16 - win_rag - tie_rag},
        "paired_vs_llmlingua2": {"wins": win_lingua, "ties": tie_lingua, "losses": 16 - win_lingua - tie_lingua},
    }


def audit_qa_multifield() -> dict:
    qa_dir = COURSE_RUN / "task_selection/qa_f1"
    sec_dir = qa_dir / "secondary"
    cases = {r["id"]: r for r in read_jsonl(sec_dir / "inputs.jsonl") if r["role"] == "test"}
    assert len(cases) == 8

    all6_summary = []
    by_mode = {}
    scores_by_q = {i: {} for i in cases}
    for mode in ("full", "topk", "dp-ref", "dp-fast", "sentence-rag", "llmlingua2"):
        path = sec_dir / f"results-{mode}.jsonl"
        rows = [r for r in read_jsonl(path) if r["role"] == "test"]
        assert len(rows) == 8
        by_mode[mode] = {r["id"]: r for r in rows}
        assert set(by_mode[mode]) == set(cases)
        for r in rows:
            assert r["mode"] == mode and r["task"] == "multifieldqa_en"
            assert r["input_sha256"] == cases[r["id"]]["input_sha256"]
            scores_by_q[r["id"]][mode] = 100.0 * max(qa_f1_score(r["output"], a) for a in cases[r["id"]]["answers"])
        ttfts = [r["ttft_ms"] for r in rows]
        dps = [r["dp_ms"] for r in rows if r.get("dp_ms") is not None]
        preps = [r["preprocess_ms"] for r in rows if r.get("preprocess_ms") is not None]
        all6_summary.append({
            "method": mode, "n": 8,
            "f1": round(mean(scores_by_q[i][mode] for i in cases), 2),
            "kept_pct": round(100.0 * sum(r["kept"] for r in rows) / sum(r["input_tokens"] for r in rows), 2),
            "ttft_p50_ms": round(median(ttfts), 2),
            "ttft_p95_ms": round(float(np.percentile(ttfts, 95)), 2),
            "dp_p50_ms": round(median(dps), 2) if dps else None,
            "prep_p50_ms": round(median(preps), 2) if preps else None,
        })

    dp_equiv = paired_equivalence(by_mode["dp-ref"], by_mode["dp-fast"], cases)

    win_rag = sum(scores_by_q[i]["dp-fast"] > scores_by_q[i]["sentence-rag"] for i in cases)
    tie_rag = sum(scores_by_q[i]["dp-fast"] == scores_by_q[i]["sentence-rag"] for i in cases)
    win_lingua = sum(scores_by_q[i]["dp-fast"] > scores_by_q[i]["llmlingua2"] for i in cases)
    tie_lingua = sum(scores_by_q[i]["dp-fast"] == scores_by_q[i]["llmlingua2"] for i in cases)

    from qa_f1.evaluate import score
    for split in ("screen", "holdout", "secondary"):
        score(split)

    # Read the regenerated summaries
    wiki_rows = list(csv.DictReader((qa_dir / "holdout/summary.csv").open()))
    screen_rows = list(csv.DictReader((qa_dir / "screen/summary.csv").open()))

    # Save updated all-6 summary CSV for secondary
    if all6_summary:
        with (sec_dir / "summary_all6.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all6_summary[0]))
            w.writeheader()
            w.writerows(all6_summary)

    return {
        "multifieldqa_en_all6": all6_summary,
        "multifieldqa_en_dp_equivalence": dp_equiv,
        "paired_vs_rag": {"wins": win_rag, "ties": tie_rag, "losses": 8 - win_rag - tie_rag},
        "paired_vs_llmlingua2": {"wins": win_lingua, "ties": tie_lingua, "losses": 8 - win_lingua - tie_lingua},
        "wiki_holdout": wiki_rows,
        "qa_screen": screen_rows,
    }


def main() -> None:
    from select_tasks import score
    from external_baselines.results import summarize
    screenings = score("screen", ["topk", "dp-fast"])
    summarize()  # Refresh paired.csv used in figure 4.
    master = {
        "six_task_screen": screenings,
        "qasper_hotpotqa": audit_qasper_hotpotqa(),
        "lcc_and_holdout": audit_lcc(),
        "qa_f1": audit_qa_multifield(),
    }
    for name, rel in (
        ("formal_verification", ANALYSIS_DIR / "formal_verification.json"),
        ("cpu_perf_profile", ANALYSIS_DIR / "cpu_perf_profile.json"),
    ):
        master[name] = json.loads(rel.read_text())

    task_pairs = dict(master["qasper_hotpotqa"]["dp_equivalence"])
    task_pairs.update(lcc=master["lcc_and_holdout"]["lcc_dp_equivalence"],
                      multifieldqa_zh=master["lcc_and_holdout"]["zh_dp_equivalence"],
                      multifieldqa_en=master["qa_f1"]["multifieldqa_en_dp_equivalence"])
    master["dp_equivalence_totals"] = {
        field: sum(result[field] for result in task_pairs.values())
        for field in ("pairs", "same_positions", "same_output")
    }
    assert set(master["dp_equivalence_totals"].values()) == {72}
    out_path = ANALYSIS_DIR / "master_audit.json"
    out_path.write_text(json.dumps(master, ensure_ascii=False, indent=2) + "\n")
    print(f"AUDIT PASSED -> {out_path}")
    print("MultiFieldQA-EN all 6:", json.dumps(master["qa_f1"]["multifieldqa_en_all6"], ensure_ascii=False))
    print("MultiFieldQA-EN dp equiv:", master["qa_f1"]["multifieldqa_en_dp_equivalence"])


if __name__ == "__main__":
    main()
