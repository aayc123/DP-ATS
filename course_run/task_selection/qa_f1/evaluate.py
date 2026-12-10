import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from select_tasks import load_rows, save_rows
from metrics import qa_f1_score
METHODS = ("dp-fast", "sentence-rag", "llmlingua2")


def write_table(path, records):
    with path.open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def score(split):
    directory = ROOT / split
    cases = {r["id"]:r for r in load_rows(directory / "inputs.jsonl") if r["role"] == "test"}
    examples = {rid:dict(task=r["task"],id=rid,question=r["query"],references=r["answers"])
                for rid,r in cases.items()}
    table = []
    for mode in METHODS:
        rows = [r for r in load_rows(directory / f"results-{mode}.jsonl") if r["role"] == "test"]
        assert len(rows) == len(cases) and {r["id"] for r in rows} == set(cases)
        for r in rows:
            s = cases[r["id"]]
            assert r["mode"] == mode and r["task"] == s["task"] and r["input_sha256"] == s["input_sha256"]
            ex = examples[r["id"]]
            ex[mode + "_answer"] = r["output"]
            ex[mode + "_f1"] = 100 * max(qa_f1_score(r["output"],a) for a in s["answers"])
        for task in sorted({r["task"] for r in rows}):
            batch = [r for r in rows if r["task"] == task]
            assert len(batch) == (4 if split == "screen" else 8)
            table.append(dict(dataset=task,method=mode,n=len(batch),
                              answer_f1=mean(examples[r["id"]][mode+"_f1"] for r in batch),
                              kept_pct=100*sum(r["kept"] for r in batch)/sum(r["input_tokens"] for r in batch),
                              ttft_p50_ms=median(r["ttft_ms"] for r in batch),
                              empty_contexts=sum(r["compressed_context"] == "" for r in batch)))
    write_table(directory / "summary.csv", table)
    save_rows(directory / "answers.jsonl",list(examples.values()))
    print(split, table, flush=True)
    return {(r["dataset"],r["method"]):r["answer_f1"] for r in table}


