import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from prepare import DATA, MODEL, TEMPLATES
sys.path.insert(0, str(HERE.parent))
from metrics import code_sim_score


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def prepare():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    source = {r["_id"]:r for r in read(DATA / "lcc.jsonl")}
    template = json.loads(TEMPLATES.read_text())["lcc"]
    selected = [r for r in read(HERE.parent / "holdout/inputs.jsonl") if r["task"] == "lcc"]
    assert len(selected) == 17
    with (HERE / "inputs.jsonl").open("w") as out:
        for s in selected:
            raw = source[s["id"]]
            ids = tokenizer.encode(template.format(**raw), add_special_tokens=False)
            assert ids == s["prompt_ids"] and hashlib.sha256(raw["context"].encode()).hexdigest() == s["context_sha256"]
            s.update(context=raw["context"], query=raw["input"], template=template)
            out.write(json.dumps(s) + "\n")


def save(name, rows):
    with (HERE / name).open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    fixed = {s["id"]:s for s in read(HERE / "inputs.jsonl") if s["role"] == "test"}
    scores = {i:dict(id=i) for i in fixed}
    summary = []
    for mode in ("sentence-rag","llmlingua2","dp-fast"):
        rows = [r for r in read(HERE / f"results-{mode}.jsonl") if r["role"] == "test"]
        assert len(rows) == len(fixed) == 16 and {r["id"] for r in rows} == set(fixed)
        for r in rows:
            s = fixed[r["id"]]
            assert r["input_sha256"] == s["input_sha256"] and r["mode"] == mode
            scores[r["id"]][mode] = 100 * max(code_sim_score(r["output"], a) for a in s["answers"])
        ts = [r["ttft_ms"] for r in rows]
        summary.append(dict(method=mode, questions=len(rows), similarity=mean(x[mode] for x in scores.values()),
                            kept_pct=100*sum(r["kept"] for r in rows)/sum(r["input_tokens"] for r in rows),
                            ttft_p50_ms=median(ts), ttft_p95_ms=np.percentile(ts,95),
                            empty_contexts=sum(r["compressed_context"] == "" for r in rows)))
    save("summary.csv",summary)
    save("paired.csv",list(scores.values()))
    for s in summary:
        print(s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","summarize"))
    if parser.parse_args().stage == "prepare":
        prepare()
    else:
        summarize()
