import csv
import json
import re
import string
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parent
TASKS = ["qasper", "hotpotqa"]
MODES = ["full", "topk", "dp-ref", "dp-fast"]


def words(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", s).split()


def qa_f1(pred, ref):
    a, b = words(pred), words(ref)
    common = sum((Counter(a) & Counter(b)).values())
    return 2 * common / (len(a) + len(b)) if common else 0.0


def main():
    samples = {s["id"]: s for s in json.loads((ROOT / "samples.json").read_text()) if s["role"] == "test"}
    expected = {(i, s) for i in (1, 2) for s in samples}
    records = {}
    table = []
    for mode in MODES:
        rows = [json.loads(s) for s in (ROOT / f"results-{mode}.jsonl").read_text().splitlines()]
        rows = [r for r in rows if r["role"] == "test"]
        assert len(rows) == len(expected) and {(r["repeat"],r["id"]) for r in rows} == expected
        for r in rows:
            assert r["mode"] == mode and samples[r["id"]]["input_sha256"] == r["input_sha256"]
            records[mode,r["repeat"],r["id"]] = r
        for task in TASKS:
            batch = [r for r in rows if r["task"] == task]
            lat = [r["ttft_ms"] for r in batch]
            f1 = [max(qa_f1(r["output"], a) for a in samples[r["id"]]["answers"]) for r in batch]
            table.append(dict(task=task, mode=mode, requests=len(batch), unique=len(set(r["id"] for r in batch)),
                              p50_ms=median(lat), p95_ms=float(np.percentile(lat,95)),
                              e2e_p50_ms=median(r["e2e_ms"] for r in batch),
                              dp_p50_ms=median(r["dp_ms"] for r in batch) if mode.startswith("dp-") else "",
                              keep_pct=100*sum(r["kept"] for r in batch)/sum(r["input_tokens"] for r in batch),
                              f1_pct=100*mean(f1), generated_avg=mean(len(r["output_ids"]) for r in batch)))
    checks = {}
    for task in TASKS:
        pairs = [(records["dp-ref",i,s], records["dp-fast",i,s]) for i,s in sorted(expected)
                 if samples[s]["task"] == task]
        checks[task] = dict(pairs=len(pairs),
                            same_positions=sum(a["indices_sha256"] == b["indices_sha256"] for a,b in pairs),
                            same_output=sum(a["output_ids"] == b["output_ids"] for a,b in pairs))
    with (ROOT / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (ROOT / "equivalence.json").write_text(json.dumps(checks, indent=2)+"\n")
    for r in table:
        print(r["task"], r["mode"], *(round(v,2) if isinstance(v,float) else v for v in list(r.values())[4:]))
    print(checks)


if __name__ == "__main__":
    main()
