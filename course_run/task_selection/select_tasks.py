"""Build fixed splits, shortlist by screening scores, and evaluate held-out prompts."""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prepare import DATA, MODEL, TEMPLATES

TASKS = {"lcc": ("code_sim_score", 64), "repobench-p": ("code_sim_score", 64),
         "samsum": ("rouge_score", 128), "multifieldqa_en": ("qa_f1_score", 64),
         "multifieldqa_zh": ("qa_f1_zh_score", 64), "dureader": ("rouge_zh_score", 128)}
RAW = {"lcc", "repobench-p", "samsum"}
SIZES = {"screen": 8, "holdout": 16}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def prepare():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    prompts = json.loads(TEMPLATES.read_text())
    screens, reserves = [], []
    manifest = []
    for task, (_, limit) in TASKS.items():
        rows = load_rows(DATA / f"{task}.jsonl")
        rows.sort(key=lambda r: digest(f"dp-course-screen-v1/{task}/{r['_id']}"))
        seen = set()
        accepted = []
        for row in rows:
            context_hash = digest(row["context"])
            if context_hash in seen:
                continue
            prompt = prompts[task].format(**row)
            ids = (tok.encode(prompt, add_special_tokens=False) if task in RAW else
                   tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           tokenize=True, add_generation_prompt=True))
            if not 2048 <= len(ids) <= 16384:
                continue
            seen.add(context_hash)
            accepted.append(dict(task=task, id=row["_id"], context_sha256=context_hash,
                                 input_sha256=digest(json.dumps(ids)), input_tokens=len(ids),
                                 prompt_ids=ids, answers=row["answers"], max_new_tokens=limit,
                                 stop="\n" if task == "samsum" else None))
            if len(accepted) == sum(SIZES.values()) + 2:
                break
        assert len(accepted) == sum(SIZES.values()) + 2, (task,len(accepted))
        pivot = SIZES["screen"] + 1
        for split, portion, out in [("screen",accepted[:pivot],screens),("holdout",accepted[pivot:],reserves)]:
            for i, r in enumerate(portion):
                r["role"] = "warmup" if i == 0 else "test"
                out.append(r)
                manifest.append(dict(split=split, **{k:v for k,v in r.items() if k not in ("answers","prompt_ids")}))
    save_rows(HERE / "screen/inputs.jsonl", screens)
    save_rows(HERE / "reserved.jsonl", reserves)
    save_rows(HERE / "manifest.jsonl", manifest)


def score(split, modes):
    import metrics
    folder = HERE / split
    samples = {(r["task"],r["id"]): r for r in load_rows(folder / "inputs.jsonl") if r["role"] == "test"}
    pairs = defaultdict(dict)
    summaries = {}
    for mode in modes:
        observed = set()
        for rec in load_rows(folder / f"results-{mode}.jsonl"):
            if rec["role"] == "warmup":
                continue
            key = (rec["task"],rec["id"])
            row = samples[key]
            assert key not in observed and rec["mode"] == mode and rec["input_sha256"] == row["input_sha256"]
            observed.add(key)
            predict = rec["output"]
            if rec["task"] == "samsum":
                predict = predict.lstrip("\n").split("\n")[0]
            fn = getattr(metrics, TASKS[row["task"]][0])
            quality = 100 * max(fn(predict, answer) for answer in row["answers"])
            pairs[key][mode] = (rec, quality)
        assert observed == set(samples)
        for task in sorted({t for t,_ in samples}):
            batch = [entries[mode] for (t,_),entries in pairs.items() if t == task]
            summaries[task,mode] = dict(task=task, mode=mode, metric=TASKS[task][0], n=len(batch),
                                        quality=mean(s for _,s in batch),
                                        ttft_p50_ms=median(r["ttft_ms"] for r,_ in batch),
                                        dp_p50_ms=median(r["dp_ms"] for r,_ in batch) if mode.startswith("dp-") else None,
                                        kept_pct=100*sum(r["kept"] for r,_ in batch)/sum(r["input_tokens"] for r,_ in batch))
    with (folder / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(summaries.values()))))
        writer.writeheader()
        writer.writerows(summaries.values())
    comparisons = []
    detail = []
    for task in sorted({t for t,_ in samples}):
        changes = []
        for (t,idx), entries in pairs.items():
            if t != task:
                continue
            item = {m:s for m,(_,s) in entries.items()}
            delta = item["dp-fast"] - item["topk"]
            changes.append(delta)
            detail.append(dict(task=t, id=idx, scores=item, dp_minus_topk=delta))
            if "dp-ref" in modes:
                old, fast = (entries[m][0] for m in ("dp-ref","dp-fast"))
                assert old["indices_sha256"] == fast["indices_sha256"] and old["output_ids"] == fast["output_ids"]
        comparisons.append(dict(task=task, n=len(changes), gain=mean(changes),
                                wins=sum(d > 1e-8 for d in changes), ties=sum(abs(d)<=1e-8 for d in changes),
                                losses=sum(d < -1e-8 for d in changes)))
    comparisons.sort(key=lambda r: (-r["gain"], r["task"]))
    save_rows(folder / "paired.jsonl", detail)
    (folder / "comparisons.json").write_text(json.dumps(comparisons, indent=2))
    print(split, comparisons, flush=True)
    return comparisons


def shortlist():
    screening = score("screen", ["topk", "dp-fast"])
    selected = [r["task"] for r in screening if r["gain"] > 1e-8][:2]
    (HERE / "shortlist.json").write_text(json.dumps(selected))
    save_rows(HERE / "holdout/inputs.jsonl", [r for r in load_rows(HERE / "reserved.jsonl") if r["task"] in selected])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare","shortlist","report"))
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    elif stage == "shortlist":
        shortlist()
    elif json.loads((HERE / "shortlist.json").read_text()):
        score("holdout", ["full","topk","dp-ref","dp-fast"])
