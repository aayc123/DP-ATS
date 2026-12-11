import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from select_tasks import digest, load_rows, save_rows
from prepare import DATA, MODEL, TEMPLATES
from metrics import qa_f1_score

LIMITS = {"multifieldqa_en": 64, "2wikimqa": 32}
METHODS = ("dp-fast", "sentence-rag", "llmlingua2")


def prepare():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    templates = json.loads(TEMPLATES.read_text())
    previous = {r["context_sha256"] for r in load_rows(ROOT.parent / "manifest.jsonl")}
    screen, reserve = [], []
    for task, limit in LIMITS.items():
        pool = sorted(load_rows(DATA / f"{task}.jsonl"), key=lambda r: digest("qa-f1-v1/" + task + "/" + r["_id"]))
        chosen = []
        for r in pool:
            context_hash = digest(r["context"])
            if context_hash in previous:
                continue
            rendered = templates[task].format(**r)
            ids = tok.apply_chat_template([{"role":"user","content":rendered}], tokenize=True, add_generation_prompt=True)
            if not 2048 <= len(ids) <= 16384:
                continue
            previous.add(context_hash)
            chosen.append(dict(task=task,id=r["_id"],context=r["context"],query=r["input"],
                               template=templates[task],use_chat_template=True,answers=r["answers"],
                               prompt_ids=ids,input_sha256=digest(json.dumps(ids)),context_sha256=context_hash,
                               input_tokens=len(ids),max_new_tokens=limit,
                               role="warmup" if len(chosen) in (0,5) else "test"))
            if len(chosen) == 14:
                break
        assert len(chosen) == 14, task
        screen.extend(chosen[:5])
        reserve.extend(chosen[5:])
    save_rows(ROOT / "screen/inputs.jsonl",screen)
    save_rows(ROOT / "reserved.jsonl",reserve)
    save_rows(ROOT / "manifest.jsonl",[dict(split=split, **{k:r[k] for k in
              ("task","id","context_sha256","input_sha256","input_tokens","role")})
              for split,batch in (("screen",screen),("holdout",reserve)) for r in batch])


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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage",choices=["prepare","select","report","prepare-secondary","report-secondary"])
    stage = ap.parse_args().stage
    if stage == "prepare":
        prepare()
    elif stage == "select":
        scores = score("screen")
        margins = {t:scores[t,"dp-fast"]-max(scores[t,m] for m in METHODS[1:]) for t in LIMITS}
        selected = min(LIMITS, key=lambda t:(-margins[t],-scores[t,"dp-fast"],t))
        (ROOT / "selection.json").write_text(json.dumps(dict(selected=selected,screen_margins=margins),indent=2)+"\n")
        save_rows(ROOT / "holdout/inputs.jsonl",[r for r in load_rows(ROOT/"reserved.jsonl") if r["task"] == selected])
    elif stage == "prepare-secondary":
        selected = json.loads((ROOT / "selection.json").read_text())["selected"]
        save_rows(ROOT / "secondary/inputs.jsonl",[r for r in load_rows(ROOT/"reserved.jsonl") if r["task"] != selected])
    elif stage == "report-secondary":
        score("secondary")
    else:
        score("holdout")
