import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODEL = Path(os.environ.get("PREFILL_TARGET", ROOT.parent / "models/Qwen2.5-7B-Instruct"))
DRAFT = Path(os.environ.get("PREFILL_DRAFT", ROOT.parent / "models/Qwen2.5-0.5B-Instruct"))
DATA = Path(os.environ.get("LONGBENCH_DATA", ROOT.parent / "longbench/data"))
TEMPLATES = ROOT / "dataset2prompt.json"
SEED = 20261205


def main():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    draft = AutoTokenizer.from_pretrained(DRAFT, local_files_only=True)
    assert tokenizer.get_vocab() == draft.get_vocab()
    templates = json.loads(TEMPLATES.read_text())
    records = []
    for task, low, high in [("qasper", 2048, 8192), ("hotpotqa", 8192, 16384)]:
        rows = [json.loads(line) for line in (DATA / f"{task}.jsonl").read_text().splitlines()]
        rows.sort(key=lambda row: hashlib.sha256(f"{SEED}-{row['_id']}".encode()).digest())
        count = 0
        for row in rows:
            user = templates[task].format(**row)
            ids = tokenizer.apply_chat_template([{"role": "user", "content": user}],
                                                add_generation_prompt=True, tokenize=True)
            if low <= len(ids) <= high:
                records.append(dict(task=task, id=row["_id"], role="warmup" if count == 0 else "test",
                                    input_tokens=len(ids), prompt_ids=ids, answers=row["answers"],
                                    input_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest()))
                count += 1
                if count == 9:
                    break
        assert count == 9, (task, count)
    (ROOT / "inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (ROOT / "samples.json").write_text(json.dumps([{k:v for k,v in r.items() if k != "prompt_ids"}
                                                   for r in records], indent=2) + "\n")
    print([(r["task"], r["role"], r["input_tokens"]) for r in records])


if __name__ == "__main__":
    main()
