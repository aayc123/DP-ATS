"""Measure first-token latency for the complete prompts using the upstream vLLM engine."""
import argparse
import json
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent / "course_run"
SPLITS = {"primary": ROOT, "holdout": ROOT / "task_selection/holdout",
          "qa": ROOT / "task_selection/qa_f1/secondary"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--split", choices=SPLITS, default="primary")
    parser.add_argument("--output", required=True, type=Path, help="New JSONL output file")
    args = parser.parse_args()

    import torch
    from vllm import EngineArgs, LLMEngine, SamplingParams
    if torch.cuda.device_count() != 1:
        parser.error("Expose one GPU using CUDA_VISIBLE_DEVICES")
    engine = LLMEngine.from_engine_args(EngineArgs(
        model=str(args.model.resolve()), dtype="bfloat16", seed=20261205,
        max_model_len=16512, max_num_batched_tokens=16512, max_num_seqs=1,
        enable_prefix_caching=False, enable_chunked_prefill=False,
        enforce_eager=True, disable_async_output_proc=True, gpu_memory_utilization=0.50,
        swap_space=0))
    rows = [json.loads(line) for line in (SPLITS[args.split] / "inputs.jsonl").read_text().splitlines()]
    warmup = [row for row in rows if row["role"] == "warmup"]
    test = [row for row in rows if row["role"] == "test"]
    rounds = [warmup, test]
    if args.split == "primary":
        rounds.append(list(reversed(test)))
    with args.output.open("x", buffering=1) as out:
        for repeat, batch in enumerate(rounds):
            for row in batch:
                request_id = f"{repeat}-{row['id']}"
                params = SamplingParams(temperature=0, max_tokens=row.get("max_new_tokens", 32),
                                        stop=row.get("stop"), stop_token_ids=[151643, 151645])
                prompt = {"prompt_token_ids": row["prompt_ids"]}
                first_ms = None
                start = perf_counter()
                engine.add_request(request_id, prompt, params)
                while engine.has_unfinished_requests():
                    for item in engine.step():
                        if first_ms is None and item.outputs[0].token_ids:
                            first_ms = 1000 * (perf_counter() - start)
                        if item.finished:
                            if first_ms is None:
                                raise RuntimeError(f"No output tokens for {request_id}")
                            result = {key: row[key] for key in ("task", "id", "role", "input_tokens", "input_sha256")}
                            result.update(mode="full", repeat=repeat, ttft_ms=first_ms,
                                          e2e_ms=1000*(perf_counter()-start),
                                          output=item.outputs[0].text, output_ids=list(item.outputs[0].token_ids))
                            print(json.dumps(result, ensure_ascii=False), file=out)


if __name__ == "__main__":
    main()
