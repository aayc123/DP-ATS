import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from prepare import DRAFT, MODEL, ROOT, SEED


def enable_compression(mode, trace, directory=ROOT):
    from speculative_prefill import enable_prefill_spec
    from speculative_prefill.vllm_patch.worker import token_selection
    from speculative_prefill.vllm_patch.worker.look_ahead_spec_worker import LookAheadSpecWorker

    strategy = "percentage" if mode == "topk" else "dp_chunk"
    config = dict(keep_strategy=strategy, look_ahead_cnt=8, pool_kernel_size=13,
                  keep_kwargs=dict(percentage=0.3, chunk_size=32, chunk=True,
                                   continuity_penalty=0.05, recompute_interval=0))
    path = directory / f"config-{mode}.json"
    path.write_text(json.dumps(config, indent=2))
    os.environ["SPEC_MODEL"] = str(DRAFT)
    os.environ["SPEC_CONFIG_PATH"] = str(path)
    enable_prefill_spec(str(DRAFT), str(path))
    if mode == "dp-ref":
        from reference_selection import DPChunkSelection
        def reference(scores, budget, penalty):
            return DPChunkSelection._dp_select(scores.tolist(), budget, penalty)
        token_selection._dp_select_numpy = reference

    reassemble = LookAheadSpecWorker._reassemble_execute_model_req

    def capture(self, execute_model_req, kept_indices):
        req = reassemble(self, execute_model_req, kept_indices)
        group, = req.seq_group_metadata_list
        sequence = group.seq_data[group.get_first_seq_id()]
        trace.append((group.request_id, sequence.get_prompt_len(), sequence._position_ids))
        return req

    LookAheadSpecWorker._reassemble_execute_model_req = capture
    return token_selection.collect_dp_timing


def observe_target_steps():
    from speculative_prefill.vllm_patch.data.input_builder import AugmentedModelInputForGPUBuilder
    steps = []
    compute = AugmentedModelInputForGPUBuilder._compute_lens

    def capture(builder, inter_data, seq_idx, seq_group_metadata):
        compute(builder, inter_data, seq_idx, seq_group_metadata)
        steps.append((inter_data.is_prompt, list(inter_data.input_positions[seq_idx]),
                      list(inter_data.input_tokens[seq_idx]), inter_data.context_lens[seq_idx]))

    AugmentedModelInputForGPUBuilder._compute_lens = capture
    return steps


def check_target_steps(steps, row, record):
    prefill, pos, tokens, kv = steps[0]
    assert prefill and kv == 0 and len(pos) == record["kept"]
    assert record["indices_sha256"] == hashlib.sha256(np.asarray(pos, dtype="<i4").tobytes()).hexdigest()
    assert tokens == [row["prompt_ids"][i] for i in pos]
    assert len(steps) == len(record["output_ids"])
    for i, (prefill, pos, tokens, kv) in enumerate(steps[1:]):
        assert not prefill and tokens == [record["output_ids"][i]]
        assert pos == [row["input_tokens"] + i] and kv == record["kept"] + i
    record["verified_target_decode_steps"] = len(steps) - 1
    steps.clear()


def measure(engine, row, mode, iteration, collect, trace, params, compressor=None):
    request_id = f"{row['id']}-{iteration}"
    prompt = {"prompt_token_ids": row["prompt_ids"]}
    start = perf_counter()
    prep_ms = None
    compressed_context = None
    if compressor is not None:
        ids, compressed_context = compressor(row)
        prompt = {"prompt_token_ids": ids}
        prep_ms = (perf_counter() - start) * 1000
    engine.add_request(request_id, prompt, params)
    first = None
    while True:
        outputs = engine.step()
        for out in outputs:
            assert out.request_id == request_id
            if first is None and out.outputs[0].token_ids:
                first = perf_counter()
        if outputs and outputs[-1].finished:
            break
    end = perf_counter()
    generated = outputs[-1].outputs[0]
    if compressor is not None:
        assert list(outputs[-1].prompt_token_ids) == prompt["prompt_token_ids"]
    assert first is not None and generated.finish_reason in ("stop", "length")
    kept = row["input_tokens"]
    index_hash = None
    if compressor is not None:
        kept = len(prompt["prompt_token_ids"])
        assert 0 < kept < row["input_tokens"]
    elif mode != "full":
        if len(trace) != 1:
            raise RuntimeError(f"{request_id}: missing actual compressed prefill or duplicate prefill: {len(trace)}")
        captured_id, kept, positions = trace.pop()
        assert captured_id == request_id and 0 < kept < row["input_tokens"] and kept == len(positions)
        arr = np.asarray(positions, dtype="<i4")
        assert np.all(np.diff(arr) > 0) and arr[0] >= 0 and arr[-1] < row["input_tokens"]
        index_hash = hashlib.sha256(arr.tobytes()).hexdigest()
    timings = collect()
    assert len(timings) == int(mode.startswith("dp-")), timings
    return dict(mode=mode, task=row["task"], id=row["id"], role=row["role"], repeat=iteration,
                input_sha256=row["input_sha256"], input_tokens=row["input_tokens"], kept=kept,
                indices_sha256=index_hash, dp_ms=1000*timings[0]["dp_time_s"] if timings else None,
                ttft_ms=1000*(first-start), e2e_ms=1000*(end-start), output=generated.text,
                output_ids=list(generated.token_ids), finish=generated.finish_reason,
                preprocess_ms=prep_ms, compressed_context=compressed_context)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["full", "dp-ref", "dp-fast", "topk", "sentence-rag", "llmlingua2"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--repeats", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    directory = args.data_dir.resolve()
    trace = []
    worker_compression = args.mode in ("dp-ref", "dp-fast", "topk")
    collect = enable_compression(args.mode, trace, directory) if worker_compression else (lambda: [])
    import torch
    from vllm import LLM, SamplingParams
    assert torch.cuda.device_count() == 1, "Expose just one available GPU"
    llm = LLM(model=str(MODEL), dtype="bfloat16", tensor_parallel_size=1, seed=SEED,
              enforce_eager=True, enable_chunked_prefill=False, enable_prefix_caching=False,
              max_num_seqs=1, max_model_len=16512, max_num_batched_tokens=16512,
              swap_space=0, gpu_memory_utilization=0.50, disable_async_output_proc=True)
    compressor = None
    if args.mode in ("sentence-rag", "llmlingua2"):
        from task_selection.external_baselines.compress import make_compressor
        compressor = make_compressor(args.mode, llm.get_tokenizer())
    rows = [json.loads(s) for s in (directory / "inputs.jsonl").read_text().splitlines()]
    run = [(0, r) for r in rows if r["role"] == "warmup"]
    if not args.smoke:
        tests = [r for r in rows if r["role"] == "test"]
        run.extend((1, r) for r in tests)
        if args.repeats == 2:
            run.extend((2, r) for r in reversed(tests))
    settings = {(r.get("max_new_tokens", 32), r.get("stop")) for _, r in run}
    sampling = {(limit, stop): SamplingParams(temperature=0, max_tokens=limit, stop=stop,
                                              stop_token_ids=[151643,151645]) for limit, stop in settings}
    steps = observe_target_steps() if args.smoke and worker_compression else None
    suffix = "-smoke" if args.smoke else ""
    with (directory / f"results-{args.mode}{suffix}.jsonl").open("w", buffering=1) as stream:
        for iteration, row in run:
            params = sampling[row.get("max_new_tokens", 32), row.get("stop")]
            record = measure(llm.llm_engine, row, args.mode, iteration, collect, trace, params, compressor)
            if steps is not None:
                check_target_steps(steps, row, record)
            stream.write(json.dumps(record) + "\n")
            print("MEASURE", args.mode, row["role"], row["input_tokens"], record["kept"],
                  round(record["ttft_ms"], 2), len(record["output_ids"]), flush=True)
    del llm


if __name__ == "__main__":
    main()
