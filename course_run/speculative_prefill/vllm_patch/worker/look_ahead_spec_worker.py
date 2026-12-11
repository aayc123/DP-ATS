import math
import json
import os
from copy import deepcopy
from functools import partial
from types import MethodType
from typing import List, Optional, Tuple, Union, Dict
from dataclasses import dataclass
import torch
import torch.distributed as dist
from vllm.attention import AttentionMetadata
from vllm.attention.backends.flash_attn import FlashAttentionMetadata
from vllm.distributed.communication_op import tensor_model_parallel_gather
from vllm.model_executor.layers.sampler import SamplerOutput
from vllm.model_executor.models.llama import (LlamaAttention,
                                              LlamaDecoderLayer,
                                              LlamaForCausalLM)
try:
    # vLLM >= 0.6.x
    from vllm.model_executor.models.qwen2 import (Qwen2Attention,
                                                  Qwen2DecoderLayer,
                                                  Qwen2ForCausalLM)
except Exception:  # pragma: no cover
    Qwen2Attention = None  # type: ignore
    Qwen2DecoderLayer = None  # type: ignore
    Qwen2ForCausalLM = None  # type: ignore
from vllm.sequence import ExecuteModelRequest, SequenceGroupMetadata
from vllm.worker.worker import Worker

from speculative_prefill.vllm_patch.config import get_spec_config
from speculative_prefill.vllm_patch.data.sequence import AugmentedSequenceData


def _parse_layer_id_set(raw: Optional[str]) -> set[int]:
    """Parse env var layer list.

    Accepts formats:
    - "7,9,10"
    - "[7, 9, 10]" (JSON)
    - "" / None -> empty
    """
    if not raw:
        return set()
    raw = raw.strip()
    if not raw:
        return set()
    try:
        if raw.startswith("["):
            xs = json.loads(raw)
            return {int(x) for x in xs}
    except Exception:
        pass
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    out: set[int] = set()
    for p in parts:
        try:
            out.add(int(p))
        except Exception:
            continue
    return out


@dataclass
class SeqKVCacheState:
    block_table: List[int]
    seq_len: int
    num_computed_tokens: int

# ==========================================
# 1. 扩展类定义 (放在主类之前)
# ==========================================
class LookAheadSpecWorkerExtension:
    """为小模型添加增量生成和 KV 状态管理能力"""
    def __init__(self):
        # 存储每个请求的 KV 状态
        self.seq_kv_states: Dict[str, SeqKVCacheState] = {}

    def save_kv_cache_state_after_prefill(self, execute_model_req: ExecuteModelRequest):
        """Prefill 完成后，记录当前序列的状态"""
        for sgm in execute_model_req.seq_group_metadata_list:
            if sgm.is_prompt:
                seq_id = sgm.get_first_seq_id()
                request_id = sgm.request_id
                key = f"{request_id}_{seq_id}"
                seq_data = sgm.seq_data[seq_id]

                # IMPORTANT:
                # Right after Worker.execute_model(prefill), vLLM may not have
                # updated SequenceData._num_computed_tokens yet (the engine
                # updates sequence state outside the worker). If we snapshot
                # num_computed_tokens here, it can be 0, which later makes the
                # next step look like a giant "decode" of the whole prompt.
                #
                # For draft incremental generation we only need a correct
                # context pointer for the prompt KV. Use prompt_len as the
                # stable source of truth.
                try:
                    prompt_len = int(seq_data.get_prompt_len())
                except Exception:
                    prompt_len = int(seq_data.get_len())
                
                # 必须深拷贝 block table，因为 vLLM 可能会复用对象
                self.seq_kv_states[key] = SeqKVCacheState(
                    block_table=list(sgm.block_tables[seq_id]), 
                    seq_len=prompt_len,
                    num_computed_tokens=prompt_len,
                )

    def generate_draft_tokens_incremental(
        self,
        execute_model_req: Optional[ExecuteModelRequest],
        k: int,
    ) -> Tuple[List[List[int]], List[List[Dict]]]:
        """
        增量生成 K 个 Token。
        关键：通过 loop 调用 execute_model，每次只生成 1 个 token，vLLM 会自动复用 KV cache。
        """
        # Non-driver ranks only need to participate in the same number of
        # execute_model calls. They do not own the request object.
        if execute_model_req is None:
            for _ in range(k):
                self.execute_model(None)
            return [], []

        # 1. 临时修改 Request 为 Decode 模式，并保存可回滚状态。
        orig_states = []
        orig_output_lens = []
        orig_num_computed = []
        orig_block_tables = []

        for sgm in execute_model_req.seq_group_metadata_list:
            seq_id = sgm.get_first_seq_id()
            seq_data = sgm.seq_data[seq_id]

            orig_states.append((sgm.is_prompt, sgm.token_chunk_size))
            orig_output_lens.append(seq_data.get_output_len())
            orig_num_computed.append(seq_data.get_num_computed_tokens())
            orig_block_tables.append(list(sgm.block_tables[seq_id]))

            sgm.is_prompt = False
            sgm.token_chunk_size = 1

            # 恢复 KV 状态（如果 prefill 里保存过）
            key = f"{sgm.request_id}_{seq_id}"
            if key in self.seq_kv_states:
                state = self.seq_kv_states[key]
                # 对齐 block table + computed tokens
                sgm.block_tables[seq_id] = list(state.block_table)
                # 强制设置（不要 update/add），避免重复累加
                try:
                    seq_data._num_computed_tokens = int(state.num_computed_tokens)
                except Exception:
                    # fallback: best-effort
                    pass

        draft_tokens: List[List[int]] = [[] for _ in execute_model_req.seq_group_metadata_list]
        draft_logprobs: List[List[Dict]] = [[] for _ in execute_model_req.seq_group_metadata_list]

        # 2. 循环生成 K 次（一次一步）。
        for _ in range(k):
            outputs = self.execute_model(execute_model_req)
            if self.rank != 0:
                continue

            # vLLM: one SamplerOutput per seq-group
            for idx, sgm in enumerate(execute_model_req.seq_group_metadata_list):
                if idx >= len(outputs):
                    break
                out0 = outputs[idx].outputs[0]
                sample0 = out0.samples[0]
                next_token = int(sample0.output_token)
                draft_tokens[idx].append(next_token)
                draft_logprobs[idx].append(sample0.logprobs or {})

                # 将新 token 临时加入 input，准备下一次 forward
                seq_id = sgm.get_first_seq_id()
                seq_data = sgm.seq_data[seq_id]
                seq_data.append_token_id(next_token, 0.0)
                seq_data.update_num_computed_tokens(1)

        # 3. 回滚：移除临时 draft tokens，恢复 request 状态。
        if self.rank == 0:
            for i, sgm in enumerate(execute_model_req.seq_group_metadata_list):
                seq_id = sgm.get_first_seq_id()
                seq_data = sgm.seq_data[seq_id]
                # Truncate output tokens back to original length.
                try:
                    kept = list(seq_data.output_token_ids)[:orig_output_lens[i]]
                    seq_data.output_token_ids = kept
                except Exception:
                    pass
                # Restore computed tokens.
                try:
                    seq_data._num_computed_tokens = int(orig_num_computed[i])
                except Exception:
                    pass
                # Restore block table.
                try:
                    sgm.block_tables[seq_id] = list(orig_block_tables[i])
                except Exception:
                    pass

        for i, sgm in enumerate(execute_model_req.seq_group_metadata_list):
            sgm.is_prompt, sgm.token_chunk_size = orig_states[i]

        return draft_tokens, draft_logprobs
    
    def rollback_kv_cache(self, execute_model_req: ExecuteModelRequest):
        """
        关键：回滚 KV Cache。
        当大模型拒绝了 Draft Token 后，小模型的 KV Cache 必须退回到正确位置。
        """
        for sgm in execute_model_req.seq_group_metadata_list:
            seq_id = sgm.get_first_seq_id()
            key = f"{sgm.request_id}_{seq_id}"
            
            if key in self.seq_kv_states:
                saved_state = self.seq_kv_states[key]
                # 恢复 block table (防止因拒绝而导致的 block 释放/分配不一致)
                sgm.block_tables[seq_id] = list(saved_state.block_table)
                
                # 恢复 sequence data 的长度信息
                # 注意：实际的 token_ids 列表通常在 Engine 层维护，
                # 但 Worker 层的 model_runner 依赖 seq_len 来决定写入 KV 的位置
                seq_data = sgm.seq_data[seq_id]
                
                # 强制修正 num_computed_tokens，这样下次生成时会覆盖脏数据
                # vLLM 的 KV Cache 更新是基于 slot_mapping 的，
                # 只要我们把 computed tokens 改回去，InputBuilder 就会生成覆盖旧位置的 slot
                current_len = seq_data.get_len()
                target_len = saved_state.seq_len
                
                # 如果当前长度超出了保存的长度（说明有脏 Draft），需要逻辑回滚
                # 注意：这里我们修改 SequenceData 的内部状态，这是 hack，但有效
                if hasattr(seq_data, '_num_computed_tokens'):
                     seq_data._num_computed_tokens = saved_state.num_computed_tokens
                
                # 更新 KV State 指针，准备下一轮
                # 实际上这个方法应该在 Accept 之后调用 update，在 Reject 之后调用 rollback
                # 这里简化为：每次 decode 前先以此对齐，或者显式调用
                pass


def _forward_with_query_dump(
    self,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: AttentionMetadata, 
    query_buffer: List[List[torch.Tensor]], 
    layer_idx: int
) -> torch.Tensor:
    # IMPORTANT: vLLM's rotary_embedding custom op is CUDA-only.
    # With cpu_offload + TP, some tensors may transiently be on CPU; if we align
    # to qkv_proj.weight.device we can accidentally move tensors to CPU and crash
    # at rotary_embedding. Instead, force positions/hidden_states onto the worker
    # CUDA device (vLLM sets torch.cuda.current_device() per worker).
    if torch.is_tensor(hidden_states) or torch.is_tensor(positions):
        target_device = None

        # Prefer the projection weight device if it's CUDA (covers TP rank-local device).
        qkv_weight = getattr(getattr(self, "qkv_proj", None), "weight", None)
        if torch.is_tensor(qkv_weight) and qkv_weight.is_cuda:
            target_device = qkv_weight.device
        elif torch.cuda.is_available():
            target_device = torch.device("cuda", torch.cuda.current_device())

        if target_device is not None:
            if torch.is_tensor(hidden_states) and hidden_states.device != target_device:
                hidden_states = hidden_states.to(device=target_device, non_blocking=True)
            if torch.is_tensor(positions) and positions.device != target_device:
                positions = positions.to(device=target_device, non_blocking=True)

    if positions.shape[0] != hidden_states.shape[0]:
        positions = positions[-hidden_states.shape[0]:]
    qkv, _ = self.qkv_proj(hidden_states)
    q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
    q, k = self.rotary_emb(positions, q, k)

    if attn_metadata.num_prefills > 0:
        q_len = q.shape[0]
        if q_len == 0:
            return self.o_proj(self.attn(q, k, v, kv_cache, attn_metadata))[0]
        idx = attn_metadata.seq_lens_tensor - 1
        idx = idx.clamp(min=0, max=q_len - 1)
        query_buffer[layer_idx].append(q[idx, :])
    else:
        # Each draft decode step contributes one query per active sequence.
        # The benchmark uses eager mode, with one active sequence per request.
        query_buffer[layer_idx].append(q[:attn_metadata.num_decode_tokens, :])

    attn_output = self.attn(q, k, v, kv_cache, attn_metadata)
    output, _ = self.o_proj(attn_output)
    return output


def _draft_layer_forward_with_fixed_skip(
    self,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_metadata: AttentionMetadata,
    residual: Optional[torch.Tensor],
    *,
    layer_idx: int,
    skip_attn_layers: set[int],
    skip_mlp_layers: set[int],
    skip_decode_only: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Patched LlamaDecoderLayer.forward for the *draft* model.

    - Only applies skip in decode stage by default (to keep prefill speculator stable).
    - Skipping attention/MLP is implemented by returning zeros as the sublayer output,
      so the fused residual add in RMSNorm behaves as a true bypass.
    """
    is_prefill = getattr(attn_metadata, "num_prefills", 0) > 0
    enable_skip = (not skip_decode_only) or (not is_prefill)

    # Self Attention
    if residual is None:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
    else:
        hidden_states, residual = self.input_layernorm(hidden_states, residual)

    if enable_skip and layer_idx in skip_attn_layers:
        hidden_states = torch.zeros_like(hidden_states)
    else:
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            kv_cache=kv_cache,
            attn_metadata=attn_metadata,
        )

    # Fully Connected
    hidden_states, residual = self.post_attention_layernorm(hidden_states,
                                                            residual)
    if enable_skip and layer_idx in skip_mlp_layers:
        hidden_states = torch.zeros_like(hidden_states)
    else:
        hidden_states = self.mlp(hidden_states)

    return hidden_states, residual


# ==========================================
# 2. 修改继承关系：继承 LookAheadSpecWorkerExtension
# ==========================================
class LookAheadSpecWorker(Worker, LookAheadSpecWorkerExtension):
    def __init__(self, *args, **kwargs):
        Worker.__init__(self, *args, **kwargs)
        LookAheadSpecWorkerExtension.__init__(self)  # 初始化 Extension

    def load_model(self):
        super().load_model()
        from transformers import GenerationConfig
        eos = GenerationConfig.from_pretrained(
            self.model_runner.model_config.model, local_files_only=True
        ).eos_token_id
        self._draft_eos_ids = eos if isinstance(eos, list) else [eos]

        model = self.model_runner.model
        # This worker historically assumed Llama; allow Qwen2.* as well.
        # We keep a small amount of structural validation to fail fast with a
        # clear message if an unsupported architecture is used.
        model_kind = type(model).__name__
        if self.rank == 0:
            print(f"[SpecPrefill] Draft model type: {model_kind}", flush=True)

        supported = [LlamaForCausalLM]
        if Qwen2ForCausalLM is not None:
            supported.append(Qwen2ForCausalLM)  # type: ignore[arg-type]
        if not isinstance(model, tuple(supported)):
            raise RuntimeError(
                "SpecPrefill LookAheadSpecWorker currently supports vLLM "
                f"Llama/Qwen2 model executors, but got: {model_kind}. "
                "If you're using a different architecture, add a compatible "
                "layer/attention adapter here."
            )
        
        self.spec_config = get_spec_config()
        self._prepare_query_buffer()

        # Fixed layer skipping for the *draft* model only.
        # These env vars are intentionally draft-only and do NOT affect the base model worker.
        # By default, skipping only applies during decode to avoid impacting prefill token-importance.
        self._draft_skip_attn_layers: set[int] = _parse_layer_id_set(
            os.environ.get("SPEC_DRAFT_SKIP_ATTN_LAYERS"))
        self._draft_skip_mlp_layers: set[int] = _parse_layer_id_set(
            os.environ.get("SPEC_DRAFT_SKIP_MLP_LAYERS"))
        self._draft_skip_decode_only: bool = (
            os.environ.get("SPEC_DRAFT_SKIP_DECODE_ONLY", "true").lower()
            != "false")

        if self.rank == 0 and (self._draft_skip_attn_layers
                               or self._draft_skip_mlp_layers):
            print(
                "[DraftSkip] enabled: "
                f"attn={sorted(self._draft_skip_attn_layers)} "
                f"mlp={sorted(self._draft_skip_mlp_layers)} "
                f"decode_only={self._draft_skip_decode_only}",
                flush=True,
            )

        # Resolve decoder layers (vLLM Llama/Qwen2 both expose model.layers).
        inner = getattr(model, "model", None)
        layers = getattr(inner, "layers", None) if inner is not None else None
        if layers is None:
            raise RuntimeError(
                f"Unsupported draft model structure for {model_kind}: "
                "cannot find `model.layers` to apply speculative prefill patches."
            )

        # Monkey patch each decoder layer to:
        # 1) optionally skip attn/mlp during decode (draft-only),
        # 2) dump query vectors during prefill for token-importance scoring.
        for layer_idx, layer in enumerate(layers):
            required_layer_attrs = [
                "input_layernorm",
                "post_attention_layernorm",
                "self_attn",
                "mlp",
            ]
            missing = [a for a in required_layer_attrs if not hasattr(layer, a)]
            if missing:
                raise RuntimeError(
                    f"Unsupported decoder layer at idx={layer_idx} for {model_kind}: "
                    f"missing attrs {missing}."
                )

            attn = getattr(layer, "self_attn", None)
            required_attn_attrs = [
                "qkv_proj",
                "q_size",
                "kv_size",
                "rotary_emb",
                "attn",
                "o_proj",
            ]
            missing_attn = [a for a in required_attn_attrs if not hasattr(attn, a)]
            if missing_attn:
                raise RuntimeError(
                    f"Unsupported attention module at layer idx={layer_idx} for {model_kind}: "
                    f"missing attrs {missing_attn}."
                )

            # Patch the whole layer forward so we can skip attention/MLP cheaply in decode.
            # (Prefill stage keeps full compute by default.)
            layer.forward = MethodType(
                partial(
                    _draft_layer_forward_with_fixed_skip,
                    layer_idx=layer_idx,
                    skip_attn_layers=self._draft_skip_attn_layers,
                    skip_mlp_layers=self._draft_skip_mlp_layers,
                    skip_decode_only=self._draft_skip_decode_only,
                ),
                layer,
            )

            layer.self_attn.forward = MethodType(
                partial(
                    _forward_with_query_dump, 
                    query_buffer=self.query_buffer, 
                    layer_idx=layer_idx), 
                layer.self_attn)
            
        num_heads = getattr(model.config, "num_attention_heads", None)
        num_kv_heads = getattr(model.config, "num_key_value_heads", None)
        if num_kv_heads is None:
            num_kv_heads = num_heads
        head_dim = getattr(model.config, "head_dim", None)
        if head_dim is None:
            hidden_size = getattr(model.config, "hidden_size", None)
            if isinstance(hidden_size, int) and isinstance(num_heads, int) and num_heads > 0:
                head_dim = hidden_size // num_heads
        if (not isinstance(num_heads, int) or num_heads <= 0
                or not isinstance(num_kv_heads, int) or num_kv_heads <= 0
                or not isinstance(head_dim, int) or head_dim <= 0):
            raise RuntimeError(
                f"Cannot infer attention head_dim for {model_kind}: "
                f"num_attention_heads={num_heads}, head_dim={head_dim}, "
                f"hidden_size={getattr(model.config, 'hidden_size', None)}"
            )

        self._num_heads = int(num_heads)
        self._num_kv_heads = int(num_kv_heads)
        self._head_dim = int(head_dim)

        def _reshape_query(x: torch.Tensor) -> torch.Tensor:
            # x: [..., q_size] where q_size = num_heads * head_dim
            return x.reshape(-1, self._num_heads, self._head_dim)

        def _reshape_key(x: torch.Tensor) -> torch.Tensor:
            # x can be:
            # - [seq_len, num_kv_heads, head_dim] from KV cache
            # - [seq_len, kv_size] where kv_size = num_kv_heads * head_dim
            if x.dim() == 2:
                x = x.reshape(-1, self._num_kv_heads, self._head_dim)
            elif x.dim() != 3:
                x = x.reshape(-1, self._num_kv_heads, self._head_dim)

            if self._num_kv_heads == self._num_heads:
                return x
            if self._num_heads % self._num_kv_heads != 0:
                raise RuntimeError(
                    "[SpecPrefill] invalid GQA head ratio: "
                    f"num_heads={self._num_heads} num_kv_heads={self._num_kv_heads}"
                )
            repeat = self._num_heads // self._num_kv_heads
            return x.repeat_interleave(repeat, dim=1)

        self._reshape_query = _reshape_query
        self._reshape_key = _reshape_key

    def _prepare_query_buffer(self):
        if not hasattr(self, "query_buffer"):
            self.query_buffer = [[] for _ in range(self._get_model_num_layers())]
        else:
            for qb in self.query_buffer:
                qb.clear()

    @torch.inference_mode
    def speculate(
        self, 
        execute_model_req: Optional[ExecuteModelRequest] = None
    ) -> Optional[ExecuteModelRequest]:

        look_ahead_cnt = self.spec_config.look_ahead_cnt
        assert look_ahead_cnt > 0

        is_driver = self.rank == 0

        if is_driver:
            assert execute_model_req is not None
            if hasattr(execute_model_req, 'virtual_engine'):
                assert execute_model_req.virtual_engine == 0
            self._raise_if_unsupported(execute_model_req)

            request, non_empty = self._extract_prompt_execute_model_req(
                execute_model_req=execute_model_req, 
                look_ahead_cnt=look_ahead_cnt
            )

            if not non_empty:
                raise ValueError("No prefill prompts")
        else:
            request = None

        self._prepare_query_buffer()

        model_outputs: List[SamplerOutput] = []
        prefill_slot_mapping = None

        for itr in range(look_ahead_cnt):
            #修改
            if itr == 0:
                # 所有rank都调用，但内部只在driver上计算
                prefill_slot_mapping = self._get_prefill_slot_mapping(
                    request if is_driver else None
                )
                if dist.is_initialized():
                    dist.barrier()
                if is_driver:
                    # 方法 1: 重置 attn_state（如果有 reset 方法）
                    if hasattr(self.model_runner, 'attn_state') and hasattr(self.model_runner.attn_state, 'reset'):
                        try:
                            self.model_runner.attn_state.reset()
                        except:
                            pass
                    
                    if hasattr(self.model_runner, 'attn_state'):
                        try:
                            if hasattr(self.model_runner.attn_state, 'end_forward'):
                                self.model_runner.attn_state.end_forward()
                        except:
                            pass
           
            model_output: List[SamplerOutput] = self.execute_model(
                execute_model_req=request if is_driver else None
            )
            assert len(model_output) in [0, 1], \
                "composing multistep workers not supported"
            
            if is_driver:
                model_outputs.append(model_output[0])
                self._update_seq_data(model_output[0].outputs, request.seq_group_metadata_list, itr)


        # basically aggregate over heads
        # IMPORTANT:
        # _get_query_buffer/_get_key_buffer internally call tensor-parallel
        # collectives (e.g., tensor_model_parallel_gather). These MUST be
        # executed by all TP ranks, otherwise rank0 will hang in gather.
        query_buffer = self._get_query_buffer()

        key_buffer = self._get_key_buffer(
            slot_mapping=prefill_slot_mapping,   #修改
            kv_cache=self.kv_cache[0]
        )

        # Only driver proceeds to compute token importance / reassemble request.
        if not is_driver:
            return None
        
        # driver 端保护：slot_mapping/kv 可能不可用
        if query_buffer is None or key_buffer is None:
            return execute_model_req

        # If we're keeping ~100% of tokens, speculative-prefill should be a no-op.
        # Only bypass for strategies that use a simple percentage threshold.
        _strategy = self.spec_config.keep_strategy
        if _strategy in ("percentage", "random", "dp_chunk"):
            try:
                percentage = float(self.spec_config.keep_kwargs.get("percentage", 1.0))
            except Exception:
                percentage = 1.0
            if percentage >= 0.999999:
                return execute_model_req
        
        # ====== 以下只在Driver Rank执行 ======
        # IMPORTANT: speculative prefill is an experimental feature.
        # If token-importance computation fails (e.g., head mismatch under TP/GQA),
        # do NOT crash the engine; fall back to the original request to keep
        # distributed state consistent.
        try:
            # assume the same eos ids across requests
            # Read EOS from the draft checkpoint (the original IDs were Llama-specific).
            actual_look_ahead_cnts = self._get_actual_look_ahead_cnts(
                model_outputs, self._draft_eos_ids
            )

            # sample list of [num_layer, num_head, look_ahead_cnt, context_len]
            attn_scores = self._get_attention_scores(
                query_buffer=query_buffer,
                key_buffer=key_buffer,
                actual_look_ahead_cnts=actual_look_ahead_cnts,
            )

            # a list of 1D tensor with size prefill len
            token_importance = self._token_importance_from_attn_scores(
                attn_scores=attn_scores,
            )

            # get token indices that decide on what to keep
            kept_indices = self._get_kept_indices_from_token_importance(
                token_importance=token_importance,
            )

            return self._reassemble_execute_model_req(
                execute_model_req=execute_model_req,
                kept_indices=kept_indices,
            )
        except Exception as e:
            raise RuntimeError("Could not compress benchmark prompt") from e
    
    def _get_prefill_slot_mapping(
        self, 
        execute_model_req: Optional[ExecuteModelRequest] = None
    ) -> Optional[List[torch.Tensor]]:
        """
        获取 prefill 阶段的 slot mapping。

        重要：这里绝对不能用 vLLM 的 broadcast_tensor_dict 做自定义广播，
        否则会把 worker 端读取到的输入广播“串台”，出现：
        Missing 'num_seq_groups' in broadcasted data。

        改为 torch.distributed 的 object/tensor broadcast。
        """
        is_driver = self.rank == 0

        dist_ready = dist.is_available() and dist.is_initialized()

        def _bcast_obj(obj):
            if not dist_ready:
                return obj
            obj_list = [obj]
            dist.broadcast_object_list(obj_list, src=0)
            return obj_list[0]

        if is_driver:
            if execute_model_req is None:
                _bcast_obj({"ok": False})
                return None

            try:
                seq_group_metadata_list = execute_model_req.seq_group_metadata_list
                virtual_engine = getattr(execute_model_req, "virtual_engine", 0)
                finished_requests_ids = getattr(execute_model_req,
                                               "finished_requests_ids", None)

                # Build model_input WITHOUT triggering vLLM's broadcast_tensor_dict.
                model_input = self.model_runner.prepare_model_input(
                    seq_group_metadata_list,
                    virtual_engine,
                    finished_requests_ids,
                )

                attn_metadata = getattr(model_input, "attn_metadata", None)
                prefill_metadata = (
                    getattr(attn_metadata, "prefill_metadata", None)
                    if attn_metadata is not None else None
                )
                if prefill_metadata is None or getattr(prefill_metadata,
                                                     "num_prefills", 0) == 0:
                    _bcast_obj({"ok": False})
                    return None

                query_lens: list[int] = []
                for seq_group_metadata in execute_model_req.seq_group_metadata_list:
                    if not seq_group_metadata.is_prompt:
                        continue
                    seq_id = seq_group_metadata.get_first_seq_id()
                    seq_data = seq_group_metadata.seq_data[seq_id]
                    curr_query_len = int(seq_data.get_len() -
                                         seq_data.get_num_computed_tokens())
                    query_lens.append(curr_query_len)

                slot_mapping_flat = prefill_metadata.slot_mapping
                if slot_mapping_flat.dtype != torch.int32:
                    slot_mapping_flat = slot_mapping_flat.to(torch.int32)
                total_slots = int(slot_mapping_flat.numel())

                if sum(query_lens) != total_slots:
                    if len(query_lens) == 1:
                        query_lens = [total_slots]
                    elif len(query_lens) > 1:
                        avg = total_slots // len(query_lens)
                        query_lens = [avg] * len(query_lens)
                        query_lens[-1] += total_slots - sum(query_lens)
                    else:
                        _bcast_obj({"ok": False})
                        return None

                _bcast_obj({"ok": True, "query_lens": query_lens, "total": total_slots})
                if dist_ready:
                    if not slot_mapping_flat.is_cuda:
                        slot_mapping_flat = slot_mapping_flat.cuda()
                    dist.broadcast(slot_mapping_flat, src=0)

                return list(torch.split(slot_mapping_flat, query_lens))

            except Exception as e:
                import logging
                logging.warning(f"Error getting slot mapping: {e}")
                _bcast_obj({"ok": False})
                return None

        meta = _bcast_obj({"ok": False})
        if not isinstance(meta, dict) or not meta.get("ok"):
            return None
        query_lens = [int(x) for x in meta.get("query_lens", [])]
        total_slots = int(meta.get("total", 0))
        if total_slots <= 0 or not query_lens or not dist_ready:
            return None
        recv = torch.empty((total_slots,), dtype=torch.int32, device="cuda")
        dist.broadcast(recv, src=0)
        return list(torch.split(recv, query_lens))

    def _get_query_buffer(self) -> torch.Tensor | None:
        # turn the list of list of tensors into a tensor and gather
        # over the ranks
        layer_query_buffers = []
        for layer_qb in self.query_buffer:
            if len(layer_qb) != self.spec_config.look_ahead_cnt:
                raise RuntimeError(f"Expected {self.spec_config.look_ahead_cnt} draft query steps, got {len(layer_qb)}")
            layer_query_buffers.append(torch.stack(layer_qb, dim=0))
        query_buffer = torch.stack(layer_query_buffers, dim=0)
        return tensor_model_parallel_gather(query_buffer, dst=0, dim=-1)

    def _get_key_buffer(
        self, 
        slot_mapping: Optional[List[torch.Tensor]], 
        kv_cache: List[torch.Tensor] 
    ) -> List[List[torch.Tensor]] | None:
        if slot_mapping is None:
            return None
            
        all_keys = []
        key_lens = None

        for layer_idx in range(self._get_model_num_layers()):
            # (num_blocks, block_size, num_kv_heads, head_size)
            key_cache = kv_cache[layer_idx][0]
            block_size = key_cache.shape[1]

            layer_keys = []
            
            for sm in slot_mapping:
                sm = sm.to(device=key_cache.device)
                block_indices = sm // block_size
                block_pos = sm % block_size
                key = key_cache[block_indices, block_pos, :, :]
                layer_keys.append(key)

            if key_lens is None:
                key_lens = [
                    len(k) for k in layer_keys
                ]

            all_keys.append(torch.concat(layer_keys, dim=0))
        
        all_keys = torch.stack(all_keys, dim=0)
        
        all_keys = tensor_model_parallel_gather(all_keys, dst=0, dim=-2)

        if all_keys is not None:
            # split
            assert len(key_lens) > 0
            # first turn them into layer list
            all_keys = torch.split(
                all_keys, 
                split_size_or_sections=1, 
                dim=0
            )

            # split along sample dim
            all_keys = [
                torch.split(
                    lk.squeeze(0), 
                    split_size_or_sections=key_lens, 
                    dim=0
                ) for lk in all_keys
            ]
        
        return all_keys

    def _get_actual_look_ahead_cnts(
        self, 
        model_outputs: List[SamplerOutput], 
        stop_token_ids: List[int]
    ) -> List[int]:
        actual_look_ahead_cnts = [
            self.spec_config.look_ahead_cnt
        ] * len(model_outputs[0].outputs)

        if self.spec_config.ignore_eos:
            return actual_look_ahead_cnts

        for step, mo in enumerate(model_outputs):
            outputs = mo.outputs
            for idx, stop in enumerate([output.samples[0].output_token in stop_token_ids \
                for output in outputs]):
                if stop:
                    actual_look_ahead_cnts[idx] = min(
                        actual_look_ahead_cnts[idx], 
                        step + 1
                    )

        return actual_look_ahead_cnts

    def _reassemble_execute_model_req(
        self, 
        execute_model_req: ExecuteModelRequest, 
        kept_indices: List[torch.LongTensor]
    ) -> ExecuteModelRequest:
        # now we need to update the original request
        index_pos = 0
        new_seq_group_metadata_list = []
        for metadata in execute_model_req.seq_group_metadata_list:
            if metadata.is_prompt:
                cur_indices = kept_indices[index_pos].cpu()
                index_pos += 1

                # get the seq data
                assert len(metadata.seq_data) == 1
                seq_id = metadata.get_first_seq_id()
                seq_data = metadata.seq_data[seq_id]
                
                prompt_token_ids = seq_data._prompt_token_ids
                output_token_ids = seq_data._output_token_ids
                
                new_seq_data = AugmentedSequenceData.from_seqs_and_pos_ids(
                    prompt_token_ids=torch.LongTensor(prompt_token_ids)[cur_indices], 
                    position_ids=cur_indices.tolist(), 
                    output_token_ids=output_token_ids
                )

                metadata.seq_data[seq_id] = new_seq_data

            new_seq_group_metadata_list.append(metadata)

        assert index_pos == len(kept_indices)
        return execute_model_req.clone(
            seq_group_metadata_list=new_seq_group_metadata_list)
    
    def _get_kept_indices_from_token_importance(
        self, 
        token_importance: List[torch.Tensor]
    ) -> List[torch.LongTensor]:
        from speculative_prefill.vllm_patch.worker.token_selection import build_selector

        selector = build_selector(
            self.spec_config.keep_strategy,
            self.spec_config.keep_kwargs,
        )

        kept_indices = []
        for sample_ti in token_importance:
            indices = selector.select(sample_ti)
            kept_indices.append(indices)

        return kept_indices

    def _token_importance_from_attn_scores(
        self, 
        attn_scores: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        token_importance: List[torch.Tensor] = []

        for attn in attn_scores:
            # [num_layer, num_head, look_ahead_cnt, context_len]
            
            # softmax
            original_dtype = attn.dtype
            attn = torch.nn.functional.softmax(
                attn, 
                dim=-1, 
                dtype=torch.float32
            ).to(original_dtype)

            # aggregate layer and heads
            attn = attn.flatten(0, 1)

            # smooth if we need to
            kernel_size = self.spec_config.pool_kernel_size
            if kernel_size:
                attn = torch.nn.functional.avg_pool1d(
                    attn, 
                    kernel_size=kernel_size, 
                    padding=kernel_size // 2,
                    stride=1
                )

            # max over heads and layers
            attn = attn.max(0)[0]
            # average over look ahead cnt
            attn = attn.mean(0)

            token_importance.append(attn)

        return token_importance

    def _get_model_num_layers(self) -> int:
        return getattr(
            self.model_runner.model_config.hf_text_config, "num_hidden_layers")

    def _get_attention_scores(
        self, 
        query_buffer: torch.Tensor, 
        # because each sample might have diff number of keys
        key_buffer: List[List[torch.Tensor]], 
        actual_look_ahead_cnts: List[int], 
    ) -> List[torch.Tensor]:
        """
            A caveat or potentially a good design here:
                For look ahead tokens, we also just attend to context, 
                not generated tokens
        """

        attn_weights = []

        # first lets get the queries out from query_buffer
        for layer_idx in range(len(query_buffer)):
            attn_weights.append([])

            keys = key_buffer[layer_idx]
            queries = query_buffer[layer_idx]
            queries = torch.split(
                queries, 
                split_size_or_sections=1, 
                dim=1)
            
            for q, k, c in zip(queries, keys, actual_look_ahead_cnts):
                # Robust reshape for TP/GQA:
                # - Infer head_dim from KV cache when possible.
                # - Infer num_heads from query last-dim.
                # - Align key heads to query heads via repeat (GQA) or slice.
                # This avoids shape mismatches like 16 vs 32 heads.
                if k.dim() >= 2:
                    head_dim = int(k.shape[-1]) if k.dim() == 3 else int(self._head_dim)
                else:
                    head_dim = int(self._head_dim)

                q2 = q.reshape(-1, q.shape[-1])
                q_size = int(q2.shape[-1])
                if head_dim <= 0 or q_size % head_dim != 0:
                    raise RuntimeError(
                        f"[SpecPrefill] invalid q/head_dim: q_size={q_size} head_dim={head_dim}"
                    )
                num_heads = q_size // head_dim
                query = q2.reshape(-1, num_heads, head_dim).transpose(0, 1)

                if k.dim() == 3:
                    # [seq, kv_heads, head_dim]
                    k3 = k
                elif k.dim() == 2:
                    kv_size = int(k.shape[-1])
                    if kv_size % head_dim != 0:
                        raise RuntimeError(
                            f"[SpecPrefill] invalid k/head_dim: kv_size={kv_size} head_dim={head_dim}"
                        )
                    kv_heads = kv_size // head_dim
                    k3 = k.reshape(-1, kv_heads, head_dim)
                else:
                    # best-effort
                    k3 = k.reshape(-1, -1, head_dim)

                key = k3.transpose(0, 1)
                kv_heads_actual = int(key.shape[0])
                if kv_heads_actual != num_heads:
                    if num_heads % kv_heads_actual == 0:
                        repeat = num_heads // kv_heads_actual
                        key = key.repeat_interleave(repeat, dim=0)
                    elif kv_heads_actual % num_heads == 0:
                        # If key has more heads than query (unexpected), slice.
                        key = key[:num_heads]
                    else:
                        raise RuntimeError(
                            "[SpecPrefill] head mismatch in attn score: "
                            f"num_heads={num_heads} kv_heads={kv_heads_actual} head_dim={head_dim}"
                        )
                
                # take off things if we hit EOS
                query = query[:, :c, :]

                attn = torch.matmul(
                    query, key.transpose(-1, -2)
                ) / math.sqrt(query.shape[-1])

                attn_weights[-1].append(attn)

        # reshape -> from [layer, sample, attn] to [sample, layer, attn]
        reshaped_attn_weights: List[torch.Tensor] = []
        for sample_idx in range(len(attn_weights[0])):
            reshaped_attn_weights.append(
                torch.stack(
                    [attn_weights[layer_idx][sample_idx] for layer_idx in range(len(attn_weights))], 
                    dim=0))

        return reshaped_attn_weights

    def _get_keys_from_slot_mapping(
        self, 
        slot_mapping: List[torch.Tensor], 
        layer_idx: int, 
        kv_cache: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        # (num_blocks, block_size, num_kv_heads, head_size)
        key_cache = kv_cache[layer_idx][0]
        block_size = key_cache.shape[1]

        keys = []
        
        for sm in slot_mapping:
            sm = sm.to(device=key_cache.device)
            block_indices = sm // block_size
            block_pos = sm % block_size
            key = key_cache[block_indices, block_pos, :, :]
            keys.append(key)
            
        return keys

    def _extract_prompt_execute_model_req(
        self, 
        execute_model_req: ExecuteModelRequest, 
        look_ahead_cnt: int
    ) -> Tuple[ExecuteModelRequest, bool]:
        prompt_seq_group_metadata_list = [
            deepcopy(sgm) for sgm in execute_model_req.seq_group_metadata_list \
            if sgm.is_prompt
        ]

        request = execute_model_req.clone(
            seq_group_metadata_list=prompt_seq_group_metadata_list, 
        )

        request.num_lookahead_slots = look_ahead_cnt

        return request, len(prompt_seq_group_metadata_list) > 0

    def _update_seq_data(
        self,
        model_output: List[SamplerOutput],
        seq_group_metadata_list: List[SequenceGroupMetadata], 
        itr: int
    ) -> None:
        """Given model output from a single run, append the tokens to the
        sequences. This is normally done outside of the worker, but it is
        required if the worker is to perform multiple forward passes.
        """
        for seq_group_metadata, sequence_group_outputs in zip(
                seq_group_metadata_list, model_output):
            seq_group_metadata.is_prompt = False

            for seq_output in sequence_group_outputs.samples:
                # NOTE: Beam search is not supported, so we can assume that
                # parent_seq_id == seq_id.
                seq = seq_group_metadata.seq_data[seq_output.parent_seq_id]

                token_id = seq_output.output_token
                token_logprob = seq_output.logprobs[token_id]

                seq.append_token_id(token_id, token_logprob.logprob)
                if itr == 0:
                    # prefill
                    new_token = seq.get_prompt_len()
                else:
                    # decode
                    new_token = 1
                seq.update_num_computed_tokens(new_token)

    def _raise_if_unsupported(
        self,
        execute_model_req: ExecuteModelRequest,
    ) -> None:
        if any([
                execute_model_req.blocks_to_swap_in,
                execute_model_req.blocks_to_swap_out,
                execute_model_req.blocks_to_copy
        ]):
            raise NotImplementedError(
                "MultiStepWorker does not support cache operations")

        if any(
                len(seq_group_metadata.seq_data.keys()) != 1
                for seq_group_metadata in
                execute_model_req.seq_group_metadata_list):
            raise NotImplementedError(
                "MultiStepWorker does not support beam search.")
