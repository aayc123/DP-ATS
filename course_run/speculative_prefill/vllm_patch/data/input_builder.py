from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding
from vllm.sequence import SequenceGroupMetadata
from vllm.worker.model_runner import ModelInputForGPUBuilder
import torch # 确保导入了 torch

class AugmentedModelInputForGPUBuilder(ModelInputForGPUBuilder):
    def _compute_lens(
        self, 
        inter_data: ModelInputForGPUBuilder.InterDataForSeqGroup, 
        seq_idx: int, 
        seq_group_metadata: SequenceGroupMetadata
    ):
        seq_data = seq_group_metadata.seq_data[inter_data.seq_ids[seq_idx]]
        token_chunk_size = seq_group_metadata.token_chunk_size

        # 1. 彻底移除断言，改用 hasattr 检查
        # assert isinstance(seq_data, AugmentedSequenceData) <-- 删掉这行

        seq_len = seq_data.get_len()
        if inter_data.is_prompt:
            context_len = seq_data.get_num_computed_tokens()
            if token_chunk_size is not None:
                seq_len = min(seq_len, context_len + token_chunk_size)
        else:
            context_len = seq_data.get_num_computed_tokens()

        # 2. 计算 tokens (通用逻辑)
        tokens = seq_data.get_token_ids()[context_len:seq_len]
        inter_data.input_tokens[seq_idx].extend(tokens)

        # 3. 🔥 修复 AttributeError: 使用 hasattr 检查 _position_ids
        if hasattr(seq_data, '_position_ids') and seq_data._position_ids is not None:
            # 如果是我们补丁过的 AugmentedSequenceData，且有稀疏位置 ID
            inter_data.input_positions[seq_idx].extend(seq_data._position_ids) 
        else:
            # 如果是原生 SequenceData，或者没有自定义位置 ID，走标准顺序逻辑
            inter_data.input_positions[seq_idx].extend(range(context_len, seq_len))

        # 4. Decode 修正逻辑 (处理补丁数据)
        if not inter_data.is_prompt and hasattr(seq_data, '_context_len') and seq_data._context_len != -1:
            context_len = seq_data._context_len
            seq_len = context_len + 1

        inter_data.seq_lens[seq_idx] = seq_len
        inter_data.orig_seq_lens[seq_idx] = seq_len
        inter_data.context_lens[seq_idx] = context_len
        inter_data.query_lens[seq_idx] = seq_len - context_len

        # 5. MRoPE 兼容处理
        if hasattr(seq_data, 'mrope_position_delta') and seq_data.mrope_position_delta is not None:
            if inter_data.mrope_input_positions is None:
                inter_data.mrope_input_positions = [None] * inter_data.n_seqs
            inter_data.mrope_input_positions[seq_idx] = MRotaryEmbedding.get_next_input_positions(
                seq_data.mrope_position_delta,
                context_len,
                seq_len,
            )

    # 6. 🔥 加上你之前写的这个方法
    def _compute_slot_mapping_start_idx(
        self,
        inter_data: ModelInputForGPUBuilder.InterDataForSeqGroup,
        seq_idx: int,
        seq_group_metadata: SequenceGroupMetadata,
    ) -> int:
        seq_data = seq_group_metadata.seq_data[inter_data.seq_ids[seq_idx]]
        
        # 针对投机采样序列，KV Cache 槽位通常需要从 0 开始重新映射
        if hasattr(seq_data, 'is_speculative') and seq_data.is_speculative:
            return 0
        
        # 如果父类有此方法则调用，否则返回默认的 context_len
        if hasattr(super(), '_compute_slot_mapping_start_idx'):
            return super()._compute_slot_mapping_start_idx(inter_data, seq_idx, seq_group_metadata)
        
        return inter_data.context_lens[seq_idx]