import atexit
import os
from typing import Optional

import torch
import torch.distributed

from speculative_prefill.vllm_patch.config import init_spec_config
from speculative_prefill.vllm_patch.data import patch_data
from speculative_prefill.vllm_patch.executor import patch_executor
from speculative_prefill.vllm_patch.scheduler import patch_scheduler

def clean_up_fn():
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()

_TITLE = "==== Speculative Prefill ===="

def enable_prefill_spec(
    spec_model: str = 'meta-llama/Llama-3.2-1B-Instruct', 
    spec_config_path: Optional[str] = None
):
    print(_TITLE)
    print("Setting up environment vars...")
    os.environ.setdefault("SPEC_MODEL", spec_model)
    if spec_config_path is not None:
        os.environ.setdefault("SPEC_CONFIG_PATH", spec_config_path)

    init_spec_config()

    print("Applying speculative prefill vllm monkey patch...")
    patch_executor()
    patch_scheduler()
    patch_data()

    atexit.register(clean_up_fn)
