# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Bounded CPU workers and a tiny model for distributed loader tests."""

import time
from collections.abc import Callable

import torch.multiprocessing as mp
from transformers import LlamaConfig


def run_ranks(worker: Callable[..., None], args: tuple[object, ...], *, ranks: int = 2, timeout: int = 90) -> None:
    """Join every worker or terminate the whole group after a failure/timeout."""
    context = mp.spawn(worker, args=args, nprocs=ranks, join=False)
    try:
        deadline = time.monotonic() + timeout
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{ranks}-rank Zephon integration exceeded {timeout} seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)


def tiny_llama_config() -> LlamaConfig:
    """Two decoder layers allow real TP and two-stage PP tests on the CPU."""
    return LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        attn_implementation="sdpa",
        use_cache=False,
    )
