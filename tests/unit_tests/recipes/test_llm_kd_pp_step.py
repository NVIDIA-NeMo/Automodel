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


"""A KD pipeline rank without the last student stage buffers its zero loss without a stream sync."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from nemo_automodel.recipes.llm import kd as llm_kd


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU"))],
)
def test_non_last_pp_stage_buffers_zero_loss_without_stream_sync(device: str) -> None:
    """The zero loss of a rank without the last stage is made on the device after the student schedule.

    A zero built from a host scalar (``torch.tensor(0.0, device=...)``) is copied from pageable memory, which
    synchronizes the stream: the host then waits for the whole backward of the step. On CUDA,
    ``set_sync_debug_mode("error")`` turns such a synchronization into an error.
    """
    calls = []

    def schedule(name: str):
        def run(*args: torch.Tensor, target: torch.Tensor | None, losses: list | None, **kwargs: torch.Tensor) -> None:
            """Record the call; a rank without the last stage gets neither targets nor a loss list."""
            assert target is None and losses is None
            calls.append(name)

        return run

    stages = {"has_first_stage": True, "has_last_stage": False}
    recipe = object.__new__(llm_kd.KnowledgeDistillationRecipeForNextTokenPrediction)
    recipe.model_parts = [nn.Identity()]
    recipe.teacher_model = SimpleNamespace(_teacher_logits_capture=[None])
    recipe.device_mesh = None
    recipe.tokenizer = None
    recipe.dist_env = SimpleNamespace(device=torch.device(device))
    recipe.te_quantization = None
    recipe.pp = SimpleNamespace(
        info=SimpleNamespace(schedule=SimpleNamespace(step=schedule("student")), **stages),
        pp_batch_size=2,
        pp_microbatch_size=1,
    )
    recipe.teacher_pp = SimpleNamespace(
        info=SimpleNamespace(schedule=SimpleNamespace(eval=schedule("teacher")), **stages)
    )
    batch = {"input_ids": torch.ones(2, 5, dtype=torch.long), "labels": torch.ones(2, 5, dtype=torch.long)}
    loss_buffer: list[torch.Tensor] = []

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
    try:
        recipe._forward_backward_step_pp(0, batch, loss_buffer=loss_buffer, num_label_tokens=10, num_batches=1)
    finally:
        if device == "cuda":
            torch.cuda.set_sync_debug_mode("default")

    assert calls == ["teacher", "student"]
    (loss,) = loss_buffer
    assert loss.device.type == device and loss.shape == () and loss.dtype == torch.float32
    assert loss.item() == 0.0
