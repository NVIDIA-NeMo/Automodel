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

"""Adversarial two-rank FSDP and DDP checks for ordered image/video calls and skipped steps."""

import copy
import os
import subprocess
import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import fully_shard
from transformers.modeling_outputs import BaseModelOutputWithPooling

from nemo_automodel.components.distributed.config import DDPConfig
from nemo_automodel.components.distributed.ddp import parallelize_ddp
from nemo_automodel.components.distributed.multimodal_fsdp import (
    apply_vision,
    configure_vision_fsdp,
    register_vision_tower,
    vision_batches,
)
from nemo_automodel.components.distributed.utils import get_sync_ctx
from nemo_automodel.components.training.utils import clip_grad_norm


class _Tower(nn.Module):
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.calls = 0

    def forward(self, patches, grid_thw, return_dict):
        self.calls += 1
        return BaseModelOutputWithPooling(pooler_output=self.proj(patches))


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = _Tower()
        register_vision_tower(self.visual)
        self.text = nn.Linear(4, 4)
        self.head = nn.Linear(4, 2)

    def forward(self, inputs, counts, *, vision_batch=None):
        hidden = self.text(inputs)
        start = 0
        for slot, count in enumerate(counts):
            stop = start + count
            mask = torch.zeros(inputs.shape[0], device=inputs.device, dtype=torch.bool)
            mask[start:stop] = True
            hidden = apply_vision(
                self.visual,
                hidden,
                inputs[start:stop] if count or slot else None,
                inputs.new_ones((count, 3), dtype=torch.long),
                mask,
                is_video=bool(slot),
                vision_batch=vision_batch,
            )
            start = stop
        return self.head(hidden)


def _reference(model, x, counts):
    n = sum(counts)
    hidden = model.text(x)
    if n:
        hidden = torch.cat([model.visual.proj(x[:n]), hidden[n:]])
    return model.head(hidden)


def _check(device, mode):
    torch.manual_seed(123)
    model = _Model().to(device)
    if mode in ("frozen", "per_layer"):
        model.visual.requires_grad_(False)
    if mode == "vision_only":
        model.text.requires_grad_(False)
        model.head.requires_grad_(False)
    reference = copy.deepcopy(model)
    fully_shard(model.text)
    fully_shard(model.head)
    if mode == "per_layer":
        fully_shard(model.visual.proj, reshard_after_forward=True)
    else:
        fully_shard(model.visual, reshard_after_forward=True)
    configure_vision_fsdp(model.visual)
    fully_shard(model)
    opts = [torch.optim.AdamW(m.parameters(), lr=0.01, weight_decay=0.1) for m in (model, reference)]
    none = ((0, 0), (0, 0))
    both = ((2, 1), (0, 1))
    mixed = ((1, 0), (0, 0))
    disjoint = ((0, 2), (2, 0))
    schedule = [[none], [mixed], [none], [disjoint], [both], [mixed, none], [none, both, mixed, none], [none]]
    rank = dist.get_rank()
    for step, batches in enumerate(schedule):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        plans = vision_batches([sum(slot) for pair in batches for slot in zip(*pair)])
        for mb, counts in enumerate(batches):
            x = torch.arange(40, device=device).view(2, 5, 4).float() / 50 + (step + mb) * 0.1
            # Match MoE accumulation, which keeps full weights until the
            # last backward. The tower may finish before the text decoder.
            if mode == "trainable":
                model.set_reshard_after_backward(mb == len(batches) - 1)
            model.set_requires_gradient_sync(mb == len(batches) - 1)
            model.set_is_last_backward(mb == len(batches) - 1)
            previous = model.visual.calls
            plan = None if mode == "direct" else plans[mb]
            actual = model(x[rank], counts[rank], vision_batch=plan)
            expected = [_reference(reference, values, c) for values, c in zip(x, counts)]
            torch.testing.assert_close(actual, expected[rank])
            assert model.visual.calls - previous == sum(k > 0 for k in counts[rank])
            actual.square().mean().backward()
            loss = sum(item.square().mean() for item in expected) / 2
            if loss.requires_grad:
                loss.backward()
        for name, param in model.named_parameters():
            grad = param.grad
            target = reference.get_parameter(name).grad
            assert (grad is None) == (target is None), (mode, step, name, "missing or spurious gradient")
            if target is not None:
                torch.testing.assert_close(grad.full_tensor(), target, rtol=1e-5, atol=1e-6)
        for opt in opts:
            opt.step()
        for name, param in model.named_parameters():
            torch.testing.assert_close(param.full_tensor(), reference.get_parameter(name), rtol=1e-5, atol=2e-6)
        if rank == 0:
            print(mode, step, "OK", flush=True)


def _check_ddp(device, *, vision_only):
    """A rank with no pixels must receive its peer's gradients, including after no_sync."""
    torch.manual_seed(123)
    model = _Model().to(device)
    if vision_only:
        model.text.requires_grad_(False)
        model.head.requires_grad_(False)
    reference = copy.deepcopy(model)
    ddp = parallelize_ddp(model, DDPConfig(), device=device)
    opts = [torch.optim.AdamW(m.parameters(), lr=0.01, weight_decay=0.1) for m in (ddp, reference)]
    rank = dist.get_rank()
    text = ((0, 0), (0, 0))
    image = ((1, 0), (0, 0))
    video = ((0, 0), (0, 2))
    for step, batches in enumerate([[text], [image], [video], [image, text], [text], [video, image]]):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        for mb, counts in enumerate(batches):
            x = torch.arange(40, device=device).view(2, 5, 4).float() / 50 + (step + mb) * 0.1
            expected = [_reference(reference, values, c) for values, c in zip(x, counts)]
            previous = model.visual.calls
            with get_sync_ctx(ddp, mb == len(batches) - 1, defer_fsdp_grad_sync=True):
                actual = ddp(x[rank], counts[rank])
                torch.testing.assert_close(actual, expected[rank])
                actual.square().mean().backward()
            assert model.visual.calls - previous == sum(k > 0 for k in counts[rank])
            loss = sum(item.square().mean() for item in expected) / 2
            if loss.requires_grad:
                loss.backward()
        for name, param in model.named_parameters():
            torch.testing.assert_close(param.grad, reference.get_parameter(name).grad, rtol=1e-5, atol=1e-6)
        norm = clip_grad_norm(1.0, [ddp])
        expected_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
        assert norm.device == device
        torch.testing.assert_close(norm.float(), expected_norm.to(device), rtol=1e-5, atol=1e-6)
        for opt in opts:
            opt.step()
        for name, param in model.named_parameters():
            torch.testing.assert_close(param, reference.get_parameter(name), rtol=1e-5, atol=2e-6)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Needs two CUDA ranks")
def test_vision_tower_fsdp():
    """Compare FSDP and DDP gradients and AdamW updates with an unsharded reference."""
    subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", __file__],
        timeout=180,
        check=True,
    )


if __name__ == "__main__":
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl", timeout=timedelta(seconds=35))
    try:
        assert dist.get_world_size() == 2
        for vision_only in (False, True):
            _check_ddp(torch.device("cuda", local_rank), vision_only=vision_only)
        for mode in ("trainable", "frozen", "per_layer", "direct", "vision_only"):
            _check(torch.device("cuda", local_rank), mode)
    finally:
        dist.destroy_process_group()
