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

"""TE FusedAdam checkpoints keep BF16 moments compact and can resume from the previous FP32 format."""

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

pytest.importorskip("transformer_engine.pytorch")

from transformer_engine.pytorch.optimizers import FusedAdam  # noqa: E402

from nemo_automodel.components.checkpoint.stateful_wrappers import OptimizerState  # noqa: E402
from nemo_automodel.components.optim.optimizer import build_optimizer_config  # noqa: E402

pytestmark = [
    pytest.mark.run_only_on("GPU"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
]

# Eight bf16 [1024, 1024] layers: about 8.4M parameters, so fp32 copies of both moments would take about 64 MiB.
HIDDEN, LAYERS = 1024, 8
STATE_NAMES = ("exp_avg", "exp_avg_sq", "master_param")


@pytest.fixture
def cuda_mesh() -> Iterator[DeviceMesh]:
    """Single-rank NCCL process group and its one-device CUDA mesh."""
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", rank=0, world_size=1, store=dist.HashStore())
    try:
        yield init_device_mesh("cuda", (1,))
    finally:
        dist.destroy_process_group()


def _local(tensor: torch.Tensor) -> torch.Tensor:
    """Return the local shard of a DTensor, or the tensor itself.

    Args:
        tensor: Tensor or DTensor of any shape; for a DTensor the per-rank local shard is returned as an alias.
    """
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _sharded_model_and_optimizer(
    mesh: DeviceMesh, *, step: bool, legacy: bool = False, exp_avg_dtype: torch.dtype = torch.bfloat16
) -> tuple[nn.Module, FusedAdam]:
    """Build a seeded FSDP2 bf16 MLP with the TE FusedAdam settings of bf16 full finetuning.

    Args:
        mesh: One-device CUDA mesh; every parameter becomes a DTensor of shape [HIDDEN, HIDDEN] on it.
        step: Whether to run one forward/backward pass and optimizer step on a seeded [4, HIDDEN] bf16 input.
        legacy: Use stock TE to write a checkpoint in its original format.
        exp_avg_dtype: Storage dtype for the first moment.

    Returns:
        The sharded model and its optimizer, with bf16 ``exp_avg``/``exp_avg_sq`` and int16 master remainders
        after ``step``.
    """
    torch.manual_seed(0)
    model = nn.Sequential(
        *(nn.Linear(HIDDEN, HIDDEN, bias=False, device="cuda", dtype=torch.bfloat16) for _ in range(LAYERS))
    )
    for layer in model:
        fully_shard(layer, mesh=mesh)
    fully_shard(model, mesh=mesh)
    kwargs = dict(
        lr=1e-3,
        master_weights=True,
        master_weight_dtype=torch.float32,
        store_param_remainders=True,
        exp_avg_dtype=exp_avg_dtype,
        exp_avg_sq_dtype=torch.bfloat16,
    )
    if legacy:
        optimizer = FusedAdam(model.parameters(), **kwargs)
    else:
        config = build_optimizer_config("transformer_engine.pytorch.optimizers.fused_adam.FusedAdam", kwargs)
        optimizer = config.build(model)[0]
    if step:
        inputs = torch.randn(4, HIDDEN, device="cuda", dtype=torch.bfloat16)
        model(inputs).float().pow(2).mean().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return model, optimizer


def test_cpu_offloaded_state_dict_does_not_upcast_moments_on_gpu(cuda_mesh):
    model, optimizer = _sharded_model_and_optimizer(cuda_mesh, step=True)
    local_numel = sum(_local(param).numel() for param in model.parameters())

    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    state_dict = OptimizerState(model, optimizer, cpu_offload=True).state_dict()
    torch.cuda.synchronize()
    peak_delta = torch.cuda.max_memory_allocated() - base

    assert state_dict["optim"]
    # fp32 GPU copies of exp_avg and exp_avg_sq need 8 bytes per local parameter.
    assert peak_delta < 2 * local_numel, (
        f"state_dict() raised CUDA allocation by {peak_delta} bytes for {local_numel} local parameters "
        f"({peak_delta / local_numel:.2f} bytes/param, limit 2)"
    )


@pytest.mark.parametrize("legacy_writer", [False, True], ids=["bf16-checkpoint", "legacy-fp32-checkpoint"])
def test_cpu_offloaded_moments_resume(cuda_mesh, tmp_path: Path, legacy_writer):
    model, optimizer = _sharded_model_and_optimizer(cuda_mesh, step=True, legacy=legacy_writer)
    saved = OptimizerState(model, optimizer, cpu_offload=True).state_dict()

    for name, param in model.named_parameters():
        for field in STATE_NAMES:
            value = saved["optim"][f"state.{name}.{field}"]
            expected = optimizer.state[param][field]
            assert _local(value).device.type == "cpu"
            moment_dtype = torch.float32 if legacy_writer else torch.bfloat16
            assert value.dtype == (torch.int16 if field == "master_param" else moment_dtype)
            torch.testing.assert_close(_local(value), _local(expected).cpu().to(value.dtype), rtol=0, atol=0)

    dcp.save(saved, checkpoint_id=tmp_path)
    fresh_model, fresh_optimizer = _sharded_model_and_optimizer(cuda_mesh, step=False)
    fresh_model.load_state_dict(model.state_dict())
    fresh_state = OptimizerState(fresh_model, fresh_optimizer, cpu_offload=True)
    skeleton = fresh_state.state_dict()
    dcp.load(skeleton, checkpoint_id=tmp_path)
    fresh_state.load_state_dict(skeleton)

    inputs = torch.randn(4, HIDDEN, device="cuda", dtype=torch.bfloat16)
    for current_model, current_optimizer in ((model, optimizer), (fresh_model, fresh_optimizer)):
        current_model(inputs).float().pow(2).mean().backward()
        current_optimizer.step()

    for param, fresh_param in zip(model.parameters(), fresh_model.parameters(), strict=True):
        torch.testing.assert_close(_local(param), _local(fresh_param), rtol=0, atol=0)
        for name in STATE_NAMES:
            expected = _local(optimizer.state[param][name])
            actual = _local(fresh_optimizer.state[fresh_param][name])
            assert actual.dtype == expected.dtype, name
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=name)
    assert [group["step"] for group in fresh_optimizer.param_groups] == [
        group["step"] for group in optimizer.param_groups
    ]


def test_state_dict_without_cpu_offload_keeps_bf16_moments_on_gpu(cuda_mesh):
    model, optimizer = _sharded_model_and_optimizer(cuda_mesh, step=True)

    optim_state = OptimizerState(model, optimizer, cpu_offload=False).state_dict()["optim"]

    moments = {key: value for key, value in optim_state.items() if key.rsplit(".", 1)[-1] in ("exp_avg", "exp_avg_sq")}
    assert len(moments) == 2 * LAYERS
    for key, value in moments.items():
        assert value.dtype == torch.bfloat16, key
        assert _local(value).device.type == "cuda", key


@pytest.mark.parametrize("scaled_dtype", [torch.float16, torch.uint8], ids=["fp16", "fp8"])
def test_scaled_moment_uses_te_decoder(cuda_mesh, scaled_dtype):
    _, optimizer = _sharded_model_and_optimizer(cuda_mesh, step=True, exp_avg_dtype=scaled_dtype)
    live_moments = {param: state["exp_avg"] for param, state in optimizer.state.items()}
    packed = optimizer.state_dict()
    for param, index in zip(optimizer.param_groups[0]["params"], packed["param_groups"][0]["params"], strict=True):
        state = packed["state"][index]
        assert state["exp_avg_sq"] is optimizer.state[param]["exp_avg_sq"]
        assert optimizer.state[param]["exp_avg"] is live_moments[param]
        expected = optimizer.get_unscaled_state(param, "exp_avg")
        assert isinstance(state["exp_avg"], DTensor)
        assert state["exp_avg"].placements == param.placements
        torch.testing.assert_close(_local(state["exp_avg"]), expected, rtol=0, atol=0)
