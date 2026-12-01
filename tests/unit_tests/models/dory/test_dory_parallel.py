# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Tensor-parallel Dory against the single-device model.

Each distributed test runs one multi-process world and compares, on every rank, the parallel model with an unsharded
copy of the same weights: logits, loss, gradients (gathered with ``full_tensor``) and the parameters after optimizer
steps followed by the nGPT renormalization (``on_optimizer_step``).
"""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.parallel import parallelize_module

from nemo_automodel.components.distributed.config import DistributedSetup, FSDP2Config
from nemo_automodel.components.distributed.mesh import ParallelismSizes
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.dory.model import DoryForCausalLM
from nemo_automodel.components.models.dory.parallelization import (
    PARALLELIZER,
    dory_tensor_parallel_plan,
)
from tests.unit_tests.models.dory.test_dory_model import tiny_config

requires_two_gpus = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="Requires two CUDA devices"
)


def _full(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def _model_pair(config, backend, device, dtype):
    """A reference model and a copy to parallelize. The per-channel vectors are randomized, so a scale sharded out of
    step with its projection rows changes the result."""
    torch.manual_seed(0)
    reference = DoryForCausalLM(config, backend=backend)
    with torch.no_grad():
        for param in reference.parameters():
            if param.ndim == 1:
                param.mul_(1 + 0.3 * torch.randn_like(param))
    reference = reference.to(device=device, dtype=dtype)
    return reference, copy.deepcopy(reference)


def _parallelize(model, world_size, param_dtype, **sizes):
    policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32, cast_forward_inputs=False)
    setup = DistributedSetup.build(FSDP2Config(mp_policy=policy), ParallelismSizes(**sizes), world_size=world_size)
    return model.parallelizer.parallelize(model, setup.mesh_context), setup.mesh_context.device_mesh


def _tp_placement(param):
    names = param.device_mesh.mesh_dim_names if isinstance(param, DTensor) else ()
    return param.placements[names.index("tp")] if "tp" in names else None


def _assert_tensor_parallel_layout(model):
    """Column-parallel rows and their scales on Shard(0), row-parallel weights on Shard(1), alphas replicated."""
    expected = {
        "backbone.embeddings.weight": Shard(0),
        "lm_head.weight": Shard(0),
        "lm_head.logit_scale": Shard(0),
        "backbone.layers.0.attn_alpha": None,
        "backbone.layers.1.mlp_alpha": None,
        "backbone.layers.1.mixer.down_proj.weight": Shard(1),
        "backbone.layers.0.mixer.o_proj.weight": Shard(1),
    }
    expected.update({f"backbone.layers.0.mixer.{n}": Shard(0) for n in ("q_proj.weight", "sqk", "s_gate")})
    expected.update({f"backbone.layers.0.mixer.{n}.weight": Shard(0) for n in ("g_proj", "k_proj", "v_proj")})
    expected.update({f"backbone.layers.1.mixer.{n}": Shard(0) for n in ("gate_proj.weight", "up_proj.weight")})
    expected.update({f"backbone.layers.1.mixer.{n}": Shard(0) for n in ("suv_gate", "suv_up")})
    params = dict(model.named_parameters())
    assert {name: _tp_placement(params[name]) for name in expected} == expected


def _assert_projections_run_as_tensor_parallel_modules(reference, tp_mesh, device):
    """The plan keeps every projection a callable module: column-parallel ones return this rank's output columns,
    row-parallel ones the full (all-reduced) output, as the fused forward computes them."""
    model = copy.deepcopy(reference)
    parallelize_module(model, tp_mesh, dory_tensor_parallel_plan(model))
    tp_size, tp_rank = tp_mesh.size(), tp_mesh.get_local_rank()
    x = torch.randn(2, 5, reference.config.hidden_size, generator=torch.Generator().manual_seed(2)).to(device)
    for layer, expected_layer in zip(model.backbone.layers[:2], reference.backbone.layers[:2]):
        columns = ("gate_proj", "up_proj") if hasattr(layer.mixer, "suv_gate") else ("q_proj", "g_proj", "k_proj")
        for name in columns:
            local_weight = getattr(expected_layer.mixer, name).weight.chunk(tp_size)[tp_rank]
            torch.testing.assert_close(getattr(layer.mixer, name)(x), F.linear(x, local_weight))
        row = "down_proj" if hasattr(layer.mixer, "suv_gate") else "o_proj"
        expected_row = getattr(expected_layer.mixer, row)
        full_input = torch.randn(2, 5, expected_row.in_features, generator=torch.Generator().manual_seed(4))
        full_input = full_input.to(device)
        local_input = full_input.chunk(tp_size, dim=-1)[tp_rank]
        torch.testing.assert_close(getattr(layer.mixer, row)(local_input), expected_row(full_input))


def _tensor_parallel_worker(rank: int, world_size: int, rendezvous: str, device_type: str, tp_size: int) -> None:
    if device_type == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if device_type == "cuda" else "gloo", init_method=rendezvous, rank=rank, world_size=world_size
    )
    try:
        device = torch.device(device_type, rank) if device_type == "cuda" else torch.device("cpu")
        config = tiny_config()
        backend = BackendConfig(attn="sdpa", linear="torch", rope_fusion=False)
        reference, model = _model_pair(config, backend, device, torch.float32)
        model, mesh = _parallelize(model, world_size, torch.float32, tp_size=tp_size)
        _assert_tensor_parallel_layout(model)
        _assert_projections_run_as_tensor_parallel_modules(reference, mesh["tp"], device)
        assert all(layer.mixer.tp_group is not None for layer in model.backbone.layers)
        assert model.backbone.layers[0].mixer.num_heads == config.num_attention_heads // tp_size

        dp_size = world_size // tp_size
        dp_rank = mesh["dp"].get_local_rank() if dp_size > 1 else 0
        ids = torch.randint(0, config.vocab_size, (2 * dp_size, 12), generator=torch.Generator().manual_seed(1))
        ids = ids.to(device)
        rows = slice(2 * dp_rank, 2 * dp_rank + 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.5)
        # FP32 everywhere: the parallel model differs from the reference only by the order of the TP / DP reductions
        # (all-reduced norms and row-parallel outputs, FSDP gradient averages): ~1e-7 relative on the activations.
        # Gradients are sums over all tokens (the recurrent weights also over loops) whose GPU kernels split the
        # reduction by the local shard shape, ~1e-5 relative; 1e-4 leaves margin and is far below a missing reduction.
        tolerance = dict(rtol=1e-5, atol=1e-5)
        grad_tolerance = dict(rtol=1e-4, atol=1e-5)
        for _ in range(3):
            out = model(input_ids=ids[rows], labels=ids[rows])
            expected = reference(input_ids=ids, labels=ids)
            assert isinstance(out.logits, DTensor) and out.logits.placements == (Shard(2),)
            torch.testing.assert_close(_full(out.logits), expected.logits[rows], **tolerance)
            loss = out.loss.detach().clone()
            dist.all_reduce(loss)  # TP ranks hold the same loss; each DP rank the mean over equally many tokens
            torch.testing.assert_close(loss / world_size, expected.loss, **tolerance)

            out.loss.backward()
            expected.loss.backward()
            reference_params = dict(reference.named_parameters())
            for name, param in model.named_parameters():
                torch.testing.assert_close(
                    _full(param.grad), reference_params[name].grad, **grad_tolerance, msg=lambda m, n=name: f"{n}: {m}"
                )

            # The step leaves the weights off the unit sphere; on_optimizer_step projects them back, reducing the
            # norms over the mesh dimensions that shard them.
            optimizer.step()
            reference_optimizer.step()
            model.on_optimizer_step(optimizer)
            reference.on_optimizer_step(reference_optimizer)
            for name, param in model.named_parameters():
                torch.testing.assert_close(
                    _full(param.detach()),
                    reference_params[name].detach(),
                    **grad_tolerance,
                    msg=lambda m, n=name: f"{n}: {m}",
                )
            optimizer.zero_grad()
            reference_optimizer.zero_grad()
        for name, weight, axis in model.ngpt_weight_specs():
            norms = _full(weight.detach()).norm(dim=axis)
            torch.testing.assert_close(
                norms, torch.ones_like(norms), rtol=0, atol=1e-5, msg=lambda m, n=name: f"{n}: {m}"
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize("world_size,tp_size", [(2, 2), (4, 2)], ids=["tp2", "dp2_tp2"])
def test_tensor_parallel_matches_single_device_cpu(tmp_path: Path, world_size: int, tp_size: int) -> None:
    """TP2 and FSDP2 x TP2 (gloo, CPU kernels): logits, loss, gradients and renormalized SGD steps match."""
    mp.spawn(
        _tensor_parallel_worker,
        args=(world_size, (tmp_path / "rendezvous").as_uri(), "cpu", tp_size),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.run_only_on("GPU")
@requires_two_gpus
def test_tensor_parallel_matches_single_device_gpu(tmp_path: Path) -> None:
    """TP2 on NCCL with the Triton nGPT kernels: logits, loss, gradients and renormalized SGD steps match."""
    mp.spawn(_tensor_parallel_worker, args=(2, (tmp_path / "rendezvous").as_uri(), "cuda", 2), nprocs=2, join=True)


class _FakeMesh:
    """Device-mesh stand-in for the validation paths, which only read sizes and dimension names."""

    def __init__(self, **sizes: int):
        self.mesh_dim_names = tuple(sizes)
        self._sizes = sizes

    def __getitem__(self, name: str):
        return SimpleNamespace(size=lambda: self._sizes[name])

    def size(self) -> int:
        return self._sizes["tp"]


def test_tensor_parallel_rejects_unsupported_configurations():
    model = DoryForCausalLM(tiny_config())
    with pytest.raises(ValueError, match="sequence_parallel"):
        PARALLELIZER._apply(model, _FakeMesh(tp=2), sequence_parallel=True)
    with pytest.raises(ValueError, match="model-owned tensor-parallel plan"):
        PARALLELIZER._apply(model, _FakeMesh(tp=2), tp_shard_plan={})
    with pytest.raises(ValueError, match="divisible by tp_size"):
        PARALLELIZER._validate_tp_mesh(model, _FakeMesh(tp=4))
    model.backend = SimpleNamespace(linear="te", te_quantization=None)
    with pytest.raises(ValueError, match="backend.linear='torch'"):
        PARALLELIZER._validate_tp_mesh(model, _FakeMesh(tp=2))
