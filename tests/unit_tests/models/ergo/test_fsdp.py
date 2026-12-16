# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real Gloo/FSDP mixed-precision ownership and numerical regression."""

import copy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy

from nemo_automodel.components.distributed.config import FSDP2Config
from nemo_automodel.components.distributed.mesh import MeshContext
from nemo_automodel.components.models.ergo.layers import (
    FP32_OWNER_MODULE_NAMES,
    ErgoExpertOutputNorm,
    ErgoResidual,
    ErgoRMSNorm,
)
from nemo_automodel.components.models.ergo.model import ErgoForCausalLM
from nemo_automodel.components.moe.layers import Gate
from nemo_automodel.components.moe.parallelizer import parallelize_model
from nemo_automodel.components.training.utils import scale_grads_and_clip_grad_norm
from nemo_automodel.shared.parameter_names import canonical_parameter_fqn
from tests.unit_tests.models.ergo.test_model import (
    backend,
    native_state,
    prepare_spawned_worker,
    raw_state,
    tiny_config,
)


def _worker(
    rank: int,
    rendezvous: str,
    expert_parallel: bool = False,
    activation_checkpointing: bool = False,
    world_size: int = 2,
) -> None:
    torch.set_num_threads(1)
    prepare_spawned_worker()
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size, timeout=timedelta(seconds=90)
    )
    try:
        mesh = init_device_mesh("cpu", (1, world_size, 1, 1), mesh_dim_names=("dp_replicate", "dp_shard", "cp", "tp"))
        dtype = torch.float32 if expert_parallel else torch.bfloat16
        config = tiny_config(compute_dtype=str(dtype).removeprefix("torch."))
        model = ErgoForCausalLM(config, backend=backend())
        model.initialize_weights(torch.device("cpu"), torch.float32)
        model.load_state_dict(native_state(raw_state(config)))
        reference = copy.deepcopy(model)
        policy = MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32, cast_forward_inputs=False)
        moe_mesh = None
        if expert_parallel:
            moe_mesh = init_device_mesh("cpu", (1, 2), mesh_dim_names=("ep_shard", "ep"))
            parallelize_model(
                model,
                world_mesh=mesh,
                moe_mesh=moe_mesh,
                dp_axis_names=("dp_shard",),
                ep_axis_name="ep",
                ep_shard_axis_names=("ep_shard",),
                mp_policy=policy,
                model_parallelizer=model.parallelizer,
            )
            for layer in list(model.model.layers.values())[1:]:
                assert layer.feed_forward.experts.output_transform.scale.to_local().shape == (2, 16)
        elif world_size == 1:
            context = MeshContext(
                device_mesh=mesh,
                strategy_config=FSDP2Config(mp_policy=policy),
                activation_checkpointing=activation_checkpointing,
            )
            # A job of one rank is rejected at the public entry. The size-one FSDP path still serves
            # single-rank meshes inside larger jobs, such as pipeline stages, so it is exercised directly.
            with pytest.raises(ValueError, match="single rank"):
                model.parallelizer.parallelize(model, context)
            model.parallelizer._apply_unsharded(model, context)
        else:
            model.parallelizer._apply(
                model,
                device_mesh=mesh,
                mp_policy=policy,
                enable_fsdp2_prefetch=False,
                activation_checkpointing=activation_checkpointing,
            )
            # The FP32 owners of a block communicate as one FSDP group: one all-gather and one reduce-scatter
            # for the block's norms, residual scales and router instead of one per module.
            for layer in model.model.layers.values():
                owners = [
                    module
                    for name, module in layer.named_modules()
                    if name.rpartition(".")[2] in FP32_OWNER_MODULE_NAMES - {"output_transform"}
                    and next(module.parameters(), None) is not None
                ]
                assert len(owners) >= 6
                assert len({id(module._get_fsdp_state()._fsdp_param_group) for module in owners}) == 1
        assert {canonical_parameter_fqn(n) for n, _ in model.named_parameters()} == set(
            dict(reference.named_parameters())
        )
        seen = []

        def check_dtype(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            """Inspect FP32 parameter owners; arbitrary-shaped input tensors remain unchanged."""
            assert all(parameter.dtype == torch.float32 for parameter in module.parameters(recurse=False))
            seen.append(type(module).__name__)

        for module in model.modules():
            if isinstance(module, (torch.nn.Embedding, ErgoRMSNorm, ErgoResidual, ErgoExpertOutputNorm, Gate)):
                module.register_forward_pre_hook(check_dtype)
        ids = torch.tensor([[3, 7, 1, 9, 4, 8, 6]])
        compute_parameters = {
            name: parameter
            if any(token in name for token in reference._keep_in_fp32_modules_strict)
            else parameter.to(dtype)
            for name, parameter in reference.named_parameters()
        }
        actual = model(ids, labels=ids)
        expected = torch.func.functional_call(reference, compute_parameters, (ids,), {"labels": ids})
        # Expert parallelism adds the routed outputs of the two ranks in another order than one process does,
        # so its FP32 logits agree to rounding only (measured on these 448 logits: at most 1.9e-7 absolute and
        # 2.4e-5 relative). Without expert parallelism the logits stay bit-identical.
        rtol, atol = (1e-5, 1e-6) if expert_parallel else (0.0, 0.0)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=rtol, atol=atol)
        actual.loss.backward()
        expected.loss.backward()
        if expert_parallel:
            scale_grads_and_clip_grad_norm(
                None, [model], device_mesh=mesh, moe_mesh=moe_mesh, ep_axis_name="ep", dp_group_size=2
            )
        assert seen
        for name, parameter in model.named_parameters():
            gradient = parameter.grad.full_tensor()
            torch.testing.assert_close(
                gradient,
                reference.get_parameter(canonical_parameter_fqn(name)).grad,
                rtol=2e-4,
                atol=2e-5,
                msg=lambda message: f"{name}: {message}",
            )
    finally:
        dist.destroy_process_group()


def _frozen_token_table_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    prepare_spawned_worker()
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        mesh = init_device_mesh("cpu", (1, 2, 1, 1), mesh_dim_names=("dp_replicate", "dp_shard", "cp", "tp"))
        model = ErgoForCausalLM(tiny_config(compute_dtype="bfloat16"), backend=backend())
        model.initialize_weights(torch.device("cpu"), torch.float32)
        # A frozen table, as under LoRA, is not split off as an embedding unit, so it reaches the root unit
        # together with the final norm.
        model.model.embed_tokens.requires_grad_(False)
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False)
        model.parallelizer._apply(model, device_mesh=mesh, mp_policy=policy, enable_fsdp2_prefetch=False)
        table = model.model.embed_tokens._get_fsdp_state()._fsdp_param_group
        assert table is not None
        assert table is not model.model.norm._get_fsdp_state()._fsdp_param_group
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(180)
def test_frozen_token_table_keeps_its_own_fsdp_unit(tmp_path: Path) -> None:
    """Grouped with the final norm, the token table would stay gathered for the whole forward."""
    mp.spawn(_frozen_token_table_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)


@pytest.mark.timeout(180)
def test_fsdp_preserves_intrinsic_fp32_compute(tmp_path: Path) -> None:
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)


@pytest.mark.timeout(180)
def test_fsdp_activation_checkpointing_preserves_precision_and_parameter_ownership(tmp_path: Path) -> None:
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"), False, True), nprocs=2, join=True)


@pytest.mark.timeout(180)
def test_single_rank_mesh_fsdp_preserves_compute_rounding_and_fp32_master_gradients(tmp_path: Path) -> None:
    """A one-rank job is refused early; the size-one FSDP path keeps compute rounding and FP32 gradients."""
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"), False, True, 1), nprocs=1, join=True)


@pytest.mark.timeout(180)
def test_model_ep_and_fsdp_preserve_scale_ownership_and_gradients(tmp_path: Path) -> None:
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"), True), nprocs=2, join=True)
