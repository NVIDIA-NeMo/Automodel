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

import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from nemo_automodel.components.checkpoint.checkpointing import Checkpointer, CheckpointingConfig
from nemo_automodel.components.checkpoint.stateful_wrappers import OptimizerState
from nemo_automodel.components.moe.experts import _global_expert_name
from nemo_automodel.components.optim.scheduler import OptimizerParamScheduler

# Over the default 5s budget on purpose: this module spawns worker processes; every child re-imports torch from scratch.
# Shrink the work or the process count before raising this further.
pytestmark = [pytest.mark.timeout(70), pytest.mark.cpu_only]


class _ModelOwnedDTensorOptimizerModel(nn.Module):
    """Tiny globally shaped row DTensor consumed through its local shard."""

    def __init__(self, process_group: torch.distributed.ProcessGroup, *, global_rows: int = 8) -> None:
        super().__init__()
        world_size = torch.distributed.get_world_size(process_group)
        rank = torch.distributed.get_rank(process_group)
        if global_rows % world_size:
            raise ValueError("global_rows must divide evenly over the test process group")
        local_rows = global_rows // world_size
        local_weight = torch.arange(rank * local_rows, (rank + 1) * local_rows, dtype=torch.float32).unsqueeze(1)
        local_weight = local_weight.expand(-1, 2).contiguous()
        mesh = DeviceMesh.from_group(
            process_group,
            device_type="cpu",
            mesh_dim_names=("ple_owner",),
        )
        weight = DTensor.from_local(
            local_weight,
            device_mesh=mesh,
            placements=(Shard(0),),
            run_check=False,
            shape=(global_rows, 2),
            stride=(2, 1),
        )
        self.weight = nn.Parameter(weight)


def _make_distributed_checkpointer(rank: int, checkpoint_dir: str) -> Checkpointer:
    """Build the ordinary full-training DCP wrapper for one test rank."""
    return Checkpointer(
        CheckpointingConfig(
            checkpoint_dir=checkpoint_dir,
            model_save_format="safetensors",
            save_consolidated=False,
            is_peft=False,
        ),
        dp_rank=rank,
        tp_rank=0,
        pp_rank=0,
        process_group=torch.distributed.group.WORLD,
    )


def _state_local(tensor: torch.Tensor) -> torch.Tensor:
    """Return a writable optimizer-state shard."""
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _fill_row_coded_adam_state(model: nn.Module, optimizer: torch.optim.AdamW, rank: int) -> None:
    """Materialize Adam state and overwrite it with deterministic owner rows."""
    parameter = model.weight
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    state = optimizer.state[parameter]
    local_rows = _state_local(state["exp_avg"]).shape[0]
    row_start = rank * local_rows
    rows = torch.arange(row_start, row_start + local_rows, dtype=torch.float32).unsqueeze(1)
    columns = torch.arange(2, dtype=torch.float32).unsqueeze(0)
    _state_local(state["exp_avg"]).copy_(rows * 10 + columns + 0.25)
    _state_local(state["exp_avg_sq"]).copy_(rows * 10 + columns + 0.75)
    state["step"].fill_(5)


def _assert_row_coded_adam_state(model: nn.Module, optimizer: torch.optim.AdamW, rank: int) -> None:
    """Check the deterministic state expected for this rank's row interval."""
    state = optimizer.state[model.weight]
    exp_avg = _state_local(state["exp_avg"])
    exp_avg_sq = _state_local(state["exp_avg_sq"])
    local_rows = exp_avg.shape[0]
    rows = torch.arange(rank * local_rows, (rank + 1) * local_rows, dtype=torch.float32).unsqueeze(1)
    columns = torch.arange(2, dtype=torch.float32).unsqueeze(0)
    torch.testing.assert_close(exp_avg, rows * 10 + columns + 0.25, rtol=0, atol=0)
    torch.testing.assert_close(exp_avg_sq, rows * 10 + columns + 0.75, rtol=0, atol=0)
    torch.testing.assert_close(state["step"], torch.tensor(5.0), rtol=0, atol=0)


def _make_stepped_adam_parts(
    count: int = 2,
) -> tuple[list[nn.Module], list[torch.optim.AdamW]]:
    model_parts: list[nn.Module] = []
    optimizers: list[torch.optim.AdamW] = []
    for index in range(count):
        model_part = nn.Linear(2, 1, bias=False)
        optimizer = torch.optim.AdamW(model_part.parameters(), lr=0.01 * (index + 1))
        for parameter in model_part.parameters():
            parameter.grad = torch.full_like(parameter, float(index + 1))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        model_parts.append(model_part)
        optimizers.append(optimizer)
    return model_parts, optimizers


def _run_native_dtensor_optimizer_save(
    rank: int,
    world_size: int,
    init_file: str,
    checkpoint_dir: str,
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model = _ModelOwnedDTensorOptimizerModel(torch.distributed.group.WORLD)
        optimizer = torch.optim.AdamW([model.weight], lr=0.031, foreach=False)
        _fill_row_coded_adam_state(model, optimizer, rank)
        checkpointer = _make_distributed_checkpointer(rank, checkpoint_dir)
        checkpointer.save_optimizer(optimizer, model, checkpoint_dir)
        torch.distributed.barrier()
        metadata = FileSystemReader(os.path.join(checkpoint_dir, "optim")).read_metadata().state_dict_metadata
        exp_avg_metadata = metadata["optim.state.weight.exp_avg"]
        assert tuple(exp_avg_metadata.size) == (8, 2)
        assert len(exp_avg_metadata.chunks) == world_size
    finally:
        torch.distributed.destroy_process_group()


def _run_native_dtensor_optimizer_load(
    rank: int,
    world_size: int,
    init_file: str,
    checkpoint_dir: str,
    resaved_checkpoint_dir: str,
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model = _ModelOwnedDTensorOptimizerModel(torch.distributed.group.WORLD)
        optimizer = torch.optim.AdamW([model.weight], lr=0.9, foreach=False)
        checkpointer = _make_distributed_checkpointer(rank, checkpoint_dir)
        checkpointer.load_optimizer(optimizer, model, checkpoint_dir)
        _assert_row_coded_adam_state(model, optimizer, rank)
        assert optimizer.param_groups[0]["lr"] == 0.031

        resave_checkpointer = _make_distributed_checkpointer(rank, resaved_checkpoint_dir)
        resave_checkpointer.save_optimizer(optimizer, model, resaved_checkpoint_dir)
        torch.distributed.barrier()
        metadata = FileSystemReader(os.path.join(resaved_checkpoint_dir, "optim")).read_metadata().state_dict_metadata
        assert tuple(metadata["optim.state.weight.exp_avg"].size) == (8, 2)
        assert len(metadata["optim.state.weight.exp_avg"].chunks) == world_size
    finally:
        torch.distributed.destroy_process_group()


def _assert_adam_states_equal(
    actual: torch.optim.AdamW,
    expected: torch.optim.AdamW,
) -> None:
    actual_parameter = actual.param_groups[0]["params"][0]
    expected_parameter = expected.param_groups[0]["params"][0]
    actual_state = actual.state[actual_parameter]
    expected_state = expected.state[expected_parameter]

    torch.testing.assert_close(actual_state["step"], expected_state["step"])
    torch.testing.assert_close(actual_state["exp_avg"], expected_state["exp_avg"])
    torch.testing.assert_close(actual_state["exp_avg_sq"], expected_state["exp_avg_sq"])
    assert actual.param_groups[0]["lr"] == expected.param_groups[0]["lr"]


def _assert_native_state_dicts_equal(actual: dict, expected: dict) -> None:
    assert actual["param_groups"] == expected["param_groups"]
    assert actual["state"].keys() == expected["state"].keys()
    for parameter_id in actual["state"]:
        assert actual["state"][parameter_id].keys() == expected["state"][parameter_id].keys()
        for state_name, actual_value in actual["state"][parameter_id].items():
            expected_value = expected["state"][parameter_id][state_name]
            if isinstance(actual_value, torch.Tensor):
                torch.testing.assert_close(actual_value, expected_value)
            else:
                assert actual_value == expected_value


def _make_peft_ep_checkpointer(tmp_path, *, pp_rank: int = 0) -> Checkpointer:
    config = CheckpointingConfig(
        checkpoint_dir=tmp_path,
        model_save_format="safetensors",
        save_consolidated=False,
        is_peft=True,
    )
    return Checkpointer(config, dp_rank=0, tp_rank=0, pp_rank=pp_rank, moe_mesh=object())


def _run_native_pp_optimizer_dcp_round_trip(
    rank: int,
    world_size: int,
    init_file: str,
    checkpoint_dir: str,
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        source_models, source_optimizers = _make_stepped_adam_parts(count=1)
        source_optimizers[0].param_groups[0]["lr"] = 0.01 * (rank + 1)
        source_parameter = source_optimizers[0].param_groups[0]["params"][0]
        source_optimizers[0].state[source_parameter]["exp_avg"].fill_(rank + 1)
        source_optimizers[0].state[source_parameter]["exp_avg_sq"].fill_(rank + 2)
        checkpointer = _make_peft_ep_checkpointer(checkpoint_dir, pp_rank=rank)
        checkpointer.save_optimizer(
            source_optimizers,
            source_models,
            checkpoint_dir,
            optimizer_part_ids=[rank],
        )

        target_models = [nn.Linear(2, 1, bias=False)]
        target_optimizers = [torch.optim.AdamW(target_models[0].parameters(), lr=0.5)]
        checkpointer.load_optimizer(
            target_optimizers,
            target_models,
            checkpoint_dir,
            optimizer_part_ids=[rank],
        )
        _assert_adam_states_equal(target_optimizers[0], source_optimizers[0])
    finally:
        torch.distributed.destroy_process_group()


def test_checkpointer_uses_native_state_for_all_optimizer_parts_with_ep_topology(tmp_path):
    model_parts, optimizers = _make_stepped_adam_parts()
    checkpointer = _make_peft_ep_checkpointer(tmp_path)

    with patch.object(checkpointer, "_do_save") as do_save:
        checkpointer.save_optimizer(
            optimizers,
            model_parts,
            str(tmp_path),
            optimizer_part_ids=[0, 8],
        )

    state_dict = do_save.call_args.args[0]
    saved_parts = state_dict["optim"]["optimizer_parts"]
    assert saved_parts.keys() == {"stage_0", "stage_8"}
    for part_key, optimizer in zip(("stage_0", "stage_8"), optimizers, strict=True):
        _assert_native_state_dicts_equal(saved_parts[part_key], optimizer.state_dict())


def test_native_single_optimizer_state_preserves_existing_checkpoint_schema():
    model_parts, optimizers = _make_stepped_adam_parts(count=1)
    state_dict = OptimizerState(
        model_parts[0],
        optimizers[0],
        is_peft=True,
        has_expert_parallelism=True,
    ).state_dict()

    assert state_dict["optim"].keys() == {"state", "param_groups"}


def test_flattened_adam_state_materializes_never_used_parameters():
    class PartiallyUsedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.used = nn.Linear(2, 1, bias=False)
            self.unused = nn.Linear(2, 1, bias=False)

    model = PartiallyUsedModel()
    optimizer = torch.optim.AdamW(model.parameters())
    model.used(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    assert model.unused.weight not in optimizer.state

    OptimizerState(model, optimizer).state_dict()

    assert optimizer.state[model.unused.weight].keys() == {"step", "exp_avg", "exp_avg_sq"}
    assert optimizer.state[model.unused.weight]["step"].item() == 0
    assert torch.count_nonzero(optimizer.state[model.unused.weight]["exp_avg"]).item() == 0
    assert torch.count_nonzero(optimizer.state[model.unused.weight]["exp_avg_sq"]).item() == 0


def test_flattened_untagged_optimizer_state_preserves_existing_checkpoint_schema():
    model = nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters())
    expected_state = {
        "state.weight.exp_avg": torch.ones_like(model.weight),
        "param_groups.weight.lr": 0.01,
    }

    with patch(
        "nemo_automodel.components.checkpoint.stateful_wrappers.get_optimizer_state_dict",
        return_value=expected_state,
    ):
        actual_state = OptimizerState(model, optimizer).state_dict()["optim"]

    assert actual_state.keys() == expected_state.keys()
    assert actual_state["state.weight.exp_avg"] is expected_state["state.weight.exp_avg"]
    assert actual_state["param_groups.weight.lr"] == expected_state["param_groups.weight.lr"]


def test_native_multi_optimizer_state_dcp_round_trip(tmp_path):
    source_models, source_optimizers = _make_stepped_adam_parts()
    checkpointer = _make_peft_ep_checkpointer(tmp_path)
    checkpointer.save_optimizer(
        source_optimizers,
        source_models,
        str(tmp_path),
        optimizer_part_ids=[0, 2],
    )

    target_models = [nn.Linear(2, 1, bias=False) for _ in source_models]
    target_optimizers = [torch.optim.AdamW(model.parameters(), lr=0.5) for model in target_models]
    checkpointer.load_optimizer(
        target_optimizers,
        target_models,
        str(tmp_path),
        optimizer_part_ids=[0, 2],
    )

    for target, source in zip(target_optimizers, source_optimizers, strict=True):
        _assert_adam_states_equal(target, source)


def test_native_pipeline_optimizer_load_rejects_stage_mismatch():
    model_parts, optimizers = _make_stepped_adam_parts()
    optimizer_state = OptimizerState(
        model_parts,
        optimizers,
        is_peft=True,
        has_expert_parallelism=True,
        optimizer_part_ids=[0, 8],
    )
    state_dict = optimizer_state.state_dict()
    state_dict["optim"]["optimizer_parts"]["stage_7"] = state_dict["optim"]["optimizer_parts"].pop("stage_8")

    with pytest.raises(ValueError, match=r"checkpoint has \['stage_0', 'stage_7'\].*expects \['stage_0', 'stage_8'\]"):
        optimizer_state.load_state_dict(state_dict)


def test_native_multi_optimizer_state_requires_global_part_ids():
    model_parts, optimizers = _make_stepped_adam_parts()
    optimizer_state = OptimizerState(
        model_parts,
        optimizers,
        is_peft=True,
        has_expert_parallelism=True,
    )

    with pytest.raises(ValueError, match="requires global optimizer part IDs"):
        optimizer_state.state_dict()


def test_native_pipeline_optimizer_state_dcp_round_trip_across_ranks(tmp_path):
    world_size = 2
    torch.multiprocessing.spawn(
        _run_native_pp_optimizer_dcp_round_trip,
        args=(world_size, str(tmp_path / "dist_init"), str(tmp_path / "checkpoint")),
        nprocs=world_size,
        join=True,
    )


def test_model_owned_dtensor_optimizer_state_reshards_world_two_to_four(tmp_path):
    checkpoint_dir = str(tmp_path / "native-dtensor-checkpoint")
    torch.multiprocessing.spawn(
        _run_native_dtensor_optimizer_save,
        args=(2, str(tmp_path / "native-save-init"), checkpoint_dir),
        nprocs=2,
        join=True,
    )
    torch.multiprocessing.spawn(
        _run_native_dtensor_optimizer_load,
        args=(
            4,
            str(tmp_path / "native-load-init"),
            checkpoint_dir,
            str(tmp_path / "native-dtensor-resaved"),
        ),
        nprocs=4,
        join=True,
    )


def _grouped_adamw_with_scheduler() -> tuple[nn.Module, torch.optim.AdamW, OptimizerParamScheduler]:
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    optimizer = torch.optim.AdamW(
        [
            {"params": [model[0].weight]},
            {"params": [model[0].bias], "weight_decay": 0.0},
            {"params": list(model[1].parameters()), "lr": 5e-3, "weight_decay": 0.0},
        ],
        lr=1e-3,
        weight_decay=0.1,
    )
    scheduler = OptimizerParamScheduler(
        optimizer,
        init_lr=1e-3,
        max_lr=1e-3,
        min_lr=1e-3,
        lr_warmup_steps=0,
        lr_decay_steps=10,
        lr_decay_style="constant",
        start_wd=0.1,
        end_wd=0.1,
        wd_incr_steps=10,
        wd_incr_style="constant",
    )
    return model, optimizer, scheduler


def test_stateful_scheduler_list_restores_members() -> None:
    class SchedulerList(list[OptimizerParamScheduler]):
        cursor = 0

        def state_dict(self) -> dict[str, int]:
            return {"cursor": self.cursor}

        def load_state_dict(self, state: dict[str, int]) -> None:
            self.cursor = state["cursor"]

    model, optimizer, scheduler = _grouped_adamw_with_scheduler()
    scheduler.step(5)
    state = OptimizerState(model, optimizer, SchedulerList([scheduler])).state_dict()

    resumed_model, resumed_optimizer, first = _grouped_adamw_with_scheduler()
    _, _, second = _grouped_adamw_with_scheduler()
    OptimizerState(resumed_model, resumed_optimizer, SchedulerList([first, second])).load_state_dict(state)
    assert first.num_steps == second.num_steps == 5


@pytest.mark.parametrize("native", [False, True], ids=["flattened", "native"])
@pytest.mark.parametrize("save_as_list", [False, True], ids=["save_single", "save_list"])
@pytest.mark.parametrize("load_as_list", [False, True], ids=["load_single", "load_list"])
def test_optimizer_checkpoint_restores_group_mults(
    tmp_path: Path, native: bool, save_as_list: bool, load_as_list: bool
) -> None:
    model, optimizer, scheduler = _grouped_adamw_with_scheduler()
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    scheduler.step(1)
    checkpointer = Checkpointer(
        CheckpointingConfig(
            checkpoint_dir=tmp_path, model_save_format="safetensors", save_consolidated=False, is_peft=native
        ),
        dp_rank=0,
        tp_rank=0,
        pp_rank=0,
        moe_mesh=object() if native else None,
    )
    checkpointer.save_optimizer(optimizer, model, str(tmp_path), [scheduler] if save_as_list else scheduler)

    resumed_model, resumed_optimizer, resumed_scheduler = _grouped_adamw_with_scheduler()
    # A different head lr in the resumed run must not change the saved multiplier.
    for group in resumed_optimizer.param_groups:
        group["lr_mult"] = 1.0
    checkpointer.load_optimizer(
        resumed_optimizer, resumed_model, str(tmp_path), [resumed_scheduler] if load_as_list else resumed_scheduler
    )

    assert resumed_scheduler.num_steps == 1
    assert [g["lr_mult"] for g in resumed_optimizer.param_groups] == pytest.approx([1.0, 1.0, 5.0])
    assert [g["wd_mult"] for g in resumed_optimizer.param_groups] == pytest.approx([1.0, 0.0, 0.0])
    assert [g["weight_decay"] for g in resumed_optimizer.param_groups] == pytest.approx([0.1, 0.0, 0.0])
    assert [g["lr"] for g in resumed_optimizer.param_groups] == pytest.approx([1e-3, 1e-3, 5e-3])
    _assert_adam_states_equal(resumed_optimizer, optimizer)


class _RankLocalExpertsModel(nn.Module):
    """Experts whose weights are plain parameters of one expert-parallel rank.

    Stands in for Transformer Engine grouped experts: two local experts per rank in both projections, each a
    weight of shape [2, 3] that is named as ``GroupedExpertsTE`` names the weights of its ``GroupedLinear``.
    """

    def __init__(self, rank: int) -> None:
        super().__init__()
        self.experts = nn.Module()
        for name in ("gate_up_linear", "down_linear"):
            linear = nn.Module()
            for index in range(2):
                weight = nn.Parameter(torch.zeros(2, 3))
                linear.register_parameter(_global_expert_name(f"weight{index}", first_expert=2 * rank), weight)
            self.experts.add_module(name, linear)


def _run_rank_local_expert_optimizer_round_trip(
    rank: int, world_size: int, init_file: str, checkpoint_dir: str
) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.distributed.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        model = _RankLocalExpertsModel(rank)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        # Every first moment holds the global index of its expert: rank 0 owns experts 0 and 1, rank 1 owns 2 and 3.
        for linear in model.experts.children():
            for index, parameter in enumerate(linear.parameters()):
                optimizer.state[parameter]["exp_avg"].fill_(2 * rank + index)
        checkpointer = _make_distributed_checkpointer(rank, checkpoint_dir)
        checkpointer.save_optimizer(optimizer, model, checkpoint_dir)
        torch.distributed.barrier()

        metadata = FileSystemReader(os.path.join(checkpoint_dir, "optim")).read_metadata().state_dict_metadata
        assert sorted(key for key in metadata if key.endswith(".exp_avg")) == [
            f"optim.state.experts.{linear}.weight{expert}.exp_avg"
            for linear in ("down_linear", "gate_up_linear")
            for expert in range(4)
        ]

        restored = _RankLocalExpertsModel(rank)
        restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.5, foreach=False)
        checkpointer.load_optimizer(restored_optimizer, restored, checkpoint_dir)
        for linear in restored.experts.children():
            for index, parameter in enumerate(linear.parameters()):
                expected = torch.full_like(parameter, 2 * rank + index)
                assert torch.equal(restored_optimizer.state[parameter]["exp_avg"], expected), (rank, index)
        assert restored_optimizer.param_groups[0]["lr"] == 0.01
    finally:
        torch.distributed.destroy_process_group()


def test_rank_local_expert_optimizer_state_is_saved_and_restored_for_every_rank(tmp_path):
    torch.multiprocessing.spawn(
        _run_rank_local_expert_optimizer_round_trip,
        args=(2, str(tmp_path / "dist_init"), str(tmp_path / "checkpoint")),
        nprocs=2,
        join=True,
    )
