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

"""Per-step router metrics, expert-load dumps and routing traces of the MoE gates of a model."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import timedelta
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import Gate, MoE
from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler
from nemo_automodel.components.moe.router_metrics import (
    FAMILY_STATISTICS,
    ROUTER_DIAGNOSTIC_FAMILIES,
    MoEMetricsConfig,
    MoERouterMetrics,
    MoEStepMetrics,
    RoutingTraceConfig,
    TokensPerExpertDumpConfig,
    layer_labels,
    moe_console_summary,
)
from nemo_automodel.components.moe.router_stats import (
    global_aux_loss,
    normalized_router_probs,
    sequence_aux_loss,
    topk_indicator,
)

pytestmark = pytest.mark.cpu_only

DIM = 8
NUM_EXPERTS = 4
TOPK = 2
_BACKEND = BackendConfig(
    linear="torch",
    attn="sdpa",
    rms_norm="torch",
    experts="torch",
    dispatcher="torch",
    enable_hf_state_dict_adapter=False,
)


def _moe_config(**overrides: float) -> MoEConfig:
    config = MoEConfig(
        n_routed_experts=NUM_EXPERTS,
        n_shared_experts=0,
        n_activated_experts=TOPK,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=1e-3,
        aux_loss_coeff=1e-2,
        score_func="softmax",
        route_scale=1.0,
        dim=DIM,
        inter_dim=16,
        moe_inter_dim=16,
        norm_topk_prob=False,
        dtype=torch.float32,
    )
    return replace(config, **overrides)


class _Stack(nn.Module):
    """MoE layers registered as ``layers.<index>`` and run in index order."""

    def __init__(self, indices: tuple[int, ...], config: MoEConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleDict({str(index): MoE(config, _BACKEND) for index in indices})

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        """Run x [batch, sequence, hidden] through every layer; padding_mask [batch, sequence] marks padding."""
        for layer in self.layers.values():
            x = x + layer(x, padding_mask)
        return x


class _TinyModel(nn.Module):
    """Backbone MoE layers under ``model.layers`` and an optional multi-token-prediction MoE layer."""

    def __init__(self, config: MoEConfig, backbone: tuple[int, ...], mtp: bool) -> None:
        super().__init__()
        self.model = _Stack(backbone, config)
        self.mtp = _Stack((0,), config) if mtp else None

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        """Run x [batch, sequence, hidden]; padding_mask [batch, sequence] marks padding."""
        x = self.model(x, padding_mask)
        return self.mtp(x, padding_mask) if self.mtp is not None else x


def _gates(model: nn.Module) -> dict[str, Gate]:
    return {name: module for name, module in model.named_modules() if isinstance(module, Gate)}


def _model(config: MoEConfig, backbone: tuple[int, ...] = (2, 10), mtp: bool = True) -> _TinyModel:
    torch.manual_seed(0)
    model = _TinyModel(config, backbone, mtp).train()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.3)
        for gate in _gates(model).values():
            gate.e_score_correction_bias.copy_(torch.linspace(-0.1, 0.1, NUM_EXPERTS))
    return model


@dataclass(frozen=True)
class _GateCall:
    x: torch.Tensor
    token_mask: torch.Tensor
    indices: torch.Tensor
    aux_loss: torch.Tensor | None

    @property
    def load(self) -> torch.Tensor:
        return torch.bincount(self.indices[self.token_mask].flatten(), minlength=NUM_EXPERTS)


def _record(
    calls: list[_GateCall],
    module: Gate,
    args: tuple[torch.Tensor, ...],
    kwargs: dict[str, int],
    output: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
) -> None:
    """Forward hook appending a copy of one gate call to ``calls``.

    Args:
        calls: The gate's recorded calls.
        module: The gate.
        args: Router inputs, a tensor of shape [tokens, hidden], and the boolean token mask of
            shape [tokens].
        kwargs: Keyword arguments of the call.
        output: Routing weights and expert indices of shape [tokens, K], and the aux loss of
            shape [] or ``None``.
    """
    _, indices, aux_loss = output
    aux_loss = aux_loss.detach().clone() if aux_loss is not None else None
    calls.append(_GateCall(args[0].detach().clone(), args[1].clone(), indices.clone(), aux_loss))


def _record_gate_calls(model: nn.Module) -> dict[str, list[_GateCall]]:
    calls: dict[str, list[_GateCall]] = {}
    for name, gate in _gates(model).items():
        gate.register_forward_hook(partial(_record, calls.setdefault(name, [])), with_kwargs=True)
    return calls


def _microbatches(count: int, seed: int = 0) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Microbatches of 2 sequences of 6 tokens; the first sequence of microbatch i ends in i + 1 padding tokens."""
    generator = torch.Generator().manual_seed(seed)
    batches = []
    for index in range(count):
        padding_mask = torch.zeros(2, 6, dtype=torch.bool)
        padding_mask[0, 5 - index :] = True
        batches.append((torch.randn(2, 6, DIM, generator=generator), padding_mask))
    return batches


def _train_step(
    model: nn.Module, collector: MoERouterMetrics, step: int, microbatches: list[tuple[torch.Tensor, torch.Tensor]]
) -> MoEStepMetrics:
    """Run one optimizer step's forwards and backwards and return the collector's metrics.

    Args:
        model: The model.
        collector: The model's router metrics collector.
        step: Optimizer step.
        microbatches: Pairs of inputs of shape [batch, sequence, hidden] and boolean padding
            masks of shape [batch, sequence].

    Returns:
        The step's metrics.
    """
    collector.start_step(step)
    for x, padding_mask in microbatches:
        model(x, padding_mask).float().square().mean().backward()
    return collector.finish_step(step)


def _cv(load: torch.Tensor) -> float:
    """Coefficient of variation of ``load``, a tensor of shape [E] of tokens per expert."""
    load = load.double()
    return (load.std() / load.mean()).item()


def _expected_sequence_aux_loss(gate: Gate, calls: list[_GateCall]) -> float:
    """Token-weighted mean over microbatches of the microbatch's sequence aux loss (2 sequences each)."""
    total = tokens = 0.0
    for call in calls:
        probs = normalized_router_probs(F.linear(call.x, gate.weight), gate.score_func)
        valid = call.token_mask.float()
        aux_map = topk_indicator(probs.topk(TOPK, dim=-1).indices, NUM_EXPERTS, valid)
        total += sequence_aux_loss(probs, aux_map, valid, 2, TOPK, None).item() * valid.sum().item()
        tokens += valid.sum().item()
    return total / tokens


@pytest.fixture(autouse=True)
def _reset_aux_loss_scale() -> Iterator[None]:
    yield
    MoEAuxLossAutoScaler.main_loss_backward_scale = None


def test_layer_labels_number_the_backbone_and_name_other_stacks() -> None:
    names = ["mtp.layers.0.mlp.gate", "model.layers.10.mlp.gate", "vision.merger.gate", "model.layers.2.mlp.gate"]
    assert list(layer_labels(names).items()) == [
        ("model.layers.2.mlp.gate", "2"),
        ("model.layers.10.mlp.gate", "10"),
        ("mtp.layers.0.mlp.gate", "mtp_0"),
        ("vision.merger.gate", "vision_merger_gate"),
    ]


def test_layer_labels_pick_the_largest_stack_as_the_backbone() -> None:
    names = ["model.visual.layers.0.mlp.gate"] + [f"model.language_model.layers.{i}.mlp.gate" for i in range(3)]
    assert list(layer_labels(names).values()) == ["0", "1", "2", "visual_0"]


def test_metrics_span_every_microbatch_and_report_layers_in_model_order(tmp_path: Path) -> None:
    model = _model(_moe_config(seq_aux_loss_coeff=1e-2, z_loss_coeff=1e-3))
    calls = _record_gate_calls(model)
    collector = MoEMetricsConfig(enabled=True, mode="detailed", router_diagnostics=ROUTER_DIAGNOSTIC_FAMILIES).build(
        [model], dp_cp_group=None, pp_group=None, output_dir=str(tmp_path)
    )
    assert collector.layer_labels == ["2", "10", "mtp_0"]

    step = _train_step(model, collector, 1, _microbatches(3))
    metrics = step.scalars

    # Backbone indices are zero-padded in metric keys, so that keys sort in model order.
    keys = {"model.layers.2.gate": "02", "model.layers.10.gate": "10", "mtp.layers.0.gate": "mtp_0"}
    for name, gate in _gates(model).items():
        key = keys[name]
        assert len(calls[name]) == 3
        # Every microbatch counts, not only the last one.
        assert metrics[f"moe_layers/cv/layer_{key}"] == pytest.approx(_cv(sum(call.load for call in calls[name])))
        assert metrics[f"moe_layers/seq_aux_loss/layer_{key}"] == pytest.approx(
            _expected_sequence_aux_loss(gate, calls[name]), rel=1e-5
        )
        tokens = [call.token_mask.sum().item() for call in calls[name]]
        aux = sum(call.aux_loss.item() * count for call, count in zip(calls[name], tokens, strict=True)) / sum(tokens)
        assert metrics[f"moe_layers/aux_loss/layer_{key}"] == pytest.approx(aux, rel=1e-5)
        for family, statistics in FAMILY_STATISTICS.items():
            for statistic in statistics:
                layer_key = f"moe_router_layers/{family}/{statistic}/layer_{key}"
                assert math.isfinite(metrics[layer_key]), layer_key
        assert gate.router_step_state is None
    z_losses = [metrics[f"moe_layers/z_loss/layer_{key}"] for key in keys.values()]
    assert metrics["moe/z_loss_mean"] == pytest.approx(sum(z_losses) / 3)
    assert metrics["moe/z_loss_max"] == pytest.approx(max(z_losses))
    # Each router statistic is averaged over layers; its worst layer is the largest or the smallest value.
    seq_losses = [metrics[f"moe_router_layers/seq_aux_decomposition/loss_mean/layer_{key}"] for key in keys.values()]
    assert metrics["moe_router/seq_aux_decomposition/loss_mean"] == pytest.approx(sum(seq_losses) / 3)
    assert metrics["moe_router/seq_aux_decomposition/loss_mean_worst"] == pytest.approx(max(seq_losses))
    overlaps = [metrics[f"moe_router_layers/routing_balance/topk_overlap_mean/layer_{key}"] for key in keys.values()]
    assert metrics["moe_router/routing_balance/topk_overlap_mean_worst"] == pytest.approx(min(overlaps))
    assert "moe_router/logits/sampled_median_worst" not in metrics
    assert sorted({key.rpartition("/layer_")[2] for key in metrics if key.startswith("moe_layers/")}) == [
        "02",
        "10",
        "mtp_0",
    ]
    assert "moe/global_aux_loss_mean" not in metrics
    # A detailed step also draws every layer's expert loads.
    assert list(step.images) == ["moe/expert_load"]


def test_detailed_and_diagnostic_intervals(tmp_path: Path) -> None:
    model = _model(_moe_config())
    collector = MoEMetricsConfig(
        enabled=True,
        mode="detailed",
        detailed_every_steps=2,
        router_diagnostics=("routing_balance",),
        diagnostics_every_steps=3,
    ).build([model], dp_cp_group=None, pp_group=None, output_dir=str(tmp_path))

    first, second, third = (_train_step(model, collector, step, _microbatches(1)) for step in (1, 2, 3))

    assert "moe/cv_mean" in first.scalars and "moe/aux_loss_mean" in first.scalars
    assert not any(key.startswith("moe_layers/") for key in first.scalars) and not first.images
    assert "moe_layers/cv/layer_02" in second.scalars and "moe_layers/aux_loss/layer_02" in second.scalars
    assert list(second.images) == ["moe/expert_load"]
    assert not any(key.startswith("moe_router") for key in (*first.scalars, *second.scalars))
    assert "moe_router/routing_balance/actual_imbalance_mean" in third.scalars
    assert "moe_router/routing_balance/topk_boundary_relative_margin_worst" in third.scalars
    assert not any(key.startswith("moe_router_layers/") for key in third.scalars) and not third.images


def test_disabled_metrics_still_drive_the_global_aux_loss(tmp_path: Path) -> None:
    model = _model(_moe_config(global_aux_loss_coeff=1e-2))
    collector = MoEMetricsConfig().build([model], dp_cp_group=None, pp_group=None, output_dir=str(tmp_path))
    assert collector.layer_labels == []

    assert _train_step(model, collector, 1, _microbatches(2)) == MoEStepMetrics()

    assert all(gate.router_step_state is None for gate in _gates(model).values())
    assert not any(tmp_path.iterdir())
    x, padding_mask = _microbatches(1)[0]
    with pytest.raises(RuntimeError, match="start_step"):
        model(x, padding_mask)


def test_tokens_per_expert_dump_holds_every_microbatch_load(tmp_path: Path) -> None:
    model = _model(_moe_config())
    calls = _record_gate_calls(model)
    collector = MoEMetricsConfig(tokens_per_expert=TokensPerExpertDumpConfig(every_steps=2)).build(
        [model], dp_cp_group=None, pp_group=None, output_dir=str(tmp_path)
    )

    assert _train_step(model, collector, 1, _microbatches(2)) == MoEStepMetrics()
    assert not (tmp_path / "tokens_per_expert_rank00000.jsonl").exists()
    for gate_calls in calls.values():
        gate_calls.clear()
    _train_step(model, collector, 2, _microbatches(2, seed=1))

    lines = [json.loads(line) for line in (tmp_path / "tokens_per_expert_rank00000.jsonl").read_text().splitlines()]
    assert [line["layer"] for line in lines] == ["2", "10", "mtp_0"]
    for line in lines:
        assert line["step"] == 2 and line["rank"] == 0
        assert line["tokens_per_expert"] == [call.load.tolist() for call in calls[line["module"]]]


def test_routing_trace_writes_decisions_and_tensors_of_the_selected_layers(tmp_path: Path) -> None:
    model = _model(_moe_config())
    calls = _record_gate_calls(model)
    trace = RoutingTraceConfig(
        every_steps=1,
        layers=(10,),
        max_tokens=5,
        save_logits=True,
        save_hidden_states=True,
        save_router_weights=True,
        output_dir=str(tmp_path / "traces"),
    )
    collector = MoEMetricsConfig(routing_trace=trace).build(
        [model], dp_cp_group=None, pp_group=None, output_dir=str(tmp_path / "unused")
    )

    _train_step(model, collector, 4, _microbatches(2))

    stem = tmp_path / "traces" / "routing_trace_rank00000"
    records = [json.loads(line) for line in stem.with_suffix(".jsonl").read_text().splitlines()]
    sidecar = stem.with_suffix(".bin").read_bytes()

    def tensor(location: dict[str, int | str | list[int]]) -> torch.Tensor:
        assert location["dtype"] == "float32"
        count = math.prod(location["shape"])
        values = np.frombuffer(sidecar, dtype=np.float32, count=count, offset=location["offset"])
        return torch.from_numpy(values.copy()).view(location["shape"])

    gate = model.get_submodule("model.layers.10.gate")
    routing = [record for record in records if record["kind"] == "routing"]
    assert [(record["layer"], record["microbatch"]) for record in routing] == [("10", 0), ("10", 1)]
    for record, call in zip(routing, calls["model.layers.10.gate"], strict=True):
        assert record["step"] == 4 and record["module"] == "model.layers.10.gate"
        assert (record["num_tokens"], record["num_experts"], record["topk"]) == (12, NUM_EXPERTS, TOPK)
        assert record["top_indices"] == call.indices[:5].tolist()
        assert record["token_mask"] == call.token_mask[:5].int().tolist()
        torch.testing.assert_close(tensor(record["hidden_states"]), call.x[:5])
        torch.testing.assert_close(tensor(record["logits"]), F.linear(call.x[:5], gate.weight).detach())
    (weight,) = [record for record in records if record["kind"] == "router_weight"]
    torch.testing.assert_close(tensor(weight["weight"]), gate.weight.detach())
    assert not (tmp_path / "unused").exists()


def test_routing_trace_rejects_unknown_layers(tmp_path: Path) -> None:
    config = MoEMetricsConfig(routing_trace=RoutingTraceConfig(every_steps=1, layers=(7,)))
    with pytest.raises(ValueError, match=r"unknown layers \['7'\]"):
        config.build([_model(_moe_config())], dp_cp_group=None, pp_group=None, output_dir=str(tmp_path))


def test_console_summary() -> None:
    assert moe_console_summary({"loss": 1.0}) is None
    metrics = {
        "moe/z_loss_mean": 2.0,
        "moe/aux_loss_mean": 1.0,
        "moe/cv_mean": 0.5,
        "moe/expert_utilization_max": 1.5,
        "moe/dead_expert_frac_mean": 0.0,
    }
    assert moe_console_summary(metrics) == (
        "moe | aux_loss 1.0000 | z_loss 2.0000 | cv_mean 0.5000 | utilization_max 1.5000 | dead_expert_frac 0.0000"
    )


def _gather(value: object) -> list[object]:
    gathered: list[object] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, value)
    return gathered


def _check_data_parallel(rank: int) -> None:
    """Two data-parallel ranks with different tokens report identical metrics of all tokens."""
    model = _model(_moe_config(seq_aux_loss_coeff=1e-2, global_aux_loss_coeff=1e-2, z_loss_coeff=1e-3), mtp=False)
    metrics_config = MoEMetricsConfig(
        enabled=True, mode="detailed", router_diagnostics=("seq_aux_decomposition", "logits")
    )
    with pytest.raises(ValueError, match="data-parallel mesh"):
        metrics_config.build([model], dp_cp_group=dist.group.WORLD, pp_group=None, output_dir="")
    mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",))
    for gate in _gates(model).values():
        gate.dp_cp_mesh = mesh
    collector = metrics_config.build([model], dp_cp_group=dist.group.WORLD, pp_group=None, output_dir="")
    calls = _record_gate_calls(model)

    step = _train_step(model, collector, 1, _microbatches(2, seed=100 + rank))
    metrics = step.scalars

    gathered_metrics = _gather(metrics)
    assert gathered_metrics[0] == gathered_metrics[1]
    heatmaps = _gather(step.images["moe/expert_load"])
    np.testing.assert_array_equal(heatmaps[0], heatmaps[1])
    all_calls = _gather(calls)
    for name, gate in _gates(model).items():
        key = name.split(".")[2].zfill(2)
        rank_calls = [ranks_calls[name] for ranks_calls in all_calls]
        load = sum(call.load for calls_of_rank in rank_calls for call in calls_of_rank)
        assert metrics[f"moe_layers/cv/layer_{key}"] == pytest.approx(_cv(load))
        weighted = {"aux_loss": 0.0, "global_aux_loss": 0.0}
        tokens = 0.0
        counts = torch.zeros(NUM_EXPERTS)
        step_tokens = torch.zeros(())
        for microbatch in range(2):
            routed = []
            for calls_of_rank in rank_calls:
                call = calls_of_rank[microbatch]
                probs = normalized_router_probs(F.linear(call.x, gate.weight), gate.score_func).detach()
                valid = call.token_mask.float()
                counts = counts + topk_indicator(probs.topk(TOPK, dim=-1).indices, NUM_EXPERTS, valid).sum(dim=0)
                step_tokens = step_tokens + valid.sum()
                routed.append((call, probs, valid))
            # The global top-k share covers every rank's microbatches of the step so far.
            fraction = counts / (TOPK * step_tokens)
            for call, probs, valid in routed:
                weighted["aux_loss"] += call.aux_loss.item() * valid.sum().item()
                weighted["global_aux_loss"] += global_aux_loss(probs, valid, fraction, None).item() * valid.sum().item()
                tokens += valid.sum().item()
        for loss_name, total in weighted.items():
            assert metrics[f"moe_layers/{loss_name}/layer_{key}"] == pytest.approx(total / tokens, rel=1e-5), loss_name
        assert math.isfinite(metrics[f"moe_router_layers/logits/sampled_median/layer_{key}"])


def _check_pipeline_parallel(rank: int) -> None:
    """Each pipeline stage holds some layers; both stages report every layer in model order."""
    model = _model(_moe_config(), backbone=(0, 1) if rank == 0 else (2, 3), mtp=rank == 1)
    calls = _record_gate_calls(model)
    collector = MoEMetricsConfig(enabled=True, mode="detailed").build(
        [model], dp_cp_group=None, pp_group=dist.group.WORLD, output_dir=""
    )
    assert collector.layer_labels == ["0", "1", "2", "3", "mtp_0"]

    metrics = _train_step(model, collector, 1, _microbatches(2, seed=7)).scalars

    gathered_metrics = _gather(metrics)
    assert gathered_metrics[0] == gathered_metrics[1]
    for name, gate_calls in calls.items():
        label = "mtp_0" if name.startswith("mtp.") else name.split(".")[2]
        assert metrics[f"moe_layers/cv/layer_{label}"] == pytest.approx(_cv(sum(call.load for call in gate_calls)))


def _check_distributed(rank: int, rendezvous: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        _check_data_parallel(rank)
        MoEAuxLossAutoScaler.main_loss_backward_scale = None
        _check_pipeline_parallel(rank)
    finally:
        dist.destroy_process_group()


def test_metrics_reduce_over_data_parallel_ranks_and_pipeline_stages(tmp_path: Path) -> None:
    mp.spawn(_check_distributed, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)
