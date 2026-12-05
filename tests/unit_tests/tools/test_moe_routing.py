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

"""Reading routing traces written by training and analyzing their concentration and predictability."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import Gate
from nemo_automodel.components.moe.router_metrics import MoEMetricsConfig, RoutingTraceConfig
from tools.moe_routing.analyze import ExpertFrequency, expert_frequencies, main, predictability
from tools.moe_routing.trace import RouterWeight, RoutingRecord, RoutingTrace, read_routing_trace

pytestmark = pytest.mark.cpu_only

DIM = 8
NUM_EXPERTS = 6
TOPK = 2


def _gate() -> nn.ModuleDict:
    config = MoEConfig(
        n_routed_experts=NUM_EXPERTS,
        n_shared_experts=0,
        n_activated_experts=TOPK,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=DIM,
        inter_dim=16,
        moe_inter_dim=16,
        norm_topk_prob=False,
        dtype=torch.float32,
    )
    gate = Gate(config)
    with torch.no_grad():
        gate.weight.normal_()
    return nn.ModuleDict({"gate": gate})


class _Routers(nn.Module):
    """Backbone routers ``layers.0`` and ``layers.1`` and a multi-token-prediction router."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.layers = nn.ModuleDict({"0": _gate(), "1": _gate()})
        self.mtp = nn.ModuleDict({"layers": nn.ModuleDict({"0": _gate()})})

    def forward(self, x: torch.Tensor, token_mask: torch.Tensor) -> list[torch.Tensor]:
        """Route the tokens through every router, perturbing them between layers.

        Args:
            x: Tensor of shape [tokens, hidden].
            token_mask: Boolean tensor of shape [tokens]; true for valid tokens.

        Returns:
            Each layer's routed experts, integer tensors of shape [tokens, K].
        """
        routed = []
        for block in [*self.layers.values(), *self.mtp["layers"].values()]:
            _, indices, _ = block["gate"](x, token_mask, None)
            routed.append(indices)
            x = torch.tanh(x + 0.3 * x.roll(1, dims=-1))
        return routed


def _write_trace(directory: Path) -> tuple[_Routers, list[list[torch.Tensor]], list[torch.Tensor]]:
    """Trace two microbatches of step 3 with every tensor; returns the model, routed experts and masks."""
    model = _Routers().train()
    trace = RoutingTraceConfig(
        every_steps=3, max_tokens=8, save_logits=True, save_hidden_states=True, save_router_weights=True
    )
    collector = MoEMetricsConfig(routing_trace=trace).build(
        [model], dp_cp_group=None, pp_group=None, output_dir=str(directory)
    )
    generator = torch.Generator().manual_seed(1)
    routed, masks = [], []
    collector.start_step(3)
    for padding in (0, 3):
        token_mask = torch.arange(10) < 10 - padding
        routed.append(model(torch.randn(10, DIM, generator=generator), token_mask))
        masks.append(token_mask)
    collector.finish_step(3)
    return model, routed, masks


def test_reader_returns_what_training_traced(tmp_path: Path) -> None:
    model, routed, masks = _write_trace(tmp_path)

    trace = read_routing_trace(tmp_path)

    layers = ["0", "1", "mtp_0"]
    assert [(record.layer, record.microbatch) for record in trace.routing] == [
        (layer, microbatch) for layer in layers for microbatch in (0, 1)
    ]
    for record in trace.routing:
        assert (record.step, record.rank, record.num_tokens, record.num_experts) == (3, 0, 10, NUM_EXPERTS)
        np.testing.assert_array_equal(record.top_indices, routed[record.microbatch][layers.index(record.layer)][:8])
        np.testing.assert_array_equal(record.token_mask, masks[record.microbatch][:8].numpy())
        assert record.logits.shape == (8, NUM_EXPERTS) and record.hidden_states.shape == (8, DIM)
    weight = model.layers["1"]["gate"].weight.detach().numpy()
    np.testing.assert_array_equal(trace.router_weights[(3, "1")].weight, weight)
    first = trace.routing[0]
    np.testing.assert_allclose(first.logits, first.hidden_states @ trace.router_weights[(3, "0")].weight.T, rtol=1e-5)


def test_expert_frequencies_count_valid_routed_slots_in_model_order(tmp_path: Path) -> None:
    _, routed, masks = _write_trace(tmp_path)

    frequencies = expert_frequencies(read_routing_trace(tmp_path))

    assert [(frequency.step, frequency.layer) for frequency in frequencies] == [(3, "0"), (3, "1"), (3, "mtp_0")]
    for layer_index, frequency in enumerate(frequencies):
        expected = sum(
            np.bincount(routed[microbatch][layer_index][:8][masks[microbatch][:8]].numpy().ravel(), minlength=6)
            for microbatch in (0, 1)
        )
        np.testing.assert_array_equal(frequency.counts, expected)


def test_coverage_of_the_most_used_experts() -> None:
    frequency = ExpertFrequency(step=0, layer="0", counts=np.array([1, 6, 1, 2]))
    assert frequency.coverage(1) == pytest.approx(0.6)
    assert frequency.coverage(2) == pytest.approx(0.8)
    assert frequency.coverage(4) == pytest.approx(1.0)
    assert np.isnan(ExpertFrequency(step=0, layer="0", counts=np.zeros(4, dtype=np.int64)).coverage(1))


def _record(layer: str, hidden_states: np.ndarray, routed: np.ndarray, logits: np.ndarray | None) -> RoutingRecord:
    """Build a step-0, rank-0 record of every token of one layer.

    Args:
        layer: Layer label.
        hidden_states: Float32 array of shape [tokens, hidden] of router inputs.
        routed: Integer array of shape [tokens, K] of routed experts.
        logits: Float32 array of shape [tokens, E] of router logits, or ``None``.

    Returns:
        The record.
    """
    return RoutingRecord(
        step=0,
        layer=layer,
        module=f"model.layers.{layer}.mlp.gate",
        rank=0,
        microbatch=0,
        num_tokens=hidden_states.shape[0],
        num_experts=NUM_EXPERTS,
        token_mask=np.ones(hidden_states.shape[0], dtype=bool),
        top_indices=routed,
        logits=logits,
        hidden_states=hidden_states,
    )


@pytest.mark.parametrize("bias_scale", [0.0, 3.0], ids=["unbiased_gate", "expert_bias"])
def test_identical_router_inputs_make_routing_fully_predictable(bias_scale: float) -> None:
    rng = np.random.default_rng(0)
    hidden_states = rng.standard_normal((16, DIM)).astype(np.float32)
    weight = rng.standard_normal((NUM_EXPERTS, DIM)).astype(np.float32)
    logits = hidden_states @ weight.T
    # A gate with an expert bias routes on logits + bias: its routed experts leave the logits'
    # top-k, and the exact prediction below must still score 1.
    bias = bias_scale * rng.standard_normal(NUM_EXPERTS).astype(np.float32)
    routed = np.argsort(-(logits + bias), axis=1)[:, :TOPK]
    if bias_scale:
        assert (np.sort(routed, axis=1) != np.sort(np.argsort(-logits, axis=1)[:, :TOPK], axis=1)).any()
    trace = RoutingTrace(
        routing=(
            _record("0", hidden_states, routed, None),
            # Layer 1 sees the same router input: its own router applied to layer 0's input is exact.
            _record("1", hidden_states, routed, logits),
        ),
        router_weights={(0, "1"): RouterWeight(step=0, layer="1", module="model.layers.1.mlp.gate", weight=weight)},
    )

    (result,) = predictability(trace)

    assert (result.layer, result.previous_layer, result.tokens) == ("1", "0", 16)
    for value in (result.cosine, result.pearson, result.spearman, result.hot_overlap):
        assert value == pytest.approx(1.0)


def test_cli_writes_the_three_tables(tmp_path: Path) -> None:
    _write_trace(tmp_path / "trace")

    assert main([str(tmp_path / "trace"), "--output-dir", str(tmp_path / "out"), "--top-n", "1", "3", "9"]) == 0

    def rows(name: str) -> list[dict[str, str]]:
        with (tmp_path / "out" / name).open() as table:
            return list(csv.DictReader(table))

    assert len(rows("expert_frequency.csv")) == 3 * NUM_EXPERTS
    concentration = rows("concentration.csv")
    # top_n = 9 exceeds the 6 experts and is skipped.
    assert [(row["layer"], row["top_n"]) for row in concentration] == [
        (layer, top_n) for layer in ("0", "1", "mtp_0") for top_n in ("1", "3")
    ]
    assert all(float(row["coverage"]) >= float(row["uniform_coverage"]) for row in concentration)
    (prediction,) = rows("predictability.csv")
    assert (prediction["layer"], prediction["previous_layer"], prediction["tokens"]) == ("1", "0", "15")
    for column in ("cosine", "pearson", "spearman"):
        assert -1.0 <= float(prediction[column]) <= 1.0
    assert 0.0 <= float(prediction["hot_overlap"]) <= 1.0
