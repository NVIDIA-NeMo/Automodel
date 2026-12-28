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

"""D1 short convolution: its own uncached chain and the paths it hands to Transformers."""

import importlib.util
import inspect

import pytest
import torch
from transformers import Lfm2Config
from transformers.cache_utils import DynamicCache
from transformers.models.lfm2 import modeling_lfm2
from transformers.models.lfm2.modeling_lfm2 import Lfm2ShortConv

from nemo_automodel.components.models.d1.causal import D1CausalShortConv

HIDDEN = 8
KERNEL = 3
SEQUENCE = 11


def tiny_config() -> Lfm2Config:
    return Lfm2Config(
        vocab_size=32,
        hidden_size=HIDDEN,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        layer_types=["conv"],
        conv_L_cache=KERNEL,
        conv_bias=True,
        block_auto_adjust_ff_dim=False,
    )


def build_inputs(device: torch.device) -> tuple[D1CausalShortConv, torch.Tensor]:
    """Wrap a randomly initialized Transformers short convolution and draw its input.

    Returns:
        The wrapped layer and a Tensor of shape [batch, sequence, hidden].
    """
    torch.manual_seed(2207)
    layer = D1CausalShortConv(Lfm2ShortConv(tiny_config(), 0)).eval().to(device)
    return layer, torch.randn(2, SEQUENCE, HIDDEN, device=device)


def tap_sum_reference(layer: D1CausalShortConv, hidden_states: torch.Tensor, segment_starts: list[int]) -> torch.Tensor:
    """Gated causal convolution written as an explicit sum over kernel taps.

    A tap contributes only when its source position lies in the same segment,
    so every segment starts from an empty history.

    Args:
        layer: Layer supplying the projection and depthwise kernel weights.
        hidden_states: Tensor of shape [batch, sequence, hidden].
        segment_starts: First position of each segment, shared by all rows.

    Returns:
        Tensor of shape [batch, sequence, hidden].
    """
    input_gate, output_gate, values = (hidden_states @ layer.in_proj.weight.T + layer.in_proj.bias).chunk(3, dim=-1)
    gated = input_gate * values
    taps = layer.conv.weight[:, 0]
    mixed = layer.conv.bias.expand_as(gated).clone()
    for position in range(hidden_states.shape[1]):
        start = max(boundary for boundary in segment_starts if boundary <= position)
        for tap in range(KERNEL):
            source = position - (KERNEL - 1) + tap
            if source >= start:
                mixed[:, position] += taps[:, tap] * gated[:, source]
    return (output_gate * mixed) @ layer.out_proj.weight.T + layer.out_proj.bias


def use_hf_pytorch_convolution_on_cpu(monkeypatch: pytest.MonkeyPatch, device: torch.device) -> None:
    """Select HF's own PyTorch bodies on CPU, where an installed causal-conv1d CUDA extension cannot run."""
    if device.type == "cpu":
        for name in ("causal_conv1d_fn", "causal_conv1d_update"):
            monkeypatch.setattr(modeling_lfm2, name, inspect.unwrap(getattr(modeling_lfm2, name)))


def test_uncached_chain_matches_tap_sum() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layer, hidden_states = build_inputs(device)
    with torch.no_grad():
        actual = layer(hidden_states)
    torch.testing.assert_close(actual, tap_sum_reference(layer, hidden_states, [0]), atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("prefill", [1, 5])
def test_cached_decoding_matches_whole_sequence(prefill: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A prefill chunk followed by single tokens reproduces the uncached sequence."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_hf_pytorch_convolution_on_cpu(monkeypatch, device)
    layer, hidden_states = build_inputs(device)
    cache = DynamicCache(config=layer.config)
    with torch.no_grad():
        chunks = [layer(hidden_states[:, :prefill], cache)]
        chunks += [layer(hidden_states[:, step : step + 1], cache) for step in range(prefill, SEQUENCE)]
    expected = tap_sum_reference(layer, hidden_states, [0])
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected, atol=2e-6, rtol=2e-5)


def test_sequence_ids_reach_hf_convolution_by_keyword(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks the hand-off only; the stand-in below does not separate packed sequences."""
    layer, hidden_states = build_inputs(torch.device("cpu"))
    seq_idx = torch.tensor([[0] * 5 + [1] * 2 + [2] * 4] * 2, dtype=torch.int32)
    hf_pytorch_convolution = inspect.unwrap(modeling_lfm2.causal_conv1d_fn)
    received = []

    def convolution(
        gated: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, **kwargs: torch.Tensor
    ) -> torch.Tensor:
        """Record the keywords HF forwards, then run its PyTorch convolution.

        Args:
            gated: Tensor of shape [batch, hidden, sequence].
            weight: Tensor of shape [hidden, kernel].
            bias: Tensor of shape [hidden].
            **kwargs: Forwarded keywords. seq_idx is an integer Tensor of shape [batch, sequence] containing
                packed-sequence IDs.

        Returns:
            Tensor of shape [batch, hidden, sequence].
        """
        received.append(kwargs)
        return hf_pytorch_convolution(gated, weight, bias)

    monkeypatch.setattr(modeling_lfm2, "causal_conv1d_fn", convolution)
    with torch.no_grad():
        output = layer(hidden_states, seq_idx=seq_idx)
    assert output.shape == hidden_states.shape
    assert len(received) == 1
    assert received[0].keys() == {"seq_idx"}
    assert received[0]["seq_idx"] is seq_idx


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("causal_conv1d") is None,
    reason="Transformers separates packed sequences only in the causal-conv1d CUDA kernel",
)
def test_sequence_ids_restart_convolution_at_each_segment() -> None:
    layer, hidden_states = build_inputs(torch.device("cuda"))
    segment_starts = [0, 5, 7]
    seq_idx = torch.tensor([[0] * 5 + [1] * 2 + [2] * 4] * 2, dtype=torch.int32, device="cuda")
    with torch.no_grad():
        actual = layer(hidden_states, seq_idx=seq_idx)
    expected = tap_sum_reference(layer, hidden_states, segment_starts)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert not torch.allclose(expected, tap_sum_reference(layer, hidden_states, [0]), atol=1e-3)
