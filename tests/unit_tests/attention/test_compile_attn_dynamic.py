# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

"""Regression tests: SDPA compiles with fullgraph=True, and compile_attn / CompileConfig use dynamic=None."""

from unittest.mock import patch

import pytest
import torch

from nemo_automodel.components.attention.utils import initialize_attn_module_and_func
from nemo_automodel.components.models.common import BackendConfig

SEQ_LENS = [8, 12, 16, 20, 24, 28, 32, 36, 40, 44]
DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
]
SDPA = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch", rope_fusion=False, compile_attn=True)


def _unique_graphs() -> int:
    return torch._dynamo.utils.counters["stats"].get("unique_graphs", 0)


def _attention(kind: str):
    if kind == "qwen3_moe":
        from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig

        from nemo_automodel.components.models.qwen3_moe.layers import Qwen3MoeAttention

        cfg = Qwen3MoeConfig(
            vocab_size=128, hidden_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2
        )
        cfg.head_dim = 16
        return Qwen3MoeAttention(cfg, SDPA).float(), Qwen3MoeAttention._forward_impl
    from transformers.models.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config

    from nemo_automodel.components.models.deepseek_v3.layers import MLA

    cfg = DeepseekV3Config(
        hidden_size=128,
        num_attention_heads=4,
        q_lora_rank=None,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
    )
    mla = MLA(cfg, SDPA, latent_norm_eps=1e-6).float()
    return mla, mla._forward_impl


def _freqs(kind: str, seq_len: int) -> torch.Tensor:
    angles = torch.rand(2, seq_len, 8, device="cuda")
    if kind == "deepseek_v3":
        return torch.polar(torch.ones_like(angles), angles)
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


def _assert_no_recompile_after_step2(graphs: list[int]) -> None:
    assert graphs[1:] == [graphs[1]] * (len(graphs) - 1), f"recompiled after generalization: {graphs}"


@pytest.mark.parametrize("device", DEVICES)
def test_sdpa_attn_func_compiles_fullgraph(device: str) -> None:
    _, attn_func = initialize_attn_module_and_func(
        attn_impl="sdpa", num_attention_heads=4, num_qk_channels=16, num_v_channels=16, softmax_scale=16**-0.5
    )
    torch._dynamo.reset()
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 32, 16, device=device, requires_grad=True) for _ in range(3))
    ref = [t.detach().clone().requires_grad_() for t in (q, k, v)]

    out = torch.compile(attn_func, fullgraph=True)(q, k, v)
    expected = attn_func(*ref)
    out.float().square().sum().backward()
    expected.float().square().sum().backward()

    torch.testing.assert_close(out, expected)
    for t, r in zip((q, k, v), ref):
        torch.testing.assert_close(t.grad, r.grad)


@pytest.mark.parametrize("kind", ["qwen3_moe", "deepseek_v3"])
def test_sdpa_compile_attn_uses_default_shape_policy(kind: str) -> None:
    with patch("torch.compile", side_effect=lambda fn, **kwargs: fn) as compile_fn:
        _, target = _attention(kind)
    calls = [c for c in compile_fn.call_args_list if c.args and c.args[0] == target]
    assert [c.kwargs for c in calls] == [{"fullgraph": True, "dynamic": None}]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("kind", ["qwen3_moe", "deepseek_v3"])
def test_sdpa_compile_attn_generalizes_over_sequence_lengths(kind: str) -> None:
    module = _attention(kind)[0].cuda()
    hidden = 64 if kind == "qwen3_moe" else 128
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    graphs = []
    for seq_len in SEQ_LENS:
        x = torch.randn(2, seq_len, hidden, device="cuda", requires_grad=True)
        module(x, freqs_cis=_freqs(kind, seq_len)).float().square().mean().backward()
        assert torch.isfinite(x.grad).all()
        graphs.append(_unique_graphs())
    _assert_no_recompile_after_step2(graphs)


class _RowLinear(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(16, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).relu()


def test_compile_config_default_generalizes_over_sequence_lengths() -> None:
    from nemo_automodel.components.utils.compile_utils import CompileConfig, compile_model

    model = compile_model(_RowLinear(), CompileConfig(enabled=True))
    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    graphs = []
    for seq_len in SEQ_LENS:
        x = torch.randn(2, seq_len, 16, requires_grad=True)
        model(x).square().mean().backward()
        graphs.append(_unique_graphs())
    _assert_no_recompile_after_step2(graphs)
