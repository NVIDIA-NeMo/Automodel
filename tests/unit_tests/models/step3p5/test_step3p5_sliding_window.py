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

"""Step-3.5 sliding window: 512 visible keys including the query, on every attention backend."""

import pytest
import torch

import nemo_automodel.components.models.step3p5.layers as layers_module
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.step3p5.layers import Step3p5Attention

from .test_step3p5_layers import MockStep3p5Config

WINDOW = 512  # sliding_window of the released Step-3.5-Flash and Step-3.7-Flash configs


def _sliding_attention(attn: str) -> Step3p5Attention:
    config = MockStep3p5Config(sliding_window=WINDOW)
    return Step3p5Attention(config, layer_idx=1, backend=BackendConfig(attn=attn, linear="torch", rope_fusion=False))


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("backend", "wrapper_window", "kernel_window"),
    [("te", (511, 0), (511, 0)), ("fa4", (512, 0), (511, None)), ("sdpa", (512, 0), None)],
)
def test_sliding_window_512_reaches_kernel_as_left_distance_511(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    wrapper_window: tuple[int, int],
    kernel_window: tuple[int, int | None] | None,
) -> None:
    """512 visible keys including the query is a left distance of 511 for the TE and FA4 kernels.

    The shared wrapper takes the key count for SDPA (mask) and FA4, and the distance for TE.
    """
    wrapper_windows: list[tuple[int, int]] = []
    kernel_windows: list[tuple[int, int | None] | None] = []
    preprocess = layers_module.preprocess_args_and_kwargs_for_attn

    def recording_preprocess(q, k, v, attention_mask, attn_impl, **kwargs):
        wrapper_windows.append(kwargs["window_size"])
        return preprocess(q, k, v, attention_mask, attn_impl, **kwargs)

    def kernel(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs) -> torch.Tensor:
        kernel_windows.append(kwargs.get("window_size"))
        return q

    monkeypatch.setattr(layers_module, "initialize_attn_module_and_func", lambda **kwargs: (None, kernel))
    monkeypatch.setattr(layers_module, "preprocess_args_and_kwargs_for_attn", recording_preprocess)
    monkeypatch.setattr(layers_module, "apply_rotary_emb_qk", lambda q, k, *args, **kwargs: (q, k))
    attention = _sliding_attention(backend).float()
    attention(torch.zeros(1, 2, 64), freqs_cis=torch.zeros(1, 2, 16))
    assert wrapper_windows == [wrapper_window]
    assert kernel_windows == [kernel_window]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the CUDA TE kernel")
@pytest.mark.parametrize("layout", ["bshd", "thd"])
def test_te_sliding_window_key_coverage(layout: str) -> None:
    """On the TE kernel, query p attends exactly the 512 keys p-511..p."""
    pytest.importorskip("transformer_engine")
    seq = WINDOW + 3
    attention = _sliding_attention("te").cuda()
    # Zero queries and keys give uniform attention; value and output keep channel 0 only.
    with torch.no_grad():
        for projection in (attention.q_proj, attention.k_proj, attention.v_proj, attention.o_proj):
            projection.weight.zero_()
        attention.v_proj.weight[0, 0] = 1
        attention.o_proj.weight[0, 0] = 1
    # Document j marks only key j, so its output at query p is nonzero iff p attends j.
    x = torch.zeros(seq, seq, 64, dtype=torch.bfloat16, device="cuda")
    x[torch.arange(seq), torch.arange(seq), 0] = 1
    freqs_cis = torch.zeros(seq, seq, 16, device="cuda")
    metadata = {}
    if layout == "thd":
        x, freqs_cis = x.flatten(0, 1), freqs_cis.flatten(0, 1)
        metadata = dict(
            cu_seqlens=torch.arange(0, seq * seq + 1, seq, dtype=torch.int32, device="cuda"), max_seqlen=seq
        )
    with torch.no_grad():
        attended = attention(x, freqs_cis=freqs_cis, **metadata).reshape(seq, seq, -1)[..., 0] != 0  # [key, query]
    key, query = torch.arange(seq, device="cuda")[:, None], torch.arange(seq, device="cuda")[None, :]
    expected = (key <= query) & (key > query - WINDOW)
    assert (attended != expected).nonzero().tolist() == []  # [key, query] pairs that differ


@pytest.mark.cpu_only
def test_sdpa_window_preserves_document_boundaries() -> None:
    from nemo_automodel.components.models.common.packed_seq import indexed_mask_to_4d_block_causal

    torch.manual_seed(42)
    config = MockStep3p5Config(sliding_window=4)
    attention = Step3p5Attention(
        config, layer_idx=1, backend=BackendConfig(attn="sdpa", linear="torch", rope_fusion=False)
    ).float()
    x = torch.randn(1, 14, config.hidden_size)
    positions = torch.arange(7)[None]
    ids = torch.tensor([[1] * 7 + [2] * 7])
    mask = indexed_mask_to_4d_block_causal(ids)
    packed = attention(x, freqs_cis=None, attention_mask=mask, _packed_seq_ids=ids, position_ids=positions.repeat(1, 2))
    alone = torch.cat([attention(doc, freqs_cis=None, position_ids=positions) for doc in x.chunk(2, dim=1)], dim=1)
    torch.testing.assert_close(packed, alone)
