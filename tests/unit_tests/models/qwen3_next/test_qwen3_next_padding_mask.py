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

"""CPU unit tests for Qwen3-Next Block 4D packed mask padding derivation."""

from __future__ import annotations

from unittest.mock import MagicMock

import torch

from nemo_automodel.components.models.qwen3_next.model import Block


def _make_full_attention_block() -> tuple[Block, dict[str, torch.Tensor | None]]:
    """Build a minimal full-attention ``Block`` that records MLP ``padding_mask``.

    Returns:
        Tuple ``(block, captured)`` where ``block`` stubs ``self_attn`` and norms,
        and ``captured`` stores the ``padding_mask`` passed to ``_mlp``.
    """
    block = Block.__new__(Block)
    torch.nn.Module.__init__(block)
    block.layer_type = "full_attention"
    block.input_layernorm = torch.nn.Identity()
    block.post_attention_layernorm = torch.nn.Identity()
    block.self_attn = MagicMock(side_effect=lambda x, **_kwargs: torch.zeros_like(x))
    captured: dict[str, torch.Tensor | None] = {}

    def _mock_mlp(*, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Record the MLP ``padding_mask`` and return a zero residual tensor.

        Args:
            x: Post-attention hidden states of shape ``[batch, sequence, hidden]``.
            padding_mask: Optional boolean padding mask of shape ``[batch, sequence]``.

        Returns:
            Zero tensor of shape ``[batch, sequence, hidden]`` matching ``x``.
        """
        captured["padding_mask"] = padding_mask
        return torch.zeros_like(x)

    block._mlp = _mock_mlp
    return block, captured


def test_block_forward_derives_2d_padding_mask_from_4d_attention_mask():
    block, captured = _make_full_attention_block()

    # [B=2, 1, S=4, S=4] block-causal mask: batch 0 has token 3 padded; batch 1 has tokens 2,3 padded.
    mask_4d = torch.zeros(2, 1, 4, 4, dtype=torch.bool)
    mask_4d[0, 0, :3, :3] = torch.tril(torch.ones(3, 3, dtype=torch.bool))
    mask_4d[1, 0, :2, :2] = torch.tril(torch.ones(2, 2, dtype=torch.bool))

    x = torch.randn(2, 4, 8)
    freqs_cis = torch.randn(2, 4, 4)
    out = block.forward(x, freqs_cis=freqs_cis, attention_mask=mask_4d)

    assert out.shape == x.shape
    expected_padding = torch.tensor([[False, False, False, True], [False, False, True, True]])
    assert captured["padding_mask"] is not None
    assert captured["padding_mask"].shape == (2, 4)
    assert torch.equal(captured["padding_mask"], expected_padding)


def test_block_forward_derives_2d_padding_mask_from_4d_float_additive_mask():
    block, captured = _make_full_attention_block()

    # [B=2, 1, S=4, S=4] additive float mask: >= 0.0 = attend (including positive bias), -inf = masked.
    mask_4d = torch.full((2, 1, 4, 4), float("-inf"), dtype=torch.float32)
    mask_4d[0, 0, :3, :3] = torch.triu(torch.full((3, 3), float("-inf")), diagonal=1)
    mask_4d[1, 0, :2, :2] = torch.triu(torch.full((2, 2), float("-inf")), diagonal=1)
    # Include a positive diagonal value so ``diag < 0`` is distinguished from ``diag != 0``.
    mask_4d[0, 0, 1, 1] = 1.0

    x = torch.randn(2, 4, 8)
    freqs_cis = torch.randn(2, 4, 4)
    out = block.forward(x, freqs_cis=freqs_cis, attention_mask=mask_4d)

    assert out.shape == x.shape
    expected_padding = torch.tensor([[False, False, False, True], [False, False, True, True]])
    assert captured["padding_mask"] is not None
    assert captured["padding_mask"].shape == (2, 4)
    assert torch.equal(captured["padding_mask"], expected_padding)


def test_block_forward_skips_padding_mask_derivation_when_disabled():
    block, captured = _make_full_attention_block()
    mask_4d = torch.tril(torch.ones(1, 1, 4, 4, dtype=torch.bool))
    x = torch.randn(1, 4, 8)
    freqs_cis = torch.randn(1, 4, 4)

    out = block.forward(x, freqs_cis=freqs_cis, attention_mask=mask_4d, derive_padding_mask=False)

    assert out.shape == x.shape
    assert captured["padding_mask"] is None
