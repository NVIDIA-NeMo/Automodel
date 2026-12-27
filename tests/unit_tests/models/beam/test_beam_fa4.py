# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Beam and the shared FA4 preprocessor must convert the window exactly once."""

import pytest
import torch

from nemo_automodel.components.attention.utils import preprocess_args_and_kwargs_for_attn
from nemo_automodel.components.models.beam.layers import window_size_for_backend
from nemo_automodel.components.models.beam.model import BeamForCausalLM

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("width", [1, 512])
def test_fa4_inclusive_left_boundary(width: int) -> None:
    q = torch.empty(1, 513, 4, 8)
    k = torch.empty(1, 513, 2, 8)
    _, _, _, kwargs = preprocess_args_and_kwargs_for_attn(
        q, k, k, None, "fa4", window_size=window_size_for_backend(width, "fa4")
    )
    assert kwargs["causal"]
    assert kwargs["window_size"] == (width - 1, None)


def test_fa4_cp_input_contract(beam_config, backend_config) -> None:
    model = BeamForCausalLM(beam_config, backend=backend_config)
    assert not model.prepare_model_inputs_for_cp({})
    model._owns_cp_attention = True
    with pytest.raises(ValueError, match="requires expert parallelism"):
        model.prepare_model_inputs_for_cp({})
    model._cp_enabled = True
    assert "cp_sharder" in model.prepare_model_inputs_for_cp({})
    for key in ("attention_mask", "padding_mask", "cu_seqlens", "_packed_seq_ids"):
        with pytest.raises(ValueError, match="unmasked BSHD"):
            model.prepare_model_inputs_for_cp({key: torch.ones(2, 8)})
    with pytest.raises(ValueError, match="packed lengths"):
        model.prepare_model_inputs_for_cp({"qkv_format": "thd"})
    with pytest.raises(ValueError, match="unmasked BSHD"):
        model(torch.zeros((2, 8), dtype=torch.long), attention_mask=torch.ones(2, 8))
    with pytest.raises(ValueError, match="global position_ids"):
        model(torch.zeros((2, 8), dtype=torch.long))


def test_packed_fa4_offsets() -> None:
    """CP cuts inside document two or on its start. The halo may see keys of document one."""
    from nemo_automodel.components.models.beam.model import _packed_fa4_offsets

    lengths = torch.tensor([[1792, 1536, 768], [2048, 2048, -1000]])
    got = _packed_fa4_offsets(lengths, lengths, local=2048, rank=1, size=2, window=512)
    assert got["cu_seqlens_q"].tolist() == [0, 0, 1280, 2048, 2048, 4096, 4096]
    assert got["cu_seqlens_kv"].tolist() == [0, 1792, 3328, 4096, 6144, 8192, 8192]
    assert got["cu_seqlens_halo"].tolist() == [0, 255, 1791, 2559, 3070, 5118, 5118]
    assert all(t.dtype == torch.int32 for t in got.values())
    with pytest.raises(ValueError, match="unpadded"):
        _packed_fa4_offsets(lengths - 1, lengths, local=2048, rank=0, size=2, window=512)
    with pytest.raises(ValueError, match="unpadded"):
        _packed_fa4_offsets(lengths, lengths, local=2050, rank=0, size=2, window=512)
    for invalid in (lengths[:, :0], lengths[:1]):
        with pytest.raises(ValueError, match="matching nonempty"):
            _packed_fa4_offsets(lengths, invalid, local=2048, rank=0, size=2, window=512)
