# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Test flash attention packing integration.

Verifies that:
1. get_unpad_data correctly extracts per-document cu_seqlens from indexed masks
2. neat_packed_vlm_collater returns the right metadata per attn_implementation
"""

import pytest
import torch

from nemo_automodel.components.models.common.packing import get_packing_capabilities


def test_get_seqlens_in_batch():
    from nemo_automodel.components.datasets.packing import get_seqlens_in_batch

    mask = torch.tensor(
        [
            [1, 1, 2, 2, 2, 0],
            [1, 2, 2, 3, 3, 3],
        ]
    )
    seqlens = get_seqlens_in_batch(mask)
    assert seqlens.tolist() == [2, 3, 1, 2, 3]


def test_get_unpad_data():
    from nemo_automodel.components.datasets.packing import get_unpad_data

    mask = torch.tensor(
        [
            [1, 1, 2, 2, 2, 0],
            [1, 2, 2, 3, 3, 3],
        ]
    )
    indices, cu_seqlens, max_seqlen = get_unpad_data(mask)

    assert indices.tolist() == [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11]
    assert cu_seqlens.tolist() == [0, 2, 5, 6, 8, 11]
    assert max_seqlen == 3


def test_get_unpad_data_single_doc():
    """Single document per batch element (no packing)."""
    from nemo_automodel.components.datasets.packing import get_unpad_data

    mask = torch.tensor([[1, 1, 1, 1, 0, 0]])
    indices, cu_seqlens, max_seqlen = get_unpad_data(mask)

    assert indices.tolist() == [0, 1, 2, 3]
    assert cu_seqlens.tolist() == [0, 4]
    assert max_seqlen == 4


@pytest.mark.parametrize("impl", ["flash_attention_2", "flash_attention_3", "flash_attention_4"])
def test_collater_flash_keeps_document_ids_for_model_entry(impl):
    """Flash collation retains compact boundaries without a mask or flat offsets."""
    from nemo_automodel.components.datasets.vlm.collate_fns import neat_packed_vlm_collater

    batch = [
        {
            "input_ids": torch.tensor([10, 20, 30, 40, 50]),
            "labels": torch.tensor([-100, 20, 30, 40, 50]),
            "attention_mask": torch.tensor([1, 1, 2, 2, 2]),
            "position_ids": torch.tensor([0, 1, 0, 1, 2]),
            "n_images": 0,
            "n_videos": 0,
        },
    ]
    result = neat_packed_vlm_collater(batch, packing=get_packing_capabilities(impl))
    # No attention_mask so HF takes the varlen-kwargs branch.
    assert "attention_mask" not in result
    assert "cu_seq_lens_q" not in result
    flash = get_packing_capabilities(impl).prepare_attention_inputs(result["_packed_seq_ids"])
    # doc1 (2) + doc2 (3) span the 5 flattened tokens with no padding.
    assert flash["cu_seq_lens_q"].tolist() == [0, 2, 5]
    assert flash["max_length_q"] == 3
    # Per-document ids preserved for downstream consumers.
    assert result["_packed_seq_ids"][0].tolist() == [1, 1, 2, 2, 2]


@pytest.mark.cpu_only
@pytest.mark.parametrize("family", ["nas", "flash"])
def test_legacy_nemotron_root_receives_collated_flash_metadata(family):
    from transformers import LlamaConfig, LlamaForCausalLM

    from nemo_automodel.components.datasets.utils import neat_packed_collater
    from nemo_automodel.components.models.common.packing import configure_packing
    from nemo_automodel.components.models.nemotron_flash import packing as flash_packing
    from nemo_automodel.components.models.nemotron_nas import packing as nas_packing
    from nemo_automodel.components.training.batch import move_batch_to_device
    from nemo_automodel.components.utils.model_utils import filter_forward_kwargs

    # Stand in for the remote checkpoint while running its real root adapter.
    model = LlamaForCausalLM(
        LlamaConfig(vocab_size=16, hidden_size=8, intermediate_size=16, num_attention_heads=2, num_hidden_layers=1)
    )
    if family == "nas":
        model.model._update_causal_mask = lambda *args, **kwargs: None
    else:
        model.model._attn_implementation = "flash_attention_2"
        model.config.layer_types = ["a"]
    adapter = nas_packing if family == "nas" else flash_packing
    parameter_names = set(model.state_dict())
    adapter.apply_packing_adapters(model)
    assert set(model.state_dict()) == parameter_names
    model._nemo_unpacked_forward = lambda **kwargs: kwargs["attention_mask"]

    contract = configure_packing("flash_attention_2", model=model)
    batch = neat_packed_collater(
        [
            {
                "input_ids": [1, 2, 3, 4, 5, 0],
                "labels": [2, -100, 4, 5, -100, -100],
                "position_ids": [0, 1, 0, 1, 2, 0],
                "attention_mask": [1, 1, 2, 2, 2, 0],
            }
        ],
        packing=contract,
    )
    batch.pop("labels")
    batch = move_batch_to_device(batch, torch.device("cpu"))
    metadata = model(**filter_forward_kwargs(model, batch))
    if family == "nas":
        assert metadata.cu_q.tolist() == metadata.cu_k.tolist() == [0, 2, 5, 6]
        assert metadata.max_q == metadata.max_k == 3
    else:
        assert metadata.indices.tolist() == [[0, 1, 2, 3, 4, -1]]
        assert metadata.cu.tolist() == [[0, 2, 5]]
        assert metadata.maximum == 3
    assert model(input_ids=batch["input_ids"]) is None


def test_collater_sdpa_returns_4d_mask():
    """With sdpa, collater should return 4D block-causal mask."""
    from nemo_automodel.components.datasets.vlm.collate_fns import neat_packed_vlm_collater

    batch = [
        {
            "input_ids": torch.tensor([10, 20, 30, 40, 50]),
            "labels": torch.tensor([-100, 20, 30, 40, 50]),
            "attention_mask": torch.tensor([1, 1, 2, 2, 2]),
            "position_ids": torch.tensor([0, 1, 0, 1, 2]),
            "n_images": 0,
            "n_videos": 0,
        },
    ]
    result = neat_packed_vlm_collater(batch, attn_implementation="sdpa", packing=get_packing_capabilities("sdpa"))
    assert result["attention_mask"].ndim == 4  # [B, 1, S, S]
    assert result["attention_mask"].shape == (1, 1, 5, 5)


def test_neat_packing_installs_no_global_patch():
    """Neat packing must not monkeypatch transformers' private _get_unpad_data."""
    import transformers.modeling_flash_attention_utils as flash_utils

    from nemo_automodel.components.models.common.packing import validate_flash_packing_support

    original_fn = flash_utils._get_unpad_data
    validate_flash_packing_support(attn_implementation="flash_attention_2")
    assert flash_utils._get_unpad_data is original_fn


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_flash_varlen_with_indexed_mask():
    """End-to-end: verify flash_attn_varlen_func works with our cu_seqlens."""
    try:
        from flash_attn import flash_attn_varlen_func
    except ImportError:
        pytest.skip("flash_attn not installed")

    from nemo_automodel.components.datasets.packing import get_unpad_data

    B, S, H, D = 1, 12, 4, 64
    num_docs = 3
    doc_len = S // num_docs

    # Build indexed mask
    mask = torch.zeros(B, S, dtype=torch.long, device="cuda")
    for i in range(num_docs):
        mask[0, i * doc_len : (i + 1) * doc_len] = i + 1

    indices, cu_seqlens, max_seqlen = get_unpad_data(mask)

    # Create Q, K, V
    q = torch.randn(B * S, H, D, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(B * S, H, D, dtype=torch.bfloat16, device="cuda")
    v = torch.randn(B * S, H, D, dtype=torch.bfloat16, device="cuda")

    # Should not raise
    out = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens.to("cuda"),
        cu_seqlens_k=cu_seqlens.to("cuda"),
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        causal=True,
    )
    assert out.shape == (B * S, H, D)


def test_collater_native_fa4_emits_varlen_metadata():
    """Native FA4 receives the unpadding metadata consumed by its BSHD adapter."""
    from nemo_automodel.components.datasets.vlm.collate_fns import neat_packed_vlm_collater

    batch = [
        {
            "input_ids": torch.tensor([10, 20, 30, 40, 50]),
            "labels": torch.tensor([-100, 20, 30, 40, 50]),
            "attention_mask": torch.tensor([1, 1, 2, 2, 2]),
            "position_ids": torch.tensor([0, 1, 0, 1, 2]),
            "n_images": 0,
            "n_videos": 0,
        },
        {
            "input_ids": torch.tensor([60, 70, 80]),
            "labels": torch.tensor([-100, 70, 80]),
            "attention_mask": torch.tensor([1, 1, 1]),
            "position_ids": torch.tensor([0, 1, 2]),
            "n_images": 0,
            "n_videos": 0,
        },
    ]

    result = neat_packed_vlm_collater(
        batch,
        packing=get_packing_capabilities(
            "fa4",
            model=type("NativeFA4Consumer", (), {"_uses_native_fa4": True})(),
        ),
    )

    assert result["attention_mask"].tolist() == [[1, 1, 2, 2, 2], [1, 1, 1, 0, 0]]
    assert result["_packed_seq_ids"].tolist() == result["attention_mask"].tolist()
    assert result["packed_token_indices"].tolist() == [[0, 1, 2, 3, 4], [0, 1, 2, -1, -1]]
    assert result["cu_seqlens"].tolist() == [[0, 2, 5], [0, 3, -1]]
    assert result["max_seqlen"] == 3
