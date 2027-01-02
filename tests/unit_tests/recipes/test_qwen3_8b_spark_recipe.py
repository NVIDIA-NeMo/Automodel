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

"""The Qwen3-8B Spark recipe keeps packed documents apart at the rows per batch it ships with."""

from functools import partial
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, Qwen3Config, modeling_flash_attention_utils

from nemo_automodel._transformers import NeMoAutoModelForCausalLM
from nemo_automodel.components.config.loader import load_yaml_config
from nemo_automodel.components.datasets.utils import packed_sequence_thd_collater, thd_packs_batched_collater
from nemo_automodel.components.models.common.packing import configure_packing_for_models
from nemo_automodel.components.utils.model_utils import filter_forward_kwargs
from nemo_automodel.recipes._typed_config import RecipeConfig

RECIPE = Path(__file__).parents[3] / "examples/llm_finetune/qwen/qwen3_8b_squad_spark.yaml"
DOCUMENTS = [[[5, 9, 3], [7, 2, 8, 4]], [[6, 1, 9, 2], [3, 8, 5]]]


def _flash_attn(query, key, value, causal=False, softmax_scale=None, **kwargs):
    """CPU stand-in for flash-attn 2 on [batch, sequence, heads, head_dim] tensors."""
    query, key, value = (states.transpose(1, 2) for states in (query, key, value))
    return F.scaled_dot_product_attention(query, key, value, is_causal=causal, scale=softmax_scale).transpose(1, 2)


def _flash_attn_varlen(query, key, value, cu_seqlens_q, cu_seqlens_k, **kwargs):
    """CPU stand-in on [tokens, heads, head_dim] tensors: each span attends only to itself."""
    bounds = cu_seqlens_q.tolist()
    spans = [slice(start, end) for start, end in zip(bounds, bounds[1:])]
    return torch.cat([_flash_attn(query[None, s], key[None, s], value[None, s], **kwargs)[0] for s in spans])


def _pack(documents: list[list[int]]) -> dict[str, list[int]]:
    tokens = [token for document in documents for token in document]
    lengths = [len(document) for document in documents]
    return {
        "input_ids": tokens,
        "labels": tokens,
        "position_ids": [position for length in lengths for position in range(length)],
        "seq_lens": lengths,
        "seq_lens_padded": lengths,
    }


@pytest.mark.parametrize("rows", [1, None], ids=["one_row", "rows_of_the_recipe"])
def test_packed_documents_match_separate_forwards(rows, monkeypatch):
    kernels = (
        _flash_attn,
        _flash_attn_varlen,
        None,
        modeling_flash_attention_utils._pad_input,
        modeling_flash_attention_utils._unpad_input,
    )
    monkeypatch.setattr(modeling_flash_attention_utils, "_lazy_imports", lambda *args, **kwargs: kernels)
    monkeypatch.setattr(PreTrainedModel, "_flash_attn_can_dispatch", lambda *args, **kwargs: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    recipe = RecipeConfig(load_yaml_config(RECIPE))
    rows = rows or recipe.get("step_scheduler.local_batch_size")

    torch.manual_seed(0)
    model = NeMoAutoModelForCausalLM.from_config(
        Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=32,
        ),
        force_hf=recipe.model.force_hf,
        attn_implementation=recipe.model.attn_implementation,
        torch_dtype=torch.float32,
        use_liger_kernel=False,
        use_sdpa_patching=False,
        has_packed_sequence=recipe.dataloader.is_packed,
    )
    if recipe.dataloader.output_format == "thd":
        collate = packed_sequence_thd_collater
    else:
        collate = partial(thd_packs_batched_collater, packing=configure_packing_for_models([model]))

    documents = [DOCUMENTS[row % len(DOCUMENTS)] for row in range(rows)]
    batch = collate([_pack(row) for row in documents])
    batch.pop("labels")
    with torch.no_grad():
        packed = model(**filter_forward_kwargs(model, batch)).logits
        separate = [torch.cat([model(input_ids=torch.tensor([d])).logits for d in row], dim=1) for row in documents]
    torch.testing.assert_close(packed, torch.cat(separate))
