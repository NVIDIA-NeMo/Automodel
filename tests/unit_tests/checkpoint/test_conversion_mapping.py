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

"""Tests for ``nemo_automodel.components.checkpoint.conversion_mapping``."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch.distributed.checkpoint.api import CheckpointException
from transformers import NemotronHConfig, NemotronHForCausalLM

from nemo_automodel.components.checkpoint._backports.hf_storage import _get_key_renaming_mapping
from nemo_automodel.components.checkpoint.checkpointing import Checkpointer
from nemo_automodel.components.checkpoint.config import CheckpointingConfig
from nemo_automodel.components.checkpoint.conversion_mapping import get_combined_key_mapping


def test_gemma3_strips_legacy_vision_model_prefix():
    """Covers the v5.8 gemma3 vision_tower flattening rule.

    transformers 5.8 dropped the ``vision_model.`` wrapper inside Gemma3's
    vision_tower, so HF gemma3 checkpoints saved before this flip (keys like
    ``vision_tower.vision_model.X``) must be renamed to the new flat in-memory
    FQNs (``model.vision_tower.X``). The new rule must win over the generic
    ``vision_tower.`` rule under ``_get_key_renaming_mapping``'s first-match
    semantics.
    """
    mapping = get_combined_key_mapping("gemma3")
    assert mapping is not None

    # v4-format key with legacy vision_model. wrapper -> flat v5 key.
    legacy = "vision_tower.vision_model.embeddings.patch_embedding.weight"
    assert _get_key_renaming_mapping(legacy, mapping) == "model.vision_tower.embeddings.patch_embedding.weight"

    # A v5-format key without the wrapper still gets the outer model. prefix.
    flat = "vision_tower.embeddings.patch_embedding.weight"
    assert _get_key_renaming_mapping(flat, mapping) == "model.vision_tower.embeddings.patch_embedding.weight"

    # Sibling rules still work (regression guard against ordering mistakes).
    assert (
        _get_key_renaming_mapping("language_model.model.embed_tokens.weight", mapping)
        == "model.language_model.embed_tokens.weight"
    )
    assert _get_key_renaming_mapping("language_model.lm_head.weight", mapping) == "lm_head.weight"
    assert (
        _get_key_renaming_mapping("multi_modal_projector.mm_input_projection_weight", mapping)
        == "model.multi_modal_projector.mm_input_projection_weight"
    )


@pytest.mark.cpu_only
def test_nemotron_h_base_checkpoint_loads_routed_experts(tmp_path: Path) -> None:
    """HF NemotronH routed experts are restored from a published checkpoint (#4357).

    Published NemotronH checkpoints store one tensor per routed expert
    (``backbone.layers.N.mixer.experts.{i}.up_proj.weight``), while the transformers
    model holds one grouped parameter per layer (``model.layers.N.mixer.experts.up_proj``).
    Without tensor merging those keys match no parameter, so the routed experts are not
    restored: the DCP base load fails on the missing grouped keys, and a non-strict
    full-state load leaves them at their initial values.
    """
    # One attention layer and one MoE layer: no Mamba layer, so this runs on CPU in well under a second.
    # Twelve experts: with more than ten, a lexicographic expert order (0, 1, 10, 11, 2, ...) differs from the
    # natural one.
    config = NemotronHConfig(
        vocab_size=32,
        hidden_size=16,
        layers_block_type=["attention", "moe"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        n_routed_experts=12,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        n_shared_experts=1,
        moe_shared_expert_intermediate_size=8,
        n_group=1,
        topk_group=1,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        use_cache=False,
    )
    torch.manual_seed(0)
    reference = NemotronHForCausalLM(config).eval()
    with torch.no_grad():
        # The router bias is a zero-initialised buffer: give it values so that a load that skips it is visible.
        reference.model.layers[1].mixer.gate.e_score_correction_bias.normal_()
    source = tmp_path / "source"
    reference.save_pretrained(source)

    model = NemotronHForCausalLM(config).eval()
    with torch.no_grad():
        for tensor in (*model.parameters(), *model.buffers()):
            tensor.zero_()
    checkpointer = Checkpointer(
        CheckpointingConfig(
            enabled=True,
            checkpoint_dir=str(tmp_path / "checkpoints"),
            model_cache_dir=str(tmp_path),
            model_repo_id="source",
            model_save_format="safetensors",
            save_consolidated=False,
        ),
        dp_rank=0,
        tp_rank=0,
        pp_rank=0,
        moe_mesh=None,
    )
    checkpointer.load_base_model(model, torch.device("cpu"), str(tmp_path), str(source))

    loaded = model.state_dict()
    for key, expected in reference.state_dict().items():
        torch.testing.assert_close(loaded[key], expected, rtol=0, atol=0, msg=lambda msg, key=key: f"{key}: {msg}")


@pytest.mark.cpu_only
def test_dense_nemotron_h_missing_checkpoint_weight_still_fails(tmp_path: Path) -> None:
    """A dense NemotronH has nothing to merge, so a missing weight must still fail the base load."""
    config = NemotronHConfig(
        vocab_size=32,
        hidden_size=16,
        layers_block_type=["attention", "mlp"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        intermediate_size=8,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        use_cache=False,
    )
    model = NemotronHForCausalLM(config).eval()
    checkpoint = {key: value.clone() for key, value in model.state_dict().items()}
    missing_key = "model.norm_f.weight"
    del checkpoint[missing_key]
    source = tmp_path / "source"
    source.mkdir()
    save_file(checkpoint, source / "model.safetensors")
    checkpointer = Checkpointer(
        CheckpointingConfig(
            enabled=True,
            checkpoint_dir=str(tmp_path / "checkpoints"),
            model_cache_dir=str(tmp_path),
            model_repo_id="source",
            model_save_format="safetensors",
            save_consolidated=False,
        ),
        dp_rank=0,
        tp_rank=0,
        pp_rank=0,
        moe_mesh=None,
    )

    with pytest.raises(CheckpointException, match="Missing key in checkpoint state_dict: " + missing_key):
        checkpointer.load_base_model(model, torch.device("cpu"), str(tmp_path), str(source))
