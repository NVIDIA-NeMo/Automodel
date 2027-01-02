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

"""Tests for the native dense MuseGlimmer vision-language model."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoConfig

from nemo_automodel import NeMoAutoModelForCausalLM, NeMoAutoModelForImageTextToText
from nemo_automodel._transformers.registry import ModelRegistry
from nemo_automodel.components.checkpoint.state_dict_adapter import StateDictAdapter
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.packed_seq import indexed_mask_to_4d_block_causal
from nemo_automodel.components.models.muse_glimmer.config import MuseGlimmerConfig
from nemo_automodel.components.models.muse_glimmer.model import (
    MuseGlimmerAttention,
    MuseGlimmerFinalRMSNorm,
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerRMSNorm,
    MuseGlimmerRotaryEmbedding,
    MuseGlimmerScalelessRMSNorm,
    apply_rotary_emb,
)
from nemo_automodel.components.models.muse_glimmer.state_dict_adapter import MuseGlimmerStateDictAdapter
from tests.unit_tests.models.passthrough_layers import passthrough_layers


def _tiny_config(*, has_vision: bool = False, **overrides) -> MuseGlimmerConfig:
    values = {
        "hidden_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "intermediate_size": 64,
        "vocab_size": 128,
        "max_position_embeddings": 128,
        "qk_scale_factor": 4.0,
        "sliding_window": 64,
        "has_vision": has_vision,
        "vision_latent_dim": 16,
        "vision_output_dim": 64,
        "vision_layers": 2,
        "vision_heads": 2,
        "vision_mlp_ratio": 2.0,
        "vision_patch_size": 2,
        "vision_patch_temporal": 2,
        "vision_downsample_factor": 2,
        "vision_sparse_attention_factor": 2,
        "vision_pos_emb_grid_h": 4,
        "vision_pos_emb_grid_w": 4,
        "vision_adapter_dim": 24,
        "patch_token_id": 120,
        "video_token_id": 121,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    values.update(overrides)
    return MuseGlimmerConfig(**values)


def test_from_config_takes_logits_dtype():
    model = MuseGlimmerForConditionalGeneration.from_config(_tiny_config(), logits_dtype=torch.float32)
    assert model.lm_head.logits_dtype == torch.float32


def test_registered_config_and_model_resolve_without_remote_code(tmp_path):
    config = _tiny_config()
    payload = config.to_dict()
    payload["auto_map"] = {
        "AutoConfig": "configuration_muse_glimmer.MuseGlimmerConfig",
        "AutoModelForImageTextToText": "modeling_muse_glimmer.MuseGlimmerForConditionalGeneration",
    }
    (tmp_path / "config.json").write_text(json.dumps(payload))

    resolved = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False)

    assert type(resolved) is MuseGlimmerConfig
    assert (
        ModelRegistry.resolve_custom_model_cls("MuseGlimmerForConditionalGeneration", resolved)
        is MuseGlimmerForConditionalGeneration
    )


@pytest.mark.parametrize("glimmer15", [False, True])
def test_canonical_nested_config_and_model_resolve_without_remote_code(tmp_path, glimmer15):
    payload = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "image_token_id": 120,
        "video_token_id": 121,
        "out_hidden_size": 64,
        "projector_hidden_size": 24,
        "text_config": {
            "model_type": "muse_glimmer_text",
            "hidden_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 64,
            "vocab_size": 128,
            "max_position_embeddings": 1024,
            "qk_scale_factor": 3.87,
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        },
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "patch_size": 2,
            "patch_temporal": 2,
            "merge_size": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
        },
    }
    if glimmer15:
        payload["text_config"].update(pad_token_id=18, max_position_embeddings=1048576)
        payload["vision_config"].update(use_ij_pos_encoding=True, video_compression_ratio=4)
    (tmp_path / "config.json").write_text(json.dumps(payload))

    resolved = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False)

    assert type(resolved) is MuseGlimmerConfig
    assert resolved.max_position_embeddings == (1048576 if glimmer15 else 1024)
    assert resolved.vision_config.use_ij_pos_encoding is glimmer15
    assert resolved.vision_config.video_compression_ratio == (4 if glimmer15 else 1)
    with torch.device("meta"):
        model = MuseGlimmerForConditionalGeneration(resolved, backend=BackendConfig(attn="sdpa"))
    assert model.get_input_embeddings().padding_idx == (18 if glimmer15 else None)
    assert resolved.patch_token_id == 120
    assert resolved.scale_query_by == 3.87
    assert resolved.no_rope_layers == [1, 1, 1, 0]
    assert resolved.vision_latent_dim == 16
    assert resolved.vision_config.layer_types == ["window_attention", "full_attention"]
    assert (
        ModelRegistry.resolve_custom_model_cls("MuseGlimmerForConditionalGeneration", resolved)
        is MuseGlimmerForConditionalGeneration
    )


def test_nemo_auto_model_builds_native_muse_glimmer_from_config(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))

    model = NeMoAutoModelForCausalLM.from_config(
        _tiny_config(),
        backend={"attn": "sdpa"},
    )

    assert type(model).__module__ == MuseGlimmerForConditionalGeneration.__module__
    assert type(model).__name__ == MuseGlimmerForConditionalGeneration.__name__
    assert model.backend.attn == "sdpa"


def test_nemo_vlm_auto_model_builds_canonical_muse_glimmer_from_config(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))

    config = MuseGlimmerConfig(
        text_config={
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 64,
            "vocab_size": 128,
            "layer_rope_theta": [500000.0],
            "layer_types": ["sliding_attention"],
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "patch_size": 2,
            "patch_temporal": 2,
            "merge_size": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
        },
        out_hidden_size=64,
        projector_hidden_size=24,
        image_token_id=120,
        video_token_id=121,
    )

    model = NeMoAutoModelForImageTextToText.from_config(config, backend={"attn": "sdpa"})

    assert type(model).__module__ == MuseGlimmerForConditionalGeneration.__module__
    assert type(model).__name__ == MuseGlimmerForConditionalGeneration.__name__
    assert model.backend.attn == "sdpa"
    assert model.config.architectures == ["MuseGlimmerForConditionalGeneration"]


def test_text_forward_loss_and_external_loss_hidden_states():
    torch.manual_seed(7)
    config = _tiny_config()
    model = MuseGlimmerForConditionalGeneration(config, backend=BackendConfig(attn="sdpa"))
    model.model.norm.weight.data.fill_(1.0)
    input_ids = torch.randint(0, config.vocab_size, (2, 12))
    labels = input_ids.clone()

    output = model(input_ids=input_ids, labels=labels)
    backbone_hidden = model.model(input_ids=input_ids).last_hidden_state
    expected_loss = torch.nn.functional.cross_entropy(
        output.logits[:, :-1].reshape(-1, config.vocab_size),
        labels[:, 1:].reshape(-1),
    )

    assert output.logits.shape == (2, 12, config.vocab_size)
    assert torch.isfinite(output.logits).all()
    assert output.logits.abs().max() <= config.output_soft_cap_temp
    torch.testing.assert_close(output.loss, expected_loss)
    torch.testing.assert_close(output.hidden_states, backbone_hidden * config.output_multiplier)


def test_text_logits_match_canonical_transformers_bfloat16_order_exactly():
    torch.manual_seed(13)
    config = _tiny_config()
    model = MuseGlimmerForConditionalGeneration(config, backend=BackendConfig(attn="sdpa")).to(torch.bfloat16).eval()
    model.model.norm.weight.data.fill_(1.0)
    input_ids = torch.randint(0, config.vocab_size, (1, 8))

    with torch.no_grad():
        hidden_states = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        reference = model.lm_head(hidden_states)
        reference = reference * config.output_multiplier
        reference = reference / config.output_soft_cap_temp
        reference = torch.tanh(reference)
        reference = reference * config.output_soft_cap_temp
        output = model(input_ids=input_ids, use_cache=False).logits

    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, reference, rtol=0, atol=0)


def test_text_norms_match_canonical_transformers_math():
    torch.manual_seed(17)
    x = torch.randn(2, 3, 8, dtype=torch.bfloat16)

    centered = MuseGlimmerRMSNorm(8, eps=1e-6)
    centered.weight.data.copy_(torch.randn(8))
    centered_reference = x.float()
    centered_reference = centered_reference * torch.rsqrt(
        centered_reference.pow(2).mean(-1, keepdim=True) + centered.eps
    )
    centered_reference = centered_reference * (1.0 + centered.weight.float())
    torch.testing.assert_close(centered(x), centered_reference.type_as(x), rtol=0, atol=0)

    final = MuseGlimmerFinalRMSNorm(8, eps=1e-6)
    final.weight.data.copy_(torch.randn(8))
    final_reference = x.float()
    final_reference = final_reference * torch.pow(final_reference.pow(2).mean(-1, keepdim=True) + final.eps, -0.5)
    final_reference = final_reference * final.weight.float()
    torch.testing.assert_close(final(x), final_reference.type_as(x), rtol=0, atol=0)

    scaleless = MuseGlimmerScalelessRMSNorm(8, eps=1e-6)
    scaleless_reference = x.float()
    scaleless_reference = scaleless_reference * torch.pow(
        scaleless_reference.pow(2).mean(-1, keepdim=True) + scaleless.eps,
        -0.5,
    )
    torch.testing.assert_close(scaleless(x), scaleless_reference.type_as(x), rtol=0, atol=0)


def test_text_rotary_matches_canonical_split_half_layout_for_bshd_and_thd():
    torch.manual_seed(19)
    rotary = MuseGlimmerRotaryEmbedding(dim=8, max_position_embeddings=16, theta=10_000.0)
    positions = torch.arange(4).unsqueeze(0)
    bshd = torch.randn(1, 4, 2, 8, dtype=torch.bfloat16)
    cos, sin = rotary(bshd, positions)
    rotated = torch.cat((-bshd[..., 4:], bshd[..., :4]), dim=-1)
    reference = bshd * cos.unsqueeze(2) + rotated * sin.unsqueeze(2)

    torch.testing.assert_close(apply_rotary_emb(bshd, (cos, sin)), reference, rtol=0, atol=0)

    thd = bshd.squeeze(0)
    thd_cos, thd_sin = rotary(thd, positions.squeeze(0))
    thd_rotated = torch.cat((-thd[..., 4:], thd[..., :4]), dim=-1)
    thd_reference = thd * thd_cos.squeeze(0).unsqueeze(1) + thd_rotated * thd_sin.squeeze(0).unsqueeze(1)
    torch.testing.assert_close(apply_rotary_emb(thd, (thd_cos, thd_sin)), thd_reference, rtol=0, atol=0)


def test_cached_text_forward_uses_current_transformers_mask_api():
    model = MuseGlimmerForConditionalGeneration(_tiny_config(), backend=BackendConfig(attn="sdpa"))

    first = model(input_ids=torch.ones(1, 4, dtype=torch.long), use_cache=True)
    second = model(
        input_ids=torch.ones(1, 1, dtype=torch.long),
        past_key_values=first.past_key_values,
        use_cache=True,
    )

    assert first.logits.shape[:2] == (1, 4)
    assert second.logits.shape[:2] == (1, 1)
    assert second.past_key_values.get_seq_length() == 5


def test_complete_vision_path_splices_one_feature_per_placeholder():
    torch.manual_seed(11)
    config = _tiny_config(has_vision=True)
    model = MuseGlimmerForConditionalGeneration(config, backend=BackendConfig(attn="sdpa"))
    model.model.norm.weight.data.fill_(1.0)
    input_ids = torch.tensor([[3, 120, 120, 120, 120, 4, 5, 6]])
    pixel_values = torch.randn(16, 24)
    image_grid_thw = torch.tensor([[1, 4, 4]])

    output = model(input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw)

    assert output.logits.shape == (1, 8, config.vocab_size)
    assert torch.isfinite(output.logits).all()


def test_parameter_tree_matches_hf_checkpoint_names():
    model = MuseGlimmerForConditionalGeneration(_tiny_config(has_vision=True), backend=BackendConfig(attn="sdpa"))
    keys = set(model.state_dict())

    assert {
        "model.embed_tokens.weight",
        "model.vision_encoder.conv1_linear.weight",
        "model.vision_encoder.transformer.0.attn.q_proj.weight",
        "model.vision_adapter.c_fc.weight",
        "model.vision_projection.weight",
        "model.rotary_emb.freqs",
        "model.layers.0.self_attn.output_gate_proj.weight",
        "model.layers.0.post_attn_norm.weight",
        "model.layers.0.post_ffn_norm.weight",
        "model.norm.weight",
        "lm_head.weight",
    } <= keys


def test_state_dict_adapter_exports_canonical_keys_and_filters_extra_state():
    adapter = MuseGlimmerStateDictAdapter(_tiny_config())
    state = {
        "model.embed_tokens.weight": torch.randn(3, 4),
        "model.layers.0.self_attn.attn_module._extra_state": torch.tensor(0),
    }

    converted = adapter.from_hf(state)
    exported = adapter.to_hf(converted, exclude_key_regex=r".*_extra_state.*")

    assert isinstance(adapter, StateDictAdapter)
    assert converted == state
    assert set(exported) == {"model.language_model.embed_tokens.weight"}
    assert exported["model.language_model.embed_tokens.weight"] is state["model.embed_tokens.weight"]
    assert adapter.convert_single_tensor_to_hf("model.embed_tokens.weight", state["model.embed_tokens.weight"]) == [
        ("model.language_model.embed_tokens.weight", state["model.embed_tokens.weight"])
    ]
    assert (
        adapter.convert_single_tensor_to_hf(
            "model.layers.0.self_attn.attn_module._extra_state",
            state["model.layers.0.self_attn.attn_module._extra_state"],
            exclude_key_regex=r".*_extra_state.*",
        )
        == []
    )


def test_canonical_state_dict_adapter_round_trip_is_exact():
    config = MuseGlimmerConfig(
        text_config={
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 64,
            "vocab_size": 128,
            "layer_rope_theta": [500000.0],
            "layer_types": ["sliding_attention"],
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "patch_size": 2,
            "patch_temporal": 2,
            "merge_size": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
        },
        out_hidden_size=64,
        projector_hidden_size=24,
    )
    adapter = MuseGlimmerStateDictAdapter(config)
    state = {
        "lm_head.weight": torch.randn(3, 4),
        "model.language_model.embed_tokens.weight": torch.randn(3, 4),
        "model.language_model.layers.0.post_attention_layernorm.weight": torch.randn(4),
        "model.language_model.layers.0.pre_feedforward_layernorm.weight": torch.randn(4),
        "model.language_model.layers.0.post_feedforward_layernorm.weight": torch.randn(4),
        "model.language_model.layers.0.self_attn.gate_proj.weight": torch.randn(4, 4),
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.randn(8, 4),
        "model.language_model.layers.0.self_attn.k_proj.weight": torch.randn(4, 4),
        "model.vision_tower.patch_embedder.patch_embedding.weight": torch.randn(4, 4),
        "model.vision_tower.patch_embedder.position_embedding_table.weight": torch.randn(4, 4),
        "model.vision_tower.layers.0.attn.proj.weight": torch.randn(4, 4),
        "model.vision_tower.layers.0.mlp.fc1.weight": torch.randn(4, 4),
        "model.vision_tower.layers.0.mlp.fc2.weight": torch.randn(4, 4),
        "model.vision_tower.layers.0.norm1.weight": torch.randn(4),
        "model.vision_tower.layers.0.norm2.weight": torch.randn(4),
        "model.vision_adapter.fc1.weight": torch.randn(4, 4),
        "model.vision_adapter.fc2.weight": torch.randn(4, 4),
        "model.vision_projection.weight": torch.randn(4, 4),
    }

    native = adapter.from_hf(state)
    round_trip = adapter.to_hf(native)

    assert set(round_trip) == set(state)
    assert "model.rotary_emb.freqs" in native
    assert "model.vision_encoder.rotary_emb.inv_freq" in native
    assert adapter.convert_single_tensor_to_hf(
        "model.layers.0.post_attn_norm.weight", native["model.layers.0.post_attn_norm.weight"]
    ) == [
        (
            "model.language_model.layers.0.post_attention_layernorm.weight",
            native["model.layers.0.post_attn_norm.weight"],
        )
    ]
    assert adapter.convert_single_tensor_to_hf("model.rotary_emb.freqs", native["model.rotary_emb.freqs"]) == []
    assert (
        adapter.convert_single_tensor_to_hf(
            "model.vision_encoder.rotary_emb.inv_freq",
            native["model.vision_encoder.rotary_emb.inv_freq"],
        )
        == []
    )
    assert (
        native["model.layers.0.post_attn_norm.weight"]
        is state["model.language_model.layers.0.post_attention_layernorm.weight"]
    )
    for key, value in state.items():
        assert round_trip[key] is value


def test_legacy_and_canonical_configs_use_the_same_effective_query_scale():
    legacy = _tiny_config(qk_scale_factor=3.87 * (8**0.5))
    canonical = MuseGlimmerConfig(
        text_config={
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 64,
            "vocab_size": 128,
            "qk_scale_factor": 3.87,
            "layer_rope_theta": [500000.0],
            "layer_types": ["sliding_attention"],
        }
    )

    assert legacy.scale_query_by == pytest.approx(3.87)
    assert canonical.scale_query_by == pytest.approx(3.87)


def test_cp_preparation_selects_aux_only_bshd_and_framework_thd_sharders():
    model = MuseGlimmerForConditionalGeneration(_tiny_config(has_vision=True), backend=BackendConfig(attn="sdpa"))

    bshd = model.prepare_model_inputs_for_cp({"input_ids": torch.ones(1, 8, dtype=torch.long)})
    thd = model.prepare_model_inputs_for_cp({"qkv_format": "thd", "seq_lens": torch.tensor([[8]])})
    packed_vlm_ids = torch.tensor([[3, 120, 120, 4]])
    packed_vlm = model.prepare_model_inputs_for_cp(
        {
            "qkv_format": "thd",
            "seq_lens": torch.tensor([[4]]),
            "input_ids": packed_vlm_ids,
            "pixel_values": torch.randn(16, 24),
            "image_grid_thw": torch.tensor([[1, 4, 4]]),
        }
    )

    assert set(bshd) == {"cp_sharder"}
    assert bshd["cp_sharder"].shard_batch.__name__ == "shard_batch_aux_only"
    assert thd == {"_muse_glimmer_thd_max_real_seqlen": 8}
    assert packed_vlm["_muse_glimmer_thd_max_real_seqlen"] == 4
    torch.testing.assert_close(
        packed_vlm["_muse_glimmer_global_vision_mask"],
        torch.tensor([[False, True, True, False]]),
    )


def test_packed_thd_forward_keeps_a_batch_axis():
    torch.manual_seed(0)
    config = _tiny_config()
    model = MuseGlimmerForConditionalGeneration(config, backend=BackendConfig(attn="sdpa"))
    tokens = 5
    input_ids = torch.randint(1, config.vocab_size - 8, (1, tokens))

    # The collator's batch of one: [1, tokens] IDs, positions and labels, with boundaries padded by -1000.
    with passthrough_layers(model.model.layers) as layer_inputs:
        output = model(
            input_ids=input_ids,
            position_ids=torch.arange(tokens).unsqueeze(0),
            labels=input_ids,
            qkv_format="thd",
            cu_seqlens=torch.tensor([[0, 3, 5, -1000]], dtype=torch.int32),
            max_seqlen=torch.tensor([3]),
        )

    assert layer_inputs == [(tokens, config.hidden_size)] * config.num_hidden_layers
    assert output.logits.shape == (1, tokens, config.vocab_size)
    expected_loss = torch.nn.functional.cross_entropy(output.logits[0, :-1].float(), input_ids[0, 1:])
    torch.testing.assert_close(output.loss, expected_loss)


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_packed_documents_keep_their_sliding_window(attn: str) -> None:
    """A packed document must give the same logits as the document alone.

    The pack has shape [1, 16] and its mask [1, 1, 16, 16].
    """
    torch.manual_seed(0)
    backend = BackendConfig(attn=attn, linear="torch", rms_norm="torch", enable_hf_state_dict_adapter=False)
    model = MuseGlimmerForConditionalGeneration(_tiny_config(sliding_window=4), backend=backend).eval()
    # Both documents are longer than the sliding window.
    documents = [torch.arange(3, 12), torch.arange(12, 19)]
    document_ids = torch.cat([torch.full_like(doc, index) for index, doc in enumerate(documents, 1)])[None]
    allowed = indexed_mask_to_4d_block_causal(document_ids)
    mask = allowed if attn == "sdpa" else torch.zeros(allowed.shape).masked_fill(~allowed, torch.finfo().min)

    with torch.no_grad():
        packed = model(
            input_ids=torch.cat(documents)[None],
            attention_mask=mask,
            position_ids=torch.cat([torch.arange(len(doc)) for doc in documents])[None],
        ).logits[0]
        alone = torch.cat([model(input_ids=doc[None]).logits[0] for doc in documents])

    torch.testing.assert_close(packed, alone, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(
    "excluded", [None, float("-inf"), torch.finfo(torch.float32).min], ids=["boolean", "inf", "finite"]
)
def test_sliding_window_hides_every_key_from_an_emptied_query(excluded: float | None) -> None:
    """Without full attention, a query whose only visible key leaves the window must read no other token.

    The tokens have shape [1, 10] and the mask has shape [1, 1, 10, 10].
    """
    torch.manual_seed(0)
    config = _tiny_config(sliding_window=4, layer_types=["sliding_attention"] * 4)
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch", enable_hf_state_dict_adapter=False)
    model = MuseGlimmerForConditionalGeneration(config, backend=backend).eval()
    allowed = torch.ones(10, 10, dtype=torch.bool).tril()
    allowed[5] = torch.arange(10) == 1
    mask = allowed[None, None]
    if excluded is not None:
        mask = torch.zeros(mask.shape).masked_fill(~mask, excluded)
    tokens = torch.arange(3, 13)[None]
    changed = torch.full_like(tokens, 2)
    changed[0, 5] = tokens[0, 5]

    with torch.no_grad():
        before, after = (model(input_ids=ids, attention_mask=mask).logits[0, 5] for ids in (tokens, changed))

    torch.testing.assert_close(after, before, rtol=0, atol=0)


def test_packed_thd_selects_sliding_window_transport_for_long_documents():
    model = MuseGlimmerForConditionalGeneration(_tiny_config(), backend=BackendConfig(attn="sdpa"))
    model.cp_mesh = SimpleNamespace(size=lambda: 2)
    transports = []
    model._set_te_cp_transport = transports.append

    model.prepare_model_inputs_for_cp({"qkv_format": "thd", "seq_lens": torch.tensor([[64, 32]])})
    long_inputs = model.prepare_model_inputs_for_cp({"qkv_format": "thd", "seq_lens": torch.tensor([[65, 32]])})

    assert long_inputs["_muse_glimmer_thd_max_real_seqlen"] == 65
    assert transports == ["p2p", "all_gather"]


@pytest.mark.parametrize(
    ("local_indices", "feature_indices"),
    [
        ([6, 0, 4, 2], [3, 2, 1]),
        ([6, 4, 2, 1], [3, 2, 1, 0]),
    ],
)
def test_packed_vlm_splices_local_features_using_te_partition_indices(local_indices, feature_indices):
    config = _tiny_config(has_vision=True)
    model = MuseGlimmerForConditionalGeneration(config, backend=BackendConfig(attn="sdpa"))
    features = torch.arange(4 * config.hidden_size, dtype=torch.float32).view(4, config.hidden_size)

    class _Vision(torch.nn.Module):
        def forward(self, _pixel_values, _grid_thw, *, is_video=False):
            assert not is_video
            return features

    model.model.vision_encoder = _Vision()
    model.model.vision_adapter = torch.nn.Identity()
    model.model.vision_projection = torch.nn.Identity()
    model.model.perception_emb_norm = None

    global_ids = torch.tensor([3, 120, 120, 4, 120, 5, 120, 6])
    local_indices = torch.tensor(local_indices)
    local_ids = global_ids.index_select(0, local_indices)
    hidden = torch.zeros(local_ids.shape[0], config.hidden_size)

    actual = model.model._embed_vision(
        local_ids,
        hidden,
        torch.randn(16, 24),
        torch.tensor([[1, 4, 4]]),
        None,
        None,
        None,
        global_vision_mask=global_ids == config.patch_token_id,
        thd_local_indices=local_indices,
    )

    expected = hidden.clone()
    expected[local_ids == config.patch_token_id] = features[torch.tensor(feature_indices)]
    torch.testing.assert_close(actual, expected)


def test_te_attention_is_constructed_natively(monkeypatch):
    calls = {}
    sentinel = torch.nn.Identity()

    def _fake_initialize(**kwargs):
        calls.update(kwargs)
        return sentinel, sentinel.forward

    monkeypatch.setattr(
        "nemo_automodel.components.models.muse_glimmer.model.initialize_attn_module_and_func",
        _fake_initialize,
    )
    config = _tiny_config()

    attention = MuseGlimmerAttention(config, layer_idx=0, backend=BackendConfig(attn="te"))

    assert attention.attn_module is sentinel
    assert calls["attn_impl"] == "te"
    assert calls["num_attention_heads"] == config.num_attention_heads
    assert calls["num_gqa_groups"] == config.num_key_value_heads
    assert calls["num_qk_channels"] == config.head_dim


@pytest.mark.parametrize(
    "tp_size",
    [1, 2],
)
def test_model_parallelizer_accepts_supported_tp_sizes(monkeypatch, tp_size):
    from nemo_automodel.components.distributed.parallelizer import ModelParallelizer

    class _SubMesh:
        def __init__(self, size):
            self._size = size

        def size(self):
            return self._size

    class _Mesh:
        mesh_dim_names = ("tp", "cp")

        def __getitem__(self, name):
            return _SubMesh(tp_size if name == "tp" else 1)

    monkeypatch.setattr(
        ModelParallelizer,
        "_apply",
        lambda _self, model, _device_mesh, **_kwargs: model,
    )
    model = MuseGlimmerForConditionalGeneration(
        _tiny_config(num_attention_heads=8),
        backend=BackendConfig(attn="sdpa"),
    )

    model.parallelizer._apply(model, _Mesh())

    assert all(not hasattr(layer.self_attn, "te_tp_replicated") for layer in model.model.layers)


@pytest.mark.parametrize("tp_size", [4, 8])
def test_model_parallelizer_rejects_tp_above_kv_head_count(monkeypatch, tp_size):
    from nemo_automodel.components.distributed.parallelizer import ModelParallelizer

    class _SubMesh:
        def __init__(self, size):
            self._size = size

        def size(self):
            return self._size

    class _Mesh:
        mesh_dim_names = ("tp", "cp")

        def __getitem__(self, name):
            return _SubMesh(tp_size if name == "tp" else 1)

    monkeypatch.setattr(
        ModelParallelizer,
        "_apply",
        lambda _self, model, _device_mesh, **_kwargs: model,
    )
    model = MuseGlimmerForConditionalGeneration(
        _tiny_config(num_attention_heads=8),
        backend=BackendConfig(attn="sdpa"),
    )

    with pytest.raises(ValueError, match=r"supports TP1 or TP2.*tp_size=[48]"):
        model.parallelizer._apply(model, _Mesh())


def _grid_sample_position_oracle(
    table: torch.Tensor, side: int, grid_thw: list[list[int]], *, raster: bool = False
) -> torch.Tensor:
    """Independently sample the learned table at pixel centers with zero padding.

    Args:
        table: Tensor of shape [side * side, channels] in raster order.
        side: Size of each spatial table axis.
        grid_thw: Per-item (frames, height, width) patch counts.
        raster: Read patches in (height, width) order for 1.5 or the legacy swapped order.

    Returns:
        Tensor of shape [patches, channels], concatenated in frame order.
    """
    import torch.nn.functional as F

    chunks = []
    for t, h, w in grid_thw:
        pos_h = (torch.arange(h, dtype=torch.float32) + 0.5) / h * 2 - 1
        pos_w = (torch.arange(w, dtype=torch.float32) + 0.5) / w * 2 - 1
        x, y = (pos_w, pos_h) if raster else (pos_h, pos_w)
        xx, yy = torch.meshgrid(x, y, indexing="xy")
        sample_grid = torch.stack([xx, yy], dim=-1)[None]
        source = table.t().reshape(1, -1, side, side)
        sampled = F.grid_sample(source, sample_grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        chunks.append(sampled[0].flatten(1).t().repeat(t, 1))
    return torch.cat(chunks)


def _vision_encoder_embeddings_before_ln_pre(
    grid_thw: list[list[int]], *, raster: bool = False
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Run the vision encoder and capture ``conv(pixels) + position`` as it enters ``ln_pre``."""
    from nemo_automodel.components.models.muse_glimmer.vision import MuseGlimmerVisionEncoder

    torch.manual_seed(7)
    config = _tiny_config(has_vision=True, vision_pos_emb_grid_h=8, vision_pos_emb_grid_w=8)
    config.vision_config.use_ij_pos_encoding = raster
    encoder = MuseGlimmerVisionEncoder(config).eval()
    side = config.vision_config.pos_emb_height
    encoder.positional_embedding_vlm.data.normal_()
    n_patches = sum(t * h * w for t, h, w in grid_thw)
    pixel_values = torch.randn(n_patches, config.vision_config.patch_temporal * 3 * config.vision_config.patch_size**2)

    captured = []
    handle = encoder.ln_pre.register_forward_pre_hook(lambda _module, args: captured.append(args[0].detach()))
    with torch.no_grad():
        encoder(pixel_values, torch.tensor(grid_thw))
        conv = encoder.conv1_linear(pixel_values)
    handle.remove()
    expected_pos = _grid_sample_position_oracle(
        encoder.positional_embedding_vlm.detach(), side, grid_thw, raster=raster
    )
    return captured[0], conv.flatten(-2).reshape(n_patches, -1) + expected_pos, side


@pytest.mark.parametrize(
    "grid_hw",
    [(8, 8), (16, 16), (12, 20), (20, 12), (8, 28)],
    ids=["square_8x8", "square_16x16", "wide_12x20", "tall_20x12", "wide_8x28"],
)
def test_vision_position_table_read_swaps_height_and_width_on_non_square_grids(grid_hw):
    h, w = grid_hw
    actual, expected, _ = _vision_encoder_embeddings_before_ln_pre([[1, h, w]])
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_vision_position_table_read_swaps_height_and_width_for_mixed_multi_image_batch():
    grid_thw = [[1, 12, 20], [1, 20, 12], [1, 8, 8], [2, 8, 12]]
    actual, expected, _ = _vision_encoder_embeddings_before_ln_pre(grid_thw)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_glimmer15_raster_positions_mixed_rectangular_images():
    actual, expected, _ = _vision_encoder_embeddings_before_ln_pre([[1, 8, 12], [1, 20, 12]], raster=True)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_glimmer15_video_pool_before_pixel_shuffle():
    config = _tiny_config(has_vision=True)
    config.vision_config.video_compression_ratio = 4
    model = MuseGlimmerForConditionalGeneration(config, backend=BackendConfig(attn="sdpa"))
    encoder = model.model.vision_encoder
    grid = torch.tensor([[2, 4, 8]])
    pixels = torch.randn(64, 24, requires_grad=True)
    post_norm = []
    handle = encoder.ln_post.register_forward_hook(lambda module, args, output: post_norm.append(output))
    try:
        actual = encoder(pixels, grid, is_video=True)
    finally:
        handle.remove()
    features = post_norm[0].reshape(2, 4, 8, -1)
    pooled = features.reshape(2, 2, 2, 4, 2, -1).mean((2, 4))
    expected = pooled.reshape(2, 1, 2, 2, 2, -1).permute(0, 1, 3, 5, 2, 4).reshape(4, -1)
    assert torch.equal(actual, expected)
    probe = torch.randn_like(expected)
    (dx,) = torch.autograd.grad((actual * probe).sum(), pixels, retain_graph=True)
    (ref_dx,) = torch.autograd.grad((expected * probe).sum(), pixels)
    torch.testing.assert_close(dx, ref_dx)


@pytest.mark.parametrize(("total", "expected_count"), [(1, 2), (3, 2), (30000, 600)])
def test_glimmer15_video_sampler_complete_temporal_groups(total, expected_count):
    from transformers.video_utils import VideoMetadata

    from nemo_automodel.components.models.muse_glimmer.processing import MuseGlimmer15VideoProcessor

    processor = MuseGlimmer15VideoProcessor(temporal_patch_size=2, fps=2, num_frames=600)
    indices = processor.sample_frames(VideoMetadata(total_num_frames=total, fps=24))
    assert indices.shape == (expected_count,)
    assert indices[0] == 0
    assert indices[-1] == total - 1
    assert indices.tolist() == [i * (total - 1) // (expected_count - 1) for i in range(expected_count)]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_glimmer15_rectangular_interpolation_matches_reference_bytes(dtype):
    from transformers.vision_utils import get_vision_interpolation_indices_and_weights

    from nemo_automodel.components.models.muse_glimmer.vision import MuseGlimmerVisionEncoder

    config = _tiny_config(has_vision=True, vision_pos_emb_grid_h=8, vision_pos_emb_grid_w=8)
    config.vision_config.use_ij_pos_encoding = True
    encoder = MuseGlimmerVisionEncoder(config).to(dtype)
    grid = torch.tensor([[1, 40, 38]])
    table = encoder.positional_embedding_vlm
    with torch.no_grad():
        table.copy_(((torch.arange(table.numel()).reshape_as(table) * 37) % 127) - 63)
        encoder.conv1_linear.weight.zero_()
        if encoder.conv1_linear.bias is not None:
            encoder.conv1_linear.bias.zero_()
        # The released HF patch embedder accumulates the four FP32 taps before casting.
        indices, weights = get_vision_interpolation_indices_and_weights(grid, 8, align_corners=False, padding="zeros")
        expected = (torch.nn.functional.embedding(indices, table) * weights.unsqueeze(-1)).sum(1).to(dtype)
        observed = []
        with encoder.ln_pre.register_forward_pre_hook(lambda _module, args: observed.append(args[0])):
            encoder(torch.zeros(40 * 38, 24, dtype=dtype), grid)
    assert torch.equal(observed[0].contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
