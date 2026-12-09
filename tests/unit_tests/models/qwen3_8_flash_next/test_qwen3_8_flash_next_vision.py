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

"""CPU tests for Qwen3.8-Flash-Next image input against the Transformers Qwen4Exp reference.

The reference and the AutoModel model are built from one tiny configuration and hold
identical random FP32 weights (converted by the production state-dict adapter). The
decoder has one GatedDeltaNet layer that carries the PLE, followed by two QSA layers.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import pytest
import torch
from transformers import Qwen4ExpConfig, Qwen4ExpForConditionalGeneration
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe
from transformers.models.qwen4_exp import modeling_qwen4_exp

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.utils import cast_frozen_modules_to_compute_dtype
from nemo_automodel.components.models.qwen3_8_flash_next.config import (
    Qwen3_8_FlashNextVisionConfig,
    Qwen4MoeConfig,
)
from nemo_automodel.components.models.qwen3_8_flash_next.engram import (
    Qwen3_8_FlashNextEngramTableConfig,
    qwen3_8_flash_next_ngram_layout,
)
from nemo_automodel.components.models.qwen3_8_flash_next.model import Qwen3_8_FlashNextForConditionalGeneration
from nemo_automodel.components.models.qwen3_8_flash_next.vision import (
    Qwen3_8_FlashNextVisionModel,
    qwen3_8_flash_next_image_position_ids,
)

# Building two models and running the reference on CPU exceeds the default 5s budget.
pytestmark = [pytest.mark.timeout(120), pytest.mark.cpu_only]

_EOS = 500
_VISION_START = 506
_VISION_END = 507
_IMAGE = 508
_VIDEO = 509
_MERGE = 2
_PATCH_DIM = 3 * 2 * 2 * 2  # in_channels * temporal_patch_size * patch_size ** 2
_GDN_LAYER = "0"  # also the PLE layer: the reference allows PLE on linear-attention layers only
_QSA_LAYERS = ("1", "2")
_TABLE_KEY = f"model.language_model.layers.{_GDN_LAYER}.ple.ple_embedding.ngram_embedding.weight"

_TEXT = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": _EOS,
    "dtype": "float32",
    "eos_token_id": _EOS,
    "full_attention_interval": 4,
    "hc_count": 2,
    "hc_lowrank": 4,
    "head_dim": 32,
    "heads_per_ngram": 8,
    "hidden_act": "silu",
    "hidden_size": 64,
    # Two kept blocks of four tokens: every query from position 11 on has more causal keys than it may keep.
    "indexer_budget": 8,
    "indexer_compress_ratio": 4,
    "indexer_head_dim": 16,
    "indexer_kv_heads": 1,
    "indexer_n_heads": 4,
    "initializer_range": 0.02,
    "layer_types": ["linear_attention", "full_attention", "full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 16,
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 8,
    "linear_value_head_dim": 16,
    "make_ngram_vocab_size_divisible_by": 8,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 4096,
    "moe_intermediate_size": 16,
    "ngram_size": 3,
    "ngram_vocab_size_base": 1000,
    "num_attention_heads": 4,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "num_hidden_layers": 3,
    "num_key_value_heads": 2,
    "output_gate_type": "sigmoid",
    "output_router_logits": False,
    "pad_token_id": None,
    "partial_rotary_factor": 0.25,
    "ple_conv_kernel_size": 4,
    "ple_embed_dim": 32,
    "ple_layer_ids": [1],
    "rms_norm_eps": 1e-06,
    # Rotary width 8: frequency slots 0 and 3 read the temporal axis, slot 1 height, slot 2 width.
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [2, 1, 1],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "router_aux_loss_coef": 0.001,
    "shared_expert_intermediate_size": 16,
    "split_ngram_parts": 8,
    "tie_word_embeddings": False,
    "use_cache": True,
    "vocab_size": 512,
}
_VISION = {
    "deepstack_visual_indexes": [],
    "depth": 2,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 16,
    "in_channels": 3,
    "initializer_range": 0.02,
    "intermediate_size": 32,
    "num_heads": 2,
    "num_position_embeddings": 16,
    "out_hidden_size": 64,
    "patch_size": 2,
    "spatial_merge_size": _MERGE,
    "temporal_patch_size": 2,
}
_TOP = {
    "image_token_id": _IMAGE,
    "video_token_id": _VIDEO,
    "vision_end_token_id": _VISION_END,
    "vision_start_token_id": _VISION_START,
    "tie_word_embeddings": False,
}


@dataclass
class _Batch:
    """Mixed text/image batch in the layout of the VLM collator.

    ``input_ids``, ``attention_mask`` and ``mm_token_type_ids`` are ``[batch, sequence]``,
    ``pixel_values`` is ``[patches, _PATCH_DIM]`` and ``image_grid_thw`` is ``[images, 3]``.
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    mm_token_type_ids: torch.Tensor
    pixel_values: torch.Tensor
    image_grid_thw: torch.Tensor
    lengths: list[int]


def _image_run(grid: tuple[int, int, int]) -> list[int]:
    frames, height, width = grid
    return [_VISION_START] + [_IMAGE] * (frames * (height // _MERGE) * (width // _MERGE)) + [_VISION_END]


def _make_batch(rows: list[list[int | tuple[int, int, int]]], *, seed: int = 7) -> _Batch:
    """Build right-padded rows from text lengths (int) and image grids (tuple), in order."""
    generator = torch.Generator().manual_seed(seed)
    sequences, grids = [], []
    for row in rows:
        ids: list[int] = []
        for item in row:
            if isinstance(item, tuple):
                ids += _image_run(item)
                grids.append(item)
            else:
                ids += torch.randint(0, _EOS, (item,), generator=generator).tolist()
        sequences.append(ids)
    lengths = [len(ids) for ids in sequences]
    width = max(lengths)
    input_ids = torch.tensor([ids + [_EOS] * (width - len(ids)) for ids in sequences])
    attention_mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids in sequences])
    image_grid_thw = torch.tensor(grids)
    patches = int(image_grid_thw.prod(-1).sum())
    return _Batch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        mm_token_type_ids=(input_ids == _IMAGE).long(),
        pixel_values=torch.randn(patches, _PATCH_DIM, generator=generator),
        image_grid_thw=image_grid_thw,
        lengths=lengths,
    )


# Row 0 holds two images with different non-square grids; row 1 holds one image and is right-padded.
_ROWS = [[3, (1, 4, 6), 5, (1, 6, 4), 14], [4, (1, 4, 4), 12]]


def _reference_kernel(hub_function: Callable) -> Callable:
    """Return the pure-PyTorch body behind a Transformers kernel-hub wrapper.

    With ``causal-conv1d`` and ``fla`` installed the wrapper forwards to CUDA-only kernels even for
    CPU tensors; ``functools.wraps`` keeps the reference body as ``__wrapped__``.
    """
    return getattr(hub_function, "__wrapped__", hub_function)


@pytest.fixture(scope="module", autouse=True)
def _reference_gated_delta_net_on_cpu() -> Iterator[None]:
    """Run the reference model's GatedDeltaNet layer with the pure-PyTorch operators."""
    with pytest.MonkeyPatch.context() as patch:
        for name in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule"):
            patch.setattr(modeling_qwen4_exp, name, _reference_kernel(getattr(modeling_qwen4_exp, name)))
        yield


def _am_config(*, language_model_only: bool = False) -> Qwen4MoeConfig:
    raw = copy.deepcopy({**_TOP, "text_config": _TEXT, "vision_config": _VISION})
    raw["text_config"]["model_type"] = "qwen4_moe_text"
    raw["vision_config"]["model_type"] = "qwen4_moe_vision"
    return Qwen4MoeConfig(**raw, language_model_only=language_model_only)


def _build_am(
    *, language_model_only: bool = False, num_nextn_predict_layers: int = 0
) -> Qwen3_8_FlashNextForConditionalGeneration:
    config = _am_config(language_model_only=language_model_only)
    text = config.text_config
    ngram_heads = (text.ngram_size - 1) * text.heads_per_ngram
    _, _, padded_rows = qwen3_8_flash_next_ngram_layout(
        text.ngram_vocab_size_base, ngram_heads, text.make_ngram_vocab_size_divisible_by
    )
    model = Qwen3_8_FlashNextForConditionalGeneration.from_config(
        config,
        backend=BackendConfig(
            linear="torch",
            attn="sdpa",
            rms_norm="torch_fp32",
            experts="torch",
            dispatcher="torch",
            gate_precision="float32",
            enable_hf_state_dict_adapter=True,
        ),
        engram_table_config=Qwen3_8_FlashNextEngramTableConfig(
            num_embeddings=padded_rows,
            embedding_dim=text.ple_embed_dim // ngram_heads,
            initializer_range=text.initializer_range,
        ),
        num_nextn_predict_layers=num_nextn_predict_layers,
    )
    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)
    # The GatedDeltaNet layer prefers installed CUDA kernels; on CPU bind the pure-PyTorch operators.
    linear_attn = model.model.language_model.layers[_GDN_LAYER].linear_attn
    linear_attn.causal_conv1d_fn = _reference_kernel(modeling_qwen3_5_moe.causal_conv1d_fn)
    linear_attn.chunk_gated_delta_rule = _reference_kernel(modeling_qwen3_5_moe.torch_chunk_gated_delta_rule)
    return model.eval()


def _build_hf() -> Qwen4ExpForConditionalGeneration:
    raw = copy.deepcopy({**_TOP, "model_type": "qwen4_exp", "text_config": _TEXT, "vision_config": _VISION})
    raw["text_config"]["model_type"] = "qwen4_exp_text"
    raw["vision_config"]["model_type"] = "qwen4_exp_vision"
    model = Qwen4ExpForConditionalGeneration(Qwen4ExpConfig.from_dict(raw)).float().eval()
    generator = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            noise = torch.randn(parameter.shape, generator=generator)
            if parameter.ndim >= 2:
                parameter.copy_(0.08 * noise)
            elif "norm" in name and name.endswith("weight"):
                parameter.copy_(1.0 + 0.1 * noise)
            else:
                parameter.copy_(0.1 * noise)
    return model


@dataclass
class _Pair:
    hf: Qwen4ExpForConditionalGeneration
    am: Qwen3_8_FlashNextForConditionalGeneration
    hf_state: dict[str, torch.Tensor]
    missing_keys: list[str]
    unexpected_keys: list[str]


@pytest.fixture(scope="module")
def pair() -> _Pair:
    """Reference and AutoModel models holding the same weights."""
    hf = _build_hf()
    am = _build_am()
    hf_state = {key: value.clone() for key, value in hf.state_dict().items()}
    converted = dict(hf_state)
    # Production loads the n-gram table through checkpoint-shard views; it is copied directly here.
    table = converted.pop(_TABLE_KEY)
    result = am.load_state_dict(am.state_dict_adapter.from_hf(converted), strict=False)
    with torch.no_grad():
        am.model.language_model.layers[_GDN_LAYER].ple.ple_embedding.ngram_embedding.weight.copy_(table)
    return _Pair(hf, am, hf_state, sorted(result.missing_keys), sorted(result.unexpected_keys))


def _run_hf(hf: Qwen4ExpForConditionalGeneration, batch: _Batch) -> torch.Tensor:
    with torch.no_grad(), torch.compiler.set_stance("force_eager"):
        return hf(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            pixel_values=batch.pixel_values,
            image_grid_thw=batch.image_grid_thw,
            mm_token_type_ids=batch.mm_token_type_ids,
            use_cache=False,
        ).logits


def _run_am(am: Qwen3_8_FlashNextForConditionalGeneration, batch: _Batch, **overrides: torch.Tensor) -> torch.Tensor:
    inputs = {
        "input_ids": batch.input_ids,
        "attention_mask": batch.attention_mask,
        "pixel_values": batch.pixel_values,
        "image_grid_thw": batch.image_grid_thw,
        "mm_token_type_ids": batch.mm_token_type_ids,
        **overrides,
    }
    with torch.no_grad(), torch.compiler.set_stance("force_eager"):
        return am(**inputs).logits


def _valid_rel_l2(reference: torch.Tensor, candidate: torch.Tensor, lengths: list[int]) -> float:
    """Relative L2 error over the valid (non-padding) positions of every row."""
    reference = torch.cat([reference[row, :length] for row, length in enumerate(lengths)]).double()
    candidate = torch.cat([candidate[row, :length] for row, length in enumerate(lengths)]).double()
    return float((reference - candidate).norm() / reference.norm())


def _hf_positions(hf: Qwen4ExpForConditionalGeneration, batch: _Batch) -> torch.Tensor:
    positions, _ = hf.model.get_rope_index(
        batch.input_ids,
        batch.mm_token_type_ids,
        image_grid_thw=batch.image_grid_thw,
        attention_mask=batch.attention_mask,
    )
    return positions


# --- three-axis positions -----------------------------------------------------------------------------------


def test_image_position_ids_match_hand_computed_layout() -> None:
    # Three text tokens, one image with merged grid 2 rows x 3 columns, two text tokens.
    token_types = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0]])
    positions = qwen3_8_flash_next_image_position_ids(
        token_types, torch.tensor([[1, 4, 6]]), None, spatial_merge_size=2
    )

    # The image starts at position 3 and the text after it at 3 + max(rows, cols) = 6.
    expected = torch.tensor(
        [
            [[0, 1, 2, 3, 3, 3, 3, 3, 3, 6, 7]],  # temporal
            [[0, 1, 2, 3, 3, 3, 4, 4, 4, 6, 7]],  # height
            [[0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 7]],  # width
        ]
    )
    assert positions.dtype == torch.long
    assert torch.equal(positions, expected)


def test_image_position_ids_match_reference_get_rope_index(pair: _Pair) -> None:
    batch = _make_batch(_ROWS)
    reference = _hf_positions(pair.hf, batch)

    positions = qwen3_8_flash_next_image_position_ids(
        batch.mm_token_type_ids, batch.image_grid_thw, batch.attention_mask, spatial_merge_size=_MERGE
    )

    assert positions.shape == (3, 2, batch.input_ids.shape[1])
    assert torch.equal(positions, reference)
    # The comparison is not vacuous: the axes differ inside the images, the second image starts at a
    # nonzero position, and padding stays at zero.
    assert not torch.equal(reference[1], reference[2])
    assert int(reference.max()) > 20
    assert int(reference[:, 1, batch.lengths[1] :].abs().sum()) == 0
    # Negative control: the same comparison rejects swapped height/width axes and plain text positions.
    assert not torch.equal(positions[[0, 2, 1]], reference)
    text_positions = (batch.attention_mask.cumsum(-1) - 1).clamp_min(0) * batch.attention_mask
    assert not torch.equal(text_positions.expand(3, -1, -1), reference)


def test_image_position_ids_without_attention_mask_match_reference(pair: _Pair) -> None:
    batch = _make_batch([_ROWS[0]])
    reference, _ = pair.hf.model.get_rope_index(
        batch.input_ids, batch.mm_token_type_ids, image_grid_thw=batch.image_grid_thw
    )

    positions = qwen3_8_flash_next_image_position_ids(
        batch.mm_token_type_ids, batch.image_grid_thw, None, spatial_merge_size=_MERGE
    )

    assert torch.equal(positions, reference)


def test_image_position_ids_reject_inconsistent_inputs() -> None:
    token_types = torch.tensor([[0, 1, 1, 1, 1, 0]])
    with pytest.raises(ValueError, match="does not match its grid"):
        qwen3_8_flash_next_image_position_ids(token_types, torch.tensor([[1, 4, 6]]), None, spatial_merge_size=2)
    with pytest.raises(ValueError, match="2 grids but the batch has 1 image runs"):
        qwen3_8_flash_next_image_position_ids(
            token_types, torch.tensor([[1, 4, 4], [1, 4, 4]]), None, spatial_merge_size=2
        )
    with pytest.raises(ValueError, match="more image runs"):
        qwen3_8_flash_next_image_position_ids(
            torch.tensor([[1, 1, 1, 1, 0, 1, 1, 1, 1]]), torch.tensor([[1, 4, 4]]), None, spatial_merge_size=2
        )
    with pytest.raises(NotImplementedError, match="text .0. and image .1. token types only"):
        qwen3_8_flash_next_image_position_ids(
            torch.tensor([[0, 2, 2, 0]]), torch.tensor([[1, 4, 4]]), None, spatial_merge_size=2
        )


# --- weights -------------------------------------------------------------------------------------------------


def test_visual_keys_round_trip_through_state_dict_adapter(pair: _Pair) -> None:
    visual_keys = sorted(key for key in pair.hf_state if key.startswith("model.visual."))
    # patch embed (2) + position table (1) + 12 per block + merger (6)
    assert len(visual_keys) == 2 + 1 + 12 * _VISION["depth"] + 6

    native = pair.am.state_dict_adapter.from_hf({key: pair.hf_state[key] for key in visual_keys})
    assert sorted(native) == visual_keys
    assert all(torch.equal(native[key], pair.hf_state[key]) for key in visual_keys)

    am_state = pair.am.state_dict()
    assert sorted(key for key in am_state if key.startswith("model.visual.")) == visual_keys
    assert all(torch.equal(am_state[key], pair.hf_state[key]) for key in visual_keys)
    exported = pair.am.state_dict_adapter.to_hf({key: am_state[key] for key in visual_keys})
    assert sorted(exported) == visual_keys
    assert all(torch.equal(exported[key], pair.hf_state[key]) for key in visual_keys)
    assert not [key for key in pair.missing_keys if key != _TABLE_KEY]
    assert not pair.unexpected_keys


def test_language_only_build_has_no_vision_tower() -> None:
    model = _build_am(language_model_only=True)
    batch = _make_batch(_ROWS)

    assert model.model.visual is None
    assert not [key for key in model.state_dict() if key.startswith("model.visual.")]
    with pytest.raises(ValueError, match="language_model_only=True and has no vision tower"):
        _run_am(model, batch)


def test_initialize_weights_initializes_vision_tower() -> None:
    model = _build_am()
    visual = model.model.visual
    with torch.no_grad():
        for parameter in visual.parameters():
            parameter.fill_(float("nan"))
        visual.rotary_pos_emb.inv_freq.fill_(float("nan"))

    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)

    assert all(bool(torch.isfinite(parameter).all()) for parameter in visual.parameters())
    assert float(visual.blocks[0].attn.qkv.weight.detach().std()) > 0
    assert float(visual.patch_embed.proj.weight.detach().std()) > 0
    # Axial rotary frequencies over half of the head dimension (16 / 2 heads / 2 = 4).
    expected = 1.0 / (10000.0 ** (torch.arange(0, 4, 2, dtype=torch.float32) / 4))
    assert torch.equal(visual.rotary_pos_emb.inv_freq, expected)


def test_vision_rotary_frequencies_stay_fp32_through_bf16_cast() -> None:
    visual = Qwen3_8_FlashNextVisionModel(Qwen3_8_FlashNextVisionConfig(**_VISION)).to(torch.bfloat16)

    assert visual.patch_embed.proj.weight.dtype == torch.bfloat16
    inv_freq = visual.rotary_pos_emb.inv_freq
    expected = 1.0 / (10000.0 ** (torch.arange(0, 4, 2, dtype=torch.float32) / 4))
    assert inv_freq.dtype == torch.float32
    # 0.01 is not representable in BF16; a round trip through BF16 would not return this value.
    assert torch.equal(inv_freq, expected)
    assert not torch.equal(expected.to(torch.bfloat16).float(), expected)


def test_frozen_vision_tower_compute_cast_keeps_rotary_frequencies_fp32() -> None:
    # The image recipes freeze the tower; after loading and sharding, the recipe casts the
    # buffers of fully frozen modules to the BF16 compute dtype.
    model = _build_am()
    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.bfloat16)
    model.model.visual.requires_grad_(False)

    cast_frozen_modules_to_compute_dtype(model, torch.bfloat16)

    assert model.model.visual.patch_embed.proj.weight.dtype == torch.bfloat16
    inv_freq = model.model.visual.rotary_pos_emb.inv_freq
    expected = 1.0 / (10000.0 ** (torch.arange(0, 4, 2, dtype=torch.float32) / 4))
    assert inv_freq.dtype == torch.float32
    assert torch.equal(inv_freq, expected)


def test_frozen_language_model_compute_cast_keeps_text_rotary_frequencies_fp32() -> None:
    # With every parameter frozen (evaluation, or training the vision tower alone) the same
    # cast reaches the language model's rotary buffer.
    model = _build_am()
    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.bfloat16)
    model.requires_grad_(False)

    cast_frozen_modules_to_compute_dtype(model, torch.bfloat16)

    assert model.lm_head.weight.dtype == torch.bfloat16
    inv_freq = model.model.language_model.rotary_emb.inv_freq
    # Rotary width 8 (head_dim 32 x partial_rotary_factor 0.25) with rope_theta 1e7.
    expected = 1.0 / (10000000.0 ** (torch.arange(0, 8, 2, dtype=torch.float32) / 8))
    assert inv_freq.dtype == torch.float32
    assert torch.equal(inv_freq, expected)
    assert not torch.equal(expected.to(torch.bfloat16).float(), expected)


def test_vision_tower_rejects_deepstack_configuration() -> None:
    config = Qwen3_8_FlashNextVisionConfig(**{**_VISION, "deepstack_visual_indexes": [0]})
    with pytest.raises(NotImplementedError, match="deepstack"):
        Qwen3_8_FlashNextVisionModel(config)


# --- forward against the reference ---------------------------------------------------------------------------


def test_spliced_embeddings_match_reference(pair: _Pair) -> None:
    batch = _make_batch(_ROWS)
    captured: dict[str, torch.Tensor] = {}

    def capture(module, args, kwargs):
        captured["inputs_embeds"] = kwargs["inputs_embeds"].detach().clone()

    handle = pair.hf.model.language_model.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        _run_hf(pair.hf, batch)
    finally:
        handle.remove()

    with torch.no_grad():
        spliced = pair.am.model.embed_image_text(batch.input_ids, batch.pixel_values, batch.image_grid_thw)

    reference = captured["inputs_embeds"]
    assert spliced.shape == reference.shape == (2, batch.input_ids.shape[1], _TEXT["hidden_size"])
    torch.testing.assert_close(spliced, reference, rtol=0, atol=1e-6)
    # Text positions keep their token embedding; image positions do not.
    image_mask = batch.input_ids == _IMAGE
    token_embeds = pair.am.model.language_model.embed_tokens(batch.input_ids)
    assert torch.equal(spliced[~image_mask], token_embeds[~image_mask])
    assert not torch.isclose(spliced[image_mask], token_embeds[image_mask]).all()


def test_engram_hash_input_matches_reference(pair: _Pair) -> None:
    # One unpadded row: the hash input is the raw ID sequence, image placeholders included.
    batch = _make_batch([_ROWS[0]])
    hf_ngram = next(m for m in pair.hf.modules() if type(m).__name__ == "Qwen4ExpTextNGramEmbedding")
    am_ngram = pair.am.model.language_model.layers[_GDN_LAYER].ple.ple_embedding
    captured: dict[str, torch.Tensor] = {}

    def capture(name: str, index: int):
        def hook(module, args):
            captured[name] = args[index].detach().clone()

        return hook

    handles = [
        hf_ngram.register_forward_pre_hook(capture("hf_ids", 0)),
        hf_ngram.ngram_embedding.register_forward_pre_hook(capture("hf_rows", 0)),
        am_ngram.register_forward_pre_hook(capture("am_ids", 0)),
        am_ngram.ngram_embedding.register_forward_pre_hook(capture("am_rows", 0)),
    ]
    try:
        _run_hf(pair.hf, batch)
        _run_am(pair.am, batch)
    finally:
        for handle in handles:
            handle.remove()

    assert int((batch.input_ids == _IMAGE).sum()) == 12
    assert torch.equal(captured["hf_ids"], batch.input_ids)
    assert torch.equal(captured["am_ids"], batch.input_ids)
    # Table rows read by every n-gram head of every token: [batch, sequence, heads].
    assert captured["hf_rows"].shape == (1, batch.input_ids.shape[1], 16)
    assert torch.equal(captured["am_rows"].reshape(captured["hf_rows"].shape), captured["hf_rows"])


def _selected_key_masks(pair: _Pair, batch: _Batch) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Run both models and return per-layer boolean ``[batch, query, key]`` selections."""
    hf_masks: list[torch.Tensor] = []
    am_masks: list[torch.Tensor] = []
    sequence = batch.input_ids.shape[1]

    def hf_hook(module, args, output):
        mask = output[:, 0]  # [batch, query, key]; additive (0 keeps) or boolean (True keeps)
        hf_masks.append((mask == 0) if mask.is_floating_point() else mask.clone())

    def am_hook(module, args, kwargs, output):
        ids = output.long()  # [batch, query, kept], -1 padded
        mask = torch.zeros(ids.shape[0], sequence, sequence + 1, dtype=torch.bool)
        mask.scatter_(2, torch.where(ids >= 0, ids, sequence), True)
        am_masks.append(mask[..., :sequence])

    handles = [
        module.register_forward_hook(hf_hook)
        for module in pair.hf.modules()
        if type(module).__name__ == "Qwen4ExpTextQSAIndexer"
    ]
    handles += [
        module.register_forward_hook(am_hook, with_kwargs=True)
        for module in pair.am.modules()
        if type(module).__name__ == "Qwen3_8_FlashNextQSAIndexer"
    ]
    try:
        _run_hf(pair.hf, batch)
        _run_am(pair.am, batch)
    finally:
        for handle in handles:
            handle.remove()
    return hf_masks, am_masks


def test_image_text_logits_and_selected_keys_match_reference(pair: _Pair) -> None:
    batch = _make_batch(_ROWS)
    reference = _run_hf(pair.hf, batch)

    logits = _run_am(pair.am, batch)

    assert logits.shape == reference.shape == (2, batch.input_ids.shape[1], _TEXT["vocab_size"])
    assert _valid_rel_l2(reference, logits, batch.lengths) < 1e-4
    # The collator's bookkeeping key and a missing mm_token_type_ids leave the result unchanged.
    extras = _run_am(pair.am, batch, n_images_per_sample=torch.tensor([2, 1]), mm_token_type_ids=None)
    assert torch.equal(extras, logits)

    # Negative controls: swapped height/width axes and plain text positions move the logits far beyond
    # the agreement above, so the comparison depends on the three-axis layout.
    positions = _hf_positions(pair.hf, batch)
    swapped = _run_am(pair.am, batch, position_ids=positions[[0, 2, 1]])
    assert _valid_rel_l2(reference, swapped, batch.lengths) > 1e-2
    text_positions = torch.arange(batch.input_ids.shape[1]).expand(3, 2, -1)
    assert _valid_rel_l2(reference, _run_am(pair.am, batch, position_ids=text_positions), batch.lengths) > 1e-2

    # Every QSA layer selects the same keys for every valid query. The indexer keeps two blocks of four
    # tokens plus an incomplete tail block, so every query with twelve or more causal keys drops some.
    hf_masks, am_masks = _selected_key_masks(pair, batch)
    assert len(hf_masks) == len(am_masks) == len(_QSA_LAYERS)
    for hf_mask, am_mask in zip(hf_masks, am_masks):
        for row, length in enumerate(batch.lengths):
            reference_keys = hf_mask[row, :length, :length].bool()
            assert torch.equal(am_mask[row, :length, :length], reference_keys)
            dropping = reference_keys.sum(-1) < torch.arange(1, length + 1)
            assert dropping.tolist() == [query >= 11 for query in range(length)]


def test_image_forward_backpropagates_into_language_model_and_vision_tower() -> None:
    model = _build_am().train()
    batch = _make_batch(_ROWS)
    with torch.compiler.set_stance("force_eager"):
        logits = model(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            pixel_values=batch.pixel_values,
            image_grid_thw=batch.image_grid_thw,
            mm_token_type_ids=batch.mm_token_type_ids,
        ).logits
    labels = batch.input_ids.masked_fill(batch.attention_mask == 0, -100)
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten(), ignore_index=-100)
    loss.backward()

    language_model = model.model.language_model
    assert bool(torch.isfinite(loss))
    for parameter in (
        language_model.embed_tokens.weight,
        language_model.layers[_GDN_LAYER].linear_attn.in_proj_qkv.weight,
        language_model.layers[_GDN_LAYER].ple.key_proj.weight,
        language_model.layers[_QSA_LAYERS[0]].self_attn.q_proj.weight,
        model.lm_head.weight,
        model.model.visual.merger.linear_fc2.weight,
        model.model.visual.patch_embed.proj.weight,
    ):
        assert parameter.grad is not None
        assert float(parameter.grad.abs().sum()) > 0


def test_mtp_head_reads_merged_image_features_at_the_decoder_positions() -> None:
    """Slot ``t`` of the MTP head takes what the decoder consumes at ``t + 1``, an image feature included."""
    model = _build_am(num_nextn_predict_layers=1).train()
    # Row 0 starts with an image, holds two adjacent images and ends with an image; row 1 is right-padded.
    batch = _make_batch([[(1, 4, 6), (1, 6, 4), 5, (1, 4, 4)], [4, (1, 4, 4), 12]])
    decoder = model.model.language_model
    seen: dict[str, torch.Tensor] = {}
    decoder.register_forward_pre_hook(
        lambda module, args, kwargs: seen.update(decoder_embeds=kwargs["inputs_embeds"]), with_kwargs=True
    )
    decoder.layers[_QSA_LAYERS[-1]].register_forward_pre_hook(
        lambda module, args, kwargs: seen.update(decoder_freqs=kwargs["freqs_cis"]), with_kwargs=True
    )
    model.mtp.register_forward_pre_hook(
        lambda module, args, kwargs: seen.update(next_embeds=kwargs["embed_inputs"][0], mtp_freqs=kwargs["freqs_cis"]),
        with_kwargs=True,
    )
    with torch.compiler.set_stance("force_eager"):
        output = model(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            pixel_values=batch.pixel_values,
            image_grid_thw=batch.image_grid_thw,
            mm_token_type_ids=batch.mm_token_type_ids,
        )
        features = model.model.visual(batch.pixel_values, grid_thw=batch.image_grid_thw).pooler_output
    (states,) = output.mtp_per_depth_h
    assert states.shape == (*batch.input_ids.shape, _TEXT["hidden_size"])

    # By hand: shift the decoder's own input stream by one slot inside each row; nothing follows the
    # last real token or padding.
    decoder_embeds = seen["decoder_embeds"]
    expected = torch.zeros_like(decoder_embeds)
    for row, length in enumerate(batch.lengths):
        expected[row, : length - 1] = decoder_embeds[row, 1:length]
    assert torch.equal(seen["next_embeds"], expected)

    # The slot before every placeholder (the image start token or the previous placeholder) receives
    # that placeholder's own merged feature, in image order, not the placeholder token's embedding.
    image_mask = batch.input_ids == _IMAGE
    before_placeholder = torch.zeros_like(image_mask)
    before_placeholder[:, :-1] = image_mask[:, 1:]
    torch.testing.assert_close(seen["next_embeds"][before_placeholder], features.detach(), rtol=1e-6, atol=1e-7)
    placeholder_embedding = decoder.embed_tokens.weight[_IMAGE]
    assert not torch.isclose(seen["next_embeds"][before_placeholder], placeholder_embedding, atol=1e-4).all(-1).any()
    # The last placeholder of an image is followed by the image end token.
    last_placeholder = image_mask.clone()
    last_placeholder[:, :-1] &= ~image_mask[:, 1:]
    end_embedding = decoder.embed_tokens.weight[_VISION_END].expand(int(last_placeholder.sum()), -1)
    assert torch.equal(seen["next_embeds"][last_placeholder], end_embedding)

    # The head's layer rotates with the decoder's three-axis positions.
    assert torch.equal(seen["mtp_freqs"], seen["decoder_freqs"])

    # A loss on the MTP states alone reaches the vision tower through the shifted image features.
    valid = batch.attention_mask.bool()
    assert bool(torch.isfinite(states[valid]).all())
    states[valid].square().sum().backward()
    assert float(model.model.visual.merger.linear_fc2.weight.grad.abs().sum()) > 0
    assert float(model.mtp.layers[0].fc_embedding.weight.grad.abs().sum()) > 0


@pytest.mark.parametrize("combination", ["packed", "context_parallel", "pipeline"])
def test_image_inputs_with_mtp_keep_the_rejected_combinations(
    combination: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _build_am(num_nextn_predict_layers=1).train()
    batch = _make_batch(_ROWS)
    inputs = {
        "input_ids": batch.input_ids,
        "attention_mask": batch.attention_mask,
        "pixel_values": batch.pixel_values,
        "image_grid_thw": batch.image_grid_thw,
    }
    if combination == "packed":
        with pytest.raises(NotImplementedError, match="image inputs are not supported with packed sequences"):
            model(**inputs, _packed_seq_ids=torch.tensor([[1] * 20 + [2] * 16]))
    elif combination == "context_parallel":
        with pytest.raises(NotImplementedError, match="not supported with context parallelism"):
            model.prepare_model_inputs_for_cp(dict(inputs))
        monkeypatch.setattr(model, "_cp_enabled", True, raising=False)
        with pytest.raises(NotImplementedError, match="image inputs are not supported with context parallelism"):
            model(**inputs)
    else:
        monkeypatch.setattr(model, "lm_head", None)
        with pytest.raises(NotImplementedError, match="image inputs are not supported with pipeline parallelism"):
            model(**inputs)


# --- rejected input combinations -----------------------------------------------------------------------------


def _image_inputs(batch: _Batch) -> dict[str, torch.Tensor]:
    return {
        "input_ids": batch.input_ids,
        "attention_mask": batch.attention_mask,
        "pixel_values": batch.pixel_values,
        "image_grid_thw": batch.image_grid_thw,
    }


def test_video_inputs_are_rejected(pair: _Pair) -> None:
    batch = _make_batch(_ROWS)
    with pytest.raises(NotImplementedError, match="video inputs are not supported"):
        pair.am(
            input_ids=batch.input_ids,
            pixel_values_videos=batch.pixel_values,
            video_grid_thw=batch.image_grid_thw,
        )


def test_image_inputs_with_context_parallelism_are_rejected(pair: _Pair, monkeypatch: pytest.MonkeyPatch) -> None:
    batch = _make_batch(_ROWS)
    with pytest.raises(NotImplementedError, match="not supported with context parallelism"):
        pair.am.prepare_model_inputs_for_cp(_image_inputs(batch))
    monkeypatch.setattr(pair.am, "_cp_enabled", True, raising=False)
    with pytest.raises(NotImplementedError, match="image inputs are not supported with context parallelism"):
        pair.am(**_image_inputs(batch))


def test_image_inputs_with_pipeline_parallelism_are_rejected(pair: _Pair, monkeypatch: pytest.MonkeyPatch) -> None:
    batch = _make_batch(_ROWS)
    # The VLM recipe stages media on the first stage instead of passing pixel_values.
    monkeypatch.setattr(pair.am, "_vlm_pixel_values_chunks", [batch.pixel_values], raising=False)
    monkeypatch.setattr(pair.am, "_vlm_chunk_idx", 0, raising=False)
    with pytest.raises(NotImplementedError, match="not supported with pipeline parallelism"):
        pair.am(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
    monkeypatch.undo()
    # A stage that does not own the LM head.
    monkeypatch.setattr(pair.am, "lm_head", None)
    with pytest.raises(NotImplementedError, match="image inputs are not supported with pipeline parallelism"):
        pair.am(**_image_inputs(batch))


@pytest.mark.parametrize(
    "packing",
    [
        {"qkv_format": "thd"},
        {"seq_lens": torch.tensor([[20, 16]])},
        {"cu_seqlens": torch.tensor([0, 20, 36])},
        {"_packed_seq_ids": torch.ones(1, 36, dtype=torch.long)},
    ],
    ids=["thd", "seq_lens", "cu_seqlens", "packed_seq_ids"],
)
def test_image_inputs_with_packed_sequences_are_rejected(pair: _Pair, packing: dict[str, object]) -> None:
    batch = _make_batch(_ROWS)
    with pytest.raises(NotImplementedError, match="image inputs are not supported with packed sequences"):
        pair.am(**_image_inputs(batch), **packing)


def test_image_placeholder_count_mismatch_is_rejected(pair: _Pair) -> None:
    batch = _make_batch(_ROWS)
    input_ids = batch.input_ids.clone()
    input_ids[0, 4] = 0  # one placeholder of the first image becomes text

    with pytest.raises(ValueError, match="15 image placeholder tokens but the images produce 16 features"):
        pair.am(**{**_image_inputs(batch), "input_ids": input_ids})
    with pytest.raises(ValueError, match="requires input_ids and image_grid_thw"):
        pair.am(input_ids=batch.input_ids, pixel_values=batch.pixel_values)
