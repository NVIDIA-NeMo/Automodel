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

"""Dispatch registry mapping target architecture -> EAGLE draft model.

Mirrors SpecForge's ``modeling/auto.py`` pattern but keyed by HF
``architectures`` string instead of by config class. The string key avoids a
hard import dependency on every individual HF ``*Config`` class (which can
differ between transformers versions) and matches NeMo AutoModel's existing
``_transformers/registry.MODEL_ARCH_MAPPING`` style.

The dense draft (``LlamaEagle3DraftModel`` / ``LlamaEagleDraftModel``) covers
most registered architectures: the implementation is config-driven and reads
``attention_bias``, ``mlp_bias``, ``head_dim``, ``rope_theta`` /
``rope_scaling``, and ``rms_norm_eps`` directly from the target config.
Adding an architecture that fits this shape is a one-line registry
append. Architectures that need a different draft get a new ``draft_cls``
entry pointing at a dedicated draft module -- e.g. gpt-oss
(``GptOssForCausalLM``), whose YaRN RoPE (``rope_type="yarn"``) is not
implemented by ``LlamaRotaryEmbedding``, uses :class:`GptOssEagle3DraftModel`
(a thin subclass that swaps in gpt-oss's YaRN rotary so the draft stays
positionally consistent with the target). See ``draft_gpt_oss.py`` for the
rationale.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from transformers import PretrainedConfig, PreTrainedModel

from nemo_automodel.components.speculative.eagle.draft_deepseek import DeepseekV3Eagle3DraftModel
from nemo_automodel.components.speculative.eagle.draft_gemma import Gemma4Eagle3DraftModel, gemma4_eagle4_draft_config
from nemo_automodel.components.speculative.eagle.draft_gpt_oss import GptOssEagle3DraftModel
from nemo_automodel.components.speculative.eagle.draft_kimi_k3 import KimiK3Eagle3DraftModel
from nemo_automodel.components.speculative.eagle.draft_llama import LlamaEagle3DraftModel
from nemo_automodel.components.speculative.eagle.draft_llama_v12 import LlamaEagleDraftModel
from nemo_automodel.components.speculative.eagle.vispec_draft import VispecDraftModel


@dataclass(frozen=True)
class DraftSpec:
    """How to build an EAGLE draft model for a particular target architecture.

    Attributes:
        draft_cls: The draft model class.
        eagle4_draft_config: Maps the target's (text) config to the Llama-style
            ``LlamaForCausalLMEagle4`` draft config dict that ``recipe_args.eagle4``
            builds the EAGLE-4 draft from; ``None`` when EAGLE-4 is unsupported.
    """

    draft_cls: type[PreTrainedModel]
    eagle4_draft_config: Callable[[PretrainedConfig], dict[str, Any]] | None = None  # noqa: ANN401


def _target_config_dict(config: PretrainedConfig) -> dict[str, Any]:  # noqa: ANN401
    """EAGLE-4 draft config of a dense Llama-style target: its own config, as a dict."""
    return config.to_dict()


# Llama-style dense LLMs. The dense draft works for any architecture in this
# tuple as long as the target supports HuggingFace's
# ``output_hidden_states=True`` mechanism. This includes MoE backbones
# (e.g. ``Qwen3MoeForCausalLM``): the draft only consumes the post-block
# hidden states emitted by ``register_forward_hook`` on each decoder layer,
# not the per-expert routing internals -- so an MoE target is treated
# identically to a dense target end-to-end.
_DENSE_ARCHITECTURES: tuple[str, ...] = (
    "LlamaForCausalLM",
    "Phi3ForCausalLM",
    "Qwen3ForCausalLM",
    "Qwen3MoeForCausalLM",
)


EAGLE3_DRAFT_REGISTRY: dict[str, DraftSpec] = {
    arch: DraftSpec(draft_cls=LlamaEagle3DraftModel, eagle4_draft_config=_target_config_dict)
    for arch in _DENSE_ARCHITECTURES
}

# gpt-oss MoE target. The draft is still Llama-style dense (it only consumes
# post-block hidden states, like any MoE target), but it needs a dedicated
# draft class to reproduce gpt-oss's YaRN RoPE -- see ``draft_gpt_oss.py``.
# Only EAGLE-3 is wired up; EAGLE-1/2 for gpt-oss is not validated yet.
EAGLE3_DRAFT_REGISTRY["GptOssForCausalLM"] = DraftSpec(draft_cls=GptOssEagle3DraftModel)

# DeepSeek-V3 MLA target. Multi-head Latent Attention (low-rank q/kv projections,
# interleaved RoPE on the rope slice, and a value head dim that differs from the
# q/k head dim) cannot be represented by the Llama-style dense draft, so it gets a
# dedicated MLA draft -- see ``draft_deepseek.py``. Only EAGLE-3 is wired up.
EAGLE3_DRAFT_REGISTRY["DeepseekV3ForCausalLM"] = DraftSpec(draft_cls=DeepseekV3Eagle3DraftModel)

# Gemma4 multimodal target (``Gemma4ForConditionalGeneration``). The draft is
# Llama-style dense (it consumes only post-block hidden states from the frozen
# target's text backbone), but the Gemma4 *text* config needs two quirks
# reconciled before the shared draft can build -- the ``hidden_activation`` key
# and the nested per-attention-type ``rope_parameters`` -- so it gets a thin
# dedicated draft class. See ``draft_gemma.py`` for the rationale. The target's
# decoder config is nested under ``config.text_config`` (the draft is built from
# it via ``config.get_text_config()`` in the recipe) and its decoder layers live
# under ``model.language_model.layers`` (handled by the target wrapper's
# ``_get_transformer_layers``). Only EAGLE-3 is wired up.
EAGLE3_DRAFT_REGISTRY["Gemma4ForConditionalGeneration"] = DraftSpec(
    draft_cls=Gemma4Eagle3DraftModel, eagle4_draft_config=gemma4_eagle4_draft_config
)

# Kimi K3 target: a hybrid KDA / MLA backbone whose full-attention layers use NoPE
# MLA with an output gate and a SiTU MLP, so neither the dense draft nor the
# DeepSeek MLA draft (which always rotates the rope slice) fits -- see
# ``draft_kimi_k3.py``. The draft mirrors one MLA layer and drops KDA, the routed
# experts and the attention-residual mixer. Both the text-only checkpoint
# (``KimiK3ForCausalLM``) and the vision-language one (``KimiK3ForConditionalGeneration``,
# whose decoder config is nested under ``config.text_config``) map to it; the draft
# is text-only in either case. Only EAGLE-3 is wired up.
EAGLE3_DRAFT_REGISTRY["KimiK3ForCausalLM"] = DraftSpec(draft_cls=KimiK3Eagle3DraftModel)
EAGLE3_DRAFT_REGISTRY["KimiK3ForConditionalGeneration"] = DraftSpec(draft_cls=KimiK3Eagle3DraftModel)


EAGLE1_DRAFT_REGISTRY: dict[str, DraftSpec] = {
    arch: DraftSpec(draft_cls=LlamaEagleDraftModel) for arch in _DENSE_ARCHITECTURES
}


# ViSpec targets are vision-language models. The draft itself is the Llama-style
# EAGLE-1/2 dense draft plus ViSpec's image adaptor, and it consumes the target's
# *text* config (hidden size, head count, RoPE), so any VLM whose language tower
# fits that shape is a one-line append here.
VISPEC_DRAFT_REGISTRY: dict[str, DraftSpec] = {
    "Qwen2_5_VLForConditionalGeneration": DraftSpec(draft_cls=VispecDraftModel),
    "Qwen3VLForConditionalGeneration": DraftSpec(draft_cls=VispecDraftModel),
    "Qwen3VLMoeForConditionalGeneration": DraftSpec(draft_cls=VispecDraftModel),
}

# ViSpec stage 1 uses the same VLM as a frozen text-only teacher, but its draft
# has no image modules yet. Stage 2 loads this checkpoint into ``VispecDraftModel``
# with ``strict=False`` and initializes the added vision parameters separately.
VISPEC_STAGE1_DRAFT_REGISTRY: dict[str, DraftSpec] = {
    "Qwen2_5_VLForConditionalGeneration": DraftSpec(draft_cls=LlamaEagleDraftModel),
    "Qwen3VLForConditionalGeneration": DraftSpec(draft_cls=LlamaEagleDraftModel),
    "Qwen3VLMoeForConditionalGeneration": DraftSpec(draft_cls=LlamaEagleDraftModel),
}


def _resolve(architectures: list[str], registry: dict[str, DraftSpec], recipe_name: str) -> DraftSpec:
    """Return the first registered draft spec matching any architecture in the list."""
    for arch in architectures:
        spec = registry.get(arch)
        if spec is not None:
            return spec
    raise ValueError(
        f"{recipe_name}: no EAGLE draft spec registered for any of {architectures}. "
        f"Supported architectures: {sorted(registry)}."
    )


def resolve_eagle3_draft_spec(architectures: list[str]) -> DraftSpec:
    """Resolve the EAGLE-3 draft spec for a target's ``config.architectures`` field."""
    return _resolve(architectures, EAGLE3_DRAFT_REGISTRY, "TrainEagle3Recipe")


def resolve_eagle1_draft_spec(architectures: list[str]) -> DraftSpec:
    """Resolve the EAGLE-1 / EAGLE-2 draft spec for a target's ``config.architectures`` field."""
    return _resolve(architectures, EAGLE1_DRAFT_REGISTRY, "TrainEagle1Recipe")


def resolve_vispec_draft_spec(architectures: list[str]) -> DraftSpec:
    """Resolve the ViSpec draft spec for a VLM target's ``config.architectures`` field."""
    return _resolve(architectures, VISPEC_DRAFT_REGISTRY, "TrainVispecRecipe")


def resolve_vispec_stage1_draft_spec(architectures: list[str]) -> DraftSpec:
    """Resolve the text-only EAGLE draft spec for ViSpec stage 1."""
    return _resolve(architectures, VISPEC_STAGE1_DRAFT_REGISTRY, "TrainVispecStage1Recipe")
