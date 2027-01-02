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


import importlib
import importlib.metadata
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from types import ModuleType
from typing import Dict, Tuple, Type, Union

import torch.nn as nn
from transformers.configuration_utils import PretrainedConfig

logger = logging.getLogger(__name__)

# Static mapping: architecture name → (module_path, class_name[, tags]).
# Analogous to HuggingFace transformers' MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.
# Models are loaded lazily on first access rather than imported at startup.
# Optional third element is a set of tags (e.g. {"retrieval"}) used by
# downstream code to classify model archs without importing them.
# "hf_parallelizer" opts the HF wrapper into the owning package's
# parallelization.PARALLELIZER; it requires compatibility with the HF layout.
MODEL_ARCH_MAPPING = OrderedDict(
    [
        ("River1ForCausalLM", ("nemo_automodel.components.models.river1.model", "River1ForCausalLM")),
        (
            "Lfm2VlForConditionalGeneration",
            ("nemo_automodel.components.models.d1.vl_model", "Lfm2VlForConditionalGeneration"),
        ),
        ("D1OmniModel", ("nemo_automodel.components.models.d1.model", "D1OmniModel")),
        (
            "BagelForUnifiedMultimodal",
            (
                "nemo_automodel.components.models.bagel.model",
                "BagelForUnifiedMultimodal",
            ),
        ),
        (
            "BagelForConditionalGeneration",
            (
                "nemo_automodel.components.models.bagel.model",
                "BagelForUnifiedMultimodal",
            ),
        ),
        (
            "BaichuanForCausalLM",
            ("nemo_automodel.components.models.baichuan.model", "BaichuanForCausalLM"),
        ),
        (
            "BailingMoeV2ForCausalLM",
            ("nemo_automodel.components.models.ling_v2.model", "BailingMoeV2ForCausalLM"),
        ),
        (
            "DeepseekV3ForCausalLM",
            ("nemo_automodel.components.models.deepseek_v3.model", "DeepseekV3ForCausalLM"),
        ),
        (
            "DeepseekV32ForCausalLM",
            ("nemo_automodel.components.models.deepseek_v32.model", "DeepseekV32ForCausalLM"),
        ),
        (
            "DeepseekV4ForCausalLM",
            ("nemo_automodel.components.models.deepseek_v4.model", "DeepseekV4ForCausalLM", {"hf_parallelizer"}),
        ),
        (
            "DeepseekV41ForCausalLM",
            ("nemo_automodel.components.models.deepseek_v41.model", "DeepseekV41ForCausalLM"),
        ),
        (
            "DiffusionGemmaForBlockDiffusion",
            ("nemo_automodel.components.models.diffusion_gemma.model", "DiffusionGemmaForBlockDiffusion"),
        ),
        (
            "ErgoForCausalLM",
            ("nemo_automodel.components.models.ergo.model", "ErgoForCausalLM"),
        ),
        (
            "Ernie4_5_MoeForCausalLM",
            ("nemo_automodel.components.models.ernie4_5.model", "Ernie4_5_MoeForCausalLM"),
        ),
        (
            "Ernie5_5_MoeForCausalLM",
            ("nemo_automodel.components.models.ernie5_5.model", "Ernie5_5_MoeForCausalLM"),
        ),
        (
            "Ernie5_5MTPForCausalLM",
            ("nemo_automodel.components.models.ernie5_5.mtp_training", "Ernie5_5MTPForCausalLM"),
        ),
        (
            "FlintForCausalLM",
            ("nemo_automodel.components.models.flint.model", "FlintForCausalLM"),
        ),
        (
            "Glm4MoeForCausalLM",
            ("nemo_automodel.components.models.glm4_moe.model", "Glm4MoeForCausalLM"),
        ),
        (
            "Glm4MoeLiteForCausalLM",
            ("nemo_automodel.components.models.glm4_moe_lite.model", "Glm4MoeLiteForCausalLM"),
        ),
        (
            "GlmMoeDsaForCausalLM",
            ("nemo_automodel.components.models.glm_moe_dsa.model", "GlmMoeDsaForCausalLM"),
        ),
        (
            "GlmLoopForConditionalGeneration",
            ("nemo_automodel.components.models.glm_loop.model", "GlmLoopForConditionalGeneration"),
        ),
        (
            "Glm5NextForConditionalGeneration",
            (
                "nemo_automodel.components.models.glm5_next.model",
                "Glm5NextForConditionalGeneration",
            ),
        ),
        (
            "Gemma4ForConditionalGeneration",
            ("nemo_automodel.components.models.gemma4_moe.model", "Gemma4ForConditionalGeneration"),
        ),
        (
            "Gemma4UnifiedForConditionalGeneration",
            (
                "nemo_automodel.components.models.gemma4_unified.model",
                "Gemma4UnifiedForConditionalGeneration",
            ),
        ),
        (
            "Gemma4AssistantForCausalLM",
            ("nemo_automodel.components.models.gemma4_drafter.model", "Gemma4DrafterForCausalLM"),
        ),
        (
            "GptOssForCausalLM",
            ("nemo_automodel.components.models.gpt_oss.model", "GptOssForCausalLM"),
        ),
        (
            "KimiK25ForConditionalGeneration",
            ("nemo_automodel.components.models.kimi_k25_vl.model", "KimiK25VLForConditionalGeneration"),
        ),
        (
            "KimiK25VLForConditionalGeneration",
            ("nemo_automodel.components.models.kimi_k25_vl.model", "KimiK25VLForConditionalGeneration"),
        ),
        (
            "KimiK3ForConditionalGeneration",
            ("nemo_automodel.components.models.kimi_k3.multimodal", "KimiK3ForConditionalGeneration"),
        ),
        (
            "KimiK3ForCausalLM",
            ("nemo_automodel.components.models.kimi_k3.model", "KimiK3ForCausalLM"),
        ),
        (
            "KimiK31ForConditionalGeneration",
            ("nemo_automodel.components.models.kimi_k3.multimodal", "KimiK31ForConditionalGeneration"),
        ),
        (
            "KimiVLForConditionalGeneration",
            ("nemo_automodel.components.models.kimivl.model", "KimiVLForConditionalGeneration"),
        ),
        (
            "KimiLinear48BForCausalLM",
            ("nemo_automodel.components.models.kimi_linear.model", "KimiLinear48BForCausalLM"),
        ),
        (
            "LlamaBidirectionalForSequenceClassification",
            (
                "nemo_automodel.components.models.llama_bidirectional.model",
                "LlamaBidirectionalForSequenceClassification",
                {"retrieval"},
            ),
        ),
        (
            "LlamaBidirectionalModel",
            ("nemo_automodel.components.models.llama_bidirectional.model", "LlamaBidirectionalModel", {"retrieval"}),
        ),
        (
            "LlamaNemotronVLModel",
            ("nemo_automodel.components.models.llama_nemotron_vl.model", "LlamaNemotronVLModel", {"retrieval"}),
        ),
        (
            "LlamaForCausalLM",
            ("nemo_automodel.components.models.llama.model", "LlamaForCausalLM"),
        ),
        (
            "MiniMaxM2ForCausalLM",
            ("nemo_automodel.components.models.minimax_m2.model", "MiniMaxM2ForCausalLM"),
        ),
        (
            "MiniMaxM3SparseForConditionalGeneration",
            (
                "nemo_automodel.components.models.minimax_m3_vl.model",
                "MiniMaxM3SparseForConditionalGeneration",
            ),
        ),
        (
            "MiMoV2FlashForCausalLM",
            ("nemo_automodel.components.models.mimo_v2_flash.model", "MiMoV2FlashForCausalLM"),
        ),
        (
            "MiMoV2ForCausalLM",
            ("nemo_automodel.components.models.mimo_v2_flash.model", "MiMoV2ForCausalLM"),
        ),
        (
            "MiMoV25ForCausalLM",
            ("nemo_automodel.components.models.mimo_v25.model", "MiMoV2ForCausalLM"),
        ),
        (
            "LafaForCausalLM",
            ("nemo_automodel.components.models.lafa.model", "LafaForCausalLM"),
        ),
        (
            "LagunaForCausalLM",
            ("nemo_automodel.components.models.laguna.model", "LagunaForCausalLM"),
        ),
        (
            "Lfm3ForCausalLM",
            ("nemo_automodel.components.models.lfm3.model", "Lfm3ForCausalLM"),
        ),
        (
            "Lfm3VlForConditionalGeneration",
            ("nemo_automodel.components.models.lfm3.vl_model", "Lfm3VlForConditionalGeneration"),
        ),
        (
            "Ministral3ForCausalLM",
            ("nemo_automodel.components.models.mistral3.model", "Ministral3ForCausalLM"),
        ),
        (
            "Ministral3BidirectionalModel",
            (
                "nemo_automodel.components.models.ministral_bidirectional.model",
                "Ministral3BidirectionalModel",
                {"retrieval"},
            ),
        ),
        (
            "NemotronForDecision",
            ("nemo_automodel.components.models.nemotron_decision.model", "NemotronForDecision"),
        ),
        (
            "Mistral3BidirectionalModel",
            (
                "nemo_automodel.components.models.ministral_bidirectional.model",
                "Mistral3BidirectionalModel",
                {"retrieval"},
            ),
        ),
        (
            "Mistral3VLBidirectionalForSequenceClassification",
            (
                "nemo_automodel.components.models.ministral_bidirectional.model",
                "Mistral3VLBidirectionalForSequenceClassification",
                {"retrieval"},
            ),
        ),
        (
            "MistralLarge4ForConditionalGeneration",
            ("nemo_automodel.components.models.mistral_large4.multimodal", "MistralLarge4ForConditionalGeneration"),
        ),
        (
            "MistralLarge4ForCausalLM",
            ("nemo_automodel.components.models.mistral_large4.model", "MistralLarge4ForCausalLM"),
        ),
        (
            "Mistral4ForCausalLM",
            ("nemo_automodel.components.models.mistral4.model", "Mistral4ForCausalLM"),
        ),
        (
            "Mistral3ForConditionalGeneration",
            ("nemo_automodel.components.models.mistral4.model", "Mistral3ForConditionalGeneration"),
        ),
        (
            "Mistral3FP8VLMForConditionalGeneration",
            (
                "nemo_automodel.components.models.mistral3_vlm.model",
                "Mistral3FP8VLMForConditionalGeneration",
            ),
        ),
        (
            "Qwen3RerankerForCausalReranking",
            ("nemo_automodel.components.models.qwen3_reranker.model", "Qwen3RerankerForCausalReranking"),
        ),
        (
            "NemotronHForCausalLM",
            ("nemo_automodel.components.models.nemotron_v3.model", "NemotronHForCausalLM", {"hf_parallelizer"}),
        ),
        (
            "NemotronH_Nano_Omni_Reasoning_V3",
            (
                "nemo_automodel.components.models.nemotron_omni.model",
                "NemotronOmniForConditionalGeneration",
            ),
        ),
        (
            "NemotronH_Omni_Reasoning_V3",
            (
                "nemo_automodel.components.models.nemotron_omni.model",
                "NemotronOmniForConditionalGeneration",
            ),
        ),
        (
            "NemotronParseForConditionalGeneration",
            ("nemo_automodel.components.models.nemotron_parse.model", "NemotronParseForConditionalGeneration"),
        ),
        (
            "MuseGlimmerForConditionalGeneration",
            ("nemo_automodel.components.models.muse_glimmer.model", "MuseGlimmerForConditionalGeneration"),
        ),
        (
            "MuseSparkForConditionalGeneration",
            ("nemo_automodel.components.models.muse_spark.model", "MuseSpark1xOmniForCausalLM"),
        ),
        (
            "MuseSpark1xOmniForCausalLM",
            ("nemo_automodel.components.models.muse_spark.model", "MuseSpark1xOmniForCausalLM"),
        ),
        (
            "LLaVAOneVision1_5_ForConditionalGeneration",
            (
                "nemo_automodel.components.models.llava_onevision.model",
                "LLaVAOneVision1_5_ForConditionalGeneration",
            ),
        ),
        (
            "HYV3ForCausalLM",
            ("nemo_automodel.components.models.hy_v3.model", "HYV3ForCausalLM"),
        ),
        (
            "HYV4FlashForConditionalGeneration",
            ("nemo_automodel.components.models.hy_v4_flash.model", "HYV4FlashForConditionalGeneration"),
        ),
        (
            "HyMT2ForCausalLM",
            ("nemo_automodel.components.models.hy_mt2.model", "HyMT2ForCausalLM"),
        ),
        (
            "HunyuanImage3ForCausalMM",
            ("nemo_automodel.components.models.hunyuan_image3.model", "HunyuanImage3ForCausalMM"),
        ),
        (
            "Qwen2ForCausalLM",
            ("nemo_automodel.components.models.qwen2.model", "Qwen2ForCausalLM"),
        ),
        (
            "Qwen3ForCausalLM",
            ("nemo_automodel.components.models.qwen3.model", "Qwen3ForCausalLM"),
        ),
        (
            "Y2kSwaForCausalLM",
            ("nemo_automodel.components.models.relic_y2k.model", "Y2kSwaForCausalLM"),
        ),
        (
            "Qwen2_5OmniModel",
            (
                "nemo_automodel.components.models.qwen2_5_omni.model",
                "Qwen2_5OmniThinkerForConditionalGeneration",
            ),
        ),
        (
            "Qwen2_5OmniForConditionalGeneration",
            (
                "nemo_automodel.components.models.qwen2_5_omni.model",
                "Qwen2_5OmniThinkerForConditionalGeneration",
            ),
        ),
        (
            "Qwen2_5OmniThinkerForConditionalGeneration",
            (
                "nemo_automodel.components.models.qwen2_5_omni.model",
                "Qwen2_5OmniThinkerForConditionalGeneration",
            ),
        ),
        (
            "Qwen3MoeForCausalLM",
            ("nemo_automodel.components.models.qwen3_moe.model", "Qwen3MoeForCausalLM"),
        ),
        (
            "BeamForCausalLM",
            ("nemo_automodel.components.models.beam.model", "BeamForCausalLM"),
        ),
        (
            "Qwen3NextForCausalLM",
            ("nemo_automodel.components.models.qwen3_next.model", "Qwen3NextForCausalLM"),
        ),
        (
            "Qwen3_5ForCausalLM",
            ("nemo_automodel.components.models.qwen3_5.model", "Qwen3_5ForCausalLM", {"hf_parallelizer"}),
        ),
        (
            "Qwen3_5ForConditionalGeneration",
            ("nemo_automodel.components.models.qwen3_5.model", "Qwen3_5ForConditionalGeneration", {"hf_parallelizer"}),
        ),
        (
            "Qwen3OmniMoeForConditionalGeneration",
            (
                "nemo_automodel.components.models.qwen3_omni_moe.model",
                "Qwen3OmniMoeThinkerForConditionalGeneration",
            ),
        ),
        (
            "Qwen3VLMoeForConditionalGeneration",
            ("nemo_automodel.components.models.qwen3_vl_moe.model", "Qwen3VLMoeForConditionalGeneration"),
        ),
        (
            "Qwen3VLForConditionalGeneration",
            ("nemo_automodel.components.models.qwen3_vl.model", "Qwen3VLForConditionalGeneration"),
        ),
        (
            "Qwen3_5MoeForCausalLM",
            ("nemo_automodel.components.models.qwen3_5_moe.model", "Qwen3_5MoeForCausalLM"),
        ),
        (
            "Qwen3_5MoeForConditionalGeneration",
            ("nemo_automodel.components.models.qwen3_5_moe.model", "Qwen3_5MoeForConditionalGeneration"),
        ),
        (
            "Qwen3_8_FlashNextForConditionalGeneration",
            ("nemo_automodel.components.models.qwen3_8_flash_next.model", "Qwen3_8_FlashNextForConditionalGeneration"),
        ),
        (
            # Immutable checkpoint dumps predate the Qwen3.8-Flash-Next rename.
            "Qwen4ExpForConditionalGeneration",
            ("nemo_automodel.components.models.qwen3_8_flash_next.model", "Qwen3_8_FlashNextForConditionalGeneration"),
        ),
        (
            # Qwen4 MoE checkpoints (Qwen4-35B-A3B) share the Qwen3.8-Flash-Next architecture family and
            # implementation; sizes and the Engram table layout come from the checkpoint configuration.
            "Qwen4MoeForConditionalGeneration",
            ("nemo_automodel.components.models.qwen3_8_flash_next.model", "Qwen3_8_FlashNextForConditionalGeneration"),
        ),
        (
            "Step3p6ForConditionalGeneration",
            ("nemo_automodel.components.models.step3p7.model", "Step3p7ForConditionalGeneration"),
        ),
        ("Step5ForCausalLM", ("nemo_automodel.components.models.step5.model", "Step5ForCausalLM")),
        (
            "Step5ForConditionalGeneration",
            ("nemo_automodel.components.models.step5.model", "Step5ForConditionalGeneration"),
        ),
        (
            "Step3p5ForCausalLM",
            ("nemo_automodel.components.models.step3p5.model", "Step3p5ForCausalLM"),
        ),
        (
            "InklingForConditionalGeneration",
            ("nemo_automodel.components.models.inkling.model", "InklingForConditionalGeneration"),
        ),
        (
            "Inkling2ForConditionalGeneration",
            ("nemo_automodel.components.models.inkling2.multimodal", "Inkling2ForConditionalGeneration"),
        ),
        # Architecture name declared by the released looped Inkling2 checkpoints.
        (
            "Inkling2LoopForConditionalGeneration",
            ("nemo_automodel.components.models.inkling2.multimodal", "Inkling2ForConditionalGeneration"),
        ),
        (
            "Inkling2ForCausalLM",
            ("nemo_automodel.components.models.inkling2.model", "Inkling2ForCausalLM"),
        ),
        (
            "Step3p7ForConditionalGeneration",
            ("nemo_automodel.components.models.step3p7.model", "Step3p7ForConditionalGeneration"),
        ),
        ("PraxisPolicy", ("nemo_automodel.components.models.praxis.model", "PraxisPolicy")),
        ("DoryForCausalLM", ("nemo_automodel.components.models.dory.model", "DoryForCausalLM")),
        ("Dory2ForCausalLM", ("nemo_automodel.components.models.dory2.model", "Dory2ForCausalLM")),
        (
            "Nemotron4ForConditionalGeneration",
            ("nemo_automodel.components.models.nemotron_shortcut.model", "Nemotron4ForConditionalGeneration"),
        ),
        ("NemoChonkForCausalLM", ("nemo_automodel.components.models.nemochonk.model", "NemoChonkForCausalLM")),
    ]
)


# Custom model_type → config class for models that have auto_map in their
# checkpoint config.json.  Registered eagerly with AutoConfig so that
# AutoConfig.from_pretrained can resolve them without trust_remote_code.
_CUSTOM_CONFIG_REGISTRATIONS: Dict[str, Tuple[str, str]] = {
    "ergo": ("nemo_automodel.components.models.ergo.config", "ErgoConfig"),
    "nemotron4": ("nemo_automodel.components.models.nemotron_shortcut.config", "Nemotron4Config"),
    "nemotron4_text": ("nemo_automodel.components.models.nemotron_shortcut.config", "Nemotron4TextConfig"),
    "nemochonk": ("nemo_automodel.components.models.nemochonk.config", "NemoChonkConfig"),
    "d1_omni": ("nemo_automodel.components.models.d1.config", "D1OmniConfig"),
    "step5": ("nemo_automodel.components.models.step5.configuration", "Step5Config"),
    "step5_vl": ("nemo_automodel.components.models.step5.configuration", "Step5VLConfig"),
    "bagel": ("nemo_automodel.components.models.bagel.configuration", "BagelConfig"),
    "baichuan": ("nemo_automodel.components.models.baichuan.configuration", "BaichuanConfig"),
    "bailing_moe": ("nemo_automodel.components.models.ling_v2.config", "BailingMoeV2Config"),
    # Transformers ships a "beam" config only from 5.22.0.
    "beam": ("nemo_automodel.components.models.beam.config", "BeamConfig"),
    # Transformers 5.24+ also ships a "dory" config, which pairs the blocks into decoder layers; ours keeps the
    # released block layout that DoryForCausalLM is built from.
    "dory": ("nemo_automodel.components.models.dory.config", "DoryConfig"),
    "dory2": ("nemo_automodel.components.models.dory2.config", "Dory2Config"),
    "deepseek_v4": ("nemo_automodel.components.models.deepseek_v4.config", "DeepseekV4Config"),
    "deepseek_v41": ("nemo_automodel.components.models.deepseek_v41.config", "DeepseekV41Config"),
    "deepseek_v41_text": ("nemo_automodel.components.models.deepseek_v41.config", "DeepseekV41TextConfig"),
    "deepseek_v41_vision": ("nemo_automodel.components.models.deepseek_v41.config", "DeepseekV41VisionConfig"),
    "ernie5_5_moe": ("nemo_automodel.components.models.ernie5_5.config", "Ernie5_5Config"),
    "flint": ("nemo_automodel.components.models.flint.config", "FlintConfig"),
    "glm_moe_dsa": ("nemo_automodel.components.models.glm_moe_dsa.config", "GlmMoeDsaConfig"),
    "glm_loop": ("nemo_automodel.components.models.glm_loop.config", "GlmLoopConfig"),
    "glm_loop_text": ("nemo_automodel.components.models.glm_loop.config", "GlmLoopTextConfig"),
    "glm5_next": ("nemo_automodel.components.models.glm5_next.config", "Glm5NextConfig"),
    "hy_v3": ("nemo_automodel.components.models.hy_v3.config", "HYV3Config"),
    "hy_v4_flash": ("nemo_automodel.components.models.hy_v4_flash.config", "HYV4FlashConfig"),
    "hy_v4_flash_text": ("nemo_automodel.components.models.hy_v4_flash.config", "HYV4FlashTextConfig"),
    "hy_v4_flash_vision": ("nemo_automodel.components.models.hy_v4_flash.config", "HYV4FlashVisionConfig"),
    "hunyuan_image_3_moe": ("nemo_automodel.components.models.hunyuan_image3.config", "HunyuanImage3Config"),
    "inkling_mm_model": ("nemo_automodel.components.models.inkling.configuration", "InklingConfig"),
    "inkling2": ("nemo_automodel.components.models.inkling2.config", "Inkling2Config"),
    "inkling2_loop": ("nemo_automodel.components.models.inkling2.config", "Inkling2LoopConfiguration"),
    "inkling2_mm_model": ("nemo_automodel.components.models.inkling2.config", "Inkling2LegacyConfig"),
    "inkling2_model": ("nemo_automodel.components.models.inkling2.config", "Inkling2TextConfig"),
    "kimi_k2": ("nemo_automodel.components.models.kimi_k2.config", "KimiK2Config"),
    "kimi_k25": ("nemo_automodel.components.models.kimi_k25_vl.model", "KimiK25VLConfig"),
    "kimi_k3": ("nemo_automodel.components.models.kimi_k3.config", "KimiK3Config"),
    "kimi_k31": ("nemo_automodel.components.models.kimi_k3.config", "KimiK31Config"),
    "kimi_linear": ("nemo_automodel.components.models.kimi_k3.config", "KimiK3TextConfig"),
    "kimi_linear_48b_a3b": ("nemo_automodel.components.models.kimi_linear.config", "KimiLinear48BConfig"),
    "kimi_vl": ("nemo_automodel.components.models.kimivl.model", "KimiVLConfig"),
    "lafa": ("nemo_automodel.components.models.lafa.config", "LafaConfig"),
    "laguna": ("nemo_automodel.components.models.laguna.config", "LagunaConfig"),
    "lfm3": ("nemo_automodel.components.models.lfm3.config", "Lfm3Config"),
    "lfm3_vl": ("nemo_automodel.components.models.lfm3.config", "Lfm3VlConfig"),
    "lfm3_vl_vision": ("nemo_automodel.components.models.lfm3.config", "Lfm3VlVisionConfig"),
    "llama_nemotron_vl": ("nemo_automodel.components.models.llama_nemotron_vl.model", "LlamaNemotronVLConfig"),
    "llavaonevision1_5": ("nemo_automodel.components.models.llava_onevision.model", "Llavaonevision1_5Config"),
    "river_1": ("nemo_automodel.components.models.river1.config", "River1Config"),
    "mimo_v2_flash": ("nemo_automodel.components.models.mimo_v2_flash.config", "MiMoV2FlashConfig"),
    "mimo_v2": ("nemo_automodel.components.models.mimo_v2_flash.config", "MiMoV2Config"),
    "minimax_m3_vl": ("nemo_automodel.components.models.minimax_m3_vl.config", "MiniMaxM3VLConfig"),
    "ministral3_bidirec": (
        "nemo_automodel.components.models.ministral_bidirectional.model",
        "Ministral3BidirectionalConfig",
    ),
    "mistral3_bidirec": (
        "nemo_automodel.components.models.ministral_bidirectional.model",
        "Mistral3BidirectionalConfig",
    ),
    "mistral4": ("nemo_automodel.components.models.mistral4.configuration", "Mistral4Config"),
    "mistral_large4": ("nemo_automodel.components.models.mistral_large4.config", "MistralLarge4Config"),
    "muse_glimmer": ("nemo_automodel.components.models.muse_glimmer.config", "MuseGlimmerConfig"),
    "muse_spark": (
        "nemo_automodel.components.models.muse_spark.configuration_muse_spark",
        "MuseSparkConfig",
    ),
    "musespark1x_omni": (
        "nemo_automodel.components.models.muse_spark.config",
        "MuseSpark1xOmniConfig",
    ),
    "qwen3_8_flash_next": ("nemo_automodel.components.models.qwen3_8_flash_next.config", "Qwen3_8_FlashNextConfig"),
    "qwen3_8_flash_next_text": (
        "nemo_automodel.components.models.qwen3_8_flash_next.config",
        "Qwen3_8_FlashNextTextConfig",
    ),
    # Immutable checkpoint dumps predate the Qwen3.8-Flash-Next rename.
    "qwen4_exp": (
        "nemo_automodel.components.models.qwen3_8_flash_next.config",
        "Qwen3_8_FlashNextLegacyConfig",
    ),
    "qwen4_exp_text": (
        "nemo_automodel.components.models.qwen3_8_flash_next.config",
        "Qwen3_8_FlashNextLegacyTextConfig",
    ),
    "qwen4_moe": ("nemo_automodel.components.models.qwen3_8_flash_next.config", "Qwen4MoeConfig"),
    # Step-3.5 and Step-3.7 share this text backbone config, including MTP metadata.
    "step3p5": ("nemo_automodel.components.models.step3p7.configuration_step3p7", "Step3p7TextConfig"),
    "step3p5v": ("nemo_automodel.components.models.step3p7.configuration_step3p7", "Step3p5VConfig"),
    "step3p7": ("nemo_automodel.components.models.step3p7.configuration_step3p7", "Step3p7Config"),
}

# File of a release that ships no config.json → function ``(path of that file) -> config.json text``. The
# function belongs to the model that owns the layout and rejects a file of that name from another model.
_RELEASE_CONFIG_BUILDERS: dict[str, tuple[str, str]] = {
    "params.json": ("nemo_automodel.components.models.nemochonk.config", "config_json_from_release"),
}

# Checkpoint model_type to local image/text processor implementation.
_CUSTOM_PROCESSOR_REGISTRATIONS: dict[str, tuple[str, str]] = {
    "kimi_k3": ("nemo_automodel.components.models.kimi_k3.processing", "KimiK3Processor"),
    "kimi_k31": ("nemo_automodel.components.models.kimi_k3.processing", "KimiK3Processor"),
    "deepseek_v41": ("nemo_automodel.components.models.deepseek_v41.processing", "DeepseekV41Processor"),
    "lfm3_vl": ("nemo_automodel.components.models.lfm3.processing", "Lfm3VlProcessor"),
    "hy_v4_flash": ("nemo_automodel.components.models.hy_v4_flash.processing", "HYV4FlashProcessor"),
}

# model_types whose custom model implementation should win over a transformers
# built-in config when one exists. A registration means the custom model reads
# fields only our config class provides, so the built-in must NOT win by
# default: when a transformers release starts shipping a config for a registered
# model_type (same model_type string, often the same class name) it would
# silently replace ours and break the model's field protocol at init -- e.g.
# transformers 5.12 added minimax_m3_vl whose vision config drops rope_theta
# (``'MiniMaxM3VLVisionConfig' object has no attribute 'rope_theta'``), and its
# deepseek_v4 config renames ``compress_ratios`` to ``compress_rates``, which
# silently collapses the DSV4 context-parallel shard multiple to 1.
# Remove a model_type only once its custom model is verified to run on the
# native config (mistral4 was written against it and runs green).
_CUSTOM_CONFIG_OVERRIDES_BUILTIN = {
    *(_CUSTOM_CONFIG_REGISTRATIONS.keys() - {"mistral4"}),
}


def resolve_custom_config_cls(model_type: str) -> Type[PretrainedConfig] | None:
    """Resolve Automodel's preferred config class for ``model_type`` if one applies."""
    if model_type not in _CUSTOM_CONFIG_REGISTRATIONS:
        return None

    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    is_builtin = model_type in CONFIG_MAPPING
    if is_builtin and model_type not in _CUSTOM_CONFIG_OVERRIDES_BUILTIN:
        return None

    module_path, cls_name = _CUSTOM_CONFIG_REGISTRATIONS[model_type]
    try:
        mod = importlib.import_module(module_path)
        return getattr(mod, cls_name)
    except Exception:
        logger.debug("Failed to resolve custom config for model_type=%s", model_type, exc_info=True)
        return None


def _register_custom_configs() -> None:
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    for model_type in _CUSTOM_CONFIG_REGISTRATIONS:
        is_builtin = model_type in CONFIG_MAPPING
        cfg_cls = resolve_custom_config_cls(model_type)
        if cfg_cls is None:
            continue
        try:
            AutoConfig.register(model_type, cfg_cls, exist_ok=is_builtin)
        except Exception:
            logger.debug("Failed to register config for model_type=%s", model_type, exc_info=True)


def _register_custom_processors() -> None:
    """Attach local processor implementations to their registered HF config classes."""
    from transformers import AutoProcessor

    for model_type, (module_path, cls_name) in _CUSTOM_PROCESSOR_REGISTRATIONS.items():
        config_cls = resolve_custom_config_cls(model_type)
        if config_cls is None:
            continue
        module = importlib.import_module(module_path)
        processor_cls = getattr(module, cls_name)
        AutoProcessor.register(config_cls, processor_cls, exist_ok=True)


_register_custom_configs()
_register_custom_processors()


class _LazyArchMapping:
    """Lazy-loading mapping from architecture name to model class.

    Inspired by HuggingFace transformers' ``_LazyAutoMapping``.  Entries from the
    static ``auto_map`` are imported on first access and cached.  Additional entries
    can be added at runtime via ``register``.
    """

    def __init__(self, auto_map: Union[OrderedDict, Dict[str, tuple], None] = None):
        # Entries may be (module_path, class_name) or (module_path, class_name, tags).
        # Strip the optional tags and store them separately.
        self._auto_map: Dict[str, Tuple[str, str]] = OrderedDict()
        self._tags: Dict[str, set] = {}
        for key, value in (auto_map or {}).items():
            self._auto_map[key] = (value[0], value[1])
            if len(value) > 2:
                self._tags[key] = value[2]
        self._loaded: Dict[str, Type[nn.Module]] = {}
        self._extra: Dict[str, Type[nn.Module]] = {}
        self._modules: Dict[str, ModuleType] = {}

    def _load(self, key: str) -> Type[nn.Module]:
        if key in self._loaded:
            return self._loaded[key]
        module_path, class_name = self._auto_map[key]
        if module_path not in self._modules:
            self._modules[module_path] = importlib.import_module(module_path)
        cls = getattr(self._modules[module_path], class_name)
        self._loaded[key] = cls
        return cls

    def __contains__(self, key: str) -> bool:
        if key in self._extra or key in self._loaded:
            return True
        if key not in self._auto_map:
            return False
        try:
            self._load(key)
            return True
        except Exception:
            logger.debug("Model %s unavailable (import failed), removing from auto_map", key)
            self._auto_map.pop(key, None)
            return False

    def __getitem__(self, key: str) -> Type[nn.Module]:
        if key in self._extra:
            return self._extra[key]
        if key in self._auto_map:
            return self._load(key)
        raise KeyError(key)

    def __setitem__(self, key: str, value: Type[nn.Module]) -> None:
        self._extra[key] = value

    def register(self, key: str, value: Type[nn.Module], exist_ok: bool = False) -> None:
        """Register a model class under the given architecture name.

        Conflicts, including built-in architectures, require ``exist_ok=True``.
        """
        if not exist_ok and (key in self._auto_map or key in self._extra):
            raise ValueError(f"Duplicated model implementation for {key}")

        self._auto_map.pop(key, None)
        self._loaded.pop(key, None)
        self._extra[key] = value

    def has_tag(self, key: str, tag: str) -> bool:
        """Return ``True`` if *key* was registered with *tag*."""
        return tag in self._tags.get(key, set())

    def keys_with_tag(self, tag: str) -> set:
        """Return all architecture names that have *tag*."""
        return {k for k, tags in self._tags.items() if tag in tags}

    def keys(self):
        return set(self._auto_map.keys()) | set(self._extra.keys())

    def __len__(self) -> int:
        return len(self.keys())

    def __repr__(self) -> str:
        return f"_LazyArchMapping(auto_map={len(self._auto_map)}, extra={len(self._extra)}, loaded={len(self._loaded)})"


@dataclass
class _ModelRegistry:
    model_arch_name_to_cls: _LazyArchMapping = field(default=None)
    _retrieval_archs: set = field(default_factory=set)

    def __post_init__(self):
        if self.model_arch_name_to_cls is None:
            self.model_arch_name_to_cls = _LazyArchMapping(MODEL_ARCH_MAPPING)
        self._retrieval_archs = self.model_arch_name_to_cls.keys_with_tag("retrieval")
        self._discover_entry_points()

    def _discover_entry_points(self) -> None:
        """Register architecture entry points without importing their modules."""
        mapping = self.model_arch_name_to_cls
        for ep in importlib.metadata.entry_points(group="nemo_automodel.architectures"):
            if ep.name in mapping.keys():
                logger.warning("Architecture %s is already registered; skipping entry point %s", ep.name, ep.value)
                continue
            module_path, _, class_name = ep.value.rpartition(":")
            if not module_path or not class_name:
                raise ValueError(f"Entry point {ep.name!r} value must be module.path:ClassName, got {ep.value!r}")
            mapping._auto_map[ep.name] = (module_path, class_name)

    @property
    def supported_models(self):
        return self.model_arch_name_to_cls.keys()

    def get_model_cls_from_model_arch(self, model_arch: str) -> Type[nn.Module]:
        return self.model_arch_name_to_cls[model_arch]

    def has_custom_model(self, arch_name: str) -> bool:
        """Return ``True`` if *arch_name* has a custom (non-HF) implementation."""
        return arch_name in self.model_arch_name_to_cls

    def has_retrieval_model(self, arch_name: str) -> bool:
        """Return ``True`` if *arch_name* is a registered retrieval/encoder architecture."""
        return arch_name in self._retrieval_archs

    def register_retrieval(self, arch_name: str) -> None:
        """Mark *arch_name* as a retrieval/encoder architecture."""
        self._retrieval_archs.add(arch_name)

    def resolve_custom_model_cls(self, architecture: str, config) -> Union[Type[nn.Module], None]:
        """Return the custom model class if it exists and supports *config*, else ``None``.

        Custom model classes may define a ``supports_config(config)`` classmethod
        to opt out for specific HF configs (e.g. a Mistral3 VLM with a dense
        Ministral3 text backbone instead of the expected Mistral4 MoE+MLA).
        """
        if architecture not in self.model_arch_name_to_cls:
            return None
        model_cls = self.model_arch_name_to_cls[architecture]
        if hasattr(model_cls, "supports_config") and not model_cls.supports_config(config):
            logger.info(
                "Custom model %s does not support config %s, falling back to HF",
                model_cls.__name__,
                type(config).__name__,
            )
            return None
        return model_cls

    def register(self, arch_name: str, model_cls: Type[nn.Module], exist_ok: bool = False) -> None:
        """Register a custom model class for a given architecture name."""
        self.model_arch_name_to_cls.register(arch_name, model_cls, exist_ok=exist_ok)


@lru_cache
def get_registry():
    return _ModelRegistry()


def register_architecture(arch_name: str, model_cls: type[nn.Module], *, exist_ok: bool = False) -> None:
    """Register a custom model class for an architecture name.

    Args:
        arch_name: Architecture name (e.g. ``"LlavaExampleNemotronForCausalLM"``).
        model_cls: The model class (not a string path; the class object itself).
        exist_ok: If True, replace an existing registration.

    Raises:
        ValueError: If *arch_name* is already a built-in or registered to a
            different class and *exist_ok* is False.
    """
    ModelRegistry.register(arch_name, model_cls, exist_ok=exist_ok)


ModelRegistry = get_registry()
