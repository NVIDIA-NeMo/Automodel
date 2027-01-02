# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

"""Unit tests for the Gemma4 drafter wrapper class and its registry entry."""

import importlib

import pytest
import torch

from nemo_automodel._transformers.registry import MODEL_ARCH_MAPPING
from nemo_automodel.components.models.common.hf_checkpointing_mixin import HFCheckpointingMixin


def _gemma4_assistant_available() -> bool:
    """Return True when ``transformers.models.gemma4_assistant`` is importable."""
    try:
        importlib.import_module("transformers.models.gemma4_assistant")
        return True
    except (ModuleNotFoundError, ImportError):
        return False


_HAS_GEMMA4_ASSISTANT = _gemma4_assistant_available()
_SKIP_REASON = (
    "transformers.models.gemma4_assistant not available "
    "(requires transformers>=5.8.0.dev with the gemma4_assistant module)."
)


class TestRegistryEntry:
    """The drafter must be reachable via NeMo's MODEL_ARCH_MAPPING under the
    canonical HF architecture name ``Gemma4AssistantForCausalLM``."""

    def test_arch_name_present(self):
        assert "Gemma4AssistantForCausalLM" in MODEL_ARCH_MAPPING

    def test_arch_points_to_drafter_module(self):
        module_path, class_name = MODEL_ARCH_MAPPING["Gemma4AssistantForCausalLM"][:2]
        assert module_path == "nemo_automodel.components.models.gemma4_drafter.model"
        assert class_name == "Gemma4DrafterForCausalLM"


class TestDrafterModuleImports:
    """The drafter wrapper module must always import cleanly even when the
    underlying transformers symbol is missing — that is the entire point of
    routing the import through ``safe_import``-style guards."""

    def test_module_imports_regardless_of_transformers_version(self):
        # Should not raise even on transformers 5.0 (where gemma4_assistant
        # is missing). The placeholder path raises only at use time.
        from nemo_automodel.components.models.gemma4_drafter import model as drafter_module

        assert hasattr(drafter_module, "Gemma4DrafterForCausalLM")

    def test_init_reexports_class(self):
        from nemo_automodel.components.models.gemma4_drafter import (
            Gemma4DrafterForCausalLM,
            Gemma4DrafterServingBackend,
            Gemma4JointOutput,
            Gemma4WithDrafter,
            ModelClass,
        )

        assert Gemma4DrafterForCausalLM is ModelClass
        assert Gemma4DrafterServingBackend is not None
        assert Gemma4JointOutput is not None
        assert Gemma4WithDrafter is not None


@pytest.mark.skipif(not _HAS_GEMMA4_ASSISTANT, reason=_SKIP_REASON)
class TestDrafterClassStructure:
    """When transformers TOT is available, the wrapper inherits both
    HFCheckpointingMixin and the HF drafter and is constructible from a tiny
    config without going to the HF Hub."""

    def test_wrapper_is_hf_checkpointing_mixin(self):
        from transformers.models.gemma4_assistant.modeling_gemma4_assistant import (
            Gemma4AssistantForCausalLM,
        )

        from nemo_automodel.components.models.gemma4_drafter.model import (
            Gemma4DrafterForCausalLM,
        )

        assert issubclass(Gemma4DrafterForCausalLM, HFCheckpointingMixin)
        assert issubclass(Gemma4DrafterForCausalLM, Gemma4AssistantForCausalLM)

    def test_construct_from_tiny_config(self):
        """Build a tiny drafter on CPU and verify the expected submodules."""
        from transformers.models.gemma4_assistant.configuration_gemma4_assistant import (
            Gemma4AssistantConfig,
        )

        from nemo_automodel.components.models.gemma4_drafter.model import (
            Gemma4DrafterForCausalLM,
        )

        text_cfg = _make_tiny_drafter_text_config()
        cfg = Gemma4AssistantConfig(text_config=text_cfg, backbone_hidden_size=text_cfg.hidden_size)

        torch.manual_seed(0)
        model = Gemma4DrafterForCausalLM(cfg)

        # Expected submodules are the four pillars of the released drafter.
        assert hasattr(model, "model")
        assert hasattr(model, "lm_head")
        assert hasattr(model, "pre_projection")
        assert hasattr(model, "post_projection")
        # masked_embedding is created only when use_ordered_embeddings=True;
        # default is False so it must be None.
        assert getattr(model, "masked_embedding", "missing") is None

        # Pre/post projection geometry.
        H_b = cfg.backbone_hidden_size
        H = text_cfg.hidden_size
        assert tuple(model.pre_projection.weight.shape) == (H, 2 * H_b)
        assert tuple(model.post_projection.weight.shape) == (H_b, H)
        assert model.pre_projection.bias is None
        assert model.post_projection.bias is None

    def test_lm_head_tied_to_embed_tokens(self):
        """The drafter's ``lm_head.weight`` is tied to ``model.embed_tokens.weight``
        per the released config (``tie_word_embeddings=True`` is the default)."""
        from transformers.models.gemma4_assistant.configuration_gemma4_assistant import (
            Gemma4AssistantConfig,
        )

        from nemo_automodel.components.models.gemma4_drafter.model import (
            Gemma4DrafterForCausalLM,
        )

        text_cfg = _make_tiny_drafter_text_config()
        cfg = Gemma4AssistantConfig(text_config=text_cfg, backbone_hidden_size=text_cfg.hidden_size)
        model = Gemma4DrafterForCausalLM(cfg)

        # tie_word_embeddings defaults to True in Gemma4AssistantConfig.
        assert cfg.tie_word_embeddings is True
        assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()

    def test_tie_weights_restores_lm_head_alias(self):
        from transformers.models.gemma4_assistant.configuration_gemma4_assistant import (
            Gemma4AssistantConfig,
        )

        from nemo_automodel.components.models.gemma4_drafter.model import (
            Gemma4DrafterForCausalLM,
        )

        text_cfg = _make_tiny_drafter_text_config()
        cfg = Gemma4AssistantConfig(text_config=text_cfg, backbone_hidden_size=text_cfg.hidden_size)
        model = Gemma4DrafterForCausalLM(cfg)
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
        assert model.lm_head.weight is not model.model.embed_tokens.weight

        model.tie_weights()

        assert model.lm_head.weight is model.model.embed_tokens.weight

    def test_use_ordered_embeddings_creates_masked_embedder(self):
        from nemo_automodel.components.models.gemma4_drafter.model import (
            Gemma4DrafterForCausalLM,
        )

        cfg = _make_ordered_drafter_config()
        model = Gemma4DrafterForCausalLM(cfg)

        assert model.masked_embedding is not None
        # token_ordering must be a registered buffer of shape [vocab_size].
        assert model.masked_embedding.token_ordering.shape == (cfg.text_config.vocab_size,)
        assert model.masked_embedding.token_ordering.dtype == torch.long

    def test_ordered_head_trains_on_full_vocabulary_with_unchanged_state(self):
        """Issue #4022: the ordered head scores the full vocabulary; checkpoints keep its tensors for export."""
        from transformers.models.gemma4_assistant.modeling_gemma4_assistant import Gemma4AssistantForCausalLM

        from nemo_automodel.components.models.gemma4_drafter.model import (
            Gemma4DrafterForCausalLM,
            Gemma4DrafterFullVocabEmbedder,
        )

        cfg = _make_ordered_drafter_config()
        model = Gemma4DrafterForCausalLM(cfg)

        assert isinstance(model.masked_embedding, Gemma4DrafterFullVocabEmbedder)
        assert set(model.state_dict()) == set(Gemma4AssistantForCausalLM(cfg).state_dict())
        hidden = torch.randn(2, 3, cfg.text_config.hidden_size)
        torch.testing.assert_close(model.masked_embedding(hidden, model.lm_head.weight), model.lm_head(hidden))

    def test_ordered_head_returns_the_logits_dtype(self):
        from nemo_automodel.components.models.gemma4_drafter.model import Gemma4DrafterForCausalLM

        cfg = _make_ordered_drafter_config()
        model = Gemma4DrafterForCausalLM(cfg, logits_dtype=torch.float64)
        hidden = torch.randn(2, 3, cfg.text_config.hidden_size)

        # The Hugging Face forward scores the ordered head with the LM head's weight, not through the LM head.
        assert model.masked_embedding(hidden, model.lm_head.weight).dtype == torch.float64

    def test_serving_backend_validation(self):
        from typing import cast

        from transformers.models.gemma4_assistant.configuration_gemma4_assistant import Gemma4AssistantConfig

        from nemo_automodel.components.models.gemma4_drafter.model import (
            Gemma4DrafterForCausalLM,
            Gemma4DrafterServingBackend,
        )

        text_cfg = _make_tiny_drafter_text_config()
        cfg = Gemma4AssistantConfig(text_config=text_cfg, backbone_hidden_size=text_cfg.hidden_size)
        bad_backend = cast(Gemma4DrafterServingBackend, "trtllm")
        with pytest.raises(ValueError, match="serving_backend"):
            Gemma4DrafterForCausalLM(cfg, serving_backend=bad_backend)

        model = Gemma4DrafterForCausalLM(cfg)
        assert model.serving_backend == "hf"
        model.serving_backend = "vllm"
        assert model.serving_backend == "vllm"
        with pytest.raises(ValueError, match="serving_backend"):
            model.serving_backend = bad_backend

    @pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
    def test_create_attention_masks_hf_vs_vllm_sliding_window_boundary(self, attn_implementation: str):
        from transformers.models.gemma4_assistant.configuration_gemma4_assistant import Gemma4AssistantConfig

        from nemo_automodel.components.models.gemma4_drafter.model import Gemma4DrafterForCausalLM

        text_cfg = _make_tiny_drafter_text_config()
        text_cfg.sliding_window = 4
        cfg = Gemma4AssistantConfig(text_config=text_cfg, backbone_hidden_size=text_cfg.hidden_size)

        seq = 8
        head_dim = 16
        inputs_embeds = torch.zeros(1, seq, text_cfg.hidden_size)
        kv_pair = (torch.zeros(1, 1, seq, head_dim), torch.zeros(1, 1, seq, head_dim))
        shared_kv = {"full_attention": kv_pair, "sliding_attention": kv_pair}

        hf_model = Gemma4DrafterForCausalLM(cfg, serving_backend="hf")
        vllm_model = Gemma4DrafterForCausalLM(cfg, serving_backend="vllm")
        hf_model.set_attn_implementation(attn_implementation)
        vllm_model.set_attn_implementation(attn_implementation)
        hf_masks = hf_model.create_attention_masks(inputs_embeds, None, shared_kv)
        vllm_masks = vllm_model.create_attention_masks(inputs_embeds, None, shared_kv)

        def _visible(mask: torch.Tensor | None, query_idx: int) -> list[int]:
            """Extract unmasked KV indices for one query row.

            Args:
                mask: Optional tensor of shape ``[batch, 1, sequence, kv_sequence]``, boolean for
                    SDPA or additive floating-point for eager attention.
                query_idx: Query sequence index in ``[0, sequence)``.

            Returns:
                Sorted list of visible key indices for ``query_idx`` in batch row 0.
            """
            assert mask is not None
            row = mask[0, 0, query_idx]
            active = row if row.dtype == torch.bool else (row == 0)
            return active.nonzero(as_tuple=False).flatten().tolist()

        # Full attention keeps j < t in both backends (with self-fallback [0] at t=0).
        assert _visible(hf_masks["full_attention"], 0) == [0]
        assert _visible(vllm_masks["full_attention"], 0) == [0]
        for t in range(1, seq):
            assert _visible(hf_masks["full_attention"], t) == list(range(t))
            assert _visible(vllm_masks["full_attention"], t) == list(range(t))

        # Below and at t = W (= 4), both backends see all t <= W prior keys [0 .. t - 1].
        for t in range(1, 5):
            assert _visible(hf_masks["sliding_attention"], t) == list(range(t))
            assert _visible(vllm_masks["sliding_attention"], t) == list(range(t))

        # Past the window boundary (t >= W + 1): HF sees W + 1 keys [t - W - 1 .. t - 1],
        # whereas vLLM sees W keys [t - W .. t - 1] (key 0 drops out at t = 5).
        assert _visible(hf_masks["sliding_attention"], 5) == [0, 1, 2, 3, 4]
        assert _visible(vllm_masks["sliding_attention"], 5) == [1, 2, 3, 4]
        assert _visible(hf_masks["sliding_attention"], 7) == [2, 3, 4, 5, 6]
        assert _visible(vllm_masks["sliding_attention"], 7) == [3, 4, 5, 6]

        # Padding masks out both leading and trailing pad KV positions in both backends.
        pad_mask = torch.tensor([[0, 1, 1, 1, 1, 1, 0, 0]])
        hf_padded = hf_model.create_attention_masks(inputs_embeds, pad_mask, shared_kv)
        vllm_padded = vllm_model.create_attention_masks(inputs_embeds, pad_mask, shared_kv)
        assert _visible(hf_padded["sliding_attention"], 1) == [1]
        assert _visible(vllm_padded["sliding_attention"], 1) == [1]
        assert _visible(hf_padded["sliding_attention"], 4) == [1, 2, 3]
        assert _visible(vllm_padded["sliding_attention"], 4) == [1, 2, 3]
        assert _visible(hf_padded["sliding_attention"], 5) == [1, 2, 3, 4]
        assert _visible(vllm_padded["sliding_attention"], 5) == [1, 2, 3, 4]
        assert _visible(hf_padded["sliding_attention"], 7) == [2, 3, 4, 5]
        assert _visible(vllm_padded["sliding_attention"], 7) == [3, 4, 5]


def _make_ordered_drafter_config():
    """Tiny drafter config with the ordered-embedding head (4 clusters of 16 tokens, one picked per position)."""
    from transformers.models.gemma4_assistant.configuration_gemma4_assistant import Gemma4AssistantConfig

    text_cfg = _make_tiny_drafter_text_config()
    return Gemma4AssistantConfig(
        text_config=text_cfg,
        backbone_hidden_size=text_cfg.hidden_size,
        use_ordered_embeddings=True,
        num_centroids=4,
        centroid_intermediate_top_k=1,
    )


def _make_tiny_drafter_text_config():
    """Build a tiny Gemma4 text config that satisfies Gemma4AssistantConfig.validate_architecture.

    Drafter constraints:
        - hidden_size_per_layer_input == 0
        - vocab_size_per_layer_input == 0
        - enable_moe_block is False
        - use_double_wide_mlp is False
        - num_kv_shared_layers == num_hidden_layers (set automatically by
          Gemma4AssistantConfig.__post_init__ if left at 0)
    """
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    return Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        num_hidden_layers=2,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
        layer_types=["full_attention", "sliding_attention"],
        sliding_window=16,
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=0,
        enable_moe_block=False,
        use_double_wide_mlp=False,
        torch_dtype="float32",
    )
