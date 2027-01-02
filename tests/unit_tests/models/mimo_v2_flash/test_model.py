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

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.mimo_v2_flash.config import MiMoV2FlashConfig
from nemo_automodel.components.models.mimo_v2_flash.model import (
    MiMoV2FlashAttention,
    MiMoV2FlashBlock,
    MiMoV2FlashForCausalLM,
    MiMoV2FlashModel,
    MiMoV2RMSNorm,
    ModelClass,
    _validate_te_thd_sink_cudnn,
)
from nemo_automodel.components.models.mimo_v2_flash.state_dict_adapter import (
    MiMoV2FlashStateDictAdapter,
)
from nemo_automodel.components.moe.layers import MLP, MoE


@pytest.fixture
def tiny_config():
    """Tiny config exercising the dense-then-MoE pattern across full+sliding layers."""
    return MiMoV2FlashConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        v_head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        swa_v_head_dim=8,
        max_position_embeddings=64,
        layernorm_epsilon=1e-6,
        rope_theta=10000.0,
        swa_rope_theta=10000.0,
        attention_value_scale=0.707,
        add_full_attention_sink_bias=False,
        add_swa_attention_sink_bias=True,
        partial_rotary_factor=0.5,
        sliding_window=4,
        sliding_window_size=4,
        attention_chunk_size=4,
        n_routed_experts=4,
        n_shared_experts=0,
        num_experts_per_tok=2,
        scoring_func="sigmoid",
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        routed_scaling_factor=1.0,
        moe_layer_freq=[0, 1, 1, 1],  # layer 0 dense; rest MoE
        hybrid_layer_pattern=[0, 1, 0, 1],  # alternating full/sliding
        torch_dtype="float32",
    )


@pytest.fixture
def backend_config():
    return BackendConfig(
        linear="torch",
        attn="sdpa",
        rms_norm="torch",
        experts="torch",
        dispatcher="torch",
        rope_fusion=False,
        fake_balanced_gate=False,
        enable_hf_state_dict_adapter=False,
    )


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------
class TestMiMoV2FlashAttention:
    def test_full_attention_projection_shapes(self, tiny_config, backend_config):
        attn = MiMoV2FlashAttention(tiny_config, backend_config, is_swa=False, layer_idx=0)
        assert attn.num_attention_heads == tiny_config.num_attention_heads
        assert attn.num_key_value_heads == tiny_config.num_key_value_heads
        assert attn.head_dim == tiny_config.head_dim
        assert attn.v_head_dim == tiny_config.v_head_dim
        assert attn.q_proj.weight.shape == (
            tiny_config.num_attention_heads * tiny_config.head_dim,
            tiny_config.hidden_size,
        )
        assert attn.k_proj.weight.shape == (
            tiny_config.num_key_value_heads * tiny_config.head_dim,
            tiny_config.hidden_size,
        )
        assert attn.v_proj.weight.shape == (
            tiny_config.num_key_value_heads * tiny_config.v_head_dim,
            tiny_config.hidden_size,
        )
        assert attn.o_proj.weight.shape == (
            tiny_config.hidden_size,
            tiny_config.num_attention_heads * tiny_config.v_head_dim,
        )

    @pytest.mark.parametrize("cp_enabled", [False, True])
    @pytest.mark.parametrize("native_cp", [False, True])
    def test_te_unequal_value_dimension_matches_sdpa(self, tiny_config, backend_config, cp_enabled, native_cp):
        """Native and CP-padded V preserve attention outputs and gradients."""
        tiny_config.v_head_dim = 4
        backend_config.attn = "te"
        captured = {}

        def attention(query, key, value, **kwargs):
            captured["v_dim"] = value.shape[-1]
            result = torch.nn.functional.scaled_dot_product_attention(
                query.transpose(1, 2),
                key.transpose(1, 2).repeat_interleave(2, dim=1),
                value.transpose(1, 2).repeat_interleave(2, dim=1),
                is_causal=True,
            )
            return result.transpose(1, 2).flatten(-2)

        with patch(
            "nemo_automodel.components.models.mimo_v2_flash.model.initialize_attn_module_and_func",
            return_value=(torch.nn.Identity(), attention),
        ) as initialize:
            model = MiMoV2FlashAttention(tiny_config, backend_config, is_swa=False, layer_idx=0)
        assert initialize.call_args.kwargs["num_v_channels"] == 4
        reference_backend = BackendConfig(linear="torch", attn="sdpa", rms_norm="torch", rope_fusion=False)
        reference = MiMoV2FlashAttention(tiny_config, reference_backend, is_swa=False, layer_idx=0)
        reference.load_state_dict(model.state_dict())
        if cp_enabled:
            from unittest.mock import Mock

            mesh = Mock()
            mesh.size.return_value = 2
            model.attn_module.set_context_parallel_group = Mock()
            with (
                patch("torch.distributed.get_process_group_ranks", return_value=[0, 1]),
                patch("nemo_automodel.components.models.mimo_v2_flash.model.is_te_min_version", return_value=native_cp),
            ):
                model.setup_cp_attention(mesh, cp_stream=object())
        hidden = torch.randn(1, 5, 32, requires_grad=True)
        reference_hidden = hidden.detach().clone().requires_grad_(True)
        rope = (torch.ones(1, 5, 4), torch.zeros(1, 5, 4))
        actual = model._forward_te(hidden, rope, attention_mask=None)
        causal_mask = torch.full((1, 1, 5, 5), float("-inf")).triu(1)
        expected = reference(reference_hidden, position_embeddings=rope, attention_mask=causal_mask)[0]
        assert captured["v_dim"] == (8 if cp_enabled and not native_cp else 4)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        actual.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(hidden.grad, reference_hidden.grad, atol=1e-6, rtol=1e-5)
        for actual_parameter, reference_parameter in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(actual_parameter.grad, reference_parameter.grad, atol=1e-6, rtol=1e-5)

    def test_swa_attention_uses_swa_head_dims(self, tiny_config, backend_config):
        tiny_config.swa_num_attention_heads = 8
        tiny_config.swa_head_dim = 4
        attn = MiMoV2FlashAttention(tiny_config, backend_config, is_swa=True, layer_idx=1)
        assert attn.num_attention_heads == 8
        assert attn.head_dim == 4

    def test_swa_layer_has_attention_sink_when_configured(self, tiny_config, backend_config):
        """SWA sink bias defaults on; full attention defaults off."""
        attn_swa = MiMoV2FlashAttention(tiny_config, backend_config, is_swa=True, layer_idx=1)
        attn_full = MiMoV2FlashAttention(tiny_config, backend_config, is_swa=False, layer_idx=0)
        assert attn_swa.attention_sink_bias is not None
        assert attn_full.attention_sink_bias is None

    def test_v_scale_attribute_picked_up(self, tiny_config, backend_config):
        attn = MiMoV2FlashAttention(tiny_config, backend_config, is_swa=False, layer_idx=0)
        assert attn.v_scale == tiny_config.attention_value_scale

    def test_rope_dim_partial_factor(self, tiny_config, backend_config):
        """rope_dim = head_dim * partial_rotary_factor, rounded down to even."""
        # head_dim=8, partial_rotary_factor=0.5 → rope_dim=4
        attn = MiMoV2FlashAttention(tiny_config, backend_config, is_swa=False, layer_idx=0)
        assert attn.rope_dim == 4

    @patch("torch.backends.cudnn.version", return_value=92300)
    def test_te_thd_sink_rejects_affected_cudnn(self, _version):
        with pytest.raises(RuntimeError, match=r"requires cuDNN >= 9\.26.*detected cuDNN 92300"):
            _validate_te_thd_sink_cudnn(192)

    @patch("torch.backends.cudnn.version", return_value=92600)
    def test_te_thd_sink_accepts_fixed_cudnn(self, _version):
        _validate_te_thd_sink_cudnn(192)

    @patch("torch.backends.cudnn.version", return_value=92300)
    def test_te_thd_sink_accepts_specialized_value_head_kernel(self, _version):
        _validate_te_thd_sink_cudnn(256)


# ---------------------------------------------------------------------------
# Block
# ---------------------------------------------------------------------------
class TestMiMoV2FlashBlock:
    def test_layer_0_is_dense_full_attention(self, tiny_config, backend_config):
        block = MiMoV2FlashBlock(0, tiny_config, _moe_config(tiny_config), backend_config)
        # moe_layer_freq[0]==0 → MLP; hybrid_layer_pattern[0]==0 → full_attention
        assert isinstance(block.mlp, MLP)
        assert block.attention_type == "full_attention"

    def test_layer_1_is_moe_sliding(self, tiny_config, backend_config):
        block = MiMoV2FlashBlock(1, tiny_config, _moe_config(tiny_config), backend_config)
        assert isinstance(block.mlp, MoE)
        assert block.attention_type == "sliding_attention"

    def test_layer_2_is_moe_full(self, tiny_config, backend_config):
        block = MiMoV2FlashBlock(2, tiny_config, _moe_config(tiny_config), backend_config)
        assert isinstance(block.mlp, MoE)
        assert block.attention_type == "full_attention"

    def test_block_records_layer_idx(self, tiny_config, backend_config):
        block = MiMoV2FlashBlock(3, tiny_config, _moe_config(tiny_config), backend_config)
        assert block.layer_idx == 3


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class TestMiMoV2FlashModel:
    def test_moe_config_defaults_from_hf(self, tiny_config, backend_config):
        model = MiMoV2FlashModel(tiny_config, backend_config)
        cfg = model.moe_config
        assert cfg.dim == tiny_config.hidden_size
        assert cfg.inter_dim == tiny_config.intermediate_size
        assert cfg.moe_inter_dim == tiny_config.moe_intermediate_size
        assert cfg.n_routed_experts == tiny_config.n_routed_experts
        assert cfg.n_activated_experts == tiny_config.num_experts_per_tok
        assert cfg.score_func == "sigmoid_with_bias"  # mapped from scoring_func="sigmoid"
        assert cfg.norm_topk_prob == tiny_config.norm_topk_prob
        assert cfg.force_e_score_correction_bias is True

    def test_scoring_func_passthrough_when_not_sigmoid(self, tiny_config, backend_config):
        tiny_config.scoring_func = "softmax"
        model = MiMoV2FlashModel(tiny_config, backend_config)
        assert model.moe_config.score_func == "softmax"

    def test_sets_backend_gate_precision_to_fp32(self, tiny_config, backend_config):
        """MiMo follows Pattern A — gate compute in fp32 via backend.gate_precision."""
        assert backend_config.gate_precision is None
        MiMoV2FlashModel(tiny_config, backend_config)
        assert backend_config.gate_precision == torch.float32

    def test_respects_existing_gate_precision(self, tiny_config, backend_config):
        backend_config.gate_precision = torch.bfloat16
        MiMoV2FlashModel(tiny_config, backend_config)
        # Existing override is preserved
        assert backend_config.gate_precision == torch.bfloat16

    def test_moe_overrides_apply(self, tiny_config, backend_config):
        model = MiMoV2FlashModel(tiny_config, backend_config, moe_overrides={"aux_loss_coeff": 0.5})
        assert model.moe_config.aux_loss_coeff == 0.5

    def test_rejects_both_moe_config_and_overrides(self, tiny_config, backend_config):
        from nemo_automodel.components.moe.config import MoEConfig

        cfg = MoEConfig(
            dim=32,
            inter_dim=64,
            moe_inter_dim=16,
            n_routed_experts=4,
            n_shared_experts=0,
            n_activated_experts=2,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=True,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            norm_topk_prob=True,
        )
        with pytest.raises(ValueError, match="Cannot pass both"):
            MiMoV2FlashModel(tiny_config, backend_config, moe_config=cfg, moe_overrides={"aux_loss_coeff": 0.1})

    def test_layer_count_matches_config(self, tiny_config, backend_config):
        model = MiMoV2FlashModel(tiny_config, backend_config)
        assert len(model.layers) == tiny_config.num_hidden_layers

    def test_torch_fp32_uses_mimo_reference_rms_norm(self, tiny_config, backend_config):
        backend_config.rms_norm = "torch_fp32"

        with patch(
            "nemo_automodel.components.models.mimo_v2_flash.model.initialize_rms_norm_module"
        ) as rms_norm_factory:
            model = MiMoV2FlashModel(tiny_config, backend_config)

        rms_norm_factory.assert_not_called()
        assert isinstance(model.norm, MiMoV2RMSNorm)
        for layer in model.layers.values():
            assert isinstance(layer.input_layernorm, MiMoV2RMSNorm)
            assert isinstance(layer.post_attention_layernorm, MiMoV2RMSNorm)

    def test_non_reference_rms_norm_backend_uses_common_factory(self, tiny_config, backend_config):
        backend_config.rms_norm = "te"
        constructed_norms = []

        def build_rms_norm(
            rms_norm_impl: str,
            dim: int,
            *,
            eps: float,
            dtype: torch.dtype,
        ) -> torch.nn.Module:
            assert rms_norm_impl == "te"
            assert dim == tiny_config.hidden_size
            assert eps == tiny_config.layernorm_epsilon
            assert dtype == torch.float32
            norm = torch.nn.RMSNorm(dim, eps=eps, dtype=dtype)
            constructed_norms.append(norm)
            return norm

        with patch(
            "nemo_automodel.components.models.mimo_v2_flash.model.initialize_rms_norm_module",
            side_effect=build_rms_norm,
        ) as rms_norm_factory:
            model = MiMoV2FlashModel(tiny_config, backend_config)

        expected_norms = [
            norm for layer in model.layers.values() for norm in (layer.input_layernorm, layer.post_attention_layernorm)
        ]
        expected_norms.append(model.norm)
        assert rms_norm_factory.call_count == 2 * tiny_config.num_hidden_layers + 1
        assert len(constructed_norms) == len(expected_norms)
        assert all(actual is expected for actual, expected in zip(constructed_norms, expected_norms))

    def test_has_swa_rotary_emb_only_when_sliding_present(self, tiny_config, backend_config):
        """swa_rotary_emb is always constructed (used by sliding layers)."""
        model = MiMoV2FlashModel(tiny_config, backend_config)
        assert hasattr(model, "swa_rotary_emb")
        assert hasattr(model, "rotary_emb")

    def test_has_sliding_layers_flag(self, tiny_config, backend_config):
        model = MiMoV2FlashModel(tiny_config, backend_config)
        # hybrid_layer_pattern=[0,1,0,1] has sliding layers
        assert model.has_sliding_layers is True

        tiny_config.hybrid_layer_pattern = [0, 0, 0, 0]
        # Recompute derived layer_types
        tiny_config.layer_types = ["full_attention"] * 4
        model_no_swa = MiMoV2FlashModel(tiny_config, backend_config)
        assert model_no_swa.has_sliding_layers is False


# ---------------------------------------------------------------------------
# Causal-LM head
# ---------------------------------------------------------------------------
class TestMiMoV2FlashForCausalLM:
    def test_from_config_builds_model(self, tiny_config, backend_config):
        model = MiMoV2FlashForCausalLM.from_config(tiny_config, backend=backend_config)
        assert isinstance(model, MiMoV2FlashForCausalLM)
        assert model.config is tiny_config

    def test_from_pretrained_uses_classmethod(self, tiny_config, backend_config):
        with patch(
            "nemo_automodel.components.models.mimo_v2_flash.model.MiMoV2FlashConfig.from_pretrained",
            return_value=tiny_config,
        ) as mock_from_pretrained:
            model = MiMoV2FlashForCausalLM.from_pretrained("XiaomiMiMo/MiMo-V2-Flash", backend=backend_config)
        mock_from_pretrained.assert_called_once_with("XiaomiMiMo/MiMo-V2-Flash")
        assert isinstance(model, MiMoV2FlashForCausalLM)

    def test_lm_head_shape(self, tiny_config, backend_config):
        model = MiMoV2FlashForCausalLM(tiny_config, backend=backend_config)
        assert model.lm_head.weight.shape == (tiny_config.vocab_size, tiny_config.hidden_size)

    def test_state_dict_adapter_off_by_default(self, tiny_config, backend_config):
        model = MiMoV2FlashForCausalLM(tiny_config, backend=backend_config)
        assert not hasattr(model, "state_dict_adapter")

    def test_state_dict_adapter_when_enabled(self, tiny_config, backend_config):
        backend_config.enable_hf_state_dict_adapter = True
        model = MiMoV2FlashForCausalLM(tiny_config, backend=backend_config)
        assert isinstance(model.state_dict_adapter, MiMoV2FlashStateDictAdapter)

    def test_input_output_embeddings_accessors(self, tiny_config, backend_config):
        model = MiMoV2FlashForCausalLM(tiny_config, backend=backend_config)
        assert model.get_input_embeddings() is model.model.embed_tokens
        assert model.get_output_embeddings() is model.lm_head

        new_emb = torch.nn.Embedding(tiny_config.vocab_size, tiny_config.hidden_size)
        model.set_input_embeddings(new_emb)
        assert model.model.embed_tokens is new_emb

        new_head = torch.nn.Linear(tiny_config.hidden_size, tiny_config.vocab_size, bias=False)
        model.set_output_embeddings(new_head)
        assert model.lm_head is new_head

    def test_keep_in_fp32_modules_strict_includes_buffers(self):
        """Buffers stay in fp32 regardless of activation dtype; gate weight is bf16 (Pattern A)."""
        assert "mlp.gate.e_score_correction_bias" in MiMoV2FlashForCausalLM._keep_in_fp32_modules_strict
        assert "attention_sink_bias" in MiMoV2FlashForCausalLM._keep_in_fp32_modules_strict
        # gate weight is no longer kept in fp32 (Pattern A uses gate_precision instead).
        assert "mlp.gate.weight" not in MiMoV2FlashForCausalLM._keep_in_fp32_modules_strict

    def test_customize_pipeline_stage_modules_keeps_swa_rotary(self, tiny_config, backend_config):
        model = MiMoV2FlashForCausalLM(tiny_config, backend=backend_config)
        stages = [
            ["model.embed_tokens", "model.layers.0", "model.rotary_emb"],
            ["model.layers.1", "model.norm", "lm_head", "model.rotary_emb"],
        ]

        out = model.customize_pipeline_stage_modules(stages, layers_prefix="model.", text_model=model.model)

        for stage_modules in out:
            assert "model.swa_rotary_emb" in stage_modules

    def test_thd_fused_ce_hidden_states_match_flat_labels(
        self,
        tiny_config,
        backend_config,
        monkeypatch,
    ):
        model = MiMoV2FlashForCausalLM(tiny_config, backend=backend_config).eval()
        hidden = torch.randn(1, 4, tiny_config.hidden_size)
        monkeypatch.setattr(model.model, "forward", lambda *args, **kwargs: hidden)

        with torch.no_grad():
            output = model(
                torch.randint(0, tiny_config.vocab_size, (4,)),
                qkv_format="thd",
                output_hidden_states=True,
            )

        assert output.logits.shape == (1, 4, tiny_config.vocab_size)
        assert output.hidden_states.shape == (4, tiny_config.hidden_size)

    def test_pipeline_fused_ce_returns_hidden_states_to_loss(
        self,
        tiny_config,
        backend_config,
        monkeypatch,
    ):
        import nemo_automodel.components.loss.mtp as mtp_module
        from nemo_automodel.components.loss.linear_ce import FusedLinearCrossEntropy
        from nemo_automodel.components.loss.mtp import PipelineCausalLMLoss

        model = MiMoV2FlashForCausalLM(tiny_config, backend=backend_config).eval()
        model._pp_return_hidden_states = True
        input_ids = torch.randint(0, tiny_config.vocab_size, (2, 4))
        hidden = torch.randn(2, 4, tiny_config.hidden_size)
        monkeypatch.setattr(model.model, "forward", lambda *args, **kwargs: hidden)
        monkeypatch.setattr(model.lm_head, "forward", lambda *args, **kwargs: pytest.fail("lm_head was called"))

        with torch.no_grad():
            stage_output = model(input_ids)

        assert stage_output is hidden
        assert stage_output.shape == (2, 4, tiny_config.hidden_size)
        _, outputs_meta = model.get_pipeline_stage_metas(
            is_first=False,
            microbatch_size=2,
            seq_len=4,
            dtype=torch.float32,
        )
        assert outputs_meta[0].shape == stage_output.shape

        captured = {}

        def fake_calculate_loss(loss_fn, **kwargs):
            assert isinstance(loss_fn, FusedLinearCrossEntropy)
            captured.update(kwargs)
            return torch.zeros((), requires_grad=True)

        monkeypatch.setattr(mtp_module, "calculate_loss", fake_calculate_loss)
        labels = torch.randint(0, tiny_config.vocab_size, (2, 4))
        loss = PipelineCausalLMLoss(FusedLinearCrossEntropy(), model)(stage_output, labels)

        assert loss.shape == ()
        assert captured["hidden_states"] is stage_output
        assert captured["logits"] is None
        assert captured["lm_weight"].shape == (tiny_config.vocab_size, tiny_config.hidden_size)

    def test_pipeline_media_cursor_advances_over_text_only_slot(self, tiny_config, backend_config):
        model = MiMoV2FlashForCausalLM(tiny_config, backend=backend_config)
        tiny_config.image_token_id = tiny_config.vocab_size - 2
        tiny_config.video_token_id = tiny_config.vocab_size - 1
        image_chunk = torch.randn(3, 8)
        video_chunk = torch.randn(4, 8)
        image_grid = torch.tensor([[1, 1, 3]])
        video_grid = torch.tensor([[1, 2, 2]])
        model._vlm_pixel_values_chunks = [torch.empty(0, 8), image_chunk]
        model._vlm_image_grid_hws_chunks = [torch.empty(0, 3, dtype=torch.long), image_grid]
        model._vlm_pixel_values_videos_chunks = [torch.empty(0, 8), video_chunk]
        model._vlm_video_grid_thw_chunks = [torch.empty(0, 3, dtype=torch.long), video_grid]
        model._vlm_chunk_idx = 0

        empty_media = model._pull_pipeline_media(
            torch.tensor([[1, 2, 3]]),
            None,
            None,
            None,
            None,
        )
        pulled_media = model._pull_pipeline_media(
            torch.tensor([[tiny_config.image_token_id, tiny_config.video_token_id]]),
            None,
            None,
            None,
            None,
        )

        assert empty_media == (None, None, None, None)
        assert model._vlm_chunk_idx == 2
        torch.testing.assert_close(pulled_media[0], image_chunk)
        torch.testing.assert_close(pulled_media[1], image_grid)
        torch.testing.assert_close(pulled_media[2], video_chunk)
        torch.testing.assert_close(pulled_media[3], video_grid)

    def test_pipeline_media_cursor_tolerates_cleanup_none(self, tiny_config, backend_config):
        model = MiMoV2FlashForCausalLM(tiny_config, backend=backend_config)
        model._vlm_chunk_idx = None
        model._vlm_pixel_values_chunks = None
        model._vlm_pixel_values_videos_chunks = None

        media = model._pull_pipeline_media(torch.tensor([[1, 2, 3]]), None, None, None, None)

        assert media == (None, None, None, None)

    def test_pipeline_stage_metas_use_already_local_te_sequence_length(self, tiny_config, backend_config):
        model = MiMoV2FlashForCausalLM(tiny_config, backend=backend_config)
        model.config.vision_config = object()
        model.cp_mesh = _FakeCPMesh(2)
        model.lm_head = None

        first_inputs, first_outputs = model.get_pipeline_stage_metas(
            is_first=True,
            microbatch_size=2,
            seq_len=7,
            dtype=torch.float32,
        )
        later_inputs, later_outputs = model.get_pipeline_stage_metas(
            is_first=False,
            microbatch_size=2,
            seq_len=7,
            dtype=torch.float32,
        )

        assert first_inputs[0].shape == (2, 7)
        assert first_inputs[0].dtype == torch.long
        assert first_outputs[0].shape == (2, 7, tiny_config.hidden_size)
        assert later_inputs[0].shape == (2, 7, tiny_config.hidden_size)
        assert later_outputs[0].shape == (2, 7, tiny_config.hidden_size)

    def test_pipeline_stage_metas_llm_cp_keeps_already_local_length(self, tiny_config, backend_config):
        model = MiMoV2FlashForCausalLM(tiny_config, backend=backend_config)
        model.cp_mesh = _FakeCPMesh(2)
        model.lm_head = None

        inputs_meta, outputs_meta = model.get_pipeline_stage_metas(
            is_first=False,
            microbatch_size=2,
            seq_len=4,
            dtype=torch.float32,
        )

        assert inputs_meta[0].shape == (2, 4, tiny_config.hidden_size)
        assert outputs_meta[0].shape == (2, 4, tiny_config.hidden_size)


# ---------------------------------------------------------------------------
# Forward-pass smoke tests (CPU)
# ---------------------------------------------------------------------------
class TestForwardShapes:
    """Tiny CPU forward passes through the full stack to catch wiring regressions
    that structural tests alone can't surface (attention/MoE/norm integration)."""

    def _model(self, tiny_config, backend_config):
        torch.manual_seed(0)
        model = MiMoV2FlashForCausalLM(tiny_config, backend=backend_config)
        return model.to(torch.float32).eval()

    def test_forward_returns_logits_shape(self, tiny_config, backend_config):
        model = self._model(tiny_config, backend_config)
        batch, seq = 1, 4
        input_ids = torch.randint(0, tiny_config.vocab_size, (batch, seq))
        with torch.no_grad():
            logits = model(input_ids).logits
        assert logits.shape == (batch, seq, tiny_config.vocab_size)

    def test_forward_with_explicit_position_ids(self, tiny_config, backend_config):
        model = self._model(tiny_config, backend_config)
        batch, seq = 1, 4
        input_ids = torch.randint(0, tiny_config.vocab_size, (batch, seq))
        position_ids = torch.arange(seq).unsqueeze(0)
        with torch.no_grad():
            logits = model(input_ids, position_ids=position_ids).logits
        assert logits.shape == (batch, seq, tiny_config.vocab_size)

    def test_forward_logits_to_keep_int(self, tiny_config, backend_config):
        model = self._model(tiny_config, backend_config)
        batch, seq = 1, 6
        input_ids = torch.randint(0, tiny_config.vocab_size, (batch, seq))
        with torch.no_grad():
            logits = model(input_ids, logits_to_keep=2).logits
        assert logits.shape == (batch, 2, tiny_config.vocab_size)


# ---------------------------------------------------------------------------
# Module exports
# ---------------------------------------------------------------------------
class TestModelClassExport:
    def test_modelclass_points_to_causal_lm(self):
        assert ModelClass is MiMoV2FlashForCausalLM


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
class _FakeCPMesh:
    def __init__(self, size: int):
        self._size = size

    def size(self) -> int:
        return self._size


def _moe_config(cfg: MiMoV2FlashConfig):
    from nemo_automodel.components.moe.config import MoEConfig

    return MoEConfig(
        dim=cfg.hidden_size,
        inter_dim=cfg.intermediate_size,
        moe_inter_dim=cfg.moe_intermediate_size,
        n_routed_experts=cfg.n_routed_experts,
        n_shared_experts=cfg.n_shared_experts or 0,
        n_activated_experts=cfg.num_experts_per_tok,
        n_expert_groups=cfg.n_group,
        n_limited_groups=cfg.topk_group,
        train_gate=True,
        gate_bias_update_factor=0.0,
        score_func="sigmoid_with_bias",
        route_scale=cfg.routed_scaling_factor,
        aux_loss_coeff=0.0,
        norm_topk_prob=cfg.norm_topk_prob,
        expert_bias=False,
        router_bias=False,
        expert_activation="swiglu",
        softmax_before_topk=False,
        force_e_score_correction_bias=True,
        dtype=torch.float32,
    )


def test_te_layout_guard_accepts_single_document_metadata(tiny_config, backend_config):
    """Exercise the layout guard without importing or claiming to execute TE kernels."""
    from dataclasses import replace

    model = MiMoV2FlashModel(tiny_config, backend_config)
    model.layers = torch.nn.ModuleDict()
    model.backend = replace(backend_config, attn="te")
    tokens = torch.tensor([[2, 3, 4, 5]])
    expected = model(input_ids=tokens)
    actual = model(input_ids=tokens, _packed_seq_ids=torch.ones_like(tokens))
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="requires THD"):
        model(input_ids=tokens, _packed_seq_ids=torch.tensor([[1, 1, 2, 2]]))


def test_non_te_layout_does_not_read_packed_ids_on_host(tiny_config, backend_config):
    model = MiMoV2FlashModel(tiny_config, backend_config)
    model.layers = torch.nn.ModuleDict()
    tokens = torch.tensor([[2, 3, 4, 5]])
    # A meta tensor has no scalar values to synchronize to the host.
    document_ids = torch.empty_like(tokens, device="meta")
    torch.testing.assert_close(model(input_ids=tokens, _packed_seq_ids=document_ids), model(input_ids=tokens))


@pytest.mark.parametrize("excluded", [None, float("-inf")], ids=["boolean", "inf"])
def test_sliding_window_hides_every_key_from_an_emptied_query(
    tiny_config: MiMoV2FlashConfig, backend_config: BackendConfig, excluded: float | None
) -> None:
    """Without full attention, a query whose only visible key leaves the window must read no other token.

    The tokens have shape [1, 10] and the mask has shape [1, 1, 10, 10].
    """
    # The attention sink would take the whole weight of such a query.
    tiny_config.add_swa_attention_sink_bias = False
    tiny_config.moe_layer_freq = [0, 0, 0, 0]
    tiny_config.hybrid_layer_pattern = [1, 1, 1, 1]
    torch.manual_seed(0)
    model = MiMoV2FlashForCausalLM(tiny_config, backend=backend_config).float().eval()
    allowed = torch.ones(10, 10, dtype=torch.bool).tril()
    allowed[5] = torch.arange(10) == 0
    mask = allowed[None, None]
    if excluded is not None:
        mask = torch.zeros(mask.shape).masked_fill(~mask, excluded)
    tokens = torch.arange(3, 13)[None]
    changed = torch.full_like(tokens, 2)
    changed[0, 5] = tokens[0, 5]

    before, after = (model(input_ids=ids, attention_mask=mask).logits[0] for ids in (tokens, changed))
    before.sum().backward()

    torch.testing.assert_close(after[5], before[5], rtol=0, atol=0)
    assert all(param.grad.isfinite().all() for param in model.parameters() if param.grad is not None)
