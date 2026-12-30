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

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

from nemo_automodel.components.models.common import BackendConfig, LMHead
from nemo_automodel.components.models.glm_moe_dsa.model import Block, GlmMoeDsaForCausalLM, GlmMoeDsaModel
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import MLP, MoE

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


@pytest.fixture
def device():
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


@pytest.fixture
def config():
    return GlmMoeDsaConfig(
        vocab_size=256,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=4,
        intermediate_size=128,
        moe_intermediate_size=64,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=1.0,
        norm_topk_prob=False,
        max_position_embeddings=256,
        rms_norm_eps=1e-5,
        attention_bias=False,
        q_lora_rank=32,
        kv_lora_rank=16,
        qk_nope_head_dim=12,
        qk_rope_head_dim=4,
        v_head_dim=16,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=8,
        mlp_layer_types=["dense", "dense", "sparse", "sparse"],
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
    )


@pytest.fixture
def backend_config():
    return BackendConfig(
        linear="torch",
        attn="sdpa",
        rms_norm="torch",
        experts="torch",
        dispatcher="torch",
        fake_balanced_gate=False,
        enable_hf_state_dict_adapter=False,
    )


def _make_moe_config(cfg: GlmMoeDsaConfig) -> MoEConfig:
    return MoEConfig(
        dim=cfg.hidden_size,
        inter_dim=cfg.intermediate_size,
        moe_inter_dim=cfg.moe_intermediate_size,
        n_routed_experts=cfg.n_routed_experts,
        n_shared_experts=cfg.n_shared_experts,
        n_activated_experts=cfg.num_experts_per_tok,
        n_expert_groups=cfg.n_group,
        n_limited_groups=cfg.topk_group,
        train_gate=True,
        gate_bias_update_factor=1e-3,
        score_func="sigmoid",
        route_scale=cfg.routed_scaling_factor,
        aux_loss_coeff=0.0,
        norm_topk_prob=cfg.norm_topk_prob,
        expert_bias=False,
        router_bias=False,
        expert_activation="swiglu",
        softmax_before_topk=False,
    )


class TestBlock:
    def test_block_uses_mlp_for_dense_layers(self, config, backend_config):
        block = Block(layer_idx=0, config=config, moe_config=_make_moe_config(config), backend=backend_config)
        assert isinstance(block.mlp, MLP)
        assert hasattr(block, "self_attn")
        assert hasattr(block, "input_layernorm")
        assert hasattr(block, "post_attention_layernorm")

    def test_block_uses_moe_for_sparse_layers(self, config, backend_config):
        block = Block(layer_idx=2, config=config, moe_config=_make_moe_config(config), backend=backend_config)
        assert isinstance(block.mlp, MoE)

    def test_block_stores_layer_idx(self, config, backend_config):
        block = Block(layer_idx=3, config=config, moe_config=_make_moe_config(config), backend=backend_config)
        assert block.layer_idx == 3

    def test_forward_pass_calls_attention_and_mlp(self, config, backend_config, device):
        block = Block(layer_idx=0, config=config, moe_config=_make_moe_config(config), backend=backend_config)
        block = block.to(device)

        batch, seq_len = 2, 4
        x = torch.randn(batch, seq_len, config.hidden_size, device=device)
        freqs_cis = torch.randn(batch, seq_len, config.qk_rope_head_dim // 2, device=device)

        with (
            patch.object(block.self_attn, "forward", return_value=(torch.zeros_like(x), None)) as mock_attn,
            patch.object(block, "_mlp", return_value=torch.zeros_like(x)) as mock_mlp,
        ):
            out, _ = block(x, freqs_cis=freqs_cis)

        assert out.shape == x.shape
        mock_attn.assert_called_once()
        mock_mlp.assert_called_once()

    def test_forward_builds_padding_mask_from_attention(self, config, backend_config, device):
        block = Block(layer_idx=0, config=config, moe_config=_make_moe_config(config), backend=backend_config)
        block = block.to(device)

        x = torch.randn(1, 3, config.hidden_size, device=device)
        freqs_cis = torch.randn(1, 3, config.qk_rope_head_dim // 2, device=device)
        attention_mask = torch.tensor([[1, 1, 0]], dtype=torch.bool, device=device)

        with (
            patch.object(block.self_attn, "forward", return_value=(torch.zeros_like(x), None)),
            patch.object(block, "_mlp", return_value=torch.zeros_like(x)) as mock_mlp,
        ):
            block(x, freqs_cis=freqs_cis, attention_mask=attention_mask)

        _, kwargs = mock_mlp.call_args
        padding_mask = kwargs.get("padding_mask")
        assert padding_mask is not None
        torch.testing.assert_close(padding_mask, attention_mask.logical_not())

    def test_forward_uses_provided_padding_mask(self, config, backend_config, device):
        block = Block(layer_idx=0, config=config, moe_config=_make_moe_config(config), backend=backend_config)
        block = block.to(device)

        x = torch.randn(1, 3, config.hidden_size, device=device)
        freqs_cis = torch.randn(1, 3, config.qk_rope_head_dim // 2, device=device)
        attention_mask = torch.tensor([[1, 1, 0]], dtype=torch.bool, device=device)
        padding_mask = torch.tensor([[0, 0, 1]], dtype=torch.bool, device=device)

        with (
            patch.object(block.self_attn, "forward", return_value=(torch.zeros_like(x), None)),
            patch.object(block, "_mlp", return_value=torch.zeros_like(x)) as mock_mlp,
        ):
            block(x, freqs_cis=freqs_cis, attention_mask=attention_mask, padding_mask=padding_mask)

        _, kwargs = mock_mlp.call_args
        received_padding_mask = kwargs.get("padding_mask")
        torch.testing.assert_close(received_padding_mask, padding_mask)

    def test_mlp_wrapper_handles_mlp_instance(self, config, backend_config):
        block = Block(layer_idx=0, config=config, moe_config=_make_moe_config(config), backend=backend_config)
        x = torch.randn(2, 4, config.hidden_size).to(torch.bfloat16)
        out = block._mlp(x, padding_mask=None)
        assert out.shape == x.shape

    def test_mlp_wrapper_handles_moe_instance(self, config, backend_config):
        block = Block(layer_idx=2, config=config, moe_config=_make_moe_config(config), backend=backend_config)
        x = torch.randn(2, 4, config.hidden_size).to(torch.bfloat16)
        padding_mask = torch.zeros(2, 4, dtype=torch.bool)

        with patch.object(block.mlp, "forward", return_value=torch.zeros_like(x)) as mock_moe:
            out = block._mlp(x, padding_mask=padding_mask)

        mock_moe.assert_called_once_with(x, padding_mask)
        assert out.shape == x.shape

    def test_init_weights_resets_sublayers(self, config, backend_config):
        block = Block(layer_idx=0, config=config, moe_config=_make_moe_config(config), backend=backend_config)

        with (
            patch.object(block.input_layernorm, "reset_parameters") as mock_in,
            patch.object(block.post_attention_layernorm, "reset_parameters") as mock_post,
            patch.object(block.self_attn, "init_weights") as mock_attn,
            patch.object(block.mlp, "init_weights") as mock_mlp,
        ):
            block.init_weights(torch.device("cpu"))

        mock_in.assert_called_once()
        mock_post.assert_called_once()
        mock_attn.assert_called_once()
        mock_mlp.assert_called_once()


class TestGlmMoeDsaModel:
    def test_model_initialization_sets_components(self, config, backend_config):
        model = GlmMoeDsaModel(config, backend=backend_config)

        assert model.config == config
        assert model.backend == backend_config
        assert len(model.layers) == config.num_hidden_layers
        assert model.embed_tokens.num_embeddings == config.vocab_size

    def test_model_initializes_moe_config_with_sigmoid_scoring(self, config, backend_config):
        model = GlmMoeDsaModel(config, backend=backend_config)

        assert hasattr(model, "moe_config")
        assert model.moe_config.dim == config.hidden_size
        assert model.moe_config.n_routed_experts == config.n_routed_experts
        assert model.moe_config.n_shared_experts == config.n_shared_experts
        assert model.moe_config.n_activated_experts == config.num_experts_per_tok
        assert model.moe_config.score_func == "sigmoid"
        assert model.moe_config.softmax_before_topk is False
        assert model.moe_config.router_weights_fp32 is True
        assert model.moe_config.route_scale == config.routed_scaling_factor

    def test_model_initializes_moe_config_with_expert_groups(self, config, backend_config):
        model = GlmMoeDsaModel(config, backend=backend_config)

        assert model.moe_config.n_expert_groups == config.n_group
        assert model.moe_config.n_limited_groups == config.topk_group

    def test_model_accepts_custom_moe_config(self, config, backend_config):
        moe_config = _make_moe_config(config)
        model = GlmMoeDsaModel(config, backend=backend_config, moe_config=moe_config)

        assert model.moe_config == moe_config

    def test_model_precomputes_freqs(self, config, backend_config):
        model = GlmMoeDsaModel(config, backend=backend_config)

        assert hasattr(model, "freqs")
        assert model.freqs is not None
        assert model.qk_rope_head_dim == config.qk_rope_head_dim

    def test_model_extracts_rope_theta_from_rope_parameters(self, config, backend_config):
        with patch("nemo_automodel.components.models.glm_moe_dsa.model.precompute_freqs_cis") as mock_precompute:
            mock_precompute.return_value = torch.randn(10)
            GlmMoeDsaModel(config, backend=backend_config)

        mock_precompute.assert_called_once()
        call_kwargs = mock_precompute.call_args[1]
        assert call_kwargs["rope_theta"] == config.rope_parameters["rope_theta"]

    def test_forward_runs_all_layers(self, config, backend_config):
        model = GlmMoeDsaModel(config, backend=backend_config)

        batch, seq_len = 2, 5
        input_ids = torch.randint(0, config.vocab_size, (batch, seq_len))

        with patch.object(
            Block, "forward", side_effect=lambda *_, **__: (torch.randn(batch, seq_len, config.hidden_size), None)
        ) as mock_block:
            out, _topk = model(input_ids)

        assert out.shape == (batch, seq_len, config.hidden_size)
        assert mock_block.call_count == config.num_hidden_layers

    def test_forward_generates_position_ids_if_not_provided(self, config, backend_config):
        model = GlmMoeDsaModel(config, backend=backend_config)
        batch, seq_len = 2, 4
        input_ids = torch.randint(0, config.vocab_size, (batch, seq_len))

        with patch("nemo_automodel.components.models.glm_moe_dsa.model.freqs_cis_from_position_ids") as mock_freqs:
            mock_freqs.return_value = torch.randn(batch, seq_len, config.qk_rope_head_dim // 2)
            with patch.object(
                Block, "forward", side_effect=lambda *_, **__: (torch.randn(batch, seq_len, config.hidden_size), None)
            ):
                model(input_ids)

        mock_freqs.assert_called_once()
        position_ids = mock_freqs.call_args[0][0]
        assert position_ids.shape == (batch, seq_len)
        expected_pos_ids = torch.arange(0, seq_len).unsqueeze(0).expand(batch, -1)
        torch.testing.assert_close(position_ids, expected_pos_ids)

    def test_forward_accepts_position_ids(self, config, backend_config):
        model = GlmMoeDsaModel(config, backend=backend_config)
        batch, seq_len = 1, 4
        input_ids = torch.randint(0, config.vocab_size, (batch, seq_len))
        position_ids = torch.arange(seq_len).unsqueeze(0)

        with patch.object(Block, "forward", return_value=(torch.zeros(batch, seq_len, config.hidden_size), None)):
            out, _topk = model(input_ids, position_ids=position_ids)

        assert out.shape == (batch, seq_len, config.hidden_size)

    def test_init_weights_updates_embeddings_and_layers(self, config, backend_config):
        model = GlmMoeDsaModel(config, backend=backend_config)
        original = model.embed_tokens.weight.clone()

        with (
            patch.object(model.norm, "reset_parameters") as mock_norm,
            patch.object(Block, "init_weights") as mock_layer_init,
        ):
            model.init_weights(torch.device("cpu"))

        mock_norm.assert_called_once()
        assert not torch.equal(model.embed_tokens.weight, original)
        assert mock_layer_init.call_count == config.num_hidden_layers


class TestGlmMoeDsaForCausalLM:
    def test_forward_returns_logits(self, config, backend_config, device):
        model = GlmMoeDsaForCausalLM(config, backend=backend_config).to(device)

        batch, seq_len = 2, 6
        input_ids = torch.randint(0, config.vocab_size, (batch, seq_len), device=device)

        with patch.object(
            model.model,
            "forward",
            return_value=(torch.randn(batch, seq_len, config.hidden_size, device=device).to(torch.bfloat16), None),
        ):
            out = model(input_ids)

        logits = out.logits
        assert logits.shape == (batch, seq_len, config.vocab_size)

    def test_forward_with_thd_format_squeezes_input(self, config, backend_config, device):
        model = GlmMoeDsaForCausalLM(config, backend=backend_config).to(device)

        batch, seq_len = 1, 5
        input_ids = torch.randint(0, config.vocab_size, (batch, seq_len), device=device)

        with (
            patch("nemo_automodel.components.models.glm_moe_dsa.model.squeeze_input_for_thd") as mock_squeeze,
            patch.object(
                model.model,
                "forward",
                return_value=(torch.randn(seq_len, config.hidden_size, device=device).to(torch.bfloat16), None),
            ),
        ):
            mock_squeeze.return_value = (input_ids.squeeze(0), None, None, {"qkv_format": "thd"})
            out = model(input_ids, qkv_format="thd", output_hidden_states=True)

        mock_squeeze.assert_called_once()
        logits = out.logits
        assert logits.shape == (batch, seq_len, config.vocab_size)
        assert out.hidden_states.shape == (batch, seq_len, config.hidden_size)

    def test_initialize_weights_invokes_submodules(self, config, backend_config):
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        original = model.lm_head.weight.clone()

        with patch.object(model.model, "init_weights") as mock_init:
            model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)

        mock_init.assert_called_once()
        assert not torch.equal(model.lm_head.weight, original)
        assert model.lm_head.weight.dtype == torch.float32

    def test_lm_head_is_plain_linear_regardless_of_backend_linear(self, config, backend_config):
        # The GLM-5.3 checkpoint, the RL trainer and SGLang all keep lm_head in bf16, so it must not
        # pick up the TE Linear (and the te_fp8 autocast) that backend.linear="te" selects elsewhere.
        backend_config.linear = "te"

        def plain_linear(linear_impl, in_features, out_features, bias=False, device=None, dtype=torch.bfloat16):
            return torch.nn.Linear(in_features, out_features, bias=bias, device=device, dtype=dtype)

        with (
            patch(
                "nemo_automodel.components.models.glm_moe_dsa.layers.initialize_linear_module", side_effect=plain_linear
            ),
            patch("nemo_automodel.components.moe.layers.initialize_linear_module", side_effect=plain_linear),
        ):
            model = GlmMoeDsaForCausalLM(config, backend=backend_config)

        assert type(model.lm_head) is LMHead  # a torch nn.Linear, not TE's
        assert model.lm_head.weight.shape == (config.vocab_size, config.hidden_size)

    def test_initialize_weights_uses_scaled_std_for_lm_head(self, config, backend_config):
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)

        with patch.object(model.model, "init_weights"), patch("torch.nn.init.trunc_normal_") as mock_trunc:
            model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)

        mock_trunc.assert_called()
        call_args = mock_trunc.call_args
        assert call_args[1]["std"] == config.hidden_size**-0.5

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_initialize_weights_casts_indexer_key_path(
        self, config: GlmMoeDsaConfig, backend_config: BackendConfig, device: torch.device, dtype: torch.dtype
    ) -> None:
        model = GlmMoeDsaForCausalLM(config, backend=backend_config).to(device)
        indexer = model.model.layers["0"].self_attn.indexer
        assert indexer.wk.weight.dtype == indexer.k_norm.weight.dtype == indexer.k_norm.bias.dtype == torch.bfloat16

        model.initialize_weights(buffer_device=device, dtype=dtype)
        parameters = (indexer.wk.weight, indexer.k_norm.weight, indexer.k_norm.bias)
        assert indexer.wk.weight.dtype == dtype
        assert indexer.k_norm.weight.dtype == indexer.k_norm.bias.dtype == dtype
        x = torch.randn(2, config.hidden_size, device=device, dtype=dtype)
        keys = indexer.k_norm(indexer.wk(x))
        keys.backward(torch.randn_like(keys))
        for parameter in parameters:
            assert parameter.grad is not None and parameter.grad.dtype == dtype
            assert torch.isfinite(parameter.grad).all() and parameter.grad.count_nonzero() > 0

    def test_initialize_weights_sets_e_score_correction_bias_for_moe_layers(self, config, backend_config):
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        device = torch.device("cpu")

        with patch.object(model.model, "init_weights"):
            model.initialize_weights(buffer_device=device, dtype=torch.float32)

        for layer_idx, layer in enumerate(model.model.layers.values()):
            if isinstance(layer.mlp, MoE):
                assert config.mlp_layer_types[layer_idx] == "sparse"
                assert hasattr(layer.mlp.gate, "e_score_correction_bias")
                assert layer.mlp.gate.e_score_correction_bias.shape == (config.n_routed_experts,)
                assert layer.mlp.gate.e_score_correction_bias.dtype == torch.float32
                torch.testing.assert_close(
                    layer.mlp.gate.e_score_correction_bias,
                    torch.zeros(config.n_routed_experts, dtype=torch.float32),
                )

    def test_state_dict_adapter_created_when_enabled(self, config, backend_config):
        backend_config.enable_hf_state_dict_adapter = True
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        assert hasattr(model, "state_dict_adapter")

    def test_state_dict_adapter_not_created_when_disabled(self, config, backend_config):
        backend_config.enable_hf_state_dict_adapter = False
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        assert not hasattr(model, "state_dict_adapter")

    def test_get_set_input_embeddings(self, config, backend_config):
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        assert model.get_input_embeddings() is model.model.embed_tokens

        new_embed = torch.nn.Embedding(config.vocab_size, config.hidden_size)
        model.set_input_embeddings(new_embed)
        assert model.get_input_embeddings() is new_embed

    def test_get_set_output_embeddings(self, config, backend_config):
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        assert model.get_output_embeddings() is model.lm_head

        new_lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        model.set_output_embeddings(new_lm_head)
        assert model.get_output_embeddings() is new_lm_head


class TestGlmMoeDsaClassmethods:
    def test_from_config_creates_model(self, config, backend_config):
        model = GlmMoeDsaForCausalLM.from_config(config, backend=backend_config)

        assert isinstance(model, GlmMoeDsaForCausalLM)
        assert model.config == config
        assert model.backend == replace(backend_config, gate_precision=torch.float32)
        assert backend_config.gate_precision is None

    def test_from_pretrained_classmethod(self, config):
        with patch(
            "transformers.models.glm_moe_dsa.configuration_glm_moe_dsa.GlmMoeDsaConfig.from_pretrained"
        ) as mock_from_pretrained:
            mock_from_pretrained.return_value = config

            with patch.object(
                GlmMoeDsaForCausalLM, "from_config", wraps=GlmMoeDsaForCausalLM.from_config
            ) as mock_from_config:
                model = GlmMoeDsaForCausalLM.from_pretrained("zai-org/GLM-5")
                assert isinstance(model, GlmMoeDsaForCausalLM)
                mock_from_pretrained.assert_called_once_with("zai-org/GLM-5")
                called_cfg = mock_from_config.call_args[0][0]
                assert called_cfg is config

    def test_modelclass_export_exists(self):
        from nemo_automodel.components.models.glm_moe_dsa import model as dsa_mod

        assert hasattr(dsa_mod, "ModelClass")
        assert dsa_mod.ModelClass is GlmMoeDsaForCausalLM


class TestIndexShare:
    """GLM IndexShare: "shared" layers reuse the previous "full" layer's top-k selection."""

    def test_absent_indexer_types_keeps_full_indexer_every_layer(self, config, backend_config):
        # GLM-5.1 carries no `indexer_types`; every layer must own a full indexer (no sharing).
        assert getattr(config, "indexer_types", None) in (None, ["full"] * config.num_hidden_layers)
        for layer_idx in range(config.num_hidden_layers):
            block = Block(layer_idx, config, _make_moe_config(config), backend_config)
            assert block.skip_topk is False
            assert block.self_attn.indexer is not None

    def test_indexer_types_assigns_full_and_shared(self, config, backend_config):
        config.indexer_types = ["full", "shared", "full", "shared"]
        expected_skip = [False, True, False, True]
        for layer_idx, skip in enumerate(expected_skip):
            block = Block(layer_idx, config, _make_moe_config(config), backend_config)
            assert block.skip_topk is skip
            assert (block.self_attn.indexer is None) is skip

    def test_shared_mla_requires_prev_topk(self, config, backend_config, device):
        from nemo_automodel.components.models.glm_moe_dsa.layers import GlmMoeDsaMLA

        mla = GlmMoeDsaMLA(config, backend_config, skip_topk=True).to(device)
        assert mla.indexer is None

        x = torch.randn(1, 3, config.hidden_size, device=device).to(torch.bfloat16)
        freqs_cis = torch.randn(1, 3, config.qk_rope_head_dim // 2, device=device)
        with pytest.raises(ValueError, match="Shared DSA layers"):
            mla(x, freqs_cis=freqs_cis, return_topk_indices=True)

    def test_model_threads_topk_indices_across_layers(self, config, backend_config):
        config.indexer_types = ["full", "shared", "full", "shared"]
        model = GlmMoeDsaModel(config, backend=backend_config)
        batch, seq_len = 1, 4
        input_ids = torch.randint(0, config.vocab_size, (batch, seq_len))

        seen_prev = []

        def fake_forward(self, x, *, freqs_cis, attention_mask=None, padding_mask=None, prev_topk_indices=None, **kw):
            seen_prev.append(prev_topk_indices)
            # Return a per-layer sentinel selection so the threading is observable.
            return x, f"topk-{self.layer_idx}"

        with patch.object(Block, "forward", new=fake_forward):
            model(input_ids)

        # Layer 0 starts from None; each later layer receives the previous layer's returned selection.
        assert seen_prev == [None, "topk-0", "topk-1", "topk-2"]

    def test_model_does_not_thread_topk_without_shared_layers(self, config, backend_config):
        model = GlmMoeDsaModel(config, backend=backend_config)
        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        seen_prev = []

        def fake_forward(self, x, *, freqs_cis, attention_mask=None, padding_mask=None, prev_topk_indices=None, **kw):
            seen_prev.append(prev_topk_indices)
            return x, f"topk-{self.layer_idx}"

        with patch.object(Block, "forward", new=fake_forward):
            _hidden, out_topk = model(input_ids)

        assert seen_prev == [None] * config.num_hidden_layers
        assert out_topk is None

    def test_model_forward_seeds_and_returns_topk(self, config, backend_config):
        # GlmMoeDsaModel.forward must seed the loop from prev_topk_indices (PP carry-in) and
        # return the running selection (PP carry-out).
        config.indexer_types = ["shared", "shared", "shared", "shared"]
        model = GlmMoeDsaModel(config, backend=backend_config)
        seen_prev = []

        def fake_forward(self, x, *, freqs_cis, attention_mask=None, padding_mask=None, prev_topk_indices=None, **kw):
            seen_prev.append(prev_topk_indices)
            return x, prev_topk_indices  # pass the carried selection straight through

        input_ids = torch.randint(0, config.vocab_size, (1, 4))
        with patch.object(Block, "forward", new=fake_forward):
            hidden, out_topk = model(input_ids, prev_topk_indices="carry-in")

        assert seen_prev[0] == "carry-in"  # first (shared) layer received the carried selection
        assert out_topk == "carry-in"  # and it is returned for the next stage

    def test_get_pipeline_stage_metas_threads_topk(self, config, backend_config):
        config.indexer_types = ["full", "shared", "full", "shared"]
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        mbs, seq_len = 2, 16
        topk = min(config.index_topk, seq_len)

        # First stage: input_ids in; (hidden, topk) out (non-last, since the full model here owns
        # both embed and lm_head, lm_head-present means last — so emulate first+non-last by dropping lm_head).
        first_in, first_out = model.get_pipeline_stage_metas(
            is_first=True, microbatch_size=mbs, seq_len=seq_len, dtype=torch.bfloat16
        )
        assert len(first_in) == 1 and first_in[0].shape == (mbs, seq_len)  # input_ids
        # last-stage outputs (this full model owns lm_head): logits only
        assert len(first_out) == 1 and first_out[0].shape == (mbs, seq_len, config.vocab_size)

        # Emulate a middle stage: no embed_tokens, no lm_head -> hidden+topk in and out.
        model.lm_head = None
        mid_in, mid_out = model.get_pipeline_stage_metas(
            is_first=False, microbatch_size=mbs, seq_len=seq_len, dtype=torch.bfloat16
        )
        # Top-k carry crosses the pipeline boundary as float32 (recv buffers must be grad-capable);
        # forward() casts it back to int64 on receipt.
        assert len(mid_in) == 2
        assert mid_in[0].shape == (mbs, seq_len, config.hidden_size)
        assert mid_in[1].shape == (mbs, seq_len, topk) and mid_in[1].dtype == torch.float32
        assert len(mid_out) == 2
        assert mid_out[0].shape == (mbs, seq_len, config.hidden_size)
        assert mid_out[1].shape == (mbs, seq_len, topk) and mid_out[1].dtype == torch.float32

    def test_get_pipeline_stage_metas_omit_topk_without_shared_layers(self, config, backend_config):
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        model.lm_head = None

        inputs_meta, outputs_meta = model.get_pipeline_stage_metas(
            is_first=False, microbatch_size=2, seq_len=16, dtype=torch.bfloat16
        )

        assert len(inputs_meta) == 1
        assert inputs_meta[0].shape == (2, 16, config.hidden_size)
        assert len(outputs_meta) == 1
        assert outputs_meta[0].shape == (2, 16, config.hidden_size)

    def test_pp_stage_topk_carry_dtype_roundtrip(self, config, backend_config):
        # A non-first/non-last PP stage receives a float32 carry, casts it to int64 before the
        # inner model, and emits the running selection back as float32.
        config.indexer_types = ["full", "shared", "full", "shared"]
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        model.model.embed_tokens = None  # not first stage
        model.lm_head = None  # not last stage

        captured = {}

        def fake_model_forward(input_ids, *, prev_topk_indices=None, **kw):
            captured["prev_dtype"] = None if prev_topk_indices is None else prev_topk_indices.dtype
            hidden = torch.zeros(1, 4, config.hidden_size)
            topk = torch.zeros(1, 4, 8, dtype=torch.int64)
            return hidden, topk

        with patch.object(model.model, "forward", new=fake_model_forward):
            carry_in = torch.zeros(1, 4, 8, dtype=torch.float32)
            out = model(torch.zeros(1, 4, config.hidden_size), carry_in)

        assert captured["prev_dtype"] == torch.int64  # carry-in cast float32 -> int64 before model
        assert isinstance(out, tuple) and len(out) == 2
        assert out[1].dtype == torch.float32  # carry-out emitted as float32

    def test_pp_stage_returns_only_hidden_without_shared_layers(self, config, backend_config):
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        model.model.embed_tokens = None
        model.lm_head = None
        hidden = torch.zeros(1, 4, config.hidden_size)

        with patch.object(model.model, "forward", return_value=(hidden, None)):
            out = model(hidden)

        assert out is hidden


class TestPipelineHiddenStateOutput:
    """Linear CE losses (chunked/fused) consume the last stage's hidden states instead of logits."""

    def test_supported_flag_is_declared_and_off_by_default(self, config, backend_config):
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        assert model._pp_return_hidden_states_supported is True
        assert model._pp_return_hidden_states is False

    def test_last_stage_hidden_output_preserves_logits_and_gradients(self, config, backend_config):
        torch.manual_seed(7)
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)
        model.model.embed_tokens = None  # last (non-first) pipeline stage: hidden in, lm_head owned
        model.train()
        seq_len = 8
        inputs = torch.randn(1, seq_len, config.hidden_size, requires_grad=True)
        upstream = torch.randn(1, seq_len, config.vocab_size)

        # Negative control: without the flag the stage still emits full logits.
        reference_logits = model(inputs)
        assert reference_logits.shape == (1, seq_len, config.vocab_size)
        reference_logits.backward(upstream)
        expected_input_grad = inputs.grad.clone()
        expected_param_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        inputs.grad = None

        model._pp_return_hidden_states = True
        hidden = model(inputs)
        assert hidden.shape == (1, seq_len, config.hidden_size)
        _, outputs_meta = model.get_pipeline_stage_metas(
            is_first=False, microbatch_size=1, seq_len=seq_len, dtype=torch.float32
        )
        assert len(outputs_meta) == 1 and outputs_meta[0].shape == hidden.shape

        # The loss owns the projection: applying lm_head outside the stage reproduces the logits path.
        actual_logits = torch.nn.functional.linear(hidden, model.lm_head.weight)
        torch.testing.assert_close(actual_logits, reference_logits, rtol=0, atol=0)
        actual_logits.backward(upstream)
        torch.testing.assert_close(inputs.grad, expected_input_grad, rtol=0, atol=0)
        for name, parameter in model.named_parameters():
            if name in expected_param_grads:
                torch.testing.assert_close(parameter.grad, expected_param_grads[name], rtol=0, atol=0)

    def test_last_stage_hidden_output_keeps_indexshare_carry_link(self, config, backend_config):
        config.indexer_types = ["full", "shared", "full", "shared"]
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        model.model.embed_tokens = None
        model._pp_return_hidden_states = True
        hidden = torch.randn(1, 4, config.hidden_size, requires_grad=True)
        carry_in = torch.zeros(1, 4, config.index_topk, dtype=torch.float32, requires_grad=True)

        with patch.object(model.model, "forward", return_value=(hidden, torch.zeros(1, 4, 8, dtype=torch.int64))):
            out = model(torch.zeros(1, 4, config.hidden_size), carry_in)

        assert not isinstance(out, tuple)
        assert out.shape == (1, 4, config.hidden_size)
        torch.testing.assert_close(out, hidden, rtol=0, atol=0)  # the zero-weight carry link leaves values unchanged
        out.sum().backward()
        assert carry_in.grad is not None  # pipeline backward needs a defined gradient for the float32 carry
        # ...and a dense one: an expanded (stride-0) zero gradient would become the pipeline's receive-buffer
        # layout and be rejected as non-contiguous by the P2P backend.
        assert carry_in.grad.is_contiguous()
        torch.testing.assert_close(carry_in.grad, torch.zeros_like(carry_in), rtol=0, atol=0)

    def test_thd_last_stage_restores_batch_dim_for_hidden_output(self, config, backend_config):
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        model.model.embed_tokens = None
        model._pp_return_hidden_states = True
        seq_len = 5
        thd_hidden = torch.randn(seq_len, config.hidden_size).to(torch.bfloat16)  # 2D THD layout

        with (
            patch("nemo_automodel.components.models.glm_moe_dsa.model.squeeze_input_for_thd") as mock_squeeze,
            patch.object(model.model, "forward", return_value=(thd_hidden, None)),
        ):
            mock_squeeze.return_value = (thd_hidden, None, None, {"qkv_format": "thd"})
            out = model(thd_hidden.unsqueeze(0), qkv_format="thd")

        # Same [1, T, *] layout the logits path produces, so the pipeline loss sees labels-shaped tokens.
        assert out.shape == (1, seq_len, config.hidden_size)
        torch.testing.assert_close(out[0], thd_hidden, rtol=0, atol=0)

    def test_thd_metas_declare_batch_restored_hidden_output(self, config, backend_config):
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        model.backend.attn = "tilelang"  # optimized THD: 2D inter-stage hidden, batch-restored last-stage output
        seq_len = 16

        model._pp_return_hidden_states = False
        _, logits_meta = model.get_pipeline_stage_metas(
            is_first=False, microbatch_size=1, seq_len=seq_len, dtype=torch.bfloat16
        )
        model._pp_return_hidden_states = True
        inputs_meta, hidden_meta = model.get_pipeline_stage_metas(
            is_first=False, microbatch_size=1, seq_len=seq_len, dtype=torch.bfloat16
        )

        assert inputs_meta[0].shape == (seq_len, config.hidden_size)  # upstream hidden stays 2D THD
        assert logits_meta[0].shape == (1, seq_len, config.vocab_size)
        assert len(hidden_meta) == 1 and hidden_meta[0].shape == (1, seq_len, config.hidden_size)
        assert hidden_meta[0].dtype == torch.bfloat16


class TestUpdateMoeGateBias:
    def test_updates_every_local_moe_gate_via_outer_model(self, config, backend_config):
        """Outer hook delegates to the inner model and updates each sparse layer's gate once."""
        model = GlmMoeDsaForCausalLM(config, backend=backend_config)
        moe_layers = [layer for layer in model.model.layers.values() if isinstance(layer.mlp, MoE)]
        assert len(moe_layers) == 2  # config has 2 sparse + 2 dense layers

        mocks = [patch.object(layer.mlp.gate, "update_bias").start() for layer in moe_layers]
        try:
            model.update_moe_gate_bias()
        finally:
            patch.stopall()
        for mock in mocks:
            mock.assert_called_once_with()

    @pytest.mark.parametrize("kwargs", [{"moe_overrides": {"gate_bias_update_factor": 0.0}}, {}])
    def test_no_update_when_bias_update_disabled(self, config, backend_config, kwargs):
        """factor=0 overrides and FakeBalancedGate (factor 0.0) must not call update_bias."""
        if not kwargs:
            backend_config.fake_balanced_gate = True
        model = GlmMoeDsaForCausalLM(config, backend=backend_config, **kwargs)
        for layer in model.model.layers.values():
            if isinstance(layer.mlp, MoE):
                assert layer.mlp.gate.bias_update_factor == 0.0
                with patch.object(layer.mlp.gate, "update_bias") as mock:
                    model.update_moe_gate_bias()
                    mock.assert_not_called()
