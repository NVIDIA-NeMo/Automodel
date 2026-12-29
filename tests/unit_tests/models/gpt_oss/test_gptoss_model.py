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

from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.gpt_oss.model import Block, GptOssForCausalLM, GptOssModel
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import MoE
from tests.unit_tests.models.passthrough_layers import run_with_passthrough_layers


@pytest.fixture
def device():
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


@pytest.fixture
def gpt_config():
    return GptOssConfig(
        vocab_size=1000,
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        num_hidden_layers=2,
        intermediate_size=256,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        sliding_window=None,
        layer_types=["full_attention", "sliding_attention"],
        num_local_experts=8,
        num_experts_per_tok=2,
        router_aux_loss_coef=0.01,
        rope_scaling={
            "rope_type": "yarn",
            "factor": 32.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "truncate": False,
            "original_max_position_embeddings": 4096,
        },
        torch_dtype=torch.bfloat16,
    )


@pytest.fixture
def moe_config():
    return MoEConfig(
        dim=128,
        inter_dim=256,
        moe_inter_dim=256,
        n_routed_experts=8,
        n_shared_experts=0,
        n_activated_experts=2,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=0,
        score_func="softmax",
        route_scale=1.0,
        aux_loss_coeff=0.01,
        norm_topk_prob=False,
        expert_bias=True,
        router_bias=True,
        expert_activation="quick_geglu",
        activation_alpha=1.702,
        activation_limit=7.0,
    )


@pytest.fixture
def backend_config():
    return BackendConfig(
        linear="torch",
        attn="flex",
        rms_norm="torch",
        experts="torch",
        dispatcher="torch",
        fake_balanced_gate=False,
        enable_hf_state_dict_adapter=False,
        rope_fusion=False,
    )


class TestBlock:
    """Test Block (transformer layer) module."""

    def test_block_init(self, gpt_config, moe_config, backend_config):
        """Test Block initialization."""
        layer_idx = 0
        block = Block(layer_idx, gpt_config, moe_config, backend_config)

        assert hasattr(block, "self_attn")
        assert hasattr(block, "mlp")
        assert hasattr(block, "input_layernorm")
        assert hasattr(block, "post_attention_layernorm")
        assert isinstance(block.mlp, MoE)

    def test_block_init_sliding_attention(self, gpt_config, moe_config, backend_config):
        """Test Block initialization with sliding attention."""
        layer_idx = 1  # This should use sliding attention based on layer_types
        block = Block(layer_idx, gpt_config, moe_config, backend_config)

        # Verify sliding window is set correctly in attention
        assert block.self_attn.sliding_window == gpt_config.sliding_window

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_forward_shape_preservation(self, gpt_config, moe_config, backend_config, device):
        """Test that Block forward preserves input shape."""
        block = Block(0, gpt_config, moe_config, backend_config)
        block = block.to(device)

        batch_size, seq_len = 2, 8
        x = torch.randn(batch_size, seq_len, gpt_config.hidden_size, dtype=torch.bfloat16, device=device)
        freqs_cis = torch.randn(batch_size, seq_len, gpt_config.head_dim, dtype=torch.bfloat16, device=device)

        with (
            patch.object(block.self_attn.attn_module, "__call__") as mock_attn,
            patch.object(block.mlp, "forward") as mock_mlp,
        ):
            # Mock attention output
            mock_attn.return_value = torch.randn(
                batch_size,
                gpt_config.num_attention_heads,
                seq_len,
                gpt_config.head_dim,
                dtype=torch.bfloat16,
                device=device,
            )
            # Mock MLP output (return just tensor, not tuple)
            mock_mlp.return_value = torch.randn(
                batch_size, seq_len, gpt_config.hidden_size, dtype=torch.bfloat16, device=device
            )

            output = block(x, freqs_cis=freqs_cis)

            assert output.shape == x.shape
            assert output.device == device

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_forward_with_attention_mask(self, gpt_config, moe_config, backend_config, device):
        """Test Block forward with attention mask."""
        block = Block(0, gpt_config, moe_config, backend_config)
        block = block.to(device)

        batch_size, seq_len = 2, 8
        x = torch.randn(batch_size, seq_len, gpt_config.hidden_size, dtype=torch.bfloat16, device=device)
        freqs_cis = torch.randn(batch_size, seq_len, gpt_config.head_dim, dtype=torch.bfloat16, device=device)
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long, device=device)
        attention_mask[:, -2:] = 0  # Mask last 2 tokens

        with (
            patch.object(block.self_attn.attn_module, "__call__") as mock_attn,
            patch.object(block.mlp, "forward") as mock_mlp,
        ):
            mock_attn.return_value = torch.randn(
                batch_size,
                gpt_config.num_attention_heads,
                seq_len,
                gpt_config.head_dim,
                dtype=torch.bfloat16,
                device=device,
            )
            mock_mlp.return_value = torch.randn(
                batch_size, seq_len, gpt_config.hidden_size, dtype=torch.bfloat16, device=device
            )

            block(x, freqs_cis=freqs_cis, attention_mask=attention_mask)

            # Verify that MLP received the correct padding mask
            mock_mlp.assert_called_once()
            args, kwargs = mock_mlp.call_args
            # Check if padding_mask is in call args (could be positional or keyword)
            if len(args) > 1:
                padding_mask = args[1]
            else:
                padding_mask = kwargs.get("padding_mask")
            assert padding_mask is not None

    def test_init_weights(self, gpt_config, moe_config, backend_config, device):
        """Test Block weight initialization."""
        block = Block(0, gpt_config, moe_config, backend_config)

        with (
            patch.object(block.input_layernorm, "reset_parameters") as mock_input_norm,
            patch.object(block.post_attention_layernorm, "reset_parameters") as mock_post_norm,
            patch.object(block.self_attn, "init_weights") as mock_attn_init,
            patch.object(block.mlp, "init_weights") as mock_mlp_init,
        ):
            block.init_weights(device)

            mock_input_norm.assert_called_once()
            mock_post_norm.assert_called_once()
            mock_attn_init.assert_called_once_with(device)
            mock_mlp_init.assert_called_once_with(device)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestGptOssModel:
    """Test GptOssModel."""

    def test_gpt_oss_model_init(self, gpt_config, backend_config):
        """Test GptOssModel initialization."""
        model = GptOssModel(gpt_config, backend_config)

        assert model.config == gpt_config
        assert model.backend == backend_config
        assert hasattr(model, "embed_tokens")
        assert hasattr(model, "layers")
        assert hasattr(model, "norm")
        assert hasattr(model, "rotary_emb")
        assert len(model.layers) == gpt_config.num_hidden_layers

    def test_gpt_oss_model_init_with_custom_moe_config(self, gpt_config, moe_config, backend_config):
        """Test GptOssModel initialization with custom MoE config."""
        model = GptOssModel(gpt_config, backend_config, moe_config=moe_config)

        assert model.moe_config == moe_config

    def test_embedding_dimensions(self, gpt_config, backend_config):
        """Test embedding layer dimensions."""
        model = GptOssModel(gpt_config, backend_config)

        assert model.embed_tokens.num_embeddings == gpt_config.vocab_size
        assert model.embed_tokens.embedding_dim == gpt_config.hidden_size

    def test_rotary_embedding_configuration(self, gpt_config, backend_config):
        """Test rotary embedding configuration."""
        model = GptOssModel(gpt_config, backend_config)

        assert model.rotary_emb.head_dim == gpt_config.head_dim
        # The initial_context_length comes from rope_scaling config, which defaults to max_seq_len
        # But rope_scaling might use different values, so let's check the actual rope_scaling used
        rope_scaling = getattr(gpt_config, "rope_scaling", None) or {
            "original_max_position_embeddings": model.max_seq_len,
        }
        expected_initial_length = rope_scaling["original_max_position_embeddings"]
        assert model.rotary_emb.initial_context_length == expected_initial_length

    def test_forward_shape_correctness(self, gpt_config, backend_config, device):
        """Test forward pass output shape."""
        model = GptOssModel(gpt_config, backend_config)
        model = model.to(device)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, gpt_config.vocab_size, (batch_size, seq_len), dtype=torch.long, device=device)

        with patch.object(model.rotary_emb, "_compute_concentration_and_inv_freq") as mock_rope:
            # Mock rotary embedding computation
            mock_rope.return_value = (1.0, torch.randn(16, dtype=torch.bfloat16, device=device))

            # Mock each layer's forward pass
            for layer in model.layers.values():
                with patch.object(layer, "forward") as mock_layer:
                    mock_layer.return_value = torch.randn(
                        batch_size, seq_len, gpt_config.hidden_size, dtype=torch.bfloat16, device=device
                    )

            output = model(input_ids)

            assert output.shape == (batch_size, seq_len, gpt_config.hidden_size)
            assert output.device == device

    def test_forward_with_position_ids(self, gpt_config, backend_config, device):
        """Test forward pass with custom position IDs."""
        model = GptOssModel(gpt_config, backend_config)
        model = model.to(device)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, gpt_config.vocab_size, (batch_size, seq_len), dtype=torch.long, device=device)
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)

        with patch.object(model.rotary_emb, "_compute_concentration_and_inv_freq") as mock_rope:
            mock_rope.return_value = (1.0, torch.randn(16, device=device))

            for layer in model.layers.values():
                with patch.object(layer, "forward") as mock_layer:
                    mock_layer.return_value = torch.randn(
                        batch_size, seq_len, gpt_config.hidden_size, dtype=torch.bfloat16, device=device
                    )

            output = model(input_ids, position_ids=position_ids)

            assert output.shape == (batch_size, seq_len, gpt_config.hidden_size)

    def test_forward_with_padding_mask(self, gpt_config, backend_config, device):
        """Test forward pass with padding mask."""
        model = GptOssModel(gpt_config, backend_config)
        model = model.to(device)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, gpt_config.vocab_size, (batch_size, seq_len), dtype=torch.long, device=device)
        padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
        padding_mask[:, -2:] = True  # Mask last 2 tokens

        with patch.object(model.rotary_emb, "_compute_concentration_and_inv_freq") as mock_rope:
            mock_rope.return_value = (1.0, torch.randn(16, device=device))

            for layer in model.layers.values():
                with patch.object(layer, "forward") as mock_layer:
                    mock_layer.return_value = torch.randn(
                        batch_size, seq_len, gpt_config.hidden_size, dtype=torch.bfloat16, device=device
                    )

            output = model(input_ids, padding_mask=padding_mask)

            assert output.shape == (batch_size, seq_len, gpt_config.hidden_size)

    def test_init_weights(self, gpt_config, backend_config, device):
        """Test model weight initialization."""
        model = GptOssModel(gpt_config, backend_config)

        original_embed_weight = model.embed_tokens.weight.clone()

        with patch.object(model.norm, "reset_parameters") as mock_norm:
            for layer in model.layers.values():
                with patch.object(layer, "init_weights"):
                    pass

            model.init_weights(device)

            mock_norm.assert_called_once()
            # Verify embeddings changed
            assert not torch.equal(model.embed_tokens.weight, original_embed_weight)
            # Verify device was set on rotary embedding
            assert model.rotary_emb.device == device


def _gpt_oss_gates(backend_config, **kwargs):
    config = GptOssConfig(num_hidden_layers=24, num_local_experts=32, num_experts_per_tok=4)
    # The rotary embedding records a CUDA device even for meta initialization.
    with torch.device("meta"), patch("torch.cuda.current_device", return_value=0):
        model = GptOssForCausalLM.from_config(config, backend=backend_config, **kwargs)
    return [layer.mlp.gate for layer in model.model.layers.values()]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "reference,precision,fp32_output,selected_dtype,aux_dtype",
    [
        (False, None, False, torch.float32, torch.float32),
        (True, None, False, torch.bfloat16, torch.float32),
        (True, torch.float32, False, torch.float32, torch.float32),
        (True, torch.bfloat16, False, torch.bfloat16, torch.bfloat16),
        (True, None, True, torch.float32, torch.float32),
    ],
)
def test_selected_softmax_precision(backend_config, reference, precision, fp32_output, selected_dtype, aux_dtype):
    """Check GPT-OSS-20B routing dtypes without allocating the checkpoint."""
    backend_config.gate_precision = precision
    gates = _gpt_oss_gates(
        backend_config,
        hf_reference_selected_softmax=reference,
        moe_overrides={"router_weights_fp32": fp32_output},
    )
    scores = torch.empty((1, 32), dtype=precision or torch.bfloat16, device="meta")
    for gate in gates:
        weights, _, aux_scores = gate._route_scores(scores)
        assert weights.dtype == selected_dtype
        assert aux_scores.dtype == aux_dtype


@pytest.mark.cpu_only
def test_selected_softmax_fake_gate(backend_config):
    from nemo_automodel.components.moe.layers import FakeBalancedGate

    backend_config.fake_balanced_gate = True
    gates = _gpt_oss_gates(backend_config, hf_reference_selected_softmax=True)
    assert len(gates) == 24
    assert all(type(gate) is FakeBalancedGate for gate in gates)


@pytest.mark.cpu_only
def test_selected_softmax_backward(backend_config):
    """Match HF's BF16 pullback even when both scoring paths dispatch identical weights."""
    # openai/gpt-oss-20b@6cee5e81, HellaSwag train[4], layer 22, token 7.
    # CPU projection of the recorded hidden state. The incoming gradient is from an L4 training step.
    logits = (
        torch.tensor(
            [
                [0.867188, 0.041504, -0.390625, -1.257812, 1.117188, -0.494141, -0.402344, -0.158203],
                [0.902344, -0.237305, -0.412109, 0.081543, -0.149414, -0.324219, -0.257812, -0.871094],
                [-0.558594, -0.40625, -0.683594, -0.206055, 0.144531, 0.109863, -1.570312, 0.231445],
                [-0.147461, 1.210938, -0.984375, 0.298828, -0.308594, -0.125977, -0.351562, 0.095703],
            ],
            dtype=torch.bfloat16,
        )
        .reshape(1, 32)
        .requires_grad_()
    )
    request = torch.tensor([[-0.00714111, -0.00216675, -0.00476074, -0.00357056]], dtype=torch.bfloat16)
    # Use the recorded expert order and the HF GPT-OSS selected-logit dtype.
    ids = torch.tensor([[25, 4, 8, 0]])
    expected = logits.gather(1, ids).softmax(dim=-1)
    default = _gpt_oss_gates(backend_config)[22]
    reference = _gpt_oss_gates(backend_config, hf_reference_selected_softmax=True)[22]
    wide, default_ids, default_aux = default._route_scores(logits)
    weights, indices, aux = reference._route_scores(logits)
    assert torch.equal(indices, ids) and torch.equal(default_ids, ids)
    assert torch.equal(weights, expected) and torch.equal(wide.bfloat16(), expected)
    assert torch.equal(aux, default_aux)
    assert torch.equal(aux, logits.softmax(dim=-1, dtype=torch.float32))
    (expected_grad,) = torch.autograd.grad(expected, logits, request)
    (grad,) = torch.autograd.grad(weights, logits, request)
    (wide_grad,) = torch.autograd.grad(wide.bfloat16(), logits, request)
    assert torch.equal(grad, expected_grad)
    # Check the default contract independently of whether these kernels round differently on this CPU.
    expected_wide = logits.gather(1, ids).softmax(dim=-1, dtype=torch.float32)
    (expected_wide_grad,) = torch.autograd.grad(expected_wide.bfloat16(), logits, request)
    assert torch.equal(wide_grad, expected_wide_grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestGptOssForCausalLM:
    """Test GptOssForCausalLM."""

    def test_from_config_with_string(self, gpt_config, backend_config):
        """Test from_config class method with string path."""
        with patch(
            "transformers.models.gpt_oss.configuration_gpt_oss.GptOssConfig.from_pretrained"
        ) as mock_from_pretrained:
            mock_from_pretrained.return_value = gpt_config

            with pytest.raises(AttributeError):
                GptOssForCausalLM.from_config("test-model", backend=backend_config)

    def test_from_config_with_config_object(self, gpt_config, backend_config):
        """Test from_config class method with config object."""
        model = GptOssForCausalLM.from_config(gpt_config, backend=backend_config)

        assert isinstance(model, GptOssForCausalLM)
        assert model.config == gpt_config

    def test_gpt_oss_for_causal_lm_init(self, gpt_config, backend_config):
        """Test GptOssForCausalLM initialization."""
        model = GptOssForCausalLM(gpt_config, backend=backend_config)

        assert model.config == gpt_config
        assert model.backend == backend_config
        assert hasattr(model, "model")
        assert hasattr(model, "lm_head")
        assert isinstance(model.model, GptOssModel)

    def test_lm_head_dimensions(self, gpt_config, backend_config):
        """Test language modeling head dimensions."""
        model = GptOssForCausalLM(gpt_config, backend=backend_config)

        assert model.lm_head.in_features == gpt_config.hidden_size
        assert model.lm_head.out_features == gpt_config.vocab_size
        assert not hasattr(model.lm_head, "bias") or model.lm_head.bias is None

    def test_forward_output_shape(self, gpt_config, backend_config, device):
        """Test forward pass output shape."""
        model = GptOssForCausalLM(gpt_config, backend=backend_config)
        model = model.to(device)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, gpt_config.vocab_size, (batch_size, seq_len), dtype=torch.long, device=device)

        with patch.object(model.model, "forward") as mock_model:
            mock_model.return_value = torch.randn(
                batch_size, seq_len, gpt_config.hidden_size, dtype=torch.bfloat16, device=device
            )

            output = model(input_ids).logits

            assert output.shape == (batch_size, seq_len, gpt_config.vocab_size)
            assert output.device == device

    def test_forward_thd_unsqueeze(self, gpt_config, backend_config, device):
        """THD input [1, T]: the decoder's layers see [T, H], and logits and hidden states keep the [1, T] batch."""
        model = GptOssForCausalLM(gpt_config, backend=backend_config)
        model = model.to(device)

        total_tokens = 16
        # THD inputs arrive as [1, total_tokens] from the PP schedule
        input_ids = torch.randint(0, gpt_config.vocab_size, (1, total_tokens), dtype=torch.long, device=device)
        position_ids = torch.arange(total_tokens, device=device).unsqueeze(0)
        cu_seqlens = torch.tensor([[0, 8, 16]], dtype=torch.int32, device=device)

        output, layer_inputs = run_with_passthrough_layers(
            model,
            input_ids,
            position_ids=position_ids,
            qkv_format="thd",
            cu_seqlens=cu_seqlens,
            output_hidden_states=True,
        )

        assert layer_inputs and all(shape == (total_tokens, gpt_config.hidden_size) for shape in layer_inputs)
        assert output.logits.shape == (1, total_tokens, gpt_config.vocab_size)
        assert output.hidden_states.shape == (1, total_tokens, gpt_config.hidden_size)

    def test_forward_non_thd_no_unsqueeze(self, gpt_config, backend_config, device):
        """Test that non-THD forward does not add extra dimensions."""
        model = GptOssForCausalLM(gpt_config, backend=backend_config)
        model = model.to(device)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, gpt_config.vocab_size, (batch_size, seq_len), dtype=torch.long, device=device)

        with patch.object(model.model, "forward") as mock_model:
            mock_model.return_value = torch.randn(
                batch_size, seq_len, gpt_config.hidden_size, dtype=torch.bfloat16, device=device
            )

            output = model(input_ids).logits

            # Standard 3D output [B, S, V] without unsqueeze
            assert output.ndim == 3
            assert output.shape == (batch_size, seq_len, gpt_config.vocab_size)

    def test_forward_infers_thd_from_cu_seqlens(self, gpt_config, backend_config, device):
        """Packed THD metadata should be enough to select the THD model path."""
        model = GptOssForCausalLM(gpt_config, backend=backend_config)
        model = model.to(device)

        total_tokens = 16
        input_ids = torch.randint(0, gpt_config.vocab_size, (1, total_tokens), dtype=torch.long, device=device)
        position_ids = torch.arange(total_tokens, device=device).unsqueeze(0)
        attention_mask = torch.ones(1, total_tokens, dtype=torch.bool, device=device)
        cu_seqlens = torch.tensor([[0, 8, 16]], dtype=torch.int32, device=device)

        with ExitStack() as stack:
            layer_forwards = [
                stack.enter_context(patch.object(layer, "forward", side_effect=lambda hidden, **kwargs: hidden))
                for layer in model.model.layers.values()
            ]
            output = model(
                input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                cu_seqlens=cu_seqlens,
                output_hidden_states=True,
            )

        # The decoder selects THD from the offsets: its layers see packed [T, H] states and THD kwargs.
        layer_args, layer_kwargs = layer_forwards[0].call_args
        assert layer_args[0].shape == (total_tokens, gpt_config.hidden_size)
        assert layer_kwargs["attention_mask"] is None
        assert layer_kwargs["qkv_format"] == "thd"
        assert torch.equal(layer_kwargs["cu_seqlens"], torch.tensor([0, 8, 16], dtype=torch.int32, device=device))
        assert output.logits.shape == (1, total_tokens, gpt_config.vocab_size)
        assert output.hidden_states.shape == (1, total_tokens, gpt_config.hidden_size)

    def test_initialize_weights(self, gpt_config, backend_config, device):
        """Test weight initialization."""
        model = GptOssForCausalLM(gpt_config, backend=backend_config)

        original_lm_head_weight = model.lm_head.weight.clone()

        with patch.object(model.model, "init_weights") as mock_model_init:
            model.initialize_weights(device, dtype=torch.float32)

            mock_model_init.assert_called_once_with(buffer_device=device)
            # Verify LM head weights changed
            assert not torch.equal(model.lm_head.weight, original_lm_head_weight)
            # Verify model was moved to correct dtype
            assert model.lm_head.weight.dtype == torch.float32

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_initialize_weights_gpu_specific(self, gpt_config, backend_config):
        """Test GPU-specific weight initialization."""
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        model = GptOssForCausalLM(gpt_config, backend=backend_config)

        with patch.object(model.model, "init_weights") as mock_model_init:
            model.initialize_weights(device, dtype=torch.bfloat16)

            mock_model_init.assert_called_once_with(buffer_device=device)
            # After initialization, move model to GPU and verify dtype
            model = model.to(device)
            assert model.lm_head.weight.device == device
            assert model.lm_head.weight.dtype == torch.bfloat16
            # Verify rotary embedding device is set correctly
            assert model.model.rotary_emb.device == device

    def test_state_dict_adapter_creation(self, gpt_config, backend_config):
        """Test state dict adapter creation when enabled."""
        backend_config.enable_hf_state_dict_adapter = True
        model = GptOssForCausalLM(gpt_config, backend=backend_config)

        assert hasattr(model, "state_dict_adapter")

    def test_forward_kwargs_passing(self, gpt_config, backend_config, device):
        """Test that forward passes kwargs correctly to underlying model."""
        model = GptOssForCausalLM(gpt_config, backend=backend_config)
        model = model.to(device)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, gpt_config.vocab_size, (batch_size, seq_len), dtype=torch.long, device=device)
        attention_mask = torch.ones(batch_size, seq_len, device=device)

        with patch.object(model.model, "forward") as mock_model:
            mock_model.return_value = torch.randn(
                batch_size, seq_len, gpt_config.hidden_size, dtype=torch.bfloat16, device=device
            )

            model(input_ids, attention_mask=attention_mask, custom_kwarg="test")

            # Verify model.forward was called with all arguments
            mock_model.assert_called_once()
            args, kwargs = mock_model.call_args
            assert "attention_mask" in kwargs
            assert "custom_kwarg" in kwargs
            assert kwargs["custom_kwarg"] == "test"

    def test_from_pretrained_classmethod(self, gpt_config, backend_config):
        """Ensure classmethod from_pretrained builds config then delegates to from_config."""
        with patch(
            "transformers.models.gpt_oss.configuration_gpt_oss.GptOssConfig.from_pretrained"
        ) as mock_from_pretrained:
            mock_from_pretrained.return_value = gpt_config

            with patch.object(
                GptOssForCausalLM, "from_config", wraps=GptOssForCausalLM.from_config
            ) as mock_from_config:
                model = GptOssForCausalLM.from_pretrained("some/model")
                assert isinstance(model, GptOssForCausalLM)
                mock_from_pretrained.assert_called_once_with("some/model")
                # from_config should have been called with the returned config
                called_cfg = mock_from_config.call_args[0][0]
                assert called_cfg is gpt_config


class TestGptOssAttentionTHD:
    """Test THD format handling in GptOssAttention."""

    def test_3d_input_with_cu_seqlens_detected_as_thd(self, gpt_config, backend_config, device):
        """PP schedule produces [1, T, H] with cu_seqlens — attention must squeeze and not crash."""
        from nemo_automodel.components.models.gpt_oss.layers import GptOssAttention

        attn = GptOssAttention(gpt_config, backend=backend_config).to(device)
        total_tokens = 16
        hidden = gpt_config.hidden_size

        # 3D input from PP schedule: [1, T, H]
        x = torch.randn(1, total_tokens, hidden, dtype=torch.bfloat16, device=device)
        freqs_cis = torch.randn(1, total_tokens, gpt_config.head_dim, dtype=torch.bfloat16, device=device)
        cu_seqlens = torch.tensor([0, 8, 16], dtype=torch.int32, device=device)

        with patch.object(attn, "attn_func") as mock_attn:
            mock_attn.return_value = torch.randn(
                total_tokens,
                gpt_config.num_attention_heads,
                gpt_config.head_dim,
                dtype=torch.bfloat16,
                device=device,
            )
            output = attn(x, freqs_cis=freqs_cis, cu_seqlens=cu_seqlens)

            # Forward should succeed and attn_func should be called
            mock_attn.assert_called_once()
            # Output should be 2D [T, hidden] (THD flattened)
            assert output.ndim == 2
            assert output.shape[0] == total_tokens

    def test_2d_input_detected_as_thd(self, gpt_config, backend_config, device):
        """Native THD format: 2D [T, H] input should be detected without cu_seqlens."""
        from nemo_automodel.components.models.gpt_oss.layers import GptOssAttention

        attn = GptOssAttention(gpt_config, backend=backend_config).to(device)
        total_tokens = 16
        hidden = gpt_config.hidden_size

        x = torch.randn(total_tokens, hidden, dtype=torch.bfloat16, device=device)
        freqs_cis = torch.randn(1, total_tokens, gpt_config.head_dim, dtype=torch.bfloat16, device=device)

        with patch.object(attn, "attn_func") as mock_attn:
            mock_attn.return_value = torch.randn(
                total_tokens,
                gpt_config.num_attention_heads,
                gpt_config.head_dim,
                dtype=torch.bfloat16,
                device=device,
            )
            output = attn(x, freqs_cis=freqs_cis)
            mock_attn.assert_called_once()
            # Output should be 2D [T, hidden] (THD flattened)
            assert output.ndim == 2
            assert output.shape[0] == total_tokens

    def test_thd_metadata_clears_attention_mask_before_backend(self, gpt_config, backend_config, device):
        """THD cu_seqlens must take precedence over padding-mask style TE preprocessing."""
        import nemo_automodel.components.models.gpt_oss.layers as gpt_oss_layers
        from nemo_automodel.components.models.gpt_oss.layers import GptOssAttention

        attn = GptOssAttention(gpt_config, backend=backend_config).to(device)
        attn.backend.attn = "te"
        total_tokens = 16
        x = torch.randn(1, total_tokens, gpt_config.hidden_size, dtype=torch.bfloat16, device=device)
        freqs_cis = torch.randn(total_tokens, gpt_config.head_dim, dtype=torch.bfloat16, device=device)
        cu_seqlens = torch.tensor([0, 8, 16], dtype=torch.int32, device=device)
        attention_mask = torch.ones(1, total_tokens, dtype=torch.bool, device=device)
        captured = {}

        def fake_preprocess(q, k, v, attention_mask, attn_impl, **kwargs):
            captured["attention_mask"] = attention_mask
            captured["attn_impl"] = attn_impl
            captured["kwargs"] = dict(kwargs)
            return q, k, v, {}

        with (
            patch.object(gpt_oss_layers, "apply_rotary_emb_qk", side_effect=lambda q, k, *args, **kwargs: (q, k)),
            patch.object(gpt_oss_layers, "preprocess_args_and_kwargs_for_attn", side_effect=fake_preprocess),
            patch.object(attn, "attn_func") as mock_attn,
        ):
            mock_attn.return_value = torch.randn(
                total_tokens,
                gpt_config.num_attention_heads,
                gpt_config.head_dim,
                dtype=torch.bfloat16,
                device=device,
            )
            output = attn(
                x,
                freqs_cis=freqs_cis,
                attention_mask=attention_mask,
                cu_seqlens=cu_seqlens,
            )

        assert captured["attention_mask"] is None
        assert captured["kwargs"]["qkv_format"] == "thd"
        assert torch.equal(captured["kwargs"]["cu_seqlens"], cu_seqlens)
        assert output.shape == (total_tokens, gpt_config.hidden_size)


class TestRopeUtilsTHD:
    """Test position_ids_to_freqs_cis THD handling."""

    @staticmethod
    def _make_rotary_emb(gpt_config, device):
        from nemo_automodel.components.models.common import get_rope_config
        from nemo_automodel.components.models.gpt_oss.rope_utils import RotaryEmbedding

        rope_theta, rope_scaling, _ = get_rope_config(gpt_config)
        return RotaryEmbedding(
            head_dim=gpt_config.head_dim,
            base=rope_theta,
            dtype=torch.float32,
            initial_context_length=rope_scaling.get("original_max_position_embeddings", 4096),
            scaling_factor=rope_scaling.get("factor", 1.0),
            ntk_alpha=rope_scaling.get("beta_slow", 1.0),
            ntk_beta=rope_scaling.get("beta_fast", 32.0),
            device=device,
        )

    def test_thd_1d_position_ids_fused_rope(self, gpt_config, backend_config, device):
        """1D position_ids [T] with fused_rope should use shape[0] for seq_len."""
        from nemo_automodel.components.models.gpt_oss.rope_utils import position_ids_to_freqs_cis

        rotary_emb = self._make_rotary_emb(gpt_config, device)
        seq_len = 16
        position_ids = torch.arange(seq_len, device=device)

        result = position_ids_to_freqs_cis(
            rotary_emb,
            position_ids,
            qkv_format="thd",
            for_fused_rope=True,
            cp_size=1,
        )
        # Should produce valid freqs_cis without errors
        assert result.ndim >= 2

    def test_thd_2d_position_ids_fused_rope(self, gpt_config, backend_config, device):
        """2D position_ids [1, T] from PP schedule should use shape[-1] for seq_len."""
        from nemo_automodel.components.models.gpt_oss.rope_utils import position_ids_to_freqs_cis

        rotary_emb = self._make_rotary_emb(gpt_config, device)
        seq_len = 16
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0)

        result = position_ids_to_freqs_cis(
            rotary_emb,
            position_ids,
            qkv_format="thd",
            for_fused_rope=True,
            cp_size=1,
        )
        assert result.ndim >= 2

    def test_thd_1d_position_ids_no_fused_rope(self, gpt_config, backend_config, device):
        """1D position_ids [T] without fused_rope should unsqueeze to [1, T]."""
        from nemo_automodel.components.models.gpt_oss.rope_utils import position_ids_to_freqs_cis

        rotary_emb = self._make_rotary_emb(gpt_config, device)
        seq_len = 16
        position_ids = torch.arange(seq_len, device=device)

        result = position_ids_to_freqs_cis(
            rotary_emb,
            position_ids,
            qkv_format="thd",
            for_fused_rope=False,
            cp_size=1,
        )
        assert result.ndim >= 2

    def test_thd_2d_position_ids_no_fused_rope_no_double_unsqueeze(self, gpt_config, backend_config, device):
        """2D position_ids [1, T] without fused_rope should NOT be double-unsqueezed."""
        from nemo_automodel.components.models.gpt_oss.rope_utils import position_ids_to_freqs_cis

        rotary_emb = self._make_rotary_emb(gpt_config, device)
        seq_len = 16
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0)

        result = position_ids_to_freqs_cis(
            rotary_emb,
            position_ids,
            qkv_format="thd",
            for_fused_rope=False,
            cp_size=1,
        )
        # Should be valid without double-unsqueezing to [1, 1, T]
        assert result.ndim >= 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestGptOssModelTHD:
    """Test GptOssModel THD-specific behavior."""

    def test_1d_input_ids_generates_1d_position_ids(self, gpt_config, backend_config, device):
        """When input_ids is 1D [T] (after THD squeeze), position_ids should be 1D [T]."""
        model = GptOssModel(gpt_config, backend_config).to(device)
        total_tokens = 16

        input_ids = torch.randint(0, gpt_config.vocab_size, (total_tokens,), dtype=torch.long, device=device)

        with patch.object(model.rotary_emb, "_compute_concentration_and_inv_freq") as mock_rope:
            mock_rope.return_value = (1.0, torch.randn(16, dtype=torch.bfloat16, device=device))

            with ExitStack() as stack:
                for layer in model.layers.values():
                    mock_layer = stack.enter_context(patch.object(layer, "forward"))
                    mock_layer.return_value = torch.randn(
                        total_tokens,
                        gpt_config.hidden_size,
                        dtype=torch.bfloat16,
                        device=device,
                    )

                output = model(input_ids, qkv_format="thd")
                # Should not crash — 1D input_ids handled correctly; packed output keeps the [1, T] batch layout
                assert output.shape == (1, total_tokens, gpt_config.hidden_size)

    def test_2d_input_ids_generates_2d_position_ids(self, gpt_config, backend_config, device):
        """Standard 2D [B, S] input should still generate 2D position_ids."""
        model = GptOssModel(gpt_config, backend_config).to(device)
        batch_size, seq_len = 2, 8

        input_ids = torch.randint(0, gpt_config.vocab_size, (batch_size, seq_len), dtype=torch.long, device=device)

        with patch.object(model.rotary_emb, "_compute_concentration_and_inv_freq") as mock_rope:
            mock_rope.return_value = (1.0, torch.randn(16, dtype=torch.bfloat16, device=device))

            with ExitStack() as stack:
                for layer in model.layers.values():
                    mock_layer = stack.enter_context(patch.object(layer, "forward"))
                    mock_layer.return_value = torch.randn(
                        batch_size,
                        seq_len,
                        gpt_config.hidden_size,
                        dtype=torch.bfloat16,
                        device=device,
                    )

                output = model(input_ids)
                assert output.shape == (batch_size, seq_len, gpt_config.hidden_size)


# NOTE: HFCheckpointingMixin tests are now in tests/unit_tests/models/common/test_hf_checkpointing_mixin.py


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend,accepted", [("fa4", True), ("te", True), ("flex", False)])
def test_fa4_thd_capability_is_model_owned_and_does_not_enable_parallelism(backend: str, accepted: bool) -> None:
    """The canonical validator checks the actual GPT contract without installing NEAT hooks."""
    from types import SimpleNamespace

    from nemo_automodel.components.models.common.packing import validate_thd_packing_support

    model = GptOssForCausalLM.__new__(GptOssForCausalLM)
    torch.nn.Module.__init__(model)
    model.backend = SimpleNamespace(attn=backend)
    model.config = SimpleNamespace()
    if accepted:
        validate_thd_packing_support([model])
    else:
        with pytest.raises(ValueError, match="cannot consume THD"):
            validate_thd_packing_support([model])
    assert model._owns_packed_attention is (backend == "fa4")
    caps = model.ModelCapabilities()
    assert not caps.supports_tp and not caps.supports_cp and not caps.supports_pp
    assert not model._forward_pre_hooks


@pytest.mark.cpu_only
def test_fa4_thd_decoder_normalizes_implicit_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offsets plus singleton token IDs select THD: layers see [tokens] inputs, the output stays batched."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    import nemo_automodel.components.models.gpt_oss.model as model_module

    inner = GptOssModel.__new__(GptOssModel)
    torch.nn.Module.__init__(inner)
    inner.backend = SimpleNamespace(attn="fa4", rope_fusion=False)
    inner.rotary_emb = None
    inner.embed_tokens = torch.nn.Embedding(2, 4)
    inner.norm = torch.nn.Identity()
    inner.layers = torch.nn.ModuleDict({"0": torch.nn.Identity()})
    capture = Mock(side_effect=lambda hidden, **kwargs: hidden)
    monkeypatch.setattr(inner.layers["0"], "forward", capture)
    monkeypatch.setattr(model_module, "position_ids_to_freqs_cis", lambda *args, **kwargs: torch.ones(2, 4))
    out = inner(
        torch.zeros(1, 2, dtype=torch.long),
        position_ids=torch.arange(2)[None],
        padding_mask=torch.zeros(1, 2, dtype=torch.bool),
        cu_seqlens=torch.tensor([0, 2], dtype=torch.int32),
    )
    assert capture.call_args.args[0].shape == (2, 4)
    assert capture.call_args.kwargs["qkv_format"] == "thd"
    assert capture.call_args.kwargs["padding_mask"].shape == (2,)
    assert out.shape == (1, 2, 4)


@pytest.mark.cpu_only
def test_fa4_thd_inner_prepares_once_and_rejects_short_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    """One shared preparation feeds every layer and validates the actual physical input."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    import nemo_automodel.components.models.gpt_oss.model as model_module

    inner = GptOssModel.__new__(GptOssModel)
    torch.nn.Module.__init__(inner)
    inner.backend = SimpleNamespace(attn="fa4", rope_fusion=False)
    inner.rotary_emb = None
    inner.embed_tokens = torch.nn.Embedding(2, 4)
    inner.norm = torch.nn.Identity()
    inner.layers = torch.nn.ModuleDict({"0": torch.nn.Identity(), "1": torch.nn.Identity()})
    captures = []
    for layer in inner.layers.values():
        capture = Mock(side_effect=lambda h, **kwargs: h)
        monkeypatch.setattr(layer, "forward", capture)
        captures.append(capture)
    monkeypatch.setattr(model_module, "position_ids_to_freqs_cis", lambda *args, **kwargs: torch.ones(2, 4))
    prepare = Mock(wraps=model_module.prepare_packed_metadata)
    monkeypatch.setattr(model_module, "prepare_packed_metadata", prepare)
    padding = torch.zeros(2, dtype=torch.bool)
    kwargs = {"qkv_format": "thd", "padding_mask": padding, "cu_seqlens": torch.tensor([0, 2], dtype=torch.int32)}
    inner(torch.zeros(2, dtype=torch.long), position_ids=torch.arange(2), **kwargs)
    assert prepare.call_count == 1
    first, second = [capture.call_args.kwargs for capture in captures]
    assert first["_fa4_cu_seqlens"] is second["_fa4_cu_seqlens"]
    assert torch.equal(first["padding_mask"], padding)
    with pytest.raises(ValueError, match="padding_mask length"):
        inner(torch.zeros(3, dtype=torch.long), position_ids=torch.arange(3), **kwargs)


@pytest.mark.cpu_only
def test_fa4_canonical_raw_thd_sharder_to_model_matches_te(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raw [8,4096] loader fields follow TE's shared conversion before GPT forward."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    import nemo_automodel.components.models.gpt_oss.model as model_module
    from nemo_automodel._transformers.capabilities import attach_capabilities_and_validate
    from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder

    ids = (torch.arange(8 * 4096) % 2).reshape(8, 4096)
    raw = {
        "input_ids": ids,
        "labels": ids.clone(),
        "position_ids": torch.arange(4096).expand(8, -1).clone(),
        "seq_lens": torch.tensor([[2, 4090]] * 8),
        "seq_lens_padded": torch.tensor([[4, 4092]] * 8),
        "qkv_format": "thd",
    }
    before = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in raw.items()}
    converted = {}
    outputs = {}
    monkeypatch.setattr(model_module, "position_ids_to_freqs_cis", lambda *args, **kwargs: torch.ones(32768, 4))
    for backend in ("te", "fa4"):
        model = GptOssForCausalLM.__new__(GptOssForCausalLM)
        torch.nn.Module.__init__(model)
        model.backend = SimpleNamespace(attn=backend, rope_fusion=False)
        model.config = SimpleNamespace(output_hidden_states=False)
        inner = GptOssModel.__new__(GptOssModel)
        torch.nn.Module.__init__(inner)
        inner.backend = model.backend
        inner.rotary_emb = None
        inner.embed_tokens = torch.nn.Embedding.from_pretrained(torch.arange(8).reshape(2, 4).float())
        inner.norm = torch.nn.Identity()
        inner.layers = torch.nn.ModuleDict({"0": torch.nn.Identity(), "1": torch.nn.Identity()})
        calls = []
        for layer in inner.layers.values():
            call = Mock(side_effect=lambda hidden, **kwargs: hidden)
            monkeypatch.setattr(layer, "forward", call)
            calls.append(call)
        model.model = inner
        model.lm_head = torch.nn.Identity()
        attach_capabilities_and_validate(model, None)
        assert not model.ModelCapabilities().supports_cp and not model.ModelCapabilities().supports_pp
        if backend == "fa4":
            assert not model.supports_cp
        batch = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in raw.items()}
        sharder = ContextParallelSharder(model, None, batch, padding_token_id=0, num_chunks=1)
        _, prepared = sharder.shard(batch)
        converted[backend] = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in prepared.items()}
        prepared.pop("labels")
        # The Identity head returns the hidden states, restored to the batched [1, tokens, hidden] layout.
        outputs[backend] = model(**prepared).logits
        if backend == "fa4":
            assert model.supports_thd
        assert outputs[backend].shape == (1, 32768, 4)
        assert torch.equal(outputs[backend], inner.embed_tokens(ids.reshape(-1)).unsqueeze(0))
        first, second = [call.call_args.kwargs for call in calls]
        assert first["padding_mask"].shape == (32768,)
        assert first["cu_seqlens_padded"][-1] == 32768
        if backend == "fa4":
            assert first["_fa4_cu_seqlens"] is second["_fa4_cu_seqlens"]
            assert torch.equal(first["packed_token_indices"], (~first["padding_mask"]).nonzero().flatten())
            assert first["_fa4_cu_seqlens"][-1] == 8 * 4092
            with pytest.raises(ValueError, match="single non-pipeline chunk"):
                ContextParallelSharder(model, None, raw, num_chunks=2)
    assert converted["te"].keys() == converted["fa4"].keys()
    for key, value in converted["te"].items():
        actual = converted["fa4"][key]
        if isinstance(value, torch.Tensor):
            assert value.shape == actual.shape and value.dtype == actual.dtype
            assert torch.equal(value, actual), key
        else:
            assert value == actual, key
    assert torch.equal(outputs["te"], outputs["fa4"])
    for key, value in before.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(raw[key], value), key
        else:
            assert raw[key] == value


@pytest.mark.cpu_only
def test_fa4_raw_thd_capability_does_not_enable_flex_or_parallelism() -> None:
    """Backend validation remains authoritative after declaring shared THD preparation."""
    from types import SimpleNamespace

    from nemo_automodel._transformers.capabilities import attach_capabilities_and_validate, validate_for_mesh
    from nemo_automodel.components.models.common.packing import validate_thd_packing_support

    for backend in ("flex", "fa4"):
        model = GptOssForCausalLM.__new__(GptOssForCausalLM)
        torch.nn.Module.__init__(model)
        model.backend = SimpleNamespace(attn=backend)
        model.config = SimpleNamespace()
        attach_capabilities_and_validate(model, None)
        if backend == "flex":
            assert not model.supports.supports_sequence_packing
            with pytest.raises(ValueError, match="cannot consume THD"):
                validate_thd_packing_support([model])
            assert not model.requires_thd_batch_preparation
        else:
            validate_thd_packing_support([model])
            assert model.requires_thd_batch_preparation
            with pytest.raises(ValueError, match="cp_size=2"):
                validate_for_mesh(model, SimpleNamespace(cp_size=2, tp_size=1, pp_size=1, ep_size=1))


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend,expected", [("te", True), ("fa4", False), ("flex", False)])
def test_fa4_shared_thd_keeps_existing_te_packed_cp_capability(backend: str, expected: bool) -> None:
    """Native THD metadata support must preserve TE packed CP without enabling FA4 CP."""
    from types import SimpleNamespace

    from nemo_automodel._transformers.capabilities import attach_capabilities_and_validate

    model = GptOssForCausalLM.__new__(GptOssForCausalLM)
    torch.nn.Module.__init__(model)
    model.backend = SimpleNamespace(attn=backend)
    model.config = SimpleNamespace()
    model._mesh = SimpleNamespace(cp_size=2, tp_size=1, pp_size=1, ep_size=1)
    attach_capabilities_and_validate(model, None)
    assert model.supports.cp_size == 2
    assert model.supports.supports_cp_with_sequence_packing is expected
    assert model.supports_cp_with_sequence_packing is expected
    assert model.supports_cp is expected
    assert not model.ModelCapabilities().supports_cp
