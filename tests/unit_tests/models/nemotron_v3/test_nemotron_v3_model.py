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


import math

import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.utils import cast_model_to_dtype
from nemo_automodel.components.moe.config import MoEConfig

# Over the default 5s budget on purpose: CUDA Mamba kernels compile on their first invocation.
# Reduce cold compiler startup before lowering this further.
pytestmark = pytest.mark.timeout(70)

skip_if_no_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for GPU operations")


class MockNemotronV3Config:
    """Mock configuration for NemotronV3 model."""

    def __init__(self, **overrides):
        # Attention configuration
        self.num_attention_heads = 8
        self.num_key_value_heads = 4
        self.head_dim = 64
        self.hidden_size = 256
        self.attention_bias = False
        self.attention_dropout = 0.0

        # MLP/MoE configuration
        self.intermediate_size = 512
        self.mlp_bias = False
        self.mlp_hidden_act = "relu2"

        # Mamba configuration
        self.mamba_num_heads = 4
        self.mamba_head_dim = 32
        self.ssm_state_size = 16
        self.n_groups = 1
        self.chunk_size = 256
        self.conv_kernel = 4
        self.use_conv_bias = True
        self.mamba_hidden_act = "silu"
        self.time_step_limit = (0.0, float("inf"))
        self.time_step_min = 0.001
        self.time_step_max = 0.1
        self.time_step_floor = 1e-4
        self.use_bias = False

        # General configuration
        self.layer_norm_epsilon = 1e-5
        self.num_hidden_layers = 2
        self.vocab_size = 100
        self.torch_dtype = "bfloat16"
        self.initializer_range = 0.02
        self.rescale_prenorm_residual = True
        self.residual_in_fp32 = False

        # Layer types for hybrid architecture - using only attention and mlp for tests
        self.layers_block_type = ["attention", "mlp"]

        # MoE configuration
        self.n_routed_experts = 4
        self.num_experts_per_tok = 2
        self.n_group = 1
        self.topk_group = 1
        self.routed_scaling_factor = 1.0
        self.moe_intermediate_size = 128
        self.norm_topk_prob = False
        self.moe_shared_expert_intermediate_size = 128

        self.num_nextn_predict_layers = 0
        self.mtp_hybrid_override_pattern = "*"

        # Apply overrides
        for key, value in overrides.items():
            setattr(self, key, value)

    def to_dict(self):
        return vars(self)


def _model_parallelizer_checkpointing_worker(rank: int, rendezvous: str) -> None:
    """One gloo rank: apply the model's own parallelizer with activation checkpointing on a CPU mesh.

    Without expert parallelism this parallelizer checkpoints every block of the native layout through the MoE
    parallelizer's ``apply_ac``. A block whose scan state is exempt has to be checkpointed on this path as it
    is with expert parallelism, and the MoE block of a weight-tied MTP depth has to keep its activations.
    """
    import torch.distributed as dist
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
    from torch.distributed.device_mesh import init_device_mesh

    from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM
    from nemo_automodel.components.models.nemotron_v3.parallelization import PARALLELIZER

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1, 1, 1, 1), mesh_dim_names=("dp_replicate", "dp_shard", "cp", "tp"))
        backend = BackendConfig(
            linear="torch", attn="sdpa", rms_norm="torch", dispatcher="torch", enable_hf_state_dict_adapter=False
        )
        for activation_checkpointing in (True, "selective"):
            config = MockNemotronV3Config(
                layers_block_type=["mamba", "attention", "mlp", "mamba", "moe"], num_hidden_layers=5
            )
            model = NemotronHForCausalLM(config, backend=backend, mamba_scan_ac_exempt_blocks=1)
            PARALLELIZER._apply(model, device_mesh=mesh, activation_checkpointing=activation_checkpointing)
            blocks = list(model.model.layers.values())
            # Every block is checkpointed, the Mamba block that ``mamba_scan_ac_exempt_blocks`` selects too.
            wrapped = [isinstance(block, CheckpointWrapper) for block in blocks]
            assert wrapped == [True, True, True, True, True], (activation_checkpointing, wrapped)
            # ``mamba_scan_ac_exempt_blocks`` counts from the first Mamba block: the mixer of that block
            # keeps the scan state, the mixer of the second Mamba block does not.
            assert blocks[0]._checkpoint_wrapped_module.mixer.scan_ac_exempt is True
            assert blocks[3]._checkpoint_wrapped_module.mixer.scan_ac_exempt is False

        # One physical ``[attention, moe]`` MTP depth that runs twice.
        config = MockNemotronV3Config(
            layers_block_type=["attention", "moe"], num_nextn_predict_layers=1, mtp_hybrid_override_pattern="*E"
        )
        model = NemotronHForCausalLM(config, backend=backend, num_nextn_predict_layers=2, mtp_use_repeated_layer=True)
        PARALLELIZER._apply(model, device_mesh=mesh, activation_checkpointing=True)
        assert all(isinstance(block, CheckpointWrapper) for block in model.model.layers.values())
        # The MoE block of a weight-tied MTP depth keeps its activations.
        assert [isinstance(block, CheckpointWrapper) for block in model.mtp.layers] == [True, False]
    finally:
        dist.destroy_process_group()


class TestNemotronV3Model:
    """Test NemotronV3Model base model."""

    @pytest.fixture
    def config(self):
        return MockNemotronV3Config()

    @pytest.fixture
    def backend(self):
        return BackendConfig(
            linear="torch",
            attn="sdpa",
            rms_norm="torch",
            dispatcher="torch",
            fake_balanced_gate=False,
            enable_hf_state_dict_adapter=False,
        )

    def test_model_init(self, config, backend):
        """Test NemotronV3Model initialization."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)

        assert model.config == config
        assert model.backend == backend
        assert hasattr(model, "embed_tokens")
        assert hasattr(model, "layers")
        assert hasattr(model, "norm")

    def test_model_layers_count(self, config, backend):
        """Test that model has correct number of layers."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)

        assert len(model.layers) == config.num_hidden_layers

    def test_model_layer_types(self, config, backend):
        """Test that model layers have correct types."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)

        assert model.layers["0"].block_type == "attention"
        assert model.layers["1"].block_type == "mlp"

    def test_dense_model_builds_with_no_moe_config(self, backend):
        """Dense Nemotron-H (no 'moe' layers, expert fields absent) builds with
        moe_config=None and runs forward. Regression guard for issue #2004."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        config = MockNemotronV3Config(layers_block_type=["attention", "mlp"])
        # Real dense configs (e.g. NVIDIA-Nemotron-3-Nano-4B-BF16) omit the MoE fields.
        for attr in (
            "n_routed_experts",
            "num_experts_per_tok",
            "n_group",
            "topk_group",
            "routed_scaling_factor",
            "moe_intermediate_size",
            "norm_topk_prob",
            "moe_shared_expert_intermediate_size",
        ):
            delattr(config, attr)

        model = NemotronV3Model(config, backend=backend).to(torch.bfloat16)
        assert model.moe_config is None
        assert len(model.layers) == config.num_hidden_layers

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        output = model(input_ids)
        assert output.shape == (batch_size, seq_len, config.hidden_size)

    def test_get_capabilities_moe_supports_ep(self):
        """MoE config (has experts) reports supports_ep=True."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        caps = NemotronHForCausalLM.get_capabilities(MockNemotronV3Config())
        assert caps.supports_ep is True

    def test_get_capabilities_dense_no_ep(self):
        """Dense config (no experts) reports supports_ep=False (PR #2670 review / #2004)."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        config = MockNemotronV3Config(layers_block_type=["attention", "mlp"])
        for attr in (
            "n_routed_experts",
            "num_experts_per_tok",
            "n_group",
            "topk_group",
            "routed_scaling_factor",
            "moe_intermediate_size",
            "norm_topk_prob",
            "moe_shared_expert_intermediate_size",
        ):
            delattr(config, attr)
        caps = NemotronHForCausalLM.get_capabilities(config)
        assert caps.supports_ep is False
        assert caps.supports_cp is True
        assert caps.supports_pp is True
        assert caps.supports_mtp_cp is True
        assert caps.supports_mtp_cp_pp is False
        assert caps.supports_tp is False

    def test_model_embedding_dimensions(self, config, backend):
        """Test that embeddings have correct dimensions."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)

        assert model.embed_tokens.num_embeddings == config.vocab_size
        assert model.embed_tokens.embedding_dim == config.hidden_size

    def test_model_forward_shape(self, config, backend):
        """Test model forward pass produces correct shape."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)
        model = model.to(torch.bfloat16)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        output = model(input_ids)

        assert output.shape == (batch_size, seq_len, config.hidden_size)

    def test_model_forward_with_mask(self, config, backend):
        """Test model forward pass with attention mask."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)
        model = model.to(torch.bfloat16)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)

        output = model(input_ids, attention_mask=attention_mask)

        assert output.shape == (batch_size, seq_len, config.hidden_size)

    def test_model_forward_with_causal_mask_mapping(self, config, backend):
        """Test model forward pass with causal mask mapping."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)
        model = model.to(torch.bfloat16)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        # Create causal mask mapping
        causal_mask = torch.zeros(batch_size, 1, seq_len, seq_len)
        causal_mask = causal_mask.masked_fill(
            torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool(), float("-inf")
        )
        causal_mask_mapping = {"full_attention": causal_mask}

        output = model(input_ids, causal_mask_mapping=causal_mask_mapping)

        assert output.shape == (batch_size, seq_len, config.hidden_size)

    def test_model_forward_with_inputs_embeds(self, config, backend):
        """Test model forward pass with inputs_embeds instead of input_ids."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)
        model = model.to(torch.bfloat16)

        batch_size, seq_len = 2, 8
        inputs_embeds = torch.randn(batch_size, seq_len, config.hidden_size, dtype=torch.bfloat16)

        output = model(inputs_embeds=inputs_embeds)

        assert output.shape == (batch_size, seq_len, config.hidden_size)

    def test_model_forward_inputs_embeds_bypasses_embedding(self, config, backend):
        """Test that inputs_embeds bypasses the embedding layer."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)
        model = model.to(torch.bfloat16)

        batch_size, seq_len = 2, 8
        inputs_embeds = torch.randn(batch_size, seq_len, config.hidden_size, dtype=torch.bfloat16)

        # Should work even with input_ids=None (the default)
        output = model(input_ids=None, inputs_embeds=inputs_embeds)

        assert output.shape == (batch_size, seq_len, config.hidden_size)

    def test_model_forward_inputs_embeds_takes_precedence(self, config, backend):
        """Test that inputs_embeds takes precedence over input_ids when both provided."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)
        model = model.to(torch.bfloat16)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        inputs_embeds = torch.randn(batch_size, seq_len, config.hidden_size, dtype=torch.bfloat16)

        # When both are provided, inputs_embeds should be used (input_ids ignored)
        output = model(input_ids, inputs_embeds=inputs_embeds)

        assert output.shape == (batch_size, seq_len, config.hidden_size)

    def test_model_forward_no_input_ids_no_inputs_embeds_raises(self, config, backend):
        """Test that ValueError is raised when neither input_ids nor inputs_embeds is provided."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)
        model = model.to(torch.bfloat16)

        with pytest.raises(ValueError, match="input_ids must be provided if inputs_embeds is not provided"):
            model(input_ids=None)

    def test_model_forward_inputs_embeds_with_mask(self, config, backend):
        """Test model forward pass with inputs_embeds and attention mask."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)
        model = model.to(torch.bfloat16)

        batch_size, seq_len = 2, 8
        inputs_embeds = torch.randn(batch_size, seq_len, config.hidden_size, dtype=torch.bfloat16)
        attention_mask = torch.ones(batch_size, seq_len)

        output = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)

        assert output.shape == (batch_size, seq_len, config.hidden_size)

    def test_model_moe_config_creation(self, config, backend):
        """Test that model creates MoE config correctly."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        # Add MoE layer
        config.layers_block_type = ["moe", "attention"]

        model = NemotronV3Model(config, backend=backend)

        assert model.moe_config is not None
        assert model.moe_config.n_routed_experts == config.n_routed_experts
        assert model.moe_config.n_activated_experts == config.num_experts_per_tok
        assert model.moe_config.expert_activation == "relu2"
        assert model.moe_config.shared_expert_activation == "relu2"

    def test_model_custom_moe_config(self, config, backend):
        """Test that model uses custom MoE config when provided."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        custom_moe_config = MoEConfig(
            n_routed_experts=16,
            n_shared_experts=2,
            n_activated_experts=4,
            n_expert_groups=1,
            n_limited_groups=1,
            train_gate=True,
            gate_bias_update_factor=0.0,
            aux_loss_coeff=0.0,
            score_func="softmax",
            route_scale=1.0,
            dim=config.hidden_size,
            inter_dim=config.intermediate_size,
            moe_inter_dim=config.moe_intermediate_size,
            norm_topk_prob=False,
            expert_activation="relu2",
            dtype=torch.bfloat16,
        )

        config.layers_block_type = ["moe", "attention"]

        model = NemotronV3Model(config, backend=backend, moe_config=custom_moe_config)

        assert model.moe_config == custom_moe_config
        assert model.moe_config.n_routed_experts == 16

    def test_model_dtype(self, config, backend):
        """Test that model uses correct dtype."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)

        # Embeddings should be bfloat16
        assert model.embed_tokens.weight.dtype == torch.bfloat16


class TestNemotronHForCausalLM:
    """Test NemotronHForCausalLM (causal LM wrapper)."""

    @pytest.fixture
    def config(self):
        return MockNemotronV3Config()

    @pytest.fixture
    def backend(self):
        return BackendConfig(
            linear="torch",
            attn="sdpa",
            rms_norm="torch",
            dispatcher="torch",
            fake_balanced_gate=False,
            enable_hf_state_dict_adapter=False,
        )

    def test_causal_lm_init(self, config, backend):
        """Test NemotronHForCausalLM initialization."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM(config, backend=backend)

        assert hasattr(model, "model")
        assert hasattr(model, "lm_head")
        assert model.config == config

    def test_mixed_checkpoint_rejects_unquantized_attention_target(self, backend: BackendConfig) -> None:
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        # An attention-only Lightning model packs its LM head and leaves its Q projection dense.
        q_proj = "backbone.layers.0.mixer.q_proj"
        w4 = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
        group = {"weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16}, "targets": ["lm_head"]}
        manifest = {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_scheme": {"dynamic": False, "num_bits": 8, "type": "float"},
            "quantized_layers": {"lm_head": w4, q_proj: w4},
            "config_groups": {"packed": group},
        }
        config = MockNemotronV3Config(num_hidden_layers=1, layers_block_type=["attention"], quantization_config=manifest)
        with pytest.raises(ValueError, match="quantized_layers does not match"):
            NemotronHForCausalLM(config, backend=backend)

        del manifest["quantized_layers"][q_proj]
        group["targets"].append(q_proj)
        with pytest.raises(ValueError, match="config_groups disagrees with quantized_layers"):
            NemotronHForCausalLM(config, backend=backend)

    def test_causal_lm_lm_head_shape(self, config, backend):
        """Test that lm_head has correct shape."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM(config, backend=backend)

        assert model.lm_head.in_features == config.hidden_size
        assert model.lm_head.out_features == config.vocab_size

    def test_causal_lm_forward_shape(self, config, backend):
        """Test causal LM forward pass produces logits with correct shape."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM(config, backend=backend)
        model = model.to(torch.bfloat16)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        output = model(input_ids)

        assert output.logits.shape == (batch_size, seq_len, config.vocab_size)

    def test_causal_lm_forward_logits_dtype(self, config, backend):
        """Test that logits preserve model dtype (no float32 upcast)."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM(config, backend=backend)
        model = model.to(torch.bfloat16)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        output = model(input_ids)

        assert output.logits.dtype == torch.bfloat16

    def test_causal_lm_forward_with_inputs_embeds(self, config, backend):
        """Test causal LM forward pass with inputs_embeds."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM(config, backend=backend)
        model = model.to(torch.bfloat16)

        batch_size, seq_len = 2, 8
        inputs_embeds = torch.randn(batch_size, seq_len, config.hidden_size, dtype=torch.bfloat16)

        output = model(inputs_embeds=inputs_embeds)

        assert output.logits.shape == (batch_size, seq_len, config.vocab_size)
        assert output.logits.dtype == torch.bfloat16

    def test_causal_lm_forward_no_input_ids_no_inputs_embeds_raises(self, config, backend):
        """Test that ValueError is raised when neither input_ids nor inputs_embeds is provided."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM(config, backend=backend)
        model = model.to(torch.bfloat16)

        with pytest.raises(ValueError, match="input_ids must be provided if inputs_embeds is not provided"):
            model()

    def _build_stub_inner_model(self, hidden):
        """Tiny ``nn.Module`` whose forward returns a fixed tensor.  Lets us
        replace ``NemotronHForCausalLM.model`` (an ``nn.Module``) without
        tripping ``nn.Module.__setattr__``'s child-module type check."""

        class _StubInner(torch.nn.Module):
            def forward(self, *args, **kwargs):
                return hidden

        return _StubInner()

    def test_causal_lm_thd_inputs_embeds_does_not_double_unsqueeze(self, config, backend):
        """Regression test: in THD mode with ``inputs_embeds``-only inputs, the
        outer ``NemotronHForCausalLM.forward`` used to double-unsqueeze the
        logits to ``[1, 1, T, V]``. The inner ``NemotronHModel.forward`` already
        restores the batch dim (``squeezed_for_thd`` branch), so the outer must
        only re-add it when the inner returned 2D logits.

        We bypass the attention stack (which needs TE/GPU for THD shapes) by
        replacing ``model.model`` with a stub that returns a fixed 3D tensor —
        the same shape the real inner forward returns when it took the
        ``inputs_embeds`` → squeeze → unsqueeze round-trip.
        """
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM(config, backend=backend)
        model = model.to(torch.bfloat16)

        seq_len = 8
        # Stand in for the inner forward that unsqueezed back to [1, T, H].
        stub_hidden = torch.randn(1, seq_len, config.hidden_size, dtype=torch.bfloat16)
        model.model = self._build_stub_inner_model(stub_hidden)

        inputs_embeds = torch.randn(1, seq_len, config.hidden_size, dtype=torch.bfloat16)
        position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
        cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32)
        max_seqlen = torch.tensor(seq_len, dtype=torch.int32)

        output = model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            cu_seqlens=cu_seqlens,
            cu_seqlens_padded=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_kv=max_seqlen,
            qkv_format="thd",
        )

        assert output.logits.shape == (1, seq_len, config.vocab_size)
        assert output.logits.dim() == 3

    def test_causal_lm_thd_input_ids_unsqueezes_2d_logits(self, config, backend):
        """The original THD path (``input_ids`` only, no ``inputs_embeds``) is
        the one most callers use; the unsqueeze fix must not regress it. The
        inner forward returns ``[T, H]`` (2D, never went through the
        ``squeezed_for_thd`` round-trip because ``embed_tokens(input_ids[T])``
        is already 2D), so the outer still has to add the batch dim."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM(config, backend=backend)
        model = model.to(torch.bfloat16)

        seq_len = 8
        # Stand in for the inner forward that returned 2D hidden_states.
        stub_hidden = torch.randn(seq_len, config.hidden_size, dtype=torch.bfloat16)
        model.model = self._build_stub_inner_model(stub_hidden)

        input_ids = torch.randint(0, config.vocab_size, (1, seq_len))
        position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
        cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32)
        max_seqlen = torch.tensor(seq_len, dtype=torch.int32)

        output = model(
            input_ids=input_ids,
            position_ids=position_ids,
            cu_seqlens=cu_seqlens,
            cu_seqlens_padded=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_kv=max_seqlen,
            qkv_format="thd",
        )

        assert output.logits.shape == (1, seq_len, config.vocab_size)
        assert output.logits.dim() == 3

    def test_causal_lm_from_config(self, config, backend):
        """Test from_config classmethod."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM.from_config(config, backend=backend)

        assert isinstance(model, NemotronHForCausalLM)
        assert model.config == config

    def test_causal_lm_state_dict_adapter_disabled(self, config, backend):
        """Test that state_dict_adapter is not created when disabled."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        backend.enable_hf_state_dict_adapter = False
        model = NemotronHForCausalLM(config, backend=backend)

        assert not hasattr(model, "state_dict_adapter")

    def test_causal_lm_state_dict_adapter_enabled(self, config, backend):
        """Test that state_dict_adapter is created when enabled."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        backend.enable_hf_state_dict_adapter = True
        model = NemotronHForCausalLM(config, backend=backend)

        assert hasattr(model, "state_dict_adapter")

    def test_mamba_decay_params_stay_fp32_after_bf16_cast(self, config, backend):
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        config.layers_block_type = ["mamba", "attention"]
        model = NemotronHForCausalLM(config, backend=backend)
        expected = {}
        for name, param in model.named_parameters():
            if name.endswith(("A_log", "dt_bias", "D")):
                values = torch.linspace(0.00123, 0.00456, param.numel(), dtype=torch.float32).reshape_as(param)
                param.data.copy_(values)
                expected[name] = values

        assert expected, "Nemotron V3 Mamba layers should create decay parameters"
        assert all("._fp32_params." in name for name in expected)

        cast_model_to_dtype(model, torch.bfloat16)

        params = dict(model.named_parameters())
        for name, values in expected.items():
            assert params[name].dtype == torch.float32
            torch.testing.assert_close(params[name], values)
        assert model.lm_head.weight.dtype == torch.bfloat16

    def test_model_parallelizer_checkpoints_scan_exempt_blocks(self, tmp_path):
        """FSDP2 without expert parallelism (``NemotronHModelParallelizer``) checkpoints scan-exempt blocks too.

        Full and selective checkpointing with ``mamba_scan_ac_exempt_blocks``, and the MoE block of a
        weight-tied MTP depth.
        """
        import torch.multiprocessing as mp

        mp.spawn(
            _model_parallelizer_checkpointing_worker,
            args=((tmp_path / "rendezvous").as_uri(),),
            nprocs=1,
            join=True,
        )

    @pytest.mark.parametrize(
        ("scan_exempt", "expected"),
        [("all", [True, True, True]), (1, [True, False, False]), (2, [True, True, False]), (0, [False] * 3)],
    )
    def test_mamba_scan_ac_exempt_blocks_marks_the_first_mamba_blocks(self, config, backend, scan_exempt, expected):
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        config.layers_block_type = ["mamba", "attention", "mlp", "mamba", "mamba"]
        config.num_hidden_layers = 5
        model = NemotronHForCausalLM(config, backend=backend, mamba_scan_ac_exempt_blocks=scan_exempt)

        marked = [block.mixer.scan_ac_exempt for block in model.model.layers.values() if block.block_type == "mamba"]
        assert marked == expected

    @pytest.mark.parametrize("scan_exempt", [3, -1, "some", 1.5, True])
    def test_mamba_scan_ac_exempt_blocks_rejects_values_outside_the_mamba_block_count(
        self, config, backend, scan_exempt
    ):
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        config.layers_block_type = ["mamba", "attention", "mlp", "mamba"]
        config.num_hidden_layers = 4

        with pytest.raises(ValueError, match="mamba_scan_ac_exempt_blocks must be 'all' or an integer between 0 and"):
            NemotronHForCausalLM(config, backend=backend, mamba_scan_ac_exempt_blocks=scan_exempt)

    def test_model_class_export(self):
        """Test that ModelClass is exported correctly."""
        from nemo_automodel.components.models.nemotron_v3.model import (
            ModelClass,
            NemotronHForCausalLM,
        )

        assert ModelClass is NemotronHForCausalLM

    def test_causal_lm_generation_mixin_in_mro(self, config, backend):
        """Test that GenerationMixin is in the MRO."""
        from transformers.generation import GenerationMixin

        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        assert GenerationMixin in NemotronHForCausalLM.__mro__

    def test_causal_lm_is_stateful(self, config, backend):
        """Test that _is_stateful is True to prevent DynamicCache creation."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        assert NemotronHForCausalLM._is_stateful is True

    def test_causal_lm_has_generation_config(self, config, backend):
        """Test that model has generation_config set after __init__."""
        from transformers.generation import GenerationConfig

        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM(config, backend=backend)

        assert hasattr(model, "generation_config")
        assert isinstance(model.generation_config, GenerationConfig)

    def test_causal_lm_generation_config_takes_stop_tokens_from_config(self, config, backend):
        """Seeded from the model config like PreTrainedModel, not a bare GenerationConfig()."""
        from transformers import PretrainedConfig

        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        hf_config = PretrainedConfig(is_encoder_decoder=False, bos_token_id=3, eos_token_id=1, pad_token_id=0)
        for attr, val in vars(config).items():
            setattr(hf_config, attr, val)

        model = NemotronHForCausalLM(hf_config, backend=backend)

        assert model.generation_config.bos_token_id == 3
        assert model.generation_config.eos_token_id == 1
        assert model.generation_config.pad_token_id == 0

    @staticmethod
    def _tiny_nemotron_h_config():
        """A real NemotronHConfig small enough to build on CPU (one Mamba and one MLP layer)."""
        from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig

        return NemotronHConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            hybrid_override_pattern="M-",
            num_attention_heads=2,
            num_key_value_heads=1,
            mamba_num_heads=2,
            mamba_head_dim=8,
            ssm_state_size=8,
            conv_kernel=4,
            n_groups=1,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            tie_word_embeddings=False,
        )

    def test_causal_lm_from_pretrained_restores_and_exports_checkpoint_generation_config(self, backend, tmp_path):
        """The checkpoint's generation_config.json survives the load and the consolidated export.

        Hub Nemotron-3 checkpoints list their extra stop token and sampling defaults
        only there. Exporting a blank generation_config.json instead used to leave
        the exported model with no stop token, since that file beats config.json
        on reload.
        """
        from transformers import GenerationConfig

        from nemo_automodel.components.checkpoint.addons import _save_generated_hf_assets
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        checkpoint_dir = tmp_path / "checkpoint"
        self._tiny_nemotron_h_config().save_pretrained(checkpoint_dir)
        GenerationConfig(
            bos_token_id=1, eos_token_id=[2, 11], pad_token_id=0, do_sample=True, temperature=0.7
        ).save_pretrained(checkpoint_dir)

        model = NemotronHForCausalLM.from_pretrained(str(checkpoint_dir), backend=backend)

        assert model.generation_config.eos_token_id == [2, 11]
        assert model.generation_config.do_sample is True
        assert model.generation_config.temperature == 0.7

        export_dir = tmp_path / "export"
        export_dir.mkdir()
        _save_generated_hf_assets(model, None, str(export_dir), tokenizer=None, v4_compatible=False)
        exported = GenerationConfig.from_pretrained(export_dir)

        assert exported.eos_token_id == [2, 11]
        assert exported.do_sample is True

    def test_causal_lm_from_pretrained_without_generation_file_keeps_config_stop_tokens(self, backend, tmp_path):
        """With no generation_config.json in the checkpoint, the export still carries config.json's eos."""
        from transformers import GenerationConfig

        from nemo_automodel.components.checkpoint.addons import _save_generated_hf_assets
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        checkpoint_dir = tmp_path / "checkpoint"
        self._tiny_nemotron_h_config().save_pretrained(checkpoint_dir)

        model = NemotronHForCausalLM.from_pretrained(str(checkpoint_dir), backend=backend)

        assert model.generation_config.eos_token_id == 2

        export_dir = tmp_path / "export"
        export_dir.mkdir()
        _save_generated_hf_assets(model, None, str(export_dir), tokenizer=None, v4_compatible=False)

        assert GenerationConfig.from_pretrained(export_dir).eos_token_id == 2

    def test_causal_lm_forward_returns_causal_lm_output(self, config, backend):
        """Test that forward returns CausalLMOutputWithPast."""
        from transformers.modeling_outputs import CausalLMOutputWithPast

        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM(config, backend=backend)
        model = model.to(torch.bfloat16)

        input_ids = torch.randint(0, config.vocab_size, (2, 8))
        output = model(input_ids)

        assert isinstance(output, CausalLMOutputWithPast)
        assert output.past_key_values is None
        assert output.loss is None

    def test_causal_lm_forward_with_labels(self, config, backend):
        """Test that forward computes loss when labels are provided."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM(config, backend=backend)
        model = model.to(torch.bfloat16)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        labels = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        output = model(input_ids, labels=labels)

        assert output.loss is not None
        assert output.loss.ndim == 0  # scalar loss

    def test_causal_lm_output_hidden_states(self, config, backend):
        """Test output_hidden_states parameter controls hidden state return."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM(config, backend=backend)
        model = model.to(torch.bfloat16)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        # Default: hidden_states should be None
        output = model(input_ids)
        assert output.hidden_states is None

        # Enabled: returns a tuple with one tensor of correct shape/dtype
        output = model(input_ids, output_hidden_states=True)
        assert isinstance(output.hidden_states, tuple)
        assert len(output.hidden_states) == 1
        assert output.hidden_states[0].shape == (batch_size, seq_len, config.hidden_size)
        assert output.hidden_states[0].dtype == torch.bfloat16

        # return_dict accepted without error (API compatibility)
        output = model(input_ids, output_hidden_states=True, return_dict=True)
        assert output.hidden_states is not None

    def test_causal_lm_hidden_states_config_and_override(self, config, backend):
        """Test config.output_hidden_states and explicit parameter override."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        config.output_hidden_states = True
        model = NemotronHForCausalLM(config, backend=backend)
        model = model.to(torch.bfloat16)

        input_ids = torch.randint(0, config.vocab_size, (2, 8))

        # Config enables hidden states when parameter is not passed
        output = model(input_ids)
        assert output.hidden_states is not None
        assert isinstance(output.hidden_states, tuple)

        # Explicit False overrides config
        output = model(input_ids, output_hidden_states=False)
        assert output.hidden_states is None

    def test_causal_lm_hidden_states_with_labels(self, config, backend):
        """Test hidden states returned alongside loss computation."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM(config, backend=backend)
        model = model.to(torch.bfloat16)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        labels = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        output = model(input_ids, labels=labels, output_hidden_states=True)
        assert output.loss is not None
        assert output.loss.ndim == 0
        assert output.hidden_states is not None
        assert output.hidden_states[0].shape == (batch_size, seq_len, config.hidden_size)

    def test_causal_lm_prepare_inputs_for_generation(self, config, backend):
        """Test prepare_inputs_for_generation returns full sequence."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM(config, backend=backend)

        batch_size, seq_len = 2, 6
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)

        model_inputs = model.prepare_inputs_for_generation(input_ids, attention_mask=attention_mask)

        # Full sequence is always forwarded (no cache slicing)
        assert model_inputs["input_ids"].shape == (batch_size, seq_len)
        assert (model_inputs["attention_mask"] == attention_mask).all()

    def test_causal_lm_prepare_inputs_for_generation_uses_inputs_embeds_length(self, config, backend):
        """Inputs-embeds prefill should derive cache positions from the embed sequence length."""
        from transformers import PretrainedConfig

        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        hf_config = PretrainedConfig(is_encoder_decoder=False, eos_token_id=1, pad_token_id=0)
        for attr, val in vars(config).items():
            setattr(hf_config, attr, val)

        model = NemotronHForCausalLM(hf_config, backend=backend).to(torch.bfloat16)

        batch_size, prompt_len = 2, 6
        input_ids = torch.empty(batch_size, 0, dtype=torch.long)
        inputs_embeds = torch.randn(batch_size, prompt_len, config.hidden_size, dtype=torch.bfloat16)
        attention_mask = torch.ones(batch_size, prompt_len)

        model_inputs = model.prepare_inputs_for_generation(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
        )

        assert model_inputs["input_ids"] is None
        assert model_inputs["inputs_embeds"] is inputs_embeds
        torch.testing.assert_close(
            model_inputs["cache_position"],
            torch.arange(prompt_len, device=model_inputs["cache_position"].device),
        )
        assert model_inputs["causal_mask_mapping"]["full_attention"].shape == (batch_size, 1, prompt_len, prompt_len)

    def test_causal_lm_prepare_inputs_for_generation_trims_decode_cache_position(self, config, backend):
        """Decode steps should keep only the last cache position for Nemotron-v3's Mamba cache update."""
        from transformers import PretrainedConfig

        from nemo_automodel.components.models.nemotron_v3.cache import NemotronHybridCache
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        hf_config = PretrainedConfig(is_encoder_decoder=False, eos_token_id=1, pad_token_id=0)
        for attr, val in vars(config).items():
            setattr(hf_config, attr, val)

        model = NemotronHForCausalLM(hf_config, backend=backend).to(torch.bfloat16)

        cache = NemotronHybridCache(hf_config, batch_size=1, dtype=torch.bfloat16, device=torch.device("cpu"))
        cache.has_previous_state = True

        model_inputs = model.prepare_inputs_for_generation(
            input_ids=torch.tensor([[5, 6, 7]], dtype=torch.long),
            attention_mask=torch.ones(1, 8),
            past_key_values=cache,
            cache_position=torch.arange(8),
        )

        assert model_inputs["input_ids"].shape == (1, 1)
        torch.testing.assert_close(model_inputs["cache_position"], torch.tensor([7]))

    def test_causal_lm_generate(self, config, backend):
        """Test that .generate() produces token sequences of the requested length."""
        from transformers import PretrainedConfig

        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        # Wrap the mock config in a real PretrainedConfig so that GenerationMixin's
        # _prepare_generation_config() can call _get_generation_parameters().
        hf_config = PretrainedConfig(
            is_encoder_decoder=False,
            eos_token_id=1,
            pad_token_id=0,
        )
        # Copy all mock attributes onto the HF config so the model is built correctly.
        for attr, val in vars(config).items():
            setattr(hf_config, attr, val)

        model = NemotronHForCausalLM(hf_config, backend=backend)
        model = model.to(torch.bfloat16)
        model.eval()
        experts_implementation = model.get_experts_implementation()
        assert experts_implementation == {"": hf_config._experts_implementation}
        model.set_experts_implementation(experts_implementation)

        batch_size, prompt_len = 1, 4
        max_new_tokens = 3
        input_ids = torch.randint(2, config.vocab_size, (batch_size, prompt_len))

        output_ids = model.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False)

        assert output_ids.shape[0] == batch_size
        assert output_ids.shape[1] >= prompt_len
        assert output_ids.shape[1] <= prompt_len + max_new_tokens

    def test_dense_causal_lm_build_and_generate(self, config, backend):
        """Dense Nemotron-H end-to-end: the CausalLM builds with moe_config=None and no
        MTP, and .generate() produces tokens. Covers the issue #2004 inference path."""
        from transformers import PretrainedConfig

        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        hf_config = PretrainedConfig(is_encoder_decoder=False, eos_token_id=1, pad_token_id=0)
        for attr, val in vars(config).items():
            setattr(hf_config, attr, val)
        # Make it dense: no 'moe' layers, and drop the MoE/expert fields entirely
        # (real dense configs like NVIDIA-Nemotron-3-Nano-4B-BF16 omit them).
        hf_config.layers_block_type = ["attention", "mlp"]
        for attr in (
            "n_routed_experts",
            "num_experts_per_tok",
            "n_group",
            "topk_group",
            "routed_scaling_factor",
            "moe_intermediate_size",
            "norm_topk_prob",
            "moe_shared_expert_intermediate_size",
        ):
            if hasattr(hf_config, attr):
                delattr(hf_config, attr)

        model = NemotronHForCausalLM(hf_config, backend=backend).to(torch.bfloat16)
        model.eval()
        assert model.model.moe_config is None
        assert model.mtp is None

        batch_size, prompt_len, max_new_tokens = 1, 4, 3
        input_ids = torch.randint(2, config.vocab_size, (batch_size, prompt_len))
        output_ids = model.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False)

        assert output_ids.shape[0] == batch_size
        assert prompt_len <= output_ids.shape[1] <= prompt_len + max_new_tokens


def _generate_logits(model, input_ids, attention_mask, prompt, max_new_tokens=4):
    """Return the logits of every generated step, shape [batch, max_new_tokens, vocab]."""
    prompt_values = input_ids if prompt == "input_ids" else model.get_input_embeddings()(input_ids)
    output = model.generate(
        **{prompt: prompt_values},
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        output_logits=True,
        return_dict_in_generate=True,
    )
    return torch.stack(output.logits, dim=1)


def _assert_padded_batch_matches_rows_alone(config, backend, pad_len, device, tolerance, prompt="input_ids"):
    """Generate from a two-row batch whose second row is left-padded, and from each row alone."""
    from transformers import PretrainedConfig

    from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

    # No EOS token, so every row generates the same number of steps.
    hf_config = PretrainedConfig(is_encoder_decoder=False, eos_token_id=None, pad_token_id=0)
    for attr, val in vars(config).items():
        setattr(hf_config, attr, val)
    hf_config.torch_dtype = "float32"

    torch.manual_seed(0)
    model = NemotronHForCausalLM(hf_config, backend=backend).to(device=device, dtype=torch.float32).eval()

    input_ids = torch.randint(2, config.vocab_size, (2, 8), device=device)
    attention_mask = torch.ones_like(input_ids)
    input_ids[1, :pad_len] = 0
    attention_mask[1, :pad_len] = 0

    with torch.no_grad():
        prefill = model(**model.prepare_inputs_for_generation(input_ids, attention_mask=attention_mask)).logits
    assert torch.isfinite(prefill).all()  # at the padded positions too

    batched = _generate_logits(model, input_ids, attention_mask, prompt)
    for row, start in ((0, 0), (1, pad_len)):
        alone = _generate_logits(model, input_ids[row : row + 1, start:], attention_mask[row : row + 1, start:], prompt)
        torch.testing.assert_close(batched[row : row + 1], alone, rtol=tolerance, atol=tolerance)


class TestNemotronV3KVCache:
    """Test NemotronHybridCache and cached generation."""

    @pytest.fixture
    def config(self):
        return MockNemotronV3Config()

    @pytest.fixture
    def backend(self):
        return BackendConfig(
            linear="torch",
            attn="sdpa",
            rms_norm="torch",
            dispatcher="torch",
            fake_balanced_gate=False,
            enable_hf_state_dict_adapter=False,
        )

    def test_cache_creation(self, config):
        """Test that NemotronHybridCache initializes with correct shapes."""
        from nemo_automodel.components.models.nemotron_v3.cache import NemotronHybridCache

        batch_size = 2
        cache = NemotronHybridCache(config, batch_size, torch.bfloat16, torch.device("cpu"))

        assert cache.has_previous_state is False
        assert len(cache.conv_states) == config.num_hidden_layers
        assert len(cache.ssm_states) == config.num_hidden_layers
        assert cache.key_cache == []
        assert cache.value_cache == []

        # Check conv_state shape
        conv_dim = config.mamba_num_heads * config.mamba_head_dim + 2 * config.n_groups * config.ssm_state_size
        assert cache.conv_states[0].shape == (batch_size, conv_dim, config.conv_kernel)

        # Check ssm_state shape
        assert cache.ssm_states[0].shape == (
            batch_size,
            config.mamba_num_heads,
            config.mamba_head_dim,
            config.ssm_state_size,
        )

    @pytest.mark.cpu_only
    def test_generation_cache_without_mamba(self, config, backend):
        """Attention and MLP blocks have no recurrent state."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        model = NemotronHForCausalLM(config, backend=backend)
        cache = model.prepare_inputs_for_generation(torch.tensor([[1, 2]]))["past_key_values"]
        assert cache.conv_states == {}
        assert cache.ssm_states == {}

    @pytest.mark.cpu_only
    @pytest.mark.parametrize("attention,mamba", [("attention", "mamba"), ("full_attention", "linear_attention")])
    def test_generation_cache_reorders_only_mamba_states(self, config, backend, attention, mamba):
        """Beam expansion preserves noncontiguous layer IDs and the attention cache between them."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        config.layers_block_type = [mamba, attention, mamba]
        config.num_hidden_layers = len(config.layers_block_type)
        model = NemotronHForCausalLM(config, backend=backend)
        cache = model.prepare_inputs_for_generation(torch.tensor([[1, 2], [3, 4]]))["past_key_values"]
        assert set(cache.conv_states) == set(cache.ssm_states) == {0, 2}

        for idx in (0, 2):
            cache.conv_states[idx][1].fill_(idx + 1)
            cache.ssm_states[idx][1].fill_(idx + 2)
        keys, values = torch.randn(2, 2, config.num_key_value_heads, 2, config.head_dim)
        cache.update(keys, values, layer_idx=1)

        beams = torch.tensor([1, 0, 1])
        cache.reorder_cache(beams)
        for idx in (0, 2):
            torch.testing.assert_close(cache.conv_states[idx][:, 0, 0], (beams * (idx + 1)).to(model.dtype))
            torch.testing.assert_close(cache.ssm_states[idx][:, 0, 0, 0], (beams * (idx + 2)).to(model.dtype))
        torch.testing.assert_close(cache.key_cache[1], keys[beams])
        torch.testing.assert_close(cache.value_cache[1], values[beams])
        assert cache.get_seq_length() == 2

    def test_cache_kv_update(self, config):
        """Test attention K/V accumulation in cache."""
        from nemo_automodel.components.models.nemotron_v3.cache import NemotronHybridCache

        batch_size = 2
        cache = NemotronHybridCache(config, batch_size, torch.bfloat16, torch.device("cpu"))

        # Simulate first update (prefill)
        layer_idx = 0
        k1 = torch.randn(batch_size, config.num_key_value_heads, 4, config.head_dim)
        v1 = torch.randn(batch_size, config.num_key_value_heads, 4, config.head_dim)
        k_out, v_out = cache.update(k1, v1, layer_idx)
        assert k_out.shape == (batch_size, config.num_key_value_heads, 4, config.head_dim)
        assert cache.get_seq_length(layer_idx) == 4

        # Simulate second update (decode)
        k2 = torch.randn(batch_size, config.num_key_value_heads, 1, config.head_dim)
        v2 = torch.randn(batch_size, config.num_key_value_heads, 1, config.head_dim)
        k_out, v_out = cache.update(k2, v2, layer_idx)
        assert k_out.shape == (batch_size, config.num_key_value_heads, 5, config.head_dim)
        assert cache.get_seq_length(layer_idx) == 5

    def test_attention_with_cache_prefill_decode(self, config, backend):
        """Test correct shapes through prefill -> decode with attention cache."""
        from nemo_automodel.components.models.nemotron_v3.cache import NemotronHybridCache
        from nemo_automodel.components.models.nemotron_v3.layers import NemotronV3Attention

        attn = NemotronV3Attention(config, backend=backend).to(torch.bfloat16)
        batch_size, prompt_len = 2, 4
        cache = NemotronHybridCache(config, batch_size, torch.bfloat16, torch.device("cpu"))

        # Prefill
        hidden = torch.randn(batch_size, prompt_len, config.hidden_size, dtype=torch.bfloat16)
        out = attn(hidden, past_key_values=cache, layer_idx=0)
        assert out.shape == (batch_size, prompt_len, config.hidden_size)
        assert cache.get_seq_length(0) == prompt_len

        # Decode
        hidden_decode = torch.randn(batch_size, 1, config.hidden_size, dtype=torch.bfloat16)
        out = attn(hidden_decode, past_key_values=cache, layer_idx=0)
        assert out.shape == (batch_size, 1, config.hidden_size)
        assert cache.get_seq_length(0) == prompt_len + 1

    def test_generate_with_cache(self, config, backend):
        """End-to-end .generate() with cache (attention+mlp config, CPU)."""
        from transformers import PretrainedConfig

        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        hf_config = PretrainedConfig(is_encoder_decoder=False, eos_token_id=1, pad_token_id=0)
        for attr, val in vars(config).items():
            setattr(hf_config, attr, val)

        model = NemotronHForCausalLM(hf_config, backend=backend)
        model = model.to(torch.bfloat16)
        model.eval()

        batch_size, prompt_len, max_new_tokens = 1, 4, 3
        input_ids = torch.randint(2, config.vocab_size, (batch_size, prompt_len))

        output_ids = model.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False)

        assert output_ids.shape[0] == batch_size
        assert output_ids.shape[1] >= prompt_len
        assert output_ids.shape[1] <= prompt_len + max_new_tokens

    def test_generate_cache_vs_no_cache_deterministic(self, config, backend):
        """Verify greedy decode output matches between cached and uncached generation."""
        from transformers import PretrainedConfig

        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        hf_config = PretrainedConfig(is_encoder_decoder=False, eos_token_id=1, pad_token_id=0)
        for attr, val in vars(config).items():
            setattr(hf_config, attr, val)

        model = NemotronHForCausalLM(hf_config, backend=backend)
        model = model.to(torch.bfloat16)
        model.eval()

        batch_size, prompt_len, max_new_tokens = 1, 4, 5
        input_ids = torch.randint(2, config.vocab_size, (batch_size, prompt_len))

        # Cached generation (default path via prepare_inputs_for_generation)
        output_cached = model.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False)

        # Full-recompute reference: run the model manually step by step
        generated = input_ids.clone()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                out = model(generated, use_cache=False)
                next_token = out.logits[:, -1:, :].argmax(dim=-1)
                generated = torch.cat([generated, next_token], dim=1)
                if next_token.item() == hf_config.eos_token_id:
                    break

        # Both should produce the same tokens
        min_len = min(output_cached.shape[1], generated.shape[1])
        assert torch.equal(output_cached[:, :min_len], generated[:, :min_len])

    @pytest.mark.parametrize("pad_len", [0, 4])
    @pytest.mark.parametrize("prompt", ["input_ids", "inputs_embeds"])
    def test_generate_left_padded_batch_matches_rows_alone(self, config, backend, prompt, pad_len):
        """A left-padded row must generate the same logits as the row alone, in prefill and in every decode step."""
        _assert_padded_batch_matches_rows_alone(config, backend, pad_len, device="cpu", tolerance=1e-4, prompt=prompt)

    def test_right_padding_keeps_prefill_logits(self, config, backend):
        """Right padding comes after the real tokens, so their prefill logits must not change."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        config.torch_dtype = "float32"
        torch.manual_seed(0)
        model = NemotronHForCausalLM(config, backend=backend).to(torch.float32).eval()
        input_ids = torch.randint(2, config.vocab_size, (1, 8))
        attention_mask = torch.ones_like(input_ids)
        attention_mask[:, 5:] = 0

        with torch.no_grad():
            padded = model(**model.prepare_inputs_for_generation(input_ids, attention_mask=attention_mask)).logits
            alone = model(**model.prepare_inputs_for_generation(input_ids[:, :5])).logits
        assert torch.isfinite(padded).all()
        torch.testing.assert_close(padded[:, :5], alone, rtol=1e-4, atol=1e-4)

    def test_mamba_prefill_keeps_padding_out_of_the_scan(self, config, monkeypatch):
        """Padded positions must reach the SSM scan as zeros although the convolution has a bias.

        The Mamba kernels are replaced, so this runs with or without mamba_ssm and causal_conv1d installed.
        """
        import sys
        import types

        from nemo_automodel.components.models.nemotron_v3.cache import NemotronHybridCache
        from nemo_automodel.components.models.nemotron_v3.layers import NemotronV3Mamba2Mixer

        scan_inputs = []

        def causal_conv1d_fn(x, weight, bias, activation):
            out = torch.nn.functional.conv1d(x, weight[:, None], bias, padding=weight.shape[1] - 1, groups=x.shape[1])
            return torch.nn.functional.silu(out[..., : x.shape[-1]])

        def mamba_chunk_scan_combined(x, dt, A, B, C, **kwargs):
            scan_inputs.append(torch.cat([part.flatten(2) for part in (x, B, C)], dim=-1))
            return x, None

        for name, function in (
            ("causal_conv1d", causal_conv1d_fn),
            ("mamba_ssm.ops.triton.ssd_combined", mamba_chunk_scan_combined),
        ):
            module = types.ModuleType(name)
            setattr(module, function.__name__, function)
            monkeypatch.setitem(sys.modules, name, module)

        torch.manual_seed(0)
        mixer = NemotronV3Mamba2Mixer(config, layer_idx=0).to(torch.float32)
        monkeypatch.setattr(mixer.norm, "forward", lambda hidden_states, gate=None: hidden_states)
        assert mixer.conv1d.bias.abs().max() > 0

        pad_len, seq_len = 3, 8
        hidden = torch.randn(1, seq_len, config.hidden_size)
        attention_mask = torch.ones(1, seq_len, dtype=torch.long)
        attention_mask[:, :pad_len] = 0
        for states, mask in ((hidden, attention_mask), (hidden[:, pad_len:], None)):
            cache = NemotronHybridCache(config, 1, torch.float32, torch.device("cpu"))
            mixer(states, attention_mask=mask, past_key_values=cache, cache_position=torch.arange(states.shape[1]))

        padded, alone = scan_inputs
        assert (padded[:, :pad_len] == 0).all()
        torch.testing.assert_close(padded[:, pad_len:], alone)

    def test_cache_get_seq_length_empty(self, config):
        """Test get_seq_length returns 0 when cache is empty."""
        from nemo_automodel.components.models.nemotron_v3.cache import NemotronHybridCache

        cache = NemotronHybridCache(config, 1, torch.bfloat16, torch.device("cpu"))
        assert cache.get_seq_length() == 0

    def test_cache_reorder(self, config):
        """Test reorder_cache for beam search."""
        from nemo_automodel.components.models.nemotron_v3.cache import NemotronHybridCache

        batch_size = 3
        cache = NemotronHybridCache(config, batch_size, torch.float32, torch.device("cpu"))

        # Add some KV data
        layer_idx = 0
        k = torch.randn(batch_size, config.num_key_value_heads, 2, config.head_dim)
        v = torch.randn(batch_size, config.num_key_value_heads, 2, config.head_dim)
        cache.update(k, v, layer_idx)

        # Set distinctive conv states
        cache.conv_states[0] = (
            torch.arange(batch_size).float().view(batch_size, 1, 1).expand_as(cache.conv_states[0]).clone()
        )

        # Reorder: swap batch elements
        beam_idx = torch.tensor([2, 0, 1])
        cache.reorder_cache(beam_idx)

        assert cache.key_cache[0].shape[0] == batch_size
        # Verify conv_states were reordered
        assert cache.conv_states[0][0, 0, 0].item() == 2.0
        assert cache.conv_states[0][1, 0, 0].item() == 0.0
        assert cache.conv_states[0][2, 0, 0].item() == 1.0


try:
    import mamba_ssm  # noqa: F401

    _has_mamba_ssm = True
except ImportError:
    _has_mamba_ssm = False

skip_if_no_mamba = pytest.mark.skipif(
    not torch.cuda.is_available() or not _has_mamba_ssm, reason="CUDA and mamba_ssm required for Mamba cache tests"
)


class TestNemotronV3MambaCacheGPU:
    """Test Mamba layer cache paths on GPU (prefill + decode)."""

    @pytest.fixture
    def config(self):
        # mamba_num_heads=8 ensures projection_size (552) is a multiple of 8,
        # which avoids causal_conv1d stride-alignment errors when seq_len==1
        # produces degenerate strides from in_proj's .split() slices.
        return MockNemotronV3Config(
            layers_block_type=["mamba", "attention"],
            num_hidden_layers=2,
            mamba_num_heads=8,
        )

    @pytest.fixture
    def backend(self):
        return BackendConfig(
            linear="torch",
            attn="sdpa",
            rms_norm="torch",
            dispatcher="torch",
            fake_balanced_gate=False,
            enable_hf_state_dict_adapter=False,
        )

    @skip_if_no_mamba
    def test_mamba_block_training_path(self, config, backend):
        """Test Mamba block forward without cache (training path A)."""
        from nemo_automodel.components.models.nemotron_v3.layers import NemotronV3Block

        config.layers_block_type = ["mamba"]
        block = NemotronV3Block(config, layer_idx=0, moe_config=None, backend=backend)
        block = block.to(torch.bfloat16).cuda()

        batch_size, seq_len = 2, 8
        hidden = torch.randn(batch_size, seq_len, config.hidden_size, dtype=torch.bfloat16, device="cuda")
        out = block(hidden)
        assert out.shape == (batch_size, seq_len, config.hidden_size)

    @skip_if_no_mamba
    def test_mamba_mixer_prefill_decode(self, config, backend):
        """Test Mamba mixer prefill (path B) then decode (path C) with cache."""
        from nemo_automodel.components.models.nemotron_v3.cache import NemotronHybridCache
        from nemo_automodel.components.models.nemotron_v3.layers import NemotronV3Mamba2Mixer

        mixer = NemotronV3Mamba2Mixer(config, layer_idx=0).to(torch.bfloat16).cuda()

        batch_size, prompt_len = 2, 8
        cache = NemotronHybridCache(config, batch_size, torch.bfloat16, torch.device("cuda"))
        cache_position = torch.arange(prompt_len, device="cuda")

        # Prefill (path B)
        hidden = torch.randn(batch_size, prompt_len, config.hidden_size, dtype=torch.bfloat16, device="cuda")
        out = mixer(hidden, past_key_values=cache, cache_position=cache_position)
        assert out.shape == (batch_size, prompt_len, config.hidden_size)

        # Verify SSM state was stored (non-zero after prefill)
        assert cache.ssm_states[0].abs().sum() > 0

        # Decode (path C)
        cache.has_previous_state = True
        hidden_decode = torch.randn(batch_size, 1, config.hidden_size, dtype=torch.bfloat16, device="cuda")
        cache_position_decode = torch.tensor([prompt_len], device="cuda")
        out_decode = mixer(hidden_decode, past_key_values=cache, cache_position=cache_position_decode)
        assert out_decode.shape == (batch_size, 1, config.hidden_size)

    @skip_if_no_mamba
    def test_hybrid_model_with_mamba_generate(self, config, backend):
        """End-to-end .generate() with hybrid mamba+attention config on GPU."""
        from transformers import PretrainedConfig

        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        hf_config = PretrainedConfig(is_encoder_decoder=False, eos_token_id=1, pad_token_id=0)
        for attr, val in vars(config).items():
            setattr(hf_config, attr, val)

        model = NemotronHForCausalLM(hf_config, backend=backend)
        model = model.to(torch.bfloat16).cuda()
        model.eval()

        batch_size, prompt_len, max_new_tokens = 1, 4, 3
        input_ids = torch.randint(2, config.vocab_size, (batch_size, prompt_len), device="cuda")

        output_ids = model.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False)

        assert output_ids.shape[0] == batch_size
        assert output_ids.shape[1] >= prompt_len
        assert output_ids.shape[1] <= prompt_len + max_new_tokens

    @skip_if_no_mamba
    @pytest.mark.parametrize("pad_len", [0, 4])
    @pytest.mark.triton_autotune
    def test_hybrid_generate_left_padded_batch_matches_rows_alone(self, config, backend, pad_len):
        """The same check as the CPU test, with Mamba layers and the real kernels."""
        _assert_padded_batch_matches_rows_alone(config, backend, pad_len, device="cuda", tolerance=1e-3)

    # @skip_if_no_mamba
    @pytest.mark.skip
    def test_hybrid_model_generate_with_inputs_embeds_matches_manual_decode(self, config, backend):
        """Cached generate(inputs_embeds=...) should match full-recompute decoding."""
        from transformers import PretrainedConfig

        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        hf_config = PretrainedConfig(is_encoder_decoder=False, eos_token_id=1, pad_token_id=0)
        for attr, val in vars(config).items():
            setattr(hf_config, attr, val)

        model = NemotronHForCausalLM(hf_config, backend=backend)
        model = model.to(torch.bfloat16).cuda()
        model.eval()

        batch_size, prompt_len, max_new_tokens = 1, 4, 5
        input_ids = torch.randint(2, config.vocab_size, (batch_size, prompt_len), device="cuda")
        inputs_embeds = model.model.embed_tokens(input_ids).to(torch.bfloat16)
        attention_mask = torch.ones(batch_size, prompt_len, dtype=torch.long, device="cuda")

        output_cached = model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

        generated = input_ids.clone()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                out = model(generated, use_cache=False)
                next_token = out.logits[:, -1:, :].argmax(dim=-1)
                generated = torch.cat([generated, next_token], dim=1)
                if next_token.item() == hf_config.eos_token_id:
                    break

        expected_new_tokens = generated[:, prompt_len:]
        min_len = min(output_cached.shape[1], expected_new_tokens.shape[1])
        assert torch.equal(output_cached[:, :min_len], expected_new_tokens[:, :min_len])

    @skip_if_no_mamba
    def test_hybrid_mamba_cache_deterministic(self, config, backend):
        """Verify cached generation is deterministic for hybrid mamba+attention.

        Note: we do NOT compare cached vs uncached (use_cache=False) because
        the mamba mixer uses different CUDA kernels for the cached path
        (causal_conv1d + selective_state_update) vs the uncached path
        (mamba_split_conv1d_scan_combined).  These are mathematically
        equivalent but not bit-identical in bf16, causing token divergence.
        """
        from transformers import PretrainedConfig

        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        hf_config = PretrainedConfig(is_encoder_decoder=False, eos_token_id=1, pad_token_id=0)
        for attr, val in vars(config).items():
            setattr(hf_config, attr, val)

        model = NemotronHForCausalLM(hf_config, backend=backend)
        model = model.to(torch.bfloat16).cuda()
        model.eval()

        batch_size, prompt_len, max_new_tokens = 1, 4, 5
        input_ids = torch.randint(2, config.vocab_size, (batch_size, prompt_len), device="cuda")

        # Run generate twice — both should produce identical tokens
        output1 = model.generate(input_ids.clone(), max_new_tokens=max_new_tokens, do_sample=False)
        output2 = model.generate(input_ids.clone(), max_new_tokens=max_new_tokens, do_sample=False)

        assert torch.equal(output1, output2)


class TestNemotronV3ModelWithMoE:
    """Test NemotronV3Model with MoE layers."""

    @pytest.fixture
    def config(self):
        config = MockNemotronV3Config()
        config.layers_block_type = ["moe", "attention"]
        return config

    @pytest.fixture
    def backend(self):
        return BackendConfig(
            linear="torch",
            attn="sdpa",
            rms_norm="torch",
            dispatcher="torch",
            fake_balanced_gate=True,  # Use fake balanced gate for deterministic testing
            enable_hf_state_dict_adapter=False,
        )

    def test_moe_model_init(self, config, backend):
        """Test model with MoE layer initializes correctly."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)

        # First layer should be MoE
        assert model.layers["0"].block_type == "moe"
        assert hasattr(model.layers["0"].mixer, "experts")
        assert hasattr(model.layers["0"].mixer, "shared_experts")

    def test_moe_overrides_turn_on_gate_load_balancing(self, config, backend):
        """The pretraining recipe trains the gate with an auxiliary loss and the expert-bias update."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

        backend = BackendConfig(
            linear=backend.linear,
            attn=backend.attn,
            rms_norm=backend.rms_norm,
            dispatcher="torch",
            fake_balanced_gate=False,
            enable_hf_state_dict_adapter=False,
        )
        gate = NemotronHForCausalLM(config, backend).model.layers["0"].mixer.gate
        assert (gate.aux_loss_coeff, gate.bias_update_factor) == (0.0, 0.0)

        overrides = {"aux_loss_coeff": 1e-4, "gate_bias_update_factor": 1e-3}
        gate = NemotronHForCausalLM(config, backend, moe_overrides=overrides).model.layers["0"].mixer.gate
        assert (gate.aux_loss_coeff, gate.bias_update_factor) == (1e-4, 1e-3)

    def test_e_score_correction_bias_stays_fp32_after_dtype_cast(self, config, backend):
        """Nemotron v3 router correction bias must stay fp32 under bf16 storage casts."""
        from nemo_automodel.components.models.common.utils import cast_model_to_dtype
        from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM, NemotronV3Model

        backend = BackendConfig(
            linear=backend.linear,
            attn=backend.attn,
            rms_norm=backend.rms_norm,
            dispatcher="torch",
            fake_balanced_gate=False,
            enable_hf_state_dict_adapter=False,
        )
        base_model = NemotronV3Model(config, backend=backend)
        original_bias = torch.tensor([1.001, -2.003, 0.3333, 17.125], dtype=torch.float32)
        base_model.layers["0"].mixer.gate.e_score_correction_bias.copy_(original_bias)
        cast_model_to_dtype(base_model, torch.bfloat16)

        base_gate = base_model.layers["0"].mixer.gate
        assert base_model.embed_tokens.weight.dtype == torch.bfloat16
        assert base_model.layers["0"].mixer.experts.gate_and_up_projs.dtype == torch.bfloat16
        assert base_gate.e_score_correction_bias.dtype == torch.float32
        assert torch.equal(base_gate.e_score_correction_bias, original_bias)

        model = NemotronHForCausalLM(config, backend=backend)
        model.model.layers["0"].mixer.gate.e_score_correction_bias.copy_(original_bias)
        cast_model_to_dtype(model, torch.bfloat16)

        gate = model.model.layers["0"].mixer.gate
        state_dict = model.state_dict()
        assert model.model.embed_tokens.weight.dtype == torch.bfloat16
        assert model.model.layers["0"].mixer.experts.gate_and_up_projs.dtype == torch.bfloat16
        assert gate.e_score_correction_bias.dtype == torch.float32
        assert torch.equal(gate.e_score_correction_bias, original_bias)
        assert state_dict["model.layers.0.mixer.gate.e_score_correction_bias"].dtype == torch.float32
        assert torch.equal(state_dict["model.layers.0.mixer.gate.e_score_correction_bias"], original_bias)

    @skip_if_no_gpu
    def test_moe_model_forward(self, config, backend):
        """Test MoE model forward pass."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)
        model = model.to(torch.bfloat16)

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        output = model(input_ids)

        assert output.shape == (batch_size, seq_len, config.hidden_size)

    def test_moe_uses_relu2_activation(self, config, backend):
        """Test that MoE experts use relu2 activation."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)

        assert model.moe_config.expert_activation == "relu2"

        # Experts should use non-gated activation (up_projs instead of gate_and_up_projs)
        experts = model.layers["0"].mixer.experts
        # Non-gated experts have different weight shapes
        # gate_and_up_projs for non-gated has shape [n_experts, dim, inter_dim] instead of [n_experts, dim, 2*inter_dim]
        assert experts.gate_and_up_projs.shape[2] == config.moe_intermediate_size

    def test_moe_shared_experts_relu2(self, config, backend):
        """Test that shared experts use relu2 activation."""
        from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

        model = NemotronV3Model(config, backend=backend)

        shared_experts = model.layers["0"].mixer.shared_experts

        # Shared experts should not have gate_proj (relu2 is non-gated)
        assert shared_experts.gate_proj is None
        assert shared_experts.up_proj is not None


def test_response_only_hidden_states_match_dense_logits_and_keep_mtp():
    from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

    config = MockNemotronV3Config(torch_dtype="float32", num_nextn_predict_layers=1, mtp_hybrid_override_pattern="*")
    backend = BackendConfig(
        linear="torch", attn="sdpa", rms_norm="torch", dispatcher="torch", enable_hf_state_dict_adapter=False
    )
    model = NemotronHForCausalLM(config, backend=backend).float()
    model.train()
    ids = torch.tensor([[1, 2, 3, 4]])
    native_keys = set(model.state_dict())
    dense = model(ids, compute_mtp=False, output_hidden_states=True)
    native = model(ids, compute_logits=False, compute_mtp=False, output_hidden_states=True)
    assert native.logits.shape == (1, 4, 0)
    assert native.mtp_per_depth_h is None
    assert model.mtp is not None
    assert set(model.state_dict()) == native_keys
    torch.testing.assert_close(model.lm_head(native.hidden_states[-1]), dense.logits)
    native.hidden_states[-1].sum().backward()
    assert any(parameter.grad is not None for parameter in model.model.parameters())
    assert all(parameter.grad is None for parameter in model.mtp.parameters())


def test_parameter_freezing_survives_materialization_with_intrinsic_fp32(tmp_path):
    from nemo_automodel.components.checkpoint.checkpointing import Checkpointer
    from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

    backend = BackendConfig(
        linear="torch", attn="sdpa", rms_norm="torch", dispatcher="torch", enable_hf_state_dict_adapter=False
    )
    with torch.device("meta"):
        model = NemotronHForCausalLM(
            MockNemotronV3Config(torch_dtype="float32", layers_block_type=["mamba", "moe"]), backend=backend
        )
    before_buffers = {name: b.dtype for name, b in model.named_buffers()}
    from nemo_automodel.components.models.common.utils import prepare_frozen_parameters_for_sharding
    from nemo_automodel.components.utils.model_utils import FreezeConfig, apply_parameter_freezing

    apply_parameter_freezing(model, FreezeConfig(freeze_parameters=("model.layers.0.mixer.in_proj.weight",)))
    prepare_frozen_parameters_for_sharding(model, torch.bfloat16)
    before = {name: p.dtype for name, p in model.named_parameters()}
    Checkpointer.initialize_model_weights(model, torch.device("cpu"))
    assert {name: p.dtype for name, p in model.named_parameters()} == before
    assert all(not p.is_meta for p in model.parameters())
    assert dict(model.named_parameters())["model.layers.0.mixer._fp32_params.A_log"].dtype == torch.float32
    assert {name: b.dtype for name, b in model.named_buffers()} == before_buffers
    bias_name = next(name for name in before_buffers if name.endswith("e_score_correction_bias"))
    assert before_buffers[bias_name] == torch.float32
    intrinsic = "model.layers.0.mixer._fp32_params.A_log"
    values = torch.full_like(dict(model.named_parameters())[intrinsic], 0.1234567)
    bias_values = torch.full_like(dict(model.named_buffers())[bias_name], 0.2345678)
    from torch.distributed.checkpoint import load, save

    save({intrinsic: values, bias_name: bias_values}, checkpoint_id=tmp_path / "weights")
    targets = {intrinsic: dict(model.named_parameters())[intrinsic], bias_name: dict(model.named_buffers())[bias_name]}
    load(targets, checkpoint_id=tmp_path / "weights")
    torch.testing.assert_close(targets[intrinsic], values, rtol=0, atol=0)
    torch.testing.assert_close(targets[bias_name], bias_values, rtol=0, atol=0)
    assert targets[bias_name].dtype == torch.float32


@pytest.mark.cpu_only
def test_random_initialization_of_a_meta_built_model_sets_every_mamba_mixer_parameter():
    """A model built on the meta device keeps no constructor values; the production initializer supplies them."""
    from nemo_automodel.components.checkpoint.checkpointing import Checkpointer
    from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

    backend = BackendConfig(
        linear="torch", attn="sdpa", rms_norm="torch", dispatcher="torch", enable_hf_state_dict_adapter=False
    )
    config = MockNemotronV3Config(
        torch_dtype="float32", layers_block_type=["mamba", "moe"], mamba_num_heads=8, n_groups=2
    )
    with torch.device("meta"):
        model = NemotronHForCausalLM(config, backend=backend)
    Checkpointer.initialize_model_weights(model, torch.device("cpu"))

    mixer = model.model.layers["0"].mixer
    intermediate = config.mamba_num_heads * config.mamba_head_dim
    out_bound = 1.0 / math.sqrt(intermediate) / math.sqrt(config.num_hidden_layers)
    conv_bound = 1.0 / math.sqrt(config.conv_kernel)
    for name, weight, bound in (
        ("in_proj.weight", mixer.in_proj.weight, 1.0 / math.sqrt(config.hidden_size)),
        ("out_proj.weight", mixer.out_proj.weight, out_bound),
        ("conv1d.weight", mixer.conv1d.weight, conv_bound),
        ("conv1d.bias", mixer.conv1d.bias, conv_bound),
    ):
        # A uniform(-bound, bound) sample: inside the bound, with standard deviation bound / sqrt(3).
        assert float(weight.detach().abs().max()) <= bound, name
        assert float(weight.detach().std()) == pytest.approx(bound / math.sqrt(3), rel=0.2), name
    torch.testing.assert_close(mixer.norm.weight.detach(), torch.ones(intermediate))
    torch.testing.assert_close(mixer.D.detach(), torch.ones(config.mamba_num_heads))
    torch.testing.assert_close(mixer.A_log.detach(), torch.log(torch.arange(1, config.mamba_num_heads + 1).float()))
    step_size = torch.nn.functional.softplus(mixer.dt_bias.detach())
    assert float(step_size.min()) >= config.time_step_floor
    assert float(step_size.max()) <= config.time_step_max * 1.001


@skip_if_no_mamba
def test_first_backward_after_random_initialization_reaches_every_mamba_block_parameter():
    """Zero-filled storage stands in for a fresh allocation; the production initializer must make the block train."""
    from nemo_automodel.components.checkpoint.checkpointing import Checkpointer
    from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

    backend = BackendConfig(
        linear="torch", attn="sdpa", rms_norm="torch", dispatcher="torch", enable_hf_state_dict_adapter=False
    )
    config = MockNemotronV3Config(layers_block_type=["mamba", "attention"], mamba_num_heads=8, n_groups=2)
    model = NemotronHForCausalLM(config, backend=backend).to(torch.bfloat16).cuda()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    Checkpointer.initialize_model_weights(model, torch.device("cuda"))

    input_ids = torch.randint(0, config.vocab_size, (2, 16), device="cuda")
    logits = model(input_ids).logits
    assert torch.isfinite(logits).all()
    logits.float().square().mean().backward()

    mamba_block = dict(model.model.layers["0"].named_parameters())
    assert set(mamba_block) == {
        "norm.weight",
        "mixer.in_proj.weight",
        "mixer.conv1d.weight",
        "mixer.conv1d.bias",
        "mixer._fp32_params.dt_bias",
        "mixer._fp32_params.A_log",
        "mixer._fp32_params.D",
        "mixer.norm.weight",
        "mixer.out_proj.weight",
    }
    for name, parameter in mamba_block.items():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert float(parameter.grad.abs().max()) > 0.0, name


@skip_if_no_gpu
def test_factory_freezes_only_explicit_parameters_on_one_rank(tmp_path):
    """Unlisted parameters retain FP32 storage and trainability when FSDP is skipped."""
    from transformers import PretrainedConfig

    from nemo_automodel import NeMoAutoModelForCausalLM
    from nemo_automodel.components.utils.model_utils import FreezeConfig

    config = PretrainedConfig(**MockNemotronV3Config().to_dict())
    config.architectures = ["NemotronHForCausalLM"]
    model = NeMoAutoModelForCausalLM.from_config(
        config,
        backend=BackendConfig(linear="torch", attn="sdpa", rms_norm="torch", dispatcher="torch"),
        dtype=torch.float32,
        use_liger_kernel=False,
        use_sdpa_patching=False,
        attn_implementation="sdpa",
        freeze_config=FreezeConfig(freeze_parameters=("model.layers.0.norm.weight",)),
    )
    assert {name for name, p in model.named_parameters() if not p.requires_grad} == {"model.layers.0.norm.weight"}
    assert all(p.dtype == torch.float32 for p in model.parameters())
    ids = torch.tensor([[1, 2, 3]], device="cuda")
    output = model(ids)
    assert torch.isfinite(output.logits).all()
    output.logits.square().mean().backward()
    assert model.model.layers["0"].norm.weight.grad is None
    assert model.model.layers["1"].norm.weight.grad is not None


@skip_if_no_gpu
def test_factory_preserves_intrinsic_fp32_without_a_trainable_surface(tmp_path):
    from safetensors.torch import save_file
    from transformers import PretrainedConfig

    from nemo_automodel import NeMoAutoModelForCausalLM
    from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

    config = PretrainedConfig(**MockNemotronV3Config(layers_block_type=["mamba", "moe"]).to_dict())
    config.architectures = ["NemotronHForCausalLM"]
    config.name_or_path = str(tmp_path)
    backend = BackendConfig(
        linear="torch", attn="sdpa", rms_norm="torch", dispatcher="torch", enable_hf_state_dict_adapter=False
    )
    from nemo_automodel._transformers.model_init import local_torch_dtype

    with local_torch_dtype(torch.bfloat16, "NemotronHForCausalLM"):
        seed = NemotronHForCausalLM(config, backend=backend)
    seed.initialize_weights(dtype=torch.bfloat16)
    weights = {name: value.detach().clone() for name, value in seed.state_dict().items()}
    intrinsic = "model.layers.0.mixer._fp32_params.A_log"
    assert weights[intrinsic].dtype == torch.float32
    weights[intrinsic].fill_(0.1234567)
    bias_name = next(name for name in weights if name.endswith("e_score_correction_bias"))
    assert weights[bias_name].dtype == torch.float32
    assert weights["model.layers.0.norm.weight"].dtype == torch.bfloat16
    weights[bias_name].fill_(0.2345678)
    assert not torch.equal(weights[bias_name], weights[bias_name].bfloat16().float())
    save_file(weights, tmp_path / "model.safetensors")
    model = NeMoAutoModelForCausalLM.from_config(
        config,
        backend=backend,
        torch_dtype=torch.bfloat16,
        use_liger_kernel=False,
        use_sdpa_patching=False,
        attn_implementation="sdpa",
        load_base_model=True,
    )
    parameters = dict(model.named_parameters())
    assert parameters[intrinsic].dtype == torch.float32
    torch.testing.assert_close(parameters[intrinsic].detach().cpu(), weights[intrinsic], rtol=0, atol=0)
    bias = dict(model.named_buffers())[bias_name]
    assert bias.dtype == torch.float32
    torch.testing.assert_close(bias.detach().cpu(), weights[bias_name], rtol=0, atol=0)
    assert parameters["model.layers.0.norm.weight"].dtype == torch.bfloat16
    assert all(p.requires_grad for p in parameters.values())


def _per_layer_moe_config(**overrides) -> MockNemotronV3Config:
    """Config whose MoE layers declare their own shape in ``block_configs`` and have no global MoE fields."""
    config = MockNemotronV3Config(
        num_hidden_layers=3,
        layers_block_type=["moe", "attention", "moe"],
        block_configs=[
            {"block_type": "moe", "n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64},
            {"block_type": "attention"},
            {"block_type": "moe", "n_routed_experts": 6, "num_experts_per_tok": 3, "moe_intermediate_size": 96},
        ],
        **overrides,
    )
    for global_field in ("n_routed_experts", "num_experts_per_tok", "moe_intermediate_size"):
        delattr(config, global_field)
    return config


def _torch_backend() -> BackendConfig:
    return BackendConfig(
        linear="torch",
        attn="sdpa",
        rms_norm="torch",
        dispatcher="torch",
        fake_balanced_gate=False,
        enable_hf_state_dict_adapter=False,
    )


def test_model_builds_each_moe_layer_with_its_own_shape():
    from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

    model = NemotronV3Model(_per_layer_moe_config(), backend=_torch_backend())

    assert sorted(model.moe_config.layer_configs) == [0, 2]
    assert model.moe_config.routed_expert_counts == [4, 6]
    for layer_idx, n_experts, top_k, width in ((0, 4, 2, 64), (2, 6, 3, 96)):
        layer_config = model.moe_config.for_layer(layer_idx)
        assert layer_config.n_routed_experts == n_experts
        assert layer_config.n_activated_experts == top_k
        assert layer_config.moe_inter_dim == width
        assert layer_config.layer_configs is None
        experts = model.layers[str(layer_idx)].mixer.experts
        assert experts.gate_and_up_projs.shape == (n_experts, 256, width)
        assert experts.down_projs.shape == (n_experts, width, 256)


def test_model_with_global_moe_shape_has_no_layer_configs():
    from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

    config = MockNemotronV3Config(layers_block_type=["moe", "attention"])
    model = NemotronV3Model(config, backend=_torch_backend())

    assert model.moe_config.layer_configs is None
    assert model.moe_config.for_layer(0) is model.moe_config
    assert model.layers["0"].mixer.experts.gate_and_up_projs.shape[0] == config.n_routed_experts


def test_model_without_global_or_per_layer_moe_shape_raises():
    from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

    config = MockNemotronV3Config(layers_block_type=["moe", "attention"])
    del config.n_routed_experts

    with pytest.raises(AttributeError, match="n_routed_experts"):
        NemotronV3Model(config, backend=_torch_backend())


def test_model_reads_per_layer_moe_shape_from_block_config_objects():
    from types import SimpleNamespace

    from nemo_automodel.components.models.nemotron_v3.model import NemotronV3Model

    # The released config class turns each block_configs entry into an object with attributes.
    config = _per_layer_moe_config()
    config.block_configs = [SimpleNamespace(**block) for block in config.block_configs]
    model = NemotronV3Model(config, backend=_torch_backend())

    assert sorted(model.moe_config.layer_configs) == [0, 2]
    for layer_idx, n_experts, top_k, width in ((0, 4, 2, 64), (2, 6, 3, 96)):
        assert model.layers[str(layer_idx)].mixer.gate.topk == top_k
        experts = model.layers[str(layer_idx)].mixer.experts
        assert experts.gate_and_up_projs.shape == (n_experts, 256, width)
        assert experts.down_projs.shape == (n_experts, width, 256)
