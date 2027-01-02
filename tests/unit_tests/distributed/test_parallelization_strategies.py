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

"""Tests for model-owned parallelization implementations."""

import logging
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor.parallel import ColwiseParallel

from nemo_automodel._diffusers import parallelization as diffusers_parallelization
from nemo_automodel._diffusers.parallelization import HunyuanModelParallelizer, WanModelParallelizer
from nemo_automodel.components.distributed import FSDP2Config, MeshContext
from nemo_automodel.components.distributed import parallelizer as parallelizer_mod
from nemo_automodel.components.distributed.activation_checkpointing import sdpa_backend_snapshot_context_fn

# Import the components under test
from nemo_automodel.components.distributed.parallelizer import (
    ModelParallelizer,
    _extract_model_layers,
    fsdp2_strategy_parallelize,
)
from nemo_automodel.components.models.nemotron_v3 import parallelization as nemotron_parallelization
from nemo_automodel.components.models.nemotron_v3.parallelization import (
    NemotronHModelParallelizer,
    _decoder_blocks,
)
from nemo_automodel.components.models.qwen3_5 import parallelization as qwen3_5_parallelization
from nemo_automodel.components.models.qwen3_5.parallelization import Qwen3_5ModelParallelizer
from tests.utils.moe_config import make_moe_config


class MockModel(nn.Module):
    """Mock model for testing purposes."""

    def __init__(self, model_name="MockModel", num_attention_heads=8, num_key_value_heads=8):
        super().__init__()
        self.config = SimpleNamespace(
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            hidden_size=num_attention_heads * 8,
        )

        # Create mock model structure
        class MockInnerModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([self._create_mock_layer() for _ in range(2)])

            def _create_mock_layer(self):
                """Create a mock transformer layer."""
                layer = nn.Module()
                layer.mlp = nn.Linear(10, 10)
                return layer

        self.model = MockInnerModel()

        # Set the class name for strategy selection
        self.__class__.__name__ = model_name

    def forward(self, x):
        return x


class MockNemotronHModel(nn.Module):
    """Mock NemotronH model for testing."""

    def __init__(self):
        super().__init__()

        class MockSupports:
            def __init__(self, model):
                self.model = model
                self.supports_mtp_cp = True
                self.supports_mtp_cp_pp = False

            @property
            def mtp_enabled(self):
                return bool(getattr(getattr(self.model, "mtp_config", None), "enabled", False))

        self.supports = MockSupports(self)
        self.config = SimpleNamespace(
            num_attention_heads=8,
            num_key_value_heads=8,
        )

        # Create backbone structure specific to NemotronH
        class MockBackbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([self._create_mock_layer() for _ in range(2)])

            def _create_mock_layer(self):
                layer = nn.Module()
                # Use setattr to avoid linter issues with dynamic attributes
                setattr(layer, "block_type", "mlp")  # Set block type for NemotronH
                layer.mixer = nn.Module()
                layer.mixer.up_proj = nn.Linear(10, 10)
                layer.mixer.down_proj = nn.Linear(10, 10)
                return layer

        self.backbone = MockBackbone()
        self.__class__.__name__ = "NemotronHForCausalLM"

    def forward(self, x):
        return x


class MockNemotronV3Model(nn.Module):
    """Mock of the native Nemotron-V3 model: decoder blocks live in ``model.model.layers``
    as a ``ModuleDict`` (keyed "0".."N-1") and there is no ``backbone`` attribute."""

    def __init__(self, num_layers=4):
        super().__init__()

        class MockInner(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleDict()
                for i in range(num_layers):
                    layer = nn.Module()
                    setattr(layer, "block_type", "mlp" if i % 2 == 0 else "attention")
                    self.layers[str(i)] = layer

        self.model = MockInner()
        self.__class__.__name__ = "NemotronHForCausalLM"

    def forward(self, x):
        return x


class TestNemotronHLayoutResolution:
    """Both classes named ``NemotronHForCausalLM`` must resolve their decoder blocks
    without an AttributeError (AM-448): the HF model exposes ``backbone.layers``
    (``ModuleList``) and the native Nemotron-V3 model exposes ``model.layers``
    (``ModuleDict``)."""

    def test_helper_hf_backbone_modulelist(self):
        container, blocks = _decoder_blocks(MockNemotronHModel())
        assert isinstance(container, nn.ModuleList)
        assert len(blocks) == 2

    def test_helper_native_model_moduledict(self):
        container, blocks = _decoder_blocks(MockNemotronV3Model(num_layers=4))
        assert isinstance(container, nn.ModuleDict)
        assert len(blocks) == 4  # ordered values of the ModuleDict

    def test_extract_model_layers_native_has_no_backbone(self):
        # Regression for AM-448: the registry still lists "backbone.layers", but the native
        # model has no `backbone`; _reduce_attrs must skip it and resolve "model.layers"
        # instead of raising.
        assert len(_extract_model_layers(MockNemotronV3Model(num_layers=4))) == 4

    def test_extract_model_layers_hf_backbone(self):
        assert len(_extract_model_layers(MockNemotronHModel())) == 2


@pytest.fixture
def mock_device_mesh():
    """Create a mock device mesh for testing."""
    mesh = MagicMock(spec=DeviceMesh)
    mesh.device_type = "cuda"

    # Mock submeshes
    dp_replicate_mesh = MagicMock()
    dp_shard_mesh = MagicMock()
    tp_mesh = MagicMock()

    dp_replicate_mesh.size.return_value = 1
    dp_shard_mesh.size.return_value = 2
    tp_mesh.size.return_value = 1

    dp_replicate_mesh.ndim = 1
    dp_shard_mesh.ndim = 1
    tp_mesh.ndim = 1

    # Mesh dimension names used by parallelizer to check for optional submeshes (e.g. "cp")
    mesh.mesh_dim_names = ("dp_replicate", "dp_shard_cp", "tp")

    # Configure mesh access
    mesh.__getitem__.side_effect = lambda key: {
        "dp_replicate": dp_replicate_mesh,
        "dp_shard_cp": dp_shard_mesh,
        "tp": tp_mesh,
        ("dp_replicate", "dp_shard_cp"): dp_shard_mesh,  # Combined mesh
    }[key]

    return mesh, dp_replicate_mesh, dp_shard_mesh, tp_mesh


@pytest.fixture
def mock_distributed_env(monkeypatch):
    """Mock the distributed environment for strategy tests."""
    # Mock FSDP functions
    fully_shard_mock = MagicMock(side_effect=lambda model, **kwargs: model)
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer.fully_shard", fully_shard_mock, raising=False
    )

    # Mock tensor parallel functions
    parallelize_module_mock = MagicMock()
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer.parallelize_module", parallelize_module_mock, raising=False
    )

    # Mock checkpoint wrapper. Sub-module/whole-block wrapping now lives in
    # activation_checkpointing.py and calls that module's checkpoint_wrapper, so
    # patch it there too.
    checkpoint_wrapper_mock = MagicMock(side_effect=lambda x, **_kwargs: x)
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer.checkpoint_wrapper", checkpoint_wrapper_mock, raising=False
    )
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.activation_checkpointing.checkpoint_wrapper",
        checkpoint_wrapper_mock,
        raising=False,
    )

    # Mock the strategy-aware recursive FSDP walk.
    apply_fsdp_mock = MagicMock()
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer.apply_fsdp2_sharding_recursively",
        apply_fsdp_mock,
        raising=False,
    )

    # Mock grouped layer extraction, which is used for both sharding and AC scope filtering.
    extract_layer_groups_mock = MagicMock(return_value={"language": []})
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer._extract_model_layer_groups",
        extract_layer_groups_mock,
        raising=False,
    )

    # Mock _get_parallel_plan
    get_plan_mock = MagicMock(return_value={"test.layer": ColwiseParallel()})
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer._get_parallel_plan", get_plan_mock, raising=False
    )

    # Mock validate_tp_mesh
    validate_tp_mock = MagicMock()
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer.validate_tp_mesh", validate_tp_mock, raising=False
    )

    return {
        "fully_shard": fully_shard_mock,
        "parallelize_module": parallelize_module_mock,
        "checkpoint_wrapper": checkpoint_wrapper_mock,
        "apply_fsdp": apply_fsdp_mock,
        "extract_layer_groups": extract_layer_groups_mock,
        "get_plan": get_plan_mock,
        "validate_tp": validate_tp_mock,
    }


class TestModelParallelizer:
    """Test the shared ModelParallelizer implementation."""

    @pytest.fixture
    def strategy(self):
        """Create a ModelParallelizer instance."""
        return ModelParallelizer()

    def test_can_be_instantiated(self, strategy):
        """Test that ModelParallelizer can be instantiated."""
        assert isinstance(strategy, ModelParallelizer)

    def test_parallelize_method_signature(self, strategy):
        """Test that parallelize method has the correct signature."""
        method = strategy._apply
        assert callable(method)

        # Check that all required parameters are supported
        import inspect

        sig = inspect.signature(method)
        required_params = [
            "model",
            "device_mesh",
            "mp_policy",
            "offload_policy",
            "sequence_parallel",
            "activation_checkpointing",
            "activation_checkpointing_scope",
            "tp_shard_plan",
            "dp_replicate_mesh_name",
            "dp_shard_cp_mesh_name",
            "tp_mesh_name",
            "frozen_multimodal_sharding",
            "reapply_trainability",
        ]

        for param in required_params:
            assert param in sig.parameters

    def test_parallelize_basic_flow(self, strategy, mock_device_mesh, mock_distributed_env):
        """Test the basic dense FSDP2 flow of ModelParallelizer."""
        mesh, dp_replicate_mesh, dp_shard_mesh, tp_mesh = mock_device_mesh
        model = MockModel()

        # Call the strategy
        result = strategy._apply(
            model=model,
            device_mesh=mesh,
            sequence_parallel=False,
            activation_checkpointing=False,
        )

        # Verify the strategy was called correctly
        assert result is model  # Should return the same model

        # Verify key functions were called
        mock_distributed_env["extract_layer_groups"].assert_called_once_with(model)
        mock_distributed_env["apply_fsdp"].assert_called_once()
        mock_distributed_env["fully_shard"].assert_called()

    def test_fsdp_sharding_hook_forwards_the_positional_contract(
        self, strategy, mock_device_mesh, mock_distributed_env, monkeypatch
    ):
        """``_apply_fsdp_sharding`` hands ``apply_fsdp2_sharding_recursively`` its exact argument shape.

        Subclasses override the hook with the same signature, so a reordered positional
        argument here would silently misconfigure every strategy that does not.
        """
        mesh, _, _, _ = mock_device_mesh
        dp_mesh = MagicMock()
        monkeypatch.setattr(
            "nemo_automodel.components.distributed.parallelizer.get_fsdp_dp_mesh",
            lambda *_args, **_kwargs: dp_mesh,
        )
        model = MockModel()
        mp_policy = MagicMock()
        offload_policy = MagicMock()

        strategy._apply(
            model=model,
            device_mesh=mesh,
            mp_policy=mp_policy,
            offload_policy=offload_policy,
            enable_fsdp2_prefetch=False,
            fsdp2_backward_prefetch_depth=5,
            fsdp2_forward_prefetch_depth=4,
            reshard_after_forward=True,
        )

        mock_distributed_env["apply_fsdp"].assert_called_once_with(
            model,
            dp_mesh,
            mp_policy,
            offload_policy,
            False,
            5,
            4,
            True,
            model_parallelizer=strategy,
            frozen_multimodal_sharding="root",
            ignored_multimodal_params=set(),
        )
        assert mock_distributed_env["apply_fsdp"].call_args.args[1] is dp_mesh

    @pytest.mark.parametrize(
        ("reshard_after_forward", "expected_input_reshard", "expected_output_reshard"),
        [(None, True, False), (True, True, False), (False, False, False)],
    )
    def test_parallelize_splits_untied_input_and_output_embeddings(
        self,
        strategy,
        mock_device_mesh,
        mock_distributed_env,
        reshard_after_forward,
        expected_input_reshard,
        expected_output_reshard,
    ):
        """Untied trainable tables become separate FSDP units before the root."""
        mesh, _, _, _ = mock_device_mesh
        model = MockModel()
        model.model.embed_tokens = nn.Embedding(32, 10)
        model.lm_head = nn.Linear(10, 32, bias=False)
        model.get_input_embeddings = lambda: model.model.embed_tokens
        model.get_output_embeddings = lambda: model.lm_head

        strategy._apply(
            model=model,
            device_mesh=mesh,
            sequence_parallel=False,
            activation_checkpointing=False,
            reshard_after_forward=reshard_after_forward,
        )

        calls = mock_distributed_env["fully_shard"].call_args_list
        modules = [item.args[0] for item in calls]
        assert model.model.embed_tokens in modules
        assert model.lm_head in modules
        assert modules[-1] is model
        embed_call = next(item for item in calls if item.args[0] is model.model.embed_tokens)
        head_call = next(item for item in calls if item.args[0] is model.lm_head)
        assert embed_call.kwargs["reshard_after_forward"] is expected_input_reshard
        assert head_call.kwargs["reshard_after_forward"] is expected_output_reshard

    def test_parallelize_keeps_tied_embeddings_in_root(self, strategy, mock_device_mesh, mock_distributed_env):
        """Input/output parameters sharing storage must not acquire two FSDP owners."""
        mesh, _, _, _ = mock_device_mesh
        model = MockModel()
        model.config.tie_word_embeddings = True
        model.model.embed_tokens = nn.Embedding(32, 10)
        model.lm_head = nn.Linear(10, 32, bias=False)
        model.lm_head.weight = nn.Parameter(model.model.embed_tokens.weight.detach())
        assert model.lm_head.weight is not model.model.embed_tokens.weight
        assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
        model.get_input_embeddings = lambda: model.model.embed_tokens
        model.get_output_embeddings = lambda: model.lm_head

        strategy._apply(
            model=model,
            device_mesh=mesh,
            sequence_parallel=False,
            activation_checkpointing=False,
        )

        modules = [item.args[0] for item in mock_distributed_env["fully_shard"].call_args_list]
        assert model.model.embed_tokens not in modules
        assert model.lm_head not in modules
        assert modules[-1] is model

    def test_parallelize_keeps_frozen_embeddings_in_root(self, strategy, mock_device_mesh, mock_distributed_env):
        """Frozen tables do not need standalone gradient communication units."""
        mesh, _, _, _ = mock_device_mesh
        model = MockModel()
        model.model.embed_tokens = nn.Embedding(32, 10).requires_grad_(False)
        model.lm_head = nn.Linear(10, 32, bias=False).requires_grad_(False)
        model.get_input_embeddings = lambda: model.model.embed_tokens
        model.get_output_embeddings = lambda: model.lm_head

        strategy._apply(
            model=model,
            device_mesh=mesh,
            sequence_parallel=False,
            activation_checkpointing=False,
        )

        modules = [item.args[0] for item in mock_distributed_env["fully_shard"].call_args_list]
        assert model.model.embed_tokens not in modules
        assert model.lm_head not in modules
        assert modules[-1] is model

    def test_parallelize_with_tensor_parallel(self, strategy, mock_device_mesh, mock_distributed_env):
        """Test parallelization with tensor parallelism enabled."""
        mesh, dp_replicate_mesh, dp_shard_mesh, tp_mesh = mock_device_mesh
        tp_mesh.size.return_value = 2  # Enable TP

        model = MockModel()

        strategy._apply(
            model=model,
            device_mesh=mesh,
            sequence_parallel=False,
            activation_checkpointing=False,
        )

        # Should call validate_tp_mesh, _get_parallel_plan, and parallelize_module
        mock_distributed_env["validate_tp"].assert_called_once_with(model, tp_mesh)
        mock_distributed_env["get_plan"].assert_called_once()
        mock_distributed_env["parallelize_module"].assert_called_once()

    def test_trainability_rebind_runs_after_tp_and_before_fsdp(self, strategy, mock_device_mesh, mock_distributed_env):
        """FSDP captures the selector result on the post-TP hierarchy."""
        mesh, _, _, tp_mesh = mock_device_mesh
        tp_mesh.size.return_value = 2
        model = MockModel()
        events = []

        mock_distributed_env["parallelize_module"].side_effect = lambda *_args, **_kwargs: events.append("tp")
        mock_distributed_env["apply_fsdp"].side_effect = lambda *_args, **_kwargs: events.append("fsdp")

        strategy._apply(
            model=model,
            device_mesh=mesh,
            reapply_trainability=lambda _model: events.append("trainability"),
        )

        assert events == ["tp", "trainability", "fsdp"]

    def test_parallelize_with_activation_checkpointing(self, strategy, mock_device_mesh, mock_distributed_env):
        """Test parallelization with activation checkpointing enabled."""
        mesh, dp_replicate_mesh, dp_shard_mesh, tp_mesh = mock_device_mesh

        # Mock layers with all the attributes that get checkpointed
        mock_layer = nn.Module()
        mock_layer.mlp = nn.Linear(10, 10)
        mock_layer.self_attn = nn.Linear(10, 10)
        mock_layer.input_layernorm = nn.Linear(10, 10)
        mock_layer.post_attention_layernorm = nn.Linear(10, 10)
        mock_distributed_env["extract_layer_groups"].return_value = {"language": [mock_layer]}

        model = MockModel()

        strategy._apply(
            model=model,
            device_mesh=mesh,
            sequence_parallel=False,
            activation_checkpointing=True,
        )

        # Should apply checkpoint wrapper to all expected layer components
        checkpoint_wrapper_mock = mock_distributed_env["checkpoint_wrapper"]

        # Check that checkpoint_wrapper was called with all expected attributes
        expected_calls = [
            call(mock_layer.mlp, context_fn=sdpa_backend_snapshot_context_fn),
            call(mock_layer.self_attn, context_fn=sdpa_backend_snapshot_context_fn),
            call(mock_layer.input_layernorm),
            call(mock_layer.post_attention_layernorm),
        ]
        checkpoint_wrapper_mock.assert_has_calls(expected_calls, any_order=False)

    def test_parallelize_with_custom_mesh_names(self, strategy, mock_device_mesh, mock_distributed_env):
        """Test parallelization with custom mesh names."""
        mesh, dp_replicate_mesh, dp_shard_mesh, tp_mesh = mock_device_mesh

        # Update mesh mock to support custom names
        mesh.mesh_dim_names = ("custom_dp_replicate", "custom_dp_shard", "custom_tp")
        mesh.__getitem__.side_effect = lambda key: {
            "custom_dp_replicate": dp_replicate_mesh,
            "custom_dp_shard": dp_shard_mesh,
            "custom_tp": tp_mesh,
            ("custom_dp_replicate", "custom_dp_shard"): dp_shard_mesh,
        }[key]

        model = MockModel()

        strategy._apply(
            model=model,
            device_mesh=mesh,
            dp_replicate_mesh_name="custom_dp_replicate",
            dp_shard_cp_mesh_name="custom_dp_shard",
            tp_mesh_name="custom_tp",
        )

        # Verify mesh access used custom names
        expected_calls = [
            call("custom_tp"),
            call(("custom_dp_replicate", "custom_dp_shard")),
        ]
        mesh.__getitem__.assert_has_calls(expected_calls, any_order=True)

    def test_explicit_reshard_true_warns_with_pipeline_parallelism(
        self, strategy, mock_device_mesh, mock_distributed_env, monkeypatch, caplog
    ):
        """Explicit layer resharding overrides the PP default and should warn."""
        mesh, _, _, _ = mock_device_mesh
        pp_mesh = MagicMock()
        pp_mesh.size.return_value = 2
        dp_mesh = MagicMock()
        dp_mesh.mesh_dim_names = ("pp",)
        dp_mesh.__getitem__.side_effect = lambda key: {"pp": pp_mesh}[key]
        monkeypatch.setattr(parallelizer_mod, "get_fsdp_dp_mesh", lambda *args, **kwargs: dp_mesh)

        with caplog.at_level(logging.WARNING, logger=parallelizer_mod.__name__):
            strategy._apply(
                model=MockModel(),
                device_mesh=mesh,
                sequence_parallel=False,
                activation_checkpointing=False,
                reshard_after_forward=True,
            )

        assert "reshard_after_forward=True overrides the pipeline-parallel default" in caplog.text


class TestNemotronHModelParallelizer:
    """Test the NemotronHModelParallelizer class."""

    @pytest.fixture
    def strategy(self):
        """Create a NemotronHModelParallelizer instance."""
        return NemotronHModelParallelizer()

    @pytest.fixture
    def nemotron_model(self):
        """Create a mock NemotronH model."""
        return MockNemotronHModel()

    def test_can_be_instantiated(self, strategy):
        """Test that NemotronHModelParallelizer can be instantiated."""
        assert isinstance(strategy, NemotronHModelParallelizer)
        assert isinstance(strategy, ModelParallelizer)

    @pytest.mark.parametrize("mtp_enabled", [True, False])
    def test_configures_only_enabled_mtp_attention_and_mamba_for_cp(
        self,
        strategy,
        mock_device_mesh,
        nemotron_model,
        monkeypatch,
        mtp_enabled,
    ):
        """The strategy installs CP collectives only on enabled MTP blocks."""
        mesh, dp_replicate_mesh, dp_shard_mesh, tp_mesh = mock_device_mesh
        cp_group = object()
        cp_mesh = MagicMock()
        cp_mesh.size.return_value = 2
        cp_mesh.get_group.return_value = cp_group
        mesh.mesh_dim_names = ("dp_replicate", "dp_shard_cp", "cp", "tp")
        mesh.__getitem__.side_effect = lambda key: {
            "dp_replicate": dp_replicate_mesh,
            "dp_shard_cp": dp_shard_mesh,
            "cp": cp_mesh,
            "tp": tp_mesh,
            ("dp_replicate", "dp_shard_cp"): dp_shard_mesh,
        }[key]

        class FakeDotProductAttention(nn.Module):
            def __init__(self):
                super().__init__()
                self.set_context_parallel_group = MagicMock()

        attention_module = FakeDotProductAttention()
        attention_layer = nn.Module()
        attention_layer.block_type = "attention"
        attention_layer.mixer = nn.Module()
        attention_layer.mixer.attn_module = attention_module
        attention_module_2 = FakeDotProductAttention()
        attention_layer_2 = nn.Module()
        attention_layer_2.block_type = "attention"
        attention_layer_2.mixer = nn.Module()
        attention_layer_2.mixer.attn_module = attention_module_2

        mamba_layer = nn.Module()
        mamba_layer.block_type = "mamba"
        mamba_layer.mixer = nn.Module()
        mamba_layer.mixer.num_heads = 8
        mamba_layer.mixer.head_dim = 16
        mamba_layer.mixer.n_groups = 2
        mamba_layer.mixer.ssm_state_size = 64

        nemotron_model.mtp_config = SimpleNamespace(enabled=mtp_enabled)
        nemotron_model.mtp = nn.Module()
        nemotron_model.mtp.layers = nn.ModuleList([attention_layer, attention_layer_2, mamba_layer])

        transformer_engine = ModuleType("transformer_engine")
        transformer_engine.__path__ = []
        transformer_engine_pytorch = ModuleType("transformer_engine.pytorch")
        transformer_engine_pytorch.__path__ = []
        transformer_engine_attention = ModuleType("transformer_engine.pytorch.attention")
        transformer_engine_attention.DotProductAttention = FakeDotProductAttention
        monkeypatch.setitem(sys.modules, "transformer_engine", transformer_engine)
        monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", transformer_engine_pytorch)
        monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.attention", transformer_engine_attention)

        from nemo_automodel.components.distributed.context_parallel import mamba as mamba_module

        mamba_cp = object()
        mamba_cp_ctor = MagicMock(return_value=mamba_cp)
        monkeypatch.setattr(mamba_module, "MambaContextParallel", mamba_cp_ctor)
        cp_ranks = [0, 1]
        get_cp_ranks = MagicMock(return_value=cp_ranks)
        cp_stream = object()
        monkeypatch.setattr(nemotron_parallelization.torch.distributed, "get_process_group_ranks", get_cp_ranks)
        monkeypatch.setattr(nemotron_parallelization.torch.cuda, "Stream", lambda: cp_stream)
        monkeypatch.setattr(nemotron_parallelization, "fully_shard", lambda model, **_kwargs: model)
        monkeypatch.setattr(nemotron_parallelization, "fully_shard_by_dtype", lambda model, **_kwargs: model)

        strategy._apply(model=nemotron_model, device_mesh=mesh)

        if not mtp_enabled:
            attention_module.set_context_parallel_group.assert_not_called()
            attention_module_2.set_context_parallel_group.assert_not_called()
            mamba_cp_ctor.assert_not_called()
            assert not hasattr(mamba_layer.mixer, "cp")
            return

        attention_module.set_context_parallel_group.assert_called_once_with(
            cp_group,
            cp_ranks,
            cp_stream,
            cp_comm_type="p2p",
        )
        attention_module_2.set_context_parallel_group.assert_called_once_with(
            cp_group,
            cp_ranks,
            cp_stream,
            cp_comm_type="p2p",
        )
        get_cp_ranks.assert_called_once_with(cp_group)
        mamba_cp_ctor.assert_called_once_with(
            cp_group=cp_group,
            num_heads=8,
            head_dim=16,
            n_groups=2,
            d_state=64,
            mixer=mamba_layer.mixer,
        )
        assert mamba_layer.mixer.cp is mamba_cp

    def test_cp_mtp_pipeline_stage_raises_explicit_unsupported_topology(
        self,
        strategy,
        mock_device_mesh,
        nemotron_model,
        monkeypatch,
    ):
        """Every trimmed PP stage must fail before stage-specific CP wiring."""
        mesh, dp_replicate_mesh, dp_shard_mesh, tp_mesh = mock_device_mesh
        cp_group = object()
        cp_mesh = MagicMock()
        cp_mesh.size.return_value = 2
        cp_mesh.get_group.return_value = cp_group
        mesh.mesh_dim_names = ("dp_replicate", "dp_shard_cp", "cp", "tp")
        mesh.__getitem__.side_effect = lambda key: {
            "dp_replicate": dp_replicate_mesh,
            "dp_shard_cp": dp_shard_mesh,
            "cp": cp_mesh,
            "tp": tp_mesh,
            ("dp_replicate", "dp_shard_cp"): dp_shard_mesh,
        }[key]
        nemotron_model.mtp_config = SimpleNamespace(enabled=True)
        nemotron_model.mtp = None
        nemotron_model._is_pipeline_parallel_stage = lambda: True
        monkeypatch.setattr(
            nemotron_parallelization.torch.distributed, "get_process_group_ranks", lambda _group: [0, 1]
        )

        with pytest.raises(NotImplementedError, match="MTP with context and pipeline parallelism"):
            strategy.parallelize(nemotron_model, MeshContext(device_mesh=mesh, strategy_config=FSDP2Config()))

    def test_cp_raises_when_enabled_mtp_layers_are_unavailable(
        self,
        strategy,
        mock_device_mesh,
        nemotron_model,
        monkeypatch,
    ):
        mesh, dp_replicate_mesh, dp_shard_mesh, tp_mesh = mock_device_mesh
        cp_group = object()
        cp_mesh = MagicMock()
        cp_mesh.size.return_value = 2
        cp_mesh.get_group.return_value = cp_group
        mesh.mesh_dim_names = ("dp_replicate", "dp_shard_cp", "cp", "tp")
        mesh.__getitem__.side_effect = lambda key: {
            "dp_replicate": dp_replicate_mesh,
            "dp_shard_cp": dp_shard_mesh,
            "cp": cp_mesh,
            "tp": tp_mesh,
            ("dp_replicate", "dp_shard_cp"): dp_shard_mesh,
        }[key]
        nemotron_model.mtp_config = SimpleNamespace(enabled=True)
        nemotron_model.mtp = nn.Module()
        monkeypatch.setattr(
            nemotron_parallelization.torch.distributed, "get_process_group_ranks", lambda _group: [0, 1]
        )

        with pytest.raises(RuntimeError, match=r"MTP is enabled but model\.mtp\.layers is unavailable"):
            strategy._apply(model=nemotron_model, device_mesh=mesh)

    def test_cp_rejects_enabled_mtp_without_capability(
        self,
        strategy,
        mock_device_mesh,
        nemotron_model,
        monkeypatch,
    ):
        mesh, dp_replicate_mesh, dp_shard_mesh, tp_mesh = mock_device_mesh
        cp_mesh = MagicMock()
        cp_mesh.size.return_value = 2
        cp_mesh.get_group.return_value = object()
        mesh.mesh_dim_names = ("dp_replicate", "dp_shard_cp", "cp", "tp")
        mesh.__getitem__.side_effect = lambda key: {
            "dp_replicate": dp_replicate_mesh,
            "dp_shard_cp": dp_shard_mesh,
            "cp": cp_mesh,
            "tp": tp_mesh,
            ("dp_replicate", "dp_shard_cp"): dp_shard_mesh,
        }[key]
        nemotron_model.mtp_config = SimpleNamespace(enabled=True)
        nemotron_model.mtp = nn.Module()
        nemotron_model.mtp.layers = nn.ModuleList([nn.Module()])
        nemotron_model.supports.supports_mtp_cp = False
        monkeypatch.setattr(
            nemotron_parallelization.torch.distributed, "get_process_group_ranks", lambda _group: [0, 1]
        )

        with pytest.raises(RuntimeError, match="does not support MTP with context parallelism"):
            strategy.parallelize(nemotron_model, MeshContext(device_mesh=mesh, strategy_config=FSDP2Config()))

    def test_sequence_parallel_not_supported(self, strategy, mock_device_mesh, nemotron_model):
        """Test that sequence parallelism raises assertion error."""
        mesh, _, _, _ = mock_device_mesh

        with pytest.raises(ValueError, match="Sequence parallelism is not supported"):
            strategy._apply(
                model=nemotron_model,
                device_mesh=mesh,
                sequence_parallel=True,
            )

    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.fully_shard")
    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.fully_shard_by_dtype")
    def test_custom_tp_plan_not_supported(
        self,
        fully_shard,
        fully_shard_by_dtype,
        strategy,
        mock_device_mesh,
        nemotron_model,
        monkeypatch,
        mock_distributed_env,
    ):
        """Test that passing a custom plan logs info and proceeds (no exception)."""
        mesh, _, _, _ = mock_device_mesh
        fully_shard.side_effect = lambda model, **kwargs: model
        fully_shard_by_dtype.side_effect = lambda model, **kwargs: model
        # Ensure logger is enabled; capture logs
        import logging

        from nemo_automodel.components.distributed import parallelizer as parallelizer_mod

        logger = parallelizer_mod.logging.getLogger(parallelizer_mod.__name__)
        old_level = logger.level
        logger.setLevel(logging.DEBUG)
        try:
            result = strategy._apply(
                model=nemotron_model,
                device_mesh=mesh,
                tp_shard_plan={"test": ColwiseParallel()},
            )
            assert result is nemotron_model
        finally:
            logger.setLevel(old_level)

    @pytest.mark.parametrize("tp_size", [1, 2])
    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.parallelize_module")
    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.fully_shard")
    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.fully_shard_by_dtype")
    def test_nemotron_specific_parallelization(
        self,
        fully_shard,
        fully_shard_by_dtype,
        mock_parallelize_module,
        strategy,
        mock_device_mesh,
        nemotron_model,
        tp_size,
    ):
        """Test NemotronH-specific parallelization logic for tp_size 1 and 2."""
        mesh, _, dp_shard_mesh, tp_mesh = mock_device_mesh
        fully_shard.side_effect = lambda model, **kwargs: model
        fully_shard_by_dtype.side_effect = lambda model, **kwargs: model
        tp_mesh.size.return_value = tp_size

        strategy._apply(
            model=nemotron_model,
            device_mesh=mesh,
            activation_checkpointing=False,
        )

        if tp_size == 1:
            # No TP parallelization when tp_size == 1
            assert mock_parallelize_module.call_count == 0
        else:
            # Should call parallelize_module for model-level TP plan
            expected_calls = (
                len([layer for layer in nemotron_model.backbone.layers if layer.block_type == "mlp"]) + 1
            )  # +1 for model level
            assert mock_parallelize_module.call_count == expected_calls

        # Should call fully_shard for each layer and the root model regardless of TP size
        expected_fully_shard_calls = len(nemotron_model.backbone.layers) + 1  # +1 for root
        assert fully_shard_by_dtype.call_count + fully_shard.call_count == expected_fully_shard_calls

    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.fully_shard")
    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.fully_shard_by_dtype")
    def test_threads_reshard_after_forward_to_layer_sharding(
        self,
        fully_shard_by_dtype,
        fully_shard,
        strategy,
        mock_device_mesh,
        nemotron_model,
    ):
        """Nemotron layers must honor explicit FSDP reshard overrides."""
        mesh, _, _, _ = mock_device_mesh
        fully_shard.side_effect = lambda model, **kwargs: model
        fully_shard_by_dtype.side_effect = lambda model, **kwargs: model

        strategy._apply(
            model=nemotron_model,
            device_mesh=mesh,
            activation_checkpointing=False,
            reshard_after_forward=True,
        )

        for call_args in fully_shard_by_dtype.call_args_list:
            assert call_args.kwargs["reshard_after_forward"] is True

    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.checkpoint_wrapper")
    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.fully_shard")
    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.fully_shard_by_dtype")
    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.parallelize_module")
    def test_activation_checkpointing(
        self,
        mock_parallelize,
        mock_fully_shard,
        mock_fully_shard_by_dtype,
        mock_checkpoint,
        strategy,
        mock_device_mesh,
        nemotron_model,
    ):
        """Test activation checkpointing for NemotronH models."""
        mesh, _, dp_shard_mesh, tp_mesh = mock_device_mesh
        mock_fully_shard.side_effect = lambda model, **kwargs: model
        mock_fully_shard_by_dtype.side_effect = lambda model, **kwargs: model
        mock_checkpoint.side_effect = lambda x: x

        # Add a mamba layer to test mamba checkpointing
        mamba_layer = nn.Module()
        setattr(mamba_layer, "block_type", "mamba")
        nemotron_model.backbone.layers.append(mamba_layer)

        strategy._apply(
            model=nemotron_model,
            device_mesh=mesh,
            activation_checkpointing=True,
        )

        # Should apply checkpoint wrapper to both MLP and Mamba layers
        expected_checkpoint_calls = 3  # 2 MLP (from MockNemotronHModel) + 1 Mamba layer
        assert mock_checkpoint.call_count == expected_checkpoint_calls

    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.fully_shard")
    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.fully_shard_by_dtype")
    def test_activation_checkpointing_native_layout_wraps_every_block(
        self,
        mock_fully_shard_by_dtype,
        mock_fully_shard,
        strategy,
        mock_device_mesh,
    ):
        """Without EP, native Nemotron-V3 checkpoints attention and MoE blocks too, like the EP path."""
        mesh, _, _, _ = mock_device_mesh
        mock_fully_shard.side_effect = lambda model, **kwargs: model
        mock_fully_shard_by_dtype.side_effect = lambda model, **kwargs: model
        block_types = ["mamba", "moe", "attention", "mlp"]
        model = MockNemotronV3Model(num_layers=len(block_types))
        for layer, block_type in zip(model.model.layers.values(), block_types):
            setattr(layer, "block_type", block_type)
        model.config = SimpleNamespace(hidden_size=8)
        model.model.moe_config = make_moe_config(n_routed_experts=4, dim=8, moe_inter_dim=16)

        strategy._apply(model=model, device_mesh=mesh, activation_checkpointing=True)

        blocks = list(model.model.layers.values())
        assert all(isinstance(block, CheckpointWrapper) for block in blocks)
        assert [block._checkpoint_wrapped_module.block_type for block in blocks] == block_types

    @pytest.mark.parametrize("activation_checkpointing", [True, "selective"])
    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.fully_shard")
    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.fully_shard_by_dtype")
    def test_activation_checkpointing_native_dense_layout_wraps_every_block(
        self,
        mock_fully_shard_by_dtype,
        mock_fully_shard,
        activation_checkpointing,
        strategy,
        mock_device_mesh,
    ):
        """Dense native Nemotron-H (Nano 4B/9B/12B) has moe_config=None and no expert-count config fields."""
        mesh, _, _, _ = mock_device_mesh
        mock_fully_shard.side_effect = lambda model, **kwargs: model
        mock_fully_shard_by_dtype.side_effect = lambda model, **kwargs: model
        block_types = ["mamba", "attention", "mlp", "mamba"]
        model = MockNemotronV3Model(num_layers=len(block_types))
        for layer, block_type in zip(model.model.layers.values(), block_types):
            setattr(layer, "block_type", block_type)
        model.config = SimpleNamespace(hidden_size=8)
        model.model.moe_config = None

        strategy._apply(model=model, device_mesh=mesh, activation_checkpointing=activation_checkpointing)

        blocks = list(model.model.layers.values())
        assert all(isinstance(block, CheckpointWrapper) for block in blocks)
        assert [block._checkpoint_wrapped_module.block_type for block in blocks] == block_types


class _MockQwen35Model(nn.Module):
    """Minimal Qwen3.5-shaped model: a decoder ``layers`` list under ``model``."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_attention_heads=8, num_key_value_heads=8, hidden_size=64)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Linear(10, 10), nn.Linear(10, 10)])


class TestQwen3_5ModelParallelizer:
    """Test the Qwen3.5 dtype-based model parallelizer."""

    @pytest.fixture
    def strategy(self):
        """Create a Qwen3_5ModelParallelizer instance."""
        return Qwen3_5ModelParallelizer()

    @pytest.mark.parametrize(
        "frozen_multimodal_sharding, expected_ignored, expected_vision_sharded",
        [
            ("tower", False, False),
            ("root", False, False),
            ("per_layer", False, True),
            ("replicate", True, False),
        ],
    )
    @patch("nemo_automodel.components.distributed.parallelizer.fully_shard")
    @patch("nemo_automodel.components.models.qwen3_5.parallelization.fully_shard_by_dtype")
    def test_frozen_multimodal_modules_are_not_separately_sharded(
        self,
        fully_shard_by_dtype,
        fully_shard,
        strategy,
        mock_device_mesh,
        frozen_multimodal_sharding,
        expected_ignored,
        expected_vision_sharded,
    ):
        """Qwen3.5 Dense keeps the frozen tower in the root by default and honors explicit policies."""

        class MockQwen35Inner(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([nn.Linear(10, 10)])
                self.vision_tower = nn.Module()
                self.vision_tower.layers = nn.ModuleList([nn.Linear(10, 10)])

        class MockQwen35Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(num_attention_heads=8, num_key_value_heads=8, hidden_size=64)
                self.model = MockQwen35Inner()

        mesh, _, _, _ = mock_device_mesh
        model = MockQwen35Model()
        for param in model.model.vision_tower.parameters():
            param.requires_grad_(False)
        frozen_vision_params = set(model.model.vision_tower.parameters())
        fully_shard.side_effect = lambda model, **kwargs: model
        fully_shard_by_dtype.side_effect = lambda model, *args, **kwargs: model

        result = strategy._apply(
            model=model,
            device_mesh=mesh,
            frozen_multimodal_sharding=frozen_multimodal_sharding,
        )

        sharded_by_dtype = [call_args.args[0] for call_args in fully_shard_by_dtype.call_args_list]
        assert result is model
        assert model.model.layers[0] in sharded_by_dtype
        assert (model.model.vision_tower.layers[0] in sharded_by_dtype) is expected_vision_sharded
        root_kwargs = fully_shard.call_args_list[-1].kwargs
        if expected_ignored:
            assert root_kwargs["ignored_params"] == frozen_vision_params
        else:
            assert "ignored_params" not in root_kwargs

    @patch("nemo_automodel.components.distributed.parallelizer.fully_shard")
    @patch("nemo_automodel.components.models.qwen3_5.parallelization.fully_shard_by_dtype")
    def test_dtype_sharding_does_not_mutate_module_globals(
        self,
        fully_shard_by_dtype,
        fully_shard,
        strategy,
        mock_device_mesh,
    ):
        """Qwen3.5 overrides sharding through a subclass hook, not the module global.

        The override used to be installed by rebinding
        ``parallelizer.apply_fsdp2_sharding_recursively`` for the duration of the call,
        which any concurrent or nested parallelize of another model would have picked
        up. Assert the global is untouched *while* Qwen3.5 shards, not just after.
        """
        mesh, _, _, _ = mock_device_mesh
        default_walk = parallelizer_mod.apply_fsdp2_sharding_recursively
        observed = []

        def record(module, *args, **kwargs):
            observed.append(parallelizer_mod.apply_fsdp2_sharding_recursively)
            return module

        fully_shard.side_effect = lambda model, **kwargs: model
        fully_shard_by_dtype.side_effect = record

        strategy._apply(model=_MockQwen35Model(), device_mesh=mesh)

        assert observed, "expected the dtype-aware sharder to run"
        assert all(fn is default_walk for fn in observed)
        assert parallelizer_mod.apply_fsdp2_sharding_recursively is default_walk

    def test_dtype_walk_uses_sidecar_sharder(self, strategy, mock_device_mesh, monkeypatch):
        """The sidecar's sharding methods own decoder-layer and root wrapping."""
        mesh, _, _, _ = mock_device_mesh
        model = _MockQwen35Model()
        custom_fully_shard = MagicMock(side_effect=lambda module, **_kwargs: module)
        fully_shard_by_dtype = MagicMock(side_effect=lambda module, *_args, **_kwargs: module)
        monkeypatch.setattr(strategy, "_fully_shard_module", custom_fully_shard)
        monkeypatch.setattr(qwen3_5_parallelization, "fully_shard_by_dtype", fully_shard_by_dtype)

        result = strategy._apply(model=model, device_mesh=mesh)

        assert result is model
        layer_calls = fully_shard_by_dtype.call_args_list
        assert [call.args[0] for call in layer_calls] == list(model.model.layers)
        assert all(call.kwargs["model_parallelizer"] is strategy for call in layer_calls)
        assert custom_fully_shard.call_args_list[-1].args[0] is model


@pytest.mark.parametrize("pp_size, cp_size, mtp_enabled", [(1, 2, True), (2, 1, True), (2, 2, False)])
def test_qwen35_mtp_allows_supported_topologies(pp_size, cp_size, mtp_enabled, monkeypatch):
    model = nn.Module()
    model.supports = SimpleNamespace(mtp_enabled=mtp_enabled, supports_mtp_cp=True, supports_mtp_cp_pp=False)
    mesh = MagicMock(spec=DeviceMesh)
    mesh.mesh_dim_names = ("pp", "cp")
    submeshes = {name: MagicMock() for name in mesh.mesh_dim_names}
    submeshes["pp"].size.return_value = pp_size
    submeshes["cp"].size.return_value = cp_size
    mesh.__getitem__.side_effect = submeshes.__getitem__
    monkeypatch.setattr(ModelParallelizer, "_apply", lambda self, model, *args, **kwargs: model)

    assert Qwen3_5ModelParallelizer()._apply(model, mesh) is model
    if cp_size > 1:
        assert model.cp_mesh is submeshes["cp"]
    else:
        assert not hasattr(model, "cp_mesh")


class TestModelSidecars:
    """Model-specific parallelizers are owned by their model classes."""

    def test_nemotron_sidecar_is_specialized(self):
        assert isinstance(nemotron_parallelization.PARALLELIZER, NemotronHModelParallelizer)

    def test_qwen35_sidecar_is_specialized(self):
        assert isinstance(qwen3_5_parallelization.PARALLELIZER, Qwen3_5ModelParallelizer)


class TestWanModelParallelizer:
    """Tests for WanModelParallelizer."""

    @pytest.fixture
    def wan_strategy(self):
        return WanModelParallelizer()

    @pytest.fixture
    def wan_model(self):
        class ConditionEmbedder(nn.Module):
            def __init__(self):
                super().__init__()
                self.text_embedder = nn.Linear(8, 8)
                self.time_embedder = nn.Linear(8, 8)
                self.time_proj = nn.Linear(8, 8)

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.ffn = nn.Linear(8, 8)

        class WanModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.condition_embedder = ConditionEmbedder()
                self.blocks = nn.ModuleList([Block(), Block()])
                self.proj_out = nn.Linear(8, 8)

        return WanModel()

    @pytest.fixture
    def mesh_tp1(self):
        mesh = MagicMock()
        tp_mesh = MagicMock()
        tp_mesh.size.return_value = 1
        dp_mesh = MagicMock()
        mesh.__getitem__.side_effect = lambda key: {
            "tp": tp_mesh,
            ("dp_replicate", "dp_shard_cp"): dp_mesh,
        }[key]
        return mesh, dp_mesh, tp_mesh

    @pytest.fixture
    def mesh_tp2(self):
        mesh = MagicMock()
        tp_mesh = MagicMock()
        tp_mesh.size.return_value = 2
        dp_mesh = MagicMock()
        mesh.__getitem__.side_effect = lambda key: {
            "tp": tp_mesh,
            ("dp_replicate", "dp_shard_cp"): dp_mesh,
        }[key]
        return mesh, dp_mesh, tp_mesh

    def _mock_env(self, monkeypatch, dp_mesh_sentinel=None):
        # Mock get_fsdp_dp_mesh to return the known dp_mesh sentinel from the fixture,
        # so we can assert the correct mesh is forwarded to apply_fsdp.
        if dp_mesh_sentinel is not None:
            monkeypatch.setattr(
                "nemo_automodel._diffusers.parallelization.get_fsdp_dp_mesh",
                lambda mesh, *a, **kw: dp_mesh_sentinel,
            )

        fully_shard_mock = MagicMock(side_effect=lambda model, **kwargs: model)
        monkeypatch.setattr(
            "nemo_automodel._diffusers.parallelization.fully_shard",
            fully_shard_mock,
            raising=False,
        )

        apply_fsdp_mock = MagicMock()
        monkeypatch.setattr(
            "nemo_automodel._diffusers.parallelization.apply_fsdp2_sharding_recursively",
            apply_fsdp_mock,
            raising=False,
        )

        parallelize_module_mock = MagicMock(side_effect=lambda module, *_args, **_kwargs: module)
        monkeypatch.setattr(
            "nemo_automodel._diffusers.parallelization.parallelize_module",
            parallelize_module_mock,
            raising=False,
        )

        return {
            "fully_shard": fully_shard_mock,
            "apply_fsdp": apply_fsdp_mock,
            "parallelize_module": parallelize_module_mock,
        }

    def test_no_tp_when_group_size_is_one(self, wan_strategy, wan_model, mesh_tp1, monkeypatch):
        mesh, dp_mesh, tp_mesh = mesh_tp1
        env = self._mock_env(monkeypatch, dp_mesh_sentinel=dp_mesh)

        result = wan_strategy._apply(model=wan_model, device_mesh=mesh)

        # No TP calls when tp size == 1
        env["parallelize_module"].assert_not_called()
        # FSDP still applies
        env["apply_fsdp"].assert_called_once()
        env["fully_shard"].assert_called()
        assert result is wan_model

    def test_tp_applied_to_condition_blocks_and_proj(self, wan_strategy, wan_model, mesh_tp2, monkeypatch):
        mesh, dp_mesh, tp_mesh = mesh_tp2
        env = self._mock_env(monkeypatch, dp_mesh_sentinel=dp_mesh)

        result = wan_strategy._apply(model=wan_model, device_mesh=mesh)

        # parallelize_module should be called for text_embedder, time_embedder, time_proj, each block.ffn, and proj_out
        # There are 2 blocks with ffn → 2 calls + 3 condition embedder + 1 proj_out = 6
        assert env["parallelize_module"].call_count == 6
        # FSDP applied with the correct dp_mesh
        from unittest.mock import ANY

        env["apply_fsdp"].assert_called_once_with(wan_model, dp_mesh, ANY, None, True, 2, 1)
        env["fully_shard"].assert_called()
        assert result is wan_model

    def test_exceptions_in_tp_paths_are_logged_and_ignored(
        self, wan_strategy, wan_model, mesh_tp2, monkeypatch, caplog
    ):
        mesh, dp_mesh, tp_mesh = mesh_tp2
        self._mock_env(monkeypatch, dp_mesh_sentinel=dp_mesh)

        # Make parallelize_module raise once to hit logging branches
        calls = {"count": 0}

        def flaky_parallelize(module, *_args, **_kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("boom")
            return module

        flaky_mock = MagicMock(side_effect=flaky_parallelize)
        monkeypatch.setattr(
            "nemo_automodel._diffusers.parallelization.parallelize_module",
            flaky_mock,
            raising=False,
        )

        caplog.set_level(logging.WARNING)
        result = wan_strategy._apply(model=wan_model, device_mesh=mesh)

        # We should have logged a warning from one of the try/excepts
        assert "Wan strategy: failed" in caplog.text
        # Continue to finish and shard
        assert result is wan_model

    def test_custom_mesh_names(self, wan_strategy, wan_model, monkeypatch):
        mesh = MagicMock()
        mesh.mesh_dim_names = ("custom_dp_repl", "custom_dp_shard", "custom_tp")
        tp_mesh = MagicMock()
        tp_mesh.size.return_value = 2
        dp_mesh = MagicMock()
        env = self._mock_env(monkeypatch, dp_mesh_sentinel=dp_mesh)
        mesh.__getitem__.side_effect = lambda key: {
            "custom_tp": tp_mesh,
            ("custom_dp_repl", "custom_dp_shard"): dp_mesh,
        }[key]

        result = wan_strategy._apply(
            model=wan_model,
            device_mesh=mesh,
            dp_replicate_mesh_name="custom_dp_repl",
            dp_shard_cp_mesh_name="custom_dp_shard",
            tp_mesh_name="custom_tp",
        )

        # Ensure FSDP used the dp_mesh we provided via custom names
        from unittest.mock import ANY

        env["apply_fsdp"].assert_called_once_with(wan_model, dp_mesh, ANY, None, True, 2, 1)
        assert result is wan_model


class TestHunyuanModelParallelizer:
    """Tests for HunyuanModelParallelizer."""

    @pytest.fixture
    def hunyuan_strategy(self):
        return HunyuanModelParallelizer()

    @pytest.fixture
    def hunyuan_model(self):
        model = nn.Module()
        model.transformer_blocks = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
        return model

    def test_passes_prefetch_options_to_recursive_fsdp(self, hunyuan_strategy, hunyuan_model, monkeypatch):
        mesh = MagicMock()
        dp_mesh = MagicMock()
        monkeypatch.setattr(
            "nemo_automodel._diffusers.parallelization.get_fsdp_dp_mesh",
            lambda *_args, **_kwargs: dp_mesh,
        )
        checkpoint_wrapper_mock = MagicMock(side_effect=lambda module, **_kwargs: module)
        apply_fsdp_mock = MagicMock()
        fully_shard_mock = MagicMock(side_effect=lambda model, **_kwargs: model)
        monkeypatch.setattr(
            "nemo_automodel._diffusers.parallelization.checkpoint_wrapper",
            checkpoint_wrapper_mock,
            raising=False,
        )
        monkeypatch.setattr(
            "nemo_automodel._diffusers.parallelization.apply_fsdp2_sharding_recursively",
            apply_fsdp_mock,
            raising=False,
        )
        monkeypatch.setattr(
            "nemo_automodel._diffusers.parallelization.fully_shard",
            fully_shard_mock,
            raising=False,
        )

        result = hunyuan_strategy._apply(
            model=hunyuan_model,
            device_mesh=mesh,
            enable_fsdp2_prefetch=False,
            fsdp2_backward_prefetch_depth=5,
            fsdp2_forward_prefetch_depth=4,
        )

        from unittest.mock import ANY

        assert result is hunyuan_model
        assert checkpoint_wrapper_mock.call_count == 2
        apply_fsdp_mock.assert_called_once_with(hunyuan_model, dp_mesh, ANY, None, False, 5, 4)
        fully_shard_mock.assert_called_once()


class TestFsdp2StrategyParallelizeIntegration:
    """Test the main fsdp2_strategy_parallelize function with the new strategy pattern."""

    def test_delegates_to_strategy(self, mock_device_mesh, mock_distributed_env):
        """Test that fsdp2_strategy_parallelize delegates to the appropriate strategy."""
        mesh, _, _, _ = mock_device_mesh

        # Test with regular model (should use default strategy)
        model = MockModel("RegularModel")

        with patch(
            "nemo_automodel.components.distributed.fsdp2.fsdp2_sharding_enabled",
            return_value=True,
        ):
            result = fsdp2_strategy_parallelize(
                model=model,
                device_mesh=mesh,
                sequence_parallel=False,
                activation_checkpointing=False,
            )

        assert result is model
        # Verify that default strategy functions were called
        mock_distributed_env["extract_layer_groups"].assert_called_once_with(model)

    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.parallelize_module")
    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.fully_shard")
    @patch("nemo_automodel.components.models.nemotron_v3.parallelization.fully_shard_by_dtype")
    def test_delegates_to_nemotron_strategy(
        self, fully_shard, fully_shard_by_dtype, mock_parallelize_module, mock_device_mesh
    ):
        """Test that fsdp2_strategy_parallelize uses NemotronH strategy for NemotronH models."""
        mesh, _, _, _ = mock_device_mesh
        fully_shard.side_effect = lambda model, **kwargs: model
        fully_shard_by_dtype.side_effect = lambda model, **kwargs: model
        model = MockNemotronHModel()
        with (
            patch.object(type(model), "parallelizer", nemotron_parallelization.PARALLELIZER, create=True),
            patch(
                "nemo_automodel.components.distributed.fsdp2.fsdp2_sharding_enabled",
                return_value=True,
            ),
        ):
            result = fsdp2_strategy_parallelize(
                model=model,
                device_mesh=mesh,
                sequence_parallel=False,
                activation_checkpointing=False,
            )

        assert result is model
        fully_shard.assert_called()

    def test_backward_compatibility_arguments(self, mock_device_mesh, mock_distributed_env):
        """Test that all original function arguments are still supported."""
        mesh, _, _, _ = mock_device_mesh
        model = MockModel("RegularModel")

        # Test with all possible arguments
        with patch(
            "nemo_automodel.components.distributed.fsdp2.fsdp2_sharding_enabled",
            return_value=True,
        ):
            result = fsdp2_strategy_parallelize(
                model=model,
                device_mesh=mesh,
                mp_policy=None,
                offload_policy=None,
                sequence_parallel=False,
                activation_checkpointing=True,
                tp_shard_plan=None,
                dp_replicate_mesh_name="dp_replicate",
                dp_shard_cp_mesh_name="dp_shard_cp",
                tp_mesh_name="tp",
            )

        assert result is model

    def test_preserves_function_signature(self):
        """Test that the main function preserves its original signature."""
        import inspect

        sig = inspect.signature(fsdp2_strategy_parallelize)

        # Check that all expected parameters are present
        expected_params = [
            "model",
            "device_mesh",
            "mp_policy",
            "offload_policy",
            "sequence_parallel",
            "activation_checkpointing",
            "activation_checkpointing_scope",
            "tp_shard_plan",
            "dp_replicate_mesh_name",
            "dp_shard_cp_mesh_name",
            "tp_mesh_name",
            "frozen_multimodal_sharding",
            "reapply_trainability",
        ]

        for param in expected_params:
            assert param in sig.parameters

        # Check default values are preserved
        assert sig.parameters["sequence_parallel"].default is False
        assert sig.parameters["activation_checkpointing"].default is False
        assert sig.parameters["dp_replicate_mesh_name"].default == "dp_replicate"
        assert sig.parameters["dp_shard_cp_mesh_name"].default == "dp_shard_cp"
        assert sig.parameters["tp_mesh_name"].default == "tp"
        assert sig.parameters["frozen_multimodal_sharding"].default == "tower"


class TestSidecarExtensibility:
    """Models extend parallelization by supplying a class-owned sidecar."""

    def test_model_class_can_supply_custom_sidecar(self):
        from nemo_automodel.components.distributed.model_parallelizer import get_model_parallelizer

        sidecar = SimpleNamespace(parallelize=MagicMock())

        class CustomModel(nn.Module):
            parallelizer = sidecar

        assert get_model_parallelizer(CustomModel()) is sidecar

    def test_model_sidecars_are_isolated(self):
        assert nemotron_parallelization.PARALLELIZER is not qwen3_5_parallelization.PARALLELIZER
        assert type(nemotron_parallelization.PARALLELIZER) is not type(qwen3_5_parallelization.PARALLELIZER)


class TestDeciLMNemotronNASValidation:
    """Tests for DeciLM nemotron-nas special validation path in validate_tp_mesh."""

    def _make_decilm_nas_model(
        self,
        *,
        num_attention_heads=8,
        num_hidden_layers=3,
        block_kinds=("linear", "group", "noop"),
        n_heads_in_group=2,
        num_key_value_heads=3,
    ):
        """Create a minimal mock model/config for DeciLM nemotron-nas branch.

        num_key_value_heads is intentionally allowed to be incompatible with TP so
        that the generic path would fail if reached; the DeciLM branch should bypass it.
        """
        # Build block_configs with attention attributes
        blocks = []
        for kind in block_kinds[:num_hidden_layers]:
            if kind == "linear":
                attn = SimpleNamespace(replace_with_linear=True, n_heads_in_group=None, no_op=False)
            elif kind == "group":
                attn = SimpleNamespace(replace_with_linear=False, n_heads_in_group=n_heads_in_group, no_op=False)
            elif kind == "noop":
                attn = SimpleNamespace(replace_with_linear=False, n_heads_in_group=None, no_op=True)
            else:
                attn = SimpleNamespace(replace_with_linear=False, n_heads_in_group=None, no_op=True)
            blocks.append(SimpleNamespace(attention=attn))

        config = SimpleNamespace(
            architectures=["DeciLMForCausalLM"],
            model_type="nemotron-nas",
            num_attention_heads=num_attention_heads,
            num_hidden_layers=num_hidden_layers,
            block_configs=blocks,
            num_key_value_heads=num_key_value_heads,
        )

        class _M(nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.config = cfg

        return _M(config)

    def test_validate_tp_mesh_decilm_nas_calls_specialized_and_returns_early(self):
        model = self._make_decilm_nas_model()
        tp_mesh = MagicMock()
        tp_mesh.size.return_value = 2

        with patch("nemo_automodel.components.distributed.parallelizer.validate_optimized_tp_mesh") as mock_spec:
            mock_spec.return_value = True

            # should not raise despite incompatible num_key_value_heads
            parallelizer_mod.validate_tp_mesh(model, tp_mesh)

            # specialized validator was called with (model, tp_size)
            mock_spec.assert_called_once_with(model, 2)

    def test_validate_tp_mesh_for_nemotron_nas_valid_config_passes(self):
        from nemo_automodel.components.distributed.optimized_tp_plans import validate_nemotron_nas_tp_mesh

        # a valid config covering linear, grouped, and noop attention cases
        model = self._make_decilm_nas_model(
            num_attention_heads=8,
            num_hidden_layers=3,
            block_kinds=("linear", "group", "noop"),
            n_heads_in_group=2,
        )

        validate_nemotron_nas_tp_mesh(model, tp_size=2)


class TestQwenImageEditModelParallelizer:
    """Tests for the Qwen image-edit model parallelizer."""

    @staticmethod
    def _tiny_transformer():
        """Build a one-block upstream Qwen transformer without downloading weights."""
        diffusers = pytest.importorskip("diffusers")
        return diffusers.QwenImageTransformer2DModel(
            patch_size=2,
            in_channels=16,
            out_channels=4,
            num_layers=1,
            attention_head_dim=8,
            num_attention_heads=1,
            joint_attention_dim=12,
            axes_dims_rope=(2, 2, 4),
            zero_cond_t=True,
        )

    def test_whole_block_checkpointing_preserves_canonical_state_dict(self):
        """Keep upstream Diffusers keys and every dual-stream branch parameter."""
        import torch
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper

        torch.manual_seed(9)
        model = self._tiny_transformer()
        expected_state = {name: tensor.clone() for name, tensor in model.state_dict().items()}

        diffusers_parallelization._apply_qwen_block_activation_checkpointing(model)
        diffusers_parallelization._apply_qwen_block_activation_checkpointing(model)

        assert isinstance(model.transformer_blocks[0], CheckpointWrapper)
        actual_state = model.state_dict()
        assert actual_state.keys() == expected_state.keys()
        for name, expected in expected_state.items():
            torch.testing.assert_close(actual_state[name], expected)

        expected_branch_parameters = {
            "transformer_blocks.0.attn.to_q.weight",
            "transformer_blocks.0.attn.add_q_proj.weight",
            "transformer_blocks.0.img_mlp.net.0.proj.weight",
            "transformer_blocks.0.txt_mlp.net.0.proj.weight",
        }
        assert expected_branch_parameters <= set(actual_state)

    @pytest.mark.parametrize("holds_te_linear", [True, False])
    def test_block_checkpointing_uses_te_checkpoint_only_for_te_models(self, monkeypatch, holds_te_linear):
        """FP8 recompute must replay Transformer Engine state, so only TE-converted models use TE's checkpoint."""
        import torch

        class FakeTELinear(torch.nn.Linear):
            """Stands in for transformer_engine.pytorch.Linear."""

        def fake_te_checkpoint(function, *args, **kwargs):
            return function(*args, **kwargs)

        fake_te = SimpleNamespace(
            pytorch=SimpleNamespace(Linear=FakeTELinear, distributed=SimpleNamespace(checkpoint=fake_te_checkpoint))
        )
        monkeypatch.setattr(diffusers_parallelization, "safe_import_te", lambda: (True, fake_te))
        model = self._tiny_transformer()
        if holds_te_linear:
            model.add_module("fp8_probe", FakeTELinear(4, 4))

        diffusers_parallelization._apply_qwen_block_activation_checkpointing(model)

        checkpoint_fn = model.transformer_blocks[0].checkpoint_fn
        assert (checkpoint_fn.func is fake_te_checkpoint) is holds_te_linear
        if holds_te_linear:
            assert checkpoint_fn.keywords == {"use_reentrant": False}

    @pytest.mark.run_only_on("GPU")
    def test_fp8_block_checkpointing_matches_the_non_checkpointed_reference(self):
        """Checkpointed FP8 blocks recompute with the forward's FP8 state, so gradients match the reference."""
        import copy

        import torch

        te = pytest.importorskip("transformer_engine.pytorch")
        te_recipe = pytest.importorskip("transformer_engine.common.recipe")
        te_quantization = pytest.importorskip("transformer_engine.pytorch.quantization")
        dim, tokens = 128, 64

        class DualStreamBlock(nn.Module):
            """Minimal stand-in for a Qwen dual-stream block, built from Transformer Engine linears."""

            def __init__(self):
                super().__init__()
                self.attn = te.Linear(dim, dim)
                self.img_mlp = nn.Sequential(te.Linear(dim, 4 * dim), nn.GELU(), te.Linear(4 * dim, dim))
                self.txt_mlp = te.Linear(dim, dim)

            def forward(self, hidden_states):
                """Run the block.

                Args:
                    hidden_states: Tensor of shape [tokens, hidden].

                Returns:
                    Tensor of shape [tokens, hidden].
                """
                return hidden_states + self.img_mlp(self.attn(hidden_states)) + self.txt_mlp(hidden_states)

        class TinyQwenTransformer(nn.Module):
            """Exposes ``transformer_blocks`` the way the Qwen parallelizer expects."""

            def __init__(self):
                super().__init__()
                self.transformer_blocks = nn.ModuleList(DualStreamBlock() for _ in range(2))

            def forward(self, hidden_states):
                """Run all blocks.

                Args:
                    hidden_states: Tensor of shape [tokens, hidden].

                Returns:
                    Tensor of shape [tokens, hidden].
                """
                for block in self.transformer_blocks:
                    hidden_states = block(hidden_states)
                return hidden_states

        def forward_backward(model, hidden_states):
            with te_quantization.autocast(enabled=True, recipe=te_recipe.Float8CurrentScaling()):
                output = model(hidden_states)
            output.float().pow(2).mean().backward()
            return output.detach()

        torch.manual_seed(0)
        reference = TinyQwenTransformer().cuda().bfloat16()
        checkpointed = copy.deepcopy(reference)
        diffusers_parallelization._apply_qwen_block_activation_checkpointing(checkpointed)
        # In the real model the block input comes from a trainable projection, so it requires grad.
        hidden_states = torch.randn(tokens, dim, device="cuda", dtype=torch.bfloat16)

        reference_output = forward_backward(reference, hidden_states.clone().requires_grad_(True))
        checkpointed_output = forward_backward(checkpointed, hidden_states.clone().requires_grad_(True))

        torch.testing.assert_close(checkpointed_output, reference_output)
        reference_grads = {name: param.grad for name, param in reference.named_parameters()}
        for name, param in checkpointed.named_parameters():
            name = name.replace("_checkpoint_wrapped_module.", "")
            assert param.grad is not None, name
            torch.testing.assert_close(param.grad, reference_grads[name], rtol=1e-3, atol=1e-3)

    def test_parallelizer_checkpoints_blocks_before_standard_fsdp_flow(self, monkeypatch):
        """Cover complete Qwen blocks before delegating to repository FSDP2."""
        import torch
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper

        model = self._tiny_transformer()
        delegated = {}

        def fake_parallelize(self, model, *args, **kwargs):
            """Capture the model handed to the standard distributed flow."""
            delegated["model"] = model
            delegated.update(kwargs)
            return model

        monkeypatch.setattr(ModelParallelizer, "_apply", fake_parallelize)
        result = diffusers_parallelization.QwenImageEditModelParallelizer()._apply(
            model=model,
            device_mesh=object(),
            activation_checkpointing=True,
        )

        assert result is model
        assert delegated["model"] is model
        assert delegated["activation_checkpointing"] is False
        wrapped_block = model.transformer_blocks[0]
        assert isinstance(wrapped_block, CheckpointWrapper)
        inner_block = wrapped_block._checkpoint_wrapped_module
        assert isinstance(inner_block.attn, torch.nn.Module)
        assert isinstance(inner_block.img_mlp, torch.nn.Module)
        assert isinstance(inner_block.txt_mlp, torch.nn.Module)

    def test_adapter_attaches_qwen_sidecar(self):
        """Resolve the upstream transformer class name to the Qwen sidecar."""
        model_type = type("QwenImageTransformer2DModel", (nn.Module,), {})
        model = model_type()
        diffusers_parallelization.attach_parallelizer(model)
        assert isinstance(model.parallelizer, diffusers_parallelization.QwenImageEditModelParallelizer)

    def test_strategy_rejects_blocks_missing_text_branch(self):
        """Prevent silent omission of Qwen text-MLP parameters from sharding."""
        import torch

        class IncompleteBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = torch.nn.Linear(2, 2)
                self.img_mlp = torch.nn.Linear(2, 2)

        model = torch.nn.Module()
        model.transformer_blocks = torch.nn.ModuleList([IncompleteBlock()])

        with pytest.raises(TypeError, match="txt_mlp"):
            diffusers_parallelization._validate_qwen_transformer_blocks(model)


class TestQwenImage21ModelParallelizer:
    """Tests for the single-stream Qwen-Image-2.1 whole-block checkpointing sidecar."""

    @staticmethod
    def _tiny_transformer():
        """Build a two-block upstream Qwen-Image-2.1 transformer without downloading weights."""
        diffusers = pytest.importorskip("diffusers")
        if not hasattr(diffusers, "QwenImage21Transformer2DModel"):
            pytest.skip("diffusers build does not ship QwenImage21Transformer2DModel")
        return diffusers.QwenImage21Transformer2DModel(
            in_channels=8,
            out_channels=8,
            num_layers=2,
            attention_head_dim=16,
            num_attention_heads=2,
            context_in_dim=24,
            mlp_ratio=2,
            axes_dims_rope=(4, 6, 6),
        )

    def test_attached_to_the_transformer(self, monkeypatch):
        model = self._tiny_transformer()
        monkeypatch.setattr(type(model), "parallelizer", None, raising=False)

        diffusers_parallelization.attach_parallelizer(model)

        assert type(model).parallelizer is diffusers_parallelization._PARALLELIZERS["QwenImage21Transformer2DModel"]

    def test_single_stream_blocks_are_checkpointed_whole(self):
        model = self._tiny_transformer()

        diffusers_parallelization._apply_qwen_block_activation_checkpointing(
            model, diffusers_parallelization._QWEN_SINGLE_STREAM_BLOCK_MODULES
        )

        assert all(isinstance(block, CheckpointWrapper) for block in model.transformer_blocks)

    def test_dual_stream_default_still_requires_the_text_stream(self):
        with pytest.raises(TypeError, match="missing required modules: txt_mlp"):
            diffusers_parallelization._apply_qwen_block_activation_checkpointing(self._tiny_transformer())

    @pytest.mark.parametrize(
        ("activation_checkpointing", "te_linears", "wraps_blocks", "forwarded"),
        [
            (True, True, True, False),
            (True, False, False, True),
            ("selective", True, False, "selective"),
            (False, True, False, False),
        ],
    )
    def test_checkpointing_policy(self, monkeypatch, activation_checkpointing, te_linears, wraps_blocks, forwarded):
        """Whole-block wrapping only for plain checkpointing of a model with TE linears; otherwise the shared path decides."""
        received = {}

        def fake_apply(self, model, *args, **kwargs):
            received.update(kwargs)
            return model

        monkeypatch.setattr(diffusers_parallelization.ModelParallelizer, "_apply", fake_apply)
        monkeypatch.setattr(
            diffusers_parallelization, "_te_checkpoint_fn", lambda model: (lambda *a, **k: None) if te_linears else None
        )
        model = self._tiny_transformer()

        diffusers_parallelization._PARALLELIZERS["QwenImage21Transformer2DModel"]._apply(
            model, activation_checkpointing=activation_checkpointing
        )

        assert all(isinstance(block, CheckpointWrapper) for block in model.transformer_blocks) is wraps_blocks
        assert received["activation_checkpointing"] == forwarded
