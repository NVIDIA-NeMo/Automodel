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

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import pytest
import torch

from nemo_automodel.components.distributed.config import DDPConfig, FSDP2Config

# Check if diffusers can be imported properly (may fail due to peft/transformers incompatibility)
try:
    DIFFUSERS_AVAILABLE = True
except Exception:
    DIFFUSERS_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not DIFFUSERS_AVAILABLE, reason="diffusers not available or incompatible with current transformers version"
)

MODULE_PATH = "nemo_automodel._diffusers.auto_diffusion_pipeline"


@pytest.fixture(autouse=True)
def _no_hf_cache_resolution():
    """Keep unit tests offline.

    ``from_pretrained``/``from_config`` resolve the repo id to a local HF
    snapshot dir via ``resolve_diffusion_model_dir``. Tests pass fake repo ids
    (e.g. ``"dummy"``), so leaving this unmocked makes the helper hit the Hub.
    Pass the id through unchanged instead.
    """
    with patch(f"{MODULE_PATH}.resolve_diffusion_model_dir", side_effect=lambda model_id, **_: model_id):
        yield


class DummyModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)


class DummyPipeline:
    """
    Minimal stand-in for diffusers.DiffusionPipeline that supports the
    attributes/methods we exercise in tests.
    """

    def __init__(self, components=None):
        # components is a mapping name->object to emulate .components registry
        if components is None:
            components = {}
        # assign components first without triggering syncing logic
        object.__setattr__(self, "components", dict(components))
        # also expose each nn.Module as an attribute like real Diffusers pipelines
        for name, value in self.components.items():
            if isinstance(value, torch.nn.Module):
                object.__setattr__(self, name, value)

    def __setattr__(self, name, value):
        # Keep components dict synchronized when modules are set as attributes
        if name != "components" and "components" in self.__dict__ and isinstance(value, torch.nn.Module):
            self.components[name] = value
        object.__setattr__(self, name, value)


# =============================================================================
# _choose_device tests
# =============================================================================


@patch(f"{MODULE_PATH}.torch.cuda.is_available", return_value=False)
def test_choose_device_cpu_when_no_cuda(mock_is_available):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _choose_device

    dev = _choose_device(None)
    assert dev.type == "cpu"


@patch(f"{MODULE_PATH}.torch.cuda.is_available", return_value=True)
@patch.dict("os.environ", {"LOCAL_RANK": "2"}, clear=False)
def test_choose_device_uses_cuda_and_local_rank(mock_is_available):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _choose_device

    dev = _choose_device(None)
    assert dev.type == "cuda"
    assert dev.index == 2


def test_choose_device_respects_explicit_device():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _choose_device

    explicit = torch.device("cpu")
    dev = _choose_device(explicit)
    assert dev is explicit


# =============================================================================
# _iter_pipeline_modules tests
# =============================================================================


def test_iter_pipeline_modules_prefers_components_registry():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _iter_pipeline_modules

    m1, m2 = DummyModule(), DummyModule()
    pipe = DummyPipeline({"unet": m1, "text_encoder": m2, "scheduler": object()})

    names = [name for name, _ in _iter_pipeline_modules(pipe)]
    assert set(names) == {"unet", "text_encoder"}


def test_iter_pipeline_modules_fallback_attribute_scan():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _iter_pipeline_modules

    class AttrPipe:
        def __init__(self):
            self.unet = DummyModule()
            self._private = DummyModule()  # should be ignored
            self.non_module = 3

    pipe = AttrPipe()
    out = list(_iter_pipeline_modules(pipe))
    assert out and out[0][0] == "unet" and isinstance(out[0][1], DummyModule)
    assert all(name != "_private" for name, _ in out)


# =============================================================================
# _move_module_to_device tests
# =============================================================================


@pytest.mark.parametrize(
    "torch_dtype,expected_dtype", [("auto", None), (torch.float16, torch.float16), ("float32", torch.float32)]
)
def test_move_module_to_device_respects_dtype(torch_dtype, expected_dtype):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _move_module_to_device

    mod = DummyModule()
    dev = torch.device("cpu")

    with patch.object(torch.nn.Module, "to") as mock_to:
        _move_module_to_device(mod, dev, torch_dtype)

    if expected_dtype is None:
        mock_to.assert_called_once_with(device=dev)
    else:
        mock_to.assert_called_once_with(device=dev, dtype=expected_dtype)


# =============================================================================
# _ensure_params_trainable tests
# =============================================================================


def test_ensure_params_trainable_sets_requires_grad():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _ensure_params_trainable

    mod = DummyModule()
    for p in mod.parameters():
        p.requires_grad = False

    count = _ensure_params_trainable(mod, module_name="test_mod")

    assert count > 0
    assert all(p.requires_grad for p in mod.parameters())


def test_ensure_params_trainable_returns_correct_count():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _ensure_params_trainable

    mod = DummyModule()
    expected = sum(p.numel() for p in mod.parameters())
    count = _ensure_params_trainable(mod)
    assert count == expected


# =============================================================================
# FP8/linear helper tests
# =============================================================================


def test_is_fp8_training_safe_linear_accepts_multiple_of_16_shapes():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _is_fp8_training_safe_linear

    assert _is_fp8_training_safe_linear("block.attn.to_q", torch.nn.Linear(32, 64))


@pytest.mark.parametrize(
    ("name", "linear"),
    [
        ("block.attn.to_q", torch.nn.Linear(30, 64)),
        ("time_text_embed.proj", torch.nn.Linear(32, 64)),
        ("norm_out.linear", torch.nn.Linear(32, 64)),
        ("block.norm.linear", torch.nn.Linear(32, 64)),
    ],
)
def test_is_fp8_training_safe_linear_rejects_known_unsafe_cases(name, linear):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _is_fp8_training_safe_linear

    assert not _is_fp8_training_safe_linear(name, linear)


@pytest.mark.parametrize("name", ["blocks.0.attn.add_q_proj", "blocks.0.txt_mlp.net.2"])
def test_is_fp8_training_safe_linear_honors_excluded_name_fragments(name):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _is_fp8_training_safe_linear

    linear = torch.nn.Linear(32, 64)

    assert _is_fp8_training_safe_linear(name, linear)
    assert not _is_fp8_training_safe_linear(name, linear, fp8_exclude=("add_q_proj", "txt_mlp"))
    assert _is_fp8_training_safe_linear("blocks.0.attn.to_q", linear, fp8_exclude=("add_q_proj", "txt_mlp"))


def test_replace_linear_with_transformer_engine_copies_weights_and_skips_unsafe_modules():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _replace_linear_with_transformer_engine

    class FakeTransformerEngineLinear(torch.nn.Linear):
        def __init__(self, in_features, out_features, bias=True, device=None, params_dtype=None):
            super().__init__(in_features, out_features, bias=bias, device=device, dtype=params_dtype)

    class MixedLinearModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.safe = torch.nn.Linear(16, 32)
            self.unsafe = torch.nn.Linear(15, 32, bias=False)
            self.nested = torch.nn.Sequential(torch.nn.Linear(16, 16, bias=False))

    module = MixedLinearModule()
    module.eval()
    safe_weight = module.safe.weight.detach().clone()
    nested_weight = module.nested[0].weight.detach().clone()
    module.safe.weight.requires_grad_(False)

    fake_transformer_engine = SimpleNamespace(pytorch=SimpleNamespace(Linear=FakeTransformerEngineLinear))
    with patch(f"{MODULE_PATH}.safe_import_te", return_value=(True, fake_transformer_engine)):
        converted = _replace_linear_with_transformer_engine(module, "transformer", fp8_safe_only=True)

    assert converted == 2
    assert isinstance(module.safe, FakeTransformerEngineLinear)
    assert isinstance(module.nested[0], FakeTransformerEngineLinear)
    assert isinstance(module.unsafe, torch.nn.Linear)
    assert not isinstance(module.unsafe, FakeTransformerEngineLinear)
    assert not module.safe.training
    assert not module.safe.weight.requires_grad
    assert torch.allclose(module.safe.weight, safe_weight)
    assert torch.allclose(module.nested[0].weight, nested_weight)


def test_replace_linear_with_transformer_engine_keeps_excluded_modules_in_high_precision():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _replace_linear_with_transformer_engine

    class FakeTransformerEngineLinear(torch.nn.Linear):
        def __init__(self, in_features, out_features, bias=True, device=None, params_dtype=None):
            super().__init__(in_features, out_features, bias=bias, device=device, dtype=params_dtype)

    module = torch.nn.ModuleDict({"to_q": torch.nn.Linear(16, 16), "add_q_proj": torch.nn.Linear(16, 16)})
    fake_transformer_engine = SimpleNamespace(pytorch=SimpleNamespace(Linear=FakeTransformerEngineLinear))
    with patch(f"{MODULE_PATH}.safe_import_te", return_value=(True, fake_transformer_engine)):
        converted = _replace_linear_with_transformer_engine(
            module, "transformer", fp8_safe_only=True, fp8_exclude=("add_q_proj",)
        )

    assert converted == 1
    assert isinstance(module["to_q"], FakeTransformerEngineLinear)
    assert not isinstance(module["add_q_proj"], FakeTransformerEngineLinear)


class _StrictRowsLinear(torch.nn.Linear):
    """Stand-in for a Transformer Engine linear that, like FP8 GEMMs, rejects row counts not divisible by 16."""

    def __init__(self, in_features, out_features, bias=True, device=None, params_dtype=None):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=params_dtype)

    def forward(self, inp, is_first_microbatch=None, fp8_output=False, fp8_grad=False):
        rows = inp.numel() // inp.shape[-1]
        if rows % 16:
            raise ValueError(f"rows ({rows}) must be divisible by 16")
        return super().forward(inp)


def test_replace_linear_with_transformer_engine_pads_rows_only_for_fp8_safe_conversion():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _replace_linear_with_transformer_engine

    fake_transformer_engine = SimpleNamespace(pytorch=SimpleNamespace(Linear=_StrictRowsLinear))
    with patch(f"{MODULE_PATH}.safe_import_te", return_value=(True, fake_transformer_engine)):
        fp8_module = torch.nn.ModuleDict({"proj": torch.nn.Linear(16, 16)})
        _replace_linear_with_transformer_engine(fp8_module, "transformer", fp8_safe_only=True)
        bf16_module = torch.nn.ModuleDict({"proj": torch.nn.Linear(16, 16)})
        _replace_linear_with_transformer_engine(bf16_module, "transformer")

    odd_rows = torch.randn(1, 21, 16)
    assert fp8_module["proj"](odd_rows).shape == (1, 21, 16)
    assert type(bf16_module["proj"]) is _StrictRowsLinear
    with pytest.raises(ValueError, match="divisible by 16"):
        bf16_module["proj"](odd_rows)


def test_replace_linear_with_transformer_engine_requires_optional_dependency():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _replace_linear_with_transformer_engine

    with patch(f"{MODULE_PATH}.safe_import_te", return_value=(False, None)):
        with pytest.raises(ImportError, match="transformer_engine.pytorch"):
            _replace_linear_with_transformer_engine(DummyModule(), "transformer")


def test_compact_fused_qkv_projection_modules_removes_only_fused_original_projections():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _compact_fused_qkv_projection_modules

    class AttentionModule(torch.nn.Module):
        def __init__(self, *, fused_projections):
            super().__init__()
            self.fused_projections = fused_projections
            self.to_qkv = torch.nn.Linear(2, 6, bias=False)
            self.to_q = torch.nn.Linear(2, 2, bias=False)
            self.to_k = torch.nn.Linear(2, 2, bias=False)
            self.to_v = torch.nn.Linear(2, 2, bias=False)
            self.to_added_qkv = torch.nn.Linear(2, 6, bias=False)
            self.add_q_proj = torch.nn.Linear(2, 2, bias=False)
            self.add_k_proj = torch.nn.Linear(2, 2, bias=False)
            self.add_v_proj = torch.nn.Linear(2, 2, bias=False)

    module = torch.nn.Module()
    module.fused = AttentionModule(fused_projections=True)
    module.unfused = AttentionModule(fused_projections=False)
    expected_removed_parameters = sum(
        parameter.numel()
        for projection_name in ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj")
        for parameter in getattr(module.fused, projection_name).parameters()
    )

    removed_modules, removed_parameters = _compact_fused_qkv_projection_modules(module, "transformer")

    assert removed_modules == 6
    assert removed_parameters == expected_removed_parameters
    for projection_name in ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj"):
        assert not hasattr(module.fused, projection_name)
        assert hasattr(module.unfused, projection_name)
    assert hasattr(module.fused, "to_qkv")
    assert hasattr(module.fused, "to_added_qkv")


def test_fuse_transformer_qkv_projections_calls_hook_and_counts_fused_modules():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _fuse_transformer_qkv_projections

    class AttentionModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fused_projections = False

    class TransformerModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn1 = AttentionModule()
            self.attn2 = AttentionModule()

        def fuse_qkv_projections(self):
            self.attn1.fused_projections = True
            self.attn2.fused_projections = True

    transformer = TransformerModule()

    fused = _fuse_transformer_qkv_projections(transformer, "transformer")

    assert fused == 2
    assert transformer.attn1.fused_projections
    assert transformer.attn2.fused_projections


def test_fuse_transformer_qkv_projections_requires_diffusers_hook():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _fuse_transformer_qkv_projections

    with pytest.raises(AttributeError, match="fuse_qkv_projections"):
        _fuse_transformer_qkv_projections(DummyModule(), "transformer")


# =============================================================================
# PipelineSpec tests
# =============================================================================


def test_pipeline_spec_from_dict_none():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import PipelineSpec

    spec = PipelineSpec.from_dict(None)
    assert spec.transformer_cls == ""
    assert spec.subfolder == "transformer"


def test_pipeline_spec_from_dict_with_values():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import PipelineSpec

    spec = PipelineSpec.from_dict(
        {
            "transformer_cls": "FluxTransformer2DModel",
            "subfolder": "transformer",
            "load_full_pipeline": True,
            "unknown_field": "ignored",
        }
    )
    assert spec.transformer_cls == "FluxTransformer2DModel"
    assert spec.load_full_pipeline is True


def test_pipeline_spec_validate_for_from_config_raises_on_empty_cls():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import PipelineSpec

    spec = PipelineSpec()
    with pytest.raises(ValueError, match="transformer_cls is required"):
        spec.validate_for_from_config()


def test_pipeline_spec_validate_for_from_config_passes_with_cls():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import PipelineSpec

    spec = PipelineSpec(transformer_cls="FluxTransformer2DModel")
    spec.validate_for_from_config()  # should not raise


# =============================================================================
# _apply_parallelization tests
# =============================================================================


def test_apply_parallelization_returns_pipeline_when_mesh_context_is_none():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _apply_parallelization

    pipe = DummyPipeline({"unet": DummyModule()})
    result = _apply_parallelization(pipe, None)
    assert result is pipe


def _mesh_context(strategy=None):
    from nemo_automodel.components.distributed import FSDP2Config, MeshContext

    return MeshContext(strategy_config=strategy or FSDP2Config())


def test_apply_parallelization_creates_contexts_and_replaces_modules():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _apply_parallelization

    unet = DummyModule()
    new_unet = DummyModule()
    pipe = DummyPipeline({"unet": unet, "text_encoder": DummyModule()})

    mesh_context = _mesh_context()

    with (
        patch(f"{MODULE_PATH}.torch.distributed.is_initialized", return_value=True),
        patch(f"{MODULE_PATH}.parallelize_model", return_value=new_unet) as parallelize,
        patch(f"{MODULE_PATH}.compile_parallelized_model"),
        patch(f"{MODULE_PATH}.attach_parallelizer"),
    ):
        result = _apply_parallelization(pipe, mesh_context, ["unet"])

    parallelize.assert_called_once_with(unet, mesh_context)
    assert result is pipe
    # unet was replaced on the pipeline
    assert pipe.unet is new_unet


def test_apply_parallelization_skips_components_not_selected():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _apply_parallelization

    unet = DummyModule()
    text_encoder = DummyModule()
    pipe = DummyPipeline({"unet": unet, "text_encoder": text_encoder})

    mesh_context = _mesh_context()

    with (
        patch(f"{MODULE_PATH}.torch.distributed.is_initialized", return_value=True),
        patch(f"{MODULE_PATH}.parallelize_model", side_effect=lambda model, _context: model),
        patch(f"{MODULE_PATH}.compile_parallelized_model"),
        patch(f"{MODULE_PATH}.attach_parallelizer"),
    ):
        result = _apply_parallelization(pipe, mesh_context, ["unet"])

    # Only unet should be parallelized
    assert result is pipe
    # text_encoder should be unchanged
    assert pipe.text_encoder is text_encoder


def test_apply_parallelization_stamps_pre_shard_keys_on_parallelized_module():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _apply_parallelization

    unet = DummyModule()
    expected_keys = list(unet.state_dict().keys())
    new_unet = DummyModule()
    pipe = DummyPipeline({"unet": unet})

    mesh_context = _mesh_context()

    with (
        patch(f"{MODULE_PATH}.torch.distributed.is_initialized", return_value=True),
        patch(f"{MODULE_PATH}.parallelize_model", return_value=new_unet),
        patch(f"{MODULE_PATH}.compile_parallelized_model"),
        patch(f"{MODULE_PATH}.attach_parallelizer"),
    ):
        _apply_parallelization(pipe, mesh_context, ["unet"])

    # The checkpointer reads this attribute off the parallelized module to
    # reconstruct the consolidated safetensors key set.
    assert pipe.unet._pre_shard_hf_state_dict_keys == expected_keys


def test_apply_parallelization_stamps_pre_shard_keys_on_inner_module_for_ddp():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _apply_parallelization

    class DDPLikeWrapper(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

    unet = DummyModule()
    expected_keys = list(unet.state_dict().keys())
    wrapper = DDPLikeWrapper(unet)
    pipe = DummyPipeline({"unet": unet})

    mesh_context = _mesh_context(DDPConfig())

    with (
        patch(f"{MODULE_PATH}.torch.distributed.is_initialized", return_value=True),
        patch(f"{MODULE_PATH}.parallelize_model", return_value=wrapper),
        patch(f"{MODULE_PATH}.compile_parallelized_model"),
        patch(f"{MODULE_PATH}.attach_parallelizer"),
    ):
        _apply_parallelization(pipe, mesh_context, ["unet"])

    # For DDP the attribute must land on the inner module (the wrapper's
    # state-dict keys gain a "module." prefix), matching the LLM path in
    # _transformers/infrastructure.py.
    assert wrapper.module._pre_shard_hf_state_dict_keys == expected_keys
    assert "_pre_shard_hf_state_dict_keys" not in wrapper.__dict__


# =============================================================================
# from_pretrained tests
# =============================================================================


def test_from_pretrained_returns_pipeline(caplog):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    m1, m2 = DummyModule(), DummyModule()
    dummy_pipe = DummyPipeline({"unet": m1, "text_encoder": m2})

    mock_diffusion_pipeline = MagicMock()
    mock_diffusion_pipeline.from_pretrained.return_value = dummy_pipe

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}.DiffusionPipeline", mock_diffusion_pipeline),
        patch.object(torch.nn.Module, "to") as mock_to,
        patch(f"{MODULE_PATH}.torch.cuda.is_available", return_value=False),
    ):
        caplog.set_level(logging.WARNING)
        result = NeMoAutoDiffusionPipeline.from_pretrained("dummy")

    assert result is dummy_pipe
    assert mock_diffusion_pipeline.from_pretrained.call_count == 1
    # Both modules should be moved to device once
    assert mock_to.call_count == 2


def test_from_pretrained_skips_move_when_flag_false():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    dummy_pipe = DummyPipeline({"unet": DummyModule()})
    mock_diffusion_pipeline = MagicMock()
    mock_diffusion_pipeline.from_pretrained.return_value = dummy_pipe

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}.DiffusionPipeline", mock_diffusion_pipeline),
        patch.object(torch.nn.Module, "to") as mock_to,
    ):
        pipe = NeMoAutoDiffusionPipeline.from_pretrained("dummy", move_to_device=False)

    assert pipe is dummy_pipe
    mock_to.assert_not_called()


def test_from_pretrained_accepts_mesh_context_and_returns_parallelized_pipeline():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    unet = DummyModule()
    text_encoder = DummyModule()
    dummy_pipe = DummyPipeline({"unet": unet, "text_encoder": text_encoder})

    new_unet = DummyModule()
    mesh_context = _mesh_context()

    mock_diffusion_pipeline = MagicMock()
    mock_diffusion_pipeline.from_pretrained.return_value = dummy_pipe

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}.DiffusionPipeline", mock_diffusion_pipeline),
        patch(f"{MODULE_PATH}.torch.distributed.is_initialized", return_value=True),
        patch(f"{MODULE_PATH}.parallelize_model", side_effect=[new_unet, text_encoder]) as parallelize,
        patch(f"{MODULE_PATH}.compile_parallelized_model"),
        patch(f"{MODULE_PATH}.attach_parallelizer"),
    ):
        pipe = NeMoAutoDiffusionPipeline.from_pretrained(
            "dummy",
            mesh_context=mesh_context,
            components_to_load=["unet", "text_encoder"],
            move_to_device=False,
        )

    assert pipe is dummy_pipe
    # unet was replaced
    assert dummy_pipe.components["unet"] is new_unet
    # text_encoder unchanged (mgr_text.parallelize returns same object)
    assert dummy_pipe.components["text_encoder"] is text_encoder
    assert parallelize.call_args_list == [call(unet, mesh_context), call(text_encoder, mesh_context)]


def test_from_pretrained_parallelization_propagates_errors():
    """Parallelization errors propagate as exceptions (not silently logged)."""
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    comp = DummyModule()
    dummy_pipe = DummyPipeline({"unet": comp})

    mesh_context = _mesh_context()

    mock_diffusion_pipeline = MagicMock()
    mock_diffusion_pipeline.from_pretrained.return_value = dummy_pipe

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}.DiffusionPipeline", mock_diffusion_pipeline),
        patch(f"{MODULE_PATH}.torch.distributed.is_initialized", return_value=True),
        patch(f"{MODULE_PATH}.parallelize_model", side_effect=RuntimeError("boom")),
        patch(f"{MODULE_PATH}.attach_parallelizer"),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            NeMoAutoDiffusionPipeline.from_pretrained(
                "dummy",
                mesh_context=mesh_context,
                components_to_load=["unet"],
                move_to_device=False,
            )


def test_from_pretrained_load_for_training_makes_params_trainable():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    mod = DummyModule()
    for p in mod.parameters():
        p.requires_grad = False

    dummy_pipe = DummyPipeline({"transformer": mod})
    mock_diffusion_pipeline = MagicMock()
    mock_diffusion_pipeline.from_pretrained.return_value = dummy_pipe

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}.DiffusionPipeline", mock_diffusion_pipeline),
        patch(f"{MODULE_PATH}.torch.cuda.is_available", return_value=False),
    ):
        NeMoAutoDiffusionPipeline.from_pretrained(
            "dummy",
            load_for_training=True,
        )

    assert all(p.requires_grad for p in mod.parameters())


def test_from_pretrained_raises_when_diffusers_unavailable():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    with patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", False):
        with pytest.raises(RuntimeError, match="diffusers is required"):
            NeMoAutoDiffusionPipeline.from_pretrained("dummy")


def test_from_pretrained_components_to_load_filters_modules():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    unet = DummyModule()
    text_encoder = DummyModule()
    dummy_pipe = DummyPipeline({"unet": unet, "text_encoder": text_encoder})

    mock_diffusion_pipeline = MagicMock()
    mock_diffusion_pipeline.from_pretrained.return_value = dummy_pipe

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}.DiffusionPipeline", mock_diffusion_pipeline),
        patch(f"{MODULE_PATH}._move_module_to_device") as mock_move,
        patch(f"{MODULE_PATH}.torch.cuda.is_available", return_value=False),
    ):
        NeMoAutoDiffusionPipeline.from_pretrained(
            "dummy",
            components_to_load=["unet"],
        )

    # Only unet should be moved, not text_encoder
    assert mock_move.call_count == 1
    assert mock_move.call_args[0][0] is unet


@pytest.mark.parametrize("move_to_device", [False, True])
@pytest.mark.parametrize(
    "components_to_load,components_to_parallelize",
    [(["transformer"], None), (None, ["transformer"]), (None, [])],
)
def test_from_pretrained_separates_device_placement_from_parallelization(
    move_to_device, components_to_load, components_to_parallelize
):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    modules = {name: DummyModule() for name in ("text_encoder", "transformer", "vae")}
    pipe = DummyPipeline(modules)
    mesh_context = SimpleNamespace(strategy_config=FSDP2Config(), cp_size=2, ep_size=1)
    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}.DiffusionPipeline.from_pretrained", return_value=pipe),
        patch(f"{MODULE_PATH}.torch.distributed.is_initialized", return_value=True),
        patch(f"{MODULE_PATH}._move_module_to_device") as move,
        patch(f"{MODULE_PATH}.attach_parallelizer"),
        patch(f"{MODULE_PATH}._enable_context_parallel") as enable_cp,
        patch(f"{MODULE_PATH}.parallelize_model", side_effect=lambda module, context: module) as parallelize,
        patch(f"{MODULE_PATH}.compile_parallelized_model"),
    ):
        NeMoAutoDiffusionPipeline.from_pretrained(
            "dummy",
            mesh_context=mesh_context,
            device=torch.device("cpu"),
            move_to_device=move_to_device,
            components_to_load=components_to_load,
            components_to_parallelize=components_to_parallelize,
        )

    moved_names = (components_to_load or list(modules)) if move_to_device else []
    assert move.call_args_list == [call(modules[name], torch.device("cpu"), torch.bfloat16) for name in moved_names]
    selected = components_to_load if components_to_parallelize is None else components_to_parallelize
    assert parallelize.call_args_list == [call(modules[name], mesh_context) for name in selected]
    assert enable_cp.call_args_list == [call(modules[name], name, mesh_context) for name in selected]


def test_generation_load_pipeline_places_all_components_but_parallelizes_only_transformer():
    import examples.diffusion.generate.generate as gen
    from nemo_automodel._diffusers import auto_diffusion_pipeline as adp

    modules = {name: DummyModule().double() for name in ("text_encoder", "transformer", "vae")}
    pipe = DummyPipeline(modules)
    mesh_context = SimpleNamespace(strategy_config=FSDP2Config(), cp_size=2, ep_size=1)
    cfg = SimpleNamespace(
        model=SimpleNamespace(pretrained_model_name_or_path="dummy"),
        inference=SimpleNamespace(dtype="float32"),
        distributed=SimpleNamespace(parallelism=object()),
    )
    dist_info = object()
    with (
        # generate.py imports the resolver from _hf_cache itself, so the module-level
        # autouse patch on auto_diffusion_pipeline does not cover this call.
        patch("nemo_automodel._diffusers._hf_cache.resolve_diffusion_model_dir", side_effect=lambda model_id: model_id),
        patch.object(gen, "_build_mesh_context", return_value=mesh_context) as build_mesh,
        patch.object(adp, "DIFFUSERS_AVAILABLE", True),
        patch.object(adp.DiffusionPipeline, "from_pretrained", return_value=pipe),
        patch.object(adp, "_choose_device", return_value=torch.device("cpu")),
        patch.object(adp.torch.distributed, "is_initialized", return_value=True),
        patch.object(adp, "_move_module_to_device", wraps=adp._move_module_to_device) as move,
        patch.object(adp, "attach_parallelizer"),
        patch.object(adp, "_enable_context_parallel") as enable_cp,
        patch.object(adp, "parallelize_model", side_effect=lambda module, context: module) as parallelize,
        patch.object(adp, "compile_parallelized_model"),
    ):
        assert gen.load_pipeline(cfg, dist_info) is pipe

    build_mesh.assert_called_once_with(cfg.distributed.parallelism, dist_info)
    assert move.call_args_list == [call(module, torch.device("cpu"), torch.float32) for module in modules.values()]
    assert all(next(module.parameters()).dtype == torch.float32 for module in modules.values())
    enable_cp.assert_called_once_with(modules["transformer"], "transformer", mesh_context)
    parallelize.assert_called_once_with(modules["transformer"], mesh_context)
    assert all(
        hasattr(module, "_pre_shard_hf_state_dict_keys") == (name == "transformer") for name, module in modules.items()
    )


def test_from_pretrained_applies_transformer_qkv_and_te_options():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    transformer = DummyModule()
    dummy_pipe = DummyPipeline({"transformer": transformer, "text_encoder": DummyModule()})
    mock_diffusion_pipeline = MagicMock()
    mock_diffusion_pipeline.from_pretrained.return_value = dummy_pipe

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}.DiffusionPipeline", mock_diffusion_pipeline),
        patch(f"{MODULE_PATH}._fuse_transformer_qkv_projections") as mock_fuse,
        patch(f"{MODULE_PATH}._replace_linear_with_transformer_engine") as mock_replace_linear,
    ):
        NeMoAutoDiffusionPipeline.from_pretrained(
            "dummy",
            move_to_device=False,
            fuse_qkv_projections=True,
            compact_fused_qkv_projections=True,
            transformer_engine_linear=True,
            transformer_engine_fp8_safe_only=True,
            transformer_engine_fp8_exclude=("txt_mlp",),
        )

    mock_fuse.assert_called_once_with(transformer, "transformer", compact=True)
    mock_replace_linear.assert_called_once_with(
        transformer, "transformer", fp8_safe_only=True, fp8_exclude=("txt_mlp",)
    )


def test_from_pretrained_rejects_compact_qkv_without_fusion():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    mock_diffusion_pipeline = MagicMock()
    mock_diffusion_pipeline.from_pretrained.return_value = DummyPipeline({"transformer": DummyModule()})

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}.DiffusionPipeline", mock_diffusion_pipeline),
    ):
        with pytest.raises(ValueError, match="compact_fused_qkv_projections=true"):
            NeMoAutoDiffusionPipeline.from_pretrained(
                "dummy",
                move_to_device=False,
                compact_fused_qkv_projections=True,
            )


# =============================================================================
# from_config tests
# =============================================================================


def test_from_config_transformer_only_mode():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    mock_transformer_cls = MagicMock()
    mock_transformer = DummyModule()
    mock_transformer_cls.load_config.return_value = {"some": "config"}
    mock_transformer_cls.from_config.return_value = mock_transformer

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}._import_diffusers_class", return_value=mock_transformer_cls),
        patch(f"{MODULE_PATH}.torch.cuda.is_available", return_value=False),
    ):
        pipe = NeMoAutoDiffusionPipeline.from_config(
            "model-id",
            pipeline_spec={"transformer_cls": "FakeTransformer", "subfolder": "transformer"},
        )

    assert isinstance(pipe, NeMoAutoDiffusionPipeline)
    assert pipe.transformer is not None
    mock_transformer_cls.load_config.assert_called_once_with("model-id", subfolder="transformer")
    mock_transformer_cls.from_config.assert_called_once()


def test_from_config_raises_when_diffusers_unavailable():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    with patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", False):
        with pytest.raises(RuntimeError, match="diffusers is required"):
            NeMoAutoDiffusionPipeline.from_config("dummy", pipeline_spec={"transformer_cls": "X"})


def test_from_config_raises_without_transformer_cls():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
    ):
        with pytest.raises(ValueError, match="transformer_cls is required"):
            NeMoAutoDiffusionPipeline.from_config("dummy", pipeline_spec={})


def test_from_config_rejects_compact_qkv_without_fusion():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    mock_transformer_cls = MagicMock()
    mock_transformer_cls.load_config.return_value = {}
    mock_transformer_cls.from_config.return_value = DummyModule()

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}._import_diffusers_class", return_value=mock_transformer_cls),
    ):
        with pytest.raises(ValueError, match="compact_fused_qkv_projections=true"):
            NeMoAutoDiffusionPipeline.from_config(
                "model-id",
                pipeline_spec={"transformer_cls": "FakeTransformer"},
                move_to_device=False,
                compact_fused_qkv_projections=True,
            )


def test_from_config_full_pipeline_mode():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    mock_transformer_cls = MagicMock()
    mock_transformer = DummyModule()
    mock_transformer_cls.load_config.return_value = {}
    mock_transformer_cls.from_config.return_value = mock_transformer

    mock_pipeline_cls = MagicMock()
    full_pipe = DummyPipeline({"transformer": mock_transformer})
    mock_pipeline_cls.from_pretrained.return_value = full_pipe

    def import_class(name):
        if name == "FakeTransformer":
            return mock_transformer_cls
        if name == "FakePipeline":
            return mock_pipeline_cls
        raise ImportError(name)

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}._import_diffusers_class", side_effect=import_class),
        patch(f"{MODULE_PATH}.torch.cuda.is_available", return_value=False),
    ):
        pipe = NeMoAutoDiffusionPipeline.from_config(
            "model-id",
            pipeline_spec={
                "transformer_cls": "FakeTransformer",
                "pipeline_cls": "FakePipeline",
                "load_full_pipeline": True,
            },
        )

    assert pipe is full_pipe
    mock_pipeline_cls.from_pretrained.assert_called_once()


# =============================================================================
# _import_diffusers_class tests
# =============================================================================


def test_import_diffusers_class_success():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _import_diffusers_class

    with patch.dict("sys.modules", {"diffusers": SimpleNamespace(SomeClass="sentinel")}):
        result = _import_diffusers_class("SomeClass")
    assert result == "sentinel"


def test_import_diffusers_class_missing_raises():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _import_diffusers_class

    with (
        patch.dict("sys.modules", {"diffusers": SimpleNamespace()}),
        pytest.raises(ImportError, match="not found in diffusers"),
    ):
        _import_diffusers_class("NonExistentClassName12345")


# =============================================================================
# NeMoAutoDiffusionPipeline wrapper tests
# =============================================================================


def test_pipeline_wrapper_init_and_components():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    transformer = DummyModule()
    pipe = NeMoAutoDiffusionPipeline(transformer=transformer)

    assert pipe.transformer is transformer
    assert "transformer" in pipe.components
    assert pipe.components["transformer"] is transformer


def test_pipeline_wrapper_components_excludes_none():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    pipe = NeMoAutoDiffusionPipeline(transformer=None)
    assert "transformer" not in pipe.components


# =============================================================================
# _select_active_transformer tests (Wan2.2 two-transformer pipeline)
# =============================================================================


def test_select_active_transformer_invalid_value_raises():
    """Anything other than 'transformer' / 'transformer_2' must be rejected."""
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _select_active_transformer

    pipe = DummyPipeline({"transformer": DummyModule(), "transformer_2": DummyModule()})
    with pytest.raises(ValueError, match="active_transformer must be"):
        _select_active_transformer(pipe, "transformer_3")


def test_select_active_transformer_2_on_pipeline_without_t2_raises():
    """Requesting transformer_2 from a single-transformer pipeline (e.g. Wan2.1)
    must raise — silently falling back would mask configuration mistakes."""
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _select_active_transformer

    pipe = DummyPipeline({"transformer": DummyModule()})
    with pytest.raises(AttributeError, match="transformer_2"):
        _select_active_transformer(pipe, "transformer_2")


def test_select_active_transformer_2_swaps_into_transformer_slot():
    """For Wan2.2 low-noise stage: transformer_2's module moves to pipe.transformer
    and pipe.transformer_2 becomes None so subsequent FSDP2/device placement
    only touches one model."""
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _select_active_transformer

    t1, t2 = DummyModule(), DummyModule()
    pipe = DummyPipeline({"transformer": t1, "transformer_2": t2})

    _select_active_transformer(pipe, "transformer_2")

    assert pipe.transformer is t2
    assert pipe.transformer_2 is None


def test_select_active_transformer_drops_transformer_2():
    """For Wan2.2 high-noise stage: transformer stays put, transformer_2 is
    cleared to None so it does not consume GPU memory or get sharded."""
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _select_active_transformer

    t1, t2 = DummyModule(), DummyModule()
    pipe = DummyPipeline({"transformer": t1, "transformer_2": t2})

    _select_active_transformer(pipe, "transformer")

    assert pipe.transformer is t1
    assert pipe.transformer_2 is None


def test_select_active_transformer_noop_on_single_transformer_pipeline():
    """active_transformer='transformer' on a pipeline that has no transformer_2
    attribute at all (e.g. Wan2.1 / FLUX) must be a no-op, not an error."""
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _select_active_transformer

    t1 = DummyModule()
    pipe = DummyPipeline({"transformer": t1})

    _select_active_transformer(pipe, "transformer")

    assert pipe.transformer is t1


# =============================================================================
# attention_backend tests
# =============================================================================


class BackendModule(torch.nn.Module):
    """Module exposing diffusers' set_attention_backend hook for tests."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)
        self.backend = None

    def set_attention_backend(self, backend: str) -> None:
        self.backend = backend


def test_from_pretrained_sets_attention_backend_on_transformer_only():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    transformer = BackendModule()
    text_encoder = BackendModule()
    dummy_pipe = DummyPipeline({"transformer": transformer, "text_encoder": text_encoder})
    mock_diffusion_pipeline = MagicMock()
    mock_diffusion_pipeline.from_pretrained.return_value = dummy_pipe

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}.DiffusionPipeline", mock_diffusion_pipeline),
    ):
        NeMoAutoDiffusionPipeline.from_pretrained(
            "dummy",
            move_to_device=False,
            attention_backend="_native_cudnn",
        )

    assert transformer.backend == "_native_cudnn"
    assert text_encoder.backend is None


def test_from_pretrained_attention_backend_respects_components_to_load():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    transformer = BackendModule()
    dummy_pipe = DummyPipeline({"transformer": transformer, "text_encoder": BackendModule()})
    mock_diffusion_pipeline = MagicMock()
    mock_diffusion_pipeline.from_pretrained.return_value = dummy_pipe

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}.DiffusionPipeline", mock_diffusion_pipeline),
    ):
        NeMoAutoDiffusionPipeline.from_pretrained(
            "dummy",
            move_to_device=False,
            components_to_load=["text_encoder"],
            attention_backend="_native_cudnn",
        )

    assert transformer.backend is None


def test_from_config_sets_attention_backend_on_transformer():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    transformer = BackendModule()
    mock_transformer_cls = MagicMock()
    mock_transformer_cls.load_config.return_value = {}
    mock_transformer_cls.from_config.return_value = transformer

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}._import_diffusers_class", return_value=mock_transformer_cls),
        patch(f"{MODULE_PATH}.torch.cuda.is_available", return_value=False),
    ):
        NeMoAutoDiffusionPipeline.from_config(
            "model-id",
            pipeline_spec={"transformer_cls": "FakeTransformer"},
            attention_backend="_native_cudnn",
        )

    assert transformer.backend == "_native_cudnn"


# =============================================================================
# _enable_context_parallel tests
# =============================================================================


def _cp_module():
    module = Mock(spec=["enable_parallelism", "_cp_plan"])
    module._cp_plan = {"": Mock()}
    return module


def _fsdp2_context(cp_size=1, *, ring_degree=1, ulysses_degree=None, activation_checkpointing=False):
    return SimpleNamespace(
        device_mesh=Mock(),
        cp_size=cp_size,
        ep_size=1,
        strategy_config=FSDP2Config(),
        cp_ring_degree=ring_degree,
        cp_ulysses_degree=ulysses_degree,
        activation_checkpointing=activation_checkpointing,
    )


def test_enable_context_parallel_derives_mesh_and_enables(monkeypatch):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _enable_context_parallel
    from nemo_automodel.components.distributed import mesh_utils

    cp_mesh = Mock()
    create_mesh = Mock(return_value=cp_mesh)
    monkeypatch.setattr(mesh_utils, "create_ring_ulysses_mesh", create_mesh)

    module = _cp_module()
    context = _fsdp2_context(cp_size=2)
    _enable_context_parallel(module, "transformer", context)

    create_mesh.assert_called_once_with(context.device_mesh, ring_degree=1, ulysses_degree=2)
    module.enable_parallelism.assert_called_once()
    config = module.enable_parallelism.call_args.kwargs["config"]
    assert config.ring_degree == 1
    assert config.ulysses_degree == 2
    assert config.mesh is cp_mesh


def test_enable_context_parallel_rejects_ddp_context():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _enable_context_parallel

    context = SimpleNamespace(strategy_config=DDPConfig())
    with pytest.raises(ValueError, match="requires FSDP2"):
        _enable_context_parallel(_cp_module(), "transformer", context)


@pytest.mark.parametrize(
    ("cp_size", "ring_degree", "ulysses_degree", "expected_ulysses"),
    [
        (2, 2, 1, 1),
        (2, 2, None, 1),
        (4, 2, 2, 2),
    ],
)
def test_enable_context_parallel_supports_ring_and_hybrid_splits(
    monkeypatch, cp_size, ring_degree, ulysses_degree, expected_ulysses
):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _enable_context_parallel
    from nemo_automodel.components.distributed import mesh_utils

    cp_mesh = Mock()
    create_mesh = Mock(return_value=cp_mesh)
    monkeypatch.setattr(mesh_utils, "create_ring_ulysses_mesh", create_mesh)

    module = _cp_module()
    context = _fsdp2_context(cp_size=cp_size, ring_degree=ring_degree, ulysses_degree=ulysses_degree)
    _enable_context_parallel(module, "transformer", context)

    create_mesh.assert_called_once_with(context.device_mesh, ring_degree=ring_degree, ulysses_degree=expected_ulysses)
    module.enable_parallelism.assert_called_once()
    config = module.enable_parallelism.call_args.kwargs["config"]
    assert config.ring_degree == ring_degree
    assert config.ulysses_degree == expected_ulysses
    assert config.mesh is cp_mesh


@pytest.mark.parametrize(
    ("cp_size", "ring_degree", "ulysses_degree"),
    [
        (2, 0, 1),
        (2, -2, -1),
    ],
)
def test_enable_context_parallel_rejects_non_positive_split(cp_size, ring_degree, ulysses_degree):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _enable_context_parallel

    with pytest.raises(ValueError, match="must equal cp_size"):
        _enable_context_parallel(
            _cp_module(),
            "transformer",
            _fsdp2_context(cp_size=cp_size, ring_degree=ring_degree, ulysses_degree=ulysses_degree),
        )


def test_enable_context_parallel_allows_ulysses_with_activation_checkpointing(monkeypatch):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _enable_context_parallel
    from nemo_automodel.components.distributed import mesh_utils

    cp_mesh = Mock()
    create_mesh = Mock(return_value=cp_mesh)
    monkeypatch.setattr(mesh_utils, "create_ring_ulysses_mesh", create_mesh)

    module = _cp_module()
    context = _fsdp2_context(cp_size=2, ring_degree=1, ulysses_degree=2, activation_checkpointing=True)
    _enable_context_parallel(module, "transformer", context)

    create_mesh.assert_called_once_with(context.device_mesh, ring_degree=1, ulysses_degree=2)
    module.enable_parallelism.assert_called_once()


def test_enable_context_parallel_rejects_ring_degree_above_two():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _enable_context_parallel

    with pytest.raises(ValueError, match="huggingface/diffusers#15510"):
        _enable_context_parallel(
            _cp_module(),
            "transformer",
            _fsdp2_context(cp_size=4, ring_degree=4, ulysses_degree=1),
        )


@pytest.mark.parametrize("activation_checkpointing", [True, "selective"])
def test_enable_context_parallel_rejects_ring_with_activation_checkpointing(activation_checkpointing):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _enable_context_parallel

    with pytest.raises(ValueError, match="huggingface/diffusers#15687"):
        _enable_context_parallel(
            _cp_module(),
            "transformer",
            _fsdp2_context(
                cp_size=2,
                ring_degree=2,
                ulysses_degree=1,
                activation_checkpointing=activation_checkpointing,
            ),
        )


def test_enable_context_parallel_rejects_mismatched_split():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _enable_context_parallel

    with pytest.raises(ValueError, match="must equal cp_size"):
        _enable_context_parallel(
            _cp_module(),
            "transformer",
            _fsdp2_context(cp_size=2, ulysses_degree=4),
        )


def test_enable_context_parallel_requires_cp_plan():
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _enable_context_parallel

    module = Mock(spec=["enable_parallelism", "_cp_plan"])
    module._cp_plan = None
    with pytest.raises(ValueError, match="_cp_plan"):
        _enable_context_parallel(module, "transformer", _fsdp2_context(cp_size=2))


def test_apply_parallelization_enables_cp_before_parallelize(monkeypatch):
    from nemo_automodel._diffusers import auto_diffusion_pipeline as adp

    call_order = []
    module = torch.nn.Linear(2, 2)
    pipe = SimpleNamespace(components={"transformer": module})

    context = _fsdp2_context(cp_size=2)
    monkeypatch.setattr(adp, "parallelize_model", Mock(side_effect=lambda m, c: call_order.append("parallelize") or m))
    monkeypatch.setattr(adp, "compile_parallelized_model", Mock())
    monkeypatch.setattr(adp, "attach_parallelizer", Mock())
    monkeypatch.setattr(
        adp, "_enable_context_parallel", Mock(side_effect=lambda *a, **k: call_order.append("enable_cp"))
    )
    monkeypatch.setattr(adp.torch.distributed, "is_initialized", Mock(return_value=True))

    adp._apply_parallelization(pipe, context, ["transformer"])

    assert call_order == ["enable_cp", "parallelize"]


def test_apply_parallelization_skips_cp_when_disabled(monkeypatch):
    from nemo_automodel._diffusers import auto_diffusion_pipeline as adp

    module = torch.nn.Linear(2, 2)
    pipe = SimpleNamespace(components={"transformer": module})

    context = _fsdp2_context()
    monkeypatch.setattr(adp, "parallelize_model", Mock(side_effect=lambda m, c: m))
    monkeypatch.setattr(adp, "compile_parallelized_model", Mock())
    monkeypatch.setattr(adp, "attach_parallelizer", Mock())
    enable_cp = Mock()
    monkeypatch.setattr(adp, "_enable_context_parallel", enable_cp)
    monkeypatch.setattr(adp.torch.distributed, "is_initialized", Mock(return_value=True))

    adp._apply_parallelization(pipe, context, ["transformer"])

    enable_cp.assert_not_called()


# ---------------------------------------------------------------------------
# Modular checkpoint loading (modular_model_index.json, e.g. FLUX.3)
# ---------------------------------------------------------------------------


def _write_modular_index(tmp_path, entry=("diffusers", "FakeTransformer")):
    import json

    index = {
        "_class_name": "Flux3ModularPipeline",
        "_blocks_class_name": "Flux3AutoBlocks",
        "transformer": [
            entry[0],
            entry[1],
            {
                "type_hint": list(entry),
                "pretrained_model_name_or_path": str(tmp_path),
                "subfolder": "transformer",
                "variant": None,
                "revision": None,
            },
        ],
    }
    (tmp_path / "modular_model_index.json").write_text(json.dumps(index))


def test_from_pretrained_modular_checkpoint_loads_transformer_only(tmp_path):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    _write_modular_index(tmp_path)
    transformer = DummyModule()
    mock_cls = MagicMock()
    mock_cls.from_pretrained.return_value = transformer

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}._import_diffusers_class", return_value=mock_cls) as mock_import,
    ):
        pipe = NeMoAutoDiffusionPipeline.from_pretrained(
            str(tmp_path), move_to_device=False, torch_dtype=torch.bfloat16, load_for_training=True
        )

    assert isinstance(pipe, NeMoAutoDiffusionPipeline)
    assert pipe.transformer is transformer
    mock_import.assert_called_once_with("FakeTransformer")
    call_args, call_kwargs = mock_cls.from_pretrained.call_args
    assert call_args == (str(tmp_path),)
    assert call_kwargs["subfolder"] == "transformer"
    assert call_kwargs["torch_dtype"] == torch.bfloat16


def test_from_pretrained_modular_forwards_config_overrides(tmp_path):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    _write_modular_index(tmp_path)
    mock_cls = MagicMock()
    mock_cls.from_pretrained.return_value = DummyModule()

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}._import_diffusers_class", return_value=mock_cls),
    ):
        NeMoAutoDiffusionPipeline.from_pretrained(
            str(tmp_path),
            move_to_device=False,
            transformer_config_overrides={"gen_type": "image", "cond_type": None},
        )

    call_kwargs = mock_cls.from_pretrained.call_args[1]
    assert call_kwargs["gen_type"] == "image"
    assert call_kwargs["cond_type"] is None


def test_from_pretrained_config_overrides_rejected_for_classic_checkpoint(tmp_path):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    (tmp_path / "model_index.json").write_text("{}")

    with patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True):
        with pytest.raises(ValueError, match="transformer_config_overrides is only supported for modular"):
            NeMoAutoDiffusionPipeline.from_pretrained(
                str(tmp_path),
                move_to_device=False,
                transformer_config_overrides={"gen_type": "image"},
            )


def test_from_pretrained_classic_checkpoint_ignores_modular_path(tmp_path):
    # When both index files exist, the classic pipeline path wins.
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    (tmp_path / "model_index.json").write_text("{}")
    _write_modular_index(tmp_path)

    dummy_pipe = DummyPipeline({"transformer": DummyModule()})
    mock_diffusion_pipeline = MagicMock()
    mock_diffusion_pipeline.from_pretrained.return_value = dummy_pipe

    with (
        patch(f"{MODULE_PATH}.DIFFUSERS_AVAILABLE", True),
        patch(f"{MODULE_PATH}.DiffusionPipeline", mock_diffusion_pipeline),
    ):
        pipe = NeMoAutoDiffusionPipeline.from_pretrained(str(tmp_path), move_to_device=False)

    assert pipe is dummy_pipe
    mock_diffusion_pipeline.from_pretrained.assert_called_once()


def _write_two_transformer_checkpoint(model_dir, transformer_cls_name, make_transformer, pipeline_cls_name):
    """Write a checkpoint whose transformer/ is filled with 1.0 and transformer_full/ with 2.0.

    Both folders share one config, as in Lightricks/LTX-2.5-Diffusers, so only the weights tell them apart.
    """
    import json

    from diffusers import FlowMatchEulerDiscreteScheduler

    for subfolder, marker in (("transformer", 1.0), ("transformer_full", 2.0)):
        transformer = make_transformer()
        with torch.no_grad():
            for param in transformer.parameters():
                param.fill_(marker)
        transformer.save_pretrained(model_dir / subfolder)
    FlowMatchEulerDiscreteScheduler().save_pretrained(model_dir / "scheduler")
    (model_dir / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": pipeline_cls_name,
                "transformer": ["diffusers", transformer_cls_name],
                "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            }
        )
    )


def _tiny_ltx2_transformer():
    from diffusers import LTX2VideoTransformer3DModel

    return LTX2VideoTransformer3DModel(
        in_channels=8,
        out_channels=8,
        num_attention_heads=2,
        attention_head_dim=8,
        cross_attention_dim=16,
        audio_in_channels=8,
        audio_out_channels=8,
        audio_num_attention_heads=2,
        audio_attention_head_dim=8,
        audio_cross_attention_dim=16,
        num_layers=1,
        caption_channels=16,
    )


def _tiny_wan_transformer():
    from diffusers import WanTransformer3DModel

    return WanTransformer3DModel(
        num_attention_heads=2,
        attention_head_dim=16,
        in_channels=4,
        out_channels=4,
        text_dim=32,
        freq_dim=16,
        ffn_dim=32,
        num_layers=1,
    )


def test_from_pretrained_transformer_subfolder_loads_that_folder(tmp_path):
    # Real diffusers pipeline assembly, LTX-2.5 layout. The documented download skips transformer/.
    import shutil

    from diffusers import LTX2Pipeline

    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    _write_two_transformer_checkpoint(tmp_path, "LTX2VideoTransformer3DModel", _tiny_ltx2_transformer, "LTX2Pipeline")
    shutil.rmtree(tmp_path / "transformer")
    # Components this test does not need.
    unused = dict.fromkeys(("vae", "audio_vae", "text_encoder", "tokenizer", "connectors", "vocoder"))

    pipe = NeMoAutoDiffusionPipeline.from_pretrained(
        str(tmp_path),
        torch_dtype=torch.float32,
        move_to_device=False,
        transformer_subfolder="transformer_full",
        **unused,
    )

    assert isinstance(pipe, LTX2Pipeline)
    assert all(torch.all(param == 2.0) for param in pipe.transformer.parameters())


def test_from_pretrained_transformer_subfolder_applies_loading_options(tmp_path):
    # The loading options must reach the subfolder transformer as they reach every other component.
    from diffusers import LTX2VideoTransformer3DModel

    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    _write_two_transformer_checkpoint(tmp_path, "LTX2VideoTransformer3DModel", _tiny_ltx2_transformer, "LTX2Pipeline")
    unused = dict.fromkeys(("vae", "audio_vae", "text_encoder", "tokenizer", "connectors", "vocoder"))

    options = {
        "use_safetensors": True,
        "low_cpu_mem_usage": True,
        "disable_mmap": True,
        "use_flashpack": False,
    }

    with patch.object(
        LTX2VideoTransformer3DModel, "from_pretrained", wraps=LTX2VideoTransformer3DModel.from_pretrained
    ) as load:
        pipe = NeMoAutoDiffusionPipeline.from_pretrained(
            str(tmp_path),
            torch_dtype=torch.float32,
            move_to_device=False,
            transformer_subfolder="transformer_full",
            **options,
            **unused,
        )

    load.assert_called_once()
    assert {name: load.call_args.kwargs.get(name) for name in options} == options
    assert all(torch.all(param == 2.0) for param in pipe.transformer.parameters())


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("device_map", "cpu"),
        ("dtype", torch.float32),
        ("max_memory", {0: "10GB"}),
        ("offload_folder", "offload"),
        ("offload_state_dict", True),
        ("quantization_config", object()),
        ("torch_dtype", {"transformer": torch.bfloat16, "default": torch.float32}),
        ("transformer", torch.nn.Identity()),
        ("variant", "fp16"),
    ],
)
def test_from_pretrained_transformer_subfolder_rejects_per_component_options(tmp_path, option, value):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    (tmp_path / "model_index.json").write_text('{"_class_name": "LTX2Pipeline"}')

    with pytest.raises(ValueError, match=rf"does not support the loading options \['{option}'\]"):
        NeMoAutoDiffusionPipeline.from_pretrained(
            str(tmp_path), move_to_device=False, transformer_subfolder="transformer_full", **{option: value}
        )


@pytest.mark.parametrize("option", ["ignore_mismatched_sizes", "use_safetensor"])
def test_from_pretrained_transformer_subfolder_for_training_rejects_options_it_drops(tmp_path, option):
    # No pipeline is assembled, so nothing would use the option or warn that it is unknown.
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    (tmp_path / "model_index.json").write_text('{"_class_name": "LTX2Pipeline"}')

    with pytest.raises(ValueError, match=rf"does not support the loading options \['{option}'\]"):
        NeMoAutoDiffusionPipeline.from_pretrained(
            str(tmp_path),
            move_to_device=False,
            components_to_load=["transformer"],
            load_for_training=True,
            transformer_subfolder="transformer_full",
            **{option: True},
        )


def test_from_pretrained_transformer_subfolder_ignores_weights_at_the_root(tmp_path):
    # Given a directory and a subfolder with a single weight file, diffusers prefers a weight file in the directory.
    import shutil

    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    _write_two_transformer_checkpoint(tmp_path, "LTX2VideoTransformer3DModel", _tiny_ltx2_transformer, "LTX2Pipeline")
    shutil.copy(tmp_path / "transformer" / "diffusion_pytorch_model.safetensors", tmp_path)

    pipe = NeMoAutoDiffusionPipeline.from_pretrained(
        str(tmp_path),
        torch_dtype=torch.float32,
        move_to_device=False,
        components_to_load=["transformer"],
        load_for_training=True,
        transformer_subfolder="transformer_full",
    )

    assert all(torch.all(param == 2.0) for param in pipe.transformer.parameters())


def test_from_pretrained_transformer_subfolder_names_a_missing_folder(tmp_path):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    _write_two_transformer_checkpoint(tmp_path, "LTX2VideoTransformer3DModel", _tiny_ltx2_transformer, "LTX2Pipeline")

    with pytest.raises(ValueError, match="has no 'transformer_ful' folder"):
        NeMoAutoDiffusionPipeline.from_pretrained(
            str(tmp_path), move_to_device=False, transformer_subfolder="transformer_ful"
        )


def test_from_pretrained_transformer_subfolder_rejects_pipeline_that_drops_it(tmp_path):
    # WanPipeline declares `transformer` optional, so diffusers loads transformer/ and drops the one passed in.
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    _write_two_transformer_checkpoint(tmp_path, "WanTransformer3DModel", _tiny_wan_transformer, "WanPipeline")

    with pytest.raises(ValueError, match="WanPipeline did not use the transformer loaded from 'transformer_full'"):
        NeMoAutoDiffusionPipeline.from_pretrained(
            str(tmp_path),
            torch_dtype=torch.float32,
            move_to_device=False,
            transformer_subfolder="transformer_full",
            vae=None,
            text_encoder=None,
            tokenizer=None,
        )


@pytest.mark.parametrize(
    ("pipeline_cls_name", "transformer_cls_name", "make_transformer"),
    [
        ("LTX2Pipeline", "LTX2VideoTransformer3DModel", _tiny_ltx2_transformer),
        # Assembling WanPipeline would drop the subfolder transformer; loading it alone does not.
        ("WanPipeline", "WanTransformer3DModel", _tiny_wan_transformer),
    ],
)
def test_from_pretrained_transformer_subfolder_for_training_loads_only_it(
    tmp_path, monkeypatch, pipeline_cls_name, transformer_cls_name, make_transformer
):
    # The training recipe needs only the denoiser; assembling the pipeline would also load the
    # text encoder and the other components into host memory on every rank.
    import nemo_automodel._diffusers.auto_diffusion_pipeline as adp

    _write_two_transformer_checkpoint(tmp_path, transformer_cls_name, make_transformer, pipeline_cls_name)

    class _NoAssembly:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise AssertionError("the pipeline was assembled")

    monkeypatch.setattr(adp, "DiffusionPipeline", _NoAssembly)

    pipe = adp.NeMoAutoDiffusionPipeline.from_pretrained(
        str(tmp_path),
        torch_dtype=torch.float32,
        move_to_device=False,
        components_to_load=["transformer"],
        load_for_training=True,
        transformer_subfolder="transformer_full",
        # Accepted: a loading option the recipe passes, a Hub option, and a component turned off.
        low_cpu_mem_usage=True,
        local_files_only=True,
        vae=None,
    )

    assert isinstance(pipe, adp.NeMoAutoDiffusionPipeline)
    assert [name for name, _ in adp._iter_pipeline_modules(pipe)] == ["transformer"]
    assert all(torch.all(param == 2.0) for param in pipe.transformer.parameters())


def test_from_pretrained_transformer_subfolder_requires_model_index(tmp_path):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    _write_modular_index(tmp_path)

    with pytest.raises(ValueError, match="requires a checkpoint with a model_index.json"):
        NeMoAutoDiffusionPipeline.from_pretrained(
            str(tmp_path), move_to_device=False, transformer_subfolder="transformer_full"
        )


def test_load_modular_transformer_missing_entry_raises(tmp_path):
    import json

    from nemo_automodel._diffusers.auto_diffusion_pipeline import _load_modular_transformer

    (tmp_path / "modular_model_index.json").write_text(json.dumps({"_class_name": "Flux3ModularPipeline"}))

    with pytest.raises(ValueError, match="no valid 'transformer' entry"):
        _load_modular_transformer(str(tmp_path), torch_dtype=torch.float32)


def test_load_modular_transformer_non_diffusers_library_raises(tmp_path):
    from nemo_automodel._diffusers.auto_diffusion_pipeline import _load_modular_transformer

    _write_modular_index(tmp_path, entry=("transformers", "SomeModel"))

    with pytest.raises(ValueError, match="only diffusers"):
        _load_modular_transformer(str(tmp_path), torch_dtype=torch.float32)


def test_modular_inference_loads_components_and_preserves_vae_precision(tmp_path):
    """Inference must return a callable pipeline and retain its FP32 image VAE."""
    from nemo_automodel._diffusers.auto_diffusion_pipeline import NeMoAutoDiffusionPipeline

    _write_modular_index(tmp_path)
    transformer = torch.nn.Linear(2, 2).to(torch.bfloat16)
    vae = torch.nn.Linear(2, 2).to(torch.float32)
    original_vae = vae.weight.detach().clone()
    modular = MagicMock()
    modular.components = {"transformer": transformer, "vae": vae}
    modular.transformer = transformer
    with (
        patch("diffusers.ModularPipeline.from_pretrained", return_value=modular),
        patch(f"{MODULE_PATH}._load_modular_transformer", return_value=NeMoAutoDiffusionPipeline(transformer)),
    ):
        pipe = NeMoAutoDiffusionPipeline.from_pretrained(
            str(tmp_path), device=torch.device("cpu"), torch_dtype=torch.bfloat16
        )
    assert pipe is modular
    modular.load_components.assert_called_once()
    assert modular.load_components.call_args.kwargs in [
        {
            dtype_key: {"default": torch.bfloat16, "vae": torch.float32},
            "pretrained_model_name_or_path": {},
            "revision": {},
        }
        for dtype_key in ("dtype", "torch_dtype")
    ]
    assert vae.weight.dtype == torch.float32
    assert torch.equal(vae.weight, original_vae)
    assert transformer.weight.dtype == torch.bfloat16
