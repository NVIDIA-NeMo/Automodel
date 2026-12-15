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

import pytest
import torch
import torch.nn as nn

from nemo_automodel.components._peft.lora import patch_moe_module
from nemo_automodel.components._peft.lora_experts import GroupedExpertsLoRA
from nemo_automodel.components._peft.lora_experts_nvfp4 import GroupedExpertsLoRANVFP4
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import GroupedExperts
from nemo_automodel.components.moe.nvfp4_state_dict import ExpertCheckpointLayout
from nemo_automodel.components.moe.quantized_experts import (
    GroupedExpertsNVFP4,
    prepare_nvfp4_expert_load,
    validate_packed_nvfp4_experts,
)
from nemo_automodel.components.quantization.nvfp4 import NVFP4_BLOCK_SIZE, dequantize_nvfp4
from tests.unit_tests._peft.test_lora_experts_nvfp4_after_down import fill_packed_nvfp4

BASE_NAMES = ("gate_and_up_projs", "down_projs")
PACKED_NAMES = {
    "gate_and_up_projs_nvfp4",
    "gate_and_up_projs_scales",
    "gate_and_up_projs_global",
    "down_projs_nvfp4",
    "down_projs_scales",
    "down_projs_global",
}
LORA_NAMES = {"lora_gate_and_up_A", "lora_gate_and_up_B", "lora_down_A", "lora_down_B"}


@pytest.fixture
def device():
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


@pytest.fixture
def moe_config():
    # Both contraction dims divisible by the NVFP4 block (16) and grouped-GEMM aligned.
    return MoEConfig(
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
        dim=64,
        inter_dim=128,
        moe_inter_dim=64,
        norm_topk_prob=False,
        expert_activation="swiglu",
        dtype=torch.bfloat16,
    )


def _grouped_mm_available(device: torch.device) -> bool:
    x = torch.randn(4, 64, dtype=torch.bfloat16, device=device)
    w = torch.randn(2, 64, 128, dtype=torch.bfloat16, device=device)
    try:
        torch._grouped_mm(x, w, offs=torch.tensor([2, 4], dtype=torch.int32, device=device))
    except (RuntimeError, NotImplementedError):
        return False
    return True


def _materialized_experts(moe_config, device) -> GroupedExperts:
    orig = GroupedExperts(moe_config).to(device)
    orig.use_torch_mm = True
    with torch.no_grad():
        orig.init_weights(buffer_device=device)
    return orig


def _packed_experts(moe_config, device=None) -> GroupedExpertsNVFP4:
    """Packed frozen experts as a model builds them for an NVFP4 checkpoint: empty storage on ``device``."""
    backend = BackendConfig(experts="torch_mm", dispatcher="torch")
    if device is None:
        return GroupedExpertsNVFP4(moe_config, backend)
    with torch.device(device):
        return GroupedExpertsNVFP4(moe_config, backend)


def _mirror_packed_into_(packed_module, experts) -> None:
    """Write random NVFP4 tensors into ``packed_module`` and the weights they decode to into ``experts``.

    The packed tensors are generated directly; the unquantized reference then holds exactly the weights
    the packed module computes with.
    """
    fill_packed_nvfp4(packed_module, torch.Generator().manual_seed(3))
    with torch.no_grad():
        for name in ("gate_and_up_projs", "down_projs"):
            param = getattr(experts, name)
            codes, scales, rows = (packed_module.get_parameter(n) for n in packed_module.nvfp4_parameter_names(name))
            param.copy_(dequantize_nvfp4(codes, scales, rows, param.dtype).transpose(-2, -1))


def _routing_inputs(moe_config, num_tokens, device, dtype):
    torch.manual_seed(7)
    x = torch.randn(num_tokens, moe_config.dim, dtype=dtype, device=device, requires_grad=True)
    indices = torch.stack(
        [
            torch.randperm(moe_config.n_routed_experts, device=device)[: moe_config.n_activated_experts]
            for _ in range(num_tokens)
        ]
    )
    weights = torch.rand(num_tokens, moe_config.n_activated_experts, dtype=dtype, device=device)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    token_mask = torch.ones(num_tokens, dtype=torch.bool, device=device)
    return x, token_mask, weights, indices


def test_nvfp4_module_holds_empty_packed_storage(moe_config, device):
    lora = GroupedExpertsLoRANVFP4(_packed_experts(moe_config, device), lora_dim=8, alpha=16)

    assert lora._nvfp4_resident
    assert not hasattr(lora, "gate_and_up_projs") and not hasattr(lora, "down_projs")
    assert lora.gate_and_up_projs_nvfp4.dtype == torch.uint8
    assert lora.gate_and_up_projs_scales.dtype == torch.float8_e4m3fn
    assert lora.gate_and_up_projs_global.dtype == torch.float32
    assert not lora.gate_and_up_projs_nvfp4.requires_grad
    # Checkpoint orientation [E, out, in]: codes pack the contraction dim, one e4m3 scale per block, one row scale.
    assert lora.gate_and_up_projs_nvfp4.shape == (4, 2 * moe_config.moe_inter_dim, moe_config.dim // 2)
    assert lora.gate_and_up_projs_scales.shape == (4, 2 * moe_config.moe_inter_dim, moe_config.dim // NVFP4_BLOCK_SIZE)
    assert lora.gate_and_up_projs_global.shape == (4, 2 * moe_config.moe_inter_dim)
    assert lora.down_projs_nvfp4.shape == (4, moe_config.dim, moe_config.moe_inter_dim // 2)
    assert {n for n, p in lora.named_parameters() if p.requires_grad} == LORA_NAMES
    # The storage sits on the device the experts were built on and is empty until a checkpoint load fills it.
    assert all(p.device == device for p in lora.parameters())
    assert all(torch.count_nonzero(lora.get_parameter(name).view(torch.uint8)) == 0 for name in PACKED_NAMES)


# On CPU, the grouped GEMM accumulates the packed path's transposed weight view in a different order than the
# bf16 module's contiguous weight, so a few elements can differ by one bf16 ulp; on CUDA both match exactly.
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_forward_backward_matches_bf16(moe_config, device):
    """With NVFP4-representable base weights, the packed module must match the bf16 module."""
    if not _grouped_mm_available(device):
        pytest.skip("torch._grouped_mm is not available on this device")
    orig = _materialized_experts(moe_config, device)

    ref = GroupedExpertsLoRA(orig, lora_dim=8, alpha=16).to(device)
    q = GroupedExpertsLoRANVFP4(_packed_experts(moe_config, device), lora_dim=8, alpha=16).to(device)
    _mirror_packed_into_(q, orig)
    with torch.no_grad():
        for name in LORA_NAMES:
            getattr(q, name).data.copy_(getattr(ref, name).data)

    x_ref, token_mask, weights, indices = _routing_inputs(moe_config, 32, device, torch.bfloat16)
    x_q = x_ref.detach().clone().requires_grad_(True)

    y_ref = ref(x_ref, token_mask, weights, indices)
    y_q = q(x_q, token_mask, weights, indices)
    torch.testing.assert_close(y_q, y_ref, atol=1e-6, rtol=1e-6)

    y_ref.float().pow(2).sum().backward()
    y_q.float().pow(2).sum().backward()
    torch.testing.assert_close(x_q.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for name in LORA_NAMES:
        torch.testing.assert_close(getattr(q, name).grad, getattr(ref, name).grad, atol=1e-5, rtol=1e-5)
    assert q.gate_and_up_projs_nvfp4.grad is None and q.down_projs_nvfp4.grad is None


def test_nvfp4_no_routed_tokens(moe_config, device):
    """The all-masked dummy path must run and keep LoRA gradients flowing."""
    q = GroupedExpertsLoRANVFP4(_packed_experts(moe_config, device), lora_dim=8, alpha=16).to(device)
    x, _, weights, indices = _routing_inputs(moe_config, 8, device, torch.bfloat16)
    token_mask = torch.zeros(8, dtype=torch.bool, device=device)

    y = q(x, token_mask, weights, indices)
    assert y.shape == x.shape
    y.float().sum().backward()
    assert x.grad is not None


def test_nvfp4_requires_torch_mm_backend(moe_config):
    with pytest.raises(NotImplementedError, match="torch_mm"):
        GroupedExpertsNVFP4(moe_config)  # no backend: the per-expert loop
    with pytest.raises(NotImplementedError, match="torch_mm"):
        GroupedExpertsNVFP4(moe_config, BackendConfig(experts="torch", dispatcher="torch"))


def test_patch_moe_module_wraps_packed_experts(moe_config, device):
    """LoRA follows the storage the model built; the recipe key converts nothing."""
    packed = _packed_experts(moe_config, device)
    for expert_weight_format in ("unquantized", "nvfp4"):
        patched = patch_moe_module(packed, dim=8, alpha=16, expert_weight_format=expert_weight_format)
        assert isinstance(patched, GroupedExpertsLoRANVFP4)
        assert patched.gate_and_up_projs_nvfp4.data_ptr() == packed.gate_and_up_projs_nvfp4.data_ptr()
    unquantized = patch_moe_module(
        _materialized_experts(moe_config, device), dim=8, alpha=16, expert_weight_format="nvfp4"
    )
    assert type(unquantized) is GroupedExpertsLoRA
    with pytest.raises(ValueError, match="cannot wrap experts that hold NVFP4"):
        patch_moe_module(packed, dim=8, alpha=16, expert_weight_format="mxfp4")
    with pytest.raises(ValueError, match="'nvfp4'"):
        patch_moe_module(packed, dim=8, alpha=16, expert_weight_format="int8")


def test_frozen_experts_are_built_with_packed_storage_only(moe_config):
    with torch.device("meta"):
        q = _packed_experts(moe_config)

    assert q._nvfp4_resident
    assert not hasattr(q, "gate_and_up_projs")
    assert q.gate_and_up_projs_nvfp4.is_meta and q.gate_and_up_projs_nvfp4.dtype == torch.uint8
    assert q.down_projs_scales.is_meta and q.down_projs_scales.dtype == torch.float8_e4m3fn
    assert q.down_projs_global.is_meta and q.down_projs_global.dtype == torch.float32
    assert q.gate_and_up_projs_nvfp4.shape == (4, 2 * moe_config.moe_inter_dim, moe_config.dim // 2)
    assert [n for n, p in q.named_parameters() if p.requires_grad] == []
    # The six packed tensors are the module's only parameters: the base checkpoint load fills them.
    assert {n for n, _ in q.named_parameters()} == PACKED_NAMES


def test_lora_on_packed_experts_adds_trainable_adapters(moe_config):
    with torch.device("meta"):
        q = GroupedExpertsLoRANVFP4(_packed_experts(moe_config), lora_dim=8, alpha=16)

    assert q._nvfp4_resident
    assert not hasattr(q, "gate_and_up_projs")
    assert q.gate_and_up_projs_nvfp4.is_meta
    assert {n for n, p in q.named_parameters() if p.requires_grad} == LORA_NAMES
    assert {n for n, p in q.named_parameters() if not p.requires_grad} == PACKED_NAMES


def test_expert_dims_must_fill_whole_blocks(moe_config):
    moe_config.moe_inter_dim = 72
    with pytest.raises(ValueError, match="divisible by 16"):
        _packed_experts(moe_config)


class _Adapter(ExpertCheckpointLayout):
    def __init__(self):
        self.expert_storage_format = "bf16"

    def set_expert_storage_format(self, storage_format):
        self.expert_storage_format = storage_format

    def expected_expert_tensors(self):
        return {}


class _TinyModel(nn.Module):
    def __init__(self, experts, adapter=True):
        super().__init__()
        if adapter:
            self.state_dict_adapter = _Adapter()
        self.experts = experts


@pytest.mark.parametrize("lora", (False, True))
def test_adapter_reads_the_packed_layout_for_model_built_experts(moe_config, lora):
    with torch.device("meta"):
        experts = _packed_experts(moe_config)
        model = _TinyModel(patch_moe_module(experts) if lora else experts)
        unquantized = _TinyModel(GroupedExperts(moe_config))
    prepare_nvfp4_expert_load(model, None)
    prepare_nvfp4_expert_load(unquantized, None)
    assert model.state_dict_adapter.expert_storage_format == "nvfp4"
    assert unquantized.state_dict_adapter.expert_storage_format == "bf16"
    with pytest.raises(NotImplementedError, match="ExpertCheckpointLayout"):
        prepare_nvfp4_expert_load(_TinyModel(experts, adapter=False), None)


def test_deprecated_recipe_key_only_asserts_that_the_model_built_packed_experts(moe_config, caplog):
    """``peft.expert_weight_format: nvfp4`` converts nothing: it is refused for an unquantized model."""
    kwargs = dict(has_peft=True, device_mesh=None, ep_size=1, pp_size=1, loads_base_checkpoint=True)
    with torch.device("meta"):
        packed = _TinyModel(_packed_experts(moe_config))
        unquantized = _TinyModel(GroupedExperts(moe_config))
    validate_packed_nvfp4_experts(unquantized, nvfp4_requested=False, **kwargs)
    with pytest.raises(ValueError, match="the model built no packed NVFP4 experts"):
        validate_packed_nvfp4_experts(unquantized, nvfp4_requested=True, **kwargs)
    with caplog.at_level("WARNING"):
        validate_packed_nvfp4_experts(packed, nvfp4_requested=False, **kwargs)
    assert "deprecated" not in caplog.text
    with caplog.at_level("WARNING"):
        validate_packed_nvfp4_experts(packed, nvfp4_requested=True, **kwargs)
    assert "deprecated and has no effect" in caplog.text


def test_frozen_dtype_casts_keep_packed_storage(moe_config):
    """The scale tensors are part of the format: the frozen-parameter casts must leave them alone."""
    from nemo_automodel.components.models.common.utils import (
        cast_frozen_modules_to_compute_dtype,
        prepare_frozen_parameters_for_sharding,
    )
    from nemo_automodel.components.moe.quantized_experts import packed_expert_parameters

    lora = GroupedExpertsLoRANVFP4(_packed_experts(moe_config, torch.device("cpu")), lora_dim=8, alpha=16)
    model = nn.Module()
    model.experts = lora
    model.dense = nn.Linear(8, 8).to(torch.float32)  # an ordinary frozen fp32 weight, which the casts do reduce
    model.dense.requires_grad_(False)
    # An ordinary frozen fp32 parameter of the packed module (an expert bias, say) follows the ordinary rules.
    lora.register_parameter("extra_bias", nn.Parameter(torch.zeros(4, 8), requires_grad=False))
    expected = {
        "gate_and_up_projs_nvfp4": torch.uint8,
        "gate_and_up_projs_scales": torch.float8_e4m3fn,
        "gate_and_up_projs_global": torch.float32,
        "down_projs_nvfp4": torch.uint8,
        "down_projs_scales": torch.float8_e4m3fn,
        "down_projs_global": torch.float32,
    }
    assert lora.gate_and_up_projs_global._hf_compute_dtype == torch.float32
    assert lora.gate_and_up_projs_scales._hf_compute_dtype == torch.float8_e4m3fn

    prepare_frozen_parameters_for_sharding(model, torch.bfloat16, keep_storage=packed_expert_parameters(model))
    cast_frozen_modules_to_compute_dtype(model, torch.bfloat16, keep_storage=packed_expert_parameters(model))

    for name, dtype in expected.items():
        assert getattr(lora, name).dtype == dtype, name
    assert model.dense.weight.dtype == torch.bfloat16  # the ordinary frozen weight was cast as before
    assert lora.extra_bias.dtype == torch.bfloat16
    assert set(lora.packed_parameter_names()) == PACKED_NAMES


@pytest.mark.parametrize("storage_format", ["nvfp4", "mxfp4"])
def test_cast_model_to_dtype_keeps_packed_storage_without_sharding_preparation(moe_config, storage_format):
    """initialize_weights casts the whole model; packed modules carry their dtype contract from registration on,
    so the cast keeps the codes and scales even when prepare_frozen_parameters_for_sharding never ran."""
    from nemo_automodel.components.checkpoint.checkpointing import to_empty_parameters_only
    from nemo_automodel.components.models.common.utils import cast_model_to_dtype
    from nemo_automodel.components.moe.quantized_experts import GroupedExpertsMXFP4

    with torch.device("meta"):
        if storage_format == "nvfp4":
            packed = _packed_experts(moe_config)
        else:
            orig = GroupedExperts(moe_config)
            orig.use_torch_mm = True
            packed = GroupedExpertsMXFP4(orig)
        model = nn.Module()
        model.experts = packed
        model.dense = nn.Linear(8, 8).to(torch.float32)
    model.dense.requires_grad_(False)
    to_empty_parameters_only(model, device=torch.device("cpu"))
    before = {name: parameter.dtype for name, parameter in packed.named_parameters(recurse=False)}

    cast_model_to_dtype(model, torch.bfloat16)

    assert {name: parameter.dtype for name, parameter in packed.named_parameters(recurse=False)} == before
    assert torch.float32 in before.values() or torch.float8_e8m0fnu in before.values()
    assert model.dense.weight.dtype == torch.bfloat16


def test_frozen_storage_cast_skips_packed_modules_without_the_parameter_pin(moe_config):
    """Expert parallelism and accelerate's init_empty_weights re-create parameter objects, dropping the per-parameter
    dtype hint; the storage reduction must still leave the packed module's fp32 row scales alone."""
    from nemo_automodel.components.models.common.utils import prepare_frozen_parameters_for_sharding
    from nemo_automodel.components.moe.quantized_experts import packed_expert_parameters

    lora = GroupedExpertsLoRANVFP4(_packed_experts(moe_config, torch.device("cpu")), lora_dim=8, alpha=16)
    for name in ("gate_and_up_projs_global", "gate_and_up_projs_scales", "down_projs_global", "down_projs_scales"):
        lora.register_parameter(name, nn.Parameter(getattr(lora, name).data, requires_grad=False))  # no pin
        assert not hasattr(getattr(lora, name), "_hf_compute_dtype")
    model = nn.Module()
    model.experts = lora
    model.dense = nn.Linear(8, 8).to(torch.float32)
    model.dense.requires_grad_(False)

    prepare_frozen_parameters_for_sharding(model, torch.bfloat16, keep_storage=packed_expert_parameters(model))

    assert lora.gate_and_up_projs_global.dtype == torch.float32 and lora.down_projs_global.dtype == torch.float32
    assert lora.gate_and_up_projs_scales.dtype == torch.float8_e4m3fn
    assert model.dense.weight.dtype == torch.bfloat16
    assert lora._preserve_parameter_dtypes["gate_and_up_projs_global"] == torch.float32
    assert lora._preserve_parameter_dtypes["down_projs_scales"] == torch.float8_e4m3fn


def test_placeholders_built_under_init_empty_weights_keep_their_pins(moe_config):
    """apply_model_infrastructure applies PEFT under init_empty_weights, whose register_parameter re-creates
    every parameter: the dtype pin must sit on the object that ends up registered."""
    from nemo_automodel.components.models.common.utils import prepare_frozen_parameters_for_sharding
    from nemo_automodel.components.utils.model_utils import init_empty_weights

    with torch.device("meta"):
        packed = _packed_experts(moe_config)
    with init_empty_weights():
        q = GroupedExpertsLoRANVFP4(packed, lora_dim=8, alpha=16)

    assert q.gate_and_up_projs_global.is_meta and q.gate_and_up_projs_global.dtype == torch.float32
    assert q.gate_and_up_projs_global._hf_compute_dtype == torch.float32
    assert q.down_projs_scales._hf_compute_dtype == torch.float8_e4m3fn
    model = nn.Module()
    model.experts = q
    prepare_frozen_parameters_for_sharding(model, torch.bfloat16)
    assert q.gate_and_up_projs_global.dtype == torch.float32 and q.down_projs_global.dtype == torch.float32


def test_forward_applies_post_expert_output_like_the_reference(moe_config, device):
    if not _grouped_mm_available(device):
        pytest.skip("torch._grouped_mm is not available on this device")
    orig = _materialized_experts(moe_config, device)
    ref = GroupedExpertsLoRA(orig, lora_dim=8, alpha=16).to(device)
    q = GroupedExpertsLoRANVFP4(_packed_experts(moe_config, device), lora_dim=8, alpha=16).to(device)
    _mirror_packed_into_(q, orig)
    with torch.no_grad():
        for name in LORA_NAMES:
            getattr(q, name).data.copy_(getattr(ref, name).data)
    x, token_mask, weights, indices = _routing_inputs(moe_config, 16, device, torch.bfloat16)
    hook = lambda t: t * 2 + 1  # noqa: E731
    y_ref = ref(x, token_mask, weights, indices, post_expert_output=hook)
    y_q = q(x.detach().clone().requires_grad_(True), token_mask, weights, indices, post_expert_output=hook)
    torch.testing.assert_close(y_q, y_ref, atol=1e-6, rtol=1e-6)
    y_plain = q(x.detach().clone().requires_grad_(True), token_mask, weights, indices)
    assert not torch.equal(y_q, y_plain)


def test_packed_topology_guard():
    from nemo_automodel.components.moe.quantized_experts import validate_packed_expert_topology

    validate_packed_expert_topology("nvfp4", world_size=1, ep_size=1)
    validate_packed_expert_topology("nvfp4", world_size=8, ep_size=8)
    validate_packed_expert_topology("nf4", world_size=16, ep_size=8, pp_size=2)
    validate_packed_expert_topology("unquantized", world_size=16, ep_size=1)
    with pytest.raises(ValueError, match="ep_size == 1"):
        validate_packed_expert_topology("nvfp4", world_size=8, ep_size=1)
    with pytest.raises(ValueError, match="ep_shard=2"):
        validate_packed_expert_topology("nvfp4", world_size=16, ep_size=8)
    with pytest.raises(ValueError, match="expert-shard"):
        validate_packed_expert_topology("mxfp4", world_size=32, ep_size=8, pp_size=2)


def test_exports_refuse_packed_experts(moe_config):
    from nemo_automodel._transformers.peft_export import _merge_and_get_hf_state_dict

    model = nn.Module()
    model.layers = nn.ModuleList([nn.Module()])
    model.layers[0].experts = GroupedExpertsLoRANVFP4(
        _packed_experts(moe_config, torch.device("cpu")), lora_dim=8, alpha=16
    )
    with pytest.raises(ValueError, match="Merged PEFT export is not supported for packed-expert storage"):
        _merge_and_get_hf_state_dict(model)
