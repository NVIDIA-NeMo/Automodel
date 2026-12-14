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

"""Router-weight order and post-expert transforms of the NVFP4-resident expert classes, frozen and with LoRA.

Every class runs its production forward on CPU in FP32 and is compared with an FP64 reference that is
written out per routed slot. The packed parameters are random codes and scales written by this file, and the
reference weights are decoded from them by the decoder in this file (E2M1 code table, E4M3 bit fields, FP32
row scales): no production quantizer or dequantizer is involved. DeepEP/HybridEP transport is replaced by a single-rank dispatcher; the expert math after
dispatch and the production ``_dispatch_tokens`` wrapper are the code under test.
"""

from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components._peft.lora import patch_moe_module
from nemo_automodel.components._peft.lora_experts_nvfp4 import GroupedExpertsDeepEPLoRANVFP4, GroupedExpertsLoRANVFP4
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import GroupedExperts, GroupedExpertsDeepEP
from nemo_automodel.components.moe.quantized_experts import GroupedExpertsDeepEPNVFP4, GroupedExpertsNVFP4

pytestmark = pytest.mark.cpu_only

# Three distinct widths, so a transposed or mis-sized projection cannot pass: the gate/up projection maps
# 16 -> 64 and the down projection 32 -> 16. Both contraction widths are whole NVFP4 blocks.
HIDDEN = 16
INTER = 32
EXPERTS = 4
TOP_K = 2
BLOCK = 16
LORA_RANK = 4
LORA_ALPHA = 8
LORA_NAMES = ("lora_gate_and_up_A", "lora_gate_and_up_B", "lora_down_A", "lora_down_B")

# The reference is FP64, so these bound the FP32 rounding of the module alone (FP32 epsilon is 1.2e-7). Its
# dot products have up to 32 terms, and the activation, RMS norm, router multiply and backward chain compound
# a handful of such roundings. Measured over the whole grid, the largest deviation is 2.9e-6 for outputs
# (magnitude about 1) and 9.4e-6 for gradients (magnitude up to about 50): 2% and 11% of this allowance.
RTOL = 5e-5
ATOL = 5e-5
# The other router-weight order moves about 90% of the output elements by more than this, the largest by
# more than 2. Requiring a mismatch at a tolerance 200x looser than the pass gate shows the gate separates
# the two orders.
NEGATIVE_CONTROL_TOL = 1e-2

_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

PackedExperts = (
    GroupedExpertsNVFP4 | GroupedExpertsDeepEPNVFP4 | GroupedExpertsLoRANVFP4 | GroupedExpertsDeepEPLoRANVFP4
)
# "frozen": packed experts without adapters. "lora": LoRA over floating-point experts, which become packed.
# "packed-lora": LoRA over experts that are already packed, as a model that reads a quantized checkpoint
# builds them; this goes through ``patch_moe_module`` with the default expert_weight_format.
PACKED_CLASSES: dict[str, type[PackedExperts]] = {
    "frozen": GroupedExpertsNVFP4,
    "deepep-frozen": GroupedExpertsDeepEPNVFP4,
    "lora": GroupedExpertsLoRANVFP4,
    "deepep-lora": GroupedExpertsDeepEPLoRANVFP4,
    "packed-lora": GroupedExpertsLoRANVFP4,
    "deepep-packed-lora": GroupedExpertsDeepEPLoRANVFP4,
}


class _SingleRankDispatcher:
    """Expert-sorted dispatch and combine on one rank, in place of the DeepEP/HybridEP transport."""

    def __init__(self) -> None:
        self._token_ids = torch.empty(0, dtype=torch.long)
        self._num_tokens = 0

    def token_permutation2(
        self,
        hidden_states: torch.Tensor,
        num_local_tokens: int,
        token_probs: torch.Tensor,
        token_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Group every routed (token, slot) pair by expert.

        Args:
            hidden_states: Tensor of shape [tokens, hidden].
            num_local_tokens: Number of local tokens.
            token_probs: Tensor of shape [tokens, top_k].
            token_indices: Integer tensor of shape [tokens, top_k]; -1 marks a masked token.

        Returns:
            Activations of shape [routed_rows, hidden] grouped by expert, per-expert row counts of shape
            [experts], and probabilities of shape [routed_rows].
        """
        token_ids, slot_ids = torch.nonzero(token_indices >= 0, as_tuple=True)
        order = torch.argsort(token_indices[token_ids, slot_ids], stable=True)
        token_ids, slot_ids = token_ids[order], slot_ids[order]
        self._token_ids = token_ids
        self._num_tokens = num_local_tokens
        counts = torch.bincount(token_indices[token_ids, slot_ids], minlength=EXPERTS)
        return hidden_states[token_ids], counts, token_probs[token_ids, slot_ids]

    def token_unpermutation(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Sum routed rows back onto their tokens.

        Args:
            hidden_states: Tensor of shape [routed_rows, hidden], in dispatch order.

        Returns:
            Tensor of shape [tokens, hidden].
        """
        combined = torch.zeros(self._num_tokens, hidden_states.shape[-1], dtype=hidden_states.dtype)
        return combined.index_add(0, self._token_ids, hidden_states)


def _config(*, after_down: bool, expert_bias: bool = False) -> MoEConfig:
    return MoEConfig(
        n_routed_experts=EXPERTS,
        n_shared_experts=0,
        n_activated_experts=TOP_K,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=False,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=HIDDEN,
        inter_dim=INTER,
        moe_inter_dim=INTER,
        norm_topk_prob=False,
        expert_bias=expert_bias,
        expert_activation="swiglu",
        apply_router_weight_after_down=after_down,
        dtype=torch.float32,
    )


def _base_experts(kind: str, config: MoEConfig) -> GroupedExperts | GroupedExpertsDeepEP:
    """Build the FP32 expert module that the packed class named ``kind`` replaces."""
    base = (GroupedExpertsDeepEP if kind.startswith("deepep") else GroupedExperts)(
        config, BackendConfig(experts="torch_mm")
    )
    with torch.no_grad():
        for parameter in base.parameters():
            parameter.normal_(std=0.3)
    return base


def fill_packed_nvfp4(module: torch.nn.Module, generator: torch.Generator) -> None:
    """Write random NVFP4 codes and scales into the packed parameters of ``module``, in place.

    Codes take every 4-bit value. Block scales are E4M3 bytes 16..31 (1/32 up to just under 1/8) and row
    scales lie in [0.5, 1.5], so the decoded weights stay below 1.2 in magnitude.
    """
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if name.endswith("_nvfp4"):
                parameter.copy_(torch.randint(0, 256, parameter.shape, generator=generator, dtype=torch.uint8))
            elif name.endswith("_scales"):
                block_bytes = torch.randint(16, 32, parameter.shape, generator=generator, dtype=torch.uint8)
                parameter.view(torch.uint8).copy_(block_bytes)
            elif name.endswith("_global"):
                parameter.copy_(torch.rand(parameter.shape, generator=generator) + 0.5)


def _pack(kind: str, base: GroupedExperts | GroupedExpertsDeepEP) -> PackedExperts:
    """Build the packed class named ``kind`` from ``base`` with random packed weights and a one-rank dispatcher."""
    adapter = dict(lora_dim=LORA_RANK, alpha=LORA_ALPHA, lora_dtype=torch.float32)
    if kind.endswith("packed-lora"):
        frozen = (GroupedExpertsDeepEPNVFP4 if kind.startswith("deepep") else GroupedExpertsNVFP4)(base)
        module = patch_moe_module(frozen, dim=LORA_RANK, alpha=LORA_ALPHA, lora_dtype=torch.float32)
    elif kind.endswith("frozen"):
        module = PACKED_CLASSES[kind](base)
    else:
        module = PACKED_CLASSES[kind](base, **adapter)
    assert type(module) is PACKED_CLASSES[kind]
    fill_packed_nvfp4(module, torch.Generator().manual_seed(7))
    if not kind.endswith("frozen"):
        with torch.no_grad():
            module.lora_gate_and_up_B.normal_(std=0.1)
            module.lora_down_B.normal_(std=0.1)
    if kind.startswith("deepep"):
        # init_token_dispatcher sets these from a device mesh.
        module.n_routed_experts = EXPERTS
        module.ep_size = 1
        module.ep_rank = 0
        module.token_dispatcher = _SingleRankDispatcher()
    return module


def _routing() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build an imbalanced routing problem.

    Expert 2 receives no token (an empty group between non-empty ones), token 5 is masked, and experts
    appear in both top-k slots.

    Returns:
        Activations of shape [tokens, hidden], a boolean mask of shape [tokens], routing probabilities of
        shape [tokens, top_k] in [0.1, 0.9], and expert IDs of shape [tokens, top_k].
    """
    indices = torch.tensor(
        [[0, 1], [1, 0], [0, 3], [3, 1], [1, 0], [0, 1], [3, 0], [0, 1], [1, 3], [0, 3], [3, 1], [1, 0]]
    )
    tokens = indices.shape[0]
    x = torch.randn(tokens, HIDDEN)
    weights = torch.rand(tokens, TOP_K) * 0.8 + 0.1
    token_mask = torch.ones(tokens, dtype=torch.bool)
    token_mask[5] = False
    return x, token_mask, weights, indices


def _rms_norm(expert_output: torch.Tensor) -> torch.Tensor:
    """Normalize every routed row to unit RMS, the kind of transform Muse Spark applies per expert.

    Args:
        expert_output: Tensor of shape [routed_tokens, hidden].

    Returns:
        Tensor of shape [routed_tokens, hidden]. A positive per-row scale of the input cancels.
    """
    return expert_output * torch.rsqrt(expert_output.square().mean(dim=-1, keepdim=True) + 1e-6)


def _decode_e2m1(codes: torch.Tensor) -> torch.Tensor:
    """Decode 4-bit FP4 E2M1 codes: bit 3 is the sign and bits 0-2 index the magnitude table.

    Args:
        codes: Integer tensor of any shape with values in [0, 15].

    Returns:
        FP64 tensor of the same shape.
    """
    magnitude = torch.tensor(_E2M1_MAGNITUDES, dtype=torch.float64)[codes & 0x7]
    return torch.where((codes & 0x8) != 0, -magnitude, magnitude)


def _decode_e4m3(bits: torch.Tensor) -> torch.Tensor:
    """Decode FP8 E4M3 bytes: 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits.

    Args:
        bits: Integer tensor of any shape with values in [0, 255].

    Returns:
        FP64 tensor of the same shape.
    """
    exponent = (bits >> 3) & 0xF
    mantissa = (bits & 0x7).double() / 8
    normal = (1 + mantissa) * torch.pow(2.0, exponent.double() - 7)
    subnormal = mantissa * 2.0**-6
    magnitude = torch.where(exponent == 0, subnormal, normal)
    return torch.where((bits >> 7) != 0, -magnitude, magnitude)


def decode_nvfp4(packed: torch.Tensor, block_scales: torch.Tensor, row_scales: torch.Tensor) -> torch.Tensor:
    """Decode packed NVFP4 weights without the production dequantizer.

    Args:
        packed: ``uint8`` tensor of shape [experts, out_dim, in_dim // 2]; the low nibble of a byte holds
            the even column and the high nibble the following odd column.
        block_scales: ``float8_e4m3fn`` tensor of shape [experts, out_dim, in_dim // 16], one scale per 16
            consecutive columns.
        row_scales: FP32 tensor of shape [experts, out_dim].

    Returns:
        FP64 tensor of shape [experts, out_dim, in_dim], each value ``e2m1 * e4m3 * row scale``.
    """
    codes = packed.long()
    values = torch.stack((_decode_e2m1(codes & 0xF), _decode_e2m1(codes >> 4)), dim=-1).flatten(-2)
    scales = _decode_e4m3(block_scales.view(torch.uint8).long()).repeat_interleave(BLOCK, dim=-1)
    return values * scales * row_scales.double().unsqueeze(-1)


def _decoded_base(module: PackedExperts, name: str) -> torch.Tensor:
    """Decode base projection ``name`` of ``module`` to FP64 compute layout [experts, in_dim, out_dim]."""
    decoded = decode_nvfp4(
        module.get_parameter(name + "_nvfp4"),
        module.get_parameter(name + "_scales"),
        module.get_parameter(name + "_global"),
    )
    return decoded.transpose(-2, -1)


def _reference(
    x: torch.Tensor,
    token_mask: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    gate_up_bias: torch.Tensor | None,
    down_bias: torch.Tensor | None,
    *,
    after_down: bool,
    transform: Callable[[torch.Tensor], torch.Tensor] | None,
) -> torch.Tensor:
    """Compute the routed expert mixture one top-k slot at a time, without grouping or permutation.

    Args:
        x: FP64 tensor of shape [tokens, hidden].
        token_mask: Boolean tensor of shape [tokens].
        weights: FP64 tensor of shape [tokens, top_k].
        indices: Integer tensor of shape [tokens, top_k] with expert IDs.
        gate_up: FP64 tensor of shape [experts, hidden, 2 * inter]; the gate columns precede the up columns.
        down: FP64 tensor of shape [experts, inter, hidden].
        gate_up_bias: Optional FP64 tensor of shape [experts, 2 * inter].
        down_bias: Optional FP64 tensor of shape [experts, hidden].
        after_down: Apply the router weight after ``transform`` instead of inside the activation.
        transform: Optional map from [tokens, hidden] to [tokens, hidden], applied to each expert's output.

    Returns:
        FP64 tensor of shape [tokens, hidden].
    """
    output = torch.zeros_like(x)
    for slot in range(indices.shape[1]):
        expert = indices[:, slot]
        weight = weights[:, slot, None]
        gate_up_out = torch.einsum("th,tho->to", x, gate_up[expert])
        if gate_up_bias is not None:
            gate_up_out = gate_up_out + gate_up_bias[expert]
        gate, up = gate_up_out.chunk(2, dim=-1)
        activated = F.silu(gate) * up
        if not after_down:
            activated = activated * weight
        expert_output = torch.einsum("ti,tih->th", activated, down[expert])
        if down_bias is not None:
            expert_output = expert_output + (down_bias[expert] if after_down else down_bias[expert] * weight)
        if transform is not None:
            expert_output = transform(expert_output)
        if after_down:
            expert_output = expert_output * weight
        output = output + expert_output * token_mask[:, None]
    return output


@pytest.mark.parametrize("expert_bias", [False, True], ids=["no-bias", "bias"])
@pytest.mark.parametrize("with_transform", [False, True], ids=["no-transform", "rms-norm"])
@pytest.mark.parametrize("after_down", [False, True], ids=["weight-before-down", "weight-after-down"])
@pytest.mark.parametrize("kind", list(PACKED_CLASSES))
def test_router_weight_order_and_post_transform_match_reference(
    kind: str, after_down: bool, with_transform: bool, expert_bias: bool
) -> None:
    """Outputs and gradients match the decoded-weight reference for both router-weight orders."""
    torch.manual_seed(41)
    config = _config(after_down=after_down, expert_bias=expert_bias)
    module = _pack(kind, _base_experts(kind, config))
    x, token_mask, weights, indices = _routing()
    x.requires_grad_()
    weights.requires_grad_()
    transform = _rms_norm if with_transform else None
    if transform is None:
        output = module(x, token_mask, weights, indices)
    else:
        output = module(x, token_mask, weights, indices, post_expert_output=transform)

    x_ref = x.detach().double().requires_grad_()
    weights_ref = weights.detach().double().requires_grad_()
    gate_up = _decoded_base(module, "gate_and_up_projs")
    down = _decoded_base(module, "down_projs")
    lora_names = () if kind.endswith("frozen") else LORA_NAMES
    adapters = [module.get_parameter(name) for name in lora_names]
    adapters_ref = [adapter.detach().double().requires_grad_() for adapter in adapters]
    if adapters_ref:
        up_a, up_b, down_a, down_b = adapters_ref
        gate_up = gate_up + module.scale * torch.bmm(up_a, up_b)
        down = down + module.scale * torch.bmm(down_a, down_b)
    gate_up_bias = module.gate_up_proj_bias.double() if expert_bias else None
    down_bias = module.down_proj_bias.double() if expert_bias else None
    reference_args = (x_ref, token_mask, weights_ref, indices, gate_up, down, gate_up_bias, down_bias)
    reference = _reference(*reference_args, after_down=after_down, transform=transform)

    assert output.dtype == torch.float32
    torch.testing.assert_close(output.double(), reference, rtol=RTOL, atol=ATOL)

    cotangent = torch.randn_like(output)
    gradients = torch.autograd.grad((output * cotangent).sum(), [x, weights, *adapters])
    gradients_ref = torch.autograd.grad((reference * cotangent.double()).sum(), [x_ref, weights_ref, *adapters_ref])
    for gradient, gradient_ref in zip(gradients, gradients_ref, strict=True):
        assert torch.count_nonzero(gradient_ref) > 0
        torch.testing.assert_close(gradient.double(), gradient_ref, rtol=RTOL, atol=ATOL)
    # The packed base and the biases stay frozen: only adapters may train.
    trainable = {name for name, parameter in module.named_parameters() if parameter.requires_grad}
    assert trainable == set(lora_names)

    if transform is not None:
        # Negative control. An RMS norm cancels a per-row scale, so weighting before the norm drops the
        # router weight from the output while weighting after it keeps it: the other order must not match.
        # Without a transform both orders are the same linear map, so those cells cannot tell them apart.
        with torch.no_grad():
            other_order = _reference(*reference_args, after_down=not after_down, transform=transform)
        assert not torch.allclose(output.double(), other_order, rtol=NEGATIVE_CONTROL_TOL, atol=NEGATIVE_CONTROL_TOL)


def test_packed_experts_are_not_wrapped_as_mxfp4() -> None:
    """Experts that hold NVFP4 checkpoint weights cannot become MXFP4 LoRA experts."""
    frozen = GroupedExpertsNVFP4(_base_experts("frozen", _config(after_down=True)))
    with pytest.raises(ValueError, match="mxfp4"):
        patch_moe_module(frozen, dim=LORA_RANK, alpha=LORA_ALPHA, expert_weight_format="mxfp4")
