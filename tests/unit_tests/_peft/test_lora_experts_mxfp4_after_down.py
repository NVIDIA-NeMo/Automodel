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

"""Router-weight order and expert-output callbacks of the four MXFP4-resident expert classes.

The frozen and LoRA classes of both dispatcher families run their production forward with the non-gated
ReLU squared activation and are compared with two references:

* an FP64 reference written out per routed slot, whose weights come from the module's packed parameters
  through the decoder in this file (E2M1 code table, biased power-of-two block exponents), not through the
  production dequantizer;
* the unpacked expert classes holding the weights that ``dequantize_mxfp4`` gives for the same bytes.

DeepEP/HybridEP transport is replaced by a single-rank dispatcher; the expert math after dispatch and the
production ``_dispatch_tokens`` wrapper are the code under test.
"""

from collections.abc import Callable, Iterator

import pytest
import torch

from nemo_automodel.components._peft.lora_experts import GroupedExpertsDeepEPLoRA, GroupedExpertsLoRA
from nemo_automodel.components._peft.lora_experts_mxfp4 import GroupedExpertsDeepEPLoRAMXFP4, GroupedExpertsLoRAMXFP4
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import GroupedExperts, GroupedExpertsDeepEP
from nemo_automodel.components.moe.quantized_experts import GroupedExpertsDeepEPMXFP4, GroupedExpertsMXFP4
from nemo_automodel.components.quantization.mxfp4 import dequantize_mxfp4
from tests.unit_tests._peft.test_lora_expert_post_transform import _cpu_grouped_mm

# Two distinct widths, so a transposed projection cannot pass: the up projection maps 32 -> 64 and the down
# projection 64 -> 32. The contraction widths are one and two MXFP4 blocks.
HIDDEN = 32
INTER = 64
EXPERTS = 4
TOP_K = 2
BLOCK = 32
LORA_RANK = 4
LORA_ALPHA = 8
LORA_NAMES = ("lora_gate_and_up_A", "lora_gate_and_up_B", "lora_down_A", "lora_down_B")
NORM_EPS = 1e-6

# The FP64 reference bounds the FP32 rounding of the module alone (FP32 epsilon is 1.2e-7): dot products of up
# to 64 terms, the square, the RMS norm, the router multiply and the backward chain. Measured over the whole
# grid on CPU, the largest deviation is 8.1e-6 for outputs (magnitude up to about 28) and 5.0e-5 for gradients
# (magnitude up to about 100). Small gradient elements keep the rounding of their large cancelling summands,
# so gradients get a larger absolute allowance: the worst element uses 4% of the allowance for outputs and 4%
# of it for gradients (36% with the absolute allowance of the outputs). The unpacked classes holding the
# dequantized weights were bit-identical to the packed ones there; the same allowances cover a BLAS that
# orders the sums of a transposed operand differently.
RTOL = 5e-5
ATOL = 5e-5
GRAD_ATOL = 5e-4
# The other router-weight order moves at least 89% of the output elements by more than this, the largest by
# more than 2.5. Requiring a mismatch at a tolerance 200x looser than the pass gate shows the gate separates
# the two orders.
NEGATIVE_CONTROL_TOL = 1e-2
# BF16 on CUDA against the unpacked classes: bit-identical outputs and gradients were measured on GB200 for all
# four classes and both ReLU squared kernels (outputs up to 3.4, gradients up to 15). The allowance is a few
# BF16 units in the last place (2 ** -7 relative), for a grouped GEMM that rounds a transposed operand
# differently; the other router-weight order is far outside it.
BF16_RTOL = 2e-2
BF16_ATOL = 2e-2

_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

PackedExperts = (
    GroupedExpertsMXFP4 | GroupedExpertsLoRAMXFP4 | GroupedExpertsDeepEPMXFP4 | GroupedExpertsDeepEPLoRAMXFP4
)
UnpackedExperts = GroupedExperts | GroupedExpertsLoRA | GroupedExpertsDeepEP | GroupedExpertsDeepEPLoRA
PACKED_CLASSES: dict[str, type[PackedExperts]] = {
    "frozen": GroupedExpertsMXFP4,
    "lora": GroupedExpertsLoRAMXFP4,
    "deepep-frozen": GroupedExpertsDeepEPMXFP4,
    "deepep-lora": GroupedExpertsDeepEPLoRAMXFP4,
}
CALLBACKS = ("none", "per-expert", "post+per-expert")
# Callbacks of the expert forward: one for all routed rows [routed_tokens, hidden], and one that also takes
# the per-expert row counts [experts].
PostCallback = Callable[[torch.Tensor], torch.Tensor]
PerExpertCallback = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@pytest.fixture(autouse=True)
def eager_single_rank_experts(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run the expert modules on one rank without kernel compilation.

    The compiled ReLU squared runs eagerly, and ``GroupedExpertsDeepEP`` reads its plain parameters through
    ``to_local``, which only the DTensors of an expert-parallel mesh provide.
    """
    monkeypatch.setattr(torch.Tensor, "to_local", lambda self: self, raising=False)
    with torch.compiler.set_stance("force_eager"):
        yield


@pytest.fixture
def cpu_grouped_mm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give CPU runs a grouped GEMM; ``torch._grouped_mm`` rejects these small CPU operands."""
    monkeypatch.setattr(torch, "_grouped_mm", _cpu_grouped_mm)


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
        combined = hidden_states.new_zeros(self._num_tokens, hidden_states.shape[-1])
        return combined.index_add(0, self._token_ids, hidden_states)


class _PerExpertNorm:
    """RMS norm with one scale vector per expert, the kind of transform Ergo applies to every expert's output."""

    def __init__(self, scale: torch.Tensor) -> None:
        """Keep the scales.

        Args:
            scale: Tensor of shape [experts, hidden].
        """
        self.scale = scale

    def __call__(self, values: torch.Tensor, tokens_per_expert: torch.Tensor) -> torch.Tensor:
        """Normalize every row and scale it with its expert's vector.

        Args:
            values: Tensor of shape [routed_tokens, hidden], grouped by expert in ascending order.
            tokens_per_expert: Integer tensor of shape [experts] with the row count of every group, or of
                shape [1] for the placeholder row of a rank without routes.

        Returns:
            Tensor of shape [routed_tokens, hidden] in the dtype of ``values``. A positive per-row scale of
            the input cancels.
        """
        counts = tokens_per_expert.to(values.device)
        scales = torch.repeat_interleave(self.scale[: counts.numel()].to(values.device), counts, dim=0)
        return values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + NORM_EPS) * scales.to(values.dtype)


def _tanh(expert_output: torch.Tensor) -> torch.Tensor:
    """Apply a transform that is the same for every expert.

    Args:
        expert_output: Tensor of shape [routed_tokens, hidden].

    Returns:
        Tensor of shape [routed_tokens, hidden], the elementwise hyperbolic tangent.
    """
    return torch.tanh(expert_output)


def _shift_by_one(values: torch.Tensor, tokens_per_expert: torch.Tensor) -> torch.Tensor:
    """Per-expert callback that maps zero to a non-zero value.

    Args:
        values: Tensor of shape [routed_tokens, hidden], grouped by expert.
        tokens_per_expert: Integer tensor of shape [experts] with the row count of every group; unused.

    Returns:
        Tensor of shape [routed_tokens, hidden], ``values + 1``.
    """
    del tokens_per_expert
    return values + 1.0


def _config(*, after_down: bool, relu2_kernel: str = "compiled", dtype: torch.dtype = torch.float32) -> MoEConfig:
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
        expert_activation="relu2",
        relu2_kernel=relu2_kernel,
        apply_router_weight_after_down=after_down,
        dtype=dtype,
    )


def _base_experts(kind: str, config: MoEConfig, device: str = "cpu") -> GroupedExperts | GroupedExpertsDeepEP:
    """Build the floating-point expert module that the packed class named ``kind`` replaces."""
    base = (GroupedExpertsDeepEP if kind.startswith("deepep") else GroupedExperts)(
        config, BackendConfig(experts="torch_mm")
    ).to(device)
    with torch.no_grad():
        for parameter in base.parameters():
            parameter.normal_(std=0.3)
    return base


def _pack(kind: str, base: GroupedExperts | GroupedExpertsDeepEP) -> PackedExperts:
    """Convert ``base`` to the packed class named ``kind``, with non-zero adapters and a one-rank dispatcher."""
    if kind.endswith("lora"):
        module = PACKED_CLASSES[kind](base, lora_dim=LORA_RANK, alpha=LORA_ALPHA, lora_dtype=base.config.dtype)
        with torch.no_grad():
            module.lora_gate_and_up_B.normal_(std=0.1)
            module.lora_down_B.normal_(std=0.1)
    else:
        module = PACKED_CLASSES[kind](base)
    if kind.startswith("deepep"):
        # init_token_dispatcher sets these from a device mesh.
        module.n_routed_experts = EXPERTS
        module.ep_size = 1
        module.ep_rank = 0
        module.token_dispatcher = _SingleRankDispatcher()
    return module


def _routing(
    device: str = "cpu", dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build an imbalanced routing problem.

    Expert 2 receives no token (an empty group between non-empty ones), token 5 is masked, and experts
    appear in both top-k slots.

    Returns:
        Activations of shape [tokens, hidden], a boolean mask of shape [tokens], FP32 routing probabilities of
        shape [tokens, top_k] in [0.1, 0.9], and expert IDs of shape [tokens, top_k].
    """
    indices = torch.tensor(
        [[0, 1], [1, 0], [0, 3], [3, 1], [1, 0], [0, 1], [3, 0], [0, 1], [1, 3], [0, 3], [3, 1], [1, 0]]
    )
    tokens = indices.shape[0]
    x = torch.randn(tokens, HIDDEN).to(dtype)
    weights = torch.rand(tokens, TOP_K) * 0.8 + 0.1
    token_mask = torch.ones(tokens, dtype=torch.bool)
    token_mask[5] = False
    return x.to(device), token_mask.to(device), weights.to(device), indices.to(device)


def _callbacks(callbacks: str, per_expert: PerExpertCallback) -> dict[str, PostCallback | PerExpertCallback]:
    """Keyword arguments of the expert forward for the callback combination named ``callbacks``."""
    selected: dict[str, PostCallback | PerExpertCallback] = {}
    if callbacks == "post+per-expert":
        selected["post_expert_output"] = _tanh
    if callbacks != "none":
        selected["per_expert_output"] = per_expert
    return selected


def _decode_e2m1(codes: torch.Tensor) -> torch.Tensor:
    """Decode 4-bit FP4 E2M1 codes: bit 3 is the sign and bits 0-2 index the magnitude table.

    Args:
        codes: Integer tensor of any shape with values in [0, 15].

    Returns:
        FP64 tensor of the same shape.
    """
    magnitude = torch.tensor(_E2M1_MAGNITUDES, dtype=torch.float64)[codes & 0x7]
    return torch.where((codes & 0x8) != 0, -magnitude, magnitude)


def decode_mxfp4(packed: torch.Tensor, block_scales: torch.Tensor) -> torch.Tensor:
    """Decode packed MXFP4 weights without the production dequantizer.

    Args:
        packed: ``int8`` tensor of shape [experts, out_dim, in_dim // 2]; the low nibble of a byte holds the
            even column and the high nibble the following odd column.
        block_scales: ``float8_e8m0fnu`` tensor of shape [experts, out_dim, in_dim // 32]: byte ``b`` is the
            scale ``2 ** (b - 127)`` of 32 consecutive columns.

    Returns:
        FP64 tensor of shape [experts, out_dim, in_dim], each value ``e2m1 * 2 ** (b - 127)``.
    """
    codes = packed.cpu().view(torch.uint8).long()
    values = torch.stack((_decode_e2m1(codes & 0xF), _decode_e2m1(codes >> 4)), dim=-1).flatten(-2)
    exponents = block_scales.cpu().view(torch.uint8).long() - 127
    scales = torch.ldexp(torch.ones_like(exponents, dtype=torch.float64), exponents).repeat_interleave(BLOCK, dim=-1)
    return values * scales


def _decoded_base(module: PackedExperts, name: str) -> torch.Tensor:
    """Decode base projection ``name`` of ``module`` to FP64 compute layout [experts, in_dim, out_dim]."""
    decoded = decode_mxfp4(module.get_parameter(name + "_packed"), module.get_parameter(name + "_scales"))
    return decoded.transpose(-2, -1)


def _reference(
    x: torch.Tensor,
    token_mask: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    *,
    after_down: bool,
    callbacks: str,
    norm_scale: torch.Tensor,
) -> torch.Tensor:
    """Compute the routed expert mixture one top-k slot at a time, without grouping or permutation.

    Args:
        x: FP64 tensor of shape [tokens, hidden].
        token_mask: Boolean tensor of shape [tokens].
        weights: FP64 tensor of shape [tokens, top_k].
        indices: Integer tensor of shape [tokens, top_k] with expert IDs.
        up: FP64 tensor of shape [experts, hidden, inter].
        down: FP64 tensor of shape [experts, inter, hidden].
        after_down: Apply the router weight after the callbacks instead of inside the activation.
        callbacks: Which transforms follow the down projection: ``none``, ``per-expert`` (the per-expert RMS
            norm) or ``post+per-expert`` (tanh, then that norm).
        norm_scale: FP64 tensor of shape [experts, hidden] with the per-expert scales of the RMS norm.

    Returns:
        FP64 tensor of shape [tokens, hidden].
    """
    output = torch.zeros_like(x)
    for slot in range(indices.shape[1]):
        expert = indices[:, slot]
        weight = weights[:, slot, None]
        activated = torch.relu(torch.einsum("th,thi->ti", x, up[expert])).square()
        if not after_down:
            activated = activated * weight
        expert_output = torch.einsum("ti,tih->th", activated, down[expert])
        if callbacks == "post+per-expert":
            expert_output = torch.tanh(expert_output)
        if callbacks != "none":
            rms = torch.rsqrt(expert_output.square().mean(dim=-1, keepdim=True) + NORM_EPS)
            expert_output = expert_output * rms * norm_scale[expert]
        if after_down:
            expert_output = expert_output * weight
        output = output + expert_output * token_mask[:, None]
    return output


def _unpacked_twin(kind: str, module: PackedExperts) -> UnpackedExperts:
    """Build the unpacked expert module of the same dispatcher family with the weights ``dequantize_mxfp4`` decodes.

    The frozen packed classes are compared with the plain expert classes and the LoRA ones with the unpacked
    LoRA classes holding the same adapters.
    """
    config = module.config
    deepep = kind.startswith("deepep")
    twin: UnpackedExperts = (GroupedExpertsDeepEP if deepep else GroupedExperts)(
        config, BackendConfig(experts="torch_mm")
    ).to(module.gate_and_up_projs_packed.device)
    with torch.no_grad():
        for name in ("gate_and_up_projs", "down_projs"):
            decoded = dequantize_mxfp4(
                module.get_parameter(name + "_packed"), module.get_parameter(name + "_scales"), config.dtype
            )
            twin.get_parameter(name).copy_(decoded.transpose(-2, -1))
    twin.requires_grad_(False)
    if kind.endswith("lora"):
        twin = (GroupedExpertsDeepEPLoRA if deepep else GroupedExpertsLoRA)(
            twin, lora_dim=LORA_RANK, alpha=LORA_ALPHA, lora_dtype=config.dtype
        )
        with torch.no_grad():
            for name in LORA_NAMES:
                twin.get_parameter(name).copy_(module.get_parameter(name))
    if deepep:
        twin.n_routed_experts = EXPERTS
        twin.ep_size = 1
        twin.ep_rank = 0
        twin.token_dispatcher = _SingleRankDispatcher()
    return twin


@pytest.mark.parametrize("relu2_kernel", ["compiled", "triton"])
@pytest.mark.parametrize("callbacks", CALLBACKS)
@pytest.mark.parametrize("after_down", [False, True], ids=["weight-before-down", "weight-after-down"])
@pytest.mark.parametrize("kind", list(PACKED_CLASSES))
@pytest.mark.usefixtures("cpu_grouped_mm")
def test_router_weight_order_and_callbacks_match_references(
    kind: str, after_down: bool, callbacks: str, relu2_kernel: str
) -> None:
    """Outputs and gradients match the decoded-weight reference and the unpacked classes for both orders.

    FP32 on CPU, where both ``relu2_kernel`` values select the same activation function; the Triton kernels
    are exercised by the CUDA test below.
    """
    torch.manual_seed(41)
    config = _config(after_down=after_down, relu2_kernel=relu2_kernel)
    module = _pack(kind, _base_experts(kind, config))
    norm = _PerExpertNorm(torch.rand(EXPERTS, HIDDEN) + 0.5)
    x, token_mask, weights, indices = _routing()
    x.requires_grad_()
    weights.requires_grad_()
    output = module(x, token_mask, weights, indices, **_callbacks(callbacks, norm))

    lora = kind.endswith("lora")
    x_ref = x.detach().double().requires_grad_()
    weights_ref = weights.detach().double().requires_grad_()
    up = _decoded_base(module, "gate_and_up_projs")
    down = _decoded_base(module, "down_projs")
    adapters = [module.get_parameter(name) for name in LORA_NAMES] if lora else []
    adapters_ref = [adapter.detach().double().requires_grad_() for adapter in adapters]
    if lora:
        up_a, up_b, down_a, down_b = adapters_ref
        up = up + module.scale * torch.bmm(up_a, up_b)
        down = down + module.scale * torch.bmm(down_a, down_b)
    reference_args = (x_ref, token_mask, weights_ref, indices, up, down)
    reference = _reference(*reference_args, after_down=after_down, callbacks=callbacks, norm_scale=norm.scale.double())

    assert output.dtype == torch.float32 and output.shape == x.shape
    torch.testing.assert_close(output.double(), reference, rtol=RTOL, atol=ATOL)

    cotangent = torch.randn_like(output)
    gradients = torch.autograd.grad((output * cotangent).sum(), [x, weights, *adapters])
    gradients_ref = torch.autograd.grad((reference * cotangent.double()).sum(), [x_ref, weights_ref, *adapters_ref])
    for gradient, gradient_ref in zip(gradients, gradients_ref, strict=True):
        assert torch.count_nonzero(gradient_ref) > 0
        torch.testing.assert_close(gradient.double(), gradient_ref, rtol=RTOL, atol=GRAD_ATOL)
    # The packed base stays frozen: only adapters may train.
    trainable = {name for name, parameter in module.named_parameters() if parameter.requires_grad}
    assert trainable == (set(LORA_NAMES) if lora else set())

    # The unpacked class of the same family, holding the dequantized weights, computes the same mixture.
    twin = _unpacked_twin(kind, module)
    x_twin = x.detach().clone().requires_grad_()
    weights_twin = weights.detach().clone().requires_grad_()
    twin_output = twin(x_twin, token_mask, weights_twin, indices, **_callbacks(callbacks, norm))
    torch.testing.assert_close(output, twin_output, rtol=RTOL, atol=ATOL)
    twin_adapters = [twin.get_parameter(name) for name in LORA_NAMES] if lora else []
    twin_gradients = torch.autograd.grad((twin_output * cotangent).sum(), [x_twin, weights_twin, *twin_adapters])
    for gradient, twin_gradient in zip(gradients, twin_gradients, strict=True):
        torch.testing.assert_close(gradient, twin_gradient, rtol=RTOL, atol=GRAD_ATOL)

    if callbacks != "none":
        # Negative control. An RMS norm cancels a per-row scale, so weighting before the norm drops the
        # router weight from the output while weighting after it keeps it: the other order must not match.
        # Without a callback both orders are the same map, so those cells cannot tell them apart.
        with torch.no_grad():
            other_order = _reference(
                *reference_args, after_down=not after_down, callbacks=callbacks, norm_scale=norm.scale.double()
            )
        assert not torch.allclose(output.double(), other_order, rtol=NEGATIVE_CONTROL_TOL, atol=NEGATIVE_CONTROL_TOL)


@pytest.mark.parametrize("callbacks", CALLBACKS)
@pytest.mark.parametrize("after_down", [False, True], ids=["weight-before-down", "weight-after-down"])
@pytest.mark.parametrize("kind", list(PACKED_CLASSES))
@pytest.mark.usefixtures("cpu_grouped_mm")
def test_rank_without_routes_contributes_zero_and_keeps_its_gradient_edges(
    kind: str, after_down: bool, callbacks: str
) -> None:
    """A rank whose tokens are all masked returns zeros and still reaches the inputs, weights and adapters.

    The per-expert callback here maps zero to a non-zero value, which a placeholder row must not leak into
    the output.
    """
    torch.manual_seed(43)
    module = _pack(kind, _base_experts(kind, _config(after_down=after_down)))
    x, _, weights, indices = _routing()
    x.requires_grad_()
    weights.requires_grad_()
    selected = _callbacks(callbacks, _shift_by_one)

    output = module(x, torch.zeros(x.shape[0], dtype=torch.bool), weights, indices, **selected)

    torch.testing.assert_close(output, torch.zeros_like(x), rtol=0, atol=0)
    trainable = [parameter for parameter in module.parameters() if parameter.requires_grad]
    gradients = torch.autograd.grad(output.sum(), [x, weights, *trainable])
    for gradient in gradients:
        torch.testing.assert_close(gradient, torch.zeros_like(gradient), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("relu2_kernel", ["compiled", "triton"])
@pytest.mark.parametrize("kind", list(PACKED_CLASSES))
def test_after_down_per_expert_norm_matches_unpacked_bf16_on_cuda(kind: str, relu2_kernel: str) -> None:
    """In BF16 on CUDA, the packed classes match the unpacked ones holding the same (exactly decoded) weights.

    Every MXFP4 value is a BF16 value, so both modules multiply the same operands with the CUDA grouped GEMM;
    with ``relu2_kernel="triton"`` both run the Triton activation kernels.
    """
    torch.manual_seed(47)
    config = _config(after_down=True, relu2_kernel=relu2_kernel, dtype=torch.bfloat16)
    module = _pack(kind, _base_experts(kind, config, "cuda"))
    twin = _unpacked_twin(kind, module)
    norm = _PerExpertNorm(torch.rand(EXPERTS, HIDDEN) + 0.5)
    x, token_mask, weights, indices = _routing("cuda", torch.bfloat16)
    x_twin = x.clone().requires_grad_()
    weights_twin = weights.clone().requires_grad_()
    x.requires_grad_()
    weights.requires_grad_()

    output = module(x, token_mask, weights, indices, per_expert_output=norm)
    twin_output = twin(x_twin, token_mask, weights_twin, indices, per_expert_output=norm)

    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output.float(), twin_output.float(), rtol=BF16_RTOL, atol=BF16_ATOL)
    lora = kind.endswith("lora")
    adapters = [module.get_parameter(name) for name in LORA_NAMES] if lora else []
    twin_adapters = [twin.get_parameter(name) for name in LORA_NAMES] if lora else []
    cotangent = torch.randn_like(output)
    gradients = torch.autograd.grad((output * cotangent).float().sum(), [x, weights, *adapters])
    twin_gradients = torch.autograd.grad(
        (twin_output * cotangent).float().sum(), [x_twin, weights_twin, *twin_adapters]
    )
    for gradient, twin_gradient in zip(gradients, twin_gradients, strict=True):
        assert torch.count_nonzero(twin_gradient) > 0
        torch.testing.assert_close(gradient.float(), twin_gradient.float(), rtol=BF16_RTOL, atol=BF16_ATOL)
