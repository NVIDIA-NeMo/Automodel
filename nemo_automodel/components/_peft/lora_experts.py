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

from __future__ import annotations

import math
from typing import ClassVar, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from nemo_automodel.components.moe.experts import (
    GroupedExperts,
    GroupedExpertsBase,
    GroupedExpertsDeepEP,
    ProjectionName,
    _to_local,
)
from nemo_automodel.shared.utils import dtype_from_str

LoraAInitMethod = Literal["xavier", "kaiming"]


def _to_grouped_mm_operand(proj: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Make a projection [local_experts, in_dim, out_dim] contiguous in ``dtype``."""
    return _to_local(proj).to(dtype).contiguous()


def _pad_lora_rank_for_grouped_mm(lora_A: torch.Tensor, lora_B: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad A [experts, in_dim, rank] and B [experts, rank, out_dim] for aligned grouped MM."""
    rank = lora_A.size(-1)
    alignment = max(1, 16 // lora_A.element_size())
    padding = (-rank) % alignment
    if padding == 0:
        return lora_A, lora_B
    return F.pad(lora_A, (0, padding)), F.pad(lora_B, (0, 0, 0, padding))


@torch.no_grad
def _init_stacked_lora_A(lora_A: torch.Tensor, init_method: LoraAInitMethod | str) -> None:
    """Initialize a stacked per-expert LoRA A tensor of shape ``[n_experts, in_features, rank]``.

    Every expert's ``[in_features, rank]`` slice is one LoRA A matrix and must be drawn
    like a 2-D ``nn.Linear(in_features, rank)`` weight. Calling ``xavier_normal_`` or
    ``kaiming_uniform_`` on the stacked 3-D tensor would read the fans off the stack
    (``fan_in = in_features * rank``, ``fan_out = n_experts * rank``), which shrinks
    every expert's init by about ``sqrt(rank + n_experts)`` and ties it to the expert
    count. The distributions are therefore resolved from the per-expert fans explicitly:
    xavier -> normal(0, sqrt(2 / (in_features + rank))), kaiming (``a = sqrt(5)``) ->
    uniform(-1 / sqrt(in_features), 1 / sqrt(in_features)).

    Args:
        lora_A: The stacked A tensor to initialize in place.
        init_method: ``"xavier"`` or ``"kaiming"``.
    """
    if lora_A.ndim != 3:
        raise ValueError(f"expected a stacked [n_experts, in_features, rank] tensor, got shape {tuple(lora_A.shape)}")
    in_features, rank = lora_A.shape[1], lora_A.shape[2]
    if init_method == "xavier":
        lora_A.normal_(0.0, math.sqrt(2.0 / (in_features + rank)))
    elif init_method == "kaiming":
        bound = 1.0 / math.sqrt(in_features)
        lora_A.uniform_(-bound, bound)
    else:
        raise ValueError(f"expected init_method to be 'xavier' or 'kaiming', got {init_method!r}")


class GroupedExpertsLoRAMixin(GroupedExpertsBase):
    """LoRA adapters on the frozen weights of routed experts: their parameters, initialization and forward term.

    Mixed in front of a dispatch class: ``GroupedExpertsLoRA`` extends ``GroupedExperts`` and
    ``GroupedExpertsDeepEPLoRA`` extends ``GroupedExpertsDeepEP``; what concerns the adapters is here. Each
    projection becomes the base product (``_multiply_base_weight``) plus the adapter term.

    Attributes:
        lora_dim (int): Rank of the LoRA adapter.
        scale (float): Scaling factor for the LoRA adapter (alpha / dim).
        lora_gate_and_up_A (nn.Parameter): LoRA A matrix for gate and up projections.
        lora_gate_and_up_B (nn.Parameter): LoRA B matrix for gate and up projections.
        lora_down_A (nn.Parameter): LoRA A matrix for down projection.
        lora_down_B (nn.Parameter): LoRA B matrix for down projection.
    """

    lora_dim: int
    scale: float
    lora_gate_and_up_A: nn.Parameter
    lora_gate_and_up_B: nn.Parameter
    lora_down_A: nn.Parameter
    lora_down_B: nn.Parameter

    _casts_bias_to_activation_dtype: ClassVar[bool] = False
    _placeholder_weights_after_down: ClassVar[bool] = True
    _placeholder_has_no_rows: ClassVar[bool] = True

    def _create_projections(self) -> None:
        """Allocate nothing: ``_init_adapter`` takes over the projections and biases of the wrapped experts."""

    def _init_adapter(
        self,
        orig_module: GroupedExperts | GroupedExpertsDeepEP,
        lora_dim: int,
        alpha: int,
        lora_A_init_method: LoraAInitMethod | str,
        lora_dtype: torch.dtype | str | None,
    ) -> None:
        """Take over the frozen weights of ``orig_module`` and create the adapters next to them.

        Args:
            orig_module: The experts that this module replaces.
            lora_dim: Rank of the adapters.
            alpha: LoRA scaling numerator; the adapters are scaled by ``alpha / lora_dim``.
            lora_A_init_method: ``"xavier"`` or ``"kaiming"``.
            lora_dtype: Dtype of the adapters; the dtype of the base projections when None.
        """
        base_dtype, device = self._share_base_projections(orig_module)
        self.gate_up_proj_bias = orig_module.gate_up_proj_bias
        self.down_proj_bias = orig_module.down_proj_bias
        if self.expert_bias:
            assert self.gate_up_proj_bias is not None
            assert self.down_proj_bias is not None
            self.gate_up_proj_bias.requires_grad = False
            self.down_proj_bias.requires_grad = False

        self.lora_dim = lora_dim
        self.scale = alpha / lora_dim

        if isinstance(lora_dtype, str):
            lora_dtype = dtype_from_str(lora_dtype)
        dtype = lora_dtype or base_dtype

        config = self.config
        experts, expert_dim, inter_dim = config.n_routed_experts, config.expert_dim, config.moe_inter_dim
        up_proj_dim = inter_dim * 2 if self.is_gated else inter_dim

        # LoRA weights for gate+up (or just up if non-gated) and down projections
        self.lora_gate_and_up_A = nn.Parameter(torch.empty(experts, expert_dim, lora_dim, dtype=dtype, device=device))
        self.lora_gate_and_up_B = nn.Parameter(torch.empty(experts, lora_dim, up_proj_dim, dtype=dtype, device=device))
        self.lora_down_A = nn.Parameter(torch.empty(experts, inter_dim, lora_dim, dtype=dtype, device=device))
        self.lora_down_B = nn.Parameter(torch.empty(experts, lora_dim, expert_dim, dtype=dtype, device=device))
        self.init_lora_weights(lora_A_init_method)

    def _share_base_projections(
        self, orig_module: GroupedExperts | GroupedExpertsDeepEP
    ) -> tuple[torch.dtype, torch.device]:
        """Share and freeze the base projections of ``orig_module``; packed storage overrides this.

        Returns:
            The dtype and the device of the base projections, which the adapters default to.
        """
        self.gate_and_up_projs = orig_module.gate_and_up_projs
        self.down_projs = orig_module.down_projs
        self.gate_and_up_projs.requires_grad = False
        self.down_projs.requires_grad = False
        return self.gate_and_up_projs.dtype, self.gate_and_up_projs.device

    @torch.no_grad
    def init_lora_weights(self, init_method: LoraAInitMethod | str) -> None:
        """Initialize LoRA weights.

        IMPORTANT: This method is called by the PEFT framework's `_init_peft_adapters`
        after the model is materialized from meta device to the target device. The method
        name is critical - it serves as a hook for the framework.
        Do not rename or remove this method.

        Args:
            init_method (str): Initialization method ('xavier' or 'kaiming').
        """
        _init_stacked_lora_A(self.lora_gate_and_up_A, init_method)
        _init_stacked_lora_A(self.lora_down_A, init_method)

        nn.init.zeros_(self.lora_gate_and_up_B)
        nn.init.zeros_(self.lora_down_B)

    def _lora_factors(self, name: ProjectionName, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Return A [local_experts, in_dim, rank] and B [local_experts, rank, out_dim] of projection ``name``.

        Both are contiguous in ``dtype``, with the rank zero-padded to the alignment grouped MM needs.
        """
        if name == "gate_and_up_projs":
            lora_A, lora_B = self.lora_gate_and_up_A, self.lora_gate_and_up_B
        else:
            lora_A, lora_B = self.lora_down_A, self.lora_down_B
        return _pad_lora_rank_for_grouped_mm(
            _to_grouped_mm_operand(lora_A, dtype), _to_grouped_mm_operand(lora_B, dtype)
        )

    def _multiply_base_weight(self, rows: torch.Tensor, name: ProjectionName, offs: torch.Tensor) -> torch.Tensor:
        """Multiply routed activations by the unquantized base projection ``name``.

        The plain kernel is used: LoRA experts do not run the MXFP8 one.

        Args:
            rows: Tensor of shape [routed_tokens, in_dim], grouped contiguously by local expert.
            name: Base projection parameter name.
            offs: Int32 tensor of shape [local_experts], holding cumulative row counts.

        Returns:
            Tensor of shape [routed_tokens, out_dim] with the activation dtype and device.
        """
        weight = self.gate_and_up_projs if name == "gate_and_up_projs" else self.down_projs
        return torch._grouped_mm(rows, _to_grouped_mm_operand(weight, rows.dtype), offs=offs)

    def _apply_projection(self, rows: torch.Tensor, name: ProjectionName, offs: torch.Tensor) -> torch.Tensor:
        """Apply projection ``name`` plus its LoRA term; the tensors are those of ``_multiply_base_weight``."""
        # Cast the factors before the base GEMM: backward then widens the adapter gradients to the factor dtype
        # after the base GEMM backward, during which the packed variants hold a dequantized weight.
        lora_A, lora_B = self._lora_factors(name, rows.dtype)
        base = self._multiply_base_weight(rows, name, offs)
        return base + torch._grouped_mm(torch._grouped_mm(rows, lora_A, offs=offs), lora_B, offs=offs) * self.scale

    def _apply_projection_on_empty_rank(self, rows: torch.Tensor, name: ProjectionName) -> torch.Tensor:
        """Apply projection ``name`` of the first local expert, plus its LoRA term, on a rank without rows.

        The LoRA term sees the rows multiplied by zero, which keeps the adapters in the graph.

        Args:
            rows: Tensor of shape [..., in_dim], holding zeros or no rows.
            name: Base projection parameter name.

        Returns:
            Tensor of shape [..., out_dim].
        """
        base = super()._apply_projection_on_empty_rank(rows, name)
        lora_A, lora_B = self._lora_factors(name, rows.dtype)
        return base + torch.matmul(torch.matmul(rows * 0, lora_A[0]), lora_B[0]) * self.scale

    def _expert_loop_weights(self, name: ProjectionName, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        """Return the base projection ``name`` and its LoRA factors, whose rank is not padded.

        Args:
            name: Base projection parameter name.
            dtype: Dtype of the activations, which the returned tensors are cast to.

        Returns:
            Tuple of the local base projection [local_experts, in_dim, out_dim], LoRA A
            [local_experts, in_dim, rank] and LoRA B [local_experts, rank, out_dim].
        """
        if name == "gate_and_up_projs":
            lora_A, lora_B = self.lora_gate_and_up_A, self.lora_gate_and_up_B
        else:
            lora_A, lora_B = self.lora_down_A, self.lora_down_B
        (weight,) = super()._expert_loop_weights(name, dtype)
        return weight, _to_grouped_mm_operand(lora_A, dtype), _to_grouped_mm_operand(lora_B, dtype)

    def _apply_projection_for_one_expert(
        self, rows: torch.Tensor, loop_weights: tuple[torch.Tensor, ...], local_idx: int
    ) -> torch.Tensor:
        """Apply a projection of one local expert, plus its LoRA term, to the rows routed to it.

        Args:
            rows: Tensor of shape [expert_tokens, in_dim].
            loop_weights: Result of ``_expert_loop_weights``: base projections
                [local_experts, in_dim, out_dim], LoRA A [local_experts, in_dim, rank] and LoRA B
                [local_experts, rank, out_dim].
            local_idx: Index of the expert among the local experts.

        Returns:
            Tensor of shape [expert_tokens, out_dim].
        """
        weight, lora_A, lora_B = loop_weights
        return rows @ weight[local_idx] + (rows @ lora_A[local_idx] @ lora_B[local_idx]) * self.scale


class GroupedExpertsLoRA(GroupedExpertsLoRAMixin, GroupedExperts):
    """
    GroupedExperts + LoRA.

    This class wraps `GroupedExperts` to apply LoRA to the expert weights. The adapter attributes are those of
    ``GroupedExpertsLoRAMixin``.
    """

    def __init__(
        self,
        orig_module: GroupedExperts,
        lora_dim: int = 8,
        alpha: int = 32,
        lora_A_init_method: LoraAInitMethod | str = "xavier",
        lora_dtype: torch.dtype | str | None = None,
    ) -> None:
        super().__init__(orig_module.config)
        self.expert_activation_grouped = orig_module.expert_activation_grouped
        # Copy backend setting from original (super().__init__ defaults to False without backend)
        self.use_torch_mm = orig_module.use_torch_mm
        self._init_adapter(orig_module, lora_dim, alpha, lora_A_init_method, lora_dtype)

    def materialize_effective_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the grouped expert weights with the LoRA updates folded in.

        Returns:
            A pair containing the input-projection tensor of shape
            [experts, expert_dim, fused_intermediate] and the down-projection
            tensor of shape [experts, intermediate, expert_dim].
        """
        gate_and_up_delta = torch.bmm(self.lora_gate_and_up_A, self.lora_gate_and_up_B) * self.scale
        down_delta = torch.bmm(self.lora_down_A, self.lora_down_B) * self.scale
        return self.gate_and_up_projs + gate_and_up_delta, self.down_projs + down_delta


class GroupedExpertsDeepEPLoRA(GroupedExpertsLoRAMixin, GroupedExpertsDeepEP):
    """
    GroupedExpertsDeepEP + LoRA.

    This class wraps `GroupedExpertsDeepEP` to apply LoRA to the expert weights using DeepEP kernels. The adapter
    attributes are those of ``GroupedExpertsLoRAMixin``.
    """

    def __init__(
        self,
        orig_module: GroupedExpertsDeepEP,
        lora_dim: int = 8,
        alpha: int = 32,
        lora_A_init_method: LoraAInitMethod | str = "xavier",
        lora_dtype: torch.dtype | str | None = None,
    ) -> None:
        super().__init__(orig_module.config)
        self._copy_dispatcher_settings(orig_module)
        self.expert_activation = orig_module.expert_activation
        # The EP layout and the dispatcher of orig_module as they are now; init_token_dispatcher sets them.
        self.n_routed_experts = orig_module.n_routed_experts
        self.ep_size = orig_module.ep_size
        self.ep_rank = orig_module.ep_rank
        self.token_dispatcher = orig_module.token_dispatcher
        self.use_mxfp8 = orig_module.use_mxfp8
        self._init_adapter(orig_module, lora_dim, alpha, lora_A_init_method, lora_dtype)

    def _mlp_on_dispatched_rows(
        self,
        x: torch.Tensor,
        rows: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        activation_probs: torch.Tensor,
        probs: torch.Tensor,
        has_output_callback: bool,
    ) -> tuple[torch.Tensor, bool]:
        """Run the generic MLP: the fast paths of ``GroupedExpertsDeepEP`` have no adapter term."""
        return self._generic_mlp_on_dispatched_rows(
            x, rows, tokens_per_expert, activation_probs, probs, has_output_callback
        )
