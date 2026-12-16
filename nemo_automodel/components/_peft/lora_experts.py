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
from collections.abc import Callable
from typing import ClassVar, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from nemo_automodel.components.moe.experts import (
    GroupedExperts,
    GroupedExpertsDeepEP,
    ProjectionName,
    _apply_router_weight_fp32,
    _ExpertProjections,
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


class _ExpertLoRAProjections(_ExpertProjections):
    """Expert projections with a LoRA term per expert; the base product comes from ``_base_mm``."""

    scale: float
    lora_gate_and_up_A: nn.Parameter
    lora_gate_and_up_B: nn.Parameter
    lora_down_A: nn.Parameter
    lora_down_B: nn.Parameter

    _casts_bias_to_activation_dtype: ClassVar[bool] = False
    _placeholder_weights_after_down: ClassVar[bool] = True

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

    def _base_mm(self, rows: torch.Tensor, name: ProjectionName, offs: torch.Tensor) -> torch.Tensor:
        """Multiply rows [routed_tokens, in_dim], grouped by expert, by the unquantized base projection.

        The plain kernel is used: LoRA experts do not run the MXFP8 one.
        """
        weight = self.gate_and_up_projs if name == "gate_and_up_projs" else self.down_projs
        return torch._grouped_mm(rows, _to_grouped_mm_operand(weight, rows.dtype), offs=offs)

    def _project(self, rows: torch.Tensor, name: ProjectionName, offs: torch.Tensor) -> torch.Tensor:
        """Apply projection ``name`` plus its LoRA term; the tensors are those of ``_base_mm``."""
        base = self._base_mm(rows, name, offs)
        lora_A, lora_B = self._lora_factors(name, rows.dtype)
        return base + torch._grouped_mm(torch._grouped_mm(rows, lora_A, offs=offs), lora_B, offs=offs) * self.scale

    def _placeholder_project(self, rows: torch.Tensor, name: ProjectionName) -> torch.Tensor:
        """Apply the first local expert's projection to rows [..., in_dim] of a rank without rows.

        The LoRA term sees the rows multiplied by zero, which keeps the adapters in the graph.
        """
        base = super()._placeholder_project(rows, name)
        lora_A, lora_B = self._lora_factors(name, rows.dtype)
        return base + torch.matmul(torch.matmul(rows * 0, lora_A[0]), lora_B[0]) * self.scale


class GroupedExpertsLoRA(_ExpertLoRAProjections, GroupedExperts):
    """
    GroupedExperts + LoRA.

    This class wraps `GroupedExperts` to apply LoRA to the expert weights.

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
    use_torch_mm: bool
    expert_activation_grouped: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    gate_and_up_projs: nn.Parameter | DTensor
    down_projs: nn.Parameter | DTensor
    gate_up_proj_bias: nn.Parameter | DTensor | None
    down_proj_bias: nn.Parameter | DTensor | None

    def __init__(
        self,
        orig_module: GroupedExperts,
        lora_dim: int = 8,
        alpha: int = 32,
        lora_A_init_method: LoraAInitMethod | str = "xavier",
        lora_dtype: torch.dtype | str | None = None,
    ) -> None:
        # Build the wrapper without allocating another full set of expert weights.
        with torch.device("meta"):
            super().__init__(orig_module.config)

        self._share_base_projections(orig_module)
        self.expert_activation_grouped = orig_module.expert_activation_grouped

        if self.expert_bias:
            self.gate_up_proj_bias = orig_module.gate_up_proj_bias
            self.down_proj_bias = orig_module.down_proj_bias

        # Copy backend setting from original (super().__init__ defaults to False without backend)
        self.use_torch_mm = orig_module.use_torch_mm

        GroupedExpertsLoRA._init_adapter(
            self,
            lora_dim=lora_dim,
            alpha=alpha,
            lora_A_init_method=lora_A_init_method,
            lora_dtype=lora_dtype,
        )

    def _share_base_projections(self, orig_module: GroupedExperts) -> None:
        """Share the frozen base projections of ``orig_module``; subclasses with another base storage override this."""
        self.gate_and_up_projs = orig_module.gate_and_up_projs
        self.down_projs = orig_module.down_projs

    @staticmethod
    def _init_adapter(
        obj: GroupedExpertsLoRA,
        lora_dim: int = 8,
        alpha: int = 32,
        lora_A_init_method: LoraAInitMethod | str = "xavier",
        lora_dtype: torch.dtype | str | None = None,
    ) -> None:
        obj.lora_dim = lora_dim
        obj.scale = alpha / lora_dim

        # Freeze base weights
        obj.gate_and_up_projs.requires_grad = False
        obj.down_projs.requires_grad = False
        if obj.expert_bias:
            assert obj.gate_up_proj_bias is not None
            assert obj.down_proj_bias is not None
            obj.gate_up_proj_bias.requires_grad = False
            obj.down_proj_bias.requires_grad = False

        # Determine dtype
        if isinstance(lora_dtype, str):
            lora_dtype = dtype_from_str(lora_dtype)
        dtype = lora_dtype or obj.gate_and_up_projs.dtype
        device = obj.gate_and_up_projs.device

        up_proj_dim = obj.config.moe_inter_dim * 2 if obj.is_gated else obj.config.moe_inter_dim
        expert_dim = obj.config.expert_dim

        # LoRA weights for gate+up (or just up if non-gated) and down projections
        obj.lora_gate_and_up_A = nn.Parameter(
            torch.empty(obj.n_routed_experts, expert_dim, lora_dim, dtype=dtype, device=device)
        )
        obj.lora_gate_and_up_B = nn.Parameter(
            torch.empty(obj.n_routed_experts, lora_dim, up_proj_dim, dtype=dtype, device=device)
        )

        obj.lora_down_A = nn.Parameter(
            torch.empty(obj.n_routed_experts, obj.config.moe_inter_dim, lora_dim, dtype=dtype, device=device)
        )
        obj.lora_down_B = nn.Parameter(
            torch.empty(obj.n_routed_experts, lora_dim, expert_dim, dtype=dtype, device=device)
        )

        # Initialize LoRA weights
        GroupedExpertsLoRA.init_lora_weights(obj, lora_A_init_method)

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

    def _forward_loop(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        token_mask: torch.Tensor,
        n_local_experts: int,
        experts_start_idx: int,
        post_expert_output: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> torch.Tensor:
        """Apply local expert weights and LoRA to routed tokens, one expert at a time.

        The tensors are those of ``GroupedExperts._forward_loop``.
        """
        gate_and_up_projs = _to_grouped_mm_operand(self.gate_and_up_projs, x.dtype)
        down_projs = _to_grouped_mm_operand(self.down_projs, x.dtype)
        lora_gate_and_up_A = _to_grouped_mm_operand(self.lora_gate_and_up_A, x.dtype)
        lora_gate_and_up_B = _to_grouped_mm_operand(self.lora_gate_and_up_B, x.dtype)
        lora_down_A = _to_grouped_mm_operand(self.lora_down_A, x.dtype)
        lora_down_B = _to_grouped_mm_operand(self.lora_down_B, x.dtype)

        output_shape = (
            (x.shape[0], weights.shape[1], x.shape[1]) if self.config.apply_router_weight_after_down else x.shape
        )
        y = torch.zeros(output_shape, dtype=torch.float32, device=x.device)

        active_local_experts = 0
        for i in range(experts_start_idx, experts_start_idx + n_local_experts):
            indices_mask = torch.logical_and(indices == i, token_mask.unsqueeze(-1))
            idx, top = torch.where(indices_mask)

            if idx.numel() == 0:
                continue
            active_local_experts += 1

            local_idx = i - experts_start_idx
            idx_b = idx[:, None].expand(-1, x.size(1))
            x_idx = x.gather(dim=0, index=idx_b)

            # Up projection + LoRA
            gate_and_up_out = x_idx @ gate_and_up_projs[local_idx]
            gate_and_up_out = (
                gate_and_up_out + (x_idx @ lora_gate_and_up_A[local_idx] @ lora_gate_and_up_B[local_idx]) * self.scale
            )

            if self.expert_bias:
                assert self.gate_up_proj_bias is not None
                gate_and_up_out = gate_and_up_out + self.gate_up_proj_bias[local_idx]

            w = weights[idx, top, None]
            activation_weight = torch.ones_like(w) if self.config.apply_router_weight_after_down else w
            activated = self.expert_activation_grouped(gate_and_up_out, activation_weight)

            # Down projection + LoRA
            expert_out = activated @ down_projs[local_idx]
            expert_out = expert_out + (activated @ lora_down_A[local_idx] @ lora_down_B[local_idx]) * self.scale

            if self.expert_bias:
                assert self.down_proj_bias is not None
                expert_out = expert_out + (
                    self.down_proj_bias[local_idx]
                    if self.config.apply_router_weight_after_down
                    else self.down_proj_bias[local_idx] * w
                )

            if post_expert_output is not None:
                expert_out = post_expert_output(expert_out)

            if self.config.apply_router_weight_after_down:
                expert_out = _apply_router_weight_fp32(expert_out, w, torch.float32)
                slot_ids = idx * weights.shape[1] + top
                slot_ids_b = slot_ids[:, None].expand(-1, x.size(1))
                y.view(-1, x.size(1)).scatter_add_(dim=0, index=slot_ids_b, src=expert_out)
            else:
                y.scatter_add_(dim=0, index=idx_b, src=expert_out.float())

        # Dummy computation for gradient flow when no tokens routed locally
        if active_local_experts == 0:
            dummy_x = torch.zeros_like(x[0]).unsqueeze(0)
            gate_and_up_out = dummy_x @ gate_and_up_projs[0]
            gate_and_up_out = gate_and_up_out + (dummy_x @ lora_gate_and_up_A[0] @ lora_gate_and_up_B[0]) * self.scale
            dummy_weight = weights[0, 0, None].unsqueeze(0)
            activation_weight = (
                torch.ones_like(dummy_weight) if self.config.apply_router_weight_after_down else dummy_weight
            )
            activated = self.expert_activation_grouped(gate_and_up_out, activation_weight)
            expert_out = activated @ down_projs[0]
            expert_out = expert_out + (activated @ lora_down_A[0] @ lora_down_B[0]) * self.scale
            if post_expert_output is not None:
                expert_out = post_expert_output(expert_out)
            if self.config.apply_router_weight_after_down:
                # Apply the routing weight after the down projection, as the token path and
                # GroupedExpertsDeepEPLoRA do. This keeps the weights attached: under EP their
                # all-gather backward is a collective that every rank must enter.
                expert_out = _apply_router_weight_fp32(expert_out, dummy_weight, torch.float32)
                y[0, 0] += expert_out[0]
            else:
                y[0] += expert_out[0]

        return y


class GroupedExpertsDeepEPLoRA(_ExpertLoRAProjections, GroupedExpertsDeepEP):
    """
    GroupedExpertsDeepEP + LoRA.

    This class wraps `GroupedExpertsDeepEP` to apply LoRA to the expert weights using DeepEP kernels.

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
    _expert_mlp = GroupedExpertsDeepEP._projected_expert_mlp  # the adapter rules out the dense fast paths

    dispatcher_hybridep_permute_fusion: bool
    dispatcher_hybridep_compact_routing: bool
    dispatcher_hybridep_num_sms_preprocessing: int | None
    dispatcher_hybridep_num_blocks_permute: int | None
    dispatcher_hybridep_num_blocks_unpermute: int | None
    dispatcher_hybridep_max_tokens_per_rank: int | None
    dispatcher_capacity_factor: float | None
    dispatcher_equal_token_counts: bool
    dispatch_rows_never_empty: bool
    dispatcher_recompute_cache: str
    n_routed_experts: int
    ep_size: int
    ep_rank: int
    use_mxfp8: bool
    expert_activation: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    gate_and_up_projs: nn.Parameter | DTensor
    down_projs: nn.Parameter | DTensor
    gate_up_proj_bias: nn.Parameter | DTensor | None
    down_proj_bias: nn.Parameter | DTensor | None

    def __init__(
        self,
        orig_module: GroupedExpertsDeepEP,
        lora_dim: int = 8,
        alpha: int = 32,
        lora_A_init_method: LoraAInitMethod | str = "xavier",
        lora_dtype: torch.dtype | str | None = None,
    ) -> None:
        # Preserve the existing base storage, including its dtype and device.
        with torch.device("meta"):
            super().__init__(
                orig_module.config,
                dispatcher_backend=orig_module.dispatcher_backend,
                dispatcher_num_sms=orig_module.dispatcher_num_sms,
                dispatcher_share_token_dispatcher=orig_module.dispatcher_share_token_dispatcher,
                dispatcher_async_dispatch=orig_module.dispatcher_async_dispatch,
            )
        self.nccl_ep = orig_module.nccl_ep
        self.dispatcher_hybridep_permute_fusion = orig_module.dispatcher_hybridep_permute_fusion
        self.dispatcher_hybridep_compact_routing = orig_module.dispatcher_hybridep_compact_routing
        self.dispatcher_hybridep_num_sms_preprocessing = orig_module.dispatcher_hybridep_num_sms_preprocessing
        self.dispatcher_hybridep_num_blocks_permute = orig_module.dispatcher_hybridep_num_blocks_permute
        self.dispatcher_hybridep_num_blocks_unpermute = orig_module.dispatcher_hybridep_num_blocks_unpermute
        self.dispatcher_hybridep_max_tokens_per_rank = orig_module.dispatcher_hybridep_max_tokens_per_rank
        # Sync-free dispatch knobs (BackendConfig.dispatcher_capacity_factor / dispatcher_equal_token_counts) travel
        # with the other HybridEP settings: the shared dispatcher is built from the first (wrapped) layer.
        self.dispatcher_capacity_factor = orig_module.dispatcher_capacity_factor
        self.dispatcher_equal_token_counts = orig_module.dispatcher_equal_token_counts
        self.dispatch_rows_never_empty = orig_module.dispatch_rows_never_empty
        # The combine cache (BackendConfig.dispatcher_recompute_cache) is read by the shared dispatcher's config as
        # well: the replacement must carry it, or the requested mode silently reverts to "none" (review of #4395).
        self.dispatcher_recompute_cache = orig_module.dispatcher_recompute_cache

        self._share_base_projections(orig_module)
        self.expert_activation = orig_module.expert_activation

        if self.expert_bias:
            self.gate_up_proj_bias = orig_module.gate_up_proj_bias
            self.down_proj_bias = orig_module.down_proj_bias

        # Copy DeepEP state from orig_module (set by init_token_dispatcher, not __init__)
        self.n_routed_experts = getattr(orig_module, "n_routed_experts", self.config.n_routed_experts)
        self.ep_size = getattr(orig_module, "ep_size", 1)
        self.ep_rank = getattr(orig_module, "ep_rank", 0)
        self.token_dispatcher = getattr(orig_module, "token_dispatcher", None)
        self.use_mxfp8 = getattr(orig_module, "use_mxfp8", False)

        GroupedExpertsDeepEPLoRA._init_adapter(
            self,
            lora_dim=lora_dim,
            alpha=alpha,
            lora_A_init_method=lora_A_init_method,
            lora_dtype=lora_dtype,
        )

    def _share_base_projections(self, orig_module: GroupedExpertsDeepEP) -> None:
        """Share the frozen base projections of ``orig_module``; subclasses with another base storage override this."""
        self.gate_and_up_projs = orig_module.gate_and_up_projs
        self.down_projs = orig_module.down_projs

    @staticmethod
    def _init_adapter(
        obj: GroupedExpertsDeepEPLoRA,
        lora_dim: int = 8,
        alpha: int = 32,
        lora_A_init_method: LoraAInitMethod | str = "xavier",
        lora_dtype: torch.dtype | str | None = None,
    ) -> None:
        obj.lora_dim = lora_dim
        obj.scale = alpha / lora_dim

        obj.gate_and_up_projs.requires_grad = False
        obj.down_projs.requires_grad = False
        if obj.expert_bias:
            assert obj.gate_up_proj_bias is not None
            assert obj.down_proj_bias is not None
            obj.gate_up_proj_bias.requires_grad = False
            obj.down_proj_bias.requires_grad = False

        if isinstance(lora_dtype, str):
            lora_dtype = dtype_from_str(lora_dtype)
        dtype = lora_dtype or obj.gate_and_up_projs.dtype
        device = obj.gate_and_up_projs.device

        up_proj_dim = obj.config.moe_inter_dim * 2 if obj.is_gated else obj.config.moe_inter_dim
        expert_dim = obj.config.expert_dim

        # LoRA weights
        obj.lora_gate_and_up_A = nn.Parameter(
            torch.empty(obj.config.n_routed_experts, expert_dim, lora_dim, dtype=dtype, device=device)
        )
        obj.lora_gate_and_up_B = nn.Parameter(
            torch.empty(obj.config.n_routed_experts, lora_dim, up_proj_dim, dtype=dtype, device=device)
        )

        obj.lora_down_A = nn.Parameter(
            torch.empty(obj.config.n_routed_experts, obj.config.moe_inter_dim, lora_dim, dtype=dtype, device=device)
        )
        obj.lora_down_B = nn.Parameter(
            torch.empty(obj.config.n_routed_experts, lora_dim, expert_dim, dtype=dtype, device=device)
        )

        GroupedExpertsDeepEPLoRA.init_lora_weights(obj, lora_A_init_method)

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
