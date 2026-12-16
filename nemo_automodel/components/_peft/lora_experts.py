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
from typing import Literal

import torch
import torch.distributed.nn.functional as dist_nn_f
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed import ProcessGroup, ReduceOp
from torch.distributed.tensor import DTensor

from nemo_automodel.components.moe.experts import (
    GroupedExperts,
    GroupedExpertsDeepEP,
    _apply_bias,
    _apply_per_expert_output,
    _apply_router_weight_fp32,
    _permute_tokens_for_grouped_mm,
)
from nemo_automodel.shared.utils import dtype_from_str

LoraAInitMethod = Literal["xavier", "kaiming"]


def _to_local(proj: torch.Tensor) -> torch.Tensor:
    """Return the local shard of a projection or bias shaped [experts, ...]."""
    return proj.to_local() if isinstance(proj, DTensor) else proj


def _to_grouped_mm_operand(proj: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Make a projection [local_experts, in_dim, out_dim] contiguous in ``dtype``."""
    return _to_local(proj).to(dtype).contiguous()


def _validate_qat_operand_dtypes(x: torch.Tensor, operands: tuple[torch.Tensor, ...]) -> None:
    """Reject compute casts that would change the exported effective weight.

    Args:
        x: Local activation tensor [tokens, hidden]. CPU and CUDA autocast must
            both be disabled, including when all stored dtypes match.
        operands: Original base and adapter tensors [local_experts, in, out],
            or DTensors sharded on expert axis 0 of a one-dimensional EP mesh.
            Every local dtype must equal x's dtype before any conversion.
    """
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise ValueError("Expert LoRA weight fake quantization does not support CPU or CUDA autocast")
    if any(_to_local(operand).dtype != x.dtype for operand in operands):
        raise ValueError(
            "Expert LoRA weight fake quantization requires activation dtype to match original local base and LoRA A/B "
            "dtypes so forward and exported effective weights use the same merge dtype"
        )


def _fake_quantize_effective_weight(
    base: torch.Tensor,
    lora_A: torch.Tensor,
    lora_B: torch.Tensor,
    scale: float,
    quantizer: nn.Module,
) -> torch.Tensor:
    """Quantize a local merged expert operand without mutating its parameters.

    Args:
        base: Local tensor of shape [local_experts, in, out], already converted
            by _to_grouped_mm_operand to the activation dtype and device.
        lora_A: Local tensor of shape [local_experts, in, rank], matching base's dtype/device.
        lora_B: Local tensor of shape [local_experts, rank, out], matching base's dtype/device.
        scale: LoRA alpha/rank multiplier, applied exactly once.
        quantizer: Fake quantizer accepting canonical [local_experts, out, in]
            weights and returning the same shape, dtype and device with autograd.

    Returns:
        Contiguous tensor of shape [local_experts, in, out] in the operand
        dtype/device, retaining gradients to both adapters. Inputs are not mutated.
    """
    if any(isinstance(t, DTensor) for t in (base, lora_A, lora_B)):
        raise TypeError("Expert weight fake quantization requires local grouped-MM operands")
    effective_weight = base + scale * (lora_A @ lora_B)
    return quantizer(effective_weight.transpose(-2, -1)).transpose(-2, -1).contiguous()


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


class GroupedExpertsLoRA(GroupedExperts):
    """
    GroupedExperts + LoRA.

    This class wraps `GroupedExperts` to apply LoRA to the expert weights.
    MXFP8 experts are rejected: the additive adapter GEMMs do not implement
    that backend. Select ``experts="torch_mm"`` or ``experts="torch"`` explicitly.

    Attributes:
        lora_dim (int): Rank of the LoRA adapter.
        scale (float): Scaling factor for the LoRA adapter (alpha / dim).
        lora_gate_and_up_A (nn.Parameter): LoRA A matrix for gate and up projections.
        lora_gate_and_up_B (nn.Parameter): LoRA B matrix for gate and up projections.
        lora_down_A (nn.Parameter): LoRA A matrix for down projection.
        lora_down_B (nn.Parameter): LoRA B matrix for down projection.
    """

    weight_fake_quantizer: nn.Module | None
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
        if orig_module.use_mxfp8:
            raise ValueError(
                "Expert LoRA does not support experts='torch_mm_mxfp8'; "
                "select experts='torch_mm' or experts='torch' explicitly."
            )
        # Build the wrapper without allocating another full set of expert weights.
        with torch.device("meta"):
            super().__init__(orig_module.config)

        self.gate_and_up_projs = orig_module.gate_and_up_projs
        self.down_projs = orig_module.down_projs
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
        obj.weight_fake_quantizer = None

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

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        post_expert_output: Callable[[torch.Tensor], torch.Tensor] | None = None,
        per_expert_output: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Forward pass for GroupedExpertsLoRA with LoRA injection.

        Mirrors GroupedExperts.forward but injects LoRA computations into
        the expert processing at the projection level. QAT instead merges and
        fake-quantizes local operands before invoking the parent kernels.

        Args:
            x: Local input activations [local_tokens, expert_dim].
                QAT requires matching base/adapter storage dtypes and disabled autocast.
            token_mask: Valid-token flags [local_tokens].
            weights: Selected routing probabilities [local_tokens, topk].
            indices: Global expert IDs [local_tokens, topk].
            post_expert_output: Optional transform applied after each expert's
                down projection and before after-down router weighting.
            per_expert_output: Optional transform that differs per expert, applied at the same point
                on the grouped GEMM path with the per-expert row counts [local_experts].

        Returns:
            Combined local activations [local_tokens, expert_dim], with x's dtype.
            Expert parameters may be DTensors sharded on expert axis 0 of a
            one-dimensional EP mesh; QAT only sees their local expert shards.
        """
        if self.weight_fake_quantizer is not None:
            if self.use_mxfp8:
                raise NotImplementedError("LoRA weight fake quantization does not support the MXFP8 expert backend")
            _validate_qat_operand_dtypes(
                x,
                (
                    self.gate_and_up_projs,
                    self.down_projs,
                    self.lora_gate_and_up_A,
                    self.lora_gate_and_up_B,
                    self.lora_down_A,
                    self.lora_down_B,
                ),
            )
        assert not isinstance(x, DTensor)
        if per_expert_output is not None and not self.use_torch_mm:
            raise ValueError("per_expert_output requires the grouped GEMM expert path")
        input_dtype = x.dtype

        if isinstance(self.gate_and_up_projs, DTensor):
            ep_mesh = self.gate_and_up_projs.device_mesh
            assert ep_mesh is not None
            assert ep_mesh.ndim == 1
            ep_size = ep_mesh.size()
            ep_rank = ep_mesh.get_local_rank()
        else:
            ep_mesh = None
            ep_size = 1
            ep_rank = 0

        assert self.n_routed_experts % ep_size == 0

        ep_group: ProcessGroup | None = None
        gathered_lens: list[int] = []

        compute_dtype = x.dtype
        gate_and_up_projs = _to_grouped_mm_operand(self.gate_and_up_projs, compute_dtype)
        down_projs = _to_grouped_mm_operand(self.down_projs, compute_dtype)
        lora_gate_and_up_A = _to_grouped_mm_operand(self.lora_gate_and_up_A, compute_dtype)
        lora_gate_and_up_B = _to_grouped_mm_operand(self.lora_gate_and_up_B, compute_dtype)
        lora_down_A = _to_grouped_mm_operand(self.lora_down_A, compute_dtype)
        lora_down_B = _to_grouped_mm_operand(self.lora_down_B, compute_dtype)

        if self.weight_fake_quantizer is not None:
            gate_and_up_projs = _fake_quantize_effective_weight(
                gate_and_up_projs, lora_gate_and_up_A, lora_gate_and_up_B, self.scale, self.weight_fake_quantizer
            )
            down_projs = _fake_quantize_effective_weight(
                down_projs, lora_down_A, lora_down_B, self.scale, self.weight_fake_quantizer
            )

        local_num_tokens = x.size(0)
        if ep_size > 1:
            assert ep_mesh is not None
            ep_group = ep_mesh.get_group()
            x, weights, indices, token_mask, gathered_lens = self._gather_ep_inputs(
                x, token_mask, weights, indices, ep_group=ep_group, ep_size=ep_size
            )

        n_local_experts = self.n_routed_experts // ep_size
        experts_start_idx = ep_rank * n_local_experts
        experts_end_idx = experts_start_idx + n_local_experts

        if self.weight_fake_quantizer is not None:
            gate_up_proj_bias: torch.Tensor | None = None
            down_proj_bias: torch.Tensor | None = None
            if self.expert_bias:
                assert self.gate_up_proj_bias is not None
                assert self.down_proj_bias is not None
                gate_up_proj_bias = _to_local(self.gate_up_proj_bias).to(compute_dtype)
                down_proj_bias = _to_local(self.down_proj_bias).to(compute_dtype)
            has_local_tokens = (
                token_mask.unsqueeze(-1) & (indices >= experts_start_idx) & (indices < experts_end_idx)
            ).any()
            if not has_local_tokens:
                # Parent empty paths index x[0]. Keep every QAT gradient and
                # gathered input attached, even for zero tokens or no local routes.
                output_shape = (
                    (x.shape[0], weights.shape[1], x.shape[1])
                    if self.config.apply_router_weight_after_down
                    else x.shape
                )
                # Multiplication saves the zero tensor for backward. This forces
                # checkpoint replay of the EP gathers on idle ranks too.
                y = torch.zeros(output_shape, dtype=torch.float32, device=x.device) * (
                    x.sum(dtype=torch.float32)
                    + weights.sum(dtype=torch.float32)
                    + gate_and_up_projs.sum(dtype=torch.float32)
                    + down_projs.sum(dtype=torch.float32)
                )
                if post_expert_output is not None or per_expert_output is not None:
                    output2 = x.new_zeros((1, x.size(1)))
                    if post_expert_output is not None:
                        output2 = post_expert_output(output2)
                    if per_expert_output is not None:
                        output2 = _apply_per_expert_output(per_expert_output, output2, None)
                    y = y + output2.sum(dtype=torch.float32) * 0.0
            elif self.use_torch_mm:
                y = GroupedExperts._forward_grouped_mm(
                    self,
                    x,
                    token_mask,
                    weights,
                    indices,
                    gate_and_up_projs,
                    down_projs,
                    gate_up_proj_bias,
                    down_proj_bias,
                    n_local_experts,
                    experts_start_idx,
                    post_expert_output,
                    per_expert_output,
                )
            else:
                y = GroupedExperts._forward_loop(
                    self,
                    x,
                    weights,
                    indices,
                    token_mask,
                    gate_and_up_projs,
                    down_projs,
                    gate_up_proj_bias,
                    down_proj_bias,
                    n_local_experts,
                    experts_start_idx,
                    experts_end_idx,
                    post_expert_output,
                )
        elif self.use_torch_mm:
            lora_gate_and_up_A, lora_gate_and_up_B = _pad_lora_rank_for_grouped_mm(
                lora_gate_and_up_A, lora_gate_and_up_B
            )
            lora_down_A, lora_down_B = _pad_lora_rank_for_grouped_mm(lora_down_A, lora_down_B)
            y = self._forward_grouped_mm_lora(
                x,
                token_mask,
                weights,
                indices,
                gate_and_up_projs,
                down_projs,
                lora_gate_and_up_A,
                lora_gate_and_up_B,
                lora_down_A,
                lora_down_B,
                n_local_experts,
                experts_start_idx,
                post_expert_output,
                per_expert_output,
            )
        else:
            y = self._forward_loop_lora(
                x,
                weights,
                indices,
                token_mask,
                gate_and_up_projs,
                down_projs,
                lora_gate_and_up_A,
                lora_gate_and_up_B,
                lora_down_A,
                lora_down_B,
                n_local_experts,
                experts_start_idx,
                experts_end_idx,
                post_expert_output,
            )

        if ep_size > 1:
            # Ragged-aware combine, mirroring GroupedExperts.forward:
            # redistribute(Shard(0)) would split the gathered output into equal chunks.
            y.add_(x.sum(dtype=torch.float32) * 0.0)  # keep the differentiable gather attached
            assert ep_group is not None
            y = dist_nn_f.all_reduce(y, op=ReduceOp.SUM, group=ep_group)
            start = sum(gathered_lens[:ep_rank])
            y = y.narrow(0, start, local_num_tokens).contiguous()

        if self.config.apply_router_weight_after_down:
            y = y.sum(dim=1)
        return y.to(input_dtype)

    def _forward_loop_lora(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        token_mask: torch.Tensor,
        gate_and_up_projs: torch.Tensor,
        down_projs: torch.Tensor,
        lora_gate_and_up_A: torch.Tensor,
        lora_gate_and_up_B: torch.Tensor,
        lora_down_A: torch.Tensor,
        lora_down_B: torch.Tensor,
        n_local_experts: int,
        experts_start_idx: int,
        experts_end_idx: int,
        post_expert_output: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> torch.Tensor:
        """Apply additive LoRA with a per-expert loop.

        Args:
            x: Tensor of shape [tokens, hidden], EP-gathered when needed.
            weights: Tensor of shape [tokens, top_k], routing probabilities.
            indices: Integer tensor of shape [tokens, top_k], global expert IDs.
            token_mask: Boolean tensor of shape [tokens].
            gate_and_up_projs: Local tensor [local_experts, hidden, up], where
                up is intermediate or fused gate+up (2 * intermediate).
            down_projs: Local tensor [local_experts, intermediate, hidden].
            lora_gate_and_up_A: Local tensor [local_experts, hidden, rank].
            lora_gate_and_up_B: Local tensor [local_experts, rank, up].
            lora_down_A: Local tensor [local_experts, intermediate, rank].
            lora_down_B: Local tensor [local_experts, rank, hidden].
            n_local_experts: Number of local experts.
            experts_start_idx: First global expert ID on this rank.
            experts_end_idx: Exclusive last global expert ID on this rank.
            post_expert_output: Optional transform preserving [routed_tokens, hidden],
                applied before post-down router weighting.

        Returns:
            FP32 tensor [tokens, top_k, hidden] for post-down routing, otherwise
            [tokens, hidden], on x's device. Operands have x's dtype/device.
            Slots are reduced by forward after EP combine. No input is mutated.
        """
        apply_after_down = self.config.apply_router_weight_after_down
        output_shape = (x.shape[0], weights.shape[1], x.shape[1]) if apply_after_down else x.shape
        y = torch.zeros(output_shape, dtype=torch.float32, device=x.device)
        gate_up_proj_bias: torch.Tensor | None = None
        down_proj_bias: torch.Tensor | None = None
        if self.expert_bias:
            assert self.gate_up_proj_bias is not None
            assert self.down_proj_bias is not None
            gate_up_proj_bias = _to_local(self.gate_up_proj_bias).to(x.dtype)
            down_proj_bias = _to_local(self.down_proj_bias).to(x.dtype)

        active_local_experts = 0
        for i in range(experts_start_idx, experts_end_idx):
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
                assert gate_up_proj_bias is not None
                gate_and_up_out = gate_and_up_out + gate_up_proj_bias[local_idx]

            # Preserve the parent's configured routing placement without merging LoRA.
            w = weights[idx, top, None]
            activation_weight = torch.ones_like(w) if apply_after_down else w
            activated = self.expert_activation_grouped(gate_and_up_out, activation_weight)

            # Down projection + LoRA
            expert_out = activated @ down_projs[local_idx]
            expert_out = expert_out + (activated @ lora_down_A[local_idx] @ lora_down_B[local_idx]) * self.scale

            if self.expert_bias:
                assert down_proj_bias is not None
                expert_out = expert_out + (
                    down_proj_bias[local_idx] if apply_after_down else down_proj_bias[local_idx] * w
                )

            if post_expert_output is not None:
                expert_out = post_expert_output(expert_out)

            if apply_after_down:
                expert_out = _apply_router_weight_fp32(expert_out, w, torch.float32)
                slot_ids = idx * weights.shape[1] + top
                slot_ids_b = slot_ids[:, None].expand(-1, x.size(1))
                y.view(-1, x.size(1)).scatter_add_(dim=0, index=slot_ids_b, src=expert_out)
            else:
                y.scatter_add_(dim=0, index=idx_b, src=expert_out.float())

        # Keep empty/fully masked ranks attached without indexing nonexistent tokens.
        if active_local_experts == 0:
            # Save the zero output for backward so checkpoint replays the EP gather
            # before its backward collectives, even when this rank owns no routes.
            y = y * (
                x.sum(dtype=torch.float32)
                + weights.sum(dtype=torch.float32)
                + gate_and_up_projs.sum(dtype=torch.float32)
                + down_projs.sum(dtype=torch.float32)
                + lora_gate_and_up_A.sum(dtype=torch.float32)
                + lora_gate_and_up_B.sum(dtype=torch.float32)
                + lora_down_A.sum(dtype=torch.float32)
                + lora_down_B.sum(dtype=torch.float32)
            )
            if post_expert_output is not None:
                y = y + post_expert_output(x.new_zeros((1, x.size(1)))).sum(dtype=torch.float32) * 0.0

        return y

    def _forward_grouped_mm_lora(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        gate_and_up_projs: torch.Tensor,
        down_projs: torch.Tensor,
        lora_gate_and_up_A: torch.Tensor,
        lora_gate_and_up_B: torch.Tensor,
        lora_down_A: torch.Tensor,
        lora_down_B: torch.Tensor,
        n_local_experts: int,
        experts_start_idx: int,
        post_expert_output: Callable[[torch.Tensor], torch.Tensor] | None,
        per_expert_output: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None,
    ) -> torch.Tensor:
        """Apply additive LoRA using grouped GEMM.

        Args:
            x: Tensor [tokens, hidden], EP-gathered when needed.
            token_mask: Boolean tensor [tokens].
            weights: Routing probability tensor [tokens, top_k].
            indices: Integer tensor [tokens, top_k], global expert IDs.
            gate_and_up_projs: Contiguous local tensor [local_experts, hidden,
                up], where up is intermediate or fused gate+up (2 * intermediate).
            down_projs: Contiguous local tensor [local_experts, intermediate, hidden].
            lora_gate_and_up_A: Contiguous local tensor [local_experts, hidden, rank].
            lora_gate_and_up_B: Contiguous local tensor [local_experts, rank, up].
            lora_down_A: Contiguous local tensor [local_experts, intermediate, rank].
            lora_down_B: Contiguous local tensor [local_experts, rank, hidden].
                Adapter ranks are padded for 16-byte stride alignment outside QAT.
            n_local_experts: Number of local experts.
            experts_start_idx: First global expert ID on this rank.
            post_expert_output: Optional transform preserving [routed_tokens, hidden],
                applied before post-down router weighting.
            per_expert_output: Optional transform preserving [routed_tokens, hidden],
                receiving the per-local-expert row counts [local_experts].

        Returns:
            FP32 tensor [tokens, top_k, hidden] for post-down routing, otherwise
            [tokens, hidden], on x's device. All operands share x's dtype/device.
            Slots are reduced by forward after EP combine. No input is mutated.
        """
        sorted_token_ids, sorted_slot_ids, sorted_weights, tokens_per_expert, offs = _permute_tokens_for_grouped_mm(
            indices,
            weights,
            token_mask,
            n_local_experts,
            experts_start_idx,
            return_slot_ids=True,
        )

        apply_after_down = self.config.apply_router_weight_after_down
        output_shape = (x.shape[0], weights.shape[1], x.shape[1]) if apply_after_down else x.shape
        y = torch.zeros(output_shape, dtype=torch.float32, device=x.device)

        if sorted_token_ids.numel() > 0:
            permuted_x = x[sorted_token_ids]
            permuted_probs = sorted_weights.unsqueeze(-1)
            activation_probs = torch.ones_like(permuted_probs) if apply_after_down else permuted_probs

            gate_up_proj_bias: torch.Tensor | None = None
            down_proj_bias: torch.Tensor | None = None
            if self.expert_bias:
                assert self.gate_up_proj_bias is not None
                assert self.down_proj_bias is not None
                gate_up_proj_bias = _to_local(self.gate_up_proj_bias).to(x.dtype)
                down_proj_bias = _to_local(self.down_proj_bias).to(x.dtype)

            # Gate+Up projection + LoRA
            output1 = torch._grouped_mm(permuted_x, gate_and_up_projs, offs=offs)
            lora_out1_A = torch._grouped_mm(permuted_x, lora_gate_and_up_A, offs=offs)
            lora_out1 = torch._grouped_mm(lora_out1_A, lora_gate_and_up_B, offs=offs)
            output1 = output1 + lora_out1 * self.scale

            if self.expert_bias:
                assert gate_up_proj_bias is not None
                output1 = _apply_bias(output1, gate_up_proj_bias, tokens_per_expert)

            output1 = self.expert_activation_grouped(output1, activation_probs)

            # Down projection + LoRA
            output2 = torch._grouped_mm(output1, down_projs, offs=offs)
            lora_out2_A = torch._grouped_mm(output1, lora_down_A, offs=offs)
            lora_out2 = torch._grouped_mm(lora_out2_A, lora_down_B, offs=offs)
            output2 = output2 + lora_out2 * self.scale

            if self.expert_bias:
                assert down_proj_bias is not None
                output2 = _apply_bias(
                    output2,
                    down_proj_bias,
                    tokens_per_expert,
                    None if apply_after_down else permuted_probs,
                )

            if post_expert_output is not None:
                output2 = post_expert_output(output2)
            if per_expert_output is not None:
                output2 = _apply_per_expert_output(per_expert_output, output2, tokens_per_expert)

            if apply_after_down:
                output2 = _apply_router_weight_fp32(output2, permuted_probs, torch.float32)
                scatter_ids = sorted_slot_ids.unsqueeze(1).expand_as(output2)
                y.view(-1, x.size(1)).scatter_add_(0, scatter_ids, output2)
            else:
                scatter_ids = sorted_token_ids.unsqueeze(1).expand_as(output2)
                y.scatter_add_(0, scatter_ids, output2.float())
        else:
            # Multiplication saves y even when empty, keeping checkpoint gather
            # replay ordered with the ranks that executed the grouped GEMMs.
            y = y * (
                x.sum(dtype=torch.float32)
                + weights.sum(dtype=torch.float32)
                + gate_and_up_projs.sum(dtype=torch.float32)
                + down_projs.sum(dtype=torch.float32)
                + lora_gate_and_up_A.sum(dtype=torch.float32)
                + lora_gate_and_up_B.sum(dtype=torch.float32)
                + lora_down_A.sum(dtype=torch.float32)
                + lora_down_B.sum(dtype=torch.float32)
            )
            if post_expert_output is not None or per_expert_output is not None:
                output2 = x.new_zeros((1, x.size(1)))
                if post_expert_output is not None:
                    output2 = post_expert_output(output2)
                if per_expert_output is not None:
                    output2 = _apply_per_expert_output(per_expert_output, output2, None)
                y = y + output2.sum(dtype=torch.float32) * 0.0

        return y


class GroupedExpertsDeepEPLoRA(GroupedExpertsDeepEP):
    """
    GroupedExpertsDeepEP + LoRA.

    This class wraps `GroupedExpertsDeepEP` to apply LoRA to the expert weights using DeepEP kernels.
    MXFP8 experts are rejected because the additive adapter GEMMs do not
    implement that backend. Select ``experts="torch_mm"`` explicitly.

    Attributes:
        lora_dim (int): Rank of the LoRA adapter.
        scale (float): Scaling factor for the LoRA adapter (alpha / dim).
        lora_gate_and_up_A (nn.Parameter): LoRA A matrix for gate and up projections.
        lora_gate_and_up_B (nn.Parameter): LoRA B matrix for gate and up projections.
        lora_down_A (nn.Parameter): LoRA A matrix for down projection.
        lora_down_B (nn.Parameter): LoRA B matrix for down projection.
    """

    weight_fake_quantizer: nn.Module | None
    lora_dim: int
    scale: float
    lora_gate_and_up_A: nn.Parameter
    lora_gate_and_up_B: nn.Parameter
    lora_down_A: nn.Parameter
    lora_down_B: nn.Parameter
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
        if orig_module.use_mxfp8:
            raise ValueError(
                "Expert LoRA does not support experts='torch_mm_mxfp8'; select experts='torch_mm' explicitly."
            )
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

        self.gate_and_up_projs = orig_module.gate_and_up_projs
        self.down_projs = orig_module.down_projs
        self.expert_activation = orig_module.expert_activation

        if self.expert_bias:
            self.gate_up_proj_bias = orig_module.gate_up_proj_bias
            self.down_proj_bias = orig_module.down_proj_bias

        # Copy DeepEP state from orig_module (set by init_token_dispatcher, not __init__)
        self.n_routed_experts = getattr(orig_module, "n_routed_experts", self.config.n_routed_experts)
        self.ep_size = getattr(orig_module, "ep_size", 1)
        self.ep_rank = getattr(orig_module, "ep_rank", 0)
        self.token_dispatcher = getattr(orig_module, "token_dispatcher", None)

        GroupedExpertsDeepEPLoRA._init_adapter(
            self,
            lora_dim=lora_dim,
            alpha=alpha,
            lora_A_init_method=lora_A_init_method,
            lora_dtype=lora_dtype,
        )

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
        obj.weight_fake_quantizer = None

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

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        post_expert_output: Callable[[torch.Tensor], torch.Tensor] | None = None,
        per_expert_output: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Forward pass for GroupedExpertsDeepEPLoRA with LoRA injection.

        Mirrors GroupedExpertsDeepEP.forward but injects LoRA computations
        into the expert processing at the projection level. QAT merges local
        operands without changing dispatch or combine. Both paths follow the
        parent's configured pre-down or FP32 post-down routing-weight scaling;
        non-QAT keeps the adapter projections additive.

        Args:
            x: Tensor of shape [local_tokens, hidden], in the compute dtype. QAT requires
                original local base/A/B storage dtypes to match, with CPU and
                CUDA autocast disabled. Dispatch must preserve this dtype.
            token_mask: Boolean tensor of shape [local_tokens], marking valid tokens.
            weights: Routing probabilities of shape [local_tokens, top_k].
            indices: Global expert IDs of shape [local_tokens, top_k].
            post_expert_output: Optional transform from [routed_tokens, hidden] to the same layout,
                applied after the down projection and before router weighting when
                apply_router_weight_after_down is enabled.
            per_expert_output: Optional transform that differs per expert, applied at the same point
                with the per-expert row counts [local_experts].

        Returns:
            Combined expert output of shape [local_tokens, hidden], with x's dtype/device.
            Post-down routing multiplies in FP32 then casts to the compute dtype
            before combine. Inputs are not mutated.
            Base and adapter parameters may be DTensors sharded on expert axis 0;
            QAT operates only on local [local_experts, in, out] shards, converting
            them to canonical [local_experts, out, in] for the quantizer.
        """
        if self.weight_fake_quantizer is not None:
            if self.use_mxfp8:
                raise NotImplementedError("LoRA weight fake quantization does not support the MXFP8 expert backend")
            _validate_qat_operand_dtypes(
                x,
                (
                    self.gate_and_up_projs,
                    self.down_projs,
                    self.lora_gate_and_up_A,
                    self.lora_gate_and_up_B,
                    self.lora_down_A,
                    self.lora_down_B,
                ),
            )
        assert not isinstance(x, DTensor)
        assert self.n_routed_experts % self.ep_size == 0

        permuted_local_hidden_states, tokens_per_expert, permuted_probs = self._dispatch_tokens(
            x, token_mask, weights, indices
        )
        apply_after_down = self.config.apply_router_weight_after_down
        activation_probs = torch.ones_like(permuted_probs) if apply_after_down else permuted_probs
        if self.weight_fake_quantizer is not None and permuted_local_hidden_states.dtype != x.dtype:
            raise ValueError("DeepEP LoRA weight fake quantization requires dispatch to preserve activation dtype")

        compute_dtype = x.dtype
        gate_and_up_projs = _to_grouped_mm_operand(self.gate_and_up_projs, compute_dtype)
        down_projs = _to_grouped_mm_operand(self.down_projs, compute_dtype)
        lora_gate_and_up_A = _to_grouped_mm_operand(self.lora_gate_and_up_A, compute_dtype)
        lora_gate_and_up_B = _to_grouped_mm_operand(self.lora_gate_and_up_B, compute_dtype)
        lora_down_A = _to_grouped_mm_operand(self.lora_down_A, compute_dtype)
        lora_down_B = _to_grouped_mm_operand(self.lora_down_B, compute_dtype)

        if self.weight_fake_quantizer is not None:
            gate_and_up_projs = _fake_quantize_effective_weight(
                gate_and_up_projs, lora_gate_and_up_A, lora_gate_and_up_B, self.scale, self.weight_fake_quantizer
            )
            down_projs = _fake_quantize_effective_weight(
                down_projs, lora_down_A, lora_down_B, self.scale, self.weight_fake_quantizer
            )

        if self._has_dispatched_rows(permuted_local_hidden_states, tokens_per_expert):
            if self.weight_fake_quantizer is None:
                lora_gate_and_up_A, lora_gate_and_up_B = _pad_lora_rank_for_grouped_mm(
                    lora_gate_and_up_A, lora_gate_and_up_B
                )
                lora_down_A, lora_down_B = _pad_lora_rank_for_grouped_mm(lora_down_A, lora_down_B)
            tokens_per_expert_gpu = tokens_per_expert.to(device=permuted_local_hidden_states.device, non_blocking=True)
            offs = tokens_per_expert_gpu.cumsum(dim=0).to(torch.int32)

            # Gate+Up projection + LoRA
            output1 = torch._grouped_mm(permuted_local_hidden_states, gate_and_up_projs, offs=offs)
            if self.weight_fake_quantizer is None:
                lora_out1_A = torch._grouped_mm(permuted_local_hidden_states, lora_gate_and_up_A, offs=offs)
                lora_out1 = torch._grouped_mm(lora_out1_A, lora_gate_and_up_B, offs=offs)
                output1 = output1 + lora_out1 * self.scale

            if self.expert_bias:
                assert self.gate_up_proj_bias is not None
                gate_up_proj_bias = _to_local(self.gate_up_proj_bias)
                output1 = _apply_bias(output1, gate_up_proj_bias, tokens_per_expert)

            output1 = self.expert_activation(output1, activation_probs)

            # Down projection + LoRA
            output2 = torch._grouped_mm(output1, down_projs, offs=offs)
            if self.weight_fake_quantizer is None:
                lora_out2_A = torch._grouped_mm(output1, lora_down_A, offs=offs)
                lora_out2 = torch._grouped_mm(lora_out2_A, lora_down_B, offs=offs)
                output2 = output2 + lora_out2 * self.scale

            if self.expert_bias:
                assert self.down_proj_bias is not None
                down_bias = _to_local(self.down_proj_bias)
                output2 = _apply_bias(
                    output2, down_bias, tokens_per_expert, None if apply_after_down else permuted_probs
                )
        else:
            # Tensor multiplication saves an operand even for [0, hidden], forcing
            # checkpoint backward to replay dispatch on idle expert ranks too.
            output2 = permuted_local_hidden_states * (
                1.0
                + (
                    gate_and_up_projs.sum(dtype=torch.float32)
                    + down_projs.sum(dtype=torch.float32)
                    + lora_gate_and_up_A.sum(dtype=torch.float32)
                    + lora_gate_and_up_B.sum(dtype=torch.float32)
                    + lora_down_A.sum(dtype=torch.float32)
                    + lora_down_B.sum(dtype=torch.float32)
                    + permuted_probs.sum(dtype=torch.float32)
                )
                * 0.0
            ).to(compute_dtype)

        if post_expert_output is not None:
            output2 = post_expert_output(output2)
        if per_expert_output is not None:
            output2 = _apply_per_expert_output(per_expert_output, output2, tokens_per_expert)
        if apply_after_down:
            output2 = _apply_router_weight_fp32(output2, permuted_probs, compute_dtype)
        assert self.token_dispatcher is not None
        y = self.token_dispatcher.token_unpermutation(output2)
        return y
