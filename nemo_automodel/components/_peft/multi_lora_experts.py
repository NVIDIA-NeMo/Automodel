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

"""Multi-LoRA on grouped MoE experts: one LoRA adapter per slot on frozen expert weights.

A token's slot travels with it inside the expert id it is dispatched on,
``virtual_id = expert * num_slots + slot``. The dispatcher then returns the rows of this rank's
experts grouped by (expert, slot) in ascending order, with one row count per (expert, slot). The
base expert GEMMs run over the per-expert groups and the LoRA GEMMs over the (expert, slot)
groups, so every row gets the update of its own slot and no row is gathered or scattered again.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed.nn.functional as dist_nn_f
import torch.nn as nn
from torch.distributed import ReduceOp
from torch.distributed.tensor import DTensor

from nemo_automodel.components._peft.lora_experts import (
    _init_stacked_lora_A,
    _pad_lora_rank_for_grouped_mm,
    _to_grouped_mm_operand,
    _to_local,
)
from nemo_automodel.components._peft.multi_lora_state import SlotRouting, SlotSpec, SlotTable
from nemo_automodel.components.moe.experts import (
    GroupedExperts,
    GroupedExpertsDeepEP,
    _apply_bias,
    _apply_per_expert_output,
    _apply_router_weight_fp32,
    _permute_tokens_for_grouped_mm,
)

# Single-LoRA names of the expert adapter tensors; slot ``s`` owns ``<name>_slot<s>``. A tensors are
# [experts, in_features, max_rank], B tensors [experts, max_rank, out_features].
EXPERT_ADAPTER_NAMES = ("lora_gate_and_up_A", "lora_gate_and_up_B", "lora_down_A", "lora_down_B")

ExpertActivation = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
PostExpertOutput = Callable[[torch.Tensor], torch.Tensor]
PerExpertOutput = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class _ExpertOperands:
    """This rank's expert weights and routed slots' adapters, ready for grouped GEMMs.

    ``local_experts`` is the number of experts this rank owns and ``routed_slots`` the number of
    slots the routing lists. The adapter tensors are stacked in (expert, slot) order with the
    slots ascending, each B already multiplied by its slot's ``alpha / rank``; ``rank`` is the
    maximum rank padded for aligned grouped GEMMs.

    Attributes:
        gate_and_up_projs: Tensor of shape [local_experts, expert_dim, up_dim].
        down_projs: Tensor of shape [local_experts, inter_dim, expert_dim].
        gate_up_proj_bias: Tensor of shape [local_experts, up_dim], or ``None`` without expert bias.
        down_proj_bias: Tensor of shape [local_experts, expert_dim], or ``None`` without expert bias.
        lora_gate_and_up_A: Tensor of shape [local_experts * routed_slots, expert_dim, rank].
        lora_gate_and_up_B: Tensor of shape [local_experts * routed_slots, rank, up_dim].
        lora_down_A: Tensor of shape [local_experts * routed_slots, inter_dim, rank].
        lora_down_B: Tensor of shape [local_experts * routed_slots, rank, expert_dim].
        routed_slots: The routing's slot indices in ascending order.
    """

    gate_and_up_projs: torch.Tensor
    down_projs: torch.Tensor
    gate_up_proj_bias: torch.Tensor | None
    down_proj_bias: torch.Tensor | None
    lora_gate_and_up_A: torch.Tensor
    lora_gate_and_up_B: torch.Tensor
    lora_down_A: torch.Tensor
    lora_down_B: torch.Tensor
    routed_slots: list[int]


def _add_slot_adapters(module: GroupedExperts | GroupedExpertsDeepEP, table: SlotTable) -> None:
    """Freeze an expert module's base weights and register one initialized adapter per slot.

    Every slot gets the four tensors of :data:`EXPERT_ADAPTER_NAMES` as direct parameters of the
    module, named ``<name>_slot<s>``, in the base weights' dtype and on their device. Expert
    parallelism shards a module's direct parameters on the expert axis, so they must not sit in
    a child container.

    Args:
        module: Expert module that already holds the base parameters ``gate_and_up_projs`` of shape
            [experts, expert_dim, up_dim] and ``down_projs`` of shape [experts, inter_dim,
            expert_dim], and with expert bias ``gate_up_proj_bias`` of shape [experts, up_dim] and
            ``down_proj_bias`` of shape [experts, expert_dim]; they may be on the meta device.
        table: The model's slot table.
    """
    module.gate_and_up_projs.requires_grad_(False)
    module.down_projs.requires_grad_(False)
    if module.gate_up_proj_bias is not None:
        module.gate_up_proj_bias.requires_grad_(False)
    if module.down_proj_bias is not None:
        module.down_proj_bias.requires_grad_(False)
    experts, expert_dim, up_dim = module.gate_and_up_projs.shape
    inter_dim = module.down_projs.shape[1]
    rank = table.max_rank
    shapes = {
        "lora_gate_and_up_A": (experts, expert_dim, rank),
        "lora_gate_and_up_B": (experts, rank, up_dim),
        "lora_down_A": (experts, inter_dim, rank),
        "lora_down_B": (experts, rank, expert_dim),
    }
    device, dtype = module.gate_and_up_projs.device, module.gate_and_up_projs.dtype
    for slot in range(len(table.specs)):
        for name in EXPERT_ADAPTER_NAMES:
            # _init_slot_adapters below overwrites every element.
            param = nn.Parameter(torch.empty(shapes[name], device=device, dtype=dtype))
            module.register_parameter(f"{name}_slot{slot}", param)
    _init_slot_adapters(module, table.lora_A_init, len(table.specs))


@torch.no_grad()
def _init_slot_adapters(module: nn.Module, init_method: str, num_slots: int) -> None:
    """Initialize every slot of an expert module: each expert's A by ``init_method``, B to zero.

    Args:
        module: Expert module holding the slot adapter parameters, A of shape
            [experts, in_features, max_rank] and B of shape [experts, max_rank, out_features],
            overwritten in place.
        init_method: ``"xavier"`` or ``"kaiming"``; every expert's [in_features, max_rank] matrix
            is drawn as one single-LoRA A matrix.
        num_slots: Number of slots on the module.
    """
    for slot in range(num_slots):
        for name in EXPERT_ADAPTER_NAMES:
            param = module.get_parameter(f"{name}_slot{slot}")
            if name.endswith("_A"):
                _init_stacked_lora_A(param, init_method)
            else:
                nn.init.zeros_(param)


def _virtual_expert_ids(indices: torch.Tensor, row_slots: torch.Tensor, num_slots: int) -> torch.Tensor:
    """Encode each token row's slot into the expert ids it is dispatched on.

    Args:
        indices: Integer tensor of shape [local_tokens, topk] with global expert ids; negative
            entries mark assignments that are not routed. Its rows are this rank's token rows in
            the order of the routing's spans.
        row_slots: Integer tensor of shape [local_tokens] with each row's slot
            (``SlotTable.row_slots``).
        num_slots: Number of slots of the model.

    Returns:
        Integer tensor of shape [local_tokens, topk] holding ``expert * num_slots + slot`` of the
        row's slot, and the input's value where it is negative. The input is not modified.
    """
    return torch.where(indices < 0, indices, indices * num_slots + row_slots.to(indices.dtype).unsqueeze(-1))


def _vector_matmul(vector: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Return ``vector @ weight`` for a 1-D ``vector`` [in] and a 2-D ``weight`` [in, out], as ``aten.bmm``.

    ``torch.matmul`` runs this product as ``aten.mm`` followed by an in-place squeeze. The router-save
    activation-checkpoint policy recognizes the router projection by the shape of the ``mm`` weight,
    [hidden, experts], and saves its output; an adapter A of rank ``experts`` has that shape, and the
    in-place squeeze then mutates the saved tensor.
    """
    return torch.bmm(vector.reshape(1, 1, -1), weight.unsqueeze(0)).reshape(-1)


def _expert_operands(
    module: GroupedExperts | GroupedExpertsDeepEP, routing: SlotRouting, specs: list[SlotSpec], dtype: torch.dtype
) -> _ExpertOperands:
    """Collect this rank's base weights and stack the routed slots' adapters in (expert, slot) order.

    A slot the routing lists is stacked whether or not rows reach it, so it stays in the autograd
    graph; a slot it does not list is left out and receives no gradient.

    Args:
        module: Multi-LoRA expert module. Its base and adapter parameters have the global shape
            [experts, ...] and are either plain tensors or DTensors sharded on the expert axis, of
            which this rank's shard [local_experts, ...] is used.
        routing: The installed routing.
        specs: Rank and alpha of the routing's slots, in the routing's order.
        dtype: Dtype of the activations; every operand is cast to it.

    Returns:
        The operands, contiguous and in ``dtype``.
    """
    by_slot = sorted(zip(routing.slots, specs, strict=True), key=lambda entry: entry[0])
    stacked: dict[str, torch.Tensor] = {}
    for name in EXPERT_ADAPTER_NAMES:
        per_slot = []
        for slot, spec in by_slot:
            weight = _to_local(module.get_parameter(f"{name}_slot{slot}")).to(dtype)
            # The slot's scale is folded into B, so the grouped GEMM output needs no per-row scale.
            per_slot.append(weight * (spec.alpha / spec.rank) if name.endswith("_B") else weight)
        # [local_experts, routed_slots, ...] -> [local_experts * routed_slots, ...]
        stacked[name] = torch.stack(per_slot, dim=1).flatten(0, 1)
    gate_and_up_A, gate_and_up_B = _pad_lora_rank_for_grouped_mm(
        stacked["lora_gate_and_up_A"], stacked["lora_gate_and_up_B"]
    )
    down_A, down_B = _pad_lora_rank_for_grouped_mm(stacked["lora_down_A"], stacked["lora_down_B"])
    return _ExpertOperands(
        gate_and_up_projs=_to_grouped_mm_operand(module.gate_and_up_projs, dtype),
        down_projs=_to_grouped_mm_operand(module.down_projs, dtype),
        gate_up_proj_bias=None if module.gate_up_proj_bias is None else _to_local(module.gate_up_proj_bias),
        down_proj_bias=None if module.down_proj_bias is None else _to_local(module.down_proj_bias),
        lora_gate_and_up_A=gate_and_up_A,
        lora_gate_and_up_B=gate_and_up_B,
        lora_down_A=down_A,
        lora_down_B=down_B,
        routed_slots=[slot for slot, _ in by_slot],
    )


def _grouped_expert_mlp(
    rows: torch.Tensor,
    counts: torch.Tensor,
    permuted_probs: torch.Tensor,
    operands: _ExpertOperands,
    activation: ExpertActivation,
    apply_router_weight_after_down: bool,
) -> torch.Tensor:
    """Run the expert MLP on rows grouped by (expert, slot), adding each row its slot's LoRA update.

    Args:
        rows: Tensor of shape [routed_rows, expert_dim], grouped by local expert in ascending
            order and, within an expert, by slot in ascending order. There is at least one row.
        counts: Integer tensor of shape [local_experts, num_slots] on ``rows``' device with the
            row count of every group. Rows exist only for slots in ``operands.routed_slots``.
        permuted_probs: Tensor of shape [routed_rows, 1] with each row's routing probability.
        operands: This rank's expert weights and stacked adapters.
        activation: Expert activation from the gate/up output [routed_rows, up_dim] and
            probabilities [routed_rows, 1] to [routed_rows, inter_dim].
        apply_router_weight_after_down: Whether the caller applies the probabilities after the
            down projection; otherwise the activation and the down bias apply them.

    Returns:
        Tensor of shape [routed_rows, expert_dim]: the down-projection output before any
        post-expert transform and after-down router weighting.
    """
    expert_counts = counts.sum(dim=1)
    expert_offs = expert_counts.cumsum(dim=0).to(torch.int32)
    slot_offs = counts[:, operands.routed_slots].reshape(-1).cumsum(dim=0).to(torch.int32)
    activation_probs = torch.ones_like(permuted_probs) if apply_router_weight_after_down else permuted_probs

    gate_up = torch._grouped_mm(rows, operands.gate_and_up_projs, offs=expert_offs)
    gate_up_mid = torch._grouped_mm(rows, operands.lora_gate_and_up_A, offs=slot_offs)
    gate_up = gate_up + torch._grouped_mm(gate_up_mid, operands.lora_gate_and_up_B, offs=slot_offs)
    if operands.gate_up_proj_bias is not None:
        gate_up = _apply_bias(gate_up, operands.gate_up_proj_bias, expert_counts)
    hidden = activation(gate_up, activation_probs)

    down = torch._grouped_mm(hidden, operands.down_projs, offs=expert_offs)
    down_mid = torch._grouped_mm(hidden, operands.lora_down_A, offs=slot_offs)
    down = down + torch._grouped_mm(down_mid, operands.lora_down_B, offs=slot_offs)
    if operands.down_proj_bias is not None:
        down = _apply_bias(
            down,
            operands.down_proj_bias,
            expert_counts,
            None if apply_router_weight_after_down else permuted_probs,
        )
    return down


class MultiLoRAGroupedExperts(GroupedExperts):
    """Grouped experts of the torch dispatcher with one LoRA adapter per slot on frozen weights.

    The module is built from an existing ``GroupedExperts`` on its grouped-GEMM path and shares
    its base parameter objects. Slot ``s`` owns the direct parameters ``lora_gate_and_up_A_slot<s>``
    of shape [experts, expert_dim, max_rank], ``lora_gate_and_up_B_slot<s>`` of shape
    [experts, max_rank, up_dim], ``lora_down_A_slot<s>`` of shape [experts, inter_dim, max_rank]
    and ``lora_down_B_slot<s>`` of shape [experts, max_rank, expert_dim]. A slot claimed with a
    smaller rank keeps the rank entries ``>= rank`` of its tensors at zero.
    """

    _slot_state: SlotTable
    _layer_name: str

    def __init__(self, base: GroupedExperts, layer_name: str, state: SlotTable) -> None:
        """Share ``base``'s parameters, freeze them and add one initialized adapter per slot.

        Args:
            base: Experts to adapt, on the grouped-GEMM path. Its ``gate_and_up_projs`` of shape
                [experts, expert_dim, up_dim], ``down_projs`` of shape [experts, inter_dim,
                expert_dim] and optional biases are shared, not copied; they may be on the meta
                device.
            layer_name: Module path of ``base`` in the model, used in error messages.
            state: The model's slot table.
        """
        # base's parameters replace the ones created here, which allocate nothing on the meta device.
        with torch.device("meta"):
            super().__init__(base.config)
        self.gate_and_up_projs = base.gate_and_up_projs
        self.down_projs = base.down_projs
        self.gate_up_proj_bias = base.gate_up_proj_bias
        self.down_proj_bias = base.down_proj_bias
        self.expert_activation_grouped = base.expert_activation_grouped
        self.use_torch_mm = base.use_torch_mm
        self._slot_state = state
        self._layer_name = layer_name
        _add_slot_adapters(self, state)

    def init_lora_weights(self, init_method: str) -> None:
        """Initialize every slot: each expert's A by ``init_method`` at the maximum rank, B to zero.

        The checkpoint initializer calls this method by name once meta-device parameters are
        materialized; at that point no slot is claimed yet.

        Args:
            init_method: Initialization method of the A matrices, ``"xavier"`` or ``"kaiming"``.
        """
        _init_slot_adapters(self, init_method, len(self._slot_state.specs))

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        post_expert_output: PostExpertOutput | None = None,
        per_expert_output: PerExpertOutput | None = None,
    ) -> torch.Tensor:
        """Apply the routed experts and, to each token row, the expert adapters of the row's slot.

        Args:
            x: Tensor of shape [local_tokens, expert_dim]; its rows are the consecutive spans of the
                installed :class:`SlotRouting`.
            token_mask: Boolean tensor of shape [local_tokens], marking valid tokens.
            weights: Routing probabilities of shape [local_tokens, topk].
            indices: Global expert ids of shape [local_tokens, topk].
            post_expert_output: Optional transform from [routed_rows, expert_dim] to the same
                layout, applied after the down projection and before after-down router weighting.
            per_expert_output: Optional transform that differs per expert, applied at the same
                point with the row counts [local_experts] of the experts' groups.

        Returns:
            Tensor of shape [local_tokens, expert_dim] in ``x``'s dtype: for every token the
            weighted sum over its experts of the expert MLP with ``W + (alpha / rank) * A @ B`` of
            the token's slot in place of each projection ``W``.

        Raises:
            RuntimeError: If no routing is installed or a routed slot is not claimed.
            ValueError: If the routing's token total differs from ``local_tokens``.
        """
        routing, specs = self._slot_state.routing_for(self._layer_name, x.shape[0])
        num_slots = len(self._slot_state.specs)
        input_dtype = x.dtype
        operands = _expert_operands(self, routing, specs, x.dtype)
        indices = _virtual_expert_ids(indices, self._slot_state.row_slots(indices.device), num_slots)

        ep_size, ep_rank, ep_group, gathered_lens = 1, 0, None, []
        local_num_tokens = x.size(0)
        if isinstance(self.gate_and_up_projs, DTensor):
            ep_mesh = self.gate_and_up_projs.device_mesh
            ep_size, ep_rank = ep_mesh.size(), ep_mesh.get_local_rank()
            if ep_size > 1:
                ep_group = ep_mesh.get_group()
                x, weights, indices, token_mask, gathered_lens = self._gather_ep_inputs(
                    x, token_mask, weights, indices, ep_group=ep_group, ep_size=ep_size
                )

        n_local_experts = self.n_routed_experts // ep_size
        sorted_token_ids, sorted_assignment_ids, sorted_weights, virtual_counts, _ = _permute_tokens_for_grouped_mm(
            indices,
            weights,
            token_mask,
            n_local_experts * num_slots,
            ep_rank * n_local_experts * num_slots,
            return_slot_ids=True,
        )
        weight_after_down = self.config.apply_router_weight_after_down
        output_shape = (x.shape[0], weights.shape[1], x.shape[1]) if weight_after_down else x.shape
        y = torch.zeros(output_shape, dtype=torch.float32, device=x.device)

        if sorted_token_ids.numel() > 0:
            counts = virtual_counts.view(n_local_experts, num_slots)
            permuted_probs = sorted_weights.unsqueeze(-1)
            output = _grouped_expert_mlp(
                x[sorted_token_ids], counts, permuted_probs, operands, self.expert_activation_grouped, weight_after_down
            )
            if post_expert_output is not None:
                output = post_expert_output(output)
            if per_expert_output is not None:
                output = _apply_per_expert_output(per_expert_output, output, counts.sum(dim=1))
            if weight_after_down:
                output = _apply_router_weight_fp32(output, permuted_probs, torch.float32)
                y.view(-1, x.size(1)).scatter_add_(0, sorted_assignment_ids.unsqueeze(1).expand_as(output), output)
            else:
                y.scatter_add_(0, sorted_token_ids.unsqueeze(1).expand_as(output), output.float())
        else:
            # No row reached this rank's experts. As in single LoRA, a zero placeholder row keeps the
            # routed slots (zero gradients) and, under expert parallelism, the gather attached.
            placeholder = x[0] * 0
            gate_up = _vector_matmul(placeholder, operands.gate_and_up_projs[0]) + _vector_matmul(
                _vector_matmul(placeholder, operands.lora_gate_and_up_A[0]), operands.lora_gate_and_up_B[0]
            )
            placeholder_weight = weights[0, 0, None].unsqueeze(0)
            hidden = self.expert_activation_grouped(
                gate_up, torch.ones_like(placeholder_weight) if weight_after_down else placeholder_weight
            )
            output = _vector_matmul(hidden, operands.down_projs[0]) + _vector_matmul(
                _vector_matmul(hidden * 0, operands.lora_down_A[0]), operands.lora_down_B[0]
            )
            if post_expert_output is not None:
                output = post_expert_output(output)
            if per_expert_output is not None:
                output = _apply_per_expert_output(per_expert_output, output, None)
            if weight_after_down:
                y[0, 0] += _apply_router_weight_fp32(output, placeholder_weight, torch.float32)[0]
            else:
                y[0] += output[0]

        if ep_group is not None:
            # Ragged-aware combine, as in GroupedExperts.forward.
            y.add_(x.sum(dtype=torch.float32) * 0.0)  # keep the differentiable gather attached
            y = dist_nn_f.all_reduce(y, op=ReduceOp.SUM, group=ep_group)
            y = y.narrow(0, sum(gathered_lens[:ep_rank]), local_num_tokens).contiguous()
        if weight_after_down:
            y = y.sum(dim=1)
        return y.to(input_dtype)


class MultiLoRAGroupedExpertsDeepEP(GroupedExpertsDeepEP):
    """Grouped experts of the HybridEP dispatcher with one LoRA adapter per slot on frozen weights.

    The module is built from an existing ``GroupedExpertsDeepEP`` before expert parallelism is
    applied and shares its base parameter objects. Its token dispatcher is built over
    ``num_slots * n_routed_experts`` ids, so HybridEP itself groups the received rows by
    (expert, slot). The slot parameters are those of :class:`MultiLoRAGroupedExperts`.
    """

    _slot_state: SlotTable
    _layer_name: str

    def __init__(self, base: GroupedExpertsDeepEP, layer_name: str, state: SlotTable) -> None:
        """Share ``base``'s parameters, freeze them and add one initialized adapter per slot.

        Args:
            base: Experts to adapt, with the HybridEP dispatcher and no token dispatcher built yet.
                Its ``gate_and_up_projs`` of shape [experts, expert_dim, up_dim], ``down_projs`` of
                shape [experts, inter_dim, expert_dim] and optional biases are shared, not copied;
                they may be on the meta device.
            layer_name: Module path of ``base`` in the model, used in error messages.
            state: The model's slot table.
        """
        # base's parameters replace the ones created here, which allocate nothing on the meta device.
        with torch.device("meta"):
            super().__init__(
                base.config,
                dispatcher_backend=base.dispatcher_backend,
                dispatcher_num_sms=base.dispatcher_num_sms,
                dispatcher_share_token_dispatcher=base.dispatcher_share_token_dispatcher,
                dispatcher_async_dispatch=base.dispatcher_async_dispatch,
            )
        self.nccl_ep = base.nccl_ep
        self.dispatcher_hybridep_permute_fusion = base.dispatcher_hybridep_permute_fusion
        self.dispatcher_hybridep_compact_routing = base.dispatcher_hybridep_compact_routing
        self.dispatcher_hybridep_num_sms_preprocessing = base.dispatcher_hybridep_num_sms_preprocessing
        self.dispatcher_hybridep_num_blocks_permute = base.dispatcher_hybridep_num_blocks_permute
        self.dispatcher_hybridep_num_blocks_unpermute = base.dispatcher_hybridep_num_blocks_unpermute
        self.dispatcher_hybridep_max_tokens_per_rank = base.dispatcher_hybridep_max_tokens_per_rank
        # Sync-free dispatch knobs (BackendConfig.dispatcher_capacity_factor / dispatcher_equal_token_counts) travel
        # with the other HybridEP settings: the shared dispatcher is built from the first (wrapped) layer.
        self.dispatcher_capacity_factor = base.dispatcher_capacity_factor
        self.dispatcher_equal_token_counts = base.dispatcher_equal_token_counts
        self.dispatch_rows_never_empty = base.dispatch_rows_never_empty
        # The combine cache (BackendConfig.dispatcher_recompute_cache) is read by the shared dispatcher's config as
        # well: the replacement must carry it, or the requested mode silently reverts to "none" (review of #4395).
        self.dispatcher_recompute_cache = base.dispatcher_recompute_cache

        self.gate_and_up_projs = base.gate_and_up_projs
        self.down_projs = base.down_projs
        self.expert_activation = base.expert_activation

        if self.expert_bias:
            self.gate_up_proj_bias = base.gate_up_proj_bias
            self.down_proj_bias = base.down_proj_bias

        # Copy DeepEP state from base (set by init_token_dispatcher, not __init__)
        self.n_routed_experts = getattr(base, "n_routed_experts", self.config.n_routed_experts)
        self.ep_size = getattr(base, "ep_size", 1)
        self.ep_rank = getattr(base, "ep_rank", 0)
        self.token_dispatcher = getattr(base, "token_dispatcher", None)
        self.use_mxfp8 = getattr(base, "use_mxfp8", False)

        self.dispatch_ids_per_expert = len(state.specs)
        self._slot_state = state
        self._layer_name = layer_name
        _add_slot_adapters(self, state)

    def init_lora_weights(self, init_method: str) -> None:
        """Initialize every slot: each expert's A by ``init_method`` at the maximum rank, B to zero.

        The checkpoint initializer calls this method by name once meta-device parameters are
        materialized; at that point no slot is claimed yet.

        Args:
            init_method: Initialization method of the A matrices, ``"xavier"`` or ``"kaiming"``.
        """
        _init_slot_adapters(self, init_method, len(self._slot_state.specs))

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        post_expert_output: PostExpertOutput | None = None,
        per_expert_output: PerExpertOutput | None = None,
    ) -> torch.Tensor:
        """Apply the routed experts and, to each token row, the expert adapters of the row's slot.

        Args:
            x: Tensor of shape [local_tokens, expert_dim]; its rows are the consecutive spans of the
                installed :class:`SlotRouting`.
            token_mask: Boolean tensor of shape [local_tokens], marking valid tokens.
            weights: Routing probabilities of shape [local_tokens, topk].
            indices: Global expert ids of shape [local_tokens, topk].
            post_expert_output: Optional transform from [routed_rows, expert_dim] to the same
                layout, applied after the down projection and before after-down router weighting.
            per_expert_output: Optional transform that differs per expert, applied at the same
                point with the row counts [local_experts] of the experts' groups.

        Returns:
            Tensor of shape [local_tokens, expert_dim] in ``x``'s dtype: for every token the
            weighted sum over its experts of the expert MLP with ``W + (alpha / rank) * A @ B`` of
            the token's slot in place of each projection ``W``.

        Raises:
            RuntimeError: If no routing is installed or a routed slot is not claimed.
            ValueError: If the routing's token total differs from ``local_tokens``.
        """
        routing, specs = self._slot_state.routing_for(self._layer_name, x.shape[0])
        num_slots = len(self._slot_state.specs)
        compute_dtype = x.dtype
        weight_after_down = self.config.apply_router_weight_after_down
        operands = _expert_operands(self, routing, specs, compute_dtype)

        # The dispatcher was built over num_slots ids per expert: rows come back grouped by
        # (expert, slot) ascending, with one count per group.
        rows, virtual_counts, permuted_probs = self._dispatch_tokens(
            x, token_mask, weights, _virtual_expert_ids(indices, self._slot_state.row_slots(indices.device), num_slots)
        )
        counts = virtual_counts.to(device=rows.device, non_blocking=True).view(-1, num_slots)
        expert_counts = counts.sum(dim=1)

        if self._has_dispatched_rows(rows, virtual_counts):
            output = _grouped_expert_mlp(
                rows, counts, permuted_probs, operands, self.expert_activation, weight_after_down
            )
        else:
            # No row reached this rank's experts. As in single LoRA, keep the dispatch backward edge
            # (its backward takes part in expert-parallel communication) and the routed slots.
            gate_up = torch.matmul(rows, operands.gate_and_up_projs[0]) + torch.matmul(
                torch.matmul(rows, operands.lora_gate_and_up_A[0]), operands.lora_gate_and_up_B[0]
            )
            hidden = self.expert_activation(
                gate_up, torch.ones_like(permuted_probs) if weight_after_down else permuted_probs
            )
            output = torch.matmul(hidden, operands.down_projs[0]) + torch.matmul(
                torch.matmul(hidden * 0, operands.lora_down_A[0]), operands.lora_down_B[0]
            )

        if post_expert_output is not None:
            output = post_expert_output(output)
        if per_expert_output is not None:
            output = _apply_per_expert_output(per_expert_output, output, expert_counts)
        if weight_after_down:
            output = _apply_router_weight_fp32(output, permuted_probs, compute_dtype)
        if self.token_dispatcher is None:
            raise RuntimeError("token_dispatcher is not initialized. Call init_token_dispatcher first.")
        return self.token_dispatcher.token_unpermutation(output)


def supported_multi_lora_experts(name: str, module: nn.Module) -> GroupedExperts | GroupedExpertsDeepEP:
    """Return an MoE expert module that multi-LoRA can adapt, or reject it.

    Args:
        name: Module path of ``module`` in the model, used in error messages.
        module: A matched MoE expert module.

    Returns:
        ``module``: exactly a ``GroupedExperts``, adapted by :class:`MultiLoRAGroupedExperts`, or
        exactly a ``GroupedExpertsDeepEP``, adapted by :class:`MultiLoRAGroupedExpertsDeepEP`.

    Raises:
        NotImplementedError: If the module is not exactly a ``GroupedExperts`` on its grouped-GEMM
            path or a ``GroupedExpertsDeepEP`` with the HybridEP dispatcher, or if it uses a
            setting whose meaning depends on the number or layout of the dispatched expert ids
            and that multi-LoRA does not cover.
    """
    described = f"{name!r} ({type(module).__name__})"
    if type(module) is GroupedExperts:
        if not module.use_torch_mm or module.use_mxfp8:
            raise NotImplementedError(
                f"Multi-LoRA adapts torch-dispatcher experts only on the grouped-GEMM path, but {described} uses "
                "another expert backend; set `backend.experts: torch_mm`."
            )
        return module
    if type(module) is not GroupedExpertsDeepEP:
        raise NotImplementedError(
            f"Multi-LoRA adapts only GroupedExperts (`backend.dispatcher: torch`) and GroupedExpertsDeepEP "
            f"(`backend.dispatcher: hybridep`) expert modules with `backend.experts: torch_mm`, but the configured "
            f"selectors match {described}. Transformer Engine, Mixture-of-Kittens, MXFP4, NVFP4 and already "
            "adapted experts are not supported; exclude the module or change the backend."
        )
    if module.dispatcher_backend != "hybridep":
        raise NotImplementedError(
            f"Multi-LoRA supports the hybridep and torch dispatchers, but {described} uses "
            f"`backend.dispatcher: {module.dispatcher_backend}`."
        )
    if module.token_dispatcher is not None:
        raise NotImplementedError(
            f"Multi-LoRA must be installed before expert parallelism is applied, but {described} already has a "
            "token dispatcher, which was built without the slots."
        )
    unsupported = {
        "experts: torch_mm_mxfp8": module.use_mxfp8,
        "dispatcher_hybridep_compact_routing": module.dispatcher_hybridep_compact_routing,
        "dispatcher_capacity_factor": module.dispatcher_capacity_factor is not None,
        "dispatcher_equal_token_counts": module.dispatcher_equal_token_counts,
        "benchmark_static_routing": module.static_routing,
        f"dispatcher_recompute_cache: {module.dispatcher_recompute_cache}": module.dispatcher_recompute_cache != "none",
        "dispatcher_async_dispatch": module.dispatcher_async_dispatch,
    }
    active = [setting for setting, is_active in unsupported.items() if is_active]
    if active:
        raise NotImplementedError(
            f"Multi-LoRA dispatches on `num_slots` ids per expert and has not been validated with the backend "
            f"setting(s) {', '.join(active)} of {described}; turn them off."
        )
    return module
