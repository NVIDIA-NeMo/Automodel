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

"""Multi-LoRA: several independent LoRA adapters ("slots") on one frozen base model.

One batch mixes tokens of several adapters. Every adapted linear or MoE expert module runs its
base projection once for the whole batch and adds, to each token row, the update of that row's
slot only. Adapters
never interact, so training them together equals training each one alone.

:class:`MultiLoRAConfig` installs the layers and returns the :class:`AdapterSlots` handle, which
claims, routes, saves, loads and releases slots.
"""

import math
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Replicate

from nemo_automodel.components._peft.lora_experts import _init_stacked_lora_A, _pad_lora_rank_for_grouped_mm
from nemo_automodel.components._peft.module_matcher import ModuleMatcher, _is_linear_module
from nemo_automodel.components._peft.multi_lora_experts import (
    EXPERT_ADAPTER_NAMES,
    MultiLoRAGroupedExperts,
    MultiLoRAGroupedExpertsDeepEP,
    supported_multi_lora_experts,
)
from nemo_automodel.components._peft.multi_lora_state import SlotRouting, SlotSpec, SlotTable
from nemo_automodel.components.moe.layers import GroupedExperts, GroupedExpertsDeepEP, GroupedExpertsTE
from nemo_automodel.components.moe.mok_experts import GroupedExpertsMoK
from nemo_automodel.shared.parameter_names import canonical_parameter_fqn

_EXPERT_TYPES = (GroupedExperts, GroupedExpertsDeepEP, GroupedExpertsTE, GroupedExpertsMoK)


def _init_lora_A_(weight: torch.Tensor, init_method: str, seeded_rng: torch.Generator | None = None) -> None:
    """Draw a LoRA A matrix in place from the distributions single LoRA uses.

    Args:
        weight: Tensor of shape [rank, in_features], overwritten in place. It may be a DTensor;
            the fans come from its global shape.
        init_method: ``"xavier"`` draws Xavier normal; any other value draws Kaiming uniform with
            ``a = sqrt(5)``.
        seeded_rng: Random number generator built from a seed, shared by all tensors of one ``init_slot``
            call so every tensor gets different numbers; ``None`` uses the global generator.
    """
    if init_method == "xavier":
        nn.init.xavier_normal_(weight, generator=seeded_rng)
    else:
        nn.init.kaiming_uniform_(weight, a=math.sqrt(5), generator=seeded_rng)


def _copy_full_tensor_(param: nn.Parameter, value: torch.Tensor) -> None:
    """Overwrite a parameter with a value given in its global layout.

    Args:
        param: Parameter of arbitrary shape, mutated in place. Of a DTensor (an FSDP2 shard) only
            this rank's local shard is written, without communication.
        value: Tensor with the parameter's global shape, on any device and in any floating dtype;
            it is cast to the parameter's device and dtype.
    """
    with torch.no_grad():
        if isinstance(param, DTensor):
            local = param.to_local()
            replicated = DTensor.from_local(
                value.to(device=local.device, dtype=local.dtype),
                device_mesh=param.device_mesh,
                placements=[Replicate()] * param.device_mesh.ndim,
            )
            local.copy_(replicated.redistribute(placements=param.placements).to_local())
        else:
            param.copy_(value)


def _pad_rank(value: torch.Tensor, rank_dim: int, max_rank: int) -> torch.Tensor:
    """Zero-pad an adapter tensor on its rank axis to the maximum rank.

    Args:
        value: Tensor of arbitrary shape whose axis ``rank_dim`` holds an adapter's rank.
        rank_dim: Index of the rank axis.
        max_rank: Size of the rank axis in the result, at least its size in ``value``.

    Returns:
        A new tensor with ``value``'s shape except ``max_rank`` on axis ``rank_dim``; the added
        entries are zero.
    """
    padding = (0, 0) * (value.ndim - 1 - rank_dim) + (0, max_rank - value.shape[rank_dim])
    return F.pad(value, padding)


@dataclass(frozen=True)
class _SlotTensor:
    """One adapter tensor of a slot on one adapted layer.

    Attributes:
        key: Single-LoRA state-dict key of the tensor, without a slot index.
        param: The slot's parameter, allocated at the maximum rank. A linear's A is
            [max_rank, in_features] and its B [out_features, max_rank]; an expert module's A is
            [experts, in_features, max_rank] and its B [experts, max_rank, out_features]. Under
            FSDP2 or expert parallelism it is a DTensor with that global shape.
        rank_dim: Index of the axis that holds the rank.
        is_lora_A: Whether the tensor is an A matrix (drawn at initialization) or a B matrix (zero).
    """

    key: str
    param: nn.Parameter
    rank_dim: int
    is_lora_A: bool


def _adapter_key_prefix(module_path: str) -> str:
    """Return the state-dict key prefix of the adapter on the module at ``module_path``.

    Activation-checkpoint and ``torch.compile`` wrapper components are dropped, as the single-LoRA
    adapter checkpoint drops them, so keys do not depend on how the model is wrapped.
    """
    path = canonical_parameter_fqn(f"{module_path}.").replace("_orig_mod.", "")
    return "" if path == "." else path


class MultiLoRALinear(nn.Linear):
    """Linear layer with one LoRA adapter per slot on a frozen base projection.

    The layer is built from an existing ``nn.Linear`` and shares its ``weight`` and ``bias``
    parameter objects, so the base parameters keep their names when :meth:`MultiLoRAConfig.build`
    puts the layer in the linear's place. Slot ``s`` owns ``lora_A.<s>.weight`` of shape
    [max_rank, in_features] and ``lora_B.<s>.weight`` of shape [out_features, max_rank], in the
    base weight's dtype. A slot claimed with a smaller rank keeps the rows ``>= rank`` of A and
    the columns ``>= rank`` of B at zero.
    """

    lora_A: nn.ModuleList
    lora_B: nn.ModuleList
    _slot_state: SlotTable
    _layer_name: str

    def __init__(self, base: nn.Linear, layer_name: str, state: SlotTable) -> None:
        """Share ``base``'s parameters, freeze them and add one initialized adapter per slot.

        Args:
            base: Linear to adapt. Its ``weight`` of shape [out_features, in_features] and its
                ``bias`` of shape [out_features], or ``None``, are shared, not copied; they may
                be on the meta device.
            layer_name: Module path of ``base`` in the model, used in error messages.
            state: The model's slot table.
        """
        # base's parameters replace the ones created here, which allocate nothing on the meta device.
        with torch.device("meta"):
            super().__init__(base.in_features, base.out_features, bias=base.bias is not None)
        self.weight = base.weight
        self.bias = base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self._slot_state = state
        self._layer_name = layer_name
        device, dtype = self.weight.device, self.weight.dtype
        num_slots = len(state.specs)
        self.lora_A = nn.ModuleList(
            nn.Linear(self.in_features, state.max_rank, bias=False, device=device, dtype=dtype)
            for _ in range(num_slots)
        )
        self.lora_B = nn.ModuleList(
            nn.Linear(state.max_rank, self.out_features, bias=False, device=device, dtype=dtype)
            for _ in range(num_slots)
        )
        self.init_lora_weights(state.lora_A_init)

    def _slot_weights(self, slot: int) -> tuple[nn.Parameter, nn.Parameter]:
        """Return a slot's current parameters.

        Returns:
            ``(A, B)`` of shape [max_rank, in_features] and [out_features, max_rank]. Under FSDP2
            they are DTensors sharded on dim 0 while the model is sharded, and plain tensors while
            it is unsharded for a forward.
        """
        return self.get_parameter(f"lora_A.{slot}.weight"), self.get_parameter(f"lora_B.{slot}.weight")

    def init_lora_weights(self, init_method: str) -> None:
        """Initialize every slot: A by ``init_method`` at the maximum rank, B to zero.

        Runs when the layer is constructed and again from the checkpoint initializer, which calls
        this method by name once meta-device parameters are materialized; at that point no slot
        is claimed yet.

        Args:
            init_method: Initialization method of the A matrices (``MultiLoRAConfig.lora_A_init``).
        """
        for slot in range(len(self._slot_state.specs)):
            lora_a, lora_b = self._slot_weights(slot)
            _init_lora_A_(lora_a, init_method)
            nn.init.zeros_(lora_b)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply the base projection and, to each routed span, that span's slot adapter.

        Args:
            input: Tensor of shape [..., in_features], with arbitrary leading dimensions. Flattened
                row-major to [tokens, in_features], its rows are the consecutive spans of the
                installed :class:`SlotRouting`. DTensor inputs (tensor parallelism) are not
                supported.

        Returns:
            Tensor of shape [..., out_features] with the input's leading dimensions: the base
            projection plus, for each row, ``B(A(row) * alpha / rank)`` of the row's slot.

        Raises:
            NotImplementedError: If ``input`` is a DTensor.
            RuntimeError: If no routing is installed or a routed slot is not claimed.
            ValueError: If the routing's token total differs from the number of token rows.
        """
        if isinstance(input, DTensor):
            raise NotImplementedError(
                f"Multi-LoRA layer {self._layer_name!r} received a DTensor input; tensor parallelism is not "
                "supported with multi-LoRA."
            )
        base = F.linear(input, self.weight, self.bias)
        rows = input.reshape(-1, self.in_features)
        routing, specs = self._slot_state.routing_for(self._layer_name, rows.shape[0])
        weights = [self._slot_weights(slot) for slot in routing.slots]
        scales = [spec.alpha / spec.rank for spec in specs]
        # torch._grouped_mm takes 16-, 32-bit and bfloat16 floats with row strides that are multiples of 16 bytes.
        alignment = max(1, 16 // rows.element_size())
        if rows.dtype == torch.float64 or self.in_features % alignment or self.out_features % alignment:
            updates = []
            start = 0
            for (lora_a, lora_b), scale, count in zip(weights, scales, routing.token_counts, strict=True):
                updates.append(F.linear(F.linear(rows[start : start + count], lora_a) * scale, lora_b))
                start += count
            return base + torch.cat(updates).reshape(base.shape)
        # One grouped GEMM per factor over the routed spans: the operation count of the layer does not
        # grow with the number of slots, and a span only meets its own slot's weights. The slot's scale is
        # folded into B, and the span offsets are the routing's, shared by all layers of the step.
        # [routed_slots, in_features, max_rank] and [routed_slots, max_rank, out_features]
        lora_a = torch.stack([lora_a for lora_a, _ in weights]).transpose(1, 2)
        lora_b = torch.stack([lora_b * scale for (_, lora_b), scale in zip(weights, scales, strict=True)]).transpose(
            1, 2
        )
        lora_a, lora_b = _pad_lora_rank_for_grouped_mm(lora_a.contiguous(), lora_b.contiguous())
        offs = self._slot_state.span_offsets(rows.device)
        hidden = torch._grouped_mm(rows, lora_a, offs=offs)
        return base + torch._grouped_mm(hidden, lora_b, offs=offs).reshape(base.shape)


class AdapterSlots:
    """Handle on the adapter slots of a multi-LoRA model.

    A slot covers the adapted linears and the adapted MoE expert modules alike. The handle holds
    no slot state of its own: it discovers the model's multi-LoRA layers and their shared slot
    table, so ``AdapterSlots(model)`` can be rebuilt by anyone holding the model. It works before
    the model is wrapped and after FSDP2 sharding and expert parallelism, where the slot
    parameters are DTensors: a linear's are sharded over the FSDP2 mesh, an expert module's on
    the expert axis over the expert-parallel mesh and, when the experts are an FSDP2 unit of
    their own, on axis 1 over that unit's mesh as well. A forward without a backward can leave
    FSDP2 parameters unsharded; the methods that reach slot parameters first return the model to
    its sharded parameters, the ones an optimizer trains. Every rank calls the same methods with
    the same arguments, in the same order; :meth:`slot_state_dict` gathers shards across ranks,
    the other methods touch this rank's shards only.
    """

    def __init__(self, model: nn.Module) -> None:
        """Discover the multi-LoRA layers of ``model``.

        Args:
            model: Model on which :meth:`MultiLoRAConfig.build` installed multi-LoRA.

        Raises:
            ValueError: If ``model`` has no multi-LoRA layer, or its layers do not share one slot table.
        """
        layers = {
            _adapter_key_prefix(name): module
            for name, module in model.named_modules()
            if isinstance(module, (MultiLoRALinear, MultiLoRAGroupedExperts, MultiLoRAGroupedExpertsDeepEP))
        }
        states = {id(layer._slot_state): layer._slot_state for layer in layers.values()}
        if not states:
            raise ValueError("The model has no multi-LoRA layers; install them with MultiLoRAConfig.build(model).")
        if len(states) > 1:
            raise ValueError(
                f"The model's multi-LoRA layers reference {len(states)} slot tables; all layers of a model must "
                "come from one MultiLoRAConfig.build call."
            )
        self._model = model
        self._layers = layers
        (self._state,) = states.values()

    @property
    def num_slots(self) -> int:
        """Number of adapter slots allocated on every adapted layer."""
        return len(self._state.specs)

    @property
    def max_rank(self) -> int:
        """Largest rank a slot can be claimed with."""
        return self._state.max_rank

    def slot_spec(self, slot: int) -> SlotSpec | None:
        """Return the rank and alpha of a claimed slot, or ``None`` for an unclaimed one."""
        self._check_slot_index(slot)
        return self._state.specs[slot]

    def init_slot(self, slot: int, *, rank: int, alpha: float, seed: int | None = None) -> None:
        """Claim an unclaimed slot for a new adapter of the given rank and alpha.

        On every layer the slot's A is drawn as a rank-``rank`` single-LoRA A (the configured
        ``lora_A_init`` method on a [rank, in_features] matrix; on an expert module every expert's
        [in_features, rank] matrix is drawn on its own) and zero-padded on the rank axis to the
        maximum rank; its B is zeroed. With B zero, the padding of A and of B keeps a zero
        gradient, so it stays zero under Adam and weight decay.

        Args:
            slot: Index of the slot to claim.
            rank: LoRA rank of the adapter, ``0 < rank <= max_rank``.
            alpha: LoRA alpha of the adapter.
            seed: Seed of the A matrices. With a seed the weights depend only on the seed, the
                rank and the adapted layers' order and shapes, not on the device or on the FSDP2
                or expert-parallel layout: every rank draws the full tensors on the CPU and keeps
                its shard. ``None`` draws from the global CPU generator. Each rank then fills
                its own shard from its own draw; the entries are independent and identically
                distributed, so this is a valid initialization, but it is not reproducible.

        Raises:
            ValueError: If ``slot`` or ``rank`` is out of range, or the slot is already claimed.
        """
        self._check_slot_index(slot)
        if self._state.specs[slot] is not None:
            raise ValueError(f"Slot {slot} is already claimed; release it with clear_slot({slot}) first.")
        if not 0 < rank <= self.max_rank:
            raise ValueError(f"Slot rank must satisfy 0 < rank <= max_rank={self.max_rank}, got {rank}.")
        self._reshard()
        seeded_rng = None if seed is None else torch.Generator().manual_seed(seed)
        for tensor in self._slot_tensors(slot):
            if not tensor.is_lora_A:
                nn.init.zeros_(tensor.param)
                continue
            shape = list(tensor.param.shape)
            shape[tensor.rank_dim] = rank
            drawn = torch.empty(shape)
            if drawn.ndim == 3:
                _init_stacked_lora_A(drawn, self._state.lora_A_init, seeded_rng)
            else:
                _init_lora_A_(drawn, self._state.lora_A_init, seeded_rng)
            _copy_full_tensor_(tensor.param, _pad_rank(drawn, tensor.rank_dim, self.max_rank))
        self._state.specs[slot] = SlotSpec(rank=rank, alpha=float(alpha))

    def clear_slot(self, slot: int) -> None:
        """Release a slot: mark it unclaimed, zero its weights and drop their gradients."""
        self._check_slot_index(slot)
        self._state.specs[slot] = None
        for param in self.slot_parameters(slot):
            nn.init.zeros_(param)
            param.grad = None

    def slot_parameters(self, slot: int) -> list[nn.Parameter]:
        """Return a slot's parameters, for example to build that slot's optimizer.

        Returns:
            For each adapted layer in module order, the slot's tensors at the maximum rank: a
            linear's A of shape [max_rank, in_features] and B of shape [out_features, max_rank];
            an expert module's gate/up A of shape [experts, expert_dim, max_rank], gate/up B of
            shape [experts, max_rank, up_dim], down A of shape [experts, inter_dim, max_rank]
            and down B of shape [experts, max_rank, expert_dim]. These are the model's current
            parameter objects: FSDP2 and expert parallelism replace them when they wrap the
            model, so collect them afterwards.
        """
        return [tensor.param for tensor in self._slot_tensors(slot)]

    def _slot_tensors(self, slot: int) -> list[_SlotTensor]:
        """Return a slot's adapter tensors on every adapted layer, in module order."""
        self._check_slot_index(slot)
        self._reshard()
        tensors = []
        for prefix, layer in self._layers.items():
            if isinstance(layer, MultiLoRALinear):
                lora_a, lora_b = layer._slot_weights(slot)
                tensors.append(_SlotTensor(f"{prefix}lora_A.weight", lora_a, rank_dim=0, is_lora_A=True))
                tensors.append(_SlotTensor(f"{prefix}lora_B.weight", lora_b, rank_dim=1, is_lora_A=False))
                continue
            for name in EXPERT_ADAPTER_NAMES:
                is_lora_a = name.endswith("_A")
                param = layer.get_parameter(f"{name}_slot{slot}")
                tensors.append(
                    _SlotTensor(f"{prefix}{name}", param, rank_dim=2 if is_lora_a else 1, is_lora_A=is_lora_a)
                )
        return tensors

    @contextmanager
    def route(self, routing: SlotRouting) -> Generator[None, None, None]:
        """Install the routing of one batch for the forward and backward run inside the context.

        Run the backward pass inside the context too, so activation-checkpoint recomputation sees
        the same routing. The context does not nest.

        Args:
            routing: Spans of this rank's token rows and the slot each uses.

        Yields:
            None. The routing is removed on exit, including on error.

        Raises:
            ValueError: If the routing lists no slot, a slot index is out of range or repeated, a
                token count is negative, the two tuples differ in length, or a slot is not claimed.
            RuntimeError: If a routing is already installed.
        """
        if not routing.slots or len(routing.slots) != len(routing.token_counts):
            raise ValueError(
                f"A routing needs at least one slot and one token count per slot, got slots={routing.slots} and "
                f"token_counts={routing.token_counts}."
            )
        if len(set(routing.slots)) != len(routing.slots):
            raise ValueError(f"Routed slots must be distinct, got slots={routing.slots}.")
        if min(routing.token_counts) < 0:
            raise ValueError(f"Token counts must be non-negative, got token_counts={routing.token_counts}.")
        for slot in routing.slots:
            self._check_slot_index(slot)
            if self._state.specs[slot] is None:
                raise ValueError(f"Routed slot {slot} is not claimed; claim it with init_slot({slot}, ...) first.")
        if self._state.routing is not None:
            raise RuntimeError("A slot routing is already installed; AdapterSlots.route does not nest.")
        self._state.routing = routing
        try:
            yield
        finally:
            self._state.remove_routing()

    @torch.no_grad()
    def slot_state_dict(self, slot: int) -> dict[str, torch.Tensor]:
        """Return one claimed slot's adapter in the single-LoRA native naming.

        Sharded parameters are gathered one at a time over their mesh, so every rank must call
        this method and every rank receives the whole adapter, with all experts whatever the
        expert-parallel layout. Each rank therefore holds one CPU copy of the adapter at its
        claimed rank; a caller that writes a file keeps one rank's copy.

        Returns:
            CPU copies in the parameters' dtype, keyed without a slot index and sliced to the
            slot's claimed rank. For every adapted linear: ``<module>.lora_A.weight`` of shape
            [rank, in_features] and ``<module>.lora_B.weight`` of shape [out_features, rank].
            For every adapted expert module: ``<module>.lora_gate_and_up_A`` of shape
            [experts, expert_dim, rank], ``<module>.lora_gate_and_up_B`` of shape
            [experts, rank, up_dim], ``<module>.lora_down_A`` of shape [experts, inter_dim, rank]
            and ``<module>.lora_down_B`` of shape [experts, rank, expert_dim]. They do not alias
            the parameters.

        Raises:
            ValueError: If the slot is out of range or not claimed.
        """
        rank = self._claimed_spec(slot).rank
        state_dict: dict[str, torch.Tensor] = {}
        for tensor in self._slot_tensors(slot):
            full = tensor.param.full_tensor() if isinstance(tensor.param, DTensor) else tensor.param
            state_dict[tensor.key] = full.narrow(tensor.rank_dim, 0, rank).to("cpu", copy=True)
        return state_dict

    def single_lora_module(self, slot: int) -> nn.Module:
        """Return one claimed slot's adapter as the trainable parameters of a single-LoRA model.

        The checkpoint code that saves a single-LoRA model finds its adapter by walking the
        model's trainable parameters and LoRA modules. This module gives it exactly those of one
        slot, under the names a single-LoRA model has, so the slot is written as a standard
        adapter. Every rank must call this method (see :meth:`slot_state_dict`).

        Returns:
            A module tree that mirrors the model's module paths down to the adapted layers and
            holds only the :meth:`slot_state_dict` tensors, as CPU parameters at the slot's claimed
            rank: ``<module>.lora_A.weight`` and ``<module>.lora_B.weight`` of an adapted linear,
            the four ``<module>.lora_*`` tensors of an adapted expert module. It carries the
            model's ``config`` and ``state_dict_adapter`` when the model has them. It has no
            forward.

        Raises:
            ValueError: If the slot is out of range or not claimed.
        """
        root = nn.Module()
        for key, value in self.slot_state_dict(slot).items():
            *path, name = key.split(".")
            parent = root
            for part in path:
                if part not in parent._modules:
                    parent.add_module(part, nn.Module())
                parent = parent.get_submodule(part)
            parent.register_parameter(name, nn.Parameter(value))
        for attribute in ("config", "state_dict_adapter"):
            if hasattr(self._model, attribute):
                setattr(root, attribute, getattr(self._model, attribute))
        return root

    def load_slot_state_dict(self, slot: int, state_dict: Mapping[str, torch.Tensor]) -> None:
        """Load a :meth:`slot_state_dict` adapter into a claimed slot of the same rank.

        The tensors are zero-padded to the maximum rank. Nothing is written unless every tensor
        is valid. An adapter saved from one slot loads into any other slot.

        Args:
            slot: Index of a slot claimed with the stored rank.
            state_dict: Tensors with the keys and shapes :meth:`slot_state_dict` returns, for
                exactly the adapted modules: a linear's A [rank, in_features] and B
                [out_features, rank], an expert module's A [experts, in_features, rank] and B
                [experts, rank, out_features], each holding all experts. They may be on any
                device and in any floating dtype. The mapping is not modified.

        Raises:
            ValueError: If the slot is out of range or not claimed, keys are missing or
                unexpected, or a tensor's shape does not match the slot's claimed rank.
        """
        rank = self._claimed_spec(slot).rank
        expected = {tensor.key: tensor for tensor in self._slot_tensors(slot)}
        missing = sorted(expected.keys() - state_dict.keys())
        unexpected = sorted(state_dict.keys() - expected.keys())
        if missing or unexpected:
            raise ValueError(
                f"Adapter state dict does not match the model's adapted modules: missing keys {missing}, "
                f"unexpected keys {unexpected}."
            )
        for key, tensor in expected.items():
            shape = list(tensor.param.shape)
            shape[tensor.rank_dim] = rank
            if list(state_dict[key].shape) != shape:
                raise ValueError(
                    f"{key} has shape {tuple(state_dict[key].shape)}, expected {tuple(shape)} for slot {slot} claimed "
                    f"with rank {rank}; claim the slot with the stored adapter's rank."
                )
        for key, tensor in expected.items():
            _copy_full_tensor_(tensor.param, _pad_rank(state_dict[key], tensor.rank_dim, self.max_rank))

    def _reshard(self) -> None:
        """Return the model's FSDP2 units to their sharded parameters, without communication.

        FSDP2 drops the unsharded copies at the next reshard and an optimizer never holds them, so
        a slot read or written through them would not be the trained one.
        """
        for module in self._model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()

    def _check_slot_index(self, slot: int) -> None:
        if not 0 <= slot < self.num_slots:
            raise ValueError(f"Slot index must satisfy 0 <= slot < num_slots={self.num_slots}, got {slot}.")

    def _claimed_spec(self, slot: int) -> SlotSpec:
        spec = self.slot_spec(slot)
        if spec is None:
            raise ValueError(f"Slot {slot} is not claimed; claim it with init_slot({slot}, ...) first.")
        return spec


@dataclass
class MultiLoRAConfig:
    """Settings of a multi-LoRA model: ``num_slots`` adapters of rank at most ``max_rank``.

    Every slot is allocated with ``max_rank`` and gets its own rank and alpha in
    :meth:`AdapterSlots.init_slot`. The three module selectors and ``lora_A_init`` mean what the
    ``PeftConfig`` fields of the same names mean for single LoRA.

    Attributes:
        target_modules: Names or wildcard patterns of the linears and MoE expert modules to
            adapt. With all three selectors unset, ``"*_proj"`` is selected.
        exclude_modules: Names or wildcard patterns of linears to leave out; every other linear
            is adapted. It cannot be combined with ``target_modules``.
        match_all_linear: Adapt every linear; it cannot be combined with the other selectors.
        max_rank: Rank every slot is allocated with, the largest rank a slot can be claimed with.
        lora_A_init: Initialization method of the A matrices: ``"xavier"`` draws Xavier normal and
            ``"kaiming"`` Kaiming uniform. Linears treat any other value as ``"kaiming"``; expert
            modules reject it.
        num_slots: Number of adapter slots allocated on every adapted module.
    """

    target_modules: list[str] | str | None = field(default_factory=list)
    exclude_modules: list[str] | str | None = field(default_factory=list)
    match_all_linear: bool = False
    max_rank: int = 8
    lora_A_init: str = "xavier"
    num_slots: int = 2

    def __post_init__(self) -> None:
        """Reject slot counts and ranks below one."""
        if self.num_slots < 1:
            raise ValueError(f"num_slots must be at least 1, got {self.num_slots}.")
        if self.max_rank < 1:
            raise ValueError(f"max_rank must be at least 1, got {self.max_rank}.")

    def build(self, model: nn.Module) -> AdapterSlots:
        """Put multi-LoRA on the selected linears and MoE expert modules of ``model``.

        Each selected ``nn.Linear`` is replaced by a :class:`MultiLoRALinear`, each selected
        ``GroupedExperts`` by a :class:`MultiLoRAGroupedExperts` and each selected
        ``GroupedExpertsDeepEP`` by a :class:`MultiLoRAGroupedExpertsDeepEP`. The replacement
        shares the module's base parameters and freezes them, and has ``num_slots`` unclaimed
        slots; freezing the rest of the model is the caller's trainability policy. Modules are
        selected as single LoRA selects them. Build before expert parallelism and FSDP2 are
        applied. The config is not modified, and a build that raises leaves the model unchanged.

        Args:
            model: Model whose selected modules are replaced; its parameters may be on the meta
                device.

        Returns:
            The handle on the model's slots; ``AdapterSlots(model)`` rebuilds it.

        Raises:
            NotImplementedError: If the selectors match a linear of any type other than
                ``nn.Linear`` itself (a subclass or a Transformer Engine linear), an expert module
                or expert backend setting that multi-LoRA does not support (see
                :func:`supported_multi_lora_experts`), or only some of the model's HybridEP expert
                modules.
            ValueError: If no module is selected, or the selected module is ``model`` itself.
        """
        matcher = ModuleMatcher(self.target_modules, self.exclude_modules, self.match_all_linear)
        linears: list[tuple[str, nn.Linear]] = []
        experts: list[tuple[str, GroupedExperts | GroupedExpertsDeepEP]] = []
        for name, module in model.named_modules():
            if not matcher.match(module, name):
                continue
            is_linear, is_experts = type(module) is nn.Linear, isinstance(module, _EXPERT_TYPES)
            if (is_linear or is_experts) and not name:
                raise ValueError(
                    "Multi-LoRA replaces modules inside the model and cannot adapt the model itself; pass the "
                    "module that contains it."
                )
            if is_experts:
                experts.append((name, supported_multi_lora_experts(name, module)))
            elif is_linear:
                linears.append((name, module))
            elif _is_linear_module(module):
                raise NotImplementedError(
                    f"Multi-LoRA adapts only modules of type torch.nn.Linear, but the configured selectors match "
                    f"{name!r} ({type(module).__module__}.{type(module).__qualname__}). Exclude it from the "
                    "selectors; if it is a Transformer Engine or other backend linear, set `backend.linear: torch` "
                    "instead."
                )
        if not linears and not experts:
            raise ValueError(
                "MultiLoRAConfig selected no linear or expert module; check target_modules, exclude_modules and "
                "match_all_linear."
            )
        if any(isinstance(module, GroupedExpertsDeepEP) for _, module in experts):
            selected = {name for name, _ in experts}
            left_out = [
                name
                for name, module in model.named_modules()
                if isinstance(module, GroupedExpertsDeepEP) and name not in selected
            ]
            if left_out:
                # HybridEP sizes process-wide buffers by the dispatched id count, which adapted layers scale by
                # num_slots; layers with and without the slots have not been validated together.
                raise NotImplementedError(
                    f"Multi-LoRA must adapt all HybridEP expert modules of a model or none, but the selectors leave "
                    f"out {left_out}."
                )
        state = SlotTable(max_rank=self.max_rank, lora_A_init=self.lora_A_init, specs=[None] * self.num_slots)
        for name, module in linears:
            model.set_submodule(name, MultiLoRALinear(module, name, state))
        for name, module in experts:
            if isinstance(module, GroupedExpertsDeepEP):
                model.set_submodule(name, MultiLoRAGroupedExpertsDeepEP(module, name, state))
            else:
                model.set_submodule(name, MultiLoRAGroupedExperts(module, name, state))
        return AdapterSlots(model)
