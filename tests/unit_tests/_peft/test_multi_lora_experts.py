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

"""Multi-LoRA expert layers against a per-token single-LoRA oracle written here in plain matrix math."""

from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.parallel import parallelize_module
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

from nemo_automodel.components._peft.multi_lora import AdapterSlots, MultiLoRAConfig, SlotRouting, SlotSpec
from nemo_automodel.components._peft.multi_lora_experts import MultiLoRAGroupedExperts, MultiLoRAGroupedExpertsDeepEP
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.moe import experts as moe_experts
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import GroupedExperts, GroupedExpertsDeepEP
from nemo_automodel.components.moe.parallelizer import ExpertParallel, router_save_checkpoint_policy

# torch._grouped_mm needs float32 matrix dimensions that are multiples of 4 (16-byte strides).
EXPERTS, TOPK, DIM, INTER = 4, 2, 8, 4
MAX_RANK, NUM_SLOTS = 4, 4
TOKENS = 12
SPECS = (SlotSpec(rank=4, alpha=8.0), SlotSpec(rank=2, alpha=3.0), SlotSpec(rank=1, alpha=5.0))
# Single-LoRA expert state-dict keys in the order AdapterSlots.slot_parameters lists the parameters, with the
# shape at a rank and the axis that holds the rank.
ADAPTER_SHAPES = {
    "experts.lora_gate_and_up_A": (lambda rank: (EXPERTS, DIM, rank), 2),
    "experts.lora_gate_and_up_B": (lambda rank: (EXPERTS, rank, 2 * INTER), 1),
    "experts.lora_down_A": (lambda rank: (EXPERTS, INTER, rank), 2),
    "experts.lora_down_B": (lambda rank: (EXPERTS, rank, DIM), 1),
}
MOE_CONFIG = MoEConfig(
    n_routed_experts=EXPERTS,
    n_shared_experts=0,
    n_activated_experts=TOPK,
    n_expert_groups=1,
    n_limited_groups=1,
    train_gate=True,
    gate_bias_update_factor=0.0,
    aux_loss_coeff=0.0,
    score_func="softmax",
    route_scale=1.0,
    dim=DIM,
    inter_dim=INTER,
    moe_inter_dim=INTER,
    norm_topk_prob=False,
    expert_bias=True,
    expert_activation="swiglu",
    dtype=torch.float32,
)
# torch._grouped_mm has no float64 kernel: the layers run in float32 and the oracle in float64.
TOLERANCE = {"rtol": 1e-4, "atol": 1e-4}
TORCH_BACKEND = BackendConfig(linear="torch", attn="sdpa", rms_norm="torch", experts="torch_mm", dispatcher="torch")
HYBRIDEP_BACKEND = BackendConfig(
    linear="torch", attn="sdpa", rms_norm="torch", experts="torch_mm", dispatcher="hybridep"
)


class ContractDispatcher:
    """Stand-in for ``MoEFlexTokenDispatcher`` on one rank, built with its constructor arguments.

    It implements the contract measured on the real HybridEP dispatcher: rows come back grouped by
    ascending dispatched id, with one row count per id the dispatcher was built over.
    """

    def __init__(self, num_local_experts, local_expert_indices, config, ep_group, hidden_dim, max_num_local_experts):
        self.num_ids = num_local_experts
        self.built_with = (num_local_experts, local_expert_indices, config.num_moe_experts, max_num_local_experts)

    def token_permutation2(self, hidden_states, num_local_tokens, token_probs, token_indices):
        """Dispatch rows to the ids they are routed to.

        Args:
            hidden_states: Tensor of shape [tokens, hidden].
            num_local_tokens: Number of token rows.
            token_probs: Tensor of shape [tokens, topk].
            token_indices: Integer tensor of shape [tokens, topk] with dispatched ids; negative entries are skipped.

        Returns:
            Rows [routed_rows, hidden] grouped by ascending id, row counts [num_ids] and probabilities [routed_rows].
        """
        token, choice = (token_indices >= 0).nonzero(as_tuple=True)
        ids = token_indices[token, choice]
        assert torch.all(ids < self.num_ids)
        order = ids.argsort(stable=True)
        self.tokens, self.num_tokens = token[order], num_local_tokens
        return (
            hidden_states[self.tokens],
            torch.bincount(ids, minlength=self.num_ids),
            token_probs[token, choice][order],
        )

    def token_unpermutation(self, hidden_states):
        """Args: hidden_states: Tensor of shape [routed_rows, hidden]. Returns: Tensor of shape [tokens, hidden]."""
        combined = hidden_states.new_zeros(self.num_tokens, hidden_states.shape[1])
        return combined.index_add(0, self.tokens, hidden_states)


class ExpertsOnly(nn.Module):
    """A model whose only adapted module is ``experts``."""

    def __init__(self, experts):
        super().__init__()
        self.experts = experts

    def forward(self, x, token_mask, weights, indices):
        """Args: x [tokens, DIM], token_mask [tokens], weights and indices [tokens, TOPK]. Returns: [tokens, DIM]."""
        return self.experts(x, token_mask, weights, indices)


@pytest.fixture
def cpu_mesh():
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


def _build(dispatcher, cpu_mesh=None, monkeypatch=None):
    """Build float32 experts whose first three slots hold random adapters of SPECS' ranks.

    Returns:
        The model, its handle, the frozen base tensors (``gate_and_up_projs`` [EXPERTS, DIM, 2 * INTER],
        ``down_projs`` [EXPERTS, INTER, DIM], ``gate_up_proj_bias`` [EXPERTS, 2 * INTER], ``down_proj_bias``
        [EXPERTS, DIM]) and per slot the loaded single-LoRA state dict with the shapes of ADAPTER_SHAPES.
    """
    torch.manual_seed(0)
    if dispatcher == "torch":
        experts = GroupedExperts(MOE_CONFIG, backend=TORCH_BACKEND)
    else:
        experts = GroupedExpertsDeepEP(MOE_CONFIG, backend=HYBRIDEP_BACKEND, dispatcher_backend="hybridep")
    with torch.no_grad():
        for param in experts.parameters():
            param.normal_(std=0.5)
    model = ExpertsOnly(experts)
    shared = dict(model.named_parameters())
    base = {name.removeprefix("experts."): param.detach().clone() for name, param in shared.items()}
    slots = MultiLoRAConfig(target_modules=["experts"], max_rank=MAX_RANK, num_slots=NUM_SLOTS).build(model)
    assert all(model.get_parameter(name) is param and not param.requires_grad for name, param in shared.items())
    if dispatcher == "hybridep":
        monkeypatch.setattr(moe_experts, "MoEFlexTokenDispatcher", ContractDispatcher)
        model.experts.init_token_dispatcher(ep_mesh=cpu_mesh, max_num_local_experts=EXPERTS)
        # The dispatcher is built over NUM_SLOTS ids per expert, and so is the largest per-rank count.
        ids = EXPERTS * NUM_SLOTS
        assert model.experts.token_dispatcher.built_with == (ids, list(range(ids)), ids, ids)
    adapters = []
    for slot, spec in enumerate(SPECS):
        adapter = {key: torch.randn(shape(spec.rank)) for key, (shape, _) in ADAPTER_SHAPES.items()}
        slots.init_slot(slot, rank=spec.rank, alpha=spec.alpha)
        slots.load_slot_state_dict(slot, adapter)
        adapters.append(adapter)
    slots.init_slot(3, rank=2, alpha=2.0)
    return model, slots, base, adapters


def _batch():
    """Return a routed batch with a padded token and an upstream gradient.

    Returns:
        ``x`` [TOKENS, DIM], ``token_mask`` [TOKENS] with one false entry, ``weights`` [TOKENS, TOPK],
        ``indices`` [TOKENS, TOPK] with distinct experts per token, and ``upstream`` [TOKENS, DIM].
    """
    x = torch.randn(TOKENS, DIM)
    token_mask = torch.ones(TOKENS, dtype=torch.bool)
    token_mask[4] = False
    scores = torch.rand(TOKENS, EXPERTS)
    weights, indices = scores.topk(TOPK, dim=-1)
    return x, token_mask, weights, indices, torch.randn(TOKENS, DIM)


def _oracle(batch, slot_of_token, base, adapters):
    """Compute the experts token by token, each with the single-LoRA weights of the token's slot.

    Args:
        batch: ``x`` [TOKENS, DIM], ``token_mask`` [TOKENS], ``weights`` and ``indices`` [TOKENS, TOPK].
        slot_of_token: Slot of every token row.
        base: Frozen base tensors as ``_build`` returns them.
        adapters: Per slot, the single-LoRA state dict with the shapes of ADAPTER_SHAPES.

    Returns:
        Float64 tensor of shape [TOKENS, DIM]: zero for a masked token, otherwise the sum over the token's experts
        of the expert MLP with ``W + (alpha / rank) * A @ B`` in place of each projection.
    """
    x, token_mask, weights, indices = batch
    x, weights = x.double(), weights.double()
    base = {key: value.double() for key, value in base.items()}
    rows = []
    for token in range(TOKENS):
        spec = SPECS[slot_of_token[token]]
        adapter = {key: value.double() for key, value in adapters[slot_of_token[token]].items()}
        scale = spec.alpha / spec.rank
        row = torch.zeros(DIM, dtype=torch.float64)
        for weight, expert in zip(weights[token], indices[token]) if token_mask[token] else ():
            gate_and_up = base["gate_and_up_projs"][expert] + scale * (
                adapter["experts.lora_gate_and_up_A"][expert] @ adapter["experts.lora_gate_and_up_B"][expert]
            )
            gate, up = (x[token] @ gate_and_up + base["gate_up_proj_bias"][expert]).chunk(2)
            hidden = F.silu(gate) * up * weight
            down = base["down_projs"][expert] + scale * (
                adapter["experts.lora_down_A"][expert] @ adapter["experts.lora_down_B"][expert]
            )
            row = row + hidden @ down + base["down_proj_bias"][expert] * weight
        rows.append(row)
    return torch.stack(rows)


@pytest.mark.parametrize("dispatcher", ["torch", "hybridep"])
def test_routed_expert_batch_matches_per_token_single_lora(dispatcher, cpu_mesh, monkeypatch):
    """The hybridep case covers the layer's use of the dispatcher contract, not the HybridEP kernel."""
    model, slots, base, adapters = _build(dispatcher, cpu_mesh, monkeypatch)
    expected_type = MultiLoRAGroupedExperts if dispatcher == "torch" else MultiLoRAGroupedExpertsDeepEP
    assert type(model.experts) is expected_type
    *batch, upstream = _batch()
    # Slot 1 is listed without tokens, slot 3 is claimed but not listed.
    routing = SlotRouting(slots=(2, 0, 1), token_counts=(5, 7, 0))
    slot_of_token = [2] * 5 + [0] * 7

    with slots.route(routing):
        out = model(*batch)
        out.backward(upstream)

    leaves = [{key: value.clone().requires_grad_() for key, value in adapter.items()} for adapter in adapters]
    expected = _oracle(batch, slot_of_token, base, leaves)
    expected.backward(upstream.double())
    torch.testing.assert_close(out.detach().double(), expected.detach(), **TOLERANCE)
    for slot in (2, 0):
        rank = SPECS[slot].rank
        for (key, (_, rank_dim)), param in zip(ADAPTER_SHAPES.items(), slots.slot_parameters(slot), strict=True):
            grad = param.grad.narrow(rank_dim, 0, rank)
            torch.testing.assert_close(grad, leaves[slot][key].grad, check_dtype=False, **TOLERANCE)
            assert torch.count_nonzero(leaves[slot][key].grad) > 0, (slot, key)
            assert torch.count_nonzero(param.grad.narrow(rank_dim, rank, MAX_RANK - rank)) == 0, (slot, key)
    for param in slots.slot_parameters(1):
        assert param.grad is not None and param.grad.shape == param.shape
        assert torch.count_nonzero(param.grad) == 0
    assert all(param.grad is None for param in slots.slot_parameters(3))


@pytest.mark.parametrize("dispatcher", ["torch", "hybridep"])
def test_rank_without_routed_rows_keeps_listed_slots_in_the_graph(dispatcher, cpu_mesh, monkeypatch):
    model, slots, _, _ = _build(dispatcher, cpu_mesh, monkeypatch)
    x, token_mask, weights, indices, upstream = _batch()

    with slots.route(SlotRouting(slots=(0, 1), token_counts=(TOKENS, 0))):
        out = model(x.requires_grad_(), torch.zeros_like(token_mask), weights, indices)
        out.backward(upstream)

    assert torch.count_nonzero(out) == 0
    assert x.grad is not None
    for slot in (0, 1):
        assert all(
            param.grad is not None and torch.count_nonzero(param.grad) == 0 for param in slots.slot_parameters(slot)
        )
    assert all(param.grad is None for param in slots.slot_parameters(2))


def test_rank_without_routed_rows_recomputes_under_router_save_checkpointing():
    """The router-save policy knows the router by its weight shape [hidden, experts]; adapter A is [hidden, max rank]."""
    model, slots, _, _ = _build("torch")
    x, token_mask, weights, indices, upstream = _batch()
    policy = router_save_checkpoint_policy(hidden_size=DIM, num_experts=MAX_RANK)

    with slots.route(SlotRouting(slots=(0, 1), token_counts=(TOKENS, 0))):
        out = checkpoint(
            model,
            x.requires_grad_(),
            torch.zeros_like(token_mask),
            weights,
            indices,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(policy),
        )
        out.backward(upstream)

    assert torch.count_nonzero(out) == 0
    for slot in (0, 1):
        assert all(
            param.grad is not None and torch.count_nonzero(param.grad) == 0 for param in slots.slot_parameters(slot)
        )


def test_expert_adapter_moves_between_slots_and_survives_expert_parallel_sharding(cpu_mesh):
    model, slots, base, adapters = _build("torch")
    *batch, _ = _batch()
    expected = _oracle(batch, [1] * TOKENS, base, adapters).float()

    saved = slots.slot_state_dict(1)
    # Slot 1 has rank 2 of MAX_RANK 4: the saved tensors hold all experts at the claimed rank.
    assert {key: tuple(value.shape) for key, value in saved.items()} == {
        key: shape(SPECS[1].rank) for key, (shape, _) in ADAPTER_SHAPES.items()
    }
    for key, value in saved.items():
        torch.testing.assert_close(value, adapters[1][key])
    slots.clear_slot(3)
    slots.init_slot(3, rank=SPECS[1].rank, alpha=SPECS[1].alpha, seed=7)
    seeded = slots.slot_state_dict(3)
    assert all(
        torch.count_nonzero(value) == (value.numel() if key.endswith("_A") else 0) for key, value in seeded.items()
    )
    # Each expert's A is its own [in_features, rank] single-LoRA matrix: Xavier normal with that matrix's fans.
    gate_and_up_a = seeded["experts.lora_gate_and_up_A"]
    assert gate_and_up_a.std().item() == pytest.approx((2 / (DIM + SPECS[1].rank)) ** 0.5, rel=0.2)

    # Expert parallelism turns every direct parameter of the experts into a DTensor sharded on the expert axis.
    parallelize_module(model.experts, cpu_mesh, ExpertParallel())
    slots = AdapterSlots(model)
    assert all(isinstance(param, DTensor) for param in slots.slot_parameters(3))
    for key, value in slots.slot_state_dict(1).items():
        torch.testing.assert_close(value, saved[key])
    slots.clear_slot(3)
    slots.init_slot(3, rank=SPECS[1].rank, alpha=SPECS[1].alpha, seed=7)
    for key, value in slots.slot_state_dict(3).items():
        torch.testing.assert_close(value, seeded[key])

    slots.load_slot_state_dict(3, saved)
    for (_, rank_dim), param in zip(ADAPTER_SHAPES.values(), slots.slot_parameters(3), strict=True):
        padding = param.to_local().narrow(rank_dim, SPECS[1].rank, MAX_RANK - SPECS[1].rank)
        assert torch.count_nonzero(padding) == 0
    for slot in (1, 3):
        with torch.no_grad(), slots.route(SlotRouting(slots=(slot,), token_counts=(TOKENS,))):
            torch.testing.assert_close(model(*batch), expected, **TOLERANCE)

    wrong_axis = {key: value.transpose(1, 2) for key, value in saved.items()}
    with pytest.raises(ValueError, match="experts.lora_gate_and_up_A has shape .* slot 3 claimed with rank 2"):
        slots.load_slot_state_dict(3, wrong_axis)


class OtherExperts(GroupedExperts):
    """Stands for any expert type other than the two supported ones, such as an MXFP4 or single-LoRA subclass."""


def _deepep_experts(**backend_overrides):
    backend = BackendConfig(**{"experts": "torch_mm", "dispatcher": "hybridep", **backend_overrides})
    # Capacity mode itself rejects expert bias.
    config = replace(MOE_CONFIG, expert_bias=False)
    return GroupedExpertsDeepEP(config, backend=backend, dispatcher_backend=backend.dispatcher)


@pytest.mark.parametrize(
    ("make_experts", "message"),
    [
        (
            lambda: GroupedExperts(MOE_CONFIG, backend=replace(TORCH_BACKEND, experts="torch")),
            "backend.experts: torch_mm",
        ),
        (lambda: OtherExperts(MOE_CONFIG, backend=TORCH_BACKEND), r"'experts' \(OtherExperts\)"),
        (lambda: _deepep_experts(dispatcher="deepep"), "backend.dispatcher: deepep"),
        (lambda: _deepep_experts(dispatcher_hybridep_compact_routing=True), "dispatcher_hybridep_compact_routing"),
        (lambda: _deepep_experts(dispatcher_capacity_factor=1.5), "dispatcher_capacity_factor"),
        (lambda: _deepep_experts(dispatcher_recompute_cache="combine"), "dispatcher_recompute_cache: combine"),
    ],
    ids=["loop-path", "other-expert-type", "deepep-dispatcher", "compact-routing", "capacity-mode", "recompute-cache"],
)
def test_build_rejects_unsupported_expert_modules(make_experts, message):
    model = ExpertsOnly(make_experts())
    original = model.experts

    with pytest.raises(NotImplementedError, match=message):
        MultiLoRAConfig(target_modules=["experts"], max_rank=MAX_RANK).build(model)
    assert model.experts is original and original.gate_and_up_projs.requires_grad
    assert not any("lora_" in name for name, _ in model.named_parameters())


def test_build_rejects_adapting_only_some_hybridep_expert_modules():
    model = nn.ModuleDict({"first": ExpertsOnly(_deepep_experts()), "second": ExpertsOnly(_deepep_experts())})

    with pytest.raises(NotImplementedError, match=r"all HybridEP expert modules .* leave out \['second.experts'\]"):
        MultiLoRAConfig(target_modules=["first.experts"], max_rank=MAX_RANK).build(model)
    assert not any("lora_" in name for name, _ in model.named_parameters())
