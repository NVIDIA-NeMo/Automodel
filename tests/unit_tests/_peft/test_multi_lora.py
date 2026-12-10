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

"""Multi-LoRA against single-LoRA matrix math written here: routed forward and backward, slot state and errors."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from nemo_automodel._transformers.infrastructure import _apply_peft_and_lower_precision, apply_model_infrastructure
from nemo_automodel.components._peft import module_matcher
from nemo_automodel.components._peft.multi_lora import AdapterSlots, MultiLoRAConfig, SlotRouting, SlotSpec
from nemo_automodel.components.distributed.mesh import MeshContext
from nemo_automodel.components.utils.model_utils import init_empty_weights

# In float32 in_proj (8 -> 8) takes the grouped-GEMM path and out_proj (8 -> 6) the per-slot path (6 floats are
# not a multiple of 16 bytes); in float64 both take the per-slot path.
IN, MID, OUT = 8, 8, 6
MAX_RANK = 4
BATCH, SEQ = 3, 4
TOKENS = BATCH * SEQ
SPECS = (SlotSpec(rank=4, alpha=8.0), SlotSpec(rank=2, alpha=3.0), SlotSpec(rank=1, alpha=5.0))
# Single-LoRA state-dict keys, in the order AdapterSlots.slot_parameters lists the parameters.
ADAPTER_SHAPES = {
    "in_proj.lora_A.weight": lambda rank: (rank, IN),
    "in_proj.lora_B.weight": lambda rank: (MID, rank),
    "out_proj.lora_A.weight": lambda rank: (rank, MID),
    "out_proj.lora_B.weight": lambda rank: (OUT, rank),
}


class TwoLinears(nn.Module):
    """Two linears around an elementwise activation, so every token row is computed independently."""

    def __init__(self):
        super().__init__()
        self.in_proj = nn.Linear(IN, MID)
        self.out_proj = nn.Linear(MID, OUT, bias=False)

    def initialize_weights(self):
        """Base initializer that the checkpoint-free construction path calls after materializing parameters."""
        self.in_proj.reset_parameters()
        self.out_proj.reset_parameters()

    def forward(self, x):
        """Args: x: Tensor of shape [batch, sequence, IN]. Returns: Tensor of shape [batch, sequence, OUT]."""
        return self.out_proj(torch.tanh(self.in_proj(x)))


def _single_lora_forward(x, base, adapter, spec):
    """Compute ``TwoLinears`` with one LoRA adapter in plain matrix math.

    Args:
        x: Tensor of shape [tokens, IN].
        base: Frozen base tensors ``in_proj.weight`` [MID, IN], ``in_proj.bias`` [MID] and
            ``out_proj.weight`` [OUT, MID].
        adapter: Single-LoRA state dict with, per module, ``lora_A.weight`` of shape
            [rank, in_features] and ``lora_B.weight`` of shape [out_features, rank].
        spec: Rank and alpha of the adapter.

    Returns:
        Tensor of shape [tokens, OUT].
    """
    scale = spec.alpha / spec.rank
    hidden = x @ base["in_proj.weight"].T + base["in_proj.bias"]
    hidden = hidden + scale * (x @ adapter["in_proj.lora_A.weight"].T @ adapter["in_proj.lora_B.weight"].T)
    hidden = torch.tanh(hidden)
    update = scale * (hidden @ adapter["out_proj.lora_A.weight"].T @ adapter["out_proj.lora_B.weight"].T)
    return hidden @ base["out_proj.weight"].T + update


def _build(num_slots=3, dtype=torch.float64):
    """Build a model of ``dtype`` whose first three slots hold random adapters of SPECS' ranks.

    The adapted layers must share the base linears' parameter objects under their original names.

    Returns:
        The model, its handle, the base tensors as ``_single_lora_forward`` takes them, and per
        slot the loaded single-LoRA state dict: ``lora_A.weight`` [rank, in_features] and
        ``lora_B.weight`` [out_features, rank] per module.
    """
    torch.manual_seed(0)
    model = TwoLinears().to(dtype)
    shared = dict(model.named_parameters())
    base = {name: param.detach().clone() for name, param in shared.items()}
    slots = MultiLoRAConfig(target_modules=["*_proj"], max_rank=MAX_RANK, num_slots=num_slots).build(model)
    assert all(model.get_parameter(name) is param for name, param in shared.items())
    adapters = []
    for slot, spec in enumerate(SPECS):
        adapter = {key: torch.randn(shape(spec.rank), dtype=dtype) for key, shape in ADAPTER_SHAPES.items()}
        slots.init_slot(slot, rank=spec.rank, alpha=spec.alpha)
        slots.load_slot_state_dict(slot, adapter)
        adapters.append(adapter)
    return model, slots, base, adapters


def _batch(dtype=torch.float64):
    """Return an input [BATCH, SEQ, IN] and an upstream output gradient [BATCH, SEQ, OUT] of ``dtype``."""
    return torch.randn(BATCH, SEQ, IN, dtype=dtype), torch.randn(BATCH, SEQ, OUT, dtype=dtype)


@pytest.mark.parametrize(("dtype", "tolerance"), [(torch.float64, {}), (torch.float32, {"rtol": 1e-4, "atol": 1e-4})])
def test_routed_batch_matches_per_span_single_lora_forward_and_gradients(dtype, tolerance):
    model, slots, base, adapters = _build(dtype=dtype)
    x, upstream = _batch(dtype)
    routing = SlotRouting(slots=(2, 0, 1), token_counts=(3, 5, 4))

    with slots.route(routing):
        out = model(x)
        out.backward(upstream)

    rows, upstream_rows = x.reshape(TOKENS, IN), upstream.reshape(TOKENS, OUT)
    expected_out = []
    start = 0
    for slot, count in zip(routing.slots, routing.token_counts):
        rank = SPECS[slot].rank
        leaves = {key: value.clone().requires_grad_() for key, value in adapters[slot].items()}
        span_out = _single_lora_forward(rows[start : start + count], base, leaves, SPECS[slot])
        span_out.backward(upstream_rows[start : start + count])
        expected_out.append(span_out.detach())
        for key, param in zip(ADAPTER_SHAPES, slots.slot_parameters(slot), strict=True):
            # A is [max_rank, in] with the rank on dim 0; B is [out, max_rank] with the rank on dim 1.
            grad = param.grad if "lora_A" in key else param.grad.T
            expected = leaves[key].grad if "lora_A" in key else leaves[key].grad.T
            torch.testing.assert_close(grad[:rank], expected, **tolerance)
            assert torch.count_nonzero(grad[rank:]) == 0, (slot, key)
        start += count
    torch.testing.assert_close(out.detach().reshape(TOKENS, OUT), torch.cat(expected_out), **tolerance)


def test_second_routing_with_other_span_lengths_replaces_the_first():
    model, slots, base, adapters = _build(dtype=torch.float32)
    x, _ = _batch(torch.float32)
    rows = x.reshape(TOKENS, IN)

    with slots.route(SlotRouting(slots=(0, 1), token_counts=(9, 3))), torch.no_grad():
        model(x)
    with slots.route(SlotRouting(slots=(0, 1), token_counts=(2, 10))), torch.no_grad():
        out = model(x)

    expected = [
        _single_lora_forward(rows[:2], base, adapters[0], SPECS[0]),
        _single_lora_forward(rows[2:], base, adapters[1], SPECS[1]),
    ]
    torch.testing.assert_close(out.reshape(TOKENS, OUT), torch.cat(expected), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(("dtype", "tolerance"), [(torch.float64, {}), (torch.float32, {"rtol": 1e-4, "atol": 1e-4})])
def test_zero_count_slot_gets_zero_gradients_and_unlisted_slot_gets_none(dtype, tolerance):
    model, slots, base, adapters = _build(dtype=dtype)
    x, upstream = _batch(dtype)

    with slots.route(SlotRouting(slots=(0, 2), token_counts=(TOKENS, 0))):
        out = model(x)
        out.backward(upstream)

    torch.testing.assert_close(
        out.detach().reshape(TOKENS, OUT),
        _single_lora_forward(x.reshape(TOKENS, IN), base, adapters[0], SPECS[0]),
        **tolerance,
    )
    assert all(torch.count_nonzero(param.grad) > 0 for param in slots.slot_parameters(0))
    for param in slots.slot_parameters(2):
        assert param.grad is not None and param.grad.shape == param.shape
        assert torch.count_nonzero(param.grad) == 0
    assert all(param.grad is None for param in slots.slot_parameters(1))


def test_rank_padding_stays_zero_under_adamw_and_adapter_moves_between_slots():
    torch.manual_seed(0)
    model = TwoLinears().double()
    base = {name: param.detach().clone() for name, param in model.named_parameters()}
    slots = MultiLoRAConfig(target_modules=["*_proj"], max_rank=MAX_RANK, num_slots=4).build(model)
    for slot, spec in enumerate(SPECS):
        slots.init_slot(slot, rank=spec.rank, alpha=spec.alpha, seed=slot)
    optimizers = [torch.optim.AdamW(slots.slot_parameters(slot), lr=1e-2, weight_decay=0.1) for slot in range(3)]
    x, target = _batch()

    for _ in range(5):
        with slots.route(SlotRouting(slots=(0, 1, 2), token_counts=(4, 4, 4))):
            (model(x) - target).pow(2).mean().backward()
        for optimizer in optimizers:
            optimizer.step()
            optimizer.zero_grad()

    for slot, spec in enumerate(SPECS):
        for key, param in zip(ADAPTER_SHAPES, slots.slot_parameters(slot), strict=True):
            weight = param.detach() if "lora_A" in key else param.detach().T
            assert torch.count_nonzero(weight[spec.rank :]) == 0, (slot, key)
            # B starts at zero, so a non-zero B shows that the steps trained the slot.
            assert torch.count_nonzero(weight[: spec.rank]) > 0, (slot, key)

    adapter = slots.slot_state_dict(1)
    assert {key: tuple(value.shape) for key, value in adapter.items()} == {
        key: shape(SPECS[1].rank) for key, shape in ADAPTER_SHAPES.items()
    }
    slots.init_slot(3, rank=SPECS[1].rank, alpha=SPECS[1].alpha)
    slots.load_slot_state_dict(3, adapter)
    expected = _single_lora_forward(x.reshape(TOKENS, IN), base, adapter, SPECS[1])
    for slot in (1, 3):
        with torch.no_grad(), slots.route(SlotRouting(slots=(slot,), token_counts=(TOKENS,))):
            torch.testing.assert_close(model(x).reshape(TOKENS, OUT), expected)


@pytest.fixture
def cpu_mesh():
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


def test_slot_changes_after_an_fsdp2_forward_without_backward_reach_the_trained_parameters(cpu_mesh):
    model, _, base, adapters = _build(num_slots=4)
    fully_shard(model, mesh=cpu_mesh, reshard_after_forward=False)
    slots = AdapterSlots(model)
    x, upstream = _batch()
    # An evaluation forward leaves the FSDP2 parameters unsharded until the next backward.
    with torch.no_grad(), slots.route(SlotRouting(slots=(0,), token_counts=(TOKENS,))):
        model(x)

    slots.init_slot(3, rank=SPECS[1].rank, alpha=SPECS[1].alpha)
    slots.load_slot_state_dict(3, adapters[1])
    params = slots.slot_parameters(3)
    with slots.route(SlotRouting(slots=(3,), token_counts=(TOKENS,))):
        out = model(x)
        out.backward(upstream)

    expected = _single_lora_forward(x.reshape(TOKENS, IN), base, adapters[1], SPECS[1])
    torch.testing.assert_close(out.detach().reshape(TOKENS, OUT), expected)
    # The backward resharded the model: the loaded adapter and the collected parameters are still the slot's.
    stored = slots.slot_state_dict(3)
    for key, param, current in zip(ADAPTER_SHAPES, params, slots.slot_parameters(3), strict=True):
        torch.testing.assert_close(stored[key], adapters[1][key])
        assert isinstance(param, DTensor) and param is current, key
        assert torch.count_nonzero(param.grad.to_local()) > 0, key


def test_routing_and_state_dict_errors():
    model, slots, _, adapters = _build(num_slots=4)
    x, _ = _batch()

    with pytest.raises(RuntimeError, match="without a slot routing"):
        model(x)
    with pytest.raises(ValueError, match="Routed slot 3 is not claimed"):
        with slots.route(SlotRouting(slots=(0, 3), token_counts=(6, 6))):
            pass
    with pytest.raises(ValueError, match="received 12 token rows .* routing covers 11"):
        with slots.route(SlotRouting(slots=(0, 1), token_counts=(6, 5))):
            model(x)
    # The failed forward left the context through the error, which removed the routing.
    with pytest.raises(RuntimeError, match="without a slot routing"):
        model(x)

    renamed = {key.replace("in_proj", "other"): value for key, value in adapters[1].items()}
    with pytest.raises(ValueError, match="missing keys .*in_proj.*unexpected keys .*other"):
        slots.load_slot_state_dict(1, renamed)
    with pytest.raises(ValueError, match="slot 0 claimed with rank 4"):
        slots.load_slot_state_dict(0, adapters[1])


class LinearSubclass(nn.Linear):
    """Stands for any ``nn.Linear`` subclass, such as an LM head or a quantized linear."""


class BackendLinear(nn.Module):
    """Stands for a Transformer Engine linear: a linear layer that is not an ``nn.Linear``."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(out_features, in_features))


@pytest.mark.parametrize("linear_type", [LinearSubclass, BackendLinear])
def test_build_rejects_a_selected_linear_that_is_not_exactly_nn_linear(linear_type, monkeypatch):
    # Transformer Engine is not installed on CPU, so the matcher is given the stand-in as its linear type.
    te = SimpleNamespace(pytorch=SimpleNamespace(Linear=BackendLinear))
    monkeypatch.setattr(module_matcher, "HAS_TE", True)
    monkeypatch.setattr(module_matcher, "transformer_engine", te)
    model = TwoLinears()
    model.out_proj = linear_type(MID, OUT)

    with pytest.raises(NotImplementedError, match=rf"'out_proj' \(.*{linear_type.__name__}\).*backend.linear: torch"):
        MultiLoRAConfig(target_modules=["*_proj"], max_rank=MAX_RANK).build(model)
    # in_proj is a valid target that precedes out_proj; the failed build left it as it was.
    assert type(model.in_proj) is nn.Linear and model.in_proj.weight.requires_grad
    assert not any("lora_" in name for name, _ in model.named_parameters())


def test_model_infrastructure_installs_and_initializes_multi_lora_without_a_checkpoint():
    torch.manual_seed(0)
    with init_empty_weights():
        model = TwoLinears()
    config = MultiLoRAConfig(target_modules=["*_proj"], max_rank=MAX_RANK, num_slots=2)

    model = apply_model_infrastructure(
        model, is_meta_device=True, device=torch.device("cpu"), peft_config=config, load_base_model=False
    )

    assert config == MultiLoRAConfig(target_modules=["*_proj"], max_rank=MAX_RANK, num_slots=2)
    base_names = {name for name, _ in model.named_parameters() if "lora_" not in name}
    assert base_names == {"in_proj.weight", "in_proj.bias", "out_proj.weight"}
    for name, param in model.named_parameters():
        assert param.device.type == "cpu" and torch.isfinite(param).all(), name
        assert param.requires_grad is ("lora_" in name), name
    slots = AdapterSlots(model)
    assert (slots.num_slots, slots.max_rank) == (2, MAX_RANK)
    for slot in range(slots.num_slots):
        assert slots.slot_spec(slot) is None
        for key, param in zip(ADAPTER_SHAPES, slots.slot_parameters(slot), strict=True):
            assert tuple(param.shape) == ADAPTER_SHAPES[key](MAX_RANK)
            # Every slot is initialized: A is drawn, B is zero.
            assert torch.count_nonzero(param) == (param.numel() if "lora_A" in key else 0), (slot, key)

    slots.init_slot(1, rank=2, alpha=4.0, seed=0)
    with slots.route(SlotRouting(slots=(1,), token_counts=(TOKENS,))):
        out = model(torch.randn(BATCH, SEQ, IN))
        out.backward(torch.randn(BATCH, SEQ, OUT))
    assert torch.isfinite(out).all()
    assert all(torch.isfinite(param.grad).all() for param in slots.slot_parameters(1))


@pytest.mark.parametrize(
    ("unsupported", "message"),
    [
        ({"tp_size": 2}, "tensor parallelism"),
        ({"autopipeline": object()}, "pipeline parallelism"),
        ({"quantization_config": object()}, "QLoRA"),
    ],
    ids=["tensor-parallel", "pipeline-parallel", "qlora"],
)
def test_model_infrastructure_rejects_unsupported_multi_lora_setups(unsupported, message):
    setup = {"tp_size": 1, "autopipeline": None, "quantization_config": None, **unsupported}
    model = TwoLinears()

    with pytest.raises(NotImplementedError, match=message):
        _apply_peft_and_lower_precision(
            model,
            setup["tp_size"],
            setup["autopipeline"],
            MultiLoRAConfig(target_modules=["*_proj"]),
            setup["quantization_config"],
            None,
            None,
        )
    assert not any("lora_" in name for name, _ in model.named_parameters())


def test_model_infrastructure_rejects_multi_lora_with_context_parallelism(monkeypatch):
    # A context-parallel axis of size 2 needs two ranks; the mesh context reports one here.
    monkeypatch.setattr(MeshContext, "cp_size", property(lambda self: 2))
    model = TwoLinears()

    with pytest.raises(NotImplementedError, match="context parallelism"):
        apply_model_infrastructure(
            model,
            is_meta_device=False,
            device=torch.device("cpu"),
            mesh=MeshContext(),
            peft_config=MultiLoRAConfig(target_modules=["*_proj"]),
            load_base_model=False,
        )
    assert not any("lora_" in name for name, _ in model.named_parameters())
