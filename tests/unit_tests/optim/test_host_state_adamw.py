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

"""HostStateAdamW returns the update of torch.optim.AdamW(fused=True) on FP32 copies of the weights."""

import pytest
import torch

from nemo_automodel.components.optim.host_state_adamw import HostStateAdamW

# Smaller and larger than a slice of 1,500 or 700 weights: a tensor is cut over slices and a slice holds several
# tensors. A ninth tensor of shape [64] is FP32, as a model loaded in BF16 keeps a few of its tensors.
SHAPES = [(3, 5), (1000,), (37, 41), (2500,), (7,), (64, 64), (5000,), (1,)]
CUT_SLICES = (1500, 700)
UNCUT_SLICES = (10**6, 10**6)
# 107,374 bytes at 12 bytes per weight take the largest tensors that fit: 5000, 2500, 1000, then 64, 15, 7 and 1;
# not 64x64 nor 37x41.
RESIDENT_GIB = 0.0001
RESIDENT_TENSORS = 7
LR = 1e-3
STEPS = 6

DEVICES = [
    pytest.param("cpu", marks=pytest.mark.cpu_only),
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")),
]


def _parameters(device: torch.device, seed: int) -> list[torch.nn.Parameter]:
    generator = torch.Generator().manual_seed(seed)
    parameters = [
        torch.nn.Parameter((torch.randn(shape, generator=generator) * 0.05).to(torch.bfloat16).to(device))
        for shape in SHAPES
    ]
    parameters.append(torch.nn.Parameter((torch.randn(64, generator=generator) * 0.05).to(device)))
    return parameters


def _groups(parameters: list[torch.nn.Parameter]) -> list[dict]:
    """Split the parameters into two groups with their own learning rate and weight decay.

    Args:
        parameters: Nine parameters of arbitrary shapes, in the order of ``_parameters``.

    Returns:
        Parameter groups of the first four and the last five parameters.
    """
    return [
        {"params": parameters[:4], "lr": LR, "weight_decay": 0.01},
        {"params": parameters[4:], "lr": LR * 0.5, "weight_decay": 0.0},
    ]


def _optimizer(parameters: list[torch.nn.Parameter], slice_elems: int, resident_gib: float) -> HostStateAdamW:
    """Build the optimizer under test.

    Args:
        parameters: Nine parameters of arbitrary shapes, in the order of ``_parameters``.
        slice_elems: Weights per slice.
        resident_gib: GiB of state that may move to the device after the first step.

    Returns:
        ``HostStateAdamW`` over the two groups of ``_groups``.
    """
    return HostStateAdamW(
        _groups(parameters),
        lr=LR,
        betas=(0.9, 0.95),
        eps=1e-8,
        slice_elems=slice_elems,
        resident_gib=resident_gib,
        resident_margin_gib=0.0,
    )


def _step(
    step: int,
    parameters: list[torch.nn.Parameter],
    masters: list[torch.nn.Parameter],
    optimizer: HostStateAdamW,
    reference: torch.optim.AdamW,
    generator: torch.Generator,
) -> None:
    """Give both optimizers the same learning rates and gradients and step them.

    Args:
        step: Step number; it sets the learning rate and which tensors receive no gradient.
        parameters: Nine model parameters of arbitrary shapes in BF16 or FP32, updated by ``optimizer``.
        masters: FP32 copies of the nine parameters, with the parameters' shapes, updated by ``reference``.
        optimizer: Optimizer under test.
        reference: ``torch.optim.AdamW`` over ``masters``.
        generator: Source of the gradients.
    """
    for group_index in range(2):
        lr = LR * (0.5 if group_index else 1.0) * (1.0 - 0.1 * step)
        optimizer.param_groups[group_index]["lr"] = lr
        reference.param_groups[group_index]["lr"] = lr
    for index, (param, master) in enumerate(zip(parameters, masters, strict=True)):
        if (index + step) % 5 == 0:
            # AdamW skips a tensor without a gradient.
            param.grad = None
            master.grad = None
            continue
        grad = (torch.randn(param.shape, generator=generator) * 0.01).to(param.dtype).to(param.device)
        param.grad = grad
        master.grad = grad.float()
    optimizer.step()
    reference.step()


def _assert_matches(
    optimizer: HostStateAdamW,
    reference: torch.optim.AdamW,
    parameters: list[torch.nn.Parameter],
    masters: list[torch.nn.Parameter],
    exact: bool,
) -> None:
    """Assert that the optimizer's state is the reference's and that every weight is the cast of its master weight.

    Args:
        optimizer: Optimizer under test.
        reference: ``torch.optim.AdamW`` over ``masters``.
        parameters: Nine model parameters of arbitrary shapes in BF16 or FP32, updated by ``optimizer``.
        masters: FP32 copies of the nine parameters, with the parameters' shapes, updated by ``reference``.
        exact: Whether the state must match bit for bit, or within 1e-6 relative plus 1e-9.
    """
    for param, master in zip(parameters, masters, strict=True):
        state = optimizer.state[param]
        expected = {"master": master.detach()}
        if master in reference.state:
            expected["exp_avg"] = reference.state[master]["exp_avg"]
            expected["exp_avg_sq"] = reference.state[master]["exp_avg_sq"]
            assert float(state["step"]) == float(reference.state[master]["step"])
        for key, value in expected.items():
            ours = state[key].view(master.shape).cpu()
            if exact:
                assert torch.equal(ours, value.cpu()), key
            else:
                torch.testing.assert_close(ours, value.cpu(), rtol=1e-6, atol=1e-9, msg=key)
        assert torch.equal(param.detach(), state["master"].view(param.shape).to(param.device, param.dtype))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("slices", "resident_gib"),
    [(CUT_SLICES, 0.0), (UNCUT_SLICES, 0.0), (CUT_SLICES, RESIDENT_GIB)],
    ids=["tensors-cut-over-slices", "no-tensor-cut", "state-partly-on-device"],
)
def test_matches_fused_adamw_on_fp32_copies(device: str, slices: tuple[int, int], resident_gib: float) -> None:
    device = torch.device(device)
    # On CUDA the fused kernel does the same arithmetic on every element, so a tensor cut over slices steps bit
    # for bit as the whole tensor. PyTorch's CPU kernel handles a tensor's last elements outside its vectorized
    # body, so a tensor cut elsewhere can differ in the last bit of some elements.
    exact = device.type == "cuda" or slices == UNCUT_SLICES
    parameters = _parameters(device, seed=1)
    masters = [torch.nn.Parameter(param.detach().float().clone()) for param in parameters]
    optimizer = _optimizer(parameters, slices[0], resident_gib)
    reference = torch.optim.AdamW(_groups(masters), lr=LR, betas=(0.9, 0.95), eps=1e-8, fused=True)
    generator = torch.Generator().manual_seed(2)

    for step in range(STEPS):
        _step(step, parameters, masters, optimizer, reference, generator)
        _assert_matches(optimizer, reference, parameters, masters, exact)

    # The state loads into a new optimizer over other weights, cut into other slices, and training goes on.
    resumed_parameters = _parameters(device, seed=99)
    resumed = _optimizer(resumed_parameters, slices[1], resident_gib)
    resumed.load_state_dict(optimizer.state_dict())
    _assert_matches(resumed, reference, resumed_parameters, masters, exact)
    for step in range(STEPS, STEPS + 2):
        _step(step, resumed_parameters, masters, resumed, reference, generator)
        _assert_matches(resumed, reference, resumed_parameters, masters, exact)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_resident_state_moves_to_the_device_after_the_first_step() -> None:
    device = torch.device("cuda")
    parameters = _parameters(device, seed=1)
    optimizer = _optimizer(parameters, CUT_SLICES[0], RESIDENT_GIB)
    assert all(optimizer.state[param]["master"].device.type == "cpu" for param in parameters)

    for param in parameters:
        param.grad = torch.zeros_like(param)
    optimizer.step()

    on_device = [param for param in parameters if optimizer.state[param]["master"].device.type == "cuda"]
    assert len(on_device) == RESIDENT_TENSORS
    assert min(param.numel() for param in on_device if param.numel() > 64) == 1000


@pytest.mark.cpu_only
def test_state_dict_carries_fp32_master_weights_and_moments() -> None:
    parameters = _parameters(torch.device("cpu"), seed=1)
    optimizer = _optimizer(parameters, CUT_SLICES[0], 0.0)
    for param in parameters:
        param.grad = torch.ones_like(param)
    optimizer.step()

    saved = optimizer.state_dict()["state"]
    assert len(saved) == len(parameters)
    for index, param in enumerate(parameters):
        for key in ("master", "exp_avg", "exp_avg_sq"):
            assert saved[index][key].dtype == torch.float32
            assert saved[index][key].numel() == param.numel()
        assert float(saved[index]["step"]) == 1.0


@pytest.mark.cpu_only
def test_weight_changed_after_construction_is_rejected_at_the_first_step() -> None:
    parameters = _parameters(torch.device("cpu"), seed=1)
    optimizer = _optimizer(parameters, CUT_SLICES[0], 0.0)
    with torch.no_grad():
        parameters[1].add_(1.0)
    for param in parameters:
        param.grad = torch.zeros_like(param)

    with pytest.raises(RuntimeError, match="not the cast of its master weight"):
        optimizer.step()


@pytest.mark.cpu_only
def test_unsupported_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="torch.float64"):
        HostStateAdamW([torch.nn.Parameter(torch.zeros(4, dtype=torch.float64))])
    with pytest.raises(ValueError, match="contiguous"):
        HostStateAdamW([torch.nn.Parameter(torch.zeros(4, 6, dtype=torch.bfloat16).t())])
    with pytest.raises(ValueError, match="meta"):
        HostStateAdamW([torch.nn.Parameter(torch.empty(4, dtype=torch.bfloat16, device="meta"))])


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("argument", "value"),
    [("slice_elems", 0), ("resident_gib", -1.0), ("resident_margin_gib", -1.0), ("numa_node", 64)],
)
def test_out_of_range_arguments_are_rejected(argument: str, value: float) -> None:
    param = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match=argument):
        HostStateAdamW([param], **{argument: value})


@pytest.mark.cpu_only
def test_state_with_another_number_of_groups_is_rejected() -> None:
    parameters = _parameters(torch.device("cpu"), seed=1)
    optimizer = _optimizer(parameters, CUT_SLICES[0], 0.0)
    single_group = HostStateAdamW(_parameters(torch.device("cpu"), seed=1), lr=LR)

    with pytest.raises(ValueError, match="parameter groups"):
        optimizer.load_state_dict(single_group.state_dict())
