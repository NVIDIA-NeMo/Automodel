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

"""HostStateAdamW returns the update of torch.optim.AdamW(fused=True) on FP32 copies of the weights."""

import sys
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp

from nemo_automodel.components.checkpoint.stateful_wrappers import OptimizerState
from nemo_automodel.components.optim import host_state_adamw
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
@pytest.mark.parametrize("late", [False, True])
def test_weights_loaded_after_construction_become_the_master_weights(late: bool) -> None:
    # As a resume from a checkpoint without optimizer state: the weights are loaded after the optimizer is built.
    parameters = _parameters(torch.device("cpu"), seed=1)
    optimizer = _optimizer(parameters, CUT_SLICES[0], 0.0)
    with torch.no_grad():
        for param in parameters:
            param.add_(1.0)
    # The reference is an optimizer built after the change.
    twins = [torch.nn.Parameter(param.detach().clone()) for param in parameters]
    reference = _optimizer(twins, CUT_SLICES[0], 0.0)

    for step in range(3):
        for index, (param, twin) in enumerate(zip(parameters, twins, strict=True)):
            # With ``late`` the second tensor has no gradient at the first step and steps first at the second.
            skipped = late and step == 0 and index == 1
            param.grad = None if skipped else torch.full_like(param, 0.01 * (index + 1))
            twin.grad = None if skipped else torch.full_like(twin, 0.01 * (index + 1))
        optimizer.step()
        reference.step()

    for param, twin in zip(parameters, twins, strict=True):
        assert torch.equal(param.detach(), twin.detach())
        for key in ("master", "exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(optimizer.state[param][key], reference.state[twin][key])


@pytest.mark.cpu_only
def test_weight_changed_after_the_state_was_loaded_is_rejected_and_nothing_steps() -> None:
    parameters = _parameters(torch.device("cpu"), seed=1)
    optimizer = _optimizer(parameters, CUT_SLICES[0], 0.0)
    optimizer.load_state_dict(optimizer.state_dict())
    # The changed tensor lies in the later slices: the slices before it must not have stepped when it is found.
    with torch.no_grad():
        parameters[6].add_(1.0)
    for param in parameters:
        param.grad = torch.ones_like(param)
    weights = [param.detach().clone() for param in parameters]
    masters = [optimizer.state[param]["master"].clone() for param in parameters]

    with pytest.raises(RuntimeError, match="not the cast of its master weight"):
        optimizer.step()

    for param, weight, master in zip(parameters, weights, masters, strict=True):
        assert torch.equal(param.detach(), weight)
        assert torch.equal(optimizer.state[param]["master"], master)
        assert float(optimizer.state[param]["step"]) == 0.0


def _write(directory: Path, files: dict[str, str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (directory / name).write_text(text, encoding="ascii")


@pytest.mark.cpu_only
def test_cgroup_v2_limit_of_an_ancestor_is_read(tmp_path: Path) -> None:
    membership = tmp_path / "cgroup"
    membership.write_text("0::/job/step\n", encoding="ascii")
    mount = tmp_path / "mount"
    _write(mount / "job", {"memory.max": "1000000\n", "memory.current": "400000\n"})
    _write(mount / "job", {"memory.stat": "anon 1\ninactive_file 100000\nactive_file 50000\n"})
    _write(mount / "job" / "step", {"memory.max": "max\n", "memory.current": "1\n"})

    # The limit less the use, plus the file cache the cgroup can drop.
    assert host_state_adamw._cgroup_available_bytes(str(membership), str(mount)) == 750000


@pytest.mark.cpu_only
def test_cgroup_v1_limit_is_read(tmp_path: Path) -> None:
    membership = tmp_path / "cgroup"
    membership.write_text("3:cpu,cpuacct:/docker/abc\n7:memory:/docker/abc\n", encoding="ascii")
    mount = tmp_path / "mount"
    # Inside a container the cgroup is mounted at the root, not at the path the membership file names.
    _write(mount / "memory", {"memory.limit_in_bytes": "2000000\n", "memory.usage_in_bytes": "500000\n"})

    assert host_state_adamw._cgroup_available_bytes(str(membership), str(mount)) == 1500000


@pytest.mark.cpu_only
def test_cgroup_without_a_limit_reports_nothing(tmp_path: Path) -> None:
    membership = tmp_path / "cgroup"
    membership.write_text("0::/job\n", encoding="ascii")
    mount = tmp_path / "mount"
    _write(mount / "job", {"memory.max": "max\n", "memory.current": "400000\n"})

    assert host_state_adamw._cgroup_available_bytes(str(membership), str(mount)) is None
    assert host_state_adamw._cgroup_available_bytes(str(tmp_path / "absent"), str(mount)) is None


@pytest.mark.cpu_only
@pytest.mark.parametrize(("machine", "cgroup", "expected"), [(900, 300, 300), (200, 300, 200), (900, None, 900)])
def test_available_host_memory_is_the_smaller_of_the_machine_and_the_cgroup(
    monkeypatch: pytest.MonkeyPatch, machine: int, cgroup: int | None, expected: int
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(host_state_adamw, "_machine_available_bytes", lambda numa_node: machine)
    monkeypatch.setattr(host_state_adamw, "_cgroup_available_bytes", lambda: cgroup)

    assert host_state_adamw._available_host_bytes(None) == expected


@pytest.mark.cpu_only
def test_add_param_group_after_construction_is_rejected() -> None:
    optimizer = _optimizer(_parameters(torch.device("cpu"), seed=1), CUT_SLICES[0], 0.0)

    with pytest.raises(ValueError, match="add_param_group"):
        optimizer.add_param_group({"params": [torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))]})


@pytest.mark.cpu_only
def test_too_little_host_memory_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host_state_adamw, "_available_host_bytes", lambda numa_node: 1024)

    with pytest.raises(MemoryError, match="GiB of host memory"):
        _optimizer(_parameters(torch.device("cpu"), seed=1), CUT_SLICES[0], 0.0)


@pytest.mark.cpu_only
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the host state is a mapping on Linux only")
def test_host_state_is_not_inherited_by_forked_processes() -> None:
    parameter = torch.nn.Parameter(torch.zeros(1 << 20, dtype=torch.bfloat16))
    optimizer = HostStateAdamW([parameter], lr=LR)
    address = optimizer.state[parameter]["master"].data_ptr()

    flags = None
    inside = False
    for line in Path("/proc/self/smaps").read_text(encoding="ascii").splitlines():
        fields = line.split()
        if fields and "-" in fields[0] and not fields[0].endswith(":"):
            first, last = (int(bound, 16) for bound in fields[0].split("-"))
            inside = first <= address < last
        elif inside and fields and fields[0] == "VmFlags:":
            flags = fields[1:]
            break

    # "dc" is the kernel's VM_DONTCOPY, set by MADV_DONTFORK.
    assert flags is not None and "dc" in flags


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


@pytest.mark.cpu_only
def test_state_with_other_group_sizes_is_rejected() -> None:
    parameters = _parameters(torch.device("cpu"), seed=1)
    optimizer = _optimizer(parameters, CUT_SLICES[0], 0.0)
    others = _parameters(torch.device("cpu"), seed=1)
    regrouped = HostStateAdamW([{"params": others[:5]}, {"params": others[5:]}], lr=LR)

    with pytest.raises(ValueError, match="parameters"):
        optimizer.load_state_dict(regrouped.state_dict())


@pytest.mark.cpu_only
def test_state_of_another_optimizer_is_rejected() -> None:
    parameters = _parameters(torch.device("cpu"), seed=1)
    optimizer = _optimizer(parameters, CUT_SLICES[0], 0.0)
    others = [torch.nn.Parameter(param.detach().float().clone()) for param in parameters]
    adamw = torch.optim.AdamW(_groups(others), lr=LR)
    for param in others:
        param.grad = torch.ones_like(param)
    adamw.step()

    with pytest.raises(ValueError, match="not written by HostStateAdamW"):
        optimizer.load_state_dict(adamw.state_dict())


def _snapshot(optimizer: HostStateAdamW, parameters: list[torch.nn.Parameter]) -> list[dict[str, torch.Tensor]]:
    """Copy every weight and its state to the CPU.

    Args:
        optimizer: Optimizer under test.
        parameters: Parameters of arbitrary shapes that ``optimizer`` updates.

    Returns:
        Per parameter: ``weight`` with the parameter's shape and dtype, ``master``, ``exp_avg`` and ``exp_avg_sq``
        of shape [numel] in FP32, and ``step``, a scalar.
    """
    return [
        {"weight": param.detach().cpu().clone()}
        | {key: optimizer.state[param][key].cpu().clone() for key in ("master", "exp_avg", "exp_avg_sq", "step")}
        for param in parameters
    ]


def _assert_same(before: list[dict[str, torch.Tensor]], after: list[dict[str, torch.Tensor]]) -> None:
    for old, new in zip(before, after, strict=True):
        for key, value in old.items():
            assert torch.equal(value, new[key]), key


@pytest.mark.parametrize("device", DEVICES)
def test_state_with_another_number_of_elements_is_rejected_and_nothing_is_written(device: str) -> None:
    parameters = _parameters(torch.device(device), seed=1)
    optimizer = _optimizer(parameters, CUT_SLICES[0], 0.0)
    others = _parameters(torch.device(device), seed=2)
    # The tensor before it fits, so a load that copied entry by entry would have written it.
    others[1] = torch.nn.Parameter(torch.ones(1001, dtype=torch.bfloat16, device=device))
    saved = _optimizer(others, CUT_SLICES[0], 0.0).state_dict()
    before = _snapshot(optimizer, parameters)

    with pytest.raises(ValueError, match="holds .* elements, the parameter has 1000"):
        optimizer.load_state_dict(saved)

    _assert_same(before, _snapshot(optimizer, parameters))
    # No loaded state to check the weights against: the next step takes the weights as they are.
    for param in parameters:
        param.grad = torch.ones_like(param)
    optimizer.step()


@pytest.mark.cpu_only
def test_state_entry_that_no_group_names_is_rejected_and_nothing_is_written() -> None:
    parameters = _parameters(torch.device("cpu"), seed=1)
    optimizer = _optimizer(parameters, CUT_SLICES[0], 0.0)
    saved = _optimizer(_parameters(torch.device("cpu"), seed=2), CUT_SLICES[0], 0.0).state_dict()
    saved["state"][len(parameters)] = saved["state"][0]
    before = _snapshot(optimizer, parameters)

    with pytest.raises(ValueError, match="no parameter group names"):
        optimizer.load_state_dict(saved)

    _assert_same(before, _snapshot(optimizer, parameters))


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_gradient_is_rejected_before_any_slice_steps_and_the_step_can_be_retried(device: str) -> None:
    parameters = _parameters(torch.device(device), seed=1)
    twins = _parameters(torch.device(device), seed=1)
    optimizer = _optimizer(parameters, CUT_SLICES[0], 0.0)
    twin = _optimizer(twins, CUT_SLICES[0], 0.0)
    for param in (*parameters, *twins):
        param.grad = torch.ones_like(param)
    optimizer.step()
    twin.step()
    before = _snapshot(optimizer, parameters)

    # The sparse gradient lies in the later slices: the slices before it must not have stepped when it is found.
    parameters[6].grad = torch.ones_like(parameters[6]).to_sparse()
    with pytest.raises(RuntimeError, match="does not support a torch.sparse_coo gradient"):
        optimizer.step()
    _assert_same(before, _snapshot(optimizer, parameters))

    parameters[6].grad = torch.ones_like(parameters[6])
    optimizer.step()
    twin.step()
    _assert_same(_snapshot(twin, twins), _snapshot(optimizer, parameters))


@pytest.mark.parametrize("device", DEVICES)
def test_step_after_a_step_that_failed_part_way_is_refused(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    parameters = _parameters(torch.device(device), seed=1)
    optimizer = _optimizer(parameters, CUT_SLICES[0], 0.0)
    for param in parameters:
        param.grad = torch.ones_like(param)
    update_slice = optimizer._update_slice
    calls = []

    def fail_on_the_second_slice(*args: object) -> int:
        calls.append(None)
        if len(calls) == 2:
            raise RuntimeError("the second slice failed")
        return update_slice(*args)

    monkeypatch.setattr(optimizer, "_update_slice", fail_on_the_second_slice)
    with pytest.raises(RuntimeError, match="the second slice failed"):
        optimizer.step()
    monkeypatch.setattr(optimizer, "_update_slice", update_slice)

    with pytest.raises(RuntimeError, match="an earlier step\\(\\) failed"):
        optimizer.step()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("argument", "value", "message"),
    [
        ("lr", -1e-3, "Invalid learning rate"),
        ("eps", -1e-8, "Invalid epsilon value"),
        ("betas", (1.5, 0.9), "Invalid beta parameter at index 0"),
        ("betas", (0.9, 1.0), "Invalid beta parameter at index 1"),
        ("weight_decay", -0.1, "Invalid weight_decay value"),
    ],
)
def test_hyperparameters_that_adamw_refuses_are_rejected_before_the_state_is_allocated(
    device: str, argument: str, value: object, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    param = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16, device=device))

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("host state was allocated")

    monkeypatch.setattr(host_state_adamw, "_HostBuffer", refuse)
    with pytest.raises(ValueError, match=message):
        HostStateAdamW([param], **{argument: value})


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("alias", ["state", "state_dict"])
def test_state_tensor_held_by_the_caller_outlives_the_move_to_the_device(device: str, alias: str) -> None:
    parameters = _parameters(torch.device(device), seed=1)
    optimizer = _optimizer(parameters, CUT_SLICES[0], None)
    # Either alias views the host storage that the move to the device releases.
    if alias == "state":
        held = optimizer.state[parameters[6]]["exp_avg"]
    else:
        held = optimizer.state_dict()["state"][6]["exp_avg"]
    for param in parameters:
        param.grad = torch.ones_like(param)

    optimizer.step()

    moved = optimizer.state[parameters[6]]["exp_avg"]
    assert moved is not held
    assert held.device.type == "cpu"
    # The host storage held the state of the first step when it was copied to the device.
    assert torch.equal(held, moved.cpu())


class _TinyModel(torch.nn.Module):
    """Three parameters: [40, 30] and [2500] in BF16 and [64] in FP32."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.matrix = torch.nn.Parameter((torch.randn(40, 30, generator=generator) * 0.05).to(torch.bfloat16))
        self.vector = torch.nn.Parameter((torch.randn(2500, generator=generator) * 0.05).to(torch.bfloat16))
        self.fp32 = torch.nn.Parameter(torch.randn(64, generator=generator) * 0.05)


def _step_tiny(model: _TinyModel, optimizer: HostStateAdamW, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    for param in model.parameters():
        param.grad = (torch.randn(param.shape, generator=generator) * 0.01).to(param.dtype)
    optimizer.step()


@pytest.mark.cpu_only
def test_resumes_through_the_checkpoint_wrapper(tmp_path: Path) -> None:
    model = _TinyModel(seed=1)
    optimizer = HostStateAdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), slice_elems=CUT_SLICES[0])
    for seed in range(3):
        _step_tiny(model, optimizer, seed)
    dcp.save(OptimizerState(model, optimizer).state_dict(), checkpoint_id=tmp_path)

    # The recipe's resume: DCP loads into the fresh optimizer's own state tensors, then the wrapper loads them.
    fresh_model = _TinyModel(seed=99)
    fresh_optimizer = HostStateAdamW(fresh_model.parameters(), lr=LR, betas=(0.9, 0.95), slice_elems=CUT_SLICES[0])
    fresh_state = OptimizerState(fresh_model, fresh_optimizer)
    skeleton = fresh_state.state_dict()
    dcp.load(skeleton, checkpoint_id=tmp_path)
    fresh_state.load_state_dict(skeleton)

    for current_model, current_optimizer in ((model, optimizer), (fresh_model, fresh_optimizer)):
        _step_tiny(current_model, current_optimizer, seed=3)
    for param, fresh_param in zip(model.parameters(), fresh_model.parameters(), strict=True):
        assert torch.equal(param, fresh_param)
        for key in ("master", "exp_avg", "exp_avg_sq", "step"):
            assert torch.equal(optimizer.state[param][key], fresh_optimizer.state[fresh_param][key]), key
