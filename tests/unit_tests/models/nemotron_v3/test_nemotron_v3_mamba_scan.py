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

"""How long the Mamba scan keeps the scan output and the norm statistics of its forward.

``split_conv1d_scan`` runs on CPU stand-ins for mamba_ssm's fused forward and for the kernels of its backward.
The stand-in forward allocates the two tensors in memory whose release the test observes: a saved-tensor hook
receives an alias of a tensor, so the memory is watched rather than the tensor object. The scan on the real
kernels is compared with mamba_ssm in ``tests/functional_tests/kernel_parity/test_nemotron_v3_mamba_scan.py``.
"""

import gc
import sys
import types
import weakref

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from nemo_automodel.components.models.nemotron_v3 import mamba_scan
from nemo_automodel.components.models.nemotron_v3.mamba_scan import split_conv1d_scan

HIDDEN, DIM, OTHER_CHANNELS = 4, 6, 5
EPS = 1e-5


def _toy_scan(zxbcdt: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stand-in for the scan and its gated norm: ``tanh`` of the first ``DIM`` channels, scaled to unit RMS.

    Args:
        zxbcdt: Projected input, ``[batch, seqlen, DIM + OTHER_CHANNELS]``.
        weight: Norm weight, ``[DIM]``.

    Returns:
        The scan output ``[batch, seqlen, DIM]``, the reciprocal RMS ``[batch, seqlen, 1]`` and the normalized
        output ``[batch, seqlen, DIM]``.
    """
    scan_out = torch.tanh(zxbcdt[..., :DIM])
    rstd = torch.rsqrt(scan_out.square().mean(-1, keepdim=True) + EPS)
    return scan_out, rstd, scan_out * rstd * weight


def _toy_scan_backward(
    dout, zxbcdt, conv1d_weight, conv1d_bias, dt_bias, A, D, seq_idx, rmsnorm_weight, outproj_weight, outproj_bias,
    scan_out, rstd, settings, norm_backward_grid_scale,
):  # fmt: skip
    """Gradients of ``_toy_scan`` computed from the two tensors its forward saved, in ``_scan_backward``'s order."""
    weighted = dout * rmsnorm_weight
    dscan_out = weighted * rstd - (weighted * scan_out).sum(-1, keepdim=True) * rstd**3 * scan_out / DIM
    dzxbcdt = torch.zeros_like(zxbcdt)
    dzxbcdt[..., :DIM] = dscan_out * (1 - scan_out.square())
    return dzxbcdt, None, None, None, None, None, (dout * scan_out * rstd).sum((0, 1)), None, None


class _ToyLibrary:
    """Stands in for mamba_ssm's fused forward; counts its calls and watches the memory of what it saves."""

    def __init__(self) -> None:
        self.forward_calls = 0
        self._saved_memory: list[weakref.ref] = []

    def _watched(self, values: torch.Tensor) -> torch.Tensor:
        memory = values.numpy().copy()
        self._saved_memory.append(weakref.ref(memory))
        return torch.from_numpy(memory)

    def forward(self, ctx, zxbcdt, conv1d_weight, conv1d_bias, dt_bias, A, D, chunk_size, **settings):
        self.forward_calls += 1
        scan_out, rstd, out = _toy_scan(zxbcdt, settings["rmsnorm_weight"])
        scan_out, rstd = self._watched(scan_out), self._watched(rstd)
        # mamba_ssm saves thirteen tensors: the scan output is the fourth, the norm statistics the eleventh.
        ctx.save_for_backward(
            zxbcdt, conv1d_weight, conv1d_bias, scan_out, A, D, dt_bias, None, settings["seq_idx"],
            settings["rmsnorm_weight"], rstd, settings["outproj_weight"], settings["outproj_bias"],
        )  # fmt: skip
        return out

    def saved_tensors_alive(self) -> int:
        gc.collect()
        return sum(memory() is not None for memory in self._saved_memory)


@pytest.fixture
def library(monkeypatch):
    toy = _ToyLibrary()
    for name in ("mamba_ssm", "mamba_ssm.ops", "mamba_ssm.ops.triton"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    ssd_combined = types.ModuleType("mamba_ssm.ops.triton.ssd_combined")
    # mamba_ssm's forward records the autocast state on the context, which the one-node backward reads.
    forward = torch.amp.custom_fwd(device_type="cuda")(toy.forward)
    ssd_combined.MambaSplitConv1dScanCombinedFn = types.SimpleNamespace(forward=forward)
    monkeypatch.setitem(sys.modules, ssd_combined.__name__, ssd_combined)
    monkeypatch.setattr(mamba_scan, "_scan_backward", _toy_scan_backward)
    return toy


class _ProjectionAndScan(nn.Module):
    """An input projection followed by the scan, as in the mixer: a checkpoint recomputes the projection."""

    def __init__(self, checkpoint_exempt: bool) -> None:
        super().__init__()
        self.in_proj = nn.Linear(HIDDEN, DIM + OTHER_CHANNELS, bias=False)
        self.norm_weight = nn.Parameter(torch.rand(DIM) + 0.5)
        self.checkpoint_exempt = checkpoint_exempt

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return split_conv1d_scan(
            self.in_proj(hidden),
            torch.zeros(DIM + OTHER_CHANNELS - 1, 4),
            None,
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
            chunk_size=4,
            seq_idx=None,
            dt_limit=(0.0, float("inf")),
            activation="silu",
            rmsnorm_weight=self.norm_weight,
            rmsnorm_eps=EPS,
            outproj_weight=None,
            outproj_bias=None,
            headdim=DIM,
            ngroups=1,
            norm_backward_grid_scale=1,
            checkpoint_exempt=self.checkpoint_exempt,
        )


def _reference_gradients(module: _ProjectionAndScan, inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Gradients of the squared output by plain autograd: of the input, the projection and the norm weight."""
    hidden = inputs.clone().requires_grad_()
    _, _, out = _toy_scan(hidden @ module.in_proj.weight.T, module.norm_weight)
    return torch.autograd.grad(out.square().sum(), (hidden, module.in_proj.weight, module.norm_weight))


def _gradients(module: _ProjectionAndScan, hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return hidden.grad.clone(), module.in_proj.weight.grad.clone(), module.norm_weight.grad.clone()


@pytest.mark.cpu_only
@pytest.mark.parametrize("checkpointed", [False, True], ids=["plain", "checkpointed"])
@pytest.mark.parametrize("checkpoint_exempt", [False, True], ids=["one_node", "two_nodes"])
def test_a_backward_releases_the_scan_states_while_the_output_is_alive(library, checkpoint_exempt, checkpointed):
    torch.manual_seed(11)
    module = _ProjectionAndScan(checkpoint_exempt)
    inputs = torch.randn(2, 5, HIDDEN)
    hidden = inputs.clone().requires_grad_()

    out = checkpoint(module, hidden, use_reentrant=False) if checkpointed else module(hidden)
    # A checkpoint drops what the one-node scan saves and keeps what the two-node scan saves.
    assert library.saved_tensors_alive() == (0 if checkpointed and not checkpoint_exempt else 2)
    out.square().sum().backward()

    assert out.grad_fn is not None, "the output and its graph are still held"
    assert library.saved_tensors_alive() == 0
    # The recompute of a checkpoint ends before the two-node scan runs again.
    assert library.forward_calls == (2 if checkpointed and not checkpoint_exempt else 1)
    for actual, expected in zip(_gradients(module, hidden), _reference_gradients(module, inputs)):
        assert torch.count_nonzero(expected) > 0
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.cpu_only
@pytest.mark.parametrize("checkpointed", [False, True], ids=["plain", "checkpointed"])
def test_a_retained_graph_keeps_the_scan_states_for_another_backward(library, checkpointed):
    torch.manual_seed(13)
    module = _ProjectionAndScan(checkpoint_exempt=True)
    inputs = torch.randn(2, 5, HIDDEN)
    hidden = inputs.clone().requires_grad_()
    expected = _reference_gradients(module, inputs)

    out = checkpoint(module, hidden, use_reentrant=False) if checkpointed else module(hidden)
    loss = out.square().sum()
    loss.backward(retain_graph=True)
    assert library.saved_tensors_alive() == 2
    for actual, reference in zip(_gradients(module, hidden), expected):
        torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)

    # The gradients of the second backward are added to those of the first.
    loss.backward()
    assert library.saved_tensors_alive() == 0
    assert library.forward_calls == 1
    for actual, reference in zip(_gradients(module, hidden), expected):
        torch.testing.assert_close(actual, 2 * reference, rtol=1e-5, atol=1e-6)
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        loss.backward()
