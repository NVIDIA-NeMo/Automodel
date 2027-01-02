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

"""The scan and precision modules import without mamba_ssm and Transformer Engine, and name them when used.

The packages are refused through a ``sys.meta_path`` finder, because ``safe_import`` goes through
``importlib.import_module``; the modules a host has loaded are put back on teardown, not imported again.
"""

import importlib
import sys

import pytest
import torch

from nemo_automodel.components.models.common import utils as common_utils
from nemo_automodel.components.models.nemotron_v3 import quantization
from nemo_automodel.components.models.nemotron_v3.mamba_scan import split_conv1d_scan
from nemo_automodel.shared.import_utils import UnavailableError

_OPTIONAL_PACKAGES = ("mamba_ssm", "transformer_engine")
_PACKAGE = "nemo_automodel.components.models.nemotron_v3"


class _RefuseOptionalPackages:
    """Meta-path finder that refuses every import of mamba_ssm and Transformer Engine."""

    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in _OPTIONAL_PACKAGES:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


@pytest.fixture
def without_optional_packages(monkeypatch):
    """Simulate a host without the two packages."""
    for name in [name for name in sys.modules if name.partition(".")[0] in _OPTIONAL_PACKAGES]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_RefuseOptionalPackages(), *sys.meta_path])


@pytest.mark.cpu_only
@pytest.mark.parametrize("module_name", ["mamba_scan", "quantization"])
def test_the_module_imports_without_the_packages(module_name, without_optional_packages, monkeypatch):
    qualified_name = f"{_PACKAGE}.{module_name}"
    # The import below rebinds the attribute of the package; both are put back on teardown.
    monkeypatch.setattr(sys.modules[_PACKAGE], module_name, sys.modules[qualified_name])
    monkeypatch.delitem(sys.modules, qualified_name)
    try:
        importlib.import_module(qualified_name)
    finally:
        sys.modules.pop(qualified_name, None)


@pytest.mark.cpu_only
@pytest.mark.parametrize("checkpoint_exempt", [False, True])
def test_the_scan_names_mamba_ssm_when_it_is_missing(checkpoint_exempt, without_optional_packages):
    nheads, headdim, dstate = 2, 2, 2
    dim, conv_dim = nheads * headdim, nheads * headdim + 2 * dstate
    with pytest.raises(UnavailableError, match=r"mamba_ssm.*uv sync --extra cuda"):
        split_conv1d_scan(
            torch.zeros(1, 4, dim + conv_dim + nheads, requires_grad=True),
            torch.zeros(conv_dim, 4),
            torch.zeros(conv_dim),
            torch.zeros(nheads),
            torch.zeros(nheads),
            torch.zeros(nheads),
            chunk_size=4,
            seq_idx=None,
            dt_limit=(0.0, float("inf")),
            activation="silu",
            rmsnorm_weight=torch.ones(dim),
            rmsnorm_eps=1e-5,
            outproj_weight=None,
            outproj_bias=None,
            headdim=headdim,
            ngroups=1,
            norm_backward_grid_scale=1,
            checkpoint_exempt=checkpoint_exempt,
        )


@pytest.mark.cpu_only
def test_the_mxfp8_forward_names_transformer_engine_when_it_is_missing(without_optional_packages):
    with pytest.raises(UnavailableError, match=r"transformer_engine is not importable"):
        quantization._forward_in_mxfp8(torch.nn.Linear(2, 2), torch.zeros(1, 2))


@pytest.mark.cpu_only
def test_listing_gemm_modules_needs_an_importable_transformer_engine(without_optional_packages, monkeypatch):
    model = torch.nn.Linear(2, 2)
    monkeypatch.setattr(common_utils, "HAVE_TE", False)
    assert quantization.te_gemm_modules(model) == []
    # The package is installed but does not import.
    monkeypatch.setattr(common_utils, "HAVE_TE", True)
    with pytest.raises(UnavailableError, match=r"transformer_engine is not importable"):
        quantization.te_gemm_modules(model)
