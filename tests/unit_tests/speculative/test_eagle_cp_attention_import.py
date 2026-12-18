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

"""The EAGLE context-parallel attention modules must import on torch >= 2.16, which removed ``torch.jit.script``."""

import importlib.util

import pytest
import torch

import nemo_automodel.components.speculative.eagle.ring_attention as ring_attention
import nemo_automodel.components.speculative.eagle.ulysses_attention as ulysses_attention
import nemo_automodel.components.speculative.eagle.zigzag_ring_attention as zigzag_ring_attention

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("module", [zigzag_ring_attention, ring_attention, ulysses_attention])
def test_module_imports_without_torch_jit_script(module, monkeypatch):
    monkeypatch.delattr(torch.jit, "script", raising=False)  # absent already on torch >= 2.16
    # Run the module's source again under another name, so sys.modules keeps the real module.
    spec = importlib.util.spec_from_file_location(f"{module.__name__}_without_jit_script", module.__file__)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
