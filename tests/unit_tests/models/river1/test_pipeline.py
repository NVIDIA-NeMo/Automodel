# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Packed two-stage River1 numerical and wire-contract checks."""

import copy
from pathlib import Path

import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.model import River1ForCausalLM
from tests.unit_tests.models.river1.test_engram import _asset

pytestmark = pytest.mark.cpu_only


def test_packed_stage_boundary_preserves_engram_inputs_and_gradients(tmp_path: Path, tiny_config: River1Config) -> None:
    torch.manual_seed(39)
    backend = BackendConfig(attn="sdpa", linear="torch", experts="torch", dispatcher="torch")
    reference = River1ForCausalLM(tiny_config, backend=backend).float()
    reference.model.layers["1"].engram.attach_asset(_asset(tmp_path / "engram.json"))
    generated = [["model.embed_tokens", "model.layers.0"], ["model.layers.1", "model.norm", "lm_head"]]
    assert reference.customize_pipeline_stage_modules(generated, layers_prefix="model.") == [
        ["model.embed_tokens", "model.layers.0", "model.embed"],
        ["model.layers.1", "lm_head", "model.final"],
    ]
    first, last = copy.deepcopy(reference), copy.deepcopy(reference)
    del first.model.layers["1"], last.model.layers["0"]
    first.model.final = first.lm_head = None
    last.model.embed_tokens = last.model.embed = None
    ids = torch.tensor([[3, 1, 4, 2, 8, 4, 5, 9, 1]])
    positions = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 4]])
    docs = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1]])
    expected = reference(input_ids=ids, position_ids=positions, seq_idx=docs)
    streams, metadata = first(ids, position_ids=positions, seq_idx=docs, loss_mask=docs)
    assert streams.shape == (1, 9, tiny_config.mhc_streams, tiny_config.hidden_size)
    assert streams.requires_grad and not metadata.requires_grad
    torch.testing.assert_close(metadata[..., 0], ids)
    torch.testing.assert_close(metadata[..., 1], positions)
    assert metadata[0, 3, 2] != metadata[0, 4, 2]
    actual = last(streams, metadata, loss_mask=docs)
    torch.testing.assert_close(actual, expected)
    actual[:, 4:].sum().backward()
    expected[:, 4:].sum().backward()
    params = dict(reference.named_parameters())
    for stage in (first, last):
        for name, param in stage.named_parameters():
            torch.testing.assert_close(param.grad, params[name].grad)
    grad = last.model.layers["1"].engram.table.weight.grad
    assert grad is not None and grad.abs().sum() > 0
    last._pp_return_hidden_states = True
    hidden = last(streams, metadata)
    torch.testing.assert_close(last.lm_head(hidden), actual)
    args = dict(microbatch_size=1, seq_len=9, dtype=streams.dtype)
    _, sent = first.get_pipeline_stage_metas(is_first=True, **args)
    received, emitted = last.get_pipeline_stage_metas(is_first=False, **args)
    for tensor, send, recv in zip((streams, metadata), sent, received, strict=True):
        assert tensor.shape == send.shape == recv.shape
        assert tensor.dtype == send.dtype == recv.dtype
    assert emitted[0].shape == hidden.shape
