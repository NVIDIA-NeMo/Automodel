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

"""CPU checks of the dense Track 3 model's numerical conventions."""

import math

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components.models.track3.model import Track3GPT

pytestmark = pytest.mark.cpu_only


def _model(initialization: str = "hyperball") -> Track3GPT:
    torch.manual_seed(20261207)
    return Track3GPT(
        variant=initialization,
        device="cpu",
        vocab_size=96,
        num_layers=2,
        model_dim=32,
        head_dim=16,
    )


def test_track3_rotary_table_and_complex_rotation() -> None:
    rotary = _model().blocks[0].attn.rotary
    frequencies = torch.tensor([math.exp(-math.log(1024) * i / 3) for i in range(4)] + [0] * 4, dtype=torch.float64)
    torch.testing.assert_close(rotary.angular_freq, frequencies.float(), atol=1e-8, rtol=1e-6)
    points = [0, 1, 255, 1023]
    x = torch.randn(1, 1024, 1, 16)
    actual = rotary(x)[0, points, 0]
    pairs = torch.complex(*x[0, points, 0].double().chunk(2, -1))
    angles = -torch.outer(torch.tensor(points, dtype=torch.float64), frequencies)
    reference = pairs * torch.polar(torch.ones_like(angles), angles)
    torch.testing.assert_close(actual, torch.cat((reference.real, reference.imag), -1).float(), atol=4e-5, rtol=1e-5)
    # Reversing the sign is a plausible but incorrect convention for this benchmark.
    assert (pairs * torch.polar(torch.ones_like(angles), -angles) - reference).abs().max() > 0.1


def test_initialization_and_per_matrix_multipliers() -> None:
    hyper, adamw, muonw = _model(), _model("adamw"), _model("muonw")
    for model in (hyper, adamw, muonw):
        assert not model.proj.weight.count_nonzero()
        assert not model.proj.bias.count_nonzero()
        assert model.embed.weight.dtype == torch.bfloat16
        assert all(p.dtype == torch.float32 for name, p in model.named_parameters() if name != "embed.weight")
        assert all(buf.dtype == torch.float32 for buf in model.buffers())
        assert model.proj.weight.data_ptr() != model.embed.weight.data_ptr()
    for block, base in zip(hyper.blocks, adamw.blocks, strict=True):
        assert torch.equal(block.attn.q.weight, base.attn.q.weight)
        assert torch.equal(block.mlp.fc.weight, 1.5 * base.mlp.fc.weight)
        assert torch.count_nonzero(block.attn.proj.weight)
        assert torch.count_nonzero(block.mlp.proj.weight)
        assert not base.attn.proj.weight.count_nonzero()
        assert not base.mlp.proj.weight.count_nonzero()
    assert all(not p.count_nonzero() for name, p in muonw.named_parameters() if name.endswith("bias"))
    assert not torch.equal(hyper.embed.weight, muonw.embed.weight)


def test_summed_ce_gradients_and_causality() -> None:
    model = _model()
    with torch.no_grad():
        model.proj.weight.normal_(std=0.1)
    ids = torch.randint(0, 96, (2, 12), dtype=torch.int32)
    labels = torch.randint(0, 96, (2, 12))
    logits = model(ids)
    assert logits.dtype == torch.float32 and logits.shape == (2, 12, 96)
    assert logits.abs().max() < 15
    loss = model(ids, labels)
    torch.testing.assert_close(loss, F.cross_entropy(logits.transpose(1, 2), labels, reduction="sum"))
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.blocks[-1].attn.v.weight.grad.norm() > 0
    ids[:, 6:] = (ids[:, 6:] + 1) % 96
    torch.testing.assert_close(model(ids)[:, :6], logits[:, :6], rtol=0, atol=0)


def test_submission_twelve_has_distinct_residual_norm_precision() -> None:
    reference = _model("muonw")
    hyper = _model()
    values = (0.03 * torch.randn(2, 4, 32)).bfloat16()
    # Unit gains at initialization hide the pre-multiply BF16 rounding.
    gains = torch.linspace(0.85, 1.15, steps=32)
    with torch.no_grad():
        reference.norm1.gains.copy_(gains)
        hyper.norm1.gains.copy_(gains)
    expected = F.rms_norm(values, (32,), weight=gains.bfloat16())
    torch.testing.assert_close(reference.norm1(values), expected, atol=0, rtol=0)
    torch.testing.assert_close(
        hyper.norm1(values), (F.rms_norm(values.float(), (32,)) * gains).bfloat16(), atol=0, rtol=0
    )
    assert not torch.equal(hyper.norm1(values), expected)
