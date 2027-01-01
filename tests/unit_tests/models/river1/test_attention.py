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

import cmath
import math
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.models.river1.attention import _rotary_angles, _rotate, _ssmax, _visible

pytestmark = pytest.mark.cpu_only


def test_released_rotary_table_and_adjacent_channels():
    positions = [0, 1, 4095, 32767, 1048575]
    width = 64
    angles = _rotary_angles(torch.tensor([positions]), width, 10000)
    x = torch.randn(1, len(positions), 2, 128, generator=torch.Generator().manual_seed(9))
    actual = _rotate(x, angles.cos().float().unsqueeze(2), angles.sin().float().unsqueeze(2))
    expected = x.clone()
    for row, pos in enumerate(positions):
        for pair in range(width // 2):
            frequency = 1 / math.pow(10000, pair / (width // 2))
            phase = cmath.rect(1, pos * frequency)
            for head in range(2):
                index = 2 * pair
                value = complex(*x[0, row, head, index : index + 2].tolist()) * phase
                expected[0, row, head, index : index + 2] = torch.tensor([value.real, value.imag])
    torch.testing.assert_close(actual, expected, atol=3e-7, rtol=1e-6)

    # Inject the half-split pairing used by other model families.
    left, right = x[..., :width].chunk(2, dim=-1)
    cosine, sine = angles.cos().float().unsqueeze(2), angles.sin().float().unsqueeze(2)
    wrong = torch.cat((left * cosine - right * sine, right * cosine + left * sine, x[..., width:]), dim=-1)
    assert torch.equal(wrong[:, 0], expected[:, 0])
    for row in range(1, len(positions)):
        assert (wrong[:, row] - expected[:, row]).abs().max() > 0.1


@pytest.mark.parametrize("window, first_key", [(3, 2), (None, 0)])
def test_document_and_window_visibility(window, first_key):
    positions = torch.tensor([[0, 1, 2, 3, 4, 0, 1]])
    docs = torch.tensor([[0, 0, 0, 0, 0, 1, 1]])
    mask = _visible(positions, docs, window)[0, 0]
    assert mask[4].nonzero().flatten().tolist() == list(range(first_key, 5))
    shard = _visible(positions, docs, window, slice(3, 7))
    assert shard.shape == (1, 1, 4, 7)
    torch.testing.assert_close(shard[0, 0], mask[3:])
    assert mask[5].nonzero().flatten().tolist() == [5]
    assert mask[6].nonzero().flatten().tolist() == [5, 6]


@pytest.mark.parametrize("clipped", [False, True])
def test_ssmax_restarts_at_each_document(clipped):
    positions = torch.tensor([[7, 9010, 9011, 15155], [0, 6144, 0, 6144]])
    docs = torch.tensor([[0, 0, 1, 1], [3, 3, 4, 4]])
    expected = torch.tensor([[0, 9003, 0, 6144], [0, 6144, 0, 6144]], dtype=torch.float64)
    expected = 1 + (expected + 1) / 2048
    if clipped:
        expected = torch.maximum(expected / 3, torch.ones_like(expected))
    torch.testing.assert_close(_ssmax(positions, docs, clipped)[:, :, 0, 0], expected.pow(0.1).float())


def _tiny_attention(layer: int, backend: str, kernel_size: int = 4, *, use_lora_projections: bool = False):
    from nemo_automodel.components.models.common.utils import BackendConfig
    from nemo_automodel.components.models.river1.attention import River1Attention
    from nemo_automodel.components.models.river1.config import River1Config

    config = River1Config(
        use_lora_projections=use_lora_projections,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        head_dim=8,
        rotary_dim=4,
        local_kv_heads=2,
        global_kv_heads=1,
        global_mla_head_dim=8,
        global_mla_kv_heads=1,
        global_mla_latent_dim=12,
        sliding_window=3,
        short_conv_kernel=kernel_size,
        gated_norm_rank=4,
    )
    module = River1Attention(config, layer, BackendConfig(attn=backend)).float()
    generator = torch.Generator().manual_seed(13)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.uniform_(-0.4, 0.4, generator=generator)
    return module


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("backend", ["sdpa", "eager"])
def test_attention_branch_packed_output_and_gradient(layer: int, backend: str) -> None:
    module = _tiny_attention(layer, backend)
    generator = torch.Generator().manual_seed(7)
    read = torch.randn(2, 11, 32, generator=generator, requires_grad=True)
    docs = torch.tensor([[0] * 5 + [1] * 6]).expand(2, -1)
    positions = torch.tensor([list(range(5)) + list(range(6))]).expand_as(docs)
    actual = module(read, positions, docs)
    for region in (slice(0, 5), slice(5, 11)):
        solo = module(read[:, region], positions[:, region], docs[:, region])
        torch.testing.assert_close(actual[:, region], solo, atol=1e-6, rtol=1e-5)
    changed = read.detach().clone()
    changed[:, :5] *= -1
    torch.testing.assert_close(module(changed, positions, docs)[:, 5:], actual[:, 5:], atol=0, rtol=0)
    actual[:, 5:].square().sum().backward()
    assert torch.count_nonzero(read.grad[:, :5]) == 0
    assert torch.count_nonzero(read.grad[:, 5:]) > 0


def _compare_cp_shards(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        torch.set_num_threads(1)
        mesh = DeviceMesh("cpu", [0, 1])
        shard = slice(rank * 4, (rank + 1) * 4)
        # The first document crosses ranks; the second resets inside rank 1.
        docs = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1]])
        positions = torch.tensor([[0, 1, 2, 3, 4, 5000, 0, 1]])
        for layer in (0, 1):
            for backend in ("sdpa", "eager"):
                # A single tap isolates KV communication from convolution halo exchange.
                module = _tiny_attention(layer, backend, kernel_size=1)
                gen = torch.Generator().manual_seed(42)
                read = torch.randn(1, 8, 32, generator=gen, requires_grad=True)
                weight = torch.randn(1, 8, 32, generator=gen)
                expected = module(read, positions, docs)
                (expected * weight).sum().backward()
                module.setup_cp_attention(mesh)
                local = read.detach()[:, shard].clone().requires_grad_()
                actual = module(local, positions, docs)
                torch.testing.assert_close(actual, expected[:, shard], atol=1e-6, rtol=1e-5)
                (actual * weight[:, shard]).sum().backward()
                torch.testing.assert_close(local.grad, read.grad[:, shard], atol=1e-6, rtol=1e-5)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_cp_queries_match_full_attention_with_remote_kv_gradients(tmp_path: Path) -> None:
    mp.spawn(
        _compare_cp_shards,
        args=((tmp_path / "cp").as_uri(),),
        nprocs=2,
    )


@pytest.mark.parametrize("layer", [0, 1])
def test_native_lora_projection_training(layer: int) -> None:
    from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules

    base = _tiny_attention(layer, "eager")
    model = _tiny_attention(layer, "eager", use_lora_projections=True)
    targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if model.is_mla:
        targets.append("c_proj")
    state = base.state_dict()
    for target in targets:
        state[target + ".weight"] = state.pop("w_" + target[0]).T
    model.load_state_dict(state, strict=True)
    assert sum(p.numel() for p in base.parameters()) == sum(p.numel() for p in model.parameters())

    torch.manual_seed(72)
    read = torch.randn(2, 11, 32)
    docs = torch.zeros((2, 11), dtype=torch.long)
    positions = torch.arange(11).expand_as(docs)
    expected = base(read, positions, docs).detach()
    torch.testing.assert_close(model(read, positions, docs), expected)
    config = PeftConfig(target_modules=targets, dim=2, alpha=2, lora_dtype=torch.float32)
    assert apply_lora_to_linear_modules(model, config) == len(targets)
    torch.testing.assert_close(model(read, positions, docs), expected)
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    assert set(trainable) == {f"{target}.lora_{side}.weight" for target in targets for side in ("A", "B")}
    before = {name: param.detach().clone() for name, param in trainable.items()}
    optimizer = torch.optim.SGD(trainable.values(), lr=0.1)
    for _ in range(2):  # Zero-initialized B starts passing gradients to A after one update.
        optimizer.zero_grad(set_to_none=True)
        model(read, positions, docs).square().sum().backward()
        optimizer.step()
    for name, param in trainable.items():
        assert param.grad.isfinite().all() and param.grad.count_nonzero() > 0, name
        assert not torch.equal(param, before[name]), name
    assert not torch.equal(model(read, positions, docs), expected)
