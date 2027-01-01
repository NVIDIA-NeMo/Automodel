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

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.models.qwen3_8_flash_next.engram import Qwen3_8_FlashNextEngramTableConfig
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.engram import River1Engram

pytestmark = pytest.mark.cpu_only


def _module(rows: int, *, smooth: bool = True) -> River1Engram:
    config = River1Config(
        vocab_size=12,
        hidden_size=4,
        mhc_streams=2,
        numerical_contract={"engram_gate_smooth": smooth},
        engram_config={"dim": 3, "heads": 1, "max_ngram": 4, "layers": [1], "table_rows": {"1": rows}},
    )
    return River1Engram(config, 1)


def _asset(path: Path, *, released: bool = False) -> Path:
    # First head for each n-gram order from the published layer 1 asset.
    primes = [30555509, 30555649, 30555809] if released else [5, 7, 11]
    offsets = [0, 244444534, 488890312] if released else [0, 5, 12]
    path.write_text(
        json.dumps(
            {
                "hash_algorithm": "splitmix64-multiplicative-xor-v1",
                "heads": 1,
                "max_ngram": 4,
                "pad_compressed_id": 79495,
                "token_map": list(range(12)),
                "layers": [
                    {
                        "layer": 1,
                        "rows": 733337300 if released else 23,
                        "multipliers": [12944562661429, 83694578352269, 937845861741, 87943676100345],
                        "primes": primes,
                        "offsets": offsets,
                    }
                ],
            }
        )
    )
    return path


def test_asset_must_match_checkpoint_geometry(tmp_path: Path) -> None:
    path = _asset(tmp_path / "engram.json")
    with pytest.raises(ValueError, match="row count"):
        _module(24).attach_asset(path)
    asset = json.loads(path.read_text())
    asset["token_map"].pop()
    path.write_text(json.dumps(asset))
    with pytest.raises(ValueError, match="token map"):
        _module(23).attach_asset(path)


def test_hash_vectors_from_released_asset(tmp_path: Path) -> None:
    with torch.device("meta"):
        module = _module(733337300)
    module.attach_asset(_asset(tmp_path / "engram.json", released=True))
    tokens = torch.tensor([[1, 2, 3], [1, 2, 3]])
    docs = torch.tensor([[0, 0, 0], [0, 1, 0]])
    expected = torch.tensor([[7746679, 258129655, 514121169], [5807859, 259491933, 491979512]])
    torch.testing.assert_close(module.addresses(tokens, docs)[:, -1], expected)


@pytest.mark.parametrize("smooth", [True, False])
def test_gate_and_gradients(tmp_path: Path, smooth: bool) -> None:
    torch.manual_seed(157)
    module = _module(23, smooth=smooth).float()
    module.attach_asset(_asset(tmp_path / "engram.json"))
    tokens = torch.tensor([[0, 3, 2, 1, 3]])
    docs = torch.tensor([[0, 0, 1, 1, 1]])
    x = torch.randn(1, 5, 2, 4, requires_grad=True)
    full = module(x, tokens, docs)
    tail = module(x[:, 2:], tokens[:, 2:], docs[:, 2:])
    torch.testing.assert_close(full[:, 2:], tail)
    # Compare to direct FP64 normalized key/query dot products.
    memory = module.table.weight[module.addresses(tokens, docs)].double().flatten(-2) @ module.wkv.double()
    k, v = memory.split((8, 4), dim=-1)
    k = k.reshape_as(x)

    def normalize(z: torch.Tensor) -> torch.Tensor:
        return z / (z.square().mean(-1, keepdim=True) + module.qk_eps).sqrt()

    dot = (normalize(x.double()) * module.q * normalize(k) * module.k).sum(-1) / 2
    logit = dot / (dot.square() + 1e-6).pow(0.25) if smooth else dot.sign() * dot.abs().clamp_min(1e-6).sqrt()
    torch.testing.assert_close(full.double(), x + logit.sigmoid().unsqueeze(-1) * v.unsqueeze(-2), atol=1e-6, rtol=1e-5)
    full[:, 2:].square().sum().backward()
    assert x.grad[:, :2].count_nonzero() == 0
    for parameter in module.parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all() and parameter.grad.count_nonzero() > 0


def _uneven_owners(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        mesh = DeviceMesh.from_group(dist.group.WORLD, device_type="cpu")
        module = _module(23)
        weight = module.bind_owner_mesh(mesh)
        start, end = ((0, 12), (12, 23))[rank]
        assert weight.shape == (23, 3) and weight.to_local().shape == (end - start, 3)
        with torch.no_grad():
            weight.to_local().copy_(torch.arange(start, end).unsqueeze(1).expand(-1, 3))
        ids = torch.tensor(([0, 12, 22, 22], [1, 11, 12, 0])[rank])
        observed = module.table(ids)
        torch.testing.assert_close(observed.float(), ids[:, None].expand(-1, 3).float())
        observed.sum().backward()
        counts = torch.bincount(torch.tensor([0, 12, 22, 22, 1, 11, 12, 0]), minlength=23)
        torch.testing.assert_close(weight.grad.to_local().float(), counts[start:end, None].expand(-1, 3).float() / 2)
        with pytest.raises(ValueError, match="divisible"):
            Qwen3_8_FlashNextEngramTableConfig(23, 3).build(process_group=dist.group.WORLD)
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(120)
def test_unpadded_owner_lookup_and_backward(tmp_path: Path) -> None:
    mp.spawn(_uneven_owners, args=(f"file://{tmp_path / 'rdzv'}",), nprocs=2, join=True)


def test_cp_engram_looks_up_only_local_suffixes(tmp_path: Path) -> None:
    module = _module(23).float()
    module.attach_asset(_asset(tmp_path / "engram.json"))
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    docs = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]])
    streams = torch.randn(1, 8, 2, 4)
    expected = module(streams, ids, docs)
    expected_rows = module.addresses(ids, docs)
    mesh = Mock(spec=DeviceMesh)
    mesh.size.return_value = 4
    module.cp_mesh = mesh
    observed_rows = []
    module.table.register_forward_pre_hook(lambda _, args: observed_rows.append(args[0]))
    for rank in range(4):
        mesh.get_local_rank.return_value = rank
        shard = slice(2 * rank, 2 * rank + 2)
        observed = module(streams[:, shard], ids, docs)
        torch.testing.assert_close(observed_rows[-1], expected_rows[:, shard])
        torch.testing.assert_close(observed, expected[:, shard])
