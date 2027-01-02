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

"""River-1 short convolution, normalization, multi-stream residuals and Engram memory."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh
from torch.utils.checkpoint import checkpoint

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_8_flash_next.engram import Qwen3_8_FlashNextEngramTableConfig
from nemo_automodel.components.models.river1 import layers
from nemo_automodel.components.models.river1.backend import River1BackendConfig
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.engram import River1Engram
from nemo_automodel.components.models.river1.layers import (
    River1FinalBlock,
    River1GatedRMSNorm,
    River1MHC,
    River1ShortConv,
)
from nemo_automodel.components.models.river1.mhc import tile_mhc_available


@pytest.mark.cpu_only
def test_short_conv_matches_independent_documents_and_gradients():
    torch.manual_seed(12)
    module = River1ShortConv(3, 4)
    with torch.no_grad():
        for tap in module.weight:
            tap.normal_()
    x = torch.randn(2, 7, 3, requires_grad=True)
    docs = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 1, 1]])
    y = module(x, docs)
    for row, boundary in enumerate((2, 5)):
        for start, end in ((0, boundary), (boundary, 7)):
            for pos in range(start, end):
                expected = sum(x[row, pos - k] * module.weight[k] for k in range(min(pos - start + 1, 4)))
                torch.testing.assert_close(y[row, pos], expected)
    y[docs == 1].square().sum().backward()
    assert torch.count_nonzero(x.grad[docs == 0]) == 0
    assert all(tap.grad.abs().sum() > 0 for tap in module.weight)


@pytest.mark.cpu_only
@pytest.mark.parametrize("simplex", [True, False])
def test_mhc_matches_scalar_stream_equations(simplex):
    torch.manual_seed(19)
    cfg = River1Config(mhc_pre_simplex=simplex, mhc_pre_softcap=1.25, mhc_post_softcap=0.75)
    cfg.hidden_size = 3
    cfg.mhc_streams = 2
    cfg.mhc_sinkhorn_iters = 3
    module = River1MHC(cfg)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_()
    x = torch.randn(2, 4, 2, 3, requires_grad=True)
    branch = torch.randn(2, 4, 3, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        read, post, comb = module(x)
        y = module.post(x, branch, post, comb)
    assert comb.dtype == post.dtype == torch.float32
    for b in range(2):
        for s in range(4):
            streams = x[b, s].double()
            flat = streams.flatten()
            projected = module.projection.double().mv(flat) / (flat.square().mean() + cfg.layer_norm_eps).sqrt()
            p = projected[:2] * module.scale[0] + module.pre_bias
            p = p.softmax(0) if simplex else (p / (1 + (p / 1.25).square()).sqrt()).sigmoid() + cfg.mhc_eps
            q = projected[2:4] * module.scale[1] + module.post_bias
            q = 2 * (q / (1 + (q / 0.75).square()).sqrt()).sigmoid()
            matrix = projected[4:].reshape(2, 2) * module.scale[2] + module.residual_bias
            matrix = matrix.softmax(1) + cfg.mhc_eps
            for i in range(5):
                matrix = matrix / (matrix.sum(i % 2, keepdim=True) + cfg.mhc_eps)
            expected = matrix.T @ streams + torch.outer(q, branch[b, s].double())
            torch.testing.assert_close(read[b, s], (p @ streams).float())
            torch.testing.assert_close(y[b, s], expected.float())
    (read.square().sum() + y.square().sum()).backward()
    assert all(param.grad.abs().sum() > 0 for param in module.parameters())
    assert x.grad.abs().sum() > 0 and branch.grad.abs().sum() > 0


@pytest.mark.cpu_only
def test_gated_norm_and_readout():
    torch.manual_seed(33)
    cfg = River1Config()
    cfg.hidden_size = 5
    cfg.mhc_streams = 2
    cfg.gated_norm_rank = 3
    cfg.gated_norm_sites = ["readout"]
    cfg.mhc_pre_simplex = True
    module = River1FinalBlock(cfg)
    embed = River1GatedRMSNorm(5, cfg.layer_norm_eps, 3)
    x = torch.randn(2, 3, 2, 5, requires_grad=True)
    for block, activations in [(module, x), (embed, x[:, :, 0])]:
        if block is module:
            flat = x.flatten(-2)
            logits = (flat @ module.mhc.projection.T) / (
                flat.square().mean(-1, keepdim=True) + cfg.layer_norm_eps
            ).sqrt()
            pre = (logits * module.mhc.scale + module.mhc.bias).softmax(-1)
            h = torch.einsum("bsn,bsnh->bsh", pre, x)
        else:
            h = activations
        normalized = h / (h.square().mean(-1, keepdim=True) + cfg.layer_norm_eps).sqrt() * block.norm.weight
        reduced = normalized @ block.gated_norm.w_down
        expected = normalized * ((reduced * reduced.sigmoid()) @ block.gated_norm.w_up).sigmoid()
        output = block(activations)
        torch.testing.assert_close(output, expected)
        output.square().sum().backward()
        assert all(parameter.grad.abs().sum() > 0 for parameter in block.parameters())


def _check_conv_halo(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        mesh = DeviceMesh.from_group(dist.group.WORLD, device_type="cpu")
        torch.manual_seed(8)
        conv = River1ShortConv(3, 4)
        for weight in conv.weight:
            torch.nn.init.normal_(weight)
        # The first document spans the seam; the second row starts a new document there.
        docs = torch.tensor([[0, 0, 0, 1], [0, 0, 1, 1]])
        full = torch.randn(2, 4, 3, requires_grad=True)
        expected = conv(full, docs)
        expected.square().sum().backward()
        shard = slice(rank * 2, rank * 2 + 2)
        local = full[:, shard].detach().requires_grad_()
        conv.cp_mesh = mesh
        observed = conv(local, docs)
        torch.testing.assert_close(observed, expected[:, shard])
        observed.square().sum().backward()
        torch.testing.assert_close(local.grad, full.grad[:, shard])
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.timeout(120)
def test_short_conv_halo_and_remote_backward(tmp_path: Path) -> None:
    mp.spawn(_check_conv_halo, args=(f"file://{tmp_path / 'rdzv'}",), nprocs=2, join=True)


def test_mhc_selection(monkeypatch, tiny_config):
    assert not River1MHC(tiny_config, BackendConfig()).use_tile
    assert not River1MHC(tiny_config, River1BackendConfig()).use_tile
    with pytest.raises(ValueError, match="mHC implementation"):
        River1BackendConfig(mhc="invalid")
    monkeypatch.setattr(layers, "tile_mhc_available", lambda: False)
    with pytest.raises(RuntimeError, match="TileKernels"):
        River1MHC(tiny_config, River1BackendConfig(mhc="tile_kernels"))


@pytest.mark.skipif(not torch.cuda.is_available() or not tile_mhc_available(), reason="requires CUDA and TileKernels")
def test_tile_mhc_recompute_and_independent_gradients():
    torch.manual_seed(703)
    config = River1Config()
    reference = River1MHC(config).cuda()
    optimized = River1MHC(config, River1BackendConfig(mhc="tile_kernels")).cuda()
    with torch.no_grad():
        # Asymmetric coefficients make the orientation of the transport matrix observable.
        reference.residual_bias.normal_()
        reference.pre_bias.normal_()
        reference.post_bias.normal_()
        reference.scale.fill_(0.4)
    optimized.load_state_dict(reference.state_dict())
    x = torch.randn(1, 64, 4, config.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    branch = torch.randn_like(x[:, :, 0], requires_grad=True)
    # Strided gradient and expanded gradient exercise both fused backward entry points.
    dy = torch.randn_like(x).view(1, 64, -1, 4).transpose(-1, -2)
    dr = torch.randn_like(branch[:, :1]).expand_as(branch)

    def evaluate(module, recompute):
        def apply(residual, update):
            read, post, comb = module(residual)
            return read, module.post(residual, update, post, comb)

        outputs = checkpoint(apply, x, branch, use_reentrant=False) if recompute else apply(x, branch)
        gradients = torch.autograd.grad(outputs, (x, branch, *module.parameters()), (dr, dy))
        return (*outputs, *gradients)

    expected = evaluate(reference, False)
    for recompute in (False, True):
        result = evaluate(optimized, recompute)
        for actual, target in zip(result, expected, strict=True):
            assert target.norm() > 0
            assert (actual.float() - target.float()).norm() < 0.005 * target.float().norm()
        assert not hasattr(x.untyped_storage(), "grad_from_mhc_post")


def _engram(rows: int, *, smooth: bool = True) -> River1Engram:
    config = River1Config(
        vocab_size=12,
        hidden_size=4,
        mhc_streams=2,
        numerical_contract={"engram_gate_smooth": smooth},
        engram_config={"dim": 3, "heads": 1, "max_ngram": 4, "layers": [1], "table_rows": {"1": rows}},
    )
    return River1Engram(config, 1)


@pytest.mark.cpu_only
def test_asset_must_match_checkpoint_geometry(engram_asset: Path) -> None:
    with pytest.raises(ValueError, match="row count"):
        _engram(24).attach_asset(engram_asset)
    asset = json.loads(engram_asset.read_text())
    asset["token_map"].pop()
    engram_asset.write_text(json.dumps(asset))
    with pytest.raises(ValueError, match="token map"):
        _engram(23).attach_asset(engram_asset)


@pytest.mark.cpu_only
def test_hash_vectors_from_released_asset(released_engram_asset: Path) -> None:
    with torch.device("meta"):
        module = _engram(733337300)
    module.attach_asset(released_engram_asset)
    tokens = torch.tensor([[1, 2, 3], [1, 2, 3]])
    docs = torch.tensor([[0, 0, 0], [0, 1, 0]])
    expected = torch.tensor([[7746679, 258129655, 514121169], [5807859, 259491933, 491979512]])
    torch.testing.assert_close(module.addresses(tokens, docs)[:, -1], expected)


@pytest.mark.cpu_only
@pytest.mark.parametrize("smooth", [True, False])
def test_gate_and_gradients(engram_asset: Path, smooth: bool) -> None:
    torch.manual_seed(157)
    module = _engram(23, smooth=smooth).float()
    module.attach_asset(engram_asset)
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
        module = _engram(23)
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


@pytest.mark.cpu_only
@pytest.mark.timeout(120)
def test_unpadded_owner_lookup_and_backward(tmp_path: Path) -> None:
    mp.spawn(_uneven_owners, args=(f"file://{tmp_path / 'rdzv'}",), nprocs=2, join=True)


@pytest.mark.cpu_only
def test_cp_engram_looks_up_only_local_suffixes(engram_asset: Path) -> None:
    module = _engram(23).float()
    module.attach_asset(engram_asset)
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
