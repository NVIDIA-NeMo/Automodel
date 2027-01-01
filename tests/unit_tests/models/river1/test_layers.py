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

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.layers import (
    River1FinalBlock,
    River1GatedRMSNorm,
    River1MHC,
    River1ShortConv,
)

pytestmark = pytest.mark.cpu_only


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


@pytest.mark.timeout(120)
def test_short_conv_halo_and_remote_backward(tmp_path: Path) -> None:
    mp.spawn(_check_conv_halo, args=(f"file://{tmp_path / 'rdzv'}",), nprocs=2, join=True)
