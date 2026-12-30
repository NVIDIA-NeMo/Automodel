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

"""Compare packed CP exchanges to unpartitioned causal attention in float32."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from nemo_automodel.components.models.dory.head_exchange_cp import Halo, HeadExchange, PairedHeads, TokenExchange

pytestmark = pytest.mark.cpu_only


def _attention(q: Tensor, k: Tensor, v: Tensor, offsets: Tensor, window: int | None) -> Tensor:
    """Small independent reference with a per-document causal mask and grouped queries."""
    index = torch.arange(q.size(0))
    docs = torch.bucketize(index, offsets[1:], right=True)
    distance = index[:, None] - index
    keep = (docs[:, None] == docs) & (distance >= 0)
    if window is not None:
        keep &= distance <= window
    ratio = q.size(1) // k.size(1)
    scores = torch.einsum("thd,shd->hts", q, k.repeat_interleave(ratio, 1)) / q.size(2) ** 0.5
    probs = scores.masked_fill(~keep, -torch.inf).softmax(-1)
    return torch.einsum("hts,shd->thd", probs, v.repeat_interleave(ratio, 1))


def _compare(
    group: dist.ProcessGroup,
    boundaries: list[int],
    window: int | None,
    pair: PairedHeads | None = None,
    kv: int = 4,
    replay: bool = False,
) -> None:
    """Check contiguous token ownership, projection gradients and an optimizer update against CP1."""
    torch.manual_seed(31)
    p, rank = group.size(), group.rank()
    n = boundaries[-1] // p
    rows = slice(rank * n, (rank + 1) * n)
    offsets = torch.tensor(boundaries, dtype=torch.int32)
    x = torch.randn(boundaries[-1], 7)
    upstream = torch.randn(boundaries[-1], 8, 4)
    # A suffix and a masked document exercise uneven label ownership.
    upstream[: boundaries[1] + 1].zero_()
    torch.manual_seed(83)
    weight = torch.randn(7, (8 + 2 * kv) * 4, requires_grad=True)
    ref = weight.detach().clone().requires_grad_()
    local = x[rows].clone().requires_grad_()
    full = x.clone().requires_grad_()
    expected = _attention(*(full @ ref).view(-1, 8 + 2 * kv, 4).split((8, kv, kv), 1), offsets, window)
    expected.backward(upstream)

    q, k, v = (local @ weight).view(-1, 8 + 2 * kv, 4).split((8, kv, kv), 1)
    if window is None:

        def full_attention(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
            selected_group = pair.group if pair is not None else group
            cuts = pair.offsets if pair is not None else offsets
            heads = HeadExchange.apply(selected_group, pair, query, key, value)
            return TokenExchange.apply(selected_group, pair, _attention(*heads, cuts, None))

        if replay:
            from torch.utils.checkpoint import checkpoint

            output = checkpoint(full_attention, q, k, v, use_reentrant=False)
        else:
            output = full_attention(q, k, v)
    else:
        halo = Halo(group, boundaries, window, torch.device("cpu"))
        output = halo.trim(_attention(*halo.expand(q, k, v), halo.offsets, window).flatten(1)).view_as(q)
    output.backward(upstream[rows])
    assert weight.grad is not None and ref.grad is not None
    assert full.grad is not None and local.grad is not None
    # Each reference pack is replicated on p ranks. Match a global sum of local gradients.
    dist.all_reduce(weight.grad)
    if p < dist.get_world_size():
        dist.all_reduce(ref.grad)
        ref.grad.div_(p)
    torch.testing.assert_close(output, expected[rows])
    torch.testing.assert_close(local.grad, full.grad[rows], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(weight.grad, ref.grad, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(weight.grad.norm(), ref.grad.norm())
    torch.optim.SGD([weight, ref], lr=0.01).step()
    torch.testing.assert_close(weight, ref)


def _worker(rank: int, url: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=url, world_size=4, rank=rank)
    try:
        group = dist.group.WORLD
        assert group is not None
        _check_offsets(group)
        # Aligned cuts, a window crossing more than one peer, and cuts inside documents.
        for boundaries in ([0, 8, 16, 24, 32], [0, 2, 29, 32], [0, 8, 24, 40], [0, 10, 16, 32]):
            for window in (None, 3, 12):
                _compare(group, boundaries, window)
        # Two data replicas choose different pack lengths and attention costs.
        mesh = dist.init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "cp"))
        for window in (None, 5):
            _compare(mesh["cp"].get_group(), [0, 6, 32] if rank < 2 else [0, 8, 16, 20], window)
        for ranks in ([[0, 1], [2, 3]], [[0, 2], [1, 3]], [[0, 3], [1, 2]]):
            layout = dist.device_mesh.DeviceMesh("cpu", ranks, mesh_dim_names=("dp", "cp"))
            cp = layout["cp"].get_group()
            boundaries = [0, 6, 32] if rank in ranks[0] else [0, 8, 16, 20]
            cuts = torch.tensor(boundaries, dtype=torch.int32)
            assert PairedHeads.plan(group, cp, cuts, boundaries, 2, 1000) is None
            pair = PairedHeads.plan(group, cp, cuts, boundaries, 2, 500)
            assert pair is not None and pair.same_loops
            assert pair.offsets.tolist() == [0, 6, 32, 40, 48, 52]
            assert pair.splits == [16 if i in ranks[0] else 10 for i in range(4)]
            for kv in (2, 4):
                for replay in (False, True):
                    _compare(cp, boundaries, None, pair, kv, replay)
            mismatch = PairedHeads.plan(group, cp, cuts, boundaries, 1 if rank in ranks[0] else 2, 500)
            assert mismatch is not None and not mismatch.same_loops
            with pytest.raises(ValueError, match="CP peers"):
                PairedHeads.plan(group, cp, cuts, boundaries, 1 + rank, 500)
    finally:
        dist.destroy_process_group()


def test_head_exchange_cp_matches_unsharded_attention(tmp_path: Path) -> None:
    """Run on CPU with four ranks, including peers with no local overlaps."""
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4)


def _check_offsets(group: dist.ProcessGroup) -> None:
    """Clip the overlap to its document and align the left edge relative to that document."""
    if group.rank() != 2:
        return
    short = Halo(group, [0, 8, 16, 24, 32], 1024, torch.device("cpu"))
    assert not short.active and short.longest == 1026 and short.total == 8
    q = torch.randn(8, 4, 16)
    k, v = torch.randn(2, 8, 2, 16)
    expanded = short.expand(q, k, v)
    assert all(x is y for x, y in zip(expanded, (q, k, v), strict=True))
    out = q.flatten(1)
    assert short.trim(out) is out
    halo = Halo(group, [0, 80, 12288], 1024, torch.device("cpu"))
    assert (6144 - halo.prefix - 80) % 320 == 0
    assert 1024 <= halo.prefix < 1024 + 320
    assert halo.total == 3072 + halo.prefix + 1024
    with pytest.raises(ValueError, match="divisible"):
        Halo(group, [0, 13], 8, torch.device("cpu"))
    with pytest.raises(ValueError, match="increasing"):
        Halo(group, [0, 3, 3, 8], 8, torch.device("cpu"))
