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

"""EP8 real UltraEP planner and AM placement conversion; no expert dispatch required."""

import os
from datetime import timedelta
from typing import Literal

import pytest
import torch
import torch.distributed as dist


def _logical_ids(rank: int, visit: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build unequal lengths, one empty rank, one all-masked rank and individual holes."""
    source = (rank - visit) % 8
    rows = (0, 37, 503, 263, 191, 127, 89, 53)[source]
    dtype = torch.int64 if visit == 0 else torch.int32
    backing = torch.full((rows, 4), -1, dtype=dtype, device=device)
    ids = backing[:, ::2]
    first = 0 if visit == 0 else 24
    ids[:, 0] = first
    ids[:, 1] = first + 1
    ids[::5, 1] = -1
    valid = torch.arange(rows, device=device) % 11 != 0
    if source == 1:
        valid.fill_(False)
    return ids, valid


def _decode(physical: torch.Tensor, mapping: torch.Tensor, local: int, stride: int) -> torch.Tensor:
    """Invert outputs with the original owner identity and only the actual replica-slot table."""
    ep, slots = mapping.shape
    assert ((physical == -1) | ((physical >= 0) & (physical < ep * stride))).all()
    safe = physical.long().clamp_min(0)
    dest = safe // stride
    slot = safe % stride
    assert ((physical == -1) | (slot < local + slots)).all()
    replica = (physical >= 0) & (slot >= local)
    logical = dest * local + slot
    resolved = mapping[dest[replica], slot[replica] - local]
    assert (resolved >= 0).all()
    logical[replica] = resolved.long()
    return logical.masked_fill(physical == -1, -1)


@pytest.mark.skipif(
    int(os.getenv("WORLD_SIZE", "1")) != 8 or not torch.cuda.is_available(),
    reason="requires torchrun with eight CUDA ranks in one NVLink domain",
)
@pytest.mark.parametrize("transport", ("deepep", "ultraep"))
def test_ultraep_sparse_unequal_cuda(transport: Literal["deepep", "ultraep"]) -> None:
    """Check sparse input boundaries and retention of a live placement across two actual solves."""
    from nemo_automodel.components.moe.eplb_deepep import VisitBalancer, finalize_eplb

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=5))
    group = dist.group.WORLD
    assert group is not None
    rank = group.rank()
    local, slots = 4, 2
    try:
        bal = VisitBalancer(
            group,
            local,
            slots,
            (64, 128),
            (64, 64),
            compact_idle=False,
            alignment=8,
            equal_token_counts=False,
            planner="ultraep",
            transport=transport,
        )
        bal.enabled = [True]
        records = []
        for visit in range(2):
            ids, mask = _logical_ids(rank, visit, device)
            original = ids.cpu().clone()
            original_mask = mask.cpu().clone()
            physical, placement = bal.route(ids, mask)
            assert placement is not None
            # The first D2H copy must finish before AM reuses its pinned host scratch.
            bal.pool.ready.synchronize()
            mapping = placement.mapping.contiguous()
            if transport == "ultraep":
                assert placement.native_plan is not None and placement.reduction is None
                torch.testing.assert_close(bal.pool.host[:, local:], mapping.cpu())
                for tensor in placement.native_plan.maps:
                    assert tensor.is_contiguous()
            else:
                torch.testing.assert_close(bal.pool.host, mapping.cpu())
            all_maps = [torch.empty_like(mapping) for _ in range(group.size())]
            dist.all_gather(all_maps, mapping, group=group)
            records.append((ids, mask, original, original_mask, physical, placement, mapping.cpu().clone(), all_maps))

        # Both collective solves and both gathers have now completed. A write
        # through an alias to the first visit must be observable here.
        moved = torch.stack([((record[4] >= 0) & (record[4] % bal.stride >= local)).sum() for record in records])
        dist.all_reduce(moved, group=group)
        for ids, mask, original, original_mask, physical, placement, snapshot, all_maps in records:
            grid = placement.mapping.cpu()
            torch.testing.assert_close(grid, snapshot)
            assert grid.shape == (8, slots) and grid.dtype == torch.int32
            used = grid != -1
            assert ((grid[used] >= 0) & (grid[used] < 8 * local)).all()
            destinations = torch.arange(8)[:, None].expand_as(grid)
            assert (grid[used] // local != destinations[used]).all()
            for other in all_maps:
                torch.testing.assert_close(other.cpu(), snapshot)
            torch.testing.assert_close(ids.cpu(), original)
            torch.testing.assert_close(mask.cpu(), original_mask)
            wanted = original.long().masked_fill(~original_mask[:, None], -1)
            actual = physical.cpu()
            assert actual.shape == wanted.shape and torch.equal(actual == -1, wanted == -1)
            torch.testing.assert_close(_decode(actual, grid, local, bal.stride), wanted)
            picked = (actual >= 0) & (actual % bal.stride >= local)
            if picked.any():
                # Corrupt a used physical slot. Even when multiple copies of an
                # expert exist, the independent inverse must reject this layout.
                pid = int(actual[picked][0])
                broken = grid.clone()
                row, slot = divmod(pid, bal.stride)
                broken[row, slot - local] = (int(grid[row, slot - local]) + 1) % (8 * local)
                assert not torch.equal(_decode(actual, broken, local, bal.stride), wanted)
        assert (moved > 0).all(), "both visits must exercise real replica routes and the negative control"
        assert not torch.equal(records[0][6], records[1][6]), "changed hotspot must produce distinct replica tables"
        if rank == 0:
            print(
                f"EP8 sparse visits passed ({transport}); routed via replicas per visit: {moved.tolist()}", flush=True
            )
    finally:
        finalize_eplb()
        if owns_group:
            dist.destroy_process_group()


if __name__ == "__main__":
    if int(os.environ.get("WORLD_SIZE", "1")) != 8:
        raise RuntimeError("Launch with torchrun across eight ranks")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=5))
    try:
        test_ultraep_sparse_unequal_cuda("deepep")
        test_ultraep_sparse_unequal_cuda("ultraep")
    finally:
        dist.destroy_process_group()
