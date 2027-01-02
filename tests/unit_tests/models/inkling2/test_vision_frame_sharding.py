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

"""Splitting a pack's images over CP ranks returns the same features and gradients."""

import copy
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from nemo_automodel.components.distributed.cp_vision_frame_shard import (
    CpVisionFrameShardingConfig,
    reset_cp_vision_group,
    set_cp_vision_group,
)
from nemo_automodel.components.distributed.multimodal_fsdp import (
    apply_vision,
    configure_vision_fsdp,
    register_vision_tower,
    vision_batches,
)
from nemo_automodel.components.models.inkling2 import vision
from nemo_automodel.components.models.inkling2.vision import Inkling2VisionEncoder

from .test_multimodal import vision_config

# (rows, columns) of every image in a pack.
PACKS = {
    "text-only": [],
    "one-image": [(2, 3)],
    "fewer-than-ranks": [(1, 2), (3, 1)],
    "uneven": [(5, 4), (1, 1), (1, 1), (2, 3), (1, 1), (3, 2), (1, 2)],
}


def _images(sizes: list[tuple[int, int]], seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 patches [patches, 2, 40, 40, 3] and integer grids [images, 3] for the image sizes."""
    grid = torch.tensor([[1, h, w] for h, w in sizes], dtype=torch.long).reshape(-1, 3)
    generator = torch.Generator().manual_seed(seed)
    patches = torch.randn(int(grid.prod(-1).sum()), 2, 40, 40, 3, generator=generator).bfloat16()
    return patches, grid


def test_images_encoded_together_match_one_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every layer runs once for a pack; mixed sizes, equal lengths in other shapes and any order agree."""
    torch.manual_seed(5)
    encoder = Inkling2VisionEncoder(vision_config(), 16, dtype=torch.float32)
    calls = []
    encoder.backbone.layers[0].register_forward_pre_hook(lambda module, args: calls.append(args[2]))
    sizes = [(3, 2), (1, 1), (2, 3), (5, 4), (1, 1), (6, 1), (1, 1), (3, 2)]
    patches, grid = _images(sizes, 7)
    pieces = patches.split([h * w for h, w in sizes])
    alone = torch.cat([encoder(piece, grid[index : index + 1]) for index, piece in enumerate(pieces)])
    weights = torch.randn(alone.shape, generator=torch.Generator().manual_seed(3))
    expected = torch.autograd.grad((alone * weights).sum(), list(encoder.parameters()))
    for limit in (2048, 2):
        monkeypatch.setattr(vision, "MAX_IMAGES_PER_ATTENTION", limit)
        calls.clear()
        together = encoder(patches, grid)
        torch.testing.assert_close(together, alone)
        assert len(calls) == 1 and [tuple(batch) for batch in calls[0]] == (
            [(3, 5), (4, 25), (1, 81)] if limit > 2 else [(2, 5), (1, 5), (2, 25), (2, 25), (1, 81)]
        )
        grads = torch.autograd.grad((together * weights).sum(), list(encoder.parameters()))
        for actual, target in zip(grads, expected):
            torch.testing.assert_close(actual, target, rtol=1e-4, atol=1e-5)


def test_one_grid_row_can_describe_several_images() -> None:
    """The frame sharder pads with one (count, rows, columns) row for several same-sized images."""
    torch.manual_seed(5)
    encoder = Inkling2VisionEncoder(vision_config(), 16, dtype=torch.float32)
    patches, grid = _images([(1, 2), (1, 2), (2, 1)], 7)
    actual = encoder(patches, grid_thw=torch.tensor([[2, 1, 2], [1, 2, 1]]), return_dict=True).pooler_output
    torch.testing.assert_close(actual, encoder(patches, grid), rtol=0, atol=0)
    with pytest.raises(ValueError, match="patch counts"):
        encoder(patches, torch.tensor([[0, 1, 2], [2, 1, 2]]))


def _worker(rank: int, rendezvous: str, dp: int, cp: int) -> None:
    """Each DP lane encodes its own pack; every CP peer backpropagates only its slice of the features.

    The encoder is one FSDP unit over all peers and runs through the shared vision entry point,
    as in Inkling2ForConditionalGeneration.
    """
    torch.set_num_threads(1)
    world = dp * cp
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world, timeout=timedelta(seconds=120)
    )
    try:
        mesh = init_device_mesh("cpu", (dp, cp), mesh_dim_names=("dp", "cp"))
        torch.manual_seed(5)
        reference = Inkling2VisionEncoder(vision_config(), 16, dtype=torch.float32)
        encoder = copy.deepcopy(reference)
        register_vision_tower(encoder)
        fully_shard(encoder, mesh=mesh[("dp", "cp")]._flatten("dp_cp"), reshard_after_forward=True)
        configure_vision_fsdp(encoder)
        encoded = []
        encoder.backbone.register_forward_pre_hook(lambda module, args: encoded.append(len(args[1])))
        names = list(PACKS)
        for index in range(len(names)):
            for min_local_patch_rows in (0, 8):
                packs = [PACKS[names[(index + lane) % len(names)]] for lane in range(dp)]
                lane, peer = mesh["dp"].get_local_rank(), mesh["cp"].get_local_rank()
                expected_grads = [torch.zeros_like(p) for p in reference.parameters()]
                for owner, sizes in enumerate(packs):
                    if not sizes:
                        if owner == lane:
                            expected = local_weights = None
                        continue
                    features = reference(*_images(sizes, 11 + owner))
                    weights = torch.randn(features.shape, generator=torch.Generator().manual_seed(3))
                    grads = torch.autograd.grad((features * weights).sum(), list(reference.parameters()))
                    expected_grads = [total + grad for total, grad in zip(expected_grads, grads)]
                    if owner == lane:
                        expected, local_weights = features.detach(), weights
                encoder.zero_grad(set_to_none=True)
                encoded.clear()
                case = f"packs={packs} rows={min_local_patch_rows} rank={rank}"
                plan = vision_batches([sum(bool(sizes) for sizes in packs), 0])[0]
                patches, grid = _images(packs[lane], 11 + lane) if packs[lane] else (None, None)
                text = torch.zeros(1, max(1, 0 if expected is None else len(expected)), 16, requires_grad=True)
                mask = torch.ones(text.shape[:2], dtype=torch.bool)
                token = set_cp_vision_group(
                    mesh["cp"].get_group(),
                    config=CpVisionFrameShardingConfig(
                        enabled=True, min_tokens=0, min_frames=0, min_local_patch_rows=min_local_patch_rows
                    ),
                )
                try:
                    actual = apply_vision(encoder, text, patches, grid, mask, vision_batch=plan, cp_mesh=mesh["cp"])[0]
                finally:
                    reset_cp_vision_group(token)
                if expected is None:
                    # A text-only lane joins the FSDP collectives without encoding anything.
                    assert encoded == [], (case, encoded)
                    torch.testing.assert_close(actual, text[0], rtol=0, atol=0)
                    actual.sum().backward()
                else:
                    torch.testing.assert_close(actual, expected, msg=lambda error, case=case: f"{case}: {error}")
                    if min_local_patch_rows == 0:
                        # Really split: no peer encodes a whole pack of several images.
                        assert encoded[0] <= max(1, len(packs[lane]) - cp + 1) and len(encoded) == 1, (case, encoded)
                    begin, end = (len(expected) * (peer + step) // cp for step in (0, 1))
                    (actual[begin:end] * local_weights[begin:end]).sum().backward()
                for (name, parameter), target in zip(encoder.named_parameters(), expected_grads):
                    if not plan.image:
                        # No lane has an image, so the optimizer must skip the encoder.
                        assert parameter.grad is None, (case, name)
                        continue
                    assert parameter.grad is not None, (case, name)
                    # FSDP averages over all peers.
                    torch.testing.assert_close(
                        parameter.grad.full_tensor() * world,
                        target,
                        rtol=1e-4,
                        atol=1e-5,
                        msg=lambda error, name=name: f"{case} {name}: {error}",
                    )
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(180)
@pytest.mark.parametrize("dp,cp", [(1, 2), (1, 4), (2, 2)])
def test_split_images_match_the_whole_pack(tmp_path: Path, dp: int, cp: int) -> None:
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"), dp, cp), nprocs=dp * cp, join=True)
