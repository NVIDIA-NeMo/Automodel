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

from nemo_automodel.components.distributed.cp_vision_frame_shard import (
    CpVisionFrameShardingConfig,
    maybe_distribute_visual,
    reset_cp_vision_group,
    set_cp_vision_group,
)
from nemo_automodel.components.models.inkling2.vision import Inkling2VisionEncoder

from .test_multimodal import vision_config

# (rows, columns) of every image in a pack.
PACKS = {
    "one-image": [(2, 3)],
    "fewer-than-ranks": [(1, 2), (3, 1)],
    "uneven": [(5, 4), (1, 1), (1, 1), (2, 3), (1, 1), (3, 2), (1, 2)],
}


def _images(sizes: list[tuple[int, int]], seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 patches [patches, 2, 40, 40, 3] and integer grids [images, 3] for the image sizes."""
    grid = torch.tensor([[1, h, w] for h, w in sizes])
    generator = torch.Generator().manual_seed(seed)
    patches = torch.randn(int(grid.prod(-1).sum()), 2, 40, 40, 3, generator=generator).bfloat16()
    return patches, grid


def _worker(rank: int, rendezvous: str, dp: int, cp: int) -> None:
    """Each DP lane encodes its own pack; every CP peer backpropagates only its slice of the features."""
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
        # As for a trainable encoder: all DP and CP peers issue the same number of image calls.
        encoder.image_cp_mesh = mesh[("dp", "cp")]._flatten("dp_cp")
        calls = []
        encoder.backbone.register_forward_pre_hook(lambda module, args, kwargs: calls.append(kwargs), with_kwargs=True)
        names = list(PACKS)
        for index in range(len(names)):
            packs = [PACKS[names[(index + lane) % len(names)]] for lane in range(dp)]
            lane, peer = mesh["dp"].get_local_rank(), mesh["cp"].get_local_rank()
            expected_grads = [torch.zeros_like(p) for p in reference.parameters()]
            for owner, sizes in enumerate(packs):
                features = reference(*_images(sizes, 11 + owner))
                weights = torch.randn(features.shape, generator=torch.Generator().manual_seed(3))
                grads = torch.autograd.grad((features * weights).sum(), list(reference.parameters()))
                expected_grads = [total + grad for total, grad in zip(expected_grads, grads)]
                if owner == lane:
                    expected, local_weights = features.detach(), weights
            encoder.zero_grad(set_to_none=True)
            calls.clear()
            token = set_cp_vision_group(
                mesh["cp"].get_group(),
                config=CpVisionFrameShardingConfig(enabled=True, min_tokens=0, min_frames=0),
            )
            try:
                output = maybe_distribute_visual(
                    encoder, *_images(packs[lane], 11 + lane), encodes_frames_separately=True
                )
            finally:
                reset_cp_vision_group(token)
            actual = output.pooler_output
            case = f"packs={packs} rank={rank}"
            torch.testing.assert_close(actual, expected, msg=lambda error, case=case: f"{case}: {error}")
            # The images were really split, without padding images: a peer never encodes a whole pack of several.
            assert len(calls) <= max(1, max(len(sizes) for sizes in packs) - cp + 1), (case, len(calls))
            begin, end = (len(expected) * (peer + step) // cp for step in (0, 1))
            (actual[begin:end] * local_weights[begin:end]).sum().backward()
            for (name, parameter), target in zip(encoder.named_parameters(), expected_grads):
                grad = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
                dist.all_reduce(grad)
                torch.testing.assert_close(
                    grad, target, rtol=1e-4, atol=1e-5, msg=lambda error, name=name: f"{case} {name}: {error}"
                )
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(180)
@pytest.mark.parametrize("dp,cp", [(1, 2), (1, 4), (2, 2)])
def test_split_images_match_the_whole_pack(tmp_path: Path, dp: int, cp: int) -> None:
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"), dp, cp), nprocs=dp * cp, join=True)
