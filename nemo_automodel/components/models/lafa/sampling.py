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
#
# Provenance: the Lafa draws are adapted from large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at
# commit 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   src/lafa/flow_model.py (FlowModelWrapper: _sample_noise lines 248-249, _warp_active and _sample_t_units lines
#     361-369, the time and noise draws of _prepare_flow_input lines 614-628, _use_self_cond_this_step lines 854-866)
# Changes: the draws come from the recipe's per-sample generators, so they depend on the step and the sample's place
# in the global batch alone.

"""The random draws of Lafa training: flow times, noise and the self-conditioning coin."""

from __future__ import annotations

from typing import NamedTuple

import torch

from nemo_automodel.components.models.lafa.settings import LafaModelSettings

# The original's self-conditioning coin: torch.rand(1) of a CPU generator seeded with this plus the step.
_SELF_COND_SEED = 0x5C0FF


class LafaFlowDraw(NamedTuple):
    """The random inputs of one Lafa training forward.

    Attributes:
        noise: Float32 Tensor of shape [batch, sequence, hidden]: Gaussian noise of standard deviation
            ``noise_sigma * noise_scale_mult``.
        t: Float32 Tensor of shape [batch, sequence]: the flow time of each position.
    """

    noise: torch.Tensor
    t: torch.Tensor


class LafaFitDraw(NamedTuple):
    """The random inputs of one time-warper estimation forward.

    Attributes:
        noise: Float32 Tensor of shape [batch, sequence, hidden], as in :class:`LafaFlowDraw`.
        t: Float32 Tensor of shape [batch, blocks]: the uniform time of each block's anchor position.
        anchor: Long Tensor of shape [batch, blocks]: each block's anchor position, in ``[0, bd_size)``.
    """

    noise: torch.Tensor
    t: torch.Tensor
    anchor: torch.Tensor


def draw_flow_inputs(
    input_ids: torch.Tensor,
    generators: list[torch.Generator],
    *,
    step: int,
    settings: LafaModelSettings,
    time_warp_start_step: int,
) -> LafaFlowDraw:
    """Draw the noise and the flow times of a micro-batch, one sample at a time.

    Per sample, one uniform quantile per block, then the noise. Before ``time_warp_start_step`` the quantile is
    the block's time at every position; from then on the time warper maps it to a time for each position.

    Args:
        input_ids: Token ids, Long Tensor of shape [batch, sequence]; ``sequence`` is a positive multiple of
            ``bd_size``.
        generators: One seeded generator per row, on ``input_ids``' device.
        step: The optimizer step.
        settings: The block size, the hidden size, the noise scale and the time warper.
        time_warp_start_step: The first step that samples the warper.

    Returns:
        The draws; see :class:`LafaFlowDraw`.

    Raises:
        ValueError: If there is not one generator per row.
    """
    batch_size, length = input_ids.shape
    if len(generators) != batch_size:
        raise ValueError(f"Expected one generator per row ({batch_size}), got {len(generators)}.")
    warp_active = step >= time_warp_start_step
    quantiles, noises = [], []
    for generator in generators:
        quantiles.append(torch.rand(length // settings.block_size, generator=generator, device=input_ids.device))
        noises.append(
            torch.randn(1, length, settings.hidden_size, generator=generator, device=input_ids.device)
            * settings.noise_std
        )
    quantile = torch.cat(quantiles)  # [batch * blocks]
    # The warper is sampled once for all rows: each call builds its histograms anew.
    if warp_active:
        t = settings.time_warper.sample_coupled(quantile).to(input_ids.device)  # [batch * blocks, block_size]
    else:
        t = quantile.unsqueeze(-1).expand(-1, settings.block_size)
    return LafaFlowDraw(noise=torch.cat(noises), t=t.reshape(batch_size, length))


def draw_fit_inputs(
    input_ids: torch.Tensor, generators: list[torch.Generator], *, settings: LafaModelSettings
) -> LafaFitDraw:
    """Draw the inputs of one time-warper estimation forward, one sample at a time.

    Per sample: a uniform time and a random anchor position for each block, then the noise.

    Args:
        input_ids: Token ids, Long Tensor of shape [batch, sequence]; ``sequence`` is a positive multiple of
            ``bd_size``.
        generators: One seeded generator per row, on ``input_ids``' device.
        settings: The block size, the hidden size, the noise scale and the time warper.

    Returns:
        The draws; see :class:`LafaFitDraw`.

    Raises:
        ValueError: If there is not one generator per row.
    """
    batch_size, length = input_ids.shape
    if len(generators) != batch_size:
        raise ValueError(f"Expected one generator per row ({batch_size}), got {len(generators)}.")
    num_blocks, device = length // settings.block_size, input_ids.device
    times, anchors, noises = [], [], []
    for generator in generators:
        times.append(torch.rand(1, num_blocks, generator=generator, device=device))
        anchors.append(torch.randint(0, settings.block_size, (1, num_blocks), generator=generator, device=device))
        noises.append(
            torch.randn(1, length, settings.hidden_size, generator=generator, device=device) * settings.noise_std
        )
    return LafaFitDraw(noise=torch.cat(noises), t=torch.cat(times), anchor=torch.cat(anchors))


def self_condition_this_step(step: int, sc_drop_rate: float) -> bool:
    """Return the original's self-conditioning coin for ``step``: the same on every rank and micro-batch."""
    generator = torch.Generator().manual_seed(_SELF_COND_SEED + step)
    return torch.rand(1, generator=generator).item() > sc_drop_rate
