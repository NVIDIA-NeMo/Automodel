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
# Provenance: the Lafa time-warper fit passes are adapted from large-flow-lms
# (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   src/lafa/flow_model.py (_warp_fit_inputs, _warp_block_fit_inputs and _warp_block_fit_once lines 693-852, and the
#     warper update of the training forward lines 1328-1365)
# Changes: the estimation forward is the model's own forward, its draws come from the recipe's per-sample generators,
# and only the per-position warper is ported.

"""Fitting Lafa's time warper to the flow losses of a training step."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.distributed import ProcessGroup
from torch.distributed.fsdp import FSDPModule

from nemo_automodel.components.models.lafa.loss import LafaLoss
from nemo_automodel.components.models.lafa.model import LafaForCausalLM, LafaOutput
from nemo_automodel.components.models.lafa.sampling import LafaFitDraw
from nemo_automodel.components.models.lafa.settings import LafaModelSettings, LafaTrainingSettings


@dataclass(frozen=True)
class LafaMicroBatch:
    """One trained micro-batch, as the time warper's update reads it. The tensors are the caller's, not copies.

    Attributes:
        input_ids: Token ids, Long Tensor of shape [batch, sequence].
        answer_mask: Bool Tensor of shape [batch, sequence].
        flow_mask: Bool Tensor of shape [batch, sequence]: the positions the flow losses count.
        t: Float32 Tensor of shape [batch, sequence]: the flow times it trained at.
        token_loss: Float32 Tensor of shape [batch, sequence]: its flow loss at each position.
    """

    input_ids: torch.Tensor
    answer_mask: torch.Tensor
    flow_mask: torch.Tensor
    t: torch.Tensor
    token_loss: torch.Tensor


def update_time_warper(
    model: LafaForCausalLM,
    batch: LafaMicroBatch,
    *,
    step: int,
    training: LafaTrainingSettings,
    settings: LafaModelSettings,
    loss_fn: LafaLoss,
    draw_fit: Callable[[int], LafaFitDraw],
    process_group: ProcessGroup | None,
) -> None:
    """Move the time warper's histograms toward the flow losses seen at each block position.

    With ``warp_uniform_est`` the losses come from extra no-grad forwards at uniform anchor times, on every
    ``warp_est_every``-th step only; otherwise they are the micro-batch's own. Every rank calls this for every
    micro-batch and updates every block position, so the reduction over the data-parallel group stays in step.
    After estimation forwards, every FSDP2 module of the model is resharded.

    Args:
        model: The model.
        batch: The micro-batch, its Tensors of shape [batch, sequence]; see :class:`LafaMicroBatch`.
        step: The optimizer step.
        training: The run's training settings.
        settings: The model's block size and the time warper.
        loss_fn: The run's loss.
        draw_fit: Draws the inputs of one estimation forward from the micro-batch's seeded stream of that number, 1
            and up; stream 0 is the training draw.
        process_group: The data-parallel group the warper's update reduces over.
    """
    if training.warp_uniform_est:
        if step % max(1, training.warp_est_every) != 0:
            return
        fits = [
            estimate_losses(model, batch, draw_fit(1 + sample), settings=settings, loss_fn=loss_fn)
            for sample in range(max(1, training.warp_est_samples))
        ]
        # A no-grad forward leaves the FSDP2 root unsharded, and no backward follows to shard it again. Until then its
        # parameters show no gradient, so gradient clipping would skip them.
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()
        times = torch.cat([fit[0] for fit in fits])
        losses = torch.cat([fit[1] for fit in fits])
        mask = batch.flow_mask.repeat(len(fits), 1)
    else:
        times, losses, mask = batch.t, batch.token_loss, batch.flow_mask
    positions = torch.arange(batch.input_ids.shape[1], device=batch.input_ids.device) % settings.block_size
    for position in range(settings.block_size):
        selected = mask & (positions == position)
        settings.time_warper.update(times[selected], losses[selected], position=position, process_group=process_group)


@torch.no_grad()
def estimate_losses(
    model: LafaForCausalLM,
    batch: LafaMicroBatch,
    draw: LafaFitDraw,
    *,
    settings: LafaModelSettings,
    loss_fn: LafaLoss,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one estimation forward and return its flow times and flow loss at each position.

    Each block's anchor position is at a uniform time; the other positions are at the times of the same
    quantile of their own histograms. No self-conditioning.

    Args:
        model: The model.
        batch: The micro-batch, its Tensors of shape [batch, sequence]; see :class:`LafaMicroBatch`.
        draw: The forward's noise, of shape [batch, sequence, hidden], and its anchor times and positions, each of
            shape [batch, blocks]; see :class:`LafaFitDraw`.
        settings: The time warper.
        loss_fn: The run's loss.

    Returns:
        ``(t, token_loss)``, each a Tensor of shape [batch, sequence].
    """
    batch_size, length = batch.input_ids.shape
    t = settings.time_warper.coupled_fit_times(draw.t.reshape(-1), draw.anchor.reshape(-1))
    t = t.reshape(batch_size, length)  # [batch * blocks, block_size] -> [batch, sequence]
    output: LafaOutput = model(
        batch.input_ids,
        batch.answer_mask,
        t=t,
        noise=draw.noise,
        self_condition=False,
        expected_embeddings=loss_fn.denoise_mse_weight > 0,
    )
    token_loss = loss_fn.flow_token_loss(
        output.logits,
        target_ids=batch.input_ids,
        clean_embeddings=output.clean_embeddings,
        expected_embeddings=output.expected_embeddings,
    )
    return t, token_loss
