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
# Provenance: LafaLoss and lafa_flow_mask are adapted from large-flow-lms
# (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   src/lafa/flow_model.py (_full_block_loss_mask lines 669-673, _denoising_squared_error lines 680-684,
#     _warp_loss_per_token lines 686-690, and the losses of the training forward lines 1289-1326)
#   src/lafa/loss.py (cross_entropy_loss, lines 5-35)
# Changes: each loss divides its token sum by a count the caller can pass, NeMo's count over every micro-batch and
# data-parallel rank of the step, instead of always by the micro-batch's own count; the denoising expected embedding
# comes from the model, which holds the embedding table; the flow mask is passed in rather than built here.

"""Lafa's training losses, the flow mask and token counts they use, and their sums over a step."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LafaLossOutput(NamedTuple):
    """Lafa's losses, and the per-token flow loss its time warper fits.

    Attributes:
        total_loss: The weighted sum of the losses: the scalar to backpropagate.
        dllm_loss: The flow part of ``total_loss`` (weighted flow cross-entropy plus weighted denoising error),
            detached, for logging.
        flow_ce_loss: The flow cross-entropy, detached.
        ar_loss: The next-token cross-entropy of the clean half, detached; ``None`` when the AR loss is off.
        denoise_mse_loss: The denoising squared error, detached; ``None`` when its weight is 0.
        flow_token_loss: Float32 Tensor of shape [batch, sequence], detached: ``flow_ce_weight`` times the
            cross-entropy plus ``denoise_mse_weight`` times the squared error, at each position. Only positions of the
            flow mask are meaningful.
    """

    total_loss: torch.Tensor
    dllm_loss: torch.Tensor
    flow_ce_loss: torch.Tensor
    ar_loss: torch.Tensor | None
    denoise_mse_loss: torch.Tensor | None
    flow_token_loss: torch.Tensor


def lafa_flow_mask(answer_mask: torch.Tensor, block_size: int) -> torch.Tensor:
    """Return the answer positions whose whole block is answer: the positions Lafa's flow losses count.

    A block that also holds prompt or padding positions is left out of the flow losses; the AR loss still counts its
    answer positions.

    Args:
        answer_mask: Bool Tensor of shape [batch, sequence], True at answer positions; ``sequence`` is a multiple of
            ``block_size``.
        block_size: Positions per block.

    Returns:
        Bool Tensor of shape [batch, sequence].

    Raises:
        ValueError: If ``answer_mask`` is not bool, or ``sequence`` is not a positive multiple of ``block_size``.
    """
    if answer_mask.dtype != torch.bool:
        raise ValueError(f"Lafa answer_mask must be bool, got {answer_mask.dtype}.")
    batch_size, length = answer_mask.shape
    if block_size < 1 or length < block_size or length % block_size:
        raise ValueError(f"Lafa sequences must be a positive multiple of block_size ({block_size}) long, got {length}.")
    whole_block = answer_mask.view(batch_size, length // block_size, block_size).all(dim=-1)
    return answer_mask & whole_block.repeat_interleave(block_size, dim=1)


class LafaLoss(nn.Module):
    """Lafa's training losses on the packed ``[clean | noisy]`` logits.

    - Flow cross-entropy: the noisy half's logits against the clean tokens, over the flow mask (answer positions
      whose whole block is answer, see :func:`lafa_flow_mask`).
    - AR loss: next-token cross-entropy of the clean half, over the answer positions.
    - Denoising error: the squared distance between the noisy half's expected embedding (the softmax of its logits
      times the embedding table) and the clean embedding, over the flow mask.

    Each loss is a token sum divided by a count. The counts default to the micro-batch's own, as in the original;
    NeMo's recipe passes the counts over every micro-batch and data-parallel rank of the step instead, so that a token
    weighs the same in every micro-batch.

    Args:
        flow_ce_weight: Weight of the flow cross-entropy.
        flow_ce_enable: Add the flow cross-entropy to the total; when off it still enters with weight 0.
        ar_loss: Add the AR loss.
        ar_loss_weight: Weight of the AR loss.
        denoise_mse_weight: Weight of the denoising error; 0 leaves it out.
    """

    def __init__(
        self,
        *,
        flow_ce_weight: float = 1.0,
        flow_ce_enable: bool = True,
        ar_loss: bool = False,
        ar_loss_weight: float = 1.0,
        denoise_mse_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.flow_ce_weight = float(flow_ce_weight)
        self.flow_ce_enable = bool(flow_ce_enable)
        self.ar_loss = bool(ar_loss)
        self.ar_loss_weight = float(ar_loss_weight)
        self.denoise_mse_weight = float(denoise_mse_weight)

    @staticmethod
    def _cross_entropy(noisy_logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        """Return the cross-entropy of each position: Float32 Tensor of shape [batch, sequence].

        Args:
            noisy_logits: Tensor of shape [batch, sequence, vocab].
            target_ids: Long Tensor of shape [batch, sequence].
        """
        return -F.log_softmax(noisy_logits.float(), dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    @staticmethod
    def _squared_error(expected_embeddings: torch.Tensor, clean_embeddings: torch.Tensor) -> torch.Tensor:
        """Return the squared distance at each position: Tensor of shape [batch, sequence].

        Args:
            expected_embeddings: Tensor of shape [batch, sequence, hidden].
            clean_embeddings: Tensor of shape [batch, sequence, hidden].
        """
        return ((expected_embeddings - clean_embeddings.to(expected_embeddings.dtype)) ** 2).sum(dim=-1)

    @torch.no_grad()
    def flow_token_loss(
        self,
        logits: torch.Tensor,
        *,
        target_ids: torch.Tensor,
        clean_embeddings: torch.Tensor,
        expected_embeddings: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return the flow loss of each position, as the time warper fits it, without the AR loss or any reduction.

        ``flow_ce_weight`` times the cross-entropy, plus ``denoise_mse_weight`` times the squared error when that
        weight is above 0; the same values as :attr:`LafaLossOutput.flow_token_loss`.

        Args:
            logits: Tensor of shape [batch, 2 * sequence, vocab]: the clean half, then the noisy half.
            target_ids: Clean token ids, Long Tensor of shape [batch, sequence].
            clean_embeddings: Tensor of shape [batch, sequence, hidden].
            expected_embeddings: Tensor of shape [batch, sequence, hidden]; required when ``denoise_mse_weight`` is
                above 0, ignored otherwise.

        Returns:
            Float32 Tensor of shape [batch, sequence], without gradient.

        Raises:
            ValueError: If the logits do not span two copies of ``target_ids``, or the denoising error is on without
                ``expected_embeddings``.
        """
        batch_size, length = target_ids.shape
        if logits.shape[:2] != (batch_size, 2 * length):
            raise ValueError(
                f"Lafa logits must have shape [{batch_size}, {2 * length}, vocab], got {tuple(logits.shape)}."
            )
        token_loss = (self.flow_ce_weight if self.flow_ce_enable else 0.0) * self._cross_entropy(
            logits[:, length:], target_ids
        )
        if self.denoise_mse_weight > 0:
            if expected_embeddings is None:
                raise ValueError("Lafa's denoising error needs expected_embeddings from the model's forward.")
            token_loss = (
                token_loss
                + self.denoise_mse_weight * self._squared_error(expected_embeddings, clean_embeddings).float()
            )
        return token_loss

    def forward(
        self,
        logits: torch.Tensor,
        *,
        target_ids: torch.Tensor,
        answer_mask: torch.Tensor,
        flow_mask: torch.Tensor,
        clean_embeddings: torch.Tensor,
        expected_embeddings: torch.Tensor | None,
        num_flow_tokens: int | None = None,
        num_ar_tokens: int | None = None,
    ) -> LafaLossOutput:
        """Compute the losses of one micro-batch.

        Args:
            logits: Tensor of shape [batch, 2 * sequence, vocab]: the clean half, then the noisy half.
            target_ids: Clean token ids, Long Tensor of shape [batch, sequence].
            answer_mask: Bool Tensor of shape [batch, sequence], True at answer positions.
            flow_mask: Bool Tensor of shape [batch, sequence], the positions the flow losses count.
            clean_embeddings: Tensor of shape [batch, sequence, hidden], the clean tokens' embeddings.
            expected_embeddings: Tensor of shape [batch, sequence, hidden], the noisy half's expected embeddings;
                required when ``denoise_mse_weight`` is above 0, ignored otherwise.
            num_flow_tokens: The count that divides the flow cross-entropy and the denoising error; defaults to
                ``flow_mask``'s count.
            num_ar_tokens: The count that divides the AR loss; defaults to the micro-batch's answer positions after
                the first.

        Returns:
            The losses; see :class:`LafaLossOutput`.

        Raises:
            ValueError: If the shapes disagree, or the denoising error is on without ``expected_embeddings``.
        """
        batch_size, length = target_ids.shape
        if logits.shape[:2] != (batch_size, 2 * length):
            raise ValueError(
                f"Lafa logits must have shape [{batch_size}, {2 * length}, vocab], got {tuple(logits.shape)}."
            )
        for name, mask in (("answer_mask", answer_mask), ("flow_mask", flow_mask)):
            if mask.shape != target_ids.shape or mask.dtype != torch.bool:
                raise ValueError(
                    f"Lafa {name} must be a bool Tensor of shape {tuple(target_ids.shape)}, got {mask.dtype} "
                    f"{tuple(mask.shape)}."
                )
        clean_logits, noisy_logits = logits[:, :length], logits[:, length:]

        flow_weight = flow_mask.float()
        flow_count = flow_weight.sum().clamp(min=1.0) if num_flow_tokens is None else max(int(num_flow_tokens), 1)
        cross_entropy = self._cross_entropy(noisy_logits, target_ids)  # [batch, sequence]
        flow_ce = (cross_entropy * flow_weight).sum() / flow_count
        flow_ce_weight = self.flow_ce_weight if self.flow_ce_enable else 0.0
        flow_term = flow_ce_weight * flow_ce
        token_loss = flow_ce_weight * cross_entropy

        ar = None
        if self.ar_loss:
            # The clean logits at position i predict the token at i + 1.
            next_answer = answer_mask[:, 1:].float()
            ar_count = next_answer.sum().clamp(min=1.0) if num_ar_tokens is None else max(int(num_ar_tokens), 1)
            next_token_ce = F.cross_entropy(
                clean_logits[:, :-1].float().reshape(-1, clean_logits.shape[-1]),
                target_ids[:, 1:].reshape(-1),
                reduction="none",
            ).view(batch_size, length - 1)
            ar = (next_token_ce * next_answer).sum() / ar_count

        denoise_mse = None
        if self.denoise_mse_weight > 0:
            if expected_embeddings is None:
                raise ValueError("Lafa's denoising error needs expected_embeddings from the model's forward.")
            squared_error = self._squared_error(expected_embeddings, clean_embeddings)
            masked = torch.where(flow_mask, squared_error, torch.zeros_like(squared_error))
            mse_count = (
                flow_mask.sum().clamp(min=1).float() if num_flow_tokens is None else max(int(num_flow_tokens), 1)
            )
            denoise_mse = masked.sum().float() / mse_count
            token_loss = token_loss + self.denoise_mse_weight * squared_error.float()

        # Summed in the original's order: flow, AR, denoising.
        total_loss = flow_term
        if ar is not None:
            total_loss = total_loss + self.ar_loss_weight * ar
        flow_loss = flow_term
        if denoise_mse is not None:
            total_loss = total_loss + self.denoise_mse_weight * denoise_mse
            flow_loss = flow_loss + self.denoise_mse_weight * denoise_mse

        return LafaLossOutput(
            total_loss=total_loss,
            dllm_loss=flow_loss.detach(),
            flow_ce_loss=flow_ce.detach(),
            ar_loss=None if ar is None else ar.detach(),
            denoise_mse_loss=None if denoise_mse is None else denoise_mse.detach(),
            flow_token_loss=token_loss.detach(),
        )


def count_lafa_tokens(batches: list[dict], block_size: int) -> tuple[int, int]:
    """Count a step's flow and AR tokens over its micro-batches.

    Args:
        batches: Micro-batch dicts whose ``loss_mask`` is a Tensor of shape [batch, sequence], nonzero at answer
            positions; ``sequence`` is a positive multiple of ``block_size``.
        block_size: Positions per block.

    Returns:
        ``(num_flow_tokens, num_ar_tokens)``, raw local counts: the answer positions whose whole block is answer,
        and the answer positions after a sequence's first.
    """
    num_flow_tokens = 0
    num_ar_tokens = 0
    for batch in batches:
        answer_mask = batch["loss_mask"].bool()
        num_flow_tokens += int(lafa_flow_mask(answer_mask, block_size).sum())
        num_ar_tokens += int(answer_mask[:, 1:].sum())
    return num_flow_tokens, num_ar_tokens


class LafaLossSums(NamedTuple):
    """Lafa's loss components summed over a step's micro-batches on this rank.

    Each micro-batch's component is divided by the step's token count already, so the sum over micro-batches and
    data-parallel ranks is the step's value, as for ``dllm_loss``.

    Attributes:
        flow_ce_loss: Scalar Tensor.
        ar_loss: Scalar Tensor, or ``None`` when the AR loss is off.
        denoise_mse_loss: Scalar Tensor, or ``None`` when its weight is 0.
    """

    flow_ce_loss: torch.Tensor
    ar_loss: torch.Tensor | None
    denoise_mse_loss: torch.Tensor | None


def _accumulate(total: torch.Tensor | None, term: torch.Tensor | None) -> torch.Tensor | None:
    """Add an optional term, a scalar Tensor of shape [], to an optional running total of the same shape."""
    if term is None:
        return total
    return term if total is None else total + term


def add_loss_sums(sums: LafaLossSums | None, losses: LafaLossOutput) -> LafaLossSums:
    """Add one micro-batch's loss components to the sums so far; ``None`` starts them."""
    return LafaLossSums(
        flow_ce_loss=_accumulate(None if sums is None else sums.flow_ce_loss, losses.flow_ce_loss),
        ar_loss=_accumulate(None if sums is None else sums.ar_loss, losses.ar_loss),
        denoise_mse_loss=_accumulate(None if sums is None else sums.denoise_mse_loss, losses.denoise_mse_loss),
    )
