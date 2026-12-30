# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from nemo_automodel.components.loss.utils import _normalize_loss_labels


class MaskedCrossEntropy(nn.Module):
    """Cross-entropy loss that handles ignored or masked target positions."""

    def __init__(self, fp32_upcast: bool = True, ignore_index: int = -100, reduction: str = "sum"):
        """
        Masked cross-entropy loss.

        Args:
            fp32_upcast (bool): if True it will cast logits to float32 before computing
                cross entropy. Default: True.
            ignore_index (int): label to ignore in CE calculation. Defaults to -100.
            reduction (str): type of reduction. Defaults to "sum".
        """
        super().__init__()
        self.fp32_upcast = fp32_upcast
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor | None = None,
        num_label_tokens: int | None = None,
        loss_weights: torch.Tensor | None = None,
        on_per_token_loss: Callable[[torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        """
        Compute the masked cross-entropy loss between logits and targets.

        If a mask is provided, the loss is computed per element, multiplied by the mask,
        and then averaged. If no mask is provided, the standard cross-entropy loss is used.

        Args:
            logits (torch.Tensor): The predicted logits with shape [batch_size, seq_len, vocab_size] where C is the number of classes.
            labels (torch.Tensor): The ground truth class indices with shape [batch_size, seq_len].
            mask (torch.Tensor, optional): A tensor that masks the loss computation. Items marked with
                1 will be used to calculate loss, otherwise ignored. Must be broadcastable to the shape
                of the loss. Defaults to None. ``labels`` is not modified in place:
                masked positions are written to an internal copy, so the caller's
                tensor is safe to reuse for another loss term or another mask.
            num_label_tokens: Optional global supervised-token count used to
                normalize a sum-reduced loss.
            loss_weights: Optional per-token multipliers with the same shape as
                ``labels``. Only supported with ``reduction="sum"``.
            on_per_token_loss: Optional observer receiving detached unweighted
                per-token losses of shape matching ``labels.shape`` before
                ``loss_weights`` or reduction. Only supported with ``reduction="sum"``.

        Returns:
            torch.Tensor: The computed loss as a scalar tensor.
        """
        # this may happen with CPUOffloadPolicy
        if labels.device != logits.device:
            labels = labels.to(logits.device)  # pragma: no cover
        labels = _normalize_loss_labels(labels, self.ignore_index)
        labels_shape = labels.shape
        if loss_weights is not None:
            if self.reduction != "sum":
                raise ValueError("loss_weights is only supported when reduction is 'sum'")
            if loss_weights.shape != labels_shape:
                raise ValueError(
                    f"loss_weights.shape must match labels.shape, got {tuple(loss_weights.shape)} "
                    f"and {tuple(labels_shape)}"
                )
            loss_weights = loss_weights.reshape(-1).to(device=logits.device, dtype=torch.float32)
        # reshape to (N, C) and (N,) respectively
        logits = logits.view(-1, logits.size(-1))
        labels = labels.view(-1)
        if mask is not None:
            with torch.no_grad():
                if mask.device != labels.device:
                    mask = mask.to(labels.device)  # pragma: no cover
                labels = labels.masked_fill(mask.view(-1) == 0, self.ignore_index)
                del mask
        if self.fp32_upcast:
            logits = logits.float()

        if isinstance(logits, DTensor):
            logits = logits.full_tensor()

        if isinstance(labels, DTensor):
            labels = labels.full_tensor()

        need_per_token = loss_weights is not None or on_per_token_loss is not None
        if on_per_token_loss is not None and self.reduction != "sum":
            raise ValueError("on_per_token_loss is only supported when reduction is 'sum'")
        reduction = "none" if need_per_token else self.reduction
        loss = F.cross_entropy(logits, labels, ignore_index=self.ignore_index, reduction=reduction)
        if on_per_token_loss is not None:
            on_per_token_loss(loss.detach().reshape(labels_shape))
        if loss_weights is not None:
            loss = (loss * loss_weights).sum()
        elif need_per_token:
            loss = loss.sum()
        if num_label_tokens is not None:
            if self.reduction != "sum":
                raise ValueError("num_label_tokens is only supported when reduction is 'sum'")
            if num_label_tokens == 0:
                return loss * 0.0
            loss = loss / num_label_tokens
        return loss
