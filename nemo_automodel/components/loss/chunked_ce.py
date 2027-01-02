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
from functools import partial
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.fsdp import FSDPModule
from transformers import PretrainedConfig

from nemo_automodel.components.loss.linear_ce_base import LinearCrossEntropy
from nemo_automodel.components.models.common.lm_head import LMHead


def _validate_chunk_len(chunk_len: int) -> int:
    """Validate that ``chunk_len`` is positive."""
    chunk_len = int(chunk_len)
    if chunk_len <= 0:
        raise ValueError(f"chunk_len must be greater than zero; got {chunk_len}.")
    return chunk_len


def compute_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    reduction: str = "sum",
) -> torch.Tensor:
    """Compute fp32 CE.

    Args:
        logits: Scores shaped [tokens, vocab].
        targets: Class indices shaped [tokens].
        ignore_index: Ignored target value.
        reduction: PyTorch CE reduction.

    Returns:
        Scalar loss, or [tokens] losses for reduction="none".
    """
    return F.cross_entropy(logits.float(), targets, ignore_index=ignore_index, reduction=reduction)


def _linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int,
    logits_dtype: torch.dtype | None,
    lm_head: LMHead | None = None,
) -> torch.Tensor:
    """Project one token chunk and compute CE.

    Args:
        hidden: Local hidden states shaped [chunk_tokens, hidden].
        weight: Dense LM-head weight shaped [vocab, hidden].
        labels: Target indices shaped [chunk_tokens].
        ignore_index: Ignored target value.
        logits_dtype: Optional model-owned output dtype after projection.
        lm_head: The model's ``LMHead``, whose ``project`` gives the logits; None for a plain head.

    Returns:
        FP32 losses shaped [chunk_tokens].
    """
    logits = F.linear(hidden.to(weight.dtype), weight) if lm_head is None else lm_head.project(hidden, weight)
    if lm_head is not None and lm_head.logits_dtype in (torch.float16, torch.bfloat16):
        # The head rounds its FP32 GEMM output to logits_dtype: keep that boundary too.
        torch._dynamo.graph_break()
    if logits_dtype in (torch.float16, torch.bfloat16) and logits.dtype != logits_dtype:
        logits = logits.to(logits_dtype)
        # Materialize the model-owned rounding boundary: Inductor otherwise
        # elides the lowp -> FP32 round-trip into CE, changing loss and grads.
        torch._dynamo.graph_break()
    elif logits_dtype is not None:
        logits = logits.to(logits_dtype)
    return compute_cross_entropy(logits, labels, ignore_index, "none")


def _differentiate_chunks(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    chunk_len: int,
    compute_loss: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    grad_out: torch.Tensor,
    loss_sum: torch.Tensor | None = None,
    per_token_loss: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Differentiate local token chunks against a dense, unsharded projection.

    All tensors reside on the same device. At least one floating-point input requires gradients.

    Args:
        hidden: Floating-point hidden states of shape [tokens, hidden_size].
        weight: Projection of shape [vocab, hidden_size], compatible with hidden under the active autocast policy.
        labels: Integer class indices of shape [tokens].
        chunk_len: Maximum number of tokens per projection.
        compute_loss: Per-chunk function returning FP32 losses of shape [chunk_tokens].
        grad_out: Upstream loss gradients of shape [tokens].
        loss_sum: Optional FP32 scalar updated in place with each chunk's detached loss sum.
        per_token_loss: Optional FP32 tensor of shape [tokens] populated with detached per-token losses.

    Returns:
        Gradients in input order, or None for each frozen input. The hidden gradient matches hidden's shape and
        dtype. The [vocab, hidden_size] weight gradient uses FP64 for FP64 weights and FP32 otherwise. The caller
        casts it back to the weight dtype. Only loss_sum is mutated.
    """
    grad_hidden = torch.empty_like(hidden) if hidden.requires_grad else None
    # Accumulate across chunks in fp32, avoiding repeated bf16 rounding.
    accum_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    grad_weight = torch.zeros_like(weight, dtype=accum_dtype) if weight.requires_grad else None
    with torch.enable_grad():
        local_weight = weight.detach().requires_grad_(weight.requires_grad)
        for start in range(0, hidden.shape[0], chunk_len):
            end = start + chunk_len
            local_hidden = hidden[start:end].detach().requires_grad_(hidden.requires_grad)
            inputs = [x for x in (local_hidden, local_weight) if x.requires_grad]
            loss = compute_loss(local_hidden, local_weight, labels[start:end])
            if loss_sum is not None or per_token_loss is not None:
                detached_loss = loss.detach()
                if loss_sum is not None:
                    loss_sum.add_(detached_loss.sum())
                if per_token_loss is not None:
                    per_token_loss[start:end] = detached_loss
            grads = torch.autograd.grad(loss, inputs, grad_out[start:end])
            if grad_hidden is not None:
                grad_hidden[start:end] = grads[0]
            if grad_weight is not None:
                grad_weight.add_(grads[-1])
            del loss, grads
    return grad_hidden, grad_weight


class _ChunkedLinearCE(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        chunk_len: int,
        compute_loss: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        precompute_grads: bool,
        per_token_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute chunk losses without retaining logits.

        Args:
            ctx: Autograd context.
            hidden: Local hidden states shaped [tokens, hidden].
            weight: Dense projection weight shaped [vocab, hidden].
            labels: Target indices shaped [tokens].
            chunk_len: Maximum token rows per projection.
            compute_loss: Eager or compiled per-chunk loss including any output cast.
            precompute_grads: Compute the gradients of the summed loss in forward.
            per_token_out: Optional FP32 tensor shaped [tokens] populated when ``precompute_grads`` is True.

        Returns:
            FP32 scalar with precomputed gradients, otherwise FP32 losses shaped [tokens].
        """
        ctx.precompute_grads = precompute_grads
        if precompute_grads:
            loss = hidden.new_zeros((), dtype=torch.float32)
            grad_hidden, grad_weight = _differentiate_chunks(
                hidden,
                weight,
                labels,
                chunk_len,
                compute_loss,
                grad_out=torch.ones_like(loss).expand_as(labels),
                loss_sum=loss,
                per_token_loss=per_token_out,
            )
            ctx.save_for_backward(grad_hidden, grad_weight)
            ctx.weight_dtype = weight.dtype
            return loss

        losses = torch.empty(labels.shape, dtype=torch.float32, device=hidden.device)
        for start in range(0, hidden.shape[0], chunk_len):
            end = start + chunk_len
            losses[start:end] = compute_loss(hidden[start:end], weight, labels[start:end])
        ctx.save_for_backward(hidden, weight, labels)
        ctx.chunk_len = chunk_len
        ctx.compute_loss = compute_loss
        return losses

    @staticmethod
    @torch.autograd.function.once_differentiable
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None, None, None]:
        """Scale saved gradients or recompute each token chunk.

        Args:
            ctx: Saved local gradients for the summed loss, or dense [tokens, hidden_size] states,
                [vocab, hidden_size] weights and [tokens] labels for recomputation.
            grad_out: Floating-point gradient on the loss device, scalar for precomputed gradients
                and shaped [tokens] for recomputation.

        Returns:
            Hidden and weight gradients in the respective input shapes and dtypes, or None for frozen inputs,
            followed by five None entries. No input is mutated.
        """
        if ctx.precompute_grads:
            grad_hidden, grad_weight = ctx.saved_tensors
            return (
                grad_hidden * grad_out if grad_hidden is not None else None,
                (grad_weight * grad_out).to(ctx.weight_dtype) if grad_weight is not None else None,
                None,
                None,
                None,
                None,
                None,
            )

        hidden, weight, labels = ctx.saved_tensors
        grad_hidden, grad_weight = _differentiate_chunks(
            hidden, weight, labels, ctx.chunk_len, ctx.compute_loss, grad_out=grad_out
        )
        return (
            grad_hidden,
            grad_weight.to(weight.dtype) if grad_weight is not None else None,
            None,
            None,
            None,
            None,
            None,
        )


class ChunkedCrossEntropy(LinearCrossEntropy):
    """Chunk the LM-head projection and CE, recomputing each chunk in backward by default.

    Unlike a logits-based loss, this consumes final hidden states and the
    projection weight. Neither full logits nor a full logits gradient is
    allocated. Only one chunk's vocabulary activations are live at a time.
    Higher-order gradients are not supported.
    """

    def __init__(
        self,
        chunk_len: int = 512,
        compile: bool = True,
        ignore_index: int = -100,
        reduction: str = "sum",
        *,
        precompute_grads: bool = False,
    ) -> None:
        """Initialize chunked projection/CE.

        Args:
            chunk_len: Maximum token rows per chunk; must be positive.
            compile: Compile the per-chunk projection and CE, including backward.
                Explicit low-precision output casts separate the compiled
                projection and CE graphs to preserve model-owned rounding.
            ignore_index: Ignored target value.
            reduction: "sum", "mean", or "none" across all valid tokens.
            precompute_grads: For unweighted summed training loss, project only supervised rows
                and compute their gradients during forward. Avoids recomputing the projection
                in backward, at the cost of retaining hidden and weight gradients. FP16
                uses recomputation so loss scaling takes effect before gradients round.
                Selecting supervised rows synchronizes CUDA and requires dynamic shapes.
        """
        super().__init__()
        chunk_len = _validate_chunk_len(chunk_len)
        if reduction not in ("sum", "mean", "none"):
            raise ValueError(f"Unsupported reduction: {reduction!r}")
        if precompute_grads and reduction != "sum":
            raise ValueError("precompute_grads requires reduction='sum'")
        self.precompute_grads = precompute_grads
        self.chunk_len = chunk_len
        self.compile = compile
        self.ignore_index = ignore_index
        self.reduction = reduction
        self._compute_loss: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor, int, torch.dtype | None], torch.Tensor
        ] = torch.compile(_linear_cross_entropy, dynamic=True) if compile else _linear_cross_entropy

    @staticmethod
    def validate_lm_head(lm_head: nn.Module | None, *, model_config: PretrainedConfig | None = None) -> nn.Linear:
        """Validate the head and the owning model's output-logit configuration.

        A linear module alone does not rule out post-projection transformations.
        Read the text configuration through the HF config contract, including
        multimodal models whose output settings live in a nested text config.
        Each chunk calls an ``LMHead``'s ``project``, so only a softcap outside the head is rejected.

        Args:
            lm_head: Output head with weight of global shape [vocab, hidden].
            model_config: Owning model's configuration, when available.

        Returns:
            The validated linear head, unchanged.
        """
        if model_config is not None:
            softcap = getattr(model_config.get_text_config(), "final_logit_softcapping", None)
            head_softcap = lm_head.logit_softcapping if isinstance(lm_head, LMHead) else None
            if softcap is not None and softcap != head_softcap:
                raise ValueError(
                    "ChunkedCrossEntropy does not support final_logit_softcapping applied outside the LM head; "
                    "use MaskedCrossEntropy to preserve the model's post-projection transformation"
                )
        # FSDP dynamically subclasses Linear but retains its forward method.
        if (
            not isinstance(lm_head, nn.Linear)
            or type(lm_head).forward not in (nn.Linear.forward, LMHead.forward)
            or lm_head.bias is not None
        ):
            raise ValueError(
                "ChunkedCrossEntropy requires a plain bias-free nn.Linear output head; "
                "use MaskedCrossEntropy for transformed or biased heads"
            )
        return lm_head

    def prepare_lm_weight(
        self,
        lm_head: nn.Module | None,
        *,
        model_config: PretrainedConfig | None = None,
        grad_reduce_group: dist.ProcessGroup | None = None,
    ) -> torch.Tensor:
        """Materialize one head in its effective projection dtype for all losses.

        Args:
            lm_head: Plain linear head with weight of global shape [vocab, hidden].
                Its FSDP policy, when present, owns the compute dtype.
            model_config: Owning model config, used to reject post-projection transforms.
            grad_reduce_group: Group contributing independent token losses.

        Returns:
            Dense [vocab, hidden] weight under ``materialize_lm_weight``'s
            gradient contract. Share this tensor across main and MTP losses;
            a dtype conversion allocates once and remains differentiable.
        """
        lm_head = self.validate_lm_head(lm_head, model_config=model_config)
        compute_dtype = lm_head.weight.dtype
        if isinstance(lm_head, FSDPModule):
            compute_dtype = lm_head._get_fsdp_state()._mp_policy.param_dtype or compute_dtype
        weight = self.materialize_lm_weight(lm_head.weight, grad_reduce_group=grad_reduce_group)
        return weight.to(compute_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        lm_weight: torch.Tensor,
        num_label_tokens: int | None = None,
        grad_reduce_group: dist.ProcessGroup | None = None,
        loss_weights: torch.Tensor | None = None,
        *,
        mask: torch.Tensor | None = None,
        logits_dtype: torch.dtype | None = None,
        lm_head: LMHead | None = None,
        on_per_token_loss: Callable[[torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        """Compute CE directly from hidden states, with no full-logit allocation.

        Args:
            hidden_states: Rank-local states shaped [..., hidden], with arbitrary
                leading token dimensions, including packed [tokens, hidden].
            labels: Target indices shaped [...] matching the token dimensions,
                or [tokens] for packed hidden states shaped [1, tokens, hidden].
            lm_weight: Weight shaped [vocab, hidden]; FSDP DTensors use the
                LinearCrossEntropy.materialize_lm_weight contract. TP-sharded
                vocabulary/hidden states are not supported by this loss.
            num_label_tokens: Global count normalizing a sum-reduced loss.
            grad_reduce_group: DP/CP group contributing independent token losses.
            loss_weights: Optional constant multipliers shaped [...], sum only.
            mask: Optional mask shaped [...]; zero positions are ignored.
            logits_dtype: Optional output cast after projection, matching the
                owning model. Projection uses lm_weight.dtype; mixed-dtype
                hidden states are converted per chunk, never the full weight.
            lm_head: The model's ``LMHead``, whose ``project`` each chunk calls with the
                materialized weight; None projects like a plain bias-free linear head.
            on_per_token_loss: Optional observer receiving detached unweighted per-token
                losses shaped like ``labels`` before ``loss_weights`` or reduction.

        Returns:
            FP32 scalar, or losses shaped [...] for reduction="none". Inputs
            are not mutated. A fully ignored sum is zero with zero gradients.
        """
        if hidden_states.ndim == 3 and hidden_states.shape[0] == 1 and labels.ndim == 1:
            hidden_states = hidden_states.squeeze(0)
        if hidden_states.shape[:-1] != labels.shape:
            raise ValueError("hidden_states token dimensions must match labels.shape")
        if lm_weight.ndim != 2 or hidden_states.shape[-1] != lm_weight.shape[-1]:
            raise ValueError("lm_weight must have shape [vocab, hidden] matching hidden_states")
        if (num_label_tokens is not None or loss_weights is not None) and self.reduction != "sum":
            raise ValueError("num_label_tokens and loss_weights are only supported when reduction is 'sum'")
        labels = labels.to(hidden_states.device)
        if mask is not None:
            if mask.shape != labels.shape:
                raise ValueError("mask.shape must match labels.shape")
            labels = labels.masked_fill(mask.to(labels.device) == 0, self.ignore_index)
        if loss_weights is not None and loss_weights.shape != labels.shape:
            raise ValueError("loss_weights.shape must match labels.shape")
        weight = self.materialize_lm_weight(lm_weight, grad_reduce_group=grad_reduce_group)
        hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        targets = labels.reshape(-1)
        precompute = (
            self.precompute_grads
            and loss_weights is None
            and torch.is_grad_enabled()
            and (hidden.requires_grad or weight.requires_grad)
            # FP16 can underflow before backward supplies the loss scale.
            and torch.float16 not in (hidden.dtype, weight.dtype, logits_dtype)
            and (lm_head is None or lm_head.logits_dtype != torch.float16)
            and not (
                torch.is_autocast_enabled(hidden.device.type)
                and torch.get_autocast_dtype(hidden.device.type) == torch.float16
            )
        )
        per_token_out: torch.Tensor | None = None
        if precompute:
            rows = torch.where(targets != self.ignore_index)[0]
            hidden = hidden.index_select(0, rows)
            targets = targets.index_select(0, rows)
            if on_per_token_loss is not None:
                per_token_out = torch.empty(targets.shape, dtype=torch.float32, device=hidden.device)
        losses = _ChunkedLinearCE.apply(
            hidden,
            weight,
            targets,
            self.chunk_len,
            partial(self._compute_loss, ignore_index=self.ignore_index, logits_dtype=logits_dtype, lm_head=lm_head),
            precompute,
            per_token_out,
        )
        if not precompute:
            losses = losses.reshape(labels.shape)
        if on_per_token_loss is not None:
            if precompute:
                assert per_token_out is not None
                full_losses = torch.zeros(labels.numel(), dtype=torch.float32, device=hidden.device)
                full_losses.index_copy_(0, rows, per_token_out)
                on_per_token_loss(full_losses.reshape(labels.shape))
            else:
                on_per_token_loss(losses.detach())
        if loss_weights is not None:
            losses = losses * loss_weights.to(device=losses.device, dtype=torch.float32)
        if self.reduction == "none":
            return losses
        loss = losses.sum()
        if self.reduction == "mean":
            loss = loss / (labels != self.ignore_index).sum()
        if num_label_tokens is not None:
            loss = loss * 0.0 if num_label_tokens == 0 else loss / num_label_tokens
        return loss
