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

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, overload

import torch
import torch.distributed as dist
import torch.nn as nn
from transformers.utils import ModelOutput

from nemo_automodel.components.loss.linear_ce_base import LinearCrossEntropy
from nemo_automodel.components.loss.utils import (
    _get_final_hidden_states,
    _get_lm_head_module,
    _get_loss_ignore_index,
    calculate_loss,
    prepare_lm_weight,
)
from nemo_automodel.components.models.common.mtp import get_mtp_loss_scaling_factor, resolve_mtp_seq_idx, roll_tensor


@dataclass(frozen=True)
class MTPLossOutput:
    """Aggregate MTP loss and its per-depth components.

    Attributes:
        loss: Scalar loss tensor after applying ``scaling_factor / num_depths``.
        per_depth_losses: Scalar loss tensor for each MTP depth before applying
            ``scaling_factor / num_depths``. The tensors retain their autograd graphs.
    """

    loss: torch.Tensor
    per_depth_losses: list[torch.Tensor]


def apply_mtp_kl_recovery(
    main_repr: torch.Tensor,
    head_reprs: Sequence[torch.Tensor],
    *,
    scaling_factor: float,
) -> torch.Tensor:
    """Route each MTP depth's forward-KL(main-head's own distribution ‖ depth's own distribution)
    gradient into the main loss's backward, at zero extra softmax cost (experimental; non-packed
    sequences only — see the packed-sequence guard at this function's call site).

    Mechanism (straight-through estimator): for depth ``k`` (0-indexed, offset ``depth = k + 1``),
    add ``coeff * (head_reprs[k].detach() - head_reprs[k])`` into ``main_repr`` at the aligned
    sequence slice ``[..., depth:, :]``. This term is exactly zero in the forward pass (``x.detach()
    - x == 0``), so the main loss's *value* computed from the returned tensor is numerically
    identical to computing it from ``main_repr`` directly. Only the backward pass changes: the
    main loss's own gradient at position ``depth + p`` (which the main loss already computes,
    independent of this function) gets routed, scaled by ``-coeff``, onto ``head_reprs[k][p]``.

    This function alone does *not* produce the KL gradient -- it must be combined with the
    existing hard-label CE term for the same depths (:func:`calculate_mtp_loss`, called
    afterward, unmodified, with the SAME ``scaling_factor``). The two gradient contributions
    combine algebraically so that each one's ``-onehot(label)`` term cancels, leaving
    ``coeff * (softmax(head_logits) - softmax(main_logits))`` -- the forward-KL gradient --
    using only the two softmaxes the hard-CE MTP loss already needs (the head's own, from its CE
    term, and the main head's own, from the main loss). No teacher-logits tensor and no extra
    softmax are computed solely for this term.

    Args:
        main_repr: The main loss's pre-loss representation, full sequence length
            ``[..., sequence, *]``: pre-lm_head hidden states (``LinearCrossEntropy`` /
            ``ChunkedCrossEntropy`` main loss) or post-lm_head logits (plain CE main loss).
        head_reprs: Per-depth tensors in the SAME representation as ``main_repr`` (hidden states
            with hidden states, logits with logits), each full sequence length. Project
            ``mtp_per_depth_h`` through the shared LM head yourself first when ``main_repr`` is
            logits; see the call site in ``train_ft.py`` for the exact dispatch.
        scaling_factor: The SAME MTP auxiliary-loss weight passed to the paired
            :func:`calculate_mtp_loss` call. The effective per-depth coefficient is
            ``scaling_factor / len(head_reprs)`` -- matches the existing hard-path MTP loss's own
            ``scaling_factor / D`` weighting (see :func:`calculate_mtp_loss`), which is what makes
            the gradient cancellation above exact rather than approximate.

    Returns:
        A new tensor (``main_repr`` is not modified in place), numerically identical to
        ``main_repr``, with the backward graph described above attached.
    """
    num_depths = len(head_reprs)
    coeff = scaling_factor / num_depths
    seq_len = main_repr.shape[-2]
    correction = torch.zeros_like(main_repr)
    for k, head_repr in enumerate(head_reprs):
        depth = k + 1
        valid_len = seq_len - depth
        if valid_len <= 0:
            continue
        aligned_head = head_repr[..., :valid_len, :]
        correction[..., depth:, :] = correction[..., depth:, :] + coeff * (aligned_head.detach() - aligned_head)
    return main_repr + correction


@overload
def calculate_mtp_loss(
    loss_fn: nn.Module,
    *,
    mtp_per_depth_h: list[torch.Tensor] | None = None,
    mtp_per_depth_logits: list[torch.Tensor] | None = None,
    mtp_per_depth_targets: Sequence[torch.Tensor] | None = None,
    labels: torch.Tensor,
    model: nn.Module,
    scaling_factor: float = 0.1,
    num_label_tokens: int | None = None,
    ignore_index: int | None = None,
    cu_seqlens: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    lm_weight: torch.Tensor | None = None,
    logits_dtype: torch.dtype | None = None,
    grad_reduce_group: dist.ProcessGroup | None = None,
    loss_weights: torch.Tensor | None = None,
    return_per_depth: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def calculate_mtp_loss(
    loss_fn: nn.Module,
    *,
    mtp_per_depth_h: list[torch.Tensor] | None = None,
    mtp_per_depth_logits: list[torch.Tensor] | None = None,
    mtp_per_depth_targets: Sequence[torch.Tensor] | None = None,
    labels: torch.Tensor,
    model: nn.Module,
    scaling_factor: float = 0.1,
    num_label_tokens: int | None = None,
    ignore_index: int | None = None,
    cu_seqlens: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    lm_weight: torch.Tensor | None = None,
    logits_dtype: torch.dtype | None = None,
    grad_reduce_group: dist.ProcessGroup | None = None,
    loss_weights: torch.Tensor | None = None,
    return_per_depth: Literal[True],
) -> MTPLossOutput: ...


@overload
def calculate_mtp_loss(
    loss_fn: nn.Module,
    *,
    mtp_per_depth_h: list[torch.Tensor] | None = None,
    mtp_per_depth_logits: list[torch.Tensor] | None = None,
    mtp_per_depth_targets: Sequence[torch.Tensor] | None = None,
    labels: torch.Tensor,
    model: nn.Module,
    scaling_factor: float = 0.1,
    num_label_tokens: int | None = None,
    ignore_index: int | None = None,
    cu_seqlens: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    lm_weight: torch.Tensor | None = None,
    logits_dtype: torch.dtype | None = None,
    grad_reduce_group: dist.ProcessGroup | None = None,
    loss_weights: torch.Tensor | None = None,
    return_per_depth: bool,
) -> torch.Tensor | MTPLossOutput: ...


def calculate_mtp_loss(
    loss_fn: nn.Module,
    *,
    mtp_per_depth_h: list[torch.Tensor] | None = None,
    mtp_per_depth_logits: list[torch.Tensor] | None = None,
    mtp_per_depth_targets: Sequence[torch.Tensor] | None = None,
    labels: torch.Tensor,
    model: nn.Module,
    scaling_factor: float = 0.1,
    num_label_tokens: int | None = None,
    ignore_index: int | None = None,
    cu_seqlens: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    lm_weight: torch.Tensor | None = None,
    logits_dtype: torch.dtype | None = None,
    grad_reduce_group: dist.ProcessGroup | None = None,
    loss_weights: torch.Tensor | None = None,
    return_per_depth: bool = False,
) -> torch.Tensor | MTPLossOutput:
    """Compute the DeepSeek-V3 Multi-Token Prediction auxiliary loss.

    Each depth's CE is dispatched through :func:`calculate_loss` with the
    same loss class as the main path, so MTP inherits FusedLinearCrossEntropy
    / MaskedCrossEntropy memory and numerical characteristics.

    Args:
        loss_fn: Configured per-token loss class (same instance the main
            path uses).
        mtp_per_depth_h: Per-depth hidden-state tensors of shape
            ``[batch, sequence, hidden]``, or ``[1, tokens, hidden]`` for a
            flattened THD-packed stream.
        mtp_per_depth_logits: Per-depth logit tensors of shape
            ``[batch, sequence, vocab]``, or ``[1, tokens, vocab]`` for a
            flattened THD-packed stream.
        mtp_per_depth_targets: Optional precomputed target tensors, one per
            MTP depth, with the same local shape and token layout as ``labels``.
            Context-parallel callers must shift and boundary-mask them in global
            sequence order before applying the model input shard. These targets
            are authoritative: this function cannot infer or repair global
            packed-sequence boundaries from a rank-local CP shard.
        labels: Original unshifted label tensor of shape ``[batch, sequence]``
            or ``[tokens]`` for a flattened THD-packed stream.
        model: The wrapped model; used to fetch the shared LM head when the
            loss class needs materialized logits (non-FusedLinearCE path).
        scaling_factor: Coefficient applied to the summed per-depth CE.
        num_label_tokens: Total non-ignore label-token count used for
            sum-reduction normalization.
        ignore_index: Label value masked out of the CE loss for the trailing
            ``k+1`` rolled positions at depth ``k``. Defaults to the configured
            loss's ignore index and must match it when provided.
        cu_seqlens: Optional cumulative sequence lengths ``[num_seqs+1]``
            (THD-pack layout). When supplied and ``seq_idx`` is not, builds
            a per-token sub-sequence index via searchsorted. Without packing
            this can be omitted.
        seq_idx: Optional per-token sub-sequence index ``[B, S]`` (or ``[S]``).
            Equality classes are what matter; absolute values can be any
            ints. Takes precedence over ``cu_seqlens``. Used to mask label
            rolls whose source position lies in a different sub-sequence. This
            describes selected attention boundaries, including joined documents;
            it may reside on CPU or the labels device.
        lm_weight: Optional LM-head weight tensor of shape ``[vocab, hidden]``.
            Supplying it lets the main loss and all MTP depths share one DTensor
            ``full_tensor()`` gather on the FusedLinearCrossEntropy path.
        logits_dtype: Optional model-owned output dtype after linear projection.
        grad_reduce_group: Group that contributes independent loss shards when
            the shared LM-head weight is a DTensor.
        loss_weights: Optional per-token objective multipliers matching
            ``labels.shape``.
        return_per_depth: Return the aggregate loss together with the unscaled
            loss for each MTP depth. Defaults to ``False`` to preserve the
            scalar return expected by existing callers.

    Returns:
        Scalar MTP loss tensor. When ``return_per_depth=True``, returns an
        :class:`MTPLossOutput` containing the scalar aggregate and scalar
        per-depth losses. All returned tensors retain their autograd graphs.
    """
    loss_ignore_index = _get_loss_ignore_index(loss_fn)
    if ignore_index is None:
        ignore_index = loss_ignore_index
    elif ignore_index != loss_ignore_index:
        raise ValueError(f"MTP ignore_index must match the configured loss: got {ignore_index} and {loss_ignore_index}")

    if mtp_per_depth_logits is not None:
        if mtp_per_depth_h is not None:
            raise ValueError("Provide exactly one of mtp_per_depth_h or mtp_per_depth_logits")
        mtp_outputs = mtp_per_depth_logits
    elif mtp_per_depth_h is not None:
        mtp_outputs = mtp_per_depth_h
    else:
        raise ValueError("Provide exactly one of mtp_per_depth_h or mtp_per_depth_logits")

    # Reconcile per-depth output and label dims for the THD-packed non-PP path:
    # the model unsqueezes outputs from ``[T, *]`` back to ``[1, T, *]`` (model.py
    # post-MTP-forward), while labels arrive as 1D ``[T]`` from
    # ``process_input_for_thd``. ``FusedLinearCrossEntropy`` / ``cut_cross_entropy``
    # asserts ``hidden_states.shape[:-1] == labels.shape`` so squeeze the synthetic
    # batch axis when labels are flat.
    if labels.dim() == 1:
        mtp_outputs = [h.squeeze(0) if (h.dim() == 3 and h.shape[0] == 1) else h for h in mtp_outputs]

    D = len(mtp_outputs)
    if mtp_per_depth_targets is not None:
        if cu_seqlens is not None or seq_idx is not None:
            raise ValueError("mtp_per_depth_targets cannot be combined with cu_seqlens or seq_idx")
        if len(mtp_per_depth_targets) != D:
            raise ValueError(
                f"Expected {D} mtp_per_depth_targets for {D} MTP outputs, got {len(mtp_per_depth_targets)}"
            )
        for depth, targets in enumerate(mtp_per_depth_targets, start=1):
            if targets.shape != labels.shape:
                raise ValueError(
                    f"MTP depth {depth} target shape {tuple(targets.shape)} does not match "
                    f"labels shape {tuple(labels.shape)}"
                )

    cur_labels = labels
    total = mtp_outputs[0].new_zeros(())
    per_depth_losses = []

    # Materialize the (possibly DTensor-sharded) LM head ONCE for all depths
    # under FusedLinearCrossEntropy. calculate_loss would otherwise re-gather it
    # (full_tensor) per depth; each gathered copy is retained for backward and
    # they accumulate on-device -> OOM for large-vocab MoE. One shared gather is
    # numerically identical (same weight); grads from every depth accumulate into
    # it and collapse to a single reduce-scatter on the sharded parameter.
    if isinstance(loss_fn, LinearCrossEntropy) and lm_weight is None:
        lm_weight = prepare_lm_weight(
            loss_fn,
            model,
            grad_reduce_group=grad_reduce_group,
        )

    seq_idx = resolve_mtp_seq_idx(labels, seq_idx, cu_seqlens)

    for k, mtp_output in enumerate(mtp_outputs):
        if mtp_per_depth_targets is None:
            cur_labels = roll_tensor(cur_labels, shifts=-1, dim=-1)
            masked = cur_labels.clone()
            n_invalid = min(k + 1, masked.shape[-1])
            masked[..., -n_invalid:] = ignore_index

            # Mask labels whose rolled source (position t+k+1) lives in a
            # different sub-seq than position t — predictions across sub-seq
            # boundaries are excluded by the selected segmentation.
            if seq_idx is not None:
                rolled_seq_idx = roll_tensor(seq_idx, shifts=-(k + 1), dim=-1)
                cross_seq = (rolled_seq_idx != seq_idx).to(device=masked.device, non_blocking=True)
                masked = torch.where(cross_seq, torch.full_like(masked, ignore_index), masked)
        else:
            masked = mtp_per_depth_targets[k]

        if mtp_per_depth_logits is not None:
            if isinstance(loss_fn, LinearCrossEntropy):
                raise ValueError(f"MTP logits are incompatible with {type(loss_fn).__name__}")
            depth_loss = calculate_loss(
                loss_fn,
                logits=mtp_output,
                labels=masked,
                model=model,
                num_label_tokens=num_label_tokens,
                loss_weights=loss_weights,
            )
        elif isinstance(loss_fn, LinearCrossEntropy):
            depth_loss = calculate_loss(
                loss_fn,
                hidden_states=mtp_output,
                labels=masked,
                model=model,
                lm_weight=lm_weight,
                logits_dtype=logits_dtype,
                num_label_tokens=num_label_tokens,
                grad_reduce_group=grad_reduce_group,
                loss_weights=loss_weights,
            )
        else:
            lm_head = _get_lm_head_module(model)
            if lm_head is None:
                raise ValueError("lm_head module not found in model")
            depth_loss = calculate_loss(
                loss_fn,
                logits=lm_head(mtp_output),
                labels=masked,
                model=model,
                num_label_tokens=num_label_tokens,
                loss_weights=loss_weights,
            )
        per_depth_losses.append(depth_loss)
        total = total + depth_loss

    total = total * (scaling_factor / D)
    if return_per_depth:
        return MTPLossOutput(loss=total, per_depth_losses=per_depth_losses)
    return total


def stack_pipeline_mtp_targets(labels: torch.Tensor, mtp_per_depth_targets: Sequence[torch.Tensor]) -> torch.Tensor:
    """Join the labels and the per-depth MTP targets into the one target tensor a pipeline schedule splits.

    Used for MTP with context and pipeline parallelism (``supports_mtp_cp_pp``): the recipe shifts every depth's
    targets on the whole rows before sharding, because a context-parallel rank cannot shift labels past the end
    of its shard, and the schedule hands the loss of each microbatch one slice of one target tensor.

    Args:
        labels: Target token ids of shape [batch, sequence].
        mtp_per_depth_targets: One tensor of shape [batch, sequence] per MTP depth.

    Returns:
        Tensor of shape [batch, 1 + depths, sequence]: the labels, then the targets of every depth.
    """
    return torch.stack((labels, *mtp_per_depth_targets), dim=1)


def unstack_pipeline_mtp_targets(target: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Undo :func:`stack_pipeline_mtp_targets` for one microbatch.

    Args:
        target: Tensor of shape [batch, 1 + depths, sequence].

    Returns:
        The labels of shape [batch, sequence] and the list of per-depth targets, each of shape [batch, sequence].
    """
    # The loss flattens its targets with ``view``.
    labels, *mtp_per_depth_targets = (part.contiguous() for part in target.unbind(dim=1))
    return labels, mtp_per_depth_targets


class PipelineCausalLMLoss(nn.Module):
    """Pipeline schedule loss that can add MTP auxiliary CE on the last stage.

    Per-microbatch ``seq_idx`` is read from a trailing element of the
    last-stage output tuple — the model appends an ``[B, S] int32`` tail
    when MTP is enabled. This binds each microbatch's seq_idx to its loss
    call via the PP runtime's output→loss contract, so the wiring is
    schedule-agnostic. Legacy ``cu_seqlens`` (THD path) is a fallback for
    models that don't emit a seq_idx tail.

    The recipe sets is_packed for each batch and supplies physical offsets in
    cu_seqlens: an integer tensor [documents + 1] or [1, documents + 1], with
    collation sentinels removed. A shared layout is usable only for one pack;
    different microbatch layouts require their model-provided seq_idx tails.
    Packed training with MTP rejects missing or unusable boundary metadata.
    """

    def __init__(
        self,
        loss_fn: nn.Module,
        model: nn.Module,
        scaling_factor: float | None = None,
        ignore_index: int | None = None,
        grad_reduce_group: dist.ProcessGroup | None = None,
    ):
        super().__init__()
        self.loss_fn = loss_fn
        self.model = model
        self.scaling_factor = scaling_factor
        loss_ignore_index = _get_loss_ignore_index(loss_fn)
        if ignore_index is not None and ignore_index != loss_ignore_index:
            raise ValueError(
                f"MTP ignore_index must match the configured loss: got {ignore_index} and {loss_ignore_index}"
            )
        self.ignore_index = loss_ignore_index
        self.grad_reduce_group = grad_reduce_group
        # Legacy THD-pack fallback used when the model has no seq_idx tail.
        self.cu_seqlens: torch.Tensor | None = None
        self.is_packed: bool = False

    @staticmethod
    def _extract_seq_idx_tail(
        output,
    ) -> tuple[torch.Tensor | None, torch.Tensor | tuple[torch.Tensor, ...] | ModelOutput]:
        """Detect and strip a trailing per-microbatch seq_idx from output.

        Convention: with MTP enabled the last-stage output is
        ``(logits, *mtp_per_depth_h, seq_idx)`` with an ``[B, S] int32``
        tail — dtype alone discriminates.
        """
        if isinstance(output, tuple) and len(output) > 0:
            last = output[-1]
            if isinstance(last, torch.Tensor) and last.dtype == torch.int32 and last.dim() == 2:
                return last, output[:-1]
        return None, output

    def forward(self, output, labels: torch.Tensor) -> torch.Tensor:
        """Last-stage pipeline loss (main CE plus optional MTP aux CE).

        B=microbatch, S=seq, H=hidden, V=vocab.

        Args:
            output: bare hidden states ``[B, S, H]`` (FusedLinearCrossEntropy
                path), a HF output with logits ``[B, S, V]``, or an MTP tuple
                ``(logits, *mtp_per_depth_h[, seq_idx])`` with ``seq_idx``
                ``[B, S]`` int32. Each MTP hidden tensor has shape [B, S, H];
                models declaring MTP logits instead supply [B, S, V] tensors.
                The tail describes the physical document layout of this
                microbatch and overrides shared boundaries. A tuple with
                FusedLinearCrossEntropy raises.
            labels: target token ids ``[B, S]`` int64. For a model that declares ``supports_mtp_cp_pp``
                under context parallelism: the result of :func:`stack_pipeline_mtp_targets`, ``[B, 1 + D, S]``,
                whose per-depth targets replace ``seq_idx`` and ``cu_seqlens``.

        Returns:
            Scalar loss tensor.
        """
        seq_idx_mb, output = self._extract_seq_idx_tail(output)
        mtp_per_depth_targets = None
        if labels.dim() == 3:
            if not getattr(getattr(self.model, "ModelCapabilities", None), "supports_mtp_cp_pp", False):
                raise ValueError(
                    f"{type(self.model).__name__} does not declare supports_mtp_cp_pp; stacked MTP targets "
                    "are the pipeline contract of that capability"
                )
            labels, mtp_per_depth_targets = unstack_pipeline_mtp_targets(labels)
            seq_idx_mb = None

        if isinstance(output, tuple):
            if isinstance(self.loss_fn, LinearCrossEntropy):
                raise ValueError(f"{type(self.loss_fn).__name__} is not supported with MTP under pipeline parallelism")
            logits = output[0]
            hidden_states = None
            mtp_per_depth_h = None
            mtp_per_depth_logits = None
            if len(output) > 1:
                if getattr(self.model, "mtp_outputs_are_logits", False):
                    mtp_per_depth_logits = list(output[1:])
                else:
                    mtp_per_depth_h = list(output[1:])
            model_scaling_factor = get_mtp_loss_scaling_factor(self.model)
        else:
            mtp_per_depth_h = getattr(output, "mtp_per_depth_h", None)
            mtp_per_depth_logits = getattr(output, "mtp_per_depth_logits", None)
            model_scaling_factor = getattr(output, "mtp_loss_scaling_factor", get_mtp_loss_scaling_factor(self.model))
            if isinstance(self.loss_fn, LinearCrossEntropy) and isinstance(output, torch.Tensor):
                logits = None
                hidden_states = output
            else:
                logits = getattr(output, "logits", output)
                hidden_states = _get_final_hidden_states(output)

        # Gather the LM head at most once and thread it through the main loss and
        # every MTP depth (avoids redundant per-call full_tensor() gathers).
        shared_lm_weight = (
            prepare_lm_weight(
                self.loss_fn,
                self.model,
                grad_reduce_group=self.grad_reduce_group,
            )
            if isinstance(self.loss_fn, LinearCrossEntropy)
            else None
        )
        loss = calculate_loss(
            self.loss_fn,
            logits=logits,
            labels=labels,
            model=self.model,
            hidden_states=hidden_states,
            lm_weight=shared_lm_weight,
            grad_reduce_group=self.grad_reduce_group,
        )
        if (mtp_per_depth_h is not None or mtp_per_depth_logits is not None) and self.model.training:
            if self.is_packed and seq_idx_mb is None and mtp_per_depth_targets is None:
                boundaries = self.cu_seqlens
                if (
                    boundaries is None
                    or boundaries.numel() < 2
                    or boundaries.dim() not in (1, 2)
                    or (boundaries.dim() == 2 and boundaries.shape[0] != 1)
                ):
                    raise ValueError(
                        "Packed MTP requires cu_seqlens_padded with physical token boundaries "
                        "or a per-microbatch seq_idx tail."
                    )
            scaling_factor = self.scaling_factor if self.scaling_factor is not None else model_scaling_factor
            loss = loss + calculate_mtp_loss(
                self.loss_fn,
                mtp_per_depth_h=mtp_per_depth_h,
                mtp_per_depth_logits=mtp_per_depth_logits,
                labels=labels,
                model=self.model,
                scaling_factor=scaling_factor,
                ignore_index=self.ignore_index,
                cu_seqlens=None if mtp_per_depth_targets is not None else self.cu_seqlens,
                seq_idx=seq_idx_mb,
                mtp_per_depth_targets=mtp_per_depth_targets,
                lm_weight=shared_lm_weight,
                grad_reduce_group=self.grad_reduce_group,
            )
        return loss


@dataclass
class MTPLossConfig:
    """Typed config for the Multi-Token-Prediction auxiliary loss.

    MTP is gated on the model emitting per-depth outputs; this config only
    carries its hyperparameters. ``scaling_factor=None`` keeps the
    model-provided value (``out.mtp_loss_scaling_factor`` /
    ``get_mtp_loss_scaling_factor``); set it to override. ``ignore_index=None``
    inherits the configured loss's sentinel; an explicit value must match it.
    """

    scaling_factor: float | None = None
    ignore_index: int | None = None
    # Experimental: route each MTP depth's forward-KL(main‖head) gradient into the
    # main loss via apply_mtp_kl_recovery, on top of (not instead of) the existing
    # hard-label CE below. Non-PP, non-packed-sequence path only; "soft" is a
    # research/test prototype, not validated for production use.
    distillation_mode: Literal["hard", "soft"] = "hard"

    def build(
        self,
        loss_fn: nn.Module,
        model: nn.Module,
        *,
        grad_reduce_group: dist.ProcessGroup | None = None,
    ) -> PipelineCausalLMLoss:
        """Build the pipeline-schedule, MTP-aware loss for ``loss_fn``/``model``."""
        return PipelineCausalLMLoss(
            loss_fn,
            model,
            scaling_factor=self.scaling_factor,
            ignore_index=self.ignore_index,
            grad_reduce_group=grad_reduce_group,
        )
