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


from typing import Protocol

import torch
import torch.distributed.nn.functional as dist_nn_func
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, Shard


def _infer_tp_group_from_dtensor(logits: torch.Tensor) -> torch.distributed.ProcessGroup | None:
    """If *logits* is a DTensor sharded on the vocab (last) dimension, return its TP process group.

    Iterates over the DTensor placements to find the mesh dimension that holds a vocab-dim
    ``Shard`` and returns the corresponding process group.  Returns ``None`` for plain tensors
    or DTensors that are not vocab-sharded.
    """
    if not isinstance(logits, DTensor):
        return None
    vocab_dim = logits.ndim - 1
    for mesh_dim, placement in enumerate(logits.placements):
        if isinstance(placement, Shard) and (placement.dim == -1 or placement.dim == vocab_dim):
            return logits.device_mesh.get_group(mesh_dim)
    return None


def _forward_kl_from_log_probs(
    teacher_log_prob: torch.Tensor,
    student_log_prob: torch.Tensor,
) -> torch.Tensor:
    """Compute forward KL from full-vocabulary log probabilities.

    Args:
        teacher_log_prob: Tensor of shape ``[..., vocab]`` containing teacher
            log probabilities with arbitrary leading dimensions.
        student_log_prob: Tensor of shape ``[..., vocab]`` containing student
            log probabilities on the same dtype and device.

    Returns:
        Tensor of shape ``[...]`` containing per-token
        ``KL(P_teacher || P_student)``.
    """
    teacher_prob = teacher_log_prob.exp()
    log_ratio = teacher_log_prob - student_log_prob
    log_ratio = torch.where(teacher_prob > 0, log_ratio, 0.0)
    return (teacher_prob * log_ratio).sum(dim=-1)


class _AllReduceForwardPassThroughBackward(torch.autograd.Function):
    """All-reduce a tensor in forward while preserving its local gradient."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx, input_tensor: torch.Tensor, group: torch.distributed.ProcessGroup
    ) -> torch.Tensor:
        """Reduce a clone of the input tensor without mutating its autograd value.

        Args:
            ctx: Autograd context, unused by this operation.
            input_tensor: Tensor of shape ``[...]`` containing local per-token KL values.
            group: Process group over which to sum the local values.

        Returns:
            Tensor of shape ``[...]`` containing the forward all-reduced values.
        """
        output = input_tensor.clone()
        torch.distributed.all_reduce(output, op=torch.distributed.ReduceOp.SUM, group=group)
        return output

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, *grad_outputs: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, None]:
        """Pass the output gradient through without a second distributed reduction.

        Args:
            ctx: Autograd context, unused by this operation.
            grad_outputs: One-element tuple containing a tensor of shape ``[...]``
                with the gradient of the all-reduced output, or ``None`` when the
                output is unused.

        Returns:
            Tuple containing the local input gradient (or ``None`` when the output
            is unused) and ``None`` for the process group.
        """
        return grad_outputs[0], None


class _ReduceGroupCtx(Protocol):
    """Autograd context carrying the TP process group for ``_AllReduceSecondSum``."""

    group: torch.distributed.ProcessGroup | None


class _AllReduceSecondSum(torch.autograd.Function):
    """All-reduce a ``(detached, differentiable)`` pair in one ``SUM`` collective.

    Forward clones both tensors into a single contiguous buffer and runs one
    ``all_reduce(SUM)`` without mutating either input. Backward all-reduces only
    ``second``'s incoming gradient over ``group`` and passes ``None`` for ``first``.
    """

    @staticmethod
    def forward(
        ctx: _ReduceGroupCtx,
        first: torch.Tensor,
        second: torch.Tensor,
        group: torch.distributed.ProcessGroup | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce a detached teacher tensor and a student tensor in one ``SUM`` collective.

        Args:
            ctx: Autograd context storing ``group`` for the backward pass.
            first: Local ``[tokens, 1]`` teacher denominator contribution on the
                same device as ``second``, with matching token order across
                ``group``. Always treated as detached in forward and backward.
            second: Local ``[tokens, 1]`` student denominator contribution on the
                same device as ``first``, with matching token order across
                ``group``.
            group: Tensor-parallel process group over which to sum both columns.

        Returns:
            Tuple ``(reduced_first, reduced_second)`` of two disjoint
            ``[tokens, 1]`` column views (offsets 0 and 1, strides ``[2, 1]``)
            sharing storage of one newly allocated ``[tokens, 2]`` buffer in
            ``torch.promote_types(first.dtype, second.dtype)``. Neither output
            aliases any input tensor.
        """
        ctx.group = group
        out_dtype = torch.promote_types(first.dtype, second.dtype)
        stacked = torch.cat((first.detach().to(out_dtype), second.to(out_dtype)), dim=-1)
        torch.distributed.all_reduce(stacked, op=torch.distributed.ReduceOp.SUM, group=group)
        return stacked[:, 0:1], stacked[:, 1:2]

    @staticmethod
    def backward(ctx: _ReduceGroupCtx, *grad_outputs: torch.Tensor | None) -> tuple[None, torch.Tensor | None, None]:
        """All-reduce only ``second``'s incoming gradient over ``group``.

        Args:
            ctx: Autograd context carrying ``group``.
            *grad_outputs: Two-element tuple ``(grad_first, grad_second)`` of
                local ``[tokens, 1]`` gradients matching the forward column
                views. ``grad_first`` is ignored.

        Returns:
            ``(None, reduced_grad_second, None)``, where ``reduced_grad_second``
            is a newly allocated contiguous copy summed over ``group`` (or
            ``None`` if ``grad_second`` is ``None``).
        """
        _, grad_second = grad_outputs
        if grad_second is not None:
            grad_second = grad_second.clone(memory_format=torch.contiguous_format)
            torch.distributed.all_reduce(grad_second, op=torch.distributed.ReduceOp.SUM, group=ctx.group)
        return None, grad_second, None


def _kl_forward_tp(
    t_logits: torch.Tensor,
    s_logits: torch.Tensor,
    tp_group: torch.distributed.ProcessGroup | None,
) -> torch.Tensor:
    """Compute per-token forward KL with tensor parallelism.

    Args:
        t_logits: Tensor of shape ``[tokens, local_vocab]`` containing the local
            teacher vocabulary shard.
        s_logits: Tensor of shape ``[tokens, local_vocab]`` containing the local
            student vocabulary shard.
        tp_group: Process group spanning the tensor-parallel ranks (or ``None``
            for the default process group).

    Returns:
        Tensor of shape ``[tokens]`` containing per-token forward KL. The local
        vocabulary axis is a ``Shard(-1)`` across ``tp_group`` and is reduced
        without gathering the full vocabulary.
    """
    # --- Stable global maxima in one MAX collective ---
    teacher_max, _ = torch.max(t_logits, dim=-1, keepdim=True)
    student_max, _ = torch.max(s_logits, dim=-1, keepdim=True)
    student_max = student_max.detach()
    if t_logits.dtype == s_logits.dtype:
        both_max = torch.cat((teacher_max, student_max), dim=-1)
        torch.distributed.all_reduce(both_max, op=torch.distributed.ReduceOp.MAX, group=tp_group)
        teacher_max = both_max[:, 0:1]
        student_max = both_max[:, 1:2]
    else:
        max_dtype = torch.promote_types(t_logits.dtype, s_logits.dtype)
        both_max = torch.cat((teacher_max.to(max_dtype), student_max.to(max_dtype)), dim=-1)
        torch.distributed.all_reduce(both_max, op=torch.distributed.ReduceOp.MAX, group=tp_group)
        teacher_max = both_max[:, 0:1].to(t_logits.dtype)
        student_max = both_max[:, 1:2].to(s_logits.dtype)

    output_teacher = t_logits - teacher_max
    denom_teacher = torch.sum(torch.exp(output_teacher), dim=-1, keepdim=True)

    # --- Stable global softmax denominators in one SUM collective ---
    output_student = s_logits - student_max
    denom_student = torch.sum(torch.exp(output_student), dim=-1, keepdim=True)
    if denom_teacher.requires_grad:
        torch.distributed.all_reduce(denom_teacher, op=torch.distributed.ReduceOp.SUM, group=tp_group)
        denom_student = dist_nn_func.all_reduce(denom_student, op=torch.distributed.ReduceOp.SUM, group=tp_group)
    else:
        denom_teacher, denom_student = _AllReduceSecondSum.apply(denom_teacher, denom_student, tp_group)
        denom_teacher = denom_teacher.detach()

    teacher_log_prob = output_teacher - torch.log(denom_teacher.clamp(min=1e-12))
    student_log_prob = output_student - torch.log(denom_student.clamp(min=1e-12))

    # --- Per-token KL: local vocabulary contribution then global reduce ---
    kl_local = _forward_kl_from_log_probs(teacher_log_prob, student_log_prob)
    # Every rank computes the same global KL value, so its backward pass must
    # retain the local vocabulary gradient instead of reducing that gradient a
    # second time through the autograd-aware collective.
    kl_local = _AllReduceForwardPassThroughBackward.apply(kl_local, tp_group)

    return kl_local


def _kl_forward_chunked(
    t_logits: torch.Tensor,
    s_logits: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Compute per-token forward KL in chunks to reduce peak memory.

    Processes ``chunk_size`` tokens at a time to bound forward temporaries.
    Autograd retains the intermediates needed for backward across chunks.

    Args:
        t_logits: Tensor of shape ``[tokens, vocab]`` containing teacher logits.
        s_logits: Tensor of shape ``[tokens, vocab]`` containing student logits.
        chunk_size: Number of tokens per chunk.

    Returns:
        Tensor of shape ``[tokens]`` containing per-token forward KL.
    """
    num_tokens = t_logits.shape[0]
    kl_parts: list[torch.Tensor] = []
    for start in range(0, num_tokens, chunk_size):
        end = min(start + chunk_size, num_tokens)
        t_chunk = t_logits[start:end]
        s_chunk = s_logits[start:end]
        teacher_logprob = F.log_softmax(t_chunk, dim=-1, dtype=torch.float32)
        student_logprob = F.log_softmax(s_chunk, dim=-1, dtype=torch.float32)
        kl_parts.append(_forward_kl_from_log_probs(teacher_logprob, student_logprob))
    return torch.cat(kl_parts, dim=0)


def _kl_forward_raw_chunk(
    t_logits: torch.Tensor,
    s_logits: torch.Tensor,
    *,
    temperature: float,
    fp32_upcast: bool,
) -> torch.Tensor:
    """Compute a raw-logit chunk's KL with chunk-local preprocessing.

    Args:
        t_logits: Tensor of shape ``[tokens, vocab]`` containing teacher logits.
        s_logits: Tensor of shape ``[tokens, vocab]`` containing student logits.
        temperature: Temperature captured for this forward call.
        fp32_upcast: Whether to cast logits before temperature scaling.

    Returns:
        Tensor of shape ``[tokens]`` containing per-token forward KL.
    """
    if fp32_upcast:
        t_logits = t_logits.float()
    if temperature != 1.0:
        t_logits = t_logits.mul(1.0 / temperature)
    teacher_logprob = F.log_softmax(t_logits, dim=-1, dtype=torch.float32)
    del t_logits
    if fp32_upcast:
        s_logits = s_logits.float()
    if temperature != 1.0:
        s_logits = s_logits.mul(1.0 / temperature)
    student_logprob = F.log_softmax(s_logits, dim=-1, dtype=torch.float32)
    del s_logits
    return _forward_kl_from_log_probs(teacher_logprob, student_logprob)


class KDLoss(nn.Module):
    """Forward KL divergence loss for knowledge distillation.

    Computes ``KL(P_teacher ‖ P_student)`` averaged over valid (non-padding) tokens.

    Supports tensor-parallel (TP) training: when logits are vocab-sharded ``DTensor``s, the TP
    group is inferred automatically and a distributed softmax is used to avoid gathering the full
    vocabulary on each rank.  A ``tp_group`` can also be supplied explicitly.

    Args:
        ignore_index: Label value marking padding tokens (default ``-100``).
        temperature: Softmax temperature *T*.  Both teacher and student logits are divided by *T*
            before computing probabilities.  The loss is then multiplied by *T²* so that gradient
            magnitudes remain independent of the chosen temperature (Hinton et al., 2015).
        fp32_upcast: Cast logits to float32 before computing softmax / log-softmax for numerical
            stability (default ``True``).
        tp_group: Explicit TP process group.  When ``None`` (default) the group is inferred from
            the DTensor placement of ``student_logits``, or the non-TP path is used for plain
            tensors.
        chunk_size: When positive, valid tokens are processed in chunks of this size to avoid
            materializing the full ``[num_valid_tokens, vocab_size]`` probability matrix in fp32.
            With a Python scalar temperature, multi-chunk logits up to 32 bits use chunk-local
            preprocessing. Other inputs retain the existing preprocessing path.
            ``0`` (default) disables chunking.
            Ignored when using the TP path.
    """

    def __init__(
        self,
        ignore_index: int = -100,
        temperature: float = 1.0,
        fp32_upcast: bool = True,
        tp_group: torch.distributed.ProcessGroup | None = None,
        chunk_size: int = 0,
    ) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.temperature = temperature
        self.fp32_upcast = fp32_upcast
        self.tp_group = tp_group
        self.chunk_size = chunk_size

    def forward(  # ty: ignore[invalid-mutable-override]
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        num_batch_labels: int | None = None,
    ) -> torch.Tensor:
        """Compute the KD loss.

        Args:
            student_logits: Tensor of shape ``[..., vocab]`` with arbitrary
                leading dimensions. Under TP, the local tensor has shape
                ``[..., local_vocab]`` with ``Shard(-1)`` placement.
            teacher_logits: Tensor with the same global and local shape contract
                as ``student_logits``.
            labels: Tensor of shape ``[...]`` matching the logits' leading
                dimensions. Positions equal to ``ignore_index`` are excluded.
            num_batch_labels: Total number of valid tokens across all gradient-accumulation steps.
                When provided the loss is ``sum(kl_per_token) / num_batch_labels``; otherwise it
                is ``mean(kl_per_token)`` over the valid tokens in this micro-batch.

        Returns:
            Scalar tensor containing zero-based forward KL.
        """
        # Exclude padding / ignored tokens from the loss.
        valid_mask = (labels != self.ignore_index).view(-1)
        num_valid = int(valid_mask.sum())
        if num_valid == 0:
            # Keep a zero student gradient without reducing the ignored logits.
            if isinstance(student_logits, DTensor):
                student_logits = student_logits.to_local()
            return student_logits[..., :0].sum()

        if student_logits.ndim > 2:
            student_logits = student_logits.view(-1, student_logits.shape[-1])
        if teacher_logits.ndim > 2:
            teacher_logits = teacher_logits.view(-1, teacher_logits.shape[-1])
        if labels.ndim > 1:
            labels = labels.view(-1)

        # Determine TP group: prefer explicit argument, then auto-detect from DTensor.
        tp_group = self.tp_group
        if tp_group is None and isinstance(student_logits, DTensor):
            tp_group = _infer_tp_group_from_dtensor(student_logits)

        if tp_group is not None:
            # TP path: keep local shards to avoid gathering the full vocabulary.
            if isinstance(student_logits, DTensor):
                student_logits = student_logits.to_local()
            if isinstance(teacher_logits, DTensor):
                teacher_logits = teacher_logits.to_local()
        else:
            # Non-TP path: materialise full tensors.
            if isinstance(student_logits, DTensor):
                student_logits = student_logits.full_tensor()
            if isinstance(teacher_logits, DTensor):
                teacher_logits = teacher_logits.full_tensor()
            if isinstance(labels, DTensor):
                labels = labels.full_tensor()

        if (
            num_valid == valid_mask.numel()
            and teacher_logits.shape[0] == num_valid
            and student_logits.shape[0] == num_valid
        ):
            t_logits = teacher_logits
            s_logits = student_logits
        else:
            t_logits = teacher_logits[valid_mask]
            s_logits = student_logits[valid_mask]

        # Tensor temperatures retain the original gradient-reduction order.
        # Wider logits keep full-token preprocessing to release raw FP64 gathers before chunking.
        if (
            tp_group is None
            and 0 < self.chunk_size < t_logits.shape[0]
            and not isinstance(self.temperature, torch.Tensor)
            and t_logits.element_size() <= 4
            and s_logits.element_size() <= 4
        ):
            kl_parts: list[torch.Tensor] = []
            # Split shares one backward concatenation across all token chunks.
            for t_chunk, s_chunk in zip(t_logits.split(self.chunk_size), s_logits.split(self.chunk_size)):
                kl_parts.append(
                    _kl_forward_raw_chunk(t_chunk, s_chunk, temperature=self.temperature, fp32_upcast=self.fp32_upcast)
                )
            kl_per_token = torch.cat(kl_parts, dim=0)
        else:
            # Up-cast to fp32 for numerical stability and apply temperature scaling.
            if self.fp32_upcast:
                t_logits = t_logits.float()
                s_logits = s_logits.float()

            if self.temperature != 1.0:
                t_logits = t_logits.mul(1.0 / self.temperature)
                s_logits = s_logits.mul(1.0 / self.temperature)

            # Compute per-token forward KL: sum(P * (log P - log Q)).
            if tp_group is not None:
                kl_per_token = _kl_forward_tp(t_logits, s_logits, tp_group)
            elif self.chunk_size > 0:
                kl_per_token = _kl_forward_chunked(t_logits, s_logits, self.chunk_size)
            else:
                teacher_logprob = F.log_softmax(t_logits, dim=-1, dtype=torch.float32)
                student_logprob = F.log_softmax(s_logits, dim=-1, dtype=torch.float32)
                kl_per_token = _forward_kl_from_log_probs(teacher_logprob, student_logprob).view(-1)

        # T² scaling: dividing logits by T scales gradients by 1/T², so we multiply the loss by
        # T² to keep gradient magnitudes independent of temperature (Hinton et al., 2015).
        if self.temperature != 1.0:
            kl_per_token = kl_per_token * (self.temperature**2)

        if num_batch_labels is not None:
            return torch.sum(kl_per_token) / num_batch_labels
        else:
            return torch.mean(kl_per_token)
