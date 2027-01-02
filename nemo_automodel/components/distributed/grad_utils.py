# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from collections.abc import Iterable

import torch
from torch.distributed.tensor import DTensor

from nemo_automodel.components.distributed.tensor_utils import to_local_if_dtensor


def _supports_direct_norm(src: torch.dtype, dst: torch.dtype) -> bool:
    """Return whether ``torch.linalg.vector_norm`` accepts ``src -> dst`` without narrowing."""
    if src == dst:
        return True
    if not src.is_floating_point or not dst.is_floating_point:
        return False
    try:
        src_info = torch.finfo(src)
        dst_info = torch.finfo(dst)
    except (TypeError, ValueError):
        return False
    return dst_info.bits >= src_info.bits and dst_info.max >= src_info.max and dst_info.tiny <= src_info.tiny


def _compute_grad_norm_terms(
    local_grads: list[torch.Tensor],
    norm_type: float,
    dtype: torch.dtype,
) -> list[torch.Tensor]:
    """Compute per-gradient norms, batching compatible shards and casting narrowing shards one at a time."""
    direct_by_key: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    per_grad_norms: list[torch.Tensor] = []
    for g in local_grads:
        if _supports_direct_norm(g.dtype, dtype):
            direct_by_key.setdefault((g.device, g.dtype), []).append(g)
        else:
            per_grad_norms.append(torch.linalg.vector_norm(g.to(dtype=dtype), norm_type, dtype=dtype))

    for dev_grads in direct_by_key.values():
        if norm_type in (1.0, 2.0) and len(dev_grads) > 1:
            try:
                per_grad_norms.extend(torch._foreach_norm(dev_grads, norm_type, dtype=dtype))
            except RuntimeError:
                per_grad_norms.extend(torch.linalg.vector_norm(g, norm_type, dtype=dtype) for g in dev_grads)
        else:
            per_grad_norms.extend(torch.linalg.vector_norm(g, norm_type, dtype=dtype) for g in dev_grads)

    return per_grad_norms


def clip_grad_by_total_norm_(
    parameters: Iterable[torch.Tensor | DTensor] | torch.Tensor | DTensor,
    max_grad_norm: int | float,
    total_norm: float,
    dtype: torch.dtype = torch.float32,
) -> None:
    """Clips gradient of an iterable of parameters by total norm.

    Taken and modified from: https://github.com/NVIDIA/Megatron-LM/blob/a695b2bd2a0ca9ca63385a48c41a1c5a033cdd1e/megatron/core/optimizer/clip_grads.py#L138

    Note that the gradients are modified in place.

    Args:
        parameters (Iterable[torch.Tensor | DTensor] | torch.Tensor | DTensor):
            An iterable of Tensors or DTensors, or a single Tensor or DTensor
            that will have gradients normalized.
        max_grad_norm (float | int): Maximum norm of the gradients.
        total_norm (float): The pre-computed total norm of the gradients to use for scaling.
        dtype (torch.dtype, optional): Data type to cast gradients for scaling. Defaults to torch.float32.
    """
    clip_coeff = max_grad_norm / (total_norm + 1.0e-6)
    if clip_coeff >= 1.0:
        return

    params: Iterable[torch.Tensor | DTensor]
    if isinstance(parameters, (torch.Tensor, DTensor)):
        params = [parameters]
    else:
        params = parameters

    # Scale local gradient tensors in place so non-fp32 gradients (e.g., bf16/fp16)
    # are actually clipped rather than scaling a discarded temporary copy.
    grads_by_device: dict[torch.device, list[torch.Tensor]] = {}
    for p in params:
        if p.grad is None:
            continue
        grad = to_local_if_dtensor(p.grad.detach())
        grads_by_device.setdefault(grad.device, []).append(grad)

    for grads in grads_by_device.values():
        if len(grads) == 1:
            grads[0].mul_(clip_coeff)
        else:
            try:
                torch._foreach_mul_(grads, clip_coeff)
            except RuntimeError:
                for g in grads:
                    g.mul_(clip_coeff)


def get_grad_norm(
    parameters: Iterable[torch.Tensor | DTensor] | torch.Tensor | DTensor,
    dp_cp_group: torch.distributed.ProcessGroup | None,
    tp_group: torch.distributed.ProcessGroup | None,
    norm_type: int | float = 2,
    dtype: torch.dtype = torch.float32,
) -> float:
    """Calculate the norm of gradients.

    Taken and modified from: https://github.com/NVIDIA/Megatron-LM/blob/a695b2bd2a0ca9ca63385a48c41a1c5a033cdd1e/megatron/core/optimizer/clip_grads.py#L51

    Args:
        parameters (Iterable[torch.Tensor | DTensor] | torch.Tensor | DTensor):
            An iterable of Tensors or DTensors, or a single Tensor or DTensor
            that will have gradient norm calculated.
        dp_cp_group (torch.distributed.ProcessGroup | None): Process group for data and context parallel communication.
        tp_group (torch.distributed.ProcessGroup | None): Process group for tensor parallel communication.
        norm_type (int | float): Type of the used p-norm. Can be ``'inf'`` for
            infinity norm.
        dtype (torch.dtype, optional): Accumulation dtype for norm reductions. Defaults to torch.float32.

    Returns:
        float: Total norm of the gradients (viewed as a single vector)
    """
    params: Iterable[torch.Tensor | DTensor]
    if isinstance(parameters, (torch.Tensor, DTensor)):
        params = [parameters]
    else:
        params = parameters

    # Collect local gradient shards directly without materializing full-model fp32 copies.
    local_grads = [to_local_if_dtensor(p.grad.detach()) for p in params if p.grad is not None]
    if local_grads:
        device = local_grads[0].device
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    norm_type = float(norm_type)
    if not local_grads:
        total_norm_tensor = torch.zeros(1, dtype=dtype, device=device)
    elif norm_type == torch.inf:
        maxes = [g.abs().amax().to(dtype=dtype) for g in local_grads if g.numel() > 0]
        total_norm_tensor = (
            torch.stack(maxes).amax().unsqueeze(0) if maxes else torch.zeros(1, dtype=dtype, device=device)
        )
    else:
        per_grad_norms = _compute_grad_norm_terms(local_grads, norm_type, dtype)
        stacked_norms = torch.stack(per_grad_norms)
        if norm_type == 2.0:
            total_norm_tensor = stacked_norms.square().sum().unsqueeze(0)
        elif norm_type == 1.0:
            total_norm_tensor = stacked_norms.sum().unsqueeze(0)
        else:
            total_norm_tensor = stacked_norms.pow(norm_type).sum().unsqueeze(0)

    # Reduce across all data-parallel/CP ranks and then all tensor-parallel ranks.
    reduce_op = torch.distributed.ReduceOp.MAX if norm_type == torch.inf else torch.distributed.ReduceOp.SUM
    torch.distributed.all_reduce(total_norm_tensor, op=reduce_op, group=dp_cp_group)
    torch.distributed.all_reduce(total_norm_tensor, op=reduce_op, group=tp_group)

    if norm_type == torch.inf:
        return float(total_norm_tensor.item())
    return float(total_norm_tensor.item() ** (1.0 / norm_type))
