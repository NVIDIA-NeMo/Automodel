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

"""Shared packed-sequence metadata for dense and MoE Qwen3.5 models."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from nemo_automodel.components.models.common.packing import (
    flatten_packed_sequence_metadata,
    is_indexed_packed_mask,
)


@dataclass(frozen=True)
class HostTensor:
    """Keep a CPU metadata tensor outside distributed input device transfers."""

    tensor: torch.Tensor


@dataclass(frozen=True)
class GatedDeltaPackedMetadata:
    """Packed-sequence metadata shared by every GatedDeltaNet layer.

    Args:
        document_ids: Indexed document mask of shape [batch, sequence] on the
            compute device, with zero denoting padding.
        indices: Flattened valid-token indices of shape [tokens] in int64 on the
            compute device.
        cu_seqlens: Cumulative document lengths of shape [documents + 1] on the
            compute device (int64 for FLA chunk planning).
        cu_seqlens_cpu: CPU mirror of ``cu_seqlens`` with shape [documents + 1]
            for FLA host-side chunk planning.
        cu_seqlens_int32: Cumulative document lengths of shape [documents + 1]
            in int32 on the compute device for varlen attention kernels.
        conv_seq_idx: Per-token segment IDs of shape [1, tokens] (when padded)
            or [batch, sequence] (when dense) in int32 on the compute device
            for ``causal_conv1d_fn``.
        has_padding: Whether any token in ``[batch, sequence]`` is padded.
    """

    document_ids: torch.Tensor
    indices: torch.Tensor
    cu_seqlens: torch.Tensor
    cu_seqlens_cpu: torch.Tensor
    cu_seqlens_int32: torch.Tensor
    conv_seq_idx: torch.Tensor
    has_padding: bool


def prepare_gated_delta_packed_metadata(
    attention_mask: torch.Tensor | None,
    packed_seq_ids: torch.Tensor | None,
    *,
    packed_token_indices: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    compute_device: torch.device | None = None,
    host_packed_seq_ids: HostTensor | None = None,
) -> GatedDeltaPackedMetadata | None:
    """Prepare dataset-provided GatedDeltaNet metadata once per model forward.

    Args:
        attention_mask: Optional indexed document mask of shape [batch,
            sequence] or a backend-specific attention mask.
        packed_seq_ids: Optional indexed document IDs of shape [batch,
            sequence] supplied beside a backend-specific attention mask.
        packed_token_indices: Optional valid-token indices of shape [batch,
            sequence] before model-entry normalization or [tokens] afterward.
        cu_seqlens: Optional cumulative document lengths of shape [batch,
            max_documents + 1] before model-entry normalization or
            [documents + 1] afterward.
        compute_device: Device used by the decoder. Host document IDs and
            supplied metadata are transferred there after normalization.
        host_packed_seq_ids: CPU mirror of shape [batch, sequence] retained
            through distributed input transfer; it must match ``packed_seq_ids``.

    Returns:
        Device and CPU packed-sequence metadata whose tensor layouts are
        documented by :class:`GatedDeltaPackedMetadata`, or ``None`` for an
        unpacked mask.
    """
    # An explicit metadata bundle also represents a single
    # joined document, whose padding still needs gathering before recurrence.
    has_metadata = packed_token_indices is not None or cu_seqlens is not None
    document_ids = None
    metadata_candidate = None
    for candidate in (packed_seq_ids, attention_mask):
        if candidate is None or candidate.dtype == torch.bool or candidate.dim() != 2:
            continue
        if metadata_candidate is None:
            metadata_candidate = candidate
        candidate_cpu = (
            host_packed_seq_ids.tensor
            if candidate is packed_seq_ids and host_packed_seq_ids is not None
            else candidate.detach().to(device="cpu")
        )
        if is_indexed_packed_mask(candidate_cpu):
            document_ids = candidate
            break
    if document_ids is None and has_metadata:
        document_ids = metadata_candidate
    if document_ids is None:
        return None

    if packed_token_indices is None or cu_seqlens is None:
        raise ValueError("Packed Qwen3.5 inputs require dataset-provided packed_token_indices and cu_seqlens.")
    if packed_token_indices.ndim != 1 or cu_seqlens.ndim != 1:
        packed_token_indices, cu_seqlens = flatten_packed_sequence_metadata(
            packed_token_indices,
            cu_seqlens,
            batch_size=document_ids.shape[0],
            sequence_length=document_ids.shape[1],
        )
    cu_seqlens = cu_seqlens.to(torch.long)
    cu_seqlens_cpu = cu_seqlens.detach().cpu()
    if compute_device is not None and document_ids.device != compute_device:
        if document_ids.device.type == "cpu" and compute_device.type == "cuda":
            document_ids = document_ids.pin_memory()
        document_ids = document_ids.to(device=compute_device, non_blocking=True)
    target_device = document_ids.device
    indices_dev = packed_token_indices.to(device=target_device, dtype=torch.long, non_blocking=True)
    cu_seqlens_dev = cu_seqlens.to(device=target_device, non_blocking=True)
    cu_seqlens_int32 = cu_seqlens_dev.to(torch.int32)
    batch_size, seq_len = document_ids.shape
    has_padding = indices_dev.numel() != batch_size * seq_len
    if has_padding:
        lengths = cu_seqlens_dev[1:] - cu_seqlens_dev[:-1]
        conv_seq_idx = torch.repeat_interleave(
            torch.arange(lengths.numel(), device=target_device, dtype=torch.int32),
            lengths,
            output_size=indices_dev.numel(),
        ).unsqueeze(0)
    else:
        conv_seq_idx = document_ids.to(torch.int32).contiguous()
    return GatedDeltaPackedMetadata(
        document_ids=document_ids,
        indices=indices_dev,
        cu_seqlens=cu_seqlens_dev,
        cu_seqlens_cpu=cu_seqlens_cpu,
        cu_seqlens_int32=cu_seqlens_int32,
        conv_seq_idx=conv_seq_idx,
        has_padding=has_padding,
    )


def resolve_te_packed_metadata(
    packed_gdn_metadata: GatedDeltaPackedMetadata | None,
    *,
    packed_token_indices: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    batch_size: int,
    sequence_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return int64 ``indices`` and int32 ``cu_seqlens`` on ``device`` for TE packed attention.

    Args:
        packed_gdn_metadata: Optional precomputed packed metadata owned by the
            model forward pass.
        packed_token_indices: Optional token indices of shape ``[batch, sequence]``
            or ``[tokens]`` when ``packed_gdn_metadata`` is absent.
        cu_seqlens: Optional cumulative sequence lengths of shape
            ``[batch, max_documents + 1]`` or ``[documents + 1]``.
        batch_size: Padded batch dimension of the hidden states.
        sequence_length: Padded sequence dimension of the hidden states.
        device: Target compute device for the returned tensors.

    Returns:
        Tuple ``(indices, cu_seqlens_int32)`` where ``indices`` has shape
        ``[tokens]`` with dtype ``torch.long`` on ``device`` and
        ``cu_seqlens_int32`` has shape ``[documents + 1]`` with dtype
        ``torch.int32`` on ``device``.
    """
    if packed_gdn_metadata is not None:
        indices = packed_gdn_metadata.indices
        cu_seqlens_int32 = packed_gdn_metadata.cu_seqlens_int32
    else:
        if packed_token_indices is None or not isinstance(cu_seqlens, torch.Tensor):
            raise ValueError("Packed Qwen3.5 TE attention requires cu_seqlens alongside packed_token_indices.")
        if packed_token_indices.ndim != 1 or cu_seqlens.ndim != 1:
            indices, cu_seqlens_int32 = flatten_packed_sequence_metadata(
                packed_token_indices,
                cu_seqlens,
                batch_size=batch_size,
                sequence_length=sequence_length,
            )
        else:
            indices, cu_seqlens_int32 = packed_token_indices, cu_seqlens
    if indices.dtype != torch.long or indices.device != device:
        indices = indices.to(device=device, dtype=torch.long)
    if cu_seqlens_int32.dtype != torch.int32 or cu_seqlens_int32.device != device:
        cu_seqlens_int32 = cu_seqlens_int32.to(device=device, dtype=torch.int32)
    return indices, cu_seqlens_int32
