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

"""Per-channel SFT loss tracking."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
import torch


def _channel_id_or_zero(value: Any) -> int:
    """Keep valid positive integer channel IDs and map malformed values to ``0``.

    Args:
        value: Scalar integer or scalar ``int32``/``int64`` tensor of shape ``[]``.

    Returns:
        Positive 1-based channel ID in ``1..2**63 - 1``, or ``0`` if invalid.
    """
    if isinstance(value, torch.Tensor):
        if value.ndim or value.dtype not in (torch.int32, torch.int64):
            return 0
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, Integral):
        return 0
    number = int(value)
    return number if 0 < number < 2**63 else 0


def _integer_metadata(value: Any, device: torch.device) -> torch.Tensor:
    """Validate integer channel metadata before tensor promotion and move to ``device``.

    Args:
        value: Scalar, 1-D ``[batch]``, or 2-D ``[batch, num_docs]`` / ``[batch, sequence]``
            integer channel IDs as a ``torch.Tensor`` (``int32``/``int64``) or host sequence.
        device: Target device for the returned tensor.

    Returns:
        Int64 tensor on ``device`` matching the input shape (scalar, ``[batch]``, or 2-D),
        with malformed host elements normalized to ``0``.
    """
    if isinstance(value, torch.Tensor):
        if value.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer channel metadata")
        return value.to(device=device, dtype=torch.long)
    # Object dtype keeps mixed Python values (e.g. True and 1) distinct.
    array = np.asarray(value, dtype=object)
    if array.ndim > 2:
        raise ValueError("Expected scalar, vector or matrix channel metadata")
    values = [_channel_id_or_zero(item) for item in array.flat]
    return torch.tensor(values, dtype=torch.long, device=device).reshape(array.shape)


@dataclass(frozen=True)
class ChannelLossConfig:
    """Configuration for per-channel SFT loss tracking.

    Attributes:
        enabled: Enable per-channel loss tracking (``loss_<channel>`` and
            ``tokens_<channel>`` metrics).
        channel_key: Dataset column/field name holding per-sample channel strings.
        default_channel: Fallback channel name for rows missing ``channel_key``.
    """

    enabled: bool = False
    channel_key: str = "channel"
    default_channel: str = "default"

    def __post_init__(self) -> None:
        if not isinstance(self.channel_key, str) or not self.channel_key.strip():
            raise ValueError(f"channel_loss.channel_key must be a non-empty string, got {self.channel_key!r}")
        if not isinstance(self.default_channel, str) or not self.default_channel.strip():
            raise ValueError(f"channel_loss.default_channel must be a non-empty string, got {self.default_channel!r}")

    def build(self, channel_names: Sequence[str]) -> "ChannelLossTracker":
        """Build a runtime :class:`ChannelLossTracker` from the dataset's channel vocabulary."""
        names = tuple(channel_names)
        if not names:
            raise ValueError("channel_loss requires at least one channel name")
        if len(names) != len(set(names)):
            raise ValueError(f"channel_loss channel names must be unique, got {names}")
        return ChannelLossTracker(names)


class ChannelLossTracker:
    """Tracks per-channel NLL sums and supervised token counts across microbatches and ranks.

    Channel IDs are 1-based integers matching ``names`` (``0`` is reserved for
    padding/ignored positions). Both rows of the FP64 step buffer are summed
    in one DP+CP collective. Counts are exact up to 2**53 tokens per step.
    """

    def __init__(self, names: Sequence[str]) -> None:
        self.names = tuple(names)
        self._stats: torch.Tensor | None = None

    def reset_step(self, device: torch.device | str) -> None:
        """Start a step with zero loss sums and counts, reserving column zero for errors."""
        self._stats = torch.zeros((2, len(self.names) + 1), dtype=torch.float64, device=device)

    @staticmethod
    def expand_batch_channel_ids(batch: dict[str, Any], labels: torch.Tensor) -> torch.Tensor | None:
        """Pop channel metadata from ``batch`` and expand it to token-level IDs.

        Mutates ``batch`` by popping ``"channel_ids"`` and ``"channel_id"`` so model
        forward never receives channel metadata.

        Args:
            batch: Microbatch mapping that may contain one of three layouts:
                1. Packed THD: ``batch["channel_ids"]`` of shape ``[batch, num_docs]``
                   (where ``num_docs`` is the per-pack document count) paired with
                   ``seq_lens_padded`` or ``seq_lens`` of shape ``[batch, num_docs]``.
                2. Unpacked sample-level: ``batch["channel_id"]`` of shape ``[batch]``
                   (or scalar for a single sample), broadcast across sequence axes.
                3. Token-level: ``batch["channel_ids"]`` matching ``labels.shape``.
            labels: Target token ID tensor of shape ``[batch, sequence]`` (or
                arbitrary leading dimensions matching the token layout).

        Returns:
            Int64 tensor of shape matching ``labels.shape`` on ``labels.device``
            holding 1-based channel IDs (``0`` for padding), or ``None`` if neither
            key was present in ``batch``.
        """
        raw_ids = batch.pop("channel_ids", None)
        raw_scalar = batch.pop("channel_id", None)

        if raw_ids is not None and raw_scalar is not None:
            raise ValueError("Expected only one of channel_id and channel_ids")
        if raw_ids is not None:
            raw_ids = _integer_metadata(raw_ids, labels.device)
            # THD document IDs can have the same shape as labels when one row
            # consists entirely of single-token documents.
            seq_lens = batch.get("seq_lens_padded")
            if seq_lens is None:
                seq_lens = batch.get("seq_lens")
            if seq_lens is not None:
                if not isinstance(seq_lens, torch.Tensor):
                    lengths = np.asarray(seq_lens)
                    if lengths.dtype.kind != "i":
                        raise ValueError("Expected integer document lengths")
                    seq_lens = torch.from_numpy(lengths.astype(np.int64, copy=False))
                seq_lens = seq_lens.to(device=labels.device, dtype=torch.long)
            if raw_ids.shape == labels.shape and (seq_lens is None or seq_lens.shape != raw_ids.shape):
                return raw_ids
            if seq_lens is None:
                raise ValueError(
                    f"Packed channel_ids with shape {tuple(raw_ids.shape)} requires seq_lens_padded or seq_lens "
                    f"to expand to labels shape {tuple(labels.shape)}"
                )

            if raw_ids.ndim == 1:
                raw_ids = raw_ids.unsqueeze(0)
            if seq_lens.ndim == 1:
                seq_lens = seq_lens.unsqueeze(0)
            if raw_ids.shape != seq_lens.shape:
                raise ValueError(
                    f"channel_ids shape {tuple(raw_ids.shape)} does not match seq_lens shape {tuple(seq_lens.shape)}"
                )

            if raw_ids.ndim != 2 or labels.ndim != 2 or raw_ids.shape[0] != labels.shape[0]:
                raise ValueError("Packed channel_ids must have one row per label sequence")
            # Search physical document ends in parallel, ignoring negative collator sentinels.
            ends = seq_lens.clamp_min(0).cumsum(dim=1)
            positions = torch.arange(labels.shape[1], device=labels.device).expand_as(labels).contiguous()
            docs = torch.searchsorted(ends, positions, right=True)
            return torch.nn.functional.pad(raw_ids, (0, 1)).gather(1, docs)

        if raw_scalar is not None:
            raw_scalar = _integer_metadata(raw_scalar, labels.device)
            if raw_scalar.numel() != labels.shape[0] or (raw_scalar.ndim and raw_scalar.shape[0] != labels.shape[0]):
                raise ValueError("Expected one integer channel_id per sample")
            view_shape = (labels.shape[0],) + (1,) * (labels.ndim - 1)
            return raw_scalar.reshape(view_shape).expand_as(labels).contiguous()

        return None

    def training_ids(self, batch: dict[str, Any]) -> torch.Tensor:
        """Expand training channel IDs, deferring malformed metadata errors until reduction.

        Mutates ``batch`` by popping ``"channel_ids"`` and ``"channel_id"``.

        Args:
            batch: Training microbatch mapping containing ``"labels"`` of shape
                ``[batch, sequence]`` (or arbitrary leading token dimensions) and
                optional ``"channel_id"`` or ``"channel_ids"`` metadata.

        Returns:
            Int64 tensor of shape matching ``batch["labels"].shape`` on
            ``batch["labels"].device`` holding 1-based channel IDs (all zeros when
            metadata is missing or malformed, with the error recorded in the step buffer).
        """
        labels = batch["labels"]
        try:
            ids = self.expand_batch_channel_ids(batch, labels)
        except (TypeError, ValueError):
            ids = None
        if ids is not None:
            return ids
        if self._stats is None:
            self.reset_step(labels.device)
        assert self._stats is not None
        self._stats[0, 0] += 1
        return torch.zeros_like(labels, dtype=torch.long)

    def accumulate(
        self,
        per_token_loss: torch.Tensor,
        channel_ids: torch.Tensor,
        labels: torch.Tensor,
        *,
        ignore_index: int = -100,
    ) -> None:
        """Accumulate unweighted per-token NLL and token counts into the active step buffer.

        Args:
            per_token_loss: Floating-point tensor of shape ``[...]`` matching
                ``labels.shape`` holding detached unweighted per-token NLL values.
            channel_ids: Integer tensor of shape ``[...]`` matching ``labels.shape``
                with 1-based channel IDs (``0`` for padding/ignored positions).
            labels: Target token ID tensor of shape ``[...]`` with arbitrary leading
                token dimensions.
            ignore_index: Target index excluded from channel loss and token counts.
        """
        if self._stats is None:
            self.reset_step(per_token_loss.device)
        assert self._stats is not None
        with torch.no_grad():
            loss = per_token_loss.reshape(-1).double()
            targets = labels.reshape(-1)
            ids = channel_ids.reshape(-1).long()
            if loss.numel() != targets.numel() or ids.numel() != targets.numel():
                self._stats[0, 0] += 1
                return
            supervised = (targets != -100) & (targets != ignore_index)
            valid = supervised & (ids > 0) & (ids <= len(self.names))
            # Invalid supervised IDs contribute only to the error count. Never
            # pass out-of-range indices to the CUDA scatter kernel.
            slots = ids.masked_fill(~valid, 0)
            self._stats[0].scatter_add_(0, slots, loss.masked_fill(~valid, 0))
            self._stats[1].scatter_add_(0, slots, supervised.double())

    def reduce_and_format_metrics(
        self,
        allreduce_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        *,
        expected_tokens: int | None = None,
    ) -> dict[str, float | int]:
        """Check coverage before the optimizer update and report token-weighted main-head NLL.

        Args:
            allreduce_fn: Sum an FP64 [2, channels + 1] tensor across DP and CP.
            expected_tokens: Global supervised token count before context sharding.

        Returns:
            Token counts and mean losses. Channels with no supervision omit their loss.
        """
        if self._stats is None:
            raise RuntimeError("Call reset_step before reducing channel loss")
        stats = self._stats if allreduce_fn is None else allreduce_fn(self._stats)
        loss_vals, count_vals = stats.detach().cpu().tolist()
        if loss_vals[0]:
            raise ValueError(
                f"channel_loss: missing or malformed channel_id or channel_ids in {int(loss_vals[0])} microbatch(es)"
            )
        if count_vals[0]:
            raise ValueError(
                f"channel_loss: {int(count_vals[0])} supervised token(s) have channel IDs outside 1..{len(self.names)}"
            )
        total = int(sum(count_vals[1:]))
        if expected_tokens is not None and total != expected_tokens:
            raise ValueError(f"channel_loss counted {total} supervised tokens, expected {expected_tokens}")

        metrics: dict[str, float | int] = {}
        for idx, name in enumerate(self.names, start=1):
            count = int(count_vals[idx])
            metrics[f"tokens_{name}"] = count
            if count > 0:
                metrics[f"loss_{name}"] = float(loss_vals[idx] / count)
        return metrics
