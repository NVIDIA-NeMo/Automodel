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

import json
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List

import torch
import torch.distributed as dist

from nemo_automodel.shared.import_utils import safe_import

# Records buffered in memory before a write. Referenced by every signature that exposes
# the setting so the three defaults cannot drift apart.
DEFAULT_BUFFER_SIZE = 100


@dataclass
class MetricsSample:
    """Single timestamped metrics record."""

    step: int
    epoch: int
    metrics: Dict[str, Any] = field(default_factory=dict)
    timestamp: str | None = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "epoch": self.epoch,
            "timestamp": self.timestamp,
        } | self.metrics

    def __post_init__(self) -> None:
        self.timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def stack_and_move_tensor_metrics_to_cpu(metric_vector: List[MetricsSample]) -> List[MetricsSample]:
    """Convert tensor metrics in buffered samples to CPU-backed scalar or list values."""

    # Find all tensor metrics, stack them per metric name across samples, move to CPU,
    # then place CPU tensors back into the original metrics.
    def extract_tensor_metric_names(metric: MetricsSample) -> tuple[str, ...]:
        names = [name for name, value in metric.metrics.items() if isinstance(value, torch.Tensor)]
        # Sort for stable grouping and use tuple as a hashable key
        return tuple(sorted(names))

    if len(metric_vector) == 0:
        return metric_vector

    # Group sample indices by the exact set of tensor metric names they contain
    grouped_indices_by_names: dict[tuple[str, ...], list[int]] = {}
    for sample_index, metric in enumerate(metric_vector):
        names_key = extract_tensor_metric_names(metric)
        if names_key not in grouped_indices_by_names:
            grouped_indices_by_names[names_key] = []
        grouped_indices_by_names[names_key].append(sample_index)

    # For each group, stack tensors per metric name, move to CPU, and redistribute
    for names_key, indices in grouped_indices_by_names.items():
        if len(names_key) == 0:
            continue  # no tensor metrics in this group

        # Stack per metric name across all samples in the group
        stacked_by_name = {}
        for name in names_key:
            stacked = torch.stack([metric_vector[i].metrics[name] for i in indices])
            # Detach in case these require grad and move to CPU once
            stacked_by_name[name] = stacked.detach().cpu()

        # Write back the CPU tensors to each sample's metrics
        for pos, sample_index in enumerate(indices):
            for name in names_key:
                t = stacked_by_name[name][pos]
                metric_vector[sample_index].metrics[name] = t.item() if t.numel() == 1 else t.tolist()

    return metric_vector


class MetricLogger:
    """
    Simple JSON Lines logger.

    - Appends one JSON object per line.
    - Thread-safe writes via an internal lock.
    - Creates parent directories as needed.
    - UTF-8 without BOM, newline per record.
    """

    def __init__(
        self, filepath: str, *, flush: bool = False, append: bool = True, buffer_size: int = DEFAULT_BUFFER_SIZE
    ) -> None:
        # Validate before opening the file so a bad value cannot leak a descriptor.
        if not isinstance(buffer_size, int) or buffer_size < 1:
            raise ValueError("buffer_size must be a positive integer")
        self.filepath = os.path.abspath(filepath)
        # NOT `self.flush`: an instance attribute of that name shadows the flush() method
        # below, so callers get a bool back and calling it raises TypeError.
        self._fsync_on_write = flush
        self.buffer_size = buffer_size
        self.buffer: List[MetricsSample] = []
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(self.filepath) or ".", exist_ok=True)
        mode = "a" if append else "w"
        self._fp = open(self.filepath, mode, encoding="utf-8")

    def log(self, record: MetricsSample) -> None:
        # The buffer needs the lock too: a record added during a drain would be dropped with the old buffer.
        with self._lock:
            self.buffer.append(record)
            if len(self.buffer) >= self.buffer_size:
                self._drain()

    def _move_to_cpu(self, buffer: List[MetricsSample]) -> List[str]:
        lines: List[str] = []
        for record in stack_and_move_tensor_metrics_to_cpu(buffer):
            lines.append(json.dumps(record.to_dict(), ensure_ascii=False))
        return lines

    def _save(self, lines: List[str]) -> None:
        if len(lines) == 0:
            return
        self._fp.write("\n".join(lines) + "\n")
        if self._fsync_on_write:
            self._fp.flush()
            os.fsync(self._fp.fileno())

    def _drain(self) -> None:
        """Write buffered records out. Caller must hold ``self._lock``."""
        self._save(self._move_to_cpu(self.buffer))
        self.buffer = []

    def flush(self) -> None:
        """Write buffered records out to the file and fsync, without closing it.

        Lets a caller align durability with an external event -- a checkpoint boundary, say --
        instead of relying on the record count happening to reach ``buffer_size`` there.

        The fsync is unconditional, NOT gated on the ``flush=`` constructor flag. That flag
        controls whether every buffer-size-triggered write pays for an fsync; this method is
        an explicit, caller-chosen durability point, so it has to be durable under the
        default ``flush=False`` too. Draining into the file object alone would leave the
        records in the process's stdio buffer -- still lost to a crash, and invisible to
        anything reading the file -- which would make the guarantee empty exactly where it
        is being relied on.
        """
        with self._lock:
            self._drain()
            self._fp.flush()
            os.fsync(self._fp.fileno())

    def close(self) -> None:
        with self._lock:
            self._drain()
            try:
                self._fp.flush()
            except Exception:
                pass
            try:
                self._fp.close()
            except Exception:
                pass

    def __enter__(self) -> "MetricLogger":
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any) -> None:
        self.close()


class MetricLoggerDist(MetricLogger):
    """Rank-zero JSON Lines metric logger for distributed jobs."""

    def __init__(
        self, filepath: str, *, flush: bool = False, append: bool = True, buffer_size: int = DEFAULT_BUFFER_SIZE
    ) -> None:
        assert dist.is_initialized(), "torch.distributed must be initialized with MetricLoggerDist"
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        # Only rank 0 writes, so other ranks must not open the file. They may lack write
        # access on shared storage (seen with NFS root_squash).
        if self.rank != 0:
            return
        super().__init__(filepath, flush=flush, append=append, buffer_size=buffer_size)

    def log(self, record: MetricsSample) -> None:
        if self.rank != 0:
            return
        super().log(record)

    def flush(self) -> None:
        if self.rank != 0:
            return
        super().flush()

    def close(self) -> None:
        if self.rank != 0:
            return
        super().close()

    def __enter__(self) -> "MetricLoggerDist":
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any) -> None:
        if self.rank != 0:
            return
        self.close()


class TensorBoardMetricLogger(MetricLogger):
    """JSONL metric logger that mirrors numeric metrics to TensorBoard."""

    def __init__(
        self, filepath: str, *, flush: bool = False, append: bool = True, buffer_size: int = DEFAULT_BUFFER_SIZE
    ) -> None:
        _, tensorboard = safe_import(
            "torch.utils.tensorboard",
            msg="TENSORBOARD_LOG_DIR requires the optional tensorboard package.",
        )
        summary_writer_cls = tensorboard.SummaryWriter

        super().__init__(filepath, flush=flush, append=append, buffer_size=buffer_size)
        log_dir = os.environ.get("TENSORBOARD_LOG_DIR") or os.path.join(os.path.dirname(self.filepath), "tensorboard")
        # Preserve the stream identity of each JSONL file in the tag prefix:
        # the LLM recipe creates ``validation_<dataset>.jsonl`` loggers (one per
        # dataset) plus a weighted aggregate, each emitting the same unprefixed
        # keys (e.g. ``val_loss``) at the same step. Collapsing all of them to
        # one shared ``validation`` prefix would fuse distinct datasets into a
        # single misleading curve, so the dataset part of the filename rides
        # along with the stream.
        stem = os.path.splitext(os.path.basename(self.filepath))[0]
        if stem.startswith("validation"):
            dataset_part = stem[len("validation") :].lstrip("_-")
            stream = "validation" if not dataset_part else f"validation_{dataset_part}"
        else:
            stream = "train"
        self._tb_prefix = stream
        self._writer = summary_writer_cls(log_dir=log_dir)

    def log(self, record: MetricsSample) -> None:
        values = stack_and_move_tensor_metrics_to_cpu([record])[0]
        for name, value in values.metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self._writer.add_scalar(f"{self._tb_prefix}/{name}", value, values.step)
        super().log(values)

    def close(self) -> None:
        super().close()
        self._writer.flush()
        self._writer.close()


class TensorBoardMetricLoggerDist(TensorBoardMetricLogger):
    """Rank-zero JSONL + TensorBoard logger."""

    def __init__(
        self, filepath: str, *, flush: bool = False, append: bool = True, buffer_size: int = DEFAULT_BUFFER_SIZE
    ) -> None:
        self.rank = dist.get_rank()
        if self.rank == 0:
            super().__init__(filepath, flush=flush, append=append, buffer_size=buffer_size)

    def log(self, record: MetricsSample) -> None:
        if self.rank == 0:
            super().log(record)

    def flush(self) -> None:
        if self.rank != 0:
            return
        super().flush()

    def close(self) -> None:
        if self.rank == 0:
            super().close()

    def __enter__(self) -> "TensorBoardMetricLoggerDist":
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: Any) -> None:
        if self.rank != 0:
            return
        self.close()


def build_metric_logger(
    filepath: str, *, flush: bool = False, append: bool = True, buffer_size: int = DEFAULT_BUFFER_SIZE
) -> MetricLogger:
    """Build a JSONL logger, optionally mirrored to TensorBoard via TENSORBOARD_LOG_DIR."""
    tensorboard_enabled = bool(os.environ.get("TENSORBOARD_LOG_DIR"))
    if dist.is_initialized():
        cls = TensorBoardMetricLoggerDist if tensorboard_enabled else MetricLoggerDist
    else:
        cls = TensorBoardMetricLogger if tensorboard_enabled else MetricLogger
    return cls(filepath, flush=flush, append=append, buffer_size=buffer_size)
