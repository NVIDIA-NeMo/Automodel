# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""End-of-run summary of a training recipe run as its performance benchmark.

``benchmark: true`` (or ``--benchmark``) runs a training recipe as its performance benchmark. Its summary averages
the optimizer steps after ``ci.perf_testing.warmup_steps`` the way Core Models averages a performance run and the
legacy benchmarking recipe averaged its timed iterations: the tokens of those steps over their time, and MFU
weighted by step time. A step's time is its token count over its tokens per second, two fields of its step line.
"""

import contextlib
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BenchmarkSummaryConfig:
    """Typed view over the summary of a benchmark run.

    Attributes:
        warmup_steps: Leading optimizer steps that the averages leave out (``ci.perf_testing.warmup_steps``).
        json_output_path: Where the summary is also written as JSON (``ci.perf_testing.json_output_path``), or
            None for the log line alone.
        global_batch_size: The run's global batch size, reported next to the averages.
        local_batch_size: The run's local batch size, reported next to the averages.
    """

    warmup_steps: int = 0
    json_output_path: str | None = None
    global_batch_size: int | None = None
    local_batch_size: int | None = None

    def build(self) -> "BenchmarkSummary":
        """An empty summary that the training loop records its steps into."""
        return BenchmarkSummary(self)


@dataclass(frozen=True)
class _Step:
    step: int
    tokens: float
    seconds: float
    mfu: float | None


class BenchmarkSummary:
    """Steady-state throughput of a benchmark run, over the steps after its warmup."""

    def __init__(self, config: BenchmarkSummaryConfig) -> None:
        """Start a summary with no recorded steps.

        Args:
            config: The window, output path and batch sizes of the summary.
        """
        self.config = config
        self._steps: list[_Step] = []

    def record(self, step: int, tokens: float, tokens_per_second: float, mfu: float | None) -> None:
        """Add one optimizer step. A step without tokens has no time and is left out.

        Args:
            step: The step number of its step line.
            tokens: Tokens of the step (``num_tokens_per_step``), the numerator of its tokens per second.
            tokens_per_second: Global tokens per second of the step (``tps``).
            mfu: MFU of the step in percent, or None when the model has no FLOPs formula.
        """
        if tokens_per_second > 0:
            self._steps.append(_Step(step, tokens, tokens / tokens_per_second, mfu))

    def summarize(self, world_size: int) -> dict[str, Any]:
        """Average the steps after the warmup, under the field names of the legacy benchmark summary.

        Args:
            world_size: Number of GPUs. The per-GPU throughput divides by it, as the step line does.

        Returns:
            ``total_steps``, ``warmup_steps``, ``training_steps``, ``first_training_step``,
            ``warmup_time_seconds``, ``training_time_seconds``, ``avg_iter_time_seconds``, ``avg_mfu_percent``,
            ``tokens_per_second``, ``tokens_per_second_per_gpu``, ``world_size``, ``global_batch_size`` and
            ``local_batch_size``. The averages are None when no step comes after the warmup, and
            ``avg_mfu_percent`` is None when an averaged step has no MFU.
        """
        warmup_steps = self.config.warmup_steps
        warmup, measured = self._steps[:warmup_steps], self._steps[warmup_steps:]
        training_time = sum(step.seconds for step in measured)
        tokens_per_second = sum(step.tokens for step in measured) / training_time if measured else None
        timed_mfu = [(step.mfu, step.seconds) for step in measured if step.mfu is not None]
        avg_mfu = None
        if measured and len(timed_mfu) == len(measured):
            avg_mfu = sum(mfu * seconds for mfu, seconds in timed_mfu) / training_time
        return {
            "total_steps": len(self._steps),
            "warmup_steps": warmup_steps,
            "training_steps": len(measured),
            "first_training_step": measured[0].step if measured else None,
            "warmup_time_seconds": sum(step.seconds for step in warmup),
            "training_time_seconds": training_time,
            "avg_iter_time_seconds": training_time / len(measured) if measured else None,
            "avg_mfu_percent": avg_mfu,
            "tokens_per_second": tokens_per_second,
            "tokens_per_second_per_gpu": None if tokens_per_second is None else tokens_per_second / max(world_size, 1),
            "world_size": world_size,
            "global_batch_size": self.config.global_batch_size,
            "local_batch_size": self.config.local_batch_size,
        }

    def report(self, world_size: int) -> dict[str, Any]:
        """Log the summary, and write it as JSON when the config names a path. Call it on one rank.

        Args:
            world_size: Number of GPUs.

        Returns:
            The summary, as :meth:`summarize` returns it.
        """
        summary = self.summarize(world_size)
        logger.info(format_benchmark_summary(summary))
        if self.config.json_output_path is not None:
            written = write_benchmark_summary(summary, self.config.json_output_path)
            logger.info("Benchmark summary saved to %s", written.absolute())
        return summary


def format_benchmark_summary(summary: dict[str, Any]) -> str:
    """The log line of a summary from :meth:`BenchmarkSummary.summarize`.

    Args:
        summary: The summary to print.

    Returns:
        ``benchmark summary: <n> steps after <w> warmup steps | avg step time <s> s | tps <x>(<y>/gpu) | mfu <z>``,
        without the MFU field when the summary has none, or a line without numbers when no step comes after the
        warmup.
    """
    if not summary["training_steps"]:
        return (
            f"benchmark summary: none of the {summary['total_steps']} steps comes after "
            f"{summary['warmup_steps']} warmup steps"
        )
    line = (
        f"benchmark summary: {summary['training_steps']} steps after {summary['warmup_steps']} warmup steps | "
        f"avg step time {summary['avg_iter_time_seconds']:.3f} s | "
        f"tps {summary['tokens_per_second']:.2f}({summary['tokens_per_second_per_gpu']:.2f}/gpu)"
    )
    if summary["avg_mfu_percent"] is not None:
        line += f" | mfu {summary['avg_mfu_percent']:.6f}"
    return line


def write_benchmark_summary(summary: dict[str, Any], path: str | Path) -> Path:
    """Write a summary as strict JSON atomically, creating the parent directory.

    Serializes with ``allow_nan=False`` before touching disk, writes UTF-8 LF
    content to a sibling temporary file in ``path.parent``, flushes and
    ``fsync``s the file descriptor, and atomically replaces the destination via
    :func:`os.replace`. Any error unlinks the temporary file so no partial or
    orphaned artifacts remain.

    Args:
        summary: The summary to write.
        path: The JSON file.

    Returns:
        The path written.

    Raises:
        ValueError: If ``summary`` contains non-finite floats (``NaN``, ``Infinity``).
        TypeError: If ``summary`` contains non-JSON-serializable values.
    """
    target = Path(path)
    serialized = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=".benchmark_summary.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(serialized)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
        raise
    return target
