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

import json
import logging
import os

import pytest

from nemo_automodel.components.training.benchmark_summary import (
    BenchmarkSummary,
    BenchmarkSummaryConfig,
    format_benchmark_summary,
    write_benchmark_summary,
)

pytestmark = pytest.mark.cpu_only

_EXPECTED_SUMMARY_LINE = (
    "benchmark summary: 1 steps after 1 warmup steps | avg step time 10.000 s | tps 8192.00(1024.00/gpu)"
)


def _summary(
    warmup_steps: int, steps: list[tuple[int, float, float, float | None]], **config: object
) -> BenchmarkSummary:
    summary = BenchmarkSummaryConfig(warmup_steps=warmup_steps, **config).build()
    for step, tokens, tokens_per_second, mfu in steps:
        summary.record(step, tokens, tokens_per_second, mfu)
    return summary


def test_build_starts_an_empty_summary_with_its_config():
    config = BenchmarkSummaryConfig(warmup_steps=3, json_output_path="out.json")
    summary = config.build()
    assert summary.config is config
    assert summary.summarize(world_size=8)["total_steps"] == 0


def test_the_averages_leave_out_the_warmup_steps():
    steps = [(1, 81920, 1000.0, 10.0), (2, 81920, 2000.0, 20.0), (3, 81920, 8000.0, 40.0), (4, 81920, 6000.0, 30.0)]
    result = _summary(2, steps, global_batch_size=64, local_batch_size=2).summarize(world_size=8)
    seconds = 81920 / 8000.0 + 81920 / 6000.0
    assert result["total_steps"] == 4
    assert result["warmup_steps"] == 2
    assert result["training_steps"] == 2
    assert result["first_training_step"] == 3
    assert result["warmup_time_seconds"] == pytest.approx(81920 / 1000.0 + 81920 / 2000.0)
    assert result["training_time_seconds"] == pytest.approx(seconds)
    assert result["avg_iter_time_seconds"] == pytest.approx(seconds / 2)
    # Total tokens over total time, as Core Models and the legacy benchmarking recipe average.
    assert result["tokens_per_second"] == pytest.approx(2 * 81920 / seconds)
    assert result["tokens_per_second_per_gpu"] == pytest.approx(2 * 81920 / seconds / 8)
    # MFU weighted by step time: the slower step counts for more.
    assert result["avg_mfu_percent"] == pytest.approx((40.0 * 81920 / 8000.0 + 30.0 * 81920 / 6000.0) / seconds)
    assert (result["world_size"], result["global_batch_size"], result["local_batch_size"]) == (8, 64, 2)


def test_steps_with_more_tokens_weigh_more():
    # Packed or variable-length batches: the throughput is all tokens over all time, not a mean of step rates.
    result = _summary(0, [(1, 1000, 1000.0, None), (2, 3000, 3000.0, None)]).summarize(world_size=1)
    assert result["tokens_per_second"] == pytest.approx(4000 / 2.0)
    assert result["avg_iter_time_seconds"] == pytest.approx(1.0)


def test_a_step_without_mfu_leaves_mfu_out():
    result = _summary(0, [(1, 81920, 8000.0, 41.5), (2, 81920, 8000.0, None)]).summarize(world_size=8)
    assert result["avg_mfu_percent"] is None
    assert result["tokens_per_second"] == pytest.approx(8000.0)


def test_no_step_after_the_warmup_has_no_averages():
    result = _summary(2, [(1, 81920, 8000.0, 41.5), (2, 81920, 8000.0, 41.5)]).summarize(world_size=8)
    assert result["training_steps"] == 0
    assert result["first_training_step"] is None
    for key in ("avg_iter_time_seconds", "avg_mfu_percent", "tokens_per_second", "tokens_per_second_per_gpu"):
        assert result[key] is None, key
    assert format_benchmark_summary(result) == "benchmark summary: none of the 2 steps comes after 2 warmup steps"


def test_a_step_without_tokens_has_no_time_and_is_left_out():
    result = _summary(0, [(1, 0, 0.0, None), (2, 81920, 8000.0, 41.5)]).summarize(world_size=8)
    assert result["total_steps"] == 1
    assert result["first_training_step"] == 2


@pytest.mark.parametrize("mfu, tail", [(41.5, " | mfu 41.500000"), (None, "")])
def test_the_log_line(mfu, tail):
    result = _summary(1, [(1, 81920, 1000.0, mfu), (2, 81920, 8192.0, mfu)]).summarize(world_size=8)
    assert format_benchmark_summary(result) == _EXPECTED_SUMMARY_LINE + tail


def test_the_json_file_has_every_field(tmp_path):
    result = _summary(1, [(1, 81920, 1000.0, 41.5), (2, 81920, 8192.0, 41.5)]).summarize(world_size=8)
    written = write_benchmark_summary(result, tmp_path / "new" / "dir" / "summary.json")
    assert written == tmp_path / "new" / "dir" / "summary.json"
    assert json.loads(written.read_text()) == result


def test_report_logs_the_summary_and_writes_the_json(tmp_path, caplog):
    path = tmp_path / "out" / "summary.json"
    steps = [(1, 81920, 1000.0, 41.5), (2, 81920, 8192.0, 41.5)]
    summary = _summary(1, steps, json_output_path=str(path), global_batch_size=64, local_batch_size=2)
    with caplog.at_level(logging.INFO):
        result = summary.report(world_size=8)
    assert f"{_EXPECTED_SUMMARY_LINE} | mfu 41.500000" in caplog.text
    assert json.loads(path.read_text()) == result
    assert (result["global_batch_size"], result["local_batch_size"]) == (64, 2)


def test_report_writes_no_json_without_a_path(tmp_path, caplog, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with caplog.at_level(logging.INFO):
        _summary(0, [(1, 81920, 8192.0, 41.5)]).report(world_size=8)
    assert "benchmark summary: 1 steps after 0 warmup steps" in caplog.text
    assert list(tmp_path.iterdir()) == []


def test_write_benchmark_summary_atomic_fsync_lf_and_no_temp_files(tmp_path, monkeypatch):
    target = tmp_path / "nested" / "metrics.json"
    payload = {"world_size": 4, "avg_iter_time_seconds": 0.25}
    fsync_fds: list[int] = []
    replaced: list[tuple[str, str]] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def _spy_fsync(fd: int) -> None:
        fsync_fds.append(fd)
        real_fsync(fd)

    def _spy_replace(src, dst) -> None:
        replaced.append((str(src), str(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", _spy_fsync)
    monkeypatch.setattr(os, "replace", _spy_replace)

    written = write_benchmark_summary(payload, target)
    assert written == target
    raw_bytes = target.read_bytes()
    assert b"\r\n" not in raw_bytes
    assert raw_bytes == (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    assert len(fsync_fds) == 1
    assert len(replaced) == 1
    assert replaced[0][1] == str(target)
    assert [p.name for p in target.parent.iterdir()] == ["metrics.json"]


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_write_benchmark_summary_rejects_non_finite_without_modifying_existing_file(tmp_path, bad_value):
    target = tmp_path / "summary.json"
    original = json.dumps({"ok": 1}, indent=2) + "\n"
    target.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError):
        write_benchmark_summary({"bad": bad_value}, target)

    assert target.read_text(encoding="utf-8") == original
    assert [p.name for p in tmp_path.iterdir()] == ["summary.json"]

    missing_dir_target = tmp_path / "never_created" / "summary.json"
    with pytest.raises(ValueError):
        write_benchmark_summary({"bad": bad_value}, missing_dir_target)
    assert not missing_dir_target.parent.exists()


def test_write_benchmark_summary_cleans_up_temp_file_on_replace_and_fsync_failure(tmp_path, monkeypatch):
    target = tmp_path / "summary.json"
    original = json.dumps({"version": 1}, indent=2) + "\n"
    target.write_text(original, encoding="utf-8")

    def _fail_replace(_src, _dst) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", _fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        write_benchmark_summary({"version": 2}, target)

    assert target.read_text(encoding="utf-8") == original
    assert [p.name for p in tmp_path.iterdir()] == ["summary.json"]

    monkeypatch.undo()

    def _fail_fsync(_fd: int) -> None:
        raise OSError("simulated fsync failure")

    monkeypatch.setattr(os, "fsync", _fail_fsync)
    with pytest.raises(OSError, match="simulated fsync failure"):
        write_benchmark_summary({"version": 3}, target)

    assert target.read_text(encoding="utf-8") == original
    assert [p.name for p in tmp_path.iterdir()] == ["summary.json"]


def test_write_benchmark_summary_uses_short_temp_name_for_long_filename(tmp_path, monkeypatch):
    replaced: list[tuple[str, str]] = []
    real_replace = os.replace

    def _spy_replace(src, dst) -> None:
        replaced.append((str(src), str(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _spy_replace)

    # Verify temp filename is short and independent of destination filename on all platforms.
    long_name = "a" * 250 + ".json" if os.name != "nt" else "a" * 100 + ".json"
    target = tmp_path / long_name
    target.write_text(json.dumps({"version": 1}) + "\n", encoding="utf-8")

    written = write_benchmark_summary({"version": 2}, target)
    assert written == target
    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 2}
    assert len(replaced) == 1
    tmp_name = os.path.basename(replaced[0][0])
    assert len(tmp_name) <= 32
    assert long_name not in tmp_name
    assert [p.name for p in tmp_path.iterdir()] == [long_name]
