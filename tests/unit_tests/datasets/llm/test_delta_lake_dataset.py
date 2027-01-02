# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

"""Unit tests for Delta Lake dataset support."""

import os
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


def _deltalake_available():
    """Helper to check if deltalake is available."""
    try:
        import importlib

        importlib.import_module("deltalake")

        return True
    except ImportError:
        return False


class TestIsDeltaLakePath:
    """Tests for the is_delta_lake_path function."""

    def test_delta_protocol_prefix(self):
        """Test that delta:// prefix is recognized."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import is_delta_lake_path

        assert is_delta_lake_path("delta:///path/to/table") is True
        assert is_delta_lake_path("delta://catalog.schema.table") is True

    def test_dbfs_prefix(self):
        """Test that dbfs:/ prefix is recognized."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import is_delta_lake_path

        assert is_delta_lake_path("dbfs:/path/to/table") is True

    def test_abfss_prefix(self):
        """Test that abfss:// prefix is recognized."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import is_delta_lake_path

        assert is_delta_lake_path("abfss://container@account.dfs.core.windows.net/path") is True

    def test_s3_with_delta_hint(self):
        """Test that S3 paths with delta hint are recognized."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import is_delta_lake_path

        assert is_delta_lake_path("s3://bucket/path/my_delta_table") is True
        assert is_delta_lake_path("s3a://bucket/delta_table") is True

    def test_local_directory_with_delta_log(self, tmp_path: Path):
        """Test that local directories with _delta_log are recognized."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import is_delta_lake_path

        # Create a directory with _delta_log
        delta_log = tmp_path / "_delta_log"
        delta_log.mkdir()

        assert is_delta_lake_path(str(tmp_path)) is True

    def test_local_directory_without_delta_log(self, tmp_path: Path):
        """Test that local directories without _delta_log are not recognized."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import is_delta_lake_path

        assert is_delta_lake_path(str(tmp_path)) is False

    def test_non_delta_paths(self):
        """Test that non-delta paths are not recognized."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import is_delta_lake_path

        assert is_delta_lake_path("/path/to/file.json") is False
        assert is_delta_lake_path("org/dataset") is False

    def test_non_string_input(self):
        """Test that non-string inputs return False."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import is_delta_lake_path

        assert is_delta_lake_path(None) is False
        assert is_delta_lake_path(123) is False
        assert is_delta_lake_path(["path"]) is False


class TestNormalizeDeltaPath:
    """Tests for the _normalize_delta_path function."""

    def test_removes_delta_prefix(self):
        """Test that delta:// prefix is removed."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import _normalize_delta_path

        assert _normalize_delta_path("delta:///path/to/table") == "/path/to/table"
        assert _normalize_delta_path("delta://catalog.schema.table") == "catalog.schema.table"

    def test_preserves_other_paths(self):
        """Test that other path types are preserved."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import _normalize_delta_path

        assert _normalize_delta_path("/local/path") == "/local/path"
        assert _normalize_delta_path("s3://bucket/path") == "s3://bucket/path"
        assert _normalize_delta_path("dbfs:/path") == "dbfs:/path"


class TestCheckDeltalakeAvailable:
    """Tests for the _check_deltalake_available function."""

    def test_returns_boolean(self):
        """Test that function returns a boolean."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import _check_deltalake_available

        result = _check_deltalake_available()
        assert isinstance(result, bool)


@pytest.mark.skipif(not _deltalake_available(), reason="deltalake package not installed")
class TestDeltaLakeIterator:
    """Tests for the DeltaLakeIterator class (requires deltalake)."""

    def test_env_storage_options(self):
        """Test that environment variables are picked up for storage options."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import DeltaLakeIterator

        with patch.dict(os.environ, {"DATABRICKS_TOKEN": "test_token"}):
            # This will fail to actually connect, but we can test the storage options setup
            try:
                iterator = DeltaLakeIterator(
                    table_path="delta://fake/table",
                    storage_options={},
                )
                assert "DATABRICKS_TOKEN" in iterator.storage_options
                assert iterator.storage_options["DATABRICKS_TOKEN"] == "test_token"
            except Exception:
                # Expected to fail when trying to connect
                pass


class TestDeltaLakeDataset:
    """Tests for the DeltaLakeDataset class (requires deltalake)."""

    def test_streaming_mode_raises_on_len(self):
        """Test that __len__ raises in streaming mode."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import DeltaLakeDataset

        # Mock the DeltaTable to avoid actual file access
        with patch("nemo_automodel.components.datasets.llm.delta_lake_dataset.DeltaLakeIterator"):
            ds = DeltaLakeDataset.__new__(DeltaLakeDataset)
            ds.streaming = True

            with pytest.raises(RuntimeError, match="streaming mode"):
                len(ds)

    def test_streaming_mode_raises_on_getitem(self):
        """Test that __getitem__ raises in streaming mode."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import DeltaLakeDataset

        with patch("nemo_automodel.components.datasets.llm.delta_lake_dataset.DeltaLakeIterator"):
            ds = DeltaLakeDataset.__new__(DeltaLakeDataset)
            ds.streaming = True

            with pytest.raises(RuntimeError, match="streaming mode"):
                _ = ds[0]

    def test_shard_returns_self(self):
        """Test that shard() returns self and delegates to the iterator."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import DeltaLakeDataset

        # Patch the iterator to avoid touching real backends and to assert delegation
        with patch("nemo_automodel.components.datasets.llm.delta_lake_dataset.DeltaLakeIterator") as MockIter:
            mock_iter = MagicMock()
            MockIter.return_value = mock_iter

            ds = DeltaLakeDataset("delta:///fake/table")
            result = ds.shard(4, 1)
            assert result is ds
            mock_iter.shard.assert_called_once_with(4, 1)

    def test_shuffle_returns_self(self):
        """Test that shuffle() returns self and configures the iterator's shuffle buffer."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import DeltaLakeDataset

        with patch("nemo_automodel.components.datasets.llm.delta_lake_dataset.DeltaLakeIterator") as MockIter:
            mock_iter = MagicMock()
            MockIter.return_value = mock_iter

            ds = DeltaLakeDataset("delta:///fake/table")
            result = ds.shuffle(buffer_size=1000, seed=42)
            assert result is ds
            assert ds._data_iterator is mock_iter
            mock_iter.shuffle.assert_called_once_with(1000, 42)

    def test_shuffled_iteration_goes_through_reservoir_sampler(self):
        from nemo_automodel.components.datasets.llm import delta_lake_dataset

        with patch.object(delta_lake_dataset, "_check_delta_reader_available", return_value=True):
            ds = delta_lake_dataset.DeltaLakeDataset(table_path="/fake/table")
        ds.shuffle(buffer_size=1000, seed=42)
        ds.set_epoch(2)
        # Important: patch the symbol used inside delta_lake_dataset (module alias), not the origin
        with patch.object(delta_lake_dataset, "ReservoirSampler", return_value=iter([{"id": 0}])) as MockRS:
            assert [row for row in ds] == [{"id": 0}]
        (rows, buffer_size, seed), _ = MockRS.call_args
        assert (buffer_size, seed) == (1000, 44)

    def test_shuffle_rejects_non_positive_buffer_size(self):
        from nemo_automodel.components.datasets.llm import delta_lake_dataset

        with patch.object(delta_lake_dataset, "_check_delta_reader_available", return_value=True):
            ds = delta_lake_dataset.DeltaLakeDataset(table_path="/fake/table")
        with pytest.raises(ValueError, match="buffer_size"):
            ds.shuffle(buffer_size=0, seed=0)

    def test_set_epoch(self):
        """Test that set_epoch() updates the epoch and passes it to the iterator."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import DeltaLakeDataset

        with patch("nemo_automodel.components.datasets.llm.delta_lake_dataset.DeltaLakeIterator") as MockIter:
            mock_iter = MagicMock()
            MockIter.return_value = mock_iter

            ds = DeltaLakeDataset("delta:///fake/table")
            assert ds._epoch == 0
            ds.set_epoch(5)
            assert ds._epoch == 5
            mock_iter.set_epoch.assert_called_once_with(5)


class TestDeltaLakeIteratorSharding:
    """Tests for how DeltaLakeIterator splits rows across shards and DataLoader workers."""

    @staticmethod
    def _iterator(num_rows, shard_info=None):
        from nemo_automodel.components.datasets.llm import delta_lake_dataset

        def _rows(self):
            for i in range(num_rows):
                yield {"id": i}

        with patch.object(delta_lake_dataset, "_check_delta_reader_available", return_value=True):
            iterator = delta_lake_dataset.DeltaLakeIterator(table_path="/fake/table", shard_info=shard_info)
        return iterator, patch.object(delta_lake_dataset.DeltaLakeIterator, "_iter_all_rows", _rows)

    @pytest.mark.parametrize("shard_info", [None, (2, 1)])
    def test_without_workers_yields_every_shard_row(self, shard_info):
        iterator, rows_patch = self._iterator(10, shard_info)
        with rows_patch:
            ids = [row["id"] for row in iterator]
        expected = list(range(10)) if shard_info is None else list(range(1, 10, 2))
        assert ids == expected

    @pytest.mark.parametrize("shard_info", [None, (2, 0), (2, 1)])
    def test_dataloader_workers_split_shard_rows(self, shard_info):
        from nemo_automodel.components.datasets.llm import delta_lake_dataset

        num_rows, num_workers = 11, 3
        iterator, rows_patch = self._iterator(num_rows, shard_info)
        per_worker = []
        with rows_patch:
            for worker_id in range(num_workers):
                info = types.SimpleNamespace(id=worker_id, num_workers=num_workers)
                with patch.object(delta_lake_dataset, "get_worker_info", return_value=info):
                    per_worker.append([row["id"] for row in iterator])

        num_shards, shard_index = shard_info or (1, 0)
        shard_rows = [i for i in range(num_rows) if i % num_shards == shard_index]
        seen = [i for ids in per_worker for i in ids]
        # Every shard row is read by exactly one worker.
        assert sorted(seen) == shard_rows
        assert all(per_worker)

    def test_shuffled_dataset_with_workers_yields_each_row_once(self):
        from nemo_automodel.components.datasets.llm import delta_lake_dataset

        with patch.object(delta_lake_dataset, "_check_delta_reader_available", return_value=True):
            ds = delta_lake_dataset.DeltaLakeDataset(table_path="/fake/table")
        ds.shard(2, 0).shuffle(buffer_size=4, seed=0)
        _, rows_patch = self._iterator(20)
        seen = []
        with rows_patch:
            for worker_id in range(2):
                info = types.SimpleNamespace(id=worker_id, num_workers=2)
                with patch.object(delta_lake_dataset, "get_worker_info", return_value=info):
                    seen.extend(row["id"] for row in ds)
        assert sorted(seen) == list(range(0, 20, 2))

    def _shuffled_dataset(self, seed=0):
        from nemo_automodel.components.datasets.llm import delta_lake_dataset

        with patch.object(delta_lake_dataset, "_check_delta_reader_available", return_value=True):
            ds = delta_lake_dataset.DeltaLakeDataset(table_path="/fake/table")
        return ds.shuffle(buffer_size=8, seed=seed)

    def test_set_epoch_reshuffles(self):
        # The iterable column-mapped dataset calls set_epoch before every repeated pass; each pass
        # must see a new order, and the same epoch must reproduce the same order.
        ds = self._shuffled_dataset()
        _, rows_patch = self._iterator(32)
        with rows_patch:
            epoch0 = [row["id"] for row in ds]
            ds.set_epoch(1)
            epoch1 = [row["id"] for row in ds]
            ds.set_epoch(0)
            epoch0_again = [row["id"] for row in ds]
        assert sorted(epoch0) == sorted(epoch1) == list(range(32))
        assert epoch0 != epoch1
        assert epoch0 == epoch0_again

    def test_epoch_reshuffle_is_deterministic_across_instances(self):
        orders = []
        for _ in range(2):
            ds = self._shuffled_dataset(seed=7)
            ds.set_epoch(3)
            _, rows_patch = self._iterator(32)
            with rows_patch:
                orders.append([row["id"] for row in ds])
        assert orders[0] == orders[1]

    def test_shard_after_shuffle(self):
        ds = self._shuffled_dataset()
        ds.shard(2, 1)
        _, rows_patch = self._iterator(20)
        with rows_patch:
            ids = [row["id"] for row in ds]
        assert sorted(ids) == list(range(1, 20, 2))

    def test_limit_with_shuffle_keeps_the_same_rows_every_epoch(self):
        # The limit takes the first rows of the shard; every epoch reorders those rows.
        limited = self._shuffled_dataset().take(8)
        _, rows_patch = self._iterator(32)
        epochs = []
        with rows_patch:
            for epoch in range(3):
                limited.set_epoch(epoch)
                epochs.append([row["id"] for row in limited])
        assert all(sorted(ids) == list(range(8)) for ids in epochs)
        assert len({tuple(ids) for ids in epochs}) == 3

    def test_limit_and_shuffle_call_order_agree(self):
        # take().shuffle() and shuffle().take() read the same rows in the same order per epoch.
        from nemo_automodel.components.datasets.llm import delta_lake_dataset

        with patch.object(delta_lake_dataset, "_check_delta_reader_available", return_value=True):
            take_first = delta_lake_dataset.DeltaLakeDataset(table_path="/fake/table").take(8)
        take_first.shuffle(buffer_size=8, seed=0)
        shuffle_first = self._shuffled_dataset().take(8)
        _, rows_patch = self._iterator(32)
        with rows_patch:
            for epoch in range(2):
                take_first.set_epoch(epoch)
                shuffle_first.set_epoch(epoch)
                assert [row["id"] for row in take_first] == [row["id"] for row in shuffle_first]


class TestLimitedDeltaLakeDataset:
    """Tests for the _LimitedDeltaLakeDataset class."""

    def test_limits_iteration(self):
        """Test that iteration is limited to n samples."""
        from nemo_automodel.components.datasets.llm import delta_lake_dataset

        rows = [{"col": "a"}, {"col": "b"}, {"col": "c"}, {"col": "d"}]
        with patch.object(delta_lake_dataset, "_check_delta_reader_available", return_value=True):
            ds = delta_lake_dataset.DeltaLakeDataset(table_path="/fake/table")
        with patch.object(delta_lake_dataset.DeltaLakeIterator, "_iter_all_rows", lambda self: iter(rows)):
            results = list(ds.take(2))

        assert len(results) == 2
        assert results[0] == {"col": "a"}
        assert results[1] == {"col": "b"}

    def test_take_zero_reads_no_rows(self):
        # 0 is a real limit, as with take(0) on a Hugging Face IterableDataset; only None means no limit.
        from nemo_automodel.components.datasets.llm import delta_lake_dataset

        with patch.object(delta_lake_dataset, "_check_delta_reader_available", return_value=True):
            ds = delta_lake_dataset.DeltaLakeDataset(table_path="/fake/table")
        read = []

        def _rows(self):
            for i in range(4):
                read.append(i)
                yield {"id": i}

        with patch.object(delta_lake_dataset.DeltaLakeIterator, "_iter_all_rows", _rows):
            assert list(ds.take(0)) == []
            assert list(ds.shuffle(buffer_size=4, seed=0).take(0)) == []
        assert read == []

    def test_iter_rows_rejects_a_negative_limit(self):
        from nemo_automodel.components.datasets.llm import delta_lake_dataset

        with patch.object(delta_lake_dataset, "_check_delta_reader_available", return_value=True):
            iterator = delta_lake_dataset.DeltaLakeIterator(table_path="/fake/table")
        with pytest.raises(ValueError, match="limit"):
            list(iterator.iter_rows(-1))

    def test_limit_stops_reading_the_table(self):
        # The limit is applied inside the iterator, so no row past it is read from the table.
        from nemo_automodel.components.datasets.llm import delta_lake_dataset

        with patch.object(delta_lake_dataset, "_check_delta_reader_available", return_value=True):
            ds = delta_lake_dataset.DeltaLakeDataset(table_path="/fake/table")
        read = []

        def _rows(self):
            for i in range(100):
                read.append(i)
                yield {"id": i}

        with patch.object(delta_lake_dataset.DeltaLakeIterator, "_iter_all_rows", _rows):
            ids = [row["id"] for row in ds.shuffle(buffer_size=16, seed=0).take(5)]
        assert sorted(ids) == list(range(5))
        assert read == list(range(5))

    def test_take_reduces_limit(self):
        """Test that take() further reduces the limit."""
        from nemo_automodel.components.datasets.llm.delta_lake_dataset import _LimitedDeltaLakeDataset

        mock_base = MagicMock()
        limited = _LimitedDeltaLakeDataset(mock_base, 10)

        further_limited = limited.take(5)
        assert further_limited._limit == 5

        # Taking more than current limit should keep original limit
        further_limited2 = limited.take(20)
        assert further_limited2._limit == 10


class TestLoadDatasetWithDelta:
    """Tests for _load_dataset integration with Delta Lake."""

    def test_detects_delta_path(self):
        """Test that _load_streaming_dataset detects Delta Lake paths and constructs DeltaLakeDataset."""
        from nemo_automodel.components.datasets.llm.column_mapped_text_instruction_iterable_dataset import (
            _load_streaming_dataset,
        )

        # Mock the delta lake module
        with patch("nemo_automodel.components.datasets.llm.delta_lake_dataset.is_delta_lake_path", return_value=True):
            with patch("nemo_automodel.components.datasets.llm.delta_lake_dataset.DeltaLakeDataset") as mock_cls:
                instance = MagicMock()
                mock_cls.return_value = instance

                result = _load_streaming_dataset("delta:///path/to/table", streaming=True)

                mock_cls.assert_called_once_with(
                    table_path="delta:///path/to/table", storage_options=None, version=None, sql_query=None
                )
                assert result is instance

    def test_passes_delta_options(self):
        """Test that delta options are passed through to DeltaLakeDataset."""
        from nemo_automodel.components.datasets.llm.column_mapped_text_instruction_iterable_dataset import (
            _load_streaming_dataset,
        )

        with patch("nemo_automodel.components.datasets.llm.delta_lake_dataset.is_delta_lake_path", return_value=True):
            with patch("nemo_automodel.components.datasets.llm.delta_lake_dataset.DeltaLakeDataset") as mock_cls:
                instance = MagicMock()
                mock_cls.return_value = instance

                storage_opts = {"DATABRICKS_TOKEN": "dapi123"}
                result = _load_streaming_dataset(
                    "delta:///path/to/table",
                    streaming=True,
                    delta_storage_options=storage_opts,
                    delta_version=5,
                )

                mock_cls.assert_called_once_with(
                    table_path="delta:///path/to/table", storage_options=storage_opts, version=5, sql_query=None
                )
                assert result is instance

    def test_passes_delta_sql_query(self):
        """Test that delta SQL query is passed through to DeltaLakeDataset."""
        from nemo_automodel.components.datasets.llm.column_mapped_text_instruction_iterable_dataset import (
            _load_streaming_dataset,
        )

        with patch("nemo_automodel.components.datasets.llm.delta_lake_dataset.is_delta_lake_path", return_value=True):
            with patch("nemo_automodel.components.datasets.llm.delta_lake_dataset.DeltaLakeDataset") as mock_cls:
                instance = MagicMock()
                mock_cls.return_value = instance

                query = "SELECT 'q' AS question, 'a' AS answer"
                result = _load_streaming_dataset("delta:///path/to/table", streaming=True, delta_sql_query=query)

                mock_cls.assert_called_once_with(
                    table_path="delta:///path/to/table", storage_options=None, version=None, sql_query=query
                )
                assert result is instance


class TestDeltaLakeSqlQueryExecution:
    """Tests for executing SQL queries via the Databricks SQL backend."""

    def test_databricks_sql_uses_sql_query(self):
        """When sql_query is provided, it should be executed as-is (no table_path SELECT wrapper)."""
        from nemo_automodel.components.datasets.llm import delta_lake_dataset as mod

        executed: dict[str, str] = {}

        class FakeCursor:
            def __init__(self):
                self.description = [("a",), ("b",)]
                self._done = False

            def execute(self, query):
                executed["query"] = query

            def fetchmany(self, batch_size):
                if self._done:
                    return []
                self._done = True
                return [(1, 2)]

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        class FakeConn:
            def cursor(self):
                return FakeCursor()

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        class FakeSql:
            def connect(self, **kwargs):
                return FakeConn()

        fake_databricks = types.ModuleType("databricks")
        fake_databricks.sql = FakeSql()

        query = "SELECT 1 AS a, 2 AS b"
        storage_opts = {
            "DATABRICKS_HOST": "https://workspace",
            "DATABRICKS_TOKEN": "dapi...",
            "DATABRICKS_HTTP_PATH": "/sql",
        }

        with patch.dict(sys.modules, {"databricks": fake_databricks}):
            with patch.object(mod, "_check_databricks_sql_available", return_value=True):
                with patch.object(mod, "_get_spark_session", return_value=None):
                    it = mod.DeltaLakeIterator(
                        table_path="catalog.schema.table",
                        storage_options=storage_opts,
                        batch_size=8,
                        sql_query=query,
                    )
                    rows = list(it)

        assert executed["query"] == query
        assert rows == [{"a": 1, "b": 2}]

    def test_databricks_sql_wraps_query_when_columns_requested(self):
        """If columns are set alongside sql_query, we project via SELECT ... FROM (<query>)."""
        from nemo_automodel.components.datasets.llm import delta_lake_dataset as mod

        executed: dict[str, str] = {}

        class FakeCursor:
            def __init__(self):
                self.description = [("a",)]
                self._done = False

            def execute(self, query):
                executed["query"] = query

            def fetchmany(self, batch_size):
                if self._done:
                    return []
                self._done = True
                return [(1,)]

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        class FakeConn:
            def cursor(self):
                return FakeCursor()

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        class FakeSql:
            def connect(self, **kwargs):
                return FakeConn()

        fake_databricks = types.ModuleType("databricks")
        fake_databricks.sql = FakeSql()

        base_query = "SELECT 1 AS a, 2 AS b"
        storage_opts = {
            "DATABRICKS_HOST": "https://workspace",
            "DATABRICKS_TOKEN": "dapi...",
            "DATABRICKS_HTTP_PATH": "/sql",
        }

        with patch.dict(sys.modules, {"databricks": fake_databricks}):
            with patch.object(mod, "_check_databricks_sql_available", return_value=True):
                with patch.object(mod, "_get_spark_session", return_value=None):
                    it = mod.DeltaLakeIterator(
                        table_path="catalog.schema.table",
                        columns=["a"],
                        storage_options=storage_opts,
                        batch_size=8,
                        sql_query=base_query,
                    )
                    rows = list(it)

        assert executed["query"] == f"SELECT a FROM ({base_query}) AS _q"
        assert rows == [{"a": 1}]

    @pytest.mark.parametrize(
        ("version", "expected_query"),
        [
            (None, "SELECT * FROM catalog.schema.table"),
            (0, "SELECT * FROM catalog.schema.table VERSION AS OF 0"),
            (5, "SELECT * FROM catalog.schema.table VERSION AS OF 5"),
        ],
    )
    def test_databricks_sql_reads_requested_version(self, version, expected_query):
        """A pinned table version must reach the query instead of silently reading the latest one."""
        from nemo_automodel.components.datasets.llm import delta_lake_dataset as mod

        fake_databricks = types.ModuleType("databricks")
        fake_databricks.sql = MagicMock()
        connection = fake_databricks.sql.connect.return_value.__enter__.return_value
        cursor = connection.cursor.return_value.__enter__.return_value
        cursor.description = [("a",)]
        cursor.fetchmany.side_effect = [[(1,)], []]
        storage_opts = {
            "DATABRICKS_HOST": "https://workspace",
            "DATABRICKS_TOKEN": "dapi...",
            "DATABRICKS_HTTP_PATH": "/sql",
        }

        with patch.dict(sys.modules, {"databricks": fake_databricks}):
            with patch.object(mod, "_check_databricks_sql_available", return_value=True):
                with patch.object(mod, "_get_spark_session", return_value=None):
                    it = mod.DeltaLakeIterator(
                        table_path="delta://catalog.schema.table", storage_options=storage_opts, version=version
                    )
                    rows = list(it)

        cursor.execute.assert_called_once_with(expected_query)
        assert rows == [{"a": 1}]


class TestDeletionVectorsFallback:
    """Tests for deletion-vectors fallbacks without requiring real deltalake/pyspark installs."""

    def test_falls_back_to_spark_when_deltalake_raises(self):
        from nemo_automodel.components.datasets.llm import delta_lake_dataset as mod

        class FakeDeltaTable:
            def __init__(self, *args, **kwargs):
                pass

            def to_pyarrow_dataset(self):
                raise Exception(
                    "The table has set these reader features: {'deletionVectors'} "
                    "but these are not yet supported by the deltalake reader."
                )

        fake_deltalake = types.ModuleType("deltalake")
        fake_deltalake.DeltaTable = FakeDeltaTable

        with patch.dict(sys.modules, {"deltalake": fake_deltalake}):
            with patch.object(mod, "_check_deltalake_available", return_value=True):
                with patch.object(mod, "_get_spark_session", return_value=object()):
                    it = mod.DeltaLakeIterator(table_path="delta:///tmp/table")
                    with patch.object(it, "_iter_with_spark", return_value=iter([{"x": 1}])) as mock_spark:
                        rows = list(it)

                    assert rows == [{"x": 1}]
                    mock_spark.assert_called()

    def test_raises_clear_import_error_when_spark_missing(self):
        from nemo_automodel.components.datasets.llm import delta_lake_dataset as mod

        class FakeDeltaTable:
            def __init__(self, *args, **kwargs):
                pass

            def to_pyarrow_dataset(self):
                raise Exception(
                    "The table has set these reader features: {'deletionVectors'} "
                    "but these are not yet supported by the deltalake reader."
                )

        fake_deltalake = types.ModuleType("deltalake")
        fake_deltalake.DeltaTable = FakeDeltaTable

        with patch.dict(sys.modules, {"deltalake": fake_deltalake}):
            with patch.object(mod, "_check_deltalake_available", return_value=True):
                with patch.object(mod, "_get_spark_session", return_value=None):
                    it = mod.DeltaLakeIterator(table_path="delta:///tmp/table")
                    with pytest.raises(ImportError, match=r"Spark|pyspark|Databricks"):
                        _ = list(it)
