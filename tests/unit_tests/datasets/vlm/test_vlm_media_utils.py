# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for nemo_automodel.components.datasets.vlm.utils."""

from __future__ import annotations

import io
import os
import sys
import tarfile
from unittest.mock import MagicMock

import pytest
from PIL import Image

import nemo_automodel.components.datasets.vlm.utils as vlm_utils

# ---------------------------------------------------------------------------
# _resolve_lmdb_image
# ---------------------------------------------------------------------------


class TestResolveLmdbImage:
    def test_raises_when_lmdb_not_installed(self, monkeypatch):
        monkeypatch.setattr(vlm_utils, "HAVE_LMDB", False)
        with pytest.raises(ImportError, match="lmdb package is required"):
            vlm_utils._resolve_lmdb_image("/db.lmdb::key")

    @pytest.fixture(autouse=True)
    def _setup_fake_lmdb(self, monkeypatch):
        """Set up a fake lmdb module with a working env/txn mock."""
        img = Image.new("RGB", (4, 4), (128, 64, 32))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        self._img_bytes = buf.getvalue()

        self.fake_txn = MagicMock()
        self.fake_txn.get.return_value = self._img_bytes
        self.fake_env = MagicMock()
        self.fake_env.begin.return_value.__enter__ = MagicMock(return_value=self.fake_txn)
        self.fake_env.begin.return_value.__exit__ = MagicMock(return_value=False)

        self.fake_lmdb_mod = MagicMock()
        self.fake_lmdb_mod.open.return_value = self.fake_env

        monkeypatch.setattr(vlm_utils, "HAVE_LMDB", True)
        monkeypatch.setitem(sys.modules, "lmdb", self.fake_lmdb_mod)
        # Inject the fake module as the `lmdb` name in vlm_utils
        monkeypatch.setattr(vlm_utils, "lmdb", self.fake_lmdb_mod, raising=False)
        vlm_utils._lmdb_env_cache.clear()

    def test_returns_rgb_image(self):
        result = vlm_utils._resolve_lmdb_image("/data/db.lmdb::0042")
        assert isinstance(result, Image.Image)
        assert result.mode == "RGB"
        self.fake_txn.get.assert_called_once_with(b"0042")

    def test_raises_on_missing_key(self):
        self.fake_txn.get.return_value = None
        with pytest.raises(KeyError, match="not found"):
            vlm_utils._resolve_lmdb_image("/data/db.lmdb::missing")

    def test_caches_lmdb_env(self):
        vlm_utils._resolve_lmdb_image("/db.lmdb::a")
        vlm_utils._resolve_lmdb_image("/db.lmdb::b")
        # Only one open call — second access uses cache
        self.fake_lmdb_mod.open.assert_called_once()

    def test_an_existing_file_with_colons_in_its_path_is_not_an_lmdb(self, tmp_path):
        folder = tmp_path / "Code::Blocks"
        folder.mkdir()
        Image.new("RGB", (7, 5)).save(folder / "screen.png")

        def load(path):
            example = {"conversation": [{"role": "user", "content": [{"type": "image", "image": path}]}]}
            return vlm_utils._preload_media(example)["conversation"][0]["content"][0]["image"]

        assert load(str(folder / "screen.png")).size == (7, 5)
        self.fake_lmdb_mod.open.assert_not_called()
        assert load("/data/db.lmdb::0042").size == (4, 4)
        self.fake_txn.get.assert_called_once_with(b"0042")


# ---------------------------------------------------------------------------
# _resolve_byte_range_image
# ---------------------------------------------------------------------------


def _png_bytes(width, height, color=(200, 10, 10)):
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _tar_with(path, members):
    """Write an uncompressed tar; return {name: "<tar>#bytes=<offset>:<size>"} for its members."""
    with tarfile.open(path, "w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    with tarfile.open(path) as tar:
        return {info.name: f"{path}#bytes={info.offset_data}:{info.size}" for info in tar.getmembers()}


class TestResolveByteRangeImage:
    @pytest.fixture(autouse=True)
    def _fresh_cache(self):
        vlm_utils._byte_range_fd_cache.clear()
        yield
        for fd in vlm_utils._byte_range_fd_cache.values():
            os.close(fd)
        vlm_utils._byte_range_fd_cache.clear()

    def test_reads_the_member_at_its_byte_range(self, tmp_path):
        refs = _tar_with(
            tmp_path / "shard_00000.tar", {"a.png": _png_bytes(5, 3), "b.png": _png_bytes(7, 2, (0, 0, 9))}
        )
        image = vlm_utils._resolve_byte_range_image(refs["b.png"])
        assert image.mode == "RGB" and image.size == (7, 2) and image.getpixel((0, 0)) == (0, 0, 9)

    def test_images_in_one_file_share_one_open(self, tmp_path, monkeypatch):
        refs = _tar_with(tmp_path / "shard.tar", {"a.png": _png_bytes(5, 3), "b.png": _png_bytes(7, 2)})
        opened = []
        real_open = os.open
        monkeypatch.setattr(vlm_utils.os, "open", lambda path, flags: opened.append(path) or real_open(path, flags))
        assert vlm_utils._resolve_byte_range_image(refs["a.png"]).size == (5, 3)
        assert vlm_utils._resolve_byte_range_image(refs["b.png"]).size == (7, 2)
        assert opened == [str(tmp_path / "shard.tar")]

    def test_least_recently_used_file_is_closed_first(self, tmp_path, monkeypatch):
        monkeypatch.setattr(vlm_utils, "_BYTE_RANGE_MAX_OPEN_FILES", 2)
        refs = [_tar_with(tmp_path / f"s{i}.tar", {"a.png": _png_bytes(i + 1, 1)})["a.png"] for i in range(3)]
        for ref in (refs[0], refs[1], refs[0], refs[2]):
            vlm_utils._resolve_byte_range_image(ref)
        assert list(vlm_utils._byte_range_fd_cache) == [str(tmp_path / "s0.tar"), str(tmp_path / "s2.tar")]

    def test_a_range_past_the_end_of_the_file_raises(self, tmp_path):
        ref = _tar_with(tmp_path / "shard.tar", {"a.png": _png_bytes(5, 3)})["a.png"]
        path, _, _ = ref.partition("#bytes=")
        with pytest.raises(ValueError, match="bytes at offset"):
            vlm_utils._resolve_byte_range_image(f"{path}#bytes={os.path.getsize(path) - 4}:100")

    def test_preload_media_reads_byte_ranges_and_plain_files(self, tmp_path):
        ref = _tar_with(tmp_path / "shard.tar", {"a.png": _png_bytes(5, 3)})["a.png"]
        (tmp_path / "plain.png").write_bytes(_png_bytes(4, 4))
        example = {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": ref, "height": 3, "width": 5},
                        {"type": "image", "image": str(tmp_path / "plain.png")},
                        {"type": "text", "text": "Compare."},
                    ],
                }
            ]
        }
        result = vlm_utils._preload_media(example)
        images = [item["image"] for item in result["conversation"][0]["content"][:2]]
        assert [image.size for image in images] == [(5, 3), (4, 4)]
        assert example["conversation"][0]["content"][0]["image"] == ref  # The record is left as it was.


# ---------------------------------------------------------------------------
# _build_video_metadata
# ---------------------------------------------------------------------------


class TestBuildVideoMetadata:
    def test_empty_conversation(self):
        assert vlm_utils._build_video_metadata([]) == []

    def test_no_video_items(self):
        conv = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        assert vlm_utils._build_video_metadata(conv) == []

    def test_builds_metadata_from_preserved_fields(self):
        frames = [Image.new("RGB", (2, 2))] * 4
        conv = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": frames,
                        "_video_fps": 30.0,
                        "_frame_indices": [0, 10, 20, 30],
                    }
                ],
            }
        ]
        result = vlm_utils._build_video_metadata(conv)
        assert len(result) == 1
        assert result[0].total_num_frames == 4
        assert result[0].fps == 30.0
        assert result[0].frames_indices == [0, 10, 20, 30]

    def test_skips_incomplete_metadata(self):
        conv = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": [], "_video_fps": 30.0},  # missing _frame_indices
                ],
            }
        ]
        assert vlm_utils._build_video_metadata(conv) == []
