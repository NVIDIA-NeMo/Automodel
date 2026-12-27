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

"""A sample index gives each rank the samples and packs that loading and counting at startup gives."""

import json
import os
import pickle
import random
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from nemo_automodel.components.datasets.vlm import sample_index
from nemo_automodel.components.datasets.vlm.datasets import MetaDatasetConfig, read_meta_sources
from nemo_automodel.components.datasets.vlm.neat_packing_vlm import LengthEstimator, NeatPackConfig, SavedTokenCounts
from nemo_automodel.components.datasets.vlm.sample_index import IndexedSamples, SampleIndexBuilder

pytestmark = [pytest.mark.cpu_only, pytest.mark.timeout(120)]

RATIOS = {"full": 1.0, "half": 0.5, "more": 2.7}


class _Processor:
    """Counts characters, plus each image's height after augmentation."""

    def __init__(self, setting: str = "a") -> None:
        self.setting = setting

    def packing_fingerprint(self) -> str:
        return self.setting

    def augmented_image_size(self, height: int, width: int, seed: int) -> tuple[int, int]:
        return height + seed % 50, width

    def estimate_packed_tokens(self, conversation, **options) -> tuple[int, int]:
        items = [item for message in conversation for item in message["content"]]
        images = [item for item in items if item["type"] == "image"]
        media = sum(self.augmented_image_size(i["height"], 1, i["augment_seed"])[0] for i in images)
        return sum(len(item.get("text", "")) for item in items) + media, media


def _record(text: str, image: bool) -> dict:
    media = [{"type": "image", "image": "a.png", "height": 10, "width": 10}] if image else []
    return {
        "conversation": [
            {"role": "user", "content": [*media, {"type": "text", "text": text}]},
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        ]
    }


@pytest.fixture
def meta(tmp_path: Path) -> Path:
    """A meta file with a source per ratio, one with augmented images, and one with fewer rows than ranks."""
    rng = random.Random(0)
    entries = {}
    for name, ratio in {**RATIOS, "augmented": 2.5, "tiny": 1.0}.items():
        rows = [_record(f"{name}{i} " + "x" * rng.randint(0, 80), name == "augmented") for i in range(200)]
        lines = [json.dumps(row) + "\n" for row in rows[: 2 if name == "tiny" else None]]
        lines.insert(1, "\n")  # Blank lines are skipped.
        (tmp_path / f"{name}.jsonl").write_text("".join(lines))
        entries[name] = {"file_name": f"{name}.jsonl", "sample_ratio": ratio, "data_augment": name == "augmented"}
    entries["tiny"]["train_on_last_turn_only"] = True
    path = tmp_path / "meta.json"
    path.write_text(json.dumps(entries))
    return path


def _estimator(processor: _Processor | None = None) -> LengthEstimator:
    return LengthEstimator.for_processor(processor or _Processor(), inject_fake_images=False)


def _build(meta: Path, index: Path, parts: int = 1, piece_bytes: int = 2000) -> None:
    builder = SampleIndexBuilder(str(index), read_meta_sources(str(meta)), _estimator(), piece_bytes=piece_bytes)
    for part in range(parts):
        builder.build_part(part, parts, workers=2)
    builder.merge(parts)


def _config(meta: Path, index: Path | None, **options) -> MetaDatasetConfig:
    return MetaDatasetConfig(str(meta), shard_data=True, index_dir=str(index) if index else None, **options)


def _bins(
    samples: object, processor: _Processor | None = None, saved_counts: SavedTokenCounts | None = None
) -> list[list[int]]:
    config = NeatPackConfig(pack_size=200, drop_long_samples=True)
    inner = SimpleNamespace(inject_fake_images=False)
    packs = config.build(
        dataset=inner,
        padding_idx=0,
        ds_raw=samples,
        processor=processor or _Processor(),
        saved_counts=saved_counts,
    )
    return packs.bins


@pytest.mark.parametrize("world_size", [2, 3, 7])
def test_each_rank_gets_the_samples_and_packs_of_a_sharded_load(meta: Path, tmp_path: Path, world_size: int) -> None:
    _build(meta, tmp_path / "index")
    for rank in range(world_size):
        loaded = _config(meta, None).build(rank=rank, world_size=world_size)
        indexed = _config(meta, tmp_path / "index").build(rank=rank, world_size=world_size)
        assert len(indexed) == len(loaded) > 0
        samples = [indexed[i] for i in range(len(indexed))]
        keys = [sample.pop("augment_key", None) for sample in samples]
        assert samples == loaded
        assert [key is not None for key in keys] == [sample.get("data_augment", False) for sample in loaded]
        # Counting the indexed samples one by one plans the same packs as their saved counts.
        assert _bins(indexed, saved_counts=indexed.counts) == _bins([indexed[i] for i in range(len(indexed))])
    names = [name for name in RATIOS] + ["tiny"]
    loaded = _config(meta, None, dataset_names=names).build(rank=1, world_size=world_size)
    indexed = _config(meta, tmp_path / "index", dataset_names=names).build(rank=1, world_size=world_size)
    assert _bins(indexed, saved_counts=indexed.counts) == _bins(loaded)


def test_augmentation_is_the_same_at_any_number_of_ranks_and_differs_between_copies(meta: Path, tmp_path: Path) -> None:
    _build(meta, tmp_path / "index")

    def keys(world_size: int) -> list[int]:
        ranks = [_config(meta, tmp_path / "index").build(rank=r, world_size=world_size) for r in range(world_size)]
        return sorted(
            s["augment_key"] for rank in ranks for s in map(rank.__getitem__, range(len(rank))) if "data_augment" in s
        )

    assert keys(1) == keys(5)
    assert len(set(keys(1))) == len(keys(1)) > 400


@pytest.mark.parametrize("piece_bytes", [2000, 1 << 20])
def test_parts_make_the_same_index_as_one_build(meta: Path, tmp_path: Path, piece_bytes: int) -> None:
    _build(meta, tmp_path / "whole")
    _build(meta, tmp_path / "parted", parts=3, piece_bytes=piece_bytes)
    for name in ("index.json", "offsets.npy", "total_tokens.npy", "media_tokens.npy"):
        assert (tmp_path / "whole" / name).read_bytes() == (tmp_path / "parted" / name).read_bytes()
    assert not (tmp_path / "parted.parts").exists()


def test_a_finished_part_is_not_built_again_and_a_missing_one_stops_the_merge(meta: Path, tmp_path: Path) -> None:
    sources = read_meta_sources(str(meta))
    builder = SampleIndexBuilder(str(tmp_path / "index"), sources, _estimator(), piece_bytes=2000)
    builder.build_part(0, 2, workers=1)
    with pytest.raises(FileNotFoundError, match=r"1 of 2 parts are missing, for example \[1\]"):
        builder.merge(2)
    (done,) = builder.parts_dir.iterdir()
    before = done.stat().st_mtime_ns
    builder.build_part(0, 2, workers=1)
    assert done.stat().st_mtime_ns == before
    # A part of another plan is not taken for this one's.
    other = SampleIndexBuilder(str(tmp_path / "index"), sources, _estimator(_Processor("b")), piece_bytes=2000)
    with pytest.raises(FileNotFoundError, match="2 of 2 parts"):
        other.merge(2)


def test_an_index_that_does_not_fit_is_rejected(meta: Path, tmp_path: Path) -> None:
    index = tmp_path / "index"
    with pytest.raises(FileNotFoundError, match="No sample index"):
        _config(meta, index).build(rank=0, world_size=2)
    with pytest.raises(ValueError, match="needs shard_data"):
        MetaDatasetConfig(str(meta), index_dir=str(index))
    _build(meta, index)
    with pytest.raises(FileExistsError, match="already exists"):
        _build(meta, index)
    samples = _config(meta, index).build(rank=0, world_size=2)
    with pytest.raises(ValueError, match="built with another processor"):
        _bins(samples, _Processor("b"), samples.counts)
    for processor, inject_fake_images in ((None, False), (_Processor(), True)):
        estimator = LengthEstimator.for_processor(processor, inject_fake_images=inject_fake_images)
        with pytest.raises(ValueError, match="built with another processor"):
            samples.counts.check(estimator.fingerprint())
    with pytest.raises(ValueError, match="one count for each of its samples"):
        _bins([samples[0]], saved_counts=samples.counts)

    entries = json.loads(meta.read_text())
    entries["half"]["sample_ratio"] = 0.6
    meta.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="'half' changed after"):
        _config(meta, index).build(rank=1, world_size=2)
    entries["half"]["sample_ratio"] = 0.5
    meta.write_text(json.dumps(entries))
    with open(tmp_path / "full.jsonl", "a") as f:
        f.write(json.dumps(_record("new", False)) + "\n")
    with pytest.raises(ValueError, match="full.jsonl' changed after"):
        _config(meta, index).build(rank=0, world_size=2)


@pytest.mark.parametrize("rows", [3, 5000])
def test_an_edit_that_keeps_the_file_size_is_noticed(tmp_path: Path, rows: int) -> None:
    """In a small file, and in one of which only some blocks are read."""
    data, meta, index = tmp_path / "data.jsonl", tmp_path / "meta.json", tmp_path / "index"

    def line(text: str) -> str:
        return json.dumps(_record(text, False)) + "\n"

    lines = [line(f"{i:06d} " + "x" * 60) for i in range(rows)]
    data.write_text("".join(lines) + line("y" * 500))
    size = data.stat().st_size
    assert (size > sample_index._CHECKSUM_BLOCKS * sample_index._CHECKSUM_BLOCK_BYTES) == (rows == 5000)
    meta.write_text(json.dumps({"data": {"file_name": "data.jsonl"}}))
    before = SampleIndexBuilder(str(index), read_meta_sources(str(meta)), _estimator())
    before.build_part(0, 1, workers=1)
    before.merge(1)
    assert len(_config(meta, index).build(rank=0, world_size=1)) == rows + 1

    # A new second record, and a last one that is shorter by as much.
    data.write_text(lines[0] + line("new") + "".join(lines[1:]) + line("y" * (500 - len(line("new")))))
    assert data.stat().st_size == size
    with pytest.raises(ValueError, match="data.jsonl' changed after"):
        _config(meta, index).build(rank=0, world_size=1)
    # Nor is a part from before the edit used in a new build.
    assert SampleIndexBuilder(str(index), read_meta_sources(str(meta)), _estimator()).plan_id != before.plan_id


def test_overwriting_replaces_an_index_and_nothing_else(meta: Path, tmp_path: Path) -> None:
    index = tmp_path / "index"
    _build(meta, index)
    builder = SampleIndexBuilder(str(index), read_meta_sources(str(meta)), _estimator(_Processor("b")))
    builder.build_part(0, 1, workers=1)
    with pytest.raises(ValueError, match="parts must be at least 1"):
        builder.merge(0, overwrite=True)
    assert json.loads((index / "index.json").read_text())["fingerprint"] == _estimator().fingerprint()
    # A stray file keeps the directory, and the index in it, as they were.
    (index / "notes.txt").write_text("mine")
    before = {path.name: path.read_bytes() for path in index.iterdir()}
    with pytest.raises(ValueError, match="holds more than a sample index, such as 'notes.txt'"):
        builder.merge(1, overwrite=True)
    assert {path.name: path.read_bytes() for path in index.iterdir()} == before
    (index / "notes.txt").unlink()
    names = {path.name for path in tmp_path.iterdir()}
    builder.merge(1, overwrite=True)
    assert json.loads((index / "index.json").read_text())["fingerprint"] == _estimator(_Processor("b")).fingerprint()
    assert {path.name for path in tmp_path.iterdir()} == names - {"index.parts"}  # Nothing is left behind.

    # The data directory, a link, a file, and a directory with an index.json of something else.
    (tmp_path / "link").symlink_to(index)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "index.json").write_text("[]")
    contents = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    for target, message in (
        (tmp_path, "holds more than"),
        (tmp_path / "link", "is not a directory"),
        (meta, "is not a directory"),
        (tmp_path / "other", "no valid index.json"),
    ):
        with pytest.raises(ValueError, match=message):
            sample_index.check_replaceable(target)
        with pytest.raises(ValueError, match=re.escape(str(target))):
            _overwrite(meta, target)
    assert {path: path.read_bytes() for path in contents} == contents
    sample_index.check_replaceable(tmp_path / "missing")


def _overwrite(meta: Path, target: Path) -> None:
    builder = SampleIndexBuilder(str(target), read_meta_sources(str(meta)), _estimator())
    builder.parts_dir = meta.parent.parent / f"{meta.parent.name}-{target.name}.parts"
    builder.build_part(0, 1, workers=1)
    builder.merge(1, overwrite=True)


def test_building_names_the_line_it_cannot_index(meta: Path, tmp_path: Path) -> None:
    path = tmp_path / "full.jsonl"
    offset = path.stat().st_size
    with open(path, "a") as f:
        f.write('{"conversation": 3}\n')
    with pytest.raises(ValueError, match=f"full.jsonl': cannot index the line at byte {offset}"):
        _build(meta, tmp_path / "index")
    assert not (tmp_path / "index").exists()


def test_a_processor_without_exact_counts_or_a_json_source_is_refused(meta: Path, tmp_path: Path) -> None:
    sources = read_meta_sources(str(meta))
    with pytest.raises(ValueError, match="exact token counts"):
        SampleIndexBuilder(str(tmp_path / "i"), sources, LengthEstimator.for_processor(None, inject_fake_images=False))
    (tmp_path / "array.json").write_text("[]")
    meta.write_text(json.dumps({"array": {"file_name": "array.json"}}))
    with pytest.raises(ValueError, match="needs JSONL sources"):
        SampleIndexBuilder(str(tmp_path / "i"), read_meta_sources(str(meta)), _estimator())


def test_records_longer_than_one_read_few_open_files_and_spawned_workers(
    meta: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _build(meta, tmp_path / "index")
    monkeypatch.setattr(sample_index, "_FIRST_READ_BYTES", 16)
    monkeypatch.setattr(sample_index, "_MAX_OPEN_FILES", 2)
    loaded = _config(meta, None).build(rank=0, world_size=2)
    indexed = _config(meta, tmp_path / "index").build(rank=0, world_size=2)
    order = random.Random(1).sample(range(len(loaded)), 200)
    open_before = len(os.listdir("/dev/fd"))
    for samples in (indexed, pickle.loads(pickle.dumps(indexed))):  # noqa: S301
        assert isinstance(samples, IndexedSamples)
        for i in order:
            sample = samples[i]
            sample.pop("augment_key", None)
            assert sample == loaded[i]
        assert len(samples._files) == 2
    assert len(os.listdir("/dev/fd")) <= open_before + 4
