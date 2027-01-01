# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.export import River1MetadataExporter
from nemo_automodel.components.models.river1.model import River1ForCausalLM
from tests.unit_tests.models.river1.test_engram import _asset

pytestmark = pytest.mark.cpu_only


def _exporter(**overrides) -> River1MetadataExporter:
    config = River1Config(
        engram_config={"dim": 8, "heads": 2, "layers": [0], "max_ngram": 2, "table_rows": {"0": 7}},
        **overrides,
    )
    return River1MetadataExporter(SimpleNamespace(config=config))


def test_export_preserves_configured_companions(tmp_path: Path) -> None:
    snapshot = tmp_path / "source"
    snapshot.mkdir()
    output = tmp_path / "export"
    output.mkdir()
    (snapshot / "assets").mkdir()
    engram = b'{"pad_compressed_id": 7, "token_map": [1, 2, 0]}\n'
    (tmp_path / "authoritative-memory.json").write_bytes(engram)
    (snapshot / "assets/memory.json").symlink_to(tmp_path / "authoritative-memory.json")
    (snapshot / "activation.npz").write_bytes(b"evaluation table")
    (snapshot / "modeling_river1.py").write_text("# released model code")
    (snapshot / "unrelated.py").write_text("# unused")
    (snapshot / "notes.json").write_text("{}")
    (snapshot / "NOTICE").write_text("Model attribution")

    exporter = _exporter(engram_file="assets/memory.json", tanh_bf16_file="activation.npz")
    exporter.save(hf_metadata_dir=str(output), tokenizer=None, original_model_path=str(snapshot), v4_compatible=False)

    config = json.loads((output / "config.json").read_text())
    assert (output / config["engram_file"]).read_bytes() == engram
    assert (output / config["tanh_bf16_file"]).read_bytes() == b"evaluation table"
    assert (output / "modeling_river1.py").read_text() == "# released model code"
    assert not (output / "unrelated.py").exists()
    assert not (output / "notes.json").exists()
    assert (output / "NOTICE").read_text() == "Model attribution"


def test_required_assets_follow_hf_reload_contract(tmp_path: Path) -> None:
    bf16 = _exporter(numerical_contract={"fp8_gemms": "off"})
    with pytest.raises(FileNotFoundError, match="engram.json"):
        bf16.validate(tokenizer=None, original_model_path=str(tmp_path))
    (tmp_path / "engram.json").write_text("{}")
    bf16.validate(tokenizer=None, original_model_path=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="tanh_bf16.npz"):
        _exporter().validate(tokenizer=None, original_model_path=str(tmp_path))


def test_companion_paths_stay_inside_checkpoint(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (tmp_path / "other.json").write_text("{}")
    for filename in ("../other.json", "config.json", "model.safetensors.index.json", str(tmp_path / "other.json")):
        exporter = _exporter(engram_file=filename, numerical_contract={"fp8_gemms": "off"})
        with pytest.raises(ValueError, match="asset"):
            exporter.validate(tokenizer=None, original_model_path=str(source))


def test_destination_symlink_cannot_redirect_asset(tmp_path: Path) -> None:
    snapshot = tmp_path / "source"
    output = tmp_path / "export"
    snapshot.mkdir()
    output.mkdir()
    (snapshot / "engram.json").write_text("{}")
    outside = tmp_path / "original.json"
    outside.write_text("original")
    (output / "engram.json").symlink_to(outside)
    exporter = _exporter(numerical_contract={"fp8_gemms": "off"})
    with pytest.raises(ValueError, match="Unsafe River-1 asset destination"):
        exporter.save(
            hf_metadata_dir=str(output), tokenizer=None, original_model_path=str(snapshot), v4_compatible=False
        )
    assert outside.read_text() == "original"


def test_export_uses_snapshot_that_supplied_engram(tmp_path: Path, tiny_config: River1Config) -> None:
    """A stale checkpoint reference must never override the snapshot used during construction."""
    active = tmp_path / "snapshots" / "loaded"
    stale = tmp_path / "snapshots" / "other"
    blob_dir = tmp_path / "blobs"
    output = tmp_path / "export"
    blob_dir.mkdir()
    output.mkdir()
    asset = Path("assets/hash/engram.json")
    for source in (active, stale):
        (source / asset.parent).mkdir(parents=True)
        (source / "modeling_river1.py").write_text(source.name)
        (source / "config.json").write_text(json.dumps({"source": source.name}))
    valid_hash = _asset(blob_dir / "abcdef")
    (active / asset).symlink_to(valid_hash)
    (stale / asset).write_text("{}")
    tiny_config.name_or_path = str(active)
    tiny_config.engram_file = str(asset)
    tiny_config.numerical_contract = {"fp8_gemms": "off"}
    with torch.device("meta"):
        model = River1ForCausalLM(tiny_config)
    exporter = model._get_consolidated_hf_metadata_exporter(tokenizer=None, original_model_path=str(stale))
    exporter.validate(tokenizer=None, original_model_path=str(stale))
    exporter.save(hf_metadata_dir=str(output), tokenizer=None, original_model_path=str(stale), v4_compatible=True)
    assert (output / asset).read_bytes() == valid_hash.read_bytes()
    assert (output / "modeling_river1.py").read_text() == active.name
    assert json.loads((output / "config.json").read_text()) == {"source": active.name}
