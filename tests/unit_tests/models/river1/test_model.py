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

"""River-1 configuration, model outputs, checkpoint conversion and export."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard
from transformers import AutoConfig

from nemo_automodel._transformers.registry import MODEL_ARCH_MAPPING
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.export import River1MetadataExporter
from nemo_automodel.components.models.river1.model import River1ForCausalLM
from nemo_automodel.components.models.river1.state_dict_adapter import River1StateDictAdapter

pytestmark = pytest.mark.cpu_only


def test_checkpoint_config_resolves_without_remote_code(tmp_path: Path) -> None:
    source = {
        "model_type": "river_1",
        "architectures": ["River1ForCausalLM"],
        "auto_map": {"AutoConfig": "configuration_river1.River1Config"},
        "engram_config": {
            "layers": [1, 30],
            "dim": 160,
            "heads": 8,
            "max_ngram": 4,
            "table_rows": {"1": 733337300, "30": 733351712},
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(source))
    config = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False)
    assert isinstance(config, River1Config)
    assert MODEL_ARCH_MAPPING[config.architectures[0]] == (
        "nemo_automodel.components.models.river1.model",
        "River1ForCausalLM",
    )
    assert config.engram_layers == (1, 30)
    assert config.engram_table_rows(30) == 733351712
    assert config.numerical_contract["fp8_gemms"] == "dense_experts"
    assert config.layer_num_heads(0) == config.layer_num_heads(3) == 64
    assert [config.layer_num_kv_heads(i) for i in (0, 3, 61)] == [16, 32, 32]
    assert [config.layer_rotary_dim(i) for i in (0, 3, 61)] == [64, 0, 0]
    assert config.global_mla_latent_dim == 512
    assert config.is_fp32_router_layer(0) and not config.is_fp32_router_layer(1)
    config.save_pretrained(tmp_path)
    restored = AutoConfig.from_pretrained(tmp_path, trust_remote_code=False)
    assert restored.engram_config == config.engram_config
    assert restored.numerical_contract == config.numerical_contract


def test_reduced_geometry_and_explicit_bf16_contract() -> None:
    config = River1Config(
        hidden_size=512,
        local_kv_heads=2,
        num_hidden_layers=2,
        final_layer_global=False,
        numerical_contract={"fp8_gemms": "off"},
    )
    assert not config.is_global_layer(1)
    assert config.global_mla_latent_dim == 32
    assert config.global_mla_kv_heads == 2
    assert config.num_key_value_heads == 2
    assert config.numerical_contract == {"fp8_gemms": "off"}
    assert config.engram_layers == ()


def test_unsupported_semantic_settings_raise() -> None:
    with pytest.raises(ValueError, match="dense_layers"):
        River1Config(dense_layers=1)
    with pytest.raises(ValueError, match="rotary_pairs"):
        River1Config(rotary_pairs="half")
    with pytest.raises(ValueError, match="projected MLA"):
        River1Config(rope_on_global_layers=True)


def test_released_checkpoint_layout_on_meta() -> None:
    """Guard the shapes and precision of the complete released model without allocating its tables."""
    config = River1Config(
        dtype="bfloat16",
        engram_config={
            "layers": [1, 30],
            "dim": 160,
            "heads": 8,
            "max_ngram": 4,
            "table_rows": {"1": 733337300, "30": 733351712},
        },
    )
    with torch.device("meta"):
        model = River1ForCausalLM(config)
    state = model.state_dict_adapter.to_hf(model.state_dict())
    assert len(state) == 2949
    assert all(weight.is_meta for weight in state.values())
    assert state["layers.1.engram.table"].shape == (733337300, 160)
    assert state["layers.30.engram.table"].shape == (733351712, 160)
    assert state["layers.0.mlp.expert_mlp.w_gate"].shape == (1536, 4096, 2048)
    assert state["layers.0.shared.1.w_gate"].shape == (8192, 4096)
    assert state["layers.0.shared.1.w_down"].shape == (4096, 8192)
    assert state["layers.0.mlp.router"].dtype == torch.float32
    assert state["layers.1.mlp.router"].dtype == torch.bfloat16
    assert state["layers.30.mlp.router_bias"].dtype == torch.float32
    assert state["layers.61.attn.mhc.projection"].dtype == torch.float32
    assert sum(t.numel() for t in state.values() if t.dtype == torch.float32) == 110330137
    assert sum(t.numel() for t in state.values() if t.dtype == torch.bfloat16) == 2661390325888


def test_meta_initialization_and_training_outputs(engram_asset: Path, tiny_config: River1Config) -> None:
    torch.manual_seed(41)
    tiny_config.name_or_path = str(engram_asset.parent)
    tiny_config.dtype = torch.float32
    with torch.device("meta"):
        model = River1ForCausalLM(tiny_config)
    model.to_empty(device="cpu")
    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)
    tokens = torch.tensor([[1, 7, 6, 3, 9, 2]])
    out = model(tokens, output_hidden_states=True)
    assert out.hidden_states.shape == (1, 6, tiny_config.hidden_size)
    assert out.logits.shape == (1, 6, tiny_config.vocab_size)
    torch.testing.assert_close(model(tokens, logits_to_keep=2), out.logits[:, -2:])
    torch.testing.assert_close(model(tokens, logits_to_keep=torch.tensor([1, 4])), out.logits[:, [1, 4]])
    assert torch.isfinite(out.logits).all()
    out.logits.square().mean().backward()
    for param in (
        model.get_input_embeddings().weight,
        model.model.layers["1"].engram.table.weight,
        model.get_output_embeddings().weight,
    ):
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0


def test_unsupported_weight_tying(tiny_config: River1Config) -> None:
    tiny_config.tie_word_embeddings = True
    with pytest.raises(NotImplementedError, match="tie_word_embeddings=True"):
        River1ForCausalLM(tiny_config)


def test_checkpoint_views_reach_model_storage():
    adapter = River1StateDictAdapter(River1Config(), BackendConfig())
    mapping = [
        ("model.embed_tokens.weight", "token_embed", False),
        ("lm_head.weight", "output_proj", True),
        ("model.layers.0.engram.table.weight", "layers.0.engram.table", False),
        ("model.layers.0.attn.w_q", "layers.0.attn.w_q", False),
        ("model.final.norm.weight", "final.norm.weight", False),
        ("model.layers.0.mlp.moe.gate.router", "layers.0.mlp.router", False),
        ("model.layers.0.mlp.moe.gate.router_bias", "layers.0.mlp.router_bias", False),
        ("model.layers.0.mlp.moe.fc1_latent_proj.0.weight", "layers.0.mlp.w_latent_down", True),
        ("model.layers.0.mlp.moe.fc1_latent_proj.1.weight", "layers.0.mlp.latent_norm.weight", False),
        ("model.layers.0.mlp.moe.fc2_latent_proj.weight", "layers.0.mlp.w_latent_up", True),
        ("model.layers.0.mlp.moe.experts.down_projs", "layers.0.mlp.expert_mlp.w_down", False),
    ]
    state = {native: torch.empty(3, 5) for native, _, _ in mapping}
    views = adapter.to_hf(state)
    assert set(views) == {hf for _, hf, _ in mapping}
    for index, (native, hf, transpose) in enumerate(mapping):
        expected = torch.arange(15).reshape(3, 5).float() + 20 * index
        views[hf].copy_(expected.T if transpose else expected)
        torch.testing.assert_close(state[native], expected)
    restored = adapter.from_hf({key: value.contiguous().clone() for key, value in views.items()})
    torch.testing.assert_close(restored, state)


def test_independent_expert_tensors_import_in_gate_up_order():
    adapter = River1StateDictAdapter(River1Config(), BackendConfig())
    gate = torch.arange(60).reshape(3, 4, 5)
    up = gate + 123
    result = adapter.from_hf({"layers.3.mlp.expert_mlp.w_up": up, "layers.3.mlp.expert_mlp.w_gate": gate})
    torch.testing.assert_close(result["model.layers.3.mlp.moe.experts.gate_and_up_projs"], torch.cat((gate, up), -1))


def test_shared_experts_merge_in_checkpoint_order():
    adapter = River1StateDictAdapter(River1Config(), BackendConfig())
    first, second = torch.arange(15.0).reshape(3, 5), torch.arange(15.0, 30).reshape(3, 5)
    for role, merged in (("gate", torch.cat((first.T, second.T), 0)), ("down", torch.cat((first.T, second.T), 1))):
        native = f"model.layers.3.mlp.moe.shared_experts.{role}_proj.weight"
        released = {f"layers.3.shared.1.w_{role}": second, f"layers.3.shared.0.w_{role}": first}
        torch.testing.assert_close(adapter.from_hf(released), {native: merged})
        torch.testing.assert_close(adapter.to_hf({native: merged}), released)
        parameter = torch.zeros_like(merged)
        views = adapter.to_hf({native: parameter}, for_checkpoint_load=True)
        for key, value in released.items():
            views[key].copy_(value)
        assert adapter.from_hf(views)[native] is parameter
        torch.testing.assert_close(parameter, merged)


def _distributed_storage(rank: int, rendezvous: str):
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank)
    try:
        mesh = init_device_mesh("cpu", (2,))
        adapter = River1StateDictAdapter(River1Config(), BackendConfig())
        local = torch.empty(2 - rank, 4, 10)
        fused = DTensor.from_local(local, mesh, [Shard(0)], shape=torch.Size((3, 4, 10)), stride=(40, 10, 1))
        native = "model.layers.0.mlp.moe.experts.gate_and_up_projs"
        views = adapter.to_hf({native: fused})
        for suffix, start in [("gate", 0), ("up", 5)]:
            weight = views["layers.0.mlp.expert_mlp.w_" + suffix]
            assert weight.shape == (3, 4, 5)
            assert weight.placements == (Shard(0),)
            weight.to_local().fill_(rank + start)
            assert (local[..., start : start + 5] == rank + start).all()
        restored = adapter.from_hf(views)[native]
        assert restored.to_local().data_ptr() == local.data_ptr()
        torch.testing.assert_close(restored.to_local(), local)
    finally:
        dist.destroy_process_group()


def test_sharded_expert_checkpoint_views(tmp_path):
    mp.spawn(_distributed_storage, args=(f"file://{tmp_path}/rendezvous",), nprocs=2)


@pytest.mark.parametrize("linear_layout", [True, False])
def test_attention_checkpoint_layout_and_storage(linear_layout: bool) -> None:
    adapter = River1StateDictAdapter(River1Config(use_lora_projections=linear_layout), BackendConfig())
    for role in ("q", "k", "v", "o", "c"):
        native_leaf = f"{role}_proj.weight" if linear_layout else f"w_{role}"
        native_name = f"model.layers.3.attn.{native_leaf}"
        hf_name = f"layers.3.attn.w_{role}"
        checkpoint = torch.arange(15).reshape(3, 5)
        parameter = torch.zeros((5, 3) if linear_layout else (3, 5), dtype=checkpoint.dtype)
        read_destinations = adapter.to_hf({native_name: parameter}, for_checkpoint_load=True)
        assert set(read_destinations) == {hf_name}
        read_destinations[hf_name].copy_(checkpoint)
        torch.testing.assert_close(parameter, checkpoint.T if linear_layout else checkpoint)
        assert adapter.from_hf(read_destinations)[native_name].data_ptr() == parameter.data_ptr()
        torch.testing.assert_close(adapter.to_hf({native_name: parameter}), {hf_name: checkpoint})
        restored = adapter.from_hf({hf_name: checkpoint.clone()})
        torch.testing.assert_close(restored, {native_name: parameter})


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


def test_export_uses_snapshot_that_supplied_engram(
    tmp_path: Path, engram_asset: Path, tiny_config: River1Config
) -> None:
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
    valid_hash = engram_asset.rename(blob_dir / "abcdef")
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
