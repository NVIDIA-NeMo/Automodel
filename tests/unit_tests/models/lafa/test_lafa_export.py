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

"""Export of a Lafa training checkpoint: EMA at the root, raw weights in ``raw/``, release-format config.

The checkpoints here are hand-made; ``recipes/dllm/test_lafa_export_roundtrip.py`` exports one the recipe saved.
"""

import json
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp
import yaml
from safetensors.torch import load_file, save_file

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa import export as lafa_export
from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.model import LafaForCausalLM
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper
from nemo_automodel.recipes.dllm.export_lafa import export_lafa_checkpoint, main

pytestmark = pytest.mark.cpu_only

BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope="torch", rope_fusion=False)
FLOW = {
    "bd_size": 4,
    "freeze_embed": False,
    "freeze_lm_head": False,
    "embed_norm_project": True,
    "ema_decay": 0.999,
    "sc_drop_rate": 0.5,
    "time_warp_num_bins": 10,
    "time_warp_init_path": "/somewhere/else.pt",
}


def _config(**flow_changes: object) -> LafaConfig:
    return LafaConfig(
        backbone_config={
            "model_type": "qwen2",
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "tie_word_embeddings": False,
        },
        flow_config={**FLOW, **flow_changes},
        noise_sigma=0.02,
        dtype=torch.float32,
    )


def _make_checkpoint(
    root: Path,
    *,
    with_ema: bool = True,
    dllm: dict[str, object] | None = None,
    freeze_config: dict[str, object] | None = None,
    flow: dict[str, object] | None = None,
    steps: int = 10,
) -> tuple[dict, dict]:
    """Write a recipe-style checkpoint; return the raw state and the EMA state.

    The run's ``config.yaml`` turns the EMA on unless ``dllm`` is given. ``with_ema`` says whether ``ema/`` is written.
    """
    torch.manual_seed(0)
    config = _config(**(flow or {}))
    model = LafaForCausalLM(config, BACKEND)
    raw = {k: torch.randn_like(v) for k, v in model.state_dict().items()}
    consolidated = root / "model" / "consolidated"
    consolidated.mkdir(parents=True)
    save_file(
        {k: v.contiguous() for k, v in raw.items()}, str(consolidated / "model.safetensors"), metadata={"format": "pt"}
    )
    config.save_pretrained(consolidated)
    (consolidated / "tokenizer.json").write_text("{}")
    run_config = {"dllm": {"mode": "lafa", "ema_decay": 0.9} if dllm is None else dllm}
    if freeze_config is not None:
        run_config["freeze_config"] = freeze_config
    (root / "config.yaml").write_text(yaml.safe_dump(run_config))
    torch.save({"step": steps, "epoch": 0}, root / "step_scheduler.pt")
    ema = {k: torch.randn(v.shape) for k, v in model.named_parameters()}
    if with_ema:
        dcp.save(ema, checkpoint_id=str(root / "ema"))
    warper = LafaTimeWarper(num_bins=10, block_size=4, per_position=True)
    warper.loss_ema = torch.rand(4, 10) + 0.5
    torch.save(warper.state_dict(), root / "time_warper.pt")
    return raw, ema


def _exported_config(directory: Path) -> dict:
    return json.loads((directory / "config.json").read_text())


def test_export_through_a_link_records_the_step_directory(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "epoch_0_step_7")
    (tmp_path / "LATEST").symlink_to(tmp_path / "epoch_0_step_7")

    out = export_lafa_checkpoint(tmp_path / "LATEST", tmp_path / "out")

    assert _exported_config(out)["provenance"]["source_checkpoint"] == "epoch_0_step_7"


def test_a_failed_export_leaves_nothing_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _make_checkpoint(tmp_path / "ckpt")

    def fail(*args: str, **kwargs: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(lafa_export.shutil, "copyfile", fail)

    with pytest.raises(OSError, match="disk full"):
        export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out")

    assert [path.name for path in tmp_path.iterdir()] == ["ckpt"]


class _LinearWithExtraState(torch.nn.Linear):
    """Stands in for a Transformer Engine layer, which adds an ``_extra_state`` entry to the state dict."""

    def get_extra_state(self) -> torch.Tensor:
        return torch.zeros(1)

    def set_extra_state(self, state: torch.Tensor) -> None:
        pass


def test_export_checks_the_weights_against_a_plain_pytorch_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default backend has Transformer Engine layers when it and CUDA are present, which the checkpoint lacks."""
    _make_checkpoint(tmp_path / "ckpt")

    def build(config: LafaConfig, backend: BackendConfig | None = None) -> LafaForCausalLM:
        model = LafaForCausalLM(config, BACKEND if backend is None else backend)
        if backend is None:
            model.time_embed.mlp[0].__class__ = _LinearWithExtraState
        return model

    build.__name__ = LafaForCausalLM.__name__
    monkeypatch.setattr(lafa_export, "LafaForCausalLM", build)

    assert (export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out") / "config.json").is_file()


def test_export_writes_ema_at_the_root_and_raw_weights_in_raw(tmp_path: Path) -> None:
    raw, ema = _make_checkpoint(tmp_path / "ckpt")
    out = export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out", dtype=torch.float32)
    root, raw_dir = load_file(str(out / "model.safetensors")), load_file(str(out / "raw" / "model.safetensors"))
    assert set(root) == set(raw) == set(raw_dir)
    for name, tensor in raw.items():
        torch.testing.assert_close(raw_dir[name], tensor, atol=0, rtol=0)
        expected = ema[name] if name in ema else tensor
        torch.testing.assert_close(root[name], expected, atol=0, rtol=0)
    assert not torch.equal(root["backbone.model.embed_tokens.weight"], raw_dir["backbone.model.embed_tokens.weight"])
    torch.testing.assert_close(root["_embed_init_norm"], raw["_embed_init_norm"], atol=0, rtol=0)


def test_export_casts_floating_tensors_to_bfloat16_by_default(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt")
    out = export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out")
    for directory in (out, out / "raw"):
        assert {t.dtype for t in load_file(str(directory / "model.safetensors")).values()} == {torch.bfloat16}


def test_export_config_follows_the_release(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt")
    out = export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out")
    root, raw = (json.loads((d / "config.json").read_text()) for d in (out, out / "raw"))
    assert (root["weight_variant"], raw["weight_variant"]) == ("ema", "raw")
    for config in (root, raw):
        assert config["architectures"] == ["LafaForCausalLM"]
        assert config["backbone_config"]["architectures"] == ["Qwen2ForCausalLM"]
        assert config["flow_config"]["freeze_embed"] is False
        assert config["flow_config"]["freeze_lm_head"] is False
        assert config["flow_config"]["time_warp_init_path"] is None
        assert config["auto_map"]["AutoModelForCausalLM"] == "modeling_lafa.LafaForCausalLM"
        assert config["provenance"]["source_checkpoint"] == "ckpt"
        assert len(config["provenance"]["source_ema_sha256"]) == 64
        assert len(config["provenance"]["source_weights_sha256"]) == 64
        assert config["dtype"] == "bfloat16"


def test_export_loads_strictly_into_the_model_and_keeps_warper_and_tokenizer(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt")
    out = export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out", dtype=torch.float32)
    for directory in (out, out / "raw"):
        config = LafaConfig.from_pretrained(directory)
        model = LafaForCausalLM(config, BACKEND)
        model.load_state_dict(load_file(str(directory / "model.safetensors")), strict=True)
        warper = LafaTimeWarper(num_bins=10, block_size=4, per_position=True)
        warper.load_state_dict(torch.load(directory / "time_warper.pt", weights_only=True))
        assert (directory / "tokenizer.json").is_file()
    manifest = json.loads((out / "export_manifest.json").read_text())
    assert {"config.json", "model.safetensors", "raw/model.safetensors", "time_warper.pt"} <= set(manifest["files"])
    assert all(len(entry["sha256"]) == 64 for entry in manifest["files"].values())


def test_export_rejects_a_checkpoint_without_consolidated_weights(tmp_path: Path) -> None:
    (tmp_path / "ckpt").mkdir()
    with pytest.raises(FileNotFoundError, match="offline_hf_consolidation"):
        export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out")


def test_export_rejects_a_run_with_an_ema_whose_files_are_missing(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt", with_ema=False)
    with pytest.raises(FileNotFoundError, match="ema_decay is 0.9"):
        export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out")


@pytest.mark.parametrize("stale_ema", [False, True], ids=["no_ema_dir", "stale_ema_dir"])
def test_export_of_a_run_without_an_ema_writes_the_raw_weights_at_the_root(tmp_path: Path, stale_ema: bool) -> None:
    """The run's ``config.yaml`` decides: without ``dllm.ema_decay`` an ``ema/`` directory is not exported."""
    frozen = {"freeze_embed": True, "freeze_lm_head": True}
    raw, _ = _make_checkpoint(tmp_path / "ckpt", with_ema=stale_ema, dllm={"mode": "lafa"}, flow=frozen)

    out = export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out", dtype=torch.float32)

    assert not (out / "raw").exists()
    weights = load_file(str(out / "model.safetensors"))
    for name, tensor in raw.items():
        torch.testing.assert_close(weights[name], tensor, atol=0, rtol=0)
    config = _exported_config(out)
    assert config["weight_variant"] == "raw"
    assert config["flow_config"]["freeze_embed"] is False and config["flow_config"]["freeze_lm_head"] is False
    assert config["flow_config"]["ema_decay"] == 0.0, "the starting model's 0.999 did not train this run"
    assert config["provenance"]["source_ema_sha256"] is None


@pytest.mark.parametrize(("steps", "exports"), [(4, False), (5, True), (6, True)])
def test_export_refuses_an_ema_that_never_started(tmp_path: Path, steps: int, exports: bool) -> None:
    """The recipe's first update follows the ``ema_start_step``-th completed step."""
    dllm = {"mode": "lafa", "ema_decay": 0.9, "ema_start_step": 5}
    _make_checkpoint(tmp_path / "ckpt", dllm=dllm, steps=steps)

    if exports:
        export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out")
    else:
        with pytest.raises(ValueError, match="before dllm.ema_start_step=5"):
            export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out")
        assert not (tmp_path / "out").exists()


def test_export_records_the_settings_the_run_trained_with(tmp_path: Path) -> None:
    dllm = {"mode": "lafa", "ema_decay": 0.9, "ema_start_step": 5, "sc_drop_rate": 0.3, "embed_norm_project": False}
    _make_checkpoint(tmp_path / "ckpt", dllm=dllm)

    out = export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out")

    flow = _exported_config(out)["flow_config"]
    assert (flow["ema_decay"], flow["sc_drop_rate"], flow["embed_norm_project"]) == (0.9, 0.3, False)
    assert flow["bd_size"] == 4
    assert "ema_start_step" not in flow and "mode" not in flow
    assert LafaConfig.from_pretrained(out).flow_settings.sc_drop_rate == 0.3


def test_export_takes_frozen_parameters_from_the_trained_weights(tmp_path: Path) -> None:
    """The recipe's EMA holds the trained parameters alone, so a frozen one has no shadow."""
    frozen = "time_embed."
    freeze_config = {"freeze_modules": [{"path": "time_embed"}]}
    raw, ema = _make_checkpoint(tmp_path / "ckpt", with_ema=False, freeze_config=freeze_config)
    dcp.save({k: v for k, v in ema.items() if not k.startswith(frozen)}, checkpoint_id=str(tmp_path / "ckpt" / "ema"))

    out = export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out", dtype=torch.float32)

    weights = load_file(str(out / "model.safetensors"))
    for name in ema:
        expected = raw[name] if name.startswith(frozen) else ema[name]
        torch.testing.assert_close(weights[name], expected, atol=0, rtol=0)


def test_export_records_the_dtype_of_the_rotary_frequencies(tmp_path: Path) -> None:
    """A config that leaves it open rounds to the weights' dtype, which the export changes."""
    _make_checkpoint(tmp_path / "ckpt")
    out = export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out")
    assert _exported_config(out)["rotary_rounding_dtype"] == "float32"


def test_export_refuses_a_directory_that_holds_files(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "notes.txt").write_text("keep")
    with pytest.raises(FileExistsError, match="already holds files"):
        export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out")
    assert [path.name for path in (tmp_path / "out").iterdir()] == ["notes.txt"]


@pytest.mark.parametrize("name", ["config.yaml", "time_warper.pt", "step_scheduler.pt"])
def test_export_rejects_a_checkpoint_missing_a_file(tmp_path: Path, name: str) -> None:
    _make_checkpoint(tmp_path / "ckpt")
    (tmp_path / "ckpt" / name).unlink()
    with pytest.raises(FileNotFoundError, match=name):
        export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out")


def test_export_rejects_non_finite_trained_weights(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt")
    path = tmp_path / "ckpt" / "model" / "consolidated" / "model.safetensors"
    weights = load_file(str(path))
    weights["backbone.model.norm.weight"][0] = float("inf")
    save_file(weights, str(path), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="Invalid tensor"):
        export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out")


def test_export_rejects_an_ema_that_misses_a_parameter(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt", with_ema=False)
    model = LafaForCausalLM(_config(), BACKEND)
    partial = {k: torch.zeros(v.shape) for k, v in model.named_parameters() if k != "time_embed.mlp.0.weight"}
    dcp.save(partial, checkpoint_id=str(tmp_path / "ckpt" / "ema"))
    with pytest.raises(ValueError, match="EMA tensors do not match"):
        export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out")


def test_export_rejects_a_non_finite_ema(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt", with_ema=False)
    model = LafaForCausalLM(_config(), BACKEND)
    state = {k: torch.zeros(v.shape) for k, v in model.named_parameters()}
    state["backbone.model.norm.weight"][0] = float("nan")
    dcp.save(state, checkpoint_id=str(tmp_path / "ckpt" / "ema"))
    with pytest.raises(ValueError, match="Invalid tensor"):
        export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out")


def test_export_rejects_weights_that_do_not_match_the_config(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt")
    path = tmp_path / "ckpt" / "model" / "consolidated" / "model.safetensors"
    weights = load_file(str(path))
    weights.pop("_embed_init_norm")
    save_file(weights, str(path), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="do not match"):
        export_lafa_checkpoint(tmp_path / "ckpt", tmp_path / "out")


def test_main_exports_from_the_command_line(tmp_path: Path) -> None:
    _make_checkpoint(tmp_path / "ckpt")
    main(["--checkpoint", str(tmp_path / "ckpt"), "--output", str(tmp_path / "out"), "--dtype", "float32"])
    assert (tmp_path / "out" / "raw" / "config.json").is_file()
