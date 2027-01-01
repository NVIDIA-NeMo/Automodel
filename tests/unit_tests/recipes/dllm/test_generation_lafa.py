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

"""The ``lafa`` sampler and the ``-c`` YAML of ``examples/dllm_generate/generate.py``, and the warper they load."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# The example scripts are not a package, so they are imported after their folder is on sys.path (hence E402).
EXAMPLE_DIR = Path(__file__).resolve().parents[4] / "examples" / "dllm_generate"
sys.path.insert(0, str(EXAMPLE_DIR))

import generate  # noqa: E402

from nemo_automodel.components.models.lafa.generate import load_lafa_warper  # noqa: E402
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper  # noqa: E402

pytestmark = pytest.mark.cpu_only

SHIPPED_CONFIG = EXAMPLE_DIR / "configs" / "generate_lafa.yaml"


def _parsed(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> dict:
    """Run ``main`` up to the Lafa generation and return the flags it would generate with."""
    flags = {}
    monkeypatch.setattr(generate, "run_lafa", lambda args: flags.update(vars(args)))
    monkeypatch.setattr(sys, "argv", ["generate.py", *argv])
    generate.main()
    return flags


def test_the_shipped_config_fills_the_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    flags = _parsed(monkeypatch, ["-c", str(SHIPPED_CONFIG)])

    assert flags["checkpoint"] == "lafa-hf/lafa-0.5B"
    assert len(flags["prompt"]) == 2
    assert (flags["gen_mode"], flags["steps"], flags["guidance_scale"], flags["noise_scale"]) == ("flow", 4, 8.0, 0.1)
    assert (flags["max_new_tokens"], flags["dtype"], flags["seed"], flags["self_condition"]) == (
        128,
        "bfloat16",
        42,
        None,
    )


def test_the_command_line_wins_over_the_config(monkeypatch: pytest.MonkeyPatch) -> None:
    argv = ["--prompt", "only this", "--config", str(SHIPPED_CONFIG), "--gen_mode=ar", "--no-self_condition"]

    flags = _parsed(monkeypatch, argv)

    assert flags["prompt"] == ["only this"]
    assert (flags["gen_mode"], flags["self_condition"]) == ("ar", False)


def test_every_switch_can_be_set_in_the_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = tmp_path / "switches.yaml"
    config.write_text("checkpoint: x\nprompt: [a]\nsampler: lafa\nraw: true\ninfill: false\nself_condition: false\n")

    flags = _parsed(monkeypatch, ["-c", str(config)])

    assert (flags["raw"], flags["infill"], flags["self_condition"]) == (True, False, False)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("gen_mod: ar", "unknown key 'gen_mod'"),
        ("raw: maybe", "raw must be true or false"),
        ("gen: ar", "unknown key 'gen'"),  # Not taken as an abbreviation of gen_mode.
        ("config: other.yaml", "unknown key 'config'"),
        ("steps: four", "invalid int value"),
        ("gen_mode: beam", "invalid choice"),
    ],
)
def test_a_wrong_config_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, body: str, message: str
) -> None:
    (tmp_path / "bad.yaml").write_text(f"checkpoint: x\nprompt: [a]\nsampler: lafa\n{body}\n")

    with pytest.raises(SystemExit):
        _parsed(monkeypatch, ["-c", str(tmp_path / "bad.yaml")])

    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--sampler", "lafa", "--block_size", "8", "--infill"], "does not use --block_size, --infill"),
        (["--sampler", "lafa", "--temperature", "0.5"], "does not use --temperature"),
        (["--sampler", "llada", "--guidance_scale", "2"], "--guidance_scale only apply to --sampler lafa"),
    ],
)
def test_flags_of_another_sampler_are_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str], message: str
) -> None:
    with pytest.raises(SystemExit):
        _parsed(monkeypatch, ["--checkpoint", "x", "--prompt", "a", *argv])

    assert message in capsys.readouterr().err


def _model(provenance: dict) -> SimpleNamespace:
    flow = SimpleNamespace(bd_size=4, time_warp_num_bins=8, time_warp_per_position=True)
    return SimpleNamespace(config=SimpleNamespace(provenance=provenance), flow=flow)


def test_the_warper_beside_the_weights_is_loaded(tmp_path: Path) -> None:
    saved = LafaTimeWarper(num_bins=8, block_size=4, per_position=True)
    saved.loss_ema = torch.rand_like(saved.loss_ema) + 0.5
    torch.save(saved.state_dict(), tmp_path / "time_warper.pt")

    loaded = load_lafa_warper(str(tmp_path), _model({"source": "x"}))

    assert torch.equal(loaded.loss_ema, saved.loss_ema)


def test_only_a_converted_model_may_lack_a_warper(tmp_path: Path) -> None:
    assert load_lafa_warper(str(tmp_path), _model({})) is None
    with pytest.raises(FileNotFoundError, match="has no time_warper.pt"):
        load_lafa_warper(str(tmp_path), _model({"source": "x"}))
