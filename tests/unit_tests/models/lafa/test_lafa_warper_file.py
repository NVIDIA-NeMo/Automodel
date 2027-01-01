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

"""Which ``time_warper.pt`` a Lafa training run starts from."""

from pathlib import Path

import pytest

from nemo_automodel.components.models.lafa import warper_file
from nemo_automodel.components.models.lafa.warper_file import find_starting_warper

pytestmark = pytest.mark.cpu_only


def _touch(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return str(path)


def test_a_model_built_from_a_config_has_no_warper():
    assert find_starting_warper(None, init_path=None, exported=False) is None


def test_an_exported_model_keeps_its_warper_beside_the_weights(tmp_path):
    expected = _touch(tmp_path / "time_warper.pt")

    assert find_starting_warper(str(tmp_path), init_path=None, exported=True) == expected


def test_an_exported_model_without_its_warper_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="exported Lafa model"):
        find_starting_warper(str(tmp_path), init_path=None, exported=True)


def test_a_converted_model_without_a_warper_starts_empty(tmp_path):
    assert find_starting_warper(str(tmp_path), init_path=None, exported=False) is None


@pytest.mark.parametrize("exported", [True, False])
def test_a_nemo_checkpoints_warper_is_two_levels_up(tmp_path, exported):
    weights = tmp_path / "epoch_0_step_10" / "model" / "consolidated"
    weights.mkdir(parents=True)
    expected = _touch(tmp_path / "epoch_0_step_10" / "time_warper.pt")
    # A file beside the weights is not read: one location per kind of model.
    _touch(weights / "time_warper.pt")

    assert find_starting_warper(f"{weights}/", init_path=None, exported=exported) == expected


def test_a_nemo_checkpoint_without_its_warper_is_refused_even_with_one_beside_the_weights(tmp_path):
    weights = tmp_path / "model" / "consolidated"
    _touch(weights / "time_warper.pt")

    with pytest.raises(FileNotFoundError, match="NeMo checkpoint"):
        find_starting_warper(str(weights), init_path=None, exported=False)


@pytest.mark.parametrize("give_directory", [True, False])
def test_init_path_is_the_only_location_read(tmp_path, give_directory):
    model = tmp_path / "model_dir"
    _touch(model / "time_warper.pt")
    expected = _touch(tmp_path / "other" / "time_warper.pt")
    init_path = str(tmp_path / "other") if give_directory else expected

    assert find_starting_warper(str(model), init_path=init_path, exported=True) == expected


def test_a_missing_init_path_is_refused_without_looking_elsewhere(tmp_path):
    _touch(tmp_path / "time_warper.pt")

    with pytest.raises(FileNotFoundError, match="dllm.time_warp_init_path"):
        find_starting_warper(str(tmp_path), init_path=str(tmp_path / "absent.pt"), exported=False)


@pytest.mark.parametrize("cached", ["/cache/time_warper.pt", None])
def test_a_hub_repository_is_asked_for_the_file_beside_the_weights(monkeypatch, cached):
    calls = []

    def fake_cached_file(repo_id, filename, **kwargs):
        calls.append((repo_id, filename, kwargs["revision"]))
        return cached

    monkeypatch.setattr(warper_file, "cached_file", fake_cached_file)

    found = find_starting_warper("org/name", init_path=None, exported=False, revision="abc")

    assert found == cached
    assert calls == [("org/name", "time_warper.pt", "abc")]
