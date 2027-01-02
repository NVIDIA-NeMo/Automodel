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

"""CPU tests for the typed contracts in ``nemo_automodel.components.checkpoint.utils``."""

from pathlib import Path
from types import MappingProxyType

import pytest
import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig

from nemo_automodel.components.checkpoint.utils import (
    _get_checkpoint_tensor_dtypes,
    estimate_state_dict_bytes,
    format_missing_checkpoint_dir_error,
    mark_checkpoint_incomplete,
    resolve_restore_from_to_checkpoint_dir,
    resolve_trust_remote_code,
)

pytestmark = pytest.mark.cpu_only


class TestResolveTrustRemoteCode:
    """``resolve_trust_remote_code`` accepts ``str | None`` and trusts only remote ``nvidia/`` repos."""

    @pytest.mark.parametrize("value", [None, "", "meta-llama/Llama-3.2-1B"])
    def test_returns_false_for_missing_or_non_nvidia_ids(self, value: str | None) -> None:
        assert resolve_trust_remote_code(value) is False

    def test_returns_true_for_remote_nvidia_repo(self) -> None:
        assert resolve_trust_remote_code("nvidia/NVIDIA-Nemotron-Nano-9B-v2") is True

    def test_returns_false_for_existing_local_directory(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "nvidia" / "local-model").mkdir(parents=True)
        assert resolve_trust_remote_code("nvidia/local-model") is False


class TestResolveRestoreFromContract:
    """``resolve_restore_from_to_checkpoint_dir`` returns ``str``, ``Path``, or ``None`` depending on the path taken."""

    def test_returns_str_when_latest_pointer_resolves(self, tmp_path: Path) -> None:
        checkpoint = tmp_path / "epoch_0_step_5"
        checkpoint.mkdir()
        (tmp_path / "LATEST").symlink_to(checkpoint.name)

        resolved = resolve_restore_from_to_checkpoint_dir(tmp_path, "LATEST")

        assert isinstance(resolved, str)
        assert Path(resolved) == checkpoint

    def test_returns_path_when_latest_falls_back_to_step_scan(self, tmp_path: Path) -> None:
        (tmp_path / "epoch_0_step_3").mkdir()
        latest = tmp_path / "epoch_0_step_7"
        latest.mkdir()

        resolved = resolve_restore_from_to_checkpoint_dir(tmp_path, "LATEST")

        assert isinstance(resolved, Path)
        assert resolved == latest

    def test_returns_none_when_no_checkpoint_exists(self, tmp_path: Path) -> None:
        assert resolve_restore_from_to_checkpoint_dir(tmp_path, "LATEST") is None

    def test_rejects_incomplete_named_checkpoint(self, tmp_path: Path) -> None:
        checkpoint = tmp_path / "epoch_0_step_1"
        checkpoint.mkdir()
        mark_checkpoint_incomplete(checkpoint)

        with pytest.raises(RuntimeError, match="incomplete"):
            resolve_restore_from_to_checkpoint_dir(tmp_path, "epoch_0_step_1")


class TestFormatMissingCheckpointDirError:
    """``format_missing_checkpoint_dir_error`` accepts ``Path`` roots and resolved directories."""

    def test_accepts_path_arguments_and_lists_available_checkpoints(self, tmp_path: Path) -> None:
        (tmp_path / "epoch_0_step_10").mkdir()
        missing = tmp_path / "epoch_0_step_99"

        message = format_missing_checkpoint_dir_error(
            checkpoint_dir=tmp_path,
            restore_from="epoch_0_step_99",
            resolved_ckpt_dir=missing,
        )

        assert str(missing) in message
        assert "epoch_0_step_10" in message


class TestEstimateStateDictBytes:
    """``estimate_state_dict_bytes`` reads any mapping without mutating or materializing it."""

    def test_accepts_read_only_mapping(self) -> None:
        state_dict = MappingProxyType(
            {
                "a": torch.zeros(4, dtype=torch.float32),
                "b": torch.zeros(3, dtype=torch.bfloat16),
            }
        )

        assert estimate_state_dict_bytes(state_dict) == 4 * 4 + 3 * 2


class TestGetCheckpointTensorDtypes:
    """``_get_checkpoint_tensor_dtypes`` validates forwarded options and preserves per-tensor dtypes."""

    def test_reads_exact_dtypes_from_local_safetensors(self, tmp_path: Path) -> None:
        save_file(
            {
                "linear.weight": torch.zeros(2, 2, dtype=torch.bfloat16),
                "norm.weight": torch.zeros(2, dtype=torch.float32),
            },
            str(tmp_path / "model.safetensors"),
        )

        dtypes = _get_checkpoint_tensor_dtypes(str(tmp_path), PretrainedConfig(), {"local_files_only": True})

        assert dtypes == {"linear.weight": torch.bfloat16, "norm.weight": torch.float32}

    def test_forwards_subfolder_and_proxies_to_resolver(self, tmp_path: Path) -> None:
        nested = tmp_path / "nested"
        nested.mkdir()
        save_file({"weight": torch.zeros(2, dtype=torch.float16)}, str(nested / "model.safetensors"))

        dtypes = _get_checkpoint_tensor_dtypes(
            str(tmp_path),
            PretrainedConfig(),
            {
                "local_files_only": True,
                "subfolder": "nested",
                "proxies": {"https": "http://proxy.invalid:8080"},
                "cache_dir": tmp_path / "cache",
            },
        )

        assert dtypes == {"weight": torch.float16}

    def test_returns_empty_mapping_for_gguf_checkpoint(self, tmp_path: Path) -> None:
        assert _get_checkpoint_tensor_dtypes(str(tmp_path), PretrainedConfig(), {"gguf_file": "model.gguf"}) == {}

    @pytest.mark.parametrize(
        ("load_kwargs", "match"),
        [
            ({"variant": True}, "load_kwargs\\['variant'\\] must be a str"),
            ({"use_safetensors": "yes"}, "load_kwargs\\['use_safetensors'\\] must be a bool"),
            ({"cache_dir": 123}, "load_kwargs\\['cache_dir'\\] must be a str or os.PathLike"),
            ({"token": 123}, "load_kwargs\\['token'\\] must be a str or bool"),
            ({"proxies": "http://proxy"}, "load_kwargs\\['proxies'\\] must be a mapping of str to str"),
            ({"proxies": {"https": 8080}}, "load_kwargs\\['proxies'\\] must be a mapping of str to str"),
        ],
    )
    def test_rejects_invalid_option_types(self, tmp_path: Path, load_kwargs: dict[str, object], match: str) -> None:
        with pytest.raises(TypeError, match=match):
            _get_checkpoint_tensor_dtypes(str(tmp_path), PretrainedConfig(), load_kwargs)
