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

"""Hugging Face config loading through Transformers' native revision resolution."""

import importlib
import json
import logging
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from huggingface_hub import ResolvedRevision, hf_hub_download
from huggingface_hub.errors import StrictDataclassClassValidationError
from transformers import AutoConfig, PretrainedConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.utils import CONFIG_NAME
from transformers.utils.hub import cached_file, extract_commit_hash, resolve_revision

from nemo_automodel._transformers.registry import _RELEASE_CONFIG_BUILDERS

logger = logging.getLogger(__name__)


class NeMoAutoConfig(AutoConfig):
    """Load configs from one snapshot even when native revision resolution fails.

    For a config followed by a separate model or tokenizer load, resolve the
    revision once with ``NeMoAutoConfig.resolve_revision`` and pass it
    to every load as ``revision``. Config objects do not carry Hub loading state.
    """

    @staticmethod
    def resolve_revision(
        pretrained_model_name_or_path: str | os.PathLike | None,
        revision: str | None = None,
        *,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        local_files_only: bool = False,
        subfolder: str = "",
        force_download: bool = False,
    ) -> str | None:
        """Resolve one snapshot for config, weights, and associated metadata.

        Args:
            pretrained_model_name_or_path: Hub repository or local source; None skips resolution.
            revision: Requested branch, tag, commit, or already resolved revision.
            cache_dir: Hugging Face cache directory.
            token: Hub authentication token or token-discovery policy.
            local_files_only: Whether to use only cached files.
            subfolder: Checkpoint subdirectory containing config.json.
            force_download: Whether to refresh the config file used by fallback resolution.

        Returns:
            The resolved Hub revision, or the original revision for a local source.
        """
        if pretrained_model_name_or_path is None or os.path.exists(pretrained_model_name_or_path):
            return revision
        revision = resolve_revision(
            pretrained_model_name_or_path,
            revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        commit_hash = revision.resolved if isinstance(revision, ResolvedRevision) else revision
        if isinstance(commit_hash, str) and re.fullmatch(r"[0-9a-f]{40}", commit_hash):
            return (
                revision
                if isinstance(revision, ResolvedRevision)
                else ResolvedRevision(
                    resolved=commit_hash, initial=revision, repo_id=os.fspath(pretrained_model_name_or_path)
                )
            )
        # Resolution is best-effort. Pin the actual downloaded snapshot when
        # the revision API fails, and return it to every subsequent loader.
        requested_revision = revision.initial if isinstance(revision, ResolvedRevision) else revision
        config_file = hf_hub_download(
            os.fspath(pretrained_model_name_or_path),
            CONFIG_NAME,
            revision=requested_revision,
            cache_dir=cache_dir,
            subfolder=subfolder,
            token=token,
            local_files_only=local_files_only,
            force_download=force_download,
        )
        commit_hash = extract_commit_hash(config_file, None)
        if commit_hash is None:
            raise ValueError(f"Could not resolve the Hub snapshot for {pretrained_model_name_or_path!r}")
        return ResolvedRevision(
            resolved=commit_hash, initial=requested_revision, repo_id=os.fspath(pretrained_model_name_or_path)
        )

    @classmethod
    def _pin_revision(cls, pretrained_model_name_or_path: str | os.PathLike, kwargs: dict[str, Any]) -> dict[str, Any]:
        kwargs = kwargs.copy()
        kwargs["revision"] = cls.resolve_revision(
            pretrained_model_name_or_path,
            kwargs.get("revision"),
            cache_dir=kwargs.get("cache_dir"),
            token=kwargs.get("token", kwargs.get("use_auth_token")),
            local_files_only=kwargs.get("local_files_only", False),
            subfolder=kwargs.get("subfolder", ""),
            force_download=kwargs.get("force_download", False),
        )
        return kwargs

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str | os.PathLike, **kwargs: Any
    ) -> PretrainedConfig | tuple[PretrainedConfig, dict[str, Any]]:
        """Load a config without re-reading a concurrently updated Hub branch ref.

        Args:
            pretrained_model_name_or_path: Hub repository, local directory, or config file.
            **kwargs: Transformers loading options and config overrides.

        Returns:
            The config, or the config and unused options when requested.
        """
        kwargs = cls._pin_revision(pretrained_model_name_or_path, kwargs)
        try:
            return super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        except (ValueError, OSError, StrictDataclassClassValidationError) as exc:
            message = str(exc)
            if "num_hidden_layers" in message and ("layer_types" in message or "layer types" in message):
                return cls._load_config_with_layer_types_fix(pretrained_model_name_or_path, **kwargs)
            with TemporaryDirectory() as directory:
                config_path = cls._write_release_config(pretrained_model_name_or_path, kwargs, Path(directory))
                if config_path is None:
                    raise
                result = super().from_pretrained(config_path, **kwargs)
            config = result[0] if isinstance(result, tuple) else result
            config.name_or_path = os.fspath(pretrained_model_name_or_path)
            return result

    @staticmethod
    def _write_release_config(
        pretrained_model_name_or_path: str | os.PathLike, kwargs: dict[str, Any], directory: Path
    ) -> Path | None:
        """Write the config.json of a checkpoint that has none and ships a file of ``_RELEASE_CONFIG_BUILDERS``.

        The registered function of that file returns the text of the config.json.

        Args:
            pretrained_model_name_or_path: Hub repository or local directory.
            kwargs: Loading options; the Hub ones locate the files at the same revision.
            directory: Temporary directory to write the config.json into.

        Returns:
            The written file, or None when the checkpoint has a config.json or no registered file.
        """
        hub_kwargs = {
            key: kwargs[key]
            for key in ("revision", "cache_dir", "token", "local_files_only", "force_download", "subfolder")
            if key in kwargs
        }
        hub_kwargs.update(_raise_exceptions_for_missing_entries=False, _raise_exceptions_for_connection_errors=False)
        if cached_file(pretrained_model_name_or_path, CONFIG_NAME, **hub_kwargs) is not None:
            return None
        for filename, (module_path, function_name) in _RELEASE_CONFIG_BUILDERS.items():
            release_file = cached_file(pretrained_model_name_or_path, filename, **hub_kwargs)
            if release_file is not None:
                config_path = directory / CONFIG_NAME
                config_path.write_text(getattr(importlib.import_module(module_path), function_name)(Path(release_file)))
                return config_path
        return None

    @classmethod
    def _load_config_with_layer_types_fix(
        cls, pretrained_model_name_or_path: str | os.PathLike, **kwargs: Any
    ) -> PretrainedConfig | tuple[PretrainedConfig, dict[str, Any]]:
        """Retry config construction after removing layer types beyond the decoder."""
        kwargs = kwargs.copy()
        trust_remote_code = kwargs.pop("trust_remote_code", False)
        code_revision = kwargs.pop("code_revision", None)
        kwargs["_from_auto"] = True
        kwargs["name_or_path"] = os.fspath(pretrained_model_name_or_path)
        config_dict, unused_kwargs = cls.get_config_dict(pretrained_model_name_or_path, **kwargs)
        n = config_dict.get("num_hidden_layers")
        layer_types = config_dict.get("layer_types")
        # These values come from external checkpoint JSON, before HF validates it.
        if isinstance(n, int) and isinstance(layer_types, list) and len(layer_types) > n:
            logger.warning(
                "Truncating layer_types (len=%d) to num_hidden_layers=%d for %s",
                len(layer_types),
                n,
                pretrained_model_name_or_path,
            )
            config_dict["layer_types"] = layer_types[:n]

        model_type = config_dict.get("model_type")
        config_cls = CONFIG_MAPPING[model_type] if model_type in CONFIG_MAPPING else None
        # HF gives explicitly registered local classes precedence over remote code.
        explicit_local_code = config_cls is not None and not config_cls.__module__.startswith("transformers.")
        auto_map = config_dict.get("auto_map") or {}
        if trust_remote_code and "AutoConfig" in auto_map and not explicit_local_code:
            code_kwargs = {
                key: kwargs[key]
                for key in ("revision", "cache_dir", "token", "local_files_only", "force_download", "subfolder")
                if key in kwargs
            }
            config_cls = get_class_from_dynamic_module(
                auto_map["AutoConfig"], pretrained_model_name_or_path, code_revision=code_revision, **code_kwargs
            )
            return config_cls.from_dict(config_dict, **unused_kwargs)

        # AutoConfig applies class-selection rules beyond CONFIG_MAPPING. Feed the
        # repaired JSON back through its public loader without modifying the source
        # checkpoint or shared Hub cache. Remote code stays tied to the original repo.
        with TemporaryDirectory() as directory:
            config_path = Path(directory) / CONFIG_NAME
            config_path.write_text(json.dumps(config_dict))
            result = super().from_pretrained(config_path, trust_remote_code=False, **unused_kwargs)
        config = result[0] if isinstance(result, tuple) else result
        config.name_or_path = os.fspath(pretrained_model_name_or_path)
        return result

    @classmethod
    def get_config_dict(
        cls, pretrained_model_name_or_path: str | os.PathLike, **kwargs: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Read the config dictionary for Automodel's custom-config registry.

        Args:
            pretrained_model_name_or_path: Hub repository, local directory, or config file.
            **kwargs: Transformers loading options and config overrides.

        Returns:
            The config dictionary and unused loading options.
        """
        kwargs = cls._pin_revision(pretrained_model_name_or_path, kwargs)
        # A checkpoint without config.json reads as an empty dictionary; offline, as a file missing from the cache.
        failure: OSError | None = None
        try:
            result = PretrainedConfig.get_config_dict(pretrained_model_name_or_path, **kwargs)
            if result[0]:
                return result
        except OSError as error:
            failure = error
        with TemporaryDirectory() as directory:
            config_path = cls._write_release_config(pretrained_model_name_or_path, kwargs, Path(directory))
            if config_path is not None:
                return PretrainedConfig.get_config_dict(config_path, **kwargs)
        if failure is not None:
            raise failure
        return result
