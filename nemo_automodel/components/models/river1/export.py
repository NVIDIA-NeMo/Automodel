# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Export the companion files used by the River-1 Hugging Face implementation."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING

from nemo_automodel.components.checkpoint.addons import _save_generated_hf_assets

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase, ProcessorMixin

    from .model import River1ForCausalLM


_HF_JSON_METADATA = {
    "added_tokens.json",
    "config.json",
    "config.v5.json",
    "generation_config.json",
    "generation_config.v5.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
}


class River1MetadataExporter:
    """Preserve River-1's model code, Engram hash metadata and evaluation lookup table."""

    def __init__(self, model: River1ForCausalLM, *, snapshot_dir: Path | None = None) -> None:
        self.model = model
        self.snapshot_dir = snapshot_dir

    def _assets(self, original_model_path: str | None) -> dict[Path, Path]:
        config = self.model.config
        source = self.snapshot_dir or (Path(original_model_path) if original_model_path else None)
        contract = config.numerical_contract
        exact_tanh = contract.get("fp8_gemms") == "dense_experts" and contract.get("expert_megakernel_bf16_act", False)
        # Companions may be renamed in the config, but cannot claim model metadata or weight indices.
        for filename, suffix in [(config.engram_file, ".json"), (config.tanh_bf16_file, ".npz")]:
            name = Path(filename)
            if (
                name.suffix != suffix
                or name.is_absolute()
                or any(part.startswith(".") for part in name.parts)
                or name.name in _HF_JSON_METADATA
                or name.name.endswith(".index.json")
            ):
                raise ValueError(f"Invalid River-1 checkpoint asset path: {filename!r}")
        names = [
            ("LICENSE", False),
            ("NOTICE", False),
            ("configuration_river1.py", False),
            ("modeling_river1.py", False),
            ("numerics_river1.py", False),
            (config.tanh_bf16_file, exact_tanh),
        ]
        if config.engram_layers:
            names.append((config.engram_file, True))

        files = {}
        for filename, required in names:
            name = Path(filename)
            if source is None or not (source / name).is_file():
                if required:
                    raise FileNotFoundError(f"River-1 requires {filename!r} in the source checkpoint {source!s}")
                continue
            files[name] = source / name
        return files

    def validate(
        self, *, tokenizer: PreTrainedTokenizerBase | ProcessorMixin | None, original_model_path: str | None
    ) -> None:
        """Check required companion files on every rank before the writer starts."""
        self._assets(original_model_path)

    def save(
        self,
        *,
        hf_metadata_dir: str,
        tokenizer: PreTrainedTokenizerBase | ProcessorMixin | None,
        original_model_path: str | None,
        v4_compatible: bool,
    ) -> None:
        """Write generated HF metadata and the model's companion files into the export directory."""
        files = self._assets(original_model_path)
        reference = str(self.snapshot_dir) if self.snapshot_dir is not None else original_model_path
        output = Path(hf_metadata_dir).resolve()
        _save_generated_hf_assets(
            self.model, reference, hf_metadata_dir, tokenizer, v4_compatible, save_custom_model_code=False
        )
        for name, source in files.items():
            target = output / name
            if target.is_symlink() or not target.resolve().is_relative_to(output):
                raise ValueError(f"Unsafe River-1 asset destination: {name}")
            if target.exists() and target.samefile(source):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
