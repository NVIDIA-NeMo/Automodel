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
#
# Provenance: adapted from large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   scripts/export_hf.py (export, lines 28-121: the EMA weights at the root and the raw weights in raw/, the weight
#     variant and flow settings written to config.json (lines 41-47), the backbone architecture (lines 36-37), the
#     bfloat16 conversion of the weights and the norm buffer (lines 69-73), the EMA key and tensor checks (lines
#     79-84), the sha256 provenance (lines 60-65) and export_manifest.json (lines 117-121))
#   src/lafa/modeling_lafa.py (save_pretrained, lines 86-100: time_warper.pt beside the weights)
# Changes: the source is a NeMo recipe checkpoint (consolidated safetensors, a DCP ``ema/``, ``time_warper.pt`` and
# the run's ``config.yaml``) rather than a Trainer checkpoint, and the weights are written by safetensors, not by
# instantiating the original's classes. The flow settings come from the run, not from a preset file. A run without an
# EMA exports its raw weights alone. The authors' ``.py`` files, LICENSE, NOTICE and README are not written.

"""Export a Lafa training checkpoint as a release-format package.

The package has the layout of the released ``lafa-hf`` checkpoints: ``config.json``, the safetensors weights with the
original key names (the norm buffer ``_embed_init_norm`` included), ``time_warper.pt``, the tokenizer files and an
``export_manifest.json`` of file sizes and sha256 sums. For a run with an EMA, the root holds the EMA weights
(``weight_variant: ema``) and ``raw/`` holds the training weights (``weight_variant: raw``). A run without one gets
its training weights at the root, marked ``raw``, and no ``raw/``. Weights are written in the requested dtype,
bfloat16 by default.

The exported ``flow_config`` records the settings the run trained with.

The authors' modeling files are not copied. The ``auto_map`` of the released checkpoints is written, so
``trust_remote_code`` loading works once those files are placed in the folder; this repository's ``LafaForCausalLM``
loads the folder as it is.

The source is a checkpoint of ``LafaSFTRecipe`` whose model weights were consolidated:
``<checkpoint>/model/consolidated`` (final checkpoints have it by default; otherwise run
``tools/offline_hf_consolidation.py``), ``<checkpoint>/config.yaml``, ``<checkpoint>/time_warper.pt`` and, for a run
with ``dllm.ema_decay`` above 0, ``<checkpoint>/ema`` and ``<checkpoint>/step_scheduler.pt``. Such a checkpoint is
refused if it was saved before ``dllm.ema_start_step``: its ``ema/`` still holds the weights the average started from.

The command line is ``nemo_automodel/recipes/dllm/export_lafa.py``, which reads the run's settings from its YAML.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors.torch import save_file
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.convert import PORTABLE_BACKEND, TOKENIZER_FILES, load_safetensors_weights
from nemo_automodel.components.models.lafa.model import LafaForCausalLM
from nemo_automodel.components.models.lafa.settings import LafaStepSettings, LafaTrainingSettings, trained_flow_settings
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper
from nemo_automodel.components.utils.model_utils import FreezeConfig, apply_parameter_freezing
from nemo_automodel.shared.parameter_names import canonical_parameter_fqn

__all__ = ["consolidated_weights_dir", "export_lafa"]

logger = logging.getLogger(__name__)

# The released checkpoints' auto_map, which loads the authors' modeling files.
_AUTO_MAP = {
    "AutoConfig": "configuration_lafa.LafaConfig",
    "AutoModel": "modeling_lafa.LafaForCausalLM",
    "AutoModelForCausalLM": "modeling_lafa.LafaForCausalLM",
}
_BACKBONE_ARCHITECTURES = {"qwen2": "Qwen2ForCausalLM", "qwen3": "Qwen3ForCausalLM"}
_NORM_BUFFER = "_embed_init_norm"
_EMBEDDING = "backbone.model.embed_tokens.weight"
_MAX_SHARD_SIZE = "5GB"


def _sha256(path: Path) -> str:
    """Return the sha256 of a file, read in 16 MiB blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checksums(directory: Path, pattern: str) -> dict[str, str]:
    """Return the sha256 of each file of ``directory`` matching ``pattern``, by file name."""
    return {path.name: _sha256(path) for path in sorted(directory.glob(pattern)) if path.is_file()}


def _digest(checksums: dict[str, str]) -> str:
    """Return one sha256 over the names and sha256 sums of several files: ``provenance`` holds strings alone."""
    listing = "".join(f"{name} {digest}\n" for name, digest in sorted(checksums.items()))
    return hashlib.sha256(listing.encode("utf-8")).hexdigest()


def _read_ema(ema_dir: Path) -> dict[str, torch.Tensor]:
    """Read a recipe's DCP ``ema/`` directory into full float tensors keyed by canonical parameter name.

    Returns:
        A dict of the shadow tensors, each of the parameter's full shape, keyed as ``model.named_parameters()``
        without the activation-checkpoint wrapper components.
    """
    with tempfile.TemporaryDirectory() as scratch:
        merged = Path(scratch) / "ema.pt"
        dcp_to_torch_save(str(ema_dir), str(merged))
        shadows = torch.load(merged, map_location="cpu", weights_only=True)
    return {canonical_parameter_fqn(name): tensor for name, tensor in shadows.items()}


def _check_ema_started(checkpoint_dir: Path, start_step: int) -> None:
    """Refuse a checkpoint saved before the EMA's first update, which ``step_scheduler.pt``'s step count shows.

    Raises:
        FileNotFoundError: If ``checkpoint_dir`` has no ``step_scheduler.pt``.
        ValueError: If fewer than ``start_step`` optimizer steps were completed.
    """
    path = checkpoint_dir / "step_scheduler.pt"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: it says whether the EMA had started.")
    steps = torch.load(path, map_location="cpu", weights_only=True)["step"]
    if steps < start_step:
        raise ValueError(
            f"{checkpoint_dir} was saved after {steps} optimizer steps, before dllm.ema_start_step={start_step}: its "
            "ema/ never updated and holds the weights the average started from. Export a later checkpoint."
        )


def _check_tensors(tensors: dict[str, torch.Tensor], expected_shapes: dict[str, tuple[int, ...]], source: str) -> None:
    """Check that ``tensors`` holds exactly the expected names, each with its shape and only finite values.

    Raises:
        ValueError: If the names differ, or a tensor has the wrong shape or a non-finite value.
    """
    if set(tensors) != set(expected_shapes):
        raise ValueError(
            f"The {source} do not match the model: missing={sorted(set(expected_shapes) - set(tensors))[:5]}, "
            f"extra={sorted(set(tensors) - set(expected_shapes))[:5]}."
        )
    for name, tensor in tensors.items():
        if tuple(tensor.shape) != expected_shapes[name] or not torch.isfinite(tensor).all():
            raise ValueError(
                f"Invalid tensor {name} in the {source}: shape {tuple(tensor.shape)}, expected "
                f"{expected_shapes[name]}, and every value finite."
            )


def _write_weights(state: dict[str, torch.Tensor], directory: Path, dtype: torch.dtype) -> None:
    """Write ``state`` as safetensors shards with an index, floating tensors cast to ``dtype``.

    Args:
        state: Model tensors by state-dict name, each a Tensor of any shape.
        directory: Where to write.
        dtype: Dtype of the floating tensors.
    """
    state = {name: (t.to(dtype) if t.is_floating_point() else t).contiguous() for name, t in state.items()}
    split = split_torch_state_dict_into_shards(
        state, filename_pattern="model{suffix}.safetensors", max_shard_size=_MAX_SHARD_SIZE
    )
    for filename, names in split.filename_to_tensors.items():
        save_file({name: state[name] for name in names}, str(directory / filename), metadata={"format": "pt"})
    if split.is_sharded:
        index = {"metadata": split.metadata, "weight_map": split.tensor_to_filename}
        (directory / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))


def _write_variant(
    directory: Path,
    state: dict[str, torch.Tensor],
    config: dict,
    *,
    variant: str,
    dtype: torch.dtype,
    warper_file: Path,
    tokenizer_dir: Path,
) -> None:
    """Write one variant's weights, ``config.json``, ``time_warper.pt`` and tokenizer files.

    Args:
        directory: Where to write; made if it does not exist.
        state: Model tensors by state-dict name, each a Tensor of any shape.
        config: The ``config.json`` both variants share.
        variant: ``"raw"`` or ``"ema"``.
        dtype: Dtype of the floating tensors.
        warper_file: The ``time_warper.pt`` to copy.
        tokenizer_dir: The directory to copy the tokenizer files from.
    """
    directory.mkdir(parents=True, exist_ok=True)
    _write_weights(state, directory, dtype)
    variant_config = {**config, "weight_variant": variant, "dtype": str(dtype).removeprefix("torch.")}
    (directory / "config.json").write_text(json.dumps(variant_config, indent=2, sort_keys=True) + "\n")
    shutil.copyfile(warper_file, directory / "time_warper.pt")
    for name in TOKENIZER_FILES:
        if (tokenizer_dir / name).is_file():
            shutil.copyfile(tokenizer_dir / name, directory / name)


def consolidated_weights_dir(checkpoint_dir: Path) -> Path:
    """Return the directory of a recipe checkpoint's consolidated weights and ``config.json``.

    Raises:
        FileNotFoundError: If the checkpoint has no consolidated weights.
    """
    consolidated = checkpoint_dir / "model" / "consolidated"
    if not (consolidated / "config.json").is_file() or not list(consolidated.glob("*.safetensors")):
        raise FileNotFoundError(
            f"{consolidated} has no config.json and safetensors weights. Only the final checkpoint is consolidated by "
            "default; consolidate this one with tools/offline_hf_consolidation.py first."
        )
    return consolidated


def export_lafa(
    checkpoint_dir: Path,
    output_dir: Path,
    *,
    training: LafaTrainingSettings,
    step: LafaStepSettings,
    freeze_config: FreezeConfig | None,
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Write a release-format package of a Lafa training checkpoint.

    Args:
        checkpoint_dir: A recipe checkpoint holding ``model/consolidated``, ``time_warper.pt`` and, if the run kept an
            EMA, ``ema`` and ``step_scheduler.pt``.
        output_dir: The directory to write, which must be empty or not exist. With an EMA, the EMA package goes at its
            root and the raw one in ``raw/``; without one, the raw package goes at its root.
        training: The settings the run trained with.
        step: What the run did after each optimizer step; its ``ema_decay`` says whether the run kept an EMA.
        freeze_config: The parameters the run froze, which its EMA does not hold, or None.
        dtype: Dtype of the written floating-point tensors, the norm buffer included.

    Returns:
        ``output_dir``. It appears only once complete: a failed export leaves nothing behind.

    Raises:
        FileExistsError: If ``output_dir`` already holds files.
        FileNotFoundError: If the checkpoint lacks the consolidated weights, the time warper, or the EMA or step count
            of a run that kept an EMA.
        ValueError: If the weights or the EMA do not match the model the config describes, or hold non-finite values,
            the EMA had not started, or the time warper is invalid.
    """
    # A link such as ``LATEST`` names the step directory it points to.
    source_name = checkpoint_dir.resolve().name
    warper_file = checkpoint_dir / "time_warper.pt"
    ema_dir = checkpoint_dir / "ema"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} already holds files. Export into a new or empty directory.")
    consolidated = consolidated_weights_dir(checkpoint_dir)
    if not warper_file.is_file():
        raise FileNotFoundError(f"{warper_file} not found.")

    config = LafaConfig.from_pretrained(consolidated)
    has_ema = step.ema_decay > 0
    if has_ema and not ema_dir.is_dir():
        raise FileNotFoundError(f"{ema_dir} not found, but the run's dllm.ema_decay is {step.ema_decay}.")
    if has_ema:
        _check_ema_started(checkpoint_dir, step.ema_start_step)

    with torch.device("meta"):
        # The checkpoint holds plain PyTorch tensors, so check it against those layers on every machine.
        meta_model = LafaForCausalLM(config, PORTABLE_BACKEND)
    raw = load_safetensors_weights(consolidated)
    _check_tensors(raw, {k: tuple(v.shape) for k, v in meta_model.state_dict().items()}, "consolidated weights")
    ema = None
    if has_ema:
        # The EMA holds the trained parameters alone; a frozen one keeps the run's starting value, which `raw` has.
        if freeze_config is not None:
            apply_parameter_freezing(meta_model, freeze_config)
        ema = _read_ema(ema_dir)
        trained = {k: tuple(p.shape) for k, p in meta_model.named_parameters() if p.requires_grad}
        _check_tensors(ema, trained, "EMA tensors")
    else:
        if ema_dir.is_dir():
            logger.warning("The run kept no EMA, so %s is not exported.", ema_dir)
        logger.info("The run kept no EMA: exporting its trained weights at the root, marked weight_variant: raw.")
    flow_settings = config.flow_settings
    warper = LafaTimeWarper(
        num_bins=flow_settings.time_warp_num_bins,
        block_size=flow_settings.bd_size,
        per_position=flow_settings.time_warp_per_position,
    )
    warper.load_state_dict(torch.load(warper_file, map_location="cpu", weights_only=True))

    config_dict = json.loads((consolidated / "config.json").read_text())
    flow = dict(config_dict["flow_config"])
    flow.update(trained_flow_settings(training, step))
    flow.update(time_warp_init_path=None, freeze_embed=False, freeze_lm_head=False)
    backbone = dict(config_dict["backbone_config"])
    backbone["architectures"] = [_BACKBONE_ARCHITECTURES[config.backbone_config.model_type]]
    # Rotary frequencies are rounded to this dtype. Left unset, the weights' dtype decides, which the export may change.
    if config.rotary_buffer_dtype == "model" and config.rotary_rounding_dtype is None:
        config_dict["rotary_rounding_dtype"] = str(raw[_EMBEDDING].dtype).removeprefix("torch.")
    weight_checksums = _checksums(consolidated, "*.safetensors")
    ema_checksums = _checksums(ema_dir, "*") if has_ema else {}
    provenance = {
        **(config_dict.get("provenance") or {}),
        "source_checkpoint": source_name,
        "source_weights_sha256": _digest(weight_checksums),
        "source_ema_sha256": _digest(ema_checksums) if has_ema else None,
        "exporter": "nemo_automodel.components.models.lafa.export",
    }
    config_dict.update(
        architectures=[LafaForCausalLM.__name__],
        auto_map=_AUTO_MAP,
        backbone_config=backbone,
        flow_config=flow,
        provenance=provenance,
    )

    if ema is None:
        variants = [("raw", ".", raw)]
    else:
        ema_state = {**raw, **ema}
        ema_state[_NORM_BUFFER] = raw[_NORM_BUFFER]
        variants = [("raw", "raw", raw), ("ema", ".", ema_state)]
    # Written beside the target and renamed once complete, so a failed export leaves no half package behind.
    target = output_dir.resolve()
    staging = target.with_name(f".{target.name}.partial-{os.getpid()}")
    staging.mkdir(parents=True)
    try:
        for variant, subfolder, state in variants:
            _write_variant(
                staging / subfolder,
                state,
                config_dict,
                variant=variant,
                dtype=dtype,
                warper_file=warper_file,
                tokenizer_dir=consolidated,
            )
        manifest = {
            "source_checkpoint": source_name,
            "flow_config": flow,
            "noise_sigma": config_dict["noise_sigma"],
            "provenance": provenance,
            "source_files_sha256": {"weights": weight_checksums, "ema": ema_checksums},
            "files": {
                str(path.relative_to(staging)): {"bytes": path.stat().st_size, "sha256": _sha256(path)}
                for path in sorted(staging.rglob("*"))
                if path.is_file()
            },
        }
        (staging / "export_manifest.json").write_text(json.dumps(manifest, indent=2))
        if target.exists():
            target.rmdir()
        staging.rename(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return output_dir
