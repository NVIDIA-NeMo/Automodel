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

# Code provenance: the merge follows the reference fine-tuning merge script (W += (alpha / r) * B @ A in fp32,
# complete standalone checkpoint). See serving_prompt.py for the provenance note.

"""Export a trained Nemotron Decision stage (merged LoRA adapter or full weights) as a complete, servable checkpoint."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Container
from pathlib import Path
from typing import TypedDict

import safetensors.torch as _st

from nemo_automodel.components.models.nemotron_decision.packed import (
    READ_LAYOUT,
    READ_LAYOUT_ATTENTION,
    READ_LAYOUT_POSITIONS,
    READ_LAYOUT_SINGLE,
    READ_LAYOUT_SLOT,
    READ_LAYOUT_STATE_END,
)
from nemo_automodel.components.models.nemotron_decision.serving_prompt import (
    DECISION_CONFIG_FILE,
    DECISION_TEMPLATE_FILE,
)

# Base-checkpoint files replaced by the export (weights, their index, caches and receipts of an earlier export).
_NOT_COPIED = ("*.safetensors", "*.safetensors.index.json", ".cache", "merge-receipt.json", "export-receipt.json")
# Base files whose content, with the weights, defines the base identity.
_FINGERPRINTED = ("config.json", DECISION_CONFIG_FILE, DECISION_TEMPLATE_FILE)


def checkpoint_fingerprint(checkpoint_dir: str | Path, *, chunk_size: int = 1 << 24) -> str:
    """SHA-256 over the configuration, the decision contract files and every ``*.safetensors`` shard of a checkpoint.

    Covers ``config.json``, ``decision.json`` and ``decision_template.jinja`` (each when present) and reads every
    weight byte, so a base whose interior weights or decision prompt differ (for example, an ordinary fine-tune of the
    same architecture) gets a different fingerprint.

    Args:
        checkpoint_dir: Local checkpoint directory.
        chunk_size: Bytes read per step.

    Returns:
        Hex digest.

    Raises:
        FileNotFoundError: If the directory has no ``*.safetensors`` shard.
    """
    root = Path(checkpoint_dir)
    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"{root} has no *.safetensors weights")
    digest = hashlib.sha256()
    for name in _FINGERPRINTED:
        path = root / name
        digest.update(f"{name}|".encode() + (path.read_bytes() if path.exists() else b"") + b"\0")
    for shard in shards:
        digest.update(f"{shard.name}|{shard.stat().st_size}".encode())
        with open(shard, "rb") as handle:
            while block := handle.read(chunk_size):
                digest.update(block)
    return digest.hexdigest()


class ReadLayout(TypedDict):
    """Read layout metadata written by a Nemotron Decision checkpoint export."""

    packed_read: bool
    prompt_format: str
    state_end_token: str
    state_end_token_id: int
    state_end: str
    mask_token: str
    mask_token_id: int
    layout: str
    attention: str
    positions: str
    read_slot: str
    single_read: str


def read_layout_block(
    *,
    packed_read: bool,
    prompt_format: str,
    state_end_token: str,
    state_end_token_id: int,
    mask_token: str,
    mask_token_id: int,
) -> ReadLayout:
    """The ``read_layout`` block an export writes into ``config.json`` (the keys of released packed checkpoints).

    Args:
        packed_read: The default read of the exported checkpoint (``True``: packed; ``False``: one question per read).
        prompt_format: ``json`` or ``json-sep``.
        state_end_token: The token that closes the state in ``json-sep`` prompts.
        state_end_token_id: Its vocabulary id.
        mask_token: The mask (read slot) token.
        mask_token_id: Its vocabulary id.

    Returns:
        ``{"packed_read", "prompt_format", "state_end_token", "state_end_token_id", "state_end", "mask_token",
        "mask_token_id", "layout", "attention", "positions", "read_slot", "single_read"}``.
    """
    return {
        "packed_read": bool(packed_read),
        "prompt_format": prompt_format,
        "state_end_token": state_end_token,
        "state_end_token_id": int(state_end_token_id),
        "state_end": READ_LAYOUT_STATE_END,
        "mask_token": mask_token,
        "mask_token_id": int(mask_token_id),
        "layout": READ_LAYOUT,
        "attention": READ_LAYOUT_ATTENTION,
        "positions": READ_LAYOUT_POSITIONS,
        "read_slot": READ_LAYOUT_SLOT,
        "single_read": READ_LAYOUT_SINGLE,
    }


# ``decision_attention_layout`` values the Nemotron Decision serving container reads (config.json or decision.json).
# Packed read: one shared state that attends only to itself.
ATTENTION_LAYOUT_PACKED = "state_sees_no_questions"
# Single read: one state copy per question. ``config.json`` spelling, and the ``decision.json`` spelling of released
# checkpoints for the same read.
ATTENTION_LAYOUT_SINGLE = "state_sees_own_question"
ATTENTION_LAYOUT_SINGLE_DECISION_JSON = "state_sees_paired_question"
_SINGLE_READ_LAYOUTS = (ATTENTION_LAYOUT_SINGLE, ATTENTION_LAYOUT_SINGLE_DECISION_JSON)


def attention_layout(packed_read: bool) -> str:
    """The serving ``decision_attention_layout`` of a default read (``True``: packed; ``False``: single)."""
    return ATTENTION_LAYOUT_PACKED if packed_read else ATTENTION_LAYOUT_SINGLE


def _write_read_layout(output_dir: Path, read_layout: ReadLayout | None) -> None:
    """Record the read layout in the exported ``config.json`` and ``decision.json``.

    ``config.json`` gets ``prompt_format``, ``packed_read``, the ``read_layout`` block and ``decision_attention_layout``.
    Keys of a ``read_layout`` the base already declares (for example a ``reference`` packer file it ships) are kept
    unless the new block sets them.

    The serving container takes its default read from ``decision_attention_layout``, which released checkpoints set in
    ``decision.json`` (single read). When the base ships a ``decision.json``, its ``decision_attention_layout`` is set
    to the exported default read, so a stage trained packed is served packed without a per-request ``read_kwargs``. A
    single-read value the base already has is kept as written.

    ``None`` leaves the copied configuration and ``decision.json`` byte-identical.
    """
    if read_layout is None:
        return
    packed = bool(read_layout["packed_read"])
    path = output_dir / "config.json"
    config = json.loads(path.read_text())
    config["prompt_format"] = read_layout["prompt_format"]
    config["packed_read"] = read_layout["packed_read"]
    config["read_layout"] = {**(config.get("read_layout") or {}), **read_layout}
    config["decision_attention_layout"] = attention_layout(packed)
    path.write_text(json.dumps(config, indent=2) + "\n")

    decision_path = output_dir / DECISION_CONFIG_FILE
    if not decision_path.exists():
        return
    decision = json.loads(decision_path.read_text())
    current = decision.get("decision_attention_layout")
    if packed:
        wanted = ATTENTION_LAYOUT_PACKED
    elif current in _SINGLE_READ_LAYOUTS:
        wanted = current
    else:
        wanted = ATTENTION_LAYOUT_SINGLE_DECISION_JSON
    if current != wanted:
        decision["decision_attention_layout"] = wanted
        decision_path.write_text(json.dumps(decision, indent=2) + "\n")


# Module names to the standard checkpoint names; see ``NemotronForDecision``.
_STANDARD_NAMES = (("encoder.", "model."), ("diffusion_head.", "lm_head."))


def _base_name(name: str, base_names: Container[str]) -> str:
    """Name a trained tensor the way the base checkpoint does: standard names or the module's own."""
    if name in base_names:
        return name
    for module_prefix, standard_prefix in _STANDARD_NAMES:
        if name.startswith(module_prefix):
            return standard_prefix + name.removeprefix(module_prefix)
    return name


def merge_lora_checkpoint(
    base_dir: str | Path, adapter_dir: str | Path, output_dir: str | Path, *, read_layout: ReadLayout | None = None
) -> dict:
    """Merge a PEFT LoRA adapter into the base weights and write a complete checkpoint.

    Args:
        base_dir: Checkpoint the adapter was trained on.
        adapter_dir: Directory with ``adapter_config.json`` and ``adapter_model.safetensors``.
        output_dir: New directory (must not exist).
        read_layout: Optional :func:`read_layout_block` written into the exported ``config.json``; ``None`` copies
            the base configuration unchanged.

    Returns:
        Receipt ``{"base", "adapter", "lora_modules", "r", "alpha", "scale"}`` (also written as ``merge-receipt.json``).

    Raises:
        ValueError: For DoRA/rank-pattern adapters, adapter weights missing from the base, or shape mismatch.
        FileExistsError: If ``output_dir`` exists.
    """
    base_dir, adapter_dir, output_dir = Path(base_dir), Path(adapter_dir), Path(output_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    if cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise ValueError("DoRA / rank_pattern / alpha_pattern adapters are not supported")
    rank, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / math.sqrt(rank) if cfg.get("use_rslora") else alpha / rank
    adapter = _st.load_file(str(adapter_dir / "adapter_model.safetensors"))
    weights: dict = {}
    for shard in sorted(base_dir.glob("*.safetensors")):
        weights.update(_st.load_file(str(shard)))
    merged = 0
    for key, lora_a in adapter.items():
        if not key.endswith(".lora_A.weight"):
            continue
        module = key[: -len(".lora_A.weight")]
        lora_b = adapter[module + ".lora_B.weight"]
        name = _base_name(module.removeprefix("base_model.model.") + ".weight", weights)
        if name not in weights:
            raise ValueError(f"{name} is not in the base checkpoint (adapter trained on a different base?)")
        delta = (lora_b.float() @ lora_a.float()) * scale
        if delta.shape != weights[name].shape:
            raise ValueError(f"{name}: adapter delta {tuple(delta.shape)} != base {tuple(weights[name].shape)}")
        weights[name] = (weights[name].float() + delta).to(weights[name].dtype)
        merged += 1
    if merged == 0:
        raise ValueError("the adapter contains no LoRA weights")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    shutil.copytree(
        base_dir,
        output_dir,
        ignore=shutil.ignore_patterns(*_NOT_COPIED),
    )
    _st.save_file(
        {k: v.contiguous() for k, v in weights.items()},
        str(output_dir / "model.safetensors"),
        metadata={"format": "pt"},
    )
    receipt = {
        "base": str(base_dir),
        "adapter": str(adapter_dir),
        "lora_modules": merged,
        "r": rank,
        "alpha": alpha,
        "scale": scale,
    }
    (output_dir / "merge-receipt.json").write_text(json.dumps(receipt))
    _write_read_layout(output_dir, read_layout)
    return receipt


def export_full_checkpoint(
    base_dir: str | Path, weights_dir: str | Path, output_dir: str | Path, *, read_layout: ReadLayout | None = None
) -> dict:
    """Write a complete checkpoint from consolidated backbone fine-tuning weights, cast to the base dtypes.

    Args:
        base_dir: Checkpoint the run started from (configuration, tokenizer and model code are copied from it).
        weights_dir: Directory of consolidated ``*.safetensors`` weights of the trained model.
        output_dir: New directory (must not exist).
        read_layout: Optional :func:`read_layout_block` written into the exported ``config.json``; ``None`` copies
            the base configuration unchanged.

    Returns:
        Receipt ``{"base", "weights", "tensors"}`` (also written as ``export-receipt.json``).

    Raises:
        ValueError: If the trained tensor names or shapes differ from the base.
        FileExistsError: If ``output_dir`` exists.
    """
    base_dir, weights_dir, output_dir = Path(base_dir), Path(weights_dir), Path(output_dir)
    base: dict = {}
    for shard in sorted(base_dir.glob("*.safetensors")):
        base.update(_st.load_file(str(shard)))
    trained: dict = {}
    for shard in sorted(weights_dir.glob("*.safetensors")):
        trained.update({_base_name(k, base): v for k, v in _st.load_file(str(shard)).items()})
    if set(trained) != set(base):
        missing, extra = sorted(set(base) - set(trained))[:5], sorted(set(trained) - set(base))[:5]
        raise ValueError(f"trained weights do not match the base tensors (missing {missing}, unexpected {extra})")
    for name, tensor in trained.items():
        if tensor.shape != base[name].shape:
            raise ValueError(f"{name}: trained shape {tuple(tensor.shape)} != base {tuple(base[name].shape)}")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    shutil.copytree(
        base_dir,
        output_dir,
        ignore=shutil.ignore_patterns(*_NOT_COPIED),
    )
    _st.save_file(
        {k: v.to(base[k].dtype).contiguous() for k, v in trained.items()},
        str(output_dir / "model.safetensors"),
        metadata={"format": "pt"},
    )
    receipt = {"base": str(base_dir), "weights": str(weights_dir), "tensors": len(trained)}
    (output_dir / "export-receipt.json").write_text(json.dumps(receipt))
    _write_read_layout(output_dir, read_layout)
    return receipt
