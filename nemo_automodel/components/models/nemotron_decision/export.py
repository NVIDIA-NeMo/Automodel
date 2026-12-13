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

"""What makes a saved Nemotron Decision checkpoint complete and servable.

A checkpoint saved from ``NemotronForDecision`` (see ``DecisionCheckpointFiles``) carries the base checkpoint's files
and the read layout of its stage: a backbone fine-tuning stage as the checkpointer saves it, a LoRA stage once
``export_merged_peft_checkpoint`` has merged it into the base weights.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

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

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase, ProcessorMixin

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


def write_read_layout(output_dir: Path, read_layout: ReadLayout | None) -> None:
    """Record the read layout in the ``config.json`` and ``decision.json`` of a checkpoint directory.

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


class DecisionCheckpointFiles:
    """Write the files that make saved weights a complete Nemotron Decision checkpoint.

    The checkpointer's metadata hook (see ``NemotronForDecision``). The base checkpoint's files (configuration,
    tokenizer, model code, ``decision.json`` and ``decision_template.jinja``; no weights) are copied unchanged, then
    the stage's read layout is recorded (see :func:`write_read_layout`).
    """

    def __init__(self, base_dir: Path, read_layout: ReadLayout | None) -> None:
        """Store the source of the files.

        Args:
            base_dir: Checkpoint the model was loaded from.
            read_layout: The read layout of the stage being trained; ``None`` keeps the base's files unchanged.
        """
        self._base_dir = base_dir
        self._read_layout = read_layout

    def validate(
        self, *, tokenizer: PreTrainedTokenizerBase | ProcessorMixin | None, original_model_path: str | None
    ) -> None:
        """Check that the base checkpoint is still there before any rank writes."""
        if not (self._base_dir / "config.json").is_file():
            raise FileNotFoundError(f"{self._base_dir / 'config.json'} is missing")

    def save(
        self,
        *,
        hf_metadata_dir: str,
        tokenizer: PreTrainedTokenizerBase | ProcessorMixin | None,
        original_model_path: str | None,
        v4_compatible: bool,
    ) -> None:
        """Copy the base checkpoint's files into ``hf_metadata_dir`` and record the read layout there."""
        shutil.copytree(
            self._base_dir, hf_metadata_dir, ignore=shutil.ignore_patterns(*_NOT_COPIED), dirs_exist_ok=True
        )
        write_read_layout(Path(hf_metadata_dir), self._read_layout)
