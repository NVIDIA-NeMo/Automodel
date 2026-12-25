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


"""Prepare one Qwen4 THD row from a single published Pi session, without executing tools."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer

SOURCE = "https://huggingface.co/datasets/thomasmustier/pi-for-excel-sessions/resolve/c56d6623ec2f558737ad804dd9f36163dbd0860d/2026-02-12T10-13-43-426Z_48dd8211-57be-4dde-ab33-e1cefa27d4fb.jsonl"
SOURCE_SHA256 = "06fe7b7cd05dd42fda65bbb7220acc8d6758cef4d0e033b569a632ea9d2f2fb8"
REVISION = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"
LENGTH = 1_048_576
START = 292  # A user turn with supervision on all 32 shards, after filtering.


def messages(path: Path) -> list[dict]:
    """Read the last branch of the pinned Pi session and retain visible turns and tool interactions."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Use the unmodified session at {SOURCE}")
    header, *rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    nodes = {r["id"]: r for r in rows}
    if header["type"] != "session" or len(nodes) != len(rows):
        raise ValueError("Invalid session tree")
    branch = []
    node = rows[-1]["id"]
    while node is not None:
        entry = nodes.pop(node)
        if entry["type"] == "message":
            branch.append(entry["message"])
        node = entry["parentId"]

    # Replay original turns only. Skip summaries, signatures, private thinking and failed requests.
    result = []
    pending = set()
    for msg in reversed(branch):
        role = msg["role"]
        blocks = msg["content"]
        text = "\n".join(b["text"] for b in blocks if b["type"] == "text")
        if role == "assistant":
            if msg.get("stopReason") in ("aborted", "error"):
                continue
            calls = [
                {"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": b["arguments"]}}
                for b in blocks
                if b["type"] == "toolCall"
            ]
            if calls or text:
                pending.update(c["id"] for c in calls)
                result.append({"role": "assistant", "content": text, "tool_calls": calls})
        elif role == "toolResult":
            pending.remove(msg["toolCallId"])
            result.append({"role": "tool", "content": text, "tool_call_id": msg["toolCallId"]})
        elif role == "user":
            result.append({"role": "user", "content": text})
        else:
            raise ValueError("Unexpected role")
    if pending or len(result) != 5346 or result[START]["role"] != "user":
        raise ValueError("Unexpected Pi session layout")
    return result


def main() -> None:
    """Render a continuous window and save one row with next-token assistant labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--output", type=Path, default=Path("pi_single1m"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, subfolder="tokenizer-compat", revision=REVISION, trust_remote_code=False
    )
    # Keep a single consecutive window. The chat template supplies the assistant loss spans.
    encoded = tokenizer.apply_chat_template(
        messages(args.session)[START:],
        tokenize=True,
        enable_thinking=False,
        add_generation_prompt=False,
        return_dict=True,
        return_assistant_tokens_mask=True,
        truncation=False,
        padding=False,
    )
    ids = np.asarray(encoded["input_ids"][:LENGTH], dtype=np.int64)
    mask = np.asarray(encoded["assistant_masks"][:LENGTH], dtype=bool)
    if ids.size != LENGTH or ids.shape != mask.shape or mask[-1]:
        raise ValueError("Expected a full token window ending outside assistant supervision")
    labels = np.full_like(ids, -100)
    labels[:-1] = np.where(mask[1:], ids[1:], -100)
    per_rank = (labels.reshape(32, -1) != -100).sum(axis=1)
    if not per_rank.all():
        raise ValueError("At least one CP shard has no assistant targets")
    data = Dataset.from_dict({"input_ids": [ids], "labels": [labels]})
    data.save_to_disk(str(args.output))
    print(json.dumps(dict(tokens=len(ids), supervised=int(per_rank.sum()), per_rank=per_rank.tolist())))


if __name__ == "__main__":
    main()
