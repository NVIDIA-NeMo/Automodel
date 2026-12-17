# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tokenize Tulu-3 for the NemoChonk recipes with the checkpoint's own tokenizer and chat format.

    uv run --with "mistral-common>=2.0.0rc1" python examples/llm_finetune/nemochonk/prepare_tulu3.py \
        --tekken <released directory>/tekken.json --out data/nemochonk_tulu3 --max-lengths 3072 4096

The checkpoint's ``tekken.json`` needs ``mistral-common`` 2.0.0rc1 or later, which is newer than the release
AutoModel installs, so the rows are tokenized here once and the recipes read them with
``datasets.load_from_disk``. Tulu-3 is grouped by source: the split is shuffled with a recorded seed before
anything else. Each conversation is rendered by ``mistral-common`` in fine-tuning mode. The checkpoint always
opens a thinking block after ``[/INST]`` and Tulu-3 answers carry none, so every assistant turn is rendered as
``[/INST][THINK][/THINK]answer</s>``; without the empty block the answers are out of distribution and the loss
starts several nats higher. Only the assistant turns are supervised: the tokens after every ``[/INST]`` up to
and including the ``</s>`` that closes the turn. One dataset directory ``len<N>`` is written per maximum length
(longer rows are cut), with ``manifest.json`` next to them: seed, row counts, tokenizer version and a hash of the
first rows. The rows are in the next-token layout the recipes read: ``input_ids`` without the last token and
``labels`` without the first.

A row whose first answer starts after the cut keeps no supervised token. Such a row fills a pack alone, so that
pack costs a forward pass and adds nothing to the loss: 806 of the first 32,000 packs of 3,072 tokens, 174 of the
first 8,000 packs of 4,096 tokens, none of the first 200 packs of 131,072 tokens (loader seed 1234).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from mistral_common.protocol.instruct.chunk import TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import AssistantMessage, ChatMessage, SystemMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

DATASET = "allenai/tulu-3-sft-mixture"
IGNORE_INDEX = -100
# The tokenizer accepts low, high and max; the answers carry no reasoning, so the rows state the lowest.
REASONING_EFFORT = "low"
ROLES = {"system": SystemMessage, "user": UserMessage}
_TOKENIZERS: dict[str, MistralTokenizer] = {}


def _tokenizer(tekken: str) -> MistralTokenizer:
    """Load the tokenizer once per worker process."""
    if tekken not in _TOKENIZERS:
        _TOKENIZERS[tekken] = MistralTokenizer.from_file(tekken, mode=ValidationMode.finetuning)
    return _TOKENIZERS[tekken]


def _turn(message: dict[str, str]) -> ChatMessage:
    """Build one turn; an assistant turn opens with an empty thinking block, as the checkpoint always does."""
    if message["role"] == "assistant":
        return AssistantMessage(content=[ThinkChunk(thinking=""), TextChunk(text=message["content"])])
    return ROLES[message["role"]](content=message["content"])


def encode(batch: dict[str, list[list[dict[str, str]]]], tekken: str) -> dict[str, list[list[int]] | list[bool]]:
    """Tokenize a batch of conversations and mark the supervised tokens.

    Args:
        batch: ``messages`` mapped to conversations, each a list of ``{"role", "content"}`` turns.
        tekken: Path of the checkpoint's ``tekken.json``.

    Returns:
        ``input_ids`` and ``labels`` per conversation, with ``labels`` equal to the token on assistant turns and
        -100 elsewhere, and ``ok`` false (with empty rows) for a conversation the chat format rejects.
    """
    tokenizer = _tokenizer(tekken)
    vocabulary = tokenizer.instruct_tokenizer.tokenizer
    end_of_instruction, end_of_turn = vocabulary.get_special_token("[/INST]"), vocabulary.eos_id
    rows: dict[str, list[list[int]] | list[bool]] = {"input_ids": [], "labels": [], "ok": []}
    for messages in batch["messages"]:
        try:
            turns = [_turn(message) for message in messages]
            request = ChatCompletionRequest(messages=turns, reasoning_effort=REASONING_EFFORT)
            tokens = tokenizer.encode_chat_completion(request).tokens
        except Exception:  # noqa: BLE001 - any conversation the validator or the format rejects is counted and left out
            rows["input_ids"].append([]), rows["labels"].append([]), rows["ok"].append(False)
            continue
        labels, supervised = [], False
        for token in tokens:
            labels.append(token if supervised else IGNORE_INDEX)
            if token == end_of_instruction:
                supervised = True
            elif token == end_of_turn:
                supervised = False
        rows["input_ids"].append(tokens), rows["labels"].append(labels), rows["ok"].append(True)
    return rows


def main() -> None:
    """Shuffle, tokenize and write one dataset per maximum length."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tekken", required=True, help="tekken.json of the released checkpoint")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--seed", type=int, default=1234, help="Shuffle seed, applied before tokenizing")
    parser.add_argument("--max-lengths", type=int, nargs="+", default=[4096], help="One dataset per value")
    parser.add_argument("--num-proc", type=int, default=64)
    arguments = parser.parse_args()

    source = load_dataset(DATASET, split="train")
    shuffled = source.shuffle(seed=arguments.seed)
    tokenized = shuffled.map(
        encode,
        batched=True,
        batch_size=256,
        num_proc=arguments.num_proc,
        fn_kwargs={"tekken": arguments.tekken},
        remove_columns=shuffled.column_names,
    )
    kept = tokenized.filter(lambda ok: ok, input_columns="ok", num_proc=arguments.num_proc).remove_columns("ok")
    lengths = np.array([len(row) for row in kept["input_ids"]])
    manifest = {
        "dataset": DATASET,
        "split": "train",
        "source_rows": len(source),
        "shuffle_seed": arguments.seed,
        "rows_kept": len(kept),
        "rows_rejected_by_the_chat_format": len(tokenized) - len(kept),
        "mistral_common": importlib.metadata.version("mistral_common"),
        "tekken_sha256": hashlib.sha256(Path(arguments.tekken).read_bytes()).hexdigest(),
        "tokens": int(lengths.sum()),
        "variants": {},
    }
    for limit in arguments.max_lengths:
        # Next-token layout of the recipes: token i is the input and token i + 1 its label.
        cut = kept.map(
            lambda row, limit=limit: {"input_ids": row["input_ids"][: limit - 1], "labels": row["labels"][1:limit]},
            num_proc=arguments.num_proc,
        )
        cut.save_to_disk(str(arguments.out / f"len{limit}"))
        digest = hashlib.sha256()
        for row in cut.select(range(min(10000, len(cut))))["input_ids"]:
            digest.update(np.asarray(row, dtype=np.int32).tobytes())
        manifest["variants"][str(limit)] = {
            "rows_cut": int((lengths > limit).sum()),
            "tokens": int(np.minimum(lengths, limit).sum()),
            "sha256_first_10000_rows": digest.hexdigest(),
        }
    (arguments.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
