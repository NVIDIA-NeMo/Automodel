# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tokenize MedPix-VQA for the NemoChonk recipes with the checkpoint's own tokenizer, chat format and image rule.

    uv run --with "mistral-common[opencv]>=2.0.0rc1" python examples/vlm_finetune/nemochonk/prepare_medpix.py \
        --tekken <released directory>/tekken.json --out data/nemochonk_medpix

The checkpoint's ``tekken.json`` needs ``mistral-common`` 2.0.0rc1 or later, which is newer than the release
AutoModel installs, so the rows are prepared here once and the recipes read them from disk. The split is
shuffled with a recorded seed first. Each row is one request rendered by ``mistral-common`` in fine-tuning mode:
the image and the question in the user turn, the answer in the assistant turn. The checkpoint always opens a
thinking block after ``[/INST]`` and the answers carry none, so the assistant turn is rendered as
``[/INST][THINK][/THINK]answer</s>``. Only the assistant turn is supervised: the tokens after ``[/INST]`` up to
and including ``</s>``.

The image tokens (one per merged patch, a break token after every row, an end token after the last) and the
pixels come from the image encoder of ``mistral-common``: transparent backgrounds become white, the image is
resized to its token grid and normalized. The resize works on 32-bit floats, so the pixels are stored as it
returns them and no preprocessing is left to training time.

Output:
    ``rows``: ``input_ids`` and ``labels`` of every row (not shifted), ``image`` (index into ``images``) and
    ``_text_tokens`` (the row length, which the packer plans the packs with).
    ``images``: one entry per distinct image: ``pixel_values`` (float32 bytes of [3, height, width]), ``height``
    and ``width`` in pixels. MedPix-VQA asks ten questions about each image.
    ``manifest.json``: seed, row and image counts, tokenizer version, length percentiles, a hash of the first rows.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path

import numpy as np
from datasets import Dataset, load_dataset
from datasets import Image as ImageFeature
from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import AssistantMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from PIL import Image

DATASET = "mmoukouba/MedPix-VQA"
IGNORE_INDEX = -100
# The tokenizer accepts low, high and max; the answers carry no reasoning, so the rows state the lowest.
REASONING_EFFORT = "low"


def main() -> None:
    """Shuffle, tokenize and write the rows, the distinct images and the manifest."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tekken", required=True, help="tekken.json of the released checkpoint")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--split", default="train")
    parser.add_argument("--seed", type=int, default=1234, help="Shuffle seed, applied before tokenizing")
    parser.add_argument("--limit", type=int, default=None, help="Only the first rows after the shuffle")
    arguments = parser.parse_args()

    tokenizer = MistralTokenizer.from_file(arguments.tekken, mode=ValidationMode.finetuning)
    vocabulary = tokenizer.instruct_tokenizer.tokenizer
    end_of_instruction, end_of_turn = vocabulary.get_special_token("[/INST]"), vocabulary.eos_id
    image_token = tokenizer.instruct_tokenizer.image_encoder.image_token

    source = load_dataset(DATASET, split=arguments.split)
    shuffled = source.shuffle(seed=arguments.seed).cast_column("image_id", ImageFeature(decode=False))
    if arguments.limit is not None:
        shuffled = shuffled.select(range(arguments.limit))

    rows: dict[str, list] = {"input_ids": [], "labels": [], "image": [], "_text_tokens": []}
    images: dict[str, list] = {"pixel_values": [], "height": [], "width": []}
    image_index: dict[str, int] = {}
    image_tokens, digest = [], hashlib.sha256()
    for row in shuffled:
        encoded = row["image_id"]["bytes"]
        request = ChatCompletionRequest(
            messages=[
                UserMessage(
                    content=[ImageChunk(image=Image.open(io.BytesIO(encoded))), TextChunk(text=row["question"])]
                ),
                AssistantMessage(content=[ThinkChunk(thinking=""), TextChunk(text=row["answer"])]),
            ],
            reasoning_effort=REASONING_EFFORT,
        )
        tokenized = tokenizer.encode_chat_completion(request)
        tokens, (pixels,) = tokenized.tokens, tokenized.images
        labels, supervised = [], False
        for token in tokens:
            labels.append(token if supervised else IGNORE_INDEX)
            if token == end_of_instruction:
                supervised = True
            elif token == end_of_turn:
                supervised = False
        key = hashlib.sha256(encoded).hexdigest()
        if key not in image_index:
            image_index[key] = len(images["height"])
            pixels = np.ascontiguousarray(pixels, dtype=np.float32)
            images["pixel_values"].append(pixels.tobytes())
            images["height"].append(pixels.shape[1])
            images["width"].append(pixels.shape[2])
        rows["input_ids"].append(tokens)
        rows["labels"].append(labels)
        rows["image"].append(image_index[key])
        rows["_text_tokens"].append(len(tokens))
        image_tokens.append(sum(token == image_token for token in tokens))
        if len(rows["image"]) <= 1000:
            digest.update(np.asarray(tokens, dtype=np.int32).tobytes())

    Dataset.from_dict(rows).save_to_disk(str(arguments.out / "rows"))
    Dataset.from_dict(images).save_to_disk(str(arguments.out / "images"))
    lengths = np.array(rows["_text_tokens"])
    manifest = {
        "dataset": DATASET,
        "split": arguments.split,
        "source_fingerprint": source._fingerprint,
        "source_rows": len(source),
        "shuffle_seed": arguments.seed,
        "rows": len(lengths),
        "distinct_images": len(image_index),
        "reasoning_effort": REASONING_EFFORT,
        "empty_think_block_before_answers": True,
        "mistral_common": importlib.metadata.version("mistral_common"),
        "tekken_sha256": hashlib.sha256(Path(arguments.tekken).read_bytes()).hexdigest(),
        "tokens": int(lengths.sum()),
        "supervised_tokens": int(sum(label != IGNORE_INDEX for labels in rows["labels"] for label in labels)),
        "row_length_percentiles": {str(q): int(np.percentile(lengths, q)) for q in (0, 50, 90, 99, 100)},
        "image_token_percentiles": {str(q): int(np.percentile(image_tokens, q)) for q in (0, 50, 90, 99, 100)},
        "image_pixel_bytes": int(sum(len(pixels) for pixels in images["pixel_values"])),
        "sha256_first_1000_rows": digest.hexdigest(),
        "first_row_pieces": [vocabulary.id_to_piece(token) for token in rows["input_ids"][0]],
    }
    (arguments.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "first_row_pieces"}, indent=1))


if __name__ == "__main__":
    main()
