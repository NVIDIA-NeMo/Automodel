# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import random
import re
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, TypeAlias

import torch
import torch.utils.data
from datasets import Dataset, load_dataset
from datasets import Image as HfImage
from PIL import Image
from transformers import ProcessorMixin

from nemo_automodel.components.datasets.llm.formatting_utils import GENERATION_REGEX
from nemo_automodel.components.datasets.vlm.conversation import (
    ConversationMessage,
    ConversationSample,
    MediaValue,
    has_loss_flags,
    validate_loss_flags,
)
from nemo_automodel.components.datasets.vlm.utils import (
    _build_video_metadata,
    _lmdb_env_cache,
    _preload_media,
    json2token,
)

if TYPE_CHECKING:
    from nemo_automodel.components.datasets.vlm.neat_packing_vlm import SavedTokenCounts

logger = logging.getLogger(__name__)

# One parsed line of a dataset's JSONL file.
_JsonValue: TypeAlias = str | int | float | bool | None | list["_JsonValue"] | dict[str, "_JsonValue"]
_JsonRecord: TypeAlias = dict[str, _JsonValue]


_recorded_size_mismatch_reported = False


def _report_recorded_size_mismatch(idx: int, conversation: Sequence[dict]) -> None:
    """Warn, once per process, when a loaded image differs from the size its record states.

    Image records may state ``height`` and ``width`` so that packing plans without
    opening the image. A wrong size mis-fills the packs that hold the sample.

    Args:
        idx: Dataset index of the sample, for the message.
        conversation: The sample's messages after its images were loaded as PIL images.
    """
    global _recorded_size_mismatch_reported
    if _recorded_size_mismatch_reported:
        return
    for message in conversation:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "image":
                continue
            image, height, width = item.get("image"), item.get("height"), item.get("width")
            if not (isinstance(image, Image.Image) and type(height) is int and type(width) is int):
                continue
            if image.size != (width, height):
                _recorded_size_mismatch_reported = True
                logger.warning(
                    "Sample %d: an image is %dx%d (width x height) but its record states %dx%d. Packing "
                    "plans from recorded sizes, so packs holding such samples are mis-filled. "
                    "Later mismatches in this process are not reported.",
                    idx,
                    *image.size,
                    width,
                    height,
                )
                return


def _replacement_rng(idx: int) -> random.Random:
    """Per-sample RNG for picking a substitute when sample ``idx`` is unusable.

    Seeded from the ORIGINAL sample index only, so every rank (and every
    dp/cp world size) that materializes sample ``idx`` substitutes the same
    replacement. Drawing from the process-global ``random`` instead made the
    substitute rank-dependent: ranks whose global RNG stream had advanced
    differently (e.g. the per-node dataset-building rank) picked a different
    document, so context-parallel ranks in one CP group ended up with
    different packs / ``cu_seqlens`` for the same microbatch -- corrupting the
    ring-attention gradient accumulation (inf/nan or silently wrong dk/dv).
    """
    return random.Random(0x9E3779B9 + 2654435761 * int(idx))


@dataclass
class RdrDatasetConfig:
    """Construction-time configuration for the RDR dataset."""

    path_or_dataset: str = "quintend/rdr-items"
    """HuggingFace dataset id or local path for the RDR dataset."""
    split: str = "train"
    """Dataset split to load (e.g. ``"train"``, ``"test"``)."""

    def build(self) -> list[ConversationSample]:
        """Build the RDR dataset from this config."""
        return make_rdr_dataset(path_or_dataset=self.path_or_dataset, split=self.split)


def make_rdr_dataset(path_or_dataset="quintend/rdr-items", split="train", **kwargs):
    """Load and preprocess the RDR dataset for image-to-text fine-tuning.

    Args:
        path_or_dataset (str): Path or identifier for the RDR dataset.
        split (str): Dataset split to load.
        **kwargs: Additional arguments.

    Returns:
        Dataset: The processed dataset.
    """
    dataset = load_dataset(path_or_dataset, split=split)

    def format(example):
        return {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": example["image"]},
                        {"type": "text", "text": "Describe this image."},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": example["text"]}],
                },
            ],
        }

    return [format(example) for example in dataset]
    # return dataset.map(format, batched=False)


@dataclass
class CordV2DatasetConfig:
    """Construction-time configuration for the CORD-V2 dataset."""

    path_or_dataset: str = "naver-clova-ix/cord-v2"
    """HuggingFace dataset id or local path for the CORD-V2 dataset."""
    split: str = "train"
    """Dataset split to load (e.g. ``"train"``, ``"test"``)."""
    limit_dataset_samples: int | None = None
    """Optional maximum number of samples to load."""

    def build(self) -> list[ConversationSample]:
        """Build the CORD-V2 dataset from this config."""
        return make_cord_v2_dataset(
            path_or_dataset=self.path_or_dataset,
            split=self.split,
            limit_dataset_samples=self.limit_dataset_samples,
        )


def make_cord_v2_dataset(
    path_or_dataset="naver-clova-ix/cord-v2",
    split="train",
    limit_dataset_samples: int | None = None,
    **kwargs,
):
    """Load and preprocess the CORD-V2 dataset for image-to-text fine-tuning."""
    if limit_dataset_samples is not None:
        split = f"{split}[:{limit_dataset_samples}]"
    dataset = load_dataset(path_or_dataset, split=split)

    def format(example):
        ground_truth = json.loads(example["ground_truth"])
        if "gt_parses" in ground_truth:  # when multiple ground truths are available, e.g., docvqa
            assert isinstance(ground_truth["gt_parses"], list)
            gt_jsons = ground_truth["gt_parses"]
        else:
            assert "gt_parse" in ground_truth and isinstance(
                ground_truth["gt_parse"],
                dict,
            )
            gt_jsons = [ground_truth["gt_parse"]]

        text = random.choice(
            [json2token(gt_json, sort_json_key=True) for gt_json in gt_jsons],
        )

        return {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": example["image"]},
                        {"type": "text", "text": "Describe this image."},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": text}]},
            ],
        }

    return [format(example) for example in dataset]
    # return dataset.map(format, batched=False, num_proc=8,remove_columns=["ground_truth"])


@dataclass
class MedPixDatasetConfig:
    """Construction-time configuration for the MedPix dataset."""

    path_or_dataset: str = "medpix-dataset/medpix-dataset"
    """HuggingFace dataset id or local path for MedPix."""
    split: str = "train"
    """Dataset split to load."""
    revision: str | None = None
    """Optional HuggingFace dataset revision."""
    seed: int | None = None
    """Optional shuffle seed applied before packing; None preserves source order."""

    def build(self) -> Dataset:
        """Build the lazily decoded MedPix dataset."""
        return make_medpix_dataset(
            path_or_dataset=self.path_or_dataset, split=self.split, revision=self.revision, seed=self.seed
        )


def make_medpix_dataset(
    path_or_dataset: str = "medpix-dataset/medpix-dataset",
    split: str = "train",
    *,
    revision: str | None = None,
    seed: int | None = None,
    **kwargs,
) -> Dataset:
    """Load and preprocess the MedPix dataset for image-to-text fine-tuning.

    Formatting is deferred to ``__getitem__`` via ``with_transform`` so the
    dataset stays Arrow-backed (no Python-side copy of every image). Images are
    loaded undecoded (``Image(decode=False)``) and wrapped as lazy ``PIL``
    handles (``Image.open`` reads only the header); the actual pixel decode then
    happens on demand in the DataLoader workers, rather than eagerly decoding the
    whole split up front.
    """
    dataset = load_dataset(path_or_dataset, split=split, revision=revision)
    if seed is not None:
        dataset = dataset.shuffle(seed=seed)
    if "image_id" in getattr(dataset, "features", {}):
        dataset = dataset.cast_column("image_id", HfImage(decode=False))

    def lazy_image(value):
        # ``Image(decode=False)`` yields a ``{"bytes": ..., "path": ...}`` dict.
        if isinstance(value, dict):
            if value.get("bytes") is not None:
                return Image.open(io.BytesIO(value["bytes"]))
            if value.get("path"):
                return value["path"]
        return value

    def transform(batch):
        return {
            "conversation": [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": lazy_image(image)},
                            {"type": "text", "text": question},
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": answer}]},
                ]
                for image, question, answer in zip(batch["image_id"], batch["question"], batch["answer"])
            ]
        }

    return dataset.with_transform(transform)


@dataclass
class LlavaOnevisionDatasetConfig:
    """Construction-time configuration for the LLaVA-OneVision dataset."""

    path_or_dataset: str = "liuhaotian/LLaVA-Instruct-150K"
    """HuggingFace dataset id or local path."""
    split: str = "train"
    """Dataset split to load."""

    def build(self) -> list[ConversationSample]:
        """Build the LLaVA-OneVision conversation dataset."""
        return make_llava_onevision_dataset(path_or_dataset=self.path_or_dataset, split=self.split)


def make_llava_onevision_dataset(
    path_or_dataset="liuhaotian/LLaVA-Instruct-150K",
    split="train",
    **kwargs,
):
    """Load and preprocess the LLaVA-Instruct-150K dataset for LLaVA-OneVision-1.5.

    This function loads conversation-format data with images and returns it in
    the standard NeMo VLM format expected by the collate function.

    Args:
        path_or_dataset: Path to the dataset on HuggingFace Hub or local path.
        split: Dataset split to load (e.g., "train", "train[:1000]").
        **kwargs: Additional arguments passed to load_dataset.

    Returns:
        List of dicts with "conversation" and "image" keys.
    """
    dataset = load_dataset(path_or_dataset, split=split)

    def format(example):
        conversations = example.get("conversations", [])
        image = example.get("image", None)

        # Convert conversations to NeMo VLM format
        nemo_conversation = []
        for turn in conversations:
            role = turn.get("from", "")
            content = turn.get("value", "")

            # Map role names
            if role == "human":
                role = "user"
            elif role == "gpt":
                role = "assistant"

            # Parse content for image placeholders
            content_items = []
            if "<image>" in content:
                content_items.append({"type": "image", "image": image})
                content = content.replace("<image>", "").strip()

            if content:
                content_items.append({"type": "text", "text": content})

            nemo_conversation.append({"role": role, "content": content_items})

        return {
            "conversation": nemo_conversation,
            "image": image,
        }

    return [format(example) for example in dataset]


@dataclass
class Tulu3MagicoderTextMixDatasetConfig:
    """Construction-time configuration for the Tulu-3/Magicoder text mixture."""

    tulu_split: str = "train"
    """Split expression for the Tulu-3 source."""
    magicoder_split: str = "train"
    """Split expression for the Magicoder source."""
    seed: int = 42
    """Sampling seed for interleaving the two sources."""
    max_turns: int = 16
    """Maximum number of turns retained from a Tulu-3 conversation."""
    limit_total: int | None = None
    """Optional cap on the merged row count."""

    def build(self) -> list[ConversationSample]:
        """Build the text-only Tulu-3/Magicoder mixture."""
        return make_tulu3_magicoder_text_mix_dataset(
            tulu_split=self.tulu_split,
            magicoder_split=self.magicoder_split,
            seed=self.seed,
            max_turns=self.max_turns,
            limit_total=self.limit_total,
        )


def make_tulu3_magicoder_text_mix_dataset(
    tulu_split: str = "train",
    magicoder_split: str = "train",
    seed: int = 42,
    max_turns: int = 16,
    limit_total: int | None = None,
    **kwargs,
) -> list:
    """Build a text-only 80/20 mix of Tulu-3-SFT-mixture and Magicoder-OSS-Instruct-75K.

    Both datasets are converted into the NeMo VLM ``{"conversation": [...]}`` shape
    consumed by :func:`nemo_automodel.components.datasets.vlm.collate_fns.default_collate_fn`.
    Because ``default_collate_fn`` is image-aware only when a conversation turn
    contains an ``{"type": "image", ...}`` entry, returning text-only conversations
    here yields batches with no ``pixel_values`` / vision tensors -- which is what
    the Gemma 4 base+drafter composite expects for text-only training.

    Sources:
        - ``allenai/tulu-3-sft-mixture`` (multi-turn, ``messages`` field of
          ``{"role", "content"}`` dicts).
        - ``ise-uiuc/Magicoder-OSS-Instruct-75K`` (2-turn, ``problem`` and
          ``solution`` fields).

    Mixing uses ``datasets.interleave_datasets`` with probabilities ``[0.8, 0.2]``
    and ``stopping_strategy="all_exhausted"`` so both datasets are sampled until
    every example has been drawn at least once.

    Args:
        tulu_split: HF split expression for the Tulu-3 source (e.g. ``"train"``
            or ``"train[:50000]"``).
        magicoder_split: HF split expression for the Magicoder source.
        seed: Seed forwarded to ``interleave_datasets`` for reproducibility.
        max_turns: Drop Tulu-3 conversations with more than this many turns to
            keep memory bounded. Magicoder samples are always 2 turns.
        limit_total: If set, cap the merged dataset to this many rows.
        **kwargs: Additional arguments forwarded to ``load_dataset`` for both
            sources.

    Returns:
        List of ``{"conversation": [...]}`` dicts. Each conversation is a list of
        ``{"role": "user"|"assistant"|"system", "content": [{"type": "text", "text": ...}]}``
        turns with no ``image`` field anywhere in the structure.
    """
    from datasets import interleave_datasets

    tulu = load_dataset("allenai/tulu-3-sft-mixture", split=tulu_split, **kwargs)
    magicoder = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split=magicoder_split, **kwargs)

    valid_roles = {"system", "user", "assistant"}

    def _tulu_to_conversation(example):
        messages = example.get("messages") or []
        if not messages or len(messages) > max_turns:
            return None
        conversation = []
        for turn in messages:
            role = turn.get("role", "")
            text = turn.get("content", "") or ""
            if role not in valid_roles or not text.strip():
                continue
            conversation.append(
                {
                    "role": role,
                    "content": [{"type": "text", "text": text}],
                }
            )
        if len(conversation) < 2:
            return None
        # The chat template needs at least one assistant turn for labels.
        if not any(t["role"] == "assistant" for t in conversation):
            return None
        return {"conversation": conversation}

    def _magicoder_to_conversation(example):
        problem = (example.get("problem") or "").strip()
        solution = (example.get("solution") or "").strip()
        if not problem or not solution:
            return None
        return {
            "conversation": [
                {"role": "user", "content": [{"type": "text", "text": problem}]},
                {"role": "assistant", "content": [{"type": "text", "text": solution}]},
            ],
        }

    # Project both datasets to a single shared column ("conversation") via
    # ``datasets.Dataset.map`` so ``interleave_datasets`` can concatenate them.
    # Rows that fail conversion (too long, missing fields) are emitted with an
    # empty conversation and then filtered out before materialization.
    def _tulu_map(example):
        out = _tulu_to_conversation(example)
        return {"conversation": out["conversation"] if out is not None else []}

    def _magicoder_map(example):
        out = _magicoder_to_conversation(example)
        return {"conversation": out["conversation"] if out is not None else []}

    tulu = tulu.map(_tulu_map, remove_columns=tulu.column_names)
    magicoder = magicoder.map(_magicoder_map, remove_columns=magicoder.column_names)
    tulu = tulu.filter(lambda ex: len(ex["conversation"]) >= 2)
    magicoder = magicoder.filter(lambda ex: len(ex["conversation"]) >= 2)

    mixed = interleave_datasets(
        [tulu, magicoder],
        probabilities=[0.8, 0.2],
        stopping_strategy="all_exhausted",
        seed=seed,
    )

    out = []
    for ex in mixed:
        out.append({"conversation": ex["conversation"]})
        if limit_total is not None and len(out) >= limit_total:
            break
    return out


def make_tulu3_dataset(
    path_or_dataset: str = "allenai/tulu-3-sft-mixture",
    split: str = "train",
    **kwargs,
):
    """Load ``allenai/tulu-3-sft-mixture`` directly from the HF Hub as text-only conversations.

    This avoids the meta-JSON + JSONL data-prep step required by
    :func:`make_meta_dataset`: point the recipe's ``dataset._target_`` at this
    function and the Tulu-3 split is pulled straight from the Hub. Each row's
    ``messages`` field is converted with the same helper the meta-JSON path uses
    (:func:`_convert_sharegpt_to_conversation`), so the resulting data composition is
    **identical** to dumping the split to JSONL and loading it via
    :func:`make_meta_dataset`: no turn cap, ``system`` turns preserved, every row kept
    in the original split order. Conversations are text-only (no ``image`` entries),
    so batches carry no ``pixel_values`` / vision tensors.

    The returned dataset stays Arrow-backed (``map``) so the full ~939k-row split is
    not copied into a Python list.

    Args:
        path_or_dataset: HF Hub id (or local path) of the Tulu-3 SFT mixture.
        split: HF split expression (e.g. ``"train"`` or ``"train[:50000]"``).
        **kwargs: Ignored. Accepted so recipe-level dataset keys (e.g. ``truncate``)
            that are forwarded to the dataset target do not raise.

    Returns:
        datasets.Dataset: Rows with a single ``conversation`` column, each a list of
        ``{"role": "user"|"assistant", "content": [{"type": "text", "text": ...}]}`` turns.
    """
    dataset = load_dataset(path_or_dataset, split=split)
    return dataset.map(_convert_sharegpt_to_conversation, remove_columns=dataset.column_names)


# User-turn template shared by the text-to-SQL datasets: the database schema followed by the question.
TEXT_TO_SQL_PROMPT = "Given the SQL schema:\n{context}\n\nWrite the SQL query that answers this question: {question}"


def _load_hf_or_local(path_or_dataset: str, split: str, **kwargs):
    """``load_dataset`` for an HF Hub id or a local ``.json``/``.jsonl``/``.parquet`` file."""
    suffix = os.path.splitext(str(path_or_dataset))[1].lower()
    if suffix in (".json", ".jsonl", ".parquet"):
        builder = "parquet" if suffix == ".parquet" else "json"
        return load_dataset(builder, data_files=str(path_or_dataset), split=split, **kwargs)
    return load_dataset(path_or_dataset, split=split, **kwargs)


def spider_schema_to_ddl(schema_row: dict) -> str:
    """Render one ``richardr1126/spider-schema`` row as ``CREATE TABLE`` statements.

    The schema dataset lists every database as ``table : col (type) , col (type) | table : ...`` plus
    ``Primary Keys`` (``table : col | ...``) and ``Foreign Keys`` (``t1 : c1 equals t2 : c2 | ...``).
    Column and table names are emitted with spaces replaced by underscores, which is how the Spider
    SQL queries reference them.
    """

    def ident(name: str) -> str:
        return name.strip().replace(" ", "_")

    pks: dict[str, list[str]] = {}
    for part in filter(None, (p.strip() for p in (schema_row.get("Primary Keys") or "").split("|"))):
        table, _, col = part.partition(":")
        pks.setdefault(ident(table), []).append(ident(col))
    fks: dict[str, list[str]] = {}
    for part in filter(None, (p.strip() for p in (schema_row.get("Foreign Keys") or "").split("|"))):
        left, _, right = part.partition(" equals ")
        t1, _, c1 = left.partition(":")
        t2, _, c2 = right.partition(":")
        fks.setdefault(ident(t1), []).append(f"FOREIGN KEY ({ident(c1)}) REFERENCES {ident(t2)}({ident(c2)})")
    statements = []
    for table_block in filter(None, (t.strip() for t in schema_row["Schema (values (type))"].split("|"))):
        table, _, cols = table_block.partition(":")
        table = ident(table)
        columns = []
        for col in filter(None, (c.strip() for c in cols.split(","))):
            name, _, col_type = col.rpartition(" (")
            columns.append(f"{ident(name)} {col_type.rstrip(')').strip().upper()}")
        if table in pks:
            columns.append(f"PRIMARY KEY ({', '.join(pks[table])})")
        columns.extend(fks.get(table, []))
        statements.append(f"CREATE TABLE {table} ({', '.join(columns)})")
    return "\n".join(statements)


def make_spider_dataset(
    path_or_dataset: str = "xlangai/spider",
    split: str = "train",
    schema_dataset: str = "richardr1126/spider-schema",
    limit_dataset_samples: int | None = None,
    **kwargs,
):
    """Load Spider (``xlangai/spider``) as text-only conversations for cross-domain text-to-SQL.

    Spider rows carry only ``db_id`` / ``question`` / ``query``; the database schemas come from
    ``richardr1126/spider-schema`` and are rendered as ``CREATE TABLE`` statements with
    :func:`spider_schema_to_ddl`. The user turn presents the full schema of the row's database and the
    question with :data:`TEXT_TO_SQL_PROMPT`; the assistant turn is the gold SQL query with its
    whitespace collapsed to single spaces. Spider's ``validation`` split uses 20 databases that never
    appear in ``train``, so it measures generalization to unseen schemas.

    Args:
        path_or_dataset: HF Hub id of the Spider split files, or a local ``.parquet``/``.json`` file.
        split: ``"train"`` (7,000 rows, 140 databases) or ``"validation"`` (1,034 rows, 20 databases),
            optionally sliced (``"validation[:20]"``).
        schema_dataset: HF Hub id, or local ``.json`` file, of the per-database schema table.
        limit_dataset_samples: Optional cap on the number of samples (applied as a split slice).
        **kwargs: Ignored. Accepted so recipe-level dataset keys forwarded to the dataset target do
            not raise.

    Returns:
        datasets.Dataset: Rows with a single ``conversation`` column of text-only user/assistant turns.
    """
    if limit_dataset_samples is not None:
        split = f"{split}[:{limit_dataset_samples}]"
    dataset = _load_hf_or_local(path_or_dataset, split)
    schemas = {row["db_id"]: spider_schema_to_ddl(row) for row in _load_hf_or_local(schema_dataset, "train")}

    def format(example):
        prompt = TEXT_TO_SQL_PROMPT.format(context=schemas[example["db_id"]], question=example["question"].strip())
        answer = re.sub(r"\s+", " ", example["query"]).strip()
        return {
            "conversation": [
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ],
        }

    return dataset.map(format, remove_columns=dataset.column_names)


@dataclass
class UnimmChatDatasetConfig:
    """Construction-time configuration for the UniMM-Chat dataset."""

    path_or_dataset: str = "Yirany/UniMM-Chat"
    """HuggingFace dataset id or local path for the UniMM-Chat dataset."""
    split: str = "train"
    """Dataset split to load (e.g. ``"train"``, ``"test"``)."""

    def build(self) -> list[ConversationSample]:
        """Build the UniMM-Chat dataset from this config."""
        return make_unimm_chat_dataset(path_or_dataset=self.path_or_dataset, split=self.split)


def make_unimm_chat_dataset(path_or_dataset="Yirany/UniMM-Chat", split="train", **kwargs):
    """Load and preprocess the UniMM-Chat dataset for image-to-text fine-tuning."""
    dataset = load_dataset(path_or_dataset, split=split)
    image_placeholder_pattern = re.compile(r"<image\s*>", re.IGNORECASE)

    def convert_user_message(value, image):
        """Convert a human message with optional image placeholders into multimodal content."""
        segments = image_placeholder_pattern.split(value)
        placeholders = len(image_placeholder_pattern.findall(value))
        content = []

        for idx, segment in enumerate(segments):
            text = segment.strip()
            if text:
                content.append({"type": "text", "text": text})
            if idx < placeholders:
                content.append({"type": "image", "image": image})

        if not content:
            content.append({"type": "image", "image": image})

        return content

    def format(example):
        conversation = []
        image = example["image"]

        for turn in json.loads(example["conversation"]):
            speaker = turn.get("from")
            value = turn.get("value", "")

            if speaker == "human":
                content = convert_user_message(value, image)
                conversation.append({"role": "user", "content": content})
            elif speaker == "gpt":
                conversation.append(
                    {"role": "assistant", "content": [{"type": "text", "text": value.strip()}]},
                )
            else:
                # Skip unrecognized roles to keep dataset consistent
                continue

        return {"conversation": conversation}

    return [format(example) for example in dataset]


SHOPIFY_PRODUCT_CATALOGUE_PROMPT = "What product category does this item belong to?"


@dataclass
class ShopifyProductCatalogueDatasetConfig:
    """Construction-time configuration for the Shopify product-catalogue dataset."""

    path_or_dataset: str = "Shopify/product-catalogue"
    """HuggingFace dataset id or local path for the Shopify product catalogue."""
    split: str = "train"
    """Dataset split to load (e.g. ``"train"``, ``"test"``)."""
    limit_dataset_samples: int | None = None
    """Optional maximum number of samples to load."""

    def build(self) -> Dataset:
        """Build the Shopify product-catalogue dataset from this config."""
        return make_shopify_product_catalogue_dataset(
            path_or_dataset=self.path_or_dataset,
            split=self.split,
            limit_dataset_samples=self.limit_dataset_samples,
        )


def make_shopify_product_catalogue_dataset(
    path_or_dataset="Shopify/product-catalogue",
    split="train",
    limit_dataset_samples: int | None = None,
    **kwargs,
) -> Dataset:
    """Load the Shopify product-catalogue dataset for image-to-text fine-tuning.

    The task is product image -> taxonomy category, supervised on the dataset's
    ``ground_truth_category`` field.

    Formatting is deferred to ``__getitem__`` via ``with_transform`` so the
    dataset stays Arrow-backed, as in :func:`make_medpix_dataset`. The train
    split holds 38,631 product photos; materialising formatted rows measured
    ~8.1 GB per 1,500 rows (~209 GB for the full split) because each retained
    row pins its decoded image. Images are loaded undecoded
    (``Image(decode=False)``) and wrapped as lazy ``PIL`` handles, so the pixel
    decode happens in the DataLoader workers.

    Note:
        Product photos are full resolution (up to 2084x2084). Bound the visual
        token count through the processor (e.g. Qwen2.5-VL's ``max_pixels``) or
        via ``max_length`` on the collate function.

    Args:
        path_or_dataset: HuggingFace dataset id or local path.
        split: Dataset split to load.
        limit_dataset_samples: Optional maximum number of samples to load.
        **kwargs: Unused; accepted for parity with the other dataset builders.

    Returns:
        Dataset: Arrow-backed dataset yielding ``{"conversation": [...]}`` rows.
    """
    dataset = load_dataset(path_or_dataset, split=split)
    if limit_dataset_samples is not None:
        dataset = dataset.select(range(min(limit_dataset_samples, len(dataset))))
    if "product_image" in getattr(dataset, "features", {}):
        dataset = dataset.cast_column("product_image", HfImage(decode=False))

    def lazy_image(value):
        # ``Image(decode=False)`` yields a ``{"bytes": ..., "path": ...}`` dict.
        if isinstance(value, dict):
            if value.get("bytes") is not None:
                return Image.open(io.BytesIO(value["bytes"]))
            if value.get("path"):
                return value["path"]
        return value

    def transform(batch):
        return {
            "conversation": [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": lazy_image(image)},
                            {"type": "text", "text": SHOPIFY_PRODUCT_CATALOGUE_PROMPT},
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": category}]},
                ]
                for image, category in zip(batch["product_image"], batch["ground_truth_category"])
            ]
        }

    return dataset.with_transform(transform)


def convert_sharegpt_to_conversation(
    example,
    columns=None,
    tags=None,
    media_dir=None,
):
    """Convert a single sharegpt-format example to Automodel conversation format.

    Args:
        example (dict): A single data example in sharegpt format.
        columns (dict): Column name mapping with keys 'messages', 'images', 'videos'.
        tags (dict): Tag mapping with keys 'role_tag', 'content_tag', 'user_tag', 'assistant_tag',
            'system_tag'.
        media_dir (str | None): Directory prefix for resolving relative media paths.

    Returns:
        dict: Example in Automodel conversation format.
    """
    columns = columns or {}
    tags = tags or {}

    messages_col = columns.get("messages", "messages")
    images_col = columns.get("images", "images")
    videos_col = columns.get("videos", "videos")

    role_tag = tags.get("role_tag", "role")
    content_tag = tags.get("content_tag", "content")
    user_tag = tags.get("user_tag", "user")
    assistant_tag = tags.get("assistant_tag", "assistant")
    system_tag = tags.get("system_tag", "system")

    messages = example.get(messages_col, [])
    images = list(example.get(images_col, []) or [])
    videos = list(example.get(videos_col, []) or [])

    image_idx = 0
    video_idx = 0
    conversation = []

    for msg in messages:
        role_value = msg.get(role_tag, "")
        content_text = msg.get(content_tag, "")

        if role_value == user_tag:
            role = "user"
        elif role_value == assistant_tag:
            role = "assistant"
        elif role_value == system_tag:
            role = "system"
        else:
            continue

        # Media placeholders are only meaningful in user turns; system and
        # assistant turns are emitted as plain text.
        if role in ("assistant", "system"):
            conversation.append(
                {
                    "role": role,
                    "content": [{"type": "text", "text": content_text}],
                }
            )
            continue

        # Parse user content: split on <image> and <video> placeholders
        content_parts = []
        pattern = re.compile(r"(<image>|<video>)", re.IGNORECASE)
        segments = pattern.split(content_text)

        for segment in segments:
            if segment.lower() == "<image>":
                if image_idx < len(images):
                    img_entry = images[image_idx]
                    # Handle dict-style image entries: {"path": "...", ...extra}
                    if isinstance(img_entry, dict):
                        img_path = img_entry["path"]
                        img_extra = {k: v for k, v in img_entry.items() if k != "path"}
                    else:
                        img_path = img_entry
                        img_extra = {}
                    if media_dir and not os.path.isabs(img_path):
                        img_path = os.path.join(media_dir, img_path)
                    # LMDB paths (e.g. "/data/db.lmdb::key") are kept as
                    # strings here; actual decoding is deferred to
                    # _preload_media() in __getitem__.
                    content_parts.append({"type": "image", "image": img_path, **img_extra})
                    image_idx += 1
            elif segment.lower() == "<video>":
                if video_idx < len(videos):
                    vid_entry = videos[video_idx]
                    # Handle dict-style video entries: {"path": "...", "frame_indices": [...], ...}
                    if isinstance(vid_entry, dict):
                        vid_path = vid_entry["path"]
                        vid_extra = {k: v for k, v in vid_entry.items() if k != "path"}
                    else:
                        vid_path = vid_entry
                        vid_extra = {}
                    if media_dir and not os.path.isabs(vid_path):
                        vid_path = os.path.join(media_dir, vid_path)
                    content_parts.append({"type": "video", "video": vid_path, **vid_extra})
                    video_idx += 1
            else:
                text = segment.strip()
                if text:
                    content_parts.append({"type": "text", "text": text})

        if not content_parts:
            content_parts.append({"type": "text", "text": ""})

        conversation.append({"role": "user", "content": content_parts})

    result = {"conversation": conversation}

    # Pass through metadata for downstream use
    if "mm_inputs_meta" in example:
        result["mm_inputs_meta"] = example["mm_inputs_meta"]
    if "_text_tokens" in example:
        result["_text_tokens"] = example["_text_tokens"]

    return result


# The parser was private, but it is also the contract the ViSpec regeneration
# script checks its output against (it verifies the prompt it writes rebuilds the
# prompt it generated under). A caller outside this module needs a name that is
# not declared unstable, so the public spelling above is canonical and this alias
# keeps the existing in-module callers and their tests unchanged.
_convert_sharegpt_to_conversation = convert_sharegpt_to_conversation


def _convert_conversation_record(
    example: ConversationSample, media_dir: str | None = None, source: str = ""
) -> ConversationSample:
    """Take a record already in Automodel conversation format, resolving its media paths.

    The record's ``conversation`` is a list of messages, each with a ``role`` and
    ``content``: a string or a list of typed items such as ``{"type": "text", "text": ...}``,
    ``{"type": "image", "image": path, **extra}`` and ``{"type": "video", "video": path, **extra}``.
    Messages and items are kept as written: text is not split on ``<image>`` placeholders
    or stripped, and other message keys, such as ``reasoning_content``, are kept.

    Args:
        example: One record with a ``conversation`` list.
        media_dir: Directory prefix for relative image and video paths.
        source: Dataset name for error messages.

    Returns:
        ``{"conversation": [...]}`` plus the record's ``mm_inputs_meta``, ``_text_tokens``
        and ``chat_template_kwargs`` when present; the input record is not modified.

    Raises:
        ValueError: The conversation is not a non-empty list of messages with a role and
            content, its ``train_on_message`` flags are inconsistent, or
            ``chat_template_kwargs`` is not an object.
    """
    messages = example["conversation"]
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"Dataset '{source}': a record's 'conversation' must be a non-empty list of messages")
    conversation: list[ConversationMessage] = []
    for message in messages:
        if not isinstance(message, dict) or "role" not in message or "content" not in message:
            raise ValueError(
                f"Dataset '{source}': conversation messages need 'role' and 'content' "
                "(records in another format belong in 'messages' with ShareGPT columns)"
            )
        content = message["content"]
        if isinstance(content, list):
            items: list[dict[str, MediaValue]] = []
            for item in content:
                media_key = item.get("type") if isinstance(item, dict) else None
                path = item.get(media_key) if media_key in ("image", "video") else None
                if isinstance(path, str) and media_dir and not os.path.isabs(path):
                    item = {**item, media_key: os.path.join(media_dir, path)}
                items.append(item)
            message = {**message, "content": items}
        conversation.append(message)
    try:
        validate_loss_flags(conversation)
    except ValueError as error:
        raise ValueError(f"Dataset '{source}': {error}") from error
    result = ConversationSample(conversation=conversation)
    if "mm_inputs_meta" in example:
        result["mm_inputs_meta"] = example["mm_inputs_meta"]
    if "_text_tokens" in example:
        result["_text_tokens"] = example["_text_tokens"]
    if "chat_template_kwargs" in example:
        options = example["chat_template_kwargs"]
        if not isinstance(options, dict):
            raise ValueError(f"Dataset '{source}': a record's 'chat_template_kwargs' must be an object")
        result["chat_template_kwargs"] = options
    return result


# Message fields an OpenAI chat record keeps; metadata and other fields are not rendered.
_OPENAI_MESSAGE_KEYS = ("reasoning_content", "name", "tool_call_id", "train_on_message")


def _openai_text(content: MediaValue) -> str:
    """Return an OpenAI message's text content as one string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or not all(
        isinstance(part, dict) and part.get("type") in ("text", "input_text") and isinstance(part.get("text"), str)
        for part in content
    ):
        raise ValueError("content must be text; store records with images as 'conversation' records")
    return "".join(part["text"] for part in content)


def _openai_tool_call(call: MediaValue) -> dict[str, MediaValue]:
    """Return a tool call with its arguments as an object, parsing them if they are a JSON string."""
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        raise ValueError("each tool call needs a 'function' object with a name")
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if arguments is not None and not isinstance(arguments, dict):
        raise ValueError(f"the arguments of tool call {function['name']!r} must be an object")
    return {**call, "function": {**function, "arguments": arguments or {}}}


def _convert_openai_record(example: _JsonRecord, source: str = "") -> ConversationSample:
    """Convert a text chat record in OpenAI's format, as NeMo-RL's native cooker reads it.

    The record holds ``messages`` (string content, ``reasoning_content``, ``tool_calls``,
    ``tool`` messages and ``train_on_message`` loss flags), an optional ``tools`` list and
    optional ``chat_template_kwargs``. Its tools and effort level become the sample's chat
    template options. The level is ``chat_template_kwargs.reasoning_effort`` if present,
    then the record's own ``reasoning_effort``, then "none" if ``enable_thinking`` is
    false. ``metadata`` is dropped.

    Args:
        example: One record.
        source: Dataset name for error messages.

    Returns:
        ``{"conversation": [...]}`` plus ``chat_template_kwargs`` when the record has any.

    Raises:
        ValueError: The record has no messages, content other than text, malformed tool
            calls or tools, or inconsistent ``train_on_message`` flags.
    """
    try:
        messages = example.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("'messages' must be a non-empty list")
        conversation: list[ConversationMessage] = []
        for message in messages:
            if not isinstance(message, dict) or not isinstance(message.get("role"), str):
                raise ValueError("each message must be an object with a 'role'")
            converted = ConversationMessage(role=message["role"], content=_openai_text(message.get("content")))
            for key in _OPENAI_MESSAGE_KEYS:
                if message.get(key) is not None:
                    converted[key] = message[key]
            if message.get("tool_calls"):
                converted["tool_calls"] = [_openai_tool_call(call) for call in message["tool_calls"]]
            conversation.append(converted)
        validate_loss_flags(conversation)

        options = example.get("chat_template_kwargs") or {}
        tools = example.get("tools") or []
        if not isinstance(options, dict) or not isinstance(tools, list):
            raise ValueError("'chat_template_kwargs' must be an object and 'tools' a list")
        options = dict(options)
        if options.get("reasoning_effort") is None:
            effort = example.get("reasoning_effort")
            if effort is None and example.get("enable_thinking") is False:
                effort = "none"
            options.pop("reasoning_effort", None)
            if effort is not None:
                options["reasoning_effort"] = effort
        if tools:
            options["tools"] = tools
    except ValueError as error:
        raise ValueError(f"Dataset '{source}': OpenAI chat record: {error}") from error
    result = ConversationSample(conversation=conversation)
    if options:
        result["chat_template_kwargs"] = options
    return result


def _load_json_or_jsonl(file_path):
    """Load data from a JSON or JSONL file.

    Args:
        file_path (str): Path to the JSON or JSONL file.

    Returns:
        list[dict]: List of data examples.
    """
    with open(file_path) as f:
        if file_path.endswith(".jsonl"):
            return [json.loads(line) for line in f if line.strip()]
        else:
            data = json.load(f)
            if isinstance(data, list):
                return data
            raise ValueError(f"Expected a JSON array in {file_path}, got {type(data).__name__}")


def _iter_jsonl_byte_range(file_path: str, rank: int, world_size: int) -> Iterator[tuple[int, bytes]]:
    """Yield the JSONL lines that start in this rank's contiguous share of the file's bytes.

    The file is cut into ``world_size`` equal byte ranges; a line belongs to the rank whose
    range holds its first byte. Each rank reads only its own range (plus the rest of its last
    line), so the ranks together read every non-blank line exactly once and none reads the
    whole file.

    Args:
        file_path: Path to a JSONL file.
        rank: This rank's index in ``[0, world_size)``.
        world_size: Number of ranks sharing the file.

    Yields:
        ``(byte offset, line)`` for each non-blank line that starts in this rank's range, in file order.
    """
    size = os.path.getsize(file_path)
    start, end = size * rank // world_size, size * (rank + 1) // world_size
    with open(file_path, "rb") as f:
        if start > 0:
            f.seek(start - 1)
            if f.read(1) != b"\n":
                f.readline()  # The line in progress at ``start`` belongs to an earlier rank.
        while (offset := f.tell()) < end:
            line = f.readline()
            if not line:
                break
            if line.strip():
                yield offset, line


def _read_jsonl_byte_range(file_path: str, rank: int, world_size: int) -> list[tuple[int, _JsonRecord]]:
    """Parse the lines of ``_iter_jsonl_byte_range``: ``(byte offset, record)`` in file order."""
    return [(offset, json.loads(line)) for offset, line in _iter_jsonl_byte_range(file_path, rank, world_size)]


def _line_copies(source: str, offset: int, sample_ratio: float) -> int:
    """Return how many copies of one line a source's ``sample_ratio`` keeps.

    ``floor(sample_ratio)`` copies, plus one more with probability
    ``sample_ratio - floor(sample_ratio)``, decided by a hash of the source name and the
    line's byte offset. A line's copies are therefore the same however many ranks share
    the file, and a source keeps ``sample_ratio`` times its lines in expectation.

    Args:
        source: The source's name in the meta JSON.
        offset: Byte offset of the line in its file.
        sample_ratio: The source's sample ratio, at least 0.

    Returns:
        The number of copies, 0 for a line the ratio leaves out.
    """
    whole = math.floor(sample_ratio)
    fraction = sample_ratio - whole
    if fraction == 0:
        return whole
    digest = hashlib.sha256(f"sample_ratio:{source}:{offset}".encode()).digest()
    return whole + int(int.from_bytes(digest[:8], "little") < fraction * 2**64)


def _apply_sample_ratio(indices: list[int], sample_ratio: float, rng: random.Random) -> list[int]:
    """Subsample (ratio below 1) or repeat (ratio above 1) line indices as ``make_meta_dataset`` does.

    A ratio above 1 keeps ``floor(ratio)`` full copies plus a random ``ratio - floor(ratio)``
    share; a ratio below 1 keeps a random ``ratio`` share, at least one line.
    """
    if sample_ratio == 1.0 or not indices:
        return indices
    if sample_ratio < 1.0:
        return rng.sample(indices, max(1, math.floor(len(indices) * sample_ratio)))
    n_full_copies = int(sample_ratio)
    n_extra = math.floor(len(indices) * (sample_ratio - n_full_copies))
    return indices * n_full_copies + (rng.sample(indices, n_extra) if n_extra > 0 else [])


def _load_jsonl_for_rank(
    file_path: str,
    sample_ratio: float,
    rank: int | None,
    world_size: int | None,
    source: str | None = None,
) -> tuple[list[_JsonRecord], list[int], int]:
    """Load the JSONL records this rank needs, applying ``sample_ratio``.

    Without sharding (``world_size`` None or 1) every rank gets the same records:
    ``sample_ratio`` is applied to the whole file with ``Random(42)``.

    With sharding, a rank reads only the lines that start in its contiguous
    ``1/world_size`` of the file's bytes (``_read_jsonl_byte_range``) and keeps each
    line ``_line_copies`` times, decided per line rather than per rank, so a small source
    keeps its share however many ranks split it. Every source is spread across all
    ranks in proportion, no rank reads or holds the whole file, and the ranks' counts
    differ slightly; the VLM loader trims them to a common length. ``source`` names the
    source for that decision; it defaults to the file's name.

    Returns:
        ``(examples, record_ids, lines)``: this rank's examples, the number of the line each
        one comes from, and the lines read (the file's non-blank lines without sharding, this
        rank's lines with it).
    """
    if world_size is not None and world_size > 1:
        if rank is None:
            raise ValueError(f"Sharding '{file_path}' across {world_size} ranks needs this rank's index")
        lines = _read_jsonl_byte_range(file_path, rank, world_size)
        name = source or os.path.basename(file_path)
        record_ids = [i for i, (offset, _) in enumerate(lines) for _ in range(_line_copies(name, offset, sample_ratio))]
        return [lines[i][1] for i in record_ids], record_ids, len(lines)

    # Unsharded: every rank keeps the same sample of the whole file. Store raw line strings
    # first, so only the sampled lines are parsed, and sample their indices with Random(42).
    raw_lines = []
    with open(file_path) as f:
        for line in f:
            if line.strip():
                raw_lines.append(line)
    total = len(raw_lines)
    sampled_order = _apply_sample_ratio(list(range(total)), sample_ratio, random.Random(42))
    results = [json.loads(raw_lines[i]) for i in sampled_order]
    del raw_lines  # free raw strings immediately
    return results, sampled_order, total


def _collect_sample_stats(examples):
    """Count images, videos, text-only samples and estimate token counts.

    Token estimation mirrors the logic in LengthGroupedSampler._estimate_tokens:
    - Text tokens: uses pre-computed ``_text_tokens`` when present (written by
      ``scripts/precompute_tokens.py``), otherwise falls back to ``chars // 3``.
    - Media tokens: uses ``mm_inputs_meta`` image/video dimensions when present
      (populated by the precompute script), otherwise ``500`` per media item.

    Returns:
        dict with keys n_images, n_videos, n_text_only, n_text_tokens,
        n_media_tokens, n_missing_text_tokens, n_missing_mm_inputs_meta.
        ``n_text_tokens + n_media_tokens`` gives the best available estimate
        of total training tokens.
    """
    n_images = n_videos = n_text_only = 0
    n_text_tokens = n_media_tokens = 0
    n_missing_text_tokens = n_missing_mm_inputs_meta = 0
    for ex in examples:
        conv = ex.get("conversation", [])
        has_image = has_video = False
        n_chars = 0
        media_count = 0

        for msg in conv:
            content = msg.get("content", [])
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        t = item.get("type")
                        if t == "image":
                            n_images += 1
                            has_image = True
                            media_count += 1
                        elif t == "video":
                            n_videos += 1
                            has_video = True
                            media_count += 1
                        elif t == "text":
                            n_chars += len(item.get("text", ""))
            elif isinstance(content, str):
                n_chars += len(content)

        if not has_image and not has_video:
            n_text_only += 1

        # ── text token estimate ──────────────────────────────────────
        precomputed = ex.get("_text_tokens")
        if precomputed is not None:
            n_text_tokens += int(precomputed)
        else:
            n_text_tokens += n_chars // 3
            n_missing_text_tokens += 1

        # ── media token estimate ─────────────────────────────────────
        mm_meta = ex.get("mm_inputs_meta")
        if mm_meta is not None:
            # Precomputed per-image/video token counts stored by precompute script
            sample_media = 0
            for img_meta in mm_meta.get("images_meta") or []:
                if img_meta is None:
                    pass
                elif isinstance(img_meta, dict):
                    sample_media += int(img_meta.get("n_tokens", 500))
                else:
                    # Legacy format: [height, width] — no image_cfg here, use default
                    sample_media += 500
            for vid_meta in mm_meta.get("videos_meta") or []:
                if vid_meta is None:
                    pass
                elif isinstance(vid_meta, dict):
                    sample_media += int(vid_meta.get("n_tokens", 500))
                else:
                    # Legacy format: [height, width] — no image_cfg here, use default
                    sample_media += 500
            n_media_tokens += sample_media
        else:
            n_media_tokens += media_count * 500
            if media_count > 0:
                n_missing_mm_inputs_meta += 1

    return {
        "n_images": n_images,
        "n_videos": n_videos,
        "n_text_only": n_text_only,
        "n_text_tokens": n_text_tokens,
        "n_media_tokens": n_media_tokens,
        "n_missing_text_tokens": n_missing_text_tokens,
        "n_missing_mm_inputs_meta": n_missing_mm_inputs_meta,
    }


def _log_dataset_loading_summary(timings, wall_time, total_samples, rank=None):
    """Print a visual summary of per-dataset loading times and data statistics."""
    if not timings:
        return

    BAR_WIDTH = 32
    BLOCKS = " ▏▎▍▌▋▊▉█"

    def _bar(value, max_value):
        if max_value <= 0:
            return " " * BAR_WIDTH
        ratio = min(value / max_value, 1.0)
        filled = ratio * BAR_WIDTH
        full = int(filled)
        frac = filled - full
        bar = "█" * full
        if frac > 0.05 and full < BAR_WIDTH:
            bar += BLOCKS[int(frac * 8)]
        return bar.ljust(BAR_WIDTH)

    # Check whether per-dataset media stats were collected
    has_stats = any("n_images" in t for t in timings.values())

    # Sort by total time descending (slowest first)
    ranked = sorted(timings.items(), key=lambda kv: kv[1]["total"], reverse=True)
    max_time = ranked[0][1]["total"] if ranked else 1.0
    max_name = max(len(name) for name in timings)
    max_name = max(max_name, 7)  # at least "Dataset"

    rank_str = f" (rank {rank})" if rank is not None else ""
    extra_cols = 30 if has_stats else 0
    sep = "─" * (max_name + BAR_WIDTH + 42 + extra_cols)

    if has_stats:
        header_stats = f"  {'Images':>8}  {'Videos':>8}  {'TextOnly':>8}"
        blank_stats = f"  {'':>8}  {'':>8}  {'':>8}"
    else:
        header_stats = blank_stats = ""

    lines = [
        "",
        f"  ┌{sep}┐",
        f"  │  DATASET LOADING SUMMARY{rank_str:<{len(sep) - 26}}│",
        f"  ├{sep}┤",
        f"  │  {'Dataset':<{max_name}}  {'Timeline':<{BAR_WIDTH}}  {'I/O':>6}  {'Conv':>6}  {'Total':>6}  {'Samples':>8}{header_stats}  │",
        f"  ├{sep}┤",
    ]

    for name, t in ranked:
        bar = _bar(t["total"], max_time)
        if has_stats:
            row_stats = f"  {t.get('n_images', 0):>8,}  {t.get('n_videos', 0):>8,}  {t.get('n_text_only', 0):>8,}"
        else:
            row_stats = ""
        lines.append(
            f"  │  {name:<{max_name}}  {bar}  {t['io']:>5.1f}s  {t['convert']:>5.1f}s  {t['total']:>5.1f}s  {t['n_samples']:>8,}{row_stats}  │"
        )

    sum_io = sum(t["io"] for t in timings.values())
    sum_cv = sum(t["convert"] for t in timings.values())
    sum_t = sum(t["total"] for t in timings.values())

    if has_stats:
        total_images = sum(t.get("n_images", 0) for t in timings.values())
        total_videos = sum(t.get("n_videos", 0) for t in timings.values())
        total_text_only = sum(t.get("n_text_only", 0) for t in timings.values())
        sum_stats = f"  {total_images:>8,}  {total_videos:>8,}  {total_text_only:>8,}"
    else:
        sum_stats = ""

    lines.extend(
        [
            f"  ├{sep}┤",
            f"  │  {'Sum (thread)':<{max_name}}  {'':>{BAR_WIDTH}}  {sum_io:>5.1f}s  {sum_cv:>5.1f}s  {sum_t:>5.1f}s  {total_samples:>8,}{sum_stats}  │",
            f"  │  {'Wall clock':<{max_name}}  {'':>{BAR_WIDTH}}  {'':>6}  {'':>6}  {wall_time:>5.1f}s  {'':>8}{blank_stats}  │",
            f"  │  {'Parallelism':<{max_name}}  {'':>{BAR_WIDTH}}  {'':>6}  {'':>6}  {sum_t / max(wall_time, 1e-6):>5.1f}x  {'':>8}{blank_stats}  │",
            f"  └{sep}┘",
            "",
        ]
    )

    # Per-rank totals are visible in the Sum row of the timing table above.
    # Global aggregation (all_reduce) is performed by the caller after the
    # distributed barrier, so we do not attempt it here.

    logger.info("\n".join(lines))


@dataclass(frozen=True)
class MetaSource:
    """One source of a meta JSON file: its data file and how a record becomes a sample."""

    name: str
    file_name: str
    """The data file, resolved against the meta file's directory."""
    columns: dict[str, str] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    media_dir: str | None = None
    sample_ratio: float = 1.0
    data_augment: bool = False
    train_on_last_turn_only: bool = False
    record_format: str | None = None

    @classmethod
    def from_meta(cls, name: str, config: dict[str, _JsonValue], meta_dir: str) -> "MetaSource":
        """Read and check one entry of a meta JSON file.

        Args:
            name: The source's name, its key in the file.
            config: The source's settings; see :func:`make_meta_dataset`.
            meta_dir: Directory that relative data paths start from.
        """
        file_name = config.get("file_name")
        if not file_name:
            raise ValueError(f"Dataset '{name}' missing 'file_name' in meta config")
        source = cls(
            name=name,
            file_name=file_name if os.path.isabs(file_name) else os.path.join(meta_dir, file_name),
            columns=config.get("columns", {}),
            tags=config.get("tags", {}),
            media_dir=config.get("media_dir"),
            sample_ratio=config.get("sample_ratio", 1.0),
            data_augment=config.get("data_augment", False),
            train_on_last_turn_only=config.get("train_on_last_turn_only", False),
            record_format=config.get("format"),
        )
        for key, value in (
            ("data_augment", source.data_augment),
            ("train_on_last_turn_only", source.train_on_last_turn_only),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"Dataset '{name}': '{key}' must be a boolean")
        if source.record_format not in (None, "openai"):
            raise ValueError(f"Dataset '{name}': unknown 'format' {source.record_format!r}; expected \"openai\"")
        return source

    def convert(self, record: _JsonRecord) -> ConversationSample:
        """Convert one record of the data file to Automodel's conversation format."""
        sample = self._convert_messages(record)
        if self.data_augment:
            sample["data_augment"] = True
        if self.train_on_last_turn_only:
            sample["train_on_last_turn_only"] = True
        return sample

    def _convert_messages(self, record: _JsonRecord) -> ConversationSample:
        if self.record_format == "openai":
            return _convert_openai_record(record, source=self.name)
        # Records already in Automodel's format keep their messages as written.
        column = self.columns.get("messages", "messages")
        if column != "conversation" and "conversation" in record:
            return _convert_conversation_record(record, media_dir=self.media_dir, source=self.name)
        messages = record.get(column)
        if isinstance(messages, list) and all(isinstance(m, dict) for m in messages) and has_loss_flags(messages):
            # ShareGPT conversion would drop the flags and train the turns they mask.
            raise ValueError(
                f"Dataset '{self.name}': messages have 'train_on_message', which ShareGPT records do not "
                'support; set "format": "openai" for OpenAI chat records'
            )
        return _convert_sharegpt_to_conversation(record, columns=self.columns, tags=self.tags, media_dir=self.media_dir)


def read_meta_sources(meta_path: str, dataset_names: Sequence[str] | None = None) -> list[MetaSource]:
    """Read the sources of a meta JSON file, sorted by name, the order their samples are kept in.

    Args:
        meta_path: Path to the meta JSON file.
        dataset_names: Sources to keep; None keeps all.
    """
    with open(meta_path) as f:
        meta = json.load(f)
    if dataset_names is not None:
        missing = set(dataset_names) - set(meta.keys())
        if missing:
            raise ValueError(f"Dataset(s) not found in meta file: {missing}")
        meta = {name: meta[name] for name in dataset_names}
    meta_dir = os.path.dirname(os.path.abspath(meta_path))
    return [MetaSource.from_meta(name, meta[name], meta_dir) for name in sorted(meta)]


class _ExamplesWithStats(list):
    """list subclass that carries pre-computed dataset statistics.

    Attached by :func:`make_meta_dataset` so downstream code (e.g.
    ``_log_global_dataset_stats``) can read aggregated stats without
    re-scanning all examples. ``record_ids`` holds a number for each example that
    only the copies of the same record share.
    """

    __slots__ = ("record_ids", "stats")


@dataclass(frozen=True)
class MetaSamples:
    """A rank's samples of a meta dataset, and what is known about them besides their contents."""

    samples: Sequence[ConversationSample]
    record_ids: Sequence[int] | None
    """A number for each sample that only copies of the same record share, or None if the copies are neighbors."""
    saved_counts: SavedTokenCounts | None
    """The samples' token counts, if an index has them."""


@dataclass
class MetaDatasetConfig:
    """Construction-time configuration for the meta (multi-source) VLM dataset."""

    builds_with_data_parallel_rank: ClassVar[bool] = True

    path_or_dataset: str = ""
    """Path to the meta JSON file that defines the datasets to load."""
    dataset_names: list[str] | None = None
    """Names of datasets to load from the meta file. ``None`` loads all."""
    split: str = "train"
    """Dataset split to load (passed through for API consistency)."""
    shard_data: bool = False
    """If ``True``, each rank loads only its ``1/world_size`` slice, and the VLM loader
    samples each rank's own slice instead of splitting it again."""
    index_dir: str | None = None
    """Sample index of the meta file, built beforehand with ``python -m
    nemo_automodel.recipes.vlm.sample_index``. Each rank then reads records from disk as they
    are used, instead of holding its whole share in memory, and packing takes the token counts from the
    index instead of counting at startup. Needs ``shard_data``."""

    def __post_init__(self) -> None:
        if self.index_dir is not None and not self.shard_data:
            raise ValueError("index_dir needs shard_data: true; the index holds the samples a sharded load keeps")

    @property
    def partitions_by_rank(self) -> bool:
        """Whether each rank's built dataset holds only its own share of the samples."""
        return self.shard_data

    def build(self, *, rank: int | None = None, world_size: int | None = None) -> Sequence[ConversationSample]:
        """Build the meta VLM dataset from this config.

        Args:
            rank: Runtime data-parallel rank. Inferred from ``torch.distributed`` when ``None``.
            world_size: Runtime data-parallel world size. Inferred from ``torch.distributed`` when ``None``.

        Returns:
            The rank's examples from the selected source datasets: a list, or with ``index_dir`` a
            sequence that reads each one when it is indexed.
        """
        return self.build_samples(rank=rank, world_size=world_size).samples

    def build_samples(self, *, rank: int | None = None, world_size: int | None = None) -> MetaSamples:
        """Build the dataset as :meth:`build` does, with what packing needs to know about its samples."""
        if self.index_dir is not None:
            from nemo_automodel.components.datasets.vlm.sample_index import load_indexed_samples

            if rank is None or world_size is None:
                initialized = torch.distributed.is_available() and torch.distributed.is_initialized()
                rank = torch.distributed.get_rank() if initialized else 0
                world_size = torch.distributed.get_world_size() if initialized else 1
            samples = load_indexed_samples(
                self.index_dir,
                read_meta_sources(self.path_or_dataset, self.dataset_names),
                rank=rank,
                world_size=world_size,
            )
            return MetaSamples(samples, record_ids=None, saved_counts=samples.counts)
        samples = make_meta_dataset(
            path_or_dataset=self.path_or_dataset,
            dataset_names=self.dataset_names,
            split=self.split,
            shard_data=self.shard_data,
            rank=rank,
            world_size=world_size,
        )
        return MetaSamples(samples, record_ids=samples.record_ids, saved_counts=None)


def make_meta_dataset(
    path_or_dataset,
    dataset_names=None,
    split="train",
    shard_data=False,
    rank=None,
    world_size=None,
    **kwargs,
):
    """Load datasets defined in a meta JSON file and convert to Automodel conversation format.

    The meta JSON file maps dataset names to their configurations. Each configuration can have:
        - file_name (str): Path to the data file (JSON/JSONL). Relative paths are resolved
          against the meta file's directory.
        - format (str): Set to "openai" for text chat records in OpenAI's format (see below).
        - columns (dict): Column name mapping (messages, images, videos).
        - tags (dict): Tag mapping (role_tag, content_tag, user_tag, assistant_tag, system_tag).
        - media_dir (str): Directory prefix for media files.
        - sample_ratio (float): Sampling ratio (0.0 to 1.0, default 1.0).
        - data_augment (bool): Randomly resize this source's images before tokenization,
          as the processor defines (default False). Processors without image augmentation
          ignore it. Applied by ``PreTokenizedDatasetWrapper``, which packing uses.
        - train_on_last_turn_only (bool): Supervise only the final assistant turn of
          each sample; earlier assistant turns stay in the input as context but get no
          loss. Default False. Use it for step-expanded agent trajectories, where every
          step is stored as its own sample with the history before it.

    A record's image entries are paths or ``{"path": ..., **extra}`` objects whose extra
    keys are copied onto the image's content item. An entry may state the image's size
    as ``"height"`` and ``"width"`` in pixels, as stored in the file; a processor that
    counts packed tokens may then plan without opening the image.

    A record may instead hold a ``conversation`` already in Automodel's format, unless
    ``conversation`` is the source's ShareGPT messages column: messages with a ``role``
    and string or typed-item ``content``. Such records are kept as written, so text keeps
    its whitespace and any ``<image>`` it contains, images can sit anywhere in a message,
    and message keys such as ``reasoning_content`` reach the processor. Relative
    ``image`` and ``video`` paths are joined to ``media_dir``; an image item may state
    ``height`` and ``width`` as above. Such a record may also carry ``chat_template_kwargs``,
    extra keyword arguments for its own chat template (for example a conversation's ``tools``
    or ``reasoning_effort``). Its assistant messages may each set ``train_on_message``:
    those set to false stay in the input as context and get no loss. If one message has the
    flag, every assistant message needs it. For example::

        {"conversation": [
            {"role": "user", "content": [
                {"type": "image", "image": "charts/0.png", "height": 400, "width": 776},
                {"type": "text", "text": "Is Pale Green the minimum?"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "No"}]}]}

    A source with ``"format": "openai"`` holds text chat records as OpenAI's API writes
    them: ``messages`` with ``reasoning_content``, ``tool_calls`` and ``tool`` turns, plus
    top-level ``tools`` and ``chat_template_kwargs`` or ``reasoning_effort``. Messages may
    set ``train_on_message`` as above. Without the option such a record is read as
    ShareGPT, which has none of these fields.

    When ``shard_data=True``, each rank loads only its ``1/world_size`` slice of
    every dataset file. For a JSONL file that is the lines starting in the rank's
    contiguous ``1/world_size`` of the file's bytes, read without reading the rest
    of the file, with ``sample_ratio`` applied to each line by a hash of its position,
    so a source keeps its share however many ranks split it; for a JSON array,
    ``raw_data[rank::world_size]`` after sampling. This reduces per-rank memory and
    I/O. The caller should use a local sampler (e.g. ``RandomSampler``) instead of
    ``DistributedSampler`` since data is already partitioned; the VLM loader does.
    Without ``shard_data`` every rank builds the same samples, ``sample_ratio``
    included.

    Video frame sampling (fps, min_frames, max_frames) should be configured on
    the **processor** rather than here.  For example in YAML::

        processor:
          _target_: transformers.AutoProcessor.from_pretrained
          pretrained_model_name_or_path: ...
          fps: 1
          min_frames: 4
          max_frames: 128

    Example meta JSON::

        {
            "my_dataset": {
                "file_name": "data/train.jsonl",
                "columns": {"messages": "conversations"},
                "media_dir": "/data/media"
            }
        }

    Args:
        path_or_dataset (str): Path to the meta JSON file.
        dataset_names (list[str] | None): Which datasets to load. None means all.
        split (str): Unused, kept for API consistency.
        shard_data (bool): If True, each rank loads only its 1/world_size slice (see above).
        rank (int | None): Data-parallel rank. Inferred from torch.distributed if None.
        world_size (int | None): Data-parallel world size. Inferred from torch.distributed if None.
        **kwargs: Additional arguments (unused).

    Returns:
        list[dict]: Combined list of examples in Automodel conversation format.
    """
    # Resolve sharding parameters
    if shard_data:
        if rank is None or world_size is None:
            import torch.distributed as dist

            if dist.is_initialized():
                rank = rank if rank is not None else dist.get_rank()
                world_size = world_size if world_size is not None else dist.get_world_size()
            else:
                logger.warning(
                    "shard_data=True but torch.distributed is not initialized. Loading full dataset on this process."
                )
                shard_data = False

    # Name order, so that the concatenated result is identical across ranks and across runs
    # (important for StatefulDataLoader resume).
    sources = read_meta_sources(path_or_dataset, dataset_names)

    def _load_one_dataset(
        source: MetaSource,
    ) -> tuple[str, list[ConversationSample], list[int], dict[str, float | int]]:
        """Load and convert a single dataset. Returns (name, examples, record_ids, timing_dict)."""
        t_start = time.monotonic()
        ds_name, file_name, sample_ratio = source.name, source.file_name, source.sample_ratio

        is_jsonl = file_name.endswith(".jsonl")
        do_shard = shard_data and world_size > 1

        t_io_start = time.monotonic()
        if is_jsonl and (do_shard or sample_ratio != 1.0):
            # Optimized path: only json.loads the lines this rank needs. Without shard_data
            # every rank keeps the same records, so the loader's sampler splits them once.
            raw_data, record_ids, total = _load_jsonl_for_rank(
                file_name, sample_ratio, rank, world_size if do_shard else None, source=ds_name
            )
            if do_shard:
                logger.info(
                    "Rank %d/%d: sharded dataset '%s' — %d samples from %d lines in its byte range",
                    rank,
                    world_size,
                    ds_name,
                    len(raw_data),
                    total,
                )
        else:
            # JSON array files or no sharding needed — load everything
            records = _load_json_or_jsonl(file_name)
            record_ids = _apply_sample_ratio(list(range(len(records))), sample_ratio, random.Random(42))

            if do_shard:
                total = len(record_ids)
                per_rank = total // world_size
                if per_rank == 0:
                    logger.warning(
                        "Dataset '%s' has only %d samples but world_size=%d — "
                        "this dataset contributes 0 samples to every rank.",
                        ds_name,
                        total,
                        world_size,
                    )
                record_ids = record_ids[rank::world_size][:per_rank]
                logger.info(
                    "Rank %d/%d: sharded dataset '%s' — %d/%d samples",
                    rank,
                    world_size,
                    ds_name,
                    len(record_ids),
                    total,
                )
            raw_data = [records[i] for i in record_ids]
        t_io = time.monotonic() - t_io_start

        t_convert_start = time.monotonic()
        examples = [source.convert(example) for example in raw_data]
        t_convert = time.monotonic() - t_convert_start

        t_total = time.monotonic() - t_start
        stats = _collect_sample_stats(examples)

        # Emit one warning per dataset (not per sample) for missing precomputed fields
        n_missing_tt = stats.pop("n_missing_text_tokens", 0)
        n_missing_mm = stats.pop("n_missing_mm_inputs_meta", 0)
        n_total = len(examples)
        if n_missing_tt > 0:
            logger.warning(
                "Dataset '%s': %d/%d examples missing '_text_tokens' — "
                "falling back to chars//3 estimate. "
                "Run scripts/precompute_tokens.py to populate this field.",
                ds_name,
                n_missing_tt,
                n_total,
            )
        if n_missing_mm > 0:
            logger.warning(
                "Dataset '%s': %d/%d media-containing examples missing 'mm_inputs_meta' — "
                "falling back to 500 tokens per media item. "
                "Run scripts/precompute_tokens.py to populate this field.",
                ds_name,
                n_missing_mm,
                n_total,
            )

        timing = {"io": t_io, "convert": t_convert, "total": t_total, "n_samples": len(examples), **stats}
        return ds_name, examples, record_ids, timing

    num_workers = min(len(sources), os.cpu_count() or 8, 32)
    all_examples = []
    all_record_ids: list[int] = []
    next_record = 0  # Record numbers continue from one source to the next.
    all_timings = {}  # name -> timing dict

    t_load_start = time.monotonic()
    if num_workers <= 1:
        for source in sources:
            name, examples, record_ids, timing = _load_one_dataset(source)
            all_examples.extend(examples)
            all_record_ids.extend(next_record + i for i in record_ids)
            next_record += max(record_ids, default=-1) + 1
            all_timings[name] = timing
    else:
        logger.info("Loading %d datasets in parallel with %d workers", len(sources), num_workers)
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(_load_one_dataset, source) for source in sources]
            # Collect in source order, not completion order
            for source, future in zip(sources, futures):
                try:
                    name, examples, record_ids, timing = future.result()
                    all_examples.extend(examples)
                    all_record_ids.extend(next_record + i for i in record_ids)
                    next_record += max(record_ids, default=-1) + 1
                    all_timings[name] = timing
                except Exception:
                    logger.exception("Failed to load dataset '%s'", source.name)
                    raise
    t_load_total = time.monotonic() - t_load_start

    _lmdb_env_cache.clear()

    # ── Pretty summary ──────────────────────────────────────────────
    _log_dataset_loading_summary(all_timings, t_load_total, len(all_examples), rank)

    # Attach aggregated stats to the returned list so callers can do an
    # all_reduce without re-scanning all examples.
    result = _ExamplesWithStats(all_examples)
    result.record_ids = all_record_ids
    result.stats = {
        k: sum(t.get(k, 0) for t in all_timings.values())
        for k in ("n_images", "n_videos", "n_text_only", "n_text_tokens", "n_media_tokens")
    }
    return result


def _resolve_processor_token_id(processor, attr_names, token_names):
    """Resolve a model-specific media token id from processor/config/tokenizer."""
    tokenizer = getattr(processor, "tokenizer", processor)
    unk_id = getattr(tokenizer, "unk_token_id", None)

    config = getattr(processor, "config", None)
    for source in (processor, config, tokenizer, getattr(tokenizer, "config", None)):
        if source is None:
            continue
        for attr in attr_names:
            value = getattr(source, attr, None)
            if isinstance(value, int):
                return value
            if isinstance(value, str):
                try:
                    token_id = tokenizer.convert_tokens_to_ids(value)
                except Exception:
                    continue
                if isinstance(token_id, int) and token_id != unk_id:
                    return token_id
    for token in token_names:
        try:
            token_id = tokenizer.convert_tokens_to_ids(token)
        except Exception:
            continue
        if isinstance(token_id, int) and token_id != unk_id:
            return token_id
    return None


def _grid_media_token_count(grid, merge_size: int) -> int:
    if grid is None:
        return 0
    grid_t = torch.as_tensor(grid)
    if grid_t.numel() == 0:
        return 0
    if grid_t.ndim == 1:
        grid_t = grid_t.view(1, -1)
    merge_len = int(merge_size) ** 2
    return int((grid_t.to(torch.long).prod(dim=-1) // merge_len).sum().item())


def _media_token_mismatch(input_ids, result, processor) -> str | None:
    """Return a mismatch description if media grids survived without tokens.

    The generic count expects ``prod(grid) / merge_size**2`` media tokens per image or
    video. A processor whose token layout differs, for example one with image headers
    that share the image token ID, checks its own output with
    ``media_token_mismatch(input_ids, result)``, which returns a description or ``None``.
    """
    # TODO: Replace this runtime method lookup with an explicit processor interface,
    # together with ``estimate_packed_tokens`` in neat_packing_vlm.py.
    own_check = getattr(processor, "media_token_mismatch", None)
    if own_check is not None:
        return own_check(input_ids, result)

    image_token_id = _resolve_processor_token_id(
        processor,
        ("image_token_id", "image_token_index", "image_token"),
        ("<|image_pad|>", "<image>", "<|image|>"),
    )
    video_token_id = _resolve_processor_token_id(
        processor,
        ("video_token_id", "video_token_index", "video_token"),
        ("<|video_pad|>", "<video>", "<|video|>"),
    )

    image_grid = result.get("image_grid_thw")
    if image_grid is not None and image_token_id is not None:
        image_merge_size = getattr(getattr(processor, "image_processor", None), "merge_size", 2)
        expected = _grid_media_token_count(image_grid, image_merge_size)
        actual = int((input_ids == image_token_id).sum().item())
        if actual != expected:
            return f"image tokens={actual}, expected={expected}"

    video_grid = result.get("video_grid_thw")
    if video_grid is not None and video_token_id is not None:
        video_merge_size = getattr(getattr(processor, "video_processor", None), "merge_size", 2)
        expected = _grid_media_token_count(video_grid, video_merge_size)
        actual = int((input_ids == video_token_id).sum().item())
        if actual != expected:
            return f"video tokens={actual}, expected={expected}"

    return None


@dataclass
class PreTokenizedDatasetWrapperConfig:
    """Construction-time configuration for :class:`PreTokenizedDatasetWrapper`."""

    max_length: int | None = None
    """Maximum token sequence length. Overlong samples are replaced or truncated."""
    max_retries: int = 10
    """Number of retry attempts when a sample fails to tokenize."""
    truncate: bool = False
    """If ``True``, truncate overlong samples instead of replacing them."""
    inject_fake_images: bool = True
    """If ``True``, inject a fake image into text-only samples for sharded training."""
    post_tokenize_hook: (
        Callable[[dict[str, torch.Tensor | list[list[int]]], ProcessorMixin], dict[str, torch.Tensor | list[list[int]]]]
        | None
    ) = None
    """Optional declarative callback applied to each tokenizer result."""

    def build(
        self,
        *,
        dataset: Dataset | torch.utils.data.Dataset | Sequence[ConversationSample],
        processor: "ProcessorMixin",
    ) -> "PreTokenizedDatasetWrapper":
        """Build a :class:`PreTokenizedDatasetWrapper` from this config.

        Args:
            dataset: The raw dataset (conversations) to wrap.
            processor: HuggingFace processor for tokenization.
        """
        return PreTokenizedDatasetWrapper(
            dataset=dataset,
            processor=processor,
            max_length=self.max_length,
            max_retries=self.max_retries,
            truncate=self.truncate,
            post_tokenize_hook=self.post_tokenize_hook,
            inject_fake_images=self.inject_fake_images,
        )


class PreTokenizedDatasetWrapper(torch.utils.data.Dataset):
    """Dataset wrapper that tokenizes samples in ``__getitem__``.

    Instead of deferring ``apply_chat_template`` to the collate function, this
    wrapper performs tokenization per-sample so that:

    * The collate function only needs to pad and stack.
    * Overlong samples are detected **after** precise tokenization (including
      media-token expansion) and replaced with a different random sample.
    * Tokenization work is distributed across DataLoader workers.

    Each ``__getitem__`` call returns a dict with at least::

        {
            "input_ids":      (seq_len,),
            "attention_mask": (seq_len,),
            "labels":         (seq_len,),
        }

    Plus optional media tensors (``pixel_values``, ``image_grid_thw``,
    ``pixel_values_videos``, ``video_grid_thw``).
    """

    def __init__(
        self,
        dataset,
        processor,
        max_length=None,
        max_retries=10,
        truncate=False,
        post_tokenize_hook=None,
        inject_fake_images=True,
    ):
        self.dataset = dataset
        self.processor = processor
        self.max_length = max_length
        self.truncate = truncate
        self.max_retries = max_retries
        self.post_tokenize_hook = post_tokenize_hook
        self.inject_fake_images = inject_fake_images
        # Compatibility attributes expected by build_dataloader
        self.preload_media = False

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        rng = _replacement_rng(idx)
        from nemo_automodel.components.datasets.vlm.collate_fns import (
            UnsupportedTurnSelectionError,
            _extract_media_from_conversations,
            build_labels_from_template,
            mask_labels_to_last_assistant_turn,
            select_trained_turns,
        )
        from nemo_automodel.components.datasets.vlm.fake_image import (
            _conversation_has_media,
            inject_fake_image,
            mask_fake_vision_tokens_single,
        )
        from nemo_automodel.components.datasets.vlm.image_augment import attach_image_augment_seeds

        for attempt in range(self.max_retries):
            try:
                example = self.dataset[idx]
                # preserve_video_metadata=True: store _video_fps and
                # _frame_indices on each video item so we can fix timestamps.
                example = _preload_media(
                    example,
                    self.processor,
                    preserve_video_metadata=True,
                )
                conversation = example["conversation"]
                _report_recorded_size_mismatch(idx, conversation)
                if example.get("data_augment"):
                    conversation = attach_image_augment_seeds(
                        conversation, example.get("augment_key", idx), self.processor
                    )

                # Inject fake image into pure-text samples for FSDP/Zero3.
                mask_fake = False
                if self.inject_fake_images and not _conversation_has_media(conversation):
                    conversation, mask_fake = inject_fake_image(conversation, self.processor)

                # Ensure images are RGB
                for message in conversation:
                    content = message.get("content")
                    if isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and isinstance(item.get("image"), Image.Image):
                                item["image"] = item["image"].convert("RGB")

                # Preserve video timestamps and skip re-sampling pre-loaded frames.
                video_metadata = _build_video_metadata(conversation)
                processor_kwargs = {"do_sample_frames": False}
                if video_metadata:
                    processor_kwargs["video_metadata"] = [video_metadata]

                # Per-sample chat template options, such as a conversation's tool declarations.
                template_options = dict(example.get("chat_template_kwargs") or {})
                chat_template = self.processor.chat_template if isinstance(self.processor, ProcessorMixin) else None
                if isinstance(chat_template, dict):
                    chat_template = chat_template.get("default")
                conversation, mask_to_last_turn = select_trained_turns(example, conversation, chat_template)
                template_has_generation_kwd = bool(chat_template and GENERATION_REGEX.search(chat_template))
                if template_has_generation_kwd:
                    result = self.processor.apply_chat_template(
                        [conversation],
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                        return_assistant_tokens_mask=True,
                        processor_kwargs=processor_kwargs,
                        **template_options,
                    )
                elif any(base.__name__ == "MistralCommonBackend" for base in type(self.processor).__mro__):
                    # MistralCommonBackend and its subclasses own the HF token API and take no media kwargs.
                    if template_options:
                        raise ValueError("chat_template_kwargs are not supported for Mistral processors")
                    result = self.processor.apply_chat_template(
                        [conversation], tokenize=True, return_dict=True, return_tensors="pt"
                    )
                else:
                    text = self.processor.apply_chat_template([conversation], tokenize=False, **template_options)
                    if isinstance(text, list):
                        text = text[0]
                    images, videos = _extract_media_from_conversations([conversation])
                    # A template that renders BOS itself and a tokenizer that also prepends
                    # it would yield two; apply_chat_template(tokenize=True) yields one.
                    bos_token = getattr(getattr(self.processor, "tokenizer", None), "bos_token", None)
                    if isinstance(bos_token, str) and bos_token and text.startswith(bos_token):
                        processor_kwargs["add_special_tokens"] = False
                    result = self.processor(
                        text=[text], images=images, videos=videos, return_tensors="pt", **processor_kwargs
                    )
                if self.post_tokenize_hook is not None:
                    result = self.post_tokenize_hook(result, self.processor)

                input_ids = result["input_ids"][0]  # (seq_len,)
                seq_len = input_ids.shape[0]

                # Precise length check — truncate or replace overlong samples
                if self.max_length is not None and seq_len > self.max_length:
                    if not self.truncate:
                        logger.warning(
                            "Sample %d: %d tokens > max_length %d, replacing.",
                            idx,
                            seq_len,
                            self.max_length,
                        )
                        idx = rng.randint(0, len(self.dataset) - 1)
                        continue

                # Build labels BEFORE truncation so the full assistant text
                # can be matched against the full input_ids.
                if template_has_generation_kwd:
                    labels = result["input_ids"].masked_fill(result.pop("assistant_masks") == 0, -100)[0]
                else:
                    labels = build_labels_from_template(result["input_ids"], [conversation], self.processor)[0]
                if mask_to_last_turn:
                    mask_labels_to_last_assistant_turn(labels, conversation)

                # Now truncate if needed (after labels are built)
                if self.truncate and self.max_length is not None and seq_len > self.max_length:
                    ml = self.max_length
                    input_ids = input_ids[:ml]
                    labels = labels[:ml]
                    result = {
                        k: (
                            v[:, :ml]
                            if isinstance(v, torch.Tensor) and v.dim() == 2 and v.shape[1] == seq_len
                            else v[:ml]
                            if isinstance(v, torch.Tensor) and v.dim() == 1 and v.shape[0] == seq_len
                            else v
                        )
                        for k, v in result.items()
                    }
                    seq_len = ml

                mismatch = _media_token_mismatch(input_ids, result, self.processor)
                if mismatch is not None:
                    logger.warning(
                        "Sample %d: media token mismatch after tokenization/truncation (%s), replacing.",
                        idx,
                        mismatch,
                    )
                    idx = rng.randint(0, len(self.dataset) - 1)
                    continue

                output = {
                    "input_ids": input_ids,
                    "attention_mask": result["attention_mask"][0],
                    "labels": labels,
                }

                # Copy media tensors (these don't have a sample batch dim)
                for key in (
                    "pixel_values",
                    "pixel_values_videos",
                    "image_grid_thw",
                    "image_grid_hws",
                    "video_grid_thw",
                    "second_per_grid_ts",
                    "image_position_ids",
                    "image_sizes",
                    "mm_token_type_ids",
                    "vision_token_types",
                ):
                    if key in result and result[key] is not None:
                        output[key] = result[key]

                # Mask fake vision tokens so they don't affect attention.
                if mask_fake:
                    mask_fake_vision_tokens_single(output, self.processor)

                return output

            except UnsupportedTurnSelectionError:
                raise
            except Exception as e:
                logger.warning(
                    "Error processing sample %d (attempt %d/%d): %s",
                    idx,
                    attempt + 1,
                    self.max_retries,
                    e,
                )
                idx = rng.randint(0, len(self.dataset) - 1)

        raise RuntimeError(f"Failed to load a valid sample after {self.max_retries} retries")

    def robust_collate(self, collate_fn):
        """Wrap *collate_fn* so that on failure the entire batch is re-sampled."""
        from nemo_automodel.components.datasets.vlm.collate_fns import make_robust_collate

        return make_robust_collate(self, collate_fn, self.max_retries)


class RobustDatasetWrapper(torch.utils.data.Dataset):
    """Wrapper that catches ``__getitem__`` and collate errors, substituting random replacement samples.

    This handles failures such as corrupted files, missing media, bad data,
    or processor errors (e.g. multimodal token mismatch from truncation)
    without crashing the entire training run.
    """

    def __init__(self, dataset, max_retries: int = 10):
        self.dataset = dataset
        self.max_retries = max_retries
        self.preload_media = False
        self.processor = None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        rng = _replacement_rng(idx)
        from nemo_automodel.components.datasets.vlm.fake_image import (
            _conversation_has_media,
            inject_fake_image,
        )

        for _ in range(self.max_retries):
            try:
                example = self.dataset[idx]
                if self.preload_media:
                    example = _preload_media(example, self.processor)
                    # Inject fake image into pure-text samples for FSDP/Zero3.
                    conversation = example.get("conversation")
                    if conversation and not _conversation_has_media(conversation):
                        example["conversation"], mask_fake = inject_fake_image(conversation, self.processor)
                        # Collators hide the fake image's tokens of samples flagged here.
                        if mask_fake:
                            example["_injected_fake"] = True
                return example
            except Exception as e:
                logger.warning(f"Error loading sample {idx}: {e}. Retrying with a different sample.")
                idx = rng.randint(0, len(self.dataset) - 1)
        raise RuntimeError(f"Failed to load a valid sample after {self.max_retries} retries")

    def robust_collate(self, collate_fn):
        """Wrap a collate_fn so that on failure the entire batch is re-sampled and retried."""
        from nemo_automodel.components.datasets.vlm.collate_fns import make_robust_collate

        return make_robust_collate(self, collate_fn, self.max_retries)
