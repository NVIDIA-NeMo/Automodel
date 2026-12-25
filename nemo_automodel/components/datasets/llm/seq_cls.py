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

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol, TypedDict, overload

from datasets import load_dataset

from nemo_automodel.components.datasets.llm.sample_limit import resolve_sample_limit

if TYPE_CHECKING:
    from datasets import Dataset
    from transformers import BatchEncoding, PreTrainedTokenizerBase


class _MRPCBatch(Protocol):
    """Columns read from the lazy batch passed by ``Dataset.map``."""

    @overload
    def __getitem__(self, key: Literal["sentence1", "sentence2"], /) -> list[str]: ...

    @overload
    def __getitem__(self, key: Literal["label"], /) -> list[int]: ...


class SeqClsPadTokenIds(TypedDict):
    """Pad value for each field of a :class:`SeqClsSample`.

    ``input_ids`` is ``None`` when the tokenizer has no pad token.
    """

    input_ids: int | None
    labels: int
    attention_mask: int


class SeqClsSample(TypedDict):
    """One tokenized sentence pair.

    ``input_ids`` and ``attention_mask`` have one entry per token. ``labels`` holds only the class index.
    """

    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    ___PAD_TOKEN_IDS___: SeqClsPadTokenIds


@dataclass
class GLUE_MRPCConfig:
    """Construction-time configuration for :class:`GLUE_MRPC`."""

    accepts_tokenizer: ClassVar[bool] = True

    split: str = "train"
    """Dataset split to use (e.g. ``train``, ``validation``)."""
    num_samples_limit: int | None = None
    """Deprecated alias for ``limit_dataset_samples``."""
    trust_remote_code: bool = True
    """Forwarded to ``datasets.load_dataset``."""
    max_length: int | None = 256
    """Maximum tokenization length (``None`` derives one from the tokenizer)."""

    limit_dataset_samples: int | None = None
    """If set, limit the dataset to this many samples via slicing."""

    def build(self, *, tokenizer: "PreTrainedTokenizerBase | None") -> "GLUE_MRPC":
        """Build a :class:`GLUE_MRPC` dataset from this :class:`GLUE_MRPCConfig` and a runtime tokenizer."""
        if tokenizer is None:
            raise ValueError("GLUE_MRPC requires a tokenizer")
        return GLUE_MRPC(
            tokenizer=tokenizer,
            split=self.split,
            num_samples_limit=self.num_samples_limit,
            limit_dataset_samples=self.limit_dataset_samples,
            trust_remote_code=self.trust_remote_code,
            max_length=self.max_length,
        )


class GLUE_MRPC:
    """GLUE MRPC dataset (sentence pair classification).

    Produces tokenized inputs with both sentence1 and sentence2 using the provided tokenizer.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        *,
        split: str = "train",
        num_samples_limit: int | None = None,
        trust_remote_code: bool = True,
        max_length: int | None = 256,
        limit_dataset_samples: int | None = None,
    ) -> None:
        limit_dataset_samples = resolve_sample_limit(limit_dataset_samples, num_samples_limit)
        if isinstance(limit_dataset_samples, int):
            split = f"{split}[:{limit_dataset_samples}]"
        raw = load_dataset("glue", "mrpc", split=split, trust_remote_code=trust_remote_code)

        # Resolve max_length
        if max_length is None:
            max_length = getattr(tokenizer, "model_max_length", None)
            if isinstance(max_length, int) and max_length > 8192:
                max_length = 1024

        def _tokenize(batch: _MRPCBatch) -> BatchEncoding[list[list[int]]]:
            tk_kwargs = {
                "truncation": True,
                "max_length": None if max_length is None else max_length,
            }
            out = tokenizer(batch["sentence1"], batch["sentence2"], **tk_kwargs)
            out["labels"] = [[x] for x in batch["label"]]
            return out

        remove_cols = [c for c in raw.column_names if c not in ("sentence1", "sentence2", "label")]
        self.dataset: Dataset = raw.map(_tokenize, batched=True, remove_columns=remove_cols)
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> SeqClsSample:
        item = self.dataset[idx]
        return {
            "input_ids": item["input_ids"],
            "attention_mask": item.get("attention_mask", [1] * len(item["input_ids"])),
            "labels": item["labels"],
            "___PAD_TOKEN_IDS___": {
                "input_ids": self.tokenizer.pad_token_id,
                "labels": -100,
                "attention_mask": 0,
            },
        }
