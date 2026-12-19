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

import logging
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, ClassVar

from datasets import load_dataset

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

from nemo_automodel.components.datasets.lazy_mapped_dataset import LazyMappedDataset
from nemo_automodel.components.datasets.llm.formatting_utils import (
    _add_pad_token,
    _resolve_chat_template,
    format_chat_template,
    format_prompt_completion,
)


def _formatting_prompts_func(
    example, tokenizer, eos_token_id, pad_token_id, seq_length=None, padding=None, truncation=None
):
    question = example["question"]
    context = example["context"]
    answer = example["answers"]["text"][0].strip() if example["answers"]["text"] else ""
    prompt = f"Context: {context} Question: {question} Answer: "

    return format_prompt_completion(
        tokenizer=tokenizer,
        prompt=prompt,
        answer=answer,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        seq_length=seq_length,
        padding=padding,
        truncation=truncation,
    )


def _formatting_prompts_func_with_chat_template(
    example,
    tokenizer,
    eos_token_id,
    pad_token_id,
    seq_length=None,
    padding=None,
    truncation=None,
    *,
    mask_generation_prompt: bool,
):
    context = example.get("context", None) or ""
    question = example.get("question", None) or ""
    answer = example["answers"]["text"][0].strip() if example["answers"]["text"] else ""

    formatted_text = [
        {"role": "user", "content": f"Context: {context} Question: {question} Answer: "},
        {"role": "assistant", "content": answer},
    ]
    return format_chat_template(
        tokenizer=tokenizer,
        formatted_text=formatted_text,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        seq_length=seq_length,
        padding=padding,
        truncation=truncation,
        mask_generation_prompt=mask_generation_prompt,
    )


def make_squad_dataset(
    tokenizer,
    seq_length=None,
    limit_dataset_samples=None,
    fp8=False,
    split="train",
    dataset_name="squad",
    padding=False,
    truncation=False,
    chat_template: str | None = None,
    mask_generation_prompt: bool = True,
):
    """
    Load and preprocess a SQuAD-style QA dataset for model fine-tuning.

    This function retrieves the specified split of the SQuAD dataset, applies
    either a simple prompt–completion format or a chat‐template format
    (if `tokenizer.chat_template` is set), tokenizes each example,
    constructs `input_ids` and `labels`, and optionally pads
    all sequences to a fixed length.

    Args:
        tokenizer: A Hugging Face tokenizer with attributes
            `eos_token_id`, optional `bos_id`, optional `eos_id`, and
            optionally `chat_template`/`apply_chat_template`.
        seq_length (int, optional): If set, pad/truncate each example to this
            length.
        limit_dataset_samples (int, optional): If set, limit the number of
            examples loaded from the split.
        fp8 (bool): Flag for future use (e.g., mixed precision). Currently
            unused.
        split (str): Which split of the dataset to load (e.g. 'train',
            'validation').
        dataset_name (str): Identifier for the Hugging Face dataset
            (default "rajpurkar/squad").
        padding (Optional[str|bool]): Optional padding strategy.
        truncation (Optional[str|bool]): Optional truncation strategy.
        chat_template: Optional Jinja template string or path overriding ``tokenizer.chat_template``.
        mask_generation_prompt: Exclude the template-supplied assistant header and
            any empty reasoning block from loss. Ignored for plain prompts.

    Returns:
        A Hugginggth Face Dataset where each example is a dict with keys:
        - `input_ids`: List of token IDs for the prompt + answer.
        - `labels`: List of token IDs shifted for language modeling.
          to the loss (answers only).
    """

    if limit_dataset_samples is not None:
        assert isinstance(limit_dataset_samples, int), "Expected limit_dataset_samples to be an int"
        if not "[" in split:
            split = f"{split}[:{limit_dataset_samples}]"
        else:
            logging.warning(f"Dataset split {split} already has a slice, skipping limit_dataset_samples")
    dataset = load_dataset(dataset_name, split=split)

    # format the dataset
    if chat_template is not None:
        tokenizer.chat_template = _resolve_chat_template(chat_template)
    chat_template = getattr(tokenizer, "chat_template", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", 0)
    # if pad_token_id is not set, use eos_token_id
    # therefore, pad_token can either [PAD] or [EOS]
    pad_token_id = _add_pad_token(tokenizer) or eos_token_id

    if chat_template is None:
        fmt_fn = partial(
            _formatting_prompts_func,
            tokenizer=tokenizer,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            seq_length=seq_length,
            padding=padding,
            truncation=truncation,
        )
    else:
        fmt_fn = partial(
            _formatting_prompts_func_with_chat_template,
            tokenizer=tokenizer,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            seq_length=seq_length,
            padding=padding,
            truncation=truncation,
            mask_generation_prompt=mask_generation_prompt,
        )

    # map the dataset
    return LazyMappedDataset(dataset, fmt_fn)


@dataclass
class SquadConfig:
    """Construction-time configuration for the SQuAD dataset (tokenizer is a build arg)."""

    accepts_tokenizer: ClassVar[bool] = True

    seq_length: int | None = None
    """If set, pad/truncate each example to this length."""
    limit_dataset_samples: int | None = None
    """If set, limit the number of examples loaded from the split."""
    fp8: bool = False
    """Flag reserved for future mixed-precision use (currently unused)."""
    split: str = "train"
    """Which split of the dataset to load (e.g. ``train``, ``validation``)."""
    dataset_name: str = "squad"
    """Identifier for the HuggingFace dataset to load."""
    padding: bool | str = False
    """Optional padding strategy."""
    truncation: bool | str = False
    """Optional truncation strategy."""
    chat_template: str | None = None
    """Optional Jinja template string or path overriding ``tokenizer.chat_template``."""
    mask_generation_prompt: bool = True
    """Exclude the chat template's generation prompt from loss."""

    def build(self, *, tokenizer: "PreTrainedTokenizerBase | None") -> LazyMappedDataset:
        """Build the SQuAD :class:`LazyMappedDataset` from this :class:`SquadConfig` and a runtime tokenizer."""
        return make_squad_dataset(
            tokenizer=tokenizer,
            seq_length=self.seq_length,
            limit_dataset_samples=self.limit_dataset_samples,
            fp8=self.fp8,
            split=self.split,
            dataset_name=self.dataset_name,
            padding=self.padding,
            truncation=self.truncation,
            chat_template=self.chat_template,
            mask_generation_prompt=self.mask_generation_prompt,
        )
