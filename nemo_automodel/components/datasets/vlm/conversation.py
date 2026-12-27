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

"""Raw conversation records shared by VLM builders, tokenization, and packing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias, TypedDict

import torch
from PIL import Image

# Conversation content includes JSON media metadata and lazily decoded images.
MediaValue: TypeAlias = (
    str | int | float | bool | None | bytes | Image.Image | torch.Tensor | list["MediaValue"] | dict[str, "MediaValue"]
)


class _RequiredMessageFields(TypedDict):
    """The fields every message has."""

    role: str
    content: str | list[dict[str, MediaValue]]


class ConversationMessage(_RequiredMessageFields, total=False):
    """A role and its text or structured media content, with optional chat fields."""

    reasoning_content: str
    tool_calls: list[dict[str, MediaValue]]
    name: str
    tool_call_id: str
    # Whether an assistant message is trained. Unset on every message, all of them are.
    train_on_message: bool


class ConversationSample(TypedDict, total=False):
    """Raw conversation with optional media metadata and token estimate."""

    conversation: list[ConversationMessage]
    mm_inputs_meta: dict[str, MediaValue]
    _text_tokens: int
    data_augment: bool
    # Seeds this sample's image augmentation; unset, the sample's index in the dataset does.
    augment_key: int
    train_on_last_turn_only: bool
    # Extra keyword arguments for this sample's chat template, such as tools or reasoning_effort.
    chat_template_kwargs: dict[str, MediaValue]


def has_loss_flags(conversation: Sequence[ConversationMessage | Mapping[str, MediaValue]]) -> bool:
    """Return whether any message chooses, with ``train_on_message``, if it is trained."""
    return any(message.get("train_on_message") is not None for message in conversation)


def validate_loss_flags(conversation: Sequence[ConversationMessage | Mapping[str, MediaValue]]) -> None:
    """Check a conversation's optional ``train_on_message`` flags.

    The rules are NeMo-RL's for explicit assistant loss: once any message has the flag,
    every assistant message needs one, so that no turn is trained or masked by accident.

    Args:
        conversation: Chat messages, each with a ``role``.

    Raises:
        ValueError: An assistant message lacks a boolean flag, another role's message is
            flagged for training, or no message is trained.
    """
    if not has_loss_flags(conversation):
        return
    trained = False
    for index, message in enumerate(conversation):
        flag = message.get("train_on_message")
        if message.get("role") == "assistant":
            if not isinstance(flag, bool):
                raise ValueError(
                    f"message {index}: every assistant message needs a boolean 'train_on_message' "
                    f"when any message has one, got {flag!r}"
                )
            trained = trained or flag
        elif flag is not None and flag is not False:
            raise ValueError(f"message {index}: 'train_on_message' is only for assistant messages")
    if not trained:
        raise ValueError("no assistant message has 'train_on_message' set to true")
