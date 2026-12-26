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

"""Assistant messages with train_on_message false stay in Inkling2's input but get no loss."""

import pytest
import torch

from nemo_automodel.components.datasets.vlm.collate_fns import (
    UnsupportedTurnSelectionError,
    default_collate_fn,
    make_robust_collate,
)
from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapper
from nemo_automodel.components.models.inkling2 import processing
from nemo_automodel.components.models.inkling2.processing import Inkling2Processor

from .test_multimodal import released_tokenizer

pytestmark = pytest.mark.cpu_only

END = ["<|end_message|>", "<|content_model_end_sampling|>"]


def _turn(word: str) -> list[str]:
    return ["<|message_model|>", "<|content_text|>", word, *END]


def _conversation(*flags: bool | None) -> list[dict]:
    """Two adjacent assistant messages, a user message and a third assistant message."""
    words = ["hello", "red", "square"]
    answers = [
        {"role": "assistant", "content": word} | ({} if flag is None else {"train_on_message": flag})
        for word, flag in zip(words, flags, strict=True)
    ]
    return [{"role": "user", "content": "describe"}, *answers[:2], {"role": "user", "content": "there"}, answers[2]]


def _sample(processor: Inkling2Processor, example: dict) -> dict[str, torch.Tensor]:
    return PreTokenizedDatasetWrapper([example], processor, inject_fake_images=True, max_retries=1)[0]


def _targets(processor: Inkling2Processor, labels: torch.Tensor) -> list[str]:
    return processor.tokenizer.convert_ids_to_tokens(labels[labels != -100].tolist())


@pytest.mark.parametrize(
    "flags", [(True, False, False), (False, True, False), (False, True, True), (True, False, True), (True, True, True)]
)
def test_only_flagged_messages_are_trained(flags: tuple[bool, ...]) -> None:
    processor = Inkling2Processor(released_tokenizer())
    expected = [token for word, flag in zip(["hello", "red", "square"], flags) if flag for token in _turn(word)]
    example = {"conversation": _conversation(*flags)}
    sample, plain = _sample(processor, example), _sample(processor, {"conversation": _conversation(None, None, None)})
    assert _targets(processor, sample["labels"]) == expected
    # The flags change nothing the model reads, nor the length packing plans with.
    assert torch.equal(sample["input_ids"], plain["input_ids"])
    assert processor.estimate_packed_tokens(example["conversation"]) == processor.estimate_packed_tokens(
        _conversation(None, None, None)
    )
    batch = default_collate_fn([example, {"conversation": _conversation(None, None, None)}], processor)
    assert _targets(processor, batch["labels"][0]) == expected
    assert _targets(processor, batch["labels"][1]) == _turn("hello") + _turn("red") + _turn("square")


def test_reasoning_and_tool_calls_follow_their_message() -> None:
    processor = Inkling2Processor(released_tokenizer())
    call = {"type": "function", "function": {"name": "done", "arguments": {}}}
    conversation = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "", "reasoning_content": "think", "tool_calls": [call]},
        {"role": "tool", "name": "done", "content": "red"},
        {"role": "assistant", "content": "square"},
    ]
    for trained in (1, 3):
        for index in (1, 3):
            conversation[index]["train_on_message"] = index == trained
        targets = _targets(processor, _sample(processor, {"conversation": conversation})["labels"])
        if trained == 3:
            assert targets == _turn("square")
        else:
            assert "think" in targets and "<|content_invoke_tool_json|>" in targets and "square" not in targets


def test_last_turn_only_is_exact_for_adjacent_messages_and_overrides_flags() -> None:
    processor = Inkling2Processor(released_tokenizer())
    for conversation in (_conversation(None, None, None)[:3], _conversation(True, False, False)[:3]):
        example = {"conversation": conversation, "train_on_last_turn_only": True}
        before = [dict(message) for message in conversation]
        assert _targets(processor, _sample(processor, example)["labels"]) == _turn("red")
        assert _targets(processor, default_collate_fn([example], processor)["labels"][0]) == _turn("red")
        assert conversation == before


def test_a_null_flag_means_unset() -> None:
    # Table formats fill a field missing from some records with null.
    processor = Inkling2Processor(released_tokenizer())
    conversation = [{**message, "train_on_message": None} for message in _conversation(None, None, None)]
    targets = _targets(processor, _sample(processor, {"conversation": conversation})["labels"])
    assert targets == _turn("hello") + _turn("red") + _turn("square")


def test_a_template_without_flags_stops_instead_of_replacing_samples() -> None:
    template = processing._PUBLISHED_CHAT_TEMPLATE.replace(
        processing._PUBLISHED_IMAGE_PART, processing._EXPANDED_IMAGE_PART
    )
    processor = Inkling2Processor(released_tokenizer(), chat_template=template)
    raw = [{"conversation": _conversation(True, False, True)}, {"conversation": _conversation(None, None, None)}]
    wrapper = PreTokenizedDatasetWrapper(raw, processor, max_retries=10)
    with pytest.raises(UnsupportedTurnSelectionError, match="does not read it"):
        wrapper[0]
    with pytest.raises(UnsupportedTurnSelectionError, match="does not read it"):
        make_robust_collate(raw, lambda batch: default_collate_fn(batch, processor))(raw[:1])
    assert _targets(processor, wrapper[1]["labels"])
