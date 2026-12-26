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

"""Inkling2Processor renders conversations through Inkling-2's published chat template."""

import hashlib
from pathlib import Path

import pytest
import torch
from jinja2.exceptions import TemplateError
from PIL import Image

from nemo_automodel.components.datasets.vlm.collate_fns import default_collate_fn
from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapper
from nemo_automodel.components.datasets.vlm.fake_image import inject_fake_image
from nemo_automodel.components.models.inkling2 import processing
from nemo_automodel.components.models.inkling2.processing import Inkling2Processor

from .test_multimodal import released_tokenizer

pytestmark = pytest.mark.cpu_only

# Git blob ID of chat_template.jinja in thinkingmachines/Inkling-2-Mini, revision 5703cc2.
PUBLISHED_TEMPLATE_BLOB = "cae99e08917fe3d9ff21551a7c9a835981c69032"  # pragma: allowlist secret

MODEL_TURN = [
    "<|message_model|>",
    "<|content_thinking|>",
    "think",
    "hard",
    "<|end_message|>",
    "<|message_model|>",
    "<|content_text|>",
    "a",
    "red",
    "square",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
]


def _conversation(image, reasoning: str | None = "think hard") -> list[dict]:
    answer = {"role": "assistant", "content": [{"type": "text", "text": "a red square"}]}
    if reasoning is not None:
        answer["reasoning_content"] = reasoning
    return [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": "describe this image"}],
        },
        answer,
    ]


def _tokens(processor: Inkling2Processor, conversation: list[dict], **kwargs) -> tuple[list[str], dict]:
    result = processor.apply_chat_template(
        conversation, tokenize=True, return_dict=True, return_tensors="pt", return_assistant_tokens_mask=True, **kwargs
    )
    return processor.tokenizer.convert_ids_to_tokens(result["input_ids"][0].tolist()), result


def test_template_is_the_published_one_with_expanded_image_bodies() -> None:
    published = processing._PUBLISHED_CHAT_TEMPLATE.encode()
    blob = hashlib.sha1(b"blob %d\0" % len(published) + published, usedforsecurity=False).hexdigest()
    assert blob == PUBLISHED_TEMPLATE_BLOB
    assert processing._PUBLISHED_CHAT_TEMPLATE.count(processing._PUBLISHED_IMAGE_PART) == 1
    assert processing._PUBLISHED_IMAGE_PART not in processing._CHAT_TEMPLATE
    assert processing._PUBLISHED_CHAT_TEMPLATE.count(processing._PUBLISHED_SPAN_CONDITION) == 1
    assert processing._PUBLISHED_SPAN_CONDITION not in processing._CHAT_TEMPLATE
    processor = Inkling2Processor(released_tokenizer())
    assert processor.chat_template == processor.tokenizer.chat_template == processing._CHAT_TEMPLATE


def test_template_renders_served_conversations_as_published() -> None:
    # Checkpoints save the processor's tokenizer, so its template also serves. Served
    # image parts carry no num_tokens and render one placeholder, as published.
    tokenizer = released_tokenizer()
    served = [
        {"role": "system", "content": "done"},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "describe this image"}]},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "think hard",
            "tool_calls": [{"id": "1", "function": {"name": "red", "arguments": {"a": 1}}}],
        },
        {"role": "tool", "tool_call_id": "1", "content": [{"type": "image"}, {"type": "text", "text": "square"}]},
        {"role": "assistant", "content": "a red square"},
    ]
    tools = [{"type": "function", "function": {"name": "red", "description": "a", "parameters": {}}}]
    for effort in (None, "medium", 0):
        options = {"tokenize": False, "tools": tools, "reasoning_effort": effort}
        published = tokenizer.apply_chat_template(served, chat_template=processing._PUBLISHED_CHAT_TEMPLATE, **options)
        assert published.count("<|unused_200054|>") == 2 and "<|message_tool|>red" in published
        assert tokenizer.apply_chat_template(served, chat_template=processing._CHAT_TEMPLATE, **options) == published


def test_renders_effort_reasoning_and_every_image_body() -> None:
    processor = Inkling2Processor(released_tokenizer(), reasoning_effort="medium")
    tokens, result = _tokens(processor, _conversation(Image.new("RGB", (81, 41), (200, 30, 30))))

    effort = ["<|message_system|>", "<|content_text|>", "Thinking", "effort", "level:", "0.7", "<|end_message|>"]
    # 41 x 81 pixels is 2 x 3 patches; the bodies take the image token ID once rendered.
    image = ["<|message_user|>", "<|content_image|>", *["<|content_image|>"] * 6, "<|end_message|>"]
    prompt = ["<|message_user|>", "<|content_text|>", "describe", "this", "image", "<|end_message|>"]
    assert tokens == [*effort, *image, *prompt, *MODEL_TURN]
    assert int(result["mm_token_type_ids"].sum()) == 6 and result["pixel_values"].shape[0] == 6
    # Whole model messages are supervised, headers and the reasoning block included.
    trained = result["input_ids"][0][result["assistant_masks"][0].bool()].tolist()
    assert processor.tokenizer.convert_ids_to_tokens(trained) == MODEL_TURN


def test_processor_effort_applies_unless_a_call_sets_one() -> None:
    conversation = _conversation(Image.new("RGB", (40, 40)), reasoning=None)
    assert _tokens(Inkling2Processor(released_tokenizer()), conversation)[0][5] == "0.9"
    processor = Inkling2Processor(released_tokenizer(), reasoning_effort="medium")
    assert _tokens(processor, conversation)[0][5] == "0.7"
    assert _tokens(processor, conversation, reasoning_effort="high")[0][5] == "0.9"
    # A call's explicit None also wins, leaving the template's default.
    assert _tokens(processor, conversation, reasoning_effort=None)[0][5] == "0.9"
    assert _tokens(Inkling2Processor(released_tokenizer(), reasoning_effort="none"), conversation)[0][5] == "0"
    # Packing estimates render at the processor's effort too. Every level is one token
    # in this tokenizer, so an unknown level shows that the estimate passes it.
    processor.reasoning_effort = "extreme"
    with pytest.raises(TemplateError, match="Unknown reasoning_effort"):
        processor.estimate_packed_tokens(conversation)


@pytest.mark.parametrize("form", ["recorded size", "file", "tool image", "fake image"])
def test_estimate_matches_tokenization(tmp_path: Path, form: str) -> None:
    processor = Inkling2Processor(released_tokenizer(), reasoning_effort="medium")
    image = Image.new("RGB", (81, 41), (200, 30, 30))
    image.save(tmp_path / "image.png")
    if form == "fake image":
        conversation, _ = inject_fake_image(
            [{"role": "user", "content": "describe this image"}, {"role": "assistant", "content": "done"}], processor
        )
        estimated = rendered = conversation
    else:
        rendered, estimated = _conversation(image), _conversation(str(tmp_path / "image.png"))
        if form == "recorded size":
            estimated = _conversation(str(tmp_path / "missing.png"))
            estimated[0]["content"][0].update(height=41, width=81)
        elif form == "tool image":
            rendered.append({"role": "tool", "content": [{"type": "image", "image": image}]})
            estimated.append({"role": "tool", "content": [{"type": "image", "image": str(tmp_path / "image.png")}]})
    _, result = _tokens(processor, rendered)
    assert processor.estimate_packed_tokens(estimated) == (
        result["input_ids"].shape[1],
        int(result["mm_token_type_ids"].sum()),
    )


def test_pretokenized_wrapper_supervises_whole_model_messages() -> None:
    processor = Inkling2Processor(released_tokenizer())
    conversation = _conversation(Image.new("RGB", (81, 41), (200, 30, 30)))
    sample = PreTokenizedDatasetWrapper(
        [{"conversation": conversation}], processor, inject_fake_images=False, max_retries=1
    )[0]
    ids, labels = sample["input_ids"].reshape(-1), sample["labels"].reshape(-1)
    targets = labels[labels != -100].tolist()
    assert processor.tokenizer.convert_ids_to_tokens(targets) == MODEL_TURN
    assert int(sample["mm_token_type_ids"].sum()) == 6 and ids.numel() == labels.numel()


def test_from_pretrained_renders_through_the_published_template(tmp_path: Path) -> None:
    # Inkling-2-Mini-Base has no chat template; a checkpoint's own template is replaced.
    released_tokenizer().save_pretrained(tmp_path / "none")
    assert not (tmp_path / "none" / "chat_template.jinja").exists()
    other = released_tokenizer()
    other.chat_template = "{{ messages[0].role }}"
    other.save_pretrained(tmp_path / "other")
    for path in (tmp_path / "none", tmp_path / "other"):
        processor = Inkling2Processor.from_pretrained(path, reasoning_effort="medium", effort_without_reasoning=0)
        assert processor.chat_template == processing._CHAT_TEMPLATE
        tokens, result = _tokens(processor, _conversation(Image.new("RGB", (81, 41))))
        assert tokens[5] == "0.7" and int(result["mm_token_type_ids"].sum()) == 6
        assert _tokens(processor, _conversation(Image.new("RGB", (40, 40)), reasoning=None))[0][5] == "0"


def test_effort_without_reasoning_follows_each_conversation() -> None:
    processor = Inkling2Processor(released_tokenizer(), reasoning_effort="high", effort_without_reasoning=0)
    image = Image.new("RGB", (40, 40))
    assert _tokens(processor, _conversation(image))[0][5] == "0.9"
    assert _tokens(processor, _conversation(image, reasoning=None))[0][5] == "0"
    # Whitespace is no reasoning; reasoning in any assistant message counts.
    assert _tokens(processor, _conversation(image, reasoning=" \n"))[0][5] == "0"
    later = [{"role": "user", "content": "describe this image"}, {"role": "assistant", "content": "done"}]
    assert _tokens(processor, [*_conversation(image), *later])[0][5] == "0.9"
    # A call's own level applies to every conversation.
    assert _tokens(processor, _conversation(image, reasoning=None), reasoning_effort="medium")[0][5] == "0.7"
    # Unset, conversations without reasoning render at reasoning_effort like the rest.
    uniform = Inkling2Processor(released_tokenizer(), reasoning_effort="high")
    assert _tokens(uniform, _conversation(image, reasoning=None))[0][5] == "0.9"


def test_mixed_batch_renders_each_conversation_at_its_level() -> None:
    processor = Inkling2Processor(released_tokenizer(), reasoning_effort="high", effort_without_reasoning=0)
    reasoned = _conversation(Image.new("RGB", (81, 41), (200, 30, 30)))
    plain = _conversation(Image.new("RGB", (40, 40), (30, 30, 200)), reasoning=None)
    batch = processor.apply_chat_template(
        [reasoned, plain],
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        return_assistant_tokens_mask=True,
        processor_kwargs={"padding": True},
    )
    # Each row is its conversation rendered alone, right-padded; images keep their order.
    for row, conversation in enumerate((reasoned, plain)):
        alone = _tokens(processor, conversation)[1]
        length = alone["input_ids"].shape[1]
        for key in ("input_ids", "attention_mask", "mm_token_type_ids", "assistant_masks"):
            torch.testing.assert_close(batch[key][row, :length], alone[key][0], rtol=0, atol=0)
            fill = processor.tokenizer.pad_token_id if key == "input_ids" else 0
            assert torch.all(batch[key][row, length:] == fill)
    assert batch["image_grid_thw"].tolist() == [[1, 2, 3], [1, 1, 1]] and batch["pixel_values"].shape[0] == 7
    rendered = processor.apply_chat_template([reasoned, plain])
    assert ["level: 0.9" in rendered[0], "level: 0<" in rendered[1]] == [True, True]

    # The collator gets the same rows, at the longest length or at max_length.
    collated = default_collate_fn([{"conversation": reasoned}, {"conversation": plain}], processor=processor)
    torch.testing.assert_close(collated["input_ids"], batch["input_ids"][:, :-1], rtol=0, atol=0)
    padded = default_collate_fn([{"conversation": reasoned}, {"conversation": plain}], processor, max_length=64)
    assert padded["input_ids"].shape == (2, 63)
    with pytest.raises(ValueError, match="different lengths need padding"):
        processor.apply_chat_template([reasoned, plain], tokenize=True, return_tensors="pt")


@pytest.mark.parametrize("reasoning", ["think hard", None])
def test_estimate_uses_the_conversation_level(reasoning: str | None) -> None:
    processor = Inkling2Processor(released_tokenizer(), reasoning_effort="high", effort_without_reasoning=0)
    conversation = _conversation(Image.new("RGB", (81, 41)), reasoning=reasoning)
    sample = PreTokenizedDatasetWrapper(
        [{"conversation": conversation}], processor, inject_fake_images=False, max_retries=1
    )[0]
    assert processor.estimate_packed_tokens(conversation) == (sample["input_ids"].numel(), 6)
    # Every level is one token in this tokenizer, so an unknown level for conversations
    # without reasoning shows which conversations the estimate renders at it.
    processor.effort_without_reasoning = "extreme"
    if reasoning is None:
        with pytest.raises(TemplateError, match="Unknown reasoning_effort"):
            processor.estimate_packed_tokens(conversation)
    else:
        assert processor.estimate_packed_tokens(conversation)[1] == 6


def test_messages_and_settings_are_checked() -> None:
    with pytest.raises(TemplateError, match="Unknown reasoning_effort"):
        Inkling2Processor(released_tokenizer(), reasoning_effort="extreme")
    with pytest.raises(TemplateError, match="Unknown reasoning_effort"):
        Inkling2Processor(released_tokenizer(), effort_without_reasoning="extreme")
    # The published template unchanged writes one placeholder per image, not its patches.
    with pytest.raises(ValueError, match="num_tokens image-body placeholders"):
        Inkling2Processor(released_tokenizer(), chat_template=processing._PUBLISHED_CHAT_TEMPLATE)

    processor = Inkling2Processor(released_tokenizer())
    image = Image.new("RGB", (40, 40))
    for role in ("system", "assistant"):
        misplaced = [{"role": role, "content": [{"type": "image", "image": image}]}, *_conversation(image)]
        with pytest.raises(ValueError, match="images only in user and tool messages"):
            processor.apply_chat_template(misplaced)
    with pytest.raises(ValueError, match="user, assistant, system and tool roles"):
        processor.apply_chat_template([{"role": "developer", "content": "done"}, *_conversation(image)])
    tool_turn = [*_conversation(image, reasoning=None), {"role": "tool", "content": "done"}]
    assert processor.apply_chat_template(tool_turn).endswith("<|message_tool|><|content_text|>done<|end_message|>")
    with pytest.raises(ValueError, match="image-body placeholder"):
        processor.apply_chat_template(_conversation(image, reasoning="<|unused_200054|>"))
