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

"""Inkling2Processor renders through the checkpoint's published template when asked to."""

from pathlib import Path

import pytest
from jinja2.exceptions import TemplateError
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapper
from nemo_automodel.components.datasets.vlm.fake_image import inject_fake_image
from nemo_automodel.components.models.inkling2.processing import Inkling2Processor

pytestmark = pytest.mark.cpu_only

# A small template in the published grammar: a thinking-effort system line before the
# first non-system message, reasoning blocks, one image-body placeholder per image, and
# whole assistant messages inside the generation span.
PUBLISHED_STYLE_TEMPLATE = """
{%- set levels = {"medium": "0.7", "high": "0.9"} -%}
{%- macro effort() -%}
{%- set level = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else "high" -%}
{%- if level not in levels -%}{{- raise_exception("Unknown reasoning_effort: " ~ level) -}}{%- endif -%}
{{- "<|message_system|><|content_text|>Thinking effort level: " ~ levels[level] ~ "<|end_message|>" -}}
{%- endmacro -%}
{%- set heads = {"user": "<|message_user|>", "assistant": "<|message_model|>",
                 "system": "<|message_system|>", "tool": "<|message_tool|>"} -%}
{%- set state = namespace(effort=false) -%}
{%- for message in messages -%}
{%- if not state.effort and message.role != "system" -%}{{- effort() -}}{%- set state.effort = true -%}{%- endif -%}
{%- set head = heads[message.role] -%}
{%- set body -%}
{%- if message.reasoning_content is defined and message.reasoning_content -%}
{{- head ~ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}
{%- endif -%}
{%- if message.content is string -%}
{{- head ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}
{%- else -%}
{%- for part in message.content -%}
{%- if part.type == "text" -%}{{- head ~ "<|content_text|>" ~ part.text ~ "<|end_message|>" -}}
{%- else -%}{{- head ~ "<|content_image|><|unused_200054|><|end_message|>" -}}{%- endif -%}
{%- endfor -%}
{%- endif -%}
{%- if message.role == "assistant" -%}{{- "<|content_model_end_sampling|>" -}}{%- endif -%}
{%- endset -%}
{%- if message.role == "assistant" -%}{%- generation -%}{{- body -}}{%- endgeneration -%}{%- else -%}{{- body -}}{%- endif -%}
{%- endfor -%}
"""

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


def _tokenizer(template: str | None = PUBLISHED_STYLE_TEMPLATE) -> PreTrainedTokenizerFast:
    """Offline tokenizer with the released control-token IDs and the published template's controls."""
    controls = {
        "<|message_user|>": 200000,
        "<|message_model|>": 200001,
        "<|message_system|>": 200002,
        "<|message_tool|>": 200003,
        "<|content_text|>": 200004,
        "<|content_image|>": 200005,
        "<|content_model_end_sampling|>": 200006,
        "<|content_thinking|>": 200007,
        "<|end_message|>": 200010,
        "<|unused_200054|>": 200054,
    }
    words = ["[UNK]", "Thinking", "effort", "level:", "0.7", "0.9", "describe", "this", "image", "a", "red", "square"]
    words += ["think", "hard", "done"]
    core = Tokenizer(models.WordLevel({**{word: i for i, word in enumerate(words)}, **controls}, unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    core.add_special_tokens(list(controls))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, unk_token="[UNK]")
    tokenizer.chat_template = template
    return tokenizer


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


def test_published_template_renders_effort_reasoning_and_every_image_body() -> None:
    processor = Inkling2Processor(_tokenizer(), released_chat_template=True, reasoning_effort="medium")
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
    default = Inkling2Processor(_tokenizer(), released_chat_template=True)
    assert _tokens(default, conversation)[0][5] == "0.9"
    processor = Inkling2Processor(_tokenizer(), released_chat_template=True, reasoning_effort="high")
    assert _tokens(processor, conversation, reasoning_effort="medium")[0][5] == "0.7"
    # Without the opt-in the built-in template renders: no effort line, headers not trained.
    tokens, result = _tokens(Inkling2Processor(_tokenizer()), conversation)
    assert tokens[0] == "<|message_user|>" and "Thinking" not in tokens
    trained = result["input_ids"][0][result["assistant_masks"][0].bool()].tolist()
    assert processor.tokenizer.convert_ids_to_tokens(trained)[0] == "a"


@pytest.mark.parametrize("form", ["recorded size", "file", "fake image"])
def test_published_template_estimate_matches_tokenization(tmp_path: Path, form: str) -> None:
    processor = Inkling2Processor(_tokenizer(), released_chat_template=True, reasoning_effort="medium")
    image = Image.new("RGB", (81, 41), (200, 30, 30))
    if form == "fake image":
        conversation, _ = inject_fake_image(
            [{"role": "user", "content": "describe this image"}, {"role": "assistant", "content": "done"}], processor
        )
        estimated = rendered = conversation
    else:
        rendered = _conversation(image)
        estimated = _conversation(str(tmp_path / "missing.png"))
        estimated[0]["content"][0].update(height=41, width=81)
        if form == "file":
            image.save(tmp_path / "image.png")
            estimated = _conversation(str(tmp_path / "image.png"))
    _, result = _tokens(processor, rendered)
    assert processor.estimate_packed_tokens(estimated) == (
        result["input_ids"].shape[1],
        int(result["mm_token_type_ids"].sum()),
    )


def test_pretokenized_wrapper_supervises_whole_model_messages() -> None:
    processor = Inkling2Processor(_tokenizer(), released_chat_template=True)
    conversation = _conversation(Image.new("RGB", (81, 41), (200, 30, 30)))
    sample = PreTokenizedDatasetWrapper(
        [{"conversation": conversation}], processor, inject_fake_images=False, max_retries=1
    )[0]
    ids, labels = sample["input_ids"].reshape(-1), sample["labels"].reshape(-1)
    targets = labels[labels != -100].tolist()
    assert processor.tokenizer.convert_ids_to_tokens(targets) == MODEL_TURN
    assert int(sample["mm_token_type_ids"].sum()) == 6 and ids.numel() == labels.numel()


def test_from_pretrained_uses_the_checkpoint_template(tmp_path: Path) -> None:
    _tokenizer().save_pretrained(tmp_path)
    assert (tmp_path / "chat_template.jinja").is_file()
    processor = Inkling2Processor.from_pretrained(tmp_path, released_chat_template=True, reasoning_effort="medium")
    tokens, result = _tokens(processor, _conversation(Image.new("RGB", (81, 41))))
    assert tokens[5] == "0.7" and int(result["mm_token_type_ids"].sum()) == 6
    assert Inkling2Processor.from_pretrained(tmp_path).released_chat_template is False


def test_saved_template_renders_served_conversations_as_published(tmp_path: Path) -> None:
    # Checkpoints save the processor's tokenizer, whose template is the expanded one.
    Inkling2Processor(_tokenizer(), released_chat_template=True).tokenizer.save_pretrained(tmp_path)
    saved = (tmp_path / "chat_template.jinja").read_text()
    assert saved != PUBLISHED_STYLE_TEMPLATE
    served = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "describe this image"}]},
        {"role": "assistant", "content": "a red square", "reasoning_content": "think hard"},
    ]
    published = _tokenizer().apply_chat_template(served, tokenize=False, reasoning_effort="medium")
    assert (
        _tokenizer(template=saved).apply_chat_template(served, tokenize=False, reasoning_effort="medium") == published
    )


def test_published_template_settings_are_checked() -> None:
    with pytest.raises(TemplateError, match="Unknown reasoning_effort"):
        Inkling2Processor(_tokenizer(), released_chat_template=True, reasoning_effort="extreme")
    with pytest.raises(ValueError, match="needs released_chat_template"):
        Inkling2Processor(_tokenizer(), reasoning_effort="high")
    with pytest.raises(ValueError, match="needs the checkpoint's chat template"):
        Inkling2Processor(_tokenizer(template=None), released_chat_template=True)
    single_quoted = PUBLISHED_STYLE_TEMPLATE.replace(
        '"<|content_image|><|unused_200054|><|end_message|>"', "'<|content_image|><|unused_200054|><|end_message|>'"
    )
    with pytest.raises(ValueError, match="does not render images as the published"):
        Inkling2Processor(_tokenizer(template=single_quoted), released_chat_template=True)

    processor = Inkling2Processor(_tokenizer(), released_chat_template=True)
    image = Image.new("RGB", (40, 40))
    system_image = [{"role": "system", "content": [{"type": "image", "image": image}]}, *_conversation(image)]
    with pytest.raises(ValueError, match="images only in user and tool messages"):
        processor.apply_chat_template(system_image)
    tool_turn = [*_conversation(image, reasoning=None), {"role": "tool", "content": "done"}]
    assert processor.apply_chat_template(tool_turn).endswith("<|message_tool|><|content_text|>done<|end_message|>")
    with pytest.raises(ValueError, match="image-body placeholder"):
        processor.apply_chat_template(_conversation(image, reasoning="<|unused_200054|>"))
