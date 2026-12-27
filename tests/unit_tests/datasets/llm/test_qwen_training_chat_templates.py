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

"""The Qwen training chat templates add no whitespace to the turns that the released templates render."""

from pathlib import Path

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

EXAMPLES = Path(__file__).parents[4] / "examples"
TEMPLATES = [
    "llm_finetune/qwen/qwen3_tulu3_chat_template.jinja",
    "convergence/tulu3/models/qwen3-4b/chat_template.jinja",
    "convergence/tulu3/models/qwen3-moe-30b/chat_template.jinja",
    "long_context_validation/qwen3_32b/qwen3_coderforge_chat_template.jinja",
    "llm_finetune/agent/qwen2_5_synthtraces_chat_template.jinja",
]
CALL = {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
CONVERSATION = [
    ({"role": "user", "content": "Hi"}, "Hi"),
    ({"role": "assistant", "content": "Hello!"}, "Hello!"),
    ({"role": "user", "content": "Weather?"}, "Weather?"),
    (
        {"role": "assistant", "content": "", "reasoning_content": "Look it up.", "tool_calls": [CALL]},
        "<think>\nLook it up.\n</think>\n\n"
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>',
    ),
    ({"role": "user", "content": "Thanks"}, "Thanks"),
    (
        {"role": "assistant", "content": "Welcome!", "reasoning_content": "Be polite."},
        "<think>\nBe polite.\n</think>\n\nWelcome!",
    ),
]


@pytest.mark.parametrize("template", TEMPLATES)
def test_qwen_training_template_adds_no_whitespace(template: str) -> None:
    chat_template = (EXAMPLES / template).read_text()
    messages = [message for message, _ in CONVERSATION]
    [rendered], [spans] = render_jinja_template(
        conversations=[messages], chat_template=chat_template, return_assistant_tokens_mask=True
    )
    assert rendered == "".join(f"<|im_start|>{m['role']}\n{text}<|im_end|>\n" for m, text in CONVERSATION)
    answers = [f"{text}<|im_end|>\n" for message, text in CONVERSATION if message["role"] == "assistant"]
    assert "".join(rendered[start:end] for start, end in spans) == "".join(answers)

    # At inference the model continues the generation prompt, so a training turn has to start with it.
    [prompt], _ = render_jinja_template(
        conversations=[messages[:1]], chat_template=chat_template, add_generation_prompt=True
    )
    assert rendered.startswith(prompt + "Hello!")
