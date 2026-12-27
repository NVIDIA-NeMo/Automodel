# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Training chat templates for GLM-4.5/4.6, GLM-4.7/5, GLM-5.1, GLM-5.2, and GLM-5.3.

GLM ends each assistant turn with the next role token (``<|user|>``, ``<|observation|>``, or
``<|system|>``) and renders nothing after the final turn in the released templates, so
``ChatDataset`` never supervises a stop token. Each training template renders byte-identically
to its released counterpart, appends the stop token after the final assistant turn, and marks
every assistant span together with its stop token via ``{%- generation -%}``.

Hardcoded ``released`` strings below match the official Hugging Face templates:
- ``zai-org/GLM-4.5`` / ``GLM-4.5-Air`` / ``GLM-4.6`` (``cbb2c7cfb52fa128a9660cb1a7a78e017899e115``)
- ``zai-org/GLM-4.7`` / ``GLM-4.7-Flash`` / ``GLM-5`` (``602d01efcdd332c5238ca4bcede555defbe83eb7``)
- ``zai-org/GLM-5.1`` (``26e1bd6e011feb778d25ae34b09b07074139d92d``)
- ``zai-org/GLM-5.2`` (``cf457fa734ab149ffef225f80893eb38c6ff5cdc``)
- ``zai-org/GLM-5.3`` (``ba32f8c19c8738e2c57c71798c601d477a7bf844``)
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Required, TypedDict

import pytest
import yaml
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from transformers import PreTrainedTokenizerFast
from transformers.utils.chat_template_utils import render_jinja_template

from nemo_automodel.components.datasets.llm import formatting_utils

pytestmark = pytest.mark.cpu_only


class FunctionCall(TypedDict):
    name: str
    arguments: dict[str, str]


class ToolCall(TypedDict):
    type: str
    id: str
    function: FunctionCall


class ContentPart(TypedDict, total=False):
    type: str
    text: str
    image_url: str
    output: str


class ChatMessage(TypedDict, total=False):
    role: Required[str]
    content: str | list[ContentPart]
    reasoning_content: str
    tool_calls: list[ToolCall]
    tool_call_id: str


@dataclass(frozen=True)
class TemplateCase:
    template_key: str
    name: str
    messages: Sequence[ChatMessage]
    released: str
    terminator: str
    expected_spans: list[str]
    template_kwargs: dict[str, bool] = field(default_factory=dict)


REPO_ROOT = Path(__file__).parents[4]
GLM_DIR = REPO_ROOT / "examples/llm_finetune/glm"
DSPARK_DIR = REPO_ROOT / "examples/speculative/dspark"

TEMPLATE_PATHS = {
    "glm4_5": GLM_DIR / "glm4_5_training_chat_template.jinja",
    "glm4_7": GLM_DIR / "glm4_7_training_chat_template.jinja",
    "glm5_1": GLM_DIR / "glm5_1_training_chat_template.jinja",
    "glm5_2": GLM_DIR / "glm5_2_training_chat_template.jinja",
    "glm5_3": GLM_DIR / "glm5_3_training_chat_template.jinja",
}

SOP = "[gMASK]<sop>"
EFFORT = "[gMASK]<sop><|system|>Reasoning Effort: Max"
SINGLE_TOOL: list[ToolCall] = [
    {"type": "function", "id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
]
PARALLEL_TOOLS: list[ToolCall] = [
    *SINGLE_TOOL,
    {"type": "function", "id": "c2", "function": {"name": "get_time", "arguments": {"tz": "UTC"}}},
]
TC_WEATHER = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"
TC_PARALLEL = TC_WEATHER + "<tool_call>get_time<arg_key>tz</arg_key><arg_value>UTC</arg_value></tool_call>"
TR_NOON_SUNNY = "<tool_response>noon</tool_response><tool_response>sunny</tool_response>"
TR_SUNNY_NOON = "<tool_response>sunny</tool_response><tool_response>noon</tool_response>"

TWO_TURN: list[ChatMessage] = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello there"},
    {"role": "user", "content": "bye"},
    {"role": "assistant", "content": "see you"},
]
REASONING_TWO_TURN: list[ChatMessage] = [
    {"role": "user", "content": "Q1"},
    {"role": "assistant", "content": "A1", "reasoning_content": "R1"},
    {"role": "user", "content": "Q2"},
    {"role": "assistant", "content": "A2", "reasoning_content": "R2"},
]
TOOL_FLOW: list[ChatMessage] = [
    {"role": "user", "content": "status?"},
    {"role": "assistant", "content": "", "tool_calls": PARALLEL_TOOLS},
    {"role": "tool", "tool_call_id": "c2", "content": "noon"},
    {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
    {"role": "assistant", "content": "Sunny at noon."},
]
ENDS_WITH_TOOL: list[ChatMessage] = [
    {"role": "user", "content": "weather?"},
    {"role": "assistant", "content": "checking", "tool_calls": SINGLE_TOOL},
]
SYSTEM_AFTER_ASSISTANT: list[ChatMessage] = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello"},
    {"role": "system", "content": "new rule"},
    {"role": "user", "content": "ok"},
    {"role": "assistant", "content": "done"},
]
PLAIN_ONE_TURN: list[ChatMessage] = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]
REASONED_ONE_TURN: list[ChatMessage] = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "ok", "reasoning_content": "r"},
]

CASES: list[TemplateCase] = [
    TemplateCase(
        "glm4_5",
        "plain_two_turn",
        TWO_TURN,
        SOP
        + "<|user|>\nhi<|assistant|>\n<think></think>\nhello there"
        + "<|user|>\nbye<|assistant|>\n<think></think>\nsee you",
        "<|user|>",
        ["\n<think></think>\nhello there<|user|>", "\n<think></think>\nsee you<|user|>"],
    ),
    TemplateCase(
        "glm4_5",
        "no_thinking_mode",
        TWO_TURN,
        SOP
        + "<|user|>\nhi/nothink<|assistant|>\n<think></think>\nhello there"
        + "<|user|>\nbye/nothink<|assistant|>\n<think></think>\nsee you",
        "<|user|>",
        ["\nhello there<|user|>", "\nsee you<|user|>"],
        {"enable_thinking": False},
    ),
    TemplateCase(
        "glm4_5",
        "reasoning_two_turn",
        REASONING_TWO_TURN,
        SOP + "<|user|>\nQ1<|assistant|>\n<think></think>\nA1<|user|>\nQ2<|assistant|>\n<think>R2</think>\nA2",
        "<|user|>",
        ["\n<think></think>\nA1<|user|>", "\n<think>R2</think>\nA2<|user|>"],
    ),
    TemplateCase(
        "glm4_5",
        "tool_call_and_list_output",
        [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "", "tool_calls": SINGLE_TOOL},
            {"role": "tool", "tool_call_id": "c1", "content": [{"output": "sunny"}]},
            {"role": "assistant", "content": "It is sunny."},
        ],
        SOP
        + "<|user|>\nweather?<|assistant|>\n<think></think>\n<tool_call>get_weather\n"
        + "<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>"
        + "<|observation|>\n<tool_response>\nsunny\n</tool_response>"
        + "<|assistant|>\n<think></think>\nIt is sunny.",
        "<|user|>",
        [
            "\n<think></think>\n<tool_call>get_weather\n<arg_key>city</arg_key>\n"
            "<arg_value>Paris</arg_value>\n</tool_call><|observation|>",
            "\n<think></think>\nIt is sunny.<|user|>",
        ],
    ),
    TemplateCase(
        "glm4_5",
        "ends_with_tool_call",
        ENDS_WITH_TOOL,
        SOP
        + "<|user|>\nweather?<|assistant|>\n<think></think>\nchecking\n<tool_call>get_weather\n"
        + "<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>",
        "<|observation|>",
        [
            "\n<think></think>\nchecking\n<tool_call>get_weather\n<arg_key>city</arg_key>\n"
            "<arg_value>Paris</arg_value>\n</tool_call><|observation|>"
        ],
    ),
    TemplateCase(
        "glm4_5",
        "system_after_assistant",
        SYSTEM_AFTER_ASSISTANT,
        SOP
        + "<|user|>\nhi<|assistant|>\n<think></think>\nhello<|system|>\nnew rule"
        + "<|user|>\nok<|assistant|>\n<think></think>\ndone",
        "<|user|>",
        ["\n<think></think>\nhello<|system|>", "\n<think></think>\ndone<|user|>"],
    ),
    TemplateCase(
        "glm4_7",
        "plain_two_turn",
        TWO_TURN,
        SOP + "<|user|>hi<|assistant|></think>hello there<|user|>bye<|assistant|></think>see you",
        "<|user|>",
        ["hello there<|user|>", "see you<|user|>"],
    ),
    TemplateCase(
        "glm4_7",
        "reasoning_two_turn",
        REASONING_TWO_TURN,
        SOP + "<|user|>Q1<|assistant|></think>A1<|user|>Q2<|assistant|><think>R2</think>A2",
        "<|user|>",
        ["A1<|user|>", "R2</think>A2<|user|>"],
    ),
    TemplateCase(
        "glm4_7",
        "tool_call",
        TOOL_FLOW,
        f"{SOP}<|user|>status?<|assistant|></think>{TC_PARALLEL}<|observation|>{TR_NOON_SUNNY}"
        "<|assistant|></think>Sunny at noon.",
        "<|user|>",
        [f"{TC_PARALLEL}<|observation|>", "Sunny at noon.<|user|>"],
    ),
    TemplateCase(
        "glm4_7",
        "ends_with_tool_call",
        ENDS_WITH_TOOL,
        f"{SOP}<|user|>weather?<|assistant|></think>checking{TC_WEATHER}",
        "<|observation|>",
        [f"checking{TC_WEATHER}<|observation|>"],
    ),
    TemplateCase(
        "glm4_7",
        "system_after_assistant",
        SYSTEM_AFTER_ASSISTANT,
        SOP + "<|user|>hi<|assistant|></think>hello<|system|>new rule<|user|>ok<|assistant|></think>done",
        "<|user|>",
        ["hello<|system|>", "done<|user|>"],
    ),
    TemplateCase(
        "glm5_1",
        "plain_two_turn",
        TWO_TURN,
        SOP + "<|user|>hi<|assistant|></think>hello there<|user|>bye<|assistant|><think></think>see you",
        "<|user|>",
        ["hello there<|user|>", "</think>see you<|user|>"],
    ),
    TemplateCase(
        "glm5_1",
        "no_thinking_mode",
        TWO_TURN,
        SOP + "<|user|>hi<|assistant|></think>hello there<|user|>bye<|assistant|></think>see you",
        "<|user|>",
        ["hello there<|user|>", "see you<|user|>"],
        {"enable_thinking": False},
    ),
    TemplateCase(
        "glm5_1",
        "reasoning_two_turn",
        REASONING_TWO_TURN,
        SOP + "<|user|>Q1<|assistant|></think>A1<|user|>Q2<|assistant|><think>R2</think>A2",
        "<|user|>",
        ["A1<|user|>", "R2</think>A2<|user|>"],
    ),
    TemplateCase(
        "glm5_1",
        "tool_call",
        TOOL_FLOW,
        f"{SOP}<|user|>status?<|assistant|><think></think>{TC_PARALLEL}<|observation|>{TR_NOON_SUNNY}"
        "<|assistant|><think></think>Sunny at noon.",
        "<|user|>",
        [f"</think>{TC_PARALLEL}<|observation|>", "</think>Sunny at noon.<|user|>"],
    ),
    TemplateCase(
        "glm5_1",
        "ends_with_tool_call",
        ENDS_WITH_TOOL,
        f"{SOP}<|user|>weather?<|assistant|><think></think>checking{TC_WEATHER}",
        "<|observation|>",
        [f"</think>checking{TC_WEATHER}<|observation|>"],
    ),
    TemplateCase(
        "glm5_2",
        "plain_two_turn",
        TWO_TURN,
        EFFORT + "<|user|>hi<|assistant|><think></think>hello there<|user|>bye<|assistant|><think></think>see you",
        "<|user|>",
        ["</think>hello there<|user|>", "</think>see you<|user|>"],
    ),
    TemplateCase(
        "glm5_2",
        "no_thinking_mode",
        TWO_TURN,
        SOP + "<|user|>hi<|assistant|><think></think>hello there<|user|>bye<|assistant|><think></think>see you",
        "<|user|>",
        ["hello there<|user|>", "see you<|user|>"],
        {"enable_thinking": False},
    ),
    TemplateCase(
        "glm5_2",
        "reasoning_two_turn",
        REASONING_TWO_TURN,
        EFFORT + "<|user|>Q1<|assistant|><think></think>A1<|user|>Q2<|assistant|><think>R2</think>A2",
        "<|user|>",
        ["</think>A1<|user|>", "R2</think>A2<|user|>"],
    ),
    TemplateCase(
        "glm5_2",
        "tool_call",
        TOOL_FLOW,
        f"{EFFORT}<|user|>status?<|assistant|><think></think>{TC_PARALLEL}<|observation|>{TR_NOON_SUNNY}"
        "<|assistant|><think></think>Sunny at noon.",
        "<|user|>",
        [f"</think>{TC_PARALLEL}<|observation|>", "</think>Sunny at noon.<|user|>"],
    ),
    TemplateCase(
        "glm5_2",
        "ends_with_tool_call",
        ENDS_WITH_TOOL,
        f"{EFFORT}<|user|>weather?<|assistant|><think></think>checking{TC_WEATHER}",
        "<|observation|>",
        [f"</think>checking{TC_WEATHER}<|observation|>"],
    ),
    TemplateCase(
        "glm5_2",
        "system_after_assistant",
        SYSTEM_AFTER_ASSISTANT,
        EFFORT
        + "<|user|>hi<|assistant|><think></think>hello<|system|>new rule<|user|>ok<|assistant|><think></think>done",
        "<|user|>",
        ["</think>hello<|system|>", "</think>done<|user|>"],
    ),
    TemplateCase(
        "glm5_3",
        "plain_two_turn",
        TWO_TURN,
        EFFORT + "<|user|>hi<|assistant|><think></think>hello there<|user|>bye<|assistant|><think></think>see you",
        "<|user|>",
        ["</think>hello there<|user|>", "</think>see you<|user|>"],
    ),
    TemplateCase(
        "glm5_3",
        "reasoning_keeps_history_by_default",
        REASONING_TWO_TURN,
        EFFORT + "<|user|>Q1<|assistant|><think>R1</think>A1<|user|>Q2<|assistant|><think>R2</think>A2",
        "<|user|>",
        ["R1</think>A1<|user|>", "R2</think>A2<|user|>"],
    ),
    TemplateCase(
        "glm5_3",
        "multimodal_reminder_and_tool_call",
        [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": "x"}, {"type": "text", "text": "status?"}],
            },
            *TOOL_FLOW[1:],
        ],
        EFFORT
        + "<|user|><reminder>You are unable to process this image because you don't have multi-modal input ability. "
        + f"Try different methods.</reminder>status?<|assistant|><think></think>{TC_PARALLEL}"
        + f"<|observation|>{TR_SUNNY_NOON}<|assistant|><think></think>Sunny at noon.",
        "<|user|>",
        [f"</think>{TC_PARALLEL}<|observation|>", "</think>Sunny at noon.<|user|>"],
    ),
    TemplateCase(
        "glm5_3",
        "ends_with_tool_call",
        ENDS_WITH_TOOL,
        f"{EFFORT}<|user|>weather?<|assistant|><think></think>checking{TC_WEATHER}",
        "<|observation|>",
        [f"</think>checking{TC_WEATHER}<|observation|>"],
    ),
    TemplateCase(
        "glm5_3",
        "system_after_assistant",
        SYSTEM_AFTER_ASSISTANT,
        EFFORT
        + "<|user|>hi<|assistant|><think></think>hello<|system|>new rule<|user|>ok<|assistant|><think></think>done",
        "<|user|>",
        ["</think>hello<|system|>", "</think>done<|user|>"],
    ),
]


def _render(
    template_key: str,
    messages: Sequence[ChatMessage],
    *,
    add_generation_prompt: bool = False,
    template_kwargs: dict[str, bool] | None = None,
) -> tuple[str, list[str]]:
    (rendered,), (spans,) = render_jinja_template(
        conversations=[list(messages)],
        chat_template=TEMPLATE_PATHS[template_key].read_text(encoding="utf-8"),
        return_assistant_tokens_mask=True,
        add_generation_prompt=add_generation_prompt,
        **(template_kwargs or {}),
    )
    return rendered, [rendered[start:end] for start, end in spans]


def _make_bytelevel_glm_tokenizer(chat_template: str) -> PreTrainedTokenizerFast:
    specials = [
        "[gMASK]",
        "<sop>",
        "<|endoftext|>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|observation|>",
        "<think>",
        "</think>",
    ]
    vocab = {tok: idx for idx, tok in enumerate(["<pad>", "<unk>", *specials])}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False)
    backend.decoder = ByteLevelDecoder()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|endoftext|>",
        pad_token="<pad>",
        unk_token="<unk>",
        additional_special_tokens=specials,
    )
    tok.chat_template = chat_template
    return tok


@pytest.mark.parametrize("template_key", list(TEMPLATE_PATHS))
def test_templates_take_the_generation_mask_path(template_key: str) -> None:
    template = TEMPLATE_PATHS[template_key].read_text(encoding="utf-8")
    assert formatting_utils.GENERATION_REGEX.search(template) is not None
    assert template.count("{%- generation -%}") == template.count("{%- endgeneration -%}") == 1


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c.template_key}-{c.name}")
def test_render_matches_released_template_plus_final_terminator(case: TemplateCase) -> None:
    rendered, spans = _render(case.template_key, case.messages, template_kwargs=case.template_kwargs)
    assert rendered == case.released + case.terminator
    assert spans == case.expected_spans
    for span in spans:
        assert "<|assistant|>" not in span
        assert "<tool_response>" not in span
        if case.template_key != "glm4_5":
            assert "<think>" not in span


@pytest.mark.parametrize(
    ("template_key", "messages", "prompt_kwargs", "expected_prompt"),
    [
        ("glm4_5", PLAIN_ONE_TURN, {}, SOP + "<|user|>\nhi<|assistant|>"),
        (
            "glm4_5",
            PLAIN_ONE_TURN,
            {"enable_thinking": False},
            SOP + "<|user|>\nhi/nothink<|assistant|>\n<think></think>",
        ),
        ("glm4_7", REASONED_ONE_TURN, {}, SOP + "<|user|>hi<|assistant|><think>"),
        ("glm4_7", PLAIN_ONE_TURN, {"enable_thinking": False}, SOP + "<|user|>hi<|assistant|></think>"),
        ("glm5_1", PLAIN_ONE_TURN, {}, SOP + "<|user|>hi<|assistant|><think>"),
        ("glm5_1", PLAIN_ONE_TURN, {"enable_thinking": False}, SOP + "<|user|>hi<|assistant|></think>"),
        ("glm5_2", PLAIN_ONE_TURN, {}, EFFORT + "<|user|>hi<|assistant|><think>"),
        ("glm5_2", PLAIN_ONE_TURN, {"enable_thinking": False}, SOP + "<|user|>hi<|assistant|><think></think>"),
        (
            "glm5_2",
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok", "reasoning_content": ""}],
            {"enable_thinking": False},
            SOP + "<|user|>hi<|assistant|><think></think>",
        ),
        ("glm5_3", PLAIN_ONE_TURN, {}, EFFORT + "<|user|>hi<|assistant|><think>"),
    ],
)
def test_generation_prompt_aligns_with_supervised_span_start(
    template_key: str,
    messages: Sequence[ChatMessage],
    prompt_kwargs: dict[str, bool],
    expected_prompt: str,
) -> None:
    prompt_render, prompt_spans = _render(
        template_key, messages[:-1], add_generation_prompt=True, template_kwargs=prompt_kwargs
    )
    assert prompt_render == expected_prompt
    assert prompt_spans == []

    full_render, full_spans = _render(template_key, messages, template_kwargs=prompt_kwargs)
    assert full_render == prompt_render + full_spans[0]


@pytest.mark.parametrize("template_key", list(TEMPLATE_PATHS))
def test_format_chat_template_supervises_every_end_of_turn_token(template_key: str) -> None:
    tok = _make_bytelevel_glm_tokenizer(TEMPLATE_PATHS[template_key].read_text(encoding="utf-8"))
    user_id = tok.convert_tokens_to_ids("<|user|>")
    messages: list[dict[str, str]] = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "content": "A2"},
    ]
    formatted = formatting_utils.format_chat_template(
        tok,
        messages,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    supervised = [tid for tid in formatted["labels"] if tid != -100]
    assert supervised.count(user_id) == 2
    assert supervised[-1] == user_id


def test_shipped_glm_chatdataset_and_dspark_recipes_wire_training_templates() -> None:
    for version in ("5.2", "5.3"):
        expected_tpl = f"examples/llm_finetune/glm/glm{version.replace('.', '_')}_training_chat_template.jinja"
        for path in sorted(GLM_DIR.glob(f"glm_{version}_*.yaml")):
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            for key in ("dataset", "validation_dataset"):
                if cfg.get(key, {}).get("_target_", "").endswith("ChatDataset"):
                    assert cfg[key]["chat_template"] == expected_tpl, path.name

    for dspark_file in ("glm_5.2_dspark.yaml", "glm_5.2_dspark_precompute.yaml"):
        cfg = yaml.safe_load((DSPARK_DIR / dspark_file).read_text(encoding="utf-8"))
        assert cfg["recipe_args"]["chat_template"] == "examples/llm_finetune/glm/glm5_2_training_chat_template.jinja"
