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

"""A sample's chat_template_kwargs (tools, reasoning effort) reach Inkling2's template and estimate."""

import pytest
import torch

from nemo_automodel.components.datasets.vlm.collate_fns import default_collate_fn
from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapper
from nemo_automodel.components.datasets.vlm.neat_packing_vlm import neat_pack_dataset_vlm
from nemo_automodel.components.models.inkling2.processing import Inkling2Processor

from .test_multimodal import released_tokenizer

pytestmark = pytest.mark.cpu_only

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "done",
            "description": "Finish.",
            "parameters": {"type": "object", "properties": {"note": {"type": "string"}}},
        },
    }
]


def _agent() -> list[dict]:
    """A user turn, a model turn calling a tool, the tool's result, and the final answer."""
    return [
        {"role": "user", "content": [{"type": "text", "text": "hello there"}]},
        {
            "role": "assistant",
            "content": [],
            "reasoning_content": "think hard",
            "tool_calls": [{"type": "function", "function": {"name": "done", "arguments": {"note": "a"}}}],
        },
        {"role": "tool", "name": "done", "content": [{"type": "text", "text": "red square"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
    ]


def _plain() -> list[dict]:
    return [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "there"}]},
    ]


def _tokens(processor: Inkling2Processor, ids: torch.Tensor) -> list[str]:
    return processor.tokenizer.convert_ids_to_tokens(ids.reshape(-1).tolist())


def test_samples_render_and_count_with_their_own_options() -> None:
    processor = Inkling2Processor(released_tokenizer())
    raw = [
        {"conversation": _agent(), "chat_template_kwargs": {"tools": TOOLS, "reasoning_effort": "none"}},
        {"conversation": _plain()},
    ]
    wrapper = PreTokenizedDatasetWrapper(raw, processor, inject_fake_images=False, max_retries=1)
    agent, plain = wrapper[0], wrapper[1]
    agent_tokens = _tokens(processor, agent["input_ids"])
    # The tool declaration and effort level 0 come from the sample; the plain sample keeps 0.9.
    assert agent_tokens[:3] == ["<|message_system|>", "[UNK]", "<|content_xml|>"]
    assert "0" in agent_tokens and "0.9" not in agent_tokens
    assert "0.9" in _tokens(processor, plain["input_ids"])
    # The tool call is trained with its model turn; the tool's result is not.
    targets = _tokens(processor, agent["labels"][agent["labels"] != -100])
    assert "<|content_invoke_tool_json|>" in targets and "<|message_tool|>" not in targets
    for sample, example in zip((agent, plain), raw):
        total, _ = processor.estimate_packed_tokens(example["conversation"], **example.get("chat_template_kwargs", {}))
        assert total == sample["input_ids"].numel()


def test_packer_counts_each_samples_options() -> None:
    processor = Inkling2Processor(released_tokenizer())
    raw = [
        {"conversation": _agent(), "chat_template_kwargs": {"tools": TOOLS, "reasoning_effort": "none"}},
        {"conversation": _plain(), "chat_template_kwargs": {"reasoning_effort": "low"}},
    ]
    lengths = [
        processor.apply_chat_template(
            example["conversation"], tokenize=True, return_tensors="pt", **example["chat_template_kwargs"]
        ).shape[1]
        for example in raw
    ]
    inner = PreTokenizedDatasetWrapper(raw, processor, inject_fake_images=False, max_retries=1)
    # The pack holds exactly both shifted samples, each rendered and estimated with its own options.
    packed = neat_pack_dataset_vlm(
        inner,
        pack_size=sum(lengths) - 2,
        padding_idx=processor.tokenizer.pad_token_id,
        drop_long_samples=True,
        ds_raw=raw,
        processor=processor,
        balance_media_tokens=False,
    )
    assert sorted(sorted(bin_) for bin_ in packed.bins) == [[0, 1]]
    assert packed[0]["input_ids"].shape[0] == sum(lengths) - 2
    # One token short of the tool sample: counted with its tools and effort, it cannot fit.
    packed = neat_pack_dataset_vlm(
        inner,
        pack_size=lengths[0] - 2,
        padding_idx=processor.tokenizer.pad_token_id,
        drop_long_samples=True,
        ds_raw=raw,
        processor=processor,
        balance_media_tokens=False,
    )
    assert sorted(sorted(bin_) for bin_ in packed.bins) == [[1]]


def test_batched_collation_needs_shared_options() -> None:
    processor = Inkling2Processor(released_tokenizer())
    options = {"reasoning_effort": "none"}
    batch = default_collate_fn([{"conversation": _plain(), "chat_template_kwargs": options}] * 2, processor=processor)
    assert "0" in _tokens(processor, batch["input_ids"][0])
    with pytest.raises(ValueError, match="different chat_template_kwargs"):
        default_collate_fn(
            [{"conversation": _plain(), "chat_template_kwargs": options}, {"conversation": _plain()}],
            processor=processor,
        )
