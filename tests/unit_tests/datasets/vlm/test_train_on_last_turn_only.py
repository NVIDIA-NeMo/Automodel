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

"""Samples flagged train_on_last_turn_only supervise only their final assistant turn."""

import json

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, ProcessorMixin
from transformers.feature_extraction_utils import BatchFeature

from nemo_automodel.components.datasets.vlm.collate_fns import (
    _GEMMA4_MODEL_TURN,
    _GEMMA4_THINKING_PREFIX,
    default_collate_fn,
    gemma4_prefix_collate_fn,
    make_robust_collate,
    mask_labels_to_last_assistant_turn,
    qwen2_5_collate_fn,
)
from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapper, make_meta_dataset
from nemo_automodel.components.models.inkling2 import processing
from nemo_automodel.components.models.inkling2.processing import Inkling2Processor

pytestmark = pytest.mark.cpu_only

# Inkling2's chat template supervises whole assistant messages, headers included.
FIRST_TURN = ["<|message_model|>", "<|content_text|>", "hello", "<|end_message|>", "<|content_model_end_sampling|>"]
LAST_TURN = [
    "<|message_model|>",
    "<|content_text|>",
    "a",
    "red",
    "square",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
]
ALL_TURNS = [*FIRST_TURN, *LAST_TURN]


@pytest.fixture
def processor() -> Inkling2Processor:
    """Offline Inkling2 processor with the released control-token IDs over a tiny vocabulary."""
    controls = {
        "<|message_user|>": 200000,
        "<|message_model|>": 200001,
        "<|message_system|>": 200002,
        "<|content_text|>": 200004,
        "<|content_image|>": 200005,
        "<|content_model_end_sampling|>": 200006,
        "<|end_message|>": 200010,
        "<|unused_200054|>": 200054,
    }
    words = ["[UNK]", "hello", "there", "describe", "this", "image", "a", "red", "square"]
    core = Tokenizer(models.WordLevel({**{word: i for i, word in enumerate(words)}, **controls}, unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    core.add_special_tokens(list(controls))
    return Inkling2Processor(PreTrainedTokenizerFast(tokenizer_object=core, unk_token="[UNK]"))


def _conversation(*, image=True):
    second_prompt = [{"type": "text", "text": "describe this image"}]
    if image:
        second_prompt.insert(0, {"type": "image", "image": Image.new("RGB", (41, 41), (200, 30, 30))})
    return [
        {"role": "user", "content": [{"type": "text", "text": "hello there"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
        {"role": "user", "content": second_prompt},
        {"role": "assistant", "content": [{"type": "text", "text": "a red square"}]},
    ]


def _targets(processor, labels):
    """Return the tokens a label row supervises.

    Args:
        processor: Processor whose tokenizer maps IDs to tokens.
        labels: Tensor of shape [sequence] with -100 at unsupervised positions.

    Returns:
        The supervised tokens, in order.
    """
    return processor.tokenizer.convert_ids_to_tokens(labels[labels != -100].tolist())


def test_collator_supervises_only_the_flagged_sample_final_turn(processor):
    examples = [
        {"conversation": _conversation(), "train_on_last_turn_only": True},
        {"conversation": _conversation()},
    ]
    batch = default_collate_fn(examples, processor=processor)
    flagged, plain = batch["labels"]
    assert _targets(processor, flagged) == LAST_TURN
    assert _targets(processor, plain) == ALL_TURNS


def test_pretokenized_wrapper_matches_the_collator(processor):
    conversation = _conversation()
    dataset = PreTokenizedDatasetWrapper(
        [{"conversation": conversation, "train_on_last_turn_only": True}, {"conversation": conversation}],
        processor,
        inject_fake_images=False,
        max_retries=1,
    )
    flagged, plain = dataset[0]["labels"], dataset[1]["labels"]
    assert _targets(processor, flagged) == LAST_TURN
    assert _targets(processor, plain) == ALL_TURNS


def test_right_truncation_that_removes_the_final_turn_supervises_nothing(processor):
    conversation = _conversation(image=False)
    full = processor.apply_chat_template(conversation, tokenize=True, return_dict=True, return_tensors="pt")
    final_turn = int((full["input_ids"][0] == 200001).nonzero()[-1])
    examples = [{"conversation": conversation, "train_on_last_turn_only": True}, {"conversation": conversation}]
    batch = default_collate_fn(examples, processor=processor, max_length=final_turn)
    flagged, plain = batch["labels"]
    assert flagged.eq(-100).all()
    assert _targets(processor, plain) == FIRST_TURN


def test_right_truncation_at_the_tokenizer_limit_supervises_nothing(processor):
    # Without max_length the tokenizer still truncates, to its own model_max_length.
    conversation = _conversation(image=False)
    full = processor.apply_chat_template(conversation, tokenize=True, return_dict=True, return_tensors="pt")
    final_turn = int((full["input_ids"][0] == 200001).nonzero()[-1])
    processor.tokenizer.model_max_length = final_turn
    examples = [{"conversation": conversation, "train_on_last_turn_only": True}, {"conversation": conversation}]
    flagged, plain = default_collate_fn(examples, processor=processor)["labels"]
    assert flagged.shape[0] == final_turn - 1
    assert flagged.eq(-100).all()
    assert _targets(processor, plain) == FIRST_TURN


@pytest.mark.parametrize("spare", [0, 1, None])
def test_an_uncut_sample_with_a_missing_span_is_rejected_at_any_length(processor, spare):
    # A template that does not read train_on_message leaves the final turn to its label spans.
    template = processing._CHAT_TEMPLATE.replace(
        processing._FLAGGED_SPAN_CONDITION, processing._PUBLISHED_SPAN_CONDITION
    )
    processor = Inkling2Processor(processor.tokenizer, chat_template=template)
    # An empty assistant message right after another one labels no span of its own: 1 span, 2 turns.
    # Filling max_length exactly (spare 0) is not truncation, so it raises like a padded row.
    conversation = [*_conversation(image=False)[:2], {"role": "assistant", "content": []}]
    full = processor.apply_chat_template(conversation, tokenize=True, return_dict=True, return_tensors="pt")
    max_length = None if spare is None else full["input_ids"].shape[1] + spare
    with pytest.raises(ValueError, match="got 1 spans for 2 turns"):
        default_collate_fn(
            [{"conversation": conversation, "train_on_last_turn_only": True}],
            processor=processor,
            max_length=max_length,
        )


class _FixedRowTokenizer:
    """Tokenizer stub: truncation settings plus the two encodings Gemma 4's prefix injection looks up."""

    pad_token_id = 0

    def __init__(self, truncation_side: str, model_max_length: int):
        self.truncation_side = truncation_side
        self.model_max_length = model_max_length

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return {_GEMMA4_MODEL_TURN: [20, 21], _GEMMA4_THINKING_PREFIX: [40, 41]}[text]


class _FixedRowProcessor(ProcessorMixin):
    """Processor stub that renders every conversation to one fixed row and truncates it like a tokenizer."""

    attributes = []
    chat_template = "{% generation %}{% endgeneration %}"

    def __init__(self, input_ids: list[int], assistant_masks: list[int], side: str = "right", limit: int = 1000):
        self.tokenizer = _FixedRowTokenizer(side, limit)
        self._row = (input_ids, assistant_masks)

    def apply_chat_template(self, conversations, *, processor_kwargs, **kwargs):
        length = len(self._row[0])
        if processor_kwargs["truncation"]:
            length = min(length, processor_kwargs.get("max_length", self.tokenizer.model_max_length))
        kept = slice(-length, None) if self.tokenizer.truncation_side == "left" else slice(length)
        ids, masks = (torch.tensor([row[kept]]) for row in self._row)
        return BatchFeature({"input_ids": ids, "attention_mask": torch.ones_like(ids), "assistant_masks": masks})


# Two turns of [20, 21, answer, 9], one supervised token each.
TWO_TURNS = [20, 21, 30, 9, 20, 21, 31, 9]
TWO_TURN_EXAMPLES = [
    {
        "conversation": [{"role": role, "content": "x"} for role in ("user", "assistant", "user", "assistant")],
        "train_on_last_turn_only": True,
    }
]


@pytest.mark.parametrize("max_length", [5, None])
def test_left_truncation_in_the_collator_keeps_the_final_turn(max_length):
    # The limit of 5 comes from max_length or, without it, from the tokenizer.
    processor = _FixedRowProcessor(TWO_TURNS, [0, 0, 1, 0, 0, 0, 1, 0], side="left", limit=5)
    batch = default_collate_fn(TWO_TURN_EXAMPLES, processor, max_length=max_length)
    assert batch["labels"].tolist() == [[-100, -100, 31, -100]]


def test_tokens_cut_after_prefix_injection_count_as_truncation():
    # Injection grows the 8 rendered tokens to 12. max_length 8 then cuts the second turn,
    # although the tokenizer itself cut nothing.
    both_spans = _FixedRowProcessor(TWO_TURNS, [0, 0, 1, 0, 0, 0, 1, 0])
    assert gemma4_prefix_collate_fn(TWO_TURN_EXAMPLES, both_spans, max_length=8)["labels"].eq(-100).all()
    kept = gemma4_prefix_collate_fn(TWO_TURN_EXAMPLES, both_spans, max_length=12)["labels"][0]
    assert kept[kept != -100].tolist() == [31]
    # One span for two turns in a row that fits max_length 12 exactly: nothing was cut.
    one_span = _FixedRowProcessor(TWO_TURNS, [0, 0, 1, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="got 1 spans for 2 turns"):
        gemma4_prefix_collate_fn(TWO_TURN_EXAMPLES, one_span, max_length=12)


def test_left_truncation_keeps_the_final_turn():
    labels = torch.tensor([-100, 7, 8, -100, -100, 9, 10, -100])
    conversation = [{"role": role} for role in ("user", "assistant", "user", "assistant", "user", "assistant")]
    mask_labels_to_last_assistant_turn(labels, conversation, truncation_side="left")
    assert labels.tolist() == [-100, -100, -100, -100, -100, 9, 10, -100]


def test_a_turn_split_into_several_spans_is_rejected(processor):
    # Inkling2 labels a message of several parts as one span, so its final turn is found.
    conversation = _conversation()
    conversation[3]["content"] = [{"type": "text", "text": "a red"}, {"type": "text", "text": "square"}]
    batch = default_collate_fn([{"conversation": conversation, "train_on_last_turn_only": True}], processor=processor)
    assert _targets(processor, batch["labels"][0]) == [
        "<|message_model|>",
        "<|content_text|>",
        "a",
        "red",
        "<|end_message|>",
        "<|message_model|>",
        "<|content_text|>",
        "square",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    ]
    # A template that labels one turn as two spans leaves the final turn unknown.
    labels = torch.tensor([-100, 7, -100, 8, -100, 9])
    turns = [{"role": role} for role in ("user", "assistant", "user", "assistant")]
    with pytest.raises(ValueError, match="one labelled span per assistant turn"):
        mask_labels_to_last_assistant_turn(labels, turns)


def test_meta_dataset_flags_every_sample_of_a_flagged_source(tmp_path):
    record = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    for name in ("agent", "chat"):
        (tmp_path / f"{name}.jsonl").write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n")
    meta = {
        "agent": {"file_name": "agent.jsonl", "train_on_last_turn_only": True, "sample_ratio": 1.5},
        "chat": {"file_name": "chat.jsonl"},
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    examples = make_meta_dataset(str(tmp_path / "meta.json"))
    assert [example.get("train_on_last_turn_only", False) for example in examples] == [True] * 3 + [False] * 2

    meta["agent"]["train_on_last_turn_only"] = "yes"
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="must be a boolean"):
        make_meta_dataset(str(tmp_path / "meta.json"))


def test_fewer_spans_without_truncation_are_rejected():
    # Two assistant messages labelled as one span: the final turn cannot be told apart.
    turns = [{"role": role} for role in ("user", "assistant", "assistant")]
    with pytest.raises(ValueError, match="one labelled span per assistant turn"):
        mask_labels_to_last_assistant_turn(torch.tensor([-100, 7, 8, -100]), turns)
    # The same count after truncation is the cut: right removed the final turn, left an earlier one.
    labels = torch.tensor([-100, 7, 8, -100])
    assert mask_labels_to_last_assistant_turn(labels, turns, truncation_side="right").eq(-100).all()
    labels = torch.tensor([-100, 7, 8, -100])
    assert mask_labels_to_last_assistant_turn(labels, turns, truncation_side="left").tolist() == [-100, 7, 8, -100]


def test_an_uncut_sample_padded_to_max_length_keeps_its_final_turn(processor):
    # Padding to max_length is not truncation: the row does not fill it, so its turns are all there.
    examples = [{"conversation": _conversation(), "train_on_last_turn_only": True}]
    batch = default_collate_fn(examples, processor=processor, max_length=512)
    assert _targets(processor, batch["labels"][0]) == LAST_TURN


@pytest.mark.parametrize(
    "collate_name",
    [
        "phi4_mm_collate_fn",
        "qwen2_5_collate_fn",
        "qwen3_omni_collate_fn",
        "kimi_vl_collate_fn",
        "kimi_k25_vl_collate_fn",
        "nemotron_parse_collate_fn",
        "nemotron_omni_collate_fn",
        "llava_onevision_collate_fn",
        "dspark_vlm_collate_fn",
    ],
)
def test_collate_functions_without_the_flag_refuse_flagged_samples(collate_name):
    from nemo_automodel.components.datasets.vlm import collate_fns, dspark_collate

    module = dspark_collate if collate_name.startswith("dspark") else collate_fns
    # One flagged sample in the batch is enough.
    examples = [
        {"conversation": _conversation(image=False)},
        {"conversation": _conversation(image=False), "train_on_last_turn_only": True},
    ]
    extra = {"max_length": 512} if collate_name.startswith("dspark") else {}
    with pytest.raises(ValueError, match=f"{collate_name} does not apply train_on_last_turn_only"):
        getattr(module, collate_name)(examples, None, **extra)
    del examples[1]["train_on_last_turn_only"]
    examples[1]["conversation"][1]["train_on_message"] = False
    with pytest.raises(ValueError, match=f"{collate_name} does not apply train_on_message"):
        getattr(module, collate_name)(examples, None, **extra)


def test_the_retry_wrapper_does_not_replace_refused_samples():
    # Re-sampling would find only the unflagged sample and train without the flagged one.
    unflagged = {"conversation": _conversation(image=False)}
    flagged = {**unflagged, "train_on_last_turn_only": True}
    resampled = []

    class Dataset(torch.utils.data.Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, index):
            resampled.append(index)
            return unflagged

    collate = make_robust_collate(Dataset(), lambda examples: qwen2_5_collate_fn(examples, None), max_retries=2)
    with pytest.raises(ValueError, match="qwen2_5_collate_fn does not apply train_on_last_turn_only"):
        collate([unflagged, flagged])
    assert not resampled
