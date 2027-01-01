# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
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

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

import nemo_automodel.components.datasets.llm.squad as mqd
from nemo_automodel.components.datasets.lazy_mapped_dataset import LazyMappedDataset

2
make_squad_dataset = mqd.make_squad_dataset


class DummyTokenizer:
    """
    A *very* small tokenizer good enough for unit-testing the logic of
    `make_squad_dataset`.

    • Each whitespace-separated token becomes one integer id (lookup table).
    • Provides eos/bos ids.
    • Optionally provides a `chat_template` and a very small
      `apply_chat_template` implementation to trigger the code-path that
      computes `response_start`.
    """

    def __init__(self, with_chat_template=False, start_of_turn="▸"):
        self._vocab = {"<eos>": 0, "<bos>": 1, start_of_turn: 2}
        self.eos_token_id = 0
        self.bos_token_id = 1
        self.pad_token_id = None
        self.pad_token = None
        # mimic HF tokenizer setting: add BOS when computing lengths/masks
        self.add_bos_token = True
        if with_chat_template:
            # Set a chat template string with generation keyword for proper masking
            self.chat_template = "{{ messages }}{% generation %}"
            self._start_tok = start_of_turn
            self.start_of_turn = start_of_turn

    def __call__(self, text, add_special_tokens=True, **kwargs):
        ids = [self._tok_to_id(t) for t in text.strip().split()]
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return {"input_ids": ids}

    def _tok_to_id(self, tok):
        idx = self._vocab.get(tok)
        if idx is None:
            idx = len(self._vocab)
            self._vocab[tok] = idx
        return idx

    # Mini implementation of apply_chat_template. The contract is:
    #  - Accept list[dict{role, content}]
    #  - Prepend start_of_turn token before each role
    #  - Append eos at very end
    #  - Return dict with input_ids (and optionally assistant_masks) if return_dict=True
    def apply_chat_template(self, messages, return_dict=False, return_assistant_tokens_mask=False, **kwargs):
        ids = []
        masks = []
        for msg in messages:
            ids.append(self._tok_to_id(self._start_tok))
            masks.append(0)  # start-of-turn is context
            content_ids = self(msg["content"], add_special_tokens=False)["input_ids"]
            ids.extend(content_ids)
            # Only assistant messages contribute to loss
            is_assistant = msg.get("role") == "assistant"
            masks.extend([1 if is_assistant else 0] * len(content_ids))
        ids.append(self.eos_token_id)
        masks.append(1)  # EOS is part of assistant

        if return_dict:
            result = {"input_ids": ids}
            if return_assistant_tokens_mask:
                result["assistant_masks"] = masks
            return result
        return ids


class RewritingChatTokenizer(DummyTokenizer):
    """Tokenizer whose no-generation template rewrites a user-only prefix."""

    def __init__(self):
        super().__init__(with_chat_template=True)
        self.chat_template = "{{ messages }}"

    def apply_chat_template(self, messages, return_dict=False, return_assistant_tokens_mask=False, **kwargs):
        result = super().apply_chat_template(
            messages,
            return_dict=return_dict,
            return_assistant_tokens_mask=return_assistant_tokens_mask,
            **kwargs,
        )
        if len(messages) == 1 and not return_assistant_tokens_mask:
            result["input_ids"].insert(-1, self._tok_to_id("<generation-prompt>"))
        return result


@pytest.fixture(scope="function")
def tiny_hf_dataset():
    """
    Return an in-memory datasets.Dataset with exactly two rows, mimicking the
    SQuAD schema the function expects.

    We rely on automatic feature inference, which correctly handles the nested
    “answers” field without any manual Feature specification.
    """
    data = {
        "id": ["0", "1"],
        "title": ["t0", "t1"],
        "context": ["Earth is round.", "Sky is blue."],
        "question": ["What shape is Earth?", "What color is the sky?"],
        "answers": [
            {"text": ["round"], "answer_start": [9]},
            {"text": ["blue"], "answer_start": [7]},
        ],
    }
    return Dataset.from_dict(data)


@pytest.fixture(autouse=True)
def patch_load_dataset(monkeypatch, tiny_hf_dataset):
    """
    Monkey-patch datasets.load_dataset so no network call happens and emulate
    slice syntax like "train[:1]".
    """

    def _fake_load_dataset(name, split=None, **kw):
        if isinstance(split, str) and "[" in split:
            # e.g. "train[:3]"  → keep upper bound 3
            upper = int(split.split("[")[1].split(":")[1].rstrip("]"))
            return tiny_hf_dataset.select(range(upper))
        return tiny_hf_dataset

    monkeypatch.setattr(mqd, "load_dataset", _fake_load_dataset)
    yield


def test_plain_tokenizer_basic():
    """
    The “no chat template” branch should:
      • concatenate context+question+space with answer
      • drop EOS from context, BOS from answer
      • produce loss_mask = [0]*len(context_ids) + [1]*len(answer_ids)
    """
    tok = DummyTokenizer()
    ds = make_squad_dataset(tok, split="train", seq_length=None)
    # The dataset should have 2 examples (mocked dataset length)
    assert len(ds) == 2
    sample = ds[0]
    # keys present?
    assert "input_ids" in sample
    assert "labels" in sample
    assert "___PAD_TOKEN_IDS___" in sample
    # loss_mask correct length
    if "loss_mask" in sample:
        assert len(sample["input_ids"]) == len(sample["loss_mask"]) == len(sample["labels"])
        # Verify at least one 1 exists in loss_mask (answer tokens)
        assert 1 in sample["loss_mask"]
        # Context tokens (loss_mask==0) must precede answer tokens (loss_mask==1)
        first_one = sample["loss_mask"].index(1)
        assert all(v == 0 for v in sample["loss_mask"][:first_one])
        assert all(v == 1 for v in sample["loss_mask"][first_one:])


def test_sequence_padding():
    """
    When `seq_length` is supplied, every field must be padded to that exact
    length; `loss_mask` should be padded with zeros; `input_ids` & `labels`
    with eos.
    """
    tok = DummyTokenizer()
    pad_len = 32
    ds = make_squad_dataset(tok, seq_length=pad_len, padding="max_length")
    for row in ds:
        for key, val in row.items():
            if key == "___PAD_TOKEN_IDS___":
                continue
            assert len(val) == pad_len
        # last non-padded label should be eos token
        non_padded_labels = list(filter(lambda x: x != -100, row["labels"]))
        assert len(non_padded_labels) > 0, "There should be at least one non-padded label"
        assert non_padded_labels[-1] == 0, f"Last non-padded label should be eos (0), got {non_padded_labels[-1]}"
        if "loss_mask" in row:
            # loss mask padding must be zeros
            assert row["loss_mask"][-1] == 0


def test_limit_dataset_samples(monkeypatch):
    """
    `limit_dataset_samples` should translate into slice-syntax and therefore
    load only the requested number of rows.
    """
    tok = DummyTokenizer()

    ds = make_squad_dataset(tok, limit_dataset_samples=1)
    assert len(ds) == 1


def test_chat_template_path():
    """
    With `chat_template`, the code path that uses
    `formatting_prompts_func_with_chat_template` must be executed.

    We also test that:
      • the chat template correctly identifies assistant tokens for masking
      • everything after the second start-of-turn token gets loss_mask==1
    """
    start_token = "▸"
    tok = DummyTokenizer(with_chat_template=True, start_of_turn=start_token)

    ds = make_squad_dataset(
        tok,
        seq_length=None,  # no padding
    )
    row = ds[0]
    n = len(row["input_ids"])
    for k, v in row.items():
        if k == "___PAD_TOKEN_IDS___":
            continue
        assert len(v) == n, f"{k} has length {len(v)} but should have length {n}"
    sot_id = tok(start_token, add_special_tokens=False)["input_ids"][0]

    # The index of the *second* SOT token +1 is response_start
    idx_first = row["input_ids"].index(sot_id)
    idx_second = row["input_ids"].index(sot_id, idx_first + 1)
    # in the squad.py dataset, the response_start points to the second SOT token (including).
    # therefore, it is defined as `response_start = idx_second`.
    # However, here, the returned labels are already shifted by 1, so we can use `response_start = idx_second - 1`.
    response_start = idx_second - 1
    if "loss_mask" in row:
        assert sum(row["loss_mask"][:response_start]) == 0
        assert sum(row["loss_mask"][response_start:]) == len(row["loss_mask"][response_start:])


def test_generation_prompt_masking():
    """Check that masking preserves the answer and end-of-turn token."""
    vocab = {"unk": 0, "assistant": 1, "<think></think>": 2, "round": 3, "eos": 4, "pad": 5}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="unk"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="eos", pad_token="pad")
    tok.chat_template = (
        "{{ messages[0].content }} "
        "{% if add_generation_prompt or messages|length > 1 %}assistant <think></think> {% endif %}"
        "{% if messages|length > 1 %}{{ messages[1].content }} {{ eos_token }}{% endif %}"
    )
    default = make_squad_dataset(tok)[0]
    legacy = mqd.SquadConfig(mask_generation_prompt=False).build(tokenizer=tok)[0]

    assert default == mqd.SquadConfig().build(tokenizer=tok)[0]
    assert legacy == make_squad_dataset(tok, mask_generation_prompt=False)[0]
    assert default["input_ids"] == legacy["input_ids"]
    assert [label for label in default["labels"] if label != -100] == [3, 4]
    assert [label for label in legacy["labels"] if label != -100] == [1, 2, 3, 4]


def test_plain_prompt_ignores_generation_prompt_mask():
    tok = DummyTokenizer()
    assert make_squad_dataset(tok)[0] == make_squad_dataset(tok, mask_generation_prompt=False)[0]


def test_chat_template_override_path(tmp_path):
    template_path = tmp_path / "chat_template.jinja"
    template = "{{ messages }}{% generation %}"
    template_path.write_text(template, encoding="utf-8")
    tok = RewritingChatTokenizer()

    with pytest.raises(ValueError, match="does not reproduce a prefix"):
        make_squad_dataset(tok)[0]

    ds = make_squad_dataset(tok, chat_template=str(template_path))
    row = ds[0]

    assert tok.chat_template == template
    assert any(label != -100 for label in row["labels"])


def test_fp8_flag_is_noop():
    """
    The `fp8` flag exists for future use. Setting it should not alter
    functional behaviour nor raise.
    """
    tok = DummyTokenizer()
    ds = make_squad_dataset(tok, fp8=True)
    # still returns a dataset
    assert isinstance(ds, LazyMappedDataset)
    assert len(ds) == 2


def test_chat_template_path_handles_unanswerable_example(monkeypatch):
    """
    SQuAD v2-style rows can have no gold answer (``answers["text"] == []``).
    The plain prompt/completion path already maps that to an empty answer; the
    chat-template path must do the same instead of raising ``IndexError``.
    """
    unanswerable = Dataset.from_dict(
        {
            "id": ["0", "1"],
            "title": ["t0", "t1"],
            "context": ["Earth is round.", "Sky is blue."],
            "question": ["Who owns Earth?", "What color is the sky?"],
            "answers": [
                {"text": [], "answer_start": []},
                {"text": ["blue"], "answer_start": [7]},
            ],
        }
    )
    monkeypatch.setattr(mqd, "load_dataset", lambda name, split=None, **kw: unanswerable)

    # Reference: the plain (no chat template) path accepts the row.
    plain_row = make_squad_dataset(DummyTokenizer())[0]
    assert len(plain_row["input_ids"]) == len(plain_row["labels"])

    tok = DummyTokenizer(with_chat_template=True)
    ds = make_squad_dataset(tok)
    row = ds[0]

    assert len(row["input_ids"]) == len(row["labels"]) == len(row["attention_mask"])
    # The (empty) assistant turn is still supervised: its closing EOS is a label.
    supervised = [label for label in row["labels"] if label != -100]
    assert supervised == [tok.eos_token_id]
    # The answerable row in the same dataset is unaffected.
    assert any(label != -100 for label in ds[1]["labels"])


def test_make_squad_dataset_preserves_zero_pad_token_id(monkeypatch):
    captured = []

    def fake_format(example, tokenizer, eos_token_id, pad_token_id, seq_length, padding, truncation):
        captured.append((eos_token_id, pad_token_id))
        return {"input_ids": [1], "labels": [1]}

    monkeypatch.setattr(mqd, "_formatting_prompts_func", fake_format)

    tok_zero = DummyTokenizer()
    tok_zero.pad_token = "<pad>"
    tok_zero.pad_token_id = 0
    tok_zero.eos_token_id = 2
    ds_zero = make_squad_dataset(tok_zero, seq_length=16, padding="max_length")
    _ = ds_zero[0]
    assert captured[-1] == (2, 0)

    tok_missing = DummyTokenizer()
    tok_missing.pad_token = None
    tok_missing.pad_token_id = None
    tok_missing.eos_token_id = 2
    ds_missing = make_squad_dataset(tok_missing, seq_length=16, padding="max_length")
    _ = ds_missing[0]
    assert captured[-1] == (2, 2)
