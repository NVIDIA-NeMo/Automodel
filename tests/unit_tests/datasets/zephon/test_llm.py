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

"""Local token resolution and source normalization contracts."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from transformers import PreTrainedTokenizerFast

from nemo_automodel.components.datasets.zephon.config import (
    ZephonPretokenizedTextDatasetConfig,
)
from nemo_automodel.components.datasets.zephon.llm import (
    measure_pretokenized_document,
    missing_eos_token,
    normalize_instruction_chat,
    normalize_pretokenized_document,
    resolve_token_ids,
)
from tests.utils.zephon_text_fixtures import tokenizer as tokenizer

_SETTINGS = {"sources": [{"name": "text", "path": "unused"}]}


def test_instruction_normalization_retains_native_messages_and_whitespace():
    columns = {"context": "c", "question": "q", "answer": "a"}
    payload = {"c": "w0", "q": "w1", "a": "w2 w3"}
    assert normalize_instruction_chat(payload, column_mapping=columns, use_hf_chat_template=False) == {
        "messages": [
            {"role": "user", "content": "w0 w1 "},
            {"role": "assistant", "content": "w2 w3"},
        ]
    }
    assert normalize_instruction_chat(payload, column_mapping=columns, use_hf_chat_template=True) == {
        "messages": [
            {"role": "system", "content": "w0"},
            {"role": "user", "content": "w1"},
            {"role": "assistant", "content": "w2 w3"},
        ]
    }
    assert payload == {"c": "w0", "q": "w1", "a": "w2 w3"}


def test_instruction_normalization_rejects_nontext_columns():
    with pytest.raises(ValueError, match="must contain strings"):
        normalize_instruction_chat(
            {"q": ["w0"], "a": "w1"}, column_mapping={"question": "q", "answer": "a"}, use_hf_chat_template=False
        )


def test_pretokenized_schema_preserves_unshifted_tokens_and_masks():
    config = ZephonPretokenizedTextDatasetConfig(zephon=_SETTINGS, tokens_field="tokens")
    actual = normalize_pretokenized_document(
        {"tokens": [2, 3, 1], "loss_mask": [0, 1, 1]}, config=config, valid_token_ids=np.arange(6, dtype=np.int64)
    )
    assert actual["input_ids"].tolist() == [2, 3, 1]
    assert actual["loss_mask"].tolist() == [0, 1, 1]
    unmasked = normalize_pretokenized_document(
        {"tokens": [2, 3, 1]}, config=config, valid_token_ids=np.arange(6, dtype=np.int64)
    )
    assert unmasked["loss_mask"].tolist() == [1, 1, 1]
    for malformed in (
        {"tokens": [2.0, 3.0]},
        {"tokens": [2, 3], "labels": [3, 1]},
        {"tokens": [2, 3], "positions": [0, 1]},
        {"tokens": [2, 3], "loss_mask": [0]},
        {"tokens": [2, 3], "attention_mask": [1, 0]},
        {"tokens": [2, 3], "attention_mask": []},
        {"tokens": [2, 3], "attention_mask": [2, 1]},
        {"tokens": [2.0]},
    ):
        with pytest.raises(ValueError):
            normalize_pretokenized_document(malformed, config=config, valid_token_ids=np.arange(6, dtype=np.int64))


def test_pretokenized_arrays_retain_storage_without_writing_inputs() -> None:
    config = ZephonPretokenizedTextDatasetConfig(zephon=_SETTINGS)
    payload = {
        "input_ids": np.arange(6, dtype=np.int64)[::2],
        "loss_mask": np.array([0, 1, 1], dtype=np.uint8),
        "positions": np.array([0, 1, 0], dtype=np.int64),
    }
    for value in payload.values():
        value.flags.writeable = False
    actual = normalize_pretokenized_document(
        payload, config=config, valid_token_ids=np.arange(6, dtype=np.int64), preserve_positions=True
    )
    for name, expected in payload.items():
        assert np.shares_memory(actual[name], expected)
        np.testing.assert_array_equal(actual[name], expected)
        assert not expected.flags.writeable


def test_pad_override_and_eos_collision(tokenizer):
    assert resolve_token_ids(tokenizer, pad_token_id=None).pad == tokenizer.eos_token_id
    with pytest.raises(ValueError, match="contradicts"):
        resolve_token_ids(tokenizer, pad_token_id=2)
    with pytest.raises(ValueError, match="vocabulary"):
        resolve_token_ids(tokenizer, pad_token_id=999)
    with pytest.raises(ValueError, match="vocabulary"):
        resolve_token_ids(tokenizer, pad_token_id=1.0)


@pytest.mark.parametrize("pad_id", [True, 1.0])
def test_padding_id_requires_an_integer(tokenizer, pad_id):
    with pytest.raises(ValueError, match="existing tokenizer vocabulary ID"):
        resolve_token_ids(tokenizer, pad_token_id=pad_id)


@pytest.mark.parametrize("answer", ["yes", "yes[EOS]"])
def test_plain_instruction_answer_ends_with_one_eos(answer: str) -> None:
    messages = normalize_instruction_chat(
        {"q": "why", "a": answer},
        column_mapping={"question": "q", "answer": "a"},
        use_hf_chat_template=False,
        eos_token="[EOS]",
    )["messages"]
    assert [message["content"] for message in messages] == ["why ", "yes[EOS]"]


def test_eos_text_that_the_tokenizer_splits_is_not_added(
    tokenizer: PreTrainedTokenizerFast, caplog: pytest.LogCaptureFixture
) -> None:
    """The model would learn to write out the text "[EOS]" instead of stopping."""
    assert missing_eos_token(tokenizer) == "[EOS]"
    assert not caplog.records
    tokenizer.split_special_tokens = True
    assert missing_eos_token(tokenizer) is None
    assert "Set dataset.special_tokens to 'eos'" in caplog.text


def test_pretokenized_validation_preserves_vocabulary_holes_and_signed_range():
    config = ZephonPretokenizedTextDatasetConfig(
        zephon=_SETTINGS,
    )
    valid = np.array([0, 2, 5, np.iinfo(np.int64).max], dtype=np.int64)
    for tokens in ([2, 5], np.array([2, 5], dtype=np.uint64), [2, np.iinfo(np.int64).max]):
        actual = normalize_pretokenized_document({"input_ids": tokens}, config=config, valid_token_ids=valid)
        assert actual["input_ids"].tolist() == list(tokens)
        assert measure_pretokenized_document({"input_ids": tokens}, tokens_field="input_ids") == 2
    for tokens in ([1, 2], [-1, 2], np.array([2**63, 2], dtype=np.uint64), [2.0], [True]):
        with pytest.raises(ValueError, match="integer tokenizer vocabulary IDs"):
            normalize_pretokenized_document({"input_ids": tokens}, config=config, valid_token_ids=valid)


def test_pretokenized_short_and_unsupervised_documents_are_retained():
    config = ZephonPretokenizedTextDatasetConfig(zephon=_SETTINGS, tokens_field="tokens")
    valid = np.arange(6, dtype=np.int64)
    for payload in (
        {"tokens": []},
        {"tokens": [2]},
        {"tokens": [2, 3], "loss_mask": [0, 0]},
        {"tokens": [2, 3], "loss_mask": [1, 1]},
    ):
        actual = normalize_pretokenized_document(payload, config=config, valid_token_ids=valid)
        assert actual["input_ids"].tolist() == payload["tokens"]
        assert actual["loss_mask"].tolist() == payload.get("loss_mask", [1] * len(payload["tokens"]))
        assert actual["input_ids"].dtype == np.int64
        assert actual["loss_mask"].dtype == np.uint8
        assert measure_pretokenized_document(payload, tokens_field="tokens") == len(payload["tokens"])
    with pytest.raises(ValueError, match="binary"):
        normalize_pretokenized_document({"tokens": [2, 3], "loss_mask": [0, 2]}, config=config, valid_token_ids=valid)


def test_native_named_template_uses_selected_string_for_masks_and_every_render(tokenizer):
    from nemo_automodel.components.datasets.llm.formatting_utils import format_chat_template

    template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    messages = [{"role": "user", "content": "w0 w1"}, {"role": "assistant", "content": "w2 w3"}]
    tokenizer.chat_template = template
    expected = format_chat_template(tokenizer, messages, eos_token_id=1, pad_token_id=1, answer_only_loss_mask=True)
    tokenizer.chat_template = {"named_only": template}
    actual = format_chat_template(tokenizer, messages, eos_token_id=1, pad_token_id=1, answer_only_loss_mask=True)
    assert actual == expected
    # Tool-use selection must match what HF actually renders, including auxiliary masks.
    tokenizer.chat_template = {"default": "{% generation %}unused{% endgeneration %}", "tool_use": template}
    assert (
        format_chat_template(tokenizer, messages, eos_token_id=1, pad_token_id=1, tools=[], answer_only_loss_mask=True)
        == expected
    )


def test_pretokenized_positions_preserve_only_valid_offline_boundaries() -> None:
    config = ZephonPretokenizedTextDatasetConfig(
        zephon=_SETTINGS,
    )
    payload = {"input_ids": [2, 3, 4, 5], "positions": [0, 1, 0, 1]}
    kwargs = {"config": config, "valid_token_ids": np.arange(6, dtype=np.int64)}
    actual = normalize_pretokenized_document(payload, preserve_positions=True, **kwargs)
    assert actual["positions"].tolist() == payload["positions"]
    assert payload == {"input_ids": [2, 3, 4, 5], "positions": [0, 1, 0, 1]}
    with pytest.raises(ValueError, match="require pack_algorithm=null"):
        normalize_pretokenized_document(payload, **kwargs)
    for positions in ([0], [1, 2, 3, 4], [0, 2, 3, 4], [0, 1, -1, 0], [0.0, 1.0, 0.0, 1.0]):
        with pytest.raises(ValueError, match="resetting at subdocument starts"):
            normalize_pretokenized_document({**payload, "positions": positions}, preserve_positions=True, **kwargs)


def test_instruction_helpers_do_not_initialize_hf_dataset_reader():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from nemo_automodel.components.datasets.llm.column_mapped_text_instruction_dataset import (
    instruction_messages, instruction_prompt_completion,
)
assert "datasets" not in sys.modules
assert "transformers" not in sys.modules
sample = {"context": "context", "question": "question", "answer": "answer"}
assert instruction_prompt_completion(sample) == ("context question ", "answer")
assert instruction_messages(sample)[-1] == {"role": "assistant", "content": "answer"}
assert "datasets" not in sys.modules
""",
        ],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
