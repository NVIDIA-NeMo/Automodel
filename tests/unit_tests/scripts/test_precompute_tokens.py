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

"""Tests for the ``_text_tokens`` precompute script.

The counts written here feed LengthGroupedSampler and the packing estimate, so
the set of roles counted must match ``_convert_sharegpt_to_conversation``. The
meta file written next to them is the input of ``make_meta_dataset``.
"""

import json
import sys
from types import SimpleNamespace

import pytest

from nemo_automodel.components.datasets.vlm.datasets import make_meta_dataset
from scripts import precompute_tokens


class _WordTokenizer:
    """Whitespace tokenizer: one token per word, so counts are readable."""

    def encode(self, text, add_special_tokens=False):
        return text.split()


@pytest.fixture
def word_tokenizer(monkeypatch):
    monkeypatch.setattr(precompute_tokens, "_worker_tokenizer", _WordTokenizer())


def _run(samples, columns=None, tags=None):
    lines = [json.dumps(s) + "\n" for s in samples]
    results = precompute_tokens._process_chunk((0, lines, columns or {}, tags or {}))
    return [json.loads(line) for _, line in results]


def test_system_turn_is_counted(word_tokenizer):
    """A system turn contributes to ``_text_tokens`` like user/assistant turns."""
    with_system, without_system = _run(
        [
            {
                "messages": [
                    {"role": "system", "content": "be terse"},
                    {"role": "user", "content": "hello there"},
                    {"role": "assistant", "content": "hi"},
                ]
            },
            {
                "messages": [
                    {"role": "user", "content": "hello there"},
                    {"role": "assistant", "content": "hi"},
                ]
            },
        ],
    )

    assert without_system["_text_tokens"] == 3
    assert with_system["_text_tokens"] == 5


def test_unknown_role_is_not_counted(word_tokenizer):
    """Roles outside the mapped set stay excluded from the estimate."""
    (sample,) = _run(
        [
            {
                "messages": [
                    {"role": "tool", "content": "ignored payload here"},
                    {"role": "user", "content": "hello there"},
                    {"role": "assistant", "content": "hi"},
                ]
            }
        ],
    )

    assert sample["_text_tokens"] == 3


def test_custom_system_tag(word_tokenizer):
    """``system_tag`` remaps the system role like the other role tags."""
    (sample,) = _run(
        [
            {
                "conversations": [
                    {"from": "sys", "value": "be terse"},
                    {"from": "human", "value": "hello there"},
                    {"from": "gpt", "value": "hi"},
                ]
            }
        ],
        columns={"messages": "conversations"},
        tags={
            "role_tag": "from",
            "content_tag": "value",
            "user_tag": "human",
            "assistant_tag": "gpt",
            "system_tag": "sys",
        },
    )

    assert sample["_text_tokens"] == 5


def test_media_tags_stripped_only_from_user_turns(word_tokenizer):
    """Only user media placeholders are removed from the token-count estimate."""
    with_media, empty = _run(
        [
            {
                "messages": [
                    {"role": "system", "content": "system <image> prompt"},
                    {"role": "user", "content": "<image> describe this"},
                    {"role": "assistant", "content": "a <video> cat"},
                ]
            },
            {"messages": [{"role": "user", "content": "<image>"}]},
        ],
    )

    assert with_media["_text_tokens"] == 8
    assert empty["_text_tokens"] == 0


class _InlinePool:
    """Stand-in for ``multiprocessing.Pool`` that maps in the calling process."""

    def __init__(self, processes, initializer, initargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        pass

    def imap_unordered(self, func, iterable):
        return map(func, iterable)


@pytest.fixture
def run_main(word_tokenizer, monkeypatch, tmp_path):
    """Return a function that runs the script from ``tmp_path`` on ``data/meta.json``.

    The meta file names one JSONL file per dataset, relative to its own folder. ``charts`` and ``receipts``
    share the name ``train.jsonl``.
    """
    files = {"charts": "charts/train.jsonl", "maps": "maps/maps.jsonl", "receipts": "receipts/train.jsonl"}
    answers = {"charts": "a bar chart", "maps": "north", "receipts": "total"}
    for name, file_name in files.items():
        path = tmp_path / "data" / file_name
        path.parent.mkdir(parents=True)
        messages = [{"role": "user", "content": "describe"}, {"role": "assistant", "content": answers[name]}]
        path.write_text(json.dumps({"messages": messages}) + "\n")
    meta = {name: {"file_name": file_name} for name, file_name in files.items()}
    (tmp_path / "data" / "meta.json").write_text(json.dumps(meta))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        precompute_tokens, "mp", SimpleNamespace(set_start_method=lambda *a, **k: None, Pool=_InlinePool)
    )

    def run(*args):
        monkeypatch.setattr(
            sys, "argv", ["precompute_tokens.py", "--meta", "data/meta.json", "--processor", "unused", *args]
        )
        precompute_tokens.main()

    return run


def _answers_and_token_counts(meta_path):
    """Load the meta file as training does; ``None`` marks a sample without a precomputed count."""
    examples = make_meta_dataset(str(meta_path))
    return [(ex["conversation"][1]["content"][0]["text"], ex.get("_text_tokens")) for ex in examples]


@pytest.mark.parametrize("relative_output_dir", [False, True])
def test_output_dir_keeps_datasets_that_share_a_file_name(run_main, tmp_path, relative_output_dir):
    """Both ``train.jsonl`` files survive, and the new meta file finds them from its own folder."""
    out = tmp_path / "out"
    run_main("--output-dir", "out" if relative_output_dir else str(out))

    assert _answers_and_token_counts(out / "meta.json") == [("a bar chart", 4), ("north", 2), ("total", 2)]
    files = ["charts_train.jsonl", "maps.jsonl", "meta.json", "receipts_train.jsonl"]
    assert sorted(path.name for path in out.iterdir()) == files


def test_runs_for_different_datasets_add_up_in_one_output_dir(run_main, tmp_path):
    """The new meta file loads every dataset after each run and keeps the counts of earlier runs."""
    out = tmp_path / "out"

    run_main("--output-dir", str(out), "--datasets", "charts")
    assert _answers_and_token_counts(out / "meta.json") == [("a bar chart", 4), ("north", None), ("total", None)]

    run_main("--output-dir", str(out), "--datasets", "receipts", "maps")
    assert _answers_and_token_counts(out / "meta.json") == [("a bar chart", 4), ("north", 2), ("total", 2)]


def test_earlier_output_is_not_reused_for_another_source(run_main, tmp_path):
    """A dataset whose source moved to another folder is loaded from there, not from the output of the old source."""
    out = tmp_path / "out"
    run_main("--output-dir", str(out), "--datasets", "maps")
    assert _answers_and_token_counts(out / "meta.json")[1] == ("north", 2)

    rows = (tmp_path / "data" / "maps" / "maps.jsonl").read_text()
    (tmp_path / "data" / "v2").mkdir()
    (tmp_path / "data" / "v2" / "maps.jsonl").write_text(rows.replace("north", "south"))
    meta = json.loads((tmp_path / "data" / "meta.json").read_text())
    meta["maps"]["file_name"] = "v2/maps.jsonl"
    (tmp_path / "data" / "meta.json").write_text(json.dumps(meta))

    run_main("--output-dir", str(out), "--datasets", "receipts")
    assert _answers_and_token_counts(out / "meta.json") == [("a bar chart", None), ("south", None), ("total", 2)]


def test_deleted_earlier_output_is_not_reused(run_main, tmp_path):
    out = tmp_path / "out"
    run_main("--output-dir", str(out), "--datasets", "maps")
    (out / "maps.jsonl").unlink()

    run_main("--output-dir", str(out), "--datasets", "receipts")
    assert _answers_and_token_counts(out / "meta.json") == [("a bar chart", None), ("north", None), ("total", 2)]


def test_output_dir_refuses_to_write_two_datasets_to_one_file(run_main, tmp_path):
    meta = {"a/b": {"file_name": "charts/train.jsonl"}, "a_b": {"file_name": "receipts/train.jsonl"}}
    (tmp_path / "data" / "meta.json").write_text(json.dumps(meta))

    with pytest.raises(ValueError, match="a_b_train.jsonl"):
        run_main("--output-dir", "out")
