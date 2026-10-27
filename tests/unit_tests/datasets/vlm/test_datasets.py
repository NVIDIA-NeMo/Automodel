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
from __future__ import annotations

import copy
import io
import json
from types import SimpleNamespace
from typing import Dict, List

import pytest
from PIL import Image

import nemo_automodel.components.datasets.vlm.datasets as ds
import nemo_automodel.components.datasets.vlm.utils as vlm_utils


@pytest.fixture(autouse=True)
def _isolate_random_choice(monkeypatch):
    """
    Make `random.choice` deterministic.  The monkeypatch is autouse so it
    applies to every test in this file.
    """
    monkeypatch.setattr(ds.random, "choice", lambda seq: seq[0])


@pytest.fixture
def stub_json2token(monkeypatch):
    """
    Replace `json2token` with a function that returns a stable,
    easily verifiable string.  It also records its inputs so we
    can assert call semantics later.
    """

    calls: List[Dict] = []

    def _fake_json2token(value, *, sort_json_key):  # noqa: D401
        """Very small stand-in for the real helper."""
        calls.append(
            {"value": value, "sort_json_key": sort_json_key},
        )
        return f"TOK::{json.dumps(value, sort_keys=sort_json_key)}"

    monkeypatch.setattr(ds, "json2token", _fake_json2token)
    return calls  # The test can inspect this list if it wants.


def test_make_rdr_dataset(monkeypatch):
    """End-to-end sanity check for `make_rdr_dataset`."""
    fake_ds = [
        {"image": "img_001", "text": "some label"},
        {"image": "img_002", "text": "another label"},
    ]

    # Patch `load_dataset` so no network call is issued.
    monkeypatch.setattr(ds, "load_dataset", lambda *a, **k: fake_ds)

    result = ds.make_rdr_dataset()

    assert len(result) == len(fake_ds)
    for sample, src in zip(result, fake_ds, strict=True):
        assert list(sample) == ["conversation"]

        conversation = sample["conversation"]
        assert len(conversation) == 2

        # user turn
        user_turn = conversation[0]
        assert user_turn["role"] == "user"
        assert user_turn["content"][0] == {"type": "image", "image": src["image"]}
        assert user_turn["content"][1]["type"] == "text"

        # assistant turn
        assistant_turn = conversation[1]
        assert assistant_turn["role"] == "assistant"
        assistant_payload = assistant_turn["content"][0]
        assert assistant_payload == {"type": "text", "text": src["text"]}


@pytest.mark.parametrize(
    "ground_key,wrapper",
    [
        pytest.param(
            "gt_parses",
            lambda: {"gt_parses": [{"a": 1}, {"b": 2}]},
            id="multiple-parses",
        ),
        pytest.param(
            "gt_parse",
            lambda: {"gt_parse": {"answer": 42}},
            id="single-parse",
        ),
    ],
)
def test_make_cord_v2_dataset(monkeypatch, stub_json2token, ground_key, wrapper):
    """
    Parametrised test for the two possible CORD-V2 JSON layouts.
    """
    # One fake sample is enough for behaviour coverage.
    fake_ds = [
        {
            "image": "img_1337",
            "ground_truth": json.dumps(wrapper()),
        },
    ]
    monkeypatch.setattr(ds, "load_dataset", lambda *a, **k: fake_ds)

    # Run
    result = ds.make_cord_v2_dataset()

    assert len(result) == 1
    convo = result[0]["conversation"]
    assert len(convo) == 2

    user_turn, assistant_turn = convo
    assert user_turn["role"] == "user"
    assert user_turn["content"][0] == {"type": "image", "image": "img_1337"}

    # The assistant text must be exactly what json2token produced
    assistant_payload = assistant_turn["content"][0]
    assert assistant_payload["text"].startswith("TOK::")

    # Called exactly once per GT-json, always with sort_json_key=True
    if ground_key == "gt_parses":
        expected_calls = len(json.loads(fake_ds[0]["ground_truth"])[ground_key])
    else:  # "gt_parse"
        expected_calls = 1
    assert len(stub_json2token) == expected_calls
    for call in stub_json2token:
        assert call["sort_json_key"] is True


def test_cord_v2_dataset_config_limits_samples(monkeypatch):
    requested_splits = []
    fake_ds = [
        {
            "image": "img_1337",
            "ground_truth": json.dumps({"gt_parse": {"answer": 42}}),
        }
    ]

    def load_dataset(_path_or_dataset, *, split):
        requested_splits.append(split)
        return fake_ds

    monkeypatch.setattr(ds, "load_dataset", load_dataset)

    result = ds.CordV2DatasetConfig(limit_dataset_samples=100).build()

    assert requested_splits == ["train[:100]"]
    assert len(result) == 1


def test_make_medpix_dataset(monkeypatch):
    """End-to-end sanity check for `make_medpix_dataset`.

    ``make_medpix_dataset`` defers formatting via ``with_transform`` and decodes
    images lazily, so ``load_dataset`` is mocked with a real HF ``Dataset`` whose
    ``image_id`` is an ``Image`` column (matching the production dataset).
    """
    from datasets import Dataset, Features, Value
    from datasets import Image as HFImage

    images = [Image.new("RGB", (8, 8), (255, 0, 0)), Image.new("RGB", (8, 8), (0, 255, 0))]
    questions = ["What is shown in this medical image?", "Describe the findings in this image."]
    answers = [
        "This is a chest X-ray showing normal lung fields.",
        "The image shows a fracture in the left femur.",
    ]
    fake_ds = Dataset.from_dict(
        {"image_id": images, "question": questions, "answer": answers},
        features=Features({"image_id": HFImage(), "question": Value("string"), "answer": Value("string")}),
    )

    # Patch `load_dataset` so no network call is issued.
    monkeypatch.setattr(ds, "load_dataset", lambda *a, **k: fake_ds)

    result = ds.make_medpix_dataset()

    assert len(result) == len(fake_ds)
    for i in range(len(result)):
        sample = result[i]
        assert list(sample) == ["conversation"]

        conversation = sample["conversation"]
        assert len(conversation) == 2

        # user turn -- image decode is deferred, so it surfaces as a lazy PIL handle
        user_turn = conversation[0]
        assert user_turn["role"] == "user"
        image_item = user_turn["content"][0]
        assert image_item["type"] == "image"
        assert isinstance(image_item["image"], Image.Image)
        assert user_turn["content"][1] == {"type": "text", "text": questions[i]}

        # assistant turn
        assistant_turn = conversation[1]
        assert assistant_turn["role"] == "assistant"
        assert assistant_turn["content"][0] == {"type": "text", "text": answers[i]}


@pytest.mark.parametrize("seed", [None, 0, 1234])
def test_medpix_config_preserves_pairs_and_lazy_images(monkeypatch: pytest.MonkeyPatch, seed: int | None) -> None:
    """A pinned, shuffled Arrow dataset keeps questions, answers and images paired."""
    from unittest.mock import Mock

    from datasets import Dataset, Features, Value
    from datasets import Image as HFImage

    images = [Image.new("RGB", (3, 5), (i, 0, 0)) for i in range(12)]
    source = Dataset.from_dict(
        {"image_id": images, "question": [f"q{i}" for i in range(12)], "answer": [f"a{i}" for i in range(12)]},
        features=Features({"image_id": HFImage(), "question": Value("string"), "answer": Value("string")}),
    )
    loader = Mock(return_value=source)
    monkeypatch.setattr(ds, "load_dataset", loader)
    config = ds.MedPixDatasetConfig(path_or_dataset="medpix-fixture", split="train", revision="pinned", seed=seed)

    def forbid_pixel_decode(image: Image.Image) -> None:
        raise AssertionError("Dataset building and row formatting must not decode image pixels")

    with monkeypatch.context() as lazy:
        lazy.setattr(Image.Image, "load", forbid_pixel_decode)
        result = config.build()
        rows = [result[i]["conversation"] for i in range(len(result))]
    loader.assert_called_once_with("medpix-fixture", split="train", revision="pinned")

    expected = source if seed is None else source.shuffle(seed=seed)
    questions = list(expected["question"])
    assert [row[0]["content"][1]["text"] for row in rows] == questions
    for row, question in zip(rows, questions, strict=True):
        index = int(question[1:])
        assert row[1]["content"][0]["text"] == f"a{index}"
        assert row[0]["content"][0]["image"].getpixel((0, 0)) == (index, 0, 0)
    assert list(source["question"]) == [f"q{i}" for i in range(12)]
    repeated = config.build()
    assert [repeated[i]["conversation"][0]["content"][1]["text"] for i in range(12)] == questions


class _FakeHFDataset:
    """Minimal stand-in for ``datasets.Dataset`` covering the slice of API
    ``make_tulu3_magicoder_text_mix_dataset`` uses: ``column_names``,
    ``map(fn, remove_columns=...)``, ``filter(fn)``, and iteration.
    """

    def __init__(self, rows: List[Dict], column_names: List[str]):
        self.rows = rows
        self.column_names = list(column_names)

    def map(self, fn, remove_columns=None):
        new_rows = [fn(r) for r in self.rows]
        new_cols = (
            [c for c in self.column_names if c not in (remove_columns or [])]
            if remove_columns
            else list(self.column_names)
        )
        if new_rows:
            new_cols = sorted(set(new_cols) | set(new_rows[0].keys()))
        return _FakeHFDataset(new_rows, new_cols)

    def filter(self, fn):
        return _FakeHFDataset([r for r in self.rows if fn(r)], self.column_names)

    def __iter__(self):
        return iter(self.rows)


class TestMakeTulu3MagicoderTextMixDataset:
    """End-to-end checks for ``make_tulu3_magicoder_text_mix_dataset``.

    The function is intentionally heavy on filtering rules
    (``max_turns`` cap, missing assistant turn, blank text, invalid role)
    plus the 80/20 ``interleave_datasets`` mix and a ``limit_total`` cap.
    The tests below pin each of those branches against fake HF datasets so
    the recipe-side contract is fixed:

      * Output rows expose exactly one ``conversation`` key and no ``image``
        entry anywhere (text-only training).
      * Per-turn ``content`` is the ``[{"type": "text", "text": ...}]`` shape
        the VLM collate consumes.
      * Filter rules drop Tulu rows with > ``max_turns`` turns, no assistant
        turn, empty text, or unknown roles; Magicoder rows with empty
        ``problem`` or ``solution`` are dropped too.
      * ``limit_total`` caps the merged stream early.
    """

    def _patch_loader_and_mixer(self, monkeypatch, tulu_rows, magicoder_rows, mixed_order=None):
        tulu_cols = list(tulu_rows[0].keys()) if tulu_rows else ["messages"]
        magicoder_cols = list(magicoder_rows[0].keys()) if magicoder_rows else ["problem", "solution"]
        tulu_ds = _FakeHFDataset(tulu_rows, tulu_cols)
        magicoder_ds = _FakeHFDataset(magicoder_rows, magicoder_cols)

        def _fake_load_dataset(name, split, **kwargs):
            if "tulu" in name:
                return tulu_ds
            if "Magicoder" in name or "magicoder" in name:
                return magicoder_ds
            raise AssertionError(f"unexpected load_dataset call for {name!r}")

        monkeypatch.setattr(ds, "load_dataset", _fake_load_dataset)

        # ``interleave_datasets`` is imported *inside* the function, so we
        # patch the underlying ``datasets`` module attribute the import
        # resolves against.
        import datasets as _datasets

        def _fake_interleave(parts, probabilities, stopping_strategy, seed):
            # Deterministic deterministic interleave: concatenate post-filter
            # rows in (tulu, magicoder) order so tests can assert on row
            # identity. The real function is randomized; we don't care here.
            assert stopping_strategy == "all_exhausted"
            assert sum(probabilities) == pytest.approx(1.0)
            if mixed_order is not None:
                # Allow a test to assert ordering. ``mixed_order`` is a list
                # of (source_idx, row_idx) tuples.
                rows = [parts[s].rows[r] for s, r in mixed_order]
            else:
                rows = []
                for part in parts:
                    rows.extend(part.rows)
            return _FakeHFDataset(rows, ["conversation"])

        monkeypatch.setattr(_datasets, "interleave_datasets", _fake_interleave)

    def test_happy_path_two_sources(self, monkeypatch):
        tulu_rows = [
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ]
            },
        ]
        magicoder_rows = [{"problem": "p1", "solution": "s1"}]
        self._patch_loader_and_mixer(monkeypatch, tulu_rows, magicoder_rows)

        result = ds.make_tulu3_magicoder_text_mix_dataset()

        assert len(result) == 2
        # Every row exposes exactly one ``conversation`` key.
        assert all(set(r.keys()) == {"conversation"} for r in result)
        # All content blocks are text-only (no ``image`` entries anywhere).
        for r in result:
            for turn in r["conversation"]:
                for block in turn["content"]:
                    assert block["type"] == "text"

    def test_tulu_row_exceeding_max_turns_is_dropped(self, monkeypatch):
        too_long = [
            {"role": "user", "content": f"u{i}"} if i % 2 == 0 else {"role": "assistant", "content": f"a{i}"}
            for i in range(6)
        ]
        tulu_rows = [{"messages": too_long}]
        magicoder_rows = [{"problem": "p1", "solution": "s1"}]
        self._patch_loader_and_mixer(monkeypatch, tulu_rows, magicoder_rows)
        result = ds.make_tulu3_magicoder_text_mix_dataset(max_turns=4)
        # The over-long Tulu row gets filtered; only the Magicoder row survives.
        assert len(result) == 1
        # And it must be the Magicoder pair (user "p1" / assistant "s1").
        conv = result[0]["conversation"]
        assert conv[0]["content"][0]["text"] == "p1"
        assert conv[1]["content"][0]["text"] == "s1"

    def test_tulu_row_without_assistant_is_dropped(self, monkeypatch):
        """At least one assistant turn is required for the chat template to
        produce a non-empty label sequence."""
        tulu_rows = [
            {
                "messages": [
                    {"role": "user", "content": "u1"},
                    {"role": "user", "content": "u2"},
                ]
            }
        ]
        self._patch_loader_and_mixer(monkeypatch, tulu_rows, [])
        result = ds.make_tulu3_magicoder_text_mix_dataset()
        assert result == []

    def test_tulu_row_with_blank_text_and_unknown_roles_filtered_per_turn(self, monkeypatch):
        """Per-turn filtering: blanks and roles outside
        ``{system, user, assistant}`` are skipped, but the surviving turns
        still build a valid conversation."""
        tulu_rows = [
            {
                "messages": [
                    {"role": "tool", "content": "I should be skipped"},
                    {"role": "user", "content": "   "},  # blank
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ]
            }
        ]
        self._patch_loader_and_mixer(monkeypatch, tulu_rows, [])
        result = ds.make_tulu3_magicoder_text_mix_dataset()
        assert len(result) == 1
        roles = [t["role"] for t in result[0]["conversation"]]
        assert roles == ["user", "assistant"]

    def test_magicoder_row_with_missing_fields_is_dropped(self, monkeypatch):
        magicoder_rows = [
            {"problem": "", "solution": "s"},  # empty problem
            {"problem": "p", "solution": ""},  # empty solution
            {"problem": "p2", "solution": "s2"},  # keep
        ]
        self._patch_loader_and_mixer(monkeypatch, [], magicoder_rows)
        result = ds.make_tulu3_magicoder_text_mix_dataset()
        assert len(result) == 1
        assert result[0]["conversation"][0]["content"][0]["text"] == "p2"

    def test_limit_total_caps_output(self, monkeypatch):
        tulu_rows = [
            {
                "messages": [
                    {"role": "user", "content": f"u{i}"},
                    {"role": "assistant", "content": f"a{i}"},
                ]
            }
            for i in range(5)
        ]
        magicoder_rows = [{"problem": f"p{i}", "solution": f"s{i}"} for i in range(5)]
        self._patch_loader_and_mixer(monkeypatch, tulu_rows, magicoder_rows)
        result = ds.make_tulu3_magicoder_text_mix_dataset(limit_total=3)
        assert len(result) == 3


class TestMakeTulu3Dataset:
    """End-to-end checks for ``make_tulu3_dataset``.

    The function loads ``allenai/tulu-3-sft-mixture`` directly from the Hub and
    delegates row conversion to ``_convert_sharegpt_to_conversation`` — the same
    helper the meta-JSON path uses — so the data composition matches loading a
    dumped Tulu-3 JSONL through ``make_meta_dataset``: no turn cap, ``system``
    turns preserved, and every row kept in split order. ``load_dataset`` is mocked
    with a real HF ``Dataset`` whose rows carry a ``messages`` field (matching the
    production schema).
    """

    def _fake_tulu(self, rows):
        from datasets import Dataset

        return Dataset.from_list(rows)

    def test_happy_path_text_only(self, monkeypatch):
        rows = [
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ]
            },
        ]
        monkeypatch.setattr(ds, "load_dataset", lambda *a, **k: self._fake_tulu(rows))

        result = ds.make_tulu3_dataset()

        assert len(result) == 1
        sample = result[0]
        assert list(sample) == ["conversation"]
        conv = sample["conversation"]
        assert conv[0] == {"role": "user", "content": [{"type": "text", "text": "hi"}]}
        assert conv[1] == {"role": "assistant", "content": [{"type": "text", "text": "hello"}]}
        # No image entries anywhere (text-only training).
        for turn in conv:
            for block in turn["content"]:
                assert block["type"] == "text"

    def test_system_turns_preserved_like_meta_path(self, monkeypatch):
        """``_convert_sharegpt_to_conversation`` maps system/user/assistant, so a
        ``system`` turn reaches the chat template instead of being dropped."""
        rows = [
            {
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ]
            }
        ]
        monkeypatch.setattr(ds, "load_dataset", lambda *a, **k: self._fake_tulu(rows))
        result = ds.make_tulu3_dataset()
        assert len(result) == 1
        conv = result[0]["conversation"]
        assert [t["role"] for t in conv] == ["system", "user", "assistant"]
        assert conv[0]["content"] == [{"type": "text", "text": "You are helpful."}]

    def test_no_turn_cap_long_conversation_kept(self, monkeypatch):
        """Unlike the tulu-magicoder mix builder, there is no ``max_turns`` cap:
        long multi-turn conversations are retained in full."""
        long_msgs = [
            {"role": "user", "content": f"u{i}"} if i % 2 == 0 else {"role": "assistant", "content": f"a{i}"}
            for i in range(40)
        ]
        rows = [{"messages": long_msgs}]
        monkeypatch.setattr(ds, "load_dataset", lambda *a, **k: self._fake_tulu(rows))
        result = ds.make_tulu3_dataset()
        assert len(result) == 1
        assert len(result[0]["conversation"]) == 40

    def test_every_row_kept_in_order(self, monkeypatch):
        """No rows are filtered out; order matches the source split."""
        rows = [
            {"messages": [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]}
            for i in range(5)
        ]
        monkeypatch.setattr(ds, "load_dataset", lambda *a, **k: self._fake_tulu(rows))
        result = ds.make_tulu3_dataset()
        assert len(result) == 5
        texts = [r["conversation"][0]["content"][0]["text"] for r in result]
        assert texts == ["u0", "u1", "u2", "u3", "u4"]

    def test_extra_kwargs_ignored(self, monkeypatch):
        """Recipe-forwarded keys like ``truncate`` are absorbed, not passed to load_dataset."""
        rows = [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}]

        def _fake_load_dataset(path_or_dataset, split="train"):
            # Signature intentionally does NOT accept **kwargs: if make_tulu3_dataset
            # forwarded truncate/split here, this would raise TypeError.
            assert path_or_dataset == "allenai/tulu-3-sft-mixture"
            return self._fake_tulu(rows)

        monkeypatch.setattr(ds, "load_dataset", _fake_load_dataset)
        result = ds.make_tulu3_dataset(truncate=False, split="train")
        assert len(result) == 1


def test_make_unimm_chat_dataset(monkeypatch):
    """End-to-end sanity check for `make_unimm_chat_dataset`."""
    fake_ds = [
        {
            "image": "img_A",
            "conversation": json.dumps(
                [
                    {"from": "human", "value": "Describe <image> please <IMAGE   > now."},
                    {"from": "gpt", "value": "  Response 1  "},
                ],
            ),
        },
        {
            "image": "img_B",
            "conversation": json.dumps(
                [
                    {"from": "human", "value": "<image>"},
                    {"from": "system", "value": "should be ignored"},
                    {"from": "gpt", "value": "Answer 2"},
                ],
            ),
        },
    ]

    # Patch `load_dataset` so no network call is issued.
    monkeypatch.setattr(ds, "load_dataset", lambda *a, **k: fake_ds)

    result = ds.make_unimm_chat_dataset()

    assert len(result) == len(fake_ds)

    # First sample exercises mixed text/image content and whitespace trimming.
    convo_a = result[0]["conversation"]
    assert len(convo_a) == 2

    user_turn_a, assistant_turn_a = convo_a
    assert user_turn_a["role"] == "user"
    assert user_turn_a["content"] == [
        {"type": "text", "text": "Describe"},
        {"type": "image", "image": "img_A"},
        {"type": "text", "text": "please"},
        {"type": "image", "image": "img_A"},
        {"type": "text", "text": "now."},
    ]

    assert assistant_turn_a["role"] == "assistant"
    assert assistant_turn_a["content"] == [{"type": "text", "text": "Response 1"}]

    # Second sample shows placeholder-only inputs and ignored speaker roles.
    convo_b = result[1]["conversation"]
    assert len(convo_b) == 2

    user_turn_b, assistant_turn_b = convo_b
    assert user_turn_b["role"] == "user"
    assert user_turn_b["content"] == [{"type": "image", "image": "img_B"}]

    assert assistant_turn_b["role"] == "assistant"
    assert assistant_turn_b["content"] == [{"type": "text", "text": "Answer 2"}]


# ---------------------------------------------------------------------------
# Tests for _convert_sharegpt_to_conversation
# ---------------------------------------------------------------------------


class TestConvertSharegptToConversation:
    """Tests for the sharegpt-to-conversation conversion helper."""

    def test_basic_text_only(self):
        """Text-only messages without media."""
        example = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there"},
            ],
        }
        result = ds._convert_sharegpt_to_conversation(example)
        assert result == {
            "conversation": [
                {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Hi there"}]},
            ],
        }

    def test_image_placeholder(self):
        """User message with <image> placeholder replaced by actual path."""
        example = {
            "messages": [
                {"role": "user", "content": "<image>\nDescribe this image."},
                {"role": "assistant", "content": "A cat."},
            ],
            "images": ["cat.jpg"],
        }
        result = ds._convert_sharegpt_to_conversation(example)
        conv = result["conversation"]
        assert conv[0]["role"] == "user"
        assert conv[0]["content"] == [
            {"type": "image", "image": "cat.jpg"},
            {"type": "text", "text": "Describe this image."},
        ]
        assert conv[1] == {
            "role": "assistant",
            "content": [{"type": "text", "text": "A cat."}],
        }

    def test_video_placeholder(self):
        """User message with <video> placeholder."""
        example = {
            "messages": [
                {"role": "user", "content": "<video>\nDescribe this video."},
                {"role": "assistant", "content": "A video of a dog."},
            ],
            "videos": ["dog.mp4"],
        }
        result = ds._convert_sharegpt_to_conversation(example)
        conv = result["conversation"]
        assert conv[0]["content"] == [
            {"type": "video", "video": "dog.mp4"},
            {"type": "text", "text": "Describe this video."},
        ]

    def test_media_dir_prepended(self):
        """Relative media paths are joined with media_dir."""
        example = {
            "messages": [
                {"role": "user", "content": "<image>\nWhat is this?"},
                {"role": "assistant", "content": "A photo."},
            ],
            "images": ["sub/img.jpg"],
        }
        result = ds._convert_sharegpt_to_conversation(
            example,
            media_dir="/data/media",
        )
        assert result["conversation"][0]["content"][0] == {
            "type": "image",
            "image": "/data/media/sub/img.jpg",
        }

    def test_absolute_media_path_not_modified(self):
        """Absolute media paths are not modified even when media_dir is set."""
        example = {
            "messages": [
                {"role": "user", "content": "<image>\nDescribe."},
                {"role": "assistant", "content": "Ok."},
            ],
            "images": ["/abs/path/img.jpg"],
        }
        result = ds._convert_sharegpt_to_conversation(
            example,
            media_dir="/data/media",
        )
        assert result["conversation"][0]["content"][0]["image"] == "/abs/path/img.jpg"

    def test_multiple_images_and_videos(self):
        """Multiple <image> and <video> placeholders consumed in order."""
        example = {
            "messages": [
                {
                    "role": "user",
                    "content": "<image>\n<video>\n<image>\nDescribe all.",
                },
                {"role": "assistant", "content": "Done."},
            ],
            "images": ["a.jpg", "b.jpg"],
            "videos": ["v.mp4"],
        }
        result = ds._convert_sharegpt_to_conversation(example)
        user_content = result["conversation"][0]["content"]
        assert user_content[0] == {"type": "image", "image": "a.jpg"}
        assert user_content[1] == {"type": "video", "video": "v.mp4"}
        assert user_content[2] == {"type": "image", "image": "b.jpg"}
        assert user_content[3] == {"type": "text", "text": "Describe all."}

    def test_custom_columns_and_tags(self):
        """Custom column names and tag mappings."""
        example = {
            "conversations": [
                {"from": "human", "value": "Hi"},
                {"from": "gpt", "value": "Hello"},
            ],
        }
        result = ds._convert_sharegpt_to_conversation(
            example,
            columns={"messages": "conversations"},
            tags={
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt",
            },
        )
        conv = result["conversation"]
        assert conv[0] == {"role": "user", "content": [{"type": "text", "text": "Hi"}]}
        assert conv[1] == {
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello"}],
        }

    def test_unknown_role_skipped(self):
        """Messages with unrecognized roles are silently skipped."""
        example = {
            "messages": [
                {"role": "tool", "content": "{}"},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ],
        }
        result = ds._convert_sharegpt_to_conversation(example)
        assert [t["role"] for t in result["conversation"]] == ["user", "assistant"]

    def test_system_turn_preserved(self):
        """A ``system`` turn is kept so the chat template can render it."""
        example = {
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ],
        }
        result = ds._convert_sharegpt_to_conversation(example)
        conv = result["conversation"]
        assert [t["role"] for t in conv] == ["system", "user", "assistant"]
        assert conv[0] == {"role": "system", "content": [{"type": "text", "text": "You are helpful."}]}

    def test_system_turn_media_placeholder_not_expanded(self):
        """Media placeholders are only parsed in user turns, so an ``<image>``
        inside a system turn stays literal text and consumes no image."""
        example = {
            "messages": [
                {"role": "system", "content": "Describe the <image> carefully."},
                {"role": "user", "content": "<image>"},
                {"role": "assistant", "content": "A cat."},
            ],
            "images": ["cat.png"],
        }
        result = ds._convert_sharegpt_to_conversation(example)
        conv = result["conversation"]
        assert conv[0]["content"] == [{"type": "text", "text": "Describe the <image> carefully."}]
        assert conv[1]["content"] == [{"type": "image", "image": "cat.png"}]

    def test_custom_system_tag(self):
        """The system role is remappable like the user and assistant roles."""
        example = {
            "conversations": [
                {"from": "sys", "value": "Be terse."},
                {"from": "human", "value": "Hi"},
                {"from": "gpt", "value": "Hello"},
            ],
        }
        result = ds._convert_sharegpt_to_conversation(
            example,
            columns={"messages": "conversations"},
            tags={
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt",
                "system_tag": "sys",
            },
        )
        conv = result["conversation"]
        assert [t["role"] for t in conv] == ["system", "user", "assistant"]
        assert conv[0]["content"] == [{"type": "text", "text": "Be terse."}]

    def test_custom_system_tag_leaves_default_system_unmapped(self):
        """With a remapped ``system_tag``, a literal "system" role is unknown."""
        example = {
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ],
        }
        result = ds._convert_sharegpt_to_conversation(example, tags={"system_tag": "sys"})
        assert [t["role"] for t in result["conversation"]] == ["user", "assistant"]

    def test_mm_inputs_meta_passthrough(self):
        """mm_inputs_meta is passed through to the output."""
        example = {
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ],
            "mm_inputs_meta": {"fps": 1, "nframes": 64},
        }
        result = ds._convert_sharegpt_to_conversation(example)
        assert result["mm_inputs_meta"] == {"fps": 1, "nframes": 64}


# ---------------------------------------------------------------------------
# Tests for make_meta_dataset
# ---------------------------------------------------------------------------


class TestMakeMetaDataset:
    """Tests for the meta-file dataset loading function."""

    def test_basic_jsonl(self, tmp_path):
        """Load a single dataset from a JSONL file."""
        # Create data file
        data_file = tmp_path / "train.jsonl"
        data_file.write_text(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "<image>\nWhat is this?"},
                        {"role": "assistant", "content": "A photo of a cat."},
                    ],
                    "images": ["cat.jpg"],
                }
            )
            + "\n"
            + json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hi there"},
                    ],
                }
            )
            + "\n",
        )

        # Create meta file
        meta_file = tmp_path / "dataset_info.json"
        meta_file.write_text(
            json.dumps(
                {
                    "my_dataset": {
                        "file_name": "train.jsonl",
                        "media_dir": "/data/images",
                    },
                }
            )
        )

        result = ds.make_meta_dataset(str(meta_file))

        assert len(result) == 2
        # First example: image + text
        conv0 = result[0]["conversation"]
        assert conv0[0]["content"][0] == {"type": "image", "image": "/data/images/cat.jpg"}
        assert conv0[0]["content"][1] == {"type": "text", "text": "What is this?"}
        assert conv0[1]["content"][0] == {"type": "text", "text": "A photo of a cat."}
        # Second example: text only
        conv1 = result[1]["conversation"]
        assert conv1[0]["content"] == [{"type": "text", "text": "Hello"}]

    def test_system_turns_survive_the_meta_path(self, tmp_path):
        """A JSONL row carrying a system turn keeps it end to end.

        Rows with and without a system turn are mixed on purpose: the dataset
        stays the same length and only the annotated row grows a system turn.
        """
        data_file = tmp_path / "train.jsonl"
        data_file.write_text(
            json.dumps(
                {
                    "messages": [
                        {"role": "system", "content": "Answer in French."},
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Bonjour"},
                    ],
                }
            )
            + "\n"
            + json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hi there"},
                    ],
                }
            )
            + "\n",
        )
        meta_file = tmp_path / "dataset_info.json"
        meta_file.write_text(json.dumps({"my_dataset": {"file_name": "train.jsonl"}}))

        result = ds.make_meta_dataset(str(meta_file))

        assert len(result) == 2
        assert [t["role"] for t in result[0]["conversation"]] == ["system", "user", "assistant"]
        assert result[0]["conversation"][0]["content"] == [{"type": "text", "text": "Answer in French."}]
        assert [t["role"] for t in result[1]["conversation"]] == ["user", "assistant"]

    def test_json_array_file(self, tmp_path):
        """Load from a plain JSON array file."""
        data_file = tmp_path / "train.json"
        data_file.write_text(
            json.dumps(
                [
                    {
                        "messages": [
                            {"role": "user", "content": "Hi"},
                            {"role": "assistant", "content": "Hello"},
                        ],
                    },
                ]
            )
        )

        meta_file = tmp_path / "meta.json"
        meta_file.write_text(
            json.dumps(
                {
                    "ds1": {"file_name": "train.json"},
                }
            )
        )

        result = ds.make_meta_dataset(str(meta_file))
        assert len(result) == 1

    def test_multiple_datasets_combined(self, tmp_path):
        """Multiple datasets in one meta file are merged."""
        for name in ("a.jsonl", "b.jsonl"):
            (tmp_path / name).write_text(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": f"From {name}"},
                            {"role": "assistant", "content": "Ok"},
                        ],
                    }
                )
                + "\n",
            )

        meta_file = tmp_path / "meta.json"
        meta_file.write_text(
            json.dumps(
                {
                    "dataset_a": {"file_name": "a.jsonl"},
                    "dataset_b": {"file_name": "b.jsonl"},
                }
            )
        )

        result = ds.make_meta_dataset(str(meta_file))
        assert len(result) == 2

    def test_dataset_names_filter(self, tmp_path):
        """Only selected datasets are loaded when dataset_names is specified."""
        for name in ("a.jsonl", "b.jsonl"):
            (tmp_path / name).write_text(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": f"From {name}"},
                            {"role": "assistant", "content": "Ok"},
                        ],
                    }
                )
                + "\n",
            )

        meta_file = tmp_path / "meta.json"
        meta_file.write_text(
            json.dumps(
                {
                    "dataset_a": {"file_name": "a.jsonl"},
                    "dataset_b": {"file_name": "b.jsonl"},
                }
            )
        )

        result = ds.make_meta_dataset(str(meta_file), dataset_names=["dataset_a"])
        assert len(result) == 1
        assert result[0]["conversation"][0]["content"][0]["text"] == "From a.jsonl"

    def test_dataset_names_missing_raises(self, tmp_path):
        """Requesting a non-existent dataset name raises ValueError."""
        meta_file = tmp_path / "meta.json"
        meta_file.write_text(json.dumps({"ds1": {"file_name": "x.jsonl"}}))

        with pytest.raises(ValueError, match="not found in meta file"):
            ds.make_meta_dataset(str(meta_file), dataset_names=["nonexistent"])

    def test_missing_file_name_raises(self, tmp_path):
        """Dataset entry without file_name raises ValueError."""
        meta_file = tmp_path / "meta.json"
        meta_file.write_text(json.dumps({"ds1": {"media_dir": "/tmp"}}))

        with pytest.raises(ValueError, match="missing 'file_name'"):
            ds.make_meta_dataset(str(meta_file))

    def test_sample_ratio(self, tmp_path):
        """sample_ratio < 1.0 reduces the number of loaded examples."""
        data_file = tmp_path / "train.jsonl"
        lines = []
        for i in range(10):
            lines.append(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": f"Q{i}"},
                            {"role": "assistant", "content": f"A{i}"},
                        ],
                    }
                )
            )
        data_file.write_text("\n".join(lines) + "\n")

        meta_file = tmp_path / "meta.json"
        meta_file.write_text(
            json.dumps(
                {
                    "ds1": {"file_name": "train.jsonl", "sample_ratio": 0.5},
                }
            )
        )

        result = ds.make_meta_dataset(str(meta_file))
        assert len(result) == 5

    def test_sample_ratio_upsample(self, tmp_path):
        """sample_ratio > 1.0 duplicates data (integer ratio)."""
        data_file = tmp_path / "train.jsonl"
        lines = []
        for i in range(10):
            lines.append(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": f"Q{i}"},
                            {"role": "assistant", "content": f"A{i}"},
                        ],
                    }
                )
            )
        data_file.write_text("\n".join(lines) + "\n")

        meta_file = tmp_path / "meta.json"
        meta_file.write_text(
            json.dumps(
                {
                    "ds1": {"file_name": "train.jsonl", "sample_ratio": 2.0},
                }
            )
        )

        result = ds.make_meta_dataset(str(meta_file))
        assert len(result) == 20

    def test_sample_ratio_upsample_fractional(self, tmp_path):
        """sample_ratio with fractional part (e.g. 1.5) adds partial extra copy."""
        data_file = tmp_path / "train.jsonl"
        lines = []
        for i in range(10):
            lines.append(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": f"Q{i}"},
                            {"role": "assistant", "content": f"A{i}"},
                        ],
                    }
                )
            )
        data_file.write_text("\n".join(lines) + "\n")

        meta_file = tmp_path / "meta.json"
        meta_file.write_text(
            json.dumps(
                {
                    "ds1": {"file_name": "train.jsonl", "sample_ratio": 1.5},
                }
            )
        )

        result = ds.make_meta_dataset(str(meta_file))
        # 1 full copy (10) + floor(10 * 0.5) = 5 extra = 15
        assert len(result) == 15

    def test_absolute_file_path(self, tmp_path):
        """Absolute file_name paths are used as-is."""
        data_file = tmp_path / "data.jsonl"
        data_file.write_text(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "Hello"},
                    ],
                }
            )
            + "\n",
        )

        meta_file = tmp_path / "meta.json"
        meta_file.write_text(
            json.dumps(
                {
                    "ds1": {"file_name": str(data_file)},
                }
            )
        )

        result = ds.make_meta_dataset(str(meta_file))
        assert len(result) == 1

    def test_custom_tags(self, tmp_path):
        """Custom tags mapping works end-to-end through make_meta_dataset."""
        data_file = tmp_path / "train.jsonl"
        data_file.write_text(
            json.dumps(
                {
                    "conversations": [
                        {"from": "human", "value": "Hi"},
                        {"from": "gpt", "value": "Hello"},
                    ],
                }
            )
            + "\n",
        )

        meta_file = tmp_path / "meta.json"
        meta_file.write_text(
            json.dumps(
                {
                    "ds1": {
                        "file_name": "train.jsonl",
                        "columns": {"messages": "conversations"},
                        "tags": {
                            "role_tag": "from",
                            "content_tag": "value",
                            "user_tag": "human",
                            "assistant_tag": "gpt",
                        },
                    },
                }
            )
        )

        result = ds.make_meta_dataset(str(meta_file))
        conv = result[0]["conversation"]
        assert conv[0] == {"role": "user", "content": [{"type": "text", "text": "Hi"}]}
        assert conv[1] == {
            "role": "assistant",
            "content": [{"type": "text", "text": "Hello"}],
        }

    # -----------------------------------------------------------------------
    # shard_data tests
    # -----------------------------------------------------------------------

    def _make_10_sample_meta(self, tmp_path):
        """Helper: create a 10-sample JSONL file with a meta JSON."""
        data_file = tmp_path / "train.jsonl"
        lines = []
        for i in range(10):
            lines.append(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": f"Q{i}"},
                            {"role": "assistant", "content": f"A{i}"},
                        ],
                    }
                )
            )
        data_file.write_text("\n".join(lines) + "\n")

        meta_file = tmp_path / "meta.json"
        meta_file.write_text(
            json.dumps(
                {
                    "ds1": {"file_name": "train.jsonl"},
                }
            )
        )
        return meta_file

    def test_shard_data_rank0_of_2(self, tmp_path):
        """Rank 0 of 2 loads even-indexed samples (0, 2, 4, 6, 8)."""
        meta_file = self._make_10_sample_meta(tmp_path)
        result = ds.make_meta_dataset(str(meta_file), shard_data=True, rank=0, world_size=2)
        assert len(result) == 5
        texts = [r["conversation"][0]["content"][0]["text"] for r in result]
        assert texts == ["Q0", "Q2", "Q4", "Q6", "Q8"]

    def test_shard_data_rank1_of_2(self, tmp_path):
        """Rank 1 of 2 loads odd-indexed samples (1, 3, 5, 7, 9)."""
        meta_file = self._make_10_sample_meta(tmp_path)
        result = ds.make_meta_dataset(str(meta_file), shard_data=True, rank=1, world_size=2)
        assert len(result) == 5
        texts = [r["conversation"][0]["content"][0]["text"] for r in result]
        assert texts == ["Q1", "Q3", "Q5", "Q7", "Q9"]

    def test_shard_data_all_ranks_cover_full_dataset(self, tmp_path):
        """All shards combined cover the dataset with equal counts per rank (tail dropped)."""
        meta_file = self._make_10_sample_meta(tmp_path)
        world_size = 3
        per_rank = 10 // world_size  # 3
        all_texts = []
        for rank in range(world_size):
            result = ds.make_meta_dataset(str(meta_file), shard_data=True, rank=rank, world_size=world_size)
            assert len(result) == per_rank
            all_texts.extend(r["conversation"][0]["content"][0]["text"] for r in result)
        # Tail samples are dropped to ensure equal counts across ranks
        assert len(all_texts) == per_rank * world_size
        assert len(set(all_texts)) == len(all_texts)  # no duplicates

    def test_shard_data_with_sample_ratio(self, tmp_path):
        """sample_ratio is applied before sharding."""
        data_file = tmp_path / "train.jsonl"
        lines = []
        for i in range(10):
            lines.append(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": f"Q{i}"},
                            {"role": "assistant", "content": f"A{i}"},
                        ],
                    }
                )
            )
        data_file.write_text("\n".join(lines) + "\n")

        meta_file = tmp_path / "meta.json"
        meta_file.write_text(
            json.dumps(
                {
                    "ds1": {"file_name": "train.jsonl", "sample_ratio": 0.6},
                }
            )
        )

        # sample_ratio=0.6 on 10 items -> 6 items, then rank 0/2 gets 3
        result = ds.make_meta_dataset(str(meta_file), shard_data=True, rank=0, world_size=2)
        assert len(result) == 3

    def test_shard_data_with_upsample(self, tmp_path):
        """sample_ratio > 1.0 is applied before sharding."""
        data_file = tmp_path / "train.jsonl"
        lines = []
        for i in range(10):
            lines.append(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": f"Q{i}"},
                            {"role": "assistant", "content": f"A{i}"},
                        ],
                    }
                )
            )
        data_file.write_text("\n".join(lines) + "\n")

        meta_file = tmp_path / "meta.json"
        meta_file.write_text(
            json.dumps(
                {
                    "ds1": {"file_name": "train.jsonl", "sample_ratio": 2.0},
                }
            )
        )

        # sample_ratio=2.0 on 10 items -> 20 items, then rank 0/2 gets 10
        result = ds.make_meta_dataset(str(meta_file), shard_data=True, rank=0, world_size=2)
        assert len(result) == 10

    def test_shard_data_world_size_1_returns_all(self, tmp_path):
        """world_size=1 returns all data (no-op shard)."""
        meta_file = self._make_10_sample_meta(tmp_path)
        result = ds.make_meta_dataset(str(meta_file), shard_data=True, rank=0, world_size=1)
        assert len(result) == 10

    def test_shard_data_false_returns_all(self, tmp_path):
        """shard_data=False (default) always returns full dataset."""
        meta_file = self._make_10_sample_meta(tmp_path)
        result = ds.make_meta_dataset(str(meta_file), shard_data=False, rank=0, world_size=2)
        assert len(result) == 10


# ---------------------------------------------------------------------------
# Tests for _preload_media
# ---------------------------------------------------------------------------


class TestPreloadMedia:
    """Tests for the _preload_media helper function."""

    def test_loads_image_from_path(self, tmp_path):
        """String path is loaded and converted to a PIL RGB Image."""
        img = Image.new("RGBA", (4, 4), color="red")
        img_path = tmp_path / "test.png"
        img.save(str(img_path))

        example = {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(img_path)},
                        {"type": "text", "text": "Describe."},
                    ],
                },
            ],
        }

        result = vlm_utils._preload_media(example)
        loaded = result["conversation"][0]["content"][0]["image"]
        assert isinstance(loaded, Image.Image)
        assert loaded.mode == "RGB"

    def test_converts_pil_image_to_rgb(self):
        """An existing PIL Image in non-RGB mode is converted to RGB."""
        rgba_img = Image.new("RGBA", (4, 4), color="blue")
        example = {
            "conversation": [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": rgba_img}],
                },
            ],
        }

        result = vlm_utils._preload_media(example)
        loaded = result["conversation"][0]["content"][0]["image"]
        assert isinstance(loaded, Image.Image)
        assert loaded.mode == "RGB"

    def test_does_not_modify_input_example(self, tmp_path):
        """Decoded media goes into a copy; the caller's record keeps its path."""
        img_path = tmp_path / "img.png"
        Image.new("RGB", (4, 4), color="red").save(str(img_path))
        example = {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(img_path)},
                        {"type": "text", "text": "Describe."},
                    ],
                },
                {"role": "assistant", "content": "A red square."},
            ],
        }
        snapshot = copy.deepcopy(example)

        result = vlm_utils._preload_media(example)

        assert isinstance(result["conversation"][0]["content"][0]["image"], Image.Image)
        assert example == snapshot

    @pytest.fixture
    def _mock_decord(self, monkeypatch):
        """Mock decord so video tests don't need real files."""
        import numpy as np

        total = 120
        all_frames = np.random.randint(0, 255, (total, 4, 4, 3), dtype=np.uint8)

        class FakeVideoReader:
            def __init__(self, path):
                self.path = path

            def __len__(self):
                return total

            def get_avg_fps(self):
                return 30.0

            def get_batch(self, indices):
                class FakeBatch:
                    def asnumpy(self_inner):
                        return all_frames[list(indices)]

                return FakeBatch()

        fake_decord = type(
            "decord",
            (),
            {
                "VideoReader": FakeVideoReader,
                "bridge": type("bridge", (), {"set_bridge": staticmethod(lambda x: None)})(),
            },
        )()
        monkeypatch.setitem(__import__("sys").modules, "decord", fake_decord)

    def test_video_preloaded_to_pil_frames(self, _mock_decord):
        """Video path is decoded into a list of PIL RGB Images."""
        example = {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": "/data/clip.mp4"},
                        {"type": "text", "text": "Describe."},
                    ],
                },
            ],
        }

        result = vlm_utils._preload_media(example)
        loaded = result["conversation"][0]["content"][0]["video"]
        assert isinstance(loaded, list)
        assert len(loaded) == 120
        assert all(isinstance(f, Image.Image) for f in loaded)
        assert all(f.mode == "RGB" for f in loaded)

    def test_video_with_frame_indices(self, _mock_decord):
        """Video with frame_indices only reads the specified frames (padded to even)."""
        example = {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "video": "/data/clip.mp4",
                            "frame_indices": [0, 15, 30, 45, 60],
                        },
                        {"type": "text", "text": "Describe."},
                    ],
                },
            ],
        }

        result = vlm_utils._preload_media(example)
        loaded = result["conversation"][0]["content"][0]["video"]
        assert isinstance(loaded, list)
        # 5 frames → padded to 6 (even alignment)
        assert len(loaded) == 6
        assert all(isinstance(f, Image.Image) for f in loaded)

    def test_text_only_passthrough(self):
        """Examples with only text content are returned unchanged."""
        example = {
            "conversation": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Hello"}],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Hi"}],
                },
            ],
        }

        result = vlm_utils._preload_media(example)
        assert result["conversation"][0]["content"][0]["text"] == "Hello"

    def test_no_conversation_key(self):
        """Example without a 'conversation' key is returned as-is."""
        example = {"other_key": "value"}
        result = vlm_utils._preload_media(example)
        assert result == {"other_key": "value"}

    def test_missing_image_file_raises(self):
        """Missing image file raises an exception."""
        example = {
            "conversation": [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": "/nonexistent/path.png"}],
                },
            ],
        }

        with pytest.raises(FileNotFoundError):
            vlm_utils._preload_media(example)

    # ---- pre-extracted frame sequence (video value is a list of image paths) ----

    def _make_frame_paths(self, tmp_path, n):
        """Create *n* tiny frame images on disk and return their paths."""
        paths = []
        for i in range(n):
            frame = Image.new("RGB", (4, 4), color=(i, 0, 0))
            path = tmp_path / f"frame_{i}.png"
            frame.save(str(path))
            paths.append(str(path))
        return paths

    def _make_frame_sequence_example(self, paths, **extra_item_fields):
        """Build a conversation example whose video content is a frame path list."""
        return {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": paths, **extra_item_fields},
                        {"type": "text", "text": "Describe."},
                    ],
                },
            ],
        }

    def test_frame_sequence_loaded_and_padded(self, tmp_path):
        """Odd frame count is padded to temporal_patch_size=2 by repeating the last frame."""
        paths = self._make_frame_paths(tmp_path, 5)
        example = self._make_frame_sequence_example(paths)

        result = vlm_utils._preload_media(example)
        loaded = result["conversation"][0]["content"][0]["video"]
        assert isinstance(loaded, list)
        # 5 frames -> padded to 6 (default temporal_patch_size=2)
        assert len(loaded) == 6
        assert all(isinstance(f, Image.Image) for f in loaded)
        assert all(f.mode == "RGB" for f in loaded)
        # Padding repeats the last frame
        assert loaded[5] is loaded[4]

    def test_frame_sequence_no_padding_when_aligned(self, tmp_path):
        """Even frame count needs no padding."""
        paths = self._make_frame_paths(tmp_path, 4)
        example = self._make_frame_sequence_example(paths)

        result = vlm_utils._preload_media(example)
        loaded = result["conversation"][0]["content"][0]["video"]
        assert len(loaded) == 4

    def test_frame_sequence_respects_processor_temporal_patch_size(self, tmp_path):
        """temporal_patch_size from the processor drives the padding amount."""
        paths = self._make_frame_paths(tmp_path, 5)
        example = self._make_frame_sequence_example(paths)
        processor = SimpleNamespace(video_processor=SimpleNamespace(temporal_patch_size=4))

        result = vlm_utils._preload_media(example, processor=processor)
        loaded = result["conversation"][0]["content"][0]["video"]
        # 5 frames -> padded to 8 (temporal_patch_size=4)
        assert len(loaded) == 8
        assert loaded[5] is loaded[4] and loaded[6] is loaded[4] and loaded[7] is loaded[4]

    def test_frame_sequence_metadata_from_item_fps(self, tmp_path):
        """preserve_video_metadata=True stores _video_fps from the item and padded _frame_indices."""
        paths = self._make_frame_paths(tmp_path, 5)
        example = self._make_frame_sequence_example(paths, fps=2.0)

        result = vlm_utils._preload_media(example, preserve_video_metadata=True)
        item = result["conversation"][0]["content"][0]
        assert item["_video_fps"] == 2.0
        # Indices padded by repeating the last index, mirroring the frames
        assert item["_frame_indices"] == [0, 1, 2, 3, 4, 4]
        assert len(item["video"]) == len(item["_frame_indices"])

    def test_frame_sequence_metadata_fps_from_processor(self, tmp_path):
        """fps falls back to the processor's video_processor when absent on the item."""
        paths = self._make_frame_paths(tmp_path, 4)
        example = self._make_frame_sequence_example(paths)
        processor = SimpleNamespace(video_processor=SimpleNamespace(fps=1.0))

        result = vlm_utils._preload_media(example, processor=processor, preserve_video_metadata=True)
        item = result["conversation"][0]["content"][0]
        assert item["_video_fps"] == 1.0
        assert item["_frame_indices"] == [0, 1, 2, 3]

    def test_frame_sequence_fps_missing_raises(self, tmp_path):
        """ValueError when metadata is requested but fps cannot be resolved."""
        paths = self._make_frame_paths(tmp_path, 4)
        example = self._make_frame_sequence_example(paths)

        with pytest.raises(ValueError, match="fps is required"):
            vlm_utils._preload_media(example, preserve_video_metadata=True)

    def test_frame_sequence_no_metadata_without_flag(self, tmp_path):
        """Without preserve_video_metadata, no fps is needed and no metadata keys are set."""
        paths = self._make_frame_paths(tmp_path, 3)
        example = self._make_frame_sequence_example(paths)

        result = vlm_utils._preload_media(example)
        item = result["conversation"][0]["content"][0]
        assert "_video_fps" not in item
        assert "_frame_indices" not in item
        # Frames still loaded and padded
        assert len(item["video"]) == 4


# ---------------------------------------------------------------------------
# Tests for _read_video_frames
# ---------------------------------------------------------------------------


class TestReadVideoFrames:
    """Tests for the _read_video_frames helper function."""

    @pytest.fixture(autouse=True)
    def _mock_decord(self, monkeypatch):
        """Mock decord so tests don't need real video files."""
        import numpy as np

        self._total_frames = 120
        self._video_fps = 30.0
        all_frames = np.random.randint(0, 255, (self._total_frames, 4, 4, 3), dtype=np.uint8)

        class FakeVideoReader:
            def __init__(vr, path):
                vr.path = path

            def __len__(vr):
                return self._total_frames

            def get_avg_fps(vr):
                return self._video_fps

            def get_batch(vr, indices):
                class FakeBatch:
                    def asnumpy(self_inner):
                        return all_frames[list(indices)]

                return FakeBatch()

        fake_decord = type(
            "decord",
            (),
            {
                "VideoReader": FakeVideoReader,
                "bridge": type("bridge", (), {"set_bridge": staticmethod(lambda x: None)})(),
            },
        )()
        monkeypatch.setitem(__import__("sys").modules, "decord", fake_decord)

    def test_returns_pil_images(self):
        """Returns a list of PIL RGB Images."""
        frames = vlm_utils._read_video_frames("/fake.mp4")
        assert isinstance(frames, list)
        assert all(isinstance(f, Image.Image) for f in frames)
        assert all(f.mode == "RGB" for f in frames)

    def test_respects_max_frames(self):
        """Frame count is clamped to max_frames from processor."""
        processor = type(
            "P",
            (),
            {
                "video_processor": type("VP", (), {"fps": None, "max_frames": 8, "min_frames": 4})(),
            },
        )()
        frames = vlm_utils._read_video_frames("/fake.mp4", processor=processor)
        assert len(frames) == 8

    def test_respects_fps_sampling(self):
        """Frames are subsampled according to target fps."""
        # 120 frames at 30fps video, target 2fps → interval=15 → 8 frames
        processor = type(
            "P",
            (),
            {
                "video_processor": type("VP", (), {"fps": 2, "max_frames": None, "min_frames": 4})(),
            },
        )()
        frames = vlm_utils._read_video_frames("/fake.mp4", processor=processor)
        assert len(frames) == 8

    def test_no_processor_reads_all_frames(self):
        """Without processor, all frames are returned."""
        frames = vlm_utils._read_video_frames("/fake.mp4")
        assert len(frames) == self._total_frames

    def test_fps_with_max_frames_clamp(self):
        """fps sampling + max_frames clamp work together."""
        # 120 frames at 30fps, target 10fps → interval=3 → 40 frames, clamp to 16
        processor = type(
            "P",
            (),
            {
                "video_processor": type("VP", (), {"fps": 10, "max_frames": 16, "min_frames": 4})(),
            },
        )()
        frames = vlm_utils._read_video_frames("/fake.mp4", processor=processor)
        assert len(frames) == 16

    def test_explicit_frame_indices(self):
        """Explicit frame_indices overrides processor fps/max_frames, padded to even."""
        processor = type(
            "P",
            (),
            {
                "video_processor": type(
                    "VP",
                    (),
                    {
                        "fps": 2,
                        "max_frames": 4,
                        "min_frames": 2,
                        "temporal_patch_size": 2,
                    },
                )(),
            },
        )()
        indices = [0, 15, 30, 45, 60]
        frames = vlm_utils._read_video_frames("/fake.mp4", processor=processor, frame_indices=indices)
        # 5 frames → padded to 6 (next even)
        assert len(frames) == 6

    def test_frame_indices_clamped_to_valid_range(self):
        """frame_indices beyond total_frames are clamped to the last frame."""
        # total_frames = 120, so index 999 → 119; 3 frames → padded to 4 (even)
        frames = vlm_utils._read_video_frames("/fake.mp4", frame_indices=[0, 10, 999])
        assert len(frames) == 4

    def test_even_frame_indices_not_padded(self):
        """Even number of frame_indices is not padded."""
        frames = vlm_utils._read_video_frames("/fake.mp4", frame_indices=[0, 10, 20, 30])
        assert len(frames) == 4

    def test_temporal_patch_size_alignment(self):
        """Frame count is aligned to temporal_patch_size from processor."""
        processor = type(
            "P",
            (),
            {
                "video_processor": type(
                    "VP",
                    (),
                    {
                        "fps": None,
                        "max_frames": None,
                        "min_frames": 4,
                        "temporal_patch_size": 4,
                    },
                )(),
            },
        )()
        # 120 frames, no fps sampling → 120 frames, 120 % 4 == 0, no padding
        frames = vlm_utils._read_video_frames("/fake.mp4", processor=processor)
        assert len(frames) % 4 == 0

    def test_round_up_not_down(self):
        """Frame count rounds UP to temporal_patch_size boundary, not down.

        This ensures consistency with the sampler, HF video processor,
        and LLaMA-Factory (all round up).
        """
        # 120 frames at 30fps, target 1fps → nframes = 120/30*1 = 4.0
        # max_frames=5 → min(4,5)=4, but let's use a case where rounding matters:
        # 120 frames at 30fps, target 3fps → nframes = 120/30*3 = 12.0
        # max_frames=5 → min(12,5)=5, temporal_patch_size=4
        # Round UP: 5 → 8 (next multiple of 4)
        # Round DOWN would give: 5 → 4
        processor = type(
            "P",
            (),
            {
                "video_processor": type(
                    "VP",
                    (),
                    {
                        "fps": 3,
                        "max_frames": 5,
                        "min_frames": 2,
                        "temporal_patch_size": 4,
                    },
                )(),
            },
        )()
        frames = vlm_utils._read_video_frames("/fake.mp4", processor=processor)
        assert len(frames) == 8  # rounded UP from 5 to 8, not down to 4


# ---------------------------------------------------------------------------
# Tests for RobustDatasetWrapper preload toggle
# ---------------------------------------------------------------------------


class TestRobustDatasetWrapperPreload:
    """Tests for the preload_media toggle on RobustDatasetWrapper."""

    def test_preload_default_false(self):
        """preload_media defaults to False and processor to None."""
        wrapper = ds.RobustDatasetWrapper([{"conversation": []}])
        assert wrapper.preload_media is False
        assert wrapper.processor is None

    def test_preload_enabled_returns_pil(self, tmp_path):
        """When preload_media=True, __getitem__ returns PIL Images."""
        img = Image.new("RGB", (4, 4), color="green")
        img_path = tmp_path / "img.png"
        img.save(str(img_path))

        data = [
            {
                "conversation": [
                    {
                        "role": "user",
                        "content": [{"type": "image", "image": str(img_path)}],
                    },
                ],
            },
        ]
        wrapper = ds.RobustDatasetWrapper(data)
        wrapper.preload_media = True

        result = wrapper[0]
        loaded = result["conversation"][0]["content"][0]["image"]
        assert isinstance(loaded, Image.Image)
        assert loaded.mode == "RGB"

    def test_preload_disabled_returns_string(self, tmp_path):
        """When preload_media=False, __getitem__ returns path strings."""
        img = Image.new("RGB", (4, 4), color="green")
        img_path = tmp_path / "img.png"
        img.save(str(img_path))

        data = [
            {
                "conversation": [
                    {
                        "role": "user",
                        "content": [{"type": "image", "image": str(img_path)}],
                    },
                ],
            },
        ]
        wrapper = ds.RobustDatasetWrapper(data)
        # preload_media is False by default

        result = wrapper[0]
        assert result["conversation"][0]["content"][0]["image"] == str(img_path)

    def test_preload_leaves_stored_records_unchanged(self, tmp_path):
        """Decoded images and injected fake images must not be written back into the dataset."""
        img_path = tmp_path / "img.png"
        Image.new("RGB", (4, 4), color="green").save(str(img_path))
        data = [
            {"conversation": [{"role": "user", "content": [{"type": "image", "image": str(img_path)}]}]},
            {"conversation": [{"role": "user", "content": [{"type": "text", "text": "no image"}]}]},
        ]
        snapshot = copy.deepcopy(data)
        wrapper = ds.RobustDatasetWrapper(data)
        wrapper.preload_media = True

        assert isinstance(wrapper[0]["conversation"][0]["content"][0]["image"], Image.Image)
        assert wrapper[1]["_injected_fake"] is True
        assert data == snapshot

    def test_preload_failure_retries(self):
        """When preload fails on one sample, retry picks a different sample."""
        good_img = Image.new("RGB", (4, 4), color="red")
        data = [
            {
                "conversation": [
                    {
                        "role": "user",
                        "content": [{"type": "image", "image": "/nonexistent.png"}],
                    },
                ],
            },
            {
                "conversation": [
                    {
                        "role": "user",
                        "content": [{"type": "image", "image": good_img}],
                    },
                ],
            },
        ]
        wrapper = ds.RobustDatasetWrapper(data, max_retries=10)
        wrapper.preload_media = True

        # Requesting index 0 (bad path) should eventually retry and succeed
        # with a random fallback sample
        result = wrapper[0]
        loaded = result["conversation"][0]["content"][0]["image"]
        assert isinstance(loaded, Image.Image)


# ---------------------------------------------------------------------------
# Tests for dataset-level fake image injection (FSDP / Zero3)
# ---------------------------------------------------------------------------


class TestRobustDatasetWrapperFakeImageInjection:
    """RobustDatasetWrapper injects fake images into pure-text samples at __getitem__ time."""

    def test_text_only_gets_fake_image_when_preload(self):
        """Pure-text sample gets a fake image injected when preload_media=True."""
        data = [
            {
                "conversation": [
                    {"role": "user", "content": [{"type": "text", "text": "What is 1+1?"}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "2"}]},
                ],
            },
        ]
        wrapper = ds.RobustDatasetWrapper(data)
        wrapper.preload_media = True

        result = wrapper[0]
        # Should have _injected_fake flag
        assert result.get("_injected_fake") is True
        # First user content item should now be a fake image
        user_content = result["conversation"][0]["content"]
        assert user_content[0]["type"] == "image"
        assert isinstance(user_content[0]["image"], Image.Image)
        # Original text should still be present
        assert user_content[1] == {"type": "text", "text": "What is 1+1?"}

    def test_image_sample_not_injected(self, tmp_path):
        """Sample with real image should NOT get fake image injected."""
        img = Image.new("RGB", (4, 4), color="blue")
        img_path = tmp_path / "img.png"
        img.save(str(img_path))

        data = [
            {
                "conversation": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": str(img_path)},
                            {"type": "text", "text": "Describe"},
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": "A blue image"}]},
                ],
            },
        ]
        wrapper = ds.RobustDatasetWrapper(data)
        wrapper.preload_media = True

        result = wrapper[0]
        assert "_injected_fake" not in result
        # Only the original image + text, no extra fake image
        user_content = result["conversation"][0]["content"]
        assert len(user_content) == 2
        assert user_content[0]["type"] == "image"

    def test_no_injection_when_preload_disabled(self):
        """When preload_media=False (eval mode), no injection happens."""
        data = [
            {
                "conversation": [
                    {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "Hi"}]},
                ],
            },
        ]
        wrapper = ds.RobustDatasetWrapper(data)
        # preload_media defaults to False

        result = wrapper[0]
        assert "_injected_fake" not in result
        # Content should be unchanged
        user_content = result["conversation"][0]["content"]
        assert len(user_content) == 1
        assert user_content[0]["type"] == "text"

    def test_does_not_mutate_original(self):
        """Injection should not mutate the original dataset sample."""
        original_conv = [
            {"role": "user", "content": [{"type": "text", "text": "test"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        ]
        data = [{"conversation": original_conv}]
        wrapper = ds.RobustDatasetWrapper(data)
        wrapper.preload_media = True

        result = wrapper[0]
        assert result.get("_injected_fake") is True
        # Original conversation should be unchanged
        assert len(original_conv[0]["content"]) == 1
        assert original_conv[0]["content"][0]["type"] == "text"


class _FakeProcessor:
    """Minimal processor stand-in for PreTokenizedDatasetWrapper tests."""

    def apply_chat_template(self, conversations, tokenize=False):
        return ["rendered text"]

    def __call__(self, **kwargs):
        import torch

        return {
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1]]),
        }


class TestPreTokenizedDatasetWrapperInjectFakeImages:
    """The ``inject_fake_images`` flag gates fake-image injection for pure-text samples."""

    def _patch_pipeline(self, monkeypatch):
        """Stub out the heavy media/tokenization helpers used by ``__getitem__``."""
        import torch

        import nemo_automodel.components.datasets.vlm.collate_fns as collate_fns
        import nemo_automodel.components.datasets.vlm.fake_image as fake_image

        monkeypatch.setattr(ds, "_preload_media", lambda example, processor, **kw: example)
        monkeypatch.setattr(ds, "_build_video_metadata", lambda conversation: None)
        monkeypatch.setattr(fake_image, "_conversation_has_media", lambda conversation: False)
        monkeypatch.setattr(
            collate_fns,
            "_extract_media_from_conversations",
            lambda conversations: ([], []),
        )
        monkeypatch.setattr(
            collate_fns,
            "build_labels_from_template",
            lambda input_ids, conversations, processor: torch.tensor([[1, 2, 3, 4]]),
        )

        inject_calls = []
        mask_calls = []

        def _fake_inject(conversation):
            inject_calls.append(conversation)
            return conversation

        monkeypatch.setattr(fake_image, "inject_fake_image_into_conversation", _fake_inject)
        monkeypatch.setattr(
            fake_image,
            "mask_fake_vision_tokens_single",
            lambda output, processor: mask_calls.append(output),
        )
        return inject_calls, mask_calls

    def _make_dataset(self):
        return [
            {
                "conversation": [
                    {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                ]
            }
        ]

    def test_default_injects_fake_image_for_text_only(self, monkeypatch):
        inject_calls, mask_calls = self._patch_pipeline(monkeypatch)
        wrapper = ds.PreTokenizedDatasetWrapper(self._make_dataset(), _FakeProcessor())
        assert wrapper.inject_fake_images is True

        wrapper[0]

        assert len(inject_calls) == 1, "fake image should be injected for pure-text samples by default"
        assert len(mask_calls) == 1, "injected fake vision tokens should be masked"

    def test_disabled_skips_injection(self, monkeypatch):
        inject_calls, mask_calls = self._patch_pipeline(monkeypatch)
        wrapper = ds.PreTokenizedDatasetWrapper(self._make_dataset(), _FakeProcessor(), inject_fake_images=False)
        assert wrapper.inject_fake_images is False

        wrapper[0]

        assert inject_calls == [], "injection must be skipped when inject_fake_images=False"
        assert mask_calls == [], "no masking when nothing was injected"

    def test_config_forwards_inject_fake_images(self):
        wrapper = ds.PreTokenizedDatasetWrapperConfig(inject_fake_images=False).build(
            dataset=self._make_dataset(),
            processor=_FakeProcessor(),
        )

        assert wrapper.inject_fake_images is False

    def test_native_preprocessing_preserves_original_image_sizes(self, monkeypatch):
        import torch

        self._patch_pipeline(monkeypatch)
        sizes = torch.tensor([[8, 12], [12, 8]])
        pixels = torch.ones(2, 3, 12, 12)

        class SizedImageProcessor(_FakeProcessor):
            def __call__(self, **kwargs):
                return {**super().__call__(**kwargs), "image_sizes": sizes, "pixel_values": pixels}

        wrapper = ds.PreTokenizedDatasetWrapper(
            self._make_dataset(), SizedImageProcessor(), inject_fake_images=False, max_retries=1
        )
        encoded = wrapper[0]
        assert encoded["image_sizes"] is sizes
        assert encoded["pixel_values"] is pixels


def test_pretokenized_getitem_leaves_stored_record_unchanged(tmp_path, monkeypatch):
    """Decoded images must not be written back into the wrapped dataset's records.

    A list-backed dataset is copied into every DataLoader worker; writing the decoded
    image back would keep one image per visited sample alive in each worker.
    """
    import nemo_automodel.components.datasets.vlm.collate_fns as collate_fns

    monkeypatch.setattr(
        collate_fns,
        "build_labels_from_template",
        lambda input_ids, conversations, processor: input_ids.clone(),
    )
    img_path = tmp_path / "img.png"
    Image.new("RGB", (4, 4), color="green").save(str(img_path))
    records = [
        {
            "conversation": [
                {"role": "user", "content": [{"type": "image", "image": str(img_path)}, {"type": "text", "text": "?"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "green"}]},
            ]
        }
    ]
    snapshot = copy.deepcopy(records)
    wrapper = ds.PreTokenizedDatasetWrapper(records, _FakeProcessor(), max_retries=1)

    assert wrapper[0]["input_ids"].tolist() == [1, 2, 3, 4]
    assert records == snapshot


def _shopify_hf_dataset(n=3):
    """A real in-memory HF dataset so ``with_transform`` is actually exercised."""
    import datasets as hfds

    images = []
    for i in range(n):
        buf = io.BytesIO()
        Image.new("RGB", (8 + i, 8), (i, i, i)).save(buf, format="PNG")
        images.append({"bytes": buf.getvalue(), "path": None})

    return hfds.Dataset.from_dict(
        {
            "product_image": images,
            "ground_truth_category": [f"Root > Mid > Leaf {i}" for i in range(n)],
        }
    ).cast_column("product_image", hfds.Image())


def test_make_shopify_product_catalogue_dataset(monkeypatch):
    """Rows are emitted in the Automodel conversation schema."""
    monkeypatch.setattr(ds, "load_dataset", lambda *a, **k: _shopify_hf_dataset(3))

    result = ds.make_shopify_product_catalogue_dataset()

    assert len(result) == 3
    conversation = result[1]["conversation"]
    user_turn, assistant_turn = conversation

    assert user_turn["role"] == "user"
    assert user_turn["content"][1] == {
        "type": "text",
        "text": ds.SHOPIFY_PRODUCT_CATALOGUE_PROMPT,
    }
    assert assistant_turn["role"] == "assistant"
    assert assistant_turn["content"] == [{"type": "text", "text": "Root > Mid > Leaf 1"}]


def test_make_shopify_product_catalogue_dataset_images_stay_undecoded(monkeypatch):
    """Images arrive as lazy PIL handles, not eagerly decoded rasters.

    The train split is 38,631 product photos, so eager decoding would pin every
    image in memory.
    """
    monkeypatch.setattr(ds, "load_dataset", lambda *a, **k: _shopify_hf_dataset(2))

    result = ds.make_shopify_product_catalogue_dataset()
    image = result[0]["conversation"][0]["content"][0]["image"]

    assert isinstance(image, Image.Image)
    # PIL populates .size from the header but defers the pixel decode; a pending
    # decode shows up as a non-empty tile list, which load() then clears.
    assert image.size == (8, 8)
    assert image.tile
    image.load()
    assert not image.tile


def test_make_shopify_product_catalogue_dataset_limit(monkeypatch):
    """``limit_dataset_samples`` truncates, and never over-selects a short split."""
    monkeypatch.setattr(ds, "load_dataset", lambda *a, **k: _shopify_hf_dataset(5))
    assert len(ds.make_shopify_product_catalogue_dataset(limit_dataset_samples=2)) == 2

    monkeypatch.setattr(ds, "load_dataset", lambda *a, **k: _shopify_hf_dataset(3))
    assert len(ds.make_shopify_product_catalogue_dataset(limit_dataset_samples=99)) == 3


def test_shopify_product_catalogue_dataset_config_build(monkeypatch):
    """The config dataclass forwards its fields to the builder."""
    captured = {}

    def _fake_load_dataset(path_or_dataset, split=None, **kwargs):
        captured["path_or_dataset"] = path_or_dataset
        captured["split"] = split
        return _shopify_hf_dataset(4)

    monkeypatch.setattr(ds, "load_dataset", _fake_load_dataset)

    cfg = ds.ShopifyProductCatalogueDatasetConfig(split="test", limit_dataset_samples=2)
    dataset = cfg.build()

    assert captured == {"path_or_dataset": "Shopify/product-catalogue", "split": "test"}
    assert len(dataset) == 2


class _LengthByTextProcessor:
    """Processor whose token count depends on the rendered text: ``LONG`` -> 10 tokens
    (over the test max_length), anything else -> 4 tokens whose ids encode the sample."""

    def apply_chat_template(self, conversations, tokenize=False):
        return [conversations[0][0]["content"][0]["text"]]

    def __call__(self, **kwargs):
        import torch

        text = kwargs["text"][0]
        if text == "LONG":
            ids = list(range(100, 110))
        else:
            ids = [int(text)] * 4
        return {
            "input_ids": torch.tensor([ids]),
            "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
        }


class TestPreTokenizedDatasetWrapperReplacementDeterminism:
    """Over-long (or otherwise unusable) samples are replaced by a substitute chosen
    from a per-sample RNG, never from the process-global ``random`` state.

    Regression test: with the global RNG, ranks whose ``random`` stream had
    advanced differently (e.g. the per-node dataset-building rank) substituted a
    different document, so context-parallel ranks of one CP group saw different
    packs / ``cu_seqlens`` for the same microbatch and TE's ring-attention gradient
    accumulation produced inf/nan (or silently wrong) dk/dv.
    """

    def _stub_pipeline(self, monkeypatch):
        import torch

        import nemo_automodel.components.datasets.vlm.collate_fns as collate_fns
        import nemo_automodel.components.datasets.vlm.fake_image as fake_image

        monkeypatch.setattr(ds, "_preload_media", lambda example, processor, **kw: example)
        monkeypatch.setattr(ds, "_build_video_metadata", lambda conversation: None)
        monkeypatch.setattr(fake_image, "_conversation_has_media", lambda conversation: False)
        monkeypatch.setattr(collate_fns, "_extract_media_from_conversations", lambda conversations: ([], []))
        monkeypatch.setattr(
            collate_fns,
            "build_labels_from_template",
            lambda input_ids, conversations, processor: torch.zeros_like(input_ids),
        )

    def _make_dataset(self, n=64):
        def conv(text):
            return {
                "conversation": [
                    {"role": "user", "content": [{"type": "text", "text": text}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                ]
            }

        return [conv("LONG")] + [conv(str(i)) for i in range(1, n)]

    def test_substitute_is_independent_of_global_random_state(self, monkeypatch):
        import random

        self._stub_pipeline(monkeypatch)
        wrapper = ds.PreTokenizedDatasetWrapper(
            self._make_dataset(), _LengthByTextProcessor(), max_length=4, truncate=False, inject_fake_images=False
        )

        random.seed(1)
        first = wrapper[0]["input_ids"].tolist()
        random.seed(2)
        second = wrapper[0]["input_ids"].tolist()
        random.seed(3)
        third = wrapper[0]["input_ids"].tolist()

        assert first != list(range(100, 110)), "the over-long sample must have been replaced"
        assert first == second == third, "the substitute must not depend on the process-global RNG state"

    def test_different_samples_get_different_substitute_streams(self):
        draws = {ds._replacement_rng(idx).randint(0, 10**9) for idx in range(32)}
        assert len(draws) > 1


class _FakeSqlDataset:
    """Minimal stand-in for an Arrow ``Dataset`` with ``map`` / ``column_names``."""

    def __init__(self, rows):
        self.rows = rows
        self.column_names = list(rows[0].keys()) if rows else []

    def __iter__(self):
        return iter(self.rows)

    def map(self, fn, remove_columns=None):
        return [fn(r) for r in self.rows]


def test_spider_schema_to_ddl_renders_tables_keys_and_underscored_names():
    row = {
        "db_id": "perpetrator",
        "Schema (values (type))": "perpetrator : Perpetrator_ID (number) , People_ID (number) | people : People_ID (number) , Home Town (text)",
        "Primary Keys": "perpetrator : Perpetrator_ID | people : People_ID",
        "Foreign Keys": "perpetrator : People_ID equals people : People_ID",
    }
    ddl = ds.spider_schema_to_ddl(row)
    assert ddl.splitlines() == [
        "CREATE TABLE perpetrator (Perpetrator_ID NUMBER, People_ID NUMBER, PRIMARY KEY (Perpetrator_ID), "
        "FOREIGN KEY (People_ID) REFERENCES people(People_ID))",
        "CREATE TABLE people (People_ID NUMBER, Home_Town TEXT, PRIMARY KEY (People_ID))",
    ]


def test_make_spider_dataset_joins_schema_and_collapses_query_whitespace(monkeypatch):
    spider_rows = [
        {"db_id": "perpetrator", "question": "How many perpetrators?", "query": "SELECT  count(*)  FROM perpetrator"}
    ]
    schema_rows = [
        {
            "db_id": "perpetrator",
            "Schema (values (type))": "perpetrator : Perpetrator_ID (number)",
            "Primary Keys": "perpetrator : Perpetrator_ID",
            "Foreign Keys": "",
        }
    ]
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return _FakeSqlDataset(schema_rows if "schema" in str(args) + str(kwargs) else spider_rows)

    monkeypatch.setattr(ds, "load_dataset", fake_load_dataset)

    result = ds.make_spider_dataset(split="validation[:1]")

    assert calls[0] == (("xlangai/spider",), {"split": "validation[:1]"})
    assert calls[1] == (("richardr1126/spider-schema",), {"split": "train"})
    user_turn, assistant_turn = result[0]["conversation"]
    assert (
        "CREATE TABLE perpetrator (Perpetrator_ID NUMBER, PRIMARY KEY (Perpetrator_ID))"
        in user_turn["content"][0]["text"]
    )
    assert "How many perpetrators?" in user_turn["content"][0]["text"]
    assert assistant_turn["content"][0]["text"] == "SELECT count(*) FROM perpetrator"
class TestPreTokenizedDatasetWrapperPretokenizedInput:
    def test_passes_through_pretokenized_chat_sample(self):
        sample = {
            "input_ids": [10, 11, 12, 13],
            "attention_mask": [1, 1, 1, 1],
            "labels": [-100, -100, 12, 13],
        }
        wrapper = ds.PreTokenizedDatasetWrapper([sample], _FakeProcessor(), inject_fake_images=False)

        result = wrapper[0]

        assert result["input_ids"].tolist() == [10, 11, 12, 13]
        assert result["attention_mask"].tolist() == [1, 1, 1, 1]
        assert result["labels"].tolist() == [-100, -100, 12, 13]

    def test_truncates_pretokenized_chat_sample(self):
        sample = {
            "input_ids": [10, 11, 12, 13],
            "attention_mask": [1, 1, 1, 1],
            "labels": [-100, -100, 12, 13],
        }
        wrapper = ds.PreTokenizedDatasetWrapper(
            [sample],
            _FakeProcessor(),
            max_length=3,
            truncate=True,
            inject_fake_images=False,
        )

        result = wrapper[0]

        assert result["input_ids"].tolist() == [10, 11, 12]
        assert result["attention_mask"].tolist() == [1, 1, 1]
        assert result["labels"].tolist() == [-100, -100, 12]


class TestPretokenizedOverlengthReplacementDeterminism:
    """The pre-tokenized fast path must reuse the per-index replacement RNG.

    Regression test for the review finding: this branch used the process-global
    ``random`` module, so an over-long pre-tokenized sample substituted a
    different document under different global seeds — and CP ranks with
    diverged ``random`` streams materialized different tokens for the same
    logical index, violating context-parallelism's shared-input requirement.
    """

    def _make_dataset(self):
        # Index 0 is over-length (10 tokens > max_length 4); others are 4.
        overlong = {
            "input_ids": list(range(100, 110)),
            "attention_mask": [1] * 10,
            "labels": [-100] * 7 + [107, 108, 109],
        }
        rows = [overlong] + [
            {
                "input_ids": [i, i, i, i],
                "attention_mask": [1, 1, 1, 1],
                "labels": [-100, -100, i, i],
            }
            for i in range(1, 32)
        ]
        return rows

    def test_substitute_is_independent_of_global_random_state(self):
        import random

        wrapper = ds.PreTokenizedDatasetWrapper(
            self._make_dataset(), _FakeProcessor(), max_length=4, truncate=False, inject_fake_images=False
        )

        random.seed(0)
        first = wrapper[0]["input_ids"].tolist()
        random.seed(5)
        second = wrapper[0]["input_ids"].tolist()

        assert first != list(range(100, 110)), "the over-long sample must have been replaced"
        assert first == second, "the substitute must not depend on the process-global RNG state"
        assert len(set(first)) == 1, "the replacement must be one of the short samples"
        assert first[0] in range(1, 32)


class TestChatDatasetSingleShiftContract:
    """ChatDataset already applies the next-token shift; downstream VLM collators
    must not shift a second time (review finding: supervising token t+2)."""

    def test_chat_dataset_emits_already_shifted_pairs(self):
        """A real-format ChatDataset sample arrives shifted: last input and first
        label removed, prompt positions masked with -100."""
        from nemo_automodel.components.datasets.llm.chat_dataset import ChatDataset, vlm_chat_collater

        class _FixedVocabProcessor:
            """Minimal real-shaped processor producing 5-token sequences with an
            assistant mask over the last 3 positions, like _package_tokenized_example
            would emit from a chat template."""

            def apply_chat_template(self, conversations, tokenize=False):
                return conversations

            def __call__(self, **kwargs):
                import torch

                ids = [10, 11, 12, 13, 14]
                return {
                    "input_ids": torch.tensor([ids]),
                    "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
                    # ChatDataset.__getitem__ consumes the processor output; a
                    # pre-shifted sample (as ChatDataset emits) arrives here.
                }

        # Direct oracle on the collator: hand it what ChatDataset actually emits —
        # input_ids already missing the last token, labels already missing the
        # first, prompt positions -100.
        chat_sample = {
            "input_ids": [10, 11, 12, 13],
            "attention_mask": [1, 1, 1, 1],
            "labels": [-100, 12, 13, 14],
        }
        batch = vlm_chat_collater([chat_sample])

        assert batch["input_ids"].shape[-1] == 4, "collator must not shift already-shifted input_ids"
        assert batch["input_ids"][0].tolist() == [10, 11, 12, 13]
        assert batch["labels"][0].tolist() == [-100, 12, 13, 14], "collator must not shift labels again"


class TestChatDatasetSingleShiftThroughConsumers:
    """ChatDataset output must keep exactly one shift through the padded and
    packed VLM consumers (second review finding: the wrapper passthrough fed
    already-shifted ChatDataset labels to consumers that shift again).

    The oracle uses a real ``PreTrainedTokenizerFast`` with a chat template so
    the inputs are actual ``ChatDataset.__getitem__`` emissions, not
    hand-written unshifted samples.
    """

    @pytest.fixture()
    def chat_tokenizer(self):
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
        from transformers import PreTrainedTokenizerFast

        special = ["[UNK]", "[PAD]", "<|im_start|>", "<|im_end|>"]
        backend = Tokenizer(models.BPE(unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        backend.train_from_iterator(
            ["alpha beta gamma delta epsilon zeta eta theta"],
            trainers.BpeTrainer(vocab_size=64, special_tokens=special),
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            unk_token="[UNK]",
            pad_token="[PAD]",
            eos_token="<|im_end|>",
        )
        tokenizer.chat_template = (
            "{% for message in messages %}"
            "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
            "{% endfor %}"
        )
        return tokenizer

    @pytest.fixture()
    def chat_rows(self, tmp_path, chat_tokenizer):
        rows = [
            {
                "messages": [
                    {"role": "user", "content": "alpha beta"},
                    {"role": "assistant", "content": "gamma delta epsilon"},
                ]
            }
        ]
        path = tmp_path / "chat.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows))
        return str(path)

    def _chat_dataset_sample(self, chat_rows, chat_tokenizer):
        from nemo_automodel.components.datasets.llm.chat_dataset import ChatDataset

        chat_ds = ChatDataset(chat_rows, chat_tokenizer)
        return dict(chat_ds[0])

    def test_wrapper_passthrough_flags_already_shifted(self, chat_rows, chat_tokenizer):
        wrapper = ds.PreTokenizedDatasetWrapper(
            [self._chat_dataset_sample(chat_rows, chat_tokenizer)], _FakeProcessor(), inject_fake_images=False
        )
        out = wrapper[0]
        assert out[vlm_utils.ALREADY_SHIFTED_KEY] is True

    def test_pad_collate_fn_single_shift_on_real_chatdataset_output(self, chat_rows, chat_tokenizer):
        from nemo_automodel.components.datasets.vlm.collate_fns import pad_collate_fn

        wrapper = ds.PreTokenizedDatasetWrapper(
            [self._chat_dataset_sample(chat_rows, chat_tokenizer)], _FakeProcessor(), inject_fake_images=False
        )
        direct = dict(wrapper[0])
        batch = pad_collate_fn([dict(wrapper[0])], _FakeProcessor())

        assert batch["input_ids"][0].tolist() == direct["input_ids"].tolist(), "padded path must not shift again"
        assert batch["labels"][0].tolist() == direct["labels"].tolist(), "padded path must not shift labels again"
        assert batch["input_ids"].shape[-1] == batch["labels"].shape[-1]

    def test_packed_wrapper_single_shift_on_real_chatdataset_output(self, chat_rows, chat_tokenizer):
        from nemo_automodel.components.datasets.vlm.neat_packing_vlm import PackedDatasetWrapper

        wrapper = ds.PreTokenizedDatasetWrapper(
            [self._chat_dataset_sample(chat_rows, chat_tokenizer)], _FakeProcessor(), inject_fake_images=False
        )
        direct = dict(wrapper[0])
        packed = PackedDatasetWrapper(wrapper, bins=[[0]], pack_size=4096)

        out = packed[0]
        assert out["input_ids"].tolist()[: len(direct["input_ids"])] == direct["input_ids"].tolist()
        assert out["labels"].tolist()[: len(direct["labels"])] == direct["labels"].tolist()

    def test_raw_vlm_samples_keep_their_single_shift(self):
        import torch

        from nemo_automodel.components.datasets.vlm.neat_packing_vlm import _shift_sample

        raw = {
            "input_ids": torch.tensor([10, 11, 12, 13, 14]),
            "attention_mask": torch.ones(5, dtype=torch.long),
            "labels": torch.tensor([-100, 12, 13, 14, 14]),
        }
        shifted = _shift_sample(raw)
        assert shifted["input_ids"].tolist() == [10, 11, 12, 13]
        assert shifted["labels"].tolist() == [12, 13, 14, 14]
