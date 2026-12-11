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

"""Multi-axis rotary positions (MRoPE) of Qwen3.8-Flash-Next image-text rows.

Two things are checked against references written in this file, not against the code under test:

* the integer positions: tokens are read left to right with a running position ``p``. A text token
  takes ``(p, p, p)`` and advances ``p`` by one. An image whose merged grid is ``rows x cols`` takes
  ``(p, p + r, p + c)`` in raster order and advances ``p`` by ``max(rows, cols)``;
* the rotary table the decoder layers and the MTP head receive: frequency slot ``i`` of the
  ``rotary_dim / 2`` slots has the angle ``position[axis(i)] * theta ** (-2 i / rotary_dim)``, where
  the slot reads the height axis if ``i % 3 == 1`` and ``i < 3 * mrope_section[1]``, the width axis if
  ``i % 3 == 2`` and ``i < 3 * mrope_section[2]``, and the temporal axis otherwise.
"""

from __future__ import annotations

import math

import pytest
import torch

from nemo_automodel._transformers.utils import resolve_get_rope_index
from nemo_automodel.components.datasets.vlm.neat_packing_vlm import (
    _build_packed_vlm_sample,
    _compute_mrope_position_ids,
    _shift_sample,
)
from nemo_automodel.components.models.gpt_oss.rope_utils import apply_rotary_emb_qk
from nemo_automodel.components.models.qwen3_8_flash_next.model import Qwen3_8_FlashNextForConditionalGeneration
from tests.unit_tests.models.qwen3_8_flash_next import test_qwen3_8_flash_next_vision as vision_tests
from tests.unit_tests.models.qwen3_8_flash_next.test_qwen3_8_flash_next_vision import (
    _EOS,
    _MERGE,
    _QSA_LAYERS,
    _build_am,
    _make_batch,
)

pytestmark = [pytest.mark.timeout(180), pytest.mark.cpu_only]

_Document = list[int | tuple[int, int]]

# Text lengths (int) and merged image grids (rows, cols) of every row. An image is one run of
# placeholders between its vision start and vision end tokens, which are text tokens.
_LAYOUTS: dict[str, list[_Document]] = {
    "text_only": [[7]],
    "image_first": [[(2, 3), 5]],
    "image_last": [[5, (2, 3)]],
    "two_images_adjacent": [[2, (2, 2), (3, 4), 3]],
    "wide_then_tall": [[3, (2, 7), 2, (7, 2), 4]],
    "one_row_strip": [[2, (1, 9), 3]],
    "one_column_strip": [[2, (9, 1), 3]],
    "single_token_image": [[1, (1, 1), 1]],
    "odd_sizes": [[1, (3, 5), 2, (5, 3), 1]],
    "rows_with_right_padding": [[3, (2, 3), 2], [9], [(4, 2), 1, (1, 3), 6], [1]],
}

# Positions (temporal, height, width) typed by hand.
_HAND_TABLES: dict[str, list[list[int]]] = {
    "image_first": [  # vision start, 2 x 3 image, vision end, 5 text tokens
        [0, 1, 1, 1, 1, 1, 1, 4, 5, 6, 7, 8, 9],
        [0, 1, 1, 1, 2, 2, 2, 4, 5, 6, 7, 8, 9],
        [0, 1, 2, 3, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    ],
    "one_column_strip": [  # 2 text tokens, vision start, 9 x 1 image, vision end, 3 text tokens
        [0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 12, 13, 14, 15],
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 12, 13, 14, 15],
    ],
    "two_images_adjacent": [  # 2 text, vision start, 2 x 2, vision end, vision start, 3 x 4, vision end, 3 text
        [0, 1, 2, 3, 3, 3, 3, 5, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 11, 12, 13, 14],
        [0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 11, 12, 13, 14],
        [0, 1, 2, 3, 4, 3, 4, 5, 6, 7, 8, 9, 10, 7, 8, 9, 10, 7, 8, 9, 10, 11, 12, 13, 14],
    ],
}

# The released rotary geometry: 64 of the 256 head dimensions rotate, in 32 frequency slots.
_RELEASED_HEAD_DIM = 256
_RELEASED_ROPE = {
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000000,
    "rope_type": "default",
}


def _derived_positions(document: _Document, *, image_axes: str = "thw", after_image: str = "extent") -> list[list[int]]:
    """Positions of one row from the definition, as three lists of ints.

    ``image_axes`` and ``after_image`` select the wrong variants used as controls: ``"twh"`` swaps
    the height and width axes, ``"text"`` numbers image tokens like text, and ``after_image="count"``
    continues after an image by its token count.
    """
    axes: tuple[list[int], list[int], list[int]] = ([], [], [])
    position = 0

    def text_token() -> None:
        nonlocal position
        for axis in axes:
            axis.append(position)
        position += 1

    for item in document:
        if isinstance(item, int):
            for _ in range(item):
                text_token()
            continue
        rows, cols = item
        text_token()  # vision start
        if image_axes == "text":
            for _ in range(rows * cols):
                text_token()
        else:
            for row in range(rows):
                for col in range(cols):
                    axes[0].append(position)
                    axes[1].append(position + (row if image_axes == "thw" else col))
                    axes[2].append(position + (col if image_axes == "thw" else row))
            position += max(rows, cols) if after_image == "extent" else rows * cols
        text_token()  # vision end
    return [list(axis) for axis in axes]


def _rows(layout: list[_Document]) -> list[list[int | tuple[int, int, int]]]:
    """The layout with every image as its unmerged (frames, height, width) patch grid."""
    return [
        [item if isinstance(item, int) else (1, item[0] * _MERGE, item[1] * _MERGE) for item in document]
        for document in layout
    ]


def _slot_axes(slots: int, sections: list[int], *, layout: str = "interleaved") -> list[int]:
    """The position axis (0 temporal, 1 height, 2 width) every frequency slot reads."""
    if layout == "sectioned":
        return [0] * sections[0] + [1] * sections[1] + [2] * sections[2]
    axes = []
    for slot in range(slots):
        if slot % 3 == 1 and slot < 3 * sections[1]:
            axes.append(1)
        elif slot % 3 == 2 and slot < 3 * sections[2]:
            axes.append(2)
        else:
            axes.append(0)
    return axes


def _oracle_angles(positions: list[list[int]], slot_axes: list[int], *, theta: float, rotary_dim: int) -> torch.Tensor:
    """FP64 angles ``[tokens, rotary_dim / 2]`` of positions given as three lists of ints."""
    angles = torch.zeros(len(positions[0]), len(slot_axes), dtype=torch.float64)
    for slot, axis in enumerate(slot_axes):
        frequency = math.pow(theta, -2.0 * slot / rotary_dim)
        angles[:, slot] = torch.tensor(positions[axis], dtype=torch.float64) * frequency
    return angles


@pytest.fixture(scope="module")
def model() -> Qwen3_8_FlashNextForConditionalGeneration:
    return _build_am()


@pytest.mark.parametrize("name", list(_LAYOUTS))
def test_positions_match_the_definition_alone_padded_and_packed(
    model: Qwen3_8_FlashNextForConditionalGeneration, name: str
) -> None:
    layout = _LAYOUTS[name]
    expected = [_derived_positions(document) for document in layout]
    if name in _HAND_TABLES:
        assert expected[0] == _HAND_TABLES[name]

    # Right-padded rows: every row equals the definition and padding keeps position zero.
    batch = _make_batch(_rows(layout))
    grids = batch.image_grid_thw if len(batch.image_grid_thw) else None
    positions, _ = model.model.get_rope_index(batch.input_ids, batch.mm_token_type_ids, grids, batch.attention_mask)
    assert positions.shape == (3, len(layout), batch.input_ids.shape[1])
    for row, table in enumerate(expected):
        assert positions[:, row, : len(table[0])].tolist() == table
        assert not bool(positions[:, row, len(table[0]) :].any())

    # The multimodal packer: every document of a packed row keeps the positions it has alone.
    get_rope_index = resolve_get_rope_index(model)
    assert get_rope_index is not None
    samples = []
    for index, document in enumerate(layout):
        alone = _make_batch(_rows([document + [1]]), seed=index)  # the next-token shift drops the last token
        sample = {
            "input_ids": alone.input_ids[0],
            "labels": alone.input_ids[0],
            "attention_mask": alone.attention_mask[0],
            "mm_token_type_ids": alone.mm_token_type_ids[0],
            "image_grid_thw": alone.image_grid_thw if len(alone.image_grid_thw) else None,
        }
        sample["position_ids"] = _compute_mrope_position_ids(sample, get_rope_index)
        samples.append(_shift_sample(sample, has_mrope=True))
    packed = _build_packed_vlm_sample(samples, 4096, _EOS, has_mrope=True)
    start = 0
    for index, table in enumerate(expected):
        end = start + len(table[0])
        assert packed["position_ids"][:, start:end].tolist() == table
        assert packed["attention_mask"][start:end].tolist() == [index + 1] * (end - start)
        start = end
    assert packed["position_ids"].shape[1] == start


def test_rotary_table_of_the_decoder_and_the_mtp_head_matches_the_fp64_oracle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key, value in (
        ("head_dim", _RELEASED_HEAD_DIM),
        ("indexer_head_dim", 128),
        ("rope_parameters", _RELEASED_ROPE),
    ):
        monkeypatch.setitem(vision_tests._TEXT, key, value)
    model = _build_am(num_nextn_predict_layers=1).train()
    rotary_dim = int(_RELEASED_HEAD_DIM * _RELEASED_ROPE["partial_rotary_factor"])
    slots = rotary_dim // 2
    sections, theta = _RELEASED_ROPE["mrope_section"], float(_RELEASED_ROPE["rope_theta"])

    # Non-square images in both orientations and text after each: the three axes differ, and the
    # position after an image differs from its token index.
    document: _Document = [5, (2, 7), 3, (6, 2), 9]
    batch = _make_batch(_rows([document]))
    tables: dict[str, torch.Tensor] = {}
    language_model = model.model.language_model
    handles = [
        language_model.layers[_QSA_LAYERS[0]].register_forward_pre_hook(
            lambda module, args, kwargs: tables.update(decoder=kwargs["freqs_cis"]), with_kwargs=True
        ),
        model.mtp.register_forward_pre_hook(
            lambda module, args, kwargs: tables.update(mtp=kwargs["freqs_cis"]), with_kwargs=True
        ),
    ]
    try:
        with torch.no_grad(), torch.compiler.set_stance("force_eager"):
            model(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                pixel_values=batch.pixel_values,
                image_grid_thw=batch.image_grid_thw,
            )
    finally:
        for handle in handles:
            handle.remove()

    def table(positions: list[list[int]], slot_axes: list[int]) -> torch.Tensor:
        angles = _oracle_angles(positions, slot_axes, theta=theta, rotary_dim=rotary_dim)
        return torch.cat((angles.cos(), angles.sin()), dim=-1)

    correct_axes = _slot_axes(slots, sections)
    assert [correct_axes.count(axis) for axis in range(3)] == sections
    expected = table(_derived_positions(document), correct_axes)
    for name in ("decoder", "mtp"):
        assert tables[name].shape == (1, len(expected), rotary_dim)
        assert tables[name].dtype == torch.float32
        torch.testing.assert_close(tables[name][0].double(), expected, rtol=0, atol=1e-5)

    # Every wrong layout is far from the table the model built.
    wrong_tables = {
        "height_and_width_swapped": table(_derived_positions(document, image_axes="twh"), correct_axes),
        "sectioned_not_interleaved": table(
            _derived_positions(document), _slot_axes(slots, sections, layout="sectioned")
        ),
        # A smaller height section moves its upper slots to the temporal axis.
        "wrong_section_sizes": table(_derived_positions(document), _slot_axes(slots, [21, 1, 10])),
        "text_positions_on_image_tokens": table(_derived_positions(document, image_axes="text"), correct_axes),
        "token_count_after_an_image": table(_derived_positions(document, after_image="count"), correct_axes),
        "wrong_theta": torch.cat(
            [
                f(_oracle_angles(_derived_positions(document), correct_axes, theta=10000.0, rotary_dim=rotary_dim))
                for f in (torch.cos, torch.sin)
            ],
            dim=-1,
        ),
    }
    for name, wrong in wrong_tables.items():
        assert float((tables["decoder"][0].double() - wrong).abs().max()) > 0.1, name

    # The attention rotates dimension pairs (i, i + slots) of the head by slot i; the rest pass through.
    generator = torch.Generator().manual_seed(5)
    query = torch.randn(1, len(expected), 2, _RELEASED_HEAD_DIM, generator=generator, dtype=torch.float64)
    key = torch.randn(1, len(expected), 2, _RELEASED_HEAD_DIM, generator=generator, dtype=torch.float64)
    rotated_query, rotated_key = apply_rotary_emb_qk(
        query, key, tables["decoder"].double(), format="bshd", rope_fusion=False
    )
    cos, sin = expected[:, None, :slots], expected[:, None, slots:]
    for states, rotated in ((query[0], rotated_query[0]), (key[0], rotated_key[0])):
        first, second = states[..., :slots], states[..., slots:rotary_dim]
        oracle = torch.cat((first * cos - second * sin, second * cos + first * sin, states[..., rotary_dim:]), dim=-1)
        torch.testing.assert_close(rotated, oracle, rtol=0, atol=1e-4)


@pytest.mark.parametrize(
    ("rope_parameters", "message"),
    [
        ({**_RELEASED_ROPE, "rope_type": "linear", "factor": 2.0}, "rope_type: default"),
        ({**_RELEASED_ROPE, "mrope_interleaved": False}, "mrope_interleaved: true"),
        ({**_RELEASED_ROPE, "mrope_section": [16, 8, 4]}, "summing to 32"),
        ({key: value for key, value in _RELEASED_ROPE.items() if key != "mrope_section"}, "requires text_config"),
    ],
    ids=["rope_type", "not_interleaved", "section_sum", "section_missing"],
)
def test_unsupported_rope_configurations_are_rejected(
    monkeypatch: pytest.MonkeyPatch, rope_parameters: dict[str, bool | float | str | list[int]], message: str
) -> None:
    for key, value in (
        ("head_dim", _RELEASED_HEAD_DIM),
        ("indexer_head_dim", 128),
        ("rope_parameters", rope_parameters),
    ):
        monkeypatch.setitem(vision_tests._TEXT, key, value)
    with pytest.raises(ValueError, match=message):
        _build_am()
