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

"""Packed rows of image-text documents for Qwen3.8-Flash-Next.

Every document of a packed row, its images included, must be computed as if it were alone: the
decoder logits and the MTP states of its slots equal those of the document run by itself, and do not
move when the text and the images of the other documents are replaced. The rows follow the layout of
the multimodal packer: documents side by side, three-axis positions built per document, pixel values
and grids concatenated in document order, and ``_packed_seq_ids`` naming each slot's document.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from nemo_automodel._transformers.utils import resolve_get_rope_index
from nemo_automodel.components.datasets.vlm.collate_fns import packed_sequence_thd_vlm_collater
from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapperConfig
from nemo_automodel.components.datasets.vlm.loader import VlmDataloaderConfig
from nemo_automodel.components.datasets.vlm.neat_packing_vlm import NeatPackConfig, _compute_mrope_position_ids
from nemo_automodel.components.models.common.packing import get_packing_capabilities_for_models
from nemo_automodel.components.models.qwen3_8_flash_next.cp import shard_batch_for_qwen3_8_flash_next_cp
from nemo_automodel.components.models.qwen3_8_flash_next.model import Qwen3_8_FlashNextForConditionalGeneration
from nemo_automodel.components.moe.layers import Gate
from tests.unit_tests.models.qwen3_8_flash_next.test_qwen3_8_flash_next_vision import (
    _EOS,
    _GDN_LAYER,
    _IMAGE,
    _Batch,
    _build_am,
    _make_batch,
)

pytestmark = [pytest.mark.timeout(180), pytest.mark.cpu_only]

_Layout = list[list[int | tuple[int, int, int]]]

# Text lengths (int) and image grids (tuple) of every document, in row order.
_LAYOUTS: dict[str, _Layout] = {
    # An image opens the first document and closes the second; the third is text only.
    "image_at_document_edges": [[(1, 4, 6), 6], [5, (1, 4, 4)], [9]],
    # A document ends with an image and the next one starts with an image.
    "image_end_meets_image_start": [[4, (1, 4, 4)], [(1, 6, 4), 7], [3, (1, 4, 6), 2]],
    # Several images in one document, next to documents with one image and with none.
    "several_images_in_one_document": [[2, (1, 4, 4), 3, (1, 4, 6), 1, (1, 4, 4), 4], [8], [1, (1, 4, 4), 5]],
}


@dataclass
class _PackedRow:
    """One packed row and the documents it was built from.

    ``inputs`` holds the model inputs: ``input_ids``, ``mm_token_type_ids``, ``attention_mask`` and
    ``_packed_seq_ids`` of shape ``[1, sequence]``, ``position_ids`` ``[3, 1, sequence]``,
    ``pixel_values`` ``[patches, patch_dim]`` and ``image_grid_thw`` ``[images, 3]``.
    ``spans`` are the ``(start, end)`` slots of every document and ``patch_spans`` the rows of
    ``pixel_values`` that belong to it.
    """

    inputs: dict[str, torch.Tensor]
    documents: list[_Batch]
    spans: list[tuple[int, int]]
    patch_spans: list[tuple[int, int]]


def _pack(model: Qwen3_8_FlashNextForConditionalGeneration, layout: _Layout, *, padding: int = 3) -> _PackedRow:
    """Lay documents side by side as the multimodal packer does, followed by ``padding`` pad slots."""
    get_rope_index = resolve_get_rope_index(model)
    assert get_rope_index is not None
    documents = [_make_batch([items], seed=11 + index) for index, items in enumerate(layout)]
    for document in documents:
        if not len(document.image_grid_thw):
            # A text-only document owns no patches and no grid.
            document.pixel_values = document.pixel_values[:0]
            document.image_grid_thw = torch.zeros(0, 3, dtype=torch.long)
    positions, spans, patch_spans = [], [], []
    start = patch_start = 0
    for document in documents:
        sample = {
            "input_ids": document.input_ids[0],
            "mm_token_type_ids": document.mm_token_type_ids[0],
            "image_grid_thw": document.image_grid_thw if len(document.image_grid_thw) else None,
        }
        positions.append(_compute_mrope_position_ids(sample, get_rope_index))
        spans.append((start, start + document.lengths[0]))
        patch_spans.append((patch_start, patch_start + len(document.pixel_values)))
        start, patch_start = spans[-1][1], patch_spans[-1][1]
    document_ids = torch.cat(
        [torch.full((end - begin,), index + 1) for index, (begin, end) in enumerate(spans)]
        + [torch.zeros(padding, dtype=torch.long)]
    ).unsqueeze(0)
    input_ids = torch.cat([d.input_ids[0] for d in documents] + [torch.full((padding,), _EOS)]).unsqueeze(0)
    inputs = {
        "input_ids": input_ids,
        "mm_token_type_ids": (input_ids == _IMAGE).long(),
        "attention_mask": document_ids.clone(),
        "_packed_seq_ids": document_ids,
        "position_ids": torch.cat(positions + [torch.zeros(3, padding, dtype=torch.long)], dim=1).unsqueeze(1),
        "pixel_values": torch.cat([d.pixel_values for d in documents]),
        "image_grid_thw": torch.cat([d.image_grid_thw for d in documents]),
    }
    return _PackedRow(inputs=inputs, documents=documents, spans=spans, patch_spans=patch_spans)


def _forward(
    model: Qwen3_8_FlashNextForConditionalGeneration, inputs: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return decoder logits ``[1, sequence, vocab]`` and MTP states ``[1, sequence, hidden]``."""
    with torch.compiler.set_stance("force_eager"):
        output = model(**inputs)
    (states,) = output.mtp_per_depth_h
    return output.logits, states


def _alone(model: Qwen3_8_FlashNextForConditionalGeneration, document: _Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one document as an ordinary unpacked row; the model builds its positions itself."""
    inputs = {"input_ids": document.input_ids, "attention_mask": document.attention_mask}
    if len(document.image_grid_thw):
        inputs.update(pixel_values=document.pixel_values, image_grid_thw=document.image_grid_thw)
    return _forward(model, inputs)


def _build_model() -> Qwen3_8_FlashNextForConditionalGeneration:
    """Build the tiny FP32 image-text model with the MTP head, in training mode.

    The CUDA GatedDeltaNet kernels read the document boundaries themselves. The pure-PyTorch
    operators bound for CPU do not, so they run once per document here.
    """
    model = _build_am(num_nextn_predict_layers=1).train()
    linear_attn = model.model.language_model.layers[_GDN_LAYER].linear_attn
    convolution, delta_rule = linear_attn.causal_conv1d_fn, linear_attn.chunk_gated_delta_rule

    def convolution_per_document(
        x: torch.Tensor,
        *,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        activation: str,
        seq_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Convolve ``x`` [1, channels, tokens] separately inside every run of ``seq_idx`` [1, tokens]."""
        cuts = [0, x.shape[-1]]
        if seq_idx is not None:
            cuts[1:1] = (torch.nonzero(seq_idx[0, 1:] != seq_idx[0, :-1]).flatten() + 1).tolist()
        return torch.cat(
            [
                convolution(x[..., start:end], weight=weight, bias=bias, activation=activation)
                for start, end in zip(cuts, cuts[1:])
            ],
            dim=-1,
        )

    def delta_rule_per_document(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        g: torch.Tensor,
        beta: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
        **options: bool | None,
    ) -> tuple[torch.Tensor, None]:
        """Run the delta rule over [1, tokens, heads, dim] inputs separately between ``cu_seqlens`` cuts."""
        del cu_seqlens_cpu
        cuts = [0, query.shape[1]] if cu_seqlens is None else cu_seqlens.tolist()
        outputs = [
            delta_rule(
                query[:, start:end],
                key[:, start:end],
                value[:, start:end],
                g=g[:, start:end],
                beta=beta[:, start:end],
                **options,
            )[0]
            for start, end in zip(cuts, cuts[1:])
        ]
        return torch.cat(outputs, dim=1), None

    linear_attn.causal_conv1d_fn = convolution_per_document
    linear_attn.chunk_gated_delta_rule = delta_rule_per_document
    return model


@pytest.fixture(scope="module")
def model() -> Qwen3_8_FlashNextForConditionalGeneration:
    return _build_model()


def test_packer_positions_of_a_document_match_hand_computed_layout(
    model: Qwen3_8_FlashNextForConditionalGeneration,
) -> None:
    # Two text tokens, the image start token, a 2 x 3 merged grid, the image end token, one text token.
    row = _pack(model, [[2, (1, 4, 6), 1]], padding=0)
    expected = torch.tensor(
        [
            [0, 1, 2, 3, 3, 3, 3, 3, 3, 6, 7],
            [0, 1, 2, 3, 3, 3, 4, 4, 4, 6, 7],
            [0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 7],
        ]
    )
    assert torch.equal(row.inputs["position_ids"][:, 0], expected)


@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_packed_image_documents_match_each_document_alone(
    model: Qwen3_8_FlashNextForConditionalGeneration, layout: str
) -> None:
    row = _pack(model, _LAYOUTS[layout])
    with torch.no_grad():
        logits, states = _forward(model, row.inputs)
        for index, (document, (start, end)) in enumerate(zip(row.documents, row.spans)):
            alone_logits, alone_states = _alone(model, document)
            torch.testing.assert_close(logits[:, start:end], alone_logits, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(states[:, start:end], alone_states, rtol=1e-5, atol=1e-6)

            # Replace the text and the images of every other document: this one does not move.
            other = dict(row.inputs)
            other_ids = row.inputs["input_ids"].clone()
            text = (row.inputs["_packed_seq_ids"] != index + 1) & (other_ids != _IMAGE)
            other_ids[text] = (other_ids[text] + 17) % _EOS
            other["input_ids"] = other_ids
            patch_start, patch_end = row.patch_spans[index]
            pixel_values = torch.randn(row.inputs["pixel_values"].shape, generator=torch.Generator().manual_seed(3))
            pixel_values[patch_start:patch_end] = row.inputs["pixel_values"][patch_start:patch_end]
            other["pixel_values"] = pixel_values
            other_logits, other_states = _forward(model, other)
            assert torch.equal(other_logits[:, start:end], logits[:, start:end])
            assert torch.equal(other_states[:, start:end], states[:, start:end])
            assert not torch.equal(other_logits, logits)


@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_thd_collated_image_rows_match_document_ids(
    model: Qwen3_8_FlashNextForConditionalGeneration, layout: str
) -> None:
    row = _pack(model, _LAYOUTS[layout])
    # The same pack through the multimodal THD collater: document lengths in place of IDs.
    sample = {
        "input_ids": row.inputs["input_ids"][0],
        "labels": row.inputs["input_ids"][0],
        "attention_mask": row.inputs["_packed_seq_ids"][0],
        "position_ids": row.inputs["position_ids"][:, 0],
        "pixel_values": row.inputs["pixel_values"],
        "image_grid_thw": row.inputs["image_grid_thw"],
    }
    thd = packed_sequence_thd_vlm_collater([sample])
    assert thd["qkv_format"] == "thd" and "_packed_seq_ids" not in thd
    assert thd["seq_lens"].tolist() == [[end - start for start, end in row.spans]]
    del thd["labels"]
    # The collater hands the patches over in BF16; both rows read the same ones.
    ids = row.inputs | {"pixel_values": thd["pixel_values"]}
    with torch.no_grad():
        for from_lengths, from_ids in zip(_forward(model, thd), _forward(model, ids)):
            assert torch.equal(from_lengths, from_ids)


def test_packed_image_gradients_stay_inside_the_document() -> None:
    model = _build_model()
    # The load-balancing auxiliary loss couples every token of a batch in the backward pass by
    # design; it is off so that gradient isolation between documents can be checked exactly.
    for module in model.modules():
        if isinstance(module, Gate):
            module.aux_loss_coeff = 0.0
    row = _pack(model, _LAYOUTS["image_end_meets_image_start"])
    pixel_values = row.inputs["pixel_values"].clone().requires_grad_()
    embeddings: dict[str, torch.Tensor] = {}
    handle = model.model.language_model.register_forward_pre_hook(
        lambda module, args, kwargs: embeddings.update(inputs=kwargs["inputs_embeds"]), with_kwargs=True
    )
    try:
        logits, states = _forward(model, {**row.inputs, "pixel_values": pixel_values})
    finally:
        handle.remove()
    target = 1
    start, end = row.spans[target]
    loss = logits[:, start:end].square().sum() + states[:, start:end].square().sum()
    token_gradient, patch_gradient = torch.autograd.grad(loss, (embeddings["inputs"], pixel_values))
    token_gradient = token_gradient.abs().sum(-1)[0]
    patch_gradient = patch_gradient.abs().sum(-1)
    patch_start, patch_end = row.patch_spans[target]
    # The document's own tokens and patches carry the loss; nothing else in the row does.
    assert bool((token_gradient[start:end] > 0).all())
    assert float(patch_gradient[patch_start:patch_end].sum()) > 0
    assert float(token_gradient[:start].sum()) == 0 and float(token_gradient[end:].sum()) == 0
    assert float(patch_gradient[:patch_start].sum()) == 0 and float(patch_gradient[patch_end:].sum()) == 0


def test_defective_packed_image_rows_differ_at_the_predicted_slots(
    model: Qwen3_8_FlashNextForConditionalGeneration,
) -> None:
    """Each wrong row departs from the correct one exactly where the defect reaches."""
    # Documents 0 and 2 hold one image each with the same grid; document 1 is text only.
    row = _pack(model, [[4, (1, 4, 4), 5], [6], [3, (1, 4, 4), 4]])
    (_, first), (second_start, second_end), (third_start, third_end) = row.spans
    ids = row.inputs["input_ids"][0]
    with torch.no_grad():
        logits, states = _forward(model, row.inputs)

        def changed_slots(inputs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
            wrong_logits, wrong_states = _forward(model, inputs)
            return (wrong_logits != logits).any(-1)[0], (wrong_states != states).any(-1)[0]

        # 1. The features of the two images are assigned to each other's placeholders.
        (a_start, a_end), _, (b_start, b_end) = row.patch_spans
        swapped = row.inputs["pixel_values"].clone()
        swapped[a_start:a_end], swapped[b_start:b_end] = (
            row.inputs["pixel_values"][b_start:b_end],
            row.inputs["pixel_values"][a_start:a_end],
        )
        logits_changed, states_changed = changed_slots({**row.inputs, "pixel_values": swapped})
        for start, end in ((0, first), (third_start, third_end)):
            image = start + int((ids[start:end] == _IMAGE).nonzero()[0])
            # Causal: the decoder changes from the first placeholder on, the MTP head one slot earlier.
            assert not bool(logits_changed[start:image].any()) and bool(logits_changed[image:end].all())
            assert not bool(states_changed[start : image - 1].any()) and bool(states_changed[image - 1 : end].all())
        assert not bool(logits_changed[second_start:second_end].any())
        assert not bool(states_changed[second_start:second_end].any())

        # 2. The boundary between documents 1 and 2 moves one slot to the left.
        moved = row.inputs["_packed_seq_ids"].clone()
        moved[0, second_end - 1] = 3
        logits_changed, states_changed = changed_slots({**row.inputs, "_packed_seq_ids": moved})
        assert not bool(logits_changed[: second_end - 1].any())
        assert bool(logits_changed[second_end - 1 : third_end].all())
        # Slot ``second_end - 2`` becomes the last of its document and loses its next-token embedding.
        assert not bool(states_changed[: second_end - 2].any())
        assert bool(states_changed[second_end - 2 : third_end].all())

        # 3. Positions run over the whole row instead of restarting in every document. The position
        # tensors are wrong from the second document on, by one constant per document on all three
        # axes; rotary attention reads position differences only, so the outputs move by rounding only.
        valid = row.inputs["_packed_seq_ids"] > 0
        row_positions, _ = model.model.get_rope_index(
            row.inputs["input_ids"], row.inputs["mm_token_type_ids"], row.inputs["image_grid_thw"], valid
        )
        shift = (row_positions - row.inputs["position_ids"])[:, 0]
        assert not bool(shift[:, :first].any())
        for start, end in ((second_start, second_end), (third_start, third_end)):
            assert int(shift[0, start]) > 0 and bool((shift[:, start:end] == shift[0, start]).all())
        wrong_logits, wrong_states = _forward(model, {**row.inputs, "position_ids": row_positions})
        torch.testing.assert_close(wrong_logits[:, :third_end], logits[:, :third_end], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(wrong_states[:, :third_end], states[:, :third_end], rtol=1e-5, atol=1e-6)


def test_packed_image_rows_reject_missing_positions_and_cut_images(
    model: Qwen3_8_FlashNextForConditionalGeneration,
) -> None:
    row = _pack(model, _LAYOUTS["image_at_document_edges"])
    # Positions built inside the model, or one-axis positions, would run across the documents.
    for position_ids in (None, torch.arange(row.inputs["input_ids"].shape[1]).unsqueeze(0)):
        with pytest.raises(ValueError, match="three-axis position_ids"):
            model(**{**row.inputs, "position_ids": position_ids})

    # The same holds for a row whose boundaries arrive as cu_seqlens.
    by_boundaries = {key: value for key, value in row.inputs.items() if key not in ("_packed_seq_ids", "position_ids")}
    with pytest.raises(ValueError, match="three-axis position_ids"):
        model(**by_boundaries, cu_seqlens=torch.tensor([0, row.inputs["input_ids"].shape[1]]))

    # A multi-frame grid is a video, also when the positions are supplied.
    video = dict(row.inputs)
    video["image_grid_thw"] = row.inputs["image_grid_thw"].clone()
    video["image_grid_thw"][0, 0] = 2
    with pytest.raises(NotImplementedError, match="one frame"):
        model(**video)

    # A document cut inside its image: one placeholder short of the grid.
    document = _make_batch([[3, (1, 4, 6), 2]])
    cut = int((document.input_ids[0] == _IMAGE).nonzero()[-1])
    get_rope_index = resolve_get_rope_index(model)
    with pytest.raises(ValueError, match="does not match its grid"):
        get_rope_index(document.input_ids[:, :cut], document.mm_token_type_ids[:, :cut], document.image_grid_thw)
    inputs = dict(row.inputs)
    inputs["input_ids"] = row.inputs["input_ids"].clone()
    inputs["input_ids"][0, int((row.inputs["input_ids"][0] == _IMAGE).nonzero()[-1])] = 1
    with pytest.raises(ValueError, match="does not match its grid"):
        model(**inputs)


@pytest.mark.parametrize("layout", list(_LAYOUTS))
@pytest.mark.parametrize("lengths", [True, False])
def test_cp_sharder_builds_mrope_per_document(model, layout, lengths):
    from unittest.mock import Mock

    row = _pack(model, _LAYOUTS[layout])
    batch = dict(row.inputs)
    expected = batch.pop("position_ids")
    if lengths:
        batch.pop("_packed_seq_ids")
        batch.pop("attention_mask")
        batch["seq_lens"] = torch.tensor([[end - start for start, end in row.spans]])
    batch["labels"] = batch["input_ids"].clone()
    mesh = Mock()
    mesh.size.return_value = 1
    mesh.get_local_rank.return_value = 0
    _, local, _ = shard_batch_for_qwen3_8_flash_next_cp(mesh, None, batch, image_token_id=_IMAGE, spatial_merge_size=2)
    n = expected.shape[-1]
    assert torch.equal(local["position_ids"][:, :, :n], expected)
    index = local["image_feature_index"]
    assert torch.equal(index[index >= 0], torch.arange(int((row.inputs["input_ids"] == _IMAGE).sum())))
    assert local["padding_mask"][0, row.spans[-1][1] :].all()


def test_packed_image_rows_stay_rejected_under_pp(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _build_model()
    row = _pack(model, _LAYOUTS["image_at_document_edges"])
    monkeypatch.setattr(model, "lm_head", None)
    with pytest.raises(NotImplementedError, match="image inputs are not supported with pipeline parallelism"):
        model(**row.inputs)


def test_vlm_loader_packs_contiguous_documents_for_both_cp_formats(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the production planner, shift and collators on one image and one text document."""
    model = _build_am(num_nextn_predict_layers=1)
    rope = resolve_get_rope_index(model)
    assert rope is not None
    contract = get_packing_capabilities_for_models([model])
    samples = []
    for layout in ([[1, (1, 4, 4), 1]], [[6]]):
        doc = _make_batch(layout, seed=11)
        ids = doc.input_ids[0]
        sample = {
            "input_ids": ids,
            "labels": ids.clone(),
            "attention_mask": doc.attention_mask[0],
            "mm_token_type_ids": doc.mm_token_type_ids[0],
        }
        if len(doc.image_grid_thw):
            sample.update(pixel_values=doc.pixel_values, image_grid_thw=doc.image_grid_thw)
        samples.append(sample)
    raw = [{"_text_tokens": len(s["input_ids"]), "conversation": []} for s in samples]
    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=_EOS))
    monkeypatch.setattr(VlmDataloaderConfig, "_build_source", lambda *a, **kw: (raw, processor))
    monkeypatch.setattr(PreTokenizedDatasetWrapperConfig, "build", lambda *a, **kw: samples)
    rows = {}
    for fmt in ("neat", "thd"):
        config = VlmDataloaderConfig(
            dataset_config=None,
            pretokenization=PreTokenizedDatasetWrapperConfig(),
            packing=NeatPackConfig(pack_size=14, collate_max_length=14, packing_format=fmt, balance_media_tokens=False),
            num_workers=1,
        )
        loader = config.build(
            pretrained_model_name_or_path="tiny",
            dp_rank=0,
            dp_world_size=1,
            batch_size=1,
            cp_size=4,
            get_rope_index=rope,
            packing_contract=contract,
            thd_padding=contract.thd_padding,
        ).dataloader
        assert len(loader.dataset) == 1
        row = loader.dataset[0]
        assert sorted(row["seq_lens"]) == [5, 7]
        assert row["seq_lens_padded"] == row["seq_lens"]
        rows[fmt] = loader.collate_fn([row])
    assert rows["thd"]["qkv_format"] == "thd"
    lengths = rows["thd"]["seq_lens"]
    assert (rows["thd"]["seq_lens_padded"] - lengths).tolist() == [[0, 2]]
    assert rows["neat"]["_packed_seq_ids"][0, -2:].tolist() == [0, 0]
    for key in ("input_ids", "labels", "position_ids", "pixel_values", "image_grid_thw"):
        assert torch.equal(rows["thd"][key], rows["neat"][key]), key
