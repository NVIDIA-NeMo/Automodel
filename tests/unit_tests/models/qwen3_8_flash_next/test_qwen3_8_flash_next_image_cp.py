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

"""Packed image-text rows of Qwen3.8-Flash-Next under context parallelism, on CPU Gloo ranks.

A tiny FP32 image-text model with QSA layers runs each packed row once whole (CP1) and once split
over 2 and 4 ranks through the production hook and sharder. Every rank's logits, rotary table and
tower calls are compared with the whole row, and the summed gradients with the whole row's.
The GatedDeltaNet layer needs CUDA kernels under context parallelism and is covered by the
functional test.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh

from nemo_automodel._transformers.capabilities import attach_capabilities_and_validate
from nemo_automodel._transformers.model_capabilities import ModelCapabilities, query_capabilities
from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder
from nemo_automodel.components.distributed.cp_vision_frame_shard import (
    CpVisionFrameShardingConfig,
    reset_cp_vision_group,
    set_cp_vision_group,
)
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.packing import get_packing_capabilities_for_models
from nemo_automodel.components.models.qwen3_8_flash_next.config import Qwen4MoeConfig
from nemo_automodel.components.models.qwen3_8_flash_next.model import Qwen3_8_FlashNextForConditionalGeneration
from tests.unit_tests.models.qwen3_8_flash_next.test_qwen3_8_flash_next_packed_vision import _Layout, _pack
from tests.unit_tests.models.qwen3_8_flash_next.test_qwen3_8_flash_next_vision import (
    _EOS,
    _MERGE,
    _TEXT,
    _TOP,
    _VISION,
)

# Over the default 5s budget on purpose: every case spawns Gloo ranks that re-import torch.
pytestmark = [pytest.mark.timeout(240), pytest.mark.cpu_only]

# Text lengths (int) and image grids (tuple) of every document, and the pad slots after them.
_ROWS: dict[str, tuple[_Layout, int]] = {
    # 80 slots, rank edges at 20, 40 and 60 for CP4 and at 40 for CP2. The first image (an odd 3 x 5
    # merged grid) crosses edge 20; a 1-token and a text-only document sit between documents with
    # images; a document ends at edge 40 and the next starts there with an image; the last CP4 rank
    # holds padding only.
    "image_across_edge_and_padding_rank": ([[9, (1, 6, 10), 2], [1], [11], [(1, 4, 4), 3], [2, (1, 4, 6)]], 21),
    # 48 slots, rank edges at 12, 24 and 36. The first CP4 rank holds text only; one image's last
    # placeholder is slot 23 and another image's first placeholder is slot 36.
    "placeholders_at_edges_and_text_rank": ([[12], [1, (1, 4, 10), 2], [8, (1, 4, 6), 5]], 0),
}


# (packed row, shard frames, freeze the tower)
_CASES = [
    ("image_across_edge_and_padding_rank", True, False),
    ("placeholders_at_edges_and_text_rank", True, False),
    ("placeholders_at_edges_and_text_rank", True, True),
    ("placeholders_at_edges_and_text_rank", False, False),
]


def test_declares_cp_vision_frame_sharding_support() -> None:
    assert Qwen3_8_FlashNextForConditionalGeneration.ModelCapabilities().supports_cp_vision_frame_sharding


def _build_model() -> Qwen3_8_FlashNextForConditionalGeneration:
    """Build the tiny FP32 image-text model with two QSA layers and the vision tower."""
    raw = copy.deepcopy({**_TOP, "text_config": _TEXT, "vision_config": _VISION})
    raw["text_config"].update(
        model_type="qwen4_moe_text", layer_types=["full_attention"] * 2, num_hidden_layers=2, ple_layer_ids=[]
    )
    raw["vision_config"]["model_type"] = "qwen4_moe_vision"
    model = Qwen3_8_FlashNextForConditionalGeneration.from_config(
        Qwen4MoeConfig(**raw),
        backend=BackendConfig(
            linear="torch",
            attn="sdpa",
            rms_norm="torch_fp32",
            experts="torch",
            dispatcher="torch",
            gate_precision="float32",
            cp_query_layout="head_tail",  # GLM setting. QSA still splits the row contiguously.
            enable_hf_state_dict_adapter=False,
        ),
    )
    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)
    return model.eval()


def test_packed_mrope_cp_capability_on_attached_model() -> None:
    model = attach_capabilities_and_validate(_build_model(), None)
    assert model.supports.supports_packed_mrope_cp
    wrapped = torch.nn.Module()
    wrapped.module = model
    packing = get_packing_capabilities_for_models([wrapped])
    assert (packing.cp_padding, packing.cp_query_layout) == ("per_pack", "contiguous")
    assert packing.cp_sharder_pads_tail
    assert query_capabilities(model) == ModelCapabilities(
        supports_cp=True,
        supports_pp=True,
        supports_ep=True,
        supports_mtp_cp=True,
        supports_cp_vision_frame_sharding=True,
        supports_packed_mrope_cp=True,
        cp_padding="per_pack",
        cp_sharder_pads_tail=True,
    )


def test_image_counts_keep_their_positional_slot_on_cp1() -> None:
    model = _build_model()
    layout, padding = _ROWS["placeholders_at_edges_and_text_rank"]
    batch = _pack(model, layout, padding=padding).inputs
    counts = torch.tensor([2])
    assert batch["image_grid_thw"].shape == (2, 3)

    with torch.no_grad(), torch.compiler.set_stance("force_eager"):
        expected = model(**batch, n_images_per_sample=counts).logits
        positional = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["position_ids"],
            None,  # inputs_embeds
            None,  # labels
            None,  # past_key_values
            None,  # use_cache
            0,  # logits_to_keep
            None,  # output_hidden_states
            batch["pixel_values"],
            batch["image_grid_thw"],
            batch["mm_token_type_ids"],
            counts,
            _packed_seq_ids=batch["_packed_seq_ids"],
        ).logits
    assert torch.equal(positional, expected)

    with pytest.raises(ValueError, match="context-parallel sharder only"):
        model(**batch, image_feature_index=torch.full_like(batch["input_ids"], -1))


def _token_loss(logits: torch.Tensor, labels: torch.Tensor, supervised_tokens: int) -> torch.Tensor:
    """Sum the cross entropy of ``logits`` [1, tokens, vocab] over ``labels`` [1, tokens], per supervised token."""
    total = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="sum")
    return total / supervised_tokens


def _image_cp_worker(rank: int, world_size: int, store_path: str) -> None:
    try:
        torch.set_num_threads(1)
        dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=world_size)
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("cp",))
        torch.manual_seed(1234)
        whole = _build_model()
        sharded = copy.deepcopy(whole)
        sharded._cp_enabled = sharded.model.language_model._cp_enabled = True
        attention_layers = [layer.self_attn for layer in sharded.model.language_model.layers.values()]
        for attention in attention_layers:
            attention.setup_cp_attention(mesh["cp"])

        # Frame sharding as the VLM recipe publishes it for a forward, with no minimum workload.
        policy = CpVisionFrameShardingConfig(enabled=True, min_tokens=0, min_frames=0, min_local_patch_rows=0)
        for row_name, frame_sharding, frozen in _CASES:
            layout, padding = _ROWS[row_name]
            for module in (whole, sharded):
                module.zero_grad()
                module.model.visual.requires_grad_(not frozen)
            row = _pack(whole, layout, padding=padding)
            sequence = row.inputs["input_ids"].shape[1]
            real = row.spans[-1][1]
            labels = row.inputs["input_ids"].clone()
            labels[:, real:] = -100
            start, end = rank * sequence // world_size, (rank + 1) * sequence // world_size

            # The whole row in one process.
            whole_tables: list[torch.Tensor] = []
            handle = whole.model.language_model.layers["0"].self_attn.register_forward_pre_hook(
                lambda _module, _args, kwargs: whole_tables.append(kwargs["freqs_cis"]), with_kwargs=True
            )
            with torch.compiler.set_stance("force_eager"):
                whole_logits = whole(**row.inputs).logits
            handle.remove()
            _token_loss(whole_logits, labels, real).backward()

            # This rank's slice through the production hook and sharder.
            batch = {**row.inputs, "labels": labels}
            sharder = ContextParallelSharder(sharded, mesh, batch, padding_token_id=_EOS)
            _, local = sharder.shard(batch)
            local_labels = local.pop("labels")
            local_tables: list[torch.Tensor] = []
            encoded_grids: list[torch.Tensor] = []
            handles = [
                attention_layers[0].register_forward_pre_hook(
                    lambda _module, _args, kwargs: local_tables.append(kwargs["freqs_cis"]), with_kwargs=True
                ),
                sharded.model.visual.register_forward_pre_hook(
                    lambda _module, _args, kwargs: encoded_grids.append(kwargs["grid_thw"]), with_kwargs=True
                ),
            ]
            token = set_cp_vision_group(mesh["cp"].get_group() if frame_sharding else None, config=policy)
            try:
                with torch.compiler.set_stance("force_eager"):
                    local_logits = sharded(**local).logits
            finally:
                reset_cp_vision_group(token)
            for handle in handles:
                handle.remove()
            _token_loss(local_logits, local_labels, real).backward()

            assert len(encoded_grids) == 1
            grids = encoded_grids[0].tolist()
            expected = row.inputs["image_grid_thw"].tolist()
            if frame_sharding:
                by_rank = [[] for _ in range(world_size)]
                dist.all_gather_object(by_rank, grids)
                # The shared sharder pads empty encoder ranks with a one-token grid.
                real_grids = [grid for owned in by_rank for grid in owned if grid != [1, _MERGE, _MERGE]]
                assert real_grids == expected
            else:
                assert grids == expected
            local_indices = local["image_feature_index"]
            if world_size == 4 and row_name == "placeholders_at_edges_and_text_rank" and rank == 0:
                assert (local_indices < 0).all()
            if world_size == 4 and row_name == "image_across_edge_and_padding_rank" and rank in (0, 1):
                assert ((local_indices >= 0) & (local_indices < 15)).any()

            # The rotary table that reaches the QSA rotation is the whole row's table, sliced.
            local_real = max(0, min(end, real) - start)
            assert torch.equal(local_tables[0][:, :local_real], whole_tables[0][:, start : start + local_real])
            torch.testing.assert_close(
                local_logits[:, :local_real], whole_logits[:, start : start + local_real], rtol=1e-4, atol=1e-5
            )
            # Check for missing gradients together before entering per-parameter collectives.
            grad_counts = torch.tensor([int(p.grad is not None) for p in sharded.parameters()])
            dist.all_reduce(grad_counts)
            for (name, reference), count in zip(whole.named_parameters(), grad_counts.tolist(), strict=True):
                assert count == (world_size if reference.grad is not None else 0), name
            whole_parameters = dict(whole.named_parameters())
            for name, parameter in sharded.named_parameters():
                reference = whole_parameters[name].grad
                if parameter.grad is None:
                    continue
                dist.all_reduce(parameter.grad)
                assert reference is not None, name
                torch.testing.assert_close(parameter.grad, reference, rtol=1e-4, atol=1e-6, msg=name)
            tower_gradient = whole.model.visual.patch_embed.proj.weight.grad
            assert (tower_gradient is not None and float(tower_gradient.abs().sum()) > 0) == (not frozen)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_packed_image_rows_under_cp_match_the_whole_row(world_size: int, tmp_path: Path) -> None:
    mp.spawn(_image_cp_worker, args=(world_size, str(tmp_path / "image-cp-gloo")), nprocs=world_size, join=True)
