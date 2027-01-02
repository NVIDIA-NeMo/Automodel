#!/usr/bin/env python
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

"""Two-rank packed CP parity for Qwen3.8-Flash-Next QSA on CUDA with Flex, FA4 and Triton.

One packed THD row (two documents plus CP padding) is sharded contiguously
over CP=2 with the production sharder. Each rank runs its local shard through
``Qwen3_8_FlashNextQSAAttention``, which all-gathers K/V to the global length
and attends with the recorded global routes. The result is compared against
the same layer and backend run in one process on the full packed row: routes
are bitwise global, local outputs and hidden-state gradients match the
corresponding slice, parameter gradients match after the cross-rank sum, and
the CP padding tail is exactly zero.

The flex backend covers the configuration that regressed when the route
selection sized the mask by the local shard instead of the gathered K/V
(``mask=(8, 8)`` versus ``tensors=(8, 16)``); the CPU unit tests cannot reach
it because the flex mask is only built on CUDA. The FA4 backend builds its
membership table and block lists from local queries against global keys. It
uses a longer row so each rank's queries and the global keys span multiple blocks.
It runs on SM90 and SM100-family (10.x/11.x) GPUs. On SM90+, Triton reads
the global routes directly on the same long row.

The image case runs the whole image-text model in BF16: a GatedDeltaNet
layer, two flex QSA layers with three-axis rotary sections and the vision
tower. The same packed image-text row, with an image across the rank edge,
runs with document IDs and with the VLM THD collator's lengths. The production
sharder slices the row; logits match the whole row and parameter gradients, the tower's
included, match after the cross-rank sum.

Run::

    torchrun --standalone --nproc-per-node=2 \
        tests/functional_tests/context_parallel/run_qwen3_8_flash_next_packed_cp.py
"""

from __future__ import annotations

import copy
import os
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from nemo_automodel.components.datasets.vlm.collate_fns import packed_sequence_thd_vlm_collater
from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder
from nemo_automodel.components.distributed.cp_vision_frame_shard import (
    CpVisionFrameShardingConfig,
    reset_cp_vision_group,
    set_cp_vision_group,
)
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_8_flash_next.config import Qwen3_8_FlashNextTextConfig, Qwen4MoeConfig
from nemo_automodel.components.models.qwen3_8_flash_next.cp import (
    Qwen3_8_FlashNextCPContext,
    shard_batch_for_qwen3_8_flash_next_cp,
)
from nemo_automodel.components.models.qwen3_8_flash_next.layers import Qwen3_8_FlashNextQSAAttention
from nemo_automodel.components.models.qwen3_8_flash_next.model import Qwen3_8_FlashNextForConditionalGeneration
from nemo_automodel.components.moe.parallelizer import apply_cp
from nemo_automodel.components.training.batch import move_batch_to_device

WORLD_SIZE = 2
DTYPE = torch.bfloat16
# bf16 attention versus the same bf16 layer and backend on the full row.
OUTPUT_TOL = dict(rtol=2e-2, atol=2e-2)
# Parameter gradients sum two bf16 partials across ranks; reduce in fp32 and allow more.
PARAM_TOL = dict(rtol=5e-2, atol=5e-2)

EOS, VISION_START, VISION_END, IMAGE = 500, 506, 507, 508
MERGE = 2
# Text lengths (int) and image patch grids (tuple) of every document of the packed image row. With five
# pad slots the row has 64 slots: the first image's placeholders are slots 21-35, across the CP2 edge at 32.
IMAGE_ROW = [[20, (1, 6, 10), 2], [1], [(1, 4, 4), 3], [2, (1, 4, 6)]]
IMAGE_ROW_PADDING = 5


def _config() -> Qwen3_8_FlashNextTextConfig:
    """Kernel-shaped heads (24 query, 2 KV, dim 256) on a small hidden width."""
    return Qwen3_8_FlashNextTextConfig(
        vocab_size=32,
        hidden_size=512,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        layer_types=["full_attention"],
        moe_intermediate_size=4,
        shared_expert_intermediate_size=4,
        num_experts=2,
        num_experts_per_tok=1,
        hc_count=2,
        hc_lowrank=2,
        ple_layer_ids=[],
        indexer_budget=8,
        indexer_compress_ratio=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=256,
        max_position_embeddings=4096,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default", "partial_rotary_factor": 1.0},
        partial_rotary_factor=1.0,
        dtype="float32",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
    )


def _backend(attn: str) -> BackendConfig:
    return BackendConfig(
        linear="torch",
        attn=attn,
        rms_norm="torch",
        experts="torch",
        dispatcher="torch",
        rope_fusion=False,
        enable_hf_state_dict_adapter=False,
    )


def _document_relative_freqs(cu_seqlens: tuple[int, ...], rotary_width: int) -> torch.Tensor:
    """Build packed rotary values whose positions restart at every document."""
    inv_freq = 1.0 / (10000 ** (torch.arange(0, rotary_width, 2).float() / rotary_width))
    segments = []
    for start, end in zip(cu_seqlens, cu_seqlens[1:]):
        positions = torch.arange(end - start, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        segments.append(torch.cat((angles.cos(), angles.sin()), dim=-1))
    return torch.cat(segments, dim=0).unsqueeze(0)


def _image_text_model() -> Qwen3_8_FlashNextForConditionalGeneration:
    """Build the image-text model: a GatedDeltaNet layer, two flex QSA layers and the vision tower."""
    config = Qwen4MoeConfig(
        text_config=dict(
            model_type="qwen4_moe_text",
            vocab_size=512,
            hidden_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            layer_types=["linear_attention", "full_attention", "full_attention"],
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=4,
            linear_num_value_heads=8,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_experts=4,
            num_experts_per_tok=2,
            hc_count=2,
            hc_lowrank=4,
            ple_layer_ids=[],
            indexer_budget=8,
            indexer_head_dim=16,
            max_position_embeddings=4096,
            # Rotary width 8: frequency slots 0 and 3 read the temporal axis, slot 1 height, slot 2 width.
            rope_parameters={
                "rope_theta": 10000000,
                "rope_type": "default",
                "partial_rotary_factor": 0.25,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
            dtype="float32",
            bos_token_id=EOS,
            eos_token_id=EOS,
        ),
        vision_config=dict(
            model_type="qwen4_moe_vision",
            depth=2,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            in_channels=3,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=MERGE,
            num_position_embeddings=16,
            out_hidden_size=64,
            deepstack_visual_indexes=[],
        ),
        image_token_id=IMAGE,
        video_token_id=509,
        vision_start_token_id=VISION_START,
        vision_end_token_id=VISION_END,
    )
    model = Qwen3_8_FlashNextForConditionalGeneration.from_config(
        config,
        backend=BackendConfig(
            linear="torch",
            attn="flex",
            rms_norm="torch_fp32",
            experts="torch",
            dispatcher="torch",
            gate_precision="float32",
            rope_fusion=False,
            enable_hf_state_dict_adapter=False,
        ),
    )
    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=DTYPE)
    return model.eval()


def _packed_image_row(model: Qwen3_8_FlashNextForConditionalGeneration) -> tuple[dict[str, torch.Tensor], int]:
    """Lay the documents of ``IMAGE_ROW`` side by side as the multimodal packer does.

    Returns:
        The model inputs of one row: ``input_ids``, ``attention_mask`` and ``_packed_seq_ids`` [1, slots],
        ``position_ids`` [3, 1, slots] built per document, ``pixel_values`` [patches, 24] and
        ``image_grid_thw`` [images, 3]; and the number of real slots.
    """
    generator = torch.Generator().manual_seed(7)
    ids, document_ids, positions, grids = [], [], [], []
    for document, items in enumerate(IMAGE_ROW, start=1):
        document_tokens: list[int] = []
        document_grids = [item for item in items if isinstance(item, tuple)]
        for item in items:
            if isinstance(item, tuple):
                frames, height, width = item
                placeholders = frames * (height // MERGE) * (width // MERGE)
                document_tokens += [VISION_START] + [IMAGE] * placeholders + [VISION_END]
            else:
                document_tokens += torch.randint(0, EOS, (item,), generator=generator).tolist()
        tokens = torch.tensor([document_tokens])
        document_positions, _ = model.model.get_rope_index(
            tokens,
            mm_token_type_ids=(tokens == IMAGE).long(),
            image_grid_thw=torch.tensor(document_grids) if document_grids else None,
        )
        ids += document_tokens
        document_ids += [document] * len(document_tokens)
        positions.append(document_positions)
        grids += document_grids
    real = len(ids)
    packed_ids = torch.tensor([document_ids + [0] * IMAGE_ROW_PADDING])
    image_grid_thw = torch.tensor(grids)
    inputs = {
        "input_ids": torch.tensor([ids + [EOS] * IMAGE_ROW_PADDING]),
        "attention_mask": packed_ids.clone(),
        "_packed_seq_ids": packed_ids,
        "position_ids": torch.cat(positions + [torch.zeros(3, 1, IMAGE_ROW_PADDING, dtype=torch.long)], dim=2),
        "pixel_values": torch.randn(int(image_grid_thw.prod(-1).sum()), 24, generator=generator),
        "image_grid_thw": image_grid_thw,
    }
    return inputs, real


def _check_packed_image_cp_parity(mesh: DeviceMesh, device: torch.device, *, thd: bool) -> None:
    """Compare this rank's slice of a packed image row with the whole row run in one process.

    Args:
        mesh: Device mesh with the ``cp`` dimension over the two ranks.
        device: This rank's CUDA device.
        thd: Collate the same documents with the VLM THD collator.
    """
    rank = dist.get_rank()
    torch.manual_seed(1234)
    whole = _image_text_model()
    inputs, real = _packed_image_row(whole)
    whole = whole.to(device)
    sharded = copy.deepcopy(whole)
    apply_cp(sharded, mesh["cp"])
    if thd:
        document_ids = inputs["_packed_seq_ids"][0, :real]
        lengths = torch.bincount(document_ids)[1:]
        sample = {
            "input_ids": inputs["input_ids"][0, :real],
            "labels": inputs["input_ids"][0, :real],
            "attention_mask": document_ids,
            "position_ids": inputs["position_ids"][:, 0, :real],
            "seq_lens": lengths,
            "seq_lens_padded": lengths,
            "pixel_values": inputs["pixel_values"],
            "image_grid_thw": inputs["image_grid_thw"],
            "n_images": len(inputs["image_grid_thw"]),
        }
        inputs = packed_sequence_thd_vlm_collater([sample], padding_idx=EOS, max_length=real + IMAGE_ROW_PADDING)
        labels = inputs.pop("labels")
    else:
        labels = inputs["input_ids"].clone()
        labels[:, real:] = -100
    labels = labels.to(device)
    inputs = move_batch_to_device(inputs, device)
    inputs["pixel_values"] = inputs["pixel_values"].to(DTYPE)

    def token_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Sum the cross entropy of ``logits`` [1, slots, vocab] over ``targets`` [1, slots], per real slot."""
        return (
            F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="sum") / real
        )

    with torch.compiler.set_stance("force_eager"):
        whole_logits = whole(**inputs).logits
        token_loss(whole_logits, labels).backward()
        # The CP sharder slices the image feature indices alongside the text tokens.
        batch = {**inputs, "labels": labels}
        _, local = ContextParallelSharder(sharded, mesh, batch, padding_token_id=EOS).shard(batch)
        local_labels = local.pop("labels")
        # Frame sharding as the VLM recipe publishes it: the two ranks split the row's three images.
        encoded_grids: list[torch.Tensor] = []
        handle = sharded.model.visual.register_forward_pre_hook(
            lambda _module, _args, kwargs: encoded_grids.append(kwargs["grid_thw"]), with_kwargs=True
        )
        token = set_cp_vision_group(
            mesh["cp"].get_group(), config=CpVisionFrameShardingConfig(enabled=True, min_tokens=0, min_frames=0)
        )
        try:
            local_logits = sharded(**local).logits
        finally:
            reset_cp_vision_group(token)
            handle.remove()
        token_loss(local_logits, local_labels).backward()

    local_length = local_logits.shape[1]
    start = rank * local_length
    local_real = max(0, min(start + local_length, real) - start)
    torch.testing.assert_close(local_logits[:, :local_real], whole_logits[:, start : start + local_real], **OUTPUT_TOL)
    # Check for missing gradients together before entering per-parameter collectives.
    grad_counts = torch.tensor([int(p.grad is not None) for p in sharded.parameters()], device=device)
    dist.all_reduce(grad_counts)
    for (name, reference), count in zip(whole.named_parameters(), grad_counts.tolist(), strict=True):
        assert count == (WORLD_SIZE if reference.grad is not None else 0), name
    whole_parameters = dict(whole.named_parameters())
    tower_gradient = 0.0
    for name, parameter in sharded.named_parameters():
        reference = whole_parameters[name].grad
        if parameter.grad is None:
            continue
        summed = parameter.grad.float()
        dist.all_reduce(summed, group=dist.group.WORLD)
        # BF16 partials summed over the ranks: bound the error relative to this parameter's gradient.
        assert (summed - reference.float()).norm() <= 0.05 * reference.float().norm(), name
        if name.startswith("model.visual."):
            tower_gradient += float(summed.abs().sum())
    assert tower_gradient > 0.0
    # Each rank receives a subset of the real images, possibly followed by numeric padding.
    assert len(encoded_grids) == 1
    assert not torch.equal(encoded_grids[0], inputs["image_grid_thw"])


def _fa4_supported(device: torch.device) -> bool:
    """FA4 QSA has SM90 and SM100-family (10.x/11.x) kernels only."""
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) == (9, 0) or major in (10, 11)


def _check_packed_cp_parity(attn: str, cp_mesh: DeviceMesh, device: torch.device) -> None:
    """Compare this rank's packed CP2 shard with the full packed row run in one process.

    Args:
        attn: QSA backend shared by the CP2 layer and the CP1 reference.
        cp_mesh: One-dimensional CP mesh over the two ranks.
        device: This rank's CUDA device.
    """
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    # The second document crosses the shard boundary. Each rank on the long row has two
    # 128-query tiles and attends to keys in multiple global KV tiles.
    boundaries, padded_length = ((0, 67, 266), 272) if attn in ("fa4", "triton") else ((0, 3, 10), 16)
    total_tokens = boundaries[-1]
    input_ids = torch.arange(1, total_tokens + 1, dtype=torch.long).view(1, -1)
    document_positions = torch.cat([torch.arange(end - start) for start, end in zip(boundaries, boundaries[1:])]).view(
        1, -1
    )
    _, local_batch, layout = shard_batch_for_qwen3_8_flash_next_cp(
        cp_mesh,
        None,
        {
            "input_ids": input_ids.clone(),
            "labels": input_ids.clone(),
            "position_ids": document_positions.clone(),
            "_packed_seq_ids": torch.repeat_interleave(
                torch.arange(1, len(boundaries)), torch.tensor(boundaries).diff()
            ).view(1, -1),
        },
        padding_token_id=0,
        pad_multiple=4,
    )
    assert layout.padded_seq_len == padded_length, layout.padded_seq_len
    batch_context = local_batch["_qwen3_8_flash_next_cp_context"]
    assert isinstance(batch_context, Qwen3_8_FlashNextCPContext)
    assert batch_context.global_cu_seqlens is not None
    local_length = padded_length // world_size
    local_start = rank * local_length

    torch.manual_seed(321)
    config = _config()
    reference = Qwen3_8_FlashNextQSAAttention(config, layer_idx=0, backend=_backend(attn))
    reference.init_weights(torch.device("cpu"))
    cp_attention = Qwen3_8_FlashNextQSAAttention(config, layer_idx=0, backend=_backend(attn))
    cp_attention.load_state_dict(reference.state_dict())
    reference = reference.to(device=device, dtype=DTYPE)
    cp_attention = cp_attention.to(device=device, dtype=DTYPE)

    full_freqs = _document_relative_freqs((*boundaries, padded_length), rotary_width=config.head_dim).to(
        device=device, dtype=DTYPE
    )
    torch.manual_seed(99)
    full_hidden_values = torch.randn(1, padded_length, config.hidden_size).to(device=device, dtype=DTYPE)
    grad_output = torch.randn(1, padded_length, config.hidden_size).to(device=device, dtype=DTYPE)

    # Reference: the whole packed row in one process (packed CP1).
    reference_hidden = full_hidden_values[:, :total_tokens].clone().requires_grad_(True)
    reference_routes: list[torch.Tensor] = []
    handle = reference.indexer.register_forward_hook(lambda _module, _args, output: reference_routes.append(output))
    reference_output = reference(
        reference_hidden,
        freqs_cis=full_freqs[:, :total_tokens],
        cu_seqlens=torch.tensor(boundaries, dtype=torch.int32, device=device),
    )
    handle.remove()
    reference_output.backward(grad_output[:, :total_tokens])

    # Under test: this rank's shard with the sharder-provided CP context (packed CP2).
    context = Qwen3_8_FlashNextCPContext(
        group=dist.group.WORLD,
        rank=rank,
        size=world_size,
        global_input_ids=torch.nn.functional.pad(input_ids, (0, padded_length - total_tokens)).to(device),
        global_padding_mask=(torch.arange(padded_length).view(1, -1) >= total_tokens).to(device),
        local_sequence_start=local_start,
        local_sequence_length=local_length,
        global_cu_seqlens=torch.tensor(boundaries, dtype=torch.long, device=device),
    )
    local_hidden = full_hidden_values[:, local_start : local_start + local_length].clone().requires_grad_(True)
    cp_routes: list[torch.Tensor] = []
    handle = cp_attention.indexer.register_forward_hook(lambda _module, _args, output: cp_routes.append(output))
    cp_output = cp_attention(
        local_hidden,
        freqs_cis=full_freqs[:, local_start : local_start + local_length],
        cp_context=context,
    )
    handle.remove()
    cp_output.backward(grad_output[:, local_start : local_start + local_length])

    # Routes: bitwise-global IDs on real tokens, all -1 on the CP pad tail.
    for local_idx in range(local_length):
        global_idx = local_start + local_idx
        if global_idx < total_tokens:
            torch.testing.assert_close(cp_routes[0][0, local_idx], reference_routes[0][0, global_idx], rtol=0, atol=0)
        else:
            assert bool((cp_routes[0][0, local_idx] == -1).all())

    real_length = max(0, min(total_tokens - local_start, local_length))
    if real_length:
        torch.testing.assert_close(
            cp_output[:, :real_length], reference_output[:, local_start : local_start + real_length], **OUTPUT_TOL
        )
        torch.testing.assert_close(
            local_hidden.grad[:, :real_length],
            reference_hidden.grad[:, local_start : local_start + real_length],
            **OUTPUT_TOL,
        )
    if real_length < local_length:
        assert bool((cp_output[:, real_length:] == 0).all())

    # Parameter gradients: rank-local contributions must sum to the packed CP1 gradient.
    reference_parameters = dict(reference.named_parameters())
    for name, parameter in cp_attention.named_parameters():
        reference_gradient = reference_parameters[name].grad
        if parameter.grad is None:
            assert reference_gradient is None, name
            continue
        summed_gradient = parameter.grad.float()
        dist.all_reduce(summed_gradient, group=dist.group.WORLD)
        assert reference_gradient is not None, name
        reference_gradient = reference_gradient.float()
        if attn in ("fa4", "triton"):
            # The longer row accumulates more BF16 terms. Bound both the total
            # error and the largest coordinate error relative to this parameter.
            error = summed_gradient - reference_gradient
            assert error.norm() <= 0.02 * reference_gradient.norm(), name
            assert error.abs().max() <= 0.02 * reference_gradient.abs().max(), name
        else:
            torch.testing.assert_close(summed_gradient, reference_gradient, **PARAM_TOL)


def main() -> None:
    if not {"RANK", "WORLD_SIZE", "LOCAL_RANK"}.issubset(os.environ):
        print("ERROR: launch this script with torchrun.", file=sys.stderr)
        sys.exit(1)
    if torch.cuda.device_count() < WORLD_SIZE:
        print(f"[skip] Qwen3.8-Flash-Next packed CP parity requires {WORLD_SIZE} CUDA devices", file=sys.stderr)
        return
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size != WORLD_SIZE:
        if rank == 0:
            print(f"ERROR: expected world size {WORLD_SIZE}, got {world_size}", file=sys.stderr)
        dist.destroy_process_group()
        sys.exit(1)

    mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("cp",))
    cp_mesh = mesh["cp"]
    backends = ["flex"]
    if torch.cuda.get_device_capability(device)[0] >= 9:
        backends.append("triton")
    if _fa4_supported(device):
        backends.append("fa4")
    elif rank == 0:
        print(
            f"[skip] FA4 QSA packed CP parity needs SM90 or SM100-family GPUs, got {torch.cuda.get_device_name(device)}"
        )
    for attn in backends:
        _check_packed_cp_parity(attn, cp_mesh, device)
        torch.cuda.synchronize()
        dist.barrier()
        if rank == 0:
            print(f"[ok] Qwen3.8-Flash-Next packed CP2 {attn} forward/backward matches packed CP1")
    for packing_format in ("neat", "thd"):
        _check_packed_image_cp_parity(mesh, device, thd=packing_format == "thd")
        torch.cuda.synchronize()
        dist.barrier()
        if rank == 0:
            print(f"[ok] Qwen3.8-Flash-Next {packing_format} image row CP2 forward/backward matches packed CP1")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
