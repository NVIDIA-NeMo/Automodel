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

"""River-1 packed document isolation and context parallel training with NEAT and THD."""

from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.nn import functional as F

from nemo_automodel.components.datasets.utils import neat_packed_collater, packed_sequence_thd_collater
from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder
from nemo_automodel.components.distributed.thd_utils import process_input_for_thd
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.packing import PackingCapabilities
from nemo_automodel.components.models.river1.attention import River1Attention
from nemo_automodel.components.models.river1.backend import River1BackendConfig
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.cp import prepare_cp_inputs
from nemo_automodel.components.models.river1.layers import River1ShortConv
from nemo_automodel.components.models.river1.mhc import tile_mhc_available
from nemo_automodel.components.models.river1.model import River1ForCausalLM
from nemo_automodel.components.models.river1.packing import prepare_inputs
from nemo_automodel.components.training.utils import scale_grads_and_clip_grad_norm

_DEVICES = [
    pytest.param("cpu", marks=pytest.mark.cpu_only),
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@pytest.mark.parametrize("layout", ["neat", "thd", "thd_flat"])
def test_real_collator_model_isolation(
    layout: str, attention: str, device: str, engram_asset: Path, tiny_config: River1Config
) -> None:
    torch.manual_seed(44)
    backend = BackendConfig(attn=attention, linear="torch", experts="torch", dispatcher="torch")
    model = River1ForCausalLM(tiny_config, backend=backend).float().to(device).eval()
    model.model.layers["1"].engram.attach_asset(engram_asset)
    _check_documents(model, layout, device, [3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4])


@pytest.mark.parametrize("layout", ["neat", "thd", "thd_flat"])
@pytest.mark.skipif(not torch.cuda.is_available() or not tile_mhc_available(), reason="requires CUDA and TileKernels")
def test_tile_mhc_varlen_collator_isolation(
    layout: str, varlen_backend: str, engram_asset: Path, tiny_config: River1Config
) -> None:
    torch.manual_seed(104)
    tiny_config.dtype = torch.bfloat16
    tiny_config.num_hidden_layers = 6
    tiny_config.final_layer_global = False
    tiny_config.num_attention_heads = 4
    tiny_config.hidden_size = 512
    tiny_config.global_mla_head_dim = tiny_config.head_dim = 128
    tiny_config.rotary_dim = 64
    tiny_config.sliding_window = 2048
    tiny_config.num_experts_per_token = 2
    backend = River1BackendConfig(
        attn=varlen_backend, linear="torch", experts="torch", dispatcher="torch", mhc="tile_kernels"
    )
    model = River1ForCausalLM(tiny_config, backend=backend).cuda().eval()
    model.model.layers["1"].engram.attach_asset(engram_asset)
    assert all(
        (layer.attn.te_attention is not None) == (varlen_backend == "te") for layer in model.model.layers.values()
    )
    assert all(layer.attn.mhc.use_tile and layer.mlp.mhc.use_tile for layer in model.model.layers.values())
    _check_documents(model, layout, "cuda", [3, 4, 5, 6, 7, 8] * 343, [8, 7, 6, 5, 4] * 413)


def _check_documents(model: River1ForCausalLM, layout: str, device: str, a: list[int], b: list[int]) -> None:
    if layout == "neat":
        start_b = len(a)
        ids = a + b + [0, 0]
        row = dict(input_ids=ids, labels=ids, position_ids=[*range(len(a)), *range(len(b)), 0, 0])
        row["attention_mask"] = [1] * len(a) + [2] * len(b) + [0, 0]
        batch = neat_packed_collater([row], packing=PackingCapabilities("block_causal"))
        assert batch["attention_mask"].shape == (1, 1, len(ids), len(ids))
        kwargs = {"attention_mask": batch["attention_mask"]}
    else:
        start_b = len(a) + 2
        ids = a + [0, 0] + b + [0]
        row = dict(input_ids=ids, labels=ids, position_ids=[*range(len(a) + 2), *range(len(b) + 1)])
        row.update(seq_lens=[len(a), len(b)], seq_lens_padded=[len(a) + 2, len(b) + 1])
        batch = packed_sequence_thd_collater([row])
        if layout == "thd_flat":
            batch = process_input_for_thd(batch)
            kwargs = {k: batch[k] for k in ("cu_seqlens", "cu_seqlens_padded", "padding_mask")}
        else:
            kwargs = {k: batch[k] for k in ("seq_lens", "seq_lens_padded")}
    tokens = batch["input_ids"].to(device)
    kwargs = {key: tensor.to(device) for key, tensor in kwargs.items()}
    # Exercise the structural metadata independently of the collator's position resets.
    positions, docs = prepare_inputs(tokens, **kwargs)
    b_span = slice(start_b, start_b + len(b))
    assert docs[0, len(a) - 1] != docs[0, start_b]
    assert positions[0, b_span].tolist() == list(range(len(b)))
    if layout != "neat":
        assert docs[0, len(a)] != docs[0, len(a) - 1]
    kwargs["position_ids"] = batch["position_ids"].to(device)
    with torch.no_grad():
        solo_a, solo_b = (model(input_ids=torch.tensor([s], device=device)) for s in (a, b))
        changed = tokens.clone()
        changed[..., : len(a)] = 9
        changed_logits = model(input_ids=changed, **kwargs).reshape(1, len(ids), -1)

    embeddings = []

    def capture_embedding(module, args, output):
        output.retain_grad()
        embeddings.append(output)

    handle = model.model.embed_tokens.register_forward_hook(capture_embedding)
    try:
        packed = model(input_ids=tokens, **kwargs).reshape(1, len(ids), -1)
    finally:
        handle.remove()
    for doc, packed_doc, solo in [(a, packed[:, : len(a)], solo_a), (b, packed[:, b_span], solo_b)]:
        if model.model.embed_tokens.weight.dtype == torch.bfloat16:
            # Changing the GEMM row count can change BF16 rounding. Also require exact
            # equality to the document alone with only causal tail padding at the pack width.
            tail = [0] * (len(ids) - len(doc))
            with torch.no_grad():
                padded = model(input_ids=torch.tensor([doc + tail], device=device))
            torch.testing.assert_close(packed_doc, padded[:, : len(doc)], rtol=0, atol=0)
            assert (packed_doc - solo).norm() < torch.finfo(torch.bfloat16).eps * solo.norm()
        else:
            torch.testing.assert_close(packed_doc, solo, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(packed[:, b_span], changed_logits[:, b_span], atol=0, rtol=0)
    packed[:, b_span].square().mean().backward()
    grad = embeddings[0].grad.reshape(1, len(ids), -1)
    assert grad[:, b_span].abs().sum() > 0
    assert torch.count_nonzero(grad[:, :start_b]) == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", ["neat", "thd_rows", "thd_flat"])
def test_documents_keep_global_identity_across_rank_boundary(layout):
    # Document B begins on rank 0 and continues onto rank 1.
    ids = [1, 2, 0, 3, 4, 5, 6]
    labels = ids.copy()
    positions = [0, 1, 2, 0, 1, 2, 3]
    row = dict(input_ids=ids, labels=labels, position_ids=positions)
    if layout == "neat":
        batch = neat_packed_collater(
            [{**row, "attention_mask": [1, 1, 0, 2, 2, 2, 2]}], packing=PackingCapabilities("block_causal")
        )
        # Only the dense mask carries document boundaries.
        del batch["_packed_seq_ids"], batch["position_ids"]
    else:
        batch = packed_sequence_thd_collater([{**row, "seq_lens": [2, 4], "seq_lens_padded": [3, 4]}])
        if layout == "thd_flat":
            batch = process_input_for_thd(batch)
    batch["loss_mask"] = torch.ones_like(batch["input_ids"])
    sharder = prepare_cp_inputs(batch)["cp_sharder"]
    outputs = []
    for rank in range(2):
        mesh = Mock()
        mesh.size.return_value = 2
        mesh.get_local_rank.return_value = rank
        _, output, shard_layout = sharder.shard_batch(mesh, None, batch.copy(), padding_token_id=9)
        assert (shard_layout.original_seq_len, shard_layout.padded_seq_len) == (7, 8)
        assert set(output) == {"input_ids", "labels", "river_doc_ids", "position_ids", "padding_mask", "loss_mask"}
        assert all(item.shape == (1, 4) for item in output.values())
        outputs.append(output)
    full = {k: torch.cat([out[k] for out in outputs], dim=1)[0].tolist() for k in outputs[0]}
    assert full["input_ids"] == [*ids, 9]
    assert full["labels"] == [1, 2, -100, 3, 4, 5, 6, -100]
    assert full["padding_mask"] == [False, False, True, False, False, False, False, True]
    assert full["loss_mask"] == [1, 1, 0, 1, 1, 1, 1, 0]
    assert full["river_doc_ids"][:7] == [0, 0, 1, 2, 2, 2, 2]
    assert full["river_doc_ids"][7] > full["river_doc_ids"][6]
    assert full["position_ids"][3:7] == [0, 1, 2, 3]


@pytest.mark.cpu_only
def test_cumulative_offsets_without_padding_mask_exclude_physical_padding():
    ids = torch.arange(8)
    batch = {
        "input_ids": ids,
        "labels": ids.clone(),
        "loss_mask": torch.ones_like(ids),
        "cu_seqlens": torch.tensor([0, 2, 4]),
        "cu_seqlens_padded": torch.tensor([0, 4, 8]),
    }
    sharder = prepare_cp_inputs(batch)["cp_sharder"]
    outputs = []
    for rank in range(2):
        mesh = Mock()
        mesh.size.return_value = 2
        mesh.get_local_rank.return_value = rank
        _, output, _ = sharder.shard_batch(mesh, None, batch.copy())
        outputs.append(output)
    full = {key: torch.cat([out[key] for out in outputs], dim=1)[0].tolist() for key in outputs[0]}
    assert full["labels"] == [0, 1, -100, -100, 4, 5, -100, -100]
    assert full["loss_mask"] == [1, 1, 0, 0, 1, 1, 0, 0]
    assert full["padding_mask"] == [False, False, True, True, False, False, True, True]
    assert full["river_doc_ids"] == [0, 0, 1, 1, 2, 2, 3, 3]


def _pack(layout: str):
    # B spans both ranks. Only tokens on rank 1 have targets, so gradients on
    # rank 0's B embeddings must cross the CP boundary during backward.
    a = [1, 2, 3]
    b = [9, 7, 6, 8, 4, 2, 5, 8, 6, 9]
    if layout == "neat":
        ids = a + b + [0] * 3
        labels = [-100] * 8 + ids[8:13] + [-100] * 3
        row = dict(input_ids=ids, labels=labels, attention_mask=[1] * 3 + [2] * 10 + [0] * 3)
        row["position_ids"] = [*range(3), *range(10), 0, 0, 0]
        batch = neat_packed_collater([row], packing=PackingCapabilities("block_causal"))
        return batch, slice(3, 13), {"attention_mask": batch["attention_mask"]}
    ids = a + [0] + b + [0, 0]
    row = dict(input_ids=ids, labels=[-100] * 8 + ids[8:14] + [-100, -100], position_ids=[*range(4), *range(12)])
    row.update(seq_lens=[3, 10], seq_lens_padded=[4, 12])
    batch = packed_sequence_thd_collater([row])
    return batch, slice(4, 14), {"seq_lens": batch["seq_lens"], "seq_lens_padded": batch["seq_lens_padded"]}


def _check_window_boundary(attention: River1Attention, rank: int) -> None:
    """Use the first query on rank 1 to probe token visibility on rank 0."""
    length = 8
    window = attention.config.sliding_window
    # Disable the separate convolution path so only attention carries token-to-token gradients.
    with torch.no_grad():
        for module in attention.modules():
            if isinstance(module, River1ShortConv):
                for tap in module.weight[1:]:
                    tap.zero_()
    torch.manual_seed(801 + rank)
    x = torch.randn(1, length, attention.config.hidden_size, requires_grad=True)
    positions = torch.arange(2 * length).unsqueeze(0)
    docs = torch.zeros_like(positions)
    y = attention(x, positions, docs)
    objective = y[:, 0].square().sum() * int(rank == 1)
    (grad,) = torch.autograd.grad(objective, x)
    if rank == 0:
        inside = grad[:, length - window + 1].abs().max()
        outside = grad[:, length - window].abs().max()
        assert inside > 0
        if attention.is_global:
            assert outside > 0
        else:
            assert outside == 0


def _run_packed_cp(rank: int, rendezvous: str, asset: str, config: River1Config, attention: str, layout: str) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(133)
    backend = BackendConfig(attn=attention, linear="torch", experts="torch", dispatcher="torch")
    # Build the CP1 oracle before initializing distributed so its Engram is a
    # normal complete embedding, independent of the row-owner transport.
    ref = River1ForCausalLM(config, backend=backend).float()
    ref.model.layers["1"].engram.attach_asset(asset)
    with torch.no_grad():
        for module in ref.modules():
            if isinstance(module, River1ShortConv):
                # The default lagged taps are zero. Make missing halos observable.
                for lag, tap in enumerate(module.weight[1:], start=1):
                    tap.fill_(0.25 / lag)

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90))
    try:
        mesh = DeviceMesh.from_group(dist.group.WORLD, device_type="cpu", mesh_dim_names=("cp",))
        model = River1ForCausalLM(config, backend=backend).float()
        model.set_cp_mesh(mesh)
        engram = model.model.layers["1"].engram
        engram.attach_asset(asset)
        owner = engram.bind_owner_mesh(mesh)
        start, end = engram.table.global_row_start, engram.table.global_row_end
        with torch.no_grad():
            for name, param in model.named_parameters():
                source = ref.get_parameter(name)
                if param is owner:
                    param.to_local().copy_(source[start:end])
                else:
                    param.copy_(source)
            for name, buf in model.named_buffers():
                buf.copy_(ref.get_buffer(name))

        batch, b_span, ref_kwargs = _pack(layout)
        full_ids = batch["input_ids"]
        full_labels = batch["labels"]
        full_positions = batch["position_ids"]
        split = ContextParallelSharder(model, mesh, batch, padding_token_id=0)
        _, local = split.shard(batch.copy())
        local_labels = local.pop("labels")
        width = local_labels.size(1)
        local_slice = slice(rank * width, (rank + 1) * width)
        reference_activations = []
        local_activations = []

        def capture(outputs):
            def hook(module: nn.Module, args: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                """Retain embedding gradients on output of shape [batch, sequence, hidden]."""
                output.retain_grad()
                outputs.append(output)

            return hook

        ref_handle = ref.model.embed_tokens.register_forward_hook(capture(reference_activations))
        local_handle = model.model.embed_tokens.register_forward_hook(capture(local_activations))
        full = ref(input_ids=full_ids, position_ids=full_positions, **ref_kwargs)
        logits = model(**local)
        ref_handle.remove()
        local_handle.remove()

        valid = (full_ids != 0)[:, local_slice]
        torch.testing.assert_close(logits[valid], full[:, local_slice][valid], rtol=3e-5, atol=3e-6)
        with torch.no_grad():
            solo = ref(input_ids=full_ids[:, b_span])
            torch.testing.assert_close(full[:, b_span], solo, rtol=3e-5, atol=3e-6)
            changed = local.copy()
            changed["input_ids"] = local["input_ids"].clone()
            if rank == 0:
                changed["input_ids"][:, :3] = 10
            output = model(**changed)
            columns = torch.arange(rank * width, (rank + 1) * width)
            b_local = (columns >= b_span.start) & (columns < b_span.stop)
            torch.testing.assert_close(output[:, b_local], logits[:, b_local], atol=0, rtol=0)

        count = (full_labels != -100).sum()
        loss_ref = F.cross_entropy(full.flatten(0, 1), full_labels.flatten(), reduction="sum") / count
        loss_part = F.cross_entropy(logits.flatten(0, 1), local_labels.flatten(), reduction="sum") / count
        loss = loss_part.detach().clone()
        dist.all_reduce(loss)
        torch.testing.assert_close(loss, loss_ref)
        loss_ref.backward()
        # Native CP averages its replicated parameter gradients. With a global
        # label denominator each local partial loss is scaled by the group size.
        (loss_part * mesh.size()).backward()
        embedding_grad = local_activations[0].grad / mesh.size()
        torch.testing.assert_close(embedding_grad, reference_activations[0].grad[:, local_slice], rtol=3e-4, atol=2e-5)
        if rank == 0:
            assert embedding_grad[:, :3].count_nonzero() == 0
            assert embedding_grad[:, b_span.start :].count_nonzero() > 0
        for name, param in model.named_parameters():
            expected = ref.get_parameter(name).grad
            assert param.grad is not None and expected is not None, name
            if isinstance(param, DTensor):
                grad = param.grad.to_local()
                expected = expected[start:end]
            else:
                grad = param.grad
                dist.all_reduce(grad)
                grad.div_(mesh.size())
            torch.testing.assert_close(grad, expected, rtol=3e-4, atol=2e-5, msg=lambda m: f"{name}: {m}")

        owner_before = owner.to_local().detach().clone()
        expert = model.model.layers["1"].moe.experts.down_projs
        expert_before = expert.detach().clone()
        threshold = 0.05
        ref_norm = torch.nn.utils.clip_grad_norm_(ref.parameters(), threshold)
        norm = scale_grads_and_clip_grad_norm(threshold, [model], device_mesh=mesh)
        torch.testing.assert_close(torch.as_tensor(norm).float(), ref_norm.float(), rtol=3e-5, atol=1e-6)
        assert ref_norm > threshold
        for m in (ref, model):
            torch.optim.AdamW(m.parameters(), lr=0.01, eps=1e-3, foreach=False).step()
        for name, param in model.named_parameters():
            expected = ref.get_parameter(name)
            actual = param
            if isinstance(param, DTensor):
                actual, expected = param.to_local(), expected[start:end]
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-6, msg=lambda m: f"{name}: {m}")
        assert (owner.to_local() != owner_before).any()
        assert (expert != expert_before).any()
        for layer in model.model.layers.values():
            _check_window_boundary(layer.attn, rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize("layout", ["neat", "thd"])
@pytest.mark.parametrize("attention", ["eager", "sdpa"])
def test_packed_cp_training_matches_cp1(
    tiny_config: River1Config, tmp_path: Path, engram_asset: Path, layout: str, attention: str
) -> None:
    tiny_config.num_experts_per_token = 2
    tiny_config.global_ssmax_clipped = False
    mp.spawn(
        _run_packed_cp,
        args=(f"file://{tmp_path / 'init'}", str(engram_asset), tiny_config, attention, layout),
        nprocs=2,
        join=True,
    )
