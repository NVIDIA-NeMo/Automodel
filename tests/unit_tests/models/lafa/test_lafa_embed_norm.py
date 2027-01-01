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
#
# Provenance: the behaviour under test (capture the row norms once, restore them after each optimizer step) is that of
# _capture_embed_norms and _post_step_project, src/lafa/flow_model.py lines 419-455 of large-flow-lms
# (https://github.com/lafa-gh/large-flow-lms) at commit 40885e933dd2798e4589e57a8cf1883839c76f0f,
# Apache License 2.0. The original code is not imported; the expected values are restated as row norms.

"""Embedding-norm projection on a plain embedding and under real FSDP2 sharding (2 gloo ranks on CPU)."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor, init_device_mesh

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.embed_norm import capture_embedding_row_norms, project_embedding_rows
from nemo_automodel.components.models.lafa.model import LafaForCausalLM

pytestmark = pytest.mark.cpu_only

BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope="torch", rope_fusion=False)
# An odd vocabulary, so two ranks hold unequal row counts (33 and 32).
VOCAB = 65
HIDDEN = 32
BACKBONE = {
    "model_type": "qwen2",
    "hidden_size": HIDDEN,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": VOCAB,
    "max_position_embeddings": 64,
}
WORLD_SIZE = 2
STEPS = 10
TOLERANCE = 1e-5


def _model(dtype: torch.dtype = torch.float32) -> LafaForCausalLM:
    torch.manual_seed(0)
    config = LafaConfig(backbone_config=BACKBONE, flow_config={"bd_size": 4, "freeze_embed": False}, dtype=dtype)
    return LafaForCausalLM(config, BACKEND)


def _row_norms(model: LafaForCausalLM) -> torch.Tensor:
    """Row norms, shape [vocab], of the embedding (gathered if it is a DTensor)."""
    weight = model.get_input_embeddings().weight.detach()
    full = weight.full_tensor() if isinstance(weight, DTensor) else weight
    return full.float().norm(dim=-1)


def _drift(model: LafaForCausalLM, generator: torch.Generator) -> None:
    """Move every embedding row by a random amount, as an optimizer step would; a plain Tensor embedding."""
    weight = model.get_input_embeddings().weight
    with torch.no_grad():
        weight.add_(torch.randn(weight.shape, generator=generator, dtype=weight.dtype) * 0.5)


def test_capture_stores_row_norms_once():
    model = _model()
    expected = _row_norms(model)
    assert not model.embed_init_norm.any(), "a fresh model holds no norms"

    assert capture_embedding_row_norms(model) is True
    torch.testing.assert_close(model.embed_init_norm[:, 0], expected, atol=TOLERANCE, rtol=0.0)

    _drift(model, torch.Generator().manual_seed(1))
    assert capture_embedding_row_norms(model) is False, "norms already captured: a resumed run keeps its own"
    torch.testing.assert_close(model.embed_init_norm[:, 0], expected, atol=TOLERANCE, rtol=0.0)


def test_capture_keeps_a_checkpoints_buffer():
    model = _model()
    sentinel = torch.full((VOCAB, 1), 7.0)
    model.embed_init_norm.copy_(sentinel)

    assert capture_embedding_row_norms(model) is False
    torch.testing.assert_close(model.embed_init_norm, sentinel)


def test_projection_restores_the_captured_norms():
    model = _model()
    captured = _row_norms(model)
    capture_embedding_row_norms(model)
    _drift(model, torch.Generator().manual_seed(2))
    assert (_row_norms(model) - captured).abs().max() > 0.1, "the drift must move the norms, or the test is vacuous"

    project_embedding_rows(model)

    torch.testing.assert_close(_row_norms(model), captured, atol=TOLERANCE, rtol=0.0)


def test_projection_keeps_directions_and_zero_rows_finite():
    model = _model()
    with torch.no_grad():
        model.get_input_embeddings().weight[3].zero_()
    capture_embedding_row_norms(model)
    before = model.get_input_embeddings().weight.detach().clone()
    _drift(model, torch.Generator().manual_seed(3))
    drifted = model.get_input_embeddings().weight.detach().clone()

    project_embedding_rows(model)

    after = model.get_input_embeddings().weight.detach()
    assert torch.isfinite(after).all()
    cosine = torch.nn.functional.cosine_similarity(after, drifted, dim=-1)
    assert (cosine[torch.arange(VOCAB) != 3] > 1 - 1e-5).all(), "projection rescales a row, it does not rotate it"
    assert after[3].abs().max() == 0.0, "a row captured at norm 0 is projected to 0"
    assert not torch.equal(after, before)


def test_projection_in_bfloat16_matches_to_bfloat16_precision():
    model = _model(torch.bfloat16)
    captured = _row_norms(model)
    capture_embedding_row_norms(model)
    _drift(model, torch.Generator().manual_seed(4))

    project_embedding_rows(model)

    torch.testing.assert_close(_row_norms(model), captured, atol=0.0, rtol=2e-2)


def test_a_frozen_embedding_is_left_alone():
    model = _model()
    capture_embedding_row_norms(model)
    _drift(model, torch.Generator().manual_seed(5))
    model.get_input_embeddings().weight.requires_grad_(False)
    before = model.get_input_embeddings().weight.detach().clone()

    project_embedding_rows(model)

    assert torch.equal(model.get_input_embeddings().weight.detach(), before)


def test_buffer_rows_must_match_the_embedding():
    model = _model()
    model.register_buffer("_embed_init_norm", torch.zeros(VOCAB + 1, 1), persistent=True)

    with pytest.raises(ValueError, match="norm buffer has shape"):
        capture_embedding_row_norms(model)
    with pytest.raises(ValueError, match="norm buffer has shape"):
        project_embedding_rows(model)


def _gathered_drift_step(model: LafaForCausalLM, optimizer: torch.optim.Optimizer, generator: torch.Generator) -> None:
    """One AdamW step on the sharded embedding with the same full-size random gradient on every rank."""
    weight = model.get_input_embeddings().weight
    full_gradient = torch.randn(weight.shape, generator=generator) * 5.0
    weight.grad = distribute_tensor(full_gradient, weight.device_mesh, weight.placements)
    optimizer.step()
    optimizer.zero_grad()


def _run_mesh(mesh_shape: tuple[int, ...], placements: tuple, rows_per_rank: list[int]) -> None:
    """Capture, then train the embedding 10 steps with and without projection, on one FSDP2 mesh."""
    label = f"mesh {mesh_shape}"
    names = ("dp_shard",) if len(mesh_shape) == 1 else ("dp_replicate", "dp_shard")
    mesh = init_device_mesh("cpu", mesh_shape, mesh_dim_names=names)
    projected, free = _model(), _model()
    reference = _row_norms(projected)
    for model in (projected, free):
        fully_shard(model, mesh=mesh)

    weight = projected.get_input_embeddings().weight
    assert tuple(weight.placements) == placements, f"{label}: {weight.placements}"
    assert sorted(_gather_local_rows(weight.to_local().size(0))) == rows_per_rank, label

    assert capture_embedding_row_norms(projected) is True
    torch.testing.assert_close(projected.embed_init_norm[:, 0], reference, atol=TOLERANCE, rtol=0.0, msg=label)
    assert capture_embedding_row_norms(projected) is False

    optimizers = [torch.optim.AdamW(m.get_input_embeddings().parameters(), lr=0.5) for m in (projected, free)]
    generators = [torch.Generator().manual_seed(9) for _ in range(2)]
    for step in range(STEPS):
        _gathered_drift_step(projected, optimizers[0], generators[0])
        project_embedding_rows(projected)
        _gathered_drift_step(free, optimizers[1], generators[1])
        gap = (_row_norms(projected) - reference).abs().max()
        assert gap < TOLERANCE, f"{label}, step {step}: projected norms off by {gap}"
    assert (_row_norms(free) - reference).abs().max() > 0.05, f"{label}: unprojected norms must drift"
    # Replicas of the buffer agree: every rank holds the same assembled vector.
    buffers = [torch.zeros_like(projected.embed_init_norm) for _ in range(WORLD_SIZE)]
    dist.all_gather(buffers, projected.embed_init_norm.contiguous())
    assert torch.equal(buffers[0], buffers[1]), label


def _gather_local_rows(local_rows: int) -> list[int]:
    """Each rank's local row count, in rank order."""
    gathered = [torch.zeros(1, dtype=torch.long) for _ in range(WORLD_SIZE)]
    dist.all_gather(gathered, torch.tensor([local_rows]))
    return [int(count) for count in gathered]


def _assert_hidden_shard_is_rejected() -> None:
    mesh = init_device_mesh("cpu", (WORLD_SIZE,), mesh_dim_names=("tp",))
    model = _model()
    embedding = model.get_input_embeddings()
    embedding.weight = torch.nn.Parameter(distribute_tensor(embedding.weight.detach(), mesh, [Shard(1)]))

    with pytest.raises(ValueError, match="Shard\\(0\\)"):
        capture_embedding_row_norms(model)
    with pytest.raises(ValueError, match="Shard\\(0\\)"):
        project_embedding_rows(model)


def _worker(rank: int, init_file: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD_SIZE)
    torch.set_num_threads(1)
    try:
        _run_mesh((2,), (Shard(0),), [32, 33])
        # (2, 1): two replicas of one shard. Reducing over the replicate group would double every norm.
        _run_mesh((2, 1), (Replicate(), Shard(0)), [VOCAB, VOCAB])
        # (1, 2): one replica of two shards. A wrong row offset would misplace the second rank's norms.
        _run_mesh((1, 2), (Replicate(), Shard(0)), [32, 33])
        _assert_hidden_shard_is_rejected()
    finally:
        dist.destroy_process_group()


def test_projection_under_fsdp2_on_two_ranks(tmp_path: Path):
    """FSDP2 over 2 ranks, plain and HSDP: capture assembles the norms and projection pins every row, uneven shards."""
    mp.spawn(_worker, args=(str(tmp_path / "init"),), nprocs=WORLD_SIZE, join=True)
