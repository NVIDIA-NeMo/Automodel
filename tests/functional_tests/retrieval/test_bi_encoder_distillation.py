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

"""Real-CUDA functional coverage for cached-teacher bi-encoder distillation."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from collections import deque
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from nemo_automodel.components.loss.embedding_distill import EmbeddingDistillLoss, EmbeddingMSELoss
from nemo_automodel.components.loss.infonce import InfoNCEDistillLoss, InfoNCELoss
from nemo_automodel.recipes.retrieval.distill_bi_encoder import EmbeddingDistillRecipe

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


class _TinyStudent(nn.Module):
    """Embedding student with native and teacher-space representations."""

    def __init__(self, vocab_size: int, hidden_size: int, teacher_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.projection = nn.Linear(hidden_size, teacher_size)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Pool token embeddings from tensors shaped ``[batch, sequence]``."""
        hidden = self.embedding(batch["input_ids"])
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return F.normalize(pooled, dim=-1), self.projection(pooled), {}


def test_cached_teacher_distillation_updates_backbone_and_projection() -> None:
    """Run four production loss branches, backward, clipping, and AdamW on CUDA."""
    torch.manual_seed(11)
    device = torch.device("cuda")
    student = _TinyStudent(vocab_size=48, hidden_size=8, teacher_size=6).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-2)

    recipe = EmbeddingDistillRecipe.__new__(EmbeddingDistillRecipe)
    recipe.loss_weights = {"distill": 1.0, "mse": 0.5, "score": 0.0, "intermediate": 0.0, "nce": 0.2, "nce_kd": 0.2}
    recipe.distill_loss = EmbeddingDistillLoss()
    recipe.mse_loss = EmbeddingMSELoss()
    recipe.infonce_loss = InfoNCELoss(cross_device_negatives=False)
    recipe.infonce_distill_loss = InfoNCEDistillLoss(cross_device_negatives=False)
    recipe.use_cached_teacher = True
    recipe.model_parts = [student]
    recipe.optimizer = [optimizer]
    recipe.lr_scheduler = None
    recipe.checkpointer = SimpleNamespace(maybe_wait_for_staging=lambda: None)
    recipe.dist_env = SimpleNamespace(device=device)
    recipe.distributed_config = SimpleNamespace(defer_fsdp_grad_sync=True)
    recipe.device_mesh = None
    recipe.moe_mesh = None
    recipe.pp_enabled = False
    recipe.step_scheduler = SimpleNamespace(step=0, epoch=0)
    recipe.loss_average_window = deque(maxlen=8)
    recipe.timestamp = time.perf_counter()
    recipe._get_dp_group_size = lambda include_cp=False: 1

    batch_size, num_negatives, sequence_length = 2, 2, 4
    batch = {
        "q_input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]),
        "q_attention_mask": torch.ones(batch_size, sequence_length, dtype=torch.long),
        "d_input_ids": torch.tensor([[9, 10, 11, 12], [13, 14, 15, 16]]),
        "d_attention_mask": torch.ones(batch_size, sequence_length, dtype=torch.long),
        "n_input_ids": torch.tensor([[[17, 18, 19, 20], [21, 22, 23, 24]], [[25, 26, 27, 28], [29, 30, 31, 32]]]),
        "n_attention_mask": torch.ones(batch_size, num_negatives, sequence_length, dtype=torch.long),
        "n_mask": torch.tensor([[1, 1], [1, 0]], dtype=torch.long),
        "t_q_pool": torch.randn(batch_size, 6),
        "t_d_pool": torch.randn(batch_size, 6),
        "t_n_pool": torch.randn(batch_size, num_negatives, 6),
    }
    before_backbone = student.embedding.weight.detach().clone()
    before_projection = student.projection.weight.detach().clone()

    metrics = recipe._run_train_optim_step([batch], max_grad_norm=1.0)

    for key in ("loss", "loss_distill", "loss_mse", "loss_nce", "loss_nce_distill"):
        assert torch.isfinite(torch.tensor(metrics.metrics[key]))
    assert metrics.metrics["loss"] > 0
    assert torch.isfinite(torch.as_tensor(metrics.metrics["grad_norm"]))
    assert not torch.equal(student.embedding.weight, before_backbone)
    assert not torch.equal(student.projection.weight, before_projection)


def _full_param(param: torch.Tensor) -> torch.Tensor:
    return param.full_tensor() if isinstance(param, DTensor) else param


def _run_fsdp2_ragged_negatives_worker(backend: str, device_type: str) -> None:
    """Run one 2-rank FSDP2 distillation step where ranks have different hard-negative counts."""
    local_rank = int(os.environ["LOCAL_RANK"])
    if device_type == "cuda":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    dist.init_process_group(backend, timeout=timedelta(seconds=45))
    try:
        rank = dist.get_rank()
        torch.manual_seed(11)
        student = _TinyStudent(vocab_size=48, hidden_size=8, teacher_size=6).to(device)
        mesh = init_device_mesh(
            device_type,
            (1, 2, 1, 1),
            mesh_dim_names=("dp_replicate", "dp_shard", "cp", "tp"),
        )
        mesh[("dp_replicate", "dp_shard")]._flatten("dp")
        mesh[("dp_replicate", "dp_shard", "cp")]._flatten("dp_cp")
        fully_shard(student.embedding, mesh=mesh["dp_shard"], reshard_after_forward=True)
        assert isinstance(student.embedding.weight, DTensor)
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-2, foreach=False)

        recipe = EmbeddingDistillRecipe.__new__(EmbeddingDistillRecipe)
        recipe.loss_weights = {
            "distill": 1.0,
            "mse": 0.5,
            "score": 0.0,
            "intermediate": 0.0,
            "nce": 0.2,
            "nce_kd": 0.2,
        }
        recipe.distill_loss = EmbeddingDistillLoss()
        recipe.mse_loss = EmbeddingMSELoss()
        recipe.infonce_loss = InfoNCELoss(cross_device_negatives=True)
        recipe.infonce_distill_loss = InfoNCEDistillLoss(cross_device_negatives=True)
        recipe.use_cached_teacher = True
        recipe.model_parts = [student]
        recipe.optimizer = [optimizer]
        recipe.lr_scheduler = None
        recipe.checkpointer = SimpleNamespace(maybe_wait_for_staging=lambda: None)
        recipe.dist_env = SimpleNamespace(device=device)
        recipe.distributed_config = SimpleNamespace(defer_fsdp_grad_sync=True)
        recipe.device_mesh = mesh
        recipe.moe_mesh = None
        recipe.pp_enabled = False
        recipe.step_scheduler = SimpleNamespace(step=0, epoch=0)
        recipe.loss_average_window = deque(maxlen=8)
        recipe.timestamp = time.perf_counter()

        # Rank 0 has K=1 hard negatives per query; rank 1 has K=3 (with ragged masking).
        batch_size, sequence_length = 2, 4
        num_negatives = 1 if rank == 0 else 3
        n_mask = (
            torch.tensor([[1], [1]], dtype=torch.long)
            if rank == 0
            else torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.long)
        )
        generator = torch.Generator().manual_seed(100 + rank)
        batch = {
            "q_input_ids": torch.randint(1, 48, (batch_size, sequence_length), generator=generator),
            "q_attention_mask": torch.ones(batch_size, sequence_length, dtype=torch.long),
            "d_input_ids": torch.randint(1, 48, (batch_size, sequence_length), generator=generator),
            "d_attention_mask": torch.ones(batch_size, sequence_length, dtype=torch.long),
            "n_input_ids": torch.randint(1, 48, (batch_size, num_negatives, sequence_length), generator=generator),
            "n_attention_mask": torch.ones(batch_size, num_negatives, sequence_length, dtype=torch.long),
            "n_mask": n_mask,
            "t_q_pool": torch.randn(batch_size, 6, generator=generator),
            "t_d_pool": torch.randn(batch_size, 6, generator=generator),
            "t_n_pool": torch.randn(batch_size, num_negatives, 6, generator=generator),
        }

        before_backbone = _full_param(student.embedding.weight).detach().clone()
        before_projection = student.projection.weight.detach().clone()

        metrics = recipe._run_train_optim_step([batch], max_grad_norm=1.0)

        for key in ("loss", "loss_distill", "loss_mse", "loss_nce", "loss_nce_distill"):
            assert torch.isfinite(torch.tensor(metrics.metrics[key])), f"rank {rank}: non-finite {key}"
        assert metrics.metrics["loss"] > 0
        assert torch.isfinite(torch.as_tensor(metrics.metrics["grad_norm"]))

        after_backbone = _full_param(student.embedding.weight).detach().clone()
        after_projection = student.projection.weight.detach().clone()
        assert not torch.equal(after_backbone, before_backbone)
        assert not torch.equal(after_projection, before_projection)

        # Projection parameters stay replicated and synchronized across DP ranks.
        peer_projection = after_projection.clone()
        dist.broadcast(peer_projection, src=0)
        torch.testing.assert_close(after_projection, peer_projection)

        # Verify invalid batches fail on every rank before either calls the student model.
        forward_calls = 0

        def _count_forward(_module: nn.Module, _inputs: tuple) -> None:
            nonlocal forward_calls
            forward_calls += 1

        hook = student.register_forward_pre_hook(_count_forward)
        try:
            # If one GPU's entire batch has zero hard negatives (as BiEncoderDistillCollator
            # emits when max_negs == 0), training must raise ValueError on every rank before
            # entering student_model(n_batch) instead of stalling FSDP2.
            zero_neg_batch = {
                **batch,
                "n_input_ids": (
                    torch.zeros((batch_size, 0, 0), dtype=torch.long) if rank == 1 else batch["n_input_ids"]
                ),
                "n_attention_mask": (
                    torch.zeros((batch_size, 0, 0), dtype=torch.long) if rank == 1 else batch["n_attention_mask"]
                ),
                "n_mask": torch.zeros((batch_size, 0), dtype=torch.long) if rank == 1 else batch["n_mask"],
                "t_n_pool": torch.zeros((batch_size, 0, 6)) if rank == 1 else batch["t_n_pool"],
            }
            with pytest.raises(ValueError, match="at least one unmasked hard negative"):
                recipe._run_train_optim_step([zero_neg_batch], max_grad_norm=1.0)

            # An individual query with zero unmasked hard negatives must also fail before forward.
            empty_query_batch = {
                **batch,
                "n_mask": torch.tensor([[1, 1, 0], [0, 0, 0]], dtype=torch.long) if rank == 1 else batch["n_mask"],
            }
            with pytest.raises(ValueError, match="at least one unmasked hard negative"):
                recipe._run_train_optim_step([empty_query_batch], max_grad_norm=1.0)

            # A malformed n_mask shape [B, K, 1] on one rank must raise the same shape error
            # on both ranks before either calls the student model.
            invalid_mask_shape_batch = {
                **batch,
                "n_mask": batch["n_mask"].unsqueeze(-1) if rank == 1 else batch["n_mask"],
            }
            with pytest.raises(ValueError, match=r"n_mask to have shape \[B, K\]"):
                recipe._run_train_optim_step([invalid_mask_shape_batch], max_grad_norm=1.0)
        finally:
            hook.remove()

        assert forward_calls == 0, f"rank {rank}: student forward was called {forward_calls} time(s) on invalid batches"
        assert torch.equal(_full_param(student.embedding.weight).detach(), after_backbone)
        assert torch.equal(student.projection.weight.detach(), after_projection)

        dist.barrier()
        if rank == 0:
            print("BI_ENCODER_DISTILL_FSDP2_PASS", flush=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_fsdp2_cached_teacher_distillation_with_ragged_hard_negatives() -> None:
    """Two FSDP2 ranks with different hard-negative counts complete a training step."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--master_addr=127.0.0.1",
        f"--master_port={port}",
        "--nproc_per_node=2",
        str(Path(__file__).resolve()),
        "--worker",
    ]
    completed = subprocess.run(
        command,
        env=os.environ.copy(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=240,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout
    assert "BI_ENCODER_DISTILL_FSDP2_PASS" in completed.stdout


if __name__ == "__main__" and "--worker" in sys.argv:
    _backend = "gloo" if "--gloo" in sys.argv else "nccl"
    _device_type = "cpu" if "--cpu" in sys.argv else "cuda"
    _run_fsdp2_ragged_negatives_worker(_backend, _device_type)
