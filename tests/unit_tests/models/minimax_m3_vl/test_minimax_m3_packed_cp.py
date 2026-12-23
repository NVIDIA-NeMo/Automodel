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


"""Packed MiniMax M3 VLM stage forward and backward on a real CPU CP group."""

import copy
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.nn.attention import SDPBackend, sdpa_kernel

from nemo_automodel.components.distributed.context_parallel import ContextParallelSharder
from nemo_automodel.components.models.common.packing import configure_packing_for_models
from nemo_automodel.components.models.minimax_m3_vl.model import MiniMaxM3SparseForConditionalGeneration


def _check_attention_error_restores_ring(model, batch, native_sdpa):
    ring_sdpa = F.scaled_dot_product_attention
    assert ring_sdpa is not native_sdpa

    def fail_on_local_attention(q, k, v, *, attn_mask, **kwargs):
        assert F.scaled_dot_product_attention is native_sdpa
        assert q.size(-2) == 8
        assert k.size(-2) == v.size(-2) == 16
        assert attn_mask.shape == (1, 1, 8, 16)
        raise RuntimeError("injected local attention error")

    attention = model.model.layers["0"].self_attn
    with (
        patch.object(attention, "attn_func", fail_on_local_attention),
        pytest.raises(RuntimeError, match="injected local attention error"),
    ):
        model(**batch)
    # Re-enabling the ring creates a fresh wrapper around SDPA.
    assert F.scaled_dot_product_attention.__code__ is ring_sdpa.__code__


def _check_packed_stage(rank, init_file, config, backend):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("cp",))
        torch.manual_seed(576)
        model = MiniMaxM3SparseForConditionalGeneration(config, backend=backend).eval()
        model.initialize_weights(dtype=torch.float32)
        # A first PP stage containing just dense attention; other stages own lm_head.
        del model.model.layers["1"], model.model.layers["2"]
        model.lm_head = None
        reference = copy.deepcopy(model)
        model.cp_mesh = mesh
        configure_packing_for_models([model])
        # The 15 input slots pad to 16. Both documents cross a CP chunk boundary.
        tokens = torch.arange(1, 16).unsqueeze(0)
        documents = torch.tensor([[1] * 6 + [2] * 8 + [0]])
        positions = torch.tensor([list(range(6)) + list(range(8)) + [0]])
        slots = torch.tensor([0, 1, 2, 3, 12, 13, 14, 15] if rank == 0 else [4, 5, 6, 7, 8, 9, 10, 11])
        # Independent reference: run each real document alone through the same stage.
        second = reference(tokens[:, 6:14], position_ids=positions[:, 6:14])
        first = reference(tokens[:, :6], position_ids=positions[:, :6])
        expected = torch.cat((first, second), dim=1)
        # The squared norm of an RMS-normalized output is nearly constant. A
        # different gradient per token and channel exercises the gathered K and V.
        upstream = torch.randn(expected.shape, generator=torch.Generator().manual_seed(576), dtype=expected.dtype)
        expected.backward(upstream)
        expected_local = expected[:, slots.clamp(max=13)].detach()
        native_sdpa = F.scaled_dot_product_attention

        for perturb in (False, True):
            ids = tokens.clone()
            if perturb:
                ids[:, :6] += 50
            batch = dict(
                input_ids=ids,
                position_ids=positions.clone(),
                labels=ids.clone(),
                attention_mask=documents.clone(),
                _packed_seq_ids=documents.clone(),
            )
            sharder = ContextParallelSharder(model, mesh, batch)
            train_ctx, batch = sharder.shard(batch)
            batch.pop("labels")
            with train_ctx(), sdpa_kernel(SDPBackend.MATH):
                if not perturb:
                    _check_attention_error_restores_ring(model, batch, native_sdpa)
                local = model(**batch)
                assert local.shape == (1, len(slots), expected.size(-1))
                real = slots < 14
                match = (slots >= 6) & real if perturb else real
                torch.testing.assert_close(local[:, match], expected_local[:, match])
                if not perturb:
                    local[:, real].backward(upstream[:, slots[real]])
            if not perturb:
                for name in ("q_proj", "k_proj", "v_proj"):
                    actual = getattr(model.model.layers["0"].self_attn, name).weight.grad
                    dist.all_reduce(actual)
                    wanted = getattr(reference.model.layers["0"].self_attn, name).weight.grad
                    # A completely dropped gradient must exceed assert_close's FP32 absolute tolerance.
                    assert wanted.abs().max() > 1e-5, name
                    torch.testing.assert_close(actual, wanted, msg=lambda message: f"{name} weight gradient\n{message}")
    finally:
        dist.destroy_process_group()


def test_packed_dense_cp_stage_preserves_documents_and_gradients(vlm_model, tmp_path):
    # Each rank needs a fresh autograd engine even when earlier tests have run backward.
    mp.spawn(
        _check_packed_stage,
        args=(str(tmp_path / "rendezvous"), vlm_model.config, vlm_model.backend),
        nprocs=2,
        join=True,
    )
