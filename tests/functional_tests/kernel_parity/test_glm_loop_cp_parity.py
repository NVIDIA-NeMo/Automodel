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

"""GLM-5.4's 2048 selected first-cycle keys and 128 second-cycle keys under real cuDNN CP."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.glm_loop.config import GlmLoopTextConfig
from nemo_automodel.components.models.glm_loop.layers import GlmLoopMLA
from nemo_automodel.components.models.glm_moe_dsa.cp import QueryLayout, gather_order, layout_indices_for_rank
from nemo_automodel.components.models.glm_moe_dsa.optimized_kernels import (
    is_cudnn_dsa_available,
    prepare_cudnn_dsa_packed_metadata,
)

_REAL = (2112, 136)
_STORAGE = (2116, 148)


def _run(
    attn: GlmLoopMLA,
    x0: torch.Tensor,
    x1: torch.Tensor,
    dy: torch.Tensor,
    freq: torch.Tensor,
    cu: torch.Tensor,
    padded: torch.Tensor,
    rows: torch.Tensor,
    layout: QueryLayout | None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
    """Execute the first and second cycles on matching logical inputs.

    Args:
        attn: One physical cuDNN block attention module, reused by both cycles.
        x0: First-cycle inputs [global_tokens, hidden].
        x1: Second-cycle inputs [global_tokens, hidden].
        dy: Output cotangent [global_tokens, hidden].
        freq: Complex rotary table [global_tokens, rope_pairs].
        cu: Real-token cumulative lengths [documents + 1].
        padded: Physical-storage boundaries [documents + 1].
        rows: Query coordinates [local_tokens] in global padded-storage order.
        layout: None for CP1, or the active CP2 sharding scheme.

    Returns:
        Second-cycle output [local_tokens, hidden], selections [local_tokens, 1, 2048],
        VJPs for both local inputs, the global first-cycle bank and the shared KV projection.
    """
    a, b = [x[rows].detach().requires_grad_() for x in (x0, x1)]
    metadata = prepare_cudnn_dsa_packed_metadata(cu, x0.size(0), query_indices=rows.int(), cu_seqlens_padded=padded)
    packed = dict(
        cu_seqlens=cu,
        cu_seqlens_padded=padded,
        glm_dsa_cp_query_indices=rows.int(),
        _cudnn_dsa_packed_metadata=metadata,
    )
    if layout is not None:
        packed.update(
            _glm_dsa_cp_group=dist.group.WORLD, _glm_dsa_cp_gather_order=gather_order(layout, 2, x0.size(0), x0.device)
        )
    y0, ids, kv = attn(a, freq[rows], save_kv=True, **packed)
    y1, carry, _ = attn(b + y0, freq[rows], loop_prefix_kv=kv, prev_topk_indices=ids, **packed)
    assert carry is ids
    grads = torch.autograd.grad(y1, (a, b, kv, attn.kv_b_proj.weight), dy[rows])
    return y1.detach(), ids.detach(), grads


def _relative(got: torch.Tensor, want: torch.Tensor) -> float:
    """Relative L2 error of on-device tensors.

    Args:
        got: Observed values of arbitrary shape.
        want: Reference in the same layout.

    Returns:
        Normalized error, including zero-reference protection.
    """
    return ((got.float() - want.float()).norm() / want.float().norm().clamp_min(1e-9)).item()


def _worker(rank: int, rendezvous: str) -> None:
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        device_id=dev,
        timeout=timedelta(seconds=180),
    )
    try:
        torch.manual_seed(1984)
        config = GlmLoopTextConfig(
            num_hidden_layers=1,
            loop_layers=1,
            loop_prelude_layers=0,
            loop_coda_layers=0,
            hidden_size=512,
            q_lora_rank=256,
            num_attention_heads=8,
            num_key_value_heads=8,
            kv_lora_rank=512,
            qk_nope_head_dim=192,
            qk_rope_head_dim=64,
            qk_head_dim=256,
            v_head_dim=256,
            index_n_heads=32,
            index_head_dim=128,
            index_topk=2048,
            dtype="bfloat16",
            rope_parameters={"mrope_section": [8, 12, 12]},
        )
        attn = GlmLoopMLA(
            config,
            BackendConfig(attn="cudnn", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch"),
        ).to(dev)
        total = sum(_STORAGE)
        a, b, dy = [torch.randn(total, 512).to(device=dev, dtype=torch.bfloat16) for _ in range(3)]
        pos = torch.cat([torch.arange(n, device=dev) for n in _STORAGE])
        angle = pos[:, None].float() * 8_000_000 ** (-torch.arange(0, 64, 2, device=dev).float() / 64)
        freq = torch.polar(torch.ones_like(angle), angle)
        all_rows = torch.arange(total, device=dev)
        real = (all_rows < _REAL[0]) | ((all_rows >= _STORAGE[0]) & (all_rows < _STORAGE[0] + _REAL[1]))
        cu = torch.tensor([0, _REAL[0], sum(_REAL)], dtype=torch.int32, device=dev)
        padded = torch.tensor([0, _STORAGE[0], total], dtype=torch.int32, device=dev)
        full, selection, ref = _run(attn, a, b, dy, freq, cu, padded, all_rows, None)
        assert (selection[~real] == -1).all() and (full[~real] == 0).all()
        assert (ref[2][~real] == 0).all() and ref[2][real].abs().max() > 0
        # CP1 document runs have no neighbors or inter-document padding. Compare every real
        # query, every selected key, and the gradient of both cycle inputs and the cached bank.
        for doc, n in enumerate(_REAL):
            off = (0, _STORAGE[0])[doc]
            sl = slice(off, off + n)
            bounds = torch.tensor([0, n], device=dev, dtype=torch.int32)
            isolated, ids, grads = _run(attn, a[sl], b[sl], dy[sl], freq[sl], bounds, bounds, all_rows[:n], None)
            valid_ids = torch.where(ids < 0, -1, ids + off)
            assert (selection[sl] == valid_ids).all()
            assert _relative(full[sl], isolated) < 0.01
            for g, r in zip(grads[:3], ref[:3], strict=True):
                assert _relative(g, r[sl]) < 0.02
        print(
            f"CP1 rank={rank} independent_documents=2 padded_rows={(~real).sum().item()} sparse_queries=64", flush=True
        )
        for layout in ("contiguous", "head_tail"):
            rows = layout_indices_for_rank(layout, rank, 2, total, dev)
            actual, picks, grads = _run(attn, a, b, dy, freq, cu, padded, rows, layout)
            # Both ranks contribute adjoints to the shared parameter and to remote bank rows.
            bank_grad, weight_grad = grads[2].float(), grads[3].float()
            dist.all_reduce(bank_grad)
            dist.all_reduce(weight_grad)
            scores = [
                _relative(actual, full[rows]),
                _relative(grads[0], ref[0][rows]),
                _relative(grads[1], ref[1][rows]),
                _relative(bank_grad, ref[2]),
                _relative(weight_grad, ref[3]),
            ]
            different = (picks != selection[rows]).any(-1).sum().item()
            print(
                f"CP2 rank={rank} layout={layout} local_global_rows=[{rows[0].item()},{rows[-1].item()}] "
                f"selected_key_set_mismatch_rows={different} rel_l2(out,dx0,dx1,dprefix,dwkv)={scores}",
                flush=True,
            )
            ok = torch.tensor(int(different == 0 and all(s < 0.02 for s in scores)), device=dev)
            dist.all_reduce(ok, op=dist.ReduceOp.MIN)
            assert ok.item()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 2
    or not dist.is_nccl_available()
    or not is_cudnn_dsa_available()
    or any(torch.cuda.get_device_capability(i)[0] < 9 for i in range(2)),
    reason="requires two SM90+ GPUs with NCCL, cuDNN DSA and FlashMLA",
)
@pytest.mark.timeout(600)
def test_dual_bank_cp_parity(tmp_path: Path) -> None:
    mp.spawn(_worker, (str(tmp_path / "group"),), nprocs=2)
