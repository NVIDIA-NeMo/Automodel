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

"""CPU parity tests for the packed (THD) Qwen3.8-Flash-Next QSA path.

The gold reference for a packed row is the set of independent per-document
runs of the exact same modules: routes must match after adding the document
start offsets, and layer outputs and input gradients must match the
concatenated per-document results.
"""

import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_8_flash_next.config import Qwen3_8_FlashNextTextConfig
from nemo_automodel.components.models.qwen3_8_flash_next.layers import Qwen3_8_FlashNextQSAAttention
from nemo_automodel.components.models.qwen3_8_flash_next.qsa import Qwen3_8_FlashNextQSAIndexer

# Over the default 5s budget on purpose: this module spawns worker processes; every child re-imports torch from scratch.
# Shrink the work or the process count before raising this further.
pytestmark = pytest.mark.timeout(70)

_CU_SEQLENS = (0, 5, 12, 20)


def _can_run_h100() -> bool:
    """Return whether this process has an exact H100/SM90 CUDA target."""
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() == (9, 0) and "H100" in torch.cuda.get_device_name()


requires_h100 = pytest.mark.skipif(
    not _can_run_h100(),
    reason="requires an H100/SM90 CUDA device",
)


def _config(*, token_budget: int = 8, compress_ratio: int = 2) -> Qwen3_8_FlashNextTextConfig:
    return Qwen3_8_FlashNextTextConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        layer_types=["full_attention"],
        moe_intermediate_size=4,
        shared_expert_intermediate_size=4,
        num_experts=2,
        num_experts_per_tok=1,
        hc_count=2,
        hc_lowrank=2,
        ple_layer_ids=[],
        indexer_budget=token_budget,
        indexer_compress_ratio=compress_ratio,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=4,
        max_position_embeddings=4096,
        rope_parameters={
            "rope_theta": 10000.0,
            "rope_type": "default",
            "partial_rotary_factor": 1.0,
        },
        partial_rotary_factor=1.0,
        dtype="float32",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
    )


def _backend() -> BackendConfig:
    return BackendConfig(
        linear="torch",
        attn="sdpa",
        rms_norm="torch",
        experts="torch",
        dispatcher="torch",
        rope_fusion=False,
        enable_hf_state_dict_adapter=False,
    )


def _document_relative_freqs(cu_seqlens: tuple[int, ...], rotary_width: int = 4) -> torch.Tensor:
    """Build packed rotary values whose positions restart at every document."""
    inv_freq = 1.0 / (10000 ** (torch.arange(0, rotary_width, 2).float() / rotary_width))
    segments = []
    for start, end in zip(cu_seqlens, cu_seqlens[1:]):
        positions = torch.arange(end - start, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        segments.append(torch.cat((angles.cos(), angles.sin()), dim=-1))
    return torch.cat(segments, dim=0).unsqueeze(0)


def test_packed_indexer_routes_match_per_document_runs() -> None:
    torch.manual_seed(21)
    config = _config(token_budget=4, compress_ratio=2)
    indexer = Qwen3_8_FlashNextQSAIndexer(config, _backend())
    indexer.init_weights()

    total_tokens = _CU_SEQLENS[-1]
    hidden = torch.randn(1, total_tokens, config.hidden_size)
    packed_freqs = _document_relative_freqs(_CU_SEQLENS)
    packed_routes = indexer(
        hidden,
        freqs_cis=packed_freqs,
        cu_seqlens=torch.tensor(_CU_SEQLENS, dtype=torch.int32),
    )
    assert packed_routes.shape == (1, total_tokens, config.indexer_budget + config.indexer_compress_ratio - 1)
    assert packed_routes.dtype == torch.int32

    for start, end in zip(_CU_SEQLENS, _CU_SEQLENS[1:]):
        document_routes = indexer(
            hidden[:, start:end],
            freqs_cis=packed_freqs[:, start:end],
        )
        expected = torch.where(
            document_routes >= 0,
            document_routes + start,
            document_routes.new_full((), -1),
        )
        torch.testing.assert_close(packed_routes[:, start:end], expected, rtol=0, atol=0)
        # Every valid route stays inside its own document.
        valid = packed_routes[0, start:end]
        valid = valid[valid >= 0]
        assert bool((valid >= start).all()) and bool((valid < end).all())


def test_packed_qsa_layer_matches_per_document_forward_backward() -> None:
    torch.manual_seed(33)
    config = _config(token_budget=4, compress_ratio=2)
    attention = Qwen3_8_FlashNextQSAAttention(config, layer_idx=0, backend=_backend())
    attention.init_weights(torch.device("cpu"))
    attention.train()

    total_tokens = _CU_SEQLENS[-1]
    base_hidden = torch.randn(1, total_tokens, config.hidden_size)
    packed_freqs = _document_relative_freqs(_CU_SEQLENS)
    grad_output = torch.randn(1, total_tokens, config.hidden_size)

    packed_hidden = base_hidden.clone().requires_grad_(True)
    packed_output = attention(
        packed_hidden,
        freqs_cis=packed_freqs,
        cu_seqlens=torch.tensor(_CU_SEQLENS, dtype=torch.int32),
    )
    packed_output.backward(grad_output)

    for start, end in zip(_CU_SEQLENS, _CU_SEQLENS[1:]):
        document_hidden = base_hidden[:, start:end].clone().requires_grad_(True)
        document_output = attention(
            document_hidden,
            freqs_cis=packed_freqs[:, start:end],
        )
        document_output.backward(grad_output[:, start:end])
        torch.testing.assert_close(packed_output[:, start:end], document_output)
        torch.testing.assert_close(packed_hidden.grad[:, start:end], document_hidden.grad)


def test_packed_indexer_rejects_invalid_boundaries() -> None:
    config = _config(token_budget=4, compress_ratio=2)
    indexer = Qwen3_8_FlashNextQSAIndexer(config, _backend())
    indexer.init_weights()
    hidden = torch.randn(1, 6, config.hidden_size)
    freqs = _document_relative_freqs((0, 6))

    with pytest.raises(ValueError, match="strictly increasing"):
        indexer(hidden, freqs_cis=freqs, cu_seqlens=torch.tensor([0, 4, 4, 6]))
    with pytest.raises(ValueError, match="strictly increasing"):
        indexer(hidden, freqs_cis=freqs, cu_seqlens=torch.tensor([0, 4]))
    with pytest.raises(ValueError, match="batch of one row"):
        indexer(
            hidden.expand(2, -1, -1),
            freqs_cis=freqs.expand(2, -1, -1),
            cu_seqlens=torch.tensor([0, 6]),
        )
    with pytest.raises(ValueError, match="not attention_mask"):
        indexer(
            hidden,
            freqs_cis=freqs,
            attention_mask=torch.ones(1, 6),
            cu_seqlens=torch.tensor([0, 6]),
        )


def test_packed_qsa_layer_rejects_cp_and_multi_row_batches() -> None:
    config = _config(token_budget=4, compress_ratio=2)
    attention = Qwen3_8_FlashNextQSAAttention(config, layer_idx=0, backend=_backend())
    attention.init_weights(torch.device("cpu"))
    hidden = torch.randn(2, 6, config.hidden_size)
    freqs = _document_relative_freqs((0, 6)).expand(2, -1, -1)

    with pytest.raises(ValueError, match="batch of one row"):
        attention(hidden, freqs_cis=freqs, cu_seqlens=torch.tensor([0, 6]))
    with pytest.raises(NotImplementedError, match="global document boundaries in the CP context"):
        attention(
            hidden[:1],
            freqs_cis=freqs[:1],
            cp_context=object(),
            cu_seqlens=torch.tensor([0, 6]),
        )


def _full_size_config() -> Qwen3_8_FlashNextTextConfig:
    """Kernel-shaped heads (24 query, 2 KV, dim 256) on a small hidden width."""
    config = _config(token_budget=8, compress_ratio=4)
    config.hidden_size = 512
    config.num_attention_heads = 24
    config.num_key_value_heads = 2
    config.head_dim = 256
    config.indexer_head_dim = 256
    return config


@requires_h100
def test_packed_qsa_layer_cuda_matches_per_document_runs() -> None:
    """The flex packed dispatch must match per-document runs."""
    torch.manual_seed(55)
    config = _full_size_config()
    backend = BackendConfig(
        linear="torch",
        attn="flex",
        rms_norm="torch",
        experts="torch",
        dispatcher="torch",
        rope_fusion=False,
        enable_hf_state_dict_adapter=False,
    )
    attention = Qwen3_8_FlashNextQSAAttention(config, layer_idx=0, backend=backend)
    attention.init_weights(torch.device("cpu"))
    attention = attention.to(device="cuda", dtype=torch.bfloat16)
    attention.train()

    cu_seqlens = (0, 7, 18, 40)
    total_tokens = cu_seqlens[-1]
    base_hidden = torch.randn(1, total_tokens, config.hidden_size, device="cuda", dtype=torch.bfloat16).mul_(0.25)
    packed_freqs = _document_relative_freqs(cu_seqlens, rotary_width=config.head_dim).to(
        device="cuda", dtype=torch.bfloat16
    )
    grad_output = torch.randn(1, total_tokens, config.hidden_size, device="cuda", dtype=torch.bfloat16).mul_(0.25)

    packed_hidden = base_hidden.clone().requires_grad_(True)
    packed_output = attention(
        packed_hidden,
        freqs_cis=packed_freqs,
        cu_seqlens=torch.tensor(cu_seqlens, dtype=torch.int32, device="cuda"),
    )
    packed_output.backward(grad_output)
    torch.cuda.synchronize()

    for start, end in zip(cu_seqlens, cu_seqlens[1:]):
        document_hidden = base_hidden[:, start:end].clone().requires_grad_(True)
        document_output = attention(
            document_hidden,
            freqs_cis=packed_freqs[:, start:end],
        )
        document_output.backward(grad_output[:, start:end])
        torch.cuda.synchronize()
        for label, actual, expected in (
            ("output", packed_output[:, start:end], document_output),
            ("dhidden", packed_hidden.grad[:, start:end], document_hidden.grad),
        ):
            actual_float = actual.float().flatten()
            expected_float = expected.float().flatten()
            assert torch.isfinite(actual_float).all(), label
            expected_norm = torch.linalg.vector_norm(expected_float)
            relative_l2 = torch.linalg.vector_norm(actual_float - expected_float) / expected_norm
            assert relative_l2 <= 0.02, f"{label} relative_l2={relative_l2.item()}"


class _FakeMesh:
    """Minimal CP mesh stand-in exposing size and process group."""

    def __init__(self, size: int, group: object | None = None) -> None:
        self._size = size
        self._group = group

    def size(self) -> int:
        return self._size

    def get_group(self) -> object:
        return self._group


def test_gdn_wrapper_builds_packed_segments_with_padding_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stashed global boundaries reach the blockdiag core with a pad segment."""
    from nemo_automodel.components.distributed.blockdiag_cp import BlockdiagCpModelState
    from nemo_automodel.components.models.qwen3_5_moe.cp_linear_attn import CPAwareGatedDeltaNet
    from nemo_automodel.components.models.qwen3_8_flash_next.layers import Qwen3_8_FlashNextGatedDeltaNet

    captured: list[BlockdiagCpModelState] = []

    def _capture_base_cp(self, hidden_states, *, position_ids, seq_index, blockdiag_state=None):
        del self, position_ids, seq_index
        assert blockdiag_state is not None
        captured.append(blockdiag_state)
        return hidden_states

    monkeypatch.setattr(CPAwareGatedDeltaNet, "_forward_with_cp", _capture_base_cp)
    gdn_config = _config()
    gdn_config.layer_types = ["linear_attention"]
    gdn_config.linear_conv_kernel_dim = 4
    gdn_config.linear_key_head_dim = 4
    gdn_config.linear_value_head_dim = 4
    gdn_config.linear_num_key_heads = 1
    gdn_config.linear_num_value_heads = 2
    layer = Qwen3_8_FlashNextGatedDeltaNet(gdn_config, layer_idx=0)
    layer._cp_mesh = _FakeMesh(2, object())

    layer._packed_global_cu_seqlens = torch.tensor([0, 3, 10])
    layer._forward_with_cp(
        torch.randn(1, 8, gdn_config.hidden_size),
        position_ids=torch.arange(8).view(1, -1),
        seq_index=None,
    )
    torch.testing.assert_close(captured[0].packed_cu_seqlens, torch.tensor([0, 3, 10, 16]))

    layer._packed_global_cu_seqlens = None
    layer._forward_with_cp(
        torch.randn(1, 8, gdn_config.hidden_size),
        position_ids=torch.arange(8).view(1, -1),
        seq_index=None,
    )
    torch.testing.assert_close(captured[1].packed_cu_seqlens, torch.tensor([0, 16]))


def _packed_cp_parity_worker(rank: int, world_size: int, store_path: str) -> None:
    import torch.distributed as dist

    from nemo_automodel.components.models.qwen3_8_flash_next.cp import (
        Qwen3_8_FlashNextCPContext,
        shard_batch_for_qwen3_8_flash_next_cp,
    )

    try:
        torch.set_num_threads(1)
        dist.init_process_group(
            "gloo",
            init_method=f"file://{store_path}",
            rank=rank,
            world_size=world_size,
        )
        from torch.distributed.device_mesh import init_device_mesh

        cp_mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("cp",))["cp"]

        # ---- packed sharder: boundaries survive as replicated global context ----
        boundaries = (0, 3, 10)
        padded_boundaries = (*boundaries, 16)
        total_tokens = boundaries[-1]
        input_ids = torch.arange(1, total_tokens + 1, dtype=torch.long).view(1, -1)
        document_positions = torch.cat(
            [torch.arange(end - start) for start, end in zip(boundaries, boundaries[1:])]
        ).view(1, -1)
        _, local_batch, layout = shard_batch_for_qwen3_8_flash_next_cp(
            cp_mesh,
            None,
            {
                "input_ids": input_ids.clone(),
                "labels": input_ids.clone(),
                "position_ids": document_positions.clone(),
                # The batched collater's contract: one-based document IDs, with masks that restate them.
                "_packed_seq_ids": torch.tensor([[1] * 3 + [2] * 7]),
                "attention_mask": torch.tensor([[1] * 3 + [2] * 7]),
                "padding_mask": torch.zeros(1, 10, dtype=torch.bool),
            },
            padding_token_id=0,
            pad_multiple=4,
        )
        assert layout.padded_seq_len == 16
        local_length = 16 // world_size
        local_start = rank * local_length
        # The collater's masks are dropped; only the slots the sharder appended are padding.
        assert not {"_packed_seq_ids", "attention_mask"} & set(local_batch)
        appended = (torch.arange(16) >= total_tokens).view(1, -1)
        torch.testing.assert_close(local_batch["padding_mask"], appended[:, local_start : local_start + local_length])
        batch_context = local_batch["_qwen3_8_flash_next_cp_context"]
        assert isinstance(batch_context, Qwen3_8_FlashNextCPContext)
        assert batch_context.global_cu_seqlens is not None
        torch.testing.assert_close(
            batch_context.global_cu_seqlens,
            torch.tensor(boundaries, dtype=torch.long),
        )
        assert "cu_seqlens" not in local_batch

        # ---- QSA packed CP2 vs packed CP1 ----
        torch.manual_seed(321)
        config = _config(token_budget=4, compress_ratio=2)
        reference = Qwen3_8_FlashNextQSAAttention(config, layer_idx=0, backend=_backend())
        reference.init_weights(torch.device("cpu"))
        cp_attention = Qwen3_8_FlashNextQSAAttention(config, layer_idx=0, backend=_backend())
        cp_attention.load_state_dict(reference.state_dict())

        full_freqs = _document_relative_freqs(padded_boundaries)
        torch.manual_seed(99)
        full_hidden_values = torch.randn(1, 16, config.hidden_size)
        grad_output = torch.randn(1, 16, config.hidden_size)

        reference_hidden = full_hidden_values[:, :total_tokens].clone().requires_grad_(True)
        reference_routes: list[torch.Tensor] = []
        handle = reference.indexer.register_forward_hook(lambda _module, _args, output: reference_routes.append(output))
        reference_output = reference(
            reference_hidden,
            freqs_cis=full_freqs[:, :total_tokens],
            cu_seqlens=torch.tensor(boundaries, dtype=torch.int32),
        )
        handle.remove()
        reference_output.backward(grad_output[:, :total_tokens])

        context = Qwen3_8_FlashNextCPContext(
            group=dist.group.WORLD,
            rank=rank,
            size=world_size,
            global_input_ids=torch.nn.functional.pad(input_ids, (0, 16 - total_tokens)),
            global_padding_mask=torch.arange(16).view(1, -1) >= total_tokens,
            local_sequence_start=local_start,
            local_sequence_length=local_length,
            global_cu_seqlens=torch.tensor(boundaries, dtype=torch.long),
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
                torch.testing.assert_close(
                    cp_routes[0][0, local_idx],
                    reference_routes[0][0, global_idx],
                    rtol=0,
                    atol=0,
                )
            else:
                assert bool((cp_routes[0][0, local_idx] == -1).all())

        real_length = max(0, min(total_tokens - local_start, local_length))
        if real_length:
            torch.testing.assert_close(
                cp_output[:, :real_length],
                reference_output[:, local_start : local_start + real_length],
                rtol=1e-5,
                atol=1e-6,
            )
            torch.testing.assert_close(
                local_hidden.grad[:, :real_length],
                reference_hidden.grad[:, local_start : local_start + real_length],
                rtol=2e-5,
                atol=2e-6,
            )
        if real_length < local_length:
            assert bool((cp_output[:, real_length:] == 0).all())

        # Parameter gradients: rank-local contributions must sum to CP1.
        reference_parameters = dict(reference.named_parameters())
        for name, parameter in cp_attention.named_parameters():
            reference_gradient = reference_parameters[name].grad
            if parameter.grad is None:
                assert reference_gradient is None
                continue
            dist.all_reduce(parameter.grad, group=dist.group.WORLD)
            assert reference_gradient is not None
            torch.testing.assert_close(parameter.grad, reference_gradient, rtol=2e-5, atol=2e-6)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_two_rank_packed_qsa_and_sharder_match_packed_cp1(tmp_path) -> None:
    torch.multiprocessing.spawn(
        _packed_cp_parity_worker,
        args=(2, str(tmp_path / "qwen3-8-flash-next-packed-cp-gloo")),
        nprocs=2,
        join=True,
    )


def test_qsa_route_extents_follow_gathered_keys_under_packed_cp() -> None:
    """Route width is bounded by the longest document, the mask extent by the global K/V length.

    Regression for the route-replay change picking the local shard length as the flex mask
    extent under packed CP (``mask=(8, 8)`` versus all-gathered ``tensors=(8, 16)``). The
    end-to-end two-GPU flex check lives in
    ``tests/functional_tests/context_parallel/run_qwen3_8_flash_next_packed_cp.py``.
    """
    from types import SimpleNamespace

    from nemo_automodel.components.models.qwen3_8_flash_next.layers import _qsa_route_extents

    boundaries = torch.tensor([0, 3, 10])
    cp_context = SimpleNamespace(global_sequence_length=16, global_cu_seqlens_cpu=None)
    assert _qsa_route_extents(8, packed_cu_seqlens=boundaries, cp_context=cp_context) == (7, 16)
    assert _qsa_route_extents(16, packed_cu_seqlens=boundaries, cp_context=None) == (7, 16)
    assert _qsa_route_extents(8, packed_cu_seqlens=None, cp_context=cp_context) == (16, 16)
    assert _qsa_route_extents(16, packed_cu_seqlens=None, cp_context=None) == (16, 16)


def test_gdn_wrapper_synthesizes_document_ids_for_packed_conv(monkeypatch: pytest.MonkeyPatch) -> None:
    """cu_seqlens-only packed batches get per-token document IDs for conv."""
    from nemo_automodel.components.models.qwen3_5_moe.cp_linear_attn import CPAwareGatedDeltaNet
    from nemo_automodel.components.models.qwen3_8_flash_next.layers import Qwen3_8_FlashNextGatedDeltaNet

    captured: dict[str, torch.Tensor | None] = {}

    def _capture_forward(self, hidden_states, **kwargs):
        captured.update(kwargs)
        return hidden_states

    monkeypatch.setattr(CPAwareGatedDeltaNet, "forward", _capture_forward)
    gdn_config = _config()
    gdn_config.layer_types = ["linear_attention"]
    gdn_config.linear_conv_kernel_dim = 4
    gdn_config.linear_key_head_dim = 4
    gdn_config.linear_value_head_dim = 4
    gdn_config.linear_num_key_heads = 1
    gdn_config.linear_num_value_heads = 2
    layer = Qwen3_8_FlashNextGatedDeltaNet(gdn_config, layer_idx=0)

    layer(torch.randn(1, 10, gdn_config.hidden_size), cu_seqlens=torch.tensor([0, 3, 10]))
    assert captured["cu_seqlens"].tolist() == [0, 3, 10]
    assert captured["attention_mask"].tolist() == [[0, 0, 0, 1, 1, 1, 1, 1, 1, 1]]
    assert captured["attention_mask"].dtype == torch.int32

    # An explicit mask is normalized to canonical IDs.
    explicit = torch.zeros(1, 10, dtype=torch.int32)
    layer(torch.randn(1, 10, gdn_config.hidden_size), cu_seqlens=torch.tensor([0, 10]), attention_mask=explicit)
    torch.testing.assert_close(captured["attention_mask"], explicit)


def test_packed_boundaries_from_seq_lens_matches_loader_contract() -> None:
    """Loader seq_lens metadata converts to physical slot boundaries."""
    from nemo_automodel.components.models.qwen3_8_flash_next.cp import packed_boundaries_from_seq_lens

    # Physical layout is contiguous real lengths; trailing pack padding
    # becomes its own segment so it never joins a real document.
    boundaries = packed_boundaries_from_seq_lens(
        torch.tensor([[3, 2, 6, -1000]]),
        total_tokens=16,
    )
    assert boundaries.tolist() == [0, 3, 5, 11, 16]

    boundaries = packed_boundaries_from_seq_lens(torch.tensor([5, 7]), total_tokens=12)
    assert boundaries.tolist() == [0, 5, 12]

    with pytest.raises(ValueError, match="positive document widths"):
        packed_boundaries_from_seq_lens(torch.tensor([-1000]))
    with pytest.raises(ValueError, match="exceeds the physical row length"):
        packed_boundaries_from_seq_lens(torch.tensor([5, 7]), total_tokens=10)


def test_packed_boundaries_from_document_ids_follow_the_physical_row() -> None:
    """Document IDs of the batched packing contract convert to physical slot boundaries."""
    from nemo_automodel.components.models.qwen3_8_flash_next.cp import packed_boundaries_from_document_ids

    # Tail padding (ID zero) becomes its own segment so it never joins a real document.
    ids = torch.tensor([[1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0]])
    assert packed_boundaries_from_document_ids(ids).tolist() == [0, 3, 5, 11, 16]
    assert packed_boundaries_from_document_ids(torch.tensor([1] * 5 + [2] * 7)).tolist() == [0, 5, 12]
    assert packed_boundaries_from_document_ids(torch.ones(1, 6, dtype=torch.int32)).tolist() == [0, 6]

    # Several rows of one document each are an unpacked, padded batch.
    assert packed_boundaries_from_document_ids(torch.tensor([[1, 1, 1], [1, 1, 0]])) is None

    with pytest.raises(ValueError, match="one packed row per forward"):
        packed_boundaries_from_document_ids(torch.tensor([[1, 1, 2], [1, 2, 0]]))
    with pytest.raises(NotImplementedError, match="padding before a document"):
        packed_boundaries_from_document_ids(torch.tensor([[1, 1, 0, 2, 2, 0]]))
    with pytest.raises(ValueError, match="integer"):
        packed_boundaries_from_document_ids(torch.ones(1, 4))
    with pytest.raises(ValueError, match="non-negative"):
        packed_boundaries_from_document_ids(torch.tensor([[1, -1]]))


@pytest.mark.parametrize("attn_backend", ["flex", "fa4", "triton"])
def test_model_advertises_packed_cp_for_sparse_backends(attn_backend: str) -> None:
    """The recipe capability gates admit the route-indexed CUDA backends."""
    from types import SimpleNamespace

    from nemo_automodel._transformers.capabilities import ModelSupports
    from nemo_automodel.components.models.qwen3_8_flash_next.model import (
        Qwen3_8_FlashNextForConditionalGeneration,
    )

    assert Qwen3_8_FlashNextForConditionalGeneration._packed_cp_attn_backends == ("flex", "fa4", "triton")

    class _FakeModel:
        __class__ = Qwen3_8_FlashNextForConditionalGeneration
        backend = SimpleNamespace(attn=attn_backend)
        _owns_cp_attention = True
        _packed_cp_attn_backends = Qwen3_8_FlashNextForConditionalGeneration._packed_cp_attn_backends

        def forward(self, input_ids=None, **attn_kwargs):
            pass

    model = _FakeModel()
    supports = ModelSupports(model, mesh=SimpleNamespace(cp_size=8, tp_size=1))
    assert supports.supports_sequence_packing
    assert supports.supports_cp_with_sequence_packing

    model.backend = SimpleNamespace(attn="sdpa")
    sdpa_supports = ModelSupports(model, mesh=SimpleNamespace(cp_size=8, tp_size=1))
    assert not sdpa_supports.supports_cp_with_sequence_packing


@pytest.mark.parametrize("document_id_offset", [None, 0, 1])
def test_packed_gdn_parent_forward_backward_matches_separate_documents(document_id_offset: int | None) -> None:
    """Exercise the inherited forward with three documents, including zero-based ID 2."""
    import copy
    import inspect

    import torch.nn.functional as F
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

    from nemo_automodel.components.models.qwen3_8_flash_next.layers import Qwen3_8_FlashNextGatedDeltaNet

    # HF 5.18 decorates the reference with automatic FLA dispatch. Keep this
    # CPU parity oracle on the original differentiable PyTorch implementation.
    reference_recurrent = inspect.unwrap(torch_recurrent_gated_delta_rule)

    def reference_conv(x, weight, bias, activation, seq_idx):
        """Apply independent causal convolutions at document boundaries.

        Args:
            x: Tensor of shape [1, channels, tokens].
            weight: Tensor of shape [channels, kernel].
            bias: Optional tensor of shape [channels].
            activation: Activation name, required to be silu.
            seq_idx: Optional document IDs of shape [1, tokens].

        Returns:
            Tensor of shape [1, channels, tokens].
        """
        assert activation == "silu"
        cuts = (
            [0, x.shape[-1]]
            if seq_idx is None
            else ([0] + (torch.nonzero(seq_idx[0, 1:] != seq_idx[0, :-1]).flatten() + 1).tolist() + [x.shape[-1]])
        )
        return torch.cat(
            [
                F.silu(
                    F.conv1d(
                        x[:, :, start:end], weight[:, None], bias, padding=weight.shape[-1] - 1, groups=x.shape[1]
                    )[:, :, : end - start]
                )
                for start, end in zip(cuts, cuts[1:])
            ],
            dim=-1,
        )

    def reference_gdn(q, k, v, *, g, beta, cu_seqlens=None, cu_seqlens_cpu=None, **kwargs):
        """Evaluate HF's recurrent reference independently for every document.

        Args:
            q: Tensor of shape [1, tokens, heads, key_dim].
            k: Tensor of shape [1, tokens, heads, key_dim].
            v: Tensor of shape [1, tokens, heads, value_dim].
            g: Tensor of shape [1, tokens, heads].
            beta: Tensor of shape [1, tokens, heads].
            cu_seqlens: Optional boundaries of shape [documents + 1].
            cu_seqlens_cpu: Optional CPU mirror of shape [documents + 1].
            **kwargs: Scalar reference-kernel options; initial_state is None.

        Returns:
            Tensor of shape [1, tokens, heads, value_dim] and None for the unused state.
        """
        cuts = [0, q.shape[1]] if cu_seqlens is None else cu_seqlens.tolist()
        outputs = [
            reference_recurrent(
                q[:, start:end], k[:, start:end], v[:, start:end], g[:, start:end], beta[:, start:end], **kwargs
            )[0]
            for start, end in zip(cuts, cuts[1:])
        ]
        return torch.cat(outputs, dim=1), None

    torch.manual_seed(15)
    config = _config()
    config.layer_types = ["linear_attention"]
    config.linear_conv_kernel_dim = 4
    config.linear_key_head_dim = 4
    config.linear_value_head_dim = 4
    config.linear_num_key_heads = 1
    config.linear_num_value_heads = 2
    layer = Qwen3_8_FlashNextGatedDeltaNet(config, layer_idx=0).float()
    with torch.no_grad():
        layer._fp32_params.A_log.zero_()
        layer._fp32_params.dt_bias.zero_()
    layer.causal_conv1d_fn = reference_conv
    layer.chunk_gated_delta_rule = reference_gdn
    layer.recurrent_gated_delta_rule = reference_gdn
    reference = copy.deepcopy(layer)
    hidden = torch.randn(1, 10, config.hidden_size, requires_grad=True)
    ref_hidden = hidden.detach().clone().requires_grad_()
    boundaries = [0, 3, 6, 10]
    attention_mask = (
        torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 2, 2]]) + document_id_offset if document_id_offset is not None else None
    )
    output = layer(hidden, cu_seqlens=torch.tensor(boundaries, dtype=torch.int32), attention_mask=attention_mask)
    expected = torch.cat([reference(ref_hidden[:, start:end]) for start, end in zip(boundaries, boundaries[1:])], dim=1)
    upstream = torch.randn_like(output)
    output.backward(upstream)
    expected.backward(upstream)
    torch.testing.assert_close(output, expected, rtol=3e-5, atol=1e-6)
    torch.testing.assert_close(hidden.grad, ref_hidden.grad, rtol=3e-5, atol=1e-6)
    for (name, param), (_, ref_param) in zip(layer.named_parameters(), reference.named_parameters()):
        torch.testing.assert_close(param.grad, ref_param.grad, rtol=3e-5, atol=1e-6, msg=name)


@pytest.mark.parametrize(
    "boundaries,document_ids,message",
    [
        ([0, 3, 6, 10], [[1, 1, 1, 1, 1, 1, 2, 2, 2, 2]], "attention_mask document boundaries"),
        ([0, 3, 6, 8], None, "one unpadded row"),
        ([0, 6, 3, 10], None, "one unpadded row"),
    ],
)
def test_packed_gdn_rejects_inconsistent_boundaries_before_kernels(boundaries, document_ids, message):
    from nemo_automodel.components.models.qwen3_8_flash_next.layers import Qwen3_8_FlashNextGatedDeltaNet

    layer = Qwen3_8_FlashNextGatedDeltaNet.__new__(Qwen3_8_FlashNextGatedDeltaNet)
    torch.nn.Module.__init__(layer)
    layer._cp_mesh = None
    mask = None if document_ids is None else torch.tensor(document_ids)
    with pytest.raises(ValueError, match=message):
        layer(torch.randn(1, 10, 4), cu_seqlens=torch.tensor(boundaries), attention_mask=mask)


def test_packed_gdn_canonicalizes_reused_ids_and_inconsistent_indices(monkeypatch):
    from nemo_automodel.components.models.qwen3_5_moe.cp_linear_attn import CPAwareGatedDeltaNet
    from nemo_automodel.components.models.qwen3_8_flash_next.layers import Qwen3_8_FlashNextGatedDeltaNet

    captured = {}

    def capture(self, hidden_states, **kwargs):
        """Capture parent inputs without changing activations.

        Args:
            hidden_states: Tensor of shape [1, sequence, hidden].
            **kwargs: Boundaries [documents + 1], document IDs [1, sequence],
                and indices [sequence].

        Returns:
            The unchanged hidden-state tensor.
        """
        captured.update(kwargs)
        return hidden_states

    monkeypatch.setattr(CPAwareGatedDeltaNet, "forward", capture)
    layer = Qwen3_8_FlashNextGatedDeltaNet.__new__(Qwen3_8_FlashNextGatedDeltaNet)
    torch.nn.Module.__init__(layer)
    layer._cp_mesh = None
    layer(
        torch.randn(1, 10, 4),
        cu_seqlens=torch.tensor([0, 3, 4, 7, 10]),
        attention_mask=torch.tensor([[1, 1, 1, 2, 1, 1, 1, 3, 3, 3]]),
        indices=torch.tensor([0, 2]),
    )
    assert captured["attention_mask"].tolist() == [[0, 0, 0, 1, 2, 2, 2, 3, 3, 3]]
    assert captured["indices"].tolist() == list(range(10))


def test_decoder_layer_derives_ple_document_ids_only_for_packed_rows() -> None:
    from nemo_automodel.components.models.qwen3_8_flash_next.layers import Qwen3_8_FlashNextDecoderLayer

    derive = Qwen3_8_FlashNextDecoderLayer._ple_sequence_ids
    input_ids = torch.zeros(1, 6, dtype=torch.long)
    assert derive(input_ids, None, None) is None
    torch.testing.assert_close(
        derive(input_ids, None, torch.tensor([0, 2, 6])),
        torch.tensor([[0, 0, 1, 1, 1, 1]]),
    )
    # Positions past the last boundary (pack or CP padding) form one more segment.
    torch.testing.assert_close(
        derive(input_ids, None, torch.tensor([0, 2, 4])),
        torch.tensor([[0, 0, 1, 1, 2, 2]]),
    )
    with pytest.raises(ValueError, match="one physical row"):
        derive(torch.zeros(2, 6, dtype=torch.long), None, torch.tensor([0, 2, 6]))
