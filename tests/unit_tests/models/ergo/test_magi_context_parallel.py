# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for Ergo's packed Magi CP preparation, with a stand-in for the MagiAttention API."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch

from nemo_automodel.components.models.ergo import magi_cp
from nemo_automodel.components.models.ergo.magi_cp import ErgoMagiBatchPlans, ErgoMagiPlan, prepare_magi_inputs
from tests.unit_tests.models.ergo.test_model import make_model, tiny_config

pytestmark = pytest.mark.cpu_only

WINDOW = 3


@dataclass
class _Key:
    """Stand-in attention key: the global indices of the tokens this rank owns, and the mask it was built for."""

    position_ids: torch.Tensor
    total_seqlen_q: int
    causal: bool
    window_size: tuple[int, int]
    cu_seqlens: list[int] = field(default_factory=list)


class _Group:
    """Stand-in process group of two ranks, seen from rank 1."""

    def size(self) -> int:
        return 2

    def rank(self) -> int:
        return 1


class _Mesh:
    def get_group(self) -> _Group:
        return _Group()


class _MagiApi:
    """Stand-in for ``magi_attention.api``: rank 1 of 2 owns the odd tokens of every packed row."""

    def __init__(self, ownership_shift: int = 0) -> None:
        self.calls: list[tuple[int, float, tuple[int, ...]]] = []
        self.ownership_shift = ownership_shift

    def magi_attn_varlen_key(self, cu_q, cu_k, heads, kv_heads, head_dim, pad_size, group, causal, dist_attn_config):
        del cu_k, heads, kv_heads, head_dim, pad_size, dist_attn_config
        total = int(cu_q[-1])
        return _Key(torch.arange(group.rank(), total, group.size()), total, causal, (-1, -1), cu_q.tolist())

    def make_varlen_key_for_new_mask_after_dispatch(self, cu_q, cu_k, key_for_dispatch, causal, window_size):
        del cu_k
        ids = (key_for_dispatch.position_ids + self.ownership_shift) % key_for_dispatch.total_seqlen_q
        return _Key(ids, key_for_dispatch.total_seqlen_q, causal, window_size, cu_q.tolist())

    def get_position_ids(self, key: _Key) -> torch.Tensor:
        return key.position_ids

    def dispatch(self, x: torch.Tensor, key: _Key, pad_value: float = 0.0) -> torch.Tensor:
        del pad_value
        return x[key.position_ids]

    def calc_attn(self, q, k, v, key: _Key, softmax_scale: float):
        del k, v
        self.calls.append((key.window_size[0], softmax_scale, tuple(q.shape)))
        return torch.zeros_like(q), None


@pytest.fixture
def magi_api(monkeypatch: pytest.MonkeyPatch) -> _MagiApi:
    api = _MagiApi()
    configs = SimpleNamespace(
        DistAttnConfig=lambda dispatch_config: dispatch_config, DispatchConfig=lambda chunk_size: chunk_size
    )

    def fake_safe_import(name: str):
        return True, {"magi_attention.api": api, "magi_attention.config": configs}[name]

    monkeypatch.setattr(magi_cp, "safe_import", fake_safe_import)
    return api


def _batch(rows: int) -> dict[str, torch.Tensor | str]:
    ids = torch.arange(rows * 16).reshape(rows, 16)
    return dict(
        input_ids=ids,
        labels=ids + 100,
        position_ids=torch.arange(16).expand_as(ids).contiguous(),
        seq_lens=torch.tensor([[5, 7], [6, 6]])[:rows],
        seq_lens_padded=torch.tensor([[8, 8], [8, 8]])[:rows],
        loss_mask=torch.linspace(0.2, 1.0, rows * 16).reshape(rows, 16),
        qkv_format="thd",
    )


def _stage(api_window: int = WINDOW) -> SimpleNamespace:
    return SimpleNamespace(config=tiny_config(local_attention_window=api_window), cp_mesh=_Mesh())


@pytest.mark.parametrize(("rows", "chunks"), [(1, 1), (2, 2), (2, 1)])
def test_tokens_follow_the_magi_partition_and_ids_stay_global(magi_api: _MagiApi, rows: int, chunks: int) -> None:
    batch = _batch(rows)
    before = {key: value.clone() for key, value in batch.items() if isinstance(value, torch.Tensor)}
    sharder = prepare_magi_inputs(_stage(), batch, num_chunks=chunks)["cp_sharder"]

    _, local, layout = sharder.shard_batch(None, None, batch)

    # The rows of one microbatch form one token stream, of which rank 1 owns the odd tokens.
    tokens = rows * 16 // chunks
    owned = torch.arange(1, tokens, 2)
    streams = {key: value.reshape(chunks, -1) for key, value in before.items() if value.shape == (rows, 16)}
    torch.testing.assert_close(local["input_ids"], streams["input_ids"])
    torch.testing.assert_close(local["ergo_local_indices"], owned.expand(chunks, -1))
    torch.testing.assert_close(local["position_ids"], streams["position_ids"][:, owned])
    # Documents hold tokens [0, 5) and [8, 15) of row 0, so rank 1's tokens 5, 7 and 15 are padding.
    assert local["padding_mask"][0, :8].tolist() == [False, False, True, True, False, False, False, True]
    padding = local["padding_mask"]
    torch.testing.assert_close(local["labels"], streams["labels"][:, owned].masked_fill(padding, -100))
    torch.testing.assert_close(local["loss_mask"], streams["loss_mask"][:, owned].masked_fill(padding, 0))
    assert local["ergo_magi_microbatch"].tolist() == list(range(chunks))
    assert len(local["ergo_magi_plans"].plans) == chunks
    assert (layout is None) == (chunks > 1)
    for key, value in before.items():
        torch.testing.assert_close(batch[key], value, rtol=0, atol=0)


def test_each_microbatch_selects_its_own_plan_with_a_full_and_a_window_mask(magi_api: _MagiApi) -> None:
    batch = _batch(2)
    sharder = prepare_magi_inputs(_stage(), batch, num_chunks=2)["cp_sharder"]
    _, local, _ = sharder.shard_batch(None, None, batch)
    plans = local["ergo_magi_plans"]

    first, second = plans.select(torch.tensor([0])), plans.select(torch.tensor([1]))

    assert first is not second
    assert first.keys[0].cu_seqlens == [0, 8, 16] and first.keys[0].causal
    # Magi counts the keys before the query; the model's window of three includes the query.
    assert first.keys[WINDOW].window_size == (WINDOW - 1, 0) and not first.keys[WINDOW].causal
    with pytest.raises(IndexError, match="outside"):
        plans.select(torch.tensor([2]))
    with pytest.raises(ValueError, match="one microbatch index"):
        plans.select(torch.tensor([0, 1]))


def test_masks_with_different_token_ownership_are_rejected(monkeypatch: pytest.MonkeyPatch, magi_api: _MagiApi) -> None:
    magi_api.ownership_shift = 1
    batch = _batch(1)
    sharder = prepare_magi_inputs(_stage(), batch, num_chunks=1)["cp_sharder"]

    with pytest.raises(RuntimeError, match="share token ownership"):
        sharder.shard_batch(None, None, batch)


def test_unpacked_batches_and_a_missing_mesh_are_rejected(magi_api: _MagiApi) -> None:
    with pytest.raises(NotImplementedError, match="packed THD"):
        prepare_magi_inputs(_stage(), {"input_ids": torch.zeros(1, 16, dtype=torch.long)}, num_chunks=1)
    stage = _stage()
    stage.cp_mesh = None
    batch = _batch(1)
    sharder = prepare_magi_inputs(stage, batch, num_chunks=1)["cp_sharder"]
    with pytest.raises(ValueError, match="context-parallel mesh"):
        sharder.shard_batch(None, None, batch)
    with pytest.raises(ValueError, match="evenly dividing PP chunks"):
        prepare_magi_inputs(_stage(), _batch(2), num_chunks=3)["cp_sharder"].shard_batch(None, None, _batch(2))


def test_local_layers_attend_with_the_window_mask_and_global_layers_with_the_full_mask(magi_api: _MagiApi) -> None:
    model = make_model(tiny_config(local_attention_window=WINDOW))
    model.backend.attn = "magi"
    for layer in model.model.layers.values():
        layer.attention.backend = model.backend
    ids = torch.arange(16).reshape(1, 16)
    owned = torch.arange(1, 16, 2)
    plan = ErgoMagiPlan(
        {0: _Key(owned, 16, True, (-1, -1)), WINDOW: _Key(owned, 16, False, (WINDOW - 1, 0))},
    )

    hidden = model.model(
        ids,
        position_ids=owned[None],
        qkv_format="thd",
        ergo_local_indices=owned[None],
        ergo_magi_plans=ErgoMagiBatchPlans((plan,)),
        ergo_magi_microbatch=torch.tensor([0]),
    )

    assert hidden.shape == (8, 16)
    # Four layers: three local ones with the window mask, then the global one with the full mask.
    assert [call[0] for call in magi_api.calls] == [WINDOW - 1, WINDOW - 1, WINDOW - 1, -1]
    assert all(call[2] == (8, 4, 4) for call in magi_api.calls)
    scale = model.config.head_dim**-0.5
    assert all(call[1] == pytest.approx(scale) for call in magi_api.calls)


def test_magi_attention_without_a_plan_is_rejected() -> None:
    model = make_model()
    model.backend.attn = "magi"
    for layer in model.model.layers.values():
        layer.attention.backend = model.backend
    with pytest.raises(ValueError, match="prepared by the model's CP sharder"):
        model.model(torch.arange(8)[None], position_ids=torch.arange(8)[None], qkv_format="thd")
