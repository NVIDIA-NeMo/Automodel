# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the real TE packing boundary without importing CUDA kernels."""

import pytest
import torch

from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder
from nemo_automodel.components.models.ergo.context_parallel import shard_te_batch
from tests.unit_tests.models.ergo.test_model import make_model

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("chunks", [1, 2])
def test_te_packing_retains_global_ids_local_weights_and_document_boundaries(chunks: int) -> None:
    ids = torch.arange(32).reshape(2, 16)
    weights = torch.linspace(0.2, 1, 32).reshape_as(ids)
    batch = dict(
        input_ids=ids,
        labels=ids + 1,
        position_ids=torch.arange(16).expand_as(ids),
        seq_lens=torch.tensor([[5, 7], [6, 5]]),
        seq_lens_padded=torch.tensor([[8, 8], [8, 8]]),
        qkv_format="thd",
        loss_mask=weights,
    )
    before = {key: value.clone() for key, value in batch.items() if isinstance(value, torch.Tensor)}
    _, prepared, layout = shard_te_batch(None, None, batch, num_chunks=chunks)
    torch.testing.assert_close(prepared["input_ids"], ids.reshape(chunks, -1))
    assert prepared["labels"].shape == prepared["position_ids"].shape == (chunks, 32 // chunks)
    padding = prepared["padding_mask"]
    assert int(padding.sum()) == 9
    torch.testing.assert_close(prepared["loss_mask"], weights.reshape(chunks, -1).masked_fill(padding, 0))
    assert bool((prepared["labels"][padding] == -100).all())
    assert (layout is None) == (chunks > 1)
    for key, value in before.items():
        torch.testing.assert_close(batch[key], value, rtol=0, atol=0)


@pytest.mark.parametrize("chunks", [0, -1, 3])
def test_te_packing_rejects_invalid_chunks(chunks: int) -> None:
    with pytest.raises(ValueError, match="evenly dividing PP chunks"):
        shard_te_batch(None, None, {"input_ids": torch.zeros(2, 16)}, num_chunks=chunks)


def test_te_hook_resolves_at_cp1_and_keeps_pipeline_tokens_aligned() -> None:
    model = make_model()
    model.backend.attn = "te"
    ids = torch.arange(16).reshape(1, 16)
    batch = dict(
        input_ids=ids,
        labels=ids,
        position_ids=ids,
        seq_lens=torch.tensor([[13]]),
        seq_lens_padded=torch.tensor([[16]]),
        qkv_format="thd",
    )
    sharder = ContextParallelSharder(model, None, batch)
    _, local = sharder.shard(batch)
    assert "ergo_te_local_indices" in local
    assert local["input_ids"].shape == (1, 16)
    # Exercise the stage boundary with a disjoint partition, independent of TE kernels.
    model.model.layers.clear()
    model.model.norm = None
    indices = torch.tensor([[0, 1, 14, 15]])
    positions = torch.tensor([[0, 1, 14, 15]])
    expected = model.model.embed_tokens(ids.flatten()[indices.flatten()])
    actual = model.model(ids, position_ids=positions, qkv_format="thd", ergo_te_local_indices=indices)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    model.model.embed_tokens = None
    middle = model.model(actual.unsqueeze(0), position_ids=positions, qkv_format="thd", ergo_te_local_indices=indices)
    torch.testing.assert_close(middle, expected, rtol=0, atol=0)
