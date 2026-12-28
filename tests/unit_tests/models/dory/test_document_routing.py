# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import timedelta
from itertools import accumulate
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.dory import DoryConfig, DoryForCausalLM
from nemo_automodel.components.models.dory._routing_label_plan import _solve
from nemo_automodel.components.models.dory.routing import PackedDocumentRouter, PackedRoutingMetadata, _admit, _Outcome

pytestmark = pytest.mark.cpu_only

# Synthetic full packs, with live-sized documents, one shallow rank and labels only on that rank.
_LENGTHS = (49_152, 24_576, 16_384, 8_192)
_DEPTHS = (1, 4, 4, 4, 4, 4, 4, 4)
_COUNTS = (tuple(length - 1 for length in _LENGTHS),) + ((0, 0, 0, 0),) * 7
# Expected destination ranks for these synthetic lengths, depths, and label counts.
_DESTINATIONS = (
    (0, 5, 1, 3),
    (1, 1, 4, 2),
    (2, 0, 4, 2),
    (3, 3, 3, 6),
    (4, 2, 4, 2),
    (5, 5, 7, 6),
    (6, 0, 7, 6),
    (7, 6, 7, 1),
)


def test_phase_loss_matches_expected_placement():
    plan = _solve((_LENGTHS,) * 8, _DEPTHS, _COUNTS)
    assert plan.destination_loss
    assert plan.destinations == _DESTINATIONS
    fallback = _solve(((98_304,),) * 8, (1,) * 8, ((0,),) * 8)
    assert not fallback.destination_loss


def _tiny_mlp_dory() -> DoryForCausalLM:
    config = DoryConfig(
        vocab_size=16,
        hidden_size=4,
        intermediate_size=8,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
        num_hidden_layers=3,
        n_input_layers=1,
        n_recurrent_layers=1,
        n_output_layers=1,
        layer_types=["mlp"] * 3,
    )
    # This tiny model exercises the actual packed forward and recurrence without using TE on CPU.
    return DoryForCausalLM(config, BackendConfig(attn="te", linear="torch"), truncation_depth=1, fsdp_root_layers=[1])


def _target_values(rank: int) -> torch.Tensor:
    """Return source labels ``[tokens]``, with ignored rows and distinct document IDs."""
    labels = torch.full((sum(_LENGTHS),), -100, dtype=torch.long)
    if rank == 0:
        for doc, (start, end) in enumerate(zip(accumulate(_LENGTHS, initial=0), accumulate(_LENGTHS))):
            labels[start + 1 : end] = doc + 1
    return labels


def _expected_targets(rank: int) -> torch.Tensor:
    """Return the expected destination target permutation ``[tokens]``."""
    blocks = [torch.split(_target_values(peer), _LENGTHS) for peer in range(8)]
    documents = [
        (source, doc)
        for source, placement in enumerate(_DESTINATIONS)
        for doc, destination in enumerate(placement)
        if destination == rank
    ]
    documents.sort(key=lambda doc: -_DEPTHS[doc[0]])
    return torch.cat([blocks[source][doc] for source, doc in documents])


def _loss(hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Sum the first hidden feature ``[tokens, hidden]`` weighted by labels ``[tokens]``."""
    weights = torch.where(targets == -100, 0, targets)
    return (hidden[:, 0] * weights).sum() / sum(_COUNTS[0])


def _check_routed_forward(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=8, timeout=timedelta(seconds=30))
    router = None
    try:
        group = dist.group.WORLD
        assert group is not None
        router = PackedDocumentRouter(
            node_group=group, node_control_group=group, data_group=group, admission_group=group
        )
        torch.manual_seed(2026)
        model = _tiny_mlp_dory().train()
        model.configure_document_routing(router)
        generator = torch.Generator().manual_seed(rank)
        rows = sum(_LENGTHS)
        input_h = torch.randn(rows, 4, generator=generator).requires_grad_(rank != 7)
        source_labels = _target_values(rank)
        source_positions = torch.cat([torch.arange(length) for length in _LENGTHS])
        source_offsets = torch.tensor(tuple(accumulate(_LENGTHS, initial=0)), dtype=torch.int32)
        depth = _DEPTHS[rank]
        metadata = PackedRoutingMetadata(_LENGTHS, _COUNTS[rank])

        def forward(step: int, padded_offsets: torch.Tensor | None = None, *, missing_positions: bool = False):
            """Run the routed model.

            Args:
                step: Optimizer step with a staged proposal.
                padded_offsets: Optional padded offsets ``[documents + 1]``.
                missing_positions: Simulate a malformed packed forward.
            """
            return model(
                inputs_embeds=input_h,
                num_loops=depth,
                document_routing_step=step,
                output_hidden_states=True,
                compute_logits=False,
                qkv_format="thd",
                position_ids=None if missing_positions else source_positions,
                cu_seqlens=source_offsets,
                cu_seqlens_padded=padded_offsets,
                max_seqlen=max(_LENGTHS),
            )

        router.stage(metadata, step=1, num_loops=depth)
        result = forward(1, source_offsets)
        assert isinstance(result, dict)
        hidden = result["hidden_states"]
        assert hidden is not None and len(hidden) == 1
        plan = result["document_routing_plan"]
        assert plan is not None
        moved_labels = plan.move_labels(source_labels)
        torch.testing.assert_close(moved_labels, _expected_targets(rank))
        assert int((moved_labels != -100).sum()) == plan.destination_supervised

        loss = _loss(hidden[0], moved_labels)
        loss.backward()
        if rank == 7:
            assert input_h.grad is None

        # Untouched reference executes each original rank's full pack at its own recurrence depth.
        reference = _tiny_mlp_dory().train()
        reference.load_state_dict(model.state_dict())
        ref_rows = input_h.detach().clone().requires_grad_(rank != 7)
        ref = reference(
            inputs_embeds=ref_rows,
            num_loops=depth,
            output_hidden_states=True,
            compute_logits=False,
            qkv_format="thd",
            position_ids=source_positions,
            cu_seqlens=source_offsets,
            max_seqlen=max(_LENGTHS),
        )
        assert isinstance(ref, dict) and ref["hidden_states"] is not None
        ref_loss = _loss(ref["hidden_states"][-1], source_labels)
        ref_loss.backward()
        torch.testing.assert_close(input_h.grad, ref_rows.grad, atol=2e-7, rtol=5e-4)
        for (name, parameter), expected in zip(model.named_parameters(), reference.parameters(), strict=True):
            if parameter.grad is not None:
                dist.all_reduce(parameter.grad)
                dist.all_reduce(expected.grad)
            torch.testing.assert_close(parameter.grad, expected.grad, atol=5e-6, rtol=5e-4, msg=name)
        dist.all_reduce(loss)
        dist.all_reduce(ref_loss)
        torch.testing.assert_close(loss, ref_loss)

        # Underfill on only one member vetoes the local node, not the optimizer step.
        local_meta = PackedRoutingMetadata((98_303,), (0,)) if rank == 1 else metadata
        router.stage(local_meta, step=2, num_loops=depth)
        assert forward(2)["document_routing_plan"] is None

        # Padding that changes the real span on one rank fails before any move.
        router.stage(metadata, step=3, num_loops=depth)
        padding = source_offsets + 1 if rank == 1 else source_offsets
        with pytest.raises(RuntimeError, match="Invalid Dory document admission"):
            forward(3, padding)

        # An unstaged participant joins the same preflight before any node-only metadata.
        if rank != 1:
            router.stage(metadata, step=4, num_loops=depth)
        with pytest.raises(RuntimeError, match="Invalid Dory document staging"):
            forward(4)

        # Even if every rank did stage, a stale step on one replica fails collectively.
        router.stage(metadata, step=5 if rank == 1 else 6, num_loops=depth)
        with pytest.raises(RuntimeError, match="Invalid Dory document staging"):
            forward(6)

        bad_counts = (sum(_LENGTHS), 0, 0, 0)
        invalid_meta = PackedRoutingMetadata(_LENGTHS, bad_counts) if rank == 1 else metadata
        router.stage(invalid_meta, step=7, num_loops=depth)
        with pytest.raises(RuntimeError, match="Invalid Dory document admission"):
            forward(7)

        router.stage(metadata, step=8, num_loops=depth)
        with pytest.raises(RuntimeError, match="Invalid Dory document admission"):
            forward(8, missing_positions=rank == 3)
    finally:
        if router is not None:
            router.close()
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_routed_forward_and_backward(tmp_path: Path) -> None:
    mp.spawn(
        _check_routed_forward,
        args=((tmp_path / "packed-rendezvous").as_uri(),),
        nprocs=8,
    )


def _check_replica_admission(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=20))
    try:
        group = dist.group.WORLD
        assert group is not None
        members = (0, 1, 2, 3)
        # Group 0 has a usable destination plan in each of the first two votes.
        assert _admit(group, 1, _Outcome.DESTINATION if rank < 2 else _Outcome.UNAVAILABLE, members)
        assert not _admit(group, 2, _Outcome.DESTINATION if rank < 2 else _Outcome.SOURCE, members)
        with pytest.raises(RuntimeError, match="Invalid Dory document admission"):
            _admit(group, 3, _Outcome.INVALID if rank == 2 else _Outcome.DESTINATION, members)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_replica_source_veto_is_distinct_from_unavailable(tmp_path: Path) -> None:
    mp.spawn(
        _check_replica_admission,
        args=((tmp_path / "admission-rendezvous").as_uri(),),
        nprocs=4,
    )
