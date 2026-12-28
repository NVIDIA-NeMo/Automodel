# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole-document routing for the Dory packed training path."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from enum import IntEnum
from itertools import accumulate
from logging import getLogger

import numpy as np
import torch
import torch.distributed as dist

from ._routing_label_plan import _solve
from ._routing_phase_plan import TOKENS

logger = getLogger(__name__)
_NODE_SIZE = 8


@dataclass(frozen=True)
class PackedRoutingMetadata:
    """CPU metadata for a packed training batch, in source document order.

    Args:
        lengths: Number of unpadded rows in each document after modality expansion.
        supervised_counts: Number of supervised rows after next-token shifting and
            masking, one count per document in ``lengths``.
    """

    lengths: tuple[int, ...]
    supervised_counts: tuple[int, ...]


@dataclass(frozen=True)
class _Permutation:
    pack: torch.Tensor
    unpack: torch.Tensor
    send: tuple[int, ...]
    receive: tuple[int, ...]

    def to(self, device: torch.device) -> "_Permutation":
        return replace(
            self, pack=self.pack.to(device, non_blocking=True), unpack=self.unpack.to(device, non_blocking=True)
        )


class _Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows: torch.Tensor, plan: "PackedDocumentPlan") -> torch.Tensor:
        """Exchange the decoder input.

        Args:
            ctx: Autograd context for the inverse exchange.
            rows: Source-ordered decoder inputs ``[tokens, hidden]``.
            plan: Routing geometry on the same device as rows.

        Returns:
            Destination-ordered decoder inputs ``[tokens, hidden]``.
        """
        ctx.plan = plan
        return plan._exchange(rows, plan._forward)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Return the gradient to its source document order.

        Args:
            ctx: Autograd context containing the forward geometry.
            grad: Destination-ordered cotangent ``[tokens, hidden]``.

        Returns:
            Source-ordered cotangent ``[tokens, hidden]`` and no gradient for the plan.
        """
        return ctx.plan._exchange(grad, ctx.plan._reverse), None


@dataclass(frozen=True, kw_only=True)
class PackedDocumentPlan:
    """One node's destination-owned loss placement, materialized on this rank.

    Offsets are int32 document boundaries, and positions are int64 token positions
    that restart at zero in each document. Public tensor attributes describe the
    destination order and must be treated as read-only. Both orders have the same
    local token count. Deep documents precede shallow documents at the destination.
    """

    offsets: torch.Tensor
    positions: torch.Tensor
    longest: int
    deep_docs: int
    deep_tokens: int
    deep_longest: int
    deep_loops: int
    destination_supervised: int
    _source_offsets: torch.Tensor
    _source_positions: torch.Tensor
    _group: dist.ProcessGroup
    _forward: _Permutation
    _reverse: _Permutation

    def _to(self, device: torch.device) -> "PackedDocumentPlan":
        return replace(
            self,
            offsets=self.offsets.to(device, non_blocking=True),
            positions=self.positions.to(device, non_blocking=True),
            _source_offsets=self._source_offsets.to(device, non_blocking=True),
            _source_positions=self._source_positions.to(device, non_blocking=True),
            _forward=self._forward.to(device),
            _reverse=self._reverse.to(device),
        )

    def _exchange(self, rows: torch.Tensor, permutation: _Permutation) -> torch.Tensor:
        """Exchange any source- or destination-ordered values with the node group.

        Args:
            rows: Values with tokens on axis zero. Other axes are unchanged.
            permutation: Pack and unpack buffers on the same device as rows.

        Returns:
            Values permuted and exchanged along the token axis with the same shape.
        """
        packed = rows.index_select(0, permutation.pack)
        result = torch.empty_like(packed)
        dist.all_to_all_single(result, packed, list(permutation.receive), list(permutation.send), group=self._group)
        return result.index_select(0, permutation.unpack)

    def move(self, rows: torch.Tensor) -> torch.Tensor:
        """Route decoder inputs while preserving the inverse exchange in backward.

        Args:
            rows: Source-ordered decoder input ``[tokens, hidden]``. Every rank in
                this node plan must call with the same dtype and hidden size.

        Returns:
            Destination-ordered ``[tokens, hidden]`` with the input dtype and device.
        """
        # Every participant must run the inverse exchange, even if its encoder was frozen.
        if torch.is_grad_enabled() and not rows.requires_grad:
            rows = rows.detach().requires_grad_()
        return _Exchange.apply(rows, self)

    def move_labels(self, targets: torch.Tensor) -> torch.Tensor:
        """Move already-shifted labels using the same placement as decoder rows.

        Args:
            targets: One integer target per source row, including ignored entries
                (e.g. -100), as ``[tokens]`` or ``[1, tokens]``. All ranks in this
                node plan must call in the same order.

        Returns:
            Destination-ordered ``[tokens]`` targets, with the source dtype and device.
        """
        if targets.numel() != self._source_positions.numel():
            raise ValueError("Packed target count must equal the source row count")
        return self._exchange(targets.reshape(-1), self._forward)


def _offsets(lengths: tuple[int, ...]) -> torch.Tensor:
    return torch.tensor(tuple(accumulate(lengths, initial=0)), dtype=torch.int32, device="cpu")


def _positions(lengths: tuple[int, ...]) -> torch.Tensor:
    return torch.from_numpy(np.concatenate([np.arange(length, dtype=np.int64) for length in lengths]))


def _build_plan(
    metadata: tuple[PackedRoutingMetadata, ...],
    depths: tuple[int, ...],
    destinations: tuple[tuple[int, ...], ...],
    group: dist.ProcessGroup,
) -> PackedDocumentPlan:
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    if len(metadata) != size or len(depths) != size or len(destinations) != size:
        raise ValueError("Routing geometry must cover every node rank")
    for meta, owners in zip(metadata, destinations, strict=True):
        if len(meta.lengths) != len(owners) or any(not 0 <= owner < size for owner in owners):
            raise ValueError("Every document must have one owner in the node group")

    lengths = tuple(meta.lengths for meta in metadata)
    docs = [(source, index) for source, pack in enumerate(lengths) for index in range(len(pack))]
    by_receiver: list[list[tuple[int, int]]] = [[] for _ in lengths]
    for source, index in docs:
        by_receiver[destinations[source][index]].append((source, index))
    for source_rank, incoming in enumerate(by_receiver):
        rows = sum(lengths[source][index] for source, index in incoming)
        deep_rows = sum(lengths[source][index] for source, index in incoming if depths[source] > 1)
        if rows != sum(lengths[source_rank]) or rows % 16 or deep_rows % 16:
            raise ValueError("Routing must retain each rank's row count and a 16-row-aligned deep prefix")

    sends = sorted(range(len(lengths[rank])), key=destinations[rank].__getitem__)
    receives = by_receiver[rank]
    local_order = sorted(range(len(receives)), key=lambda index: -depths[receives[index][0]])
    local_docs = [receives[index] for index in local_order]
    local_lengths = tuple(lengths[source][index] for source, index in local_docs)
    deep = [lengths[source][index] for source, index in local_docs if depths[source] > 1]
    source_starts = tuple(accumulate(lengths[rank], initial=0))
    received_starts = tuple(accumulate((lengths[source][index] for source, index in receives), initial=0))
    pack = torch.from_numpy(np.concatenate([np.arange(source_starts[i], source_starts[i + 1]) for i in sends]))
    unpack = torch.from_numpy(
        np.concatenate([np.arange(received_starts[i], received_starts[i + 1]) for i in local_order])
    )
    sent = tuple(sum(lengths[rank][i] for i in sends if destinations[rank][i] == peer) for peer in range(size))
    received = tuple(sum(lengths[source][i] for source, i in receives if source == peer) for peer in range(size))
    return PackedDocumentPlan(
        offsets=_offsets(local_lengths),
        positions=_positions(local_lengths),
        longest=max(local_lengths),
        deep_docs=len(deep),
        deep_tokens=sum(deep),
        deep_longest=max(deep, default=0),
        deep_loops=max(depths),
        destination_supervised=sum(metadata[source].supervised_counts[i] for source, i in local_docs),
        _source_offsets=_offsets(lengths[rank]),
        _source_positions=_positions(lengths[rank]),
        _group=group,
        _forward=_Permutation(pack, unpack, sent, received),
        _reverse=_Permutation(unpack.argsort(), pack.argsort(), received, sent),
    )


class _Outcome(IntEnum):
    UNAVAILABLE = 0
    SOURCE = 1
    DESTINATION = 2
    INVALID = 3


@dataclass(frozen=True)
class _NodeResult:
    outcome: _Outcome
    plan: PackedDocumentPlan | None = None


def _gather(record: torch.Tensor, group: dist.ProcessGroup) -> list[torch.Tensor]:
    """Gather a fixed-size control record in group-rank order.

    Args:
        record: CPU integer metadata shared by this rank, flattened.
        group: The control group, with identical record size across its members.

    Returns:
        One tensor with the same layout per group member.
    """
    peers = [torch.empty_like(record) for _ in range(dist.get_world_size(group))]
    dist.all_gather(peers, record, group=group)
    return peers


def _admit(
    group: dist.ProcessGroup, step: int, outcome: _Outcome, members: tuple[int, ...], *, stage: str = "admission"
) -> bool:
    local = (step, dist.get_rank(), int(outcome))
    vote = torch.tensor(local, dtype=torch.int64, device="cpu")
    records = [tuple(peer.tolist()) for peer in _gather(vote, group)]
    if records[dist.get_rank(group)] != local or any(
        peer_step != step or peer_rank != rank or peer_outcome not in range(int(_Outcome.INVALID))
        for rank, (peer_step, peer_rank, peer_outcome) in zip(members, records, strict=True)
    ):
        raise RuntimeError(f"Invalid Dory document {stage} at step {step}: {records}")
    # An ineligible shard may retain its own source order during whole-pack execution.
    # A solver choosing source-owned loss is a separate veto of destination routing.
    return all(record[2] != _Outcome.SOURCE for record in records)


class PackedDocumentRouter:
    """Plan packed Dory training routes over setup-owned process groups.

    The calibrated profile uses eight node ranks and 98,304 unpadded positions
    per rank. Stage one local proposal per optimizer step on every data rank
    and consume it once in the model. Each node gathers the same metadata and
    only its leader runs the label-aware search.

    Args:
        node_group: Communication group used to exchange activations and labels.
        node_control_group: Gloo mirror of the node group, with identical rank order.
        data_group: Data-parallel communication group for the model update.
        admission_group: Gloo mirror of the data group, with identical rank order.
        packed_positions: Expected real positions per rank for this profile.
    """

    def __init__(
        self,
        *,
        node_group: dist.ProcessGroup,
        node_control_group: dist.ProcessGroup,
        data_group: dist.ProcessGroup,
        admission_group: dist.ProcessGroup,
        packed_positions: int = TOKENS,
    ) -> None:
        if packed_positions != TOKENS:
            raise ValueError(f"Dory routing is calibrated for {TOKENS:,} packed positions")
        self._positions = packed_positions
        self._node_ranks = tuple(dist.get_process_group_ranks(node_group))
        self._data_ranks = tuple(dist.get_process_group_ranks(data_group))
        if len(self._node_ranks) != _NODE_SIZE or not set(self._node_ranks) <= set(self._data_ranks):
            raise ValueError("Dory routing needs eight node ranks that belong to the model data group")
        for group, ranks in ((node_control_group, self._node_ranks), (admission_group, self._data_ranks)):
            if (
                dist.get_backend(group) != "gloo"
                or tuple(dist.get_process_group_ranks(group)) != ranks
                or dist.get_rank() not in ranks
            ):
                raise ValueError(
                    "Dory routing control groups must mirror the exact ranks and order of their data groups"
                )
        self._node_group = node_group
        self._node_control_group = node_control_group
        self._admission_group = admission_group
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dory-document-plan")
        self._pending: tuple[int, int, Future[_NodeResult]] | None = None
        self._last_step = -1

    def stage(self, metadata: PackedRoutingMetadata | None, *, step: int, num_loops: int) -> None:
        """Stage this rank's proposal before its packed decoder forward.

        Args:
            metadata: This batch's CPU lengths and supervision, or ``None`` for an
                unsupported pack. Partial packs of otherwise valid lengths also
                keep their source order.
            step: Current optimizer step. All members must stage the same step.
            num_loops: Recurrence depth originally assigned to this rank.
        """
        if self._pending is not None:
            raise RuntimeError("The preceding Dory document plan was not consumed")
        step = step if type(step) is int and 0 <= step < 2**63 else -1
        num_loops = num_loops if type(num_loops) is int and 1 <= num_loops <= 4 else 0
        current = step > self._last_step
        self._pending = (step, num_loops, self._pool.submit(self._plan_node, metadata, step, num_loops, current))

    def close(self) -> None:
        """Drain outstanding planning work. The caller owns the process groups."""
        self._pool.shutdown()
        self._pending = None

    def _plan_node(
        self, metadata: PackedRoutingMetadata | None, step: int, num_loops: int, current: bool
    ) -> _NodeResult:
        # A missing or stale stage must be visible before peers enter node-only collectives.
        _admit(
            self._admission_group,
            step,
            _Outcome.DESTINATION if current else _Outcome.INVALID,
            self._data_ranks,
            stage="staging",
        )
        outcome = _Outcome.UNAVAILABLE
        if metadata is not None:
            if (
                not metadata.lengths
                or len(metadata.lengths) != len(metadata.supervised_counts)
                or any(
                    type(length) is not int or type(count) is not int or not 0 <= count <= length or length <= 0
                    for length, count in zip(metadata.lengths, metadata.supervised_counts, strict=True)
                )
            ):
                outcome = _Outcome.INVALID
            elif sum(metadata.lengths) == self._positions:
                outcome = _Outcome.DESTINATION

        local = torch.tensor(
            (step, dist.get_rank(), num_loops, int(outcome), len(metadata.lengths) if metadata else 0),
            dtype=torch.int64,
            device="cpu",
        )
        group = self._node_control_group
        records = [peer.tolist() for peer in _gather(local, group)]
        if any(
            (peer_step, peer_rank) != (step, rank) or not 1 <= depth <= 4 or state == _Outcome.INVALID
            for rank, (peer_step, peer_rank, depth, state, _) in zip(self._node_ranks, records, strict=True)
        ):
            return _NodeResult(_Outcome.INVALID)
        if any(record[3] == _Outcome.UNAVAILABLE for record in records):
            return _NodeResult(_Outcome.UNAVAILABLE)
        depths = tuple(record[2] for record in records)
        if depths != (1,) * _NODE_SIZE and (depths.count(1) != 1 or len(set(depths)) != 2):
            return _NodeResult(_Outcome.INVALID)

        assert metadata is not None
        width = max(record[4] for record in records)
        payload = torch.zeros((2, width), dtype=torch.int64, device="cpu")
        length_count = len(metadata.lengths)
        payload[:, :length_count] = torch.tensor(
            (metadata.lengths, metadata.supervised_counts), dtype=torch.int64, device="cpu"
        )
        all_metadata = tuple(
            PackedRoutingMetadata(tuple(peer[:count].tolist()), tuple(peer[width : width + count].tolist()))
            for peer, count in zip(_gather(payload.flatten(), group), (record[4] for record in records), strict=True)
        )
        response = torch.zeros(1 + sum(record[4] for record in records), dtype=torch.int64, device="cpu")
        if dist.get_rank(group) == 0:
            try:
                placement = _solve(
                    tuple(item.lengths for item in all_metadata),
                    depths,
                    tuple(item.supervised_counts for item in all_metadata),
                )
                response[0] = _Outcome.DESTINATION if placement.destination_loss else _Outcome.SOURCE
                response[1:] = torch.tensor(
                    [owner for pack in placement.destinations for owner in pack], dtype=torch.int64, device="cpu"
                )
            except Exception:
                # Every node member must receive the same result and reach replica admission.
                logger.exception("Dory document placement failed on its node leader at step %d", step)
                response[0] = _Outcome.INVALID
        dist.broadcast(response, group=group, group_src=0)
        decision = _Outcome(int(response[0]))
        if decision != _Outcome.DESTINATION:
            return _NodeResult(decision)
        destinations = tuple(tuple(part.tolist()) for part in response[1:].split([r[4] for r in records]))
        try:
            return _NodeResult(decision, _build_plan(all_metadata, depths, destinations, self._node_group))
        except ValueError:
            logger.exception("Invalid Dory document placement at step %d", step)
            return _NodeResult(_Outcome.INVALID)

    def _finish(
        self,
        *,
        step: int,
        num_loops: int,
        positions: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
        padded_offsets: torch.Tensor | None = None,
        rows: torch.Tensor | None = None,
    ) -> PackedDocumentPlan | None:
        """Consume the proposal and agree on routing before any tensor exchange.

        Args:
            step: Optimizer step being executed.
            num_loops: Original recurrence depth of this rank.
            positions: Source positions ``[tokens]``, restarting at zero for each document.
            offsets: Source document offsets ``[documents + 1]``, if available.
            padded_offsets: Padded document offsets ``[documents + 1]``, if supplied.
            rows: Decoder input ``[tokens, hidden]``, whose device will hold the plan.
                Omit to signal malformed packed forward arguments.

        Returns:
            The device-ready placement, or ``None`` when this rank keeps the source layout.
        """
        step = step if type(step) is int and 0 <= step < 2**63 else -1
        result = _NodeResult(_Outcome.INVALID)
        pending, self._pending = self._pending, None
        if pending is None:
            # Match the first collective of peers that staged this step. All ranks abort there.
            _admit(self._admission_group, step, _Outcome.INVALID, self._data_ranks, stage="staging")
        else:
            staged_step, staged_depth, future = pending
            result = future.result()
            if rows is None or positions is None or (staged_step, staged_depth) != (step, num_loops):
                result = _NodeResult(_Outcome.INVALID)
        plan = result.plan
        if plan is not None and rows is not None and positions is not None:
            plan = plan._to(rows.device)
            if (
                rows.ndim != 2
                or rows.shape[0] != self._positions
                or offsets is None
                or offsets.device != rows.device
                or positions.device != rows.device
                or not torch.equal(offsets, plan._source_offsets)
                or (
                    padded_offsets is not None
                    and (padded_offsets.device != rows.device or not torch.equal(padded_offsets, offsets))
                )
                or not torch.equal(positions, plan._source_positions)
            ):
                result = _NodeResult(_Outcome.INVALID)
        route = _admit(self._admission_group, step, result.outcome, self._data_ranks)
        self._last_step = step
        return plan if route else None
