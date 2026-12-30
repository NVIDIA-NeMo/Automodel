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

"""Rollout Routing Replay (R3) for MoE policy-gradient training.

In on-policy RL on a Mixture-of-Experts model, the rollout (inference) engine and
the training engine compute the router's top-k expert selection independently.
Numerical differences between the two backends flip a small fraction of routing
decisions per layer, which compounds across layers until most tokens are routed to
a different set of experts than they were during rollout. That mismatch breaks the
importance-sampling assumption behind GRPO/GSPO and destabilizes training.

Routing replay removes the mismatch by capturing the top-k expert *selection* during
one forward pass (the rollout-equivalent forward) and replaying that exact selection
during the training forward. Only the discrete selection is replayed: the router
logits and their softmax/sigmoid are still recomputed from the live router weights,
so the gradient continues to flow into the router. This mirrors Megatron-LM's
``moe_enable_routing_replay`` integration.

Usage::

    from nemo_automodel.components.moe.router_replay import RouterReplay

    # Capture the selection on the rollout-equivalent forward.
    with RouterReplay.record():
        model(batch)
    captured = RouterReplay.collect()  # one tensor per MoE layer, in layer order

    # Replay it on the training forward over the same tokens. Keep the context open
    # through ``backward()``: ``replay`` clears the mode and targets on exit, and with
    # activation checkpointing the gate runs again during the backward recompute, which
    # must see the same replayed selection as the checkpointed forward.
    with RouterReplay.replay(captured):
        loss = model(batch)
        loss.backward()

Each :class:`Gate` constructed with routing replay enabled owns one
:class:`RouterReplay` instance and registers it in a process-global list at
construction time. The global order is the construction order, which matches the
layer order, so ``collect()`` and ``replay()`` line the per-layer tensors up by
position. This assumes single-threaded model construction (the norm for recipe
training); call :meth:`RouterReplay.clear_registry` before building a second
model in the same process.

A looped model runs some layers several times per forward. Such a layer sets
:attr:`RouterReplay.visit` before each run, and its tensor gains a leading visit
dimension, ``[visits, num_tokens, topk]``: one selection per run.
"""

from contextlib import contextmanager
from enum import Enum
from typing import Iterator, List

import torch

__all__ = ["RouterReplayMode", "RouterReplay", "RecomputeReplayDriver", "replay_selection"]


class RouterReplayMode(Enum):
    """Active mode of a :class:`RouterReplay` instance."""

    RECORD = "record"  # Store the freshly computed top-k selection for later replay.
    REPLAY = "replay"  # Override the freshly computed selection with the stored one.


class RouterReplay:
    """Per-gate handle that records or replays a single MoE layer's top-k selection.

    Instances register themselves in a process-global list on construction. The
    static helpers drive every registered instance at once so a caller toggles
    record/replay for the whole model with a single call (or the ``record`` /
    ``replay`` context managers).
    """

    _registry: List["RouterReplay"] = []

    def __init__(self) -> None:
        """Create a handle and register it in construction (i.e. layer) order."""
        self.mode: RouterReplayMode | None = None
        self._recorded_visits: dict[int, torch.Tensor] = {}
        self.target_indices: torch.Tensor | None = None
        # Which run of the layer comes next; a model that runs a layer several times per forward sets it.
        self.visit = 0
        RouterReplay._registry.append(self)

    @property
    def recorded_indices(self) -> torch.Tensor | None:
        """Recorded top-k expert selections, shape ``[num_tokens, topk]`` or ``[visits, num_tokens, topk]``."""
        if not self._recorded_visits:
            return None
        if len(self._recorded_visits) == 1 and 0 in self._recorded_visits:
            return self._recorded_visits[0]
        return torch.stack([self._recorded_visits[visit] for visit in sorted(self._recorded_visits)])

    def apply(self, indices: torch.Tensor) -> torch.Tensor:
        """Record or replay ``indices`` according to the current mode.

        Args:
            indices: The top-k expert indices the gate just selected, shape
                ``[num_tokens, topk]``.

        Returns:
            ``indices`` unchanged when no mode is active or while recording; the
            stored target indices (moved to ``indices.device``) while replaying.
        """
        if self.mode == RouterReplayMode.RECORD:
            # Indices are integer selection ids carrying no gradient; detach so the
            # capture never pins the forward graph. Store per-visit selections in a
            # plain dict instead of concatenating during forward so selective
            # activation checkpointing sees identical aten ops on forward and recompute.
            recorded = indices.detach()
            if self._recorded_visits and next(iter(self._recorded_visits.values())).shape != recorded.shape:
                self._recorded_visits.clear()  # a record of another batch
            self._recorded_visits[self.visit] = recorded
            return indices
        if self.mode == RouterReplayMode.REPLAY:
            if self.target_indices is None:
                raise RuntimeError(
                    "RouterReplay is in REPLAY mode but no target indices were set for this layer. "
                    "Call RouterReplay.replay(indices) / set_replay_indices(...) with one tensor per MoE layer."
                )
            target = self.target_indices.to(indices.device)
            if target.dim() == indices.dim() + 1:
                target = target[self.visit]
            if target.shape != indices.shape:
                raise ValueError(
                    f"Replay indices shape {tuple(target.shape)} does not match the current "
                    f"selection shape {tuple(indices.shape)}; replay must run on the same tokens and topk."
                )
            return target
        return indices

    # -- per-instance state -------------------------------------------------

    def set_target(self, indices: torch.Tensor) -> None:
        """Set the selection to replay for this layer."""
        self.target_indices = indices

    def clear(self) -> None:
        """Drop both the recorded and the target selection for this layer."""
        self._recorded_visits.clear()
        self.target_indices = None

    # -- global control over every registered instance ---------------------

    @staticmethod
    def instances() -> List["RouterReplay"]:
        """Return the registered instances in construction (layer) order."""
        return RouterReplay._registry

    @staticmethod
    def set_mode(mode: RouterReplayMode | None) -> None:
        """Set the mode on every registered instance (``None`` disables replay)."""
        for inst in RouterReplay._registry:
            inst.mode = mode

    @staticmethod
    def set_replay_indices(all_layers_indices: List[torch.Tensor]) -> None:
        """Distribute one selection tensor per layer to the registered instances.

        Args:
            all_layers_indices: One ``[num_tokens, topk]`` tensor per MoE layer, in
                the same order the layers were constructed; ``[visits, num_tokens, topk]``
                for a layer the model runs several times per forward.

        Raises:
            ValueError: If the number of tensors does not match the number of
                registered instances.
        """
        instances = RouterReplay._registry
        if len(all_layers_indices) != len(instances):
            raise ValueError(
                f"Got {len(all_layers_indices)} replay tensors but there are {len(instances)} "
                "registered RouterReplay instances (one per MoE layer)."
            )
        for inst, indices in zip(instances, all_layers_indices):
            inst.set_target(indices)

    @staticmethod
    def collect() -> List[torch.Tensor]:
        """Collect the recorded selection from every registered instance, in layer order.

        Raises:
            RuntimeError: If any instance has no recorded selection (i.e. a forward
                pass was not run under :meth:`record`).
        """
        collected: List[torch.Tensor] = []
        for layer_idx, inst in enumerate(RouterReplay._registry):
            if inst.recorded_indices is None:
                raise RuntimeError(
                    f"RouterReplay instance for layer {layer_idx} has no recorded selection; "
                    "run a forward pass inside `with RouterReplay.record():` before collecting."
                )
            collected.append(inst.recorded_indices)
        return collected

    @staticmethod
    def clear_indices() -> None:
        """Drop recorded and target selections on every registered instance."""
        for inst in RouterReplay._registry:
            inst.clear()

    @staticmethod
    def clear_registry() -> None:
        """Forget every registered instance (use between independently built models)."""
        RouterReplay._registry.clear()

    # -- ergonomic context managers ----------------------------------------

    @classmethod
    @contextmanager
    def record(cls) -> Iterator[None]:
        """Record the top-k selection of every gate for the duration of the block."""
        for inst in cls._registry:
            inst._recorded_visits.clear()
        cls.set_mode(RouterReplayMode.RECORD)
        try:
            yield
        finally:
            cls.set_mode(None)

    @classmethod
    @contextmanager
    def replay(cls, all_layers_indices: List[torch.Tensor]) -> Iterator[None]:
        """Replay ``all_layers_indices`` (one tensor per layer) for the duration of the block.

        Target selections are cleared on exit so a stale replay never leaks into a
        later forward pass. The block must therefore span the whole training step for
        these tokens, including ``loss.backward()``: under activation checkpointing the
        gate is re-run during the backward recompute and must still see the replayed
        selection, otherwise the recomputed dispatch no longer matches the checkpointed
        forward.

        Args:
            all_layers_indices: One ``[num_tokens, topk]`` tensor per MoE layer, in
                the same order the layers were constructed.
        """
        cls.set_replay_indices(all_layers_indices)
        cls.set_mode(RouterReplayMode.REPLAY)
        try:
            yield
        finally:
            cls.set_mode(None)
            for inst in cls._registry:
                inst.target_indices = None

    @classmethod
    @contextmanager
    def drive_recompute(cls) -> Iterator["RecomputeReplayDriver"]:
        """Replay the forward's routing during an activation-checkpointing/pipeline recompute.

        This is the single-step analog of the RL ``record``/``replay`` pair above: instead of a
        rollout forward and a later training forward, the two passes are the forward and its
        activation-checkpoint (or pipeline) recompute *within one training step*. Under activation
        checkpointing the MoE router is re-run during ``backward``; on tie-heavy routing (e.g.
        mask-dense diffusion data) a near-tie can flip on the recompute, changing a per-rank dispatch
        buffer's token count by one and raising ``torch.utils.checkpoint.CheckpointError``. Replaying
        the recorded selection makes the recompute's routing identical to the forward's.

        Gates RECORD their selection during the forward; :meth:`RecomputeReplayDriver.backward` sets
        each gate's recorded selection as its replay target and runs ``backward`` in REPLAY mode.
        Drives every gate built with ``enable_routing_replay=True`` (a no-op otherwise). Correct for
        gradient accumulation because the replay target is refreshed from the freshly recorded
        selection at each ``backward``. Usage::

            with RouterReplay.drive_recompute() as driver:
                loss = model(batch)      # forward: RECORD each gate's top-k selection
                driver.backward(loss)    # backward: REPLAY it during the checkpoint recompute
        """
        cls.set_mode(RouterReplayMode.RECORD)
        try:
            yield RecomputeReplayDriver()
        finally:
            cls.set_mode(None)
            cls.clear_indices()


class RecomputeReplayDriver:
    """Runs ``backward`` with each gate's recorded selection replayed during recompute.

    Created by :meth:`RouterReplay.drive_recompute`; not instantiated directly.
    """

    def backward(self, tensor: torch.Tensor, *args, **kwargs) -> None:
        """Replay the recorded selection during recompute, then run ``tensor.backward(...)``.

        Args:
            tensor: The scalar loss to call ``backward`` on.
            *args: Positional args forwarded to ``tensor.backward``.
            **kwargs: Keyword args forwarded to ``tensor.backward``.
        """
        for inst in RouterReplay.instances():
            inst.target_indices = inst.recorded_indices
        RouterReplay.set_mode(RouterReplayMode.REPLAY)
        try:
            tensor.backward(*args, **kwargs)
        finally:
            RouterReplay.set_mode(RouterReplayMode.RECORD)


def replay_selection(router_replay: RouterReplay | None, indices: torch.Tensor) -> torch.Tensor:
    """Route ``indices`` through ``router_replay`` when routing replay is enabled.

    Returns ``indices`` unchanged when ``router_replay`` is ``None`` (replay disabled)
    or when no mode is active, so the gate's default path is a true no-op.
    """
    if router_replay is None:
        return indices
    return router_replay.apply(indices)
