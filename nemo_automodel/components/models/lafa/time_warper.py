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
# Provenance: adapted from large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   src/lafa/time_warping.py (TimeWarping, lines 13-231)
# Changes: t_min and t_max are fixed at 0 and 1, the only values src/lafa/flow_model.py passes (lines 306-331); the
# data-parallel reduction takes an explicit process group instead of the default one; the sampling methods return
# on the warper's device instead of taking a device argument; state_dict returns a copy of the table; the matplotlib
# plot (lines 233-270) is left out.

"""Lafa's time warper: EMA loss histograms that schedule the flow time ``t``.

Bins split reverse flow time ``1 - t`` (0 is data, 1 is noise) into ``num_bins`` equal widths. Each bin keeps an
exponential moving average of the loss observed at those times; the normalised averages are the density that ``t`` is
sampled from. A per-position warper keeps one histogram per position of a block, so the positions of one block can
share a quantile while each follows its own schedule.

The table lives outside the model's weights. A recipe that holds the warper as an attribute named ``time_warper``
saves it with the checkpoint as ``time_warper.pt``, the file name the original uses, in the original's format. Do
not give that attribute a name containing "loss", "val", "eval" or "test": ``BaseRecipe`` does not save those.
"""

from collections.abc import Mapping
from typing import Literal, NamedTuple, Self, TypedDict

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

# Weight of the old value in each EMA update (time_warping.py line 33).
EMA_DECAY = 0.99
# Floor for a bin's density and mass, so empty or zero-loss bins keep a tiny probability.
_MIN_DENSITY = 1e-12


class LafaTimeWarperState(TypedDict):
    """The warper's state, in the original's ``time_warper.pt`` format.

    ``loss_ema`` is a float32 CPU Tensor of shape [block_size, num_bins] for a per-position warper and [num_bins]
    for a shared one, where ``block_size`` is the number of positions in a block of the noisy half.
    """

    dist: Literal["ema"]
    loss_ema: torch.Tensor


class _Histogram(NamedTuple):
    """One EMA histogram in sampling form: equal bin widths and edges, normalised bin masses and their CDF."""

    widths: torch.Tensor
    edges: torch.Tensor
    mass: torch.Tensor
    cdf: torch.Tensor


class LafaTimeWarper:
    """Sample Lafa's flow time from EMA loss histograms, and update them from observed losses.

    Args:
        num_bins: Number of equal-width bins over reverse time.
        block_size: Positions per block; the number of histograms of a per-position warper.
        per_position: Keep one histogram per block position, rather than one shared histogram.
        device: Device of the table.
    """

    def __init__(
        self, *, num_bins: int, block_size: int, per_position: bool, device: torch.device | str = "cpu"
    ) -> None:
        if num_bins < 1 or block_size < 1:
            raise ValueError(f"num_bins and block_size must be positive, got {num_bins} and {block_size}")
        self.num_bins = num_bins
        self.block_size = block_size
        self.per_position = per_position
        shape = (block_size, num_bins) if per_position else (num_bins,)
        self.loss_ema = torch.ones(shape, device=device, dtype=torch.float32)

    @property
    def device(self) -> torch.device:
        """Device of the table."""
        return self.loss_ema.device

    def to(self, device: torch.device | str) -> Self:
        """Move the table to ``device``."""
        self.loss_ema = self.loss_ema.to(device)
        return self

    def state_dict(self) -> LafaTimeWarperState:
        """Return the table in the original's ``time_warper.pt`` format, as a CPU copy."""
        return {"dist": "ema", "loss_ema": self.loss_ema.detach().to("cpu", copy=True)}

    def load_state_dict(self, state: Mapping[str, torch.Tensor | str]) -> None:
        """Load a table saved by this class or by the original.

        A per-position warper repeats a shared table for every position; a shared warper averages a per-position
        table over the positions. A state without ``dist`` is taken as EMA, as in the original.

        Raises:
            ValueError: If the state is not an EMA table, or the table has the wrong bins, positions or rank, or
                non-finite values.
            TypeError: If ``loss_ema`` is not a tensor.
        """
        kind = state.get("dist", "ema")
        if kind != "ema":
            raise ValueError(f"Only EMA time warper states are supported, got dist={kind!r}")
        if "loss_ema" not in state:
            raise ValueError("The time warper state is missing loss_ema")
        loss_ema = state["loss_ema"]
        if not isinstance(loss_ema, torch.Tensor):
            raise TypeError(f"loss_ema must be a tensor, got {type(loss_ema).__name__}")
        table = loss_ema.detach().to(device=self.device, dtype=torch.float32)
        if table.ndim not in (1, 2) or table.shape[-1] != self.num_bins:
            raise ValueError(f"Expected loss_ema with {self.num_bins} bins, got shape {tuple(table.shape)}")
        if not torch.isfinite(table).all():
            raise ValueError("loss_ema contains non-finite values")
        if self.per_position:
            if table.ndim == 1:
                table = table.repeat(self.block_size, 1)
            elif table.shape[0] != self.block_size:
                raise ValueError(f"Expected {self.block_size} position histograms, got {table.shape[0]}")
        elif table.ndim == 2:
            table = table.mean(dim=0)
        self.loss_ema = table.clone()

    def _histogram(self, loss_row: torch.Tensor) -> _Histogram:
        """Turn one row of the table into bin widths, edges, masses and the CDF over reverse time."""
        widths = torch.full((self.num_bins,), 1.0 / self.num_bins, device=self.device, dtype=torch.float32)
        edges = torch.cat((widths.new_zeros(1), widths.cumsum(dim=0)))
        edges[-1] = 1.0
        density = loss_row.clamp_min(_MIN_DENSITY)
        mass = density / density.sum()
        cdf = torch.cat((mass.new_zeros(1), mass.cumsum(dim=0)))
        cdf[-1] = 1.0
        return _Histogram(widths, edges, mass, cdf)

    def _position_histograms(self) -> list[_Histogram]:
        if not self.per_position:
            raise ValueError("A shared time warper has no per-position histograms")
        return [self._histogram(self.loss_ema[position]) for position in range(self.block_size)]

    def _pooled_histogram(self) -> _Histogram:
        return self._histogram(self.loss_ema.mean(dim=0) if self.per_position else self.loss_ema)

    def _time_at_quantile(self, quantile: torch.Tensor, histogram: _Histogram) -> torch.Tensor:
        """Map quantiles of a histogram to flow time."""
        index = torch.clamp(torch.searchsorted(histogram.cdf, quantile.contiguous()) - 1, 0, self.num_bins - 1)
        fraction = (quantile - histogram.cdf[index]) / histogram.mass[index].clamp_min(_MIN_DENSITY)
        reverse_time = histogram.edges[index] + fraction * histogram.widths[index]
        return (1.0 - reverse_time).clamp(0.0, 1.0)

    def _quantile_at_time(self, t: torch.Tensor, histogram: _Histogram) -> torch.Tensor:
        """Map flow time to its quantile in a histogram."""
        reverse_time = 1.0 - t.clamp(0.0, 1.0)
        index = torch.clamp(torch.searchsorted(histogram.edges, reverse_time.contiguous()) - 1, 0, self.num_bins - 1)
        fraction = (reverse_time - histogram.edges[index]) / histogram.widths[index]
        return (histogram.cdf[index] + fraction * histogram.mass[index]).clamp(0.0, 1.0)

    def _euler_grid(self, num_steps: int, histogram: _Histogram) -> torch.Tensor:
        if num_steps < 1:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        quantiles = torch.linspace(0.0, 1.0, num_steps + 1, device=self.device)
        grid = self._time_at_quantile(quantiles, histogram).sort().values
        grid[0], grid[-1] = 0.0, 1.0
        return grid

    def sample(self, num_samples: int) -> torch.Tensor:
        """Draw ``num_samples`` flow times from the pooled density, with the global torch RNG.

        Returns:
            Times in [0, 1], Tensor of shape [num_samples], on the warper's device.
        """
        quantiles = torch.rand(num_samples, device=self.device)
        return self._time_at_quantile(quantiles, self._pooled_histogram())

    def sample_coupled(self, quantile: torch.Tensor) -> torch.Tensor:
        """Map one quantile per block to a flow time for each of its positions.

        Args:
            quantile: One quantile in [0, 1] per block, Tensor of shape [blocks].

        Returns:
            Times in [0, 1], Tensor of shape [blocks, block_size], on the warper's device.
        """
        quantile = quantile.to(self.device)
        histograms = self._position_histograms()
        return torch.stack([self._time_at_quantile(quantile, histogram) for histogram in histograms], dim=1)

    def coupled_fit_times(self, t: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        """Give each block's anchor position the uniform time ``t``, and the other positions its quantile.

        The anchor position keeps its input time, so every position sees the full time range as the anchors vary
        over blocks.

        Args:
            t: One flow time per block, Tensor of shape [blocks].
            anchor: The anchor position of each block, in ``[0, block_size)``, Long Tensor of shape [blocks].

        Returns:
            Times in [0, 1], Tensor of shape [blocks, block_size], on ``t``'s device.
        """
        if anchor.shape != t.shape:
            raise ValueError(f"t and anchor must have the same shape, got {tuple(t.shape)} and {tuple(anchor.shape)}")
        histograms = self._position_histograms()
        output_device = t.device
        t = t.to(self.device)
        anchor = anchor.to(self.device)
        if ((anchor < 0) | (anchor >= self.block_size)).any():
            raise ValueError(f"anchor positions must lie in [0, {self.block_size})")
        quantile = torch.empty_like(t)
        for position, histogram in enumerate(histograms):
            at_position = anchor == position
            if at_position.any():
                quantile[at_position] = self._quantile_at_time(t[at_position], histogram)
        times = [self._time_at_quantile(quantile, histogram) for histogram in histograms]
        return torch.stack(times, dim=1).to(output_device)

    def grid(self, num_steps: int) -> torch.Tensor:
        """Return an ascending Euler grid from the pooled density, pinned to 0 and 1.

        Returns:
            Times, Tensor of shape [num_steps + 1], on the warper's device.
        """
        return self._euler_grid(num_steps, self._pooled_histogram())

    def grid_per_position(self, num_steps: int) -> torch.Tensor:
        """Return one ascending Euler grid per position, pinned to 0 and 1.

        Returns:
            Times, Tensor of shape [block_size, num_steps + 1], on the warper's device.
        """
        histograms = self._position_histograms()
        return torch.stack([self._euler_grid(num_steps, histogram) for histogram in histograms], dim=0)

    def _bin_statistics(self, t: torch.Tensor, losses: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the sample count and loss sum of each bin."""
        counts = torch.zeros(self.num_bins, device=self.device, dtype=torch.float32)
        sums = torch.zeros_like(counts)
        if t.numel():
            reverse_time = (1.0 - t.detach().reshape(-1).to(self.device).float()).clamp(0.0, 1.0)
            index = (reverse_time * self.num_bins).long().clamp_(0, self.num_bins - 1)
            losses = losses.detach().reshape(-1).to(self.device, dtype=torch.float32)
            counts.scatter_add_(0, index, torch.ones_like(losses))
            sums.scatter_add_(0, index, losses)
        return counts, sums

    @torch.no_grad()
    def update(
        self,
        t: torch.Tensor,
        losses: torch.Tensor,
        *,
        position: int | None,
        process_group: ProcessGroup | None,
    ) -> None:
        """Move each bin that received samples toward their mean loss, by EMA.

        With a process group, the per-bin counts and loss sums are summed over its ranks first, so every rank
        updates the same bins by the same amount. Every rank must then call this in the same order, including ranks
        with no samples, or the reduction deadlocks.

        Args:
            t: Flow times of the samples, Tensor of any shape.
            losses: The loss of each sample, Tensor with as many elements as ``t``.
            position: The block position the samples belong to; required for a per-position warper and ``None``
                for a shared one.
            process_group: The data-parallel group whose ranks share the histograms, or ``None`` for one process.
        """
        if self.per_position != (position is not None):
            raise ValueError("position must be given for a per-position time warper, and only for one")
        if position is not None and not 0 <= position < self.block_size:
            raise ValueError(f"position must lie in [0, {self.block_size}), got {position}")
        if t.numel() != losses.numel():
            raise ValueError(f"t and losses must have as many elements, got {t.numel()} and {losses.numel()}")
        row = self.loss_ema if position is None else self.loss_ema[position]
        counts, sums = self._bin_statistics(t, losses)
        if process_group is not None:
            packed = torch.stack((counts, sums))
            dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=process_group)
            counts, sums = packed[0], packed[1]
        seen = counts > 0
        if seen.any():
            mean_loss = sums[seen] / counts[seen]
            row[seen] = EMA_DECAY * row[seen] + (1.0 - EMA_DECAY) * mean_loss
