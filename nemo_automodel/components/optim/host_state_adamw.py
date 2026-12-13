# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""AdamW with its FP32 state in host memory, stepped on the GPU one slice at a time.

Full fine-tuning in BF16 with FP32 master weights takes 16 bytes per weight: 4 for the weight and its gradient and
12 for the master weight and the two Adam moments. :class:`HostStateAdamW` serves one GPU that holds the first 4
but not all 16.

- The model's weights and gradients stay on the GPU in the model's dtype, so the forward and backward passes are
  untouched.
- The FP32 master weight and both moments of every parameter live in host memory (12 bytes per weight), optionally
  bound to one NUMA node and registered with CUDA as pinned memory.
- ``step()`` copies the state to the GPU a slice at a time, runs ``torch.optim.AdamW(fused=True)`` on the slice's
  master weights with the slice's gradient cast to FP32, writes the master weights back into the model's weights
  in the model's dtype, and copies the slice's state back to the host. Two staging sets and two side streams let
  the next slice arrive and the previous one leave while a slice steps.

AdamW is elementwise, so a slice of a tensor is updated exactly as the whole tensor would be: on CUDA the master
weights and moments are bit-identical to ``torch.optim.AdamW(fused=True)`` stepping FP32 copies of the weights.
The gradient is read after the caller's scaling and clipping, as any optimizer reads it.

With ``resident_gib`` set, the state of the largest tensors that fit in the GPU's free memory moves to the GPU
after the first step, when the forward and backward passes have reached their peak memory. Those tensors then step
in place, without the copies.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import logging
import math
import mmap
import os
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from itertools import chain
from typing import NamedTuple, overload

import torch
from torch.distributed.tensor import DTensor
from torch.optim.optimizer import ParamsT, StateDict

logger = logging.getLogger(__name__)

_STATE_KEYS = ("master", "exp_avg", "exp_avg_sq")
_PARAM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_FP32_BYTES = 4
_STATE_BYTES_PER_WEIGHT = len(_STATE_KEYS) * _FP32_BYTES
_GIB = 2**30

_MPOL_BIND = 2
# mbind(2) has no glibc wrapper outside libnuma, so it is called by syscall number.
_MBIND_SYSCALL = {"aarch64": 235, "x86_64": 237}
_MBIND_NODE_BITS = 64


def _bind_to_numa_node(address: int, length: int, node: int) -> None:
    """Bind the pages of a fresh mapping to one NUMA node with ``mbind(2)`` and ``MPOL_BIND``.

    Args:
        address: Page-aligned start address of the mapping.
        length: Length of the mapping in bytes.
        node: NUMA node the pages must come from, in ``[0, 64)``.

    Raises:
        OSError: If no ``mbind`` syscall number is known for the machine, or the call fails.
    """
    syscall_number = _MBIND_SYSCALL.get(platform.machine())
    if syscall_number is None:
        raise OSError(f"numa_node is not supported on {platform.machine()}: no mbind syscall number is known")
    libc = ctypes.CDLL(None, use_errno=True)
    node_mask = (ctypes.c_ulong * 1)(1 << node)
    result = libc.syscall(
        ctypes.c_long(syscall_number),
        ctypes.c_void_p(address),
        ctypes.c_ulong(length),
        ctypes.c_int(_MPOL_BIND),
        node_mask,
        ctypes.c_ulong(_MBIND_NODE_BITS + 1),
        ctypes.c_uint(0),
    )
    if result != 0:
        code = ctypes.get_errno()
        hint = " (Docker's default seccomp profile allows mbind only with CAP_SYS_NICE)" if code == errno.EPERM else ""
        raise OSError(code, f"mbind to NUMA node {node} failed: {os.strerror(code)}{hint}")


class _HostBuffer:
    """FP32 host storage of one state tensor of one parameter.

    On Linux the storage is an anonymous private mapping, which the kernel hands out zero-filled. It is bound to
    ``numa_node`` before any page is touched and, when ``pin`` is set, registered with CUDA in place, which pins it
    without the size rounding of PyTorch's pinned allocator. On other platforms, and for an empty tensor, the
    storage is an ordinary zero tensor.

    Attributes:
        tensor: Tensor of shape [numel] in FP32 on the CPU that views the storage; ``None`` after ``release()``.
    """

    def __init__(self, numel: int, *, numa_node: int | None, pin: bool) -> None:
        """Allocate zero-filled storage for ``numel`` FP32 values.

        Args:
            numel: Number of FP32 values.
            numa_node: NUMA node to bind the storage to, or ``None`` for no binding.
            pin: Whether to register the storage with CUDA as pinned memory.

        Raises:
            OSError: If binding to ``numa_node`` fails.
            RuntimeError: If CUDA refuses to register the storage.
        """
        self._mapping: mmap.mmap | None = None
        self._registered = False
        self.tensor: torch.Tensor | None
        nbytes = numel * _FP32_BYTES
        if nbytes == 0 or not sys.platform.startswith("linux"):
            self.tensor = torch.zeros(numel, dtype=torch.float32)
            return
        self._mapping = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        # Transparent huge pages are a hint; a kernel without them serves ordinary pages.
        with contextlib.suppress(OSError):
            self._mapping.madvise(mmap.MADV_HUGEPAGE)
        self.tensor = torch.frombuffer(self._mapping, dtype=torch.float32, count=numel)
        if numa_node is not None:
            _bind_to_numa_node(self.tensor.data_ptr(), nbytes, numa_node)
        if pin:
            cudart = torch.cuda.cudart()
            result = cudart.cudaHostRegister(self.tensor.data_ptr(), nbytes, 0)
            if result != cudart.cudaError.success:
                raise RuntimeError(
                    f"cudaHostRegister of {nbytes} bytes at {self.tensor.data_ptr():#x} failed with CUDA error "
                    f"{int(result)}"
                )
            self._registered = True

    def _unregister(self) -> None:
        """Remove the CUDA registration, which CUDA keeps by address until it is removed."""
        if self._registered and self.tensor is not None:
            torch.cuda.cudart().cudaHostUnregister(self.tensor.data_ptr())
        self._registered = False

    def release(self) -> bool:
        """Unregister the storage and give its memory back.

        The caller must hold no other reference to ``tensor``.

        Returns:
            ``False`` if another reference still exports the mapping; the memory is then returned when that
            reference goes.
        """
        self._unregister()
        self.tensor = None
        if self._mapping is not None:
            try:
                self._mapping.close()
            except BufferError:
                return False
            self._mapping = None
        return True

    def __del__(self) -> None:
        # A new mapping at the same address would be refused while the old registration stands.
        # At interpreter shutdown the CUDA runtime may already be gone.
        with contextlib.suppress(Exception):
            self._unregister()


@dataclass(frozen=True, eq=False)
class _Piece:
    """A run of consecutive elements of one parameter inside one slice.

    Attributes:
        group: Index of the parameter's group in ``param_groups``.
        param: The parameter, a contiguous tensor of arbitrary shape on the optimizer's device.
        start: First element of the run in the flattened parameter.
        end: One past the last element of the run in the flattened parameter.
        offset: First element of the run in the slice's staging tensors.
    """

    group: int
    param: torch.Tensor
    start: int
    end: int
    offset: int


class _StagedPiece(NamedTuple):
    """The FP32 tensors AdamW updates for one piece, each of shape [end - start] on the optimizer's device."""

    master: torch.Tensor
    exp_avg: torch.Tensor
    exp_avg_sq: torch.Tensor
    step_count: torch.Tensor  # scalar: the number of updates the parameter has received


@dataclass(frozen=True)
class _CopyStreams:
    """CUDA streams and events that order the state copies around the update of a slice.

    Attributes:
        to_gpu: Stream of the host-to-GPU copies.
        to_host: Stream of the GPU-to-host copies.
        loaded: Per staging set, recorded when a slice's state has arrived on the GPU.
        computed: Per staging set, recorded when a slice has been updated.
        free: Per staging set, recorded when a slice's state has left for the host.
    """

    to_gpu: torch.cuda.Stream
    to_host: torch.cuda.Stream
    loaded: tuple[torch.cuda.Event, torch.cuda.Event]
    computed: tuple[torch.cuda.Event, torch.cuda.Event]
    free: tuple[torch.cuda.Event, torch.cuda.Event]


class HostStateAdamW(torch.optim.Optimizer):
    """AdamW over FP32 master weights that are held in host memory together with the moments.

    The update is ``torch.optim.AdamW(fused=True)`` on FP32 master weights; see the module docstring. The optimizer
    is for one process and one device. Build it after the weights are loaded and placed: at the first step every
    weight must equal the cast of the master weight copied from it at construction.

    ``state_dict()`` carries, per parameter, ``master``, ``exp_avg`` and ``exp_avg_sq`` as FP32 tensors of shape
    [numel] and the scalar ``step``, so a checkpoint grows by 12 bytes per weight.
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        *,
        slice_elems: int = 2**28,
        numa_node: int | None = None,
        pin: bool = True,
        resident_gib: float | None = 0.0,
        resident_margin_gib: float = 8.0,
    ) -> None:
        """Copy every weight into an FP32 master weight in host memory and plan the slices.

        Args:
            params: Parameters or parameter-group dicts. Every parameter is a contiguous tensor of arbitrary shape
                in BF16, FP16 or FP32, all on one device, and not a ``DTensor``.
            lr: Learning rate.
            betas: Coefficients of the running averages of the gradient and its square.
            eps: Term added to the denominator.
            weight_decay: Decoupled weight decay.
            slice_elems: Weights per slice. The GPU holds two staging sets of four FP32 tensors of this length:
                32 bytes per element, 8 GiB at the default.
            numa_node: Host NUMA node to bind the state to, or ``None`` for no binding. Linux only.
            pin: Register the host state with CUDA as pinned memory when the parameters are on a CUDA device.
            resident_gib: GiB of state that may move to the GPU after the first step. ``0`` keeps all of it in
                host memory; ``None`` moves as much as the free memory takes.
            resident_margin_gib: GiB of the GPU's free memory left untouched when state moves to the GPU.

        Raises:
            ValueError: If an argument is out of range, or the parameters are on several devices, on the meta
                device, sharded, non-contiguous or of an unsupported dtype.
        """
        if slice_elems <= 0:
            raise ValueError(f"slice_elems must be positive, got {slice_elems}")
        if resident_gib is not None and resident_gib < 0:
            raise ValueError(f"resident_gib must be None or non-negative, got {resident_gib}")
        if resident_margin_gib < 0:
            raise ValueError(f"resident_margin_gib must be non-negative, got {resident_margin_gib}")
        if numa_node is not None:
            if not sys.platform.startswith("linux"):
                raise ValueError("numa_node is supported on Linux only")
            if not 0 <= numa_node < _MBIND_NODE_BITS:
                raise ValueError(f"numa_node must be in [0, {_MBIND_NODE_BITS}), got {numa_node}")
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})

        parameters = [param for group in self.param_groups for param in group["params"]]
        devices = {param.device for param in parameters}
        if len(devices) != 1:
            raise ValueError(f"HostStateAdamW needs every parameter on one device, got {sorted(map(str, devices))}")
        self._device = devices.pop()
        if self._device.type == "meta":
            raise ValueError("HostStateAdamW must be built after the weights are loaded: the parameters are meta")
        for param in parameters:
            if isinstance(param, DTensor):
                raise ValueError("HostStateAdamW does not support sharded (DTensor) parameters")
            if param.dtype not in _PARAM_DTYPES:
                raise ValueError(f"HostStateAdamW does not support a {param.dtype} parameter")
            if not param.is_contiguous():
                raise ValueError(f"HostStateAdamW needs contiguous parameters, got shape {tuple(param.shape)}")

        self._slice_elems = slice_elems
        self._resident_limit_bytes = math.inf if resident_gib is None else resident_gib * _GIB
        self._resident_margin_bytes = resident_margin_gib * _GIB
        on_cuda = self._device.type == "cuda"
        pin = pin and on_cuda

        started = time.perf_counter()
        self._buffers: dict[torch.Tensor, list[_HostBuffer]] = {}
        self._resident: set[torch.Tensor] = set()
        for param in parameters:
            buffers = [_HostBuffer(param.numel(), numa_node=numa_node, pin=pin) for _ in _STATE_KEYS]
            self._buffers[param] = buffers
            state = self.state[param]
            for key, buffer in zip(_STATE_KEYS, buffers, strict=True):
                state[key] = buffer.tensor
            state["step"] = torch.zeros((), dtype=torch.float32)
            # BF16 and FP16 values are exact in FP32, so the master weight starts as the weight itself.
            flat = param.detach().view(-1)
            for first in range(0, flat.numel(), slice_elems):
                state["master"][first : first + slice_elems].copy_(flat[first : first + slice_elems].float())

        self._slices = self._plan_slices()
        capacity = max((sum(piece.end - piece.start for piece in pieces) for pieces in self._slices), default=0)
        self._staging = [
            {key: torch.empty(capacity, dtype=torch.float32, device=self._device) for key in (*_STATE_KEYS, "grad")}
            for _ in range(2)
        ]
        self._step_counts = [
            [torch.zeros((), dtype=torch.float32, device=self._device) for _ in pieces] for pieces in self._slices
        ]
        self._streams: _CopyStreams | None = None
        if on_cuda:
            self._streams = _CopyStreams(
                to_gpu=torch.cuda.Stream(self._device),
                to_host=torch.cuda.Stream(self._device),
                loaded=(torch.cuda.Event(), torch.cuda.Event()),
                computed=(torch.cuda.Event(), torch.cuda.Event()),
                free=(torch.cuda.Event(), torch.cuda.Event()),
            )
        self._first_step_done = False

        numel = sum(param.numel() for param in parameters)
        logger.info(
            "HostStateAdamW: %d tensors on %s, %d weights; %.1f GiB of FP32 state in host memory (NUMA node %s, %s) "
            "built in %.1f s; %d slices of up to %d weights, %.1f GiB of staging on the device",
            len(parameters),
            self._device,
            numel,
            _STATE_BYTES_PER_WEIGHT * numel / _GIB,
            numa_node,
            "pinned" if pin else "not pinned",
            time.perf_counter() - started,
            len(self._slices),
            capacity,
            2 * 4 * _FP32_BYTES * capacity / _GIB,
        )

    def _plan_slices(self) -> list[list[_Piece]]:
        """Cut the elements of every parameter, in group order, into slices of at most ``slice_elems`` elements.

        Returns:
            The slices in the order they step. A parameter larger than what is left of a slice continues in the
            next one, and a slice may hold pieces of several parameters.
        """
        slices: list[list[_Piece]] = []
        current: list[_Piece] = []
        fill = 0
        for group_index, group in enumerate(self.param_groups):
            for param in group["params"]:
                start, numel = 0, param.numel()
                while start < numel:
                    take = min(numel - start, self._slice_elems - fill)
                    current.append(_Piece(group_index, param, start, start + take, fill))
                    start += take
                    fill += take
                    if fill == self._slice_elems:
                        slices.append(current)
                        current, fill = [], 0
        if current:
            slices.append(current)
        return slices

    # Mirror ``Optimizer.step``'s overloads so the override stays type-compatible.
    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Update every parameter that has a gradient, one slice at a time.

        Args:
            closure: Optional callable that re-evaluates the model and returns the loss.

        Returns:
            The loss returned by ``closure``, or ``None``.

        Raises:
            RuntimeError: At the first step, if a parameter left the optimizer's device or no longer equals the
                cast of its master weight, which means the weights changed after the optimizer was built.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        started = time.perf_counter()
        first_step = not self._first_step_done
        stepped: dict[torch.Tensor, None] = {}
        moved_bytes = 0
        turn = 0
        for slice_index, slice_pieces in enumerate(self._slices):
            pieces = [(index, piece) for index, piece in enumerate(slice_pieces) if piece.param.grad is not None]
            if not pieces:
                continue
            which = turn % 2
            turn += 1
            stage = self._staging[which]
            self._copy_slice_to_device(pieces, stage, which)
            if first_step:
                self._check_weights_match_masters(pieces, stage["master"])
            moved_bytes += self._update_slice(slice_index, pieces, stage)
            self._copy_slice_to_host(pieces, stage, which)
            for _, piece in pieces:
                stepped[piece.param] = None
        if self._streams is not None:
            self._streams.to_host.synchronize()
        self._first_step_done = True
        for param in stepped:
            self.state[param]["step"] += 1
        elapsed = time.perf_counter() - started
        logger.debug(
            "HostStateAdamW step: %.2f s, %.1f GiB each way, %d tensors stepped, %d with their state on the device",
            elapsed,
            moved_bytes / _GIB,
            len(stepped),
            len(self._resident),
        )
        if first_step and self._resident_limit_bytes > 0:
            self._move_state_to_device()
        return loss

    def _copy_slice_to_device(
        self, pieces: list[tuple[int, _Piece]], stage: dict[str, torch.Tensor], which: int
    ) -> None:
        """Copy the host state of a slice into a staging set, after that set's previous slice has left.

        Args:
            pieces: The slice's pieces that step, with their index in the slice.
            stage: Staging set: ``master``, ``exp_avg``, ``exp_avg_sq`` and ``grad``, each a tensor of shape
                [capacity] in FP32 on the optimizer's device. The first three are overwritten at each piece's
                offset.
            which: Index of the staging set, 0 or 1.
        """
        streams = self._streams
        if streams is not None:
            streams.to_gpu.wait_event(streams.free[which])
        with torch.cuda.stream(streams.to_gpu) if streams is not None else contextlib.nullcontext():
            for _, piece in pieces:
                if piece.param in self._resident:
                    continue
                state = self.state[piece.param]
                length = piece.end - piece.start
                for key in _STATE_KEYS:
                    stage[key][piece.offset : piece.offset + length].copy_(
                        state[key][piece.start : piece.end], non_blocking=streams is not None
                    )
            if streams is not None:
                streams.loaded[which].record(streams.to_gpu)
        if streams is not None:
            torch.cuda.current_stream(self._device).wait_event(streams.loaded[which])

    def _check_weights_match_masters(self, pieces: list[tuple[int, _Piece]], masters: torch.Tensor) -> None:
        """Check that every weight about to step is on the optimizer's device and is the cast of its master weight.

        A weight loaded or written after the optimizer was built would otherwise be overwritten from a stale
        master weight.

        Args:
            pieces: The slice's pieces that step, with their index in the slice.
            masters: Tensor of shape [capacity] in FP32 on the optimizer's device, holding each piece's master
                weights at the piece's offset.

        Raises:
            RuntimeError: If a parameter is on another device or differs from the cast of its master weight.
        """
        for _, piece in pieces:
            param = piece.param
            if param.device != self._device:
                raise RuntimeError(
                    f"HostStateAdamW was built with its parameters on {self._device}, and a parameter of shape "
                    f"{tuple(param.shape)} is now on {param.device}"
                )
            length = piece.end - piece.start
            master = masters[piece.offset : piece.offset + length]
            if not torch.equal(param.view(-1)[piece.start : piece.end], master.to(param.dtype)):
                raise RuntimeError(
                    f"HostStateAdamW: a weight of shape {tuple(param.shape)} is not the cast of its master weight "
                    "at the first step; the weights changed after the optimizer was built"
                )

    def _update_slice(self, slice_index: int, pieces: list[tuple[int, _Piece]], stage: dict[str, torch.Tensor]) -> int:
        """Run fused AdamW on the master weights of a slice and write them back into the model's weights.

        Args:
            slice_index: Index of the slice in the plan.
            pieces: The slice's pieces that step, with their index in the slice.
            stage: Staging set: ``master``, ``exp_avg``, ``exp_avg_sq`` and ``grad``, each a tensor of shape
                [capacity] in FP32 on the optimizer's device. The state of the pieces is updated in place, and
                ``grad`` receives the FP32 cast of each piece's gradient.

        Returns:
            Bytes of state the slice copies in each direction between the host and the device.
        """
        staged_by_group: dict[int, list[_StagedPiece]] = {}
        written: list[tuple[_Piece, torch.Tensor]] = []
        moved_bytes = 0
        for index, piece in pieces:
            length = piece.end - piece.start
            if piece.param in self._resident:
                state = self.state[piece.param]
                master, exp_avg, exp_avg_sq = (state[key][piece.start : piece.end] for key in _STATE_KEYS)
            else:
                master, exp_avg, exp_avg_sq = (stage[key][piece.offset : piece.offset + length] for key in _STATE_KEYS)
                moved_bytes += _STATE_BYTES_PER_WEIGHT * length
            param_grad = piece.param.grad
            if param_grad is None:
                raise RuntimeError("HostStateAdamW: a gradient was removed while the optimizer was stepping")
            grad = stage["grad"][piece.offset : piece.offset + length]
            grad.copy_(param_grad.reshape(-1)[piece.start : piece.end])
            master.grad = grad
            step_count = self._step_counts[slice_index][index]
            step_count.fill_(float(self.state[piece.param]["step"]))
            staged_by_group.setdefault(piece.group, []).append(_StagedPiece(master, exp_avg, exp_avg_sq, step_count))
            written.append((piece, master))

        slice_groups = []
        for group_index, staged in staged_by_group.items():
            group = self.param_groups[group_index]
            slice_groups.append(
                {
                    "params": [entry.master for entry in staged],
                    "lr": group["lr"],
                    "betas": group["betas"],
                    "eps": group["eps"],
                    "weight_decay": group["weight_decay"],
                }
            )
        slice_optimizer = torch.optim.AdamW(slice_groups, fused=True)
        for staged in staged_by_group.values():
            for entry in staged:
                slice_optimizer.state[entry.master] = {
                    "step": entry.step_count,
                    "exp_avg": entry.exp_avg,
                    "exp_avg_sq": entry.exp_avg_sq,
                }
        slice_optimizer.step()
        for piece, master in written:
            piece.param.view(-1)[piece.start : piece.end].copy_(master)
            master.grad = None
        return moved_bytes

    def _copy_slice_to_host(self, pieces: list[tuple[int, _Piece]], stage: dict[str, torch.Tensor], which: int) -> None:
        """Copy the updated state of a slice from its staging set back to host memory.

        Args:
            pieces: The slice's pieces that stepped, with their index in the slice.
            stage: Staging set: ``master``, ``exp_avg`` and ``exp_avg_sq`` are read at each piece's offset; each
                is a tensor of shape [capacity] in FP32 on the optimizer's device.
            which: Index of the staging set, 0 or 1.
        """
        streams = self._streams
        if streams is not None:
            streams.computed[which].record(torch.cuda.current_stream(self._device))
            streams.to_host.wait_event(streams.computed[which])
        with torch.cuda.stream(streams.to_host) if streams is not None else contextlib.nullcontext():
            for _, piece in pieces:
                if piece.param in self._resident:
                    continue
                state = self.state[piece.param]
                length = piece.end - piece.start
                for key in _STATE_KEYS:
                    state[key][piece.start : piece.end].copy_(
                        stage[key][piece.offset : piece.offset + length], non_blocking=streams is not None
                    )
            if streams is not None:
                streams.free[which].record(streams.to_host)

    def _move_state_to_device(self) -> None:
        """Move the state of the largest tensors that fit in the device's free memory onto the device.

        Called once, after the first step, when the forward and backward passes have reached their peak memory.
        The room is the free memory less what the allocator returned since its peak and less the margin, capped
        by ``resident_gib``. The host memory of the moved tensors is given back.
        """
        parameters = [param for group in self.param_groups for param in group["params"]]
        room = self._resident_limit_bytes
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
            free, _ = torch.cuda.mem_get_info(self._device)
            reserved = torch.cuda.memory_reserved(self._device)
            peak = torch.cuda.max_memory_reserved(self._device)
            # What the allocator handed back since its peak is taken again by the next step.
            room = min(room, free - max(0, peak - reserved) - self._resident_margin_bytes)
        moved: list[torch.Tensor] = []
        used = 0
        for param in sorted(parameters, key=lambda candidate: -candidate.numel()):
            need = _STATE_BYTES_PER_WEIGHT * param.numel()
            if need and used + need <= room:
                moved.append(param)
                used += need
        still_held = 0
        for param in moved:
            state = self.state[param]
            for key in _STATE_KEYS:
                state[key] = state[key].to(self._device, copy=True)
            for buffer in self._buffers.pop(param):
                still_held += not buffer.release()
            self._resident.add(param)
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        left = sum(_STATE_BYTES_PER_WEIGHT * param.numel() for param in parameters if param not in self._resident)
        logger.info(
            "HostStateAdamW: after the first step the state of %d tensors (%.1f GiB) moved to %s; %.1f GiB stays "
            "in host memory; %d host buffers are still referenced",
            len(moved),
            used / _GIB,
            self._device,
            left / _GIB,
            still_held,
        )

    def load_state_dict(self, state_dict: StateDict) -> None:
        """Copy saved state into this optimizer's own state tensors and write the master weights into the weights.

        ``torch.optim.Optimizer.load_state_dict`` would cast the state to each parameter's dtype and move it to
        the parameter's device; here the state stays in FP32 where this optimizer holds it.

        Args:
            state_dict: Optimizer state as returned by ``state_dict()``. Per parameter, ``master``, ``exp_avg``
                and ``exp_avg_sq`` are FP32 tensors with the parameter's number of elements in any shape, and
                ``step`` is a scalar.

        Raises:
            ValueError: If the saved state has another number of parameter groups.
        """
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups):
            raise ValueError(
                f"HostStateAdamW.load_state_dict: the state has {len(saved_groups)} parameter groups, this optimizer "
                f"has {len(self.param_groups)}"
            )
        saved_ids = chain.from_iterable(group["params"] for group in saved_groups)
        parameters = chain.from_iterable(group["params"] for group in self.param_groups)
        param_of_id = dict(zip(saved_ids, parameters, strict=True))
        for saved_id, saved in state_dict["state"].items():
            param = param_of_id[saved_id]
            state = self.state[param]
            for key in _STATE_KEYS:
                source = saved[key]
                if source.data_ptr() != state[key].data_ptr():
                    state[key].copy_(source.reshape(-1))
            state["step"].copy_(torch.as_tensor(saved["step"], dtype=torch.float32))
            flat = param.detach().view(-1)
            for first in range(0, flat.numel(), self._slice_elems):
                flat[first : first + self._slice_elems].copy_(state["master"][first : first + self._slice_elems])
        for group, saved_group in zip(self.param_groups, saved_groups, strict=True):
            for key, value in saved_group.items():
                if key != "params":
                    group[key] = value
