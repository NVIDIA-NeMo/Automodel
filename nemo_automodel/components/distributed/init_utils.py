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

import atexit
import datetime
import os
import signal
import tempfile
from dataclasses import dataclass

import torch
import torch.distributed

from nemo_automodel.shared.import_utils import safe_import

# Selects torch's NCCL process-group implementation: "0" is the legacy ProcessGroupNCCL,
# anything else (or unset) is the nccl2 rewrite that became the default in torch 2.15.
_NCCL2_ENV_VAR = "TORCH_DIST_USE_NCCL2"
_TRITON_CACHE_ENV_VAR = "TRITON_CACHE_DIR"


def get_rank_safe() -> int:
    """
    Get the distributed rank safely, even if torch.distributed is not initialized.

    Returns:
        The current process rank.
    """
    if torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    else:
        return int(os.getenv("RANK", "0"))


def get_world_size_safe() -> int:
    """
    Get the distributed world size safely, even if torch.distributed is not initialized.

    Returns:
        The total number of processes in the distributed job.
    """
    if torch.distributed.is_initialized():
        return torch.distributed.get_world_size()
    else:
        return int(os.getenv("WORLD_SIZE", "1"))


def get_local_rank_preinit() -> int:
    """
    Get the local rank from the environment variable, intended for use before full init.

    Returns:
        The local rank of the current process.
    """
    return int(os.getenv("LOCAL_RANK", "0"))


def get_local_world_size_preinit() -> int:
    """
    Get the local world size from the environment variable, intended for use before full init.

    Returns:
        The local world size of the current process.
    """
    return int(os.getenv("LOCAL_WORLD_SIZE", "1"))


@dataclass
class DistInfo:
    """Holds information about the distributed training environment.

    Attributes:
        backend (str): The backend used for torch.distributed (e.g., 'nccl').
        rank (int): The rank of the current process.
        world_size (int): The total number of processes.
        device (torch.device): The device assigned to the current process.
        is_main (bool): True if the process is the main process (rank 0).
    """

    backend: str
    rank: int
    world_size: int
    device: torch.device
    is_main: bool


def _share_triton_cache_across_local_ranks() -> None:
    """Keep Triton's default kernel cache so that the ranks on a node share it.

    Unless ``TRITON_CACHE_DIR`` is set, torch.compile sets it to a per-GPU directory
    when it builds its first kernel. Every Triton kernel compiled or autotuned later
    in the process, such as the flash-linear-attention and cut-cross-entropy
    kernels, is then cached per GPU. Each rank recompiles every input-dependent
    specialization on its own, and the other ranks wait for it at the next
    collective. An explicit ``TRITON_CACHE_DIR`` takes precedence.
    """
    if _TRITON_CACHE_ENV_VAR in os.environ:
        return
    has_triton, triton = safe_import("triton")
    if has_triton:
        os.environ[_TRITON_CACHE_ENV_VAR] = triton.knobs.cache.dir


def initialize_distributed(
    backend: str,
    timeout_minutes: int = 1,
    *,
    legacy_nccl: bool = True,
) -> DistInfo:
    """Initialize the torch.distributed environment and core model parallel infrastructure.

    This function sets the device based on the local rank, configures the process group,
    and calls torch.distributed.init_process_group with the appropriate parameters.
    It also registers a cleanup function to properly destroy the process group at exit.
    When ``TRITON_CACHE_DIR`` is unset, it is set to Triton's default cache directory
    before torch.compile can replace it with a per-GPU one.

    Args:
        backend (str): The backend to use for torch.distributed (e.g., 'nccl').
        timeout_minutes (int, optional): Timeout (in minutes) for distributed initialization. Defaults to 1.
        legacy_nccl (bool, optional): Make ``backend="nccl"`` resolve to torch's legacy
            ``ProcessGroupNCCL`` instead of the ``nccl2`` rewrite that torch 2.15 uses by
            default. Defaults to True: MoK's workspace setup calls
            ``dist.barrier(async_op=True).block_current_stream()``, which deadlocks on ``nccl2``
            (pytorch/pytorch#202500, fixed by pytorch/pytorch commit d6db56f599), and ``nccl2``
            registers every new caching-allocator segment with every communicator, which repeats
            each step when a run near the memory limit re-creates segments. An explicit
            ``TORCH_DIST_USE_NCCL2`` in the environment takes precedence.

    Returns:
        DistInfo: An instance containing the distributed environment configuration.
    """
    _share_triton_cache_across_local_ranks()
    device_count = torch.cuda.device_count()
    device: torch.device
    if torch.distributed.is_initialized():
        if get_rank_safe() == 0:
            print(
                "torch distributed is already initialized, skipping initialization.",
                flush=True,
            )
        if device_count > 0:
            device = torch.device("cuda", torch.cuda.current_device())
        else:
            device = torch.device("cpu")
    else:
        if get_rank_safe() == 0:
            print("> initializing torch distributed with {} workers.".format(get_world_size_safe()), flush=True)

        if legacy_nccl and _NCCL2_ENV_VAR not in os.environ:
            # torch reads this variable when the "nccl" backend is first requested, which is
            # the init_process_group call below, so setting it here is early enough.
            os.environ[_NCCL2_ENV_VAR] = "0"
            if get_rank_safe() == 0:
                print(f"> selecting the legacy NCCL backend ({_NCCL2_ENV_VAR}=0).", flush=True)

        world_size = get_world_size_safe()
        rank = get_rank_safe()
        timeout = datetime.timedelta(minutes=timeout_minutes)
        store: torch.distributed.Store | None = None

        if device_count > 0:
            local_rank = get_local_rank_preinit()
            device = torch.device("cuda", local_rank)
            torch.cuda.set_device(device)
        else:
            device = torch.device("cpu")

        if world_size == 1:
            world_size = 1
            rank = 0
            backend = "gloo"
            if hasattr(torch.distributed, "HashStore"):
                store = torch.distributed.HashStore()
            else:
                # Windows builds omit HashStore. Retain the directory until after
                # process-group teardown; atexit runs callbacks in reverse order.
                store_dir = tempfile.TemporaryDirectory(prefix="automodel-store-")
                atexit.register(store_dir.cleanup)
                store = torch.distributed.FileStore(os.path.join(store_dir.name, "store"), 1)

        torch.distributed.init_process_group(
            backend=backend,
            world_size=world_size,
            rank=rank,
            timeout=timeout,
            store=store,
        )
        atexit.register(destroy_global_state)
        # Skip barrier in single process case (e.g., torchrun --nproc-per-node=1)
        if get_world_size_safe() > 1:
            torch.distributed.barrier(device_ids=[get_local_rank_preinit()])

    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    return DistInfo(backend, rank, world_size, device, rank == 0)


def destroy_global_state() -> None:
    """Destroy the torch.distributed process group during cleanup.

    This function is registered to execute at exit to ensure the process group is properly destroyed.
    It temporarily ignores SIGINT to avoid interruption during cleanup.

    For MoE runs that use DeepEP, the process-global DeepEP ``Buffer`` (NVSHMEM symmetric memory
    plus its own NCCL sub-groups) is destroyed *before* ``destroy_process_group()``. Tearing the
    buffer down first releases that pending collective state; otherwise ``destroy_process_group()``
    hangs on it. Freeing the buffer is a no-op when DeepEP was never used.
    """
    # Don't allow Ctrl+C to interrupt this handler
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        from nemo_automodel.components.moe.megatron.fused_a2a import free_buffer

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        free_buffer()
    except Exception:  # pragma: no cover - best effort; deep_ep may be absent
        pass
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    signal.signal(signal.SIGINT, signal.SIG_DFL)
