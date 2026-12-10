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

"""Count the CUDA runtime calls that block the host, as torch.profiler records them."""

import functools
import re
from collections.abc import Callable

import torch
from torch.profiler import ProfilerActivity, profile, record_function

_WINDOW = "cuda_host_syncs_under_test"
# Runtime calls that return only once the GPU has reached them. torch.profiler names them after the
# CUDA runtime API, sometimes with the entry point's version suffix (``cudaStreamSynchronize_v3020``).
_SYNC_CALLS = frozenset({"cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "cudaMemcpy"})
_VERSION_SUFFIX = re.compile(r"_v\d+$")


def _profiled_sync_calls(fn: Callable[[], object]) -> list[str]:
    """Return the synchronizing runtime calls inside a ``record_function`` window around ``fn``.

    The window leaves out the device synchronization torch.profiler performs itself when it stops.
    """
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
        with record_function(_WINDOW):
            fn()
    events = profiler.events()
    # record_function also adds a GPU-side annotation of the same name; the window is the host-side range.
    (window,) = [
        event for event in events if event.name == _WINDOW and event.device_type == torch.autograd.DeviceType.CPU
    ]
    return [
        name
        for event in sorted(events, key=lambda event: event.time_range.start)
        if (name := _VERSION_SUFFIX.sub("", event.name)) in _SYNC_CALLS
        and window.time_range.start <= event.time_range.start
        and event.time_range.end <= window.time_range.end
    ]


@functools.cache
def _check_the_profiler_reports_syncs() -> None:
    """Fail unless torch.profiler reports a known synchronization, so that a count of zero means something."""
    # A host scalar copied to the device synchronizes the stream: cudaMemcpyAsync + cudaStreamSynchronize.
    calls = _profiled_sync_calls(lambda: torch.tensor(0.0, device="cuda"))
    assert calls == ["cudaStreamSynchronize"], f"torch.profiler reported {calls} for a host-scalar upload"


def cuda_host_syncs(fn: Callable[[], object]) -> list[str]:
    """Run ``fn`` once under torch.profiler and list the CUDA runtime calls in it that block the host.

    Args:
        fn: The code under test, run on the current CUDA device.

    Returns:
        The names of the synchronizing runtime calls ``fn`` made, in order: ``cudaStreamSynchronize``,
        ``cudaDeviceSynchronize``, ``cudaEventSynchronize`` and synchronous ``cudaMemcpy``. An implicit
        synchronization, such as reading a CUDA scalar with ``.item()``, shows up as ``cudaStreamSynchronize``.
    """
    _check_the_profiler_reports_syncs()
    return _profiled_sync_calls(fn)
