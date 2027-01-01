# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.

"""Megatron based timers."""

from __future__ import annotations

import time
import types
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import torch

from nemo_automodel.shared.import_utils import is_torch_min_version

if is_torch_min_version("1.13.0"):
    dist_all_gather_func = torch.distributed.all_gather_into_tensor
else:
    dist_all_gather_func = torch.distributed._all_gather_base


def _parse_composite_backend(backend: str) -> dict[str, str]:
    """Parse PyTorch composite backend strings such as ``'cpu:gloo,cuda:nccl'``."""
    device_backends: dict[str, str] = {}
    for entry in backend.split(","):
        token = entry.strip()
        if not token or ":" not in token:
            return {}
        device_type, backend_name = token.split(":", 1)
        device_type = device_type.strip()
        backend_name = backend_name.strip()
        if not device_type or not backend_name:
            return {}
        device_backends[device_type] = backend_name
    return device_backends


def _get_gather_device() -> torch.device:
    """Resolve the collective tensor device for the active default process group."""
    backend = torch.distributed.get_backend()
    normalized = backend.strip().lower()
    if normalized == "nccl":
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cuda")
    if normalized in {"gloo", "fake"}:
        return torch.device("cpu")
    if ":" in normalized or "," in normalized:
        device_backends = _parse_composite_backend(normalized)
        has_cuda_nccl = device_backends.get("cuda") == "nccl"
        has_cpu_gloo = device_backends.get("cpu") == "gloo"
        if has_cuda_nccl and (torch.cuda.is_available() or not has_cpu_gloo):
            if torch.cuda.is_available():
                return torch.device("cuda", torch.cuda.current_device())
            return torch.device("cuda")
        if has_cpu_gloo:
            return torch.device("cpu")
    raise RuntimeError(f"Unsupported distributed backend: {backend!r}")


class TimerBase(ABC):
    """
    Timer base class.
    """

    def __init__(self, name: str) -> None:
        """
        Base class for Timers.

        Args:
            name (str): The name of the timer.
        """
        self.name = name
        self._context_barrier = False

    def with_barrier(self, barrier: bool = True) -> TimerBase:
        """
        Set the barrier option for use in context manager.

        Args:
            barrier (bool, optional): Whether to use barrier in context manager. Defaults to True.

        Returns:
            TimerBase: Returns self for chaining.
        """
        self._context_barrier = barrier
        return self

    def __enter__(self) -> TimerBase:
        """
        Start the timer when entering a context using the configured barrier option.
        """
        self.start(barrier=self._context_barrier)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
        """Stop the timer when exiting a context using the configured barrier option.

        Skips any collective barrier when exiting due to an exception so a rank-local
        failure cannot deadlock waiting for peer ranks.
        """
        barrier = False if exc_type is not None else self._context_barrier
        try:
            self.stop(barrier=barrier)
        finally:
            # Reset context barrier to default even if stop() raises.
            self._context_barrier = False

    @abstractmethod
    def start(self, barrier: bool = False) -> None:
        """
        Start the timer.

        Args:
            barrier (bool, optional): Synchronizes ranks before starting. Defaults to False.
        """
        pass  # pragma: no cover

    @abstractmethod
    def stop(self, barrier: bool = False) -> None:
        """
        Stop the timer.

        Args:
            barrier (bool, optional): Synchronizes ranks before stopping. Defaults to False.
        """
        pass  # pragma: no cover

    @abstractmethod
    def reset(self) -> None:
        """
        Reset timer.
        """
        pass  # pragma: no cover

    @abstractmethod
    def elapsed(self, reset: bool = True, barrier: bool = False) -> float:
        """
        Calculates the elapsed time and restarts timer.

        Args:
            reset (bool, optional): Resets timer before restarting. Defaults to True.
            barrier (bool, optional): Synchronizes ranks before stopping. Defaults to False.

        Returns:
            float: Elapsed time.
        """
        pass  # pragma: no cover

    @abstractmethod
    def active_time(self) -> float:
        """
        Calculates the cumulative duration for which the timer has been active.
        """
        pass  # pragma: no cover


class DummyTimer(TimerBase):
    """
    Dummy Timer.
    """

    def __init__(self) -> None:
        """
        Dummy timer init.
        """
        super().__init__("dummy timer")

    def start(self, barrier: bool = False) -> None:
        """
        Dummy timer start.
        """
        return

    def stop(self, barrier: bool = False) -> None:
        """
        Dummy timer stop.
        """
        return

    def reset(self) -> None:
        """
        Dummy timer reset.
        """
        return

    def elapsed(self, reset: bool = True, barrier: bool = False) -> float:
        """
        Dummy timer elapsed time.
        """
        raise Exception(
            "dummy timer should not be used to calculate elapsed time, check if timer's log_level <= self._log_level."
        )

    def active_time(self) -> float:
        """
        Returns the cumulative duration the timer has been active.

        Note: Not supported for DummyTimer.
        """
        raise Exception(
            "active timer should not be used to calculate elapsed time, check if timer's log_level <= self._log_level."
        )


class Timer(TimerBase):
    """
    Timer class with ability to start/stop.

    Comment on using `barrier`: If this flag is passed, then all
    the caller processes will wait till all reach the timing routine.
    It is up to the user to make sure all the ranks in `barrier_group`
    call it otherwise, it will result in a hang.
    Comment on `barrier_group`: By default it is set to None which
    in torch distributed land, it will result in the global communicator.
    """

    def __init__(self, name: str) -> None:
        """Initialize Timer.

        Args:
            name (str): Name of the timer.
        """
        super().__init__(name)
        self._elapsed = 0.0
        self._active_time = 0.0
        self._started = False
        # Note that None will default to the global process group
        self._barrier_group: torch.distributed.ProcessGroup | None = None
        self._start_time = time.perf_counter()

    def set_barrier_group(self, barrier_group: torch.distributed.ProcessGroup | None) -> None:
        """
        Sets barrier group.

        Args:
            barrier_group (ProcessGroup | None): Torch ProcessGroup for barrier.
        """
        self._barrier_group = barrier_group

    def start(self, barrier: bool = False) -> None:
        """
        Start the timer.

        Args:
            barrier (bool, optional): Synchronizes ranks before starting. Defaults to False.
        """
        assert not self._started, "timer has already been started"
        if barrier:
            torch.distributed.barrier(group=self._barrier_group)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._start_time = time.perf_counter()
        self._started = True

    def stop(self, barrier: bool = False) -> None:
        """
        Stop the timer.

        Args:
            barrier (bool, optional): Synchronizes ranks before stopping. Defaults to False.
        """
        assert self._started, "timer is not started"
        if barrier:
            torch.distributed.barrier(group=self._barrier_group)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - self._start_time
        self._elapsed += elapsed
        self._active_time += elapsed
        self._started = False

    def reset(self) -> None:
        """
        Reset timer.
        """
        # Don't reset _active_time
        self._elapsed = 0.0
        self._started = False

    def elapsed(self, reset: bool = True, barrier: bool = False) -> float:
        """
        Calculates the elapsed time and restarts timer.

        Args:
            reset (bool, optional): Resets timer before restarting. Defaults to True.
            barrier (bool, optional): Synchronizes ranks before stopping. Defaults to False.

        Returns:
            float: Elapsed time.
        """
        _started = self._started
        # If the timing in progress, end it first.
        if self._started:
            self.stop(barrier=barrier)
        # Get the elapsed time.
        _elapsed = self._elapsed
        # Reset the elapsed time
        if reset:
            self.reset()
        # If timing was in progress, set it back.
        if _started:
            self.start(barrier=barrier)
        return _elapsed

    def active_time(self) -> float:
        """
        Calculates the cumulative duration for which the timer has been active.
        """
        return self._active_time


class Timers:
    """
    Class for a group of Timers.
    """

    def __init__(self, log_level: int, log_option: str) -> None:
        """
        Initialize group of timers.

        Args:
            log_level (int): Log level to control what timers are enabled.
            log_option (str): Setting for logging statistics over ranks for all the timers.
                              Allowed: ['max', 'minmax', 'all'].
        """
        self._log_level = log_level
        allowed_log_options = set(["max", "minmax", "all"])
        assert log_option in allowed_log_options, "input log option {} is invalid. It must be one of {}".format(
            log_option, allowed_log_options
        )
        self._log_option = log_option
        self._timers: dict[str, Timer] = {}
        self._log_levels: dict[str, int] = {}
        self._dummy_timer = DummyTimer()
        self._max_log_level = 2

    def __call__(self, name: str, log_level: int | None = None, barrier: bool = False) -> TimerBase:
        """
        Call timer with name and log level.

        Returns a timer object that can be used as a context manager.

        Args:
            name (str): Name of the timer.
            log_level (int, optional): Log level of the timer. Defaults to None.
            barrier (bool, optional): Whether to use barrier in context manager. Defaults to False.

        Example:
            with timers("my_timer"):
                # Code to time
                ...

            # With barrier
            with timers("my_timer", barrier=True):
                # Code to time
                ...
        """
        # If the timer has already been set, then check if the log-level
        # is provided, it matches the one that the timer was created with.
        if name in self._timers:
            if log_level is not None:
                assert log_level == self._log_levels[name], (
                    "input log level {} does not match already existing log level {} for {} timer".format(
                        log_level, self._log_levels[name], name
                    )
                )
            timer = self._timers[name]
            return timer.with_barrier(barrier) if barrier else timer
        # If timer does not exist and no log level is provided,
        # set it to the max log level which is 2.
        if log_level is None:
            log_level = self._max_log_level
        assert log_level <= self._max_log_level, "log level {} is larger than max supported log level {}".format(
            log_level, self._max_log_level
        )
        # Now if the input log level is larger than the one set for
        # the timers class, just ignore it and return a dummy timer.
        if log_level > self._log_level:
            return self._dummy_timer.with_barrier(barrier) if barrier else self._dummy_timer
        # Otherwise, initalize the timer and set the level.
        self._timers[name] = Timer(name)
        self._log_levels[name] = log_level
        timer = self._timers[name]
        return timer.with_barrier(barrier) if barrier else timer

    def _get_elapsed_time_all_ranks(self, names: Sequence[str], reset: bool, barrier: bool) -> torch.Tensor:
        """Return elapsed times of timers in ``names`` across all ranks.

        Short-circuits without collective communication when ``torch.distributed`` is
        uninitialized, ``world_size == 1``, or ``names`` is empty (still executing any
        requested collective barrier when ``world_size > 1``). When distributed
        gathering runs, allocates separate non-aliasing contiguous ``float32`` local
        and output buffers on the backend-appropriate device.

        Assumptions:
            - All the ranks call this function.
            - ``names`` are identical on all ranks.
            If the above assumptions are not met, calling this function will
            result in hang.

        Args:
            names (Sequence[str]): Sequence of timer names.
            reset (bool): Reset each timer after recording the elapsed time.
            barrier (bool): If set, do a global barrier before time measurements.

        Returns:
            torch.Tensor: CPU ``float32`` tensor of shape ``[world_size, len(names)]``
            containing per-rank elapsed seconds.
        """
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        world_size = torch.distributed.get_world_size() if distributed else 1

        if distributed and world_size > 1 and barrier:
            torch.distributed.barrier()

        if len(names) == 0:
            return torch.empty((world_size, 0), dtype=torch.float32, device=torch.device("cpu"))

        # All ranks are already synchronized when barrier=True; avoid per-timer barrier groups.
        local_values = [self._timers[name].elapsed(reset=reset) if name in self._timers else 0.0 for name in names]
        if not distributed or world_size == 1:
            return torch.tensor([local_values], dtype=torch.float32, device=torch.device("cpu"))

        device = _get_gather_device()
        local_tensor = torch.tensor(local_values, dtype=torch.float32, device=device).contiguous()
        gathered = torch.empty((world_size, len(names)), dtype=torch.float32, device=device).contiguous()
        # Pass a flat 1D [W * P] view so ProcessGroupGloo and ProcessGroupNCCL both match [P] local_tensor.
        dist_all_gather_func(gathered.view(-1), local_tensor)
        return gathered.cpu()

    def _get_global_min_max_time(
        self, names: Sequence[str], reset: bool, barrier: bool, normalizer: float
    ) -> dict[str, tuple[float, float]]:
        """
        Report only min and max times across all ranks.
        """
        rank_name_to_time = self._get_elapsed_time_all_ranks(names, reset, barrier)
        name_to_min_max_time = {}
        for i, name in enumerate(names):
            rank_to_time = rank_name_to_time[:, i]
            # filter out the ones we did not have any timings for
            rank_to_time = rank_to_time[rank_to_time > 0.0]
            # If the timer exists:
            if rank_to_time.numel() > 0:
                name_to_min_max_time[name] = (
                    rank_to_time.min().item() / normalizer,
                    rank_to_time.max().item() / normalizer,
                )
        return name_to_min_max_time

    def _get_global_min_max_time_string(
        self, names: Sequence[str], reset: bool, barrier: bool, normalizer: float, max_only: bool
    ) -> str | None:
        """
        Report strings for max/minmax times across all ranks.
        """
        name_to_min_max_time = self._get_global_min_max_time(names, reset, barrier, normalizer)
        if not name_to_min_max_time:
            return None
        if max_only:
            output_string = "max time across ranks (ms):"
        else:
            output_string = "(min, max) time across ranks (ms):"
        for name in name_to_min_max_time:
            min_time, max_time = name_to_min_max_time[name]
            if max_only:
                output_string += "\n    {}: {:.2f}".format((name + " ").ljust(48, "."), max_time)
            else:
                output_string += "\n    {}: ({:.2f}, {:.2f})".format((name + " ").ljust(48, "."), min_time, max_time)
        return output_string

    def _get_all_ranks_time_string(
        self, names: Sequence[str], reset: bool, barrier: bool, normalizer: float
    ) -> str | None:
        """
        Report times across all ranks.
        """
        rank_name_to_time = self._get_elapsed_time_all_ranks(names, reset, barrier)

        output_string = "times across ranks (ms):"
        no_reported_timing = True
        for i, name in enumerate(names):
            not_yet_found = True
            for rank in range(rank_name_to_time.shape[0]):
                if rank_name_to_time[rank, i] > 0:
                    no_reported_timing = False
                    if not_yet_found:
                        not_yet_found = False
                        output_string += "\n  {}:".format(name)
                    output_string += "\n     rank {:2d}: {:.2f}".format(rank, rank_name_to_time[rank, i] / normalizer)
        if no_reported_timing:
            return None
        return output_string

    def get_all_timers_string(
        self,
        names: Sequence[str] | None = None,
        normalizer: float = 1.0,
        reset: bool = True,
        barrier: bool = False,
    ) -> str | None:
        """
        Returns the output string with logged timer values according to configured options.

        Args:
            names (List[str]): Names of the timers to log. If None, all registered timers are
                               fetched. Defaults to None.
            normalizer (float, optional): Normalizes the timer values by the factor.
                                          Defaults to 1.0.
            reset (bool, optional): Whether to reset timer values after logging. Defaults to True.
            barrier (bool, optional): Whether to do a global barrier before time measurments.
                                      Defaults to False.

        Raises:
            Exception: Raises if log option is invalid.

        Returns:
            str: Formatted string with the timer values.
        """
        if names is None:  # get all registered timers
            names = list(self._timers.keys())

        assert normalizer > 0.0
        if self._log_option in ["max", "minmax"]:
            max_only = False
            if self._log_option == "max":
                max_only = True
            output_string = self._get_global_min_max_time_string(names, reset, barrier, normalizer / 1000.0, max_only)
        elif self._log_option == "all":
            output_string = self._get_all_ranks_time_string(names, reset, barrier, normalizer / 1000.0)
        else:
            raise Exception("unknown timing log option {}".format(self._log_option))  # pragma: no cover
        return output_string

    def log(
        self,
        names: Sequence[str],
        rank: int | None = None,
        normalizer: float = 1.0,
        reset: bool = True,
        barrier: bool = False,
    ) -> None:
        """
        Logs the timers passed in names to stdout.

        Example usage is to log average per step value for timer 'foo', this function can be called
        with normalizer factor set to logging interval.

        Args:
            names (List[str]): Names of the timers to log.
            rank (int, optional): logs the timers to a specific rank. If set to None, logs to the
                                  last rank. Defaults to None.
            normalizer (float, optional): Normalizes the timer values by the factor.
                                          Defaults to 1.0.
            reset (bool, optional): Whether to reset timer values after logging. Defaults to True.
            barrier (bool, optional): Whether to do a global barrier before time measurments.
                                      Defaults to False.
        """
        output_string = self.get_all_timers_string(names, normalizer, reset, barrier)
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        world_size = torch.distributed.get_world_size() if distributed else 1
        current_rank = torch.distributed.get_rank() if distributed else 0
        # If no input rank is provided, log on last rank.
        if rank is None:
            rank = world_size - 1
        if rank == current_rank and output_string is not None:
            print(output_string, flush=True)

    def write(
        self,
        names: Sequence[str],
        writer: Any,
        iteration: int,
        normalizer: float = 1.0,
        reset: bool = True,
        barrier: bool = False,
    ) -> None:
        """
        Write timers to a tensorboard writer.

        Note that we only report maximum time across ranks to tensorboard.

        Args:
            names (List[str]): Names of the timers to log.
            writer (SummaryWriter): Tensorboard SummaryWriter object
            iteration (int): Current iteration.
            normalizer (float, optional): Normalizes the timer values by the factor.
                                          Defaults to 1.0.
            reset (bool, optional): Whether to reset timer values after logging. Defaults to True.
            barrier (bool, optional): Whether to do a global barrier before time measurments.
                                      Defaults to False.
        """
        # currently when using add_scalars,
        # torch.utils.add_scalars makes each timer its own run, which
        # polutes the runs list, so we just add each as a scalar
        assert normalizer > 0.0
        name_to_min_max_time = self._get_global_min_max_time(names, reset, barrier, normalizer)
        if writer is not None:
            for name in name_to_min_max_time:
                _, max_time = name_to_min_max_time[name]
                writer.add_scalar(name + "-time", max_time, iteration)

    def write_to_wandb(
        self,
        names: Sequence[str],
        writer: Any,
        iteration: int,
        normalizer: float = 1.0,
        reset: bool = True,
        barrier: bool = False,
    ) -> None:
        """
        Patch to write timers to wandb for Megatron Core Timers.
        """
        # currently when using add_scalars,
        # torch.utils.add_scalars makes each timer its own run, which
        # polutes the runs list, so we just add each as a scalar
        assert normalizer > 0.0
        name_to_min_max_time = self._get_global_min_max_time(names, reset, barrier, normalizer)
        if writer is not None:
            for name in name_to_min_max_time:
                _, max_time = name_to_min_max_time[name]
                writer.log({name + "-time": max_time}, iteration)
