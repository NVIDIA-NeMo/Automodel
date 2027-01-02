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

from __future__ import annotations

import logging
import signal
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import chain, islice
from math import ceil
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.stateful import Stateful
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo_automodel.components.training.signal_handler import DistributedSignalHandler, SignalLike

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup
    from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


def _calculate_max_steps(
    num_epochs: int,
    epoch_len: int | None,
    default_max_steps: int = 9223372036854775807,
) -> int:
    """
    Calculate the maximum number of steps.
    """
    if epoch_len is None:
        return default_max_steps
    return num_epochs * epoch_len


def _calculate_num_epochs(max_steps: int | None, epoch_len: int | None, default_num_epochs: int = 10) -> int:
    """
    Calculate the number of epochs out of maximum number of steps.
    """
    if epoch_len is None or max_steps is None:
        return default_num_epochs
    return ceil(max_steps / epoch_len)


class StepScheduler(Stateful):
    """
    Scheduler for managing gradient accumulation and checkpointing steps.
    """

    def __init__(
        self,
        global_batch_size: int,
        local_batch_size: int,
        dp_size: int,
        dataloader: DataLoader | None,
        ckpt_every_steps: int | None = None,
        save_checkpoint_every_epoch: bool = True,
        validate_on_checkpoint: bool = True,
        val_every_steps: int | None = None,
        log_remote_every_steps: int = 1,
        loss_average_window_steps: int = 50,
        gc_every_steps: int | None = None,
        start_step: int = 0,
        start_epoch: int = 0,
        num_epochs: int | None = None,
        max_steps: int | None = None,
        preemption_signal: SignalLike | list[SignalLike] | None = signal.SIGTERM,
        process_group: ProcessGroup | None = None,
        *,
        synchronized_stream: bool = False,
    ) -> None:
        """
        Initialize the StepScheduler.

        Args:
            global_batch_size (int): Total number of samples processed per optimizer step across all GPUs. This is the effective batch size for the entire training step.
            local_batch_size (int): Number of samples per micro-batch per GPU. This is the batch size for a single forward/backward pass on one GPU.
            dp_size (int): Number of GPUs for data parallelism.
            dataloader: The training dataloader. For an unsized native IterableDataset,
                ranks agree on the common microbatch count before each update. Excess
                microbatches on longer shards are discarded at the end of each pass.
            ckpt_every_steps (int | None): Frequency of checkpoint steps.
            save_checkpoint_every_epoch (bool): Whether to save checkpoints at epoch boundaries.
                A native iterable signals a partial last window in the loop. For an exact
                multiple, check is_ckpt_step again after stream_exhausted is observed.
                When False, only periodic, last-step, and SIGTERM checkpoints are saved.
                Default: True.
            validate_on_checkpoint (bool): Whether checkpoint steps should also run validation. Keeping this enabled
                preserves historical best-checkpoint behavior; memory-constrained recipes can disable it and still save.
            val_every_steps (int | None): Number of training steps between validation.
            log_remote_every_steps (int): Frequency of remote logging (e.g., WandB, MLflow). Default: 1 (every step).
            loss_average_window_steps (int): Rolling window size for averaged training loss metrics.
            gc_every_steps (int | None): Frequency of manual garbage collection steps.
            start_step (int): Initial global step. Used when resuming from checkpoint. Default: 0.
            start_epoch (int): Initial epoch. Used when resuming from checkpoint. Default: 0.
            num_epochs (int | None): Total number of epochs. Default: None or calculated from max_steps if num_epochs is None or 10 if max_steps and num_epochs are both None.
            max_steps (int | None): Maximum number of steps to run. If None, calculated from num_epochs.
            preemption_signal (SignalLike | list[SignalLike] | None): Signal(s) that trigger a graceful
                preemption checkpoint, each given as a signal number, name (e.g. "SIGTERM"), or
                ``signal.Signals`` member. When ``None``, no signal handler is installed and preemption
                checkpointing is disabled. Default: ``signal.SIGTERM``.
            process_group: Process group whose ranks participate in distributed signal handling.
                Also includes every rank that must agree on stream completion.
            synchronized_stream: Whether the loader owns a single, potentially finite stream.
                Only full accumulation windows available on every rank are yielded. Source
                exhaustion ends training without restarting an epoch. This is a runtime
                loader contract, not a source repetition policy.
        """
        if global_batch_size <= 0:
            raise ValueError(f"global_batch_size must be greater than 0, got {global_batch_size}")
        if local_batch_size <= 0:
            raise ValueError(f"local_batch_size must be greater than 0, got {local_batch_size}")
        if dp_size <= 0:
            raise ValueError(f"dp_size must be greater than 0, got {dp_size}")
        local_global_batch_size = local_batch_size * dp_size
        if global_batch_size % local_global_batch_size != 0:
            raise ValueError(
                f"global_batch_size ({global_batch_size}) must be divisible by local_batch_size * dp_size "
                f"({local_batch_size} * {dp_size})"
            )
        self.grad_acc_steps = global_batch_size // (local_batch_size * dp_size)
        if self.grad_acc_steps < 1:
            raise ValueError(
                f"grad_acc_steps ({self.grad_acc_steps}) must be greater than or equal to 1. "
                "Please ensure that global_batch_size >= (local_batch_size * dp_size)"
            )
        self.dataloader = dataloader
        # A recipe may wrap the loader in a progress bar before saving.
        self._stateful_loader = dataloader if isinstance(dataloader, StatefulDataLoader) else None
        self._synchronized_stream = synchronized_stream
        self._completion_group = process_group
        # A stream pass ended before the step cap. Native streams can repeat.
        # Recipes can use this after iteration to write a final checkpoint without
        # reading ahead into the next optimizer step.
        self.stream_exhausted: bool = False
        self._step_in_progress = False
        self._loader_exhausted = False
        self._checkpoint_epoch: int | None = None
        self.step = start_step
        if start_step < 0:
            raise ValueError(f"start_step must be greater than or equal to 0, got {start_step}")
        self.epoch = start_epoch
        if start_epoch < 0:
            raise ValueError(f"start_epoch must be greater than or equal to 0, got {start_epoch}")

        # Throws with IterableDataset.
        try:
            self.epoch_len = ceil(len(dataloader) / self.grad_acc_steps) if dataloader is not None else None
        except (NotImplementedError, TypeError, RuntimeError):
            self.epoch_len = None

        self._native_stream = (
            not synchronized_stream
            and self.epoch_len is None
            and isinstance(dataloader, torch.utils.data.DataLoader)
            and isinstance(dataloader.dataset, torch.utils.data.IterableDataset)
        )

        # This is for backward compatibility in the sense that num_epochs's default value was 10
        if num_epochs is None:
            num_epochs = _calculate_num_epochs(
                max_steps,
                self.epoch_len,
            )

        self.num_epochs = num_epochs
        if num_epochs is not None and num_epochs <= 0:
            raise ValueError(f"num_epochs must be greater than 0 or None if max_steps is provided, got {num_epochs}")

        self.val_every_steps = val_every_steps
        if val_every_steps is not None and val_every_steps <= 0:
            raise ValueError(f"val_every_steps must be greater than 0 if not None, got {val_every_steps}")
        self.log_remote_every_steps = log_remote_every_steps
        if log_remote_every_steps <= 0:
            raise ValueError(f"log_remote_every_steps must be greater than 0, got {log_remote_every_steps}")
        self.loss_average_window_steps = loss_average_window_steps
        if loss_average_window_steps <= 0:
            raise ValueError(f"loss_average_window_steps must be greater than 0, got {loss_average_window_steps}")
        self.gc_every_steps = gc_every_steps
        if gc_every_steps is not None and gc_every_steps <= 0:
            raise ValueError(f"gc_every_steps must be greater than 0 if not None, got {gc_every_steps}")
        if max_steps is None:
            if self.epoch_len is None:
                raise ValueError("epoch_len must be provided if max_steps is not provided")
            max_steps = _calculate_max_steps(self.num_epochs, self.epoch_len)
            logger.info("max_steps not provided; will run for up to {} steps".format(max_steps))
        self.max_steps = max_steps
        if max_steps <= 0:
            raise ValueError(f"max_steps must be greater than 0, got {max_steps}")

        if ckpt_every_steps is None:
            if self.epoch_len is None:
                ckpt_every_steps = max(1, self.max_steps // 2)
            else:
                ckpt_every_steps = self.epoch_len
            logger.info("ckpt_every_steps not provided; will save checkpoint every {} steps".format(ckpt_every_steps))
        if ckpt_every_steps <= 0:
            raise ValueError(f"ckpt_every_steps must be greater than 0, got {ckpt_every_steps}")
        self.ckpt_every_steps = ckpt_every_steps
        self.save_checkpoint_every_epoch = save_checkpoint_every_epoch
        self.validate_on_checkpoint = validate_on_checkpoint
        if preemption_signal is None:
            self.sig_handler = None
        else:
            self.sig_handler = DistributedSignalHandler(sig=preemption_signal, group=process_group).__enter__()
        self.sigterm_flag = False
        self._sig_polled_step: int | None = None

    def __iter__(self) -> Iterator[list[Any]]:
        """
        Iterates over dataloader while keeping track of counters.

        Raises:
            StopIteration: If the dataloader was exhausted or max_steps was reached.

        Yields:
            dict: batch
        """
        if self.step >= self.max_steps or self.dataloader is None:
            return
        if self._native_stream:
            if self.epoch >= self.num_epochs:
                return
            self.stream_exhausted = False
            self._loader_exhausted = False
        if self._synchronized_stream or self._native_stream:
            yield from self._iter_stream()
            return
        self._loader_exhausted = False
        batch_buffer = []
        for batch in self._epoch_batches(self.dataloader):
            batch_buffer.append(batch)
            if len(batch_buffer) == self.grad_acc_steps:
                self._step_in_progress = True
                yield batch_buffer
                self.step += 1
                self._step_in_progress = False
                batch_buffer = []
                if self.step >= self.max_steps or self.sigterm_flag:
                    return
        self._loader_exhausted = True
        if batch_buffer:
            # The loader has already raised StopIteration. A checkpoint while
            # this last update is running must resume in the next epoch.
            self._step_in_progress = True
            yield batch_buffer
            self.step += 1
            self._step_in_progress = False
        self.epoch += 1

    def _epoch_batches(self, loader: DataLoader) -> Iterator[Any]:
        """Start the pass selected by set_epoch, including after a deferred loader restore."""
        resume = self._checkpoint_epoch is not None
        self._checkpoint_epoch = None
        stateful = self._stateful_loader
        if not resume or stateful is None or isinstance(stateful.dataset, torch.utils.data.IterableDataset):
            return iter(loader)

        # An explicit batch sampler owns the restored cursor (e.g. diffusion).
        sampler = (
            stateful.batch_sampler
            if stateful.batch_size is None and stateful.batch_sampler is not None
            else stateful.sampler
        )
        set_epoch = getattr(sampler, "set_epoch", None)
        if not callable(set_epoch):
            return iter(loader)

        # StatefulDataLoader applies saved sampler state lazily in iter(). An
        # exhausted cursor can leak into the new pass (torchdata #1586), or
        # workers can prefetch with the saved epoch instead of the selected one.
        source = iter(stateful)
        # A wrapper creates a second iterator. Rewind the batch sampler if
        # workers already advanced it while priming the discarded iterator.
        restart_batch = stateful.num_workers and loader is not stateful and sampler is stateful.batch_sampler
        if restart_batch or getattr(sampler, "epoch", self.epoch) != self.epoch:
            set_epoch(self.epoch)
            if stateful.num_workers:
                return iter(loader)  # Discard indices already queued for the old epoch.
        if loader is not stateful:
            source = iter(loader)
        if stateful.num_workers:
            return source

        # With no workers a deferred end cursor may produce one empty
        # iterator. Keep the first batch if it was already the new pass.
        first = list(islice(source, 1))
        return chain(first, source) if first else iter(loader)

    def _iter_stream(self) -> Iterator[list[Any]]:
        """Agree on microbatch count before any rank starts a model collective.

        A native iterable can repeat and train a shared partial window. A
        synchronized source owns a single pass and requires full windows.
        Neither can read ahead past an optimizer step at checkpoint time.
        """
        if self.stream_exhausted or self.dataloader is None:
            return
        iterator = None
        while self.step < self.max_steps and not self.sigterm_flag:
            batches = []
            error = None
            try:
                if iterator is None:
                    iterator = self._epoch_batches(self.dataloader) if self._native_stream else iter(self.dataloader)
                batches = list(islice(iterator, self.grad_acc_steps))
            except Exception as exc:
                # Propagate source errors on all ranks before any model collective.
                error = exc
            available = -1 if error is not None else len(batches)
            if dist.is_available() and dist.is_initialized():
                backend = dist.get_backend(self._completion_group)
                device = torch.device("cuda", torch.cuda.current_device()) if backend == "nccl" else torch.device("cpu")
                availability = torch.tensor(available, dtype=torch.int32, device=device)
                dist.all_reduce(availability, op=dist.ReduceOp.MIN, group=self._completion_group)
                available = int(availability.item())
            if available < 0:
                if error is not None:
                    raise RuntimeError("Reading the synchronized training stream failed") from error
                raise RuntimeError("Reading the synchronized training stream failed on another rank")
            if self._native_stream and available < self.grad_acc_steps:
                if len(batches) > available:
                    logger.warning("Discarding %d unmatched microbatch(es) at end of pass", len(batches) - available)
                self._loader_exhausted = True
                if available:
                    self._step_in_progress = True
                    yield batches[:available]
                    self.step += 1
                    self._step_in_progress = False
                self.epoch += 1
                # A short, nonempty window already signalled the epoch boundary
                # while yielding. Only a full last window needs a post-loop save.
                self.stream_exhausted = available == 0
                return
            if available < self.grad_acc_steps:
                self.stream_exhausted = True
                self.epoch += 1
                if batches:
                    logger.warning(
                        "Discarding %d local microbatches at final stream exhaustion; "
                        "a complete optimizer step is not available on every rank. "
                        "These batches are recorded as consumed in the terminal checkpoint",
                        len(batches),
                    )
                if self.step == 0:
                    raise RuntimeError(
                        "Training stream ended before a complete optimizer step was available on every rank"
                    )
                return
            self._step_in_progress = True
            yield batches
            self.step += 1
            self._step_in_progress = False

    def set_epoch(self, epoch: int) -> None:
        """
        Set the epoch for the sampler and the collate function.

        The collate function is notified as well as the sampler because a collator may
        derive per-epoch augmentation from the epoch. Only this scheduler's dataloader is
        touched, so a separately built validation loader keeps a fixed epoch and therefore
        a fixed augmentation mix.
        """
        self.epoch = epoch
        if self.dataloader is not None:
            if self._native_stream:
                # Hugging Face applies a saved cursor only to its original epoch.
                loader = self._stateful_loader if self._stateful_loader is not None else self.dataloader
                set_dataset_epoch = getattr(loader.dataset, "set_epoch", None)
                if callable(set_dataset_epoch):
                    set_dataset_epoch(epoch)
            sampler = getattr(self.dataloader, "sampler", None)
            sampler_set_epoch = getattr(sampler, "set_epoch", None)
            if callable(sampler_set_epoch):
                sampler_set_epoch(epoch)
            else:
                self._set_batch_sampler_epoch()
            collate_fn = getattr(self.dataloader, "collate_fn", None)
            collate_set_epoch = getattr(collate_fn, "set_epoch", None)
            if callable(collate_set_epoch):
                collate_set_epoch(epoch)

    def _set_batch_sampler_epoch(self) -> None:
        """Select the shuffle when an explicit batch sampler owns it."""
        loader = self._stateful_loader if self._stateful_loader is not None else self.dataloader
        set_epoch = getattr(getattr(loader, "batch_sampler", None), "set_epoch", None)
        if callable(set_epoch):
            set_epoch(self.epoch)

    @property
    def is_remote_logging_step(self) -> bool:
        """
        Returns whether this step should log to remote services (WandB, MLflow, etc.).
        """
        return self.step % self.log_remote_every_steps == 0

    @property
    def is_val_step(self) -> bool:
        """
        Returns whether this step needs to call the validation.
        """
        is_val = False
        if self.val_every_steps and self.val_every_steps > 0:
            is_val = self.step % self.val_every_steps == self.val_every_steps - 1
        # Historically, checkpoint steps also validated so best-checkpoint
        # metrics were available. Tiny-UMA recipes can opt out and still save.
        is_checkpoint_validation = self.validate_on_checkpoint and self.is_ckpt_step
        return (is_val or is_checkpoint_validation) and not self.sigterm_flag

    @property
    def should_validate_on_stream_end(self) -> bool:
        """Keep terminal validation for explicit streams and honor native checkpoint policy."""
        return self.stream_exhausted and (self._synchronized_stream or self.validate_on_checkpoint)

    @property
    def is_ckpt_step(self) -> bool:
        """
        Returns whether this step needs to call the checkpoint saving.

        Returns:
            bool: if true, the checkpoint should run.
        """
        if self.stream_exhausted:
            return self.is_last_step or self.save_checkpoint_every_epoch
        is_ckpt_step = (self.step % self.ckpt_every_steps) == self.ckpt_every_steps - 1
        is_epoch_boundary = self.save_checkpoint_every_epoch and self.is_last_batch
        return is_ckpt_step or is_epoch_boundary or self.is_last_step or self.sigterm_received

    @property
    def is_gc_step(self) -> bool:
        """
        Returns whether this step needs to run manual garbage collection.
        """
        return self.gc_every_steps is not None and self.step % self.gc_every_steps == 0

    @property
    def is_last_step(self) -> bool:
        """
        Returns whether the current step is the final training step.

        Training stops at whichever comes first: reaching ``max_steps`` or
        exhausting the configured number of epochs (see ``__iter__`` and
        ``epochs``). ``max_steps`` alone is therefore not enough to detect the
        end -- a small dataset can run out of epochs long before ``max_steps``
        is hit (e.g. ``max_steps=100`` with only 60 steps' worth of data). In
        that case the last batch of the last epoch is the final step. Detect it
        so the final checkpoint and consolidated export -- which key off this
        flag (see ``is_ckpt_step`` and the recipes' ``is_final_checkpoint``) --
        are still written.
        """
        if self.stream_exhausted:
            # Between passes self.step and self.epoch already point to the next update.
            return self._synchronized_stream or self.epoch >= self.num_epochs
        # Inside the training loop, the current update has not advanced step yet.
        if self.step + 1 >= self.max_steps:
            return True
        # Last batch of the last epoch when epochs are exhausted before max_steps.
        if self.num_epochs is not None and self.epoch + 1 >= self.num_epochs:
            return self.is_last_batch
        return False

    @property
    def is_last_batch(self) -> bool:
        """
        Returns whether this is the last batch for this epoch.
        """
        if self.epoch_len is None:
            return self._native_stream and self._loader_exhausted and self._step_in_progress
        return (self.step % self.epoch_len) == self.epoch_len - 1

    @property
    def sigterm_received(self) -> bool:
        """
        Returns whether SIGTERM was received.
        """
        if self.sigterm_flag:
            return True
        if self.sig_handler is None:
            return False
        if self._sig_polled_step == self.step:
            return False
        self._sig_polled_step = self.step
        self.sigterm_flag = any(self.sig_handler.signals_received())
        return self.sigterm_flag

    @property
    def epochs(self) -> Iterator[int]:
        """
        Epoch iterator.

        Yields:
            iterator: over epochs
        """
        epoch = self.epoch
        for e in range(epoch, self.num_epochs):
            if (
                (self._synchronized_stream and self.stream_exhausted)
                or self.step >= self.max_steps
                or self.sigterm_received
            ):
                return
            yield e

    def state_dict(self) -> dict[str, Any]:
        """
        Get the current state of the scheduler.

        Returns:
            dict: Step and epoch to resume, plus any observed loader or stream exhaustion.
        """
        # In-loop checkpoints include the yielded window before the iterator advances self.step.
        step = min(self.max_steps, self.step + int(self._step_in_progress))
        if self._synchronized_stream:
            return {"step": step, "epoch": self.epoch, "stream_exhausted": self.stream_exhausted}
        epoch = self.epoch + int(self._loader_exhausted and self._step_in_progress)
        if self._loader_exhausted and self._stateful_loader is not None:
            # Old readers still need the original epoch to drain the restored
            # cursor. Record the next pass separately, including on a re-save.
            saved_epoch = self.epoch if self._checkpoint_epoch is None else self._checkpoint_epoch
            return {"step": step, "epoch": saved_epoch, "resume_epoch": epoch}
        return {"step": step, "epoch": epoch}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """
        Load the scheduler state from a dictionary.

        Args:
            state_dict (dict): Step and epoch, optionally with the next pass after loader exhaustion.
        """
        self.step = state_dict["step"]
        self.epoch = state_dict.get("resume_epoch", state_dict["epoch"])
        self._loader_exhausted = "resume_epoch" in state_dict
        self._checkpoint_epoch = state_dict["epoch"] if self._loader_exhausted else None
        self.stream_exhausted = bool(state_dict.get("stream_exhausted", False))
        self._step_in_progress = False
        # A re-save before the training loop enters set_epoch can start
        # prefetching immediately in StatefulDataLoader.state_dict().
        loader = self._stateful_loader
        if loader is not None and loader.num_workers and loader.batch_size is None:
            self._set_batch_sampler_epoch()


# ---------------------------------------------------------------------------
# Typed config + builder
# ---------------------------------------------------------------------------


@dataclass
class StepSchedulerConfig:
    """User-facing step scheduler configuration.

    These fields correspond to the YAML-configurable parameters of the
    training loop.  Runtime-only values (``dataloader``, ``dp_size``,
    ``local_batch_size``) are passed separately to ``build_step_scheduler``.

    Attributes:
        global_batch_size: Total samples per optimizer step across all GPUs.
        num_epochs: Number of training epochs.  When ``None`` the builder
            derives it from ``max_steps``.  Default: 10.
        max_steps: Hard cap on optimizer steps.  ``None`` means derive from
            ``num_epochs * epoch_len``.
        ckpt_every_steps: Save a checkpoint every N optimizer steps.
            ``None`` defaults to once per epoch.
        save_checkpoint_every_epoch: Also checkpoint at every epoch boundary.
        validate_on_checkpoint: Also run validation on checkpoint steps.
        val_every_steps: Run validation every N optimizer steps.
            ``None`` disables periodic validation.
        log_remote_every_steps: Log to WandB / MLflow every N steps.
        loss_average_window_steps: Rolling window size for averaged training loss
            metrics.
        gc_every_steps: Force ``gc.collect()`` every N steps.
            ``None`` disables manual GC.
        start_step: Initial global step (for checkpoint resume).
        start_epoch: Initial epoch (for checkpoint resume).
        preemption_signal: Signal(s) that trigger a graceful preemption checkpoint, each given as
            a signal number, name (e.g. ``"SIGTERM"``), or a list thereof.  ``None`` disables
            preemption checkpointing.  Default: ``"SIGTERM"``.
    """

    global_batch_size: int = 32
    num_epochs: int | None = 10
    max_steps: int | None = None
    ckpt_every_steps: int | None = 100
    save_checkpoint_every_epoch: bool = True
    validate_on_checkpoint: bool = True
    val_every_steps: int | None = None
    log_remote_every_steps: int = 1
    loss_average_window_steps: int = 50
    gc_every_steps: int | None = None
    start_step: int = 0
    start_epoch: int = 0
    preemption_signal: int | str | list[int | str] | None = "SIGTERM"

    def build(
        self,
        dataloader: DataLoader | None,
        dp_group_size: int,
        local_batch_size: int,
        process_group: ProcessGroup | None = None,
        *,
        synchronized_stream: bool | None = None,
    ) -> StepScheduler:
        """Build the step scheduler.

        Args:
            dataloader: The training dataloader, or None when max_steps is explicit.
            dp_group_size: The size of the data parallel group.
            local_batch_size: The size of the local batch.
            process_group: Process group whose ranks participate in distributed signal handling.
                All ranks participating in training must also agree on stream completion.
            synchronized_stream: Whether to coordinate complete accumulation windows and
                stop at final source exhaustion without restarting the loader. None
                uses the loader's ``synchronized_stream`` capability, defaulting to False.

        Returns:
            Configured StepScheduler.
        """
        kwargs = asdict(self)
        kwargs["local_batch_size"] = local_batch_size
        kwargs["dp_size"] = dp_group_size
        kwargs["dataloader"] = dataloader
        kwargs["process_group"] = process_group
        kwargs["synchronized_stream"] = (
            bool(getattr(dataloader, "synchronized_stream", False))
            if synchronized_stream is None
            else synchronized_stream
        )
        return StepScheduler(**kwargs)
