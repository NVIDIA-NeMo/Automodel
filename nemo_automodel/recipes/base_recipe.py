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

import getpass
import hashlib
import json
import logging
import os
import re
import socket
import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch

from nemo_automodel.shared.torch_patches import apply_torch_patches

apply_torch_patches()
import torch.distributed as dist
import torch.nn as nn
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Optimizer
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from nemo_automodel._transformers.mfu import AutoMFU
from nemo_automodel.components.checkpoint.checkpointing import (
    load_torch_ckpt,
    save_config,
    save_losses,
)
from nemo_automodel.components.checkpoint.utils import (
    find_latest_checkpoint,
    resolve_restore_from_to_checkpoint_dir,
)
from nemo_automodel.components.config.loader import ConfigNode, config_to_yaml_str
from nemo_automodel.components.distributed.config import FSDP2Config
from nemo_automodel.components.distributed.fsdp2 import fsdp2_sharding_enabled
from nemo_automodel.components.distributed.mesh_utils import get_flat_mesh
from nemo_automodel.components.models.common.utils import HAVE_TE, TEFp8Config, TENvfp4Config
from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler
from nemo_automodel.components.moe.mxfp8 import uses_native_mxfp8_experts
from nemo_automodel.components.optim.scheduler import OptimizerParamScheduler
from nemo_automodel.components.quantization.fp8 import uses_hardware_fp8
from nemo_automodel.components.training.garbage_collection import GarbageCollection
from nemo_automodel.components.training.rng import StatefulRNG
from nemo_automodel.components.training.step_scheduler import StepScheduler
from nemo_automodel.components.utils.flops_utils import calculate_mfu
from nemo_automodel.recipes._typed_config import RecipeConfig

if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.fsdp import MixedPrecisionPolicy

    from nemo_automodel.components.checkpoint.config import CheckpointingConfig
    from nemo_automodel.components.distributed.config import DistributedStrategyConfig, MoEParallelizerConfig
    from nemo_automodel.components.distributed.init_utils import DistInfo
    from nemo_automodel.components.distributed.mesh import MeshContext
    from nemo_automodel.components.models.common.utils import BackendConfig

logger = logging.getLogger(__name__)


def _strategy_compute_dtype(
    strategy: "DistributedStrategyConfig | None",
    device_mesh: "DeviceMesh | None",
    *,
    recipe_autocast_dtype: torch.dtype | None = None,
    moe_policy: "MixedPrecisionPolicy | None" = None,
) -> torch.dtype | None:
    """Return the dtype used for CUDA matmuls, or None to infer it from the model."""
    if recipe_autocast_dtype in (torch.bfloat16, torch.float16):
        return recipe_autocast_dtype
    if moe_policy is not None:
        return moe_policy.param_dtype
    if not isinstance(strategy, FSDP2Config) or device_mesh is None:
        return None
    policy_dtype = strategy.mp_policy.param_dtype if strategy.mp_policy is not None else None
    if fsdp2_sharding_enabled(device_mesh):
        return policy_dtype
    # Unsharded FSDP2 decorates the forward with autocast on the mesh's device.
    # A one-rank Gloo mesh autocasts CPU ops even when the model is on CUDA.
    autocast_dtype = strategy.autocast_dtype or policy_dtype
    if device_mesh.device_type == "cuda" and autocast_dtype in (torch.bfloat16, torch.float16):
        return autocast_dtype
    return None


def has_load_restore_state(object):
    """
    Checks whether object has load_state_dict and state_dict functions.

    TODO: also need to check function signatures.

    Args:
        object (any): the object to check.

    Returns:
        bool: returns True if has callable load_state_dict and state_dict
    """
    return all(callable(getattr(object, attr, None)) for attr in ("load_state_dict", "state_dict"))


def is_dataloader(object):
    """
    Checks whether object is a dataloader.

    Args:
        object (any): the object to check.

    Returns:
        bool: returns True if object is a dataloader.
    """
    return isinstance(object, StatefulDataLoader) and has_load_restore_state(object)


def is_tokenizer(object):
    """
    Checks whether object is a tokenizer or VLM processor.

    Args:
        object (any): the object to check.

    Returns:
        bool: returns True if object is a VLM processor or tokenizer.
    """
    return isinstance(object, (ProcessorMixin, PreTrainedTokenizerBase))


def is_lr_scheduler(object):
    """
    Checks whether object is a learning rate scheduler.

    Args:
        object (any): the object to check.

    Returns:
        bool: returns True if object is an OptimizerParamScheduler.
    """
    return isinstance(object, OptimizerParamScheduler) or (
        isinstance(object, list)
        and all(isinstance(item, OptimizerParamScheduler) for item in object)
        and len(object) > 0
    )


def is_optimizer(object):
    """
    Checks whether object is an optimizer.
    """
    return isinstance(object, Optimizer) or (
        isinstance(object, list) and len(object) > 0 and all(isinstance(item, Optimizer) for item in object)
    )


def is_distributed_stateful(object):
    """
    Checks whether object should be saved through distributed checkpointing.
    """
    return bool(getattr(object, "use_distributed_checkpointing", False)) and has_load_restore_state(object)


def is_model(object):
    """
    Checks whether object is a model.
    """
    return isinstance(object, nn.Module) or (
        isinstance(object, list) and len(object) > 0 and all(isinstance(item, nn.Module) for item in object)
    )


def _is_rank_0() -> bool:
    """True if distributed is not initialized or this process is rank 0.
    TODO(@akoumpa): deprecate in favor of deviemesh api
    """
    return not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0


def _dist_barrier(group=None) -> None:
    """Barrier if torch.distributed is initialized.
    TODO(@akoumpa): deprecate in favor of deviemesh api
    """
    if torch.distributed.is_initialized():
        torch.distributed.barrier(group=group)


class BaseRecipe:
    """
    BaseRecipe provides checkpoint load/save functionality for recipes.
    """

    dist_env: "DistInfo"
    mfu_calculator: AutoMFU = AutoMFU()
    timestamp: float

    @staticmethod
    def _distributed_setup_attributes(distributed_setup):
        """Return common recipe attributes derived from a distributed setup."""
        mesh_context = distributed_setup.mesh_context
        return (
            distributed_setup,
            mesh_context,
            distributed_setup.strategy_config,
            mesh_context.device_mesh,
            mesh_context.moe_mesh,
            mesh_context.pp_enabled,
            distributed_setup.pipeline_config,
            distributed_setup.moe_parallel_config,
            distributed_setup.activation_checkpointing,
        )

    def __setattr__(self, key, value):
        """
        Overriden __setattr__ to keep track of stateful classes.

        Args:
            key (str): attribute named.
            value (Any): Value assigned

        Raises:
            ValueError: if __state_tracked is attemped to be overwriten.

        """
        # assuming no one will do recipe.__dict__['__state_tracked'] = None
        if key == "__state_tracked":
            raise ValueError("cannot set __state_tracked")
        if "__state_tracked" not in self.__dict__:
            self.__dict__["__state_tracked"] = set()

        # Track stateful objects unless they are validation/eval components.
        should_track = (
            is_model(value)
            or has_load_restore_state(value)
            or is_tokenizer(value)
            or is_lr_scheduler(value)
            or is_optimizer(value)
            or isinstance(value, (ConfigNode, RecipeConfig))
            or is_dataloader(value)
        )

        if should_track and not any(substr in key.lower() for substr in ("val", "eval", "test", "loss")):
            if key in self.__dict__["__state_tracked"]:
                raise RuntimeError(f"State key {key!r} is already tracked")
            self.__dict__["__state_tracked"].add(key)
        super().__setattr__(key, value)

    def untrack_state(self, *keys: str) -> None:
        """Stop tracking one or more attributes for BaseRecipe checkpointing."""
        tracked = self.__dict__.get("__state_tracked")
        if tracked is None:
            return
        for key in keys:
            tracked.discard(key)

    def _setup_mfu(
        self,
        model: torch.nn.Module,
        *,
        compute_dtype: torch.dtype | Literal["auto"] = "auto",
        recipe_autocast_dtype: torch.dtype | None = None,
    ) -> AutoMFU:
        """Return the MFU calculator for the recipe's precision policy and model.

        An explicit compute dtype bypasses automatic precision selection.
        """

        def infer_compute_dtype(
            *,
            compute_dtype: torch.dtype | Literal["auto"],
            fp8_config: ConfigNode | None,
            backend: "BackendConfig | None",
            moe_config: "MoEParallelizerConfig | None",
            mesh_context: "MeshContext",
            strategy: "DistributedStrategyConfig | None",
        ) -> torch.dtype | None:
            if isinstance(compute_dtype, torch.dtype):
                return compute_dtype
            if compute_dtype != "auto":
                raise TypeError('compute_dtype must be "auto" or a torch.dtype')

            te_quantization = backend.te_quantization if backend is not None else None
            if HAVE_TE and isinstance(te_quantization, TENvfp4Config):
                return torch.float4_e2m1fn_x2
            if (
                (HAVE_TE and isinstance(te_quantization, TEFp8Config))
                # MoK runs the routed-expert GEMMs in MXFP8: E4M3 data with E8M0 block scales.
                or (backend is not None and backend.dispatcher == "mok" and backend.mok.precision == "mxfp8")
                or uses_native_mxfp8_experts(model)
                or (fp8_config and fp8_config.get("enabled", False) and uses_hardware_fp8(model))
            ):
                return torch.float8_e4m3fn
            return _strategy_compute_dtype(
                strategy,
                mesh_context.device_mesh,
                recipe_autocast_dtype=recipe_autocast_dtype,
                moe_policy=moe_config.mp_policy if moe_config is not None and mesh_context.ep_size > 1 else None,
            )

        return AutoMFU.from_config(
            model,
            compute_dtype=infer_compute_dtype(
                compute_dtype=compute_dtype,
                fp8_config=self.cfg.get("fp8"),
                backend=getattr(model, "backend", None),
                moe_config=self.moe_parallel_config,
                mesh_context=self.mesh_context,
                strategy=self.distributed_config,
            ),
        )

    def _autocast_context(self):
        """Return the recipe-level autocast context configured by the strategy."""
        autocast_dtype = getattr(getattr(self, "distributed_config", None), "autocast_dtype", None)
        if autocast_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.dist_env.device.type, dtype=autocast_dtype)

    def _flush_metric_loggers(self) -> None:
        """Write buffered JSONL metrics to disk.

        Called before a checkpoint is saved. A run that crashes later resumes after that checkpoint and
        does not repeat the steps before it, so metrics still in memory would be missing for good.
        """
        for name in ("metric_logger_train", "metric_logger_valid"):
            metric_loggers = getattr(self, name, None)
            for metric_logger in metric_loggers.values() if isinstance(metric_loggers, dict) else [metric_loggers]:
                if metric_logger is None:
                    continue
                try:
                    metric_logger.flush()
                except OSError as e:
                    # Only rank 0 writes metrics; raising here would leave the other ranks waiting in the save.
                    logger.warning("Could not write buffered metrics to disk: %s", e)

    def save_checkpoint(
        self,
        epoch: int,
        step: int,
        train_loss: float,
        val_loss: dict[str, float] | None = None,
        best_metric_key: str = "default",
    ):
        """
        Save the current training state as a checkpoint.

        As long as the object has a 'load_state_dict' and 'state_dict' function, it will be saved.

        Args:
            epoch (int): The current epoch.
            step (int): The current step.
            train_loss (float): The current training loss.
            val_loss (dict[str, float]): The current validation losses.
            best_metric_key (str): The validation metric key used to select the best checkpoint.
        """
        if not self.checkpointer.config.enabled:
            return

        self._flush_metric_loggers()

        # Wait for any in-flight checkpoint (async case) to complete
        self.checkpointer.async_wait()
        self.checkpointer.lifecycle.complete_pending()

        # Free GPU caches before DCP's gather-and-write. DCP allocates NCCL
        # workspace and materializes DTensor shards on GPU; with CPU-offloaded
        # FSDP2 the residual training-time fragments can leave just enough
        # headroom to break the gather (cuda failure 2 / "out of memory").
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        is_dist_initialized = torch.distributed.is_initialized()
        is_rank_0 = not is_dist_initialized or torch.distributed.get_rank() == 0
        path = self.checkpointer.config.checkpoint_dir
        path = os.path.join(path, f"epoch_{epoch}_step_{step}")

        best_metric_name = next(iter(val_loss.keys())) if val_loss and len(val_loss) == 1 else best_metric_key
        best_val_metric = val_loss[best_metric_name] if val_loss else None

        self.checkpointer.lifecycle.reserve(path)

        if is_rank_0:
            logger.info("Saving checkpoint to %s", path)

            def to_item(x):
                if isinstance(x, torch.Tensor):
                    return x.item()
                return x

            # dump the train and val loss to a json file
            loss_dict = {"train_loss": train_loss}
            if val_loss:
                # the name of the key can be "default", so we rename it to "val_loss"
                if len(val_loss) == 1:
                    key = next(iter(val_loss.keys()))
                    loss_dict["val_loss"] = val_loss[key]
                else:
                    loss_dict.update(val_loss)
            save_losses({k: to_item(v) for k, v in loss_dict.items()}, path)

        if is_dist_initialized:
            _dist_barrier(getattr(getattr(self, "mesh_context", None), "process_group", None))

        model, optimizer, scheduler, tokenizer, config = None, None, None, None, None
        step_scheduler = getattr(self, "step_scheduler", None)
        is_final_checkpoint = bool(getattr(step_scheduler, "is_last_step", False))

        for key in sorted(self.__dict__["__state_tracked"]):
            if is_model(getattr(self, key)):
                if key == "teacher_model":
                    continue
                model = getattr(self, key)
            elif is_optimizer(getattr(self, key)):
                optimizer = getattr(self, key)
            elif isinstance(getattr(self, key), (ConfigNode, RecipeConfig)):
                config = getattr(self, key)
            elif is_lr_scheduler(getattr(self, key)):
                scheduler = getattr(self, key)
            elif is_tokenizer(getattr(self, key)):
                tokenizer = getattr(self, key)
            elif isinstance(getattr(self, key), StatefulRNG):
                self.checkpointer.save_on_global_ranks(getattr(self, key), key, path)
            elif is_dataloader(getattr(self, key)):
                self.checkpointer.save_on_dp_ranks(getattr(self, key), key, path)
            elif is_distributed_stateful(getattr(self, key)):
                self.checkpointer.save_distributed_state(getattr(self, key), key, path)
            else:
                # Rank-0 write followed by collectives, so it goes through the same
                # guard: a failure here must abort every rank, not just this one.
                # The tracked-state names are identical on every rank, so the loop
                # issues the same reductions everywhere.
                self.checkpointer.lifecycle.run_coordinator_step(
                    lambda key=key: torch.save(
                        getattr(self, key).state_dict(),
                        os.path.join(path, f"{key}.pt"),
                    ),
                    description=f"write {key} state to {path}",
                )

        # For multi-stage PP models, use checkpointer directly to handle all parts
        # For single models, use save_pretrained for HF-compatible API
        if isinstance(model, list) and len(model) > 1:
            self.checkpointer.save_model(
                model,
                path,
                peft_config=self.peft_config,
                tokenizer=tokenizer,
                is_final_checkpoint=is_final_checkpoint,
            )
        else:
            unwrapped_model = model[0] if isinstance(model, list) else model
            # Unwrap DDP if present
            if isinstance(unwrapped_model, DistributedDataParallel):
                unwrapped_model = unwrapped_model.module
            # Models with HFCheckpointingMixin route save_pretrained through checkpointer.save_model (DCP).
            # Models without it (e.g. diffusers) would use their native save_pretrained which fails on
            # FSDP2-sharded DTensors, so fall back to checkpointer.save_model directly.
            if hasattr(unwrapped_model, "save_pretrained") and hasattr(unwrapped_model.save_pretrained, "__func__"):
                from nemo_automodel.components.models.common.hf_checkpointing_mixin import HFCheckpointingMixin

                if isinstance(unwrapped_model, HFCheckpointingMixin):
                    unwrapped_model.save_pretrained(
                        save_directory=path,
                        checkpointer=self.checkpointer,
                        tokenizer=tokenizer,
                        peft_config=self.peft_config,
                        is_final_checkpoint=is_final_checkpoint,
                    )
                else:
                    self.checkpointer.save_model(
                        model=unwrapped_model,
                        weights_path=path,
                        peft_config=self.peft_config,
                        tokenizer=tokenizer,
                        is_final_checkpoint=is_final_checkpoint,
                    )
            else:
                self.checkpointer.save_model(
                    model=unwrapped_model,
                    weights_path=path,
                    peft_config=self.peft_config,
                    tokenizer=tokenizer,
                    is_final_checkpoint=is_final_checkpoint,
                )

        if self.checkpointer.config.save_optimizer:
            # Sync before checkpointing for Dion
            optimizers = optimizer if isinstance(optimizer, list) else [optimizer]
            for opt in optimizers:
                if hasattr(opt, "synchronize_for_checkpoint"):
                    opt.synchronize_for_checkpoint()
        self.checkpointer.save_optimizer(
            optimizer,
            model,
            path,
            scheduler,
            optimizer_part_ids=self._get_optimizer_checkpoint_part_ids(),
        )
        save_config(config.to_yaml_dict(use_orig_values=True), path)
        if is_dist_initialized:
            _dist_barrier(getattr(getattr(self, "mesh_context", None), "process_group", None))

        # Update latest symlink according to sync/async behavior
        if getattr(self.checkpointer.config, "is_async", False):
            self.checkpointer.lifecycle.defer_publication(
                path,
                best_val_metric=float(best_val_metric) if best_val_metric is not None else None,
                metric_key=best_metric_name,
            )
        else:
            self.checkpointer.lifecycle.publish(
                path,
                best_val_metric=float(best_val_metric) if best_val_metric is not None else None,
                metric_key=best_metric_name,
            )

        # Staging holds the source buffers until it completes, so drain it before
        # reclaiming memory below. Waiting here (rather than right after the save)
        # overlaps staging with the config write, barrier, and symlink update.
        if self.checkpointer.config.wait_for_staging:
            self.checkpointer.maybe_wait_for_staging()

        # Release NCCL workspace and DCP gather scratch back to the allocator.
        # Without this, the next training step's backward sees a fragmented
        # heap (~74 GB still resident on tight 14B FSDP2 runs) and OOMs.
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def _finalize_and_close_checkpointer(self) -> None:
        """Finalize pending checkpoint publication and always close the checkpointer."""
        checkpointer = getattr(self, "checkpointer", None)
        if checkpointer is None:
            return
        checkpointer.finalize()

    def _load_checkpoint_tracked_state(self, ckpt_dir: str):
        """Load tracked state and return (model, optimizer, scheduler) for downstream loader calls."""
        model, optimizer, scheduler = None, None, None

        for key in sorted(self.__dict__["__state_tracked"]):
            obj = getattr(self, key)
            if is_model(obj):
                if key == "teacher_model":
                    continue
                model = obj
            elif is_optimizer(obj):
                optimizer = obj
            elif is_lr_scheduler(obj):
                scheduler = obj
            elif isinstance(obj, StatefulRNG):
                self.checkpointer.load_on_global_ranks(obj, key, ckpt_dir)
            elif is_dataloader(obj):
                self.checkpointer.load_on_dp_ranks(obj, key, ckpt_dir)
            elif is_distributed_stateful(obj):
                self.checkpointer.load_distributed_state(obj, key, ckpt_dir)
            elif is_tokenizer(obj) or isinstance(obj, (ConfigNode, RecipeConfig)):
                # we don't need to load the tokenizer or config from the checkpoint
                # we only save the tokenizer for consolidated checkpoints for downstream use
                continue
            else:
                obj.load_state_dict(
                    load_torch_ckpt(
                        os.path.join(ckpt_dir, f"{key}.pt"),
                        weights_only=not self.checkpointer.config.allow_legacy_pickle_restore,
                    )
                )

        return model, optimizer, scheduler

    def _resolve_checkpoint_dir(self, checkpoint_config: "CheckpointingConfig") -> str | Path | None:
        """Move this run to a directory of its own when ``checkpoint_dir`` holds another model's checkpoints.

        Without ``restore_from``, a run resumes from the latest checkpoint in ``checkpoint_dir``. A
        checkpoint saved for a different model configuration can be neither resumed nor saved next
        to: the checkpoint lifecycle never overwrites a published checkpoint, so the run would fail
        at the first step that the other run already saved. The run starts fresh in
        ``<checkpoint_dir>/<model>-<signature hash>`` instead (see ``_own_checkpoint_subdir``), and
        a relaunch picks the same subdirectory and resumes from it.

        ``load_checkpoint`` calls this before it auto-detects a checkpoint. The checkpointer reads
        ``checkpoint_dir`` at each save, so its checkpoints follow. Files that setup created earlier,
        such as ``training.jsonl`` and ``validation.jsonl``, stay in ``checkpoint_dir``.

        Args:
            checkpoint_config: The checkpointer's config. Its ``checkpoint_dir`` is updated in place.

        Returns:
            The latest checkpoint in the selected directory, if any.
        """
        checkpoint_dir = os.fspath(checkpoint_config.checkpoint_dir)
        own_dir = os.path.join(checkpoint_dir, _own_checkpoint_subdir(self.cfg))
        own_latest = find_latest_checkpoint(own_dir)
        if own_latest is not None:
            message = f"Saving checkpoints to {own_dir}, which holds this run's checkpoints from an earlier launch."
        else:
            latest = find_latest_checkpoint(checkpoint_dir)
            if latest is None:
                return None
            ok, reason = _is_checkpoint_model_config_compatible(self.cfg, latest)
            if ok:
                return latest
            # A redirected run publishes its LATEST at the configured root too.
            # The original run can still resume from a checkpoint directly in that root.
            if Path(os.path.abspath(latest)).parent != Path(os.path.abspath(checkpoint_dir)):
                direct = find_latest_checkpoint(checkpoint_dir, direct_only=True)
                if direct is not None and _is_checkpoint_model_config_compatible(self.cfg, direct)[0]:
                    return direct
            message = (
                f"{checkpoint_dir} holds {latest}, saved for a different model configuration ({reason}). "
                f"This run saves its checkpoints to {own_dir} instead; set checkpoint.checkpoint_dir to "
                "choose another directory."
            )
        if _is_rank_0():
            logging.warning(message)
        checkpoint_config.checkpoint_dir = own_dir
        return own_latest

    def load_checkpoint(self, restore_from: str | None = None):
        """
        Loads checkpoint with automatic compatibility checking.

        This method will:
        - If restore_from is set to a path or "LATEST": resolve and load that checkpoint
        - If restore_from is None: auto-detect the latest checkpoint in checkpoint_dir, after moving the
          run to a subdirectory of its own if checkpoint_dir holds another model's checkpoints (see
          ``_resolve_checkpoint_dir``)
        - Before loading, check if the checkpoint is compatible with the current model config
        - If an explicitly requested checkpoint is incompatible: warn and proceed with the restore anyway

        Args:
            restore_from: Path to checkpoint directory to restore from. Options:
                         - None: Auto-detect latest checkpoint in checkpoint_dir
                         - "LATEST": Explicitly auto-detect latest checkpoint
                         - "epoch_0_step_100": Subdirectory name (relative to checkpoint_dir)
                         - "./path/to/checkpoint": Absolute or relative path
        """
        if not self.checkpointer.config.enabled:
            if _is_rank_0() and restore_from is not None:
                print("Enable checkpointing to resume from a checkpoint, skipping...", flush=True)
            return

        is_rank_0 = _is_rank_0()

        if restore_from:
            ckpt_dir = resolve_restore_from_to_checkpoint_dir(self.checkpointer.config.checkpoint_dir, restore_from)
            if ckpt_dir is None:
                # LATEST keyword with no checkpoints found
                if is_rank_0:
                    logging.warning(
                        "restore_from='LATEST' specified but no checkpoint found in "
                        f"{self.checkpointer.config.checkpoint_dir}. Starting fresh."
                    )
                return
            self.checkpointer.lifecycle.validate_checkpoint_dir_exists(ckpt_dir, restore_from)
        else:
            # Auto-detect latest checkpoint
            ckpt_dir = self._resolve_checkpoint_dir(self.checkpointer.config)
            if ckpt_dir is None:
                return
            ckpt_dir = str(ckpt_dir)

        # Check if the checkpoint is compatible with the current model configuration.
        #  - Auto-detected checkpoints (restore_from=None) are SKIPPED when
        #    incompatible, because they likely belong to a different training run
        #    that happened to share the same checkpoint_dir. _resolve_checkpoint_dir
        #    above has already moved the run off such a directory.
        #  - Explicitly requested checkpoints still proceed (user's intent).
        cfg = getattr(self, "cfg", None)
        if cfg is not None:
            ok, reason = _is_checkpoint_model_config_compatible(cfg, ckpt_dir)
            if not ok:
                if not restore_from:
                    # Auto-detected: skip restore to avoid loading stale/incompatible checkpoints.
                    # The return must happen on ALL ranks; restricting it to rank 0 would
                    # cause non-rank-0 processes to continue into collective load operations
                    # (e.g. set_model_state_dict with broadcast_from_rank0) while rank 0 has
                    # already exited, leading to a deadlock.
                    if is_rank_0:
                        logging.warning(
                            f"Auto-detected checkpoint at {ckpt_dir} is incompatible with current "
                            f"model configuration: {reason}. Skipping restore."
                        )
                    return
                else:
                    # Explicit restore_from: warn but honour the user's request
                    if is_rank_0:
                        logging.warning(
                            f"Checkpoint at {ckpt_dir} may be incompatible with current model "
                            f"configuration: {reason}. Proceeding with restore anyway."
                        )

        if is_rank_0:
            print(f"Loading checkpoint from {ckpt_dir}", flush=True)

        model, optimizer, scheduler = self._load_checkpoint_tracked_state(ckpt_dir)

        # Composite models (e.g. ``Gemma4WithDrafter``) save weights to multiple
        # HF-format sub-directories instead of a single ``model/`` dir. Dispatch
        # to the model's own ``load_pretrained`` when it provides one so the
        # composite knows how to read its custom layout. This mirrors the
        # save-side dispatch in ``save_checkpoint``.
        from torch.nn.parallel import DistributedDataParallel

        # ``model`` here may be a single ``nn.Module`` (LLM/diffusion recipes)
        # or a ``list[nn.Module]`` (VLM recipe stores ``self.model_parts``).
        # Peek at the first element when given a single-item list so we can
        # check for the composite hook regardless of recipe shape.
        candidate = model[0] if isinstance(model, list) and len(model) == 1 else model
        if isinstance(candidate, DistributedDataParallel):
            candidate = candidate.module
        if hasattr(candidate, "load_pretrained") and hasattr(candidate.load_pretrained, "__func__"):
            candidate.load_pretrained(ckpt_dir, checkpointer=self.checkpointer)
        else:
            self.checkpointer.load_model(model, os.path.join(ckpt_dir, "model"))
        self.checkpointer.load_optimizer(
            optimizer,
            model,
            ckpt_dir,
            scheduler,
            optimizer_part_ids=self._get_optimizer_checkpoint_part_ids(),
        )

    def _log_experiment_details(self):
        """Log metadata and config on main rank using YAML markers."""
        if not getattr(self, "dist_env", None) or not getattr(self.dist_env, "is_main", False):
            return
        details = {
            "Timestamp": datetime.now().isoformat(timespec="seconds"),
            "User": getpass.getuser(),
            "Host": socket.gethostname(),
            "World size": getattr(self.dist_env, "world_size", None),
            "Backend": getattr(getattr(self, "cfg", {}), "get", lambda *_: None)("dist_env.backend", "nccl"),
            "Recipe": self.__class__.__name__,
            "Model name": getattr(getattr(self, "cfg", None), "model", None)
            and getattr(self.cfg.model, "pretrained_model_name_or_path", None),
        }
        try:
            details_yaml = yaml.safe_dump(details, sort_keys=False, default_flow_style=False).strip()
            for line in ("Experiment_details:\n" + details_yaml).splitlines():
                logging.info(line)
        except yaml.YAMLError:
            logging.info(f"Experiment details: {details}")
        # Config (print original placeholders for reproducibility; no internal keys like _original_strings)
        try:
            cfg_obj = getattr(self, "cfg", None)
            cfg_yaml = config_to_yaml_str(cfg_obj, use_orig_values=True)
            if cfg_yaml:
                print(cfg_yaml, flush=True)
        except (AttributeError, TypeError, ValueError, yaml.YAMLError):
            logger.info("Recipe config: <unavailable>", exc_info=True)

    def _log_library_versions(self):
        """Log import paths and versions for nemo_automodel, transformers, and torch."""
        if not getattr(self, "dist_env", None) or not getattr(self.dist_env, "is_main", False):
            return
        nemo_am = None
        try:
            import nemo_automodel as nemo_am

            nemo_path = Path(getattr(nemo_am, "__file__", "<unknown>")).resolve().as_posix()
        except (ImportError, OSError, RuntimeError):
            nemo_path = "<unknown>"
        hf_transformers = None
        try:
            import transformers as hf_transformers

            tfm_path = Path(getattr(hf_transformers, "__file__", "<unknown>")).resolve().as_posix()
        except (ImportError, OSError, RuntimeError):
            tfm_path = "<unknown>"
        libs = {
            "nemo_automodel": {"version": getattr(nemo_am, "__version__", None), "import_path": nemo_path},
            "transformers": {"version": getattr(hf_transformers, "__version__", None), "import_path": tfm_path},
            "torch": {"version": torch.__version__, "cuda": getattr(torch.version, "cuda", None)},
        }
        logging.info("Library versions:")
        for key, value in libs.items():
            if "cuda" in value:
                logging.info(f"- {key}: {value['version']} CUDA {value['cuda']}")
            else:
                logging.info(f"- {key}: {value['version']} ({value['import_path']})")

    def _log_model_and_optimizer_details(
        self,
        model: nn.Module | list[nn.Module] | None = None,
        optimizer: Optimizer | list[Optimizer] | None = None,
        lr_scheduler: OptimizerParamScheduler | list[OptimizerParamScheduler] | None = None,
    ):
        """Log model repr, parameter stats, param norm, optimizer and lr scheduler with YAML markers."""
        # Model repr
        if not isinstance(model, list):
            model = [model]

        for i, m in enumerate(model):
            if m is None:
                logging.info(f"Model Part {i}: <unavailable>")
                continue

            model_str = str(m)
            model_lines = model_str.splitlines()
            logging.info(f"Model Part {i}:")
            for line in model_lines[:40]:
                logging.info(line)
            if len(model_lines) > 40:
                logging.info("...")

        # Optimizer
        if optimizer:
            if not isinstance(optimizer, list):
                optimizer = [optimizer]
            for opt in optimizer:
                for line in ("Optimizer:\n" + str(opt)).splitlines():
                    logging.info(line)
        else:
            logging.info("Optimizer: <unavailable>")

        # LR scheduler
        if lr_scheduler:
            if not isinstance(lr_scheduler, list):
                lr_scheduler = [lr_scheduler]
            for sched in lr_scheduler:
                for line in ("LR scheduler:\n" + str(sched)).splitlines():
                    logging.info(line)
        else:
            logging.info("LR scheduler: <unavailable>")

    def _log_step_scheduler_details(self, step_scheduler: StepScheduler):
        """Log step scheduler details."""
        attrs = {
            "Gradient accumulation steps": step_scheduler.grad_acc_steps,
            "Checkpoint every steps": step_scheduler.ckpt_every_steps,
            "Garbage collect every steps": getattr(step_scheduler, "gc_every_steps", None),
            "Current Epoch": step_scheduler.epoch,
            "Number of epochs": step_scheduler.num_epochs,
            "Validation every steps": step_scheduler.val_every_steps,
            "Max train steps": step_scheduler.max_steps,
        }
        retention_policy = self._checkpoint_retention_policy_message()
        if retention_policy is not None:
            attrs["Checkpoint retention"] = retention_policy
        logging.info("Step scheduler:")
        for k, v in attrs.items():
            logging.info(f"- {k}: {v}")

    def _checkpoint_retention_policy_message(self, checkpoint_config=None) -> str | None:
        """Return the user-facing checkpoint retention policy message, if available."""
        if checkpoint_config is None:
            checkpoint_config = getattr(getattr(self, "checkpointer", None), "config", None)
        if checkpoint_config is None:
            return None
        if not getattr(checkpoint_config, "enabled", True):
            return "inactive because checkpointing is disabled"
        if not hasattr(checkpoint_config, "max_recent_checkpoints"):
            return None

        max_recent_checkpoints = checkpoint_config.max_recent_checkpoints
        if max_recent_checkpoints is None:
            return "disabled; keeping all checkpoints (checkpoint.max_recent_checkpoints=None)"
        checkpoint_label = "checkpoint directory" if max_recent_checkpoints == 1 else "checkpoint directories"
        return (
            f"keeping the most recent {max_recent_checkpoints} {checkpoint_label}, "
            "plus pointer-protected checkpoints "
            f"(checkpoint.max_recent_checkpoints={max_recent_checkpoints})"
        )

    def _log_checkpoint_retention_policy(self, checkpoint_config=None) -> None:
        """Log the checkpoint retention policy without requiring a StepScheduler."""
        retention_policy = self._checkpoint_retention_policy_message(checkpoint_config)
        if retention_policy is not None:
            logging.info("Checkpoint retention: %s", retention_policy)

    def _setup_garbage_collection(self, step_scheduler: StepScheduler | None = None) -> None:
        """Initialize manual garbage collection based on step scheduler config."""
        if step_scheduler is None:
            step_scheduler = getattr(self, "step_scheduler", None)

        gc_every_steps = getattr(step_scheduler, "gc_every_steps", None)
        if gc_every_steps is None:
            self.garbage_collector = None
            return

        self.garbage_collector = GarbageCollection(gc_every_steps=gc_every_steps)

    def _maybe_collect_garbage(self) -> None:
        """Run manual garbage collection if the current step is configured for it."""
        step_scheduler = getattr(self, "step_scheduler", None)
        garbage_collector = getattr(self, "garbage_collector", None)
        if step_scheduler is None or garbage_collector is None:
            return

        garbage_collector.run(step_scheduler.step)

    def _get_dp_group(self, include_cp: bool = False):
        device_mesh = getattr(self, "device_mesh", None)
        if not device_mesh:
            return None

        dp_mesh = get_flat_mesh(device_mesh, "dp")
        if include_cp and device_mesh["cp"].size() > 1:
            dp_mesh = get_flat_mesh(device_mesh, "dp_cp")
        if dp_mesh.size() == 1:
            return None
        return dp_mesh.get_group()

    def _get_dp_group_size(self, include_cp: bool = False):
        device_mesh = getattr(self, "device_mesh", None)
        if not device_mesh:
            if dist.is_initialized():
                return dist.get_world_size()
            return 1

        dp_mesh = get_flat_mesh(device_mesh, "dp")
        if include_cp and device_mesh["cp"].size() > 1:
            dp_mesh = get_flat_mesh(device_mesh, "dp_cp")
        return dp_mesh.size()

    def _get_cp_group_size(self):
        device_mesh = getattr(self, "device_mesh", None)
        if not device_mesh or device_mesh["cp"].size() == 1:
            return 1
        return device_mesh["cp"].size()

    def _set_moe_aux_loss_backward_scale(self, *, num_batches: int, num_label_tokens: int) -> None:
        """Set the per-microbatch MoE auxiliary-loss scale for one optimizer step.

        The base scale averages accumulation microbatches and restores the CP
        sum lost in the flattened DP-CP gradient average. PP additionally needs
        to compensate for its post-backward token normalization.
        """
        num_model_microbatches = num_batches
        if self.pp_enabled:
            num_model_microbatches *= self.pp.pp_batch_size // self.pp.pp_microbatch_size

        scale = self._get_cp_group_size() / num_model_microbatches
        if self.pp_enabled and num_label_tokens > 0:
            scale *= num_label_tokens / self._get_dp_group_size(include_cp=True)
        MoEAuxLossAutoScaler.main_loss_backward_scale = torch.tensor(scale)

    def _get_dp_rank(self, include_cp: bool = False):
        device_mesh = getattr(self, "device_mesh", None)
        if not device_mesh:
            # For DDP without a device mesh, the global rank is the DP rank.
            if dist.is_initialized():
                return dist.get_rank()
            return 0

        dp_mesh = get_flat_mesh(device_mesh, "dp")
        if include_cp and device_mesh["cp"].size() > 1:
            dp_mesh = get_flat_mesh(device_mesh, "dp_cp")
        if dp_mesh.size() == 1:
            return 0
        return dp_mesh.get_local_rank()

    def _get_tp_rank(self):
        device_mesh = getattr(self, "device_mesh", None)
        if not device_mesh or device_mesh["tp"].size() == 1:
            return 0
        return device_mesh.get_local_rank("tp")

    def _get_pp_rank(self):
        # PP is a special case because it'll only be present in the device mesh if pp is enabled
        device_mesh = getattr(self, "device_mesh", None)
        if not device_mesh or "pp" not in device_mesh.mesh_dim_names or device_mesh["pp"].size() == 1:
            return 0
        return device_mesh.get_local_rank("pp")

    def _get_pp_group(self):
        """Return the pipeline-parallel process group, or None when pp is disabled.

        Threaded to the checkpointer so PEFT adapters are gathered across PP
        stages at save time; without it the on-disk adapter only contains the
        local stage's layers (see ``_gather_peft_state_dict_across_pp``).
        """
        dm = self.device_mesh
        if dm is None or "pp" not in dm.mesh_dim_names or dm["pp"].size() == 1:
            return None
        return dm["pp"].get_group()

    def _get_optimizer_checkpoint_part_ids(self) -> list[int] | None:
        """Return globally unique stage indices for local pipeline optimizers."""
        pipeline = getattr(self, "pp", None)
        if pipeline is None:
            return None
        stages = pipeline.info.stages
        if stages is None:
            raise RuntimeError("Pipeline optimizer checkpointing requires AutoPipeline.build() to complete first.")
        return [stage.stage_index for stage in stages]

    def _dp_allreduce(self, tensor, op=dist.ReduceOp.SUM, include_cp: bool = False):
        dp_group = self._get_dp_group(include_cp=include_cp)
        if getattr(self, "device_mesh", None) and dp_group is None:
            return tensor
        if dp_group is not None or dist.is_initialized():
            if not tensor.is_cuda and torch.cuda.is_available():
                tensor = tensor.pin_memory().to(
                    device=torch.device("cuda", torch.cuda.current_device()), non_blocking=True
                )
            dist.all_reduce(tensor, op=op, group=dp_group)
            tensor = tensor.cpu()
        return tensor

    def _step_throughput(
        self, batches: Sequence[Mapping[str, torch.Tensor]], num_tokens_in_batch: float
    ) -> tuple[float, float | None]:
        """Advance the step timer and return the step's tokens/s and MFU.

        MFU is ``None`` when the model has no FLOPs formula, there are no batches,
        or a batch lacks ``input_ids``.
        """
        t = time.perf_counter()
        time_delta = t - self.timestamp
        self.timestamp = t
        tps = num_tokens_in_batch / time_delta

        if not batches:
            return tps, None
        mfu_calculator = self.mfu_calculator
        step_flops = 0.0
        for batch in batches:
            input_ids = batch.get("input_ids")
            if input_ids is None:
                return tps, None
            batch_flops = mfu_calculator.get_flops(input_ids)
            if batch_flops is None:
                return tps, None
            step_flops += float(batch_flops)

        # Sum over DP ranks only, like the token count. Every CP rank of a DP replica holds
        # the same unsharded batches (CP shards a copy inside the step), so including CP
        # would count each sequence's FLOPs cp_size times.
        step_flops = self._dp_allreduce(
            torch.tensor(step_flops, dtype=torch.float64, device=self.dist_env.device)
        ).item()
        mfu = calculate_mfu(
            step_flops / 1e12,
            self.dist_env.world_size,
            time_delta,
            reference_mfu=mfu_calculator.reference_mfu,
        )
        return tps, mfu

    def _make_progress_bar(self, total: int | None = None, initial: int = 0):
        """Create a tqdm progress bar on rank 0; returns None on other ranks.

        Without arguments the totals come from ``self.step_scheduler``; recipes
        without a step scheduler (e.g. the EAGLE family) pass ``total`` and
        ``initial`` explicitly.
        """
        if not _is_rank_0():
            return None
        from tqdm import tqdm

        if total is None:
            total = getattr(self.step_scheduler, "max_steps", None)
            initial = getattr(self.step_scheduler, "step", 0)
        return tqdm(
            total=total,
            initial=initial,
            desc="Training",
            unit="step",
            dynamic_ncols=True,
        )

    def _update_progress_bar(self, pbar, metrics: dict) -> None:
        """Update tqdm bar with loss/lr/tps from a metrics dict (no-op if pbar is None)."""
        if pbar is None:
            return
        postfix = {}
        for loss_key in ("loss", "Loss/Train_Total"):
            if loss_key in metrics:
                postfix["loss"] = f"{metrics[loss_key]:.4f}"
                break
        for lr_key in ("lr", "Train/lr"):
            if lr_key in metrics:
                postfix["lr"] = f"{metrics[lr_key]:.2e}"
                break
        for tps_key in ("tps", "Train/tps"):
            if tps_key in metrics:
                postfix["tps"] = f"{metrics[tps_key]:.0f}"
                break
        pbar.set_postfix(**postfix)
        pbar.update(1)


def _extract_model_signature(cfg: dict) -> dict:
    """
    Extract a stable subset of the model config used to decide checkpoint compatibility.

    This includes model architecture fields AND training-mode indicators (e.g. PEFT)
    that affect the checkpoint format.
    """
    if not isinstance(cfg, dict):
        return {}
    model_cfg = cfg.get("model", {})
    if not isinstance(model_cfg, dict):
        model_cfg = {}
    keys = (
        # the most common identifier in this repo's configs
        "pretrained_model_name_or_path",
        # common HF config-ish fields that indicate architecture
        "architectures",
        "model_type",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "intermediate_size",
        "vocab_size",
        "tie_word_embeddings",
        "rope_theta",
        "rope_scaling",
    )
    sig = {k: model_cfg.get(k, None) for k in keys}

    # PEFT presence affects checkpoint format (adapter-only vs full model).
    # A PEFT checkpoint is NOT loadable into a non-PEFT model and vice-versa.
    peft_cfg = cfg.get("peft", None)
    sig["_has_peft"] = peft_cfg is not None and isinstance(peft_cfg, dict)

    recipe_args = cfg.get("recipe_args")
    if isinstance(recipe_args, dict) and "target_model_name_or_path" in recipe_args:
        sig["target_model_name_or_path"] = recipe_args["target_model_name_or_path"]
        sig["draft_recipe"] = cfg.get("recipe")
        draft_keys = (
            "aux_layer_ids",
            "block_size",
            "conv_group_size",
            "conv_kernel_size",
            "draft_sliding_window",
            "draft_vocab_size",
            "eagle4",
            "emb_dim",
            "fc_norm",
            "markov_head_type",
            "markov_rank",
            "mtp_steps",
            "num_depths",
            "num_draft_layers",
            "num_query_tokens",
            "parallel_drafting",
            "selected_token_ids_path",
            "selector_rank",
            "target_layer_ids",
            "target_num_hidden_layers",
        )
        sig["draft_settings"] = {
            k: v for k, v in recipe_args.items() if v is not None and (k.startswith("draft_num_") or k in draft_keys)
        }

    return sig


def _normalize_signature_value(v):
    """
    Normalize a signature value so that YAML round-trip and minor type differences
    (e.g. int vs str, ConfigNode vs dict) do not cause false mismatches.
    """
    if v is None:
        return None
    if isinstance(v, bool) or (isinstance(v, float) and v.is_integer()):
        return int(v)
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, str):
        # YAML may round-trip numbers as strings; normalize so 32 and "32" match
        try:
            return int(v)
        except ValueError:
            try:
                f = float(v)
            except ValueError:
                return v
            return int(f) if f.is_integer() else f
    if isinstance(v, dict):
        return {k: _normalize_signature_value(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_normalize_signature_value(x) for x in v]
    # ConfigNode or other: try to treat as scalar for comparison
    if hasattr(v, "_orig_value"):
        return _normalize_signature_value(getattr(v, "_orig_value"))
    return v


def _normalize_model_signature(signature: dict) -> dict:
    """Use the same canonical values for compatibility and directory naming."""
    text_keys = {"pretrained_model_name_or_path", "target_model_name_or_path", "draft_recipe"}
    return {
        key: value if key in text_keys or key == "_has_peft" else _normalize_signature_value(value)
        for key, value in signature.items()
    }


def _current_config_dict(current_cfg: ConfigNode | RecipeConfig) -> dict:
    """Return the run config in the form ``save_checkpoint`` writes to ``config.yaml``.

    Prefers the effective YAML-ready representation, which carries runtime overrides and the
    same value types as the saved file, so signatures computed from both sides compare equal.

    Args:
        current_cfg: The run config.

    Returns:
        The config as a plain dict, or an empty dict when it cannot be converted.
    """
    try:
        if hasattr(current_cfg, "to_yaml_dict"):
            return current_cfg.to_yaml_dict(use_orig_values=True)
        if hasattr(current_cfg, "raw_config"):
            return current_cfg.raw_config
        if hasattr(current_cfg, "to_dict"):
            return current_cfg.to_dict()
        return dict(current_cfg)
    except (AttributeError, TypeError, ValueError):
        return {}


def _own_checkpoint_subdir(current_cfg: ConfigNode | RecipeConfig) -> str:
    """Name the subdirectory of ``checkpoint_dir`` that a run moves to when the directory holds another model's checkpoints.

    The name is the model's base name followed by a hash of the run's model signature (see
    ``_extract_model_signature``). Every launch of the same run gets the same name, and runs
    whose checkpoints are incompatible get different names.

    Args:
        current_cfg: The run config.

    Returns:
        A directory name such as ``Qwen3-8B-1a2b3c4d``.
    """
    signature = _extract_model_signature(_current_config_dict(current_cfg))
    normalized = _normalize_model_signature(signature)
    digest = hashlib.sha256(json.dumps(normalized, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:8]
    model_path = signature.get("target_model_name_or_path") or signature.get("pretrained_model_name_or_path")
    model_name = os.path.basename(str(model_path or "").rstrip("/"))
    return f"{re.sub(r'[^A-Za-z0-9._-]+', '_', model_name) or 'model'}-{digest}"


def _is_checkpoint_model_config_compatible(
    current_cfg: ConfigNode | RecipeConfig, ckpt_dir: str | Path
) -> tuple[bool, str]:
    """
    Compare the checkpoint's saved ``config.yaml`` model signature to the
    current run's model signature.

    Uses the effective YAML-ready config (when available) for comparison so
    runtime overrides are checked against the same representation saved in
    the checkpoint. Round-tripping through YAML preserves types, avoiding
    false mismatches that would arise from using ``to_dict()`` (which may
    apply type conversions).
    """
    config_path = os.path.join(os.fspath(ckpt_dir), "config.yaml")
    if not os.path.exists(config_path):
        return True, "checkpoint has no config.yaml (cannot validate)"
    try:
        with open(config_path, "r") as f:
            ckpt_cfg = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError) as e:
        return True, f"failed to read checkpoint config.yaml (cannot validate): {e}"

    ckpt_sig = _extract_model_signature(ckpt_cfg)
    cur_sig = _extract_model_signature(_current_config_dict(current_cfg))
    if not ckpt_sig or not cur_sig:
        return True, "could not extract model signature (cannot validate)"

    if _normalize_model_signature(cur_sig) != _normalize_model_signature(ckpt_sig):
        return False, f"model signature mismatch (checkpoint={ckpt_sig}, current={cur_sig})"
    return True, "model signature matches"
