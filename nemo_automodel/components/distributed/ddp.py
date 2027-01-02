# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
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

import logging
import warnings
from collections.abc import Callable
from typing import TypeVar

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils._pytree import tree_any_only, tree_map_only

from nemo_automodel.components.distributed.activation_checkpointing import (
    apply_submodule_checkpointing,
    detect_kv_sharing_and_maybe_disable_cache,
    is_selective_activation_checkpointing,
)
from nemo_automodel.components.distributed.config import DDPConfig
from nemo_automodel.components.distributed.multimodal_fsdp import supports_empty_forward
from nemo_automodel.components.distributed.parallelizer import (
    _extract_model_layer_groups,
    _filter_layer_groups_for_activation_checkpointing,
    _should_use_hf_native_gradient_checkpointing,
    apply_selective_activation_checkpointing,
)

logger = logging.getLogger(__name__)


_Input = TypeVar("_Input")
_Output = TypeVar("_Output")


class _AttachDDPParameter(torch.autograd.Function):
    """Run a DDP parameter hook without materializing a local gradient."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx, output: torch.Tensor, parameter: torch.Tensor
    ) -> torch.Tensor:
        return output

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad: torch.Tensor) -> tuple[None, None]:
        # A zero would make AdamW update the tower even on all-text steps.
        return None, None


def _keep_media_backward(model: torch.nn.Module, _args: tuple[_Input, ...], output: _Output) -> _Output:
    """Let the reducer run when text-only input bypasses every trainable parameter."""
    if not torch.is_grad_enabled():
        return output
    if tree_any_only(torch.Tensor, lambda t: t.requires_grad, output):
        return output

    # One parameter hook starts DDP's unused-parameter reduction. The loss
    # can consume logits or hidden states, so keep both paths connected.
    parameter = next(p for p in model.parameters() if p.requires_grad)

    def attach(value: torch.Tensor) -> torch.Tensor:
        """Preserve the shape and dtype of each output tensor."""
        return _AttachDDPParameter.apply(value, parameter) if value.is_floating_point() else value

    return tree_map_only(torch.Tensor, attach, output)


def _resolve_ddp_device() -> torch.device:
    """Validate distributed state and return the device owned by this rank."""
    if not dist.is_available():
        raise RuntimeError("torch.distributed not available")
    if not dist.is_initialized():
        raise RuntimeError("expected torch.distributed to be initialized")

    rank = dist.get_rank()
    backend = str(dist.get_backend()).lower()
    if backend == "gloo" and dist.get_world_size() == 1 and torch.cuda.is_available():
        # Single-rank initialization uses Gloo even when it has selected a CUDA device.
        return torch.device("cuda", index=torch.cuda.current_device())
    if "nccl" in backend and torch.cuda.is_available():
        local_gpu = rank % torch.cuda.device_count()
        torch.cuda.set_device(local_gpu)
        return torch.device("cuda", index=local_gpu)
    return torch.device("cpu")


def parallelize_ddp(
    model: torch.nn.Module,
    config: DDPConfig,
    *,
    device: torch.device | None = None,
    reapply_trainability: Callable[[torch.nn.Module], None] | None = None,
) -> torch.nn.Module:
    """Apply activation checkpointing and PyTorch DDP from a typed config."""
    if device is None:
        device = _resolve_ddp_device()

    if dist.get_world_size() == 1:
        logger.info("World size is 1, skipping parallelization.")
        model = model.to(device)
        if device.type == "cuda":
            model = model.to(torch.bfloat16)
        if config.activation_checkpointing:
            if is_selective_activation_checkpointing(config.activation_checkpointing):
                apply_selective_activation_checkpointing(
                    model,
                    activation_checkpointing_scope=config.activation_checkpointing_scope,
                )
            else:
                layer_groups = _extract_model_layer_groups(model)
                layers, ac_scopes = _filter_layer_groups_for_activation_checkpointing(
                    layer_groups,
                    config.activation_checkpointing_scope,
                )
                if _should_use_hf_native_gradient_checkpointing(model, layer_groups, ac_scopes):
                    model.gradient_checkpointing_enable()
                else:
                    apply_submodule_checkpointing(layers, detect_kv_sharing_and_maybe_disable_cache(model))
        if reapply_trainability is not None:
            reapply_trainability(model)
        return model

    if config.activation_checkpointing:
        has_kv_sharing = detect_kv_sharing_and_maybe_disable_cache(model)

        if is_selective_activation_checkpointing(config.activation_checkpointing):
            apply_selective_activation_checkpointing(
                model,
                activation_checkpointing_scope=config.activation_checkpointing_scope,
            )
        else:
            layer_groups = _extract_model_layer_groups(model)
            layers, _ = _filter_layer_groups_for_activation_checkpointing(
                layer_groups,
                config.activation_checkpointing_scope,
            )
            apply_submodule_checkpointing(layers, has_kv_sharing)

    model = model.to(device)
    if reapply_trainability is not None:
        reapply_trainability(model)

    # A text-only rank can skip a trainable tower that a peer uses. DDP
    # must discover unused parameters on each backward, even after no_sync.
    media_params = {
        p
        for module in model.modules()
        if supports_empty_forward(module)
        for p in module.parameters()
        if p.requires_grad
    }
    if media_params and all(not p.requires_grad or p in media_params for p in model.parameters()):
        # Install before DDP inspects the output to determine which hooks will fire.
        model.register_forward_hook(_keep_media_backward)
    if media_params and config.static_graph:
        logger.warning(
            "Disabling DDP static_graph because trainable media modules may be skipped on text-only batches."
        )
    return DDP(
        model,
        device_ids=[device] if device.type == "cuda" else None,
        broadcast_buffers=config.broadcast_buffers,
        bucket_cap_mb=config.bucket_cap_mb,
        find_unused_parameters=config.find_unused_parameters or bool(media_params),
        gradient_as_bucket_view=config.gradient_as_bucket_view,
        static_graph=config.static_graph and not media_params,
    )


class DDPManager:
    """Deprecated compatibility wrapper for PyTorch DDP.

    .. deprecated:: 0.7
        Pass :class:`DDPConfig` through the config-driven infrastructure and
        provide model-specific behavior with :class:`ModelParallelizer`. This
        compatibility class is scheduled for removal in 0.8.

    This manager wraps models with DistributedDataParallel for data-parallel
    distributed training.

    Args:
        config (DDPConfig): Configuration for DDP distributed training.

    """

    def __init__(self, config: DDPConfig) -> None:
        warnings.warn(
            "DDPManager is deprecated and will be removed in 0.8; pass DDPConfig through the "
            "config-driven infrastructure and use ModelParallelizer for model-owned behavior.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.config = config
        self._setup_distributed()

    def __getattr__(self, name: str) -> object:
        return getattr(self.config, name)

    def _setup_distributed(self) -> None:
        """
        Initialize device configuration for DDP.

        Sets the rank, world_size, and device based on the process group backend.
        """
        self.device = _resolve_ddp_device()
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

    def parallelize(
        self,
        model: torch.nn.Module,
        reapply_trainability: Callable[[torch.nn.Module], None] | None = None,
    ) -> torch.nn.Module:
        """
        Wraps the given model with DistributedDataParallel (DDP).

        Moves the model to the initialized device before wrapping. For CUDA devices,
        the device id is passed to DDP as device_ids; for CPU, no device ids are provided.

        Args:
            model (torch.nn.Module): The PyTorch model to be wrapped.
            reapply_trainability: Optional callback that re-resolves parameter
                trainability after model surgery and before DDP construction.

        Returns:
            torch.nn.parallel.DistributedDataParallel: The DDP-wrapped model.
        """
        return parallelize_ddp(
            model,
            self.config,
            device=self.device,
            reapply_trainability=reapply_trainability,
        )
