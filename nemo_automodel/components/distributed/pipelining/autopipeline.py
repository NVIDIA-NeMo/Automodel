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

import inspect
import logging
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.pipelining.microbatch import BlockMask, TensorChunkSpec, split_args_kwargs_into_chunks
from torch.distributed.pipelining.microbatch import _Replicate as ReplicateChunkSpec
from torch.distributed.pipelining.schedules import _PipelineSchedule
from torch.distributed.pipelining.stage import PipelineStage
from torch.utils._pytree import tree_map

from nemo_automodel.components.distributed.pipelining.functional import (
    ParallelizeFnProtocol,
    pipeline_model,
    reset_pp_stage_shapes,
)
from nemo_automodel.components.distributed.pipelining.hf_utils import (
    validate_hf_model_for_pipeline_support,
)
from nemo_automodel.components.distributed.pipelining.runtime import (
    PipelineRuntimeInitializer,
    collect_pipeline_runtime_initializers,
)
from nemo_automodel.shared.import_utils import safe_import
from nemo_automodel.shared.microbatch import MicrobatchValue

logger = logging.getLogger(__name__)


def per_edge_p2p_context(enabled: bool) -> AbstractContextManager:
    """Context in which new pipeline stages give each directed rank edge its own communicator.

    ``PipelineStage`` reads PyTorch's ``torch.distributed.config.pipeline_per_edge_p2p`` when it is
    constructed, and the schedule then creates one two-rank child communicator per directed edge and
    preconnects it before the first step. Without it, PyTorch 2.15 sends every stage's activations and
    gradients through the pipeline process group's single communicator, so the traffic to the previous
    and the next stage is serialized and an interleaved 1F1B step loses the overlap it had under
    PyTorch 2.14. The option is patched only for the duration of the context. Older PyTorch builds
    lack the option, and some lack ``torch.distributed.config`` entirely. On those builds the stages
    keep PyTorch's default communicators.

    Args:
        enabled: Whether stages constructed inside the context use per-edge communicators.

    Returns:
        A context manager that patches the option, or a no-op context when ``enabled`` is False or
        the PyTorch build does not have the option.
    """
    if not enabled:
        return nullcontext()
    has_config, dist_config = safe_import("torch.distributed.config")
    # Probe for the option quietly: on a build whose config module lacks it, safe_import_from would
    # log the failed lookup's traceback on every pipeline run.
    if not (has_config and hasattr(dist_config, "pipeline_per_edge_p2p")):
        logger.info(
            "pp_p2p_per_edge: this PyTorch build has no torch.distributed.config.pipeline_per_edge_p2p; "
            "pipeline stages use PyTorch's default P2P communicators"
        )
        return nullcontext()
    return dist_config.patch(pipeline_per_edge_p2p=True)


def _route_first_stage_kwargs(
    module: nn.Module, args: tuple[object, ...], kwargs: dict[str, object], *, first: bool
) -> None:
    """Unpack first-stage inputs only on stage zero of an interleaved pipeline.

    Args:
        module: Local pipeline stage module.
        args: Positional inputs with the stage's activation layout.
        kwargs: Shared microbatch inputs. First-stage tensors already have their
            model-specific layouts, including ragged [patches, features] images.
        first: Whether this module owns the first pipeline stage.
    """
    row = kwargs.pop("_pp_first_stage_kwargs", None)
    if first and row is not None:
        if not isinstance(row, Mapping):
            raise TypeError("_pp_first_stage_kwargs must be a mapping")
        kwargs.update(row)


@dataclass
class PipelineInfo:
    """Runtime state produced by pipeline-parallel setup."""

    enabled: bool
    schedule: _PipelineSchedule | None
    has_first_stage: bool
    has_last_stage: bool
    model_parts: list[nn.Module] | None
    stages: list[PipelineStage] | None


class AutoPipeline:
    """Orchestrates pipeline-parallel training on top of torch.distributed.pipelining."""

    def __init__(
        self,
        # Device Mesh
        world_mesh: DeviceMesh | None = None,
        moe_mesh: DeviceMesh | None = None,
        pp_axis_name: str = "pp",
        dp_axis_names: tuple[str, ...] = ("dp",),
        cp_axis_name: str | None = None,
        tp_axis_name: str | None = None,
        ep_axis_name: str | None = None,
        ep_shard_axis_names: tuple[str, ...] | None = None,
        # Pipeline Parallel
        pp_schedule: str | None = "1f1b",
        pp_schedule_csv: str | None = None,
        pp_microbatch_size: int = 1,
        pp_batch_size: int = 1,
        layers_per_stage: int | None = None,
        round_virtual_stages_to_pp_multiple: Literal["up", "down"] | None = None,
        module_fqns_per_model_part: list[list[str]] | None = None,
        # Patching
        patch_inner_model: bool = True,
        patch_causal_lm_model: bool = True,
        patch_stage_backward_maybe_with_nosync: bool = False,
        defer_fsdp_grad_sync: bool = True,
        # Runtime
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        scale_grads_in_schedule: bool = False,
        # Shape inference optimization
        pp_seq_len: int | None = None,
        # P2P recv-buffer pooling (see components.distributed.pipelining.recv_buffer_pool)
        pp_recv_buffer_pool: bool = False,
        pp_recv_buffer_pool_slack: int = 2,
        # One communicator per directed pipeline rank edge (see per_edge_p2p_context)
        pp_p2p_per_edge: bool = True,
    ):
        # Validation
        if pp_schedule_csv is None and pp_schedule is None:
            raise ValueError("Either pipeline_parallel_schedule or pipeline_parallel_schedule_csv must be provided")
        if pp_batch_size % pp_microbatch_size != 0:
            raise ValueError("local_batch_size must be divisible by microbatch_size")
        if world_mesh is None:
            raise ValueError("world_mesh must be provided (DeviceMesh with 'pp' axis)")

        # Store config attributes
        self.world_mesh: DeviceMesh = world_mesh
        self.moe_mesh = moe_mesh
        self.pp_axis_name = pp_axis_name
        self.dp_axis_names = dp_axis_names
        self.cp_axis_name = cp_axis_name
        self.tp_axis_name = tp_axis_name
        self.ep_axis_name = ep_axis_name
        self.ep_shard_axis_names = ep_shard_axis_names
        self.pp_schedule = pp_schedule
        self.pp_schedule_csv = pp_schedule_csv
        self.pp_microbatch_size = pp_microbatch_size
        self.pp_batch_size = pp_batch_size
        self.layers_per_stage = layers_per_stage
        self.round_virtual_stages_to_pp_multiple = round_virtual_stages_to_pp_multiple
        self.module_fqns_per_model_part = module_fqns_per_model_part
        self.patch_inner_model = patch_inner_model
        self.patch_causal_lm_model = patch_causal_lm_model
        self.patch_stage_backward_maybe_with_nosync = patch_stage_backward_maybe_with_nosync
        self.defer_fsdp_grad_sync = defer_fsdp_grad_sync
        self._device: torch.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.scale_grads_in_schedule = scale_grads_in_schedule
        self.pp_seq_len = pp_seq_len
        self.pp_recv_buffer_pool = pp_recv_buffer_pool
        self.pp_recv_buffer_pool_slack = pp_recv_buffer_pool_slack
        self.pp_p2p_per_edge = pp_p2p_per_edge

        self.pp_mesh: DeviceMesh = self.world_mesh[pp_axis_name]

        self._info = PipelineInfo(
            enabled=False,
            schedule=None,
            has_first_stage=False,
            has_last_stage=False,
            model_parts=None,
            stages=None,
        )
        self._model_config = None
        self._pp_current_seq_len: int | None = None
        self._pp_runtime_num_tokens: int = 0
        self._runtime_initializers: list[PipelineRuntimeInitializer] = []

    def build(
        self,
        model: nn.Module,
        *,
        loss_fn: Callable | None = None,
        parallelize_fn: ParallelizeFnProtocol | None = None,
    ):
        """Build the pipeline: validate -> init meta -> split -> schedule."""
        # 0. Validation
        assert loss_fn is not None, "loss_fn must be provided"
        assert isinstance(model, nn.Module), "model must be a PyTorch module"

        validate_hf_model_for_pipeline_support(model)

        # PipelineStage reads the per-edge option when pipeline_model constructs it.
        with per_edge_p2p_context(self.pp_p2p_per_edge):
            pp_schedule_obj, model_parts, pp_has_first_stage, pp_has_last_stage, stages = pipeline_model(
                model,
                world_mesh=self.world_mesh,
                moe_mesh=self.moe_mesh,
                pp_axis_name=self.pp_axis_name,
                dp_axis_names=self.dp_axis_names,
                cp_axis_name=self.cp_axis_name,
                tp_axis_name=self.tp_axis_name,
                ep_axis_name=self.ep_axis_name,
                ep_shard_axis_names=self.ep_shard_axis_names,
                layers_per_stage=self.layers_per_stage,
                pipeline_parallel_schedule_csv=self.pp_schedule_csv,
                pipeline_parallel_schedule=self.pp_schedule,
                microbatch_size=self.pp_microbatch_size,
                local_batch_size=self.pp_batch_size,
                device=self.device,
                loss_fn=loss_fn,
                parallelize_fn=parallelize_fn,
                module_fqns_per_model_part=self.module_fqns_per_model_part,
                patch_inner_model=self.patch_inner_model,
                patch_causal_lm_model=self.patch_causal_lm_model,
                scale_grads=self.scale_grads_in_schedule,
                round_to_pp_multiple=self.round_virtual_stages_to_pp_multiple,
                patch_stage_backward_maybe_with_nosync=self.patch_stage_backward_maybe_with_nosync,
                reduce_grad_per_microbatch=not self.defer_fsdp_grad_sync,
                seq_len=self.pp_seq_len,
                tensor_dtype=self.dtype,
            )

        if self.pp_recv_buffer_pool:
            from torch.distributed.pipelining.schedules import ScheduleInterleaved1F1B

            from nemo_automodel.components.distributed.pipelining.recv_buffer_pool import (
                install_interleaved_recv_pool,
                install_recv_buffer_pool,
                schedule_supports_recv_pool,
            )

            if self.pp_schedule_csv is None and type(pp_schedule_obj) is ScheduleInterleaved1F1B:
                install_interleaved_recv_pool(pp_schedule_obj, slack=self.pp_recv_buffer_pool_slack)
            elif self.pp_schedule_csv is None and schedule_supports_recv_pool(self.pp_schedule):
                install_recv_buffer_pool(slack=self.pp_recv_buffer_pool_slack)
            else:
                logger.warning(
                    "pp_recv_buffer_pool ignored: schedule %s has no validated receive-lifetime plan",
                    self.pp_schedule_csv or self.pp_schedule,
                )

        # Update PipelineInfo state
        self._info.enabled = True
        self._info.schedule = pp_schedule_obj
        self._info.has_first_stage = pp_has_first_stage
        self._info.has_last_stage = pp_has_last_stage
        self._info.model_parts = model_parts
        self._info.stages = stages

        if pp_has_first_stage and len(model_parts) > 1:
            # Interleaved schedules reuse each kwarg_mbs entry on all local stages.
            for i, part in enumerate(model_parts):
                part.register_forward_pre_hook(
                    partial(_route_first_stage_kwargs, first=i == 0), with_kwargs=True, prepend=True
                )

        self._runtime_initializers = collect_pipeline_runtime_initializers(model_parts)

        # Store model config for runtime shape updates
        self._model_config = model.config

        return self

    @property
    def info(self) -> PipelineInfo:
        return self._info

    def update_seq_len(self, seq_len: int) -> None:
        """Reset pipeline stage infrastructure for a new sequence length.

        VLM training batches can have wildly different sequence lengths across steps
        (image batches vs. text-only batches).  PyTorch's PipelineStage locks in recv
        buffer sizes on the first step, causing a shape-mismatch error on later steps
        with different seq_lens.

        Call this before every ``schedule.step()`` to update the stage shapes without
        running an expensive forward pass.  Stage reset is a no-op when ``seq_len``
        has not changed; model-owned runtime initializers are still prepared.

        Args:
            seq_len: Sequence length of the upcoming batch (``input_ids.shape[1]``).
        """
        if seq_len != self._pp_current_seq_len:
            if self._model_config is None:
                raise RuntimeError("AutoPipeline.build() must be called before update_seq_len()")
            self._pp_runtime_num_tokens = reset_pp_stage_shapes(
                self._info.schedule,
                self._info.stages,
                self._model_config,
                self.pp_microbatch_size,
                seq_len,
                tensor_dtype=self.dtype,
            )
            self._pp_current_seq_len = seq_len
            logger.debug(f"PP stage shapes updated for seq_len={seq_len}")

        for initializer in self._runtime_initializers:
            initializer.prepare(
                # Model-owned CP can keep input IDs global while stage activations
                # and MoE dispatch are local. Reuse the stage metadata's token count.
                num_tokens=self._pp_runtime_num_tokens,
                device=self.device,
            )

    def _get_schedule_kwargs_chunk_spec(self, kwargs: dict[str, Any]) -> dict[str, Any] | None:
        """Build pipeline microbatch chunking metadata for keyword inputs.

        PyTorch's default schedule chunking splits every tensor kwarg on dim 0.
        Most AutoModel batch tensors are batch-major and should keep that
        default, but some model-owned input layouts place batch on another axis.
        The canonical local model part can declare those exceptions by implementing
        ``get_pipeline_kwargs_chunk_dims(kwargs) -> dict[str, int]``.

        Args:
            kwargs: Mapping passed to the pipeline schedule. Tensor values may
                have arbitrary model-defined layouts; the model hook identifies
                any nonstandard batch axis.

        Returns:
            A chunk-spec mapping with the same nested structure as ``kwargs``,
            or ``None`` when PyTorch's default chunking applies.
        """
        model_parts = self._info.model_parts
        if not model_parts:
            raise RuntimeError("AutoPipeline.build() must be called before running a PP schedule step")

        hook = getattr(model_parts[0], "get_pipeline_kwargs_chunk_dims", None)
        if hook is None:
            return None

        custom_chunk_dims = hook(kwargs) or {}
        for key in custom_chunk_dims:
            if key not in kwargs:
                raise ValueError(f"Model PP chunk hook returned unknown kwarg: {key}")

        if not custom_chunk_dims:
            return None

        def default_spec(value):
            if isinstance(value, (torch.Tensor, BlockMask)):
                return TensorChunkSpec(0)
            return ReplicateChunkSpec()

        kwargs_chunk_spec = tree_map(default_spec, kwargs, is_leaf=lambda value: isinstance(value, BlockMask))
        for key, split_dim in custom_chunk_dims.items():
            kwargs_chunk_spec[key] = TensorChunkSpec(split_dim)
        return kwargs_chunk_spec

    def step(
        self,
        model_input: torch.Tensor,
        *,
        target: torch.Tensor | None = None,
        losses: list[torch.Tensor] | None = None,
        return_outputs: bool = False,
        microbatch_kwargs: Sequence[Mapping[str, MicrobatchValue]] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run one pipeline schedule step with model-owned input chunking.

        Args:
            model_input: Tensor of shape [batch, ...] containing the first
                pipeline stage's input. Ignored on ranks without the first stage.
            target: Tensor of shape [batch, ...] with model-defined trailing
                dimensions, or ``None`` on ranks without the last pipeline stage.
            losses: Mutable list populated with scalar loss tensors, or ``None``
                on ranks without the last pipeline stage.
            return_outputs: Whether the last stage keeps every microbatch's output
                and returns them merged. This costs two copies of the last stage's
                output for the whole local batch, so pass ``True`` only when the
                caller reads it.
            microbatch_kwargs: One mapping per scheduled microbatch for stage zero.
                Use this for already partitioned inputs, such as ragged image patches.
                Keys must be disjoint from the regular schedule inputs. Requires
                a PyTorch schedule with native pre-split input support (2.14+).
            **kwargs: Keyword schedule inputs. Tensor values may have arbitrary
                model-defined layouts; model-owned metadata identifies any
                nonstandard batch axis.

        Returns:
            The last stage's output for the whole local batch, merged along the
            batch axis in the model's output layout, when this rank owns the last
            stage and ``return_outputs`` is ``True``; otherwise ``None``. PyTorch
            releases before 2.10 always return it on the last stage.
        """
        schedule = self._info.schedule
        if schedule is None:
            raise RuntimeError("AutoPipeline.build() must be called before running a PP schedule step")

        schedule_args = (model_input,) if self._info.has_first_stage else ()
        kwargs_chunk_spec = self._get_schedule_kwargs_chunk_spec(kwargs)
        if microbatch_kwargs is not None:
            count = self.pp_batch_size // self.pp_microbatch_size
            if len(microbatch_kwargs) != count:
                raise ValueError(f"Expected {count} microbatch kwargs, got {len(microbatch_kwargs)}")
            if "kwarg_mbs" not in inspect.signature(schedule.step).parameters:
                raise RuntimeError("Pre-split pipeline inputs require PyTorch 2.14 or newer with kwarg_mbs support")

            # Split targets alongside model inputs so PyTorch preserves DTensor placements.
            inputs = (*schedule_args, target) if target is not None else schedule_args
            arg_mbs, kwarg_mbs = split_args_kwargs_into_chunks(
                inputs, kwargs, count, kwargs_chunk_spec=kwargs_chunk_spec
            )
            target_mbs = None
            if target is not None:
                target_mbs = [args[-1] for args in arg_mbs]
                arg_mbs = [args[:-1] for args in arg_mbs]

            if self._info.has_first_stage:
                for split, row in zip(kwarg_mbs, microbatch_kwargs, strict=True):
                    if overlap := split.keys() & row.keys():
                        raise ValueError(f"Duplicate pipeline input keys: {sorted(overlap)}")
                    if len(self.parts) > 1:
                        split["_pp_first_stage_kwargs"] = row
                    else:
                        split.update(row)
            return schedule.step(
                arg_mbs=arg_mbs,
                kwarg_mbs=kwarg_mbs,
                target_mbs=target_mbs,
                losses=losses,
                return_outputs=return_outputs,
            )

        if kwargs_chunk_spec is None:
            return schedule.step(*schedule_args, target=target, losses=losses, return_outputs=return_outputs, **kwargs)

        previous_kwargs_chunk_spec = schedule._kwargs_chunk_spec
        schedule._kwargs_chunk_spec = kwargs_chunk_spec
        try:
            return schedule.step(*schedule_args, target=target, losses=losses, return_outputs=return_outputs, **kwargs)
        finally:
            schedule._kwargs_chunk_spec = previous_kwargs_chunk_spec

    @property
    def parts(self) -> list[nn.Module]:
        if self._info.model_parts is None:
            raise RuntimeError("Autopipeline not built. Call build() first.")

        return self._info.model_parts

    @property
    def device(self) -> torch.device:
        return self._device

    # -------------------------- Debug utilities --------------------------
    def list_stage_modules(self) -> list[list[str]]:
        names_per_stage: list[list[str]] = []
        if self._info.model_parts is None:
            return names_per_stage
        for part in self._info.model_parts:
            names = []
            for name, module in part.named_modules():
                if name == "":
                    continue
                names.append(name)
            names_per_stage.append(names)
        return names_per_stage

    def visualize_current_schedule(self, filename: str | None = None) -> None:
        from torch.distributed.pipelining._schedule_visualizer import get_schedule_ops, visualize_schedule

        schedule = self._info.schedule
        ops = get_schedule_ops(schedule, self.pp_mesh.size(), self.pp_microbatch_size, len(self._info.stages))
        visualize_schedule(ops, filename)

    @staticmethod
    def _count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in module.parameters() if p.requires_grad)
        return sum(p.numel() for p in module.parameters())

    def get_stage_param_counts(self, trainable_only: bool = False) -> list[int]:
        if not self._info.model_parts:
            return []
        return [self._count_parameters(mp, trainable_only=trainable_only) for mp in self._info.model_parts]

    def get_total_param_count(self, trainable_only: bool = False) -> int:
        return sum(self.get_stage_param_counts(trainable_only=trainable_only))

    def pretty_print_stages(self, max_modules_per_stage: int = 16, trainable_only: bool = False) -> str:
        if not self._info.model_parts:
            return "<no stages>"
        lines: list[str] = []
        param_counts = self.get_stage_param_counts(trainable_only=trainable_only)
        for idx, (mp, nparams) in enumerate(zip(self._info.model_parts, param_counts)):
            tag = []
            if self._info.stages and idx < len(self._info.stages):
                st = self._info.stages[idx]
                if getattr(st, "is_first", False):
                    tag.append("first")
                if getattr(st, "is_last", False):
                    tag.append("last")
            tag_s = f" ({','.join(tag)})" if tag else ""
            lines.append(f"Stage {idx}{tag_s}: params={nparams:,}")
            # list first N module names (excluding top-level empty name)
            mod_names = [n for n, _ in mp.named_modules() if n][:max_modules_per_stage]
            for name in mod_names:
                lines.append(f"  - {name}")
            if len(mod_names) == max_modules_per_stage:
                lines.append("  - ...")
        return "\n".join(lines)

    def debug_summary(self) -> str:
        schedule = self._info.schedule
        n_micro = getattr(schedule, "n_microbatches", None)
        pp_degree = self.pp_mesh.size()
        num_local_stages = len(self._info.stages) if self._info.stages else 0
        total_params = self.get_total_param_count(False)
        trainable_params = self.get_total_param_count(True)
        lines = [
            f"PP degree: {pp_degree}",
            f"Local stages: {num_local_stages}",
            f"Schedule: {type(schedule).__name__ if schedule is not None else None}",
            f"n_microbatches: {n_micro}",
            f"Total params: {total_params:,} (trainable: {trainable_params:,})",
        ]
        return "\n".join(lines)

    def log_debug_summary(self) -> None:
        logger.info("\n%s\n%s", self.debug_summary(), self.pretty_print_stages())
