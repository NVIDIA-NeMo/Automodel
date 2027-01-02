# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

import warnings

# Suppress pydantic v2 UnsupportedFieldAttributeWarning before heavy imports
# (transformers, huggingface_hub) trigger schema generation.
try:
    from pydantic.warnings import UnsupportedFieldAttributeWarning

    warnings.filterwarnings("ignore", category=UnsupportedFieldAttributeWarning)
except ImportError:
    pass

import logging
import pathlib
import time
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NotRequired, Protocol, TypedDict

from nemo_automodel.components.training.batch import move_batch_to_device
from nemo_automodel.shared.import_utils import safe_import

_HAS_MLFLOW, mlflow = safe_import(
    "mlflow",
    msg="mlflow is not installed. To enable MLflow experiment tracking, run: uv add nemo-automodel[mlflow]. For the full MLflow stack: uv add nemo-automodel[mlflow-full]",
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchao.float8 import precompute_float8_dynamic_scale_for_fsdp
from transformers.processing_utils import ProcessorMixin

from nemo_automodel._transformers import (
    NeMoAutoModelForCausalLM,
    NeMoAutoModelForImageTextToText,
    NeMoAutoModelForMultimodalLM,
)
from nemo_automodel._transformers.utils import apply_cache_compatibility_patches, resolve_get_rope_index
from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.components.datasets.loader import close_dataloader
from nemo_automodel.components.datasets.packing import DEFAULT_PACKED_SEQUENCE_CONTRACT
from nemo_automodel.components.datasets.vlm.loader import VlmDataloaderConfig
from nemo_automodel.components.datasets.vlm.pp_media import (
    VLM_PP_MEDIA_KEY,
    PPMediaChunks,
    pp_vision_slot_counts,
    stage_vlm_media_for_pp,
)
from nemo_automodel.components.distributed.config import DistributedSetup, FSDP2Config, MegatronFSDPConfig
from nemo_automodel.components.distributed.context_parallel import ContextParallelSharder
from nemo_automodel.components.distributed.context_parallel.magi import MagiState, setup_magi
from nemo_automodel.components.distributed.cp_vision_frame_shard import (
    CpVisionFrameShardingConfig,
    reset_cp_vision_group,
    set_cp_vision_group,
)
from nemo_automodel.components.distributed.init_utils import initialize_distributed
from nemo_automodel.components.distributed.multimodal_fsdp import (
    VisionBatch,
    configure_vision_schedule,
    supports_empty_forward,
    vision_batches,
)
from nemo_automodel.components.distributed.pipelining import AutoPipeline
from nemo_automodel.components.distributed.tp_replicas import synchronize_tp_replica_gradients
from nemo_automodel.components.distributed.utils import FirstRankPerNode, get_sync_ctx
from nemo_automodel.components.loggers.log_utils import setup_logging
from nemo_automodel.components.loggers.metric_logger import MetricsSample, build_metric_logger
from nemo_automodel.components.loggers.mlflow_utils import (
    end_mlflow_active_run_as_killed,
    to_float_metrics,
)
from nemo_automodel.components.loggers.wandb_utils import suppress_wandb_log_messages
from nemo_automodel.components.loss.chunked_ce import ChunkedCrossEntropy
from nemo_automodel.components.loss.linear_ce_base import LinearCrossEntropy
from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy
from nemo_automodel.components.loss.mtp import PipelineCausalLMLoss, calculate_mtp_loss
from nemo_automodel.components.loss.utils import (
    _count_label_tokens,
    _get_lm_head_module,
    _get_loss_ignore_index,
    calculate_loss,
    prepare_lm_weight,
)
from nemo_automodel.components.models.common.packing import (
    PackingCapabilities,
    configure_packing_for_models,
    validate_thd_packing_support,
)
from nemo_automodel.components.quantization.fp8 import build_fp8_config
from nemo_automodel.components.training.model_output_utils import get_final_hidden_states
from nemo_automodel.components.training.rng import ScopedRNG, StatefulRNG
from nemo_automodel.components.training.utils import (
    count_tail_padding,
    get_expert_tp_replication_factor,
    prepare_after_first_microbatch,
    prepare_for_final_backward,
    prepare_for_grad_accumulation,
    scale_grads_and_clip_grad_norm,
)
from nemo_automodel.components.utils.compile_utils import build_compile_config
from nemo_automodel.components.utils.model_utils import VLM_INPUT_KEYS, _supports_logits_to_keep, filter_forward_kwargs
from nemo_automodel.recipes._dist_utils import create_distributed_setup_from_config, shard_optimizers_for_megatron_fsdp
from nemo_automodel.recipes._typed_config import RecipeConfig
from nemo_automodel.recipes.base_recipe import BaseRecipe
from nemo_automodel.shared.te_patches import apply_te_patches

if TYPE_CHECKING:
    from torch.optim import Optimizer


logger = logging.getLogger(__name__)

try:
    from megatron_fsdp import MegatronFSDP
    from megatron_fsdp.fully_shard import fully_shard_optimizer
except (ImportError, FileNotFoundError, OSError):
    MegatronFSDP = None
    fully_shard_optimizer = None

# ---------------------------
#  Stateless helper functions
# ---------------------------


class _CpVisionFrameShardingCapability(Protocol):
    """Model capability required by the VLM vision frame-sharding recipe policy."""

    @property
    def supports_cp_vision_frame_sharding(self) -> bool:
        """Whether the model owns a verified CP vision frame-sharding integration."""
        ...


class _CpPackingCapability(Protocol):
    """Model capability required by packed VLM context parallelism."""

    @property
    def supports_cp_with_sequence_packing(self) -> bool:
        """Whether the model's active backend owns packed CP routing."""
        ...


def _validate_cp_vision_frame_sharding_support(
    model: _CpVisionFrameShardingCapability,
    config: CpVisionFrameShardingConfig,
) -> None:
    """Reject enabled vision frame sharding when the model has no production integration."""
    if not config.enabled or model.supports_cp_vision_frame_sharding:
        return

    model_name = type(model).__name__
    raise ValueError(
        "distributed.multimodal.vision.frame_sharding.enabled=true requires a model-owned integration "
        f"for sharding vision frames over CP ranks, but {model_name} declares "
        "supports_cp_vision_frame_sharding=False. "
        "Disable the policy with distributed.multimodal.vision.frame_sharding.enabled=false "
        "or use a supported model."
    )


def _validate_cp_packing_support(
    model: _CpPackingCapability,
    *,
    packing_enabled: bool,
    cp_size: int,
) -> None:
    """Reject packed CP before dataloader construction when routing is unsupported."""
    if cp_size <= 1 or not packing_enabled or model.supports_cp_with_sequence_packing:
        return

    raise ValueError(
        f"Context parallelism (cp_size={cp_size}) with VLM sequence packing is not supported "
        f"for {type(model).__name__} with its active attention backend. Disable sequence "
        "packing, use cp_size=1, or select a model-supported packed-CP backend."
    )


def _maybe_downgrade_loss_fn(loss_fn: nn.Module, probe_module: nn.Module, pp_enabled: bool) -> nn.Module:
    """Downgrade to MaskedCrossEntropy when the requested loss cannot run."""
    # Probe the wrapped model's signature, head, and config; training still calls DDP.
    if isinstance(probe_module, nn.parallel.DistributedDataParallel):
        probe_module = probe_module.module
    if not _supports_logits_to_keep(probe_module) and not isinstance(loss_fn, MaskedCrossEntropy):
        if isinstance(loss_fn, ChunkedCrossEntropy):
            raise ValueError("ChunkedCrossEntropy requires a model supporting logits_to_keep to avoid full logits")
        logger.warning("logits_to_keep not found in model.forward. Using MaskedCrossEntropy instead.")
        return MaskedCrossEntropy(
            ignore_index=_get_loss_ignore_index(loss_fn),
            reduction=getattr(loss_fn, "reduction", "sum"),
        )
    if (
        pp_enabled
        and isinstance(loss_fn, LinearCrossEntropy)
        and not getattr(probe_module, "_pp_return_hidden_states_supported", False)
    ):
        if isinstance(loss_fn, ChunkedCrossEntropy):
            raise ValueError("ChunkedCrossEntropy requires pipeline stages that can return hidden states")
        logger.warning(
            "FusedLinearCrossEntropy is not supported under pipeline parallelism for this "
            "model. Using MaskedCrossEntropy instead."
        )
        return MaskedCrossEntropy(
            ignore_index=_get_loss_ignore_index(loss_fn),
            reduction=getattr(loss_fn, "reduction", "sum"),
        )
    if isinstance(loss_fn, ChunkedCrossEntropy):
        lm_head = _get_lm_head_module(probe_module)
        if lm_head is not None or not pp_enabled:
            loss_fn.validate_lm_head(lm_head, model_config=getattr(probe_module, "config", None))
    return loss_fn


def _get_model_name(cfg_model):
    if cfg_model.get("pretrained_model_name_or_path", None) is not None:
        return cfg_model.pretrained_model_name_or_path
    elif cfg_model.get("config", None) is not None:
        if isinstance(cfg_model.config, str):
            return cfg_model.config
        return cfg_model.config.get("pretrained_model_name_or_path", None)
    else:
        return None


def build_model(
    cfg_model,
    cfg_freeze,
    cfg_peft,
    seed,
    cfg_fp8=None,
    cfg_compile=None,
    distributed_setup: DistributedSetup | None = None,
    cfg_quantization=None,
    *,
    load_metadata_with_gloo: bool = False,
    has_packed_sequence: bool = False,
) -> tuple[nn.Module | AutoPipeline, list["Optimizer"]]:  # noqa: F821
    """Build and initialize a model for VLM.

    Args:
        load_metadata_with_gloo: Use Gloo for pretrained checkpoint load planning.
        has_packed_sequence: Whether input documents are packed, for backend compatibility checks.

    Returns:
        The instantiated model and optimizer.
    """
    with ScopedRNG(seed=seed, ranked=True):
        # Build infrastructure kwargs
        kwargs = {
            "has_packed_sequence": has_packed_sequence,
            "peft_config": cfg_peft,
            "freeze_config": cfg_freeze.to_dict() if cfg_freeze is not None else None,
            "load_metadata_with_gloo": load_metadata_with_gloo,
        }
        if distributed_setup is not None:
            kwargs["distributed_setup"] = distributed_setup

        if cfg_fp8 is not None:
            fp8_config = build_fp8_config(cfg_fp8)
            kwargs["fp8_config"] = fp8_config
        if cfg_compile is not None:
            kwargs["compile_config"] = build_compile_config(cfg_compile)
        if cfg_quantization is not None:
            logger.info("Model weight quantization enabled with BitsAndBytes")
            from nemo_automodel.components.quantization.qlora import create_bnb_config

            kwargs["quantization_config"] = create_bnb_config(cfg_quantization)

        if _is_recipe_target(cfg_model.get("_target_", None)):
            model = cfg_model.instantiate(**kwargs)
        else:
            raise ValueError(
                "VLM finetuning requires a recipe-compatible model target. "
                "Add the entrypoint to `_accepted_targets()` in this module "
                "if you're onboarding a new wrapper that absorbs the recipe's "
                "infrastructure kwargs. "
                f"Got model target: {cfg_model.get('_target_', None)}"
            )
    return model


def _accepted_targets() -> set:
    """Return the set of model ``_target_`` callables this recipe accepts.

    These are the wrapper-layer entrypoints that know how to absorb the
    recipe's infrastructure kwargs (``device_mesh``, ``distributed_config``,
    ``peft_config``, ``freeze_config``, ``pipeline_config``, plus the
    optional ``moe_config`` / ``fp8_config`` / ``compile_config``). Anything
    not on this list is rejected with a clear error -- vanilla
    ``transformers.AutoModelFor*`` does not handle these kwargs and would
    otherwise fail deep inside HF code.

    New infra-aware composites (e.g. Gemma4WithDrafter) opt in by adding their ``.from_pretrained``
    (and ``.from_config`` if applicable) here.

    The Gemma4 joint composite is added behind a try/except because it
    requires the optional ``transformers.models.gemma4_assistant`` module
    that ships with ``transformers>=5.8.0.dev``.
    """
    accepted = {
        NeMoAutoModelForCausalLM.from_pretrained,
        NeMoAutoModelForCausalLM.from_config,
        NeMoAutoModelForImageTextToText.from_pretrained,
        NeMoAutoModelForImageTextToText.from_config,
        NeMoAutoModelForMultimodalLM.from_pretrained,
        NeMoAutoModelForMultimodalLM.from_config,
    }
    try:
        from nemo_automodel.components.models.gemma4_drafter.composite import (
            Gemma4WithDrafter,
        )

        accepted.add(Gemma4WithDrafter.from_pretrained)
    except ImportError:
        pass
    return accepted


def _is_recipe_target(target) -> bool:
    """True if ``target`` is on this recipe's allowlist of model entrypoints."""
    if target is None:
        return False
    return target in _accepted_targets()


def _shift_labels_left(labels: torch.Tensor, k: int) -> torch.Tensor:
    """Shift ``labels`` left by ``k`` positions, padding the tail with ``-100``.

    Used to build drafter-step targets in joint base + drafter training.

    The VLM collate pipeline already pre-shifts labels by 1 so that
    ``labels[t] == input_ids[t + 1]`` (the next-token target). Drafter step ``k``
    predicts position ``t + 1 + k`` of the original sequence, which corresponds
    to ``labels[t + k]`` in the pre-shifted convention. So for step ``k``:

    * ``k = 0`` (one-step drafter) -> no shift; reuse ``labels`` as-is.
    * ``k = 1`` -> shift labels left by 1 (drafter predicts two tokens ahead).
    * ``k = n`` -> shift labels left by ``n``.

    Args:
        labels: ``[B, S]`` LongTensor of label ids (``-100`` marks ignored
            positions).
        k: Number of positions to shift to the left. ``k <= 0`` is a no-op.

    Returns:
        A new ``[B, S]`` LongTensor with ``labels[:, k:]`` in the leading slice
        and ``-100`` in the trailing ``k`` columns. When ``k <= 0``, the input
        is returned unchanged.
    """
    if k <= 0:
        return labels
    shifted = torch.full_like(labels, fill_value=-100)
    if k < labels.size(-1):
        shifted[..., : labels.size(-1) - k] = labels[..., k:]
    return shifted


def build_dataloader(
    cfg_ds,
    cfg_dl,
    pretrained_model_name_or_path,
    cfg_processor,
    device_mesh,
    seed,
    local_batch_size,
    cfg_model=None,
    cfg_ps=None,
    get_rope_index=None,
    pp_n_microbatches=None,
    model: nn.Module | None = None,
) -> tuple[DataLoader, ProcessorMixin]:
    """Build a DataLoader for the VLM dataset.

    Args:
        cfg_ds: Dataset configuration.
        cfg_dl: DataLoader configuration.
        pretrained_model_name_or_path: Pretrained model name or path for processor loading.
        cfg_processor: Processor configuration or None.
        device_mesh: Device mesh for distributed training.
        seed: Random seed.
        local_batch_size: Local batch size.
        cfg_model: Deprecated compatibility argument; ignored.
        cfg_ps: Packed sequence configuration (top-level ``packed_sequence:`` section).
            When provided, takes precedence over ``dataset.packing``.
        get_rope_index: Optional ``model.get_rope_index`` callable. When provided,
            VLM neat packing computes mRoPE 3D position IDs per sample so packed
            mRoPE-aware models (Qwen2.5-VL, Qwen3-VL, ...) preserve multimodal
            position semantics across pack boundaries instead of falling back to
            plain 1D positions. Under PP, the collate also builds them for every
            batch, because only the first stage receives the media.
        pp_n_microbatches: When set, wrap collate so VLM media tensors are
            pre-chunked for this many PP microbatches before entering the train loop.
        model: Built model supplying the structural packing contract.

    Returns:
        The instantiated DataLoader and processor.
    """
    warnings.warn(
        "build_dataloader is deprecated; resolve RecipeConfig.vlm_dataloader and call its build() method",
        DeprecationWarning,
        stacklevel=2,
    )
    config = RecipeConfig.resolve_vlm_dataloader(
        cfg_ds,
        cfg_dl,
        processor_node=cfg_processor,
        packed_sequence_node=cfg_ps,
    )
    dp_rank = 0
    dp_world_size = 1
    cp_size = 1
    if device_mesh is not None:
        from nemo_automodel.components.distributed.mesh_utils import get_flat_mesh

        dp_mesh = get_flat_mesh(device_mesh, "dp")
        dp_rank = dp_mesh.get_local_rank()
        dp_world_size = dp_mesh.size()
        if "cp" in getattr(device_mesh, "mesh_dim_names", ()):
            cp_size = device_mesh["cp"].size()

    from nemo_automodel.components.models.common.packing import (
        configure_packing,
        get_model_attn_implementation,
        get_packing_capabilities,
    )

    packing_contract = (
        get_packing_capabilities(get_model_attn_implementation(model), model=model)
        if model is not None
        else DEFAULT_PACKED_SEQUENCE_CONTRACT
    )
    if config.is_packed and config.output_format == "batched":
        if model is None:
            raise ValueError("Packed deprecated build_dataloader calls require the built model")
        configure_packing(
            get_model_attn_implementation(model),
            model=model,
        )

    with ScopedRNG(seed=seed, ranked=True):
        result = config.build(
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            batch_size=local_batch_size,
            dataset_build_context=FirstRankPerNode(),
            get_rope_index=get_rope_index,
            packing_contract=packing_contract,
            pp_n_microbatches=pp_n_microbatches,
            cp_size=cp_size,
        )
    return result.dataloader, result.processor


# ---------------------------------------------------------------------------
#  Trainer class – orchestration only
# ---------------------------------------------------------------------------


class _MediaChunks(PPMediaChunks, total=False):
    vision_batch: list[VisionBatch]


class _TrainBatch(TypedDict):
    """Only the fields read or added during VLM batch preparation."""

    labels: torch.Tensor
    pixel_values: NotRequired[torch.Tensor | None]
    pixel_values_videos: NotRequired[torch.Tensor | None]
    _vlm_pp_media_chunks: NotRequired[_MediaChunks]
    vision_batch: NotRequired[VisionBatch]


def _without_fake_images(config: VlmDataloaderConfig) -> VlmDataloaderConfig:
    """Skip pretokenization placeholders for models that handle absent media."""
    if config.pretokenization is None or not config.pretokenization.inject_fake_images:
        return config
    logger.info("Disabling inject_fake_images because the model handles missing media directly.")
    return replace(config, pretokenization=replace(config.pretokenization, inject_fake_images=False))


class FinetuneRecipeForVLM(BaseRecipe):
    """Recipe for fine-tuning a VLM model."""

    # MagiAttention is disabled until setup() resolves it from config; this
    # disabled default keeps the train step working if setup() is skipped (e.g.
    # unit tests that exercise the step directly). It is read-only.
    magi = MagiState()
    # Tokens per pack when sequence packing is on; setup() sets it.
    pack_size = None
    _plan_vision = False

    def __init__(self, cfg):
        """Initialize the recipe with configuration.

        Args:
            cfg: Configuration dictionary/object for training.
        """
        self.cfg = cfg if isinstance(cfg, RecipeConfig) else RecipeConfig(cfg)

    # ------------------ build phase ------------------
    def _create_distributed_setup(self) -> DistributedSetup:
        """Create the distributed setup used by this recipe rank."""
        return create_distributed_setup_from_config(self.cfg, world_size=self.dist_env.world_size)

    def _should_setup_training_components(self) -> bool:
        """Whether this rank owns the trainable model and its components."""
        return True

    @property
    def _packing_contract(self) -> PackingCapabilities:
        """Query loader requests; KD can include a teacher constructed later."""
        from nemo_automodel.components.models.common.packing import get_packing_capabilities_for_models

        return get_packing_capabilities_for_models(self.model_parts)

    def setup(self):
        """Builds all components needed for training/validation/logging/checkpointing/etc.

        This is the last place where self.cfg should be referenced.

        Raises:
            NotImplemented: Raises if it tries to restore a checkpoint; will be removed.
        """
        torch.cuda.reset_peak_memory_stats()
        self.dist_env = initialize_distributed(
            backend=self.cfg.get("dist_env", {}).get("backend", "nccl"),
            timeout_minutes=self.cfg.get("dist_env", {}).get("timeout_minutes", 1),
        )
        setup_logging()

        apply_cache_compatibility_patches()

        # Set up the stateful random number generator
        self.rng = StatefulRNG(seed=self.cfg.get("seed", 42), ranked=True)

        (
            self.distributed_setup,
            self.mesh_context,
            self.distributed_config,
            self.device_mesh,
            self.moe_mesh,
            self.pp_enabled,
            self.pipeline_config,
            self.moe_parallel_config,
            self.activation_checkpointing,
        ) = self._distributed_setup_attributes(self._create_distributed_setup())
        self.cp_vision_frame_sharding = (
            self.distributed_config.multimodal.vision.frame_sharding
            if isinstance(self.distributed_config, FSDP2Config)
            else CpVisionFrameShardingConfig()
        )

        if not self._should_setup_training_components():
            return

        dataloader_config = self.cfg.vlm_dataloader
        if dataloader_config is None:
            raise ValueError("VLM training requires a dataset config")
        validation_config = self.cfg.vlm_validation_dataloader

        # MagiAttention (FFA) backend for the language backbone; the vision tower
        # stays on SDPA. Enabled via model.attn_implementation="magi" (HF VLMs) or
        # model.backend.attn="magi" (custom VLMs, e.g. qwen3_vl_moe).
        self.magi = setup_magi(self.cfg, self.device_mesh, domain="vlm", label="VLM language backbone")

        self.wandb_run = None
        if self.dist_env.is_main and self.cfg.wandb is not None:
            suppress_wandb_log_messages()
            self.wandb_run = self.cfg.wandb.build(
                run_config=self.cfg.to_dict(), model_name=_get_model_name(self.cfg.model)
            )

        self.trackio_logger = None
        if self.dist_env.is_main and self.cfg.trackio is not None:
            self.trackio_logger = self.cfg.trackio.build(
                run_config=self.cfg.to_yaml_dict(use_orig_values=True), model_name=_get_model_name(self.cfg.model)
            )
            logging.info("Trackio experiment tracking enabled")

        if self.dist_env.is_main and self.cfg.mlflow is not None:
            run_config = self.cfg.to_yaml_dict(use_orig_values=True)
            checkpoint_dir = self.cfg.get("checkpoint.checkpoint_dir", None)
            if self.cfg.mlflow.build(checkpoint_dir=checkpoint_dir, run_config=run_config) is not None:
                logging.info("MLflow experiment tracking enabled")

        # Log experiment details on main rank
        self._log_experiment_details()
        self._log_library_versions()

        # Build loss_fn (will be set on pipeline_config if PP enabled)
        self.loss_fn = self.cfg.loss_fn.build()

        # Pipeline runtime fields: override pp_batch_size and pp_microbatch_size
        if self.pp_enabled:
            pp_batch_size = self.cfg.get("step_scheduler.local_batch_size", 1)
            pp_microbatch_size = self.cfg.get("distributed.pipeline.pp_microbatch_size", 1)

            assert pp_batch_size // pp_microbatch_size >= self.mesh_context.pp_size, (
                f"pp_batch_size {pp_batch_size} // pp_microbatch_size {pp_microbatch_size} must be >= pp_size {self.mesh_context.pp_size}"
            )

            assert not isinstance(self.distributed_config, MegatronFSDPConfig), (
                "MegatronFSDPConfig is not supported when pipeline parallelism is enabled"
            )

            # Update pipeline_config runtime fields
            self.pipeline_config.pp_batch_size = pp_batch_size
            self.pipeline_config.pp_microbatch_size = pp_microbatch_size
            self.pipeline_config.patch_stage_backward_maybe_with_nosync = self.cfg.get(
                "model.backend.enable_fsdp_optimizations", False
            )
            self.pipeline_config.loss_fn = self.loss_fn

        # Build components with VLM-specific functions
        self.peft_config = None
        if self.cfg.get("peft", None) is not None:
            self.peft_config = self.cfg.peft.instantiate()

        # Checkpoint config (model-derived fields are filled in by RecipeConfig)
        checkpoint_config = self.cfg.checkpoint

        if self.cfg.get("clip_grad_norm.max_norm", None) is not None:
            self.max_grad_norm = float(self.cfg.clip_grad_norm.max_norm)
        else:
            logging.info("No clip_grad_norm.max_norm specified in config, using default value of 1.0")
            self.max_grad_norm = 1.0

        # Build the checkpointer from its config
        self.checkpointer = checkpoint_config.build(
            dp_rank=self._get_dp_rank(include_cp=True),
            tp_rank=self._get_tp_rank(),
            pp_rank=self._get_pp_rank(),
            moe_mesh=self.moe_mesh,
            process_group=getattr(self.mesh_context, "process_group", None),
            pp_group=self._get_pp_group(),
        )

        # Disable fused RoPE when context parallelism is enabled (cp > 1)
        if self.mesh_context.cp_size > 1 and self.cfg.get("model.backend.rope_fusion", False):
            logging.info("Disabling rope_fusion because cp_size=%d > 1", self.mesh_context.cp_size)
            self.cfg.model.backend.rope_fusion = False

        model = build_model(
            self.cfg.model,
            self.cfg.get("freeze_config", None),
            self.peft_config,
            seed=self.cfg.get("seed", 42),
            cfg_fp8=self.cfg.get("fp8", None),
            cfg_compile=self.cfg.get("compile", None),
            distributed_setup=self.distributed_setup,
            cfg_quantization=self.cfg.get("quantization", None),
            load_metadata_with_gloo=checkpoint_config.load_metadata_with_gloo,
            has_packed_sequence=dataloader_config.is_packed
            or (validation_config is not None and validation_config.is_packed),
        )
        capability_model = model.parts[0] if isinstance(model, AutoPipeline) else model
        _validate_cp_vision_frame_sharding_support(capability_model, self.cp_vision_frame_sharding)
        apply_te_patches()
        optimizer = self.cfg.optimizer.build(model, device_mesh=self.device_mesh, is_peft=self.peft_config is not None)
        allow_megatron_fsdp_sharding = getattr(self.cfg.optimizer, "supports_megatron_fsdp_sharding", True)
        self.optimizer = shard_optimizers_for_megatron_fsdp(
            model, optimizer, self.distributed_config, allow=allow_megatron_fsdp_sharding
        )

        if isinstance(model, AutoPipeline):
            self.model_parts = model.parts
            self.pp = model
        else:
            self.model_parts = [model]
            self.pp = None

        if self.cfg.get("nvtx", False):
            import nemo_automodel.autonvtx as autonvtx

            for i, part in enumerate(self.model_parts):
                name = f"PipelineStage_{i}" if self.pp is not None else type(part).__name__
                # Backward module hooks introduce views that conflict with VLM
                # in-place operations. Annotate forward and recomputation only.
                autonvtx.patch(part, name=name, add_backward_hooks=False)

        # Loss-function capability check
        self.loss_fn = _maybe_downgrade_loss_fn(self.loss_fn, self.model_parts[0], self.pp is not None)

        if self.pp_enabled:
            self._configure_pipeline_loss_fn()

        # Optional setup-time prewarms (cuBLAS workspaces, Triton autotune
        # caches, NCCL communicators) while the allocator pool is still small,
        # instead of lazily at step-1 peak memory.
        if self.cfg.prewarm is not None:
            self.cfg.prewarm.apply(
                model_parts=self.model_parts,
                device=self.dist_env.device,
                batch_size=(
                    self.pp.pp_microbatch_size
                    if self.pp is not None
                    else self.cfg.get("step_scheduler.local_batch_size", 1)
                ),
                pp_mesh=(self.device_mesh["pp"] if self.pp_enabled and self.device_mesh is not None else None),
            )

        self._plan_vision = configure_vision_schedule(self.model_parts[0])
        # All stages build the same dataset, including ranks without a tower.
        # Replicated and root-owned frozen towers also accept real text-only rows.
        native_media = any(supports_empty_forward(module) for module in self.model_parts[0].modules())
        if self.pp_enabled and (
            dataloader_config.pretokenization is not None
            or (validation_config is not None and validation_config.pretokenization is not None)
        ):
            policy = torch.tensor(native_media, device=self.dist_env.device)
            torch.distributed.broadcast(policy, group=self._get_pp_group(), group_src=0)
            native_media = bool(policy.item())
        if native_media:
            dataloader_config = _without_fake_images(dataloader_config)
            if validation_config is not None:
                validation_config = _without_fake_images(validation_config)

        # Extract mRoPE position-id builder from the model so VLM neat packing can
        # produce 3D position_ids per sample, and the PP collate for every batch
        # (only the first stage gets the media). Without this, multimodal
        # training silently degrades mRoPE to plain 1D positions.
        get_rope_index = resolve_get_rope_index(self.model_parts[0])
        pp_n_microbatches = None
        # Under PP, media is staged per microbatch: every VLM here embeds + shards
        # inside its own forward and pulls media from the PP side channel, so raw
        # pixel_values/image_grid_thw must not ride schedule.step -- otherwise torch
        # pipelining row-chunks them independently and the vision RoPE positions
        # desync (156-vs-160 patch mismatch).
        if self.pp_enabled:
            pp_n_microbatches = self.pp.pp_batch_size // self.pp.pp_microbatch_size

        # Every loader receives model return requests; only packed batched input
        # configures mask/Flash/gather adapters. THD owns its length-based route.
        packing_contract = self._packing_contract
        # Validation can be packed independently of training and needs the same
        # model-entry adapters, even when the training loader is unpacked.
        for loader_config in (dataloader_config, validation_config):
            if loader_config is None:
                continue
            _validate_cp_packing_support(
                self.model_parts[0],
                packing_enabled=loader_config.is_packed,
                cp_size=self.mesh_context.cp_size,
            )
            if loader_config.output_format == "thd":
                validate_thd_packing_support(self.model_parts)
            elif loader_config.is_packed:
                configure_packing_for_models(self.model_parts)
        process_group = getattr(self.mesh_context, "process_group", None)
        dataset_build_context = FirstRankPerNode(group=process_group)
        with ScopedRNG(seed=self.cfg.get("seed", 42), ranked=True):
            dataloader_build = dataloader_config.build(
                pretrained_model_name_or_path=_get_model_name(self.cfg.model),
                dp_rank=self._get_dp_rank(),
                dp_world_size=self._get_dp_group_size(),
                batch_size=self.cfg.get("step_scheduler.local_batch_size", 1),
                dataset_build_context=dataset_build_context,
                get_rope_index=get_rope_index,
                packing_contract=packing_contract,
                ignore_index=_get_loss_ignore_index(self.loss_fn),
                pp_n_microbatches=pp_n_microbatches,
                cp_size=self.mesh_context.cp_size,
            )
        self.dataloader = dataloader_build.dataloader
        self.processor = dataloader_build.processor
        self.pack_size = dataloader_config.packing.pack_size if dataloader_config.packing is not None else None

        # Build validation dataloader if the config provides it
        self.val_dataloader = None
        if validation_config is not None:
            validation_build_context = FirstRankPerNode(group=process_group)
            with ScopedRNG(seed=self.cfg.get("seed", 42), ranked=True):
                validation_build = validation_config.build(
                    pretrained_model_name_or_path=_get_model_name(self.cfg.model),
                    dp_rank=self._get_dp_rank(),
                    dp_world_size=self._get_dp_group_size(),
                    batch_size=self.cfg.get("step_scheduler.local_batch_size", 1),
                    dataset_build_context=validation_build_context,
                    get_rope_index=get_rope_index,
                    packing_contract=packing_contract,
                    cp_size=self.mesh_context.cp_size,
                )
            self.val_dataloader = validation_build.dataloader

        self.best_metric_key = self.cfg.get("checkpoint.best_metric_key", "default")
        # Scheduler
        self.step_scheduler = self.cfg.step_scheduler.build(
            self.dataloader,
            self._get_dp_group_size(),
            self.cfg.get("step_scheduler.local_batch_size", 1),
            process_group=getattr(self, "_training_process_group", None),
        )
        self._setup_garbage_collection(self.step_scheduler)

        # Build learning rate scheduler
        self.lr_scheduler = (
            self.cfg.lr_scheduler.build(self.optimizer, self.step_scheduler)
            if self.cfg.lr_scheduler is not None
            else None
        )

        # Log model, parameter counts, norms, optimizer and scheduler
        self._log_model_and_optimizer_details(self.model_parts, self.optimizer, self.lr_scheduler)

        restore_from = self.cfg.get("checkpoint.restore_from", None)

        # Initialize JSONL loggers
        self.metric_logger_train = build_metric_logger(
            pathlib.Path(self.checkpointer.config.checkpoint_dir) / "training.jsonl"
        )
        self.metric_logger_valid = build_metric_logger(
            pathlib.Path(self.checkpointer.config.checkpoint_dir) / "validation.jsonl"
        )

        # Optionally resume
        self.load_checkpoint(restore_from)

        # Log step scheduler details
        self._log_step_scheduler_details(self.step_scheduler)

    # ------------------ main loop ------------------
    def _run_validation_loader(self, *, step: int | None = None) -> dict[str, float]:
        """Validate the configured VLM source and restore training mode.

        Args:
            step: Completed optimizer-step index for terminal validation.

        Returns:
            Validation loss used by checkpoint selection, or an empty mapping
            when no validation loader is configured or PP is enabled.
        """
        if self.val_dataloader is None:
            return {}
        if self.pp_enabled:
            logger.warning("Validation is not supported for pipeline parallelism")
            return {}
        val_log_data = self._run_validation_epoch(self.val_dataloader)
        if step is not None:
            val_log_data.step = step
        self.log_val_metrics(val_log_data)
        for model_part in self.model_parts:
            model_part.train()
        return {"val_loss": val_log_data.metrics["val_loss"]}

    def run_train_validation_loop(self):
        """Run the training loop over all epochs and batches.

        For each batch, perform a forward pass, compute loss, backpropagate,
        and update model parameters when necessary. Also prints loss every gradient step.
        """
        for mp in self.model_parts:
            mp.train()
        self.timestamp = time.perf_counter()

        pbar = self._make_progress_bar()
        log_data = None
        last_validation_step = None
        try:
            for epoch in self.step_scheduler.epochs:
                self.step_scheduler.set_epoch(epoch)
                for batch_idx, batches in enumerate(self.step_scheduler):
                    log_data = self._run_train_optim_step(batches, self.max_grad_norm)
                    # log
                    self.log_train_metrics(log_data)
                    self._update_progress_bar(pbar, log_data.metrics)

                    val_loss = {}
                    if self.step_scheduler.is_val_step:
                        val_loss = self._run_validation_loader()
                        last_validation_step = self.step_scheduler.step

                    if self.step_scheduler.is_ckpt_step:
                        self.save_checkpoint(
                            epoch,
                            self.step_scheduler.step,
                            log_data.metrics["loss"],
                            val_loss,
                            best_metric_key=self.best_metric_key,
                        )
                    self._maybe_collect_garbage()
            if self.step_scheduler.stream_exhausted and log_data is not None:
                completed_step = self.step_scheduler.step - 1
                if last_validation_step != completed_step:
                    val_loss = self._run_validation_loader(step=completed_step)
                # The closed-pass frontier cannot overwrite a periodic checkpoint.
                self.save_checkpoint(
                    self.step_scheduler.epoch,
                    completed_step,
                    log_data.metrics["loss"],
                    val_loss,
                    best_metric_key=self.best_metric_key,
                )
        finally:
            close_dataloader(self.dataloader)
            close_dataloader(self.val_dataloader)
            if pbar is not None:
                pbar.close()

        # Close JSONL loggers after training loop completes
        self.metric_logger_train.close()
        self.metric_logger_valid.close()

        self._finalize_and_close_checkpointer()

        # Mark the MLflow run KILLED if training exited via SIGTERM.
        if self.step_scheduler.sigterm_flag:
            end_mlflow_active_run_as_killed()

    # ------------------ helpers ------------------
    def _maybe_add_drafter_loss(
        self,
        *,
        out: Any,
        base_loss: torch.Tensor,
        labels: torch.Tensor,
        model: nn.Module,
        num_label_tokens: int,
        log: bool = False,
    ) -> torch.Tensor:
        """Return ``base_loss + lambda * sum_k CE(drafter_logits[k], shifted_labels_k)``.

        If ``out`` does not carry a non-empty ``drafter_logits`` attribute (i.e. the
        model isn't a joint composite), returns ``base_loss`` unchanged.

        For drafter step ``k``, labels are shifted left by ``k`` positions to match
        the VLM collate's pre-shifted convention (``labels[t] == input_ids[t+1]``).
        ``log=True`` emits a one-line breakdown on rank 0; callers should gate this
        on the appropriate step / microbatch index to avoid log spam.
        """
        drafter_logits = getattr(out, "drafter_logits", None)
        if drafter_logits is None or len(drafter_logits) == 0:
            return base_loss

        drafter_loss_weight = getattr(out, "drafter_loss_weight", 1.0)
        drafter_loss_total = None
        for k, dl in enumerate(drafter_logits):
            shifted_labels = _shift_labels_left(labels, k)
            l_k = calculate_loss(
                self.loss_fn,
                logits=dl,
                labels=shifted_labels,
                model=model,
                hidden_states=None,
                num_label_tokens=num_label_tokens,
            )
            drafter_loss_total = l_k if drafter_loss_total is None else drafter_loss_total + l_k

        total_loss = base_loss + drafter_loss_weight * drafter_loss_total
        if log and self.dist_env.is_main:
            logger.info(
                "[joint-drafter] L_base=%.4f L_drafter=%.4f L_total=%.4f (lambda=%.3f)",
                base_loss.detach().item(),
                drafter_loss_total.detach().item(),
                total_loss.detach().item(),
                drafter_loss_weight,
            )
        return total_loss

    def _maybe_set_pp_first_stage_embed_input_meta(self, model_input: torch.Tensor) -> None:
        if (
            not self.pp_enabled
            or not getattr(self.pp.info, "has_first_stage", False)
            or not model_input.dtype.is_floating_point
            or model_input.ndim != 3
        ):
            return

        for stage in self.pp.info.stages:
            if stage.is_first:
                stage.inputs_meta = (
                    torch.empty(
                        self.pp.pp_microbatch_size,
                        model_input.shape[1],
                        model_input.shape[2],
                        device="meta",
                        dtype=model_input.dtype,
                    ),
                )

    @contextmanager
    def _cp_vision_frame_sharding_context(self):
        """Publish the CP-only group while a VLM forward may run its vision tower."""
        if self.device_mesh is None:
            yield
            return

        mesh_dim = self.cp_vision_frame_sharding.mesh_dims[0]
        cp_active = mesh_dim in self.device_mesh.mesh_dim_names and self.device_mesh[mesh_dim].size() > 1
        if not cp_active:
            yield
            return

        token = set_cp_vision_group(
            self.device_mesh[mesh_dim].get_group(),
            config=self.cp_vision_frame_sharding,
        )
        try:
            yield
        finally:
            reset_cp_vision_group(token)

    def _forward_backward_step(
        self,
        idx,
        batch,
        *,
        loss_buffer,
        num_label_tokens,
        num_batches,
        is_train: bool = True,
    ):
        """Run one local batch and accumulate its loss and optional gradients.

        Args:
            idx: Microbatch index in the accumulation window.
            batch: Input mapping with token IDs, labels, and effective packed
                document IDs of shape [batch, sequence]. NEAT attention metadata
                is batch-major; legacy THD inputs are flattened by the sharder.
                VLM media and position tensors retain the model's input layout.
                THD MTP requires physical boundaries in cu_seqlens_padded of
                shape [num_sequences + 1] or [1, num_sequences + 1], or
                _packed_seq_ids [batch, sequence] supplied by the native model
                sharder from physical seq_lens_padded [batch, num_sequences].
            loss_buffer: List receiving the detached scalar loss.
            num_label_tokens: Global supervised-token count for loss normalization.
            num_batches: Number of microbatches in the accumulation window.
            is_train: Whether to backpropagate the combined main and MTP loss.
        """
        # Single CP dispatch (magi / model-owned / generic). The pre-embed hook is
        # a plain method call (prepare_model_inputs_for_cp): sharder-only, it
        # touches no weights and consumes nothing. Invoke it on EVERY pp stage so
        # its aux-only sharder keeps input_ids full-length everywhere; otherwise
        # non-first stages hit the generic round-robin sharder, feed an
        # already-local seq_len to update_seq_len, and get_pipeline_stage_metas
        # ÷cp a second time -> the inter-stage hidden truncates to S/cp²
        # (text-decoder RoPE size mismatch).
        _is_first_or_no_pp = not self.pp_enabled or getattr(self.pp.info, "has_first_stage", False)
        _cp_active = (
            self.device_mesh is not None
            and "cp" in getattr(self.device_mesh, "mesh_dim_names", ())
            and self.device_mesh["cp"].size() > 1
        )
        if not _cp_active and not self.pp_enabled:
            prepare_host_metadata = getattr(self.model_parts[0], "prepare_host_batch_metadata", None)
            if prepare_host_metadata is not None:
                batch = {**batch, **prepare_host_metadata(batch)}
        batch = move_batch_to_device(batch, self.dist_env.device)
        if _cp_active and not _is_first_or_no_pp and hasattr(self.model_parts[0], "prepare_model_inputs_for_cp"):
            # Non-first PP stages don't embed; drop raw multimodal inputs so their
            # forwards see only text.
            for k in VLM_INPUT_KEYS:
                if k != "input_ids":
                    batch.pop(k, None)
        # THD packed VLM inputs (qkv_format='thd' from the packing collator) use TE
        # sequence metadata even without context parallelism (#3052). Standard
        # one-dimensional RoPE can follow the generic TE CP partition. Multi-axis
        # mRoPE still needs axis-aware sharding before it can use this path.
        _use_te_vlm = batch.get("qkv_format", None) == "thd"
        position_ids = batch.get("position_ids")
        if (
            _use_te_vlm
            and self.mesh_context.cp_size > 1
            and isinstance(position_ids, torch.Tensor)
            and position_ids.ndim == 3
        ):
            raise NotImplementedError(
                "Context-parallel THD packing for multi-axis mRoPE VLMs is not yet implemented; "
                "use one-dimensional position_ids or cp_size=1."
            )
        _padding_id = getattr(getattr(getattr(self, "processor", None), "tokenizer", None), "pad_token_id", 0) or 0
        pp_n_microbatches = self.pp.pp_batch_size // self.pp.pp_microbatch_size if self.pp_enabled else 1
        cp_sharder = ContextParallelSharder(
            self.model_parts[0],
            self.device_mesh,
            batch,
            padding_token_id=_padding_id,
            num_chunks=pp_n_microbatches,
            invoke_pre_embed=True,
        )
        model = self.model_parts[0]
        ignore_index = _get_loss_ignore_index(getattr(self, "loss_fn", None))
        mtp_cp_enabled = _cp_active and not self.pp_enabled and model.supports.mtp_enabled
        mtp_cp_inputs = None
        if mtp_cp_enabled:
            if not model.supports.supports_mtp_cp:
                raise NotImplementedError(
                    f"{type(model).__name__} declares supports_mtp_cp=False; "
                    "MTP target preparation for context parallelism is unavailable"
                )
            mtp_cp_inputs = model.prepare_mtp_inputs_for_cp(
                batch,
                ignore_index=ignore_index,
            )
        train_ctx, batch = cp_sharder.shard(batch)
        mtp_per_depth_targets = None
        if mtp_cp_inputs is not None:
            batch["mtp_per_depth_input_ids"] = tuple(
                cp_sharder.shard_token_tensor(ids, seq_dim=1, fill=0) for ids in mtp_cp_inputs.input_ids
            )
            batch["mtp_per_depth_position_ids"] = tuple(
                cp_sharder.shard_token_tensor(ids, seq_dim=mtp_cp_inputs.position_ids_seq_dim, fill=0)
                for ids in mtp_cp_inputs.position_ids
            )
            batch["mtp_per_depth_valid_masks"] = tuple(
                cp_sharder.shard_token_tensor(mask, seq_dim=1, fill=False) for mask in mtp_cp_inputs.valid_masks
            )
            mtp_per_depth_targets = tuple(
                cp_sharder.shard_token_tensor(targets, seq_dim=1, fill=ignore_index)
                for targets in mtp_cp_inputs.targets
            )
        # Preserve effective document IDs before model-kwarg filtering. The
        # loss needs these even when the forward does not accept packing metadata.
        mtp_seq_idx = batch.get("_packed_seq_ids") if mtp_per_depth_targets is None else None
        # Preserve packing metadata needed by the loss before model-kwarg filtering.
        mtp_is_packed = "cu_seqlens" in batch or "cu_seqlens_padded" in batch or batch.get("qkv_format") == "thd"
        mtp_cu_seqlens = batch.get("cu_seqlens_padded")
        labels = batch.pop("labels")

        if self.pp_enabled:
            if not is_train:
                logging.info("Skipping forward pass for validation because pipeline parallelism is enabled")
                return

            with self._cp_vision_frame_sharding_context(), train_ctx():
                losses = [] if self.pp.info.has_last_stage else None
                if self.pp.info.has_last_stage:
                    masked_labels = labels.clone()
                    targets = masked_labels
                else:
                    targets = None

                model_input_key = "inputs_embeds" if "inputs_embeds" in batch else "input_ids"
                model_input = batch.pop(model_input_key)
                # THD+PP is pre-chunked by ContextParallelSharder as
                # [num_microbatches, T] (or [..., T, H]), so the schedule can
                # split every tensor and THD metadata consistently on dim 0.
                # Ordinary padded inputs remain [B, S] / [B, S, H].
                model_seq_len = model_input.shape[1]
                self.pp.update_seq_len(model_seq_len, packed_sequence=_use_te_vlm)
                self._maybe_set_pp_first_stage_embed_input_meta(model_input)

                # Bind this microbatch's physical document boundaries to the
                # PP MTP loss before the step: without them, the loss treats
                # the packed sequence as one document and shifts labels across
                # real document ends. Per-microbatch binding (mirrors
                # train_ft.py): one shared cu_seqlens only encodes a single
                # layout, so microbatches with different layouts rely on the
                # model-provided per-microbatch seq_idx tail instead.
                pp_loss_fn = getattr(self.pp.info.schedule, "_loss_fn", None) if self.pp.info.has_last_stage else None
                if isinstance(pp_loss_fn, PipelineCausalLMLoss):
                    if mtp_seq_idx is not None:
                        # Batch-major NEAT document IDs travel with the model
                        # output tail per microbatch; shared cu_seqlens stays
                        # unset so the tail wins.
                        pp_loss_fn.cu_seqlens = None
                        pp_loss_fn.is_packed = True
                    else:
                        cu_seqlens_mb = batch.get("cu_seqlens_padded")
                        if isinstance(cu_seqlens_mb, torch.Tensor) and cu_seqlens_mb.dim() == 2:
                            cu_seqlens_mb = cu_seqlens_mb.squeeze(0)  # [1, T] -> [T]
                        if isinstance(cu_seqlens_mb, torch.Tensor) and cu_seqlens_mb.dim() == 1:
                            cu_seqlens_mb = cu_seqlens_mb[cu_seqlens_mb != -1000]
                        pp_loss_fn.cu_seqlens = cu_seqlens_mb
                        pp_loss_fn.is_packed = mtp_is_packed

                with stage_vlm_media_for_pp(self.pp, self.model_parts, batch):
                    self.pp.step(model_input, target=targets, losses=losses, **batch)

            if self.pp.info.has_last_stage:
                local_loss = torch.sum(torch.stack(losses))
            else:
                # Filled on the device; a host scalar would synchronize the stream after the schedule.
                local_loss = torch.zeros((), device=self.dist_env.device)

            loss_buffer.append(local_loss.clone().detach())
        else:
            model = self.model_parts[0]
            sync_ctx = (
                get_sync_ctx(
                    model,
                    idx == num_batches - 1,
                    defer_fsdp_grad_sync=getattr(self.distributed_config, "defer_fsdp_grad_sync", True),
                )
                if is_train
                else nullcontext()
            )
            with sync_ctx, self._cp_vision_frame_sharding_context(), train_ctx():
                batch = filter_forward_kwargs(model, batch)
                if isinstance(self.loss_fn, LinearCrossEntropy):
                    # use num_logits_to_keep to avoid full logits matrix in memory
                    out = model(**{**batch, "logits_to_keep": 1, "output_hidden_states": True})
                    if "hidden_states" not in out:
                        raise ValueError(
                            f"{type(self.loss_fn).__name__} requires the model to output hidden states. "
                            "Set `model.text_config.output_hidden_states=True` in the config."
                        )
                else:
                    out = model(**batch)

                grad_reduce_group = self._get_dp_group(include_cp=True) if is_train else None
                shared_lm_weight = (
                    prepare_lm_weight(
                        self.loss_fn,
                        model,
                        grad_reduce_group=grad_reduce_group,
                    )
                    if isinstance(self.loss_fn, LinearCrossEntropy)
                    else None
                )
                local_loss = calculate_loss(
                    self.loss_fn,
                    logits=getattr(out, "logits", out),
                    labels=labels,
                    model=model,
                    hidden_states=get_final_hidden_states(out),
                    lm_weight=shared_lm_weight,
                    grad_reduce_group=grad_reduce_group,
                    num_label_tokens=num_label_tokens,
                )
                # DSV4-style MTP loss (from main): triggers when the model emits
                # ``mtp_per_depth_h`` / ``mtp_per_depth_logits``.
                mtp_per_depth_h = getattr(out, "mtp_per_depth_h", None)
                mtp_per_depth_logits = getattr(out, "mtp_per_depth_logits", None)
                if mtp_per_depth_h is not None or mtp_per_depth_logits is not None:
                    if mtp_per_depth_targets is not None or mtp_seq_idx is not None:
                        # CP targets or NEAT document IDs already define the boundaries.
                        mtp_cu_seqlens = None
                    elif mtp_is_packed and mtp_cu_seqlens is None:
                        raise ValueError(
                            "Packed MTP requires cu_seqlens_padded with physical token boundaries, "
                            "including padding; cu_seqlens alone is insufficient."
                        )
                    if _cp_active and mtp_per_depth_targets is None:
                        raise RuntimeError("MTP with context parallelism requires globally prepared per-depth targets")
                    mtp_cfg = self.cfg.mtp
                    scaling_factor = (
                        mtp_cfg.scaling_factor if mtp_cfg.scaling_factor is not None else out.mtp_loss_scaling_factor
                    )
                    local_loss = local_loss + calculate_mtp_loss(
                        self.loss_fn,
                        mtp_per_depth_h=mtp_per_depth_h,
                        mtp_per_depth_logits=mtp_per_depth_logits,
                        mtp_per_depth_targets=mtp_per_depth_targets,
                        seq_idx=mtp_seq_idx,
                        labels=labels,
                        model=model,
                        scaling_factor=scaling_factor,
                        num_label_tokens=num_label_tokens,
                        ignore_index=ignore_index,
                        lm_weight=shared_lm_weight,
                        logits_dtype=out.logits.dtype,
                        grad_reduce_group=grad_reduce_group,
                        cu_seqlens=mtp_cu_seqlens,
                    )

                # Joint base + drafter co-training (Gemma4WithDrafter and
                # similar): detect by presence of ``drafter_logits`` on the
                # model output and add
                # ``drafter_loss_weight * sum_k CE(drafter_logits[k], shifted_labels_k)``
                # to the base loss. See ``_shift_labels_left`` for the shift
                # convention. Mutually exclusive with the DSV4-style MTP path
                # above -- only one of ``drafter_logits`` /
                # ``mtp_per_depth_*`` is set per model.
                local_loss = self._maybe_add_drafter_loss(
                    out=out,
                    base_loss=local_loss,
                    labels=labels,
                    model=model,
                    num_label_tokens=num_label_tokens,
                    # Log once per remote-logging step on the first microbatch.
                    log=(idx == 0 and self.step_scheduler.is_remote_logging_step),
                )

                loss_buffer.append(local_loss.clone().detach())
                if is_train:
                    (local_loss * self._get_dp_group_size(include_cp=True)).backward()

    def _configure_pipeline_loss_fn(self):
        if self.pp is None or not self.pp.info.has_last_stage:
            return

        last_stage_model = None
        for model_part, stage in zip(self.model_parts, self.pp.info.stages):
            if stage.is_last:
                last_stage_model = model_part
                break
        if last_stage_model is None:
            raise RuntimeError("Pipeline reports a last stage, but no last-stage model part was found")

        # Linear CE consumes hidden states: flag the last stage to emit them
        if isinstance(self.loss_fn, LinearCrossEntropy):
            last_stage_model._pp_return_hidden_states = True

        self.pp.info.schedule._loss_fn = self.cfg.mtp.build(
            self.loss_fn,
            last_stage_model,
            grad_reduce_group=self._get_dp_group(include_cp=True),
        )

    def _prepare_train_batches(self, batches: list[_TrainBatch]) -> tuple[list[_TrainBatch], int, int, int]:
        """Reduce token counts and attach media metadata before the shared training loop.

        Keep dataloader batches intact. Only the outer mappings are copied, so
        pixel tensors and token storage are shared with the original batches.

        Args:
            batches: CPU microbatches with labels [batch, sequence], optional
                pixels [patches, features] and PP slices in schedule order.

        Returns:
            Batches with unchanged tensor layouts and optional vision plans,
            followed by global label, input token and pack counts.
        """
        ignore_index = _get_loss_ignore_index(self.loss_fn)
        # The counts are needed as Python integers. Reduce and read them in one
        # transfer so each additional count does not introduce another device sync.
        # CP ranks share the original, unpartitioned media. Piggyback both slot
        # flags on the existing DP sum, before sequence or frame partitioning.
        media = []
        pp_chunks = 1
        if self._plan_vision and self.pp_enabled:
            assert self.pp is not None
            pp_chunks = self.pp.pp_batch_size // self.pp.pp_microbatch_size
            for batch in batches:
                media.extend(pp_vision_slot_counts(batch.get(VLM_PP_MEDIA_KEY, {}), pp_chunks))
        elif self._plan_vision:
            media = [
                int(pixels is not None and pixels.numel() > 0)
                for batch in batches
                for pixels in (batch.get("pixel_values"), batch.get("pixel_values_videos"))
            ]
        token_counts = torch.tensor(
            [
                sum(_count_label_tokens(batch["labels"], ignore_index) for batch in batches),
                sum(batch["labels"].numel() - count_tail_padding(batch["labels"]) for batch in batches),
                sum(batch["labels"].shape[0] for batch in batches) if self.pack_size else 0,
                *media,
            ],
            dtype=torch.long,
        )
        num_label_tokens, num_tokens_in_batch, num_packs, *slots = self._dp_allreduce(token_counts).tolist()
        plans = vision_batches(slots, pipeline=self.pp_enabled)

        if plans:
            batches = [batch.copy() for batch in batches]
            if self.pp_enabled:
                for i, batch in enumerate(batches):
                    start = i * pp_chunks
                    chunks: _MediaChunks = batch.get(VLM_PP_MEDIA_KEY, {}).copy()
                    chunks["vision_batch"] = plans[start : start + pp_chunks]
                    batch[VLM_PP_MEDIA_KEY] = chunks
            else:
                for batch, plan in zip(batches, plans, strict=True):
                    batch["vision_batch"] = plan
        return batches, num_label_tokens, num_tokens_in_batch, num_packs

    def _run_train_optim_step(self, batches, max_grad_norm: float | None = None):
        """Execute a single training step.

        Args:
            batches: Microbatches of training data. Each holds ``labels``, a tensor of shape [batch, sequence]
                right-padded with -100; with sequence packing each row is one pack.
            max_grad_norm: Gradient clipping norm. Optional, if None will not clip gradients.
        """
        batches, num_label_tokens, num_tokens_in_batch, num_packs = self._prepare_train_batches(batches)
        num_batches = len(batches)
        self._set_moe_aux_loss_backward_scale(num_batches=num_batches, num_label_tokens=num_label_tokens)

        loss_buffer = []

        prepare_for_grad_accumulation(self.model_parts, pp_enabled=self.pp_enabled)

        for i, batch in enumerate(batches):
            if i == num_batches - 1:
                prepare_for_final_backward(self.model_parts, pp_enabled=self.pp_enabled)

            self._forward_backward_step(
                i,
                batch,
                loss_buffer=loss_buffer,
                num_label_tokens=num_label_tokens,
                num_batches=num_batches,
            )

            if i == 0:
                prepare_after_first_microbatch()

        synchronize_tp_replica_gradients(self.model_parts, self.device_mesh)
        grad_norm = scale_grads_and_clip_grad_norm(
            max_grad_norm=max_grad_norm,
            model_parts=self.model_parts,
            norm_type=2.0,
            pp_enabled=self.pp_enabled,
            device_mesh=self.device_mesh,
            moe_mesh=self.moe_mesh,
            ep_axis_name="ep" if self.moe_mesh is not None and "ep" in self.moe_mesh.mesh_dim_names else None,
            pp_axis_name="pp" if self.pp_enabled else None,
            foreach=True,
            num_label_tokens=num_label_tokens,
            dp_group_size=self._get_dp_group_size(include_cp=True),
            expert_tp_replication_factor=get_expert_tp_replication_factor(self.model_parts, self.device_mesh),
            grad_norm_backend=self.cfg.get("clip_grad_norm.backend", "triton"),
        )

        # Note(MegatronFSDP): Need to call these functions for MegatronFSDP if not using latest api
        # self.model.finish_grad_sync()

        self.checkpointer.maybe_wait_for_staging()
        for opt in self.optimizer:
            opt.step()
            opt.zero_grad(set_to_none=True)

        if hasattr(self.model_parts[0], "update_moe_gate_bias"):
            for mp in self.model_parts:
                mp.update_moe_gate_bias()

        if self.lr_scheduler is not None:
            for scheduler in self.lr_scheduler:
                scheduler.step(1)

        # Precompute FP8 scales
        fp8_config = self.cfg.get("fp8", None)
        if (
            fp8_config is not None
            and fp8_config.get("enabled", False)
            and fp8_config.get("precompute_float8_dynamic_scale_for_fsdp", False)
            and self.device_mesh is not None
            and self.device_mesh["dp_shard"].size() > 1
        ):
            precompute_float8_dynamic_scale_for_fsdp(self.model_parts[0])

        # Note(MegatronFSDP): Need to call these functions for MegatronFSDP if not using latest api
        # self.model.install_optimized_model_weights()
        # self.model.zero_grad_buffer()

        t = time.perf_counter()
        time_delta = t - self.timestamp
        self.timestamp = t
        tps = num_tokens_in_batch / time_delta
        reporting_loss = torch.sum(torch.stack(loss_buffer))
        reporting_loss = self._dp_allreduce(reporting_loss, include_cp=True)
        if self.pp_enabled:
            # PP uses sum reduction per microbatch (no internal normalization).
            # Divide by num_label_tokens to get the mean loss, same as non-PP.
            reporting_loss = reporting_loss / num_label_tokens if num_label_tokens > 0 else reporting_loss * 0.0
            reporting_loss = reporting_loss.float().to(self.dist_env.device)
            # Send loss to first rank from the last PP stage of rank0's mesh coords.
            # This avoids picking a global-rank sender from a different EP/PP group.
            if self.device_mesh is not None and "pp" in self.device_mesh.mesh_dim_names:
                dim_names = list(self.device_mesh.mesh_dim_names)
                mesh = self.device_mesh.mesh
                idx = []
                for name in dim_names:
                    if name == "pp":
                        idx.append(-1)
                    else:
                        idx.append(0)
                src_rank = mesh[tuple(idx)].item()
            else:
                src_rank = self.device_mesh.mesh.reshape(-1)[-1].item()
            if self.dist_env.rank == src_rank:
                torch.distributed.send(reporting_loss, dst=0)
            elif self.dist_env.is_main:
                torch.distributed.recv(reporting_loss, src=src_rank)

        reporting_loss = reporting_loss.item()
        # fix reporting_loss, tps across ranks

        metrics = {
            "loss": reporting_loss,
            "grad_norm": grad_norm,
            "lr": self.optimizer[0].param_groups[0]["lr"],
            "mem": torch.cuda.max_memory_allocated() / 1024**3,
            "tps": tps,
            # tps counts global tokens/sec. Include PP and TP ranks in the
            # per-GPU divisor, as in the LLM training recipe.
            "tps_per_gpu": tps / max(self.dist_env.world_size, 1),
            "num_tokens_per_step": num_tokens_in_batch,
            "num_label_tokens": num_label_tokens,
        }
        if self.pack_size:
            # Share of the step's pack capacity holding tokens. Packs are padded only to the longest pack
            # in the batch, so the capacity comes from pack_size rather than from the padded shape.
            metrics["pack_fill"] = num_tokens_in_batch / (num_packs * self.pack_size)
        return MetricsSample(
            step=self.step_scheduler.step,
            epoch=self.step_scheduler.epoch,
            metrics=metrics,
        )

    @torch.no_grad()
    def _run_validation_epoch(self, val_dataloader):
        """Run one pass over `self.val_dataloader`."""
        with ScopedRNG(seed=1, ranked=True):
            for mp in self.model_parts:
                mp.eval()

            total_loss = 0.0
            total_tokens = 0
            total_num_label_tokens = 0
            for batch in val_dataloader:
                batch = move_batch_to_device(batch, self.dist_env.device)
                num_label_tokens = _count_label_tokens(
                    batch["labels"], _get_loss_ignore_index(getattr(self, "loss_fn", None))
                )

                cp_sharder = ContextParallelSharder(
                    self.model_parts[0],
                    self.device_mesh,
                    batch,
                    invoke_pre_embed=not self.pp_enabled,
                )
                train_ctx, batch = cp_sharder.shard(batch)
                labels = batch.pop("labels")
                with self._cp_vision_frame_sharding_context(), train_ctx():
                    batch = filter_forward_kwargs(self.model_parts[0], batch)
                    if isinstance(self.loss_fn, LinearCrossEntropy):
                        out = self.model_parts[0](**{**batch, "logits_to_keep": 1, "output_hidden_states": True})
                    else:
                        out = self.model_parts[0](**batch)
                    local_loss = calculate_loss(
                        self.loss_fn,
                        logits=getattr(out, "logits", out),
                        labels=labels,
                        model=self.model_parts[0],
                        hidden_states=get_final_hidden_states(out),
                        num_label_tokens=num_label_tokens,
                    )
                    # Mirror training: include the drafter term so validation
                    # reflects drafter drift, not just the base.
                    local_loss = self._maybe_add_drafter_loss(
                        out=out,
                        base_loss=local_loss,
                        labels=labels,
                        model=self.model_parts[0],
                        num_label_tokens=num_label_tokens,
                    )
                    total_num_label_tokens += num_label_tokens

                total_loss += local_loss.item() * num_label_tokens
                total_tokens += num_label_tokens

        # Aggregate across ranks if distributed is initialized
        total_loss = self._dp_allreduce(torch.FloatTensor([total_loss]), include_cp=True).item()
        # `num_label_tokens` is measured before CP sharding, so each CP rank
        # contributes the full sequence token count while `total_loss` is
        # reconstructed from CP-sharded loss sums. Do not sum tokens over CP.
        total_tokens = self._dp_allreduce(torch.LongTensor([total_tokens])).item()
        total_num_label_tokens = self._dp_allreduce(torch.LongTensor([total_num_label_tokens])).item()

        val_loss = total_loss / max(total_tokens, 1e-8)

        return MetricsSample(
            step=self.step_scheduler.step,
            epoch=self.step_scheduler.epoch,
            metrics={
                "val_loss": val_loss,
                "lr": self.optimizer[0].param_groups[0]["lr"],
                "num_label_tokens": total_num_label_tokens,
                "mem": torch.cuda.max_memory_allocated() / 1024**3,
            },
        )

    def log_val_metrics(self, log_data):
        """Log metrics to wandb and other loggers
        Args:
            log_data: MetricsSample object, containing:
                step: int, the current step.
                epoch: int, the current epoch.
                metrics: Dict[str, float], containing:
                    "val_loss": Validation loss.
                    "lr": Learning rate.
                    "num_label_tokens": Number of label tokens.
                    "mem": Memory allocated.
        """

        if not self.dist_env.is_main or log_data is None:
            return

        if self.wandb_run is not None:
            self.wandb_run.log(log_data.to_dict(), step=log_data.step)
        trackio_logger = getattr(self, "trackio_logger", None)
        if trackio_logger is not None:
            trackio_logger.log_metrics(log_data.to_dict(), step=log_data.step)

        if _HAS_MLFLOW and mlflow.active_run() is not None:
            mlflow.log_metrics(to_float_metrics(log_data.to_dict()), step=log_data.step)

        # JSONL validation log
        self.metric_logger_valid.log(log_data)

        logging.info(
            "[val] step {} | epoch {} | loss {:.4f} | lr {:.2e} | num_label_tokens {}".format(
                log_data.step,
                log_data.epoch,
                log_data.metrics["val_loss"],
                log_data.metrics["lr"],
                log_data.metrics["num_label_tokens"],
            )
        )

    def log_train_metrics(self, log_data) -> float:
        """Log metrics to wandb.

        Args:
            train_loss: Training loss.
            grad_norm: Grad norm from the training step.
            num_tokens_in_batch: Total number of loss tokens.
            tps: Tokens per second.
        """
        if not self.dist_env.is_main:
            return

        # Log to remote services (WandB, MLflow) according to step_scheduler frequency
        if self.step_scheduler.is_remote_logging_step:
            if self.wandb_run is not None:
                self.wandb_run.log(log_data.to_dict(), step=self.step_scheduler.step)
            trackio_logger = getattr(self, "trackio_logger", None)
            if trackio_logger is not None:
                trackio_logger.log_metrics(log_data.to_dict(), step=self.step_scheduler.step)
            if _HAS_MLFLOW and mlflow.active_run() is not None:
                mlflow.log_metrics(to_float_metrics(log_data.to_dict()), step=self.step_scheduler.step)

        # JSONL training log (always log for detailed local records)
        self.metric_logger_train.log(log_data)
        pack_fill = log_data.metrics.get("pack_fill")
        logging.info(
            "step {} | epoch {} | loss {:.4f}{} | grad_norm {:.4f} | lr {:.2e} | mem {:.2f} GiB | tps {:.2f}({:.2f}/gpu) | num_label_tokens {}".format(
                log_data.step,
                log_data.epoch,
                log_data.metrics["loss"],
                "" if pack_fill is None else f" | pack_fill {pack_fill:.3f}",
                log_data.metrics["grad_norm"],
                log_data.metrics["lr"],
                log_data.metrics["mem"],
                log_data.metrics["tps"],
                log_data.metrics["tps_per_gpu"],
                log_data.metrics["num_label_tokens"],
            )
        )
        torch.cuda.reset_peak_memory_stats()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(config_path=None):
    """Main entry point for the fine-tuning recipe.

    Loads the configuration, sets up the trainer, and initiates the training loop.
    """
    if config_path is None:
        config_path = pathlib.Path(__file__).parent.resolve() / "gemma3" / "gemma3_vl_4b_cord_v2.yaml"
    cfg = parse_args_and_load_config(config_path)
    trainer = FinetuneRecipeForVLM(cfg)
    trainer.setup()
    trainer.run_train_validation_loop()


if __name__ == "__main__":
    main()
