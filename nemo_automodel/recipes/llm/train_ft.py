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

import gc
import inspect
import logging
import pathlib
import time
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from nemo_automodel.components.training.batch import move_batch_to_device
from nemo_automodel.shared.import_utils import safe_import

_HAS_MLFLOW, mlflow = safe_import(
    "mlflow",
    msg="mlflow is not installed. To enable MLflow experiment tracking, run: uv add nemo-automodel[mlflow]. For the full MLflow stack: uv add nemo-automodel[mlflow-full]",
)
import torch
import torch.nn as nn
from huggingface_hub import constants as hf_constants
from torchao.float8 import precompute_float8_dynamic_scale_for_fsdp

from nemo_automodel._transformers import (
    NeMoAutoModelForCausalLM,
    NeMoAutoModelForImageTextToText,
    NeMoAutoModelForSeq2SeqLM,
    NeMoAutoModelForSequenceClassification,
)
from nemo_automodel._transformers.auto_tokenizer import NeMoAutoTokenizer
from nemo_automodel._transformers.infrastructure import (
    apply_model_infrastructure,
    instantiate_infrastructure,
)
from nemo_automodel._transformers.utils import apply_cache_compatibility_patches
from nemo_automodel.components._peft.lora import LinearLoRA, lora_token_gate
from nemo_automodel.components._peft.osft import OSFTConfig, OSFTProjector
from nemo_automodel.components.attention.gated_mtp_mask import create_gated_mtp_block_mask, create_gated_mtp_sdpa_mask
from nemo_automodel.components.checkpoint.utils import unwrap_ddp_model
from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.cuda_graphs import PartialCudaGraphManager
from nemo_automodel.components.datasets.loader import (
    DataloaderConfig,
    DatasetBuildSchedule,
    NeatPackingConfig,
    close_dataloader,
)
from nemo_automodel.components.datasets.utils import neat_packed_collater
from nemo_automodel.components.distributed.config import DistributedSetup, FSDP2Config, MegatronFSDPConfig
from nemo_automodel.components.distributed.context_parallel import ContextParallelSharder
from nemo_automodel.components.distributed.context_parallel.magi import MagiState, setup_magi
from nemo_automodel.components.distributed.init_utils import initialize_distributed
from nemo_automodel.components.distributed.mesh import MeshContext
from nemo_automodel.components.distributed.mesh_utils import get_flat_mesh
from nemo_automodel.components.distributed.pipelining import AutoPipeline
from nemo_automodel.components.distributed.tp_replicas import synchronize_tp_replica_gradients
from nemo_automodel.components.distributed.utils import FirstRankPerNode, dp_eval_sample_shard, get_sync_ctx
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
from nemo_automodel.components.loss.mtp import PipelineCausalLMLoss, apply_mtp_kl_recovery, calculate_mtp_loss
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
from nemo_automodel.components.speculative.gated_mtp import GatedMTPLayout
from nemo_automodel.components.speculative.mtp import compute_mtp_prefix_hits, simulated_accept_length
from nemo_automodel.components.training.benchmark_summary import BenchmarkSummary
from nemo_automodel.components.training.domain_mixture import WEIGHTED_AGGREGATE_NAME
from nemo_automodel.components.training.embedding_row_repair import randomize_embedding_rows
from nemo_automodel.components.training.loop_schedule import LoopScheduled
from nemo_automodel.components.training.model_output_utils import get_final_hidden_states
from nemo_automodel.components.training.rng import ScopedRNG, StatefulRNG
from nemo_automodel.components.training.utils import (
    clip_grads_for_optimizers,
    count_tail_padding,
    get_expert_tp_replication_factor,
    prepare_after_first_microbatch,
    prepare_for_final_backward,
    prepare_for_grad_accumulation,
)
from nemo_automodel.components.utils.compile_utils import (
    build_compile_config,
)
from nemo_automodel.components.utils.model_utils import (
    FreezeConfig,
    _supports_logits_to_keep,
    _supports_seq_lens,
    filter_forward_kwargs,
    resolve_trust_remote_code,
)
from nemo_automodel.recipes._dist_utils import create_distributed_setup_from_config, shard_optimizers_for_megatron_fsdp
from nemo_automodel.recipes._typed_config import RecipeConfig
from nemo_automodel.recipes.base_recipe import BaseRecipe
from nemo_automodel.shared.te_patches import apply_te_patches

if TYPE_CHECKING:
    from torch.optim import Optimizer


logger = logging.getLogger(__name__)


# ---------------------------
#  Stateless helper functions
# ---------------------------
def _get_model_name(cfg_model):
    if cfg_model.get("pretrained_model_name_or_path", None) is not None:
        return cfg_model.pretrained_model_name_or_path
    elif cfg_model.get("config", None) is not None:
        if isinstance(cfg_model.config, str):
            return cfg_model.config
        return cfg_model.config.get("pretrained_model_name_or_path", None)
    else:
        return None


def _should_pack_validation(
    training_dataloader: DataloaderConfig | None,
    validation_dataloader: DataloaderConfig,
    model: nn.Module,
) -> bool:
    """Return whether validation must use the configured training packer."""
    if validation_dataloader.packing is None:
        return False
    if replace(validation_dataloader, packing=None).output_format == "thd":
        return True
    # The NEAT collater consumes packed rows only; unpacked examples lack their position IDs.
    if (
        isinstance(validation_dataloader.packing, NeatPackingConfig)
        and validation_dataloader.collate_fn is neat_packed_collater
    ):
        return True
    if training_dataloader is None or training_dataloader.output_format != "thd":
        return False
    model_requires_packing = bool(
        callable(getattr(model, "should_pack_validation_with_training", None))
        and model.should_pack_validation_with_training()
    )
    model_config = getattr(model, "config", None)
    attention_backend = getattr(getattr(model, "backend", None), "attn", None) or getattr(
        model_config, "_attn_implementation", None
    )
    return (
        attention_backend in ("te", "magi")
        or bool(getattr(model, "_te_attention_injected", False))
        or model_requires_packing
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


def _supports_loss_weights(loss_fn: nn.Module) -> bool:
    """Return whether ``loss_fn`` accepts the per-token ``loss_weights`` contract."""
    # Inspect ``forward`` for Modules, but the object itself otherwise: for a plain
    # function or functools.partial, ``__call__`` is a method-wrapper reporting a
    # bare ``(*args, **kwargs)``, which hides the real parameters. inspect.signature
    # already follows ``__call__`` for callable instances.
    call = loss_fn.forward if isinstance(loss_fn, nn.Module) else loss_fn
    try:
        parameters = inspect.signature(call).parameters.values()
    except (TypeError, ValueError):
        return False
    # A ``**kwargs`` catch-all is deliberately NOT accepted: it silently swallows
    # loss_weights (training an unweighted objective while the domain metrics
    # claim otherwise) or raises TypeError on the first microbatch, long after
    # setup could have caught it. Require the parameter by name.
    return any(parameter.name == "loss_weights" for parameter in parameters)


def _get_domain_mixture_blend(dataloader_config: DataloaderConfig) -> tuple[list[str], list[float]]:
    """Extract the explicit Megatron training blend for domain-mixture construction."""
    from nemo_automodel.components.datasets.llm.megatron_dataset import MegatronPretrainingConfig

    dataset_config = dataloader_config.dataset_config
    if not isinstance(dataset_config, MegatronPretrainingConfig):
        raise ValueError("domain_mixture currently requires a MegatronPretraining dataset")
    paths = dataset_config.paths
    if isinstance(paths, dict):
        paths = paths.get("train")
    if not isinstance(paths, (list, tuple)):
        raise ValueError("domain_mixture requires an explicit weighted list in dataset.paths")

    from nemo_automodel.components.datasets.llm.megatron.megatron_utils import get_blend_from_list

    blend_paths, blend_weights = get_blend_from_list(list(paths))
    if blend_weights is None:
        raise ValueError("domain_mixture requires explicit sampling weights in dataset.paths")
    return blend_paths, blend_weights


def build_model(
    cfg_model,
    cfg_peft,
    seed,
    has_packed_sequence=False,
    cfg_fp8=None,
    cfg_compile=None,
    cfg_quantization=None,
    distributed_setup: DistributedSetup | None = None,
    cfg_qat=None,
    cfg_freeze: ConfigNode | dict[str, Any] | FreezeConfig | None = None,
    sdpa_method: list[str] | None = None,
    device_mesh=None,
    *,
    load_metadata_with_gloo: bool = False,
    osft_config: OSFTConfig | None = None,
) -> tuple[nn.Module | AutoPipeline, list["Optimizer"]]:  # noqa: F821
    """Build and initialize a model.

    Args:
        cfg_model: Configuration for model instantiation.
        cfg_peft: Configuration for PEFT.
        seed: Random seed.
        has_packed_sequence: Whether using packed sequences.
        cfg_fp8: Configuration for FP8.
        cfg_compile: Configuration for torch.compile.
        cfg_quantization: Configuration for BitsAndBytes quantization.
        distributed_setup: Resolved distributed topology and policy object.
        cfg_qat: Configuration for QAT (will be instantiated to QATConfig).
        cfg_freeze: Freeze configuration (``freeze_config`` YAML section as a
            mapping, or a typed FreezeConfig) controlling parameter trainability.
        sdpa_method: Explicit list of SDPA backend name strings (e.g.
            ``["flash_attention", "efficient_attention"]``), or ``None`` to
            auto-select based on CP / activation checkpointing.
        load_metadata_with_gloo: Use Gloo for pretrained checkpoint load planning.
        device_mesh: Pre-created device mesh forwarded when ``distributed_setup`` is not provided.
        osft_config: Optional OSFT configuration (Orthogonal Subspace Fine-Tuning).
    """
    with ScopedRNG(seed=seed, ranked=True):
        kwargs = {
            "has_packed_sequence": has_packed_sequence,
            "peft_config": cfg_peft,
            # ConfigNode lives at the recipe boundary; downstream components take
            # plain mappings or typed FreezeConfig objects.
            "freeze_config": cfg_freeze.to_dict() if isinstance(cfg_freeze, ConfigNode) else cfg_freeze,
            "sdpa_method": sdpa_method,
            "load_metadata_with_gloo": load_metadata_with_gloo,
            "osft_config": osft_config,
        }
        if distributed_setup is not None:
            kwargs["distributed_setup"] = distributed_setup
        elif device_mesh is not None:
            kwargs["device_mesh"] = device_mesh

        if cfg_qat is not None and cfg_qat.get("enabled", False):
            if cfg_peft is not None:
                raise ValueError("QAT with PEFT is not currently supported")
            qat_config_attr = getattr(cfg_qat, "qat_config", None)
            if qat_config_attr is not None:
                kwargs["qat_config"] = qat_config_attr.instantiate()
            else:
                # Fallback to legacy quantizer format for backward compatibility
                quantizer_attr = getattr(cfg_qat, "quantizer", None)
                if quantizer_attr is not None:
                    kwargs["qat_config"] = quantizer_attr.instantiate()

        if cfg_fp8 is not None:
            kwargs["fp8_config"] = build_fp8_config(cfg_fp8)
        if cfg_compile is not None:
            kwargs["compile_config"] = build_compile_config(cfg_compile)
        if cfg_quantization is not None:
            logger.info("Model weight quantization enabled with BitsAndBytes")
            from nemo_automodel.components.quantization.qlora import create_bnb_config

            kwargs["quantization_config"] = create_bnb_config(cfg_quantization)

        is_nemo_auto_model = cfg_model.get("_target_", None) in (
            NeMoAutoModelForCausalLM.from_config,
            NeMoAutoModelForCausalLM.from_pretrained,
            NeMoAutoModelForImageTextToText.from_config,
            NeMoAutoModelForImageTextToText.from_pretrained,
            NeMoAutoModelForSeq2SeqLM.from_config,
            NeMoAutoModelForSeq2SeqLM.from_pretrained,
            NeMoAutoModelForSequenceClassification.from_config,
            NeMoAutoModelForSequenceClassification.from_pretrained,
        )

        if is_nemo_auto_model:
            # NeMoAutoModel handles infrastructure internally
            model = cfg_model.instantiate(**kwargs)
        else:
            # For non-NemoAutoModel entry points (e.g., build_gpt2_model),
            # instantiate the model first, then apply infrastructure separately.
            # Note: sdpa_method is not supported here — SDPA patching only runs
            # inside NeMoAutoModel._build_model.
            if sdpa_method is not None:
                logger.warning("sdpa_method is ignored for non-NeMoAutoModel targets.")
            # We must convert config objects into runtime objects (model_wrapper,
            # autopipeline, parallelize_fn, etc.) via instantiate_infrastructure,
            # exactly as from_pretrained/from_config do internally.
            model = cfg_model.instantiate()

            setup = distributed_setup or DistributedSetup(mesh_context=MeshContext())
            mesh = setup.mesh_context
            pipeline_config = setup.pipeline_config
            model_wrapper, autopipeline, parallelize_fn, qat_quantizer = instantiate_infrastructure(
                distributed_config=setup.strategy_config,
                pipeline_config=pipeline_config,
                qat_config=kwargs.get("qat_config"),
                moe_parallel_config=setup.moe_parallel_config,
                activation_checkpointing=setup.activation_checkpointing,
                device=torch.device("cuda", torch.cuda.current_device()),
                mesh=mesh,
            )
            loss_fn = pipeline_config.loss_fn if pipeline_config is not None else None

            model = apply_model_infrastructure(
                model,
                is_meta_device=False,
                device=torch.cuda.current_device(),
                mesh=mesh,
                model_wrapper=model_wrapper,
                autopipeline=autopipeline,
                parallelize_fn=parallelize_fn,
                qat_quantizer=qat_quantizer,
                loss_fn=loss_fn,
                peft_config=kwargs.get("peft_config"),
                fp8_config=kwargs.get("fp8_config"),
                compile_config=kwargs.get("compile_config"),
                quantization_config=kwargs.get("quantization_config"),
                freeze_config=kwargs.get("freeze_config"),
                osft_config=osft_config,
                pretrained_model_name_or_path=None,
                load_base_model=False,
                load_metadata_with_gloo=load_metadata_with_gloo,
                cache_dir=hf_constants.HF_HUB_CACHE,
            )

    return model


def compute_trust_remote_code_from_model(cfg_model):
    """Compute the value of trust_remote_code based on the model configuration.

    Args:
        cfg_model (ConfigNode): Model configuration.

    Returns:
        bool: Whether to trust remote code.
    """
    if hasattr(cfg_model, "trust_remote_code"):
        return getattr(cfg_model, "trust_remote_code")
    elif hasattr(cfg_model, "config") and hasattr(cfg_model.config, "trust_remote_code"):
        return getattr(cfg_model.config, "trust_remote_code")
    return resolve_trust_remote_code(_get_model_name(cfg_model))


def _build_tokenizer(cfg_model, cfg_ds):
    trust_remote_code = compute_trust_remote_code_from_model(cfg_model)
    # if tokenizer is not provided, use the model config to instantiate it
    if "tokenizer" not in cfg_ds and _get_model_name(cfg_model) is not None:
        logging.info("Using model config to instantiate tokenizer")
        tokenizer = NeMoAutoTokenizer.from_pretrained(_get_model_name(cfg_model), trust_remote_code=trust_remote_code)
    elif cfg_ds.get("tokenizer", None) is None:
        tokenizer = None
    elif "_target_" not in cfg_ds.tokenizer:
        tokenizer_dict = cfg_ds.tokenizer.to_dict()
        trust_remote_code = tokenizer_dict.pop("trust_remote_code", trust_remote_code)
        tokenizer = NeMoAutoTokenizer.from_pretrained(**tokenizer_dict, trust_remote_code=trust_remote_code)
    else:
        trust_remote_code = cfg_ds.tokenizer.to_dict().pop("trust_remote_code", trust_remote_code)
        tokenizer = cfg_ds.tokenizer.instantiate(trust_remote_code=trust_remote_code)

    # Finally, check if the dataset target accepts a tokenizer parameter
    kwargs = {}
    if tokenizer is not None and callable(cfg_ds._target_):
        try:
            sig = inspect.signature(cfg_ds._target_)
            if "tokenizer" in sig.parameters:
                kwargs["tokenizer"] = tokenizer
        except (ValueError, TypeError):
            # If we can't get the signature, skip adding tokenizer
            pass
    return kwargs, tokenizer


def _build_partial_cuda_graph_manager(
    model_parts: list[nn.Module],
    *,
    activation_checkpointing: bool,
    pipeline_parallel: bool,
) -> PartialCudaGraphManager | None:
    """Build partial CUDA-graph state only for explicitly enabled model backends.

    Args:
        model_parts: Fully initialized model roots or pipeline-local model parts.
        activation_checkpointing: Whether PyTorch activation checkpointing is enabled.
        pipeline_parallel: Whether pipeline parallelism is enabled.

    Returns:
        An armed manager when any backend selects CUDA-graph scopes, otherwise ``None``.
    """
    enabled = any(
        model_part.backend.cuda_graph.modules
        for model_part in model_parts
        if getattr(model_part, "backend", None) is not None
    )
    if not enabled:
        return None
    return PartialCudaGraphManager.from_model_parts(
        model_parts,
        activation_checkpointing=activation_checkpointing,
        pipeline_parallel=pipeline_parallel,
    )


# ---------------------------------------------------------------------------
#  Trainer class – orchestration only
# ---------------------------------------------------------------------------


class TrainFinetuneRecipeForNextTokenPrediction(BaseRecipe):
    """Recipe for fine-tuning a model for next-token prediction.

    This class orchestrates training, from setup to main training loop.
    """

    # MagiAttention is disabled until setup() resolves it from config; this
    # disabled default keeps _forward_backward_step working if setup() is skipped
    # (e.g. unit tests that exercise the step directly). It is read-only.
    magi = MagiState()
    # Standard next-token training does not enter a recipe-level autocast context.
    _forward_autocast_dtype: torch.dtype | None = None
    domain_mixture = None
    gated_mtp: GatedMTPLayout | None = None
    # Set by setup() for a benchmark run (`benchmark: true` or --benchmark); None is an ordinary run.
    _benchmark_summary: BenchmarkSummary | None = None
    # OSFT: set in setup() when the config has an ``osft:`` section.
    osft_config: OSFTConfig | None = None
    osft_projector: OSFTProjector | None = None
    # Whether this recipe's optimizer step runs the OSFT projections. Subclasses that replace
    # ``_run_train_optim_step`` without calling them set this to False, so ``setup()`` rejects ``osft:``.
    supports_osft: bool = True
    # Tokens per pack when sequence packing is on; setup() sets it.
    pack_size = None

    def __init__(self, cfg):
        """Initialize the recipe with configuration.

        Args:
            cfg: Configuration dictionary/object for training.  May be a raw
                ``ConfigNode`` or an already-coerced ``RecipeConfig`` — the
                wrapper is idempotent.
        """
        self.cfg = cfg if isinstance(cfg, RecipeConfig) else RecipeConfig(cfg)
        # Partial graphs are opt-in through model.backend. Discovery happens
        # after checkpoint restore, and capture is deferred until one complete
        # eager optimizer step has supplied representative runtime inputs.
        self.partial_cuda_graph_manager = None
        self._partial_cuda_graph_capture_pending = False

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
        # setups logging and adds the rankfilter to logging
        setup_logging()

        apply_cache_compatibility_patches()
        apply_te_patches()
        # Set up the stateful random number generator
        self.rng = StatefulRNG(seed=self.cfg.get("seed", 42), ranked=True)
        # Enable NVTX patching only when explicitly requested in config
        self.enable_nvtx = bool(self.cfg.get("nvtx", False))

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

        if not self._should_setup_training_components():
            return

        dataloader_config = self.cfg.dataloader
        packed_input_length = dataloader_config.packed_sequence_length

        # MagiAttention (FFA / context-parallel) backend, enabled via
        # model.attn_implementation="magi" (HF) or model.backend.attn="magi" (custom).
        self.magi = setup_magi(self.cfg, self.device_mesh)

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

        self.comet_logger = None
        if self.dist_env.is_main and self.cfg.comet is not None:
            self.comet_logger = self.cfg.comet.build(model_name=_get_model_name(self.cfg.model))
            self.comet_logger.log_params(self.cfg.to_dict())
            logging.info("Comet experiment tracking enabled")

        # Log experiment details on main rank
        self._log_experiment_details()
        self._log_library_versions()

        # Build loss_fn (will be set on pipeline_config if PP enabled)
        self.loss_fn = self.cfg.loss_fn.build()
        domain_mixture_config = self.cfg.domain_mixture
        self.domain_mixture = None
        if domain_mixture_config is not None:
            if self.pp_enabled:
                raise ValueError(
                    "domain_mixture does not currently support pipeline parallelism because the pipeline "
                    "target contract does not carry per-token objective weights"
                )
            if self.mesh_context.cp_size > 1:
                raise ValueError(
                    "domain_mixture does not currently support context parallelism because its "
                    "distributed gradient contract has not been validated"
                )
            # Subclasses inherit this setup() but override _forward_backward_step,
            # so they would accept the config, flip best_metric_key to the weighted
            # aggregate and demand per-domain validation sets while training a
            # completely unweighted objective.
            if (
                type(self)._forward_backward_step
                is not TrainFinetuneRecipeForNextTokenPrediction._forward_backward_step
            ):
                raise ValueError(
                    f"domain_mixture is not supported by {type(self).__name__}: it overrides "
                    "_forward_backward_step and therefore never applies the per-token objective weights, "
                    "while the inherited validation loop would still report and checkpoint against them"
                )
            if self.cfg.dataloader is None:
                raise ValueError("domain_mixture requires a dataset/dataloader configuration")
            # Packed provenance is a loader capability, including prepacked and stream input.
            if self.cfg.dataloader.is_packed:
                raise ValueError(
                    "domain_mixture does not support sequence packing because packed batches do not preserve "
                    "per-token dataset_id provenance"
                )
            if not _supports_loss_weights(self.loss_fn):
                raise ValueError(
                    f"domain_mixture requires a loss function that accepts loss_weights, got {type(self.loss_fn).__name__}"
                )
            reduction = getattr(self.loss_fn, "reduction", None)
            if reduction != "sum":
                raise ValueError(
                    f"domain_mixture requires a loss function with explicit reduction='sum'; got {reduction!r}"
                )
            self.domain_mixture = domain_mixture_config.build(blend=_get_domain_mixture_blend(self.cfg.dataloader))
        if self.magi.hf_dispatch and isinstance(self.loss_fn, LinearCrossEntropy):  # pragma: no cover
            raise ValueError(
                "The magi HF backend needs full logits and is incompatible with "
                f"{type(self.loss_fn).__name__}; use a logits-based loss (e.g. MaskedCrossEntropy)."
            )

        # Pipeline runtime fields: override pp_batch_size and pp_microbatch_size
        if self.pp_enabled:
            pp_batch_size = self.cfg.get("step_scheduler.local_batch_size", 1)
            pp_microbatch_size = self.cfg.get("distributed.pipeline.pp_microbatch_size", 1)

            assert pp_batch_size // pp_microbatch_size >= self.mesh_context.pp_size, (
                f"pp_batch_size {pp_batch_size} // pp_microbatch_size {pp_microbatch_size} must be >= pp_size {self.mesh_context.pp_size}"
            )

            # THD override logic
            if (
                self.mesh_context.cp_size > 1
                and self.cfg.get("model.backend.attn", self.cfg.get("model.attn_implementation", None)) == "te"
                and self.cfg.dataloader is not None
                and self.cfg.dataloader.output_format == "thd"
            ):
                pp_microbatch_size = 1
                pp_batch_size = pp_batch_size // self.cfg.get("distributed.pipeline.pp_microbatch_size", 1)
                logging.info(
                    f"Overriding pp_batch_size: {pp_batch_size}, pp_microbatch_size: {pp_microbatch_size} for THD"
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

            # Infer pp_seq_len from dataset config if not explicitly set
            if hasattr(self.pipeline_config, "pp_seq_len") and self.pipeline_config.pp_seq_len is None:
                packed_seq_size = packed_input_length
                if packed_seq_size > 0:
                    self.pipeline_config.pp_seq_len = packed_seq_size
                elif self.cfg.get("dataset.seq_len", None) is not None:
                    self.pipeline_config.pp_seq_len = self.cfg.dataset.seq_len

        # Build components
        self.peft_config = None
        if self.cfg.get("peft", None) is not None:
            self.peft_config = self.cfg.peft.instantiate()
            if self.cfg.gated_mtp is not None:
                self.peft_config = replace(
                    self.peft_config, alora_invocation_tokens=list(self.cfg.gated_mtp.mask_token_ids)
                )
        self.osft_config = self._build_osft_config()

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
            self.peft_config,
            has_packed_sequence=dataloader_config.is_packed,
            seed=self.cfg.get("seed", 42),
            cfg_fp8=self.cfg.get("fp8", None),
            cfg_compile=self.cfg.get("compile", None),
            cfg_quantization=self.cfg.get("quantization", None),
            distributed_setup=self.distributed_setup,
            cfg_qat=self.cfg.get("qat", None),
            cfg_freeze=self.cfg.get("freeze_config", None),
            sdpa_method=self.cfg.get("sdpa_method", None),
            load_metadata_with_gloo=checkpoint_config.load_metadata_with_gloo,
            osft_config=self.osft_config,
        )
        self.osft_projector = None
        if self.osft_config is not None:
            self.osft_projector = OSFTProjector(model.parts if isinstance(model, AutoPipeline) else model)
        self.embedding_row_repair_report = None
        embedding_row_repair = self.cfg.embedding_row_repair
        if embedding_row_repair is not None and embedding_row_repair.enabled:
            if isinstance(model, AutoPipeline):
                raise ValueError("embedding_row_repair is not currently supported with pipeline parallelism")
            self.embedding_row_repair_report = embedding_row_repair.apply(model)
        if self.cfg.gated_mtp is not None:
            # Matches arXiv:2507.11851's mask-token design ("generated as random vectors and
            # added to the embedding table"): the reserved ids reused as mask tokens are not
            # damaged (embedding_row_repair wouldn't touch them), just duplicated copies of one
            # placeholder vector in the base checkpoint, so every depth needs its own random row.
            randomize_embedding_rows(model, list(self.cfg.gated_mtp.mask_token_ids), seed=self.cfg.get("seed", 42))
            # The ce_lcm objective and the experimental soft-MTP objective train the
            # sampler. The existing hard-MTP baseline has no sampler and retains DP support.
            if self.cfg.gated_mtp.objective == "ce_lcm" or self.cfg.mtp.distillation_mode == "soft":
                # Attached here, after `build_model()` has already applied FSDP2 sharding (for
                # NeMoAutoModel targets, infra runs inside `from_pretrained`/`from_config`): it's a
                # new submodule (not a structural replacement like a wrapped embedding would be), so
                # it needs to exist before optimizer.build() collects trainable parameters below, and
                # multi-GPU FSDP2 sharding of a late-attached module is unsupported, hence the guard.
                if self.dist_env.world_size > 1:
                    raise NotImplementedError("gated_mtp's sampler does not support multi-GPU yet (world_size > 1).")
                with ScopedRNG(seed=self.cfg.get("seed", 42), ranked=False):
                    parameter = next(model.parameters())
                    model.gated_mtp_sampler = self.cfg.gated_mtp.build_sampler(
                        hidden_size=model.config.hidden_size, device=parameter.device, dtype=parameter.dtype
                    )
        optimizer = self.cfg.optimizer.build(model, device_mesh=self.device_mesh, is_peft=self.peft_config is not None)
        allow_megatron_fsdp_sharding = getattr(self.cfg.optimizer, "supports_megatron_fsdp_sharding", True)
        self.optimizer = shard_optimizers_for_megatron_fsdp(
            model, optimizer, self.distributed_config, allow=allow_megatron_fsdp_sharding
        )

        if isinstance(model, AutoPipeline):
            self.model_parts = model.parts
            self.pp = model
            if self.enable_nvtx:
                import nemo_automodel.autonvtx as autonvtx

                # Patch each pipeline stage with NVTX profiling
                for i, part in enumerate(self.model_parts):
                    autonvtx.patch(part, name=f"PipelineStage_{i}")
        else:
            if self.enable_nvtx:
                import nemo_automodel.autonvtx as autonvtx

                # Patch model with NVTX profiling
                autonvtx.patch(model, name=model.__class__.__name__)
            self.model_parts = [model]
            self.pp = None

        from nemo_automodel.components.moe.mok_experts import enable_mok_mxfp8_optimizer_step_cache
        from nemo_automodel.components.optim.nvfp4_resident_adam import enable_nvfp4_fused_adam_step

        enable_mok_mxfp8_optimizer_step_cache(self.model_parts, self.optimizer)
        enable_nvfp4_fused_adam_step(self.model_parts, self.optimizer)

        # Loss-function capability check
        self.loss_fn = _maybe_downgrade_loss_fn(self.loss_fn, self.model_parts[0], self.pp is not None)

        # Extract the TE quantization config (te_fp8 or te_nvfp4) from model backend (set after model construction)
        self.te_quantization = (
            self.model_parts[0].backend.te_quantization if hasattr(self.model_parts[0], "backend") else None
        )
        if self.te_quantization is not None:
            # Modules named in its exclude_fqns (lm_head by default) run outside the TE autocast.
            for part in self.model_parts:
                self.te_quantization.exclude_modules(part)

        if self.pp_enabled:
            self._configure_pipeline_loss_fn()

        self.gated_mtp = None
        if self.cfg.gated_mtp is not None:
            self.gated_mtp = self.cfg.gated_mtp.build()
            is_neat_packed = (
                isinstance(dataloader_config.packing, NeatPackingConfig) and dataloader_config.output_format != "thd"
            )
            self._validate_gated_mtp(is_packed=dataloader_config.is_packed, is_neat_packed=is_neat_packed)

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
                ep_mesh=(
                    self.moe_mesh["ep"]
                    if self.moe_mesh is not None and "ep" in (self.moe_mesh.mesh_dim_names or ())
                    else None
                ),
                stages=(self.pp.info.stages if self.pp is not None else None),
            )

        _packed_seq_size = packed_input_length
        if self.mesh_context.cp_size > 1 and _packed_seq_size > 0:
            _m = self.model_parts[0]
            if hasattr(_m, "supports") and not _m.supports_cp_with_sequence_packing:
                raise ValueError(
                    f"Context parallelism (cp_size={self.mesh_context.cp_size}) with packed sequences "
                    f"is not supported for {type(_m).__name__}.\n"
                    f"Either disable sequence packing:\n"
                    f"  packed_sequence:\n"
                    f"    packed_sequence_size: 0\n"
                    f"or switch to the TE attention backend -- MoE models only:\n"
                    f"  model:\n"
                    f"    backend:\n"
                    f"      attn: te"
                )

        # Tokenizer + model-derived values are runtime concerns: build them here and pass them to
        # each DataloaderConfig.build(); the configs themselves are resolved at the RecipeConfig boundary.
        _, self.tokenizer = _build_tokenizer(self.cfg.model, self.cfg.dataset)
        # Every loader receives model return requests; only packed batched input
        # configures mask/Flash/gather adapters. THD owns its length-based route.
        packing_contract = self._packing_contract
        if dataloader_config.output_format == "thd":
            validate_thd_packing_support(self.model_parts)
        elif dataloader_config.is_packed:
            configure_packing_for_models(self.model_parts)

        def materialize_loader(config: DataloaderConfig, *, is_training: bool = True):
            process_group = getattr(self.mesh_context, "process_group", None)
            build_context = (
                nullcontext() if config.dataset_builds_on_all_ranks else FirstRankPerNode(group=process_group)
            )
            return config.build(
                tokenizer=self.tokenizer,
                dataset_build_context=build_context,
                dp_rank=self._get_dp_rank(),
                dp_world_size=self._get_dp_group_size(),
                pp_enabled=self.pp_enabled,
                supports_seq_lens=_supports_seq_lens(self.model_parts[0]),
                # Models and backends that own their CP dispatch do not need
                # TE's per-document ``2 * cp_size`` packing alignment.
                cp_size=self.mesh_context.cp_size,
                packing_cp_size=(
                    1
                    if (
                        getattr(self.model_parts[0], "_owns_cp_attention", False)
                        or (self.magi.enabled and self.magi.custom)
                    )
                    else self.cfg.get("distributed.cp_size", 1)
                ),
                packing_contract=packing_contract,
                ignore_index=_get_loss_ignore_index(self.loss_fn),
                training_schedule=DatasetBuildSchedule(
                    local_batch_size=self.cfg.get("step_scheduler.local_batch_size", 1),
                    global_batch_size=self.cfg.step_scheduler.global_batch_size,
                    max_steps=self.cfg.get("step_scheduler.max_steps", None),
                    val_check_interval=self.cfg.get("step_scheduler.val_every_steps", None),
                ),
                domain_mixture=self.cfg.get("domain_mixture", None),
                is_training=is_training,
                local_gpus=torch.cuda.device_count(),
            )

        self.dataloader = materialize_loader(dataloader_config)
        packing = dataloader_config.packing
        self.pack_size = packing.packed_sequence_size if packing is not None else None
        self.val_dataloaders = {
            name: materialize_loader(
                dl_config
                if _should_pack_validation(self.cfg.dataloader, dl_config, self.model_parts[0])
                else replace(dl_config, packing=None),
                is_training=False,
            )
            for name, dl_config in self.cfg.validation_dataloaders.items()
        }
        if self.domain_mixture is not None and self.val_dataloaders:
            if WEIGHTED_AGGREGATE_NAME in self.val_dataloaders:
                raise ValueError("validation_dataset_weighted is reserved for the domain_mixture aggregate")
            missing_validation_domains = [
                name for name in self.domain_mixture.names if name not in self.val_dataloaders
            ]
            if missing_validation_domains:
                raise ValueError(
                    "domain_mixture requires one named validation_dataset_<domain> block per domain; "
                    f"missing {missing_validation_domains}"
                )
        # Optional tool-call accuracy evaluator for agent SFT runs.
        # Presence of the ``tool_call_eval`` block enables it; absence skips it.
        self.tool_call_evaluator = None
        tool_call_eval_cfg = self.cfg.get("tool_call_eval", None)
        if tool_call_eval_cfg is not None:
            self.tool_call_evaluator = tool_call_eval_cfg.instantiate()
            # Shard eval samples across DP ranks only when safe (DDP); never
            # override a ``sample_shard`` already set from YAML.
            if self.tool_call_evaluator.sample_shard is None:
                self.tool_call_evaluator.sample_shard = dp_eval_sample_shard(
                    self.distributed_config, self._get_dp_rank(), self._get_dp_group_size()
                )
        self._warned_tool_call_eval_skipped = False
        self.best_metric_key = self.cfg.get(
            "checkpoint.best_metric_key",
            WEIGHTED_AGGREGATE_NAME if self.domain_mixture is not None else "default",
        )
        # Scheduler — typed configs from RecipeConfig, built with runtime args here.
        self.step_scheduler = self.cfg.step_scheduler.build(
            self.dataloader,
            self._get_dp_group_size(),
            self.cfg.get("step_scheduler.local_batch_size", 1),
            process_group=getattr(self, "_training_process_group", None),
        )
        self._setup_garbage_collection(self.step_scheduler)

        # Build learning rate scheduler (None when no lr_scheduler section).
        self.lr_scheduler = (
            self.cfg.lr_scheduler.build(self.optimizer, self.step_scheduler)
            if self.cfg.lr_scheduler is not None
            else None
        )

        # Log model, parameter counts, norms, optimizer and scheduler
        self._log_model_and_optimizer_details(self.model_parts, self.optimizer, self.lr_scheduler)

        # Handle delayed fake-quant toggling for QAT if configured
        self._qat_disable_fn, self._qat_enable_fn, self._qat_enable_after = self._setup_qat(self.cfg, self.model_parts)

        # Enable MoE load balance tracking if configured
        moe_metrics_cfg = self.cfg.get("moe_metrics", None)
        if moe_metrics_cfg and moe_metrics_cfg.get("enabled", False):
            from nemo_automodel.components.moe.load_balance_metrics import enable_load_balance_tracking

            for mp in self.model_parts:
                enable_load_balance_tracking(mp)

        self.mfu_calculator = self._setup_mfu(self.model_parts[0], recipe_autocast_dtype=self._forward_autocast_dtype)

        # NEFTune: noisy embeddings for improved instruction fine-tuning
        neftune_cfg = self.cfg.get("neftune", None)
        self.neftune = None
        if neftune_cfg is not None:
            from nemo_automodel.components.training.neftune import NEFTune

            noise_alpha = neftune_cfg.get("noise_alpha", 5.0) if hasattr(neftune_cfg, "get") else neftune_cfg
            self.neftune = NEFTune(noise_alpha=float(noise_alpha))
            self.neftune.activate(self.model_parts[0])

        restore_from = self.cfg.get("checkpoint.restore_from", None)
        # Initialize JSONL loggers
        self.metric_logger_train = build_metric_logger(
            pathlib.Path(self.checkpointer.config.checkpoint_dir) / "training.jsonl"
        )
        validation_logger_names = list(self.val_dataloaders)
        if self.domain_mixture is not None and self.val_dataloaders:
            validation_logger_names.append(WEIGHTED_AGGREGATE_NAME)
        self.metric_logger_valid = {
            name: build_metric_logger(
                pathlib.Path(self.checkpointer.config.checkpoint_dir)
                / (f"validation_{name}.jsonl" if name != "default" else "validation.jsonl")
            )
            for name in validation_logger_names
        }

        # Optionally resume
        self.load_checkpoint(restore_from)

        # Match TorchTitan's pass gate: only construct CUDA-graph state when
        # the model backend explicitly enables at least one graph scope.
        self.partial_cuda_graph_manager = _build_partial_cuda_graph_manager(
            self.model_parts,
            activation_checkpointing=bool(self.activation_checkpointing),
            pipeline_parallel=bool(self.pp_enabled),
        )
        if self.partial_cuda_graph_manager is not None:
            self._partial_cuda_graph_capture_pending = True
        torch.cuda.empty_cache()

        # `benchmark: true` (or --benchmark) runs this recipe as its performance benchmark, which ends with a
        # summary of the steps after ci.perf_testing.warmup_steps.
        if self.cfg.benchmark_summary is not None:
            self._benchmark_summary = self.cfg.benchmark_summary.build()

        # Log step scheduler details
        self._log_step_scheduler_details(self.step_scheduler)

    def _collect_moe_load_balance(self):
        """Collect MoE load balance metrics with DP all-reduce.

        Must be called on ALL ranks (the all-reduce is collective).
        Stores the result in ``self._moe_layer_loads`` for rank-0 logging.
        """
        moe_metrics_cfg = self.cfg.get("moe_metrics", None)
        if not (moe_metrics_cfg and moe_metrics_cfg.get("enabled", False)):
            self._moe_layer_loads = None
            return

        from nemo_automodel.components.moe.load_balance_metrics import collect_expert_loads

        dp_group = self._get_dp_group(include_cp=True)
        all_loads: dict = {}
        for mp in self.model_parts:
            all_loads.update(collect_expert_loads(mp, dp_group=dp_group))
        self._moe_layer_loads = all_loads if all_loads else None

    def _log_moe_metrics(self, step: int, wandb_log_fn) -> None:
        """Log MoE load balance metrics to wandb.

        Call after :meth:`_collect_moe_load_balance`.  Only logs when
        ``_moe_layer_loads`` is populated and a wandb log function is provided.

        Args:
            step: Current training/benchmark step for wandb x-axis.
            wandb_log_fn: Callable like ``wandb.log`` or ``wandb_run.log``.
        """
        if not getattr(self, "_moe_layer_loads", None):
            return

        from nemo_automodel.components.moe.load_balance_metrics import (
            compute_brief_metrics,
            compute_detailed_metrics,
        )

        moe_metrics_cfg = self.cfg.get("moe_metrics", None)
        mode = moe_metrics_cfg.get("mode", "brief") if moe_metrics_cfg else "brief"
        top_k = moe_metrics_cfg.get("top_k_experts", 0) if moe_metrics_cfg else 0
        if mode == "detailed":
            detailed_every = moe_metrics_cfg.get("detailed_every_steps", None) if moe_metrics_cfg else None
            if detailed_every is None or step % detailed_every == 0:
                wandb_log_fn(compute_detailed_metrics(self._moe_layer_loads, top_k=top_k), step=step)
            else:
                wandb_log_fn(compute_brief_metrics(self._moe_layer_loads, top_k=top_k), step=step)
        else:
            wandb_log_fn(compute_brief_metrics(self._moe_layer_loads, top_k=top_k), step=step)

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

    def _setup_qat(self, cfg, model_parts: list[nn.Module]):
        if not cfg.get("qat.enabled", False):
            return None, None, None
        from nemo_automodel.components.quantization.qat import (
            get_disable_fake_quant_fn,
            get_enable_fake_quant_fn,
        )

        qat_cfg = cfg.qat
        _qat_enable_after = qat_cfg.get("fake_quant_after_n_steps", 0)
        # Collect mode from any model part that has it
        qat_mode = getattr(model_parts[0], "_qat_mode", None)

        if qat_mode is None:
            return None, None, None

        _qat_disable_fn = get_disable_fake_quant_fn(qat_mode)
        _qat_enable_fn = get_enable_fake_quant_fn(qat_mode)
        if _qat_disable_fn is not None and _qat_enable_after is not None:
            try:
                # start with fake-quant disabled, will enable later
                for part in model_parts:
                    _qat_disable_fn(part)
                logger.info("QAT fake-quant disabled initially; will enable after %s steps", _qat_enable_after)
            except Exception as e:
                logger.warning("Failed to disable fake-quant at setup: %s", e)
        return _qat_disable_fn, _qat_enable_fn, _qat_enable_after

    def _enable_qat_if_delayed(self, step: int):
        if getattr(self, "_qat_enable_after", None) is None:
            return
        if step < self._qat_enable_after or self._qat_enable_fn is None:
            return
        try:
            for mp in self.model_parts:
                self._qat_enable_fn(mp)
            logger.info("Enabled QAT fake-quant after step %s", step)
            # Enable one
            self._qat_enable_after = None
        except Exception as e:
            logger.warning("Failed to enable fake-quant: %s", e)

    # ------------------ main loop ------------------
    def _run_validation_loaders(self, *, step: int | None = None) -> dict[str, float]:
        """Validate all configured sources and restore training mode.

        Args:
            step: Completed optimizer-step index for terminal validation. Omit
                during ordinary in-loop validation.

        Returns:
            Validation losses used by checkpoint selection.
        """
        val_losses = {}
        total_validation_tokens = 0
        for val_name, val_dataloader in self.val_dataloaders.items():
            val_log_data = self._run_validation_epoch(val_dataloader)
            if step is not None:
                val_log_data.step = step
            val_losses[val_name] = val_log_data.metrics["val_loss"]
            total_validation_tokens += val_log_data.metrics["num_label_tokens"]
            self.log_val_metrics(val_name, val_log_data, self.metric_logger_valid[val_name])
        if self.domain_mixture is not None and val_losses:
            weighted_loss = self.domain_mixture.weighted_validation_loss(val_losses)
            val_losses[WEIGHTED_AGGREGATE_NAME] = weighted_loss
            weighted_log_data = MetricsSample(
                step=self.step_scheduler.step if step is None else step,
                epoch=self.step_scheduler.epoch,
                metrics={
                    "val_loss": weighted_loss,
                    "lr": self.optimizer[0].param_groups[0]["lr"],
                    "num_label_tokens": total_validation_tokens,
                    "mem": torch.cuda.max_memory_allocated() / 1024**3,
                },
            )
            self.log_val_metrics(
                WEIGHTED_AGGREGATE_NAME,
                weighted_log_data,
                self.metric_logger_valid[WEIGHTED_AGGREGATE_NAME],
            )
        for mp in self.model_parts:
            mp.train()
        return val_losses

    def run_train_validation_loop(self):
        """Run the training loop over all epochs and batches.

        For each batch, perform a forward pass, compute loss, backpropagate,
        and update model parameters when necessary. Also prints loss every gradient step.
        """
        for mp in self.model_parts:
            mp.train()
        self.timestamp = time.perf_counter()

        pbar = self._make_progress_bar()
        train_log_data = None
        last_validation_step = None
        try:
            for epoch in self.step_scheduler.epochs:
                self.step_scheduler.set_epoch(epoch)
                # The step scheduler yields a list of batches with the following properties:
                # 1. len(batches) == grad_acc_steps
                # 2. len(batches[0]) == batch_size
                for batches in self.step_scheduler:
                    # If QAT delayed fake-quant is configured, enable after threshold
                    self._enable_qat_if_delayed(self.step_scheduler.step)
                    train_log_data = self._run_train_optim_step(batches, self.max_grad_norm)
                    if self._benchmark_summary is not None:
                        step_metrics = train_log_data.metrics
                        self._benchmark_summary.record(
                            train_log_data.step,
                            step_metrics["num_tokens_per_step"],
                            step_metrics["tps"],
                            step_metrics["mfu"],
                        )
                    # Capture outside the microbatch loop and only after the
                    # eager optimizer step has completed. This leaves no
                    # pending checkpoint recomputation or GA backward work.
                    if self.partial_cuda_graph_manager is not None and self._partial_cuda_graph_capture_pending:
                        self.partial_cuda_graph_manager.capture()
                        self._partial_cuda_graph_capture_pending = False
                    # Collect MoE load balance metrics (all ranks participate in all-reduce)
                    self._collect_moe_load_balance()
                    # log
                    self.log_train_metrics(train_log_data)
                    self._update_progress_bar(pbar, train_log_data.metrics)

                    # Run validation every val_every_steps
                    val_losses = {}
                    if self.step_scheduler.is_val_step:
                        val_losses = self._run_validation_loaders()
                        last_validation_step = self.step_scheduler.step

                    # Save the checkpoint every ckpt_every_steps
                    if self.step_scheduler.is_ckpt_step:
                        self.save_checkpoint(
                            epoch,
                            self.step_scheduler.step,
                            train_log_data.metrics["loss"],
                            val_losses,
                            best_metric_key=self.best_metric_key,
                        )
                    self._maybe_collect_garbage()
            if self.step_scheduler.stream_exhausted and train_log_data is not None:
                completed_step = self.step_scheduler.step - 1
                if last_validation_step != completed_step:
                    val_losses = self._run_validation_loaders(step=completed_step)
                # The closed-pass frontier has a distinct epoch from an in-loop save.
                # Keep terminal loader state, final export and validation metrics.
                self.save_checkpoint(
                    self.step_scheduler.epoch,
                    completed_step,
                    train_log_data.metrics["loss"],
                    val_losses,
                    best_metric_key=self.best_metric_key,
                )
        finally:
            close_dataloader(self.dataloader)
            for loader in self.val_dataloaders.values():
                close_dataloader(loader)
            if pbar is not None:
                pbar.close()
        # Close JSONL loggers after training loop completes
        self.metric_logger_train.close()
        for v in self.metric_logger_valid.values():
            v.close()
        if self._benchmark_summary is not None and self.dist_env.is_main:
            self._benchmark_summary.report(self.dist_env.world_size)

        self._finalize_and_close_checkpointer()

        # Mark the MLflow run KILLED if training exited via SIGTERM.
        if self.step_scheduler.sigterm_flag:
            end_mlflow_active_run_as_killed()

        if self.partial_cuda_graph_manager is not None:
            self.partial_cuda_graph_manager.close()
            self.partial_cuda_graph_manager = None
        self._partial_cuda_graph_capture_pending = False

    # ------------------ helpers ------------------
    def _validate_gated_mtp(self, *, is_packed: bool, is_neat_packed: bool = False) -> None:
        """Reject setups that gated-LoRA MTP does not support.

        The base model must stay frozen with a plain LoRA adapter (else the next-token distribution changes and the
        drafts are no longer lossless), the attention backend must honor the gated-MTP mask, and the layout needs
        either unpacked or NEAT-packed batch-major sequences without context, tensor, or pipeline parallelism.

        Args:
            is_packed: Whether the dataloader packs sequences.
            is_neat_packed: Whether packing uses batch-major NEAT packing (document IDs + reset positions).
        """
        model = self.model_parts[0]
        if self.peft_config is None or self.peft_config.use_dora:
            raise ValueError("gated_mtp trains a token-gated LoRA adapter; add a `peft:` LoRA config without DoRA.")
        if model.supports.mtp_enabled:
            raise ValueError("gated_mtp cannot be combined with the model's native MTP layers; disable them.")
        if self.pp_enabled or self.mesh_context.cp_size > 1 or self.mesh_context.tp_size > 1:
            raise NotImplementedError("gated_mtp does not support pipeline, context, or tensor parallelism yet.")
        if is_packed and not is_neat_packed:
            raise NotImplementedError(
                "gated_mtp only supports batch-major NEAT packing: set packing_strategy: neat and leave "
                "output_format unset, not thd."
            )
        if self.gated_mtp.objective == "ce_lcm":
            if self.cfg.mtp.distillation_mode != "hard":
                raise ValueError("gated_mtp.objective='ce_lcm' uses CE and LCM; remove mtp.distillation_mode='soft'.")
            if not isinstance(self.loss_fn, MaskedCrossEntropy):
                raise ValueError("gated_mtp.objective='ce_lcm' currently requires MaskedCrossEntropy.")
            if self.domain_mixture is not None:
                raise NotImplementedError("gated_mtp.objective='ce_lcm' does not support domain-mixture loss weights.")
        config = getattr(model, "config", None)
        if getattr(config, "_attn_implementation", None) not in ("sdpa", "eager", "flex_attention"):
            raise ValueError("gated_mtp needs attn_implementation 'sdpa', 'eager', or 'flex_attention'.")
        vocab_size = getattr(config, "vocab_size", None)
        if vocab_size is not None and not all(0 <= i < vocab_size for i in self.gated_mtp.mask_token_ids):
            raise ValueError(f"gated_mtp.mask_token_ids must lie in the model vocabulary of size {vocab_size}.")
        has_sliding_window = any(getattr(m, "sliding_window", None) for m in model.modules()) or bool(
            getattr(config, "sliding_window", None)
        )
        if has_sliding_window:
            raise NotImplementedError(
                "gated_mtp does not support models with sliding-window attention layers yet: the gated-MTP mask "
                "is full causal, so a layer that is supplied an explicit mask stops applying its own window. This "
                "includes a model-config-owned window (e.g. Mistral), not only a per-layer one (e.g. Qwen3)."
            )
        lm_head = _get_lm_head_module(model)
        if isinstance(lm_head, LinearLoRA):
            raise NotImplementedError(
                "gated_mtp does not support a LoRA-adapted lm_head: the MTP loss projects each depth's hidden "
                "states through lm_head separately, which does not match the token gate's expanded shape."
            )

    def _gated_mtp_attention_mask(
        self,
        model: nn.Module,
        valid_mask: torch.Tensor,
        *,
        doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | torch.nn.attention.flex_attention.BlockMask:
        """Build the gated-MTP attention mask for the model's attention backend.

        Args:
            model: The model the mask is passed to.
            valid_mask: Padding-validity mask over the clean copy, Tensor of shape [batch, sequence].
            doc_ids: Optional NEAT-packed document IDs over the clean copy, Tensor of shape [batch, sequence].

        Returns:
            A FlexAttention ``BlockMask`` for ``flex_attention``, else a dense additive Tensor of shape
            [batch, 1, sequence * (1 + depths), sequence * (1 + depths)] in the dtype attention runs in.
        """
        num_depths = self.gated_mtp.num_depths
        if model.config._attn_implementation == "flex_attention":
            return create_gated_mtp_block_mask(num_depths, valid_mask, doc_ids=doc_ids)
        # Build the additive mask in the dtype attention runs in (autocast, else the FSDP2 mixed-precision param
        # dtype, else the weights' dtype, e.g. bf16 weights under DDP): SDPA does not cast the mask for us.
        mp_policy = getattr(self.distributed_config, "mp_policy", None)
        mask_dtype = (
            getattr(self.distributed_config, "autocast_dtype", None)
            or getattr(mp_policy, "param_dtype", None)
            or model.get_input_embeddings().weight.dtype
        )
        return create_gated_mtp_sdpa_mask(num_depths, valid_mask, dtype=mask_dtype, doc_ids=doc_ids)

    def _gated_mtp_sampler_logits(
        self, model: nn.Module, out, mtp_per_depth_h: list[torch.Tensor]
    ) -> list[torch.Tensor] | None:
        """Project each gated-MTP depth's hidden state through the sampler, if attached.

        Sequential chaining, matching arXiv:2507.11851 Sec. 2.3 / Fig. 3 (box-2) exactly:
        "the sampler generates y_{n+1+k} conditioned on both z_{n+k+1} and the previously
        sampled token y_{n+k}". Depth 1 has no preceding sampler step, so its "previous
        token" is the ordinary NTP prediction from the frozen base model's own unembedding
        (box-2's left-most "Unembedding + Argmax"); every later depth chains off the
        PRECEDING depth's own just-computed argmax, not an independent reference. Because
        each depth's hidden state is already anchor-aligned (``mtp_per_depth_h[d][:, t]`` is
        anchor ``t``'s own depth-``d`` mask token), this needs no cross-position shifting.

        Shared by the soft-MTP training loss and the eval acceptance metric so both
        score the same sampler-refined logits the model would actually produce.

        Args:
            model: The wrapped model; supplies the shared ``lm_head``, input embeddings,
                and (if present) ``gated_mtp_sampler``.
            out: The clean-copy forward output; ``out.logits`` seeds depth 1's "previous
                token" with the frozen base model's own greedy NTP prediction.
            mtp_per_depth_h: Per-depth hidden-state tensors of shape ``[batch, sequence, hidden]``.

        Returns:
            Per-depth logit tensors if a sampler is attached, else ``None``.
        """
        sampler = getattr(model, "gated_mtp_sampler", None)
        if sampler is None:
            return None
        lm_head = _get_lm_head_module(model)
        if lm_head is None:
            raise ValueError("lm_head module not found in model")
        embed = model.get_input_embeddings()
        prev_ids = out.logits.argmax(dim=-1).detach()
        head_logits = []
        for h in mtp_per_depth_h:
            prev_emb = embed(prev_ids)
            logits = lm_head(sampler(h, prev_emb))
            head_logits.append(logits)
            prev_ids = logits.argmax(dim=-1).detach()
        return head_logits

    def _forward_backward_step(
        self,
        idx,
        batch,
        *,
        loss_buffer,
        num_label_tokens,
        num_batches,
        is_train: bool = True,
        num_samples: int | None = None,
        num_loops: int | None = None,
    ):
        """Run one local batch and accumulate its loss and optional gradients.

        Args:
            idx: Microbatch index in the accumulation window.
            batch: Input mapping with token IDs, labels, and effective packed
                document IDs of shape [batch, sequence]. NEAT attention metadata
                is batch-major; legacy THD inputs are flattened by the sharder.
                THD MTP requires physical boundaries in cu_seqlens_padded of
                shape [num_sequences + 1] or [1, num_sequences + 1], or
                _packed_seq_ids [batch, sequence] supplied by the native model
                sharder from physical seq_lens_padded [batch, num_sequences].
            loss_buffer: List receiving the detached scalar loss.
            num_label_tokens: Global supervised-token count for loss normalization.
            num_batches: Number of microbatches in the accumulation window.
            is_train: Whether to backpropagate the combined main and MTP loss.
            num_samples: Sample count across the accumulation window (packed documents
                count individually), for the ``ce_lcm`` objective's per-sample mean.
                Defaults to equal-sized microbatches.
            num_loops: The step's recurrent loop count for a looped LM (:meth:`_draw_num_loops`), passed to the
                forward; ``None`` passes none.
        """
        if self.pp_enabled and "_packed_seq_ids" in batch:
            # Flat Flash offsets span the whole local batch and cannot be split
            # into PP microbatches. Each model stage rebuilds them from its rows'
            # document IDs after splitting; keep THD-only metadata unchanged.
            batch = {
                key: value
                for key, value in batch.items()
                if key not in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
            }
        batch = move_batch_to_device(batch, self.dist_env.device)
        model = self.model_parts[0] if hasattr(self, "model_parts") else None
        ignore_index = _get_loss_ignore_index(getattr(self, "loss_fn", None))
        mtp_cp_enabled = not self.pp_enabled and self._get_cp_group_size() > 1 and model.supports.mtp_enabled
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
        neftune = getattr(self, "neftune", None)
        if neftune is not None:
            # THD sharding flattens input_ids to [tokens]; NEFTune scales its noise by the row length.
            neftune.row_length = batch["input_ids"].shape[-1]
        cp_sharder = ContextParallelSharder(
            model,
            self.device_mesh,
            batch,
            padding_token_id=self.tokenizer.pad_token_id if self.tokenizer else 0,
            num_chunks=self.pp.pp_batch_size // self.pp.pp_microbatch_size if self.pp_enabled else 1,
        )
        train_ctx, batch = cp_sharder.shard(batch)
        mtp_per_depth_targets = None
        if mtp_cp_inputs is not None:
            batch["mtp_per_depth_input_ids"] = tuple(
                cp_sharder.shard_token_tensor(ids, seq_dim=1, fill=0) for ids in mtp_cp_inputs.input_ids
            )
            batch["mtp_per_depth_position_ids"] = tuple(
                cp_sharder.shard_token_tensor(ids, seq_dim=1, fill=0) for ids in mtp_cp_inputs.position_ids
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
        dataset_ids = batch.pop("dataset_id", None)
        loss_weights = None
        if is_train and self.domain_mixture is not None:
            if self.pp_enabled:
                raise ValueError("domain_mixture does not currently support pipeline parallelism")
            if self._get_cp_group_size() > 1:
                raise ValueError("domain_mixture does not currently support context parallelism")
            if dataset_ids is None:
                raise ValueError(
                    "domain_mixture requires each training batch to contain dataset_id; "
                    "use a blended dataset that emits one ID per sample"
                )
            # _run_train_optim_step already bounds-checked every microbatch in this
            # step, so skip the two blocking device syncs here: they sit before the
            # forward is enqueued and would cancel the batch's non_blocking prefetch
            # once per microbatch.
            loss_weights = self.domain_mixture.loss_weights(dataset_ids, labels, validate_range=False)
        te_ctx = self.te_quantization.maybe_te_autocast() if self.te_quantization is not None else nullcontext()

        if self.pp_enabled:
            with train_ctx(), te_ctx:
                losses = [] if self.pp.info.has_last_stage else None
                if self.pp.info.has_last_stage:
                    masked_labels = labels.clone()
                    targets = masked_labels
                else:
                    targets = None

                input_ids = batch.pop("input_ids")

                # Update PP stage shapes for the current batch's seq_len (skipped when the length is
                # unchanged) and prepare model-owned runtimes such as the HybridEP buffer.
                self.pp.update_seq_len(input_ids.shape[1])

                # Filter out None values and empty dicts from batch to avoid PP chunking errors
                batch_filtered = {
                    k: v for k, v in batch.items() if v is not None and not (isinstance(v, dict) and len(v) == 0)
                }
                # Hand physical THD boundaries to the PP loss to mask cross-sequence targets —
                # the fallback when the model emits no per-microbatch seq_idx tail (which the loss
                # prefers). One cu_seqlens encodes a single shared layout, so it is only correct at
                # one pack/microbatch per step; batch-major NEAT metadata instead travels with each
                # microbatch and its model-provided seq_idx tail.
                cu_seqlens = (
                    None if "packed_token_indices" in batch_filtered else batch_filtered.get("cu_seqlens_padded")
                )
                if isinstance(cu_seqlens, torch.Tensor) and cu_seqlens.dim() == 2:
                    cu_seqlens = cu_seqlens.squeeze(0)  # [1, T] -> [T]
                if isinstance(cu_seqlens, torch.Tensor) and cu_seqlens.dim() == 1:
                    cu_seqlens = cu_seqlens[cu_seqlens != -1000]
                pp_loss_fn = getattr(self.pp.info.schedule, "_loss_fn", None) if self.pp.info.has_last_stage else None
                if isinstance(pp_loss_fn, PipelineCausalLMLoss):
                    pp_loss_fn.cu_seqlens = cu_seqlens
                    pp_loss_fn.is_packed = mtp_is_packed or mtp_seq_idx is not None
                if is_train:
                    # Use step for training (forward + backward)
                    if self.pp.info.has_first_stage:
                        self.pp.info.schedule.step(input_ids, target=targets, losses=losses, **batch_filtered)
                    else:
                        self.pp.info.schedule.step(target=targets, losses=losses, **batch_filtered)
                else:
                    # Use eval for validation (forward only, no backward)
                    if self.pp.info.has_first_stage:
                        self.pp.info.schedule.eval(input_ids, target=targets, losses=losses, **batch_filtered)
                    else:
                        self.pp.info.schedule.eval(target=targets, losses=losses, **batch_filtered)

            if self.pp.info.has_last_stage:
                local_loss = torch.sum(torch.stack(losses))
            else:
                # Filled on the device: torch.tensor(0.0, device=...) copies a host scalar and synchronizes the
                # stream, so the host would wait here for the whole backward of the step.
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
            gated_mtp_ctx = nullcontext()
            clean_input_ids = None
            if self.gated_mtp is not None:
                # Append the mask tokens and gate the LoRA adapter on for them only. The gate stays installed
                # through backward so that activation-checkpoint recomputation sees it too.
                if mtp_seq_idx is not None:
                    # NEAT packing provides 2D document IDs (0 = padding); derive validity from them directly.
                    valid_mask = mtp_seq_idx != 0
                else:
                    valid_mask = batch.get("attention_mask")
                    if valid_mask is None:
                        valid_mask = torch.ones_like(batch["input_ids"])
                clean_input_ids = batch["input_ids"]
                gated_mtp_inputs = self.gated_mtp.prepare_inputs(clean_input_ids, batch.get("position_ids"))
                batch["input_ids"] = gated_mtp_inputs.input_ids
                batch["position_ids"] = gated_mtp_inputs.position_ids
                batch["attention_mask"] = self._gated_mtp_attention_mask(model, valid_mask, doc_ids=mtp_seq_idx)
                gated_mtp_ctx = lora_token_gate(model, gated_mtp_inputs.lora_gate)
            with train_ctx(), sync_ctx, te_ctx, gated_mtp_ctx:
                batch = filter_forward_kwargs(model, batch)
                if num_loops is not None:  # only looped LMs (LoopScheduled) take num_loops
                    batch["num_loops"] = num_loops
                if isinstance(self.loss_fn, LinearCrossEntropy):
                    # use num_logits_to_keep to avoid full logits matrix in memory
                    out = model(**{**batch, "logits_to_keep": 1, "output_hidden_states": True})
                    if "hidden_states" not in out:
                        raise ValueError(
                            f"{type(self.loss_fn).__name__} requires the model to output hidden states. Set `model.output_hidden_states=True` in the config."
                        )
                elif self.gated_mtp is not None:
                    out = model(**batch, output_hidden_states=True)
                else:
                    out = model(**batch)
                if self.gated_mtp is not None:
                    # Split into the clean copy (the base model) and the MTP depths (the mask tokens).
                    out = self.gated_mtp.split_output(getattr(out, "logits", None), get_final_hidden_states(out))
                    if is_train and self.gated_mtp.objective == "ce_lcm":
                        lm_head = _get_lm_head_module(model)
                        if lm_head is None:
                            raise ValueError("lm_head module not found in model")
                        sampler_logits = self._gated_mtp_sampler_logits(model, out, out.mtp_per_depth_h)
                        if sampler_logits is None:
                            raise ValueError("gated_mtp.objective='ce_lcm' requires a gated_mtp_sampler")
                        clean_sampler_logits = lm_head(
                            model.gated_mtp_sampler(out.hidden_states, model.get_input_embeddings()(clean_input_ids))
                        )
                        per_row_loss = self.gated_mtp.paper_loss(
                            out,
                            sampler_logits=[clean_sampler_logits, *sampler_logits],
                            lm_head=lm_head,
                            labels=labels,
                            ignore_index=ignore_index,
                            doc_ids=mtp_seq_idx,
                        )
                        if num_samples is None:
                            num_samples = self.gated_mtp.count_samples(labels, mtp_seq_idx) * num_batches
                        local_loss = per_row_loss.sum() / num_samples
                        loss_buffer.append(local_loss.detach())
                        local_loss.backward()
                        return

                # Gather the LM head once and share it across the main loss and
                # all MTP depths (linear CE path) to avoid redundant
                # full_tensor() gathers that accumulate on-device and OOM.
                loss_distributed_kwargs = {}
                shared_lm_weight = None
                if isinstance(self.loss_fn, LinearCrossEntropy):
                    grad_reduce_group = self._get_dp_group(include_cp=True) if is_train else None
                    shared_lm_weight = prepare_lm_weight(
                        self.loss_fn,
                        model,
                        grad_reduce_group=grad_reduce_group,
                    )
                    loss_distributed_kwargs["grad_reduce_group"] = grad_reduce_group
                    if isinstance(self.loss_fn, ChunkedCrossEntropy):
                        loss_distributed_kwargs["logits_dtype"] = out.logits.dtype
                # Only forward the domain-mixture weights when configured, so
                # loss paths that predate them keep their original signature.
                if loss_weights is not None:
                    loss_distributed_kwargs["loss_weights"] = loss_weights
                mtp_per_depth_h = getattr(out, "mtp_per_depth_h", None)
                mtp_per_depth_logits = getattr(out, "mtp_per_depth_logits", None)
                logits_for_loss = getattr(out, "logits", out)
                hidden_states_for_loss = get_final_hidden_states(out)
                if (
                    is_train
                    and (mtp_per_depth_h is not None or mtp_per_depth_logits is not None)
                    and getattr(self.cfg.mtp, "distillation_mode", "hard") == "soft"
                ):
                    # Experimental soft-MTP KL-recovery (apply_mtp_kl_recovery): must run BEFORE
                    # the main loss below, on the SAME representation (hidden states for the
                    # LinearCrossEntropy path, logits otherwise) that calculate_loss consumes.
                    # Batch-major NEAT packing is supported via seq_idx=mtp_seq_idx; flat THD
                    # packing and context-parallel MTP targets are still rejected.
                    if mtp_per_depth_targets is not None or (mtp_is_packed and mtp_seq_idx is None):
                        raise NotImplementedError(
                            "mtp.distillation_mode='soft' does not yet support THD packed sequences "
                            "or context-parallel MTP targets"
                        )
                    soft_scaling_factor = (
                        self.cfg.mtp.scaling_factor
                        if self.cfg.mtp.scaling_factor is not None
                        else out.mtp_loss_scaling_factor
                    )
                    if isinstance(self.loss_fn, LinearCrossEntropy):
                        if mtp_per_depth_logits is not None:
                            raise ValueError(f"MTP logits are incompatible with {type(self.loss_fn).__name__}")
                        hidden_states_for_loss = apply_mtp_kl_recovery(
                            hidden_states_for_loss,
                            mtp_per_depth_h,
                            scaling_factor=soft_scaling_factor,
                            seq_idx=mtp_seq_idx,
                        )
                    else:
                        if mtp_per_depth_logits is not None:
                            head_logits = mtp_per_depth_logits
                        else:
                            sampler_logits = self._gated_mtp_sampler_logits(model, out, mtp_per_depth_h)
                            if self.gated_mtp is not None and sampler_logits is not None:
                                head_logits = sampler_logits
                                # calculate_mtp_loss (below) recomputes its own hard-CE logits from
                                # mtp_per_depth_h when given raw hidden states; the straight-through
                                # cancellation this KL-recovery trick depends on requires that term to
                                # use these SAME sampler-refined logits, not the un-sampled ones.
                                mtp_per_depth_logits = head_logits
                                mtp_per_depth_h = None
                            else:
                                lm_head = _get_lm_head_module(model)
                                if lm_head is None:
                                    raise ValueError("lm_head module not found in model")
                                head_logits = [lm_head(h) for h in mtp_per_depth_h]
                        logits_for_loss = apply_mtp_kl_recovery(
                            logits_for_loss,
                            head_logits,
                            scaling_factor=soft_scaling_factor,
                            seq_idx=mtp_seq_idx,
                        )
                        del head_logits
                if not is_train and (mtp_per_depth_h is not None or mtp_per_depth_logits is not None):
                    # TE parallel CE can overwrite logits in forward. Score the verifier before calculate_loss.
                    verifier_logits = getattr(out, "logits", None)
                    if (
                        mtp_per_depth_targets is None  # CP-sharded verifier targets not supported yet
                        and isinstance(verifier_logits, torch.Tensor)
                        # Full-sequence logits, not a LinearCrossEntropy logits_to_keep=1 slice.
                        and verifier_logits.dim() >= 2
                        and verifier_logits.shape[-2] == labels.shape[-1]
                    ):
                        eval_per_depth_h, eval_per_depth_logits = mtp_per_depth_h, mtp_per_depth_logits
                        if eval_per_depth_logits is None and eval_per_depth_h is not None:
                            sampler_logits = self._gated_mtp_sampler_logits(model, out, eval_per_depth_h)
                            if self.gated_mtp is not None and sampler_logits is not None:
                                eval_per_depth_logits, eval_per_depth_h = sampler_logits, None
                        self._mtp_accept_metrics.append(
                            compute_mtp_prefix_hits(
                                model,
                                mtp_per_depth_h=eval_per_depth_h,
                                mtp_per_depth_logits=eval_per_depth_logits,
                                verifier_logits=verifier_logits,
                                labels=labels,
                                ignore_index=ignore_index,
                                seq_idx=mtp_seq_idx,
                                cu_seqlens=mtp_cu_seqlens,
                                anchor_mask=(labels != ignore_index) & (labels != -100)
                                if self.gated_mtp is not None and self.gated_mtp.objective == "ce_lcm"
                                else None,
                            )
                        )
                    # Drop the alias explicitly: unlike `out`, it isn't in the del
                    # list below, so it would otherwise keep full-vocab logits
                    # alive past this point.
                    del verifier_logits
                local_loss = calculate_loss(
                    self.loss_fn,
                    logits=logits_for_loss,
                    labels=labels,
                    model=model,
                    hidden_states=hidden_states_for_loss,
                    lm_weight=shared_lm_weight,
                    num_label_tokens=num_label_tokens,
                    **loss_distributed_kwargs,
                )
                if is_train and (mtp_per_depth_h is not None or mtp_per_depth_logits is not None):
                    if mtp_per_depth_targets is not None or mtp_seq_idx is not None:
                        # CP targets or NEAT document IDs already define the boundaries.
                        mtp_cu_seqlens = None
                    elif mtp_is_packed and mtp_cu_seqlens is None:
                        raise ValueError(
                            "Packed MTP requires cu_seqlens_padded with physical token boundaries, "
                            "including padding; cu_seqlens alone is insufficient."
                        )
                    mtp_cfg = self.cfg.mtp
                    if self._get_cp_group_size() > 1 and mtp_per_depth_targets is None:
                        raise NotImplementedError(
                            f"{type(model).__name__} produced MTP outputs under context parallelism "
                            "without globally prepared targets"
                        )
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
                        # MTP shifts index physical token slots, including internal THD padding.
                        cu_seqlens=mtp_cu_seqlens,
                        lm_weight=shared_lm_weight,
                        **loss_distributed_kwargs,
                    )
                # Autograd retains tensors needed by the losses. Release the
                # output container and auxiliary aliases before backward so
                # unused full-vocabulary logits do not overlap its allocations.
                # logits_for_loss/hidden_states_for_loss are extra aliases (same
                # convention as verifier_logits above) introduced by the soft-MTP
                # KL-recovery patch above; not in `out`'s own del, so drop them too.
                del out, mtp_per_depth_h, mtp_per_depth_logits, logits_for_loss, hidden_states_for_loss
                loss_buffer.append(local_loss.clone().detach())
                if is_train:
                    (local_loss * self._get_dp_group_size(include_cp=True)).backward()

    def _broadcast_from_last_pp_stage(self, tensor: torch.Tensor) -> torch.Tensor:
        """Broadcast a PP last-stage scalar to the other ranks in its pipeline group."""
        pp_group = self.device_mesh["pp"].get_group()
        pp_src_rank = torch.distributed.get_global_rank(pp_group, torch.distributed.get_world_size(pp_group) - 1)
        torch.distributed.broadcast(tensor, src=pp_src_rank, group=pp_group)
        return tensor

    def _get_dp_process_group(self, include_cp: bool = True):
        """Process group over which ranks hold the same parameters (dp, plus cp when enabled).

        Unlike ``_get_dp_group`` this returns the group even when its size is 1, so callers never
        fall back to the default (world) group. Returns ``None`` only without a device mesh.
        """
        device_mesh = getattr(self, "device_mesh", None)
        if not device_mesh:
            return None
        dp_mesh = get_flat_mesh(device_mesh, "dp")
        if include_cp and device_mesh["cp"].size() > 1:
            dp_mesh = get_flat_mesh(device_mesh, "dp_cp")
        return dp_mesh.get_group()

    def _build_osft_config(self) -> OSFTConfig | None:
        """Instantiate the ``osft:`` section, or return ``None`` when the config has none.

        Raises:
            ValueError: If this recipe's optimizer step does not run the OSFT projections (``supports_osft``).
        """
        if self.cfg.get("osft", None) is None:
            return None
        if not self.supports_osft:
            raise ValueError(
                f"{type(self).__name__} does not run the OSFT projections in its optimizer step, so it cannot "
                "train with an `osft:` section; remove the section or use TrainFinetuneRecipeForNextTokenPrediction"
            )
        return self.cfg.osft.instantiate()

    def _run_train_optim_step(self, batches, max_grad_norm: float | None = None):
        """Execute a single training step.

        Args:
            batches: Microbatches of training data. Each holds ``labels``, a tensor of shape [batch, sequence]
                right-padded with -100; with sequence packing each row is one pack.
            max_grad_norm: Gradient clipping norm. Optional, if None will not clip gradients.
        """

        ignore_index = _get_loss_ignore_index(getattr(self, "loss_fn", None))
        # All three counts are needed as Python integers. Reduce and read them in one
        # transfer so the later counts do not add more collectives and device syncs.
        # The second count is the number of tokens in the batch, excluding any tail padding,
        # and the third is the number of packs (one per row) when packing.
        token_counts = torch.tensor(
            [
                sum(_count_label_tokens(batch["labels"], ignore_index) for batch in batches),
                sum(batch["labels"].numel() - count_tail_padding(batch["labels"]) for batch in batches),
                sum(batch["labels"].shape[0] for batch in batches) if self.pack_size else 0,
            ],
            dtype=torch.long,
        )
        num_label_tokens, num_tokens_in_batch, num_packs = self._dp_allreduce(token_counts).tolist()

        domain_label_counts = None
        if self.domain_mixture is not None:
            # This runs between two data-parallel collectives, so a rank-local
            # raise would leave every peer blocked in all_reduce until the NCCL
            # watchdog fires. Collect the failure instead and all-reduce a flag so
            # all ranks abort together, on the same step, with a real traceback.
            # This also validates every microbatch up front, letting the
            # per-microbatch weighting skip its bounds-check syncs.
            ignore_index = getattr(self.loss_fn, "ignore_index", -100)
            domain_label_counts = torch.zeros(len(self.domain_mixture.names), dtype=torch.long)
            local_error = ""
            try:
                for batch in batches:
                    dataset_ids = batch.get("dataset_id")
                    if dataset_ids is None:
                        raise ValueError(
                            "domain_mixture requires each training batch to contain dataset_id; "
                            "use a blended dataset that emits one ID per sample"
                        )
                    domain_label_counts += self.domain_mixture.label_counts(
                        dataset_ids, batch["labels"], ignore_index=ignore_index
                    ).cpu()
            except (TypeError, ValueError) as exc:
                local_error = f"{type(exc).__name__}: {exc}"
                domain_label_counts.zero_()
            failed = self._dp_allreduce(torch.tensor(1 if local_error else 0, dtype=torch.long)).item()
            if failed:
                raise ValueError(
                    local_error
                    or "domain_mixture rejected the dataset_id of another data-parallel rank's batch; "
                    "see that rank's log for the specific error"
                )
            domain_label_counts = self._dp_allreduce(domain_label_counts)

        num_batches = len(batches)
        self._set_moe_aux_loss_backward_scale(num_batches=num_batches, num_label_tokens=num_label_tokens)
        num_loops = self._draw_num_loops()

        loss_buffer = []

        prepare_for_grad_accumulation(self.model_parts, pp_enabled=self.pp_enabled)

        paper_step_kwargs = {}
        if self.gated_mtp is not None and self.gated_mtp.objective == "ce_lcm":
            paper_step_kwargs["num_samples"] = sum(
                self.gated_mtp.count_samples(batch["labels"], batch.get("_packed_seq_ids")) for batch in batches
            )

        for i, batch in enumerate(batches):
            if i == num_batches - 1:
                prepare_for_final_backward(self.model_parts, pp_enabled=self.pp_enabled)

            self._forward_backward_step(
                i,
                batch,
                loss_buffer=loss_buffer,
                num_label_tokens=num_label_tokens,
                num_batches=num_batches,
                num_loops=num_loops,
                **paper_step_kwargs,
            )

            if i == 0:
                prepare_after_first_microbatch()

        synchronize_tp_replica_gradients(self.model_parts, self.device_mesh)
        osft_projector = self.osft_projector
        project_before_clip = (
            osft_projector is not None
            and self.osft_config is not None
            and self.osft_config.project_gradients_before_clipping
        )
        if osft_projector is not None and project_before_clip:
            osft_projector.project_gradients()
        grad_norm = clip_grads_for_optimizers(
            self.optimizer,
            max_grad_norm,
            self.model_parts,
            dp_group=self._get_dp_process_group(include_cp=True),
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
        # self.model_parts[0].finish_grad_sync()

        self.checkpointer.maybe_wait_for_staging()
        if osft_projector is not None and not project_before_clip:
            osft_projector.project_gradients()
        for opt in self.optimizer:
            opt.step()
            opt.zero_grad()
        if osft_projector is not None:
            osft_projector.project_parameters()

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
            and not self.pp_enabled
            and self.device_mesh is not None
            and self.device_mesh["dp_shard"].size() > 1
        ):
            precompute_float8_dynamic_scale_for_fsdp(self.model_parts[0])

        # Note(MegatronFSDP): Need to call these functions for MegatronFSDP if not using latest api
        # self.model_parts[0].install_optimized_model_weights()
        # self.model_parts[0].zero_grad_buffer()

        tps, mfu = self._step_throughput(batches, num_tokens_in_batch)

        reporting_loss = torch.sum(torch.stack(loss_buffer))
        if self.pp_enabled:
            # The last stage's CE may be bf16, while other stages contribute
            # fp32 zeros. Every PP broadcast participant needs the same dtype.
            reporting_loss = reporting_loss.float()
        reporting_loss = self._dp_allreduce(reporting_loss, include_cp=True)
        if self.pp_enabled:
            reporting_loss = reporting_loss / num_label_tokens
            reporting_loss = reporting_loss.to(self.dist_env.device)
            reporting_loss = self._broadcast_from_last_pp_stage(reporting_loss)

        reporting_loss = reporting_loss.cpu().item()
        # fix reporting_loss, tps across ranks

        metrics = {
            "loss": reporting_loss,
            "grad_norm": grad_norm,
            "lr": self.optimizer[0].param_groups[0]["lr"],
            "mem": torch.cuda.max_memory_allocated() / 1024**3,
            "tps": tps,
            # tps is global tokens/sec (num_tokens_in_batch is summed over
            # the DP group), so per-GPU must divide by the full world size.
            # Dividing by dp*cp alone inflates it by the pp (and tp) factor.
            "tps_per_gpu": tps / max(self.dist_env.world_size, 1),
            "mfu": mfu,
            "num_tokens_per_step": num_tokens_in_batch,
            "num_label_tokens": num_label_tokens,
        }
        if self.pack_size:
            # Share of the step's pack capacity holding tokens rather than padding.
            metrics["pack_fill"] = num_tokens_in_batch / (num_packs * self.pack_size)
        if num_loops is not None:
            metrics["num_loops"] = float(num_loops)
        if domain_label_counts is not None:
            total_domain_labels = max(int(domain_label_counts.sum().item()), 1)
            for name, count in zip(self.domain_mixture.names, domain_label_counts.tolist()):
                metrics[f"domain_mixture/{name}_label_tokens"] = count
                metrics[f"domain_mixture/{name}_label_fraction"] = count / total_domain_labels

        return MetricsSample(
            step=self.step_scheduler.step,
            epoch=self.step_scheduler.epoch,
            metrics=metrics,
        )

    def _draw_num_loops(self) -> int | None:
        """Draw this rank's recurrent loop count for the current step of a looped LM.

        Returns:
            ``None`` unless the model is a :class:`LoopScheduled` with a ``loop_schedule``. Otherwise the schedule's
            count for the current step on this rank of the data-parallel group without context parallelism: every
            training forward of the step runs it (``num_loops``) and the step logs it.
        """
        model = unwrap_ddp_model(self.model_parts[0])
        if not isinstance(model, LoopScheduled) or model.loop_schedule is None:
            return None
        dp_group = self._get_dp_process_group(include_cp=False)
        dp_rank, dp_size = (dp_group.rank(), dp_group.size()) if dp_group is not None else (0, 1)
        return model.loop_schedule(self.step_scheduler.step, dp_rank, dp_size)

    @torch.no_grad()
    def _run_validation_epoch(self, val_dataloader):
        """Run one pass over a single validation dataloader.

        Args:
            val_name: Name of the validation dataset.
            val_dataloader: DataLoader for the validation dataset.
        """
        with ScopedRNG(seed=1, ranked=True):
            for mp in self.model_parts:
                mp.eval()
            # Native MTP forwards gate on self.training; models that expose compute_mtp_in_eval
            # (today: nemotron_v3) opt eval back in so mtp_per_depth_h/_logits are actually produced.
            # DDP wraps the real model in a new object (unlike FSDP2, which mutates in place), so
            # hasattr/setattr must target .module or the toggle silently no-ops under DDP.
            mtp_eval_targets = [
                mp.module if isinstance(mp, nn.parallel.DistributedDataParallel) else mp for mp in self.model_parts
            ]
            mtp_eval_flags = [
                (target, target.compute_mtp_in_eval)
                for target in mtp_eval_targets
                if hasattr(target, "compute_mtp_in_eval")
            ]
            for target, _ in mtp_eval_flags:
                target.compute_mtp_in_eval = True

            total_loss = torch.tensor(0.0, dtype=torch.float32, device=self.dist_env.device)
            total_num_label_tokens = 0
            self._mtp_accept_metrics: list = []

            for batch in val_dataloader:
                loss_buffer = []
                num_label_tokens = _count_label_tokens(
                    batch["labels"], _get_loss_ignore_index(getattr(self, "loss_fn", None))
                )
                self._forward_backward_step(
                    0,
                    batch,
                    loss_buffer=loss_buffer,
                    num_label_tokens=None,  # we will normalize outside.
                    num_batches=1,
                    is_train=False,
                )

                total_loss += torch.sum(torch.stack(loss_buffer)).item()
                total_num_label_tokens += num_label_tokens

            for target, prev in mtp_eval_flags:
                target.compute_mtp_in_eval = prev

        total_loss = self._dp_allreduce(total_loss, include_cp=True)
        total_num_label_tokens = self._dp_allreduce(
            torch.tensor(total_num_label_tokens, dtype=torch.long, device=self.dist_env.device)
        ).item()
        val_loss = total_loss / max(total_num_label_tokens, 1e-8)

        # For PP, send val_loss and num_label_tokens from last stage to main rank
        if self.pp_enabled:
            val_loss = val_loss.to(self.dist_env.device)
            # On non-last ranks total_num_label_tokens is 0; this tensor is just a recv buffer.
            pp_num_tokens = torch.tensor(total_num_label_tokens, dtype=torch.long, device=self.dist_env.device)
            val_loss = self._broadcast_from_last_pp_stage(val_loss)
            pp_num_tokens = self._broadcast_from_last_pp_stage(pp_num_tokens)
            if self.dist_env.is_main:
                total_num_label_tokens = pp_num_tokens.item()

        val_loss = val_loss.item() if isinstance(val_loss, torch.Tensor) else val_loss

        metrics = {
            "val_loss": val_loss,
            "lr": self.optimizer[0].param_groups[0]["lr"],
            "num_label_tokens": total_num_label_tokens,
            "mem": torch.cuda.max_memory_allocated() / 1024**3,
        }

        # tau_sim: same metric/naming convention as the EAGLE-3 recipe's train/val tau_sim.
        if self._mtp_accept_metrics:
            mtp_prefix_hits = torch.stack([m.prefix_hits for m in self._mtp_accept_metrics]).sum(dim=0)
            mtp_valid = torch.stack([m.valid for m in self._mtp_accept_metrics]).sum(dim=0)
            mtp_prefix_hits = self._dp_allreduce(mtp_prefix_hits.to(self.dist_env.device), include_cp=True)
            mtp_valid = self._dp_allreduce(mtp_valid.to(self.dist_env.device), include_cp=True)
            if mtp_valid.sum().item() > 0:
                metrics["val_mtp_tau_sim"] = simulated_accept_length(mtp_prefix_hits, mtp_valid).item()

        # Tool-call accuracy is the only signal that catches "loss going
        # down because format was learned but the model picks wrong tools".
        # Generation on an FSDP2 training model is intentionally opt-in:
        # generate() repeatedly unshards parameters and can leave enough
        # allocator pressure to OOM the next backward pass.
        if getattr(self, "tool_call_evaluator", None) is not None:
            prefix = self.tool_call_evaluator.metric_prefix
            count_key = f"{prefix}/_count"
            if isinstance(self.distributed_config, FSDP2Config) and not getattr(
                self.tool_call_evaluator, "run_on_fsdp2", False
            ):
                if not self._warned_tool_call_eval_skipped:
                    logging.warning(
                        "Skipping tool_call_evaluator during FSDP2 training. "
                        "Set tool_call_eval.run_on_fsdp2=true to force in-loop generation, "
                        "or run the evaluator offline from a checkpoint."
                    )
                    self._warned_tool_call_eval_skipped = True
                metrics[f"{prefix}/_disabled_fsdp2"] = 1.0
            else:
                # sample_shard is set (identically) on every rank only for DDP,
                # where each rank scored a DISJOINT subset → all-reduce. When it
                # is None (FSDP2 in-loop, or single rank) every rank scored the
                # SAME set in lockstep and holds identical results → use them
                # directly with no collective. The branch is taken identically on
                # all ranks, so the collectives below stay in sync.
                sharded = self.tool_call_evaluator.sample_shard is not None
                try:
                    local_metrics = self.tool_call_evaluator.evaluate(self.model_parts[0], self.tokenizer)
                except Exception as exc:
                    logging.warning("tool_call_evaluator.evaluate failed: %s", exc)
                    local_metrics = {}

                metric_keys = list(self.tool_call_evaluator.METRIC_KEYS)
                local_count = float(local_metrics.get(count_key, 0.0))
                if sharded:
                    # Every DP rank must issue the SAME collective here, whatever
                    # its local eval produced. A rank whose evaluate() raised (e.g.
                    # a divergent generate() OOM) or that hit different skip reasons
                    # must not skip or add an all-reduce, or it desyncs the
                    # collective and deadlocks the others. So reduce a FIXED vector
                    # (count, count-weighted means, skipped — never the per-rank
                    # _skip_<reason> keys) in one packed all-reduce; a local failure
                    # contributes zeros but still participates.
                    packed = torch.tensor(
                        [local_count]
                        + [float(local_metrics.get(f"{prefix}/{k}", 0.0)) * local_count for k in metric_keys]
                        + [float(local_metrics.get(f"{prefix}/_skipped", 0.0))],
                        dtype=torch.float32,
                        device=self.dist_env.device,
                    )
                    reduced = self._dp_allreduce(packed).tolist()
                    total_count = reduced[0]
                    for i, k in enumerate(metric_keys, start=1):
                        metrics[f"{prefix}/{k}"] = reduced[i] / total_count if total_count > 0 else 0.0
                    metrics[f"{prefix}/_skipped"] = reduced[-1]
                    metrics[count_key] = total_count
                else:
                    # Replicated: identical on every rank, so report the local
                    # values directly (no collective, _count is the true count).
                    for k in metric_keys:
                        metrics[f"{prefix}/{k}"] = float(local_metrics.get(f"{prefix}/{k}", 0.0))
                    metrics[f"{prefix}/_skipped"] = float(local_metrics.get(f"{prefix}/_skipped", 0.0))
                    metrics[count_key] = local_count

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return MetricsSample(
            step=self.step_scheduler.step,
            epoch=self.step_scheduler.epoch,
            metrics=metrics,
        )

    def log_val_metrics(self, val_name, log_data, metric_logger=None):
        """Log metrics to wandb, MLflow and other loggers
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
            if val_name == "default":
                self.wandb_run.log(log_data.metrics, step=log_data.step)
            else:
                metrics = {f"val_{val_name}/{k}": v for k, v in log_data.metrics.items()}
                self.wandb_run.log(metrics, step=log_data.step)

        trackio_logger = getattr(self, "trackio_logger", None)
        if trackio_logger is not None:
            if val_name == "default":
                trackio_logger.log_metrics(log_data.metrics, step=log_data.step)
            else:
                metrics = {f"val_{val_name}/{k}": v for k, v in log_data.metrics.items()}
                trackio_logger.log_metrics(metrics, step=log_data.step)

        if _HAS_MLFLOW and mlflow.active_run() is not None:
            mlflow.log_metrics(to_float_metrics(log_data.to_dict()), step=log_data.step)

        if self.comet_logger is not None:
            self.comet_logger.log_metrics(log_data.to_dict() | {"val_name": val_name}, step=log_data.step)

        # JSONL validation log
        if not metric_logger is None:
            metric_logger.log(log_data)

        tool_call_suffix = ""
        if "tool_call/_count" in log_data.metrics:
            tool_call_suffix = (
                " | tool_name_acc {:.3f} | args_json_valid {:.3f} | args_exact_match {:.3f} (n={})".format(
                    log_data.metrics.get("tool_call/name_correct", 0.0),
                    log_data.metrics.get("tool_call/args_json_valid", 0.0),
                    log_data.metrics.get("tool_call/args_exact_match", 0.0),
                    int(log_data.metrics.get("tool_call/_count", 0)),
                )
            )
        logging.info(
            '[val] name "{}" | step {} | epoch {} | loss {:.4f} | lr {:.2e} | num_label_tokens {}{}'.format(
                val_name,
                log_data.step,
                log_data.epoch,
                log_data.metrics["val_loss"],
                log_data.metrics["lr"],
                log_data.metrics["num_label_tokens"],
                tool_call_suffix,
            )
        )

    def log_train_metrics(self, log_data):
        """Log metrics to wandb and other loggers.

        Args:
            log_data: MetricsSample object, containing:
                step: int, the current step.
                epoch: int, the current epoch.
                metrics: Dict[str, float], containing:
                    "loss": Training loss.
                    "grad_norm": Grad norm from the training step.
                    "lr": Learning rate.
                    "mem": Memory allocated.
                    "tps": Tokens per second.
                    "tps_per_gpu": Tokens per second per GPU.
                    "num_label_tokens": Number of label tokens.
                    "pack_fill": Share of pack capacity holding tokens; present only with sequence packing.
        """
        if not self.dist_env.is_main:
            return

        # Log to remote services (WandB, Trackio, MLflow, Comet) according to step_scheduler frequency
        trackio_logger = getattr(self, "trackio_logger", None)
        if self.step_scheduler.is_remote_logging_step:
            if self.wandb_run is not None:
                self.wandb_run.log(log_data.to_dict(), step=self.step_scheduler.step)
            if trackio_logger is not None:
                trackio_logger.log_metrics(log_data.to_dict(), step=self.step_scheduler.step)
            if _HAS_MLFLOW and mlflow.active_run() is not None:
                mlflow.log_metrics(to_float_metrics(log_data.to_dict()), step=log_data.step)
            if self.comet_logger is not None:
                self.comet_logger.log_metrics(log_data.to_dict(), step=log_data.step)

        # Log MoE load balance metrics (already collected/reduced on all ranks)
        if self.step_scheduler.is_remote_logging_step:
            if self.wandb_run is not None:
                self._log_moe_metrics(self.step_scheduler.step, self.wandb_run.log)
            if trackio_logger is not None:
                self._log_moe_metrics(self.step_scheduler.step, trackio_logger.log_metrics)
            if self.comet_logger is not None:
                self._log_moe_metrics(
                    self.step_scheduler.step, lambda m, step: self.comet_logger.log_metrics(m, step=step)
                )
            if _HAS_MLFLOW and mlflow.active_run() is not None:
                self._log_moe_metrics(
                    self.step_scheduler.step, lambda m, step: mlflow.log_metrics(to_float_metrics(m), step=step)
                )

        # JSONL training log (always log for detailed local records)
        self.metric_logger_train.log(log_data)
        pack_fill = log_data.metrics.get("pack_fill")
        # Other tools parse this line: Core Models reads its fields for its performance metrics (automodel-ci
        # tables.FINETUNE_METRICS and its steady-state summary; its drift check pins the format), and teams time
        # their own runs from it. Keep the field names, order and formats, or tell those owners before changing them.
        logging.info(
            "step {} | epoch {} | loss {:.4f}{} | grad_norm {:.4f} | lr {:.2e} | mem {:.2f} GiB | tps {:.2f}({:.2f}/gpu) | num_label_tokens {} | num_tokens_per_step {} | mfu {}".format(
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
                log_data.metrics["num_tokens_per_step"],
                log_data.metrics["mfu"],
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
        config_path = pathlib.Path(__file__).parent.resolve() / "llama_3_2_1b_hellaswag.yaml"
    cfg = parse_args_and_load_config(config_path)
    trainer = TrainFinetuneRecipeForNextTokenPrediction(cfg)
    trainer.setup()
    trainer.run_train_validation_loop()


if __name__ == "__main__":
    main()
