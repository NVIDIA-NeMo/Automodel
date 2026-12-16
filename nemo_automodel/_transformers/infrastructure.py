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

"""Infrastructure instantiation and application.

Model-parallelization setup, sharding, PEFT/quantization application,
and checkpoint loading utilities.  These free functions operate on an
already-instantiated ``nn.Module`` and have no coupling to the
``_BaseNeMoAutoModelClass`` hierarchy.

``MeshContext`` (from ``mesh``) is the single source of truth
for device meshes, parallelism sizes, and axis names.
"""

import logging
import os
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import is_dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Union

import torch

from nemo_automodel._transformers.qat import QAT
from nemo_automodel._transformers.utils import _should_load_before_shard
from nemo_automodel._transformers.v4_patches.kv_sharing import (
    install_kv_sharing_holder,
    should_install_kv_sharing_holder,
)
from nemo_automodel._transformers.v4_patches.rotary import fix_rotary_embeddings, should_fix_rotary_embeddings
from nemo_automodel.components._peft.lora import LinearLoRA, apply_lora_to_linear_modules
from nemo_automodel.components._peft.lora_experts import GroupedExpertsDeepEPLoRA, GroupedExpertsLoRA
from nemo_automodel.components._peft.osft import (
    OSFT_KEY_MARKER,
    OSFTConfig,
    apply_osft,
    freeze_osft_frozen_factors,
    initialize_osft,
    osft_parameters,
)
from nemo_automodel.components.checkpoint.checkpointing import (
    Checkpointer,
    CheckpointingConfig,
    _maybe_adapt_state_dict_to_hf,
)
from nemo_automodel.components.checkpoint.stateful_wrappers import validate_peft_trainable_modules
from nemo_automodel.components.distributed.config import (
    DDPConfig,
    DistributedStrategyConfig,
    FSDP2Config,
    MegatronFSDPConfig,
    MoEParallelizerConfig,
)
from nemo_automodel.components.distributed.fsdp2 import fsdp2_sharding_enabled
from nemo_automodel.components.distributed.init_utils import get_world_size_safe
from nemo_automodel.components.distributed.megatron_fsdp import (
    restore_distributed_param_attrs,
    snapshot_distributed_param_attrs,
)
from nemo_automodel.components.distributed.mesh import MeshContext
from nemo_automodel.components.distributed.model_parallelizer import (
    compile_parallelized_model,
    parallelize_model,
)
from nemo_automodel.components.distributed.pipelining.autopipeline import AutoPipeline
from nemo_automodel.components.distributed.pipelining.config import PipelineConfig
from nemo_automodel.components.distributed.tp_replicas import broadcast_tp_replicas
from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy
from nemo_automodel.components.models.common.utils import (
    cast_frozen_modules_to_compute_dtype,
    prepare_frozen_parameters_for_sharding,
)
from nemo_automodel.components.models.kimi_k3.model import freeze_kimi_k3_indexer_params
from nemo_automodel.components.moe.experts import GroupedExperts, GroupedExpertsDeepEP, GroupedExpertsTE
from nemo_automodel.components.moe.layers import MoE
from nemo_automodel.components.moe.quantized_experts import (
    MixedNVFP4Checkpoint,
    apply_mxfp4_to_moe_experts,
    apply_nvfp4_to_moe_experts,
    packed_expert_parameters,
    select_nvfp4_expert_storage_format,
    validate_nvfp4_checkpoint_config,
    validate_nvfp4_resident_experts,
    validate_packed_expert_topology,
)
from nemo_automodel.components.quantization.fp8 import apply_fp8_to_model
from nemo_automodel.components.quantization.qat import QATConfig
from nemo_automodel.components.utils.compile_utils import compile_model
from nemo_automodel.components.utils.model_utils import (
    FreezeConfig,
    _supports_logits_to_keep,
    apply_parameter_freezing,
    count_model_parameters,
    enable_radio_vit_fused_attn,
    freeze_deepseek_v4_indexer_params,
    freeze_minimax_m3_indexer_params,
    freeze_unused_kv_sharing_params,
    init_empty_weights,
    parse_freeze_config,
    print_trainable_parameters,
)
from nemo_automodel.shared.parameter_names import canonical_parameter_fqn
from nemo_automodel.shared.tied_weights import ensure_tied_lm_head
from nemo_automodel.shared.utils import dtype_from_str

if TYPE_CHECKING:
    from torchao.quantization.qat.linear import Int4WeightOnlyQATQuantizer, Int8DynActInt4WeightQATQuantizer
    from transformers import BitsAndBytesConfig

    from nemo_automodel.components._peft.config import PeftConfig
    from nemo_automodel.components.quantization.fp8 import FP8Config

logger = logging.getLogger(__name__)


def _ensure_tied_lm_heads(model) -> None:
    """Re-apply local tied LM-head aliases on model parts that own both tensors."""
    model_parts = model.parts if hasattr(model, "parts") else [model]
    for model_part in model_parts:
        ensure_tied_lm_head(model_part)


def _safe_moe_tp_parts(model) -> list[torch.nn.Module]:
    """Return model parts using the conservative custom-MoE TP plan."""
    model_parts = model.parts if hasattr(model, "parts") else [model]
    return [
        model_part
        for model_part in model_parts
        if getattr(model_part, "_nemo_moe_tp_requires_pretrained_weights", False)
    ]


def _validate_safe_moe_tp_weight_source(
    model,
    *,
    checkpoint_source_available: bool,
    peft_config,
) -> None:
    """Fail closed when replicated MoE-TP paths cannot start from identical weights.

    The supported custom-MoE TP contract is pretrained, full-parameter training
    without PEFT. Replica synchronization keeps the dense token path consistent,
    but does not define adapter or initialization ownership across combined TP/EP,
    so those unsupported sources must fail before model surgery.
    """
    parts = _safe_moe_tp_parts(model)
    if not parts:
        return
    if peft_config is not None:
        raise ValueError(
            "Safe custom-MoE tensor parallelism does not support PEFT: "
            "adapter ownership is undefined across the combined TP/EP mesh."
        )
    if not checkpoint_source_available:
        raise ValueError(
            "Safe custom-MoE tensor parallelism requires pretrained weights on every TP rank. "
            "from_config/random initialization and load_base_model=False are unsupported; "
            "use from_pretrained (or an explicitly preloaded shared checkpoint)."
        )


def _verify_safe_moe_tp_weights_loaded(model, *, checkpoint_loaded: bool) -> None:
    """Fail closed when the safe custom-MoE TP path skipped the checkpoint load."""
    if not _safe_moe_tp_parts(model):
        return
    if not checkpoint_loaded:
        raise RuntimeError(
            "Safe custom-MoE tensor parallelism reached post-load setup without a completed checkpoint load."
        )


#  PEFT / quantization helpers
def _validate_nvfp4_checkpoint(
    pretrained_model_name_or_path: str, cache_dir: str | None, *, mixed_experts: set[str] | None = None
) -> None:
    """Check a pretrained checkpoint's quantization metadata before its NVFP4 experts are loaded packed.

    A local directory is read in place; a Hub repository contributes only its ``hf_quant_config.json`` /
    ``config.json`` (the base load fetches the weights later).
    """
    if os.path.isdir(pretrained_model_name_or_path):
        checkpoint_dir = pretrained_model_name_or_path
    else:
        from huggingface_hub import snapshot_download

        checkpoint_dir = snapshot_download(
            pretrained_model_name_or_path, cache_dir=cache_dir, allow_patterns=["hf_quant_config.json", "config.json"]
        )
    validate_nvfp4_checkpoint_config(checkpoint_dir, mixed_experts=mixed_experts)


def _validate_osft_support(
    peft_config: "PeftConfig | None",
    quantization_config: "BitsAndBytesConfig | None",
    fp8_config: "FP8Config | None",
    qat_quantizer: "Int4WeightOnlyQATQuantizer | Int8DynActInt4WeightQATQuantizer | None",
    mesh: MeshContext,
    autopipeline: AutoPipeline | None,
) -> None:
    """Reject configurations OSFT does not support yet, before any model surgery or checkpoint load.

    OSFT's factors and projections assume FSDP2 (or single-device) data parallelism over a 1-D mesh, so every
    other parallelism and every module-replacing or precision-changing feature is rejected here instead of
    failing later or training incorrectly. A disabled ``fp8`` section (``enabled: false``) is accepted.
    """
    unsupported = {
        "peft": peft_config is not None,
        "quantization": quantization_config is not None,
        "fp8": fp8_config is not None and fp8_config.enabled,
        "qat": qat_quantizer is not None,
        "tensor parallelism": mesh.tp_size > 1,
        "pipeline parallelism": autopipeline is not None,
        "expert parallelism": mesh.ep_size > 1,
        "hybrid sharding (HSDP)": (mesh.dp_replicate_size or 1) > 1,
    }
    enabled = [name for name, on in unsupported.items() if on]
    if enabled:
        raise NotImplementedError(f"OSFT does not support {', '.join(enabled)} yet")


def _apply_peft_and_lower_precision(
    model, tp_size, autopipeline, peft_config, quantization_config, fp8_config, qat_quantizer
):
    if isinstance(qat_quantizer, QAT):
        # Validate before PEFT changes modules or mutates its config.
        if peft_config is None:
            raise ValueError("Full-parameter FP8/MXFP4 QAT is unsupported; weight/rules QAT requires peft_config")
        if fp8_config is not None or quantization_config is not None:
            raise ValueError("LoRA QAT does not support fp8_config or quantization_config")
        if tp_size > 1 or autopipeline is not None:
            raise ValueError("LoRA QAT does not support tensor parallelism or autopipeline")

    if peft_config is not None and qat_quantizer is not None and not isinstance(qat_quantizer, QAT):
        raise ValueError("TorchAO INT4 QAT with PEFT is not currently supported")

    if peft_config is not None:
        if tp_size > 1:
            logger.info("Disabling Triton with TP ({})".format(tp_size))
            peft_config.use_triton = False
        if autopipeline is not None:
            logger.info("Enabling PEFT with Pipeline Parallelism")
            logger.info("Disabling Triton with Pipeline Parallelism Enabled.")
            peft_config.use_triton = False
        # Skip freeze here - will do global freeze after checkpoint loading
        apply_lora_to_linear_modules(model, peft_config, quantization_config=quantization_config, skip_freeze=True)
        if peft_config.expert_weight_format == "mxfp4":
            model = apply_mxfp4_to_moe_experts(model)
        elif peft_config.expert_weight_format == "nvfp4":
            model = apply_nvfp4_to_moe_experts(model)

    # FP8
    if fp8_config is not None:
        model = apply_fp8_to_model(model, config=fp8_config)

    # QAT
    if isinstance(qat_quantizer, QAT):
        # Metadata-only preparation also works on meta and float32 CPU models.
        model = qat_quantizer.prepare(model)
    elif qat_quantizer is not None:
        from nemo_automodel.components.quantization.qat import prepare_qat_model

        if any(map(lambda x: x.dtype != torch.bfloat16, model.parameters())):
            raise NotImplementedError(
                "QAT is only supported for bfloat16 models. Support will be added in future release."
            )
        model, qat_mode = prepare_qat_model(model, qat_quantizer)
        # Attach helpers for delayed fake-quant toggling if desired
        model._qat_mode = qat_mode  # type: ignore[attr-defined]

    return model


def _apply_runtime_compatibility_fixes(model):
    """Apply targeted runtime workarounds after sharding/load completes."""
    model_parts = model.parts if hasattr(model, "parts") else [model]
    if should_fix_rotary_embeddings(model_parts):
        fix_rotary_embeddings(model_parts)
    # HF cross-layer KV sharing (e.g. gemma3n) threads a mutable shared_kv_states
    # dict through layers; FSDP2 cast_forward_inputs rebuilds it per layer and
    # breaks sharing (AM-454). Swap in a pytree-opaque holder shared by reference.
    if should_install_kv_sharing_holder(model_parts):
        install_kv_sharing_holder(model_parts)
    return model


#  Sharding helpers
def _shard_pp(autopipeline, model, loss_fn, parallelize_fn, reapply_trainability):
    trainable_params, total_params = count_model_parameters(model)
    # Store param info on autopipeline before splitting so it can be accessed later
    # This captures the full model's param counts before PP shards it across ranks
    autopipeline.trainable_params_before_pp = trainable_params
    autopipeline.total_params_before_pp = total_params
    if get_world_size_safe() == 1:
        logger.info("World size is 1, skipping autopipeline.")
    else:
        if parallelize_fn is not None:
            parallelize_fn = partial(parallelize_fn, reapply_trainability=reapply_trainability)
        autopipeline.build(model, loss_fn=loss_fn, parallelize_fn=parallelize_fn)
        model = autopipeline
    return model


def _shard_ep_fsdp(model, model_wrapper, parallelize_fn, mesh: MeshContext, reapply_trainability):
    """Apply EP + FSDP sharding (non-PP path)."""
    if parallelize_fn is not None and get_world_size_safe() > 1:
        parallelize_fn(
            model,
            world_mesh=mesh.device_mesh,
            moe_mesh=mesh.moe_mesh,
            reapply_trainability=reapply_trainability,
            **mesh.parallelize_axis_kwargs(),
        )
    elif isinstance(model_wrapper, MeshContext):
        model = parallelize_model(model, replace(model_wrapper, reapply_trainability=reapply_trainability))
    elif callable(getattr(model_wrapper, "parallelize", None)):
        model = model_wrapper.parallelize(model, reapply_trainability=reapply_trainability)
        model = (
            model[0] if isinstance(model, tuple) else model
        )  # MegatronFSDP will return (model, None) since we don't pass optimizer here
    return model


#  Infrastructure instantiation (config -> runtime objects)
def _with_parallelization_policy(
    config: DistributedStrategyConfig | None,
    mesh: MeshContext,
    moe_config: MoEParallelizerConfig | None = None,
) -> MeshContext | None:
    """Return the mesh context with its resolved execution policy attached.

    Args:
        config: Distributed config (FSDP2Config, MegatronFSDPConfig, or DDPConfig).
        mesh: MeshContext holding device_mesh and moe_mesh references.

    Returns:
        The resolved mesh context, or None when no strategy or expert
        parallelism is configured.

    Raises:
        ValueError: If device_mesh is required but not provided.
    """
    if config is None and mesh.ep_size <= 1:
        return None

    if isinstance(config, FSDP2Config):
        if mesh.device_mesh is None:
            raise ValueError("device_mesh is required for FSDP2Config")
    elif isinstance(config, MegatronFSDPConfig):
        if mesh.device_mesh is None:
            raise ValueError("device_mesh is required for MegatronFSDPConfig")
    elif config is not None and not isinstance(config, DDPConfig):
        raise ValueError(f"Unknown distributed config type: {type(config)}")

    return replace(
        mesh,
        strategy_config=config,
        moe_parallel_config=moe_config,
        activation_checkpointing=getattr(config, "activation_checkpointing", False),
    )


def _with_activation_checkpointing(
    config: DistributedStrategyConfig | None,
    activation_checkpointing: bool,
) -> DistributedStrategyConfig | None:
    """Return a strategy config whose AC flag matches the resolved setup."""
    if config is None or not hasattr(config, "activation_checkpointing"):
        return config
    if getattr(config, "activation_checkpointing") is activation_checkpointing:
        return config
    if not is_dataclass(config):
        return config
    return replace(config, activation_checkpointing=activation_checkpointing)


def _instantiate_pipeline(
    config: PipelineConfig | None,
    mesh: MeshContext,
    device: torch.device | None = None,
    strategy_config: Union[FSDP2Config, MegatronFSDPConfig, DDPConfig] | None = None,
) -> AutoPipeline | None:
    """Instantiate AutoPipeline from config.

    Args:
        config: Pipeline config. If None or pp_size <= 1, returns None.
        mesh: MeshContext holding device_mesh, moe_mesh, and axis names.
        device: Target device for pipeline computation.
        strategy_config: Strategy config used to route distributed policy into
            pipeline setup.

    Returns:
        AutoPipeline instance, or None if pipeline parallelism is not enabled.
    """
    if config is None or mesh.device_mesh is None or mesh.pp_size <= 1:
        return None

    config_dict = config.to_dict()
    config_dict.pop("loss_fn", None)

    # Route the existing FSDP2Config.defer_fsdp_grad_sync into the pipeline so
    # the same knob controls grad-sync behavior under PP.
    if strategy_config is not None and hasattr(strategy_config, "defer_fsdp_grad_sync"):
        config_dict.setdefault("defer_fsdp_grad_sync", strategy_config.defer_fsdp_grad_sync)

    return AutoPipeline(
        world_mesh=mesh.device_mesh,
        moe_mesh=mesh.moe_mesh,
        device=device,
        pp_p2p_per_edge=config.pp_p2p_per_edge,
        **mesh.pipeline_axis_kwargs(),
        **config_dict,
    )


def _instantiate_qat(
    config: QATConfig | None,
) -> "QAT | Int4WeightOnlyQATQuantizer | Int8DynActInt4WeightQATQuantizer | None":
    if config is None:
        return None
    if not isinstance(config, QATConfig):
        raise TypeError("qat_config must be a QATConfig")
    if config.is_weight_qat:
        return QAT(config)
    return config.build()


def parallelize_for_pp(
    model: torch.nn.Module,
    *,
    mesh_context: MeshContext | None = None,
    reapply_trainability: Callable[[torch.nn.Module], None] | None = None,
    **kwargs,
) -> torch.nn.Module:
    """Adapt pipeline/EP call sites to the model parallelizer contract.

    FSDP2 performs dense or MoE dispatch from one typed context.

    Args:
        model: The model to parallelize.
        mesh_context: Runtime topology and distributed strategy.
        reapply_trainability: Callback that re-resolves the trainability policy
            after pipeline-stage surgery and immediately before wrapping.
        **kwargs: Additional arguments (world_mesh, moe_mesh, axis names) passed by
            AutoPipeline but unused for non-MoE parallelization.

    Returns:
        The parallelized model.
    """
    if mesh_context is None:
        return model
    return parallelize_model(model, replace(mesh_context, reapply_trainability=reapply_trainability))


def instantiate_infrastructure(
    *,
    distributed_config: DistributedStrategyConfig | None = None,
    pipeline_config: PipelineConfig | None = None,
    qat_config: QATConfig | None = None,
    moe_parallel_config: MoEParallelizerConfig | None = None,
    activation_checkpointing: bool | str | None = None,
    device: torch.device | None = None,
    mesh: MeshContext | None = None,
) -> tuple:
    """Instantiate infrastructure objects from config classes.

    This function converts config objects into the runtime objects needed by
    apply_model_infrastructure. It provides a cleaner, more HuggingFace-like API
    where users pass config objects instead of constructing runtime objects directly.

    Args:
        distributed_config: Distributed training config (FSDP2Config, MegatronFSDPConfig,
            or DDPConfig).
        pipeline_config: Pipeline parallelism config.
        qat_config: TorchAO QAT or merged-weight LoRA QAT config.
        moe_parallel_config: MoE parallelizer config (for expert parallel models).
        activation_checkpointing: Enable activation checkpointing for transformer blocks.
            If ``None``, inferred from ``distributed_config.activation_checkpointing``.
        device: Target device for model.
        mesh: MeshContext holding device meshes, sizes, and axis names.

    Returns:
        tuple: (mesh_context, autopipeline, parallelize_fn, qat_quantizer)
            - mesh_context: Resolved model parallelization context (or None)
            - autopipeline: AutoPipeline instance (or None)
            - parallelize_fn: Parallelization function (or None), built for EP
                or PP through the model parallelizer when available.
            - qat_quantizer: QAT quantizer instance (or None)
    """
    if mesh is None:
        mesh = MeshContext()

    if activation_checkpointing is None:
        activation_checkpointing = bool(getattr(distributed_config, "activation_checkpointing", False))
    distributed_config = _with_activation_checkpointing(distributed_config, activation_checkpointing)

    if mesh.ep_size > 1 and moe_parallel_config is None:
        moe_parallel_config = MoEParallelizerConfig()

    resolved_mesh_context = _with_parallelization_policy(distributed_config, mesh, moe_parallel_config)
    autopipeline = _instantiate_pipeline(pipeline_config, mesh, device, distributed_config)

    parallelize_fn = None
    if resolved_mesh_context is not None and (mesh.ep_size > 1 or autopipeline is not None):
        parallelize_fn = partial(parallelize_for_pp, mesh_context=resolved_mesh_context)

    qat_quantizer = _instantiate_qat(qat_config)

    return resolved_mesh_context, autopipeline, parallelize_fn, qat_quantizer


def _uses_te_attention(model) -> bool:
    """Return True if any self_attn module uses TE's DotProductAttention."""
    try:
        from transformer_engine.pytorch.attention import DotProductAttention
    except ImportError:
        return False

    model_parts = model.parts if hasattr(model, "parts") else [model]
    for part in model_parts:
        for name, module in part.named_modules():
            if name.endswith("self_attn"):
                attn_module = getattr(module, "attn_module", None)
                if isinstance(attn_module, DotProductAttention):
                    return True
    return False


def _uses_thd_only_te_attention(model) -> bool:
    """Return whether TE is restricted to packed THD attention on this model."""
    model_parts = model.parts if hasattr(model, "parts") else [model]
    return any(
        getattr(module, "_te_thd_only", False)
        for part in model_parts
        for name, module in part.named_modules()
        if name.endswith("self_attn")
    )


def _validate_qat_trainability(model: torch.nn.Module) -> None:
    """Check prepared LoRA QAT bases without materializing or re-preparing weights."""
    for module_name, module in model.named_modules():
        if not isinstance(module, (LinearLoRA, GroupedExpertsLoRA, GroupedExpertsDeepEPLoRA)):
            continue
        if module.weight_fake_quantizer is None:
            continue
        # Dense adapters are child modules; grouped adapters are direct parameters.
        # All other direct parameters, including base biases, must stay frozen.
        for name, parameter in module.named_parameters(recurse=False):
            if name in ("lora_gate_and_up_A", "lora_gate_and_up_B", "lora_down_A", "lora_down_B"):
                continue
            if parameter.requires_grad:
                path = f"{module_name}.{name}" if module_name else name
                raise ValueError(
                    f"{path}: full-parameter QAT is unsupported; prepared LoRA QAT base parameters "
                    "must remain frozen after applying the trainability policy. "
                    "Remove freeze_config unfreeze selectors that enable this base parameter."
                )


def _apply_trainability_policy(
    model: torch.nn.Module,
    *,
    peft_enabled: bool,
    freeze_config: FreezeConfig | None,
    strict: bool,
) -> None:
    """Resolve the complete trainability policy on the current module hierarchy.

    Parallelization and checkpoint loading can replace modules and parameters.
    Re-running this policy after each such surgery selects the current objects by
    module path instead of transferring stale parameter-name state.

    Args:
        model: Model or pipeline stage whose trainability is being resolved.
        peft_enabled: Whether the PEFT baseline should freeze non-LoRA parameters.
        freeze_config: Optional user freeze/unfreeze policy.
        strict: Whether every generic selector must match this model. Full-model
            validation is strict; pipeline stages use non-strict rebinding because
            each rank owns only part of the hierarchy.
    """
    if peft_enabled:
        for name, param in model.named_parameters(remove_duplicate=False):
            param.requires_grad_("lora_" in name)
    if freeze_config is not None:
        apply_parameter_freezing(model, freeze_config, strict=strict)

    # These are framework invariants, so they are always applied last and cannot
    # be overridden by a user unfreeze selector.
    freeze_unused_kv_sharing_params(model)
    freeze_deepseek_v4_indexer_params(model)
    freeze_minimax_m3_indexer_params(model)
    freeze_kimi_k3_indexer_params(model)
    # OSFT's frozen subspace stays frozen whatever freeze_config unfreezes (no-op without OSFT layers).
    freeze_osft_frozen_factors(model)
    # Validate the resulting policy on every rebind, before sharding/optimizer capture.
    _validate_qat_trainability(model)


def _prepare_trainability_before_sharding(
    model: torch.nn.Module,
    *,
    peft_enabled: bool,
    freeze_config: FreezeConfig | None,
    frozen_compute_dtype: torch.dtype | None,
    strict: bool,
) -> None:
    """Resolve trainability and prepare parameter-freezing storage before FSDP capture."""
    _apply_trainability_policy(model, peft_enabled=peft_enabled, freeze_config=freeze_config, strict=strict)
    if (
        freeze_config is not None
        and (freeze_config.freeze_parameters or freeze_config.unfreeze_parameters)
        and frozen_compute_dtype is not None
    ):
        prepare_frozen_parameters_for_sharding(
            model, frozen_compute_dtype, keep_storage=packed_expert_parameters(model) | osft_parameters(model)
        )


def _validate_parameter_freezing_backend(
    model: torch.nn.Module, mesh: MeshContext, freeze_config: FreezeConfig | None
) -> None:
    """Reject exact parameter exclusions across unsupported TE expert renumbering."""
    if freeze_config is None:
        return
    selected_names = set(freeze_config.freeze_parameters or ()) | set(freeze_config.unfreeze_parameters or ())
    if not selected_names:
        return
    if mesh.ep_size <= 1:
        return
    frozen_ids = {
        id(parameter)
        for name, parameter in model.named_parameters(remove_duplicate=False)
        if canonical_parameter_fqn(name).replace("_orig_mod.", "") in selected_names
    }
    for module in model.modules():
        if isinstance(module, GroupedExpertsTE) and any(
            id(parameter) in frozen_ids for parameter in module.parameters()
        ):
            raise ValueError(
                "freeze_config exact parameter selectors cannot name TE expert parameters with expert parallelism; "
                "select their owning module instead"
            )


def _get_strategy_config(model_wrapper) -> DistributedStrategyConfig | None:
    """Return the typed strategy from a context or legacy compatibility wrapper."""
    if isinstance(model_wrapper, MeshContext):
        return model_wrapper.strategy_config
    return getattr(model_wrapper, "config", None)


def _get_frozen_storage_compute_dtype(
    strategy_config: DistributedStrategyConfig | None, mesh: MeshContext | None
) -> torch.dtype | None:
    """Resolve a safe model-wide compute dtype for frozen storage preparation.

    MoE can override the FSDP2 parameter compute dtype for transformer blocks.
    Since storage preparation currently accepts one dtype for the whole model,
    skip it when that override differs from the root policy.
    """
    compute_dtype = getattr(getattr(strategy_config, "mp_policy", None), "param_dtype", None)
    moe_config = getattr(mesh, "moe_parallel_config", None)
    moe_policy = getattr(moe_config, "mp_policy", None)
    if moe_policy is not None and getattr(moe_policy, "param_dtype", None) != compute_dtype:
        return None
    lm_head_precision = getattr(moe_config, "lm_head_precision", None)
    if isinstance(lm_head_precision, str):
        lm_head_precision = dtype_from_str(lm_head_precision, default=None)
    if lm_head_precision == torch.float32:
        # The head is sharded in FP32 independently of the root/MoE policy.
        # This helper currently prepares one model-wide storage dtype, so keep
        # source precision for all frozen params in this configuration.
        return None
    return compute_dtype


#  apply_model_infrastructure  --  the main post-init orchestration function
def apply_model_infrastructure(
    model,
    *,
    is_meta_device,
    device,
    model_wrapper=None,
    mesh=None,
    peft_config=None,
    quantization_config=None,
    fp8_config=None,
    qat_quantizer=None,
    loss_fn=None,
    autopipeline=None,
    parallelize_fn=None,
    compile_config=None,
    load_base_model=False,
    cache_dir=None,
    pretrained_model_name_or_path="",
    weights_already_loaded=False,
    inject_te_attention: bool = False,
    load_metadata_with_gloo: bool = False,
    osft_config: OSFTConfig | None = None,
    **_kwargs,
):
    """Apply sharding, PEFT, quantization, and checkpoint loading to a model.

    This function contains the common post-init logic shared between from_pretrained
    and from_config methods. It can also be called directly for models built via
    custom builder functions (e.g., build_gpt2_model). It handles:
    - PEFT and lower precision application (LoRA, FP8, QAT)
    - Loss function setup
    - Pipeline parallelism or EP/FSDP sharding
    - Device placement and compilation
    - Checkpoint loading for meta device models

    Args:
        model: The model to apply infrastructure to
        is_meta_device: Whether model was initialized on meta device
        device: Target device for model
        model_wrapper: MeshContext or deprecated manager compatibility wrapper. Default: None
        mesh: MeshContext with parallelism sizes (tp_size, cp_size, etc.) and mesh
            references. Default: None (treated as single-GPU defaults).
        peft_config: PEFT/LoRA configuration dict. Default: None
        quantization_config: Quantization configuration. Default: None
        fp8_config: FP8 configuration. Default: None
        qat_quantizer: QAT quantizer instance. Default: None. Multi-rank LoRA
            weight QAT requires pure FSDP2 DP sharding with TP=CP=PP=1 and no
            DP replication. EP additionally requires ep_size=world_size (no
            expert-DP sharding) and the torch GroupedExperts reference loop.
            Preparation precedes sharding; packed export still requires a
            complete local model. This does not validate full-size training.
        loss_fn: Loss function (may be replaced with MaskedCrossEntropy). Default: None
        autopipeline: AutoPipeline instance for pipeline parallelism. Default: None
        parallelize_fn: Function to apply parallelization (EP + FSDP2). Default: None
        compile_config: Compilation configuration. Default: None
        pretrained_model_name_or_path: Model name or path for checkpoint loading. Default: ""
        load_base_model: Whether to load base model weights (True for from_pretrained). Default: False
        cache_dir: Cache directory for model weights. Default: None
        weights_already_loaded: Whether pretrained weights were already loaded during
            model init (e.g., by HF's from_pretrained on a real device, which also
            handles BnB quantization atomically). When True, checkpoint loading in
            this function is skipped. Default: False.
        inject_te_attention: When True, inject TransformerEngine DotProductAttention
            into all ``self_attn`` modules of HF models (has no effect on custom
            models that already use TE via BackendConfig). Default: False.
        load_metadata_with_gloo: Use a CPU group for base-weight load planning. Default: False.
        osft_config: OSFTConfig enabling Orthogonal Subspace Fine-Tuning. Targets are replaced on the
            meta model before sharding and decomposed after the base checkpoint loads. Default: None
        **_kwargs: Additional keyword arguments (ignored, allows passing extra kwargs)

    Returns:
        The model with all infrastructure applied
    """
    if mesh is None:
        mesh = MeshContext()
    strategy_config = _get_strategy_config(model_wrapper)

    freeze_config = parse_freeze_config(_kwargs.get("freeze_config"))
    _validate_parameter_freezing_backend(model, mesh, freeze_config)
    fsdp2_active = (
        isinstance(strategy_config, FSDP2Config)
        and mesh.device_mesh is not None
        and fsdp2_sharding_enabled(mesh.device_mesh)
    )
    frozen_compute_dtype = _get_frozen_storage_compute_dtype(strategy_config, mesh) if fsdp2_active else None

    if isinstance(qat_quantizer, QAT):
        if isinstance(strategy_config, FSDP2Config):
            if strategy_config.autocast_dtype is not None:
                raise ValueError("LoRA QAT requires FSDP2 autocast_dtype=None")
            if (
                mesh.device_mesh is not None
                and not fsdp2_active
                and strategy_config.mp_policy is not None
                and strategy_config.mp_policy.param_dtype in (torch.float16, torch.bfloat16)
            ):
                raise ValueError(
                    "Unsharded FSDP2 enables autocast from mp_policy.param_dtype, which LoRA QAT does not support. "
                    "Set distributed.mp_policy.param_dtype=null and use matching model/adapter storage dtypes."
                )
        if mesh.tp_size > 1 or mesh.cp_size > 1 or mesh.pp_size > 1 or autopipeline is not None:
            raise ValueError("LoRA QAT requires TP=CP=PP=1 and no autopipeline")
        if isinstance(strategy_config, (MegatronFSDPConfig, DDPConfig)):
            raise ValueError("LoRA QAT does not support Megatron FSDP or DDP")
        if (mesh.dp_replicate_size or 1) > 1:
            raise ValueError("LoRA QAT does not support HSDP: dp_replicate_size must be 1")
        world_size = get_world_size_safe()
        if mesh.ep_size > 1:
            if mesh.ep_size != world_size or mesh.moe_mesh is None or mesh.moe_mesh.size() != world_size:
                raise ValueError("LoRA QAT EP requires ep_size=world_size; additional ep_shard is not verified")
            if not callable(parallelize_fn) and not (
                isinstance(model_wrapper, MeshContext) and model_wrapper.moe_parallel_config is not None
            ):
                raise ValueError("LoRA QAT EP requires the FSDP2 MoE parallelizer")
        elif parallelize_fn is not None:
            raise ValueError("LoRA QAT without EP requires FSDP2 sharding, not a custom parallelize_fn")
        if world_size > 1:
            if not isinstance(strategy_config, FSDP2Config) or mesh.device_mesh is None:
                raise ValueError("Multi-rank LoRA QAT requires an FSDP2 strategy and an explicit MeshContext")
            if mesh.dp_shard_size != world_size or mesh.device_mesh.size() != world_size:
                raise ValueError("Multi-rank LoRA QAT requires pure DP sharding: dp_shard_size=world_size")
            if model_wrapper.device_mesh is not mesh.device_mesh or model_wrapper.moe_mesh is not mesh.moe_mesh:
                raise ValueError("LoRA QAT requires the FSDP2 execution context and MeshContext to use the same meshes")

    # Create a checkpointer for loading base weights only. Keep consolidation disabled
    # so load-only infrastructure does not emit save/export warnings.
    ckpt_config = CheckpointingConfig(
        enabled=True,
        checkpoint_dir="",
        model_save_format="safetensors",
        model_cache_dir=cache_dir,
        model_repo_id=pretrained_model_name_or_path,
        save_consolidated=False,
        is_peft=peft_config is not None,
        load_metadata_with_gloo=load_metadata_with_gloo,
    )
    checkpointer = Checkpointer(
        ckpt_config,
        0,
        0,
        0,
        model_wrapper.moe_mesh if isinstance(model_wrapper, MeshContext) else getattr(model_wrapper, "moe_mesh", None),
        process_group=getattr(mesh, "process_group", None),
    )

    # Apply PEFT and lower precision if configured
    # When on meta device, wrap in init_empty_weights() so new LoRA modules are also on meta device
    # This allows copy operations between meta tensors to succeed (they're no-ops)
    mixed_experts = model.mixed_nvfp4_experts if isinstance(model, MixedNVFP4Checkpoint) else None
    if mixed_experts is not None and (
        peft_config is None
        or peft_config.expert_weight_format != "nvfp4"
        or not (pretrained_model_name_or_path and load_base_model)
    ):
        raise ValueError("The mixed NVFP4 checkpoint requires pretrained loading with peft.expert_weight_format=nvfp4")
    if peft_config is not None:
        # Packed-expert storage (mxfp4 / nvfp4) is sharded along the expert axis only: refuse the layouts
        # FSDP would otherwise apply to the packed tensors before any module is replaced.
        expert_weight_format = getattr(peft_config, "expert_weight_format", "unquantized")
        validate_packed_expert_topology(
            expert_weight_format,
            world_size=get_world_size_safe(),
            ep_size=mesh.ep_size,
            pp_size=mesh.pp_size,
        )
        if expert_weight_format == "nvfp4" and pretrained_model_name_or_path and load_base_model:
            # The packed experts are filled by the base load through the state-dict adapter; only a ModelOpt
            # NVFP4 (16-column block) export has the layout the adapter maps onto them.
            _validate_nvfp4_checkpoint(pretrained_model_name_or_path, cache_dir, mixed_experts=mixed_experts)
    if osft_config is not None:
        _validate_osft_support(peft_config, quantization_config, fp8_config, qat_quantizer, mesh, autopipeline)
    peft_ctx = init_empty_weights() if is_meta_device else nullcontext()
    with peft_ctx:
        model = _apply_peft_and_lower_precision(
            model, mesh.tp_size, autopipeline, peft_config, quantization_config, fp8_config, qat_quantizer
        )
        if osft_config is not None:
            apply_osft(model, osft_config)
    validate_nvfp4_resident_experts(
        model,
        device_mesh=mesh.device_mesh,
        ep_size=mesh.ep_size,
        pp_size=mesh.pp_size,
        loads_base_checkpoint=bool(pretrained_model_name_or_path and load_base_model),
    )
    # Experts that hold packed NVFP4 placeholders (te_nvfp4.resident_weights, or the PEFT conversion
    # above) are filled by the base load with the checkpoint packed expert tensors, unchanged.
    select_nvfp4_expert_storage_format(model)

    if isinstance(qat_quantizer, QAT) and get_world_size_safe() > 1:
        # Inspect the actual prepared modules, not architecture names or QAT
        # selectors: even untargeted experts participate in EP collectives.
        # QAT.prepare already rejects MXFP8 on LoRA modules, but does not gate
        # DeepEP/HybridEP or ordinary (non-LoRA) expert dispatchers.
        for name, module in model.named_modules():
            if (
                (isinstance(module, MoE) and not isinstance(module.experts, GroupedExperts))
                or isinstance(module, GroupedExpertsDeepEP)
                or (isinstance(module, GroupedExperts) and (module.use_torch_mm or module.use_mxfp8))
            ):
                raise ValueError(
                    f"{name}: multi-rank LoRA QAT requires dispatcher='torch', experts='torch' "
                    "(GroupedExperts reference loop); DeepEP/HybridEP and grouped-MM backends are not verified"
                )

    # Inject TE attention into HF models when requested.
    # Done after PEFT (so projection shapes are final) and before sharding
    # (so TE modules are included in the FSDP unit).
    if inject_te_attention and not _uses_te_attention(model):
        from nemo_automodel._transformers.te_attention import inject_te_attention as _inject_te

        _inject_te(model)

    # Resolve exact parameter names while the complete, unwrapped model is still present.
    # Storage must be prepared before either loading branch can copy checkpoint values.
    _prepare_trainability_before_sharding(
        model,
        peft_enabled=peft_config is not None,
        freeze_config=freeze_config,
        frozen_compute_dtype=frozen_compute_dtype,
        strict=True,
    )

    # When no PP and no TP, load checkpoint first (unwrapped model) so weights and dtypes come from
    # the checkpoint; then apply FSDP. With TP>1 we must shard first and load after so all ranks
    # stay in sync (load-before-shard can cause NCCL collective mismatch). With PP we shard first
    # (each stage has different layers).
    # Skip load-before-shard for PEFT: base load into unwrapped PEFT then later adapter load
    # after shard can leave base/adapter out of sync (e.g. key/device mismatch). Use the
    # post-shard load path so base and adapter load in the same way as multi-GPU.
    need_checkpoint_load = bool(pretrained_model_name_or_path and load_base_model)
    load_before_shard = _should_load_before_shard(
        autopipeline=autopipeline,
        tp_size=mesh.tp_size,
        ep_size=mesh.ep_size,
        # FSDP shards across the combined DP-shard and CP mesh.
        dp_shard_size=mesh.dp_shard_size * mesh.cp_size,
        pretrained_model_name_or_path=pretrained_model_name_or_path,
        load_base_model=load_base_model,
        peft_config=peft_config,
    )

    checkpoint_already_loaded = False
    if load_before_shard:
        try:
            if weights_already_loaded:
                # HF's from_pretrained already populated the weights during model init.
                # Still call load_base_model with load_base_model=False to
                # handle weight tying
                checkpointer.load_base_model(
                    model, device, cache_dir, pretrained_model_name_or_path, load_base_model=False
                )
            else:
                # Only meta-device models need their parameter shells materialized first.
                if is_meta_device:
                    lora_a_init = getattr(peft_config, "lora_A_init", None)
                    checkpointer.initialize_model_weights(model, device, peft_init_method=lora_a_init)
                checkpointer.load_base_model(
                    model,
                    device,
                    cache_dir,
                    pretrained_model_name_or_path,
                    load_base_model=load_base_model,
                )
            checkpoint_already_loaded = True
        finally:
            checkpointer.close()

    # hold a list copy of the model state dict keys before any parallelization. To be used during checkpoint saving in safetensors format.
    state_dict_adapter = getattr(model, "state_dict_adapter", None)
    get_hf_state_dict_keys = getattr(state_dict_adapter, "get_hf_state_dict_keys", None)
    if get_hf_state_dict_keys is not None:
        pre_shard_hf_state_dict_keys = get_hf_state_dict_keys(model.state_dict())
    else:
        pre_shard_hf_state_dict_keys = [
            key
            for key in _maybe_adapt_state_dict_to_hf(model, model.state_dict(), quantization=False)
            if not key.endswith("_extra_state")
        ]

    # Rebind trainability after model surgery and before DDP/FSDP capture.
    if osft_config is not None:
        # HF exports carry the merged dense ``weight`` of each OSFT layer, never its factors.
        pre_shard_hf_state_dict_keys = [k for k in pre_shard_hf_state_dict_keys if OSFT_KEY_MARKER not in k]

    if isinstance(strategy_config, FSDP2Config) and peft_config is not None and quantization_config is None:
        prepare_frozen_parameters_for_sharding(
            model,
            _get_frozen_storage_compute_dtype(strategy_config, mesh),
            keep_storage=packed_expert_parameters(model),
        )
    reapply_trainability = partial(
        _prepare_trainability_before_sharding,
        peft_enabled=peft_config is not None,
        freeze_config=freeze_config,
        frozen_compute_dtype=frozen_compute_dtype,
        strict=False,
    )

    # NemotronOmni RADIO: opt into the fused SDPA path on ViT attention blocks.
    enable_radio_vit_fused_attn(model)

    # Loss function check
    if not _supports_logits_to_keep(model) and not isinstance(loss_fn, MaskedCrossEntropy):
        loss_fn = MaskedCrossEntropy()

    # Apply pipeline parallelism if configured. This is the outermost parallelization.
    # Note: AutoPipeline takes care of applying PP + EP + FSDP. _shard_ep_fsdp will take care of applying EP + FSDP if no PP.
    mfsdp_param_attrs = None
    if autopipeline is not None:
        model = _shard_pp(autopipeline, model, loss_fn, parallelize_fn, reapply_trainability)
        for part in model.parts:
            setattr(part, "_pre_shard_hf_state_dict_keys", pre_shard_hf_state_dict_keys)
    else:
        model = _shard_ep_fsdp(model, model_wrapper, parallelize_fn, mesh, reapply_trainability)
        # Megatron-FSDP stamps load-bearing per-parameter state (owning-model back-ref,
        # tied-weight ``_is_shared`` marker, ``orig_param`` and friends) during wrapping.
        # The lm-head re-tie and post-wrap checkpoint reload below rebuild Parameter
        # objects and drop that state; snapshot it now and re-apply it afterwards.
        mfsdp_param_attrs = snapshot_distributed_param_attrs(model)
        _ensure_tied_lm_heads(model)
        if compile_config is not None and not isinstance(strategy_config, FSDP2Config):
            model = compile_model(model, compile_config)
        if isinstance(strategy_config, FSDP2Config) and isinstance(model_wrapper, MeshContext):
            model_parts = model.parts if hasattr(model, "parts") else [model]
            for mp in model_parts:
                compile_parallelized_model(mp, model_wrapper)
        elif isinstance(strategy_config, FSDP2Config) and hasattr(model_wrapper, "maybe_compile"):
            model_parts = model.parts if hasattr(model, "parts") else [model]
            for mp in model_parts:
                model_wrapper.maybe_compile(mp)
        if isinstance(strategy_config, DDPConfig):
            ddp_model = getattr(model, "module", model)
            setattr(ddp_model, "_pre_shard_hf_state_dict_keys", pre_shard_hf_state_dict_keys)
        else:
            setattr(model, "_pre_shard_hf_state_dict_keys", pre_shard_hf_state_dict_keys)

    _validate_safe_moe_tp_weight_source(
        model,
        checkpoint_source_available=bool(need_checkpoint_load or checkpoint_already_loaded or weights_already_loaded),
        peft_config=peft_config,
    )

    # Materialize meta-device parameters and initialize weights after sharding.
    # This is needed for both from_pretrained (before checkpoint loading overwrites)
    # and from_config (where this is the only weight initialization).
    # Skipped when load_before_shard already handled materialization + init.
    need_materialize = (
        is_meta_device
        and not load_before_shard
        and any(
            [
                get_world_size_safe() == 1,
                parallelize_fn is not None and get_world_size_safe() > 1,
                isinstance(model_wrapper, MeshContext) or callable(getattr(model_wrapper, "parallelize", None)),
            ]
        )
    )
    # When FSDP2 CPU offload is enabled, params must be materialized on CPU —
    # FSDP2 manages GPU placement itself during forward/backward.
    _has_cpu_offload = isinstance(strategy_config, FSDP2Config) and strategy_config.offload_policy is not None
    if need_materialize:
        init_device = torch.device("cpu") if _has_cpu_offload else device
        model_parts = model.parts if hasattr(model, "parts") else [model]
        lora_a_init = getattr(peft_config, "lora_A_init", None)
        for mp in model_parts:
            if autopipeline is not None and load_base_model:
                # PP stages own different modules, so HF random initialization can issue
                # a different number of DTensor RNG collectives on each stage. Every
                # parameter is about to be populated from the pretrained checkpoint.
                mp._skip_init_weights_on_load = True
            checkpointer.initialize_model_weights(mp, init_device, peft_init_method=lora_a_init)

    # Load the checkpoint if pretrained weights are needed and weren't already loaded
    # (e.g., by HF's from_pretrained on a real device, which also handles BnB
    # quantization atomically).  Decoupled from the meta-device materialization
    # decision so that changes to the meta-device policy cannot silently skip loading.
    should_load_checkpoint = need_checkpoint_load and not checkpoint_already_loaded and not weights_already_loaded
    if should_load_checkpoint:
        try:
            model_parts = model.parts if hasattr(model, "parts") else [model]
            for mp in model_parts:
                checkpointer.load_base_model(
                    mp,
                    device,
                    cache_dir,
                    pretrained_model_name_or_path,
                    load_base_model=load_base_model,
                )
        finally:
            checkpointer.close()

    _verify_safe_moe_tp_weights_loaded(
        model,
        checkpoint_loaded=bool(checkpoint_already_loaded or weights_already_loaded or should_load_checkpoint),
    )

    if osft_config is not None:
        # Pipeline parallelism is rejected above, so there is a single model part (DDP-wrapped or not).
        initialize_osft(getattr(model, "module", model))

    # Checkpoint loading can perform another round of parameter replacement, so
    # re-resolve once more on the final model parts before optimizer construction.
    trainability_models: list[torch.nn.Module]
    if hasattr(model, "parts"):
        trainability_models = list(model.parts)
    elif isinstance(strategy_config, (DDPConfig, MegatronFSDPConfig)):
        trainability_models = [getattr(model, "module", model)]
    else:
        trainability_models = [model]
    for mp in trainability_models:
        _apply_trainability_policy(mp, peft_enabled=peft_config is not None, freeze_config=freeze_config, strict=False)
    if peft_config is not None or freeze_config is not None:
        if not any(param.requires_grad for mp in trainability_models for param in mp.parameters()):
            logger.warning(
                "The configured trainability policy left no trainable parameters; "
                "check freeze_config and the PEFT configuration."
            )
    if peft_config is not None:
        # Modules freeze_config unfreezes next to LoRA are saved whole with the adapter;
        # reject layouts the adapter checkpoint cannot restore before training starts.
        for mp in trainability_models:
            validate_peft_trainable_modules(mp)

    if autopipeline is None:
        print_trainable_parameters(model)  # Once model's been sharded
        # Ensure model is on the correct device.
        # Skip only when params are actually sharded (any DTensor in the model)
        # AND the checkpoint was loaded post-shard. Calling model.to(device) on
        # sharded params triggers FSDP's reset_sharded_param, which fails on
        # tied parameters (e.g. lm_head/embed_tokens with TP>1).
        # See: https://github.com/pytorch/pytorch/issues/151085
        # In unsharded cases (single-GPU, DDP, or any combination of TP/DP/CP/EP
        # that left params as plain tensors), model.to(device) must still run so
        # that persistent buffers not present in the checkpoint (e.g. Gemma4's
        # Gemma4ClippableLinear input_min/max, Gemma4TextDecoderLayer
        # layer_scalar) reach the GPU.
        from torch.distributed.tensor import DTensor

        has_sharded_params = any(isinstance(p, DTensor) for p in model.parameters())
        # Skip model.to(device) when CPU offload is on — FSDP2 expects params on
        # CPU and moves them to GPU during forward/backward itself.
        if not _has_cpu_offload and not (should_load_checkpoint and has_sharded_params):
            try:
                model.to(device, non_blocking=True)
            except NotImplementedError as e:
                if "Cannot copy out of meta tensor" in str(e):
                    logger.warning(
                        "model.to(device) failed (meta tensors); using model.to_empty(device=device) instead."
                    )
                    model.to_empty(device=device)
                else:
                    raise

    # Configure dense attention parallelism. Transformer Engine must know its
    # TP head partition even without CP; for CP, TE owns THD communication while
    # SDPA uses DTensor context-parallel hooks.
    # These hooks strip attention_mask and set is_causal=True on self_attn modules
    # so that SDPA handles causal masking internally (compatible with DTensor sharding).
    #
    # MoE models (ep_size > 1) get their full CP setup from the MoE parallelizer's
    # apply_cp (via _shard_ep_fsdp): TE attention -> its own CP group; model-owned
    # attention (e.g. Gemma4's ring) -> setup_cp_attention. Re-running this dense
    # pass for them is not just redundant -- it would mask-strip their vision tower
    # and clobber the model-owned ring (the original double-apply bug). Non-TE MoE
    # is not excluded by the _uses_te_attention check, so gate on ep_size: only
    # dense (non-MoE) models need this pass.
    uses_te_attention = _uses_te_attention(model) if mesh.cp_size > 1 or mesh.tp_size > 1 else False
    uses_thd_only_te_attention = _uses_thd_only_te_attention(model) if uses_te_attention else False
    if mesh.ep_size <= 1 and (mesh.cp_size > 1 or (mesh.tp_size > 1 and uses_thd_only_te_attention)):
        from nemo_automodel.components.distributed.context_parallel.utils import (
            attach_context_parallel_hooks,
            attach_cp_sdpa_hooks,
            attach_te_context_parallel,
        )

        model_parts = model.parts if hasattr(model, "parts") else [model]
        if uses_te_attention:
            cp_mesh = mesh.device_mesh["cp"] if mesh.cp_size > 1 else None
            tp_mesh = mesh.device_mesh["tp"] if mesh.tp_size > 1 else None
            configured = sum(attach_te_context_parallel(mp, cp_mesh, tp_mesh) for mp in model_parts)
            if configured == 0:
                raise ValueError(
                    "Tensor or context parallelism selected Transformer Engine attention, but no "
                    "DotProductAttention modules were found on the model."
                )
        if mesh.cp_size > 1 and (not uses_te_attention or uses_thd_only_te_attention):
            is_compile_enabled = isinstance(strategy_config, FSDP2Config) and strategy_config.enable_compile
            cp_mesh = mesh.device_mesh["cp"] if is_compile_enabled else None
            for mp in model_parts:
                attach_context_parallel_hooks(mp)
                if is_compile_enabled:
                    attach_cp_sdpa_hooks(mp, cp_mesh)

    # Frozen submodules (e.g. a frozen vision tower) either land in the root FSDP unit
    # (sharded) or are excluded from wrapping, depending on the model/parallelizer. In
    # both cases FSDP mixed precision never casts their buffers, and an excluded frozen
    # module also keeps its storage-dtype params. Under fp32 master weights + bf16 compute
    # that leaves frozen fp32 tensors feeding bf16 trainable modules -> dtype-mismatch
    # matmul at the seam. Cast frozen params/buffers to the compute dtype so the whole
    # forward runs uniformly. Freeze configuration only controls requires_grad; trainable
    # parameters keep their storage dtype (compute dtype is owned by autocast or the
    # distributed mixed-precision policy). No-op for pure-fp32 / pure-bf16 runs and when
    # no mp_policy is available (DDP/PP).
    mp_policy = getattr(strategy_config, "mp_policy", None)
    if mp_policy is None:
        mp_policy = getattr(model_wrapper, "mp_policy", None)
    compute_dtype = getattr(mp_policy, "param_dtype", None)
    # One-rank FSDP2 has no mixed-precision wrappers: retain uniform storage for
    # explicit parameter freezes instead of introducing a plain-tensor dtype seam.
    if (
        freeze_config is not None
        and (freeze_config.freeze_parameters or freeze_config.unfreeze_parameters)
        and not fsdp2_active
    ):
        compute_dtype = None
    if compute_dtype is not None:
        for mp in model.parts if hasattr(model, "parts") else [model]:
            # OSFT layers own frozen and trainable factors; keep all of them in the master dtype.
            cast_frozen_modules_to_compute_dtype(
                mp, compute_dtype, keep_storage=packed_expert_parameters(mp) | osft_parameters(mp)
            )

    # Re-apply the Megatron-FSDP per-parameter state dropped by the lm-head re-tie and
    # post-wrap checkpoint reload, so the deferred optimizer registration and first
    # backward see the same distributed-parameter attributes the combined entry point does.
    restore_distributed_param_attrs(model, mfsdp_param_attrs)

    model = _apply_runtime_compatibility_fixes(model)
    synchronized_tp_replicas = broadcast_tp_replicas(
        model.parts if hasattr(model, "parts") else [model],
        mesh.device_mesh,
    )
    if synchronized_tp_replicas:
        logger.info("Synchronized %d replicated tensors across TP ranks", synchronized_tp_replicas)
    return model
