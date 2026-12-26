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

"""
NeMo Auto Diffusion Pipeline - Unified pipeline wrapper for all diffusion models.

This module provides a single pipeline class that handles:
- Loading from pretrained weights (finetuning) via DiffusionPipeline auto-detection
- Loading from config with random weights (pretraining) via YAML-specified transformer class
- FSDP2/DDP parallelization for distributed training
- Gradient checkpointing for memory efficiency

Usage:
    # Finetuning (from_pretrained) - no pipeline_spec needed
    pipe = NeMoAutoDiffusionPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-dev",
        load_for_training=True,
        mesh_context=mesh_context,
    )

    # Pretraining (from_config) - pipeline_spec required in YAML
    pipe = NeMoAutoDiffusionPipeline.from_config(
        "black-forest-labs/FLUX.1-dev",
        pipeline_spec={
            "transformer_cls": "FluxTransformer2DModel",
            "subfolder": "transformer",
        },
        mesh_context=mesh_context,
    )
"""

import json
import logging
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable

import torch
import torch.nn as nn

from nemo_automodel._diffusers._hf_cache import resolve_diffusion_model_dir
from nemo_automodel._diffusers.parallelization import attach_parallelizer
from nemo_automodel.components.distributed import MeshContext
from nemo_automodel.components.distributed.config import DDPConfig, FSDP2Config
from nemo_automodel.components.distributed.model_parallelizer import (
    compile_parallelized_model,
    parallelize_model,
)
from nemo_automodel.components.models.common.utils import row_padded_te_linear_cls
from nemo_automodel.shared.import_utils import safe_import_te
from nemo_automodel.shared.utils import dtype_from_str

if TYPE_CHECKING:
    from diffusers import ModularPipeline


# diffusers is an optional dependency
try:
    from diffusers import DiffusionPipeline

    DIFFUSERS_AVAILABLE = True
except Exception:
    DIFFUSERS_AVAILABLE = False
    DiffusionPipeline = object


logger = logging.getLogger(__name__)


@dataclass
class PipelineSpec:
    """
    YAML-driven specification for loading a diffusion pipeline.

    This is required for from_config (pretraining with random weights).
    Not needed for from_pretrained (finetuning).

    Example YAML:
        pipeline_spec:
            transformer_cls: "FluxTransformer2DModel"
            pipeline_cls: "FluxPipeline"  # Optional
            subfolder: "transformer"
            load_full_pipeline: false
    """

    # Required for from_config: transformer class name from diffusers
    transformer_cls: str = ""

    # Optional: full pipeline class name (for loading VAE, text encoders, etc.)
    pipeline_cls: str | None = None

    # Subfolder for transformer weights in HF repo
    subfolder: str = "transformer"

    # For from_config: whether to load full pipeline or just transformer
    load_full_pipeline: bool = False

    # Training optimizations
    low_cpu_mem_usage: bool = True

    @classmethod
    def from_dict(cls, d: Dict[str, Any] | None) -> "PipelineSpec":
        """Create PipelineSpec from YAML dict."""
        if d is None:
            return cls()
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in known_fields}
        return cls(**filtered)

    def validate_for_from_config(self):
        """Validate spec has required fields for from_config."""
        if not self.transformer_cls:
            raise ValueError(
                "pipeline_spec.transformer_cls is required for from_config. "
                "Example YAML:\n"
                "  pipeline_spec:\n"
                "    transformer_cls: 'FluxTransformer2DModel'\n"
                "    subfolder: 'transformer'"
            )


def _import_diffusers_class(class_name: str):
    """Dynamically import a class from diffusers by name."""
    import diffusers

    if not hasattr(diffusers, class_name):
        raise ImportError(
            f"Class '{class_name}' not found in diffusers. Check pipeline_spec.transformer_cls in your YAML config."
        )
    return getattr(diffusers, class_name)


def _index_transformer_class(index_path: str) -> tuple[str, type]:
    """Diffusers class named by the ``transformer`` entry of a pipeline index file.

    Args:
        index_path: Path to a ``model_index.json`` or ``modular_model_index.json``.

    Returns:
        The class name as the index gives it, and the diffusers transformer class.

    Raises:
        ValueError: If the index has no valid ``transformer`` entry or the entry does not
            name a diffusers class.
    """
    with open(index_path) as f:
        index = json.load(f)

    entry = index.get("transformer")
    if not isinstance(entry, (list, tuple)) or len(entry) < 2:
        raise ValueError(
            f"Checkpoint index {index_path} has no valid 'transformer' entry; "
            "cannot determine the transformer class to load."
        )
    library, class_name = entry[0], entry[1]
    if library != "diffusers":
        raise ValueError(
            f"Checkpoint transformer entry points at library {library!r}; only diffusers "
            "transformer classes are supported."
        )
    return class_name, _import_diffusers_class(class_name)


def _load_modular_transformer(
    model_dir: str,
    torch_dtype: torch.dtype,
    config_overrides: "dict[str, ConfigFieldValue] | None" = None,
    **kwargs,
) -> "NeMoAutoDiffusionPipeline":
    """Load only the denoiser transformer from a modular diffusers checkpoint.

    Modular pipelines (``modular_model_index.json``) have no classic pipeline
    class, so ``DiffusionPipeline.from_pretrained`` cannot auto-detect them.
    Training only needs the transformer, so this resolves the transformer class
    from the modular index and loads just the ``transformer/`` subfolder into a
    minimal ``NeMoAutoDiffusionPipeline`` wrapper.

    Args:
        model_dir: Local snapshot directory containing ``modular_model_index.json``
            and a ``transformer/`` subfolder.
        torch_dtype: Parameter dtype passed to the transformer's ``from_pretrained``.
        config_overrides: Optional config kwargs forwarded to the transformer's
            ``from_pretrained`` to override saved config values (e.g. Flux3's
            ``gen_type``/``cond_type`` mode selection for partial loading).
        **kwargs: Additional arguments forwarded to the transformer's
            ``from_pretrained`` (e.g. ``low_cpu_mem_usage``).

    Returns:
        NeMoAutoDiffusionPipeline wrapping the loaded transformer.

    Raises:
        ValueError: If the modular index has no ``transformer`` entry or the
            entry does not name a diffusers class.
    """
    class_name, transformer_cls = _index_transformer_class(os.path.join(model_dir, "modular_model_index.json"))
    logger.info("[INFO] Loading modular checkpoint transformer %s from %s", class_name, model_dir)
    if config_overrides:
        logger.info("[INFO] Transformer config overrides: %s", config_overrides)
    transformer = transformer_cls.from_pretrained(
        model_dir,
        subfolder="transformer",
        torch_dtype=torch_dtype,
        **(config_overrides or {}),
        **kwargs,
    )
    return NeMoAutoDiffusionPipeline(transformer=transformer)


_HUB_SNAPSHOT_KWARGS = ("revision", "cache_dir", "local_files_only", "token", "force_download")
# Loading options DiffusionPipeline.from_pretrained passes unchanged to each model it loads; a
# transformer loaded from transformer_subfolder receives them too.
_MODEL_LOAD_KWARGS = ("use_safetensors", "low_cpu_mem_usage", "disable_mmap", "use_flashpack")
# Arguments DiffusionPipeline.from_pretrained resolves per component, and `transformer` itself; not
# supported with transformer_subfolder, rather than silently not applied to its transformer.
_PER_COMPONENT_LOAD_KWARGS = (
    "device_map",
    "dtype",
    "max_memory",
    "offload_folder",
    "offload_state_dict",
    "quantization_config",
    "transformer",
    "variant",
)


def _load_modular_pipeline(
    model_dir: str,
    torch_dtype: torch.dtype | str | None,
    *,
    cache_dir: str | Path | None = None,
    local_files_only: bool | None = None,
    token: str | bool | None = None,
    force_download: bool | None = None,
    **kwargs: Any,
) -> "ModularPipeline":
    """Load a modular pipeline, pinning unpinned local components to ``model_dir`` on diffusers<0.41.

    diffusers<0.41 keeps the Hub repo ID with ``revision=None`` on component specs, so
    ``load_components()`` resolves the default branch instead of the local snapshot or copy.
    External and pinned components inherit Hub access options, never the parent repo's revision.
    Components at a repo root load from the repo and revision the index names (see below).
    """
    import diffusers
    from diffusers import ModularPipeline
    from packaging.version import Version

    hub_access = {
        key: value
        for key, value in (
            ("cache_dir", cache_dir),
            ("local_files_only", local_files_only),
            ("token", token),
            ("force_download", force_download),
        )
        if value is not None
    }
    kwargs.update(hub_access)
    pipe = ModularPipeline.from_pretrained(model_dir, **kwargs)

    # A pipeline keeps its own components in subfolders, so a component at a repo root (empty
    # subfolder) comes from another repo, like FLUX.3's prompt upsampler from
    # black-forest-labs/flux-3-image-klein-pup. diffusers>=0.41 still binds it to model_dir when
    # that root holds any weight file (FLUX.3 klein-base keeps BFL-format model.safetensors there).
    model_path = Path(model_dir)
    index = json.loads((model_path / "modular_model_index.json").read_text())
    root_specs = {
        name: entry[2]
        for name, entry in index.items()
        if isinstance(entry, list)
        and len(entry) == 3
        and not entry[2].get("subfolder")
        and entry[2].get("pretrained_model_name_or_path")
    }
    component_paths = {name: spec["pretrained_model_name_or_path"] for name, spec in root_specs.items()}
    component_revisions = {name: spec.get("revision") for name, spec in root_specs.items()}

    # diffusers 0.40 added `dtype` and deprecated `torch_dtype` (removed in 1.0);
    # diffusers 0.41 added local-component resolution in `ModularPipeline.__init__`.
    # Remove both branches once pyproject.toml requires diffusers>=0.41.
    diffusers_version = Version(diffusers.__version__)
    if diffusers_version < Version("0.41.0"):
        for name in pipe.pretrained_component_names:
            spec = pipe.get_component_spec(name)
            if (
                spec.revision is None
                and spec.pretrained_model_name_or_path
                and spec.subfolder
                and (model_path / spec.subfolder).is_dir()
            ):
                component_paths[name] = model_dir

    dtype_key = "dtype" if diffusers_version >= Version("0.40.0") else "torch_dtype"
    # The FLUX.3 image VAE was trained in FP32. Keep that precision
    # while loading the denoiser and text encoder in the requested dtype.
    pipe.load_components(
        **hub_access,
        **{dtype_key: {"default": torch_dtype, "vae": torch.float32}},
        pretrained_model_name_or_path=component_paths,
        revision=component_revisions,
    )
    return pipe


def _choose_device(device: torch.device | None) -> torch.device:
    """Choose device, defaulting to CUDA with LOCAL_RANK if available."""
    if device is not None:
        return device
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


def _iter_pipeline_modules(pipe) -> Iterable[tuple[str, nn.Module]]:
    """Iterate over nn.Module components in a pipeline."""
    # Prefer Diffusers' components registry when available
    if hasattr(pipe, "components") and isinstance(pipe.components, dict):
        for name, value in pipe.components.items():
            if isinstance(value, nn.Module):
                yield name, value
        return

    # Fallback: inspect attributes
    for name in dir(pipe):
        if name.startswith("_"):
            continue
        try:
            value = getattr(pipe, name)
        except Exception:
            continue
        if isinstance(value, nn.Module):
            yield name, value


def _move_module_to_device(module: nn.Module, device: torch.device, torch_dtype: Any) -> None:
    """Move module to device with specified dtype."""
    dtype: torch.dtype | None
    if torch_dtype == "auto":
        dtype = None
    else:
        dtype = dtype_from_str(torch_dtype) if isinstance(torch_dtype, str) else torch_dtype
    if dtype is not None:
        module.to(device=device, dtype=dtype)
    else:
        module.to(device=device)


def _select_active_transformer(pipe, active_transformer: str) -> None:
    """Keep only the chosen transformer on a two-transformer pipeline.

    Two-stage diffusion pipelines (Wan2.2 T2V-A14B) register both
    ``transformer`` (high-noise) and ``transformer_2`` (low-noise). Finetuning
    only needs one at a time. This helper swaps the chosen one into
    ``pipe.transformer`` and nulls the other so subsequent device placement,
    LoRA injection, and FSDP2 wrapping only touch the active model.

    Args:
        pipe: A diffusers pipeline that may expose ``transformer_2``.
        active_transformer: Either ``"transformer"`` or ``"transformer_2"``.

    Raises:
        ValueError: If ``active_transformer`` is unrecognized.
        AttributeError: If ``active_transformer="transformer_2"`` but the pipeline
            has no ``transformer_2`` attribute (model is not a two-stage variant).
    """
    if active_transformer not in ("transformer", "transformer_2"):
        raise ValueError(f"active_transformer must be 'transformer' or 'transformer_2', got {active_transformer!r}")

    has_t2 = getattr(pipe, "transformer_2", None) is not None
    if active_transformer == "transformer_2":
        if not has_t2:
            raise AttributeError(
                "active_transformer='transformer_2' requested but the loaded pipeline "
                "has no transformer_2 attribute. This option is for two-stage models like "
                "Wan2.2-T2V-A14B."
            )
        # Move transformer_2 into the transformer slot and free the old one.
        old_transformer = pipe.transformer
        pipe.transformer = pipe.transformer_2
        pipe.transformer_2 = None
        del old_transformer
        logger.info("[INFO] Selected transformer_2 as active transformer (low-noise stage)")
    else:
        if has_t2:
            pipe.transformer_2 = None
            logger.info("[INFO] Selected transformer as active transformer (high-noise stage); freed transformer_2")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _ensure_params_trainable(module: nn.Module, module_name: str | None = None) -> int:
    """
    Ensure that all parameters in the given module are trainable.

    Returns the number of parameters marked trainable.
    """
    num_trainable_parameters = 0
    for parameter in module.parameters():
        parameter.requires_grad = True
        num_trainable_parameters += parameter.numel()
    if module_name is None:
        module_name = module.__class__.__name__
    logger.info("[Trainable] %s: %s parameters set requires_grad=True", module_name, f"{num_trainable_parameters:,}")
    return num_trainable_parameters


def _is_fp8_training_safe_linear(name: str, linear: nn.Linear, fp8_exclude: tuple[str, ...] = ()) -> bool:
    """Return whether a Linear has shapes that are safe for FP8 training kernels.

    Args:
        name: Fully qualified module name inside the transformer.
        linear: The linear layer to check.
        fp8_exclude: Name fragments; a Linear whose name contains any of them stays in high precision.
    """
    if linear.weight.shape[0] % 16 != 0 or linear.weight.shape[1] % 16 != 0:
        return False
    if any(fragment in name for fragment in fp8_exclude):
        return False
    if name.startswith(("time_text_embed.", "norm_out.")):
        return False
    if name.endswith(".linear") and any(norm_name in name for norm_name in (".norm.", ".norm1.", ".norm1_context.")):
        return False
    return True


def _replace_linear_with_transformer_engine(
    module: nn.Module,
    module_name: str,
    *,
    fp8_safe_only: bool = False,
    fp8_exclude: tuple[str, ...] = (),
) -> int:
    """Replace torch Linear modules with Transformer Engine Linear modules."""
    has_te, transformer_engine = safe_import_te()
    if not has_te:
        raise ImportError("model.transformer_engine_linear=true requires transformer_engine.pytorch to be importable")

    te_linear_cls = transformer_engine.pytorch.Linear
    # Under FP8 the row count must be FP8-friendly; pad it inside each converted linear instead of in the model.
    converted_linear_cls = row_padded_te_linear_cls(te_linear_cls) if fp8_safe_only else te_linear_cls
    converted = 0
    skipped = 0

    def replace_children(parent: nn.Module, prefix: str = "") -> None:
        nonlocal converted, skipped
        for child_name, child in list(parent.named_children()):
            child_fqn = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear):
                if fp8_safe_only and not _is_fp8_training_safe_linear(child_fqn, child, fp8_exclude):
                    skipped += 1
                    logger.info(
                        "[TE] Keeping %s.%s as torch.nn.Linear (not FP8-eligible); weight shape=%s",
                        module_name,
                        child_fqn,
                        tuple(child.weight.shape),
                    )
                    continue
                te_linear = converted_linear_cls(
                    child.in_features,
                    child.out_features,
                    bias=child.bias is not None,
                    device=child.weight.device,
                    params_dtype=child.weight.dtype,
                )
                te_linear.train(child.training)
                with torch.no_grad():
                    te_linear.weight.copy_(child.weight)
                    te_linear.weight.requires_grad_(child.weight.requires_grad)
                    if child.bias is not None:
                        te_linear.bias.copy_(child.bias)
                        te_linear.bias.requires_grad_(child.bias.requires_grad)
                setattr(parent, child_name, te_linear)
                converted += 1
            elif not isinstance(child, te_linear_cls):
                replace_children(child, child_fqn)

    replace_children(module)
    logger.info(
        "[TE] Replaced %d torch.nn.Linear modules with Transformer Engine Linear in %s; skipped=%d fp8_safe_only=%s",
        converted,
        module_name,
        skipped,
        fp8_safe_only,
    )
    return converted


def _remove_child_module(parent: nn.Module, child_name: str) -> int:
    """Remove a child module and return the number of parameters it owned."""
    child = getattr(parent, child_name, None)
    if not isinstance(child, nn.Module):
        return 0

    parameter_count = sum(parameter.numel() for parameter in child.parameters())
    delattr(parent, child_name)
    return parameter_count


def _compact_fused_qkv_projection_modules(module: nn.Module, module_name: str) -> tuple[int, int]:
    """Remove original projection modules that are unused after Diffusers QKV fusion."""
    removed_modules = 0
    removed_parameters = 0

    for child in list(module.modules()):
        if not getattr(child, "fused_projections", False):
            continue

        if hasattr(child, "to_qkv"):
            for projection_name in ("to_q", "to_k", "to_v"):
                parameter_count = _remove_child_module(child, projection_name)
                if parameter_count:
                    removed_modules += 1
                    removed_parameters += parameter_count

        if hasattr(child, "to_added_qkv"):
            for projection_name in ("add_q_proj", "add_k_proj", "add_v_proj"):
                parameter_count = _remove_child_module(child, projection_name)
                if parameter_count:
                    removed_modules += 1
                    removed_parameters += parameter_count

    logger.info(
        "[QKV] Removed %d original projection modules with %s parameters after fused QKV setup in %s",
        removed_modules,
        f"{removed_parameters:,}",
        module_name,
    )
    return removed_modules, removed_parameters


def _fuse_transformer_qkv_projections(module: nn.Module, module_name: str, *, compact: bool = False) -> int:
    """Fuse Diffusers attention QKV projections when the transformer exposes that hook."""
    if not hasattr(module, "fuse_qkv_projections"):
        raise AttributeError(f"model.fuse_qkv_projections=true requires {module_name} to expose fuse_qkv_projections()")

    module.fuse_qkv_projections()
    fused = sum(1 for child in module.modules() if getattr(child, "fused_projections", False))
    logger.info("[QKV] Fused QKV projections for %d attention modules in %s", fused, module_name)
    if compact:
        _compact_fused_qkv_projection_modules(module, module_name)
    return fused


def _enable_context_parallel(
    module: nn.Module,
    module_name: str,
    mesh_context: MeshContext,
) -> None:
    """Enable diffusers context parallelism on a transformer before FSDP2 sharding.

    Registers diffusers' CP hooks (sequence-dim input split / output gather driven by
    the model's ``_cp_plan``) on *module*, reusing the ``cp`` axis of the FSDP2 device
    mesh instead of letting diffusers initialize a second world mesh. Must run before
    ``ModelParallelizer.parallelize`` so hooks and FSDP2 wrapping compose on the same modules.

    Args:
        module: The diffusers transformer to enable CP on. Must expose
            ``enable_parallelism`` and define a ``_cp_plan``.
        module_name: Component name, for error messages.
        mesh_context: Resolved topology and policy. Its device mesh provides the
            ``cp`` axis and its CP split defaults to pure Ulysses.

    Raises:
        ValueError: If the strategy is not FSDP2, the ring/ulysses split does not
            multiply to ``cp_size``, ``cp_ring_degree > 2`` (``TemplatedRingAttention.backward``
            permutes K/V gradients in the wrong direction for ``ring_degree >= 3``,
            ``huggingface/diffusers#15510``), ``cp_ring_degree > 1`` is combined with
            ``activation_checkpointing`` (repeated ``ctx.saved_tensors`` unpack raises
            ``CheckpointError``, ``huggingface/diffusers#15687``), or the model has no ``_cp_plan``.
    """
    if not isinstance(mesh_context.strategy_config, FSDP2Config):
        raise ValueError("Context parallelism requires FSDP2; DDP is not supported.")

    cp_size = mesh_context.cp_size
    ring_degree = mesh_context.cp_ring_degree
    ulysses_degree = mesh_context.cp_ulysses_degree
    if ulysses_degree is None:
        ulysses_degree = cp_size // ring_degree if ring_degree else 0
    if ring_degree < 1 or ulysses_degree < 1 or ring_degree * ulysses_degree != cp_size:
        raise ValueError(
            f"cp_ring_degree ({ring_degree}) * cp_ulysses_degree ({ulysses_degree}) must equal cp_size ({cp_size})."
        )
    if ring_degree > 2:
        raise ValueError(
            f"cp_ring_degree={ring_degree} (> 2) is not supported for training: diffusers' "
            "TemplatedRingAttention.backward permutes the K/V gradient accumulator in the wrong "
            "direction for ring_degree >= 3, producing incorrect dK/dV gradients "
            "(huggingface/diffusers#15510). Use cp_ring_degree <= 2 (pure Ulysses or ring=2 hybrid)."
        )
    if ring_degree > 1 and mesh_context.activation_checkpointing:
        raise ValueError(
            "cp_ring_degree > 1 is not supported with activation_checkpointing enabled: diffusers' "
            "TemplatedRingAttention.backward unpacks ctx.saved_tensors more than once, which raises "
            "CheckpointError under torch.utils.checkpoint (huggingface/diffusers#15687). Disable "
            "activation_checkpointing or use pure Ulysses (cp_ring_degree=1) instead."
        )
    if getattr(module, "_cp_plan", None) is None or not hasattr(module, "enable_parallelism"):
        raise ValueError(
            f"cp_size={cp_size} requested but {type(module).__name__} ({module_name}) does not define a "
            "diffusers context-parallel plan (_cp_plan). Provide a custom plan upstream or disable CP."
        )

    if mesh_context.device_mesh is None:
        raise ValueError("Diffusers context parallelism requires a device mesh.")

    from diffusers import ContextParallelConfig

    from nemo_automodel.components.distributed.mesh_utils import create_ring_ulysses_mesh

    cp_mesh = create_ring_ulysses_mesh(
        mesh_context.device_mesh,
        ring_degree=ring_degree,
        ulysses_degree=ulysses_degree,
    )
    logger.info(
        "[CP] Enabling context parallelism on %s: ring=%d ulysses=%d mesh=%s",
        module_name,
        ring_degree,
        ulysses_degree,
        cp_mesh,
    )
    module.enable_parallelism(
        config=ContextParallelConfig(ring_degree=ring_degree, ulysses_degree=ulysses_degree, mesh=cp_mesh)
    )


def _apply_parallelization(
    pipe,
    mesh_context: MeshContext | None,
    components_to_load: Iterable[str] | None = None,
    *,
    device: torch.device | None = None,
):
    """Apply FSDP2/DDP parallelization to pipeline components.

    Explicit single-rank DDP placement is carried in a copy of MeshContext.
    Multi-rank placement remains owned by the distributed strategy.

    Each parallelized component is stamped with ``_pre_shard_hf_state_dict_keys``:
    its state-dict keys captured just before sharding (after LoRA injection, QKV
    fusion, and TransformerEngine swaps, which all run earlier in
    ``from_pretrained``/``from_config``). The checkpointer reads this attribute to
    reconstruct the consolidated safetensors key set — the same contract
    ``_transformers/infrastructure.py`` provides for LLM/VLM models. For DDP the
    attribute is set on the inner ``.module``, matching the LLM path: the wrapper's
    state-dict keys gain a ``module.`` prefix, and DDP delegates attribute access
    to the inner module.
    """
    if mesh_context is None or (mesh_context.strategy_config is None and mesh_context.ep_size <= 1):
        return pipe

    if not torch.distributed.is_initialized():
        raise RuntimeError("Distributed environment must be initialized for parallelization")
    # Preserve explicit placement, including CPU, over the single-rank Gloo
    # CUDA default. Copy the context to keep the caller's settings unchanged.
    if (
        device is not None
        and isinstance(mesh_context.strategy_config, DDPConfig)
        and torch.distributed.get_world_size() == 1
    ):
        mesh_context = replace(mesh_context, ddp_device=device)
    for comp_name, comp_module in _iter_pipeline_modules(pipe):
        if components_to_load is not None and comp_name not in components_to_load:
            continue
        logger.info("[INFO] Applying parallelization to %s", comp_name)
        attach_parallelizer(comp_module)
        pre_shard_hf_state_dict_keys = list(comp_module.state_dict().keys())
        # CP hooks must be registered before fully_shard so diffusers sees the
        # final module tree by name and FSDP2 wraps the hook-carrying modules.
        if mesh_context.cp_size > 1:
            _enable_context_parallel(comp_module, comp_name, mesh_context)
        parallel_module = parallelize_model(comp_module, mesh_context)
        compile_parallelized_model(parallel_module, mesh_context)
        if isinstance(mesh_context.strategy_config, DDPConfig):
            inner_module = getattr(parallel_module, "module", parallel_module)
            setattr(inner_module, "_pre_shard_hf_state_dict_keys", pre_shard_hf_state_dict_keys)
        else:
            setattr(parallel_module, "_pre_shard_hf_state_dict_keys", pre_shard_hf_state_dict_keys)
        setattr(pipe, comp_name, parallel_module)

    return pipe


if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from nemo_automodel.components._peft.lora import PeftConfig
    from nemo_automodel.components.models.common import BackendConfig

# A value a YAML / CLI override can assign to a model config field.
ConfigFieldValue = bool | int | float | str | list[bool | int | float | str] | None


def _transformer_dir(model_dir: str, subfolder: str = "transformer") -> str:
    """Directory that holds the transformer's ``config.json``.

    Diffusers repositories (those with a ``model_index.json``) keep it in ``subfolder``; single-model checkpoints
    keep it at the root.
    """
    if os.path.isfile(os.path.join(model_dir, "model_index.json")):
        return os.path.join(model_dir, subfolder)
    return model_dir


def _has_custom_model(transformer_dir: str) -> bool:
    """Whether the transformer has a custom Automodel implementation.

    This is the decision ``NeMoAutoModel.from_pretrained`` makes for LLMs and VLMs (``get_is_hf_model``): load the
    config the same way and resolve it against ``ModelRegistry``. Diffusers transformer configs have no
    ``architectures`` and are skipped before loading.
    """
    from nemo_automodel._transformers.model_init import get_hf_config, get_is_hf_model

    config_path = os.path.join(transformer_dir, "config.json")
    if not os.path.isfile(config_path):
        return False
    with open(config_path) as f:
        if not json.load(f).get("architectures"):
            return False
    config = get_hf_config(transformer_dir, attn_implementation=None, trust_remote_code=False)
    return not get_is_hf_model(config, force_hf=False)


def has_custom_transformer(pretrained_model_name_or_path: str, transformer_subfolder: str | None = None) -> bool:
    """Whether ``NeMoAutoDiffusionPipeline.from_pretrained`` builds this checkpoint's transformer from a custom
    Automodel implementation (and so returns a transformer-only pipeline)."""
    model_dir = resolve_diffusion_model_dir(pretrained_model_name_or_path)
    return _has_custom_model(_transformer_dir(model_dir, transformer_subfolder or "transformer"))


def _validate_custom_model_options(mesh_context: MeshContext | None, **options: bool | str | None) -> None:
    """Check that no option a custom model cannot honor was requested.

    ``options`` are the pipeline arguments that only work with a diffusers transformer because they call diffusers
    APIs (``transformer_engine_linear``, ``fuse_qkv_projections``, ``attention_backend``, ...). Context parallelism
    is not supported for custom models yet either.
    """
    requested = sorted(name for name, value in options.items() if value)
    if requested:
        raise ValueError(f"{requested} only work with a diffusers transformer; this checkpoint uses a custom model.")
    if mesh_context is not None and mesh_context.cp_size > 1:
        raise ValueError("Context parallelism is not supported for custom models yet (cp_size > 1).")


def _apply_config_overrides(config: "PretrainedConfig", config_overrides: dict[str, ConfigFieldValue]) -> None:
    """Set ``config_overrides`` on the loaded model config. Unknown fields are an error, so typos cannot pass silently."""
    unknown = sorted(set(config_overrides) - set(config.to_dict()))
    if unknown:
        raise ValueError(f"config_overrides has fields that {type(config).__name__} does not define: {unknown}")
    for key, value in config_overrides.items():
        setattr(config, key, value)


class NeMoAutoDiffusionPipeline:
    """
    Unified diffusion pipeline wrapper for all model types.

    This class serves dual purposes:
    1. Provides class methods (from_pretrained, from_config) for loading pipelines
    2. Acts as a minimal wrapper when load_full_pipeline=False (transformer-only mode)

    Two loading paths:
    - from_pretrained: Uses DiffusionPipeline auto-detection (for finetuning)
      No pipeline_spec needed - pipeline type is auto-detected from model_index.json

    - from_config: Uses YAML-specified transformer class (for pretraining)
      Requires pipeline_spec with transformer_cls in YAML config

    Features:
    - Accepts one resolved MeshContext for topology and execution policy
    - Moves all nn.Module components to the chosen device/dtype
    - Parallelizes the components selected by ``components_to_load``
    - Supports both FSDP2 and DDP through ``MeshContext.strategy_config``
    - Gradient checkpointing support for memory efficiency

    Passing no ``mesh_context`` leaves the loaded pipeline un-parallelized.
    """

    def __init__(self, transformer=None, **components):
        """
        Initialize NeMoAutoDiffusionPipeline.

        Args:
            transformer: The transformer model instance
            **components: Additional pipeline components (vae, text_encoder, etc.)
        """
        self.transformer = transformer
        for k, v in components.items():
            setattr(self, k, v)
        # Create components dict for compatibility with _iter_pipeline_modules
        self._components = {"transformer": transformer, **components}

    @property
    def components(self) -> Dict[str, Any]:
        """Return components dict for compatibility."""
        return {k: v for k, v in self._components.items() if v is not None}

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        *model_args,
        mesh_context: MeshContext | None = None,
        device: torch.device | None = None,
        torch_dtype: Any = torch.bfloat16,
        move_to_device: bool = True,
        load_for_training: bool = False,
        components_to_load: Iterable[str] | None = None,
        components_to_parallelize: Iterable[str] | None = None,
        peft_cfg=None,
        model_type=None,
        active_transformer: str | None = None,
        transformer_subfolder: str | None = None,
        transformer_engine_linear: bool = False,
        transformer_engine_fp8_safe_only: bool = False,
        transformer_engine_fp8_exclude: tuple[str, ...] = (),
        fuse_qkv_projections: bool = False,
        compact_fused_qkv_projections: bool = False,
        attention_backend: str | None = None,
        backend: "BackendConfig | None" = None,
        config_overrides: dict[str, ConfigFieldValue] | None = None,
        transformer_config_overrides: dict[str, ConfigFieldValue] | None = None,
        **kwargs,
    ) -> "DiffusionPipeline | ModularPipeline | NeMoAutoDiffusionPipeline":
        """
        Load pipeline from pretrained weights using DiffusionPipeline auto-detection.

        This method auto-detects the pipeline type from model_index.json and loads
        all components. Use this for finetuning existing models.

        When the transformer's architecture has a custom Automodel implementation (``ModelRegistry``), only the
        transformer is built, through ``NeMoAutoModelForDiffusion``, and a ``NeMoAutoDiffusionPipeline`` holding
        it is returned; the diffusers-only options below are then rejected.

        No pipeline_spec is needed - the pipeline type is determined automatically.

        Modular checkpoints (repos with a modular_model_index.json and no
        model_index.json, e.g. FLUX.3) load only the transformer for training.
        Inference loads the complete modular pipeline, preserving FP32 VAE precision.

        Args:
            pretrained_model_name_or_path: HuggingFace model ID or local path
            mesh_context: Resolved distributed topology and execution policy.
            device: Device to load model to
            torch_dtype: Data type for model parameters
            move_to_device: Whether to move modules to device
            load_for_training: Whether to make parameters trainable
            components_to_load: Which components to process (default: all)
            components_to_parallelize: Components to parallelize, independently of device placement.
                Defaults to components_to_load. Inference can load all components onto the device
                while parallelizing only the transformer. Custom-model checkpoints support only
                None or ["transformer"]; other selectors, including [], are rejected.
            peft_cfg: PeftConfig instance or None. When provided, LoRA is injected
                before _apply_parallelization() (FSDP2 wrapping). Base weights
                are frozen after FSDP2; LoRA params are collected pre-FSDP2 and stored on pipe.
            model_type: "flux" | "flux2" | "flux3" | "wan" | "hunyuan" | "ltx2". Required when peft_cfg is provided.
            active_transformer: For two-transformer pipelines (e.g. Wan2.2 with
                ``transformer`` + ``transformer_2``), selects which one becomes
                ``pipe.transformer`` for training. Accepts ``"transformer"`` (default,
                high-noise stage in Wan2.2) or ``"transformer_2"`` (low-noise stage).
                The unused transformer is replaced with ``None`` and freed before
                device placement so only one transformer occupies GPU memory.
            transformer_subfolder: Checkpoint subfolder to load the transformer weights from
                instead of the ``transformer`` folder that ``model_index.json`` names, e.g.
                ``"transformer_full"`` for LTX-2.5, whose default ``transformer`` folder holds
                the distilled model. The class still comes from ``model_index.json``. Requires a
                ``model_index.json`` checkpoint. With ``load_for_training``,
                ``components_to_load=["transformer"]`` and no ``active_transformer``, only that
                transformer is loaded, as for modular checkpoints. Otherwise the pipeline is
                assembled around it, which needs a
                pipeline that takes ``transformer`` as a required argument, such as
                ``LTX2Pipeline``; one that declares it optional, such as ``WanPipeline``, raises
                ``ValueError`` because diffusers would load the default folder instead.
                ``use_safetensors``, ``low_cpu_mem_usage``, ``disable_mmap`` and
                ``use_flashpack`` apply to it as to every other component; ``device_map``,
                ``dtype``, ``max_memory``, ``offload_folder``, ``offload_state_dict``,
                ``quantization_config``, ``variant``, a ``transformer`` and a per-component
                ``torch_dtype`` dict raise ``ValueError``, as does any other argument but a Hub
                option when only the transformer is loaded.
            transformer_engine_linear: Whether to replace torch.nn.Linear modules in the transformer with TE Linear.
            transformer_engine_fp8_safe_only: Whether to skip TE Linear conversion for known FP8-incompatible modules.
            transformer_engine_fp8_exclude: Name fragments of Linear modules to keep in high precision when FP8 is enabled.
            fuse_qkv_projections: Whether to call Diffusers QKV projection fusion on the transformer.
            compact_fused_qkv_projections: Whether to remove original projection modules after QKV fusion.
            attention_backend: Optional diffusers attention backend name set on the transformer
                before parallelization (context parallelism validates the backend at enable time).
            backend: ``BackendConfig`` of a custom-model transformer.
            config_overrides: Fields set on the custom-model transformer's config before it is built; every key
                must be a field of that config.
            transformer_config_overrides: Config kwargs forwarded to the transformer's
                ``from_pretrained`` to override saved config values (e.g. Flux3's
                ``gen_type``/``cond_type`` mode selection for partial loading). Only
                supported for modular checkpoints; classic model_index.json pipelines
                cannot override per-component configs at load time.
            **kwargs: Hub options such as revision, cache_dir, local_files_only, token, and
                force_download apply to the initial snapshot lookup; access options other than
                revision are also forwarded when loading modular inference components. Additional
                arguments are passed to DiffusionPipeline.from_pretrained (or, for modular
                checkpoints, to ModularPipeline.from_pretrained / the transformer's from_pretrained).

        Returns:
            The loaded diffusers pipeline with requested components replaced by their parallelized modules, or a
            ``NeMoAutoDiffusionPipeline`` holding the custom-model transformer.
        """
        logger.info("[INFO] Loading pipeline from pretrained: %s", pretrained_model_name_or_path)

        hub_kwargs = {k: kwargs[k] for k in _HUB_SNAPSHOT_KWARGS if kwargs.get(k) is not None}
        model_dir = resolve_diffusion_model_dir(pretrained_model_name_or_path, **hub_kwargs)

        model_index_path = os.path.join(model_dir, "model_index.json")
        if transformer_subfolder is not None and not os.path.isfile(model_index_path):
            raise ValueError(
                f"transformer_subfolder={transformer_subfolder!r} requires a checkpoint with a "
                f"model_index.json, and {model_dir} has none."
            )
        transformer_only = (
            transformer_subfolder is not None
            and load_for_training
            and components_to_load is not None
            and list(components_to_load) == ["transformer"]
            and active_transformer is None
        )
        if transformer_subfolder is not None:
            unsupported = {name for name, value in kwargs.items() if value is not None}
            if transformer_only:
                # No pipeline is assembled, so nothing else would use an argument or warn that it is unknown.
                unsupported -= {*_HUB_SNAPSHOT_KWARGS, *_MODEL_LOAD_KWARGS}
            else:
                unsupported &= {*_PER_COMPONENT_LOAD_KWARGS}
            if isinstance(torch_dtype, dict):
                unsupported.add("torch_dtype")
            if unsupported:
                raise ValueError(f"transformer_subfolder does not support the loading options {sorted(unsupported)}.")

        transformer_dir = _transformer_dir(model_dir, transformer_subfolder or "transformer")
        if transformer_subfolder is not None and not os.path.isdir(transformer_dir):
            raise ValueError(f"{model_dir} has no {transformer_subfolder!r} folder to load the transformer from.")
        if _has_custom_model(transformer_dir):
            if components_to_load is not None and set(components_to_load) - {"transformer"}:
                raise ValueError("Custom-model pipelines load only the `transformer` component.")
            if components_to_parallelize is not None and set(components_to_parallelize) != {"transformer"}:
                raise ValueError(
                    'Custom-model pipelines support only components_to_parallelize=None or ["transformer"].'
                )
            _validate_custom_model_options(
                mesh_context,
                active_transformer=active_transformer,
                transformer_engine_linear=transformer_engine_linear,
                fuse_qkv_projections=fuse_qkv_projections,
                attention_backend=attention_backend,
            )
            return cls._from_custom_model(
                transformer_dir,
                mesh_context=mesh_context,
                torch_dtype=torch_dtype,
                load_base_model=True,
                load_for_training=load_for_training,
                peft_cfg=peft_cfg,
                backend=backend,
                config_overrides=config_overrides,
            )

        if not DIFFUSERS_AVAILABLE:
            raise RuntimeError(
                "diffusers is required for NeMoAutoDiffusionPipeline.from_pretrained. "
                "Install with: pip install nemo_automodel[diffusion]"
            )

        is_modular_checkpoint = not os.path.isfile(model_index_path) and os.path.isfile(
            os.path.join(model_dir, "modular_model_index.json")
        )
        if transformer_config_overrides and not is_modular_checkpoint:
            raise ValueError(
                "transformer_config_overrides is only supported for modular checkpoints "
                "(modular_model_index.json); classic model_index.json pipelines cannot "
                "override per-component configs at load time."
            )

        load_modular_components = (
            is_modular_checkpoint
            and not load_for_training
            and not components_to_load
            and peft_cfg is None
            and not transformer_config_overrides
        )
        if load_modular_components:
            pipe = _load_modular_pipeline(
                model_dir,
                torch_dtype=torch_dtype,
                **kwargs,
            )
        elif is_modular_checkpoint:
            # Training needs only the denoiser, without text/VAE residency.
            pipe = _load_modular_transformer(
                model_dir,
                torch_dtype=torch_dtype,
                config_overrides=transformer_config_overrides,
                **kwargs,
            )
        else:
            # A transformer passed to DiffusionPipeline.from_pretrained replaces the one model_index.json names.
            replaced_components = {}
            if transformer_subfolder is not None:
                class_name, transformer_cls = _index_transformer_class(model_index_path)
                logger.info("[INFO] Loading %s from subfolder %s", class_name, transformer_subfolder)
                model_load_kwargs = {k: kwargs[k] for k in _MODEL_LOAD_KWARGS if k in kwargs}
                # From the folder itself, as DiffusionPipeline loads components: given model_dir and a subfolder
                # with a single weight file, diffusers prefers a weight file in model_dir (0.40, 0.43).
                replaced_components["transformer"] = transformer_cls.from_pretrained(
                    transformer_dir, torch_dtype=torch_dtype, **model_load_kwargs
                )
            if transformer_only:
                # Training needs only the denoiser. Assembling the pipeline would also load the text
                # encoder and the other components in torch_dtype into host memory on every rank.
                pipe = NeMoAutoDiffusionPipeline(transformer=replaced_components["transformer"])
            else:
                # Use DiffusionPipeline.from_pretrained for auto-detection
                pipe = DiffusionPipeline.from_pretrained(
                    model_dir,
                    *model_args,
                    torch_dtype=torch_dtype,
                    **replaced_components,
                    **kwargs,
                )
            # DiffusionPipeline.from_pretrained drops a passed component that the resolved pipeline lists in
            # _optional_components (WanPipeline's transformer) and loads model_index.json's folder instead:
            # _get_signature_keys checks DiffusionPipeline._optional_components, not the pipeline's (diffusers 0.43).
            if transformer_subfolder is not None and pipe.transformer is not replaced_components["transformer"]:
                raise ValueError(
                    f"{type(pipe).__name__} did not use the transformer loaded from {transformer_subfolder!r} "
                    "and loaded the folder model_index.json names instead, because it declares `transformer` "
                    "optional. transformer_subfolder supports only pipelines that require a transformer, such "
                    "as LTX2Pipeline."
                )

        logger.info("[INFO] Loaded pipeline type: %s", type(pipe).__name__)

        # Two-transformer pipelines (Wan2.2): keep only the selected transformer
        # on the pipeline so device placement / sharding only touches one model.
        # We do this before any device move so the dropped transformer never
        # occupies GPU memory.
        if active_transformer is not None:
            _select_active_transformer(pipe, active_transformer)

        # Decide device
        dev = _choose_device(device)

        # Move modules to device/dtype first (helps avoid initial OOM during sharding)
        if move_to_device:
            for name, module in _iter_pipeline_modules(pipe):
                if not components_to_load or name in components_to_load:
                    logger.info("[INFO] Moving module: %s to device/dtype", name)
                    if load_modular_components:
                        module.to(device=dev)
                    else:
                        _move_module_to_device(module, dev, torch_dtype)

        if compact_fused_qkv_projections and not fuse_qkv_projections:
            raise ValueError("model.compact_fused_qkv_projections=true requires model.fuse_qkv_projections=true")

        if attention_backend is not None:
            for name, module in _iter_pipeline_modules(pipe):
                if name == "transformer" and (not components_to_load or name in components_to_load):
                    logger.info("[INFO] Setting attention backend to %s", attention_backend)
                    module.set_attention_backend(attention_backend)

        if fuse_qkv_projections:
            for name, module in _iter_pipeline_modules(pipe):
                if name == "transformer" and (not components_to_load or name in components_to_load):
                    _fuse_transformer_qkv_projections(module, name, compact=compact_fused_qkv_projections)

        if transformer_engine_linear:
            for name, module in _iter_pipeline_modules(pipe):
                if name == "transformer" and (not components_to_load or name in components_to_load):
                    _replace_linear_with_transformer_engine(
                        module,
                        name,
                        fp8_safe_only=transformer_engine_fp8_safe_only,
                        fp8_exclude=transformer_engine_fp8_exclude,
                    )

        if peft_cfg is not None:
            # ── LoRA path ─────────────────────────────────────────────────────
            # LoRA injection MUST run before _apply_parallelization (FSDP2).
            # FSDP2 must see the final module structure (with LoRA-patched linears)
            # to correctly shard both base weights and LoRA weights.
            # Pre-FSDP2 lora_params refs are stored on pipe and remain valid
            # after wrapping (FSDP2 preserves original Parameter objects).
            if model_type is None:
                raise ValueError(
                    "model_type must be set when peft_cfg is provided. "
                    "Options: 'flux', 'flux2', 'flux3', 'wan', 'hunyuan', 'ltx2'"
                )
            import dataclasses

            from nemo_automodel.components._peft.lora import apply_lora_to_linear_modules

            pipe._lora_params = {}
            pipe._peft_config = None

            for name, module in _iter_pipeline_modules(pipe):
                if name == "transformer":
                    # Pre-inject hook: Wan fuses to_q/to_k/to_v for inference
                    # efficiency — must unfuse before injection so individual
                    # Linear modules are visible to the module matcher.
                    if model_type == "wan":
                        for block in module.blocks:
                            block.attn1.unfuse_projections()
                            block.attn2.unfuse_projections()
                        logger.info("[LoRA] Wan: unfused attention projection groups")

                    # Ensure LoRA weights are bf16 to match base weights in the
                    # FSDP2 unit — mixed dtypes cause reduce-scatter to malfunction.
                    cfg = peft_cfg
                    if cfg.lora_dtype is None:
                        cfg = dataclasses.replace(cfg, lora_dtype=torch.bfloat16)

                    # skip_freeze=True: global base-weight freeze happens after
                    # FSDP2 wrapping (see below). FSDP2 must see all params as
                    # trainable during fully_shard() so gradient reduction is set
                    # up correctly for LoRA params.
                    apply_lora_to_linear_modules(module, cfg, skip_freeze=True)

                    lora_params = [p for n, p in module.named_parameters() if "lora_" in n and p.requires_grad]
                    pipe._lora_params[name] = lora_params
                    pipe._peft_config = cfg
                    logger.info(
                        "[LoRA] Stored %d lora_param tensors before FSDP2",
                        len(lora_params),
                    )
        else:
            # If loading for training, ensure the target module parameters are trainable
            if load_for_training:
                for name, module in _iter_pipeline_modules(pipe):
                    if not components_to_load or name in components_to_load:
                        logger.info("[INFO] Ensuring params trainable: %s", name)
                        _ensure_params_trainable(module, module_name=name)

        if peft_cfg is not None:
            if mesh_context is not None and isinstance(mesh_context.strategy_config, DDPConfig):
                for param_name, param in pipe.transformer.named_parameters():
                    if "lora_" not in param_name and param.requires_grad:
                        param.requires_grad_(False)
                logger.info("[LoRA] Froze base weights before DDP wrapping")

        # Apply parallelization (FSDP2 or DDP)
        # FSDP2 LoRA: all params are trainable when fully_shard() runs so FSDP2
        # sets up gradient reduction for lora_A/lora_B correctly. Freeze happens below.
        # DDP LoRA: base weights are frozen before wrapping so DDP only reduces LoRA gradients.
        parallel_components = components_to_load if components_to_parallelize is None else components_to_parallelize
        _apply_parallelization(pipe, mesh_context, parallel_components, device=device)

        # Freeze base weights after FSDP2 wrapping — mirrors the LLM pattern in
        # nemo_automodel/_transformers/infrastructure.py lines 513-518.
        # FSDP2 must see all params as trainable during fully_shard(); freezing
        # before wrapping causes gradient reduction to malfunction for LoRA params.
        # For DDP this is harmless because the base was already frozen before wrapping.
        if peft_cfg is not None:
            for name, param in pipe.transformer.named_parameters():
                if "lora_" not in name and param.requires_grad:
                    param.requires_grad_(False)
            logger.info("[LoRA] Froze base weights after parallelization")

        return pipe

    @classmethod
    def _from_custom_model(
        cls,
        transformer_dir: str,
        *,
        mesh_context: MeshContext | None,
        torch_dtype: torch.dtype,
        load_base_model: bool,
        load_for_training: bool,
        peft_cfg: "PeftConfig | None" = None,
        backend: "BackendConfig | None" = None,
        config_overrides: dict[str, ConfigFieldValue] | None = None,
    ) -> "NeMoAutoDiffusionPipeline":
        """Pipeline around a transformer built from its custom Automodel implementation.

        Same as the LLM recipe's ``build_model``: ``NeMoAutoModelForDiffusion.from_config`` with a ``DistributedSetup``
        does the sharding (FSDP2, expert parallelism), PEFT and sharded weight loading. ``config_overrides`` are
        applied to the loaded model config (fields must exist on it).
        """
        from nemo_automodel._transformers.auto_model import NeMoAutoModelForDiffusion
        from nemo_automodel._transformers.model_init import get_hf_config
        from nemo_automodel.components.distributed.config import DistributedSetup

        config = get_hf_config(transformer_dir, attn_implementation=None, trust_remote_code=False)
        _apply_config_overrides(config, config_overrides or {})

        distributed_setup = None
        if mesh_context is not None:
            distributed_setup = DistributedSetup(
                mesh_context=mesh_context,
                strategy_config=mesh_context.strategy_config,
                moe_parallel_config=mesh_context.moe_parallel_config,
                activation_checkpointing=mesh_context.activation_checkpointing,
            )
        model_kwargs = {"backend": backend} if backend is not None else {}

        logger.info("[INFO] Building custom-model transformer %s from %s", config.architectures[0], transformer_dir)
        transformer = NeMoAutoModelForDiffusion.from_config(
            config,
            distributed_setup=distributed_setup,
            load_base_model=load_base_model,
            torch_dtype=torch_dtype,
            trust_remote_code=False,
            use_liger_kernel=False,
            use_sdpa_patching=False,
            peft_config=peft_cfg,
            **model_kwargs,
        )
        if load_for_training and peft_cfg is None:
            _ensure_params_trainable(transformer, "transformer")
        pipe = cls(transformer=transformer)
        if peft_cfg is not None:
            # Same contract as the diffusers path: the recipe hands these to the checkpointer.
            pipe._peft_config = peft_cfg
            pipe._lora_params = [p for n, p in transformer.named_parameters() if "lora_" in n and p.requires_grad]
        return pipe

    @classmethod
    def from_config(
        cls,
        model_id: str,
        pipeline_spec: Dict[str, Any],
        torch_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | None = None,
        mesh_context: MeshContext | None = None,
        move_to_device: bool = True,
        components_to_load: Iterable[str] | None = None,
        transformer_engine_linear: bool = False,
        transformer_engine_fp8_safe_only: bool = False,
        transformer_engine_fp8_exclude: tuple[str, ...] = (),
        fuse_qkv_projections: bool = False,
        compact_fused_qkv_projections: bool = False,
        attention_backend: str | None = None,
        backend: "BackendConfig | None" = None,
        config_overrides: dict[str, ConfigFieldValue] | None = None,
        **kwargs,
    ) -> "NeMoAutoDiffusionPipeline | DiffusionPipeline":
        """
        Initialize pipeline with random weights using YAML-specified transformer class.

        This method uses the transformer_cls from pipeline_spec to create a model
        with random weights. Use this for pretraining from scratch.

        For diffusers transformers, pipeline_spec in the YAML config needs at least:
            pipeline_spec:
                transformer_cls: "FluxTransformer2DModel"  # or WanTransformer3DModel, etc.
                subfolder: "transformer"

        When the transformer config in ``subfolder`` names an architecture with a custom Automodel implementation,
        the transformer is built through ``NeMoAutoModelForDiffusion`` instead; ``transformer_cls`` is not needed
        and the diffusers-only options are rejected.

        Args:
            model_id: HuggingFace model ID or local path (for loading config)
            pipeline_spec: Dict from YAML config with subfolder and, for diffusers transformers, transformer_cls.
            torch_dtype: Data type for model parameters
            device: Device to load model to
            mesh_context: Resolved distributed topology and execution policy.
            move_to_device: Whether to move modules to device
            components_to_load: Which components to process (default: all)
            transformer_engine_linear: Whether to replace torch.nn.Linear modules in the transformer with TE Linear.
            transformer_engine_fp8_safe_only: Whether to skip TE Linear conversion for known FP8-incompatible modules.
            transformer_engine_fp8_exclude: Name fragments of Linear modules to keep in high precision when FP8 is enabled.
            fuse_qkv_projections: Whether to call Diffusers QKV projection fusion on the transformer.
            compact_fused_qkv_projections: Whether to remove original projection modules after QKV fusion.
            attention_backend: Optional diffusers attention backend name set on the transformer
                before parallelization (context parallelism validates the backend at enable time).
            backend: ``BackendConfig`` of a custom-model transformer.
            config_overrides: Fields set on the custom-model transformer's config before it is built; every key
                must be a field of that config.
            **kwargs: Hub options for resolving the config snapshot, including revision, cache_dir,
                local_files_only, token, and force_download.

        Returns:
            The initialized diffusers pipeline with requested components replaced by their parallelized modules, or
            a ``NeMoAutoDiffusionPipeline`` holding the randomly initialized custom-model transformer.
        """
        # Parse and validate pipeline spec
        spec = PipelineSpec.from_dict(pipeline_spec)
        hub_kwargs = {k: kwargs[k] for k in _HUB_SNAPSHOT_KWARGS if kwargs.get(k) is not None}
        model_dir = resolve_diffusion_model_dir(model_id, **hub_kwargs)
        transformer_dir = _transformer_dir(model_dir, spec.subfolder)
        if _has_custom_model(transformer_dir):
            _validate_custom_model_options(
                mesh_context,
                transformer_engine_linear=transformer_engine_linear,
                fuse_qkv_projections=fuse_qkv_projections,
                attention_backend=attention_backend,
            )
            return cls._from_custom_model(
                transformer_dir,
                mesh_context=mesh_context,
                torch_dtype=torch_dtype,
                load_base_model=False,
                load_for_training=True,
                backend=backend,
                config_overrides=config_overrides,
            )
        if not DIFFUSERS_AVAILABLE:
            raise RuntimeError(
                "diffusers is required for NeMoAutoDiffusionPipeline.from_config. "
                "Install with: pip install nemo_automodel[diffusion]"
            )
        spec.validate_for_from_config()

        logger.info("[INFO] Initializing pipeline from config with random weights")
        logger.info("[INFO] Model ID: %s", model_id)
        logger.info("[INFO] Transformer class: %s", spec.transformer_cls)

        # Dynamically import transformer class from diffusers
        TransformerCls = _import_diffusers_class(spec.transformer_cls)

        # Load config from the resolved snapshot
        logger.info("[INFO] Loading config from %s/%s", model_dir, spec.subfolder)
        config = TransformerCls.load_config(model_dir, subfolder=spec.subfolder)

        # Initialize transformer with random weights
        logger.info("[INFO] Creating %s with random weights", spec.transformer_cls)
        transformer = TransformerCls.from_config(config)
        transformer = transformer.to(torch_dtype)

        # Decide device
        dev = _choose_device(device)

        # Either load full pipeline or just use transformer
        if spec.load_full_pipeline and spec.pipeline_cls:
            # Load full pipeline with random transformer injected
            PipelineCls = _import_diffusers_class(spec.pipeline_cls)
            logger.info("[INFO] Loading full pipeline %s with random transformer", spec.pipeline_cls)
            pipe = PipelineCls.from_pretrained(
                model_dir,
                transformer=transformer,
                torch_dtype=torch_dtype,
            )

            # Move all modules to device
            if move_to_device:
                for name, module in _iter_pipeline_modules(pipe):
                    if not components_to_load or name in components_to_load:
                        logger.info("[INFO] Moving module: %s to device/dtype", name)
                        _move_module_to_device(module, dev, torch_dtype)
        else:
            # Transformer only mode - use this class as minimal wrapper
            if move_to_device:
                transformer = transformer.to(dev)
            pipe = cls(transformer=transformer)

        if compact_fused_qkv_projections and not fuse_qkv_projections:
            raise ValueError("model.compact_fused_qkv_projections=true requires model.fuse_qkv_projections=true")

        if attention_backend is not None:
            for name, module in _iter_pipeline_modules(pipe):
                if name == "transformer" and (not components_to_load or name in components_to_load):
                    logger.info("[INFO] Setting attention backend to %s", attention_backend)
                    module.set_attention_backend(attention_backend)

        if fuse_qkv_projections:
            for name, module in _iter_pipeline_modules(pipe):
                if name == "transformer" and (not components_to_load or name in components_to_load):
                    _fuse_transformer_qkv_projections(module, name, compact=compact_fused_qkv_projections)

        # Make parameters trainable (always true for from_config / pretraining)
        for name, module in _iter_pipeline_modules(pipe):
            if not components_to_load or name in components_to_load:
                if transformer_engine_linear and name == "transformer":
                    _replace_linear_with_transformer_engine(
                        module,
                        name,
                        fp8_safe_only=transformer_engine_fp8_safe_only,
                        fp8_exclude=transformer_engine_fp8_exclude,
                    )
                _ensure_params_trainable(module, module_name=name)

        # Apply parallelization (FSDP2 or DDP)
        _apply_parallelization(pipe, mesh_context, components_to_load, device=device)

        return pipe
