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

"""FSDP policy helpers for multimodal submodules."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from typing import Literal, TypeGuard, cast

import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule, fully_shard, register_fsdp_forward_method

FrozenMultimodalSharding = Literal["tower", "root", "per_layer", "replicate"]

# Multimodal submodule names, split by role because the two groups have
# different consumers: ``_has_trainable_multimodal_tower`` in
# ``components/moe/parallelizer.py`` gates on towers alone, while FSDP policy
# resolution uses the union. Keep this the single definition -- a second copy
# drifts silently, and the drift only shows up as a sharding difference.
MULTIMODAL_TOWER_NAMES = (
    "visual",
    "vision",
    "vision_tower",
    "vision_model",
    "vit_model",
    "image_encoder",
    "vision_encoder",
    "audio_tower",
    "audio_encoder",
    "audio_model",
)

# Projector/embedder modules mapping tower output into the text hidden space.
# ``embed_vision`` and ``embed_audio`` are sibling ``Gemma4MultimodalEmbedder``
# instances on ``Gemma4Model``; listing only one gives two instances of the same
# class different FSDP treatment under every policy.
MULTIMODAL_PROJECTOR_NAMES = (
    "embed_vision",
    "embed_audio",
    "mm_projector",
    "aligner",
    "multi_modal_projector",
    "multimodal_projector",
    "vision_projector",
    "vit_large_projector",
    "audio_projector",
)

MULTIMODAL_MODULE_NAMES = MULTIMODAL_TOWER_NAMES + MULTIMODAL_PROJECTOR_NAMES

VALID_FROZEN_MULTIMODAL_SHARDING: tuple[FrozenMultimodalSharding, ...] = ("tower", "root", "per_layer", "replicate")

__all__ = [
    "configure_vision_fsdp",
    "register_vision_tower",
    "is_empty_forward_bound_to_fsdp",
    "supports_empty_forward",
    "apply_vision",
    "prepare_vision_slot",
    "merge_vision_features",
    "VisionBatch",
    "configure_vision_schedule",
    "skip_vision",
    "vision_batches",
    "FrozenMultimodalSharding",
    "MULTIMODAL_MODULE_NAMES",
    "MULTIMODAL_PROJECTOR_NAMES",
    "MULTIMODAL_TOWER_NAMES",
    "ignored_params_for_root",
    "is_multimodal_module_name",
    "iter_multimodal_modules",
    "module_is_fully_frozen",
    "module_parameters",
    "normalize_frozen_multimodal_sharding",
    "shard_multimodal_module",
]


def normalize_frozen_multimodal_sharding(value: str) -> FrozenMultimodalSharding:
    """Validate and normalize the frozen multimodal FSDP policy."""
    if not isinstance(value, str):
        raise ValueError(f"distributed.multimodal.frozen_sharding must be a string. Got {type(value).__name__}.")
    normalized = value.lower().replace("-", "_")
    if normalized not in VALID_FROZEN_MULTIMODAL_SHARDING:
        valid = ", ".join(VALID_FROZEN_MULTIMODAL_SHARDING)
        raise ValueError(f"distributed.multimodal.frozen_sharding must be one of: {valid}. Got {value!r}.")
    return cast(FrozenMultimodalSharding, normalized)


def is_multimodal_module_name(name: str) -> bool:
    """Return True when ``name`` identifies a known multimodal tower/projector."""
    return name in MULTIMODAL_MODULE_NAMES


def module_parameters(module: nn.Module) -> list[nn.Parameter]:
    """Return the module's recursive parameters."""
    return list(module.parameters())


def module_is_fully_frozen(module: nn.Module) -> bool:
    """Return whether ``module`` owns parameters and none require gradients."""
    params = module_parameters(module)
    return bool(params) and not any(param.requires_grad for param in params)


def _is_module_container(module: nn.Module) -> bool:
    return isinstance(module, (nn.ModuleList, nn.ModuleDict))


def _container_items(module: nn.Module) -> list[tuple[str | int, nn.Module]]:
    if isinstance(module, nn.ModuleDict):
        return list(module.items())
    return list(enumerate(module))


def _shard_layer_containers_recursively(
    module: nn.Module,
    shard_module: Callable[[nn.Module], object],
) -> bool:
    sharded_child = False
    for _, child in module.named_children():
        if _is_module_container(child):
            for _, item in _container_items(child):
                if _is_module_container(item):
                    sharded_child |= _shard_layer_containers_recursively(item, shard_module)
                else:
                    shard_module(item)
                    sharded_child = True
        else:
            sharded_child |= _shard_layer_containers_recursively(child, shard_module)
    return sharded_child


def shard_multimodal_module(module: nn.Module, shard_module: Callable[[nn.Module], object]) -> None:
    """Shard a multimodal module at layer-container granularity when possible."""
    if not _shard_layer_containers_recursively(module, shard_module):
        shard_module(module)


def iter_multimodal_modules(model: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """Yield maximal multimodal submodules by qualified name.

    ``named_modules`` is depth-first pre-order, so a parent is always seen
    before its descendants; already-selected prefixes are skipped to keep each
    tower/projector maximal (e.g. ``vision_tower`` rather than the
    ``vision_tower.vision_model`` nested inside it).

    The attribute-scan fallback only serves ``tests/unit_tests/moe`` model
    doubles, which are plain classes rather than ``nn.Module`` subclasses. It
    uses different (non-maximal, top-two-levels-only) selection than the real
    path, so tests that exercise it are not testing production behavior.
    Removing it requires converting ~30 doubles across that file to real
    modules; tracked separately rather than widening this change.
    """
    named_modules = getattr(model, "named_modules", None)
    if callable(named_modules):
        selected_names: list[str] = []
        for name, module in named_modules():
            if not name:
                continue
            if any(name == selected or name.startswith(selected + ".") for selected in selected_names):
                continue
            leaf_name = name.rsplit(".", 1)[-1]
            if is_multimodal_module_name(leaf_name):
                selected_names.append(name)
                yield name, module
        return

    seen_ids: set[int] = set()
    owners = [("", model)]
    inner_model = getattr(model, "model", None)
    if inner_model is not None and inner_model is not model:
        owners.append(("model", inner_model))

    for owner_name, owner in owners:
        for attr_name in MULTIMODAL_MODULE_NAMES:
            module = getattr(owner, attr_name, None)
            if module is None or id(module) in seen_ids:
                continue
            seen_ids.add(id(module))
            module_name = f"{owner_name}.{attr_name}" if owner_name else attr_name
            yield module_name, module


def ignored_params_for_root(root: nn.Module, ignored_params: set[nn.Parameter]) -> set[nn.Parameter] | None:
    """Return ignored parameters that are owned by an FSDP root.

    Args:
        root: Module that will become the FSDP root.
        ignored_params: Parameters of arbitrary shapes that should remain
            replicated rather than becoming part of the FSDP root.

    Returns:
        The subset of ``ignored_params`` owned by ``root``, preserving each
        parameter's original shape, or ``None`` when the subset is empty.
    """
    if not ignored_params:
        return None
    root_params = set(module_parameters(root))
    ignored_in_root = root_params & ignored_params
    return ignored_in_root or None


@dataclass(frozen=True)
class VisionBatch:
    """Media slots used across data replicas for one pre-CP microbatch."""

    image: bool
    video: bool
    final: bool
    pipeline_reduce_unused: bool | None = None


def vision_batches(counts: list[int], *, pipeline: bool = False) -> list[VisionBatch]:
    """Identify the last active backward even when a text-only tail follows it."""
    pairs = list(zip(counts[::2], counts[1::2], strict=True))
    last = max((i for i, pair in enumerate(pairs) if any(pair)), default=-1)
    if pipeline:
        # PP forwards can run ahead of backwards. The scheduler owns sync and
        # flushes pending gradients even when its last forward was text-only.
        return [VisionBatch(images > 0, videos > 0, False, last >= 0) for images, videos in pairs]
    return [VisionBatch(images > 0, videos > 0, i == last) for i, (images, videos) in enumerate(pairs)]


def _empty_frozen_layer() -> None:
    """Enter one frozen block's FSDP hooks without invoking its attention or MLP."""


_PrefetchModules = Callable[[nn.Module], tuple[nn.Module | None, nn.Module | None]]


@dataclass
class _VisionState:
    """Runtime state of a tower whose real and empty calls share an FSDP boundary."""

    prefetch_modules: _PrefetchModules | None = None
    trainable: bool | None = None
    frozen_layers: tuple[FSDPModule, ...] = ()
    restore_unused: bool = False


def _empty_vision_forward(state: _VisionState, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Run the tower's FSDP hooks without fake pixels or vision compute."""
    for layer in state.frozen_layers:
        layer.empty_vision_forward()
    # A non-leaf lets FSDP attach its backward hook even on an empty rank.
    return torch.empty(0, device=device, dtype=dtype, requires_grad=bool(state.trainable)).clone()


def register_vision_tower(visual: nn.Module, *, prefetch_modules: _PrefetchModules | None = None) -> None:
    """Install an empty call on a tower used through the shared vision entry point.

    Call once during construction. This preserves the original class, module
    hierarchy, parameter identities and checkpoint keys. The parallelizer binds
    the method to FSDP after trainability and sharding are final.

    Args:
        visual: Encoder called in the same logical slots on every rank.
        prefetch_modules: Resolve the first decoder block and token embedding
            from the local stage after pipeline partitioning and FSDP wrapping.
    """
    if supports_empty_forward(visual):
        return
    visual._vision_state = _VisionState(prefetch_modules=prefetch_modules)
    visual.empty_vision_forward = partial(_empty_vision_forward, visual._vision_state)


def supports_empty_forward(module: nn.Module) -> bool:
    """Return whether the module has registered the shared empty forward."""
    # External encoders have no registration API. Only this adapter probes
    # for the marker installed by register_vision_tower.
    return isinstance(getattr(module, "_vision_state", None), _VisionState)


def is_empty_forward_bound_to_fsdp(visual: nn.Module) -> bool:
    """Return whether the module or its frozen layers use FSDP hooks for the empty forward."""
    return supports_empty_forward(visual) and visual._vision_state.trainable is not None


def _is_sharded(module: nn.Module | None) -> TypeGuard[FSDPModule]:
    return module is not None and fully_shard.state(module) is not None


def configure_vision_fsdp(visual: nn.Module) -> None:
    """Bind the empty call after wrapping the entire tower or its frozen layers.

    Args:
        visual: A registered vision tower after FSDP partitioning.
    """
    state = visual._vision_state
    if state.trainable is not None:
        return
    if not _is_sharded(visual):
        state.frozen_layers = tuple(m for m in visual.modules() if _is_sharded(m))
        if not state.frozen_layers:
            return
        state.trainable = False
        for layer in state.frozen_layers:
            layer.empty_vision_forward = _empty_frozen_layer
            register_fsdp_forward_method(layer, "empty_vision_forward")
        return

    state.trainable = not module_is_fully_frozen(visual)
    register_fsdp_forward_method(visual, "empty_vision_forward")
    if state.trainable:
        if _supports_unused_param_reduction():
            visual.set_reduce_scatter_unused_params(True, recurse=False)
        else:
            _restore_unused_grads(visual)


def _supports_unused_param_reduction() -> bool:
    # PyTorch versions without this FSDP2 API need the native usage check.
    return hasattr(FSDPModule, "set_reduce_scatter_unused_params")


def _restore_unused_grads(visual: nn.Module) -> None:
    """Preserve grad=None for parameters unused by every peer, including optional projectors."""
    if not visual._vision_state.restore_unused:
        from nemo_automodel.components.distributed.parallelizer_utils import configure_fsdp_unused_param_reduction

        configure_fsdp_unused_param_reduction(visual)
        visual._vision_state.restore_unused = True


def configure_vision_schedule(model: nn.Module) -> bool:
    """Select the standalone path and bypass backward prefetch of a frozen tower."""
    for visual in model.modules():
        if not is_empty_forward_bound_to_fsdp(visual):
            continue
        state: _VisionState = visual._vision_state
        if state.trainable or state.prefetch_modules is None:
            return True

        # Skip the frozen tower in FSDP's reverse-order backward prefetch.
        first_layer, embedding = state.prefetch_modules(model)
        if _is_sharded(first_layer) and _is_sharded(embedding):
            # With EP a nested expert unit can finish before its parent.
            first_unit = next(unit for unit in reversed(list(first_layer.modules())) if _is_sharded(unit))
            first_unit.set_modules_to_backward_prefetch([embedding])
        return True
    return False


def _prepare_vision_batch(visual: nn.Module, plan: VisionBatch | None) -> tuple[bool, bool]:
    """Return which media slots must enter the tower, including empty peers."""
    if not is_empty_forward_bound_to_fsdp(visual):
        return False, False
    if plan is None:
        # Outside a recipe no plan tells us whether a reduced zero represents
        # actual use. Preserve None for AdamW through the native usage check.
        if visual._vision_state.trainable and torch.is_grad_enabled():
            _restore_unused_grads(visual)
        # A prior planned text step may have disabled zero filling.
        if visual._vision_state.trainable and _supports_unused_param_reduction():
            visual.set_reduce_scatter_unused_params(True, recurse=False)
        return True, True
    if visual._vision_state.trainable:
        # A previously materialized FSDP unit can zero-fill even without a forward.
        # Never generate a gradient for a globally absent slot. Flush accumulated
        # vision gradients on the last real slot, before any trailing text.
        if _supports_unused_param_reduction():
            reduce_unused = plan.pipeline_reduce_unused
            visual.set_reduce_scatter_unused_params(
                plan.image or plan.video if reduce_unused is None else reduce_unused, recurse=False
            )
        if plan.final:
            visual.set_requires_gradient_sync(True, recurse=False)
            # A text tail never re-enters the tower. Release the full weights
            # now so the next forward gathers the shards updated by AdamW.
            visual.set_reshard_after_backward(True, recurse=False)
    return plan.image, plan.video


class _AttachVision(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx, embeddings: torch.Tensor, empty: torch.Tensor
    ) -> torch.Tensor:
        """Keep [..., hidden] unchanged while connecting the tower's [0] hook output."""
        return embeddings

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the incoming [..., hidden] gradient and an empty [0] gradient."""
        return grad, grad.new_empty(0)


def skip_vision(visual: nn.Module, embeddings: torch.Tensor) -> torch.Tensor:
    """Match a peer's FSDP call without allocating fake pixels or copying embeddings."""
    empty = visual.empty_vision_forward(embeddings.device, embeddings.dtype)
    if empty.requires_grad:
        return _AttachVision.apply(embeddings, empty)
    # If a stage returns this embedding directly, its backward hook must fire
    # before the embedding unit's hook, just as on a peer that merged features.
    return embeddings.view_as(embeddings)


def prepare_vision_slot(
    visual: nn.Module,
    embeddings: torch.Tensor,
    pixel_values: torch.Tensor | None,
    *,
    vision_batch: VisionBatch | None,
    is_video: bool = False,
) -> torch.Tensor | None:
    """Prepare one FSDP call for either a native or a Transformers vision encoder.

    Args:
        visual: Registered vision tower.
        embeddings: Local text embeddings [batch, sequence, hidden].
        pixel_values: Local patches with the patch count on axis zero, or None.
        vision_batch: Cross-replica plan for this microbatch, when available.
        is_video: Select the video slot of a shared image/video tower.

    Returns:
        None when the caller must encode its pixels. Otherwise the original
        embeddings with any required empty forward attached for backward.
    """
    need_image, need_video = _prepare_vision_batch(visual, vision_batch)
    if pixel_values is not None and pixel_values.numel():
        return None
    required = need_video if is_video else need_image
    if required:
        return skip_vision(visual, embeddings)
    if (
        is_empty_forward_bound_to_fsdp(visual)
        and visual._vision_state.trainable
        and not embeddings.requires_grad
        and torch.is_grad_enabled()
    ):
        # Trainable vision with a frozen decoder needs a backward leaf on text-only steps.
        return embeddings.detach().requires_grad_()
    return embeddings


def merge_vision_features(
    embeddings: torch.Tensor, features: torch.Tensor, feature_index: torch.Tensor, modality: str = "Image"
) -> torch.Tensor:
    """Replace image placeholders, preserving the CP gather's backward edge on empty slices.

    Args:
        embeddings: Token embeddings with hidden dimension last.
        features: Flat merged visual features in global media order.
        feature_index: Boolean placeholder mask before cutting the sequence, or
            global feature rows sliced with the tokens (-1 for ordinary text).
        modality: Label for a placeholder count diagnostic.

    Returns:
        Token embeddings with the selected rows replaced.
    """
    if feature_index.shape != embeddings.shape[:-1] or features.ndim != 2 or features.shape[1] != embeddings.shape[-1]:
        raise ValueError("Vision indices, merged features and token embedding shapes disagree")
    features = features.to(embeddings)
    if feature_index.dtype == torch.bool:
        from transformers.utils import torch_compilable_check

        count = feature_index.sum()
        rows = features.size(0)
        torch_compilable_check(
            count.eq(rows),
            lambda: (f"{modality} features and placeholder tokens do not match, tokens: {count}, features: {rows}"),
        )
        # The output size is known. Avoid the dynamic masked_select in masked_scatter backward.
        positions = torch.nonzero_static(feature_index.flatten(), size=rows).squeeze(-1)
        return embeddings.reshape(-1, embeddings.shape[-1]).index_copy(0, positions, features).view_as(embeddings)
    if feature_index.dtype != torch.long:
        raise TypeError("Expected a boolean placeholder mask or int64 feature indices")
    # A rank may consume none of the gathered features. Keep the zero gradient
    # path through the gather so that its peers can reduce-scatter in backward.
    selected = features.index_select(0, feature_index.flatten().clamp_min(0)).view_as(embeddings)
    return torch.where((feature_index >= 0).unsqueeze(-1), selected, embeddings)


def apply_vision(
    visual: nn.Module,
    embeddings: torch.Tensor,
    pixel_values: torch.Tensor | None,
    grid_thw: torch.Tensor | None,
    feature_index: torch.Tensor | None,
    *,
    vision_batch: VisionBatch | None = None,
    cp_mesh: torch.distributed.DeviceMesh | None = None,
    is_video: bool = False,
) -> torch.Tensor:
    """Run one ordered media call, including participation by peers with no pixels.

    Args:
        visual: Vision tower returning merged tokens in pooler_output.
        embeddings: Language embeddings, computed once before any vision work.
        pixel_values: Local batch's patches before frame sharding, or None.
        grid_thw: Temporal and spatial patch grids for the real entries.
        feature_index: Full placeholder mask or CP-local indices for the current modality.
        vision_batch: Cross-replica media plan for this microbatch, if scheduled.
        cp_mesh: Text CP mesh whose ring dispatcher must be suspended for the tower.
        is_video: Select the second call when image and video share one tower.

    Returns:
        Embeddings with real visual features inserted. Empty peers keep the
        original values and participate only in required FSDP collectives.
    """
    from nemo_automodel.components.distributed.context_parallel.utils import cp_dispatcher_suspended
    from nemo_automodel.components.distributed.cp_vision_frame_shard import maybe_distribute_visual

    empty = prepare_vision_slot(visual, embeddings, pixel_values, vision_batch=vision_batch, is_video=is_video)
    if empty is not None:
        return empty
    assert pixel_values is not None
    if grid_thw is None or feature_index is None:
        raise ValueError("Vision patches require a grid and placeholder positions")
    with cp_dispatcher_suspended(cp_mesh):
        features = maybe_distribute_visual(visual, pixel_values.to(visual.dtype), grid_thw).pooler_output
    return merge_vision_features(embeddings, features, feature_index, "Video" if is_video else "Image")
