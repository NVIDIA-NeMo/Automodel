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

from collections.abc import Callable, Iterator, MutableMapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Final, TypedDict, cast

import torch

from nemo_automodel.components.datasets.vlm.mrope import compute_mrope_position_ids

if TYPE_CHECKING:
    from nemo_automodel.components.distributed.multimodal_fsdp import VisionBatch
    from nemo_automodel.components.distributed.pipelining.autopipeline import AutoPipeline

    _HookKwargs = dict[str, torch.Tensor | VisionBatch | None]

VLM_PP_MEDIA_KEY: Final = "_vlm_pp_media_chunks"

_VLM_MEDIA_KEYS = (
    "pixel_values",
    "patch_pixel_values",
    "num_patches",
    "patch_newline_mask",
    "image_grid_hws",
    "image_grid_thw",
    "image_sizes",
    "image_position_ids",
    "n_images_per_sample",
    "pixel_values_videos",
    "video_grid_thw",
    "n_videos_per_sample",
)


def chunk_vlm_media(
    pixel_values: torch.Tensor | list[torch.Tensor],
    image_grid: torch.Tensor,
    batch_size: int,
    n_microbatches: int,
    n_images_per_sample: torch.Tensor | None = None,
) -> tuple[list[torch.Tensor | list[torch.Tensor]], list[torch.Tensor]]:
    """Split VLM pixel values and media metadata into PP microbatch chunks.

    Explicit image counts take precedence over a coincidental equality between
    the number of images and documents. Text-only documents own empty chunks.

    Args:
        pixel_values: Image-major pixels [images, channels, height, width],
            padded patches [images, max_patches, features], flat patches
            [total_patches, features] or [total_patches, channels, patch_height,
            patch_width], or a list of [channels, height, width]
            tensors with possibly different image sizes.
        image_grid: Per-image metadata [images, coordinates]. For flat patches,
            the product of each grid gives the corresponding patch count.
        batch_size: Number of batch documents owning the media.
        n_microbatches: Number of document-axis chunks used by the PP schedule.
        n_images_per_sample: Optional image counts [batch]. Without counts,
            exactly one image per document is assumed.

    Returns:
        Pixel and metadata lists in microbatch order, retaining each input's
        trailing axes. Tensor chunks are views; list chunks retain their tensor
        references. Inputs are never mutated.
    """
    n_images = image_grid.shape[0]
    pixel_values_chunks: list[torch.Tensor | list[torch.Tensor]] = []
    image_grid_chunks: list[torch.Tensor] = []

    if isinstance(pixel_values, list) or (
        pixel_values.ndim == 4 and pixel_values.shape[0] == n_images and n_images_per_sample is not None
    ):
        # Complete images (possibly ragged), with explicit sample ownership.
        # Counts take precedence even when total images happens to equal batch
        # size: [0, 2] is not the same ownership as one image on each sample.
        if len(pixel_values) != n_images:
            raise ValueError("Complete image count must match image metadata")
        counts = n_images_per_sample
        if counts is None:
            if n_images != batch_size:
                raise ValueError("Multiple or missing images require n_images_per_sample")
            counts = torch.ones(batch_size, dtype=torch.long)
        counts = counts.to(dtype=torch.long).reshape(-1)
        if counts.numel() != batch_size or bool((counts < 0).any()) or int(counts.sum()) != n_images:
            raise ValueError("n_images_per_sample must partition complete images across the batch")
        offsets = torch.nn.functional.pad(counts.cpu().cumsum(0), (1, 0))
        samples_per_mb = -(-batch_size // n_microbatches)
        for mb_idx in range(n_microbatches):
            first = min(mb_idx * samples_per_mb, batch_size)
            stop = min(first + samples_per_mb, batch_size)
            begin, end = int(offsets[first]), int(offsets[stop])
            pixel_values_chunks.append(pixel_values[begin:end])
            image_grid_chunks.append(image_grid[begin:end])
    elif (
        pixel_values.shape[0] == batch_size
        and pixel_values.dim() in (3, 4)
        and (n_images_per_sample is None or bool(n_images_per_sample.eq(1).all()))
    ):
        # 4D full-image tensors and 3D padded-patch tensors are indexed by sample.
        pixel_values_chunks = list(pixel_values.chunk(n_microbatches, dim=0))
        image_grid_chunks = list(image_grid.chunk(n_microbatches, dim=0))
    elif pixel_values.dim() in (3, 4) and pixel_values.shape[0] == n_images and n_images_per_sample is not None:
        # Image-major layouts: explicit ownership also covers zero-image documents.
        cumsum_images = torch.cumsum(n_images_per_sample, dim=0)
        # Match torch.chunk-style uneven splits so trailing samples are not dropped.
        samples_per_mb = -(-batch_size // n_microbatches)
        for mb_idx in range(n_microbatches):
            s_start = mb_idx * samples_per_mb
            s_end = min(s_start + samples_per_mb, batch_size)
            img_start = 0 if s_start == 0 else int(cumsum_images[s_start - 1].item())
            img_end = int(cumsum_images[s_end - 1].item()) if s_end > 0 else 0
            pixel_values_chunks.append(pixel_values[img_start:img_end])
            image_grid_chunks.append(image_grid[img_start:img_end])
    elif n_images_per_sample is not None:
        # General flat-patch layout: map samples -> media entries -> patches.
        # Four-dimensional Kimi pixels also have patches, not images, on axis 0.
        patch_counts = image_grid.prod(dim=1)
        cumsum_patches = torch.cumsum(patch_counts, dim=0)
        cumsum_images = torch.cumsum(n_images_per_sample, dim=0)

        samples_per_mb = -(-batch_size // n_microbatches)
        for mb_idx in range(n_microbatches):
            s_start = mb_idx * samples_per_mb
            s_end = min(s_start + samples_per_mb, batch_size)

            img_start = 0 if s_start == 0 else cumsum_images[s_start - 1].item()
            img_end = cumsum_images[s_end - 1].item() if s_end > 0 else 0

            image_grid_chunks.append(image_grid[img_start:img_end])

            patch_start = 0 if img_start == 0 else cumsum_patches[img_start - 1].item()
            patch_end = cumsum_patches[img_end - 1].item() if img_end > 0 else 0
            pixel_values_chunks.append(pixel_values[int(patch_start) : int(patch_end)])
    elif n_images == batch_size:
        # Legacy: exactly one image per sample.
        patch_counts = image_grid.prod(dim=1)
        cumsum = torch.cumsum(patch_counts, dim=0)

        images_per_mb = -(-batch_size // n_microbatches)
        for mb_idx in range(n_microbatches):
            img_start = mb_idx * images_per_mb
            img_end = min(img_start + images_per_mb, n_images)

            image_grid_chunks.append(image_grid[img_start:img_end])

            patch_start = 0 if img_start == 0 else cumsum[img_start - 1].item()
            patch_end = cumsum[img_end - 1].item() if img_end > 0 else 0
            pixel_values_chunks.append(pixel_values[int(patch_start) : int(patch_end)])
    else:
        raise ValueError(
            "VLM PP chunking cannot align pixel_values with the batch: "
            f"pixel_values.shape={tuple(pixel_values.shape)}, "
            f"image_grid.shape={tuple(image_grid.shape)}, "
            f"n_images={n_images}, batch_size={batch_size}, "
            f"n_images_per_sample={'set' if n_images_per_sample is not None else 'None'}. "
            "Either ensure pixel_values has shape [batch_size, ...] (one media tensor per "
            "sample) or pass n_images_per_sample so the chunker can map images to samples."
        )

    return pixel_values_chunks, image_grid_chunks


def chunk_step3_media(
    pixel_values: torch.Tensor,
    *,
    batch_size: int,
    n_microbatches: int,
    num_patches: torch.Tensor | None = None,
    patch_pixel_values: torch.Tensor | None = None,
    patch_newline_mask: torch.Tensor | None = None,
) -> dict[str, list[torch.Tensor]]:
    """Chunk image tensors with per-sample patch counts for PP microbatches.

    Step3 processors emit one full image per sample in ``pixel_values`` and a
    flat list of optional crop patches in ``patch_pixel_values``. ``num_patches``
    maps samples to the flat patch tensor. Processors may also emit
    ``pixel_values`` itself as a flat patch tensor using the same mapping.

    Args:
        pixel_values: Either ``[batch, ...]`` (one image tensor per sample) or a
            row-flattened ``[total_patches, ...]`` tensor whose patches are
            concatenated along axis 0 in sample order, where
            ``total_patches == sum(num_patches)``.
        batch_size: Number of samples in the batch.
        n_microbatches: Number of PP microbatches to split the batch into.
        num_patches: Tensor of shape ``[batch]``; entry ``i`` is the patch count
            for sample ``i``. Defaults to all-zeros when the processor emits no
            crop patches.
        patch_pixel_values: Optional row-flattened crop patches of shape
            ``[total_patches, ...]`` indexed by ``num_patches``.
        patch_newline_mask: Optional tensor of shape ``[total_patches]`` marking
            patch-row newline positions, indexed by ``num_patches``.

    Returns:
        dict[str, list[torch.Tensor]]: Per-microbatch slices keyed by
        ``pixel_values`` and ``num_patches`` (plus ``patch_pixel_values`` and
        ``patch_newline_mask`` when provided). ``pixel_values`` is sliced along
        the patch axis for the flat layout and along the sample axis otherwise.
    """
    if num_patches is None:
        num_patches = torch.zeros(batch_size, dtype=torch.long, device=pixel_values.device)
    else:
        num_patches = num_patches.to(dtype=torch.long).view(-1)
        if num_patches.numel() != batch_size:
            raise ValueError(
                f"num_patches must have length batch_size={batch_size}, got shape={tuple(num_patches.shape)}."
            )

    flat_pixel_values = pixel_values.shape[0] != batch_size
    if flat_pixel_values and int(num_patches.sum().item()) != pixel_values.shape[0]:
        raise ValueError(
            "VLM PP chunking cannot align pixel_values with num_patches: "
            f"pixel_values.shape={tuple(pixel_values.shape)}, sum(num_patches)={int(num_patches.sum().item())}."
        )

    samples_per_mb = -(-batch_size // n_microbatches)
    cumsum_patches = torch.cumsum(num_patches.cpu(), dim=0)

    result: dict[str, list[torch.Tensor]] = {
        "pixel_values": [],
        "num_patches": [],
    }
    if patch_pixel_values is not None:
        result["patch_pixel_values"] = []
    if patch_newline_mask is not None:
        result["patch_newline_mask"] = []

    for mb_idx in range(n_microbatches):
        sample_start = mb_idx * samples_per_mb
        sample_end = min(sample_start + samples_per_mb, batch_size)
        patch_start = 0 if sample_start == 0 else int(cumsum_patches[sample_start - 1].item())
        patch_end = int(cumsum_patches[sample_end - 1].item()) if sample_end > 0 else patch_start
        pixel_start, pixel_end = (patch_start, patch_end) if flat_pixel_values else (sample_start, sample_end)
        result["pixel_values"].append(pixel_values[pixel_start:pixel_end])
        result["num_patches"].append(num_patches[sample_start:sample_end])
        if patch_pixel_values is not None:
            result["patch_pixel_values"].append(patch_pixel_values[patch_start:patch_end])
        if patch_newline_mask is not None:
            result["patch_newline_mask"].append(patch_newline_mask[patch_start:patch_end])

    return result


def _select_image_grid(
    image_grid_hws: torch.Tensor | None,
    image_grid_thw: torch.Tensor | None,
    image_sizes: torch.Tensor | None,
    image_position_ids: torch.Tensor | None,
) -> torch.Tensor | None:
    if image_grid_hws is not None:
        return image_grid_hws
    if image_grid_thw is not None:
        return image_grid_thw
    if image_sizes is not None:
        return image_sizes
    return image_position_ids


def prepare_vlm_media_for_pp(
    batch: MutableMapping[str, Any],
    *,
    batch_size: int,
    n_microbatches: int,
) -> MutableMapping[str, Any]:
    """Move VLM media tensors into pre-chunked PP media storage on the batch.

    This is intended to run from VLM collate/dataloader code when PP is enabled.
    The returned batch no longer carries raw media tensors that PyTorch PP would
    chunk by row incorrectly; instead it carries ``VLM_PP_MEDIA_KEY`` with
    per-microbatch media chunks.
    """
    if n_microbatches < 1:
        raise ValueError(f"n_microbatches must be >= 1, got {n_microbatches}")

    if not any(key in batch for key in _VLM_MEDIA_KEYS):
        return batch

    pixel_values = batch.pop("pixel_values", None)
    patch_pixel_values = batch.pop("patch_pixel_values", None)
    num_patches = batch.pop("num_patches", None)
    patch_newline_mask = batch.pop("patch_newline_mask", None)
    image_grid_hws = batch.pop("image_grid_hws", None)
    image_grid_thw = batch.pop("image_grid_thw", None)
    image_sizes = batch.pop("image_sizes", None)
    image_position_ids = batch.pop("image_position_ids", None)
    n_images_per_sample = batch.pop("n_images_per_sample", None)
    pixel_values_videos = batch.pop("pixel_values_videos", None)
    video_grid_thw = batch.pop("video_grid_thw", None)
    n_videos_per_sample = batch.pop("n_videos_per_sample", None)

    image_grid = _select_image_grid(image_grid_hws, image_grid_thw, image_sizes, image_position_ids)
    pp_media: dict[str, list[torch.Tensor]] = {}

    if pixel_values is not None and image_grid is None:
        step3_media = chunk_step3_media(
            pixel_values,
            batch_size=batch_size,
            n_microbatches=n_microbatches,
            num_patches=num_patches,
            patch_pixel_values=patch_pixel_values,
            patch_newline_mask=patch_newline_mask,
        )
        pp_media.update(step3_media)

    if pixel_values_videos is not None and video_grid_thw is None:
        raise ValueError("VLM PP media prep requires video_grid_thw with pixel_values_videos.")

    if pixel_values is not None and image_grid is not None:
        pixel_values_chunks, image_grid_chunks = chunk_vlm_media(
            pixel_values,
            image_grid,
            batch_size=batch_size,
            n_microbatches=n_microbatches,
            n_images_per_sample=n_images_per_sample,
        )
        pp_media["pixel_values"] = pixel_values_chunks
        pp_media["image_grid_hws"] = image_grid_chunks

    if pixel_values_videos is not None and video_grid_thw is not None:
        pixel_values_videos_chunks, video_grid_thw_chunks = chunk_vlm_media(
            pixel_values_videos,
            video_grid_thw,
            batch_size=batch_size,
            n_microbatches=n_microbatches,
            n_images_per_sample=n_videos_per_sample,
        )
        pp_media["pixel_values_videos"] = pixel_values_videos_chunks
        pp_media["video_grid_thw"] = video_grid_thw_chunks

    if pp_media:
        batch[VLM_PP_MEDIA_KEY] = pp_media

    return batch


def wrap_vlm_collate_for_pp(
    collate_fn: Callable[[Any], MutableMapping[str, Any]],
    *,
    n_microbatches: int,
    get_rope_index: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> Callable[[Any], MutableMapping[str, Any]]:
    """Wrap a VLM collate function so it prepares media tensors for PP.

    Only the first pipeline stage receives the media, so a later stage cannot
    build mRoPE positions in its forward. Given the model's ``get_rope_index``,
    the wrapper builds every row's positions before the media is split into
    microbatches, and the schedule passes them to every stage. A batch that
    carries positions already, as a packed one does, keeps them. An audio batch
    (Qwen-Omni, with ``feature_attention_mask``) gets none, as before, and the
    model builds them itself: its builder takes each audio clip's length, and the
    batch does not say which row owns which clip.

    Args:
        collate_fn: VLM collate function.
        n_microbatches: Pipeline microbatches per batch.
        get_rope_index: The model's mRoPE position builder, or ``None`` for a
            model without mRoPE.

    Returns:
        The wrapped collate function.
    """

    def wrapper(examples):
        batch = collate_fn(examples)
        if not isinstance(batch, MutableMapping):
            return batch
        if get_rope_index is not None and "position_ids" not in batch and "feature_attention_mask" not in batch:
            position_ids = compute_mrope_position_ids(batch, get_rope_index)
            if position_ids is not None:
                batch["position_ids"] = position_ids
        if not any(key in batch for key in _VLM_MEDIA_KEYS):
            return batch
        if "input_ids" not in batch:
            raise ValueError("VLM PP media prep requires input_ids to infer the local batch size.")
        return prepare_vlm_media_for_pp(
            batch,
            batch_size=batch["input_ids"].shape[0],
            n_microbatches=n_microbatches,
        )

    return wrapper


class PPMediaChunks(TypedDict, total=False):
    """PP fields used to schedule optional media, in microbatch order."""

    pixel_values: list[torch.Tensor | list[torch.Tensor] | None]
    pixel_values_videos: list[torch.Tensor | list[torch.Tensor] | None]


def pp_vision_slot_counts(chunks: PPMediaChunks, n_microbatches: int) -> list[int]:
    """Return image/video presence in schedule order, including locally empty slices."""
    absent = (None,) * n_microbatches
    images = chunks.get("pixel_values", absent)
    videos = chunks.get("pixel_values_videos", absent)
    if len(images) != n_microbatches or len(videos) != n_microbatches:
        raise ValueError("PP media chunk counts must match the scheduled microbatches")
    return [int(pixels is not None and len(pixels) > 0) for pair in zip(images, videos, strict=True) for pixels in pair]


@contextmanager
def stage_vlm_media_for_pp(
    pp: AutoPipeline,
    model_parts: list[torch.nn.Module],
    batch: MutableMapping[str, Any],
) -> Iterator[None]:
    """Pair the first stage's local media and cross-replica plan by microbatch ID.

    Pass the updated batch to ``pp.step(..., **batch)`` inside this context.
    The schedule splits the CPU index tensor into one ID per microbatch.
    A shape probe receives the first microbatch's kwargs, so replaying a
    forward selects the same inputs without advancing any schedule state.
    """
    # The caller may reuse the same nested metadata on a replay.
    chunks = batch.pop(VLM_PP_MEDIA_KEY, None) or {}
    media_plans = chunks.get("vision_batch", ())
    media = {key: values for key, values in chunks.items() if key != "vision_batch" and values is not None}
    if not (media or media_plans) or not pp.info.has_first_stage:
        yield
        return

    count = len(media_plans) if media_plans else len(next(iter(media.values())))
    if any(len(chunks) != count for chunks in media.values()):
        raise ValueError("PP media and vision plans must have the same number of microbatches")
    first = model_parts[0]

    def select_microbatch(
        module: torch.nn.Module, args: tuple[torch.Tensor, ...], kwargs: _HookKwargs
    ) -> tuple[tuple[torch.Tensor, ...], _HookKwargs]:
        """Select the media for one local pipeline forward.

        Args:
            module: Pipeline stage about to run.
            args: Unchanged local inputs, typically token IDs [batch, sequence]
                or hidden states [batch, sequence, hidden].
            kwargs: Stage inputs including a CPU int64 [1] microbatch ID.

        Returns:
            The same inputs with the ID removed and the first stage's vision
            plan inserted when present. All other tensor layouts are unchanged.
        """
        # All local virtual stages receive the same keyword inputs. Only
        # stage zero owns pixels, and no model should see the scheduler ID.
        index = cast(torch.Tensor | None, kwargs.pop("_vlm_microbatch_id", None))
        if module is first:
            if index is None or index.device.type != "cpu" or index.dtype != torch.long or index.numel() != 1:
                raise ValueError(
                    "Expected one CPU _vlm_microbatch_id per microbatch. Pass the staged batch to pp.step."
                )
            i = int(index.item())
            if not 0 <= i < count:
                raise ValueError(f"Invalid PP media index {i} for {count} microbatches")
            if media:
                # Older wrappers read this field and increment it. Every
                # forward overwrites it, including repeats and empty slices.
                first._vlm_chunk_idx = i
            if media_plans:
                kwargs["vision_batch"] = media_plans[i]
        return args, kwargs

    hooks = []
    try:
        batch["_vlm_microbatch_id"] = torch.arange(count, device="cpu")
        if media:
            first._vlm_pixel_values_chunks = media.get("pixel_values")
            first._vlm_image_grid_hws_chunks = media.get("image_grid_hws")
            first._vlm_pixel_values_videos_chunks = media.get("pixel_values_videos")
            first._vlm_video_grid_thw_chunks = media.get("video_grid_thw")
            first._vlm_patch_pixel_values_chunks = media.get("patch_pixel_values")
            first._vlm_num_patches_chunks = media.get("num_patches")
            first._vlm_patch_newline_mask_chunks = media.get("patch_newline_mask")
        for part in model_parts:
            hooks.append(part.register_forward_pre_hook(select_microbatch, with_kwargs=True, prepend=True))
        yield
    finally:
        for hook in hooks:
            hook.remove()
        batch.pop("_vlm_microbatch_id", None)
        if media:
            first._vlm_pixel_values_chunks = None
            first._vlm_image_grid_hws_chunks = None
            first._vlm_pixel_values_videos_chunks = None
            first._vlm_video_grid_thw_chunks = None
            first._vlm_patch_pixel_values_chunks = None
            first._vlm_num_patches_chunks = None
            first._vlm_patch_newline_mask_chunks = None
            first._vlm_chunk_idx = None


__all__ = [
    "PPMediaChunks",
    "VLM_PP_MEDIA_KEY",
    "chunk_vlm_media",
    "prepare_vlm_media_for_pp",
    "pp_vision_slot_counts",
    "stage_vlm_media_for_pp",
    "wrap_vlm_collate_for_pp",
]
