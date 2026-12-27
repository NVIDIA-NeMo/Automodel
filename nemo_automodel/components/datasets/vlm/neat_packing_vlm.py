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

"""Neat packing for VLM (vision-language model) pre-tokenized datasets.

Packing is split into two phases:

1. **Plan** — scan raw dataset for estimated token lengths, run
   ``greedy_knapsack`` to assign samples to bins.  No media loading, and no
   tokenization unless the processor counts tokens exactly; ``length_workers``
   spreads that counting over processes, and a sample index (``sample_index.py``)
   replaces it with counts made beforehand.
2. **Materialize** (lazy, in ``__getitem__``) — when the DataLoader
   requests pack *k*, load + tokenize + shift + concat the samples
   assigned to bin *k*.  Runs in DataLoader worker processes, fully
   parallel.

This keeps the packing setup O(N) and lightweight, while the expensive
tokenization + media loading is distributed across ``num_workers``.
"""

from __future__ import annotations

import gc
import hashlib
import io
import logging
import multiprocessing
import os
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Literal, NamedTuple, Protocol, TypeAlias, cast

import numpy as np
import torch
import torch.utils.data
from datasets import Dataset as HfDataset
from PIL import Image

from nemo_automodel.components.datasets.vlm.conversation import ConversationSample
from nemo_automodel.components.datasets.vlm.fake_image import _conversation_has_media, inject_fake_image
from nemo_automodel.components.datasets.vlm.image_augment import attach_image_augment_seeds
from nemo_automodel.components.datasets.vlm.media import pad_image_tensors
from nemo_automodel.components.datasets.vlm.mrope import compute_mrope_position_ids

if TYPE_CHECKING:
    from transformers import ProcessorMixin

    from nemo_automodel.components.datasets.vlm.datasets import PreTokenizedDatasetWrapper

from nemo_automodel.components.datasets.llm.neat_packing import (
    greedy_knapsack,
)
from nemo_automodel.components.datasets.vlm.samplers import (
    LengthGroupedSampler,
    _smart_resize_image,
    _smart_resize_video,
)

logger = logging.getLogger(__name__)

MEDIA_KEYS = (
    "image_grid_hws",
    "pixel_values",
    "patch_pixel_values",
    "num_patches",
    "image_grid_thw",
    "image_position_ids",
    "image_sizes",
    "pixel_values_videos",
    "video_grid_thw",
    "second_per_grid_ts",
)

# ---------------------------------------------------------------------------
# Visual-token-balanced greedy knapsack
# ---------------------------------------------------------------------------


def greedy_knapsack_vt_balanced(
    lengths: list[int],
    max_length: int,
    visual_tokens: list[int],
) -> list[list[int]]:
    """Pack samples with standard FFD, then interleave bins by VT for balance.

    Uses the standard greedy knapsack (FFD) for optimal packing efficiency,
    then reorders bins so that consecutive packs have similar visual token
    counts.  This ensures data-parallel ranks in the same training step
    process packs with comparable VIT workload, reducing straggler effects.

    Args:
        lengths: Total token length (text + media) per sample.
        max_length: Maximum capacity per pack.
        visual_tokens: Number of media tokens per sample.

    Returns:
        A list of bins, where each bin is a list of sample indices.
    """
    t0 = time.perf_counter()

    # Phase 1: Standard FFD packing (same as greedy_knapsack)
    bins = greedy_knapsack(lengths, max_length)

    t1 = time.perf_counter()
    logger.info(
        "  VT-balanced knapsack: FFD packed %d samples -> %d bins in %.1fs",
        len(lengths),
        len(bins),
        t1 - t0,
    )

    # Phase 2: Sort bins by VT sum so consecutive packs have similar VT.
    # With DistributedSampler (sequential partitioning), ranks in the same
    # training step get consecutive packs.  Sorting ensures those packs
    # have similar VIT workload, reducing straggler effects.
    vt_sums = [sum(visual_tokens[i] for i in b) for b in bins]
    sorted_idx = sorted(range(len(bins)), key=lambda i: vt_sums[i])
    result = [bins[i] for i in sorted_idx]

    # Log VT balance statistics
    if result:
        import statistics

        vt_sums_sorted = [vt_sums[i] for i in sorted_idx]
        vt_mean = statistics.mean(vt_sums_sorted)
        vt_std = statistics.stdev(vt_sums_sorted) if len(vt_sums_sorted) > 1 else 0
        vt_min = min(vt_sums_sorted)
        vt_max = max(vt_sums_sorted)
        logger.info(
            "  VT balance: %d packs | VT per pack: mean=%.0f, std=%.0f, min=%d, max=%d, ratio=%.1fx",
            len(result),
            vt_mean,
            vt_std,
            vt_min,
            vt_max,
            vt_max / max(vt_min, 1),
        )
        # Log consecutive-pair balance (simulates DP=2 scenario)
        if len(vt_sums_sorted) > 1:
            pair_diffs = [abs(vt_sums_sorted[i] - vt_sums_sorted[i + 1]) for i in range(0, len(vt_sums_sorted) - 1, 2)]
            logger.info(
                "  VT consecutive-pair diff: mean=%.0f, max=%d (lower=better DP balance)",
                statistics.mean(pair_diffs),
                max(pair_diffs),
            )

    return result


# ---------------------------------------------------------------------------
# Length estimation (no tokenization, no media loading)
# ---------------------------------------------------------------------------


_FALLBACK_MEDIA_TOKENS = 500


class _SampleLengthEstimate(NamedTuple):
    """Estimated token counts for one raw sample.

    Attributes:
        total_tokens: Text plus media tokens.
        media_tokens: Image and video tokens.
        unsized_media: Media items counted as ``_FALLBACK_MEDIA_TOKENS`` because their size is unknown
            or the processor cannot count tokens for it.
    """

    total_tokens: int
    media_tokens: int
    unsized_media: int


def _image_height_width(
    image: Image.Image | io.BytesIO | bytes | str | dict[str, bytes | str | None] | None,
) -> tuple[int, int] | None:
    """Read the ``(height, width)`` of a conversation image without decoding its pixels.

    Handles the forms VLM datasets put in conversations: PIL images (including lazy
    ``Image.open`` handles), raw bytes, ``Image(decode=False)`` ``{"bytes", "path"}``
    dicts and local file paths. Returns ``None`` when the size cannot be read locally,
    for example for URLs or unreadable files.
    """
    if isinstance(image, dict):
        image = image.get("bytes") or image.get("path")
    if isinstance(image, Image.Image):
        width, height = image.size
        return height, width
    if isinstance(image, bytes):
        image = io.BytesIO(image)
    elif not (isinstance(image, str) and os.path.isfile(image)):
        return None
    try:
        with Image.open(image) as opened:
            width, height = opened.size
    except (OSError, ValueError, Image.DecompressionBombError):
        # Some Pillow parsers raise ValueError for a malformed header, e.g. a non-numeric PPM width.
        return None
    return height, width


def _estimate_image_tokens(img_meta, image_cfg: dict) -> int:
    """Estimate token count for one image from its ``[height, width]`` metadata."""
    height, width = int(img_meta[0]), int(img_meta[1])
    resized_h, resized_w = _smart_resize_image(
        height,
        width,
        factor=image_cfg["factor"],
        min_pixels=image_cfg["min_pixels"],
        max_pixels=image_cfg["max_pixels"],
    )
    merge_length = image_cfg["merge_size"] ** 2
    return (resized_h // image_cfg["patch_size"]) * (resized_w // image_cfg["patch_size"]) // merge_length


def _estimate_video_tokens(vid_meta, video_cfg: dict) -> int:
    """Estimate token count for one video from its
    ``[total_frames, height, width, fps, duration]`` metadata.
    """
    total_frames = int(vid_meta[0])
    height = int(vid_meta[1])
    width = int(vid_meta[2])
    fps = float(vid_meta[3])
    duration = float(vid_meta[4])

    if total_frames == 0 and fps > 0:
        total_frames = int(duration * fps)

    if fps > 0:
        nframes = max(1, int(total_frames / fps * video_cfg["fps"]))
    else:
        nframes = max(1, int(duration * video_cfg["fps"]))

    # Raise to min_frames first, then cap by max_frames and the frames the clip has,
    # as Qwen3-VL's sample_frames does; a clip shorter than min_frames keeps all of its frames.
    nframes = min(max(nframes, video_cfg["min_frames"]), video_cfg["max_frames"])
    if total_frames > 0:
        nframes = min(nframes, total_frames)

    tp = video_cfg["temporal_patch_size"]
    if nframes % tp != 0:
        nframes = ((nframes + tp - 1) // tp) * tp

    resized_h, resized_w = _smart_resize_video(
        nframes,
        height,
        width,
        temporal_factor=tp,
        factor=video_cfg["factor"],
        min_pixels=video_cfg["min_pixels"],
        max_pixels=video_cfg["max_pixels"],
    )
    grid_t = nframes // tp
    merge_length = video_cfg["merge_size"] ** 2
    return grid_t * (resized_h // video_cfg["patch_size"]) * (resized_w // video_cfg["patch_size"]) // merge_length


def _image_token_counter(processor) -> Callable[[int, int], int | None] | None:
    """Return ``(height, width) -> image tokens`` from the processor, or ``None`` when it cannot count them.

    Uses ``_get_num_multimodal_tokens``, the per-image token count that Hugging Face
    VLM processors expose for serving engines, so each processor applies its own
    resize, patching and token merging. The counter returns ``None`` for an image
    without pixels and for a size the processor rejects, such as an aspect ratio
    above Qwen's limit of 200. Processing that image fails again at tokenization,
    where ``PreTokenizedDatasetWrapper`` replaces the sample.
    """
    get_num_multimodal_tokens = getattr(processor, "_get_num_multimodal_tokens", None)
    if get_num_multimodal_tokens is None:
        return None

    def count_image_tokens(height: int, width: int) -> int | None:
        if height < 1 or width < 1:
            return None
        try:
            return get_num_multimodal_tokens(image_sizes=[(height, width)]).num_image_tokens[0]
        except ValueError:
            return None

    return count_image_tokens


def _estimate_sample_length(
    example: dict,
    image_cfg: dict | None = None,
    video_cfg: dict | None = None,
    count_image_tokens: Callable[[int, int], int | None] | None = None,
    raw_image_token_budget: int | None = None,
) -> _SampleLengthEstimate:
    """Estimate token count from raw conversation without tokenization.

    Uses pre-computed ``_text_tokens`` (from ``precompute_tokens.py``) when
    available, otherwise falls back to ``chars // 3``.  Media tokens are
    estimated via ``smart_resize`` from ``mm_inputs_meta`` sizes when processor
    configs are provided. Without metadata, images are sized from their pixels
    and ``count_image_tokens(height, width)`` converts each size to tokens.
    A fixed raw image token budget takes precedence over counting individual image sizes.
    Media whose size is unknown or that the counter returns ``None`` for, and all
    media without a counter, count as ``_FALLBACK_MEDIA_TOKENS``.
    """
    # Text tokens
    precomputed = example.get("_text_tokens")
    if precomputed is not None:
        text_tokens = int(precomputed)
    else:
        total_chars = 0
        for msg in example.get("conversation", []):
            content = msg.get("content", [])
            if isinstance(content, str):
                total_chars += len(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        total_chars += len(item.get("text", ""))
        text_tokens = total_chars // 3

    # Media tokens
    media_items = []
    for msg in example.get("conversation", []):
        content = msg.get("content", [])
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") in ("image", "video"):
                    media_items.append(item)

    unsized_media = 0
    mm_meta = example.get("mm_inputs_meta")
    if mm_meta is not None and (image_cfg is not None or video_cfg is not None):
        media_tokens = 0
        images_meta = mm_meta.get("images_meta")
        if images_meta and image_cfg is not None:
            for img_meta in images_meta:
                if img_meta is not None:
                    media_tokens += _estimate_image_tokens(img_meta, image_cfg)

        videos_meta = mm_meta.get("videos_meta")
        if videos_meta and video_cfg is not None:
            for vid_meta in videos_meta:
                if vid_meta is not None:
                    media_tokens += _estimate_video_tokens(vid_meta, video_cfg)
    else:
        media_tokens = 0
        for item in media_items:
            if item["type"] == "image" and raw_image_token_budget is not None:
                media_tokens += raw_image_token_budget
                continue
            image_tokens = None
            if item["type"] == "image" and count_image_tokens is not None:
                size = _image_height_width(item.get("image"))
                if size is not None:
                    image_tokens = count_image_tokens(*size)
            if image_tokens is None:
                media_tokens += _FALLBACK_MEDIA_TOKENS
                unsized_media += 1
            else:
                media_tokens += image_tokens

    return _SampleLengthEstimate(text_tokens + media_tokens, media_tokens, unsized_media)


@dataclass(frozen=True)
class SavedTokenCounts:
    """Token counts of a raw dataset's samples that were made beforehand, such as a sample index's."""

    total_tokens: np.ndarray
    """Each sample's token count before the label shift, of shape ``[samples]``."""
    media_tokens: np.ndarray
    """The media tokens within it, of shape ``[samples]``."""
    fingerprint: str
    """What the counts depend on; see :meth:`LengthEstimator.fingerprint`."""

    def check(self, fingerprint: str | None) -> None:
        """Raise unless the counts were made with the settings that ``fingerprint`` identifies."""
        if fingerprint != self.fingerprint:
            raise ValueError(
                "The sample index was built with another processor, chat template, effort level or image "
                "setting than this recipe uses, so its token counts may be wrong. Rebuild it with "
                "python -m nemo_automodel.recipes.vlm.sample_index RECIPE --overwrite"
            )


class ExactTokenCounter(Protocol):
    """A processor that counts a conversation's packed tokens exactly, without decoding pixels."""

    def estimate_packed_tokens(self, conversation: Sequence[dict[str, Any]], **template_kwargs: Any) -> tuple[int, int]:
        """Return the conversation's total tokens before the label shift, and the media tokens within them."""
        ...

    def packing_fingerprint(self) -> str | None:
        """Identify everything besides a conversation that the counts depend on.

        None if the processor cannot, in which case its counts cannot be saved for later runs.
        """
        ...


def _exact_token_counter(processor: "ProcessorMixin | None") -> ExactTokenCounter | None:
    """Return the processor if it counts its own token expansion exactly, using image headers.

    TODO: Clean up the processor/packing token-counting contract to replace this runtime method
    lookup, the only one, with an explicit interface.
    """
    if getattr(processor, "estimate_packed_tokens", None) is None:
        return None
    return cast(ExactTokenCounter, processor)


@dataclass(frozen=True)
class LengthEstimator:
    """Estimates the length of one raw sample at a time, in this process or a worker."""

    processor: "ProcessorMixin | None"
    token_counter: ExactTokenCounter | None
    inject_fake_images: bool
    image_cfg: dict | None
    video_cfg: dict | None
    count_image_tokens: Callable[[int, int], int | None] | None
    raw_image_token_budget: int | None

    @classmethod
    def for_processor(
        cls, processor: "ProcessorMixin | None", *, inject_fake_images: bool, raw_image_token_budget: int | None = None
    ) -> "LengthEstimator":
        """Choose how to count for a processor.

        Args:
            processor: The model's processor, or None to estimate without one.
            inject_fake_images: Whether samples without media get a fake image when tokenized.
            raw_image_token_budget: Fixed count per image without media metadata; exact processor
                counts take precedence.
        """
        return cls(
            processor=processor,
            # Keep the generic resize/character heuristic for processors without exact counts.
            token_counter=_exact_token_counter(processor),
            inject_fake_images=inject_fake_images,
            image_cfg=LengthGroupedSampler._extract_image_config(processor) if processor is not None else None,
            video_cfg=LengthGroupedSampler._extract_video_config(processor) if processor is not None else None,
            count_image_tokens=_image_token_counter(processor),
            raw_image_token_budget=raw_image_token_budget,
        )

    def fingerprint(self) -> str | None:
        """Identify everything besides the sample that exact counts depend on.

        None unless the processor counts exactly and can identify what its counts depend on.
        """
        settings = None if self.token_counter is None else self.token_counter.packing_fingerprint()
        if settings is None:
            return None
        return hashlib.sha256(f"{settings}|fake images: {self.inject_fake_images}".encode()).hexdigest()

    def estimate(self, example: ConversationSample, index: int = 0) -> _SampleLengthEstimate:
        """Estimate one raw sample.

        Args:
            example: The sample.
            index: Its dataset index, which seeds its image augmentation unless it has an ``augment_key``.
        """
        if self.token_counter is None:
            return _estimate_sample_length(
                example,
                image_cfg=self.image_cfg,
                video_cfg=self.video_cfg,
                count_image_tokens=self.count_image_tokens,
                raw_image_token_budget=self.raw_image_token_budget,
            )
        conversation = example["conversation"]
        if example.get("data_augment"):
            conversation = attach_image_augment_seeds(conversation, example.get("augment_key", index), self.processor)
        # Exact counts include the fake image the wrapper adds to media-free samples.
        if self.inject_fake_images and not _conversation_has_media(conversation):
            conversation, _ = inject_fake_image(conversation, self.processor)
        # Per-sample chat template options (tools, reasoning effort) change the rendering.
        total, media = self.token_counter.estimate_packed_tokens(
            conversation, **(example.get("chat_template_kwargs") or {})
        )
        return _SampleLengthEstimate(total, media, 0)


_RawSamples: TypeAlias = HfDataset | torch.utils.data.Dataset | Sequence[ConversationSample]

# The estimator and samples of a length-counting worker process, set when the worker starts.
_worker_state: tuple[LengthEstimator, _RawSamples] | None = None


def _start_length_worker(estimator: LengthEstimator, ds_raw: _RawSamples) -> None:
    global _worker_state
    # Collecting garbage would write to, and so copy, the dataset's pages shared with the parent.
    gc.freeze()
    _worker_state = estimator, ds_raw


def _estimate_in_worker(index: int) -> _SampleLengthEstimate:
    assert _worker_state is not None
    estimator, ds_raw = _worker_state
    return estimator.estimate(ds_raw[index], index)


def _estimate_lengths(
    estimator: LengthEstimator, ds_raw: _RawSamples, workers: int, saved_counts: SavedTokenCounts | None = None
) -> Iterator[_SampleLengthEstimate]:
    """Yield the estimates of every sample in order.

    Args:
        estimator: Estimates one sample.
        ds_raw: The samples.
        workers: Processes to spread the work over; 0 or 1 estimates in this process. Workers
            are forked, so they share the dataset's memory instead of receiving a copy.
        saved_counts: The samples' counts if they were made beforehand, used instead of counting.
    """
    if saved_counts is not None:
        saved_counts.check(estimator.fingerprint())
        for total_tokens, media_tokens in zip(saved_counts.total_tokens.tolist(), saved_counts.media_tokens.tolist()):
            yield _SampleLengthEstimate(total_tokens, media_tokens, 0)
        return
    count = len(ds_raw)
    workers = min(workers, count)
    if workers > 1 and "fork" not in multiprocessing.get_all_start_methods():
        logger.warning("Neat packing VLM: length_workers needs process forking; estimating in one process.")
        workers = 1
    if workers <= 1:
        for index in range(count):
            yield estimator.estimate(ds_raw[index], index)
        return
    # Small chunks keep workers evenly busy: one sample can be 1000 times longer than another.
    chunk = max(1, min(64, count // (workers * 4)))
    # A dead worker raises BrokenProcessPool here; multiprocessing.Pool would wait forever.
    with ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("fork"),
        initializer=_start_length_worker,
        initargs=(estimator, ds_raw),
    ) as executor:
        yield from executor.map(_estimate_in_worker, range(count), chunksize=chunk)


# ---------------------------------------------------------------------------
# Per-sample helpers (called inside __getitem__, in worker processes)
# ---------------------------------------------------------------------------


def _compute_mrope_position_ids(
    sample: dict,
    get_rope_index: Callable,
) -> torch.Tensor | None:
    """Compute mRoPE 3D position IDs for a single sample.

    Args:
        sample: Pretokenized sample dict holding ``input_ids`` of shape ``[seq]``
            (or ``[1, seq]``) plus optional ``image_grid_thw``/``video_grid_thw``/
            ``attention_mask``/``mm_token_type_ids`` tensors mirroring it.
        get_rope_index: Bound ``model.get_rope_index`` callable. When its
            signature requires ``mm_token_type_ids`` and the sample lacks it, the
            tensor is rebuilt from the bound model config's image/video token ids.

    Returns:
        Position ids of shape ``[3, seq_len]``, or ``None`` if not applicable.
    """
    rows = dict(sample)
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        value = sample.get(key)
        if isinstance(value, torch.Tensor) and value.ndim == 1:
            rows[key] = value.unsqueeze(0)
    position_ids = compute_mrope_position_ids(rows, get_rope_index)
    if position_ids is not None and position_ids.ndim == 3:
        position_ids = position_ids[:, 0, :]
    return position_ids


def _shift_sample(sample: dict, has_mrope: bool = False) -> dict:
    """Apply per-sample autoregressive shift before concatenation."""
    out = {}
    out["input_ids"] = sample["input_ids"][:-1]
    out["labels"] = sample["labels"][1:]
    out["attention_mask"] = sample["attention_mask"][:-1]

    if (mm_ttids := sample.get("mm_token_type_ids")) is not None:
        mm_ttids = torch.as_tensor(mm_ttids)
        out["mm_token_type_ids"] = mm_ttids[0, :-1] if mm_ttids.ndim == 2 else mm_ttids[:-1]

    if sample.get("vision_token_types") is not None:
        types = torch.as_tensor(sample["vision_token_types"]).reshape(-1)
        if types.shape[0] != len(sample["input_ids"]):
            raise ValueError("vision_token_types must align with the unshifted input_ids")
        if types.numel() and types[-1] >= 0:
            raise ValueError("The next-token shift would truncate an image span; append a text/EOS token")
        out["vision_token_types"] = types[:-1]

    if has_mrope and "position_ids" in sample and sample["position_ids"] is not None:
        out["position_ids"] = sample["position_ids"][:, :-1]

    for key in MEDIA_KEYS:
        if key in sample and sample[key] is not None:
            out[key] = sample[key]
    return out


def _aligned_length(length: int, alignment: int) -> int:
    """Round ``length`` up to ``alignment`` without changing zero-length samples."""
    if alignment < 1:
        raise ValueError(f"sequence_alignment must be at least 1, got {alignment}.")
    return ((length + alignment - 1) // alignment) * alignment


def _build_packed_vlm_sample(
    samples: list[dict],
    pack_size: int,
    padding_idx: int,
    has_mrope: bool = False,
    sequence_alignment: int = 1,
) -> dict:
    """Concatenate shifted VLM samples, including per-document alignment padding."""
    if has_mrope and sequence_alignment > 1:
        raise NotImplementedError("Context-parallel THD packing for multi-axis mRoPE VLMs is not yet implemented.")

    all_input_ids: list[int] = []
    all_labels: list[int] = []
    all_attention_mask: list[int] = []
    all_mm_token_type_ids: list[int] = []
    has_vision_token_types = any(sample.get("vision_token_types") is not None for sample in samples)
    all_vision_token_types: list[int] = []
    all_position_ids_1d: list[int] = []
    mrope_position_ids_list: list[torch.Tensor] = []
    seq_lens: list[int] = []
    seq_lens_padded: list[int] = []

    pixel_values_list: list[torch.Tensor | list[torch.Tensor]] = []
    patch_pixel_values_list: list[torch.Tensor] = []
    num_patches_list: list[torch.Tensor] = []
    image_grid_thw_list: list[torch.Tensor] = []
    image_grid_hws_list: list[torch.Tensor] = []
    image_position_ids_list: list[torch.Tensor] = []
    image_sizes_list: list[torch.Tensor] = []
    pixel_values_videos_list: list[torch.Tensor] = []
    video_grid_thw_list: list[torch.Tensor] = []
    second_per_grid_ts_list: list[torch.Tensor] = []
    n_images = 0
    n_videos = 0

    for seq_idx, sample in enumerate(samples, start=1):
        ids = sample["input_ids"]
        labs = sample["labels"]
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if isinstance(labs, torch.Tensor):
            labs = labs.tolist()

        seq_len = len(ids)
        padded_seq_len = _aligned_length(seq_len, sequence_alignment)
        pad = padded_seq_len - seq_len
        seq_lens.append(seq_len)
        seq_lens_padded.append(padded_seq_len)
        all_input_ids.extend(ids + [padding_idx] * pad)
        all_labels.extend(labs + [-100] * pad)
        all_attention_mask.extend([seq_idx] * padded_seq_len)

        mm_ttids = sample.get("mm_token_type_ids")
        if mm_ttids is not None:
            mm_ttids = mm_ttids.tolist() if isinstance(mm_ttids, torch.Tensor) else list(mm_ttids)
            all_mm_token_type_ids.extend(mm_ttids + [0] * pad)
        else:
            all_mm_token_type_ids.extend([0] * padded_seq_len)

        if has_vision_token_types:
            types = sample.get("vision_token_types")
            if types is not None:
                types = torch.as_tensor(types).reshape(-1).tolist()
                if len(types) != seq_len:
                    raise ValueError("vision_token_types must align with shifted input_ids")
            else:
                types = [-1] * seq_len
            all_vision_token_types.extend(types + [-1] * pad)
        if sample.get("image_grid_hws") is not None:
            image_grid_hws_list.append(sample["image_grid_hws"])
            n_images += sample["image_grid_hws"].shape[0]

        if has_mrope and "position_ids" in sample:
            mrope_position_ids_list.append(sample["position_ids"])
        else:
            all_position_ids_1d.extend(range(padded_seq_len))

        if "pixel_values" in sample and sample["pixel_values"] is not None:
            pixel_values_list.append(sample["pixel_values"])
        if "patch_pixel_values" in sample and sample["patch_pixel_values"] is not None:
            patch_pixel_values_list.append(sample["patch_pixel_values"])
        if "num_patches" in sample and sample["num_patches"] is not None:
            num_patches_list.append(torch.as_tensor(sample["num_patches"], dtype=torch.long))
        if "image_grid_thw" in sample and sample["image_grid_thw"] is not None:
            n_images += sample["image_grid_thw"].shape[0]
            image_grid_thw_list.append(sample["image_grid_thw"])
        if sample.get("image_sizes") is not None:
            image_sizes_list.append(sample["image_sizes"])
            if sample.get("image_grid_thw") is None:
                n_images += sample["image_sizes"].shape[0]
        if "image_position_ids" in sample and sample["image_position_ids"] is not None:
            image_position_ids_list.append(sample["image_position_ids"])
        if "pixel_values_videos" in sample and sample["pixel_values_videos"] is not None:
            pixel_values_videos_list.append(sample["pixel_values_videos"])
        if "video_grid_thw" in sample and sample["video_grid_thw"] is not None:
            n_videos += sample["video_grid_thw"].shape[0]
            video_grid_thw_list.append(sample["video_grid_thw"])
        if "second_per_grid_ts" in sample and sample["second_per_grid_ts"] is not None:
            second_per_grid_ts_list.append(sample["second_per_grid_ts"])

    # No padding here — collater pads to batch-max for efficiency.
    packed = {
        "input_ids": torch.tensor(all_input_ids, dtype=torch.long),
        "labels": torch.tensor(all_labels, dtype=torch.long),
        "attention_mask": torch.tensor(all_attention_mask, dtype=torch.long),
        "mm_token_type_ids": torch.tensor(all_mm_token_type_ids, dtype=torch.long),
        "seq_lens": seq_lens,
        "seq_lens_padded": seq_lens_padded,
        "n_images": n_images,
        "n_videos": n_videos,
    }

    if has_vision_token_types:
        packed["vision_token_types"] = torch.tensor(all_vision_token_types, dtype=torch.long)
    if image_grid_hws_list:
        packed["image_grid_hws"] = torch.cat(image_grid_hws_list)

    if has_mrope and mrope_position_ids_list:
        packed["position_ids"] = torch.cat(mrope_position_ids_list, dim=1)
    else:
        packed["position_ids"] = torch.tensor(all_position_ids_1d, dtype=torch.long)

    if (
        image_sizes_list
        and pixel_values_list
        and all(isinstance(value, torch.Tensor) and value.ndim == 4 for value in pixel_values_list)
    ):
        packed["pixel_values"] = pad_image_tensors(pixel_values_list)
    elif pixel_values_list and all(isinstance(value, torch.Tensor) for value in pixel_values_list):
        if all(value.shape[1:] == pixel_values_list[0].shape[1:] for value in pixel_values_list):
            packed["pixel_values"] = torch.cat(pixel_values_list, dim=0)
        else:
            # Variable-resolution images (e.g. dynamic-resolution processors): keep
            # one tensor per image; the THD collater and the model's feature
            # extractor accept the list form.
            packed["pixel_values"] = [image for value in pixel_values_list for image in value]
    elif pixel_values_list and all(isinstance(value, (list, tuple)) for value in pixel_values_list):
        packed["pixel_values"] = [item for value in pixel_values_list for item in value]
    elif pixel_values_list:
        raise TypeError("Packed VLM pixel_values must be consistently tensors or variable-resolution lists.")
    else:
        packed["pixel_values"] = None
    if image_sizes_list:
        packed["image_sizes"] = torch.cat(image_sizes_list, dim=0)
    if patch_pixel_values_list:
        packed["patch_pixel_values"] = torch.cat(patch_pixel_values_list, dim=0)
    if num_patches_list:
        packed["num_patches"] = torch.cat(num_patches_list, dim=0)
    packed["image_grid_thw"] = torch.cat(image_grid_thw_list, dim=0) if image_grid_thw_list else None
    packed["image_position_ids"] = torch.cat(image_position_ids_list, dim=0) if image_position_ids_list else None
    packed["pixel_values_videos"] = torch.cat(pixel_values_videos_list, dim=0) if pixel_values_videos_list else None
    packed["video_grid_thw"] = torch.cat(video_grid_thw_list, dim=0) if video_grid_thw_list else None
    packed["second_per_grid_ts"] = torch.cat(second_per_grid_ts_list, dim=0) if second_per_grid_ts_list else None

    return packed


# ---------------------------------------------------------------------------
# PackedDatasetWrapper — lazy packing via __getitem__
# ---------------------------------------------------------------------------


@dataclass
class PackedDatasetWrapperConfig:
    """Construction-time configuration for :class:`PackedDatasetWrapper`."""

    pack_size: int = 2048
    """Target packed sequence length (after autoregressive shift)."""
    sequence_alignment: int = 1
    """Per-document token alignment applied during materialization."""
    max_retries: int = 10
    """Max retries when a sample fails to tokenize during materialization."""

    def build(
        self,
        *,
        inner_dataset: "PreTokenizedDatasetWrapper",
        bins: list[list[int]],
        padding_idx: int,
        get_rope_index: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> "PackedDatasetWrapper":
        """Build a :class:`PackedDatasetWrapper` from this config.

        Args:
            inner_dataset: The tokenizing dataset (e.g. ``PreTokenizedDatasetWrapper``).
            bins: Bin assignments from ``greedy_knapsack`` / ``neat_pack_dataset_vlm``.
            padding_idx: Runtime tokenizer padding token ID.
            sequence_alignment: Per-document token alignment from this config.
            get_rope_index: Optional ``model.get_rope_index`` callable for mRoPE support.
        """
        return PackedDatasetWrapper(
            inner_dataset=inner_dataset,
            bins=bins,
            pack_size=self.pack_size,
            padding_idx=padding_idx,
            sequence_alignment=self.sequence_alignment,
            get_rope_index=get_rope_index,
            max_retries=self.max_retries,
        )


class PackedDatasetWrapper(torch.utils.data.Dataset):
    """A Dataset that materializes packs lazily in ``__getitem__``.

    The constructor only stores bin assignments (which sample indices go
    into each pack).  The actual tokenization, media loading, shift, and
    concatenation happen when a pack is requested — inside DataLoader
    worker processes, fully parallel.

    Args:
        inner_dataset: The ``PreTokenizedDatasetWrapper`` that tokenizes
            individual samples.
        bins: List of bins from ``greedy_knapsack``, where each bin is a
            list of sample indices into ``inner_dataset``.
        pack_size: Target packed sequence length (after shift).
        padding_idx: Token ID for padding.
        sequence_alignment: Per-document token alignment included in capacity
            checks and materialization.
        get_rope_index: Optional ``model.get_rope_index`` for mRoPE.
        max_retries: Max retries when a sample fails to tokenize.
    """

    def __init__(
        self,
        inner_dataset,
        bins: list[list[int]],
        pack_size: int,
        padding_idx: int = 0,
        sequence_alignment: int = 1,
        get_rope_index: Callable | None = None,
        max_retries: int = 10,
    ):
        self.inner = inner_dataset
        self.bins = bins
        self.pack_size = pack_size
        self.padding_idx = padding_idx
        if sequence_alignment < 1:
            raise ValueError(f"sequence_alignment must be at least 1, got {sequence_alignment}.")
        self.sequence_alignment = sequence_alignment
        self.get_rope_index = get_rope_index
        self.has_mrope = get_rope_index is not None
        if self.has_mrope and self.sequence_alignment > 1:
            raise NotImplementedError("Context-parallel THD packing for multi-axis mRoPE VLMs is not yet implemented.")
        self.max_retries = max_retries

    def __len__(self):
        return len(self.bins)

    def __getitem__(self, pack_idx: int) -> dict:
        """Materialize one pack: tokenize + shift + concat all samples in the bin."""
        bin_indices = self.bins[pack_idx]
        shifted_samples: list[dict] = []

        for sample_idx in bin_indices:
            sample = self.inner[sample_idx]  # tokenize + load media

            if self.has_mrope and self.get_rope_index is not None:
                mrope_pos = _compute_mrope_position_ids(sample, self.get_rope_index)
                if mrope_pos is not None:
                    sample["position_ids"] = mrope_pos

            shifted = _shift_sample(sample, has_mrope=self.has_mrope)
            seq_len = shifted["input_ids"].shape[0]
            aligned_seq_len = _aligned_length(seq_len, self.sequence_alignment)

            # The aligned length is the actual capacity consumed by THD CP.
            if aligned_seq_len > self.pack_size:
                logger.warning(
                    "Pack %d: sample %d needs %d aligned tokens (%d real, pack_size %d), skipping.",
                    pack_idx,
                    sample_idx,
                    aligned_seq_len,
                    seq_len,
                    self.pack_size,
                )
                continue

            shifted_samples.append(shifted)

        # Truncate if total exceeds pack_size (estimation was wrong)
        total = 0
        kept: list[dict] = []
        for s in shifted_samples:
            aligned_slen = _aligned_length(s["input_ids"].shape[0], self.sequence_alignment)
            if total + aligned_slen <= self.pack_size:
                kept.append(s)
                total += aligned_slen
        if len(kept) < len(shifted_samples):
            # Dropped samples are lost training data, so surface them above DEBUG.
            logger.warning(
                "Pack %d: dropped %d of %d samples that did not fit pack_size %d after tokenization "
                "(%d tokens kept); their estimated lengths were too small.",
                pack_idx,
                len(shifted_samples) - len(kept),
                len(shifted_samples),
                self.pack_size,
                total,
            )

        if not kept:
            # Fallback: return a padding-only pack
            kept = [{"input_ids": torch.tensor([], dtype=torch.long), "labels": torch.tensor([], dtype=torch.long)}]

        return _build_packed_vlm_sample(
            kept,
            self.pack_size,
            self.padding_idx,
            has_mrope=self.has_mrope,
            sequence_alignment=self.sequence_alignment,
        )

    def robust_collate(self, collate_fn):
        """Wrap collate_fn with retry logic, delegating to inner dataset."""
        if hasattr(self.inner, "robust_collate"):
            return self.inner.robust_collate(collate_fn)
        return collate_fn


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass
class NeatPackConfig:
    """Construction-time configuration for the VLM neat-packing pipeline."""

    pack_size: int = 2048
    """Target packed sequence length (after autoregressive shift)."""
    drop_long_samples: bool = False
    """If ``True``, samples whose estimated length exceeds ``pack_size`` are dropped."""
    max_packs: int | None = None
    """Optional cap on the total number of packs produced."""
    packing_ratio: float = 1.0
    """Knapsack bin fill ratio. Values below 1.0 leave headroom for estimation errors."""
    balance_media_tokens: bool = True
    """If ``True``, use VT-balanced knapsack to distribute visual tokens evenly."""
    collate_max_length: int | None = None
    """Optional maximum padded length used by the packed collator."""
    attn_implementation: str | None = None
    """Deprecated packed-mask backend override retained for Python compatibility."""
    packing_format: Literal["neat", "thd"] = "neat"
    """Packed collator format. ``thd`` emits Transformer Engine sequence metadata."""

    raw_image_token_budget: int | None = None
    """Optional fixed planning cost for a raw image without precomputed media metadata."""
    length_workers: int = 0
    """Processes that estimate sample lengths at startup, per rank. 0 or 1 estimates in the
    main process. The packs are the same for any number."""
    pack_groups: int = 1
    """Split the samples into this many groups and pack each on its own, with the copies that a
    ``sample_ratio`` above 1 makes of a record in different groups. Samples of similar length tend to
    share a pack, so otherwise most copies land in one pack. With at least as many groups as a record
    has copies, they land in different packs, which shuffling then spreads over the epoch. Copies are
    known for meta datasets; in other datasets, neighboring samples go to different groups."""

    match_attention_work: bool = False
    """Order the packs by attention work, the sum of their documents' squared lengths, instead of by
    media tokens. ``RankLocalSampler`` gives all data-parallel ranks packs of the same place in the order
    at the same time, so with this set none waits long for a rank whose pack holds a much longer
    document. For models whose full-attention layers dominate the spread in pack cost."""

    def __post_init__(self) -> None:
        if self.pack_groups < 1:
            raise ValueError(f"pack_groups must be at least 1, got {self.pack_groups}")
        if self.length_workers < 0:
            raise ValueError(f"length_workers must not be negative, got {self.length_workers}")
        if self.packing_format not in ("neat", "thd"):
            raise ValueError(f"Unsupported VLM packing_format {self.packing_format!r}; expected 'neat' or 'thd'")

    def build(
        self,
        *,
        dataset: "PreTokenizedDatasetWrapper",
        padding_idx: int,
        ds_raw: HfDataset | torch.utils.data.Dataset | Sequence[ConversationSample] | None = None,
        get_rope_index: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
        processor: "ProcessorMixin | None" = None,
        cp_size: int = 1,
        saved_counts: SavedTokenCounts | None = None,
        record_ids: Sequence[int] | None = None,
    ) -> "PackedDatasetWrapper":
        """Build a neat-packed VLM dataset from this config.

        Args:
            dataset: ``PreTokenizedDatasetWrapper`` for per-sample tokenization.
            padding_idx: Runtime tokenizer padding token ID.
            ds_raw: Raw conversations dataset for fast length estimation. Falls back to
                ``len(dataset)`` when ``None``.
            get_rope_index: Optional ``model.get_rope_index`` callable for mRoPE support.
            processor: Optional HuggingFace processor for accurate media token estimation.
            cp_size: Runtime context-parallel size. THD packing aligns every
                document to ``2 * cp_size`` when greater than one.
            saved_counts: Token counts of ``ds_raw``'s samples made beforehand, used instead of counting.
            record_ids: A number for each of ``ds_raw``'s samples that only copies of a record share,
                for ``pack_groups``. None if copies are neighbors.
        """
        if cp_size < 1:
            raise ValueError(f"cp_size must be at least 1, got {cp_size}.")
        sequence_alignment = 2 * cp_size if self.packing_format == "thd" and cp_size > 1 else 1
        if sequence_alignment > 1:
            if get_rope_index is not None:
                raise NotImplementedError(
                    "Context-parallel THD packing for multi-axis mRoPE VLMs is not yet implemented."
                )
            if self.collate_max_length is not None and self.collate_max_length % sequence_alignment != 0:
                raise ValueError(
                    "VLM THD collate_max_length must be divisible by 2 * cp_size, "
                    f"got collate_max_length={self.collate_max_length}, cp_size={cp_size}."
                )
        return neat_pack_dataset_vlm(
            dataset=dataset,
            pack_size=self.pack_size,
            padding_idx=padding_idx,
            drop_long_samples=self.drop_long_samples,
            max_packs=self.max_packs,
            get_rope_index=get_rope_index,
            ds_raw=ds_raw,
            packing_ratio=self.packing_ratio,
            processor=processor,
            raw_image_token_budget=self.raw_image_token_budget,
            balance_media_tokens=self.balance_media_tokens,
            sequence_alignment=sequence_alignment,
            length_workers=self.length_workers,
            pack_groups=self.pack_groups,
            match_attention_work=self.match_attention_work,
            saved_counts=saved_counts,
            record_ids=record_ids,
        )


def _pack_groups_of_samples(count: int, pack_groups: int, record_ids: Sequence[int] | None) -> list[int]:
    """Return each sample's group: up to ``pack_groups`` copies of a record all get different ones."""
    if record_ids is None or pack_groups == 1:
        return [i % pack_groups for i in range(count)]
    # Dealing the samples out in record order separates a record's copies, wherever they are in the dataset.
    group_of = [0] * count
    for position, i in enumerate(sorted(range(count), key=record_ids.__getitem__)):
        group_of[i] = position % pack_groups
    return group_of


def neat_pack_dataset_vlm(
    dataset: PreTokenizedDatasetWrapper,
    pack_size: int,
    padding_idx: int = 0,
    drop_long_samples: bool = False,
    max_packs: int | None = None,
    get_rope_index: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
    ds_raw: _RawSamples | None = None,
    packing_ratio: float = 1.0,
    processor: ProcessorMixin | None = None,
    balance_media_tokens: bool = True,
    sequence_alignment: int = 1,
    raw_image_token_budget: int | None = None,
    length_workers: int = 0,
    pack_groups: int = 1,
    match_attention_work: bool = False,
    saved_counts: SavedTokenCounts | None = None,
    record_ids: Sequence[int] | None = None,
) -> PackedDatasetWrapper:
    """Create a lazily-packed VLM dataset.

    1. Estimates token lengths from ``ds_raw`` (no tokenization).
    2. Runs knapsack to assign samples to bins.  When
       ``balance_media_tokens=True`` (default), uses a two-phase
       algorithm that balances visual token counts across packs,
       reducing VIT compute/memory imbalance and straggler effects.
    3. Returns a ``PackedDatasetWrapper`` whose ``__getitem__`` tokenizes
       and builds packs on-the-fly in DataLoader workers.

    Args:
        dataset: ``PreTokenizedDatasetWrapper`` for per-sample tokenization.
        pack_size: Target packed sequence length (after shift).
        padding_idx: Token ID for padding.
        drop_long_samples: Drop samples whose estimated length exceeds
            ``pack_size``.
        max_packs: Optional cap on number of packs.
        get_rope_index: Optional ``model.get_rope_index`` for mRoPE.
        ds_raw: Raw dataset (conversations) for fast length estimation.
            Falls back to ``len(dataset)`` if not provided.
        packing_ratio: Fill ratio for knapsack bins (default 1.0).
            E.g. ``0.9`` means knapsack only fills bins to ``pack_size * 0.9``,
            leaving 10% headroom to absorb estimation errors.  This reduces
            overflow drops at ``__getitem__`` time.  The actual ``pack_size``
            is still used as the hard limit.
        processor: Optional HuggingFace processor (e.g. ``Qwen2VLProcessor``).
            Used to extract ``image_processor`` / ``video_processor`` configs
            for accurate media token estimation via ``smart_resize``.
        balance_media_tokens: If True (default), use VT-balanced knapsack
            that distributes visual tokens evenly across packs.  Falls back
            to standard knapsack if no media tokens are detected.
        raw_image_token_budget: Optional fixed cost per image when estimating sample
            lengths without media metadata. Defaults to counting from the image size.
            Processor-provided full conversation token counts take precedence.
        sequence_alignment: Per-document token alignment included in both
            knapsack capacity and lazy materialization.
        length_workers: Processes that estimate sample lengths; 0 or 1 estimates in this
            process. The result does not depend on it. Unused for samples counted beforehand.
        pack_groups: Split the samples into this many groups and pack each on its own, with up to
            that many copies of a record in different groups; see ``NeatPackConfig``.
        saved_counts: Token counts of ``ds_raw``'s samples made beforehand, used instead of counting.
        record_ids: A number for each of ``ds_raw``'s samples that only copies of a record share, for
            ``pack_groups``. None if copies are neighbors.
        match_attention_work: Order the packs by the sum of their documents' squared lengths instead of
            by media tokens. The packs themselves stay the same.

    Returns:
        A ``PackedDatasetWrapper`` (torch Dataset).
    """
    if raw_image_token_budget is not None and raw_image_token_budget <= 0:
        raise ValueError("raw_image_token_budget must be positive")
    if sequence_alignment < 1:
        raise ValueError(f"sequence_alignment must be at least 1, got {sequence_alignment}.")
    if pack_groups < 1:
        raise ValueError(f"pack_groups must be at least 1, got {pack_groups}")
    if saved_counts is not None and (ds_raw is None or len(saved_counts.total_tokens) != len(ds_raw)):
        raise ValueError("saved_counts needs ds_raw, and one count for each of its samples")
    if record_ids is not None and (ds_raw is None or len(record_ids) != len(ds_raw)):
        raise ValueError("record_ids needs ds_raw, and one number for each of its samples")
    if get_rope_index is not None and sequence_alignment > 1:
        raise NotImplementedError("Context-parallel THD packing for multi-axis mRoPE VLMs is not yet implemented.")

    # Lengths are only estimated from raw samples, which come with a tokenizing dataset.
    estimator = LengthEstimator.for_processor(
        processor,
        inject_fake_images=ds_raw is not None and dataset.inject_fake_images,
        raw_image_token_budget=raw_image_token_budget,
    )
    if saved_counts is not None:
        logger.info("Neat packing VLM: using token counts made beforehand.")
    elif estimator.token_counter is not None:
        logger.info("Neat packing VLM: using processor token counts without pixel decoding.")
    elif raw_image_token_budget is not None:
        logger.info("Neat packing VLM: budgeting %d tokens per image without media metadata.", raw_image_token_budget)
    elif estimator.image_cfg is not None or estimator.video_cfg is not None:
        logger.info("Neat packing VLM: using processor configs for media token estimation.")
    elif estimator.count_image_tokens is not None:
        logger.info("Neat packing VLM: using the processor's per-image token count.")
    else:
        logger.warning(
            "Neat packing VLM: no processor provided — media tokens will use "
            "fallback estimate (500/item). Pass processor= for accurate packing."
        )

    # Knapsack bin capacity: leave headroom for estimation inaccuracy
    knapsack_capacity = int(pack_size * packing_ratio)

    # ── Stage 1: estimate lengths (+ media tokens) ───────────────
    estimated_media_tokens: list[int] = []

    if ds_raw is not None:
        N = len(ds_raw)
        logger.info(
            "Neat packing VLM: estimating lengths for %d samples "
            "(pack_size=%d, packing_ratio=%.2f, knapsack_capacity=%d)...",
            N,
            pack_size,
            packing_ratio,
            knapsack_capacity,
        )

        estimated_lengths: list[int] = []
        valid_indices: list[int] = []
        dropped_count = 0
        unsized_media = 0
        log_interval = max(1, N // 10)  # log every 10%
        t0 = time.perf_counter()

        for i, estimate in enumerate(_estimate_lengths(estimator, ds_raw, length_workers, saved_counts)):
            unsized_media += estimate.unsized_media
            est_len = _aligned_length(max(estimate.total_tokens - 1, 0), sequence_alignment)  # -1 for shift
            if est_len > pack_size:
                if drop_long_samples:
                    dropped_count += 1
                    continue
                # Keep it — real length might be shorter; __getitem__ will handle overflow
            est_len = min(est_len, knapsack_capacity)
            estimated_lengths.append(est_len)
            estimated_media_tokens.append(estimate.media_tokens)
            valid_indices.append(i)

            if (i + 1) % log_interval == 0 or (i + 1) == N:
                elapsed = time.perf_counter() - t0
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                logger.info(
                    "  Length estimation: %d/%d (%.0f%%) | %.0f samples/s | dropped %d",
                    i + 1,
                    N,
                    100.0 * (i + 1) / N,
                    rate,
                    dropped_count,
                )

        est_elapsed = time.perf_counter() - t0
        n_visual = sum(1 for vt in estimated_media_tokens if vt > 0)
        logger.info(
            "  Length estimation done in %.1fs (%d valid, %d dropped, %d visual).",
            est_elapsed,
            len(valid_indices),
            dropped_count,
            n_visual,
        )
        if unsized_media:
            logger.warning(
                "Neat packing VLM: %d media items have no mm_inputs_meta and no readable image size the processor "
                "can count tokens for, and were estimated at %d tokens each, so packs may be over- or under-filled.",
                unsized_media,
                _FALLBACK_MEDIA_TOKENS,
            )
    else:
        # No raw dataset — use dataset length, assume uniform distribution
        N = len(dataset)
        logger.info("Neat packing VLM: no ds_raw, using uniform estimate for %d samples.", N)
        uniform_estimate = _aligned_length(knapsack_capacity // 2, sequence_alignment)
        estimated_lengths = [min(uniform_estimate, knapsack_capacity)] * N
        estimated_media_tokens = [0] * N
        valid_indices = list(range(N))

    # ── Stage 2: knapsack ────────────────────────────────────────
    has_visual = any(vt > 0 for vt in estimated_media_tokens)
    use_vt_balanced = balance_media_tokens and has_visual
    if balance_media_tokens and not has_visual:
        logger.info("Neat packing VLM: no visual samples detected, using standard knapsack.")
    logger.info(
        "Neat packing VLM: running %s knapsack on %d samples in %d group(s)...",
        "VT-balanced" if use_vt_balanced else "greedy",
        len(estimated_lengths),
        pack_groups,
    )
    t1 = time.perf_counter()
    groups: list[list[int]] = [[] for _ in range(pack_groups)]
    group_of = _pack_groups_of_samples(N, pack_groups, record_ids)
    for j, i in enumerate(valid_indices):
        groups[group_of[i]].append(j)
    bins_local: list[list[int]] = []
    for group in groups:
        lengths = [estimated_lengths[j] for j in group]
        if use_vt_balanced:
            group_bins = greedy_knapsack_vt_balanced(
                lengths, knapsack_capacity, [estimated_media_tokens[j] for j in group]
            )
        else:
            group_bins = greedy_knapsack(lengths, knapsack_capacity)
        bins_local.extend([group[k] for k in group_bin] for group_bin in group_bins)
    if use_vt_balanced and pack_groups > 1:
        # Consecutive packs should have similar visual work across groups too.
        bins_local.sort(key=lambda group_bin: sum(estimated_media_tokens[j] for j in group_bin))
    if max_packs is not None:
        bins_local = bins_local[:max_packs]
    if match_attention_work:
        # After the cap, which would otherwise keep only the packs with the least work.
        bins_local.sort(key=lambda group_bin: sum(estimated_lengths[j] ** 2 for j in group_bin))
    logger.info("  Knapsack done in %.1fs.", time.perf_counter() - t1)

    # Convert local bin indices back to real dataset indices
    bins = [[valid_indices[j] for j in bin_local] for bin_local in bins_local]

    # ── Packing statistics ──────────────────────────────────────
    total_est_tokens = sum(estimated_lengths)
    n_packs = len(bins)
    utilization = 100.0 * total_est_tokens / (n_packs * pack_size) if n_packs else 0

    samples_per_pack = [len(b) for b in bins]
    avg_samples = sum(samples_per_pack) / n_packs if n_packs else 0
    min_samples = min(samples_per_pack) if samples_per_pack else 0
    max_samples = max(samples_per_pack) if samples_per_pack else 0

    est_arr = estimated_lengths
    avg_len = sum(est_arr) / len(est_arr) if est_arr else 0
    min_len = min(est_arr) if est_arr else 0
    max_len = max(est_arr) if est_arr else 0

    logger.info(
        "Neat packing VLM: %d samples -> %d packs (estimated utilization: %.1f%%)",
        len(valid_indices),
        n_packs,
        utilization,
    )
    logger.info(
        "  Samples per pack: avg=%.1f, min=%d, max=%d",
        avg_samples,
        min_samples,
        max_samples,
    )
    logger.info(
        "  Estimated token lengths: avg=%.0f, min=%d, max=%d",
        avg_len,
        min_len,
        max_len,
    )

    # ── Return lazy dataset ──────────────────────────────────────
    return PackedDatasetWrapperConfig(pack_size=pack_size, sequence_alignment=sequence_alignment).build(
        inner_dataset=dataset,
        bins=bins,
        padding_idx=padding_idx,
        get_rope_index=get_rope_index,
    )
