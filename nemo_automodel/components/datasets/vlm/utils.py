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

import io
import logging
import os
import re
import threading
from collections import OrderedDict
from typing import Iterable

import torch
from PIL import Image

logger = logging.getLogger(__name__)

try:
    import lmdb

    HAVE_LMDB = True
except ImportError:
    HAVE_LMDB = False


_lmdb_env_cache: dict[str, "lmdb.Environment"] = {}


def _resolve_lmdb_image(path):
    """Read an image from an LMDB database.

    Paths use the format ``<lmdb_dir>::<key>``, e.g.
    ``/data/my_db.lmdb::0000000087``.

    Returns:
        PIL.Image.Image: The decoded image.
    """
    if not HAVE_LMDB:
        raise ImportError("lmdb package is required to load LMDB images: pip install lmdb")

    lmdb_path, key = path.split("::", 1)
    if lmdb_path not in _lmdb_env_cache:
        _lmdb_env_cache[lmdb_path] = lmdb.open(lmdb_path, readonly=True, lock=False)
    env = _lmdb_env_cache[lmdb_path]
    with env.begin() as txn:
        data = txn.get(key.encode())
    if data is None:
        raise KeyError(f"Key '{key}' not found in LMDB database '{lmdb_path}'")
    return Image.open(io.BytesIO(data)).convert("RGB")


# Energon's ``ByteRangeStore`` key format: ``<path>#bytes=<offset>:<size>``.
_BYTE_RANGE_RE = re.compile(r"^(?P<path>.+)#bytes=(?P<offset>\d+):(?P<size>\d+)$")
_BYTE_RANGE_MAX_OPEN_FILES = 64
_byte_range_fd_cache: OrderedDict[str, int] = OrderedDict()
_byte_range_fd_lock = threading.Lock()


def _resolve_byte_range_image(path: str) -> Image.Image:
    """Read an image stored as a byte range of a larger file.

    Paths use Energon's ``ByteRangeStore`` key format ``<file>#bytes=<offset>:<size>``,
    e.g. ``/data/shard_00007.tar#bytes=1536:48213`` for an image held uncompressed in a
    tar shard, its content starting 1536 bytes into the file. Only those bytes are read
    (``os.pread``); the file is not parsed. Each process keeps up to
    ``_BYTE_RANGE_MAX_OPEN_FILES`` files open, closing the least recently used first, so
    images from the same shard share one open.

    Args:
        path: Image path in the format above.

    Returns:
        The decoded RGB image.
    """
    match = _BYTE_RANGE_RE.match(path)
    if match is None:
        raise ValueError(f"Not a byte-range image path: {path!r}")
    file_path, offset, size = match["path"], int(match["offset"]), int(match["size"])
    with _byte_range_fd_lock:
        fd = _byte_range_fd_cache.pop(file_path, None)
        if fd is None:
            fd = os.open(file_path, os.O_RDONLY)
            while len(_byte_range_fd_cache) >= _BYTE_RANGE_MAX_OPEN_FILES:
                os.close(_byte_range_fd_cache.popitem(last=False)[1])
        _byte_range_fd_cache[file_path] = fd
        # Read through a duplicate, so a cached descriptor that another thread evicts (and the
        # OS hands out again) is never read here.
        fd = os.dup(fd)
    try:
        data = os.pread(fd, size, offset)
    finally:
        os.close(fd)
    if len(data) != size:
        raise ValueError(f"'{file_path}' holds {len(data)} of the {size} bytes at offset {offset}")
    return Image.open(io.BytesIO(data)).convert("RGB")


def _read_video_frames(video_path, processor=None, frame_indices=None, return_metadata=False):
    """Read and sample video frames from a video file using decord.

    If *frame_indices* is provided (e.g. from a dataset annotation), those
    exact frame numbers are used.  Otherwise, frame sampling uses the same
    ``smart_nframes`` + ``linspace`` strategy as ``qwen_vl_utils`` to ensure
    that preloaded frames are identical to those produced by the processor's
    own video pipeline.

    Args:
        video_path: Path to the video file.
        processor: HuggingFace processor whose ``video_processor`` supplies
            default fps / max_frames / min_frames.
        frame_indices: Explicit list of 0-based frame indices to extract.
        return_metadata: If True, return ``(frames, video_fps, used_indices)``
            so callers can preserve timing information for timestamp calculation.

    Returns:
        list[PIL.Image.Image]: Sampled video frames as RGB PIL Images.
        If *return_metadata* is True, returns
        ``(frames, video_fps, used_indices)`` instead.
    """
    try:
        import decord
    except ImportError as exc:
        raise RuntimeError(
            "decord is required to read video files; install it with: pip install nemo-automodel[vlm-media]"
        ) from exc
    import torch as _torch

    decord.bridge.set_bridge("native")
    vr = decord.VideoReader(video_path)
    total_frames = len(vr)
    if total_frames == 0:
        raise ValueError(f"Video has no frames: {video_path}")

    video_fps = vr.get_avg_fps()

    # Determine temporal_patch_size for even-frame alignment (default 2)
    temporal_patch_size = 2
    if processor is not None and hasattr(processor, "video_processor"):
        temporal_patch_size = getattr(processor.video_processor, "temporal_patch_size", 2)

    if frame_indices is not None:
        # Use explicitly specified frame indices, clamp to valid range
        indices = [min(i, total_frames - 1) for i in frame_indices]
        # Pad to temporal_patch_size alignment
        remainder = len(indices) % temporal_patch_size
        if remainder != 0:
            indices.extend([indices[-1]] * (temporal_patch_size - remainder))
    else:
        # Get frame sampling config from processor
        target_fps = None
        max_frames = None
        min_frames = 4
        if processor is not None and hasattr(processor, "video_processor"):
            vp = processor.video_processor
            target_fps = getattr(vp, "fps", None)
            max_frames = getattr(vp, "max_frames", None)
            min_frames = getattr(vp, "min_frames", min_frames)

        # ---------------------------------------------------------------
        # Calculate target frame count using the same algorithm as
        # qwen_vl_utils.smart_nframes:
        #   nframes = total_frames / video_fps * target_fps
        #   clamped to [min_frames, min(max_frames, total_frames)]
        #   rounded UP to temporal_patch_size alignment
        # ---------------------------------------------------------------
        if target_fps is not None and video_fps > 0:
            nframes = total_frames / video_fps * target_fps
        else:
            nframes = float(total_frames)

        nframes = max(nframes, min_frames)
        if max_frames is not None:
            nframes = min(nframes, max_frames)
        nframes = min(nframes, total_frames)

        # Round UP to temporal_patch_size boundary (matches sampler,
        # HF video processor, and LLaMA-Factory).  When nframes exceeds
        # total_frames after rounding, linspace naturally repeats the
        # last frame indices which is the standard padding approach.
        nframes = int(nframes)
        remainder = nframes % temporal_patch_size
        if remainder != 0:
            nframes += temporal_patch_size - remainder
        nframes = max(nframes, temporal_patch_size)

        # Uniformly sample frame indices (matching qwen_vl_utils linspace).
        indices = _torch.linspace(0, total_frames - 1, nframes).round().long().tolist()

    frames = vr.get_batch(indices).asnumpy()
    pil_frames = [Image.fromarray(f).convert("RGB") for f in frames]
    if return_metadata:
        return pil_frames, video_fps, indices
    return pil_frames


def _preload_media(example, processor=None, preserve_video_metadata=False):
    """Pre-load image and video files in a conversation example.

    Images are loaded as PIL RGB Images.
    Videos are decoded into lists of PIL RGB Images (sampled frames).

    When *preserve_video_metadata* is ``True``, the original video fps and
    the sampled frame indices are stored on each video content item as
    ``_video_fps`` and ``_frame_indices``.  This allows downstream code
    (e.g. :func:`_build_video_metadata`) to construct ``VideoMetadata``
    for the processor so it inserts correct timestamps.

    The input *example* is not modified: decoded media is written into a copy
    of the conversation, and a new example dict is returned.  Datasets that
    keep their records in memory (e.g. a list from :func:`make_meta_dataset`)
    would otherwise keep every decoded image alive in each DataLoader worker.
    """
    conversation = example.get("conversation")
    if not conversation:
        return example
    conversation = [
        {**message, "content": [dict(item) for item in message["content"]]}
        if isinstance(message.get("content"), list)
        else message
        for message in conversation
    ]
    example = {**example, "conversation": conversation}
    for message in conversation:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            media_type = item.get("type")
            if media_type == "image":
                img = item.get("image")
                if isinstance(img, str):
                    if "::" in img and not os.path.isfile(img):  # a file or folder name can contain "::" too
                        item["image"] = _resolve_lmdb_image(img)
                    elif _BYTE_RANGE_RE.match(img):
                        item["image"] = _resolve_byte_range_image(img)
                    else:
                        item["image"] = Image.open(img).convert("RGB")
                elif isinstance(img, Image.Image):
                    item["image"] = img.convert("RGB")
            elif media_type == "video":
                vid = item.get("video")
                if isinstance(vid, str):
                    if preserve_video_metadata:
                        frames, fps, indices = _read_video_frames(
                            vid,
                            processor,
                            frame_indices=item.get("frame_indices"),
                            return_metadata=True,
                        )
                        item["video"] = frames
                        item["_video_fps"] = fps
                        item["_frame_indices"] = indices
                    else:
                        item["video"] = _read_video_frames(
                            vid,
                            processor,
                            frame_indices=item.get("frame_indices"),
                        )
                elif isinstance(vid, (list, tuple)) and vid and all(isinstance(f, str) for f in vid):
                    # Pre-extracted frame sequence: every entry is an image path,
                    # so frames load directly -- no video decoder required.
                    temporal_patch_size = 2
                    if processor is not None and hasattr(processor, "video_processor"):
                        temporal_patch_size = getattr(processor.video_processor, "temporal_patch_size", 2)
                    frames = [Image.open(f).convert("RGB") for f in vid]
                    indices = list(range(len(frames)))
                    # Pad to temporal_patch_size alignment by repeating the last
                    # frame, mirroring the decord path above.
                    remainder = len(indices) % temporal_patch_size
                    if remainder != 0:
                        pad = temporal_patch_size - remainder
                        frames.extend([frames[-1]] * pad)
                        indices.extend([indices[-1]] * pad)
                    item["video"] = frames
                    if preserve_video_metadata:
                        fps = item.get("fps")
                        if fps is None and processor is not None and hasattr(processor, "video_processor"):
                            fps = getattr(processor.video_processor, "fps", None)
                        if fps is None:
                            raise ValueError(
                                "fps is required for pre-extracted frame sequences when "
                                "preserve_video_metadata is enabled, but none could be resolved. "
                                "Set an 'fps' field on the video content item, or configure 'fps' "
                                "on the processor's video_processor so that correct timestamps can "
                                "be built for the extracted frames."
                            )
                        item["_video_fps"] = fps
                        item["_frame_indices"] = indices
    return example


def _build_video_metadata(conversation):
    """Build a list of ``VideoMetadata`` from preserved ``_video_fps`` / ``_frame_indices``.

    ``_preload_media(preserve_video_metadata=True)`` stores these on each
    video content item.  Passing the resulting metadata to the processor
    ensures correct timestamps and prevents double frame-sampling.

    Returns an empty list if no video metadata is found.
    """
    from transformers.video_utils import VideoMetadata

    metadata_list = []
    for msg in conversation:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "video":
                continue
            fps = item.get("_video_fps")
            indices = item.get("_frame_indices")
            video = item.get("video")
            if fps is not None and indices is not None and video is not None:
                metadata_list.append(
                    VideoMetadata(
                        total_num_frames=len(video),
                        fps=fps,
                        frames_indices=list(indices),
                    )
                )
    return metadata_list


def default_stop_tokens(processor) -> Iterable[str]:
    """Return default generation stop tokens for a processor tokenizer."""
    tokenizer = getattr(processor, "tokenizer", None)
    eos_token = getattr(tokenizer, "eos_token", None) if tokenizer is not None else None
    candidates = [
        "<end_of_turn>",
        "<|im_end|>",
        "<|eot_id|>",
    ]
    if eos_token is not None:
        candidates.append(eos_token)
    return tuple(candidates)


def json2token(obj, sort_json_key: bool = True):
    """
    Convert an ordered JSON object into a token sequence.

    From NeMo's automodel_datasets.py
    """
    if type(obj) is dict:
        if len(obj) == 1 and "text_sequence" in obj:
            return obj["text_sequence"]
        output = ""
        keys = sorted(obj.keys(), reverse=True) if sort_json_key else obj.keys()
        for k in keys:
            output += rf"<s_{k}>" + json2token(obj[k], sort_json_key) + rf"</s_{k}>"
        return output
    if type(obj) is list:
        return r"<sep/>".join([json2token(item, sort_json_key) for item in obj])
    return str(obj)


def process_text_batch(
    processor,
    texts: list[str],
    images: list | None = None,
) -> dict[str, torch.Tensor]:
    """
    Process a batch of texts and optionally images.

    Args:
        processor: The processor to use for tokenization and image processing
        texts: List of text strings to process
        images: Optional list of images to process

    Returns:
        Dict containing processed batch data
    """
    if images is not None:
        batch = processor(
            text=texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        if "pixel_values" in batch:
            batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
    else:
        batch = processor(
            text=texts,
            padding=True,
            return_tensors="pt",
        )

    return batch


def set_image_pixel_bounds(processor, *, max_pixels: int | None = None, min_pixels: int | None = None) -> None:
    """Clamp a VLM processor's per-image resolution.

    A draft-training batch is truncated to ``seq_length`` and the assistant turn
    the draft is supervised on sits at the *end* of the sequence. Qwen VL
    processors default to a per-image ``max_pixels`` large enough to emit more
    vision tokens than the whole budget, in which case truncation removes the
    assistant turn outright, the label scan finds no assistant marker, and the
    resulting ``loss_mask`` is all zeros.

    Answer regeneration must apply the same bounds as training: the answer is
    conditioned on whatever resolution the target saw, so regenerating at a
    higher one supervises the draft against an image it never gets.

    Args:
        processor: A HuggingFace processor; a no-op when it has no image processor.
        max_pixels: Per-image pixel ceiling, or None to keep the default.
        min_pixels: Per-image pixel floor, or None to keep the default.
    """
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        return
    for attribute, value in (("max_pixels", max_pixels), ("min_pixels", min_pixels)):
        if value is None:
            continue
        setattr(image_processor, attribute, int(value))
        # transformers >= 5 reads the bounds off ``size`` when it is present,
        # falling back to the flat attributes only when it is not.
        size = getattr(image_processor, "size", None)
        if isinstance(size, dict) and attribute in size:
            size[attribute] = int(value)
        logger.info("Capped processor %s at %d", attribute, int(value))
