# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stream an Ergo export into an indexed floating AutoModel checkpoint.

Run with ``uv run python tools/checkpoint/prepare_ergo.py SOURCE DESTINATION``.
SOURCE is the release's model/ directory, not its parent. --verify-only checks
the full manifest/header coverage without reading weight payloads. A separate
destination keeps the original release immutable. The index is published last.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from nemo_automodel.components.models.ergo.config import ErgoConfig

_SLAB = re.compile(r"(layers\.\d+\.feed_forward\.(up_proj|down_proj))\[(\d+):(\d+)\]")
_DTYPES = {"F32": (torch.float32, 4), "BF16": (torch.bfloat16, 2)}


@dataclass(frozen=True)
class SourceTensor:
    """One manifest entry; expert ranges are half-open global expert IDs."""

    shard: str
    name: str
    shape: tuple[int, ...]
    dtype: str
    stack: str
    first_expert: int | None
    end_expert: int | None


def expected_tensors(config: ErgoConfig) -> dict[str, tuple[int, ...]]:
    """Return every logical vendor tensor shape without allocating a model."""
    h, e, inner = config.hidden_size, config.num_experts, config.moe_intermediate_size
    result = {
        "tok_embeddings.weight": (config.vocab_size, h),
        "output.weight": (config.vocab_size, h),
        "norm.weight": (h,),
    }
    for layer in range(config.num_hidden_layers):
        prefix = f"layers.{layer}."
        result[prefix + "attention.wqkv.weight"] = (
            (config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim,
            h,
        )
        result[prefix + "attention.wo.weight"] = (h, h)
        for name in ("attention.q_norm", "attention.k_norm"):
            result[prefix + name + ".weight"] = (config.head_dim,)
        for name in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
            result[prefix + name + ".weight"] = (h,)
        for name in ("post_attention_residual", "post_ffn_residual"):
            result[prefix + name + ".scale"] = (h,)
        ffn = prefix + "feed_forward."
        if layer < config.num_dense_blocks:
            result[ffn + "up.weight"] = (config.first_dense_intermediate_size, h)
            result[ffn + "down.weight"] = (h, config.first_dense_intermediate_size)
        else:
            result.update(
                {
                    ffn + "gate_kernel": (h, e),
                    ffn + "router_bias": (e,),
                    ffn + "up_proj": (e, h, inner),
                    ffn + "down_proj": (e, inner, h),
                    ffn + "expert_output_norm.scale": (e, h),
                    ffn + "shared_up_proj": (h, config.shared_intermediate_size),
                    ffn + "shared_down_proj": (config.shared_intermediate_size, h),
                    ffn + "shared_expert_output_norm.scale": (h,),
                }
            )
    return result


def inspect_manifest(source: Path, config: ErgoConfig) -> list[SourceTensor]:
    """Validate source headers and exhaustive, nonoverlapping tensor coverage."""
    manifest = json.loads((source / "ergo_export_manifest.json").read_text())
    if manifest.get("format") != "ergo_safetensors" or manifest.get("format_version") != 1:
        raise ValueError("Expected ergo_safetensors manifest format_version=1")
    expected = expected_tensors(config)
    coverage: dict[str, set[int]] = {}
    files: set[str] = set()
    result = []
    for raw in manifest["shards"]:
        shard, name, dtype = raw["shard"], raw["tensor"], raw["dtype"]
        if Path(shard).name != shard or shard in files or not shard.endswith(".safetensors"):
            raise ValueError(f"Unsafe or duplicate shard path: {shard!r}")
        path = source / shard
        if path.is_symlink() or path.stat().st_size != raw["written_bytes"]:
            raise ValueError(f"Source size/path mismatch: {shard}")
        files.add(shard)
        if dtype not in _DTYPES:
            raise ValueError(f"Unsupported source dtype {dtype!r}")
        shape = tuple(raw["shape"])
        slab = _SLAB.fullmatch(name)
        stack = slab[1] if slab else name
        first, end = (int(slab[3]), int(slab[4])) if slab else (None, None)
        if stack not in expected:
            raise ValueError(f"Unexpected source tensor: {name}")
        if slab:
            if not 0 <= first < end <= config.num_experts:
                raise ValueError(f"Invalid expert range: {name}")
            wanted = (end - first, *expected[stack][1:])
            indices = set(range(first, end))
        else:
            wanted = expected[stack]
            indices = set(range(config.num_experts)) if stack.endswith((".up_proj", ".down_proj")) else {0}
        if shape != wanted or coverage.get(stack, set()) & indices:
            raise ValueError(f"Incorrect shape or overlapping tensor range: {name}")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            if handle.keys() != [name]:
                raise ValueError(f"Shard keys differ from manifest: {shard}")
            tensor = handle.get_slice(name)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != dtype:
                raise ValueError(f"Shard header differs from manifest: {shard}")
        coverage.setdefault(stack, set()).update(indices)
        result.append(SourceTensor(shard, name, shape, dtype, stack, first, end))
    for name in expected:
        wanted = set(range(config.num_experts)) if name.endswith((".up_proj", ".down_proj")) else {0}
        if coverage.get(name) != wanted:
            raise ValueError(f"Missing tensor or expert range: {name}")
    return result


def canonical_name(name: str) -> tuple[str, bool]:
    """Map a nonexpert source name and whether its matrix must transpose."""
    if name == "tok_embeddings.weight":
        return "model.embed_tokens.weight", False
    if name == "output.weight":
        return "lm_head.weight", False
    mapping = {
        ".feed_forward.gate_kernel": (".feed_forward.gate.weight", True),
        ".feed_forward.router_bias": (".feed_forward.gate.e_score_correction_bias", False),
        ".feed_forward.expert_output_norm.scale": (".feed_forward.experts.output_transform.scale", False),
        ".feed_forward.shared_up_proj": (".feed_forward.shared.up.weight", True),
        ".feed_forward.shared_down_proj": (".feed_forward.shared.down.weight", True),
        ".feed_forward.shared_expert_output_norm.scale": (".feed_forward.shared_norm.weight", False),
    }
    for suffix, (replacement, transpose) in mapping.items():
        if name.endswith(suffix):
            return "model." + name.removesuffix(suffix) + replacement, transpose
    return "model." + name, False


def _write_tensors(path: Path, tensors: list[tuple[str, tuple[int, ...], str, Iterator[torch.Tensor]]]) -> int:
    """Write one bounded source shard with multiple canonical expert keys.

    Tensor payloads stream sequentially; only the header and one chunk are
    resident. Keeping one output file per source shard avoids multiplying the
    release's file count by the number of experts in each slab.
    """
    metadata, offset = {}, 0
    for name, shape, dtype, _ in tensors:
        size = math.prod(shape) * _DTYPES[dtype][1]
        metadata[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    header = json.dumps(metadata, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    temporary = path.with_suffix(".safetensors.partial")
    with temporary.open("xb") as out:
        out.write(struct.pack("<Q", len(header)))
        out.write(header)
        for name, shape, dtype, chunks in tensors:
            written = 0
            for chunk in chunks:
                data = chunk.contiguous().view(torch.uint8).numpy().tobytes()
                out.write(data)
                written += len(data)
            if written != math.prod(shape) * _DTYPES[dtype][1]:
                raise ValueError(f"Incorrect streamed byte count for {name}")
    temporary.replace(path)
    return offset


def prepare(
    source: Path, destination: Path, *, router_round_bf16: bool = True, chunk_bytes: int = 64 << 20
) -> dict[str, Any]:
    """Prepare bounded shards and publish their index after all checks succeed.

    Args:
        source: Immutable vendor model directory containing the manifest.
        destination: New directory outside the source, which must not already exist.
        router_round_bf16: Reproduce the serving loader's one-time router rounding.
        chunk_bytes: Approximate payload per chunk; transposes and serialization
            may temporarily hold several chunks, never a complete expert slab.

    Returns:
        Import record with source manifest identity, output bytes and shard count.
        A failed import never publishes a final index; use a new destination to retry.
    """
    if chunk_bytes < 4096:
        raise ValueError("chunk_bytes must be at least 4096")
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("Destination must be outside the immutable source directory")
    if destination.exists():
        raise FileExistsError(destination)
    config_data = json.loads((source / "config.json").read_text())
    config = ErgoConfig(**config_data)
    entries = inspect_manifest(source, config)
    required_bytes = sum(
        math.prod(e.shape) * (4 if e.stack.endswith(".gate_kernel") else _DTYPES[e.dtype][1]) for e in entries
    )
    parent = destination.parent
    while not parent.exists():
        parent = parent.parent
    # Headers and retained filesystem reserve are separate from payload sizing.
    if shutil.disk_usage(parent).free < required_bytes + max(required_bytes // 100, 1 << 20):
        raise OSError(f"Insufficient destination space: need {required_bytes} tensor bytes plus reserve")
    destination.mkdir(parents=True, exist_ok=False)
    weight_map: dict[str, str] = {}
    total_bytes = 0

    def chunks(
        view: Any, shape: tuple[int, ...], dtype: str, transpose: bool, expert: int | None, is_gate: bool
    ) -> Iterator[torch.Tensor]:
        width = math.prod(shape[1:])
        rows = max(1, chunk_bytes // (_DTYPES[dtype][1] * width))
        for start in range(0, shape[0], rows):
            stop = min(start + rows, shape[0])
            if expert is not None:
                value = view[expert : expert + 1, :, start:stop].squeeze(0).t()
            elif transpose:
                value = view[:, start:stop].t()
            else:
                value = view[start:stop]
            if is_gate:
                value = (value.to(torch.bfloat16) if router_round_bf16 else value).float()
            yield value

    for number, entry in enumerate(entries, start=1):
        shard = f"model-{number:06d}.safetensors"
        with safe_open(str(source / entry.shard), framework="pt", device="cpu") as handle:
            view = handle.get_slice(entry.name)
            if entry.stack.endswith((".up_proj", ".down_proj")):
                first = entry.first_expert or 0
                prefix, projection = entry.stack.rsplit(".", 1)
                specs = [
                    (
                        f"model.{prefix}.experts.{first + i}.{projection}.weight",
                        (entry.shape[-1], entry.shape[-2]),
                        True,
                        i,
                    )
                    for i in range(entry.shape[0])
                ]
            else:
                name, transpose = canonical_name(entry.name)
                specs = [(name, entry.shape[::-1] if transpose else entry.shape, transpose, None)]
            tensors = []
            for name, shape, transpose, expert in specs:
                if name in weight_map:
                    raise ValueError(f"Duplicate output tensor {name}")
                is_gate = name.endswith(".gate.weight")
                dtype = "F32" if is_gate else entry.dtype
                tensors.append((name, shape, dtype, chunks(view, shape, dtype, transpose, expert, is_gate)))
                weight_map[name] = shard
            total_bytes += _write_tensors(destination / shard, tensors)
    config_data["ergo_checkpoint_format"] = "automodel_v1"
    (destination / "config.json").write_text(json.dumps(config_data, indent=2) + "\n")
    for name in ("tokenizer.model", "tokenizer_config.json", "generation_config.json"):
        if (source / name).exists():
            shutil.copy2(source / name, destination / name)
    record = {
        "source_manifest_sha256": hashlib.sha256((source / "ergo_export_manifest.json").read_bytes()).hexdigest(),
        "router_round_bf16_on_import": router_round_bf16,
        "tensor_bytes": total_bytes,
        "shards": len(entries),
        "tensors": len(weight_map),
        "chunk_bytes": chunk_bytes,
    }
    (destination / "ergo_import.json").write_text(json.dumps(record, indent=2) + "\n")
    index_tmp = destination / "model.safetensors.index.json.tmp"
    index_tmp.write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2) + "\n"
    )
    index_tmp.replace(destination / "model.safetensors.index.json")
    return record


def main() -> None:
    """Validate or prepare a checkpoint from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, nargs="?")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--preserve-router", action="store_true", help="Skip serving-compatible BF16 import rounding")
    parser.add_argument("--chunk-mib", type=int, default=64)
    args = parser.parse_args()
    if args.verify_only:
        config = ErgoConfig(**json.loads((args.source / "config.json").read_text()))
        print(json.dumps({"validated_shards": len(inspect_manifest(args.source, config))}))
    elif args.destination is None:
        parser.error("destination is required unless --verify-only is used")
    else:
        print(
            json.dumps(
                prepare(
                    args.source,
                    args.destination,
                    router_round_bf16=not args.preserve_router,
                    chunk_bytes=args.chunk_mib << 20,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
