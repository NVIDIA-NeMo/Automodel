# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""River-1 document-aware conditional memory with row-owner lookup.

Architecture reference (modeling_river1.py, numerics_river1.py and engram.json)
https://huggingface.co/riverai-org/River-1-Base/tree/ddbd2d063c14c2d8f905eba3088f02e3214776cc
River-1 Open Model License Agreement, Copyright © River AI Inc.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.models.qwen3_8_flash_next.engram import Qwen3_8_FlashNextEngramTableConfig

from . import fused

if TYPE_CHECKING:
    from .config import River1Config


class River1Engram(nn.Module):
    """Inject gated token n-gram memory into all residual streams.

    Args:
        config: Model configuration with Engram hash, table and stream dimensions.
        layer_idx: Global transformer layer index that selects the checkpoint's table and hash parameters.
        fused: Run the smooth gate as one compiled chain.
    """

    def __init__(self, config: River1Config, layer_idx: int, fused: bool = False) -> None:
        super().__init__()
        cfg = config.engram_config
        self.cp_mesh: DeviceMesh | None = None
        self.layer_idx = layer_idx
        self.max_ngram = int(cfg["max_ngram"])
        self.heads = int(cfg["heads"])
        dim = int(cfg["dim"])
        self.rows = config.engram_table_rows(layer_idx)
        self.vocab_size = config.vocab_size
        self.qk_eps = config.qk_norm_eps
        self.smooth = config.numerical_contract.get("engram_gate_smooth", True)
        self.initializer_range = config.initializer_range
        self.table = Qwen3_8_FlashNextEngramTableConfig(
            self.rows, dim, initializer_range=self.initializer_range, strict_validation=False, allow_uneven_rows=True
        ).build(
            process_group=None,
            dtype=torch.bfloat16,
            bind_owner_group_later=dist.is_initialized() and dist.get_world_size() > 1,
        )
        self.wkv = nn.Parameter(
            torch.empty(
                (self.max_ngram - 1) * self.heads * dim,
                (config.mhc_streams + 1) * config.hidden_size,
                dtype=torch.bfloat16,
            )
        )
        self.q = nn.Parameter(torch.ones(config.mhc_streams, config.hidden_size, dtype=torch.bfloat16))
        self.k = nn.Parameter(torch.ones_like(self.q))
        self.hash_tensors: tuple[torch.Tensor, ...] = ()
        self.fused = fused and self.smooth
        nn.init.normal_(self.wkv, std=self.initializer_range)

    @torch.no_grad()
    def init_weights(self) -> None:
        """Initialize the local table shard, projection and stream-wise gains in place."""
        self.table.reset_parameters()
        nn.init.normal_(self.wkv, std=self.initializer_range)
        self.q.fill_(1)
        self.k.fill_(1)

    def bind_owner_mesh(self, mesh: DeviceMesh) -> nn.Parameter:
        """Allocate the local row shard before FSDP wraps the surrounding module.

        Args:
            mesh: One-dimensional DP/CP owner mesh for this pipeline stage.

        Returns:
            Global table parameter with Shard(0) placement, to exclude from FSDP gathering.
        """
        return self.table.parallelize_weight(mesh)

    def attach_asset(self, path: str | Path) -> None:
        """Read and validate this layer's released token map and hash parameters.

        Args:
            path: Path to the checkpoint's companion Engram JSON asset.
        """
        with Path(path).open() as handle:
            asset = json.load(handle)
        if asset["hash_algorithm"] != "splitmix64-multiplicative-xor-v1":
            raise ValueError(f"Unsupported River-1 Engram hash: {asset['hash_algorithm']}")
        if self.max_ngram != asset["max_ngram"] or self.heads != asset["heads"]:
            raise ValueError("Engram asset and configuration disagree on n-gram order or head count")
        matches = [entry for entry in asset["layers"] if entry["layer"] == self.layer_idx]
        if len(matches) != 1:
            raise ValueError(f"Expected one Engram asset entry for layer {self.layer_idx}")
        layer = matches[0]
        if layer["rows"] != self.rows:
            raise ValueError("Engram asset row count does not match the configured table")
        if len(asset["token_map"]) != self.vocab_size:
            raise ValueError("Engram token map must contain one entry per vocabulary token")
        primes, offsets = layer["primes"], layer["offsets"]
        lookups = (self.max_ngram - 1) * self.heads
        if len(primes) != lookups or len(offsets) != lookups or len(layer["multipliers"]) != self.max_ngram:
            raise ValueError("Invalid Engram hash parameter dimensions")
        if any(p < 1 or o < 0 or o + p > self.rows for p, o in zip(primes, offsets, strict=True)):
            raise ValueError("Engram hash bucket exceeds the configured table")
        self.pad = int(asset["pad_compressed_id"])
        self.hash_tensors = tuple(
            torch.tensor(values, dtype=torch.long, device="cpu")
            for values in (asset["token_map"], layer["multipliers"], primes, offsets)
        )

    def addresses(self, input_ids: torch.Tensor, docs: torch.Tensor) -> torch.Tensor:
        """Hash each causal suffix, padding its history at sequence and document boundaries.

        Args:
            input_ids: Vocabulary token IDs of shape [batch, sequence].
            docs: Document IDs of shape [batch, sequence]. Every adjacent change starts a new history.

        Returns:
            Global int64 row addresses of shape [batch, sequence, (max_ngram - 1) * heads],
            ordered first by n-gram length and then by head.
        """
        if not self.hash_tensors:
            raise RuntimeError("River-1 Engram requires its checkpoint companion engram.json")
        if input_ids.ndim != 2 or input_ids.shape != docs.shape:
            raise ValueError("Engram expects matching [batch, sequence] input IDs and document IDs")
        if self.hash_tensors[0].device != input_ids.device:
            self.hash_tensors = tuple(t.to(input_ids.device) for t in self.hash_tensors)
        token_map, multipliers, primes, offsets = self.hash_tensors
        mapped = token_map[input_ids.long()]
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        start = (
            positions.expand_as(input_ids)
            .masked_fill(
                torch.cat((torch.zeros_like(docs[:, :1], dtype=torch.bool), docs[:, 1:] == docs[:, :-1]), dim=1), 0
            )
            .cummax(dim=1)
            .values
        )
        rolling = mapped * multipliers[0]
        hashes = []
        for lag in range(1, self.max_ngram):
            source = positions - lag
            previous = torch.where(source >= start, mapped[:, source.clamp_min(0)], self.pad)
            rolling = torch.bitwise_xor(rolling, previous * multipliers[lag])
            hashes.append(rolling)
        per_order = torch.stack(hashes, dim=-1).unsqueeze(-1)
        return (per_order % primes.view(-1, self.heads) + offsets.view(-1, self.heads)).flatten(-2)

    def lookup(self, input_ids: torch.Tensor, docs: torch.Tensor, length: int) -> torch.Tensor:
        """Fetch the n-gram embeddings [batch, length, width] of this rank's ``length`` tokens."""
        start = 0
        if self.cp_mesh is not None and self.cp_mesh.size() > 1:
            start = self.cp_mesh.get_local_rank() * length
        history_start = max(0, start - self.max_ngram + 1)
        span = slice(history_start, start + length)
        addresses = self.addresses(input_ids[:, span], docs[:, span])
        return self.table(addresses[:, start - history_start :].contiguous()).flatten(-2)

    def forward(
        self, x: torch.Tensor, input_ids: torch.Tensor, docs: torch.Tensor, embeddings: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Add the gated memory value to each residual stream.

        Args:
            x: Local residual streams of shape [batch, local_sequence, streams, hidden].
            input_ids: Original vocabulary token IDs of shape [batch, sequence].
            docs: Document IDs of shape [batch, sequence].
            embeddings: Optional result of :meth:`lookup`, fetched outside a checkpointed layer.

        Returns:
            Updated streams with the same shape and dtype as the input streams.
        """
        if embeddings is None:
            embeddings = self.lookup(input_ids, docs, x.size(1))
        projected = embeddings.to(self.wkv.dtype) @ self.wkv
        if self.fused:
            return fused.compiled(fused.engram_gate)(x, projected, self.q, self.k, self.qk_eps)
        streams, width = x.shape[-2:]
        keys, values = projected.float().split((streams * width, width), dim=-1)
        keys = keys.unflatten(-1, (streams, width))
        hidden = x.float()
        # The checkpoint rounds the square root before computing its reciprocal in FP32.
        query_scale = 1.0 / (hidden.square().mean(-1) + self.qk_eps).sqrt()
        key_scale = 1.0 / (keys.square().mean(-1) + self.qk_eps).sqrt()
        scale = query_scale * key_scale
        dot = (hidden * (self.q.float() * self.k.float()) * keys).sum(-1) * scale * width**-0.5
        if self.smooth:
            floor = torch.full_like(dot, 1e-3)
            magnitude = torch.maximum(dot.abs(), floor)
            root = (magnitude * ((dot / magnitude).square() + (floor / magnitude).square()).sqrt()).sqrt()
            gate = torch.sigmoid(dot / root)
        else:
            root = dot.abs().clamp_min(1e-6).sqrt()
            gate = torch.sigmoid(torch.where(dot < 0, -root, root))
        return (hidden + gate.unsqueeze(-1) * values.unsqueeze(-2)).to(x.dtype)
