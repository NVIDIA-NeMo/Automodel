# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import math
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal, Tuple

import torch
from torch import nn

from nemo_automodel.components.moe.config import NcclEpConfig
from nemo_automodel.components.moe.nccl_ep import NcclEpManager

from .fused_a2a import (
    fused_combine,
    fused_dispatch,
    get_hybrid_ep_initialized_capacity,
    hybrid_ep_combine,
    hybrid_ep_dispatch,
    publish_hybrid_ep_initialized_capacity,
    set_deepep_num_sms,
    set_uccl_num_sms,
    uccl_fused_combine,
    uccl_fused_dispatch,
)
from .fused_indices_converter import (
    fused_indices_to_multihot,
)
from .moe_utils import (
    permute,
    unpermute,
)

""" We use the following notation throughout this file:
     H: hidden size
     B: micro batch size
     S: sequence length
     TP: tensor model parallel size
     EP: expert model parallel size
     num_local_tokens: S/TP*B
     num_global_tokens: num_local_tokens*TP*EP
"""


class _DispatchManager(ABC):
    """
    A manager class to handle dispatch and combine processes for MoE models.

    DispatcherManager handles token dispatching according to the routing_map of format
    [num_local_tokens, world_size, num_instances]. The routing_map is a 3D tensor where each
    element indicates whether a token should be sent to a specific rank.

    num_instances is the maximum number of tokens instances dispatched into a target rank, it
    can be the number of local experts, or the size of sub_group.
    """

    @abstractmethod
    def _release_dispatch_state(self) -> None:
        """Initialize or release this manager's per-dispatch state.

        Routing probabilities can retain recomputed activations through their
        autograd graph. Dispatch and permutation must also release consumed
        tensors early because checkpoint recomputation can stop before combine.
        Persistent capacity and static-routing state must remain untouched.
        """
        raise NotImplementedError

    @abstractmethod
    def setup_metadata(self, routing_map: torch.Tensor, probs: torch.Tensor):
        """Set up metadata of routing_map and probs."""
        pass

    @abstractmethod
    def dispatch(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Dispatch the hidden_states according to the routing_map."""
        pass

    @abstractmethod
    def combine(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Combine the hidden_states after expert processing."""
        pass

    @abstractmethod
    def get_dispatched_metadata(self) -> torch.Tensor:
        """Get the metadata of the dispatched hidden_states."""
        pass

    @abstractmethod
    def get_permuted_hidden_states_by_experts(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Group this rank's dispatched rows by local expert.

        Args:
            hidden_states: Tensor of shape [received_tokens, hidden] from dispatch on this rank.
                Some backends already pack these rows by expert.

        Returns:
            Activations of shape [expert_rows, hidden] and routing weights of shape [expert_rows],
            with one row per local expert assignment plus any padding. Backends that pack during
            dispatch can return the input by reference. HybridEP returns None for the weights
            when no handoff is pending.
        """
        pass

    @abstractmethod
    def get_restored_hidden_states_by_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Get the restored hidden states by instances."""
        pass


class _DeepepManager(_DispatchManager):
    """
    A manager class to handle fused all-to-all communication processes for MoE models using
    DeepEP backend. See https://github.com/deepseek-ai/deepep for more details.

    The workflow of the DeepEP dispatcher is:
    (1) setup_metadata(): Process routing map and probabilities to prepare dispatch metadata
    (2) dispatch():
        - Use fused kernel to permute tokens and perform all-to-all communication in single step
    (3) get_permuted_hidden_states_by_instances():
        - Convert routing map and probabilities to multihot format
        - Permute tokens using fused kernel
    (4) get_restored_hidden_states_by_instances():
        - Reverse permutation using fused kernel
    (5) combine():
        - Reverse process using fused kernel to unpermute and perform all-to-all in single step

    This implementation uses fused communication kernels (fused_dispatch/fused_combine) that
    combine permutation and communication operations for improved efficiency compared to
    separate permute+alltoall steps.
    """

    handle: object | None
    token_indices: torch.Tensor | None
    token_probs: torch.Tensor | None
    tokens_per_expert: torch.Tensor | None
    dispatched_indices: torch.Tensor | None
    dispatched_probs: torch.Tensor | None
    dispatched_routing_map: torch.Tensor | None
    reversed_mapping_for_combine: torch.Tensor | None
    hidden_shape_before_permute: torch.Size | None

    def _release_dispatch_state(self) -> None:
        """Initialize or release state owned by one dispatch."""
        self.handle = None
        self.token_indices = None
        self.token_probs = None
        self.tokens_per_expert = None
        self.dispatched_indices = None
        self.dispatched_probs = None
        self.dispatched_routing_map = None
        self.reversed_mapping_for_combine = None
        self.hidden_shape_before_permute = None

    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        router_topk: int,
        permute_fusion: bool = False,
        capacity_factor: float | None = None,
        num_experts: int | None = None,
        num_local_experts: int | None = None,
        router_dtype: str | None = None,
        moe_router_expert_pad_multiple: int | None = None,
        _dispatch_fn=None,
        _combine_fn=None,
    ):
        self.group = group
        self.router_topk = router_topk
        self.capacity_factor = capacity_factor
        self.permute_fusion = permute_fusion
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.router_dtype = router_dtype
        self.moe_router_expert_pad_multiple = moe_router_expert_pad_multiple

        # Initialize per-dispatch state; dispatch and permutation fill it,
        # and combine releases the remaining state.
        self._release_dispatch_state()

        self._fused_dispatch = _dispatch_fn if _dispatch_fn is not None else fused_dispatch
        self._fused_combine = _combine_fn if _combine_fn is not None else fused_combine

        if self._fused_dispatch is None:
            raise ImportError(
                "Neither DeepEP nor UCCL-EP is installed. "
                "Install DeepEP from https://github.com/deepseek-ai/deepep "
                "or UCCL-EP via: bash scripts/setup_uccl_ep.sh"
            )

    def setup_metadata(self, num_local_tokens: int, probs: torch.Tensor):
        """
        Process routing map and probabilities to prepare dispatch metadata
        """
        probs = probs.reshape(num_local_tokens, self.num_experts)
        # Convert the format of routing map from multihot to indices.
        self.token_probs, self.token_indices = torch.topk(probs, self.router_topk, dim=-1)
        # Mask the indices of dropped tokens with -1
        if self.capacity_factor is not None:
            mask = self.token_probs == 0
            self.token_indices = self.token_indices.masked_fill(mask, -1)

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> torch.Tensor:
        """
        Dispatch the hidden_states
        """
        # DeepEP only supports float32 probs
        if self.token_probs.dtype != torch.float32:
            if self.token_probs.dtype in [torch.bfloat16, torch.float16]:
                # print("DeepEP only supports float32 probs, please set --moe-router-dtype=fp32")
                # TODO: remove this
                pass
            self.token_probs = self.token_probs.float()  # downcast or upcast
        (
            hidden_states,
            dispatched_indices,
            dispatched_probs,
            num_tokens_per_expert,
            handle,
        ) = self._fused_dispatch(
            hidden_states,
            self.token_indices,
            self.token_probs,
            self.num_experts,
            self.group,
            async_finish=async_finish,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )
        self.handle = handle
        self.tokens_per_expert = num_tokens_per_expert
        self.dispatched_indices = dispatched_indices
        self.dispatched_probs = dispatched_probs
        # The kernel consumed the routing inputs; drop them so the manager stops referencing
        # the router's autograd graph as early as possible (see _release_dispatch_state()).
        self.token_probs = None
        self.token_indices = None

        return hidden_states

    def _indices_to_multihot(self, indices, probs):
        """
        Converts a tensor of indices to a multihot vector.

        Args:
            indices (torch.Tensor): [num_tokens, topk] token indices, where -1 means masked out.
            probs (torch.Tensor): [num_tokens, topk] token probabilities.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - routing_map: Multihot vector.
                - probs: Multihot probabilities.
        """
        batch_size = indices.shape[0]
        multihot_routing_map = torch.zeros(
            (batch_size, self.num_local_experts),
            dtype=torch.long,
            device=indices.device,
        )

        multihot_probs = torch.zeros(
            (batch_size, self.num_local_experts),
            dtype=torch.float,
            device=indices.device,
        )

        mask = indices != -1
        valid_indices = indices[mask]
        row_indices = torch.arange(batch_size, device=indices.device).repeat_interleave(mask.sum(dim=1))
        multihot_routing_map[row_indices, valid_indices] = 1
        multihot_probs[row_indices, valid_indices] = probs[mask]
        return multihot_routing_map.bool(), multihot_probs

    def get_dispatched_metadata(self) -> torch.Tensor:
        return self.dispatched_indices, self.dispatched_probs

    def get_number_of_tokens_per_expert(self) -> torch.Tensor:
        """
        Get the number of tokens per expert.
        """
        return self.tokens_per_expert

    def combine(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> torch.Tensor:
        """
        Reverse process using fused kernel to unpermute and perform all-to-all in single step
        """
        hidden_states, _ = self._fused_combine(
            hidden_states,
            self.group,
            self.handle,
            async_finish=async_finish,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )
        self._release_dispatch_state()
        return hidden_states

    def get_permuted_hidden_states_by_experts(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Permute received rows and routing weights into local expert order.

        Args:
            hidden_states: Tensor of shape [received_tokens, hidden] in this rank's dispatch order.

        Returns:
            Activations of shape [expert_rows, hidden] and routing weights of shape [expert_rows].
            A token routed to several local experts contributes one row per expert. Both tensors
            include any padding rows. Weights are FP32 unless the router requests FP64.
        """
        if self.permute_fusion:
            self.dispatched_routing_map, self.dispatched_probs = fused_indices_to_multihot(
                self.dispatched_indices,
                self.dispatched_probs,
                self.num_local_experts,
            )
        else:
            self.dispatched_routing_map, self.dispatched_probs = self._indices_to_multihot(
                self.dispatched_indices, self.dispatched_probs
            )
        if self.moe_router_expert_pad_multiple:
            with torch.cuda.nvtx.range("pad_routing_map"):
                from megatron.core.transformer.moe.moe_utils import pad_routing_map

                self.dispatched_routing_map = pad_routing_map(
                    self.dispatched_routing_map, self.moe_router_expert_pad_multiple
                )
            # self.tokens_per_expert = self.dispatched_routing_map.sum(dim=0)
            self.tokens_per_expert = (
                torch.ceil(self.tokens_per_expert / self.moe_router_expert_pad_multiple)
                * self.moe_router_expert_pad_multiple
            )
            self.tokens_per_expert = self.tokens_per_expert.long()

        self.hidden_shape_before_permute = hidden_states.shape
        assert self.dispatched_probs.dtype == torch.float32, "DeepEP only supports float32 probs"
        hidden_states, permuted_probs, self.reversed_mapping_for_combine = permute(
            hidden_states,
            self.dispatched_routing_map,
            probs=self.dispatched_probs,
            num_out_tokens=self.tokens_per_expert.sum().item(),
            fused=self.permute_fusion,
        )
        if self.router_dtype == "fp64":
            permuted_probs = permuted_probs.to(torch.float64)
        # permute() consumed the dispatched routing tensors; only the unpermute inputs stay.
        self.dispatched_indices = None
        self.dispatched_probs = None
        return hidden_states, permuted_probs

    def get_restored_hidden_states_by_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Restore the hidden states to their original ordering before expert processing
        """
        hidden_states = unpermute(
            hidden_states,
            self.reversed_mapping_for_combine,
            restore_shape=self.hidden_shape_before_permute,
            routing_map=self.dispatched_routing_map,
            fused=self.permute_fusion,
        )
        return hidden_states


class _HybridEPMetadataProcessor(nn.Module):
    """Graphable conversion of top-k metadata for dense or compact HybridEP dispatch."""

    def __init__(self, *, num_experts: int, permute_fusion: bool, compact_routing: bool = False) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.permute_fusion = permute_fusion
        self.compact_routing = compact_routing

    def forward(self, token_indices: torch.Tensor, token_probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert top-k metadata while preserving the graph capture boundary.

        Args:
            token_indices: Expert indices with shape [tokens, top_k]. Invalid slots contain -1.
            token_probs: Routing probabilities with shape [tokens, top_k].

        Returns:
            Routing metadata and dense probabilities. In compact mode, the metadata aliases
            token_indices with shape [tokens, top_k]. In dense mode, it is a Boolean routing map
            with shape [tokens, experts]. Probabilities have shape [tokens, experts] in both modes.
        """
        if self.permute_fusion and not self.compact_routing:
            return fused_indices_to_multihot(token_indices, token_probs, self.num_experts)

        shape = (token_indices.shape[0], self.num_experts)
        valid = token_indices >= 0
        safe_indices = token_indices.clamp_min(0).long()
        safe_probs = token_probs.masked_fill(~valid, 0).float()
        multihot_probs = safe_probs.new_zeros(shape).scatter_add_(1, safe_indices, safe_probs)
        if self.compact_routing:
            return token_indices, multihot_probs

        # A masked slot may share index 0 with a valid route, even one with zero probability.
        routing_map = valid.new_zeros(shape).scatter_add_(1, safe_indices, valid)
        return routing_map, multihot_probs


# DeepEP's hybrid-ep metadata allgather asserts bytes_per_rank % 16 == 0 on a
# 4-byte-per-token array, so per-rank token counts must be multiples of 4.
_HYBRIDEP_TOKEN_ALIGNMENT = 4


def _align_up(count: int, multiple: int) -> int:
    """Round ``count`` up to the next multiple of ``multiple``."""
    return -(-count // multiple) * multiple


# Benchmark A/B switch for the static-routing pad-size pin (default on); see _HybridEPManager.dispatch.
_STATIC_ROUTING_PAD_PIN = os.environ.get("NEMO_STATIC_ROUTING_PAD_PIN", "1") != "0"


def _assert_no_hybridep_overflow(handle, capacity: int) -> None:
    """Device-side guard: HybridEP truncates silently when the capacity is exceeded and sets
    ``overflow_flag``, the last handle item; fail loudly instead of training on dropped tokens.

    Args:
        handle: HybridEP dispatch handle (tuple). Its last item is the one-element device
            ``overflow_flag`` tensor, non-zero after a truncated dispatch. DeepEP keeps the flag last
            precisely so callers read it as ``handle[-1]`` (the slot count changed at 10d4dd7, which
            inserted ``num_of_valid_tokens`` before it).
        capacity: Permuted-row capacity the dispatch buffers were sized to (quoted in the message).
    """
    if not isinstance(handle, (tuple, list)) or not handle or not torch.is_tensor(handle[-1]):
        # The guard is the only thing standing between a truncated dispatch and silently dropped
        # tokens, so an unexpected handle layout is an error here, not a no-op.
        raise RuntimeError(
            "HybridEP dispatch handle does not end with the overflow_flag tensor (expected the DeepEP 10d4dd7 "
            f"layout, got {type(handle).__name__} of length {len(handle) if hasattr(handle, '__len__') else '?'}); "
            "the capacity-mode overflow guard cannot run on this HybridEP build"
        )
    flag = handle[-1]
    torch._assert_async(
        (flag == 0).reshape(()),
        f"HybridEP dispatch overflowed its capacity of {capacity} permuted rows; raise BackendConfig.dispatcher_capacity_factor",
    )


class _HybridEPManager(_DispatchManager):
    """
    A manager class to handle fused all-to-all communication processes for MoE models using
    HybridEP backend. See https://github.com/deepseek-ai/DeepEP/tree/hybrid-ep for more details.

    The workflow of the HybridEP dispatcher is:
    (1) setup_metadata(): Process routing map and probabilities to prepare dispatch metadata
    (2) dispatch():
        - Permute tokens for communication, perform all-to-all communication,
        and permute tokens for experts in single step
    (3) combine():
        - Unpermute tokens for communication, perform all-to-all communication,
        and unpermute tokens for attention in single step
    """

    handle: object | None
    num_permuted_tokens: int | torch.Tensor | None
    num_unpadded_tokens: int | None
    token_probs: torch.Tensor | None
    token_indices: torch.Tensor | None
    routing_map: torch.Tensor | None
    tokens_per_expert: torch.Tensor | None
    dispatched_probs: torch.Tensor | None

    def _release_dispatch_state(self) -> None:
        """Initialize or release state owned by one dispatch."""
        self.handle = None
        self.num_permuted_tokens = None
        self.num_unpadded_tokens = None
        self.token_probs = None
        self.token_indices = None
        self.routing_map = None
        self.tokens_per_expert = None
        self.dispatched_probs = None

    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        num_local_experts: int,
        num_experts: int,
        router_topk: int,
        permute_fusion: bool = False,
        moe_hybridep_num_sms: int = 24,
        moe_hybridep_permute_fusion: bool = False,
        moe_hybridep_compact_routing: bool = False,
        moe_hybridep_num_sms_preprocessing: int | None = None,
        moe_hybridep_num_blocks_permute: int | None = None,
        moe_hybridep_num_blocks_unpermute: int | None = None,
        moe_hybridep_max_tokens_per_rank: int | None = None,
        benchmark_static_routing: bool = False,
        moe_hybridep_capacity_factor: float | None = None,
        moe_hybridep_equal_token_counts: bool = False,
        moe_hybridep_recompute_cache: str = "none",
        max_num_local_experts: int | None = None,
    ) -> None:
        self.group = group
        self.num_local_experts = num_local_experts
        # Per-rank expert count of the process-global buffer: the largest over every MoE layer of this
        # process, so a later layer with more experts never reallocates the buffer (see HybridEPDispatch).
        self.max_num_local_experts = max(num_local_experts, max_num_local_experts or 0)
        self.num_experts = num_experts
        self.router_topk = router_topk
        self.permute_fusion = permute_fusion
        self.moe_hybridep_num_sms = moe_hybridep_num_sms
        self.moe_hybridep_permute_fusion = moe_hybridep_permute_fusion
        self.moe_hybridep_compact_routing = moe_hybridep_compact_routing
        self.moe_hybridep_num_sms_preprocessing = moe_hybridep_num_sms_preprocessing
        self.moe_hybridep_num_blocks_permute = moe_hybridep_num_blocks_permute
        self.moe_hybridep_num_blocks_unpermute = moe_hybridep_num_blocks_unpermute
        if moe_hybridep_max_tokens_per_rank is not None and moe_hybridep_max_tokens_per_rank <= 0:
            raise ValueError(
                f"moe_hybridep_max_tokens_per_rank must be positive, got {moe_hybridep_max_tokens_per_rank}"
            )
        self.moe_hybridep_max_tokens_per_rank = moe_hybridep_max_tokens_per_rank
        # Capacity mode (dynamic routing): after one blocking calibration dispatch, later dispatches
        # pass this many rows as num_permuted_tokens and run non-blocking (see dispatch()).
        if moe_hybridep_capacity_factor is not None and benchmark_static_routing:
            raise ValueError(
                "moe_hybridep_capacity_factor cannot be combined with benchmark_static_routing "
                "(BackendConfig rejects this pairing as well)"
            )
        self.hybridep_capacity_factor = moe_hybridep_capacity_factor
        self._hybridep_capacity: int | None = None
        # Equal row counts across the EP group: the pad size is the aligned local count, no collective.
        self.equal_token_counts = moe_hybridep_equal_token_counts
        # BackendConfig.dispatcher_recompute_cache: serve the combine output of the checkpoint forward in the
        # recompute ("combine" / "moe_tail"); the block's MoERecomputeCache holds it.
        self.moe_hybridep_recompute_cache = moe_hybridep_recompute_cache
        # Benchmark-only (TokenDispatcherConfig.moe_benchmark_static_routing):
        # persist num_permuted_tokens across dispatches, see dispatch()/reset.
        self.benchmark_static_routing = benchmark_static_routing
        # Benchmark-only companion pin: the EP-group padded token count (see dispatch()). Under static
        # routing every dispatch pads to the same size, so the per-dispatch MAX all-reduce + host sync
        # that computes it runs once. NEMO_STATIC_ROUTING_PAD_PIN=0 keeps the per-dispatch path (A/B).
        self._static_target_tokens: int | None = None

        # Initialize per-dispatch state; setup_metadata and dispatch fill it,
        # and combine releases the remaining state after removing any token padding.
        self._release_dispatch_state()
        self.pad_multiple = None

        if hybrid_ep_dispatch is None:
            raise ImportError(
                "HybridEP is not installed. Please install HybridEP package from "
                "https://github.com/deepseek-ai/DeepEP/tree/hybrid-ep."
            )

    def setup_metadata(self, routing_map: torch.Tensor, probs: torch.Tensor):
        """Process routing map and probabilities to prepare dispatch metadata."""
        num_tokens = routing_map.shape[0]
        self.token_indices = None
        self.routing_map = routing_map.reshape(num_tokens, self.num_experts)
        self.token_probs = probs.reshape(num_tokens, self.num_experts)

    def _indices_to_multihot(self, indices: torch.Tensor, probs: torch.Tensor):
        """Converts a tensor of indices to a multihot vector."""
        batch_size = indices.shape[0]
        multihot_routing_map = torch.zeros(
            (batch_size, self.num_experts),
            dtype=torch.bool,
            device=indices.device,
        )

        multihot_probs = torch.zeros(
            (batch_size, self.num_experts),
            dtype=torch.float,
            device=indices.device,
        )

        mask = indices != -1
        valid_indices = indices[mask]
        row_indices = torch.arange(batch_size, device=indices.device).repeat_interleave(mask.sum(dim=1))
        multihot_routing_map[row_indices, valid_indices] = True
        multihot_probs[row_indices, valid_indices] = probs[mask]
        return multihot_routing_map, multihot_probs

    def setup_metadata_from_indices(self, token_indices: torch.Tensor, token_probs: torch.Tensor):
        """Convert from topk indices format to multihot routing_map format."""
        self.token_indices = None
        if self.permute_fusion:
            self.routing_map, self.token_probs = fused_indices_to_multihot(token_indices, token_probs, self.num_experts)
        else:
            self.routing_map, self.token_probs = self._indices_to_multihot(token_indices, token_probs)

    def _resolve_num_permuted_tokens(self, capacity_mode: bool):
        """The ``num_permuted_tokens`` this dispatch hands to HybridEP, decided in one place.

        ``None`` is the blocking path (HybridEP reads the count on the device and drains the compute
        stream); a host value keeps the dispatch non-blocking. The static-routing pin is the first
        dispatch's count (a 0-d tensor); capacity mode passes the calibrated capacity (a host ``int``)
        once calibration has happened. Nothing is cached across dispatches otherwise: a stale value
        would be reused under non-reentrant activation checkpointing.
        """
        if self.benchmark_static_routing and getattr(self, "_static_num_permuted_tokens", None) is not None:
            return self._static_num_permuted_tokens
        if capacity_mode and self._hybridep_capacity is not None:
            # Non-blocking HybridEP dispatch: the buffers are sized to the calibrated capacity, the
            # real counts stay on the device, and no compute-stream drain happens on this call.
            return self._hybridep_capacity
        return None

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = True,  # noqa: ARG002 - not supported by HybridEP backend
        allocate_on_comm_stream: bool = True,  # noqa: ARG002 - not supported by HybridEP backend
        *,
        capacity_mode: bool | None = None,
    ) -> torch.Tensor:
        """Dispatch hidden states using compact top-k metadata when available.

        Args:
            hidden_states: Hidden states with shape [tokens, hidden].
            async_finish: Ignored because HybridEP does not expose asynchronous completion here.
            allocate_on_comm_stream: Ignored because HybridEP owns its communication stream.
            capacity_mode: ``None`` (default) derives it from ``hybridep_capacity_factor``; ``False``
                forces one blocking dispatch that neither uses nor calibrates the capacity (the
                runtime warmup).

        Returns:
            Dispatched hidden states with shape [dispatched_tokens, hidden].
        """
        if capacity_mode is None:
            capacity_mode = self.hybridep_capacity_factor is not None
        self.num_permuted_tokens = self._resolve_num_permuted_tokens(capacity_mode)
        if self.token_probs.dtype != torch.float32:
            self.token_probs = self.token_probs.float()

        # HybridEP's fused all-to-all exchanges fixed-extent buffers, so every rank
        # in the EP group must dispatch the same number of tokens, and the kernel's
        # metadata allgather additionally requires that count to be 16-byte aligned
        # (4 tokens). Unequal or unaligned counts (variable-length or packed dynamic
        # batches) abort or deadlock the collective. Pad this rank's tokens up to
        # the aligned group-wide maximum: padded rows route to no expert (all-False
        # routing map), and combine() slices them back off.
        self.num_unpadded_tokens = None
        if torch.distributed.is_initialized() and torch.distributed.get_world_size(self.group) > 1:
            num_tokens = hidden_states.shape[0]
            pin = self.benchmark_static_routing and _STATIC_ROUTING_PAD_PIN
            if self.equal_token_counts:
                # Every rank holds the same row count by construction (fixed-shape batches): the
                # group-wide maximum is the local count, so only align it. No collective, no host sync.
                target_tokens = _align_up(num_tokens, _HYBRIDEP_TOKEN_ALIGNMENT)
            elif pin and self._static_target_tokens is not None and self._static_target_tokens >= num_tokens:
                target_tokens = self._static_target_tokens
            else:
                group_max = torch.tensor(num_tokens, device=hidden_states.device)
                torch.distributed.all_reduce(group_max, op=torch.distributed.ReduceOp.MAX, group=self.group)
                target_tokens = _align_up(int(group_max), _HYBRIDEP_TOKEN_ALIGNMENT)
                if pin:
                    self._static_target_tokens = target_tokens
                    if torch.distributed.get_rank() == 0:
                        logging.getLogger(__name__).info(
                            "benchmark_static_routing: HybridEP pad size pinned at %d tokens "
                            "(per-dispatch EP-group max all-reduce + host sync skipped from now on)",
                            target_tokens,
                        )
            pad_tokens = target_tokens - num_tokens
            if pad_tokens > 0:
                self.num_unpadded_tokens = num_tokens
                hidden_states = nn.functional.pad(hidden_states, (0, 0, 0, pad_tokens))
                if self.routing_map is not None:
                    self.routing_map = nn.functional.pad(self.routing_map, (0, 0, 0, pad_tokens))
                if self.token_indices is not None:
                    self.token_indices = nn.functional.pad(self.token_indices, (0, 0, 0, pad_tokens), value=-1)
                self.token_probs = nn.functional.pad(self.token_probs, (0, 0, 0, pad_tokens))

        dispatched_hidden, self.dispatched_probs, _, tokens_per_expert, self.handle = hybrid_ep_dispatch(
            x=hidden_states,
            topk_idx=self.token_indices,
            routing_map=self.routing_map,
            probs=self.token_probs,
            num_experts=self.num_experts,
            group=self.group,
            num_local_experts=self.num_local_experts,
            num_sms_dispatch_api=self.moe_hybridep_num_sms,
            num_sms_combine_api=self.moe_hybridep_num_sms,
            num_permuted_tokens=self.num_permuted_tokens,
            pad_multiple=self.pad_multiple,
            fuse_permute=self.moe_hybridep_permute_fusion,
            num_sms_preprocessing_api=self.moe_hybridep_num_sms_preprocessing,
            num_blocks_permute=self.moe_hybridep_num_blocks_permute,
            num_blocks_unpermute=self.moe_hybridep_num_blocks_unpermute,
            max_tokens_per_rank=self.moe_hybridep_max_tokens_per_rank,
            max_local_experts=self.max_num_local_experts,
        )

        self.tokens_per_expert = tokens_per_expert
        # The kernel consumed the routing inputs; drop them so the manager stops referencing
        # the router's autograd graph as early as possible (see _release_dispatch_state()).
        self.token_probs = None
        self.token_indices = None
        self.routing_map = None
        if capacity_mode:
            # num_permuted_tokens already holds the capacity for a non-blocking dispatch; only the
            # one blocking calibration dispatch and the overflow check happen after the call.
            if self._hybridep_capacity is None:
                self._calibrate_hybridep_capacity(tokens_per_expert, dispatched_hidden.device)
            # Run the guard on calibration too: checkpoint recompute must see
            # the same device-side validation ops as its original forward.
            _assert_no_hybridep_overflow(self.handle, self._hybridep_capacity)
            return dispatched_hidden
        self.num_permuted_tokens = self.tokens_per_expert.sum()
        if self.benchmark_static_routing and getattr(self, "_static_num_permuted_tokens", None) is None:
            self._static_num_permuted_tokens = self.num_permuted_tokens

        return dispatched_hidden

    def _calibrate_hybridep_capacity(self, tokens_per_expert: torch.Tensor, device: torch.device) -> None:
        """Turn the one blocking calibration dispatch into the capacity every later dispatch uses.

        The blocking dispatch already brought ``tokens_per_expert`` to the host, so reading its sum is
        free; the capacity is that count times ``hybridep_capacity_factor``, rounded up to a multiple of
        ``pad_multiple`` when one is set (HybridEP's only requirement on the extent in non-blocking mode)
        and otherwise to the 4-token alignment as slack, taken as the EP-group maximum once so every rank
        allocates the same buffers.

        Args:
            tokens_per_expert: ``[num_local_experts]`` integer tensor of routed rows per local expert, as
                returned by the blocking calibration dispatch; its sum is read on the host here.
            device: Device for the EP-group max all-reduce of the capacity.
        """
        actual = int(tokens_per_expert.sum())
        align = max(int(self.pad_multiple or 0), _HYBRIDEP_TOKEN_ALIGNMENT)
        cap = _align_up(int(math.ceil(actual * self.hybridep_capacity_factor)), align)
        if torch.distributed.is_initialized() and torch.distributed.get_world_size(self.group) > 1:
            cap_t = torch.tensor(cap, device=device)
            torch.distributed.all_reduce(cap_t, op=torch.distributed.ReduceOp.MAX, group=self.group)
            cap = int(cap_t)
        self._hybridep_capacity = cap
        # This dispatch itself was blocking: its combine (and the combine's backward dispatch) can
        # use the exact host-side count.
        self.num_permuted_tokens = actual
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            logging.getLogger(__name__).info(
                "HybridEP capacity mode: calibrated %d permuted rows x %.2f -> capacity %d; later dispatches run non-blocking",
                actual,
                self.hybridep_capacity_factor,
                cap,
            )

    def combine(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = True,  # noqa: ARG002 - not supported by HybridEP backend
        allocate_on_comm_stream: bool = True,  # noqa: ARG002 - not supported by HybridEP backend
    ) -> torch.Tensor:
        hidden_states = hybrid_ep_combine(
            x=hidden_states,
            handle=self.handle,
            num_permuted_tokens=self.num_permuted_tokens,
            pad_multiple=self.pad_multiple,
            fuse_permute=self.moe_hybridep_permute_fusion,
            cache_output=self.moe_hybridep_recompute_cache != "none",
        )
        if self.num_unpadded_tokens is not None:
            hidden_states = hidden_states[: self.num_unpadded_tokens]
        self._release_dispatch_state()
        return hidden_states

    def get_dispatched_metadata(self) -> torch.Tensor:
        return None, self.dispatched_probs

    def get_permuted_hidden_states_by_experts(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Hand off the routing weights once per HybridEP dispatch.

        Args:
            hidden_states: Tensor of shape [expert_rows, hidden] already packed by local expert
                on this rank, including any padding rows.

        Returns:
            The input tensor of shape [expert_rows, hidden] by reference and its aligned FP32
            weights of shape [expert_rows]. The weights are None before dispatch or after handoff.
        """
        dispatched_probs, self.dispatched_probs = self.dispatched_probs, None
        return hidden_states, dispatched_probs

    def get_restored_hidden_states_by_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states

    def get_number_of_tokens_per_expert(self) -> torch.Tensor:
        return self.tokens_per_expert

    def initialize_runtime(
        self,
        *,
        num_tokens: int,
        hidden_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        """Initialize HybridEP's dispatch/combine kernels for a capacity without running a model stage.

        HybridEP JIT-compiles dispatch and combine kernels on first use.  Under
        pipeline parallelism, allowing that work to happen in the real schedule
        serializes the compile cost across PP stages while earlier stages have
        outstanding receives.  Exercise the dispatcher directly so independent
        EP groups initialize concurrently before the PP schedule posts P2P work.

        The synthetic tensors are local to the dispatcher and no model parameter
        participates in autograd.  Manager fields used by a real dispatch are
        restored even if initialization fails.  Capacity mode
        (``hybridep_capacity_factor``) is suspended for the synthetic dispatch: its
        capacity is calibrated from the first *real* batch, whose routing skew a
        balanced synthetic batch cannot stand in for, so the factor and any
        calibrated capacity are restored untouched.
        """
        if num_tokens <= 0:
            raise ValueError(f"num_tokens must be positive, got {num_tokens}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if not dtype.is_floating_point:
            raise TypeError(f"HybridEP hidden dtype must be floating point, got {dtype}")

        transient_names = (
            "token_probs",
            "token_indices",
            "routing_map",
            "handle",
            "pad_multiple",
            "num_unpadded_tokens",
            "tokens_per_expert",
            "dispatched_probs",
            "num_permuted_tokens",
            "_static_target_tokens",
            "_static_num_permuted_tokens",
        )
        missing = object()
        saved = {name: getattr(self, name, missing) for name in transient_names}

        try:
            # Validation loops commonly run under inference_mode.  HybridEP's
            # backward kernel variants still need a real autograd graph here.
            with torch.inference_mode(False), torch.enable_grad():
                token_ids = torch.arange(num_tokens, device=device).unsqueeze(1)
                topk_offsets = torch.arange(self.router_topk, device=device).unsqueeze(0)
                expert_indices = (token_ids * self.router_topk + topk_offsets) % self.num_experts
                routing_map = torch.zeros((num_tokens, self.num_experts), dtype=torch.bool, device=device)
                routing_map.scatter_(1, expert_indices, True)
                token_probs = torch.zeros((num_tokens, self.num_experts), dtype=torch.float32, device=device)
                token_probs.scatter_(1, expert_indices, 1.0 / self.router_topk)
                token_probs.requires_grad_()
                if self.moe_hybridep_compact_routing:
                    self.token_indices = expert_indices
                    self.routing_map = None
                    self.token_probs = token_probs
                else:
                    self.setup_metadata(routing_map, token_probs)

                hidden = torch.ones((num_tokens, hidden_dim), dtype=dtype, device=device, requires_grad=True)
                # The warmup dispatch must not become capacity mode's calibration dispatch (see the
                # docstring): run it on the blocking path, leaving the factor and capacity untouched.
                dispatched = self.dispatch(hidden, capacity_mode=False)
                dispatched_probs = self.dispatched_probs
                if dispatched_probs is None or dispatched_probs.numel() != dispatched.shape[0]:
                    raise RuntimeError(
                        "HybridEP runtime initialization expected one routing probability per dispatched token"
                    )
                prob_shape = (dispatched.shape[0],) + (1,) * (dispatched.ndim - 1)
                combined = self.combine(dispatched * dispatched_probs.reshape(prob_shape).to(dispatched.dtype))
                combined.float().sum().backward()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        finally:
            for name, value in saved.items():
                if value is missing:
                    if hasattr(self, name):
                        delattr(self, name)
                else:
                    setattr(self, name, value)


class HybridEPPipelineRuntimeInitializer:
    """Prepare HybridEP's process-global buffer before pipeline traffic."""

    def __init__(self, manager: _HybridEPManager, hidden_dim: int, dtype: torch.dtype) -> None:
        self.manager = manager
        self.hidden_dim = hidden_dim
        self.dtype = dtype

    @property
    def resource_key(self) -> tuple[type["HybridEPPipelineRuntimeInitializer"], str]:
        """Identify the single HybridEP buffer owned by this process."""
        return (HybridEPPipelineRuntimeInitializer, "process_global_buffer")

    @property
    def signature(self) -> tuple[int | torch.dtype | None, ...]:
        """Return the immutable configuration served by the global buffer."""
        return (
            id(self.manager.group),
            self.hidden_dim,
            self.dtype,
            self.manager.num_local_experts,
            self.manager.num_experts,
            self.manager.router_topk,
            self.manager.moe_hybridep_num_sms,
            self.manager.moe_hybridep_compact_routing,
            self.manager.moe_hybridep_permute_fusion,
            self.manager.moe_hybridep_num_sms_preprocessing,
            self.manager.moe_hybridep_num_blocks_permute,
            self.manager.moe_hybridep_num_blocks_unpermute,
            self.manager.moe_hybridep_max_tokens_per_rank,
            self.manager.pad_multiple,
            int(os.environ.get("NUM_OF_TOKENS_PER_CHUNK_COMBINE_API", "64")),
        )

    @staticmethod
    def required_capacity(num_tokens: int) -> int:
        """Match HybridEP's token-capacity floor and rounding for its JIT key.

        Args:
            num_tokens: Requested local token count.

        Returns:
            Normalized token capacity used by HybridEP's compiled runtime.
        """
        # HybridEP's Python wrapper first rounds dynamic requests to 16, then
        # its Configurer floors the buffer at 512 and rounds to the combine
        # chunk size (64 by default, configurable by the same environment key).
        aligned_tokens = -(-num_tokens // 16) * 16
        capacity = max(aligned_tokens, 512)
        combine_chunk = int(os.environ.get("NUM_OF_TOKENS_PER_CHUNK_COMBINE_API", "64"))
        return capacity if combine_chunk <= 0 else -(-capacity // combine_chunk) * combine_chunk

    def _resolve_group_capacity(self, *, num_tokens: int, device: torch.device) -> int:
        """Return the EP-group maximum JIT capacity for this batch.

        ``prepare()`` runs before every pipeline step, so the group maximum costs an all-reduce and a
        host read per step. With ``equal_token_counts`` every EP rank dispatches the same row count by
        contract (fixed-shape batches), so the local capacity is the group maximum, as in ``dispatch()``.
        Every rank reads the same setting, so either all ranks enter the all-reduce or none does.
        """
        capacity = self.required_capacity(num_tokens)
        if (
            self.manager.equal_token_counts
            or not torch.distributed.is_initialized()
            or torch.distributed.get_world_size(self.manager.group) == 1
        ):
            return capacity

        group_capacity = torch.tensor(capacity, dtype=torch.int64, device=device)
        torch.distributed.all_reduce(group_capacity, op=torch.distributed.ReduceOp.MAX, group=self.manager.group)
        return int(group_capacity.item())

    def prepare(
        self,
        *,
        num_tokens: int,
        device: torch.device,
    ) -> None:
        """Initialize the group capacity when the upcoming pipeline shape grows.

        Args:
            num_tokens: Maximum number of tokens in the upcoming pipeline microbatch.
            device: Runtime device used for group capacity exchange and initialization.

        Raises:
            ValueError: If the token capacity is not positive.
            RuntimeError: If the process-global resource signature conflicts or initialization fails.
        """
        if num_tokens <= 0:
            raise ValueError(f"HybridEP runtime preparation requires a positive token capacity, got {num_tokens}")

        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        active_signature = (*self.signature, device)
        required_capacity = self._resolve_group_capacity(
            num_tokens=num_tokens,
            device=device,
        )
        if required_capacity <= get_hybrid_ep_initialized_capacity(active_signature):
            return

        try:
            self.manager.initialize_runtime(
                num_tokens=required_capacity,
                hidden_dim=self.hidden_dim,
                dtype=self.dtype,
                device=device,
            )
        except Exception:
            logging.getLogger(__name__).exception(
                "HybridEP runtime initialization failed before the requested capacity was initialized."
            )
            raise
        else:
            publish_hybrid_ep_initialized_capacity(active_signature, required_capacity)
            logging.getLogger(__name__).info(
                "Initialized HybridEP runtime before PP schedule (capacity=%d, hidden=%d, dtype=%s).",
                required_capacity,
                self.hidden_dim,
                self.dtype,
            )


@dataclass
class TokenDispatcherConfig:
    """Configuration for MoE token dispatch and combine backends."""

    moe_enable_deepep: bool = True
    """Enable DeepEP for efficient token dispatching and combine in MoE models."""

    moe_permute_fusion: bool = False
    """Fuse token rearrangement ops during token dispatching."""

    moe_expert_capacity_factor: float | None = None
    """moe_expert_capacity_factor (float): The capacity factor for each expert, None means no token
    will be dropped. The default is None."""

    moe_router_topk: int = 2
    """Number of experts to route to for each token."""

    moe_router_expert_pad_multiple: int | None = None
    """Number of tokens to pad to a multiple of for each expert."""

    num_moe_experts: int = 64
    """Number of experts to use for MoE layer. When set, it replaces MLP with MoE layer. Set to None
    for no MoE."""

    moe_router_dtype: str = "fp32"
    """Data type for routing and expert output weighted averaging. Using fp32 or fp64 can
    improve stability especially when the number of experts is large (e.g. finegrained-moe).
    None means no changes for dtype."""

    moe_flex_dispatcher_backend: Literal["deepep", "hybridep", "uccl_ep", "nccl_ep"] = "deepep"
    """Backend for the flex token dispatcher. Options: 'deepep', 'hybridep', 'uccl_ep', or 'nccl_ep'."""

    nccl_ep: NcclEpConfig = field(default_factory=NcclEpConfig)

    moe_hybridep_capacity_factor: float | None = None
    """HybridEP capacity mode (mirrors BackendConfig.dispatcher_capacity_factor): after one blocking
    calibration dispatch, size every later dispatch to the calibrated permuted row count times this
    factor and run it non-blocking. None keeps the blocking path."""

    moe_hybridep_equal_token_counts: bool = False
    """HybridEP (mirrors BackendConfig.dispatcher_equal_token_counts): every EP rank dispatches the
    same row count, so the per-dispatch pad-size all-reduce and its host sync are skipped."""

    moe_deepep_num_sms: int = 20
    """Number of SMs to use for DeepEP backend."""

    moe_hybridep_num_sms: int = 24
    """Number of SMs to use for HybridEP dispatch and combine APIs."""

    moe_hybridep_permute_fusion: bool = False
    """Fuse HybridEP permutation with dispatch and unpermutation with combine."""

    moe_hybridep_compact_routing: bool = False
    """Send compact top-k indices instead of a dense Boolean HybridEP routing map."""

    moe_hybridep_num_sms_preprocessing: int | None = None
    """Optional number of SMs used by HybridEP routing-metadata preprocessing."""

    moe_hybridep_num_blocks_permute: int | None = None
    """Optional number of HybridEP dispatch permutation blocks."""

    moe_hybridep_num_blocks_unpermute: int | None = None
    """Optional number of HybridEP combine unpermutation blocks."""
    moe_hybridep_recompute_cache: str = "none"
    """HybridEP (mirrors BackendConfig.dispatcher_recompute_cache): under block activation checkpointing serve
    each MoE layer's combine output of the checkpoint forward in the recompute ("combine"), and with
    "moe_tail" also skip the down projection's GEMM there. "none" recomputes the whole layer."""

    moe_hybridep_max_tokens_per_rank: int | None = None
    """Pre-size the HybridEP buffer for this many tokens per rank on the first dispatch (None = first micro-batch)."""

    moe_share_token_dispatcher: bool = True
    """Share one communication manager instance across MoE layers for the configured backend."""

    moe_deepep_async_dispatch: bool = False
    """Use asynchronous DeepEP/UCCL-EP dispatch/combine and communication-stream allocations."""

    moe_benchmark_static_routing: bool = False
    """Benchmark-only (mirrors BackendConfig.benchmark_static_routing, validated there):
    routing is forced-balanced with no noise, so every dispatch permutes the same token
    count. Persist num_permuted_tokens across dispatches to keep HybridEP on its
    non-blocking size path instead of waiting on a device-side count per microbatch."""


class MoEFlexTokenDispatcher:
    """
    Flex token dispatcher supporting DeepEP, HybridEP, and UCCL-EP backends.
    """

    shared_deepep_manager: _DeepepManager = None
    shared_hybridep_manager: _HybridEPManager = None
    shared_uccl_manager: _DeepepManager = None

    def __init__(
        self,
        num_local_experts: int,
        local_expert_indices: list[int],
        config: TokenDispatcherConfig,
        ep_group: torch.distributed.ProcessGroup,
        hidden_dim: int | None = None,
        max_num_local_experts: int | None = None,
        etp_size: int = 1,
    ) -> None:
        """
        Initialize the Flex token dispatcher.

        Args:
            num_local_experts (int): Number of local experts on the current device.
            local_expert_indices (list[int]): Indices of local experts on the current device.
            config (TokenDispatcherConfig): Configuration for the transformer model.
            ep_group (torch.distributed.ProcessGroup): Flattened EP x ETP dispatch group.
            etp_size: Number of adjacent ranks computing complementary shards of one expert.
            hidden_dim: Dispatched token width; required for NCCL-EP initialization.
            max_num_local_experts: Largest per-rank expert count over every MoE layer of this process. HybridEP
                sizes its process-global buffer for it; ``None`` means this layer's ``num_local_experts``.
        """
        self.config = config
        self.shared_experts = None

        self.group = ep_group
        self.ep_size = ep_group.size() // etp_size
        self.tp_size = etp_size

        self.num_local_experts = num_local_experts
        self.local_expert_indices = local_expert_indices
        self.hybridep_metadata_processor: _HybridEPMetadataProcessor | None = None
        assert self.tp_size * self.ep_size > 1, "Flex token dispatcher requires TPxEP > 1"

        backend = self.config.moe_flex_dispatcher_backend

        if backend == "nccl_ep":
            if hidden_dim is None:
                raise ValueError("NCCL-EP requires the dispatched hidden dimension at initialization")
            if self.config.moe_expert_capacity_factor is not None or self.config.moe_router_expert_pad_multiple:
                raise ValueError("NCCL-EP currently supports eager dropless dispatch without expert padding")
            if self.config.moe_deepep_async_dispatch:
                raise ValueError("NCCL-EP does not support dispatcher_async_dispatch")
            self._comm_manager = NcclEpManager(
                self.config.nccl_ep,
                group=ep_group,
                hidden_dim=hidden_dim,
                num_experts=self.tp_size * self.config.num_moe_experts,
                top_k=self.tp_size * self.config.moe_router_topk,
            )
        elif backend == "uccl_ep":
            if set_uccl_num_sms is not None:
                set_uccl_num_sms(self.config.moe_deepep_num_sms)
            dispatch_fn = uccl_fused_dispatch
            combine_fn = uccl_fused_combine
            manager_kwargs = dict(
                group=ep_group,
                router_topk=self.tp_size * self.config.moe_router_topk,
                permute_fusion=self.config.moe_permute_fusion,
                capacity_factor=self.config.moe_expert_capacity_factor,
                num_experts=self.tp_size * self.config.num_moe_experts,
                num_local_experts=self.num_local_experts,
                router_dtype=self.config.moe_router_dtype,
                moe_router_expert_pad_multiple=self.config.moe_router_expert_pad_multiple,
                _dispatch_fn=dispatch_fn,
                _combine_fn=combine_fn,
            )
            if self.config.moe_share_token_dispatcher:
                if MoEFlexTokenDispatcher.shared_uccl_manager is None:
                    MoEFlexTokenDispatcher.shared_uccl_manager = _DeepepManager(**manager_kwargs)
                self._comm_manager = MoEFlexTokenDispatcher.shared_uccl_manager
            else:
                self._comm_manager = _DeepepManager(**manager_kwargs)
        elif backend == "deepep":
            if set_deepep_num_sms is not None:
                set_deepep_num_sms(self.config.moe_deepep_num_sms)
            if self.config.moe_share_token_dispatcher:
                if MoEFlexTokenDispatcher.shared_deepep_manager is None:
                    MoEFlexTokenDispatcher.shared_deepep_manager = _DeepepManager(
                        group=ep_group,
                        router_topk=self.tp_size * self.config.moe_router_topk,
                        permute_fusion=self.config.moe_permute_fusion,
                        capacity_factor=self.config.moe_expert_capacity_factor,
                        num_experts=self.tp_size * self.config.num_moe_experts,
                        num_local_experts=self.num_local_experts,
                        router_dtype=self.config.moe_router_dtype,
                        moe_router_expert_pad_multiple=self.config.moe_router_expert_pad_multiple,
                    )
                self._comm_manager = MoEFlexTokenDispatcher.shared_deepep_manager
            else:
                self._comm_manager = _DeepepManager(
                    group=ep_group,
                    router_topk=self.tp_size * self.config.moe_router_topk,
                    permute_fusion=self.config.moe_permute_fusion,
                    capacity_factor=self.config.moe_expert_capacity_factor,
                    num_experts=self.tp_size * self.config.num_moe_experts,
                    num_local_experts=self.num_local_experts,
                    router_dtype=self.config.moe_router_dtype,
                    moe_router_expert_pad_multiple=self.config.moe_router_expert_pad_multiple,
                )
        elif backend == "hybridep":
            if self.config.moe_share_token_dispatcher:
                if MoEFlexTokenDispatcher.shared_hybridep_manager is None:
                    MoEFlexTokenDispatcher.shared_hybridep_manager = _HybridEPManager(
                        group=ep_group,
                        num_local_experts=self.num_local_experts,
                        num_experts=self.tp_size * self.config.num_moe_experts,
                        router_topk=self.tp_size * self.config.moe_router_topk,
                        permute_fusion=self.config.moe_permute_fusion,
                        moe_hybridep_num_sms=self.config.moe_hybridep_num_sms,
                        moe_hybridep_permute_fusion=self.config.moe_hybridep_permute_fusion,
                        moe_hybridep_compact_routing=self.config.moe_hybridep_compact_routing,
                        moe_hybridep_num_sms_preprocessing=self.config.moe_hybridep_num_sms_preprocessing,
                        moe_hybridep_num_blocks_permute=self.config.moe_hybridep_num_blocks_permute,
                        moe_hybridep_num_blocks_unpermute=self.config.moe_hybridep_num_blocks_unpermute,
                        moe_hybridep_max_tokens_per_rank=self.config.moe_hybridep_max_tokens_per_rank,
                        benchmark_static_routing=self.config.moe_benchmark_static_routing,
                        moe_hybridep_capacity_factor=self.config.moe_hybridep_capacity_factor,
                        moe_hybridep_equal_token_counts=self.config.moe_hybridep_equal_token_counts,
                        moe_hybridep_recompute_cache=self.config.moe_hybridep_recompute_cache,
                        max_num_local_experts=max_num_local_experts,
                    )
                self._comm_manager = MoEFlexTokenDispatcher.shared_hybridep_manager
                if (
                    self._comm_manager.moe_hybridep_compact_routing,
                    self._comm_manager.moe_hybridep_permute_fusion,
                    self._comm_manager.moe_hybridep_num_sms_preprocessing,
                    self._comm_manager.moe_hybridep_num_blocks_permute,
                    self._comm_manager.moe_hybridep_num_blocks_unpermute,
                    self._comm_manager.moe_hybridep_max_tokens_per_rank,
                    self._comm_manager.hybridep_capacity_factor,
                    self._comm_manager.equal_token_counts,
                    self._comm_manager.moe_hybridep_recompute_cache,
                ) != (
                    self.config.moe_hybridep_compact_routing,
                    self.config.moe_hybridep_permute_fusion,
                    self.config.moe_hybridep_num_sms_preprocessing,
                    self.config.moe_hybridep_num_blocks_permute,
                    self.config.moe_hybridep_num_blocks_unpermute,
                    self.config.moe_hybridep_max_tokens_per_rank,
                    self.config.moe_hybridep_capacity_factor,
                    self.config.moe_hybridep_equal_token_counts,
                    self.config.moe_hybridep_recompute_cache,
                ):
                    raise ValueError(
                        "Shared HybridEP dispatchers must use identical routing, fusion, kernel tuning, and sync-free "
                        "dispatch settings (and the same recompute-cache setting)"
                    )
                shared_counts = (self._comm_manager.num_experts, self._comm_manager.num_local_experts)
                layer_counts = (self.tp_size * self.config.num_moe_experts, self.num_local_experts)
                if shared_counts != layer_counts:
                    raise ValueError(
                        f"A shared HybridEP dispatcher was built for {shared_counts[0]} experts "
                        f"({shared_counts[1]} per rank) and cannot serve a layer with {layer_counts[0]} experts "
                        f"({layer_counts[1]} per rank). Set dispatcher_share_token_dispatcher=False for models "
                        "whose MoE layers differ in expert count."
                    )
            else:
                self._comm_manager = _HybridEPManager(
                    group=ep_group,
                    num_local_experts=self.num_local_experts,
                    num_experts=self.tp_size * self.config.num_moe_experts,
                    router_topk=self.tp_size * self.config.moe_router_topk,
                    permute_fusion=self.config.moe_permute_fusion,
                    moe_hybridep_num_sms=self.config.moe_hybridep_num_sms,
                    moe_hybridep_permute_fusion=self.config.moe_hybridep_permute_fusion,
                    moe_hybridep_compact_routing=self.config.moe_hybridep_compact_routing,
                    moe_hybridep_num_sms_preprocessing=self.config.moe_hybridep_num_sms_preprocessing,
                    moe_hybridep_num_blocks_permute=self.config.moe_hybridep_num_blocks_permute,
                    moe_hybridep_num_blocks_unpermute=self.config.moe_hybridep_num_blocks_unpermute,
                    moe_hybridep_max_tokens_per_rank=self.config.moe_hybridep_max_tokens_per_rank,
                    benchmark_static_routing=self.config.moe_benchmark_static_routing,
                    moe_hybridep_capacity_factor=self.config.moe_hybridep_capacity_factor,
                    moe_hybridep_equal_token_counts=self.config.moe_hybridep_equal_token_counts,
                    moe_hybridep_recompute_cache=self.config.moe_hybridep_recompute_cache,
                    max_num_local_experts=max_num_local_experts,
                )
            self.hybridep_metadata_processor = _HybridEPMetadataProcessor(
                num_experts=self.tp_size * self.config.num_moe_experts,
                # With ETP, save only top-k indices for backward instead of a dense position map per shard.
                permute_fusion=self.config.moe_permute_fusion and self.tp_size == 1,
                compact_routing=self.config.moe_hybridep_compact_routing,
            )
        else:
            raise ValueError(
                f"Invalid backend: {backend}. Please set moe_flex_dispatcher_backend='deepep', 'hybridep', 'uccl_ep', or 'nccl_ep'"
            )

    def get_pipeline_runtime_initializers(
        self,
        *,
        hidden_dim: int,
        dtype: torch.dtype,
    ) -> tuple[HybridEPPipelineRuntimeInitializer, ...]:
        """Return model-owned initializers needed before a pipeline step.

        Args:
            hidden_dim: Hidden dimension dispatched to experts.
            dtype: Hidden-state data type used by the expert module.

        Returns:
            A HybridEP initializer for HybridEP dispatchers, otherwise an empty tuple.
        """
        if not isinstance(self._comm_manager, _HybridEPManager):
            return ()
        return (HybridEPPipelineRuntimeInitializer(self._comm_manager, hidden_dim, dtype),)

    def _initialize_metadata(self, num_local_tokens: int, probs: torch.Tensor) -> torch.Tensor:
        """
        Initialize the routing map and probs to a unified format covering the TPxEP group.
        This design decouples the communication group from underlying model parallelism groups,
        such that the communication strategy of tokens can be agnostic of TP size and EP size.
        """
        world_size = self.tp_size * self.ep_size
        probs = (
            probs.reshape(num_local_tokens, self.ep_size, 1, self.num_local_experts)
            .expand(-1, -1, self.tp_size, -1)
            .reshape(num_local_tokens, world_size, self.num_local_experts)
        ).contiguous()
        return probs

    def dispatch_preprocess2(
        self,
        hidden_states: torch.Tensor,
        num_local_tokens: int,
        token_probs: torch.Tensor,
        token_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare hidden states and routing metadata for dispatch.

        DeepEP consumes ``token_indices[T, K]`` and ``token_probs[T, K]`` directly. HybridEP
        uses its established dense routing map by default. Compact routing can be enabled to
        keep top-k indices for metadata communication while expanding probabilities to ``[T, E]``
        so the existing dense router-gradient layout is preserved.

        Args:
            hidden_states: Hidden states with shape [..., hidden].
            num_local_tokens: Number of tokens before expert-parallel dispatch.
            token_probs: Top-k routing probabilities with shape [tokens, top_k].
            token_indices: Expert indices with shape [tokens, top_k].

        Returns:
            Flattened hidden states with shape [tokens, hidden] and routing probabilities with
            shape [tokens, top_k] for DeepEP or [tokens, experts] for HybridEP.
        """
        self.hidden_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])

        if self.tp_size > 1:
            # Flex dispatch sends each selected expert to every width shard. Combine
            # sums the partial outputs. Autograd sums the routing-weight derivatives.
            local = self.num_local_experts
            # Width-shard IDs can exceed the dtype even when every logical expert ID fits.
            if self.config.num_moe_experts * self.tp_size - 1 > torch.iinfo(token_indices.dtype).max:
                token_indices = token_indices.long()
            first = token_indices + (token_indices // local) * ((self.tp_size - 1) * local)
            offsets = torch.arange(self.tp_size, device=token_indices.device, dtype=token_indices.dtype) * local
            slots = first.unsqueeze(-1) + offsets
            token_indices = slots.masked_fill(token_indices.unsqueeze(-1) < 0, -1).flatten(1)
            token_probs = token_probs.unsqueeze(-1).expand(-1, -1, self.tp_size).flatten(1).contiguous()

        if isinstance(self._comm_manager, _HybridEPManager):
            assert self.hybridep_metadata_processor is not None
            routing_data, multihot_probs = self.hybridep_metadata_processor(token_indices, token_probs)
            self._comm_manager.token_probs = multihot_probs
            if self.config.moe_hybridep_compact_routing:
                if self.tp_size > 1:
                    # HybridEP counts repeated IDs twice. Deduplicate only the wire metadata;
                    # the dense weights above retain every original slot for probability gradients.
                    first_lane = routing_data[:, :: self.tp_size]
                    ids, order = first_lane.sort(dim=1, stable=True)
                    repeated = torch.zeros_like(first_lane, dtype=torch.bool)
                    repeated.scatter_(1, order[:, 1:], ids[:, 1:] == ids[:, :-1])
                    lanes = routing_data.unflatten(1, (first_lane.size(1), self.tp_size))
                    routing_data = lanes.masked_fill(repeated.unsqueeze(-1), -1).flatten(1)
                self._comm_manager.token_indices = routing_data
                self._comm_manager.routing_map = None
            else:
                self._comm_manager.token_indices = None
                self._comm_manager.routing_map = routing_data
        else:
            self._comm_manager.token_probs = token_probs
            self._comm_manager.token_indices = token_indices

        return hidden_states, self._comm_manager.token_probs

    def dispatch_preprocess(self, hidden_states: torch.Tensor, num_local_tokens: int, probs: torch.Tensor):
        """
        Preprocesses the hidden states and routing information before dispatching tokens to experts.
        Args:
            hidden_states (torch.Tensor): Input hidden states to be processed
            num_local_tokens (int): Number of tokens to be processed
            probs (torch.Tensor): Routing probabilities for each token-expert pair

        Returns:
            Tuple containing:
            - torch.Tensor: Reshaped hidden states
            - torch.Tensor: Token probabilities from the communication manager
            - None: Placeholder for compatibility
        """
        self.hidden_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])

        # Initialize metadata
        probs = self._initialize_metadata(num_local_tokens=num_local_tokens, probs=probs)

        self._comm_manager.setup_metadata(num_local_tokens=num_local_tokens, probs=probs)
        return hidden_states, self._comm_manager.token_probs

    def dispatch_all_to_all(
        self,
        hidden_states: torch.Tensor,
        probs: torch.Tensor = None,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ):
        """
        Performs all-to-all communication to dispatch tokens across expert parallel ranks.
        """
        return (
            self._comm_manager.dispatch(hidden_states, async_finish, allocate_on_comm_stream),
            self._comm_manager.dispatched_probs,
        )

    def dispatch_postprocess(self, hidden_states: torch.Tensor):
        """
        Post-processes the dispatched hidden states after all-to-all communication.

        This method retrieves the permuted hidden states by experts, calculates the number of tokens
        per expert, and returns the processed data ready for expert processing.
        """
        global_input_tokens, permuted_probs = self._comm_manager.get_permuted_hidden_states_by_experts(hidden_states)
        tokens_per_expert = self._comm_manager.get_number_of_tokens_per_expert()
        return global_input_tokens, tokens_per_expert, permuted_probs

    def token_permutation(
        self, hidden_states: torch.Tensor, num_local_tokens: int, probs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Permutes tokens according to probs and dispatches them to experts.

        This method implements the token permutation process in three steps:
        1. Preprocess the hidden states
        2. Perform all-to-all communication to dispatch tokens
        3. Post-process the dispatched tokens for expert processing
        """
        hidden_states, _ = self.dispatch_preprocess(
            hidden_states=hidden_states, num_local_tokens=num_local_tokens, probs=probs
        )
        async_dispatch = isinstance(self._comm_manager, _DeepepManager) and self.config.moe_deepep_async_dispatch
        hidden_states, _ = self.dispatch_all_to_all(
            hidden_states,
            async_finish=async_dispatch,
            allocate_on_comm_stream=async_dispatch,
        )
        global_input_tokens, tokens_per_expert, permuted_probs = self.dispatch_postprocess(hidden_states)

        return global_input_tokens, tokens_per_expert, permuted_probs

    def token_permutation2(
        self,
        hidden_states: torch.Tensor,
        num_local_tokens: int,
        token_probs: torch.Tensor,
        token_indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Permutes tokens according to probs and dispatches them to experts.

        This method implements the token permutation process in three steps:
        1. Preprocess the hidden states
        2. Perform all-to-all communication to dispatch tokens
        3. Post-process the dispatched tokens for expert processing
        """
        hidden_states, _ = self.dispatch_preprocess2(
            hidden_states=hidden_states,
            num_local_tokens=num_local_tokens,
            token_probs=token_probs,
            token_indices=token_indices,
        )
        async_dispatch = isinstance(self._comm_manager, _DeepepManager) and self.config.moe_deepep_async_dispatch
        hidden_states, _ = self.dispatch_all_to_all(
            hidden_states,
            async_finish=async_dispatch,
            allocate_on_comm_stream=async_dispatch,
        )
        global_input_tokens, tokens_per_expert, permuted_probs = self.dispatch_postprocess(hidden_states)

        return global_input_tokens, tokens_per_expert, permuted_probs

    def combine_preprocess(self, hidden_states: torch.Tensor):
        """
        Pre-processes the hidden states before combining them after expert processing.

        This method restores the hidden states to their original ordering before expert processing
        by using the communication manager's restoration function.
        """
        hidden_states = self._comm_manager.get_restored_hidden_states_by_experts(hidden_states)
        return hidden_states

    def combine_all_to_all(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ):
        """
        Performs all-to-all communication to combine tokens after expert processing.
        """
        return self._comm_manager.combine(hidden_states, async_finish, allocate_on_comm_stream)

    def combine_postprocess(self, hidden_states: torch.Tensor):
        """
        Post-processes the combined hidden states after all-to-all communication.

        This method reshapes the combined hidden states to match the original input shape.
        """
        return hidden_states.view(self.hidden_shape)

    def token_unpermutation(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Reverses the token permutation process to restore the original token order.

        This method implements the token unpermutation process in three steps:
        1. Pre-process the hidden states to restore their original ordering
        2. Perform all-to-all communication to combine tokens
        3. Post-process the combined tokens to match the original input shape
        """
        hidden_states = self.combine_preprocess(hidden_states)
        async_combine = isinstance(self._comm_manager, _DeepepManager) and self.config.moe_deepep_async_dispatch
        hidden_states = self.combine_all_to_all(
            hidden_states,
            async_finish=async_combine,
            allocate_on_comm_stream=async_combine,
        )
        hidden_states = self.combine_postprocess(hidden_states)

        return hidden_states
