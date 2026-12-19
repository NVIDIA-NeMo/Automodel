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

"""Qwen3.8-Flash-Next model-local layers.

The HyperConnection equations in this module follow the Qwen3.8-Flash-Next reference
implementation. They are intentionally not shared with DeepSeek-V4: that model
uses a different Sinkhorn-based HyperConnection parameterization.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from typing import TypedDict, Unpack

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.distributed.activation_checkpointing import unwrap_checkpoint_wrapper
from nemo_automodel.components.distributed.blockdiag_cp import BlockdiagCpModelState
from nemo_automodel.components.models.common import BackendConfig, initialize_linear_module
from nemo_automodel.components.models.gpt_oss.rope_utils import apply_rotary_emb_qk
from nemo_automodel.components.models.qwen3_5_moe.cp_linear_attn import CPAwareGatedDeltaNet
from nemo_automodel.components.models.qwen3_8_flash_next.config import Qwen3_8_FlashNextTextConfig
from nemo_automodel.components.models.qwen3_8_flash_next.cp import (
    Qwen3_8_FlashNextCPContext,
    qwen3_8_flash_next_cp_all_gather,
)
from nemo_automodel.components.models.qwen3_8_flash_next.flex_qsa import build_flex_qsa_mask
from nemo_automodel.components.models.qwen3_8_flash_next.qsa import (
    QSARouteSelection,
    Qwen3_8_FlashNextQSAIndexer,
    qsa_gqa_attention,
    qsa_route_replay,
    qsa_route_selection_region,
    select_qsa_cuda_kernel,
)
from nemo_automodel.components.models.qwen3_next.layers import Qwen3NextAttention
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import MoE
from nemo_automodel.shared.utils import dtype_from_str as get_dtype


class _AttentionKwargs(TypedDict, total=False):
    """Packed attention metadata forwarded by the owning text model."""

    cu_seqlens: torch.Tensor | None
    cu_seqlens_q: torch.Tensor | None
    cu_seqlens_kv: torch.Tensor | None
    cu_seqlens_padded: torch.Tensor | None
    cu_seqlens_q_padded: torch.Tensor | None
    cu_seqlens_kv_padded: torch.Tensor | None
    seq_lens: torch.Tensor | None
    packed_seq_ids: torch.Tensor | None
    _packed_seq_ids: torch.Tensor | None
    indices: torch.Tensor | None
    max_seqlen: int | None
    max_seqlen_q: int | None
    max_seqlen_kv: int | None
    qkv_format: str | None


def _rms_norm_gated_fp32(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    use_sigmoid: bool,
) -> torch.Tensor:
    """FP32 RMSNorm + output gate as one fusable elementwise chain."""
    input_dtype = hidden_states.dtype
    normalized = hidden_states.float()
    variance = normalized.square().mean(dim=-1, keepdim=True)
    normalized = normalized * torch.rsqrt(variance + eps)
    normalized = weight.float() * normalized
    gate_fp32 = gate.float()
    activated_gate = torch.sigmoid(gate_fp32) if use_sigmoid else F.silu(gate_fp32)
    return (normalized * activated_gate).to(input_dtype)


def _grouped_rms_norm_fp32(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    """FP32 grouped RMSNorm as one fusable elementwise chain."""
    input_dtype = hidden_states.dtype
    grouped = hidden_states.float().unflatten(-1, (-1, group_size))
    variance = grouped.square().mean(dim=-1, keepdim=True)
    normalized = (grouped * torch.rsqrt(variance + eps)).flatten(-2)
    return (normalized * (1.0 + weight.float())).to(input_dtype)


def _hc_read(gate_logits: torch.Tensor, normalized: torch.Tensor, hc_count: int) -> torch.Tensor:
    """Gate every normalized HC stream and average the streams, as one fusable elementwise chain.

    Args:
        gate_logits: Read-gate logits of shape ``[..., hc_count * hidden]``.
        normalized: Branch-normalized streams of shape ``[..., hc_count * hidden]``.
        hc_count: Number of streams.

    Returns:
        Block input of shape ``[..., hidden]``.
    """
    gates = torch.sigmoid(gate_logits).unflatten(-1, (hc_count, -1))
    return (gates * normalized.unflatten(-1, (hc_count, -1))).mean(dim=-2)


def _hc_write(
    streams: torch.Tensor,
    block_output: torch.Tensor,
    inject_logits: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    """Add one block output to every HC stream through its injection gate, as one fusable elementwise chain.

    Args:
        streams: Pre-block streams of shape ``[..., hc_count * hidden]``.
        block_output: Attention or MoE output of shape ``[..., hidden]``.
        inject_logits: Injection-gate logits of shape ``[..., hc_count]``.
        hc_count: Number of streams.

    Returns:
        Updated streams of shape ``[..., hc_count * hidden]``.
    """
    injection_gate = 2.0 * torch.sigmoid(inject_logits / hc_count)
    injection = block_output.unsqueeze(-2) * injection_gate.unsqueeze(-1)
    return (streams.unflatten(-1, (hc_count, -1)) + injection).flatten(-2)


# Compiled variants are used on CUDA only; CPU tests and the numerical oracle
# keep the eager chain so they run without inductor warm-up.
_rms_norm_gated_fp32_compiled = torch.compile(_rms_norm_gated_fp32, dynamic=True, options={"batch_invariant": True})
_grouped_rms_norm_fp32_compiled = torch.compile(_grouped_rms_norm_fp32, dynamic=True, options={"batch_invariant": True})

# ``BackendConfig.compile_hc``: static-shape specializations of the HyperConnection branch norm and of the read and
# write chains, one per input shape, dtype and grad mode (past dynamo's recompile limit a chain runs eager), so the
# knob is meant for fixed-length batches. With symbolic shapes inductor cannot prove that the branch view covers the
# input and keeps the norm's reductions apart from its elementwise passes; with static shapes each is one kernel.
# A process that already compiled a chain with symbolic shapes gets those slower kernels for its static variant as
# well (PyTorch 2.14); every HyperConnection of a model shares one backend, so a model runs one variant or the other.
_grouped_rms_norm_fp32_static = torch.compile(_grouped_rms_norm_fp32, dynamic=False, options={"batch_invariant": True})
_hc_read_static = torch.compile(_hc_read, dynamic=False, options={"batch_invariant": True})
_hc_write_static = torch.compile(_hc_write, dynamic=False, options={"batch_invariant": True})


class Qwen3_8_FlashNextRMSNormGated(nn.Module):
    """Qwen3.8-Flash-Next GDN output normalization with its checkpoint-selected gate.

    Transformers' Qwen3.5 GatedDeltaNet hard-codes a SiLU output gate.  Qwen3.8-Flash-Next
    keeps the same projections and delta-rule core but sets
    ``output_gate_type='sigmoid'``.  Keeping this model-local module avoids
    changing the shared Qwen3.5 execution contract.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        activation: str = "sigmoid",
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if activation not in ("sigmoid", "silu"):
            raise ValueError(f"Unsupported Qwen3.8-Flash-Next GDN output gate {activation!r}")
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps
        self.activation = activation

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Normalize in fp32, then apply the configured gate in fp32.

        Args:
            hidden_states: Tensor of shape ``[..., hidden_size]`` containing
                GatedDeltaNet values.
            gate: Tensor of shape ``[..., hidden_size]`` containing the
                elementwise output-gate logits.

        Returns:
            Tensor of shape ``[..., hidden_size]`` in the input dtype.
        """
        # SGLang's layernorm_gated kernel keeps xhat*weight and gate multiply
        # in fp32 and casts only at the output store.
        norm_fn = _rms_norm_gated_fp32_compiled if hidden_states.is_cuda else _rms_norm_gated_fp32
        return norm_fn(hidden_states, gate, self.weight, self.variance_epsilon, self.activation == "sigmoid")

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Match the multiplicative RMSNorm checkpoint convention."""
        self.weight.fill_(1.0)


class Qwen3_8_FlashNextGatedDeltaNet(CPAwareGatedDeltaNet):
    """CP-aware GatedDeltaNet with Qwen3.8-Flash-Next's sigmoid output gate."""

    def __init__(self, config: Qwen3_8_FlashNextTextConfig, layer_idx: int) -> None:
        super().__init__(config, layer_idx)
        output_gate_type = str(getattr(config, "output_gate_type", "sigmoid"))
        self._packed_global_cu_seqlens: torch.Tensor | None = None
        self._packed_global_cu_seqlens_cpu: torch.Tensor | None = None
        self.norm = Qwen3_8_FlashNextRMSNormGated(
            self.head_v_dim,
            eps=float(getattr(config, "rms_norm_eps")),
            activation=output_gate_type,
            dtype=get_dtype(getattr(config, "torch_dtype", None), torch.bfloat16),
        )

    def forward(
        self, hidden_states: torch.Tensor, *, cu_seqlens_cpu: torch.Tensor | None = None, **kwargs: object
    ) -> torch.Tensor:
        """Route packed boundaries around the inherited non-CP varlen path.

        Without CP, ``cu_seqlens`` flows to the inherited FLA varlen forward
        unchanged. With an active CP mesh the boundaries describe the global
        packed row, so they are stashed for :meth:`_forward_with_cp` and the
        inherited dispatcher sees no ``cu_seqlens``.

        Args:
            hidden_states: Tensor of shape [batch, sequence, hidden]. Packed
                non-CP inputs have one physical row; a padded tail must be its own segment.
            cu_seqlens_cpu: Optional CPU copy of ``cu_seqlens`` of the same shape.
            **kwargs: Arguments with the tensor layouts documented by
                :meth:`CPAwareGatedDeltaNet.forward`. ``cu_seqlens`` contains
                document boundaries of shape [documents + 1], global under CP;
                ``attention_mask`` has shape [batch, sequence], with document-ID
                change points matching ``cu_seqlens``. IDs and ``indices`` are
                normalized to consecutive documents covering the full row.

        Returns:
            Tensor of shape [batch, sequence, hidden].

        Raises:
            ValueError: If non-CP boundaries do not strictly partition one row
                or the supplied document mask disagrees with those boundaries.
        """
        cu_seqlens = kwargs.pop("cu_seqlens", None)
        cp_active = self._cp_mesh is not None and self._cp_mesh.size() > 1
        if not cp_active or cu_seqlens is None:
            if cu_seqlens is not None:
                boundaries = cu_seqlens.to(device=hidden_states.device, dtype=torch.long)
                if (
                    hidden_states.shape[0] != 1
                    or boundaries.ndim != 1
                    or boundaries.numel() < 2
                    or int(boundaries[0]) != 0
                    or int(boundaries[-1]) != hidden_states.shape[1]
                    or bool((boundaries.diff() <= 0).any())
                ):
                    raise ValueError(
                        "Packed Qwen3.8 GDN cu_seqlens must strictly partition one unpadded row "
                        "from zero through the full sequence length."
                    )
                document_ids = (
                    torch.repeat_interleave(
                        torch.arange(boundaries.numel() - 1, device=hidden_states.device),
                        boundaries.diff(),
                    )
                    .unsqueeze(0)
                    .to(torch.int32)
                )
                attention_mask = kwargs.get("attention_mask")
                if attention_mask is not None and (
                    attention_mask.shape != document_ids.shape
                    or not torch.equal(
                        attention_mask[:, 1:] != attention_mask[:, :-1],
                        document_ids[:, 1:] != document_ids[:, :-1],
                    )
                ):
                    raise ValueError("Packed Qwen3.8 GDN attention_mask document boundaries must match cu_seqlens.")
                # Kernels compare document IDs for equality inside their convolution
                # window. Canonical IDs prevent reused labels joining disjoint documents.
                kwargs["attention_mask"] = document_ids
                kwargs["indices"] = torch.arange(hidden_states.shape[1], device=hidden_states.device)
                # FLA caches its boundary helpers by tensor identity. A fresh tensor per call makes a checkpointed
                # forward and its recomputation run the same operations when another micro-batch ran in between.
                cu_seqlens = cu_seqlens.clone()
            return super().forward(hidden_states, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, **kwargs)
        self._packed_global_cu_seqlens = cu_seqlens
        self._packed_global_cu_seqlens_cpu = cu_seqlens_cpu
        try:
            return super().forward(hidden_states, **kwargs)
        finally:
            self._packed_global_cu_seqlens = None
            self._packed_global_cu_seqlens_cpu = None

    def _forward_with_cp(
        self,
        hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor | None,
        seq_index: torch.Tensor | None,
        blockdiag_state: BlockdiagCpModelState | None = None,
    ) -> torch.Tensor:
        """Run the inherited FLA CP core in explicit contiguous sequence order.

        Args:
            hidden_states: Local contiguous states of shape ``[batch,
                local_sequence, hidden]``. Rank ``r`` owns global positions
                ``[r * local_sequence, (r + 1) * local_sequence)``.
            position_ids: Local global positions of shape ``[batch,
                local_sequence]`` or repeated text-RoPE axes of shape ``[axes,
                batch, local_sequence]``.
            seq_index: Optional local positions of shape ``[local_sequence]``
                or ``[batch, local_sequence]``; ignored because Qwen3.8-Flash-Next's
                model-owned layout is always contiguous.
            blockdiag_state: External packed CP metadata. Qwen3.8-Flash-Next builds its
                own state and rejects an externally supplied one.

        Returns:
            Local GDN output of shape ``[batch, local_sequence, hidden]`` in
            unchanged contiguous order.
        """
        del seq_index
        if blockdiag_state is not None:
            raise NotImplementedError(
                "Qwen3.8-Flash-Next GDN context parallelism builds its own packed state; "
                "external blockdiag state is unsupported"
            )
        if self._cp_mesh is None or self._cp_mesh.size() <= 1:
            raise RuntimeError("Qwen3.8-Flash-Next contiguous GDN CP requires an active CP mesh")
        if position_ids is None:
            raise ValueError("Qwen3.8-Flash-Next contiguous GDN CP requires global position_ids")

        cp_group = self._cp_mesh.get_group()
        global_sequence_length = hidden_states.shape[1] * self._cp_mesh.size()
        packed_boundaries = getattr(self, "_packed_global_cu_seqlens", None)
        if packed_boundaries is None:
            # One contiguous document spanning the padded global sequence.
            cu_seqlens_cpu = torch.tensor([0, global_sequence_length], dtype=torch.long, device="cpu")
            cu_seqlens = cu_seqlens_cpu.to(hidden_states.device)
        else:
            # Every GDN layer of a step receives the same boundaries. With the
            # CPU copy from the CP context, neither copy below needs a
            # device-to-host read or a host-to-device transfer in this call.
            cu_seqlens = packed_boundaries.reshape(-1).to(device=hidden_states.device, dtype=torch.long)
            cu_seqlens_cpu = self._packed_global_cu_seqlens_cpu
            if cu_seqlens_cpu is None:
                cu_seqlens_cpu = cu_seqlens.cpu()
            cu_seqlens_cpu = cu_seqlens_cpu.reshape(-1).to(dtype=torch.long)
            if int(cu_seqlens_cpu[-1]) < global_sequence_length:
                # The CP padding tail is its own segment so its recurrence
                # cannot contaminate the final document.
                cu_seqlens = F.pad(cu_seqlens, (0, 1), value=global_sequence_length)
                cu_seqlens_cpu = F.pad(cu_seqlens_cpu, (0, 1), value=global_sequence_length)
        contiguous_state = BlockdiagCpModelState(
            group=cp_group,
            packed_cu_seqlens=cu_seqlens,
            packed_cu_seqlens_cpu=cu_seqlens_cpu,
        )
        return super()._forward_with_cp(
            hidden_states,
            position_ids=position_ids,
            seq_index=None,
            blockdiag_state=contiguous_state,
        )


class Qwen3_8_FlashNextGroupedRMSNorm(nn.Module):
    """Gemma-style RMS normalization over fixed-width HyperConnection branches.

    Args:
        hidden_size: Flattened feature width.
        group_size: Number of features normalized together. A flattened input
            of shape ``[..., hidden_size]`` is viewed as
            ``[..., hidden_size // group_size, group_size]``.
        eps: Variance epsilon.
        static_shapes: Run the chain compiled for static shapes on every device
            (``BackendConfig.compile_hc``) instead of the default: compiled for
            symbolic shapes on CUDA, eager on CPU.

    Tensor layout:
        Input and output have shape ``[..., hidden_size]``. The learned weight
        has shape ``[hidden_size]`` and is applied as ``1 + weight``.
    """

    def __init__(self, hidden_size: int, group_size: int, eps: float = 1e-6, static_shapes: bool = False) -> None:
        super().__init__()
        if hidden_size <= 0 or group_size <= 0 or hidden_size % group_size != 0:
            raise ValueError(
                "Qwen3_8_FlashNextGroupedRMSNorm requires positive, divisible widths; "
                f"got hidden_size={hidden_size}, group_size={group_size}"
            )
        self.hidden_size = hidden_size
        self.group_size = group_size
        self.eps = eps
        self.static_shapes = static_shapes
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize each branch independently.

        Args:
            hidden_states: Flattened branch states of shape
                ``[..., hidden_size]``.

        Returns:
            Normalized states of shape ``[..., hidden_size]``.
        """
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected hidden width {self.hidden_size}, got {hidden_states.shape[-1]}")
        if self.static_shapes:
            norm_fn = _grouped_rms_norm_fp32_static
        else:
            norm_fn = _grouped_rms_norm_fp32_compiled if hidden_states.is_cuda else _grouped_rms_norm_fp32
        return norm_fn(hidden_states, self.weight, self.group_size, self.eps)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Reset the additive Gemma-style scale to zero."""
        self.weight.zero_()


@dataclass(frozen=True)
class Qwen3_8_FlashNextHyperConnectionResidual:
    """Residual tensors retained between a HyperConnection read and write.

    Attributes:
        hidden_states: Flattened HC streams of shape ``[..., hc_count * hidden_size]``.
        normalized_states: Branch-normalized streams with the same shape.
    """

    hidden_states: torch.Tensor
    normalized_states: torch.Tensor


class Qwen3_8_FlashNextHyperConnection(nn.Module):
    """Qwen3.8-Flash-Next gated HyperConnection read/write transform.

    A read normalizes ``hc_count`` streams independently, predicts a feature
    gate, and averages the gated streams to one block input. A write predicts
    one injection gate per stream and adds the block output back to every
    stream. The final decoder mixer uses only the read side.

    Args:
        hidden_size: Width of one HC stream.
        hc_count: Number of streams.
        lowrank_size: Bottleneck width used to predict read gates.
        rms_norm_eps: Variance epsilon for branch normalization.
        backend: Linear backend configuration. ``backend.compile_hc`` runs the
            branch norm and the read and write chains compiled for static
            shapes; the results are close to the default path, not bitwise
            identical.
        use_combine: Whether to instantiate the write-side injection weight.
        dtype: Parameter dtype override. If omitted, the backend model dtype is
            resolved by the caller and should be passed explicitly.

    Tensor layout:
        Reads ``[..., hc_count * hidden_size]`` and returns
        ``[..., hidden_size]``. Writes a block tensor ``[..., hidden_size]``
        back to a residual tensor ``[..., hc_count * hidden_size]``.
    """

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        lowrank_size: int,
        rms_norm_eps: float,
        backend: BackendConfig,
        *,
        use_combine: bool = True,
        dtype: torch.dtype | str | None = None,
    ) -> None:
        super().__init__()
        if hc_count <= 1:
            raise ValueError(f"Qwen3.8-Flash-Next requires hc_count > 1, got {hc_count}")
        if hidden_size <= 0 or lowrank_size <= 0:
            raise ValueError(f"hidden_size and lowrank_size must be positive, got {hidden_size}, {lowrank_size}")
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.flat_hidden_size = hidden_size * hc_count
        self.lowrank_size = lowrank_size
        self.use_combine = use_combine
        self.compile_hc = backend.compile_hc
        parameter_dtype = get_dtype(dtype, torch.bfloat16)

        self.hc_norm = Qwen3_8_FlashNextGroupedRMSNorm(
            self.flat_hidden_size,
            group_size=hidden_size,
            eps=rms_norm_eps,
            static_shapes=self.compile_hc,
        )
        self.input_mix_weight_down = initialize_linear_module(
            backend.linear,
            self.flat_hidden_size,
            lowrank_size,
            bias=False,
            dtype=parameter_dtype,
        )
        self.input_mix_weight_up = initialize_linear_module(
            backend.linear,
            lowrank_size,
            self.flat_hidden_size,
            bias=False,
            dtype=parameter_dtype,
        )
        self.block_inject_weight = (
            initialize_linear_module(
                backend.linear,
                self.flat_hidden_size,
                hc_count,
                bias=False,
                dtype=parameter_dtype,
            )
            if use_combine
            else None
        )

    def mix(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, Qwen3_8_FlashNextHyperConnectionResidual]:
        """Collapse HC streams to the input of an attention or MoE block.

        Args:
            hidden_states: Flattened HC streams of shape
                ``[..., hc_count * hidden_size]``.

        Returns:
            A pair containing the mixed block input of shape
            ``[..., hidden_size]`` and the residual tensors needed by
            :meth:`combine`.
        """
        if hidden_states.shape[-1] != self.flat_hidden_size:
            raise ValueError(f"Expected HC width {self.flat_hidden_size}, got {hidden_states.shape[-1]}")
        normalized = self.hc_norm(hidden_states)
        # FSDP may keep the residual stream in fp32 while materializing the
        # projection weights in bf16 for compute. Match the projection dtype at
        # the linear boundary, then combine its gates with the original
        # normalized stream so the caller's residual dtype is preserved.
        projection_input = normalized.to(dtype=self.input_mix_weight_down.weight.dtype)
        gates = F.silu(self.input_mix_weight_down(projection_input) / self.hc_count)
        read_fn = _hc_read_static if self.compile_hc else _hc_read
        mixed = read_fn(self.input_mix_weight_up(gates), normalized, self.hc_count)
        residual = Qwen3_8_FlashNextHyperConnectionResidual(hidden_states, normalized)
        return mixed, residual

    def combine(
        self,
        block_output: torch.Tensor,
        residual: Qwen3_8_FlashNextHyperConnectionResidual,
    ) -> torch.Tensor:
        """Inject one block output into every HC stream.

        Args:
            block_output: Attention or MoE output of shape
                ``[..., hidden_size]``.
            residual: Flattened pre-block streams and their normalized values,
                each shaped ``[..., hc_count * hidden_size]``.

        Returns:
            Updated flattened streams of shape
            ``[..., hc_count * hidden_size]``.
        """
        if self.block_inject_weight is None:
            raise RuntimeError("This final-mixer HyperConnection has no combine side")
        if block_output.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected block output width {self.hidden_size}, got {block_output.shape[-1]}")
        if residual.hidden_states.shape[-1] != self.flat_hidden_size:
            raise ValueError(f"Expected residual width {self.flat_hidden_size}, got {residual.hidden_states.shape[-1]}")
        projection_input = residual.normalized_states.to(dtype=self.block_inject_weight.weight.dtype)
        write_fn = _hc_write_static if self.compile_hc else _hc_write
        return write_fn(residual.hidden_states, block_output, self.block_inject_weight(projection_input), self.hc_count)

    @torch.no_grad()
    def init_weights(self, init_std: float = 0.02) -> None:
        """Initialize HC weights for training from scratch.

        Args:
            init_std: Standard deviation for all HC linear weights.
        """
        self.hc_norm.reset_parameters()
        nn.init.trunc_normal_(self.input_mix_weight_down.weight, mean=0.0, std=init_std)
        nn.init.trunc_normal_(self.input_mix_weight_up.weight, mean=0.0, std=init_std)
        if self.block_inject_weight is not None:
            nn.init.trunc_normal_(self.block_inject_weight.weight, mean=0.0, std=init_std)


def _qsa_route_extents(
    local_sequence_length: int,
    *,
    packed_cu_seqlens: torch.Tensor | None,
    cp_context: Qwen3_8_FlashNextCPContext | None,
) -> tuple[int, int]:
    """Bound the QSA route width and name the physical K/V extent for one forward.

    Valid route IDs are contiguous and a causal row can never see more than the
    longest document (packed) or the whole sequence (dense), so the indexer's
    fixed-width output can be trimmed without changing attention. Routes are
    global K/V coordinates: under CP the keys are all-gathered to the global
    length, so the mask extent follows the CP context whether or not the row is
    packed.

    Args:
        local_sequence_length: Number of query positions on this rank.
        packed_cu_seqlens: Optional packed-document boundaries ``[num_docs + 1]``.
        cp_context: Optional contiguous CP metadata.

    Returns:
        ``(max_visible_tokens, kv_length)``: the route-width bound and the number of
        physical K/V rows the FlexAttention mask must cover.
    """
    kv_length = cp_context.global_sequence_length if cp_context is not None else local_sequence_length
    if packed_cu_seqlens is not None:
        # The CP context holds a CPU copy of its own boundaries, so the longest document is
        # found without a device-to-host read in every QSA layer.
        host_boundaries = None if cp_context is None else cp_context.global_cu_seqlens_cpu
        if host_boundaries is None or packed_cu_seqlens is not cp_context.global_cu_seqlens:
            host_boundaries = packed_cu_seqlens
        max_visible_tokens = int(host_boundaries.diff().max())
    else:
        max_visible_tokens = kv_length
    return max_visible_tokens, kv_length


class Qwen3_8_FlashNextQSAAttention(Qwen3NextAttention):
    """Qwen3.8-Flash-Next gated attention with compressed-block QSA routing.

    The main query/key/value, output gate, and output projection retain the
    Qwen3-Next equations.  A separate frozen indexer returns logical token IDs,
    then the model-owned QSA dispatcher evaluates only those IDs. CUDA BF16
    training selects FlexAttention, SM90 CuTe, or Blackwell cuDNN through backend.attn; CPU and
    explicit reference backends use the PyTorch oracle. Main Q/K/V remain
    differentiable.
    """

    def __init__(self, config: Qwen3_8_FlashNextTextConfig, layer_idx: int, backend: BackendConfig) -> None:
        # QSA owns its sparse-attention dispatch. The inherited constructor is
        # reused only for projections/norms, but its generic attention factory
        # does not implement ``flex``, ``fa4`` or ``cudnn``. Give it an isolated SDPA
        # copy, then discard the unused callable and retain the real backend.
        parent_backend = replace(backend, attn="sdpa")
        super().__init__(config, layer_idx, parent_backend)
        self.backend = backend
        self.attn_module = None
        self.attn_func = None
        self.qsa_cuda_kernel = select_qsa_cuda_kernel(backend.attn)
        self._cp_mesh: DeviceMesh | None = None
        self.indexer = Qwen3_8_FlashNextQSAIndexer(config, backend)
        if backend.attn == "cudnn" and (self.indexer.compress_ratio != 4 or self.indexer.token_budget > 2048):
            raise ValueError("cuDNN QSA requires indexer_compress_ratio=4 and indexer_budget<=2048")
        self.reuse_routes_on_recompute = bool(getattr(config, "qsa_reuse_routes_on_recompute", True))

    def setup_cp_attention(self, cp_mesh: DeviceMesh) -> None:
        """Install the contiguous CP mesh used for QSA K/V exchange."""
        if self.backend.attn == "cudnn" and cp_mesh.size() > 1:
            raise ValueError("cuDNN QSA does not support context parallelism; use backend.attn='flex' for CP")
        self._cp_mesh = cp_mesh

    def forward(
        self,
        x: torch.Tensor,
        *,
        freqs_cis: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cp_context: Qwen3_8_FlashNextCPContext | None = None,
        **attn_kwargs: Unpack[_AttentionKwargs],
    ) -> torch.Tensor:
        """Select compressed blocks and run model-owned sparse GQA.

        Args:
            x: Block input of shape ``[batch, sequence, hidden_size]``.
            freqs_cis: Rotary values ``[batch, sequence, rotary_dim]`` whose
                final axis stores concatenated cosine and sine values.
            attention_mask: Optional token mask of shape ``[batch, sequence]``
                or backend-specific causal attention mask.
            cp_context: Optional contiguous CP metadata. When present, ``x``
                contains local queries while compressed/main K/V are gathered
                to global rank order.
            **attn_kwargs: Backend attention metadata. Packed layouts provide
                global document boundaries through ``cu_seqlens`` or
                ``cp_context``.

        Returns:
            Attention output with the same shape as ``x``.
        """
        if x.ndim != 3:
            raise NotImplementedError(
                "Qwen3.8-Flash-Next QSA requires rank-3 [batch, sequence, hidden] inputs, including a "
                f"batch-one packed THD row; got {tuple(x.shape)}"
            )
        if x.shape[1] == 0:
            raise ValueError("Qwen3.8-Flash-Next QSA requires a non-empty sequence")
        packed_cu_seqlens = attn_kwargs.get("cu_seqlens")
        cp_active = self._cp_mesh is not None and self._cp_mesh.size() > 1
        context_boundaries = getattr(cp_context, "global_cu_seqlens", None) if cp_context is not None else None
        if context_boundaries is not None:
            if packed_cu_seqlens is not None:
                raise ValueError(
                    "Qwen3.8-Flash-Next packed CP takes document boundaries from its CP context; "
                    "passing cu_seqlens directly is ambiguous"
                )
            packed_cu_seqlens = context_boundaries
        elif packed_cu_seqlens is not None and (cp_active or cp_context is not None):
            raise NotImplementedError(
                "Qwen3.8-Flash-Next QSA packed CP requires global document boundaries in the CP context"
            )
        if packed_cu_seqlens is not None:
            if x.shape[0] != 1:
                raise ValueError(
                    f"Qwen3.8-Flash-Next packed QSA requires a THD batch of one row, got batch={x.shape[0]}"
                )
            if not isinstance(packed_cu_seqlens, torch.Tensor):
                raise TypeError(f"cu_seqlens must be a tensor of document boundaries, got {type(packed_cu_seqlens)}")
        if cp_active and cp_context is None:
            raise RuntimeError(
                "Qwen3.8-Flash-Next QSA has an active CP mesh but did not receive model-owned batch metadata"
            )
        if cp_context is not None:
            # QSA discards the inherited dense attention module so the shared
            # parallelizer installs this model-owned mesh. The batch context is
            # the authoritative transport metadata; validate both agree.
            if self._cp_mesh is not None:
                cp_group = self._cp_mesh.get_group()
                if cp_context.size != self._cp_mesh.size() or cp_context.rank != dist.get_rank(cp_group):
                    raise RuntimeError("Qwen3.8-Flash-Next QSA CP context does not match the installed CP mesh")

        batch_size, sequence_length, _ = x.shape
        selection = self._select_routes(
            x,
            freqs_cis=freqs_cis,
            attention_mask=attention_mask,
            cp_context=cp_context,
            packed_cu_seqlens=packed_cu_seqlens,
        )
        selected_token_ids, flex_mask = selection.selected_token_ids, selection.flex_mask
        query = self.q_proj(x).view(batch_size, sequence_length, -1, self.head_dim * 2)
        key = self.k_proj(x).view(batch_size, sequence_length, -1, self.head_dim)
        value = self.v_proj(x).view(batch_size, sequence_length, -1, self.head_dim)
        query, gate = torch.chunk(query, 2, dim=-1)
        gate = gate.reshape(*x.shape[:-1], -1)
        query = self.q_norm(query)
        key = self.k_norm(key)
        query, key = apply_rotary_emb_qk(
            query,
            key,
            freqs_cis,
            format="bshd",
            rope_fusion=False,
        )
        if cp_context is not None:
            key = qwen3_8_flash_next_cp_all_gather(key, cp_context, sequence_dim=1, differentiable=True)
            value = qwen3_8_flash_next_cp_all_gather(value, cp_context, sequence_dim=1, differentiable=True)

        # Routes use global K/V coordinates for dense, packed, and CP layouts.
        # Flex/FA4 support unequal Q/KV extents; cuDNN rejects CP at setup.
        # Packed rows need no dedicated dispatcher. CPU keeps the oracle.
        attn_output = qsa_gqa_attention(
            query,
            key,
            value,
            selected_token_ids,
            cuda_kernel=self.qsa_cuda_kernel,
            softmax_scale=self.scaling,
            flex_mask=flex_mask,
        )
        attn_output = attn_output.reshape(*x.shape[:-1], -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output)

    def _select_routes(
        self,
        x: torch.Tensor,
        *,
        freqs_cis: torch.Tensor,
        attention_mask: torch.Tensor | None,
        cp_context: Qwen3_8_FlashNextCPContext | None,
        packed_cu_seqlens: torch.Tensor | None,
    ) -> QSARouteSelection:
        """Run the frozen indexer, or replay its recorded routes during checkpoint recompute.

        Args:
            x: Block input of shape ``[batch, sequence, hidden_size]``.
            freqs_cis: Rotary values ``[batch, sequence, rotary_dim]``.
            attention_mask: Optional binary right-tail mask ``[batch, sequence]``; ignored
                for packed rows.
            cp_context: Optional contiguous CP metadata.
            packed_cu_seqlens: Optional packed-document boundaries ``[num_docs + 1]``.

        Returns:
            The route IDs ``[batch, sequence, attention_width]`` and, on the CUDA flex path,
            the FlexAttention mask built from them.
        """
        replay = qsa_route_replay.current() if self.reuse_routes_on_recompute else None
        if replay is not None and replay[1] == "replay":
            cached = replay[0].take()
            if cached is not None:
                return cached

        with qsa_route_selection_region():
            selected_token_ids = self.indexer(
                x,
                freqs_cis=freqs_cis,
                attention_mask=None if packed_cu_seqlens is not None else attention_mask,
                cp_context=cp_context,
                cu_seqlens=packed_cu_seqlens,
            )
            max_visible_tokens, kv_length = _qsa_route_extents(
                x.shape[1], packed_cu_seqlens=packed_cu_seqlens, cp_context=cp_context
            )
            attention_width = min(max_visible_tokens, selected_token_ids.shape[-1])
            selected_token_ids = selected_token_ids[..., :attention_width]
            flex_mask = None
            if x.is_cuda and self.backend.attn == "flex":
                flex_mask = build_flex_qsa_mask(selected_token_ids, kv_length=kv_length, device=x.device)
        selection = QSARouteSelection(selected_token_ids=selected_token_ids, flex_mask=flex_mask)
        if replay is not None and replay[1] == "record":
            replay[0].record(selection)
        return selection

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        """Initialize attention and indexer weights.

        Args:
            buffer_device: Device retained for the common attention initializer contract.
            init_std: Projection initialization standard deviation.
        """
        super().init_weights(buffer_device, init_std=init_std)
        self.indexer.init_weights(init_std=init_std)


class Qwen3_8_FlashNextDecoderLayer(nn.Module):
    """One Qwen3.8-Flash-Next decoder layer with two learned HyperConnections.

    Args:
        layer_idx: Zero-based decoder index.
        config: Qwen3.8-Flash-Next text configuration.
        moe_config: Native MoE configuration.
        backend: Attention, linear, and expert backend configuration.
        ple: Optional Engram-derived PLE module. The checkpoint installs it
            only on decoder index 1.

    Tensor layout:
        The first layer accepts token embeddings ``[batch, sequence, hidden]``
        and expands them to flattened HC state
        ``[batch, sequence, hc_count * hidden]``. Every layer returns that
        flattened HC layout.
    """

    def __init__(
        self,
        layer_idx: int,
        config: Qwen3_8_FlashNextTextConfig,
        moe_config: MoEConfig,
        backend: BackendConfig,
        *,
        ple: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        layer_types = getattr(config, "layer_types", None)
        if layer_types is None:
            block_types = getattr(config, "layers_block_type")
            layer_types = ["full_attention" if value == "attention" else value for value in block_types]
        self.layer_type = str(layer_types[layer_idx])
        self.hidden_size = int(getattr(config, "hidden_size"))
        self.hc_count = int(getattr(config, "hc_count"))
        self.ple = ple
        # PLE's owner-sharded lookup uses mutable distributed collectives.
        # PyTorch's selective TorchDispatch checkpoint context cannot safely
        # cache those side effects, so the MoE parallelizer leaves only this
        # decoder block eager while checkpointing every other Qwen3.8-Flash-Next block.
        self._nemo_disable_activation_checkpointing = ple is not None
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3_8_FlashNextGatedDeltaNet(config, layer_idx)
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3_8_FlashNextQSAAttention(config, layer_idx, backend)
        else:
            raise ValueError(f"Unsupported Qwen3.8-Flash-Next layer type {self.layer_type!r}")

        self.mlp = MoE(moe_config, backend)
        dtype = get_dtype(getattr(config, "torch_dtype", None), torch.bfloat16)
        hc_kwargs = {
            "hidden_size": self.hidden_size,
            "hc_count": self.hc_count,
            "lowrank_size": int(getattr(config, "hc_lowrank")),
            "rms_norm_eps": float(getattr(config, "rms_norm_eps")),
            "backend": backend,
            "dtype": dtype,
        }
        self.attn_hyper_connection = Qwen3_8_FlashNextHyperConnection(**hc_kwargs)
        self.mlp_hyper_connection = Qwen3_8_FlashNextHyperConnection(**hc_kwargs)

    def nemo_checkpoint_context_fn(
        self,
        context_fn: Callable[[], tuple[AbstractContextManager, AbstractContextManager]] | None,
    ) -> Callable[[], tuple[AbstractContextManager, AbstractContextManager]] | None:
        """Extend the activation-checkpoint contexts of this block with QSA route replay.

        The MoE parallelizer calls this model-owned hook when it wraps the block in a
        checkpoint wrapper. QSA layers record the frozen indexer's routes during the
        checkpoint forward and replay them during recompute; GatedDeltaNet layers, or a
        config that disables reuse, return the incoming contexts unchanged.

        Args:
            context_fn: The parallelizer's ``torch.utils.checkpoint`` context factory, or
                ``None``.

        Returns:
            The (possibly wrapped) context factory.
        """
        self_attn = getattr(self, "self_attn", None)
        if self_attn is None or not getattr(self_attn, "reuse_routes_on_recompute", False):
            return context_fn
        return qsa_route_replay.checkpoint_context_fn(context_fn)

    def _expand_initial_streams(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Expand a one-stream decoder input into the persistent HC layout.

        Args:
            hidden_states: Tensor of shape ``[batch, sequence, hidden_size]``
                or ``[batch, sequence, hc_count * hidden_size]``.

        Returns:
            Tensor of shape
            ``[batch, sequence, hc_count * hidden_size]``.
        """
        if hidden_states.shape[-1] == self.hidden_size * self.hc_count:
            return hidden_states
        if hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                "Qwen3.8-Flash-Next decoder input must contain one stream or all HC streams; "
                f"got width {hidden_states.shape[-1]}"
            )
        return torch.cat([hidden_states] * self.hc_count, dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        input_ids: torch.Tensor | None = None,
        freqs_cis: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cp_context: Qwen3_8_FlashNextCPContext | None = None,
        **attn_kwargs: Unpack[_AttentionKwargs],
    ) -> torch.Tensor:
        """Run PLE, attention/GDN, and top-10 MoE updates.

        Args:
            hidden_states: One-stream input ``[batch, sequence, hidden]`` on
                the first layer, otherwise flattened HC streams
                ``[batch, sequence, hc_count * hidden]``.
            input_ids: Raw tokenizer IDs of shape ``[batch, sequence]`` used by
                the PLE hash path; required when this layer holds a PLE module.
            freqs_cis: Composed rotary values ``[batch, sequence, rotary_dim]``
                whose final axis stores concatenated cosine and sine values.
            attention_mask: Optional token mask of shape ``[batch, sequence]``
                or backend-specific causal attention mask.
            padding_mask: Optional ``[batch, sequence]`` mask where ``True``
                marks padding for MoE dispatch.
            position_ids: Optional positions of shape ``[batch, sequence]`` or
                ``[axes, batch, sequence]``.
            cp_context: Optional contiguous CP metadata. Tensor-bearing fields
                contain replicated global raw IDs/padding of shape ``[batch,
                global_sequence]`` and identify this rank's local interval.
            **attn_kwargs: Attention backend metadata.

        Returns:
            Flattened HC streams of shape
            ``[batch, sequence, hc_count * hidden]``.
        """
        if attention_mask is not None and padding_mask is None and attention_mask.ndim <= 2:
            padding_mask = attention_mask.bool().logical_not()

        hidden_states = self._expand_initial_streams(hidden_states)
        if self.ple is not None:
            if input_ids is None:
                raise ValueError("input_ids are required because Qwen3.8-Flash-Next PLE hashes raw token IDs")
            sequence_ids = self._ple_sequence_ids(input_ids, cp_context, attn_kwargs.get("cu_seqlens"))
            hidden_states = hidden_states + self.ple(
                hidden_states, input_ids, cp_context=cp_context, sequence_ids=sequence_ids
            )

        attn_input, attn_residual = self.attn_hyper_connection.mix(hidden_states)
        if self.layer_type == "linear_attention":
            packed_cu_seqlens = attn_kwargs.get("cu_seqlens")
            packed_cu_seqlens_cpu = None
            if packed_cu_seqlens is None and cp_context is not None:
                packed_cu_seqlens = getattr(cp_context, "global_cu_seqlens", None)
                packed_cu_seqlens_cpu = cp_context.global_cu_seqlens_cpu
            if isinstance(packed_cu_seqlens, torch.Tensor):
                packed_cu_seqlens = packed_cu_seqlens.to(torch.long)
            attn_output = self.linear_attn(
                hidden_states=attn_input,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cu_seqlens=packed_cu_seqlens,
                cu_seqlens_cpu=packed_cu_seqlens_cpu,
            )
        else:
            qsa_mask = attention_mask
            if qsa_mask is None and padding_mask is not None:
                qsa_mask = padding_mask.logical_not()
            attn_output = self.self_attn(
                x=attn_input,
                attention_mask=qsa_mask,
                freqs_cis=freqs_cis,
                cp_context=cp_context,
                **attn_kwargs,
            )
        hidden_states = self.attn_hyper_connection.combine(attn_output, attn_residual)

        mlp_input, mlp_residual = self.mlp_hyper_connection.mix(hidden_states)
        mlp_module = unwrap_checkpoint_wrapper(self.mlp)
        if not isinstance(mlp_module, MoE):
            raise TypeError(f"Qwen3.8-Flash-Next requires an MoE block, got {type(mlp_module).__name__}")
        mlp_output = self.mlp(mlp_input, padding_mask)
        return self.mlp_hyper_connection.combine(mlp_output, mlp_residual)

    @staticmethod
    def _ple_sequence_ids(
        input_ids: torch.Tensor,
        cp_context: Qwen3_8_FlashNextCPContext | None,
        cu_seqlens: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Return packed segment IDs for PLE, or ``None`` for an unpacked batch.

        Args:
            input_ids: Local raw IDs of shape ``[batch, sequence]``.
            cp_context: Optional contiguous CP metadata. Its ``global_cu_seqlens``
                bound the full, unsharded packed row.
            cu_seqlens: Non-CP boundaries ``[segments + 1]`` of the local packed row,
                built from the batch's ``_packed_seq_ids``, if any.

        Returns:
            Segment IDs ``[1, sequence]``, or ``[1, global_sequence]`` under CP: one per
            packed sample, then one each for the pack's tail padding and the CP padding,
            if present.
        """
        boundaries = cu_seqlens if cp_context is None else cp_context.global_cu_seqlens
        if boundaries is None:
            return None
        if input_ids.shape[0] != 1:
            raise ValueError("Packed Qwen3.8-Flash-Next PLE expects one physical row per micro-batch")
        total_tokens = input_ids.shape[1] if cp_context is None else cp_context.global_input_ids.shape[1]
        positions = torch.arange(total_tokens, device=input_ids.device)
        boundaries = boundaries.to(device=input_ids.device, dtype=torch.long)
        return torch.searchsorted(boundaries[1:], positions, right=True).unsqueeze(0)

    @torch.no_grad()
    def init_weights(self, buffer_device: torch.device, init_std: float = 0.02) -> None:
        """Initialize this decoder layer for training from scratch.

        Args:
            buffer_device: Device used by attention/MoE initializers.
            init_std: Standard deviation for dense projection weights.
        """
        if self.layer_type == "full_attention":
            self.self_attn.init_weights(buffer_device, init_std=init_std)
        else:
            self.linear_attn.dt_bias.fill_(1.0)
            self.linear_attn.A_log.uniform_(0, 16).log_()
            # Match HF's PreTrainedModel._init_weights for this nn.Conv1d (normal), not torch's default
            nn.init.normal_(self.linear_attn.conv1d.weight, mean=0.0, std=init_std)
            for linear in (
                self.linear_attn.in_proj_qkv,
                self.linear_attn.in_proj_z,
                self.linear_attn.in_proj_b,
                self.linear_attn.in_proj_a,
                self.linear_attn.out_proj,
            ):
                nn.init.trunc_normal_(linear.weight, mean=0.0, std=init_std)
            if hasattr(self.linear_attn.norm, "reset_parameters"):
                self.linear_attn.norm.reset_parameters()
            else:
                self.linear_attn.norm.weight.zero_()
        self.attn_hyper_connection.init_weights(init_std=init_std)
        self.mlp_hyper_connection.init_weights(init_std=init_std)
        self.mlp.init_weights(buffer_device)
