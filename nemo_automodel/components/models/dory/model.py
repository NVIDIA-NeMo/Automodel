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

"""Dory latent-recurrent nGPT language model with fused kernels and looped-training support.

Dory (e.g. ``nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16``) is a normalized-GPT (nGPT) decoder whose
72 physical blocks each hold a single mixer (attention or SwiGLU MLP) with a SLERP residual update.
Blocks ``[0, n_input)`` run once, ``[n_input, n_input + n_recurrent)`` run ``n_recurrent_loops`` times
with shared weights, and the remaining blocks run once on the final recurrent state.

The forward pass reproduces the reference training implementation's numerics: activations stay in the
model dtype, every L2 normalization / SLERP / SUV scaling is computed in fp32 from model-dtype inputs
(Triton kernels, forward and backward), and the scale products the reference evaluates on (bf16)
parameters (``sqk``, ``s_gate``, ``logit_scale``) are evaluated in the parameter dtype. Sliding-window
attention sees ``sliding_window + 1`` keys: the release was trained with Megatron-LM, which passes
``window_size=(sliding_window, 0)`` to Transformer Engine attention. ``torch.nn.Linear`` projections that
share an input run as one GEMM over the concatenated weights (Transformer Engine linears run one GEMM each).
Packed (THD) sequences and FP8 use Transformer Engine (``backend.attn="te"``, ``backend.te_fp8``).

Parameter names match the Hugging Face checkpoint, so it loads without a state-dict adapter.

Training-only options are constructor arguments (``NeMoAutoModelForCausalLM.from_pretrained`` forwards them):
``loop_schedule`` (per-step loop count, :class:`LoopSchedule`), ``truncation_depth`` (backpropagate through the
last loops only), ``checkpoint_group_size`` / ``checkpoint_free_layers`` (grouped activation checkpointing),
``cache_full_attention`` (retain packed attention results during checkpoint replay) and
``fsdp_root_layers`` (blocks kept in the root FSDP unit, see ``parallelization.py``). The model keeps no per-step
state: it is a :class:`~nemo_automodel.components.training.loop_schedule.LoopScheduled`, whose trainer draws each
step's loop count and passes it to the forward as ``num_loops``, and a
:class:`~nemo_automodel.components.optim.hypersphere.UnitHypersphereWeights`, whose optimizers project the nGPT weights
back onto the unit hypersphere after every step.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, TypedDict, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Shard
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from typing_extensions import NotRequired, Unpack

from nemo_automodel.components.distributed.activation_checkpointing import (
    CheckpointInputOffload,
    unwrap_checkpoint_wrapper,
)
from nemo_automodel.components.models.common import BackendConfig, initialize_linear_module
from nemo_automodel.components.models.common.hf_checkpointing_mixin import HFCheckpointingMixin
from nemo_automodel.components.models.common.lm_head import LMHead
from nemo_automodel.components.models.common.tie_word_embeddings import (
    TieSupport,
    reject_unsupported_tie_word_embeddings,
)
from nemo_automodel.components.models.common.utils import wait_for_collective
from nemo_automodel.components.models.dory import ngpt_kernels
from nemo_automodel.components.models.dory._fixed_output_layout import _OutputGroup
from nemo_automodel.components.models.dory.attention_replay import AttentionReplay
from nemo_automodel.components.models.dory.config import DoryConfig
from nemo_automodel.components.models.dory.fixed_output import DoryFixedOutputStep
from nemo_automodel.components.models.dory.head_exchange_cp import Halo, exchange_heads, exchange_tokens
from nemo_automodel.components.models.dory.parallelization import PARALLELIZER
from nemo_automodel.components.optim.hypersphere import UnitHypersphereWeights, normalize_hypersphere_weight_
from nemo_automodel.components.training.loop_schedule import LoopScheduled
from nemo_automodel.shared.import_utils import UnavailableMeta, safe_import_from, safe_import_te

if TYPE_CHECKING:
    from transformer_engine.common.recipe import Recipe
    from transformer_engine.pytorch.attention import DotProductAttention as TEDotProductAttention

# Transformer Engine is optional: without it, ``backend.attn="te"`` and FP8 raise when used, and everything else runs
# on PyTorch.
HAVE_TE, _ = safe_import_te()
_TE_MISSING = "Transformer Engine is required for backend.attn='te' and backend.te_fp8 in Dory."
if HAVE_TE:
    _, FP8GlobalStateManager = safe_import_from("transformer_engine.pytorch.quantization", "FP8GlobalStateManager")
    _, te_autocast = safe_import_from("transformer_engine.pytorch.quantization", "autocast")
    _, DotProductAttention = safe_import_from("transformer_engine.pytorch.attention", "DotProductAttention")
    _, te_apply_rotary_pos_emb = safe_import_from("transformer_engine.pytorch.attention.rope", "apply_rotary_pos_emb")
else:
    FP8GlobalStateManager, te_autocast, DotProductAttention, te_apply_rotary_pos_emb = (
        UnavailableMeta(name, (), {"_msg": _TE_MISSING})
        for name in ("FP8GlobalStateManager", "autocast", "DotProductAttention", "apply_rotary_pos_emb")
    )

__all__ = [
    "DoryForCausalLM",
    "LoopSchedule",
    "justnorm",
    "slerp_with_alpha",
]

NGPT_EPS = 1e-6

# Per attention kind, the fp32 RoPE tables ``(cos, sin, inv_freq, angles)`` of :meth:`DoryRotaryEmbedding.forward`.
RopeTables: TypeAlias = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class PackedSequenceKwargs(TypedDict, total=False):
    """Packed-sequence (THD) metadata that :meth:`DoryForCausalLM.forward` passes to every attention block.

    Attributes:
        attention_replay: Optional per-group full-attention cache indexed by physical layer.
        qkv_format: ``"thd"`` for packed input.
        cu_seqlens: int32 ``[documents + 1]`` cumulative document lengths (on the tokens' device).
        cu_seqlens_padded: int32 ``[documents + 1]`` cumulative padded document lengths.
        max_seqlen: Longest (padded) document length.
        cp_halo: Overlap plan for sliding attention at document cuts.
    """

    attention_replay: dict[int, AttentionReplay]
    qkv_format: str
    cu_seqlens: torch.Tensor
    cu_seqlens_padded: torch.Tensor
    max_seqlen: int
    cp_halo: Halo


class _DoryFusedOutput(TypedDict):
    loss: None
    logits: None
    hidden_states: tuple[torch.Tensor, ...] | None
    past_key_values: None
    fixed_output_prefix: NotRequired[torch.Tensor]


class _BlockInputs(PackedSequenceKwargs, total=False):
    """Attention inputs shared by every block of a forward (see :meth:`DoryAttention.forward`)."""

    attention_mask: torch.Tensor | None
    past_key_values: Cache | None
    positions: torch.Tensor


class BlockKwargs(_BlockInputs, total=False):
    """Keyword arguments of :meth:`DoryBlock.forward` besides the RoPE tables and the FP8 recipe."""

    cache_layer_idx: int


class SegmentKwargs(_BlockInputs, total=False):
    """Keyword arguments :meth:`DoryBackbone._run_segment` passes to every block (besides its KV-cache slot)."""

    fp8_recipe: Recipe | None


def parse_layer_ids(spec: str | int | Sequence[int | str]) -> list[int]:
    """Parse layer ids given as ``"16-55"``, ``"0,2,4-7"``, an int or a list of ints / such strings.

    Args:
        spec: An int, a comma-separated string of ids and inclusive ``lo-hi`` ranges, or a list / tuple of ints and
            such strings.

    Returns:
        The sorted, de-duplicated layer ids.

    Raises:
        ValueError: If a part is not an integer or a ``lo-hi`` range.
    """
    if isinstance(spec, int):
        return [spec]
    if isinstance(spec, str):
        spec = [part for part in spec.replace(" ", "").split(",") if part]
    ids = set()
    for part in spec:
        if isinstance(part, str) and "-" in part:
            lo, hi = part.split("-")
            ids.update(range(int(lo), int(hi) + 1))
        else:
            ids.add(int(part))
    return sorted(ids)


@dataclass(frozen=True)
class LoopSchedule:
    """Per-step recurrent loop count for mixed-depth training of a looped LM.

    Every step draws one loop count ``k`` uniformly from ``1..max_loops``, identical on all ranks, and a rotating
    contiguous group of ``n_one`` data-parallel ranks runs a single loop instead.

    ``sampler="hash"`` draws from the MD5 hash of the step (independent of ``seed`` and of the PyTorch version),
    keeps at least one single-loop rank when ``one_loop_rank_fraction > 0`` and starts the group at
    ``step % dp_size``. ``sampler="torch"`` seeds a ``torch.Generator`` with ``seed + step`` and starts the group at
    ``step * n_one % dp_size``.
    """

    max_loops: int = 4
    one_loop_rank_fraction: float = 0.0
    sampler: str = "torch"
    seed: int = 1234

    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If ``max_loops < 1``, ``one_loop_rank_fraction`` is outside ``[0, 1]`` or ``sampler`` is not
                ``"torch"`` / ``"hash"``.
        """
        if self.max_loops < 1:
            raise ValueError(f"loop_schedule.max_loops must be >= 1, got {self.max_loops}")
        if not 0.0 <= self.one_loop_rank_fraction <= 1.0:
            raise ValueError(
                f"loop_schedule.one_loop_rank_fraction must be in [0, 1], got {self.one_loop_rank_fraction}"
            )
        if self.sampler not in ("torch", "hash"):
            raise ValueError(f"loop_schedule.sampler must be torch or hash, got {self.sampler}")

    def num_one_loop_ranks(self, dp_size: int) -> int:
        """Number of data-parallel ranks that run a single loop at every step.

        Args:
            dp_size: Data-parallel world size.

        Returns:
            ``round(one_loop_rank_fraction * dp_size)``, at least 1 for the hash sampler when the fraction is
            positive and ``dp_size > 1``.
        """
        n_one = round(self.one_loop_rank_fraction * dp_size)
        if self.sampler == "hash" and self.one_loop_rank_fraction > 0 and dp_size > 1:
            n_one = max(1, n_one)
        return n_one

    def __call__(self, step: int, dp_rank: int = 0, dp_size: int = 1) -> int:
        """Loop count of ``dp_rank`` at training step ``step``.

        Args:
            step: Training step; the draw is a deterministic function of it (and of ``seed`` for ``"torch"``).
            dp_rank: This rank's index in the data-parallel group.
            dp_size: Data-parallel world size.

        Returns:
            The step's shared draw in ``[1, max_loops]``, or 1 if ``dp_rank`` is in this step's single-loop group.
        """
        hashed = self.sampler == "hash"
        if hashed:
            val = int(hashlib.md5(str(step).encode()).hexdigest()[:8], 16) / 0x100000000
            k, cumulative = self.max_loops, 0.0
            for loops in range(1, self.max_loops + 1):
                cumulative += 1.0 / self.max_loops
                if val < cumulative:
                    k = loops
                    break
        else:
            g = torch.Generator().manual_seed(self.seed + step)
            k = int(torch.randint(1, self.max_loops + 1, (1,), generator=g))
        n_one = self.num_one_loop_ranks(dp_size)
        if n_one and dp_size > 1:
            start = (step if hashed else step * n_one) % dp_size
            if (dp_rank - start) % dp_size < n_one:
                k = 1
        return k


# ---------------------------------------------------------------------------------------------------
# nGPT primitives (fp32 math, input-dtype outputs; matches the reference Triton kernels)
# ---------------------------------------------------------------------------------------------------


def justnorm(x: torch.Tensor) -> torch.Tensor:
    """L2-normalize the last dimension in fp32 and cast back to the input dtype.

    Args:
        x: Tensor ``[..., d]`` (e.g. ``[batch, sequence, hidden]`` or packed ``[tokens, hidden]``); a plain local
            tensor whose last dimension is complete on this rank (see :func:`_tensor_parallel_l2norm` otherwise).

    Returns:
        New tensor with the shape and dtype of ``x``, ``x / sqrt(sum(x^2) + 1e-6)`` over the last dimension.
    """
    return ngpt_kernels.l2norm(x, NGPT_EPS)


def slerp_with_alpha(a: torch.Tensor, b: torch.Tensor, alpha: torch.Tensor, alpha_scale: float) -> torch.Tensor:
    """nGPT residual update ``norm(norm(a) + |alpha * scale| * (norm(b) - norm(a)))``.

    Args:
        a: Residual stream ``[batch, sequence, hidden]`` or packed ``[tokens, hidden]`` (any leading dimensions);
            the hidden dimension is replicated across tensor-parallel ranks.
        b: Mixer output with the shape of ``a`` (cast to ``a``'s dtype).
        alpha: Learned per-channel step ``[hidden]`` (fp32 math), broadcast over the leading dimensions.
        alpha_scale: Fixed factor of ``alpha``.

    Returns:
        New unit-norm tensor with the shape and dtype of ``a``.
    """
    return ngpt_kernels.slerp_l2norm(a, b, alpha, alpha_scale, NGPT_EPS)


def _apply_output_gate_eager(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Sigmoid output gate ``x * sigmoid(gate)`` with the sigmoid in fp32.

    Args:
        x: Attention output of shape ``[..., q_size]`` (any leading dimensions; ``q_size`` local under TP).
        gate: Scaled gate logits with the shape of ``x``.

    Returns:
        Tensor with the shape and dtype of ``x``.
    """
    return (x * torch.sigmoid(gate.float())).to(x.dtype)


_apply_output_gate_compiled = torch.compile(_apply_output_gate_eager)


def _apply_output_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """:func:`_apply_output_gate_eager`, compiled on CUDA.

    Args:
        x: Attention output ``[..., q_size]`` (``q_size`` local under tensor parallelism).
        gate: Scaled gate logits with the shape of ``x``.

    Returns:
        ``x * sigmoid(gate)`` (sigmoid in fp32) with the shape and dtype of ``x``.
    """
    # The reference fuses this with torch.compile; Inductor's sigmoid differs from eager in
    # the last bit on rare elements, so compile it the same way on GPU.
    if x.is_cuda:
        return _apply_output_gate_compiled(x, gate)
    return _apply_output_gate_eager(x, gate)


@torch.compiler.disable
def _te_linears(x: torch.Tensor, *linears: nn.Module) -> tuple[torch.Tensor, ...]:
    """Transformer Engine (FP8) projections of ``x``; opaque to torch.compile (TE modules are not traceable).

    Args:
        x: Input activation ``[..., in_features]``, e.g. ``[batch, sequence, hidden]`` or packed ``[tokens, hidden]``.
        *linears: Linear modules sharing the input ``x``.

    Returns:
        One output ``[..., out_features]`` per module, in order.
    """
    return tuple(linear(x) for linear in linears)


def _fusable(*linears: nn.Module, tensor_parallel: bool = False) -> bool:
    """Whether projections can run as one GEMM over their concatenated (local) weights.

    Only plain, bias-free ``torch.nn.Linear`` modules qualify, without backward hooks, and without forward hooks other
    than the tensor-parallel ones of Dory's own plan (the fused path reproduces them). Anything else runs its own
    module forward instead, so its hooks fire: e.g. LoRA/DoRA adapters (which subclass ``nn.Linear``), user hooks, and
    Transformer Engine linears (``backend.linear="te"``), which run one GEMM per module.

    Args:
        *linears: The projection modules that would share one GEMM.
        tensor_parallel: Whether Dory's tensor-parallel plan is applied (its forward hooks are then expected).

    Returns:
        ``True`` if the concatenated-weight GEMM is equivalent to calling each module.
    """
    for m in linears:
        # Exact class: subclasses (e.g. LoRA) override forward, so their output is not F.linear of the weight.
        if type(m) is not nn.Linear or m.bias is not None:
            return False
        forward_hooked = bool(m._forward_hooks or m._forward_pre_hooks)
        backward_hooked = bool(m._backward_hooks or m._backward_pre_hooks)
        if backward_hooked or (forward_hooked and not tensor_parallel):
            return False
    return True


def _project(linear: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``linear(x)``; Transformer Engine linears run outside torch.compile (their forward is not traceable and
    guards on per-module attributes, which would recompile every block).

    Args:
        linear: A projection module (``nn.Linear`` or a subclass, e.g. LoRA, possibly with tensor-parallel hooks;
            or a Transformer Engine linear).
        x: Input ``[..., in_features]``: replicated for column-parallel modules, this rank's input shard for
            row-parallel ones.

    Returns:
        Plain tensor ``[..., out_features]``: this rank's output columns for column-parallel modules, the all-reduced
        full output for row-parallel ones.
    """
    if isinstance(linear, nn.Linear):
        return wait_for_collective(linear(x))
    return _te_linears(x, linear)[0]


def _fp8_enabled() -> bool:
    """Whether a Transformer Engine FP8 autocast is active (Automodel ``backend.te_fp8``).

    Returns:
        ``True`` inside an enabled TE FP8 autocast; always ``False`` without Transformer Engine.
    """
    return HAVE_TE and FP8GlobalStateManager.is_fp8_enabled()


def _fp8_recipe() -> Recipe | None:
    """The active Transformer Engine FP8 recipe.

    Returns:
        The recipe of the enclosing TE FP8 autocast, or ``None`` outside one.
    """
    if not _fp8_enabled():
        return None
    return FP8GlobalStateManager.get_fp8_recipe()


def _make_linear(backend: BackendConfig | None, in_features: int, out_features: int) -> nn.Module:
    """Create a bias-free projection.

    Args:
        backend: Kernel selection; ``backend.linear`` other than ``"torch"`` selects that implementation.
        in_features: Input size.
        out_features: Output size.

    Returns:
        A linear module with weight ``[out_features, in_features]`` in the default dtype.
    """
    if backend is not None and backend.linear != "torch":
        return initialize_linear_module(
            backend.linear, in_features, out_features, bias=False, dtype=torch.get_default_dtype()
        )
    return nn.Linear(in_features, out_features, bias=False)


def _drop_cu_seqlens_padding(cu_seqlens: torch.Tensor) -> torch.Tensor:
    """Flatten collated cumulative sequence lengths and drop their ``-1000`` padding entries.

    Args:
        cu_seqlens: int32 cumulative lengths ``[documents + 1]``, or ``[1, padded_documents + 1]`` as collated, padded
            with ``-1000``.

    Returns:
        New contiguous int32 tensor ``[documents + 1]``.
    """
    flat = cu_seqlens.reshape(-1)
    return flat[flat != -1000].contiguous()


def _local(tensor: torch.Tensor) -> torch.Tensor:
    """The rank-local shard of a tensor-parallel DTensor parameter; plain tensors are returned unchanged.

    Args:
        tensor: A plain tensor or a ``DTensor`` (e.g. ``Shard(0)`` per-channel scales or projection weights).

    Returns:
        The local shard (``to_local()``, sharing storage, gradients flow back to the DTensor): for ``Shard(0)`` over
        ``tp`` ranks, ``[n / tp, ...]`` of a global ``[n, ...]``; or ``tensor`` itself.
    """
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class _TensorParallelGroupContext(Protocol):
    """Autograd context of :class:`_CopyToTensorParallelRegion` and :class:`_AllReduceSum`: the reduction group."""

    group: dist.ProcessGroup


class _CopyToTensorParallelRegion(torch.autograd.Function):
    """Identity in forward; all-reduce of the gradient over the tensor-parallel group in backward.

    Marks a replicated activation entering column-parallel projections: each rank's gradient covers its own
    output columns only, so the input gradient is their sum.
    """

    @staticmethod
    def forward(ctx: _TensorParallelGroupContext, x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        """Return a view of ``x``; its gradient is all-reduced over ``group``.

        Args:
            ctx: Autograd context; records ``group``.
            x: Activation of any shape, replicated over ``group``.
            group: Tensor-parallel process group.

        Returns:
            A view of ``x`` (same shape, dtype and storage).
        """
        ctx.group = group
        return x.view_as(x)

    @staticmethod
    def backward(ctx: _TensorParallelGroupContext, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Sum the per-rank input gradients.

        Args:
            ctx: Autograd context holding the tensor-parallel group.
            grad: This rank's gradient of the output, shape of ``x`` (covering its own output columns only).

        Returns:
            ``(summed, None)``: a new contiguous tensor with the sum of ``grad`` over the group (``grad`` itself is not
            modified), and no gradient for ``group``.
        """
        grad = grad.contiguous().clone()
        dist.all_reduce(grad, group=ctx.group)
        return grad, None


class _AllReduceSum(torch.autograd.Function):
    """Sum over the tensor-parallel group in forward, and of the gradient in backward.

    For a partial sum whose total feeds every rank's local shard: each rank's gradient of the total covers its own
    shard only, so the gradient of every partial sum is their sum.
    """

    @staticmethod
    def forward(ctx: _TensorParallelGroupContext, x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        """Return the sum of ``x`` over ``group``, as a new tensor.

        Args:
            ctx: Autograd context; records ``group``.
            x: This rank's partial sum, any shape (e.g. fp32 ``[..., 1]`` sums of squares); not modified.
            group: Tensor-parallel process group.

        Returns:
            New contiguous tensor with the shape and dtype of ``x`` holding the sum over ``group``.
        """
        ctx.group = group
        x = x.contiguous().clone()
        dist.all_reduce(x, group=group)
        return x

    @staticmethod
    def backward(ctx: _TensorParallelGroupContext, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Sum the gradient of the total over the group.

        Args:
            ctx: Autograd context holding the tensor-parallel group.
            grad: This rank's gradient of the total, shape of ``x``.

        Returns:
            ``(summed, None)``: a new contiguous tensor with the sum of ``grad`` over the group, and no gradient for
            ``group``.
        """
        grad = grad.contiguous().clone()
        dist.all_reduce(grad, group=ctx.group)
        return grad, None


@torch.compiler.disable
def _copy_to_tensor_parallel_region(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """Mark the replicated activation ``x`` (any shape) as the input of column-parallel projections over ``group``.

    Args:
        x: Activation replicated on every rank of ``group``, e.g. ``[batch, sequence, hidden]`` or ``[tokens, hidden]``.
        group: Tensor-parallel process group.

    Returns:
        ``x`` unchanged in forward; in backward its gradient is summed over ``group``.
    """
    return _CopyToTensorParallelRegion.apply(x, group)


@torch.compiler.disable
def _tensor_parallel_l2norm(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """:func:`justnorm` of a last dimension sharded across the tensor-parallel group (fp32 math, input dtype output).

    The sum of squares is all-reduced in forward and its gradient in backward. Same formula as the single-GPU
    kernel; only the order of the reduction differs.

    Args:
        x: This rank's shard ``[..., local_dim]`` of a tensor whose last dimension is split across ``group``.
        group: Tensor-parallel process group.

    Returns:
        The local shard of the normalized tensor, with the shape and dtype of ``x``.
    """
    xf = x.float()
    sq = _AllReduceSum.apply(xf.square().sum(-1, keepdim=True), group)
    return (xf * (1.0 / torch.sqrt(sq + NGPT_EPS))).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the two halves of the last dimension (non-interleaved RoPE).

    Args:
        x: Tensor ``[..., head_dim]`` with an even ``head_dim``.

    Returns:
        New tensor ``cat(-x2, x1)`` (``x1`` / ``x2`` the first / second halves) with the shape and dtype of ``x``.
    """
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Non-interleaved RoPE in fp32 (TE fused-RoPE numerics).

    Args:
        x: Queries or keys ``[batch, sequence, heads, head_dim]``, or packed ``[tokens, heads, head_dim]``.
        cos: fp32 table ``[batch, sequence, 1, head_dim]`` (or ``[tokens, 1, head_dim]``), broadcast over heads.
        sin: Same shape as ``cos``.

    Returns:
        Rotated tensor with the shape and dtype of ``x``.
    """
    xf = x.float()
    return (xf * cos + _rotate_half(xf) * sin).to(x.dtype)


# ---------------------------------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------------------------------


class DoryAttention(nn.Module):
    """GQA attention with RoPE, nGPT q/k normalization, sigmoid output gate and fnGPT output norm."""

    def __init__(
        self,
        config: DoryConfig,
        layer_idx: int,
        backend: BackendConfig | None = None,
        *,
        fuse_packed_rotary_norm: bool = False,
    ) -> None:
        """Create the projections and nGPT scales of one attention block (full head counts; see the TP plan).

        Args:
            config: The model configuration.
            layer_idx: Physical block index; selects sliding-window or full attention from ``config.layer_types``.
            backend: Kernel selection (``backend.attn``, ``backend.linear``); ``None`` uses SDPA and torch linears.
            fuse_packed_rotary_norm: Enable fused rotary and normalization for eligible packed training inputs.
        """
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        h = config.hidden_size
        self.q_proj = _make_linear(backend, h, self.q_size)
        self.k_proj = _make_linear(backend, h, self.kv_size)
        self.v_proj = _make_linear(backend, h, self.kv_size)
        self.g_proj = _make_linear(backend, h, self.q_size)
        self.o_proj = _make_linear(backend, self.q_size, h)
        std = config.initializer_range
        self.sqk = nn.Parameter(torch.full((self.q_size,), std))
        self.s_gate = nn.Parameter(torch.full((self.q_size,), std))
        self.sqk_factor = self.head_dim**0.5 / std
        g0 = config.attention_output_gate_logit_scale_init
        if g0 is None:
            g0 = config.hidden_size**0.5
        self.s_gate_factor = g0**0.5 / std
        self.softmax_scale = 1.0 / math.sqrt(self.head_dim)
        # Training convention: Dory was trained with Megatron-LM, which passes window_size=(sliding_window, 0) to
        # Transformer Engine attention, so a query sees itself and the `sliding_window` previous keys
        # (sliding_window + 1 keys). Transformers, vLLM and llama.cpp use `sliding_window` keys instead, which differs
        # from training on positions >= sliding_window.
        self.window = config.sliding_window if self.layer_type == "sliding_attention" else None
        self.attn_impl = backend.attn if backend is not None else "sdpa"
        self.fuse_packed_rotary_norm = fuse_packed_rotary_norm
        # Set by the parallelizer: the tensor-parallel group (the head counts above then become per-rank) and the
        # context-parallel size (TE attention then exchanges K/V across the context-parallel group).
        self.tp_group: dist.ProcessGroup | None = None
        self.cp_size = 1
        self.head_exchange_group: dist.ProcessGroup | None = None
        self.te_attn = None
        if self.attn_impl == "te":
            self.te_attn = self._make_te_attention()

    def _make_te_attention(self, partitions: int = 1) -> TEDotProductAttention:
        """Match the head counts of the tensors consumed by local TE attention."""
        return DotProductAttention(
            num_attention_heads=self.num_heads // partitions,
            kv_channels=self.head_dim,
            num_gqa_groups=self.num_kv_heads // partitions,
            attn_mask_type="causal",
            softmax_scale=self.softmax_scale,
            attention_dropout=0.0,
        )

    def ngpt_weights(self) -> list[tuple[torch.Tensor, int]]:
        """The projection weights kept on the unit hypersphere.

        Returns:
            ``(weight, axis)`` pairs of the parameter objects themselves (plain tensors or DTensors, not copies):
            ``q_proj`` / ``k_proj`` / ``v_proj`` / ``g_proj`` ``[out, hidden]`` normalized per row (axis 1, over the
            hidden input), and ``o_proj`` ``[hidden, q_size]`` normalized per column (axis 0, over the hidden output).
        """
        rows = [(p.weight, 1) for p in (self.q_proj, self.k_proj, self.v_proj, self.g_proj)]
        return rows + [(self.o_proj.weight, 0)]

    def _can_fuse_packed_rotary_norm(
        self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, scale: torch.Tensor
    ) -> bool:
        """Check the qualified local Hopper BF16 attention layout and rotary tables."""
        if (
            not self.training
            or (self.cp_size != 1 and self.head_exchange_group is None)
            or self.tp_group is not None
            or torch.compiler.is_compiling()
            or not ngpt_kernels.HAVE_TRITON
            or torch.version.cuda is None
            or not q.is_cuda
            or q.dtype != torch.bfloat16
            or k.dtype != torch.bfloat16
            or q.ndim != 3
            or q.shape[0] == 0
            or q.shape[1:] != (16, 256)
            or k.shape != (q.shape[0], 4, 256)
            or q.stride(-1) != 1
            or k.stride(-1) != 1
        ):
            return False
        if (
            scale.shape != q.shape[1:]
            or scale.dtype not in (torch.bfloat16, torch.float32)
            or not scale.is_contiguous()
            or cos.shape != (q.shape[0], 1, q.shape[-1])
            or sin.shape != cos.shape
            or any(
                table.dtype != torch.float32 or not table.is_contiguous() or table.requires_grad for table in (cos, sin)
            )
            or any(t.device != q.device for t in (k, cos, sin, scale))
        ):
            return False
        recipe = _fp8_recipe()
        return torch.cuda.get_device_capability(q.device) == (9, 0) and (
            recipe is None or not (recipe.fp8_dpa or recipe.fp8_mha)
        )

    # Opaque to torch.compile: Inductor's own half-rotation kernels measured ~4x slower than TE's on H100.
    @torch.compiler.disable
    def _te_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        inv_freq: torch.Tensor,
        is_thd: bool,
        kwargs: PackedSequenceKwargs,
        token_freqs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate queries and keys with Transformer Engine's fused RoPE.

        Args:
            q: Queries ``[batch, sequence, heads, head_dim]`` (BSHD), or packed ``[tokens, heads, head_dim]`` (THD);
                ``heads`` is local under tensor parallelism, ``tokens`` this rank's shard under context parallelism.
            k: Keys with ``kv_heads`` instead of ``heads``, same layout as ``q``.
            inv_freq: fp32 inverse frequencies ``[head_dim / 2]``.
            is_thd: Whether ``q``/``k`` are packed (THD).
            kwargs: Attention kwargs; for THD without ``token_freqs``, ``cu_seqlens`` (or ``cu_seqlens_padded``) and
                optionally ``max_seqlen``.
            token_freqs: Optional per-token angle table ``[tokens, 1, head_dim]`` (THD only); positions restart at 0
                for every packed document.

        Returns:
            ``(q, k)`` rotated, with their input shapes and dtypes.
        """
        if is_thd and token_freqs is not None:
            # Packed THD: TE's THD kernel launches a (max_seqlen x num_sequences) grid, so its cost grows with the
            # number of documents times the longest one (25% of an H100 step at 131k tokens / ~100s of documents).
            # Same kernel, linear grid: treat the packed tokens as one "sbhd" sequence with a per-token angle row
            # (position-in-document * inv_freq, the very values the THD path reads) -> bit-identical output.
            freqs = token_freqs.reshape(token_freqs.shape[0], 1, 1, -1)
            q = te_apply_rotary_pos_emb(q.unsqueeze(1), freqs, tensor_format="sbhd", fused=True).squeeze(1)
            k = te_apply_rotary_pos_emb(k.unsqueeze(1), freqs, tensor_format="sbhd", fused=True).squeeze(1)
            return q, k
        if is_thd:
            cu_seqlens = kwargs.get("cu_seqlens_padded")
            if cu_seqlens is None:
                cu_seqlens = kwargs["cu_seqlens"]
            # max_seqlen (= max padded length, an int resolved once per forward) avoids a host sync per layer;
            # extra table rows are never read, so the rotation is unchanged.
            max_len = kwargs.get("max_seqlen")
            if max_len is None:
                max_len = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
        else:
            cu_seqlens, max_len = None, q.shape[1]
        freqs = torch.arange(max_len, device=q.device, dtype=torch.float32)[:, None] * inv_freq.float()
        freqs = torch.cat((freqs, freqs), dim=-1)[:, None, None, :]
        fmt = "thd" if is_thd else "bshd"
        q = te_apply_rotary_pos_emb(q, freqs, tensor_format=fmt, fused=True, cu_seqlens=cu_seqlens)
        k = te_apply_rotary_pos_emb(k, freqs, tensor_format=fmt, fused=True, cu_seqlens=cu_seqlens)
        return q, k

    @torch.compiler.disable
    def _core_attention_te(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_thd: bool, kwargs: PackedSequenceKwargs
    ) -> torch.Tensor:
        """Apply packed full-attention replay, using the input and output layouts of :meth:`_call_te`."""
        cache = kwargs.get("attention_replay")
        if cache is not None and self.layer_idx in cache:
            return cache[self.layer_idx](q, k, v, lambda: self._call_te(q, k, v, is_thd, kwargs))
        return self._call_te(q, k, v, is_thd, kwargs)

    def _call_te(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_thd: bool, kwargs: PackedSequenceKwargs
    ) -> torch.Tensor:
        """Causal (optionally sliding-window) attention with Transformer Engine.

        Args:
            q: Queries ``[batch, sequence, heads, head_dim]`` (BSHD) or ``[tokens, heads, head_dim]`` (THD); ``heads``
                is local under tensor parallelism, and under context parallelism ``tokens`` is this rank's shard.
            k: Keys with ``kv_heads`` instead of ``heads``, same layout as ``q``.
            v: Values, same shape as ``k``.
            is_thd: Whether the input is packed (THD).
            kwargs: For THD, ``cu_seqlens`` and optionally ``cu_seqlens_padded`` / ``max_seqlen``.

        Returns:
            Output ``[batch, sequence, heads * head_dim]`` or ``[tokens, heads * head_dim]``.
        """
        # window_size=(sliding_window, 0) for SWA layers, (-1, 0) otherwise.
        window_size = (-1, 0) if self.window is None else (self.window, 0)
        if is_thd:
            cu_seqlens = kwargs["cu_seqlens"]
            cu_padded = kwargs.get("cu_seqlens_padded")
            max_seqlen = kwargs.get("max_seqlen")
            if max_seqlen is None:
                max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
            out = self.te_attn(
                q,
                k,
                v,
                qkv_format="thd",
                attn_mask_type="padding_causal",
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_kv=cu_seqlens,
                cu_seqlens_q_padded=cu_padded,
                cu_seqlens_kv_padded=cu_padded,
                max_seqlen_q=max_seqlen,
                max_seqlen_kv=max_seqlen,
                window_size=window_size,
            )
        else:
            out = self.te_attn(q, k, v, qkv_format="bshd", attn_mask_type="causal", window_size=window_size)
        return out.reshape(*q.shape[:-2], -1)

    def _core_attention_sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: torch.Tensor | None,
        q_positions: torch.Tensor,
        k_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Masked PyTorch SDPA attention (left padding, KV cache, sliding window).

        Args:
            q: Queries ``[batch, sequence, heads, head_dim]``.
            k: Keys ``[batch, keys, kv_heads, head_dim]`` (``keys`` includes cached positions).
            v: Values, same shape as ``k``.
            attention_mask: Optional boolean ``[batch, keys]`` marking valid keys.
            q_positions: Query positions ``[batch, sequence]``.
            k_positions: Key positions ``[batch, keys]``.

        Returns:
            Output ``[batch, sequence, heads, head_dim]``.
        """
        # The explicit boolean mask handles padding, causality and windows.
        allowed = k_positions[:, None, :] <= q_positions[:, :, None]
        if self.window is not None:
            allowed = allowed & (k_positions[:, None, :] >= q_positions[:, :, None] - self.window)
        if attention_mask is not None:
            allowed = allowed & attention_mask[:, None, :].bool()
        groups = self.num_heads // self.num_kv_heads
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.repeat_interleave(groups, dim=2).transpose(1, 2),
            v.repeat_interleave(groups, dim=2).transpose(1, 2),
            attn_mask=allowed[:, None],
            scale=self.softmax_scale,
        )
        return out.transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        cache_layer_idx: int | None = None,
        positions: torch.Tensor | None = None,
        **kwargs: Unpack[PackedSequenceKwargs],
    ) -> torch.Tensor:
        """Gated nGPT attention.

        Args:
            hidden_states: ``[batch, sequence, hidden]``, or ``[tokens, hidden]`` for packed (THD) input; replicated
                across tensor-parallel ranks (which then hold ``num_heads / tp_size`` query heads each), and under
                context parallelism ``tokens`` is this rank's shard.
            position_embeddings: ``(cos, sin, inv_freq, angles)`` from :class:`DoryRotaryEmbedding` for this
                layer's attention kind.
            attention_mask: Boolean ``[batch, total_sequence]`` marking valid keys (left padding / cache); ``None``
                for unpadded or packed input.
            past_key_values: KV cache; this layer's slot is ``cache_layer_idx`` (one slot per recurrent loop).
            cache_layer_idx: Cache slot of this layer execution.
            positions: Token positions ``[batch, sequence]`` for the masked PyTorch attention path.
            **kwargs: ``qkv_format="thd"`` with ``cu_seqlens`` / ``max_seqlen`` for packed input.

        Returns:
            Attention output with the shape and dtype of ``hidden_states``: ``o_proj`` of the gated attention output,
            which is unit-normalized over all heads (the projection itself is not normalized). Under tensor
            parallelism the output is replicated after the ``o_proj`` all-reduce.
        """
        is_thd = kwargs.get("qkv_format") == "thd"
        if self.cp_size > 1 and not is_thd:
            raise ValueError(
                "Dory context parallelism supports packed (THD) sequences only: enable sequence packing "
                "(packed_sequence.packed_sequence_size > 0) with backend.attn='te'."
            )
        lead = hidden_states.shape[:-1]
        # One GEMM over [q; gate; k; v], the reference's fused QKV projection shape (bit-identical results;
        # separate GEMMs make cuBLAS pick different kernels). Parameters keep the HF checkpoint layout.
        # Under tensor parallelism each rank holds a contiguous block of heads (rows of the column-parallel q/g/k/v and
        # of the per-channel scales) and runs the same fused GEMM on its local shards; the input gradient is summed
        # over the ranks as the column-parallel modules' own hooks would.
        projections = (self.q_proj, self.g_proj, self.k_proj, self.v_proj)
        if _fp8_enabled():
            # FP8 (TE autocast): one TE linear per projection (FP8 GEMMs); not bit-exact with the reference.
            q, gate, k, v = _te_linears(hidden_states, *projections)
        elif not _fusable(*projections, tensor_parallel=self.tp_group is not None):
            # Transformer Engine linears, adapted or hooked projections (e.g. LoRA) run their own forward.
            q, gate, k, v = (_project(p, hidden_states) for p in projections)
        else:
            x = hidden_states
            if self.tp_group is not None:
                x = _copy_to_tensor_parallel_region(x, self.tp_group)
            weights = (self.q_proj.weight, self.g_proj.weight, self.k_proj.weight, self.v_proj.weight)
            qgkv = F.linear(x, torch.cat([_local(w) for w in weights]))
            q, gate, k, v = qgkv.split([self.q_size, self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.reshape(*lead, self.num_heads, self.head_dim)
        k = k.reshape(*lead, self.num_kv_heads, self.head_dim)
        v = v.reshape(*lead, self.num_kv_heads, self.head_dim)

        use_te = self.te_attn is not None and past_key_values is None and (is_thd or attention_mask is None)
        cos, sin = position_embeddings[:2]
        sqk = (_local(self.sqk) * self.sqk_factor).view(self.num_heads, self.head_dim)
        if (
            self.fuse_packed_rotary_norm
            and use_te
            and is_thd
            and self._can_fuse_packed_rotary_norm(q, k, cos, sin, sqk)
        ):
            from nemo_automodel.components.models.dory.packed_rotary_norm import packed_rotary_norm

            q = packed_rotary_norm(q, cos, sin, sqk, NGPT_EPS)
            k = packed_rotary_norm(k, cos, sin, None, NGPT_EPS)
        else:
            if use_te:
                # TE fused RoPE, as in the reference implementation (positions restart per packed sequence).
                q, k = self._te_rope(q, k, position_embeddings[2], is_thd, kwargs, position_embeddings[3])
            else:
                q = _apply_rope(q, cos, sin)
                k = _apply_rope(k, cos, sin)
            # nGPT q/k normalization after RoPE: q -> (sqk * f)^2 * norm(q), k -> norm(k).
            q = ngpt_kernels.scaled_l2norm(q, sqk, NGPT_EPS)
            k = justnorm(k)

        if past_key_values is not None:
            k, v = past_key_values.update(k.transpose(1, 2), v.transpose(1, 2), cache_layer_idx)
            k, v = k.transpose(1, 2), v.transpose(1, 2)

        # TE handles packed THD and unpadded BSHD; left-padded BSHD (TE assumes right padding) and
        # KV-cached decoding use SDPA with an explicit mask.
        if self.head_exchange_group is not None:
            if self.window is None:
                q, k, v = exchange_heads(self.head_exchange_group, q, k, v)
                attended = self._core_attention_te(q, k, v, True, kwargs)
                out = exchange_tokens(self.head_exchange_group, attended.view_as(q))
            else:
                halo = kwargs["cp_halo"]
                local: PackedSequenceKwargs = {
                    "cu_seqlens": halo.offsets,
                    "max_seqlen": halo.longest,
                }
                out = halo.trim(self._core_attention_te(*halo.expand(q, k, v), True, local))
        elif use_te:
            out = self._core_attention_te(q, k, v, is_thd, kwargs)
        else:
            if is_thd:
                raise ValueError("Packed THD attention requires backend.attn='te'.")
            q_pos = positions
            k_pos = (
                positions
                if past_key_values is None
                else torch.arange(k.shape[1], device=k.device)[None].expand(k.shape[0], -1)
            )
            if past_key_values is not None:
                q_pos = torch.arange(k.shape[1] - q.shape[1], k.shape[1], device=q.device)[None].expand(q.shape[0], -1)
            out = self._core_attention_sdpa(q, k, v, attention_mask, q_pos, k_pos)
        out = out.reshape(*lead, self.q_size)

        # Output gate (the reference evaluates the logit scaling in the parameter/activation dtype).
        # On GPU one fused kernel (bit-identical to the unfused ops, incl. the compiled gate) applies the scaled
        # gate and the nGPT norm.
        s_gate = (_local(self.s_gate) * self.s_gate_factor).square().to(gate.dtype)
        if self.tp_group is None:
            out = ngpt_kernels.gated_l2norm(out, gate, s_gate, NGPT_EPS)
        else:
            # The norm spans all heads: reduce the sum of squares across the tensor-parallel ranks. Same rounding
            # points as gated_l2norm's unfused form.
            out = _tensor_parallel_l2norm(_apply_output_gate(out, (gate * s_gate).to(gate.dtype)), self.tp_group)
        # Row-parallel under tensor parallelism: the output is all-reduced by the o_proj TP hooks.
        return _project(self.o_proj, out)


class DoryMLP(nn.Module):
    """SwiGLU MLP with nGPT ``suv`` scaling and fnGPT normalization of the activation."""

    def __init__(self, config: DoryConfig, backend: BackendConfig | None = None) -> None:
        """Create the projections and ``suv`` scales (full intermediate size; see the TP plan).

        Args:
            config: The model configuration.
            backend: Kernel selection (``backend.linear``); ``None`` uses torch linears.
        """
        super().__init__()
        h, f = config.hidden_size, config.intermediate_size
        self.gate_proj = _make_linear(backend, h, f)
        self.up_proj = _make_linear(backend, h, f)
        self.down_proj = _make_linear(backend, f, h)
        self.suv_gate = nn.Parameter(torch.ones(f))
        self.suv_up = nn.Parameter(torch.ones(f))
        self.suv_factor = h**0.5
        # Set by the parallelizer: the tensor-parallel group over which the intermediate dimension is sharded.
        self.tp_group: dist.ProcessGroup | None = None

    def ngpt_weights(self) -> list[tuple[torch.Tensor, int]]:
        """The projection weights kept on the unit hypersphere.

        Returns:
            ``(weight, axis)`` pairs of the parameter objects themselves (plain tensors or DTensors, not copies):
            ``gate_proj`` / ``up_proj`` ``[intermediate, hidden]`` normalized per row (axis 1, over the hidden input),
            and ``down_proj`` ``[hidden, intermediate]`` normalized per column (axis 0, over the hidden output).
        """
        return [(self.gate_proj.weight, 1), (self.up_proj.weight, 1), (self.down_proj.weight, 0)]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """nGPT SwiGLU MLP.

        Args:
            hidden_states: ``[batch, sequence, hidden]``, or packed ``[tokens, hidden]``; replicated across
                tensor-parallel ranks.

        Returns:
            Output with the shape of ``hidden_states``. Under tensor parallelism, the intermediate dimension is
            sharded and the output is replicated after the ``down_proj`` all-reduce.
        """
        sg = _local(self.suv_gate).float() * self.suv_factor
        su = _local(self.suv_up).float() * self.suv_factor
        if _fp8_enabled():
            # FP8 (TE autocast): the projections run as TE linears; not bit-exact with the reference by construction.
            gate, up = _te_linears(hidden_states, self.gate_proj, self.up_proj)
            m = ngpt_kernels.scaled_swiglu_split(gate, up, sg, su)
        elif not _fusable(self.gate_proj, self.up_proj, tensor_parallel=self.tp_group is not None):
            # Transformer Engine linears, adapted or hooked projections (e.g. LoRA) run their own forward.
            gate, up = _project(self.gate_proj, hidden_states), _project(self.up_proj, hidden_states)
            m = ngpt_kernels.scaled_swiglu_split(gate, up, sg, su)
        else:
            x = hidden_states
            if self.tp_group is not None:
                x = _copy_to_tensor_parallel_region(x, self.tp_group)
            # One GEMM over [gate; up] (the reference's fused projection shape), as in DoryAttention; under tensor
            # parallelism over this rank's rows of both.
            gu = F.linear(x, torch.cat([_local(self.gate_proj.weight), _local(self.up_proj.weight)]))
            # nGPT suv scaling + SiLU gating in one fused kernel, bit-identical to the eager fp32/bf16 expression.
            m = ngpt_kernels.scaled_swiglu(gu, sg, su)
        # fnGPT normalizes the whole intermediate activation; under tensor parallelism it is sharded across ranks.
        m = justnorm(m) if self.tp_group is None else _tensor_parallel_l2norm(m, self.tp_group)
        # Row-parallel under tensor parallelism: the output is all-reduced by the down_proj TP hooks.
        return _project(self.down_proj, m)


class DoryBlock(nn.Module):
    """One physical block: a single mixer followed by the nGPT SLERP residual update."""

    def __init__(
        self,
        config: DoryConfig,
        layer_idx: int,
        backend: BackendConfig | None = None,
        *,
        fuse_packed_rotary_norm: bool = False,
    ) -> None:
        """Create the block's mixer (from ``config.layer_types[layer_idx]``) and its SLERP step ``alpha``.

        Args:
            config: The model configuration.
            layer_idx: Physical block index.
            backend: Kernel selection, passed to the mixer.
            fuse_packed_rotary_norm: Forwarded to attention blocks.
        """
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type: str = config.layer_types[layer_idx]
        self.is_attention = self.layer_type != "mlp"
        self.alpha_scale = config.ngpt_alpha_init / config.initializer_range
        std = config.initializer_range
        self.mixer: DoryAttention | DoryMLP
        if self.is_attention:
            self.mixer = DoryAttention(config, layer_idx, backend, fuse_packed_rotary_norm=fuse_packed_rotary_norm)
            self.attn_alpha = nn.Parameter(torch.full((config.hidden_size,), std))
        else:
            self.mixer = DoryMLP(config, backend)
            self.mlp_alpha = nn.Parameter(torch.full((config.hidden_size,), std))

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        fp8_recipe: Recipe | None = None,
        **kwargs: Unpack[BlockKwargs],
    ) -> torch.Tensor:
        """Mixer followed by the nGPT SLERP residual update.

        Args:
            hidden_states: Unit-norm hidden states ``[batch, sequence, hidden]``, or packed ``[tokens, hidden]``.
            position_embeddings: RoPE tables for attention blocks (see :meth:`DoryRotaryEmbedding.forward`);
                ``None`` for MLP blocks.
            fp8_recipe: The forward's Transformer Engine FP8 recipe, re-entered by activation-checkpoint replays.
            **kwargs: Attention arguments (see :meth:`DoryAttention.forward`).

        Returns:
            Unit-norm hidden states with the shape and dtype of ``hidden_states``.
        """
        if fp8_recipe is not None and not _fp8_enabled():
            # Activation-checkpoint recomputation: replay with the forward's FP8 recipe so the replay matches.
            with te_autocast(enabled=True, recipe=fp8_recipe):
                return self._forward_impl(hidden_states, position_embeddings=position_embeddings, **kwargs)
        return self._forward_impl(hidden_states, position_embeddings=position_embeddings, **kwargs)

    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[BlockKwargs],
    ) -> torch.Tensor:
        """:meth:`forward` without the FP8 recipe handling.

        Args:
            hidden_states: Unit-norm hidden states ``[batch, sequence, hidden]``, or packed ``[tokens, hidden]``.
            position_embeddings: RoPE tables for attention blocks; ``None`` for MLP blocks.
            **kwargs: Attention arguments (see :meth:`DoryAttention.forward`); MLP blocks ignore them.

        Returns:
            Unit-norm hidden states with the shape and dtype of ``hidden_states``.
        """
        if self.is_attention:
            out = self.mixer(hidden_states, position_embeddings=position_embeddings, **kwargs)
            return slerp_with_alpha(hidden_states, out, self.attn_alpha, self.alpha_scale)
        out = self.mixer(hidden_states)
        return slerp_with_alpha(hidden_states, out, self.mlp_alpha, self.alpha_scale)


class DoryRotaryEmbedding(nn.Module):
    """Per-layer-type RoPE tables (fp32). Frequencies are computed on the activations' device, as in the reference."""

    def __init__(self, config: DoryConfig) -> None:
        """Record ``head_dim`` and the RoPE base of every attention kind used by ``config.layer_types``.

        Args:
            config: The model configuration.
        """
        super().__init__()
        self.head_dim = config.head_dim
        self.thetas = {
            kind: float(params["rope_theta"])
            for kind, params in config.rope_parameters.items()
            if kind in set(config.layer_types)
        }

    def compute_inv_freq(self, theta: float, device: torch.device) -> torch.Tensor:
        """Return the inverse frequencies of RoPE base ``theta``.

        Args:
            theta: RoPE base.
            device: Device to compute on (the activations' device, as in the reference).

        Returns:
            fp32 tensor ``[head_dim / 2]`` with ``theta^(-2i / head_dim)``.
        """
        return 1.0 / (theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim))

    @torch.no_grad()
    def forward(
        self, positions: torch.Tensor
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """RoPE tables per attention kind (``"sliding_attention"`` / ``"full_attention"``).

        Args:
            positions: Token positions, shape ``[batch, sequence]`` (padded) or ``[tokens]`` (packed, restarting at
                0 for every document).

        Returns:
            Per kind, a tuple ``(cos, sin, inv_freq, angles)``: ``cos`` and ``sin`` of shape ``positions.shape +
            [1, head_dim]`` (broadcast over heads) for the PyTorch path; ``inv_freq`` of shape ``[head_dim / 2]`` and
            the per-token angle table ``angles`` (same shape as ``cos``) for the Transformer Engine kernels.
        """
        out = {}
        for kind, theta in self.thetas.items():
            inv_freq = self.compute_inv_freq(theta, positions.device)
            freqs = positions.float()[..., None] * inv_freq
            emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(-2)  # broadcast over heads
            # (cos, sin) for the SDPA path, inv_freq and the per-token angle table ``emb`` for the TE kernels.
            out[kind] = (emb.cos(), emb.sin(), inv_freq, emb)
        return out


class DoryBackbone(nn.Module):
    """Embeddings and the input / recurrent / output blocks (see :class:`DoryForCausalLM` for the options)."""

    def __init__(
        self,
        config: DoryConfig,
        backend: BackendConfig | None = None,
        *,
        truncation_depth: int | None = None,
        checkpoint_group_size: int = 0,
        checkpoint_free_layers: int = 0,
        cache_full_attention: bool = False,
        fuse_packed_rotary_norm: bool = False,
    ) -> None:
        """Create the embedding, the blocks and the RoPE module.

        Args:
            config: The model configuration.
            backend: Kernel selection, passed to every block.
            truncation_depth: See :class:`DoryForCausalLM`.
            checkpoint_group_size: See :class:`DoryForCausalLM`.
            checkpoint_free_layers: See :class:`DoryForCausalLM`.
            cache_full_attention: See :class:`DoryForCausalLM`.
            fuse_packed_rotary_norm: See :class:`DoryForCausalLM`.
        """
        super().__init__()
        self.config = config
        self.truncation_depth = truncation_depth
        self.checkpoint_group_size = checkpoint_group_size
        self.checkpoint_free_layers = checkpoint_free_layers
        self.cache_full_attention = cache_full_attention
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                DoryBlock(config, i, backend, fuse_packed_rotary_norm=fuse_packed_rotary_norm)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.rotary_emb = DoryRotaryEmbedding(config)

    def _run_segment(
        self,
        layers: list[DoryBlock],
        h: torch.Tensor,
        rope: dict[str, RopeTables],
        cache_offset: int,
        all_hidden: list[torch.Tensor] | None,
        *,
        checkpoint_inputs: CheckpointInputOffload | None = None,
        **kw: Unpack[SegmentKwargs],
    ) -> torch.Tensor:
        """Run consecutive blocks of one segment (input / one recurrent loop / output).

        With ``checkpoint_group_size = k > 0`` (training), every ``k`` consecutive blocks are one activation
        checkpoint, so only 1/k of the block inputs stay resident. Full-attention outputs and backward
        state are retained separately when ``cache_full_attention`` is enabled for packed inputs. Blocks with
        ``layer_idx >= num_hidden_layers - checkpoint_free_layers`` are never checkpointed.

        Args:
            layers: The segment's consecutive :class:`DoryBlock` modules, in execution order.
            h: Unit-norm segment input, tensor of shape ``[batch, sequence, hidden]``, or packed ``[tokens, hidden]``.
                Under CP, tokens are this rank's local shard; hidden is replicated across TP ranks.
            rope: Mapping from attention kind (``"sliding_attention"`` / ``"full_attention"``) to the fp32 tensors
                ``(cos, sin, inv_freq, angles)`` of :meth:`DoryRotaryEmbedding.forward`: ``cos`` / ``sin`` /
                ``angles`` of shape ``positions.shape + [1, head_dim]``, ``inv_freq`` of shape ``[head_dim / 2]``.
                Read only.
            cache_offset: Added to each block's ``layer_idx`` to select its KV-cache slot (``loop * num_hidden_layers``
                for recurrent loop ``loop``, 0 otherwise).
            all_hidden: Optional list of tensors with the shape of ``h``; appended to in place with block outputs
                (ungrouped) or checkpoint-group outputs (grouped training). ``None`` records nothing.
            checkpoint_inputs: Optional pinned storage budget shared by this forward.
            **kw: Forwarded to every block (``attention_mask``, ``past_key_values``, ``positions``, ``fp8_recipe`` and
                the packed-attention kwargs).

        Returns:
            Unit-norm output of the last block, with the shape and dtype of ``h``.
        """
        k = self.checkpoint_group_size
        if k <= 0 or not (self.training and torch.is_grad_enabled()):
            for layer in layers:
                h = self._run(layer, h, rope, cache_offset, **kw)
                if all_hidden is not None:
                    all_hidden.append(h)
            return h
        from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

        def run_group(
            x: torch.Tensor, group: list[DoryBlock], replay: dict[int, AttentionReplay] | None = None
        ) -> torch.Tensor:
            """Run one checkpoint group (re-run in backward when checkpointed).

            Args:
                x: Unit-norm group input with the layout of ``h`` (``[batch, sequence, hidden]`` or packed ``[tokens,
                    hidden]``).
                group: Consecutive :class:`DoryBlock` modules of the segment. ``rope``, ``cache_offset`` and ``kw``
                    come from the enclosing call.
                replay: Optional cache specific to this invocation of the group.

            Returns:
                Unit-norm output of the group's last block, with the shape and dtype of ``x``.
            """
            group_kw: SegmentKwargs = kw if not replay else {**kw, "attention_replay": replay}
            for layer in group:
                x = self._run(layer, x, rope, cache_offset, **group_kw)
            return x

        recipe = kw.get("fp8_recipe")
        delayed = recipe is not None and recipe.delayed()
        if delayed:
            available, get_te_contexts = safe_import_from(
                "transformer_engine.pytorch.distributed", "get_activation_recompute_contexts"
            )
            if not available:
                raise ImportError("Dory grouped delayed FP8 requires Transformer Engine activation-recompute contexts")
            fp8_group = FP8GlobalStateManager.get_fp8_group()

            def replay_contexts() -> tuple[AbstractContextManager, AbstractContextManager]:
                forward, recompute = get_te_contexts()

                @contextmanager
                def replay() -> Iterator[None]:
                    # The original forward already advanced amax. Restore its saved scales for the replay,
                    # then leave the live history untouched when the replay autocast exits.
                    with (
                        recompute,
                        te_autocast(enabled=False, recipe=recipe, amax_reduction_group=fp8_group),
                        te_autocast(enabled=True, recipe=recipe, amax_reduction_group=fp8_group),
                    ):
                        yield

                return forward, replay()

        first_free = len(self.layers) - self.checkpoint_free_layers
        for start in range(0, len(layers), k):
            group = layers[start : start + k]
            if all(layer.layer_idx >= first_free for layer in group):
                h = run_group(h, group)
            else:
                storage = checkpoint_inputs.save(h) if checkpoint_inputs is not None else nullcontext()
                with storage:
                    # Each recurrent visit needs independent state, even for the same physical layers.
                    attention_replay = None
                    if self.cache_full_attention and kw.get("qkv_format") == "thd":
                        attention_replay = {
                            layer.layer_idx: AttentionReplay()
                            for layer in group
                            if layer.layer_type == "full_attention"
                        }
                    if delayed:
                        # TE's saved weight layout depends on whether the input needs a gradient. A
                        # temporary leaf keeps the layout stable in replay for a frozen input while
                        # preserving the same checkpoint schedule on every rank.
                        boundary = h if h.requires_grad else h.detach().requires_grad_()
                        # TE restores its live metadata at the end of every replayed module.
                        with set_checkpoint_early_stop(False):
                            h = checkpoint(
                                run_group,
                                boundary,
                                group,
                                attention_replay,
                                use_reentrant=False,
                                context_fn=replay_contexts,
                            )
                    else:
                        h = checkpoint(run_group, h, group, attention_replay, use_reentrant=False)
            if all_hidden is not None:
                # Grouped training mode records the group outputs only (they are the checkpoint inputs, so no extra
                # memory); the last entry is still the final hidden state (all fused-CE training needs).
                all_hidden.append(h)
        return h

    def _run(
        self,
        layer: DoryBlock,
        h: torch.Tensor,
        rope: dict[str, RopeTables],
        cache_offset: int,
        **kw: Unpack[SegmentKwargs],
    ) -> torch.Tensor:
        """Run one block, passing the RoPE tables of its attention kind and its KV-cache slot.

        Args:
            layer: The block.
            h: Unit-norm input ``[batch, sequence, hidden]`` or packed ``[tokens, hidden]`` (CP-local tokens,
                hidden replicated across TP ranks).
            rope: Per-attention-kind RoPE tensors (see :meth:`_run_segment`).
            cache_offset: Added to ``layer.layer_idx`` to select the KV-cache slot.
            **kw: Forwarded to the block.

        Returns:
            Unit-norm output with the shape and dtype of ``h``.
        """
        return layer(
            h,
            position_embeddings=rope[layer.layer_type] if layer.is_attention else None,
            cache_layer_idx=layer.layer_idx + cache_offset,
            **kw,
        )

    def _run_output_group(self, hidden: torch.Tensor, positions: torch.Tensor, group: _OutputGroup) -> torch.Tensor:
        """Run the output blocks on complete documents, returning their final ``[rows, hidden]`` states."""
        rope = self.rotary_emb(positions)
        first = self.config.n_input_layers + self.config.n_recurrent_layers
        for block in self.layers[first:]:
            hidden = self._run(
                block,
                hidden,
                rope,
                0,
                qkv_format="thd",
                positions=positions,
                cu_seqlens=group.offsets,
                max_seqlen=group.longest,
            )
        return hidden

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        positions: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        num_loops: int | None = None,
        output_hidden_states: bool = False,
        *,
        prefix_only: bool = False,
        checkpoint_inputs: CheckpointInputOffload | None = None,
        **kwargs: Unpack[PackedSequenceKwargs],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
        """Input block, ``num_loops`` recurrent loops and output block.

        Args:
            inputs_embeds: Unit-norm input embeddings ``[batch, sequence, hidden]``, or packed ``[tokens, hidden]``
                (under context parallelism, this rank's shard of the tokens).
            positions: Token positions ``[batch, sequence]``, or ``[tokens]`` restarting at 0 for every packed
                document.
            attention_mask: Optional boolean ``[batch, total_sequence]`` marking valid keys (left padding, cache).
            past_key_values: Optional KV cache with one slot per (recurrent loop, layer).
            num_loops: Recurrent loops; ``None`` uses ``config.n_recurrent_loops``.
            output_hidden_states: Whether to return block outputs.
            prefix_only: Return the recurrent boundary before the output blocks.
            checkpoint_inputs: Optional pinned storage budget shared by checkpoint groups.
            **kwargs: Packed-attention arguments (``qkv_format="thd"``, ``cu_seqlens``, ...).

        Returns:
            ``(hidden, all_hidden)``: the final unit-norm hidden states with the shape of ``inputs_embeds`` and, if
            requested, a tuple of block (or checkpoint-group) outputs of that shape, else ``None``. Under tensor
            parallelism the hidden dimension stays replicated.

        Raises:
            ValueError: If ``checkpoint_group_size`` is set in training while the trainer's activation checkpointing
                also wraps modules of this backbone.
        """
        if (
            self.checkpoint_group_size
            and self.training
            and any(unwrap_checkpoint_wrapper(m) is not m for m in self.modules())
        ):
            raise ValueError(
                "checkpoint_group_size replaces per-block activation checkpointing: disable the trainer's "
                "activation checkpointing"
            )
        c = self.config
        n_in, n_rec = c.n_input_layers, c.n_recurrent_layers
        num_loops = c.n_recurrent_loops if num_loops is None else num_loops
        rope = self.rotary_emb(positions)
        # Blocks re-enter this FP8 recipe when activation checkpointing replays them in backward (outside autocast).
        kw: SegmentKwargs = {
            **kwargs,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "positions": positions,
            "fp8_recipe": _fp8_recipe(),
        }
        all_hidden = [] if output_hidden_states else None

        # DoryBlocks, possibly inside the trainer's checkpoint wrappers (which forward attribute access).
        blocks = cast(list[DoryBlock], list(self.layers))
        h = self._run_segment(
            blocks[:n_in], inputs_embeds, rope, 0, all_hidden, checkpoint_inputs=checkpoint_inputs, **kw
        )

        # Latent recurrence: input_copy initial state, residual input transform, replace output
        # transform, with nGPT boundary normalization.
        input_h = h
        state = input_h
        truncation = self.truncation_depth if self.training else None
        grad_start = 0 if truncation is None or truncation >= num_loops else num_loops - truncation
        for loop_idx in range(num_loops):
            with torch.set_grad_enabled(torch.is_grad_enabled() and loop_idx >= grad_start):
                h = justnorm(state + input_h)
                # Independent per-loop KV cache slots: loop i of layer j uses slot i * num_layers + j.
                recurrent = blocks[n_in : n_in + n_rec]
                # Truncated (no-grad) loops record no hidden states: training asks for them only for the final one,
                # and keeping every block output of an un-checkpointed loop would cost one activation per block.
                loop_hidden = all_hidden if loop_idx >= grad_start else None
                h = self._run_segment(
                    recurrent,
                    h,
                    rope,
                    loop_idx * c.num_hidden_layers,
                    loop_hidden,
                    checkpoint_inputs=checkpoint_inputs,
                    **kw,
                )
                state = justnorm(h)

        if prefix_only:
            return state, None
        h = self._run_segment(
            blocks[n_in + n_rec :], state, rope, 0, all_hidden, checkpoint_inputs=checkpoint_inputs, **kw
        )
        return h, (tuple(all_hidden) if all_hidden is not None else None)


class DoryLMHead(nn.Linear):
    """Output projection with nGPT per-vocab logit scale ``logit_scale / initializer_range``.

    With ``logits_dtype`` set, the GEMM accumulates in FP32 (:meth:`LMHead.linear`), the scale is applied in FP32
    and the logits are returned in ``logits_dtype``. ``None`` keeps the reference numerics: the GEMM and the scaling
    run in the weight's dtype.
    """

    def __init__(
        self, hidden_size: int, vocab_size: int, initializer_range: float, logits_dtype: torch.dtype | None = None
    ) -> None:
        """Create the bias-free ``[vocab, hidden]`` projection and the ``[vocab]`` logit scale.

        Args:
            hidden_size: Hidden size.
            vocab_size: Vocabulary size.
            initializer_range: Initial value of ``logit_scale``; its inverse is the fixed scale factor.
            logits_dtype: Dtype of the logits; ``None`` keeps the weight dtype.
        """
        super().__init__(hidden_size, vocab_size, bias=False)
        self.logit_scale = nn.Parameter(torch.full((vocab_size,), initializer_range))
        self.logit_scale_factor = 1.0 / initializer_range
        self.logits_dtype = logits_dtype

    def effective_scale(self) -> torch.Tensor:
        """Return the per-vocabulary logit scale.

        Returns:
            ``logit_scale / initializer_range``, ``[vocab]`` in the parameter dtype (a vocabulary-sharded DTensor
            under tensor parallelism).
        """
        # (sz * (1 / std)) evaluated in the parameter dtype, as in the reference.
        return self.logit_scale * self.logit_scale_factor

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the scaled logits of ``hidden_states``.

        Args:
            hidden_states: ``[..., hidden]`` (any leading dimensions).

        Returns:
            Logits ``[..., vocab]`` in ``logits_dtype`` if set, else in the weight dtype. Under tensor parallelism the
            module's hooks return them as a vocabulary-sharded DTensor.
        """
        if self.logits_dtype is not None:
            logits = LMHead.linear(hidden_states, self.weight, logits_dtype=torch.float32)
            return (self.effective_scale().float() * logits).to(self.logits_dtype)
        logits = super().forward(hidden_states)
        return (self.effective_scale() * logits).to(logits.dtype)

    def ngpt_weights(self) -> list[tuple[torch.Tensor, int]]:
        """The output projection weight kept on the unit hypersphere.

        Returns:
            ``[(weight, 1)]``: the ``[vocab, hidden]`` parameter itself, normalized per row (over the hidden input).
        """
        return [(self.weight, 1)]

    def logits_weight(self) -> torch.Tensor:
        """Weight ``W`` with the logit scale folded in (``logits == hidden @ W.T``), for fused linear CE.

        Returns:
            New tensor ``[vocab, hidden]`` in the weight dtype (differentiable with respect to the weight and the
            logit scale).
        """
        return self.weight * self.effective_scale().unsqueeze(-1).to(self.weight.dtype)


class DoryCache(DynamicCache):
    """Growable full-length KV cache: one slot per (recurrent loop, layer) pair, created on first use."""

    def __init__(self) -> None:
        """Create an empty cache; slots are added by :meth:`update`."""
        super().__init__()

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, *args: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append keys/values to slot ``layer_idx``, creating the missing slots.

        Args:
            key_states: New keys ``[batch, kv_heads, new_tokens, head_dim]``.
            value_states: New values, same shape as ``key_states``.
            layer_idx: Slot index, ``layer_idx + loop * num_hidden_layers`` of the block execution.
            *args: Forwarded unchanged to ``DynamicCache.update`` (untyped there; the extras vary across Transformers
                versions).
            **kwargs: Forwarded unchanged to ``DynamicCache.update``.

        Returns:
            All cached keys and values of that slot, ``[batch, kv_heads, cached_tokens, head_dim]`` each.
        """
        while len(self.layers) <= layer_idx:
            self.layers.append(DynamicLayer())
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return the number of cached tokens in a slot.

        Args:
            layer_idx: Slot index.

        Returns:
            The cached sequence length of slot ``layer_idx`` (0 for an unused slot).
        """
        if len(self.layers) <= layer_idx:
            return 0
        return self.layers[layer_idx].get_seq_length()


class DoryPreTrainedModel(PreTrainedModel):
    config_class = DoryConfig
    base_model_prefix = "backbone"
    supports_gradient_checkpointing = True
    _no_split_modules = ["DoryBlock"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_sdpa = True

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize the parameters ``module`` owns directly, in place, skipping those loaded from a checkpoint.

        Args:
            module: A submodule visited by ``post_init`` (plain tensors or DTensor / CPU-offloaded shards).

        Returns:
            None. Canonical weights get normal init projected onto the unit hypersphere; scales get their initial
            values.
        """
        # nGPT init: random rows projected onto the unit hypersphere along the hidden dimension (see
        # weight_specs); learned scales start at initializer_range (effective value 1 after their
        # fixed factors). ``transformers.initialization`` skips parameters loaded from a checkpoint.
        # Transformers' ``_init_weights`` contract visits every submodule, so it dispatches on the module class.
        from transformers import initialization as init

        std = self.config.initializer_range
        if isinstance(module, DoryLMHead):
            self._init_ngpt_weights(module.ngpt_weights())
            init.constant_(module.logit_scale, std)
        elif isinstance(module, DoryAttention):
            self._init_ngpt_weights(module.ngpt_weights())
            init.constant_(module.sqk, std)
            init.constant_(module.s_gate, std)
        elif isinstance(module, DoryMLP):
            self._init_ngpt_weights(module.ngpt_weights())
            init.ones_(module.suv_gate)
            init.ones_(module.suv_up)
        elif isinstance(module, nn.Embedding):
            self._init_ngpt_weights([(module.weight, 1)])
        elif isinstance(module, DoryBlock):
            init.constant_(module.attn_alpha if module.is_attention else module.mlp_alpha, std)

    def _init_ngpt_weights(self, weights: list[tuple[torch.Tensor, int]]) -> None:
        """Draw canonical weights from ``N(0, initializer_range)`` and project them onto the unit hypersphere, in place.

        Args:
            weights: ``(weight, axis)`` pairs of 2-D ``[out, in]`` parameters (plain tensors or DTensor / CPU-offloaded
                shards), normalized over ``axis`` (1: rows, 0: columns); weights that Transformers marks as loaded
                from a checkpoint (``_is_hf_initialized``) are skipped.
        """
        from transformers import initialization as init

        for weight, axis in weights:
            # Flag set by Transformers' loading on the parameters it filled; it has no accessor.
            if getattr(weight, "_is_hf_initialized", False):
                continue
            init.normal_(weight, 0.0, self.config.initializer_range)
            # Shard-local with a reduction across shards: also correct for FSDP2 DTensor and CPU-offloaded shards.
            normalize_hypersphere_weight_(weight, axis, NGPT_EPS)


@dataclass
class DoryCausalLMOutput(CausalLMOutputWithPast):
    pass


class DoryForCausalLM(
    HFCheckpointingMixin, DoryPreTrainedModel, GenerationMixin, UnitHypersphereWeights, LoopScheduled
):
    """Dory causal LM (BSHD with optional KV cache, or packed THD with TE attention).

    Args:
        config: The model configuration.
        backend: Kernel selection; ``attn="te"`` is required for packed THD input. ``None`` uses SDPA and
            ``torch.nn.Linear``.
        loop_schedule: Training only. Per-step loop count, drawn by the trainer and passed to the step's training
            forwards as ``num_loops`` (see :class:`~nemo_automodel.components.training.loop_schedule.LoopScheduled`;
            in YAML, a block with ``_target_: nemo_automodel.components.models.dory.LoopSchedule``). ``None`` always
            runs ``config.n_recurrent_loops`` loops.
        truncation_depth: Training only. Backpropagate through the last ``truncation_depth`` recurrent loops;
            earlier loops run without gradients. ``None`` backpropagates through all loops.
        checkpoint_group_size: Training only. Every ``checkpoint_group_size`` consecutive blocks of a segment form one
            activation checkpoint (``0`` disables it). Replaces the trainer's per-block activation checkpointing.
        max_pinned_checkpoint_bytes: Per-forward limit for storing grouped checkpoint inputs in pinned CPU memory.
            Only contiguous CUDA tensors in eager execution are eligible. Zero keeps the inputs on the accelerator.
            Returned hidden states can still hold device storage.
        checkpoint_free_layers: Training only. The last ``checkpoint_free_layers`` blocks are never checkpointed.
        cache_full_attention: With grouped activation checkpointing on packed TE inputs, retain each full-attention
            output and TE backward state to avoid recomputing attention. Trades device memory for fewer quadratic
            operations. Sliding attention, uncheckpointed layers and inference keep their usual behavior.
        fuse_packed_rotary_norm: Opt in to fused rotary and query/key normalization for packed BF16 Hopper
            training on the Transformer Engine attention path. Other layouts use the standard operators.
        head_exchange_cp: Assign each CP rank a contiguous block of the packed TE token stream. Supply
            ``head_exchange_cp=True`` on each packed forward with CP active and shard the token dimension as
            ``x.chunk(cp_size, dim=0)[rank]`` after padding. Keep global packed offsets. Full attention
            exchanges heads and sliding attention exchanges boundary rows.
            Leave disabled for the standard TE batch sharder. For grouped activation checkpointing with
            repeated FSDP blocks, include the recurrent layers in ``fsdp_root_layers`` for replay.
        fsdp_root_layers: Blocks (``"16-55"``, ``"0,2,4-7"`` or a list of ids) that stay in the root FSDP unit instead
            of their own units. Must cover the recurrent block in every data-parallel run (more than one data-parallel
            rank) with a ``loop_schedule``: ranks may draw different loop counts, and FSDP2 parallelization raises
            otherwise, even when the schedule gives all ranks the same count.
        logits_dtype: Dtype of the logits (see :class:`DoryLMHead`). ``None`` keeps the reference numerics.
    """

    tie_word_embeddings_support: TieSupport = TieSupport.UNTIED_ONLY
    _keep_in_fp32_modules = ["rotary_emb"]
    # Transformer Engine modules carry an ``_extra_state`` buffer that HF checkpoints do not store.
    _keys_to_ignore_on_load_missing = [r"\._extra_state$"]
    # Context parallelism shards packed (THD) sequences with Transformer Engine attention only.
    _packed_cp_attn_backends = ("te",)

    @dataclass(frozen=True)
    class ModelCapabilities:
        """Declared parallelism capabilities for this model class."""

        # Model-owned plan in parallelization.py (torch linears, no sequence parallelism).
        supports_tp: bool = True
        # Packed (THD) sequences with backend.attn="te".
        supports_cp: bool = True
        supports_pp: bool = False
        supports_ep: bool = False
        # Packed sequences need backend.attn="te".
        supports_thd: bool = True

    def __init__(
        self,
        config: DoryConfig,
        backend: BackendConfig | None = None,
        *,
        loop_schedule: LoopSchedule | None = None,
        truncation_depth: int | None = None,
        checkpoint_group_size: int = 0,
        checkpoint_free_layers: int = 0,
        max_pinned_checkpoint_bytes: int = 0,
        cache_full_attention: bool = False,
        fuse_packed_rotary_norm: bool = False,
        head_exchange_cp: bool = False,
        fsdp_root_layers: str | int | Sequence[int | str] | None = None,
        logits_dtype: torch.dtype | None = None,
    ) -> None:
        """Build the model; the arguments are documented on the class.

        Raises:
            NotImplementedError: If ``config`` ties the word embeddings.
            ValueError: For ``truncation_depth < 1``, negative ``checkpoint_group_size`` / ``checkpoint_free_layers``,
                incompatible ``cache_full_attention`` options or unparsable ``fsdp_root_layers``.
        """
        reject_unsupported_tie_word_embeddings(type(self), config)
        super().__init__(config)
        if truncation_depth is not None and truncation_depth < 1:
            raise ValueError(f"truncation_depth must be >= 1 or None, got {truncation_depth}")
        if cache_full_attention and (not checkpoint_group_size or backend is None or backend.attn != "te"):
            raise ValueError("cache_full_attention requires checkpoint_group_size > 0 and backend.attn='te'")
        if checkpoint_group_size < 0 or checkpoint_free_layers < 0:
            raise ValueError("checkpoint_group_size and checkpoint_free_layers must be >= 0")
        if max_pinned_checkpoint_bytes < 0 or (max_pinned_checkpoint_bytes and not checkpoint_group_size):
            raise ValueError(
                "Dory pinned checkpoint storage needs a nonnegative budget and grouped activation checkpointing"
            )
        self.max_pinned_checkpoint_bytes = max_pinned_checkpoint_bytes
        # ``None`` keeps the reference numerics (torch linears, SDPA); recipes read the resolved kernel selection.
        self.backend = backend if backend is not None else BackendConfig(attn="sdpa", linear="torch", rope_fusion=False)
        self.head_exchange_cp = head_exchange_cp
        self.head_exchange_group: dist.ProcessGroup | None = None
        self.loop_schedule = loop_schedule
        self.fsdp_root_layers = parse_layer_ids(fsdp_root_layers) if fsdp_root_layers is not None else []
        self.backbone = DoryBackbone(
            config,
            backend,
            truncation_depth=truncation_depth,
            checkpoint_group_size=checkpoint_group_size,
            checkpoint_free_layers=checkpoint_free_layers,
            cache_full_attention=cache_full_attention,
            fuse_packed_rotary_norm=fuse_packed_rotary_norm,
        )
        self.lm_head = DoryLMHead(config.hidden_size, config.vocab_size, config.initializer_range, logits_dtype)
        self.post_init()

    def fixed_output_step(
        self, *, group_rows: int, group_count: int = 4, allow_split: bool = True
    ) -> DoryFixedOutputStep:
        """Create a fixed output session for one local packed training update.

        Args:
            group_rows: Required row count of each group of complete documents.
            group_count: Number of equal-row groups expected in the pack.
            allow_split: Whether to offer the split for this update.

        Returns:
            Session owning the grouped backwards. Packs that cannot fill all groups follow the whole-pack path.
            Use on a single device or on world-size FSDP2/HSDP without tensor or context parallelism.
            Under FSDP, every rank enters one session per update and both the output blocks and LM head
            need their own units on the root's mesh.
        """
        if not self.training or not torch.is_grad_enabled():
            raise ValueError("Dory fixed output requires training with gradients enabled")
        first = self.config.n_input_layers + self.config.n_recurrent_layers
        output_units = ()
        weight = self.backbone.embeddings.weight
        # FSDP2 changes the module type in place. Capture the validated wrapper at the factory boundary.
        fsdp_root = self if isinstance(self, FSDPModule) else None
        if fsdp_root is not None:
            if (
                not isinstance(weight, DTensor)
                or sorted(weight.device_mesh.mesh.flatten().tolist()) != list(range(dist.get_world_size()))
                or sum(isinstance(placement, Shard) for placement in weight.placements) != 1
            ):
                raise ValueError("Dory fixed output requires FSDP over the full data-parallel world")
            recurrent = self.backbone.layers[self.config.n_input_layers : first]
            if any(isinstance(block, FSDPModule) for block in recurrent):
                raise ValueError("Dory fixed output requires recurrent blocks owned by the root FSDP unit")
            blocks = self.backbone.layers[first:]
            if not blocks or any(not isinstance(block, FSDPModule) for block in blocks):
                raise ValueError("Dory fixed output requires separately sharded output blocks")
            if not isinstance(self.lm_head, FSDPModule):
                raise ValueError("Dory fixed output requires a separately FSDP-sharded LM head")
            head_weight = self.lm_head.weight
            if not isinstance(head_weight, DTensor) or head_weight.device_mesh != weight.device_mesh:
                raise ValueError("Dory fixed output requires the LM head and root to use the same FSDP mesh")
            output_units = tuple(cast(FSDPModule, block) for block in blocks) + (self.lm_head,)
        elif isinstance(weight, DTensor) or (dist.is_initialized() and dist.get_world_size() > 1):
            raise ValueError("Dory fixed output requires FSDP2 for distributed training")
        if any(
            isinstance(block.mixer, DoryAttention) and (block.mixer.tp_group is not None or block.mixer.cp_size > 1)
            for block in self.backbone.layers
        ):
            raise ValueError("Dory fixed output requires tensor and context parallel sizes of one")
        return DoryFixedOutputStep(
            self,
            output_units,
            self.backbone._run_output_group,
            fsdp_root=fsdp_root,
            allow_split=allow_split and self.backend.te_fp8 is None and self.backend.te_nvfp4 is None,
            group_rows=group_rows,
            group_count=group_count,
        )

    def get_input_embeddings(self) -> nn.Module:
        """Return the token embedding.

        Returns:
            The ``nn.Embedding`` with weight ``[vocab, hidden]``.
        """
        return self.backbone.embeddings

    def set_input_embeddings(self, value: nn.Module) -> None:
        """Replace the token embedding.

        Args:
            value: Embedding module mapping token IDs to ``[..., hidden]``.
        """
        self.backbone.embeddings = value

    def get_output_embeddings(self) -> nn.Module:
        """Return the LM head.

        Returns:
            The :class:`DoryLMHead` with weight ``[vocab, hidden]`` and ``logit_scale`` ``[vocab]``.
        """
        return self.lm_head

    def _get_resized_embeddings(
        self,
        old_embeddings: nn.Embedding,
        new_num_tokens: int | None = None,
        pad_to_multiple_of: int | None = None,
        mean_resizing: bool = True,
    ) -> nn.Embedding:
        """Resize the token embedding as Transformers does, then put the added rows on the unit hypersphere.

        Args:
            old_embeddings: Embedding with weight of shape [vocab, hidden].
            new_num_tokens: New vocabulary size; None keeps it.
            pad_to_multiple_of: Round the new size up to a multiple of this value.
            mean_resizing: Initialize added rows from the mean and covariance of the existing rows.

        Returns:
            The embedding with weight of shape [new_vocab, hidden]; existing rows are unchanged.
        """
        old_num_tokens = old_embeddings.weight.shape[0]
        new_embeddings = super()._get_resized_embeddings(
            old_embeddings, new_num_tokens, pad_to_multiple_of, mean_resizing
        )
        if new_embeddings.weight.shape[0] > old_num_tokens:
            normalize_hypersphere_weight_(new_embeddings.weight.data[old_num_tokens:], 1, NGPT_EPS)
        return new_embeddings

    def _get_resized_lm_head(
        self,
        old_lm_head: nn.Linear,
        new_num_tokens: int | None = None,
        transposed: bool = False,
        mean_resizing: bool = True,
    ) -> nn.Linear:
        """Resize the LM head, keeping the ``DoryLMHead`` with its per-token logit scales and ``logits_dtype``.

        Existing rows and scales are unchanged. Added rows are initialized as Transformers does and put on the unit
        hypersphere; added scales take the mean of the existing ones with ``mean_resizing`` (else the initial value).

        Args:
            old_lm_head: The LM head, with weight of shape [vocab, hidden] and ``logit_scale`` of shape [vocab].
            new_num_tokens: New vocabulary size; None returns the head unchanged.
            transposed: Whether the weight is stored as [hidden, vocab] (never for Dory).
            mean_resizing: Initialize added rows (and scales) from the existing ones.

        Returns:
            The same ``DoryLMHead`` object with weight [new_vocab, hidden] and ``logit_scale`` [new_vocab].
        """
        resized = super()._get_resized_lm_head(old_lm_head, new_num_tokens, transposed, mean_resizing)
        if resized is old_lm_head or not isinstance(old_lm_head, DoryLMHead):
            return resized
        old_num_tokens = old_lm_head.out_features
        new_num_tokens = resized.out_features
        with torch.no_grad():
            if new_num_tokens > old_num_tokens:
                normalize_hypersphere_weight_(resized.weight.data[old_num_tokens:], 1, NGPT_EPS)
            old_scale = old_lm_head.logit_scale.data
            fill = old_scale.mean() if mean_resizing else torch.tensor(self.config.initializer_range)
            scale = fill.to(old_scale).expand(new_num_tokens).clone()
            keep = min(old_num_tokens, new_num_tokens)
            scale[:keep] = old_scale[:keep]
        old_lm_head.logit_scale = nn.Parameter(scale, requires_grad=old_lm_head.logit_scale.requires_grad)
        old_lm_head.weight = resized.weight
        old_lm_head.weight.requires_grad_(old_lm_head.weight.requires_grad)
        old_lm_head.out_features = new_num_tokens
        return old_lm_head

    def weight_specs(self) -> list[tuple[str, torch.Tensor, int]]:
        """Weights kept on the unit hypersphere; the optimizer projects them back after every step (see
        :func:`~nemo_automodel.components.optim.hypersphere.register_hypersphere_projection`).

        Returns:
            ``(name, parameter, axis)`` triples in module order (embedding, blocks, LM head): the parameter's qualified
            name in this model, the parameter itself (a ``[out, in]`` plain tensor or DTensor, possibly FSDP2 /
            tensor-parallel sharded, not a copy) and the normalized axis (1: rows over the input dimension, 0:
            columns over the output dimension).
        """
        weights = [(self.backbone.embeddings.weight, 1)]
        for layer in self.backbone.layers:
            # A DoryBlock, possibly inside the trainer's checkpoint wrapper (which forwards attribute access).
            weights += cast(DoryBlock, layer).mixer.ngpt_weights()
        weights += self.lm_head.ngpt_weights()
        by_id = {id(p): n for n, p in self.named_parameters()}
        return [(by_id[id(weight)], weight, axis) for weight, axis in weights if id(weight) in by_id]

    def _supports_default_dynamic_cache(self) -> bool:
        """Tell ``generate`` not to create a ``DynamicCache``.

        Returns:
            ``False``: :meth:`prepare_inputs_for_generation` creates a :class:`DoryCache` instead.
        """
        # HF's DynamicCache has one slot per physical layer; the recurrent block needs one per loop.
        return False

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Prepare one ``generate`` step's model inputs, starting a :class:`DoryCache` when caching.

        Args:
            input_ids: Token IDs ``[batch, sequence]`` generated so far.
            past_key_values: The cache of the previous steps, or ``None`` at the first step.
            attention_mask: ``[batch, total_sequence]`` (1 = valid token, left padding).
            inputs_embeds: Optional ``[batch, sequence, hidden]`` embeddings for the first step.
            use_cache: Whether to keep a KV cache.
            **kwargs: Generation model kwargs, forwarded unchanged to ``GenerationMixin.prepare_inputs_for_generation``
                (which leaves them untyped).

        Returns:
            The keyword arguments of :meth:`forward` for this step.
        """
        # Explicit ``inputs_embeds``: ``generate`` only accepts embeddings (e.g. multimodal inputs spliced in)
        # when this signature names the argument.
        if past_key_values is None and use_cache:
            past_key_values = DoryCache()
        return super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        compute_logits: bool = True,
        num_loops: int | None = None,
        fixed_output_step: DoryFixedOutputStep | None = None,
        head_exchange_cp: bool = False,
        final_hidden_only: bool = False,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast | _DoryFusedOutput:
        """Run the looped decoder and the LM head.

        Args:
            input_ids: Token IDs ``[batch, sequence]``, or packed ``[1, tokens]`` / ``[tokens]`` with
                ``qkv_format="thd"``.
            attention_mask: ``[batch, total_sequence]`` (1 = valid key, including cached tokens); ignored for packed
                input.
            position_ids: ``[batch, sequence]``, or packed ``[tokens]`` / ``[1, tokens]`` restarting at 0 for every
                document (required for packed input). Derived from ``attention_mask`` when omitted.
            past_key_values: :class:`DoryCache` whose key/value tensors are ``[batch, kv_heads, cached_sequence,
                head_dim]``, with one slot per physical layer execution (each recurrent loop has its own slots).
            inputs_embeds: ``[batch, sequence, hidden]``, or packed ``[tokens, hidden]`` / ``[1, tokens, hidden]``;
                replaces ``input_ids``.
            labels: ``[batch, sequence]`` (or ``[1, tokens]`` packed) target IDs, shifted inside; ``-100`` is ignored.
            use_cache: Return a cache for generation (not for packed input).
            output_hidden_states: Also return the output of every block execution (of every checkpoint group with
                ``checkpoint_group_size`` in training; loops truncated by ``truncation_depth`` record none), followed
                by the final hidden states.
            return_dict: Unused; a :class:`CausalLMOutputWithPast` is always returned.
            compute_logits: ``False`` skips the LM head (fused-loss training reads ``hidden_states`` instead).
            num_loops: Recurrent loops for this call (in training, the trainer passes the step's ``loop_schedule``
                draw); ``None`` runs ``config.n_recurrent_loops``.
            fixed_output_step: Optional active packed training session with external loss and
                ``compute_logits=False``. On a split the result includes the live recurrent boundary as
                ``fixed_output_prefix``; fallback returns only the final state in ``hidden_states``.
            head_exchange_cp: Confirm that the local embedding and position rows belong to this rank's contiguous block.
            final_hidden_only: Return just the final hidden state when requesting hidden states for fused loss.
            **kwargs: Batch keys from the collater or ``generate``; only the packed-sequence metadata is read
                (``qkv_format="thd"``, int32 ``cu_seqlens`` / ``cu_seqlens_padded``, possibly padded with ``-1000``,
                and ``max_seqlen`` as an int or a one-element tensor). Typed ``Any`` because the set of keys and
                their types depends on the caller; they are converted to :class:`PackedSequenceKwargs` here.

        Returns:
            :class:`CausalLMOutputWithPast` with ``logits`` ``[batch, sequence, vocab]`` (packed: ``[1, tokens,
            vocab]``; a vocabulary-sharded DTensor under tensor parallelism), ``loss`` (fp32 scalar mean over
            non-ignored labels) when ``labels`` are given, the cache, and the hidden states (a tuple of
            ``[batch, sequence, hidden]`` or ``[tokens, hidden]`` unit-norm tensors) when requested. With
            ``compute_logits=False``, a plain dict with the same keys, ``logits`` and ``past_key_values`` ``None``.

        Raises:
            ValueError: For packed (THD) input without ``backend.attn="te"``, or without ``position_ids``.
        """
        if fixed_output_step is not None and (
            not fixed_output_step._owns_forward(self) or compute_logits or labels is not None
        ):
            raise ValueError("Dory fixed output requires an active session, compute_logits=False and external targets")
        is_thd = kwargs.get("qkv_format") == "thd"
        if is_thd and self.backend.attn != "te":
            # Without TE attention the packs are not flattened and would fail later with a shape error.
            raise ValueError(
                "Packed (THD) sequences need backend.attn='te' (Transformer Engine attention); got "
                f"backend.attn={self.backend.attn!r}. Set model.backend.attn: te or disable sequence packing."
            )
        group = self.head_exchange_group
        if group is not None and not is_thd:
            raise ValueError("Head exchange requires packed THD sequences")
        if head_exchange_cp != (group is not None):
            raise ValueError("The batch head_exchange_cp flag must match the active Dory CP layout")
        if group is not None and labels is not None and compute_logits:
            raise ValueError("Shift targets before sharding and compute the loss on local rows")
        # Only the packed-sequence metadata reaches the blocks; other batch / generate keys are not used.
        packed: PackedSequenceKwargs = {}
        if inputs_embeds is None:
            inputs_embeds = wait_for_collective(self.backbone.embeddings(input_ids))
        if is_thd:
            use_cache = False
            if inputs_embeds.ndim == 3:
                inputs_embeds = inputs_embeds.squeeze(0)
            if position_ids is None:
                raise ValueError("Packed THD input requires position_ids.")
            positions = position_ids.reshape(-1)
            packed["qkv_format"] = "thd"
            if kwargs.get("cu_seqlens") is not None:
                packed["cu_seqlens"] = _drop_cu_seqlens_padding(kwargs["cu_seqlens"])
            if kwargs.get("cu_seqlens_padded") is not None:
                packed["cu_seqlens_padded"] = _drop_cu_seqlens_padding(kwargs["cu_seqlens_padded"])
            if kwargs.get("max_seqlen") is not None:
                # A one-element tensor (collated batches) or an int.
                packed["max_seqlen"] = int(kwargs["max_seqlen"])
            if group is not None:
                if "cu_seqlens" not in packed:
                    raise ValueError("Head exchange requires global cu_seqlens")
                offsets = packed["cu_seqlens"].tolist()
                if "cu_seqlens_padded" in packed and packed.pop("cu_seqlens_padded").tolist() != offsets:
                    raise ValueError("Head exchange expects a single cumulative length vector including alignment rows")
                if (
                    len(offsets) < 2
                    or offsets[0] != 0
                    or any(a >= b for a, b in zip(offsets, offsets[1:]))
                    or inputs_embeds.ndim != 2
                    or offsets[-1] != inputs_embeds.size(0) * group.size()
                    or positions.numel() != inputs_embeds.size(0)
                ):
                    raise ValueError("Packed offsets, local embeddings and positions disagree with the CP size")
                if self.config.sliding_window is not None and "sliding_attention" in self.config.layer_types:
                    packed["cp_halo"] = Halo(group, offsets, self.config.sliding_window, positions.device)
            attention_mask = None
        else:
            if use_cache and past_key_values is None:
                past_key_values = DoryCache()
            past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
            if position_ids is not None:
                positions = position_ids
            elif attention_mask is not None:
                # Left padding: count valid tokens so RoPE positions start at 0 for each row.
                positions = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
                positions = positions[:, -inputs_embeds.shape[1] :]
            else:
                positions = torch.arange(past_len, past_len + inputs_embeds.shape[1], device=inputs_embeds.device)
                positions = positions[None].expand(inputs_embeds.shape[0], -1)
            if attention_mask is not None and past_key_values is None and attention_mask.all():
                attention_mask = None  # no padding: plain causal kernels
            if past_key_values is None and not use_cache:
                past_key_values = None

        split_output = False
        if fixed_output_step is not None:
            split_output = fixed_output_step._admit(
                inputs_embeds,
                positions,
                packed.get("cu_seqlens"),
                packed.get("cu_seqlens_padded"),
                eligible=(
                    is_thd
                    and past_key_values is None
                    and _fp8_recipe() is None
                    and torch.is_grad_enabled()
                    and inputs_embeds.dtype in (torch.bfloat16, torch.float32)
                    and (
                        not torch.is_autocast_enabled(inputs_embeds.device.type)
                        or torch.get_autocast_dtype(inputs_embeds.device.type) == torch.bfloat16
                    )
                ),
            )
        # Dory's budget spans all checkpoint groups in this forward, including recurrent visits.
        checkpoint_inputs = None
        if self.max_pinned_checkpoint_bytes and inputs_embeds.is_cuda and not torch.compiler.is_compiling():
            checkpoint_inputs = CheckpointInputOffload(self.max_pinned_checkpoint_bytes)
        hidden, all_hidden = self.backbone(
            inputs_embeds,
            positions,
            attention_mask=attention_mask,
            past_key_values=past_key_values if use_cache else None,
            num_loops=num_loops,
            output_hidden_states=bool(output_hidden_states) and fixed_output_step is None and not final_hidden_only,
            prefix_only=split_output,
            checkpoint_inputs=checkpoint_inputs,
            **packed,
        )
        if fixed_output_step is not None:
            fixed_output_step._record_forward(split=split_output)
            if split_output:
                return {
                    "loss": None,
                    "logits": None,
                    "hidden_states": None,
                    "past_key_values": None,
                    "fixed_output_prefix": hidden,
                }
            all_hidden = (hidden,)
        elif output_hidden_states:
            all_hidden = (hidden,) if final_hidden_only else all_hidden + (hidden,)
        logits = self.lm_head(hidden) if compute_logits else None
        if logits is not None and is_thd:
            logits = logits.unsqueeze(0)
        loss = None
        if labels is not None and logits is not None:
            # Tensor parallelism returns vocabulary-sharded DTensor logits.
            full_logits = logits.full_tensor() if isinstance(logits, DTensor) else logits
            loss = F.cross_entropy(
                full_logits[..., :-1, :].float().reshape(-1, full_logits.shape[-1]),
                labels[..., 1:].reshape(-1),
                ignore_index=-100,
            )
        if logits is None:
            # Fused-CE training path: a plain dict keeps ``out["logits"]`` accessible (HF ModelOutput drops None).
            return {"loss": None, "logits": None, "hidden_states": all_hidden, "past_key_values": None}
        return DoryCausalLMOutput(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden,
        )


# ---------------------------------------------------------------------------------------------------
# nGPT weight normalization (training): the unit-hypersphere projection applied after every optimizer step.
# ---------------------------------------------------------------------------------------------------


DoryForCausalLM.parallelizer = PARALLELIZER
ModelClass = DoryForCausalLM
