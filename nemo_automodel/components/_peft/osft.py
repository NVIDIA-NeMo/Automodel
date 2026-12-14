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

"""Orthogonal Subspace Fine-Tuning (OSFT).

OSFT (Nayak et al., "Sculpting Subspaces: Constrained Full Fine-Tuning in LLMs for Continual Learning",
ICLR 2026) decomposes each targeted weight ``W = U S V^T`` once, freezes the top-``k`` singular
directions, and trains only the remaining low-rank factors. Updates are kept orthogonal to the frozen
subspaces by projecting the low-rank factor gradients before every optimizer step and the factor values
after it::

    W_eff   = U_high S_high V_high^T + U_low S_low V_low^T
    dU_low <- dU_low - U_high (U_high^T dU_low)        U_low <- U_low - U_high (U_high^T U_low)
    dV_low <- dV_low - V_high (V_high^T dV_low)        V_low <- V_low - V_high (V_high^T V_low)

``V`` factors are stored as ``(in_features, rank)`` matrices (the paper's convention). FSDP2 shards every
factor along dim 0, so ``U`` factors are split along ``out_features`` and ``V`` factors along
``in_features``. Both projections then reduce to one small ``(k, r)`` coefficient all-reduce per factor,
with no gather of the frozen bases.

Algorithm and defaults follow the reference implementation in Red Hat's mini_trainer
(``mini_trainer/osft_utils.py``, Apache-2.0), including the post-step parameter projection.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from collections.abc import Generator, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Literal, cast

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import BackwardCFunction
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.distributed.tensor import empty as dtensor_empty

from nemo_automodel.components._peft.module_matcher import ModuleMatcher
from nemo_automodel.shared.import_utils import safe_import_te

HAS_TE, transformer_engine = safe_import_te()

logger = logging.getLogger(__name__)

OSFT_PARAM_PREFIX = "osft_"
"""Prefix of every OSFT factor parameter name."""

OSFT_KEY_MARKER = "." + OSFT_PARAM_PREFIX
"""Substring identifying OSFT factor keys in a model state dict (``<module path>.osft_<factor>``)."""

DEFAULT_OSFT_TARGETS = ["*.q_proj", "*.k_proj", "*.v_proj", "*.o_proj", "*.gate_proj", "*.up_proj", "*.down_proj"]

# The factored path's GEMMs have the frozen/trainable ranks as an inner dimension; below this rank
# they run far under peak, so the cost model discounts them (measured on H100, see _choose_path).
_SKINNY_RANK = 512
_SKINNY_EFFICIENCY = 0.6


@dataclass
class OSFTConfig:
    """OSFT settings.

    Attributes:
        unfreeze_rank_ratio: Fraction of each target's singular directions that stays trainable
            (the smallest singular values). ``rank_high = floor(min(N, M) * (1 - ratio))``, capped
            at ``min(N, M) - 1``.
        target_modules: Wildcard patterns of ``nn.Linear`` modules to decompose.
        exclude_modules: Wildcard patterns to exclude. Mutually exclusive with ``target_modules``: set
            ``target_modules`` to ``None`` (or ``[]``) to use it. Every other linear layer is then decomposed,
            including the output head, so exclude the head as well (for example ``["*.o_proj", "lm_head"]``).
        forward_mode: ``"auto"`` picks per layer and per call between ``"reconstruct"`` (materialize
            ``W_eff`` and run one dense GEMM) and ``"factored"`` (four thin GEMMs), by estimated cost.
        project_gradients_before_clipping: Project gradients before gradient-norm clipping, so the
            clipped norm is the norm of the update actually applied. ``False`` reproduces mini_trainer,
            which clips the unprojected gradient and projects inside the optimizer step.
    """

    unfreeze_rank_ratio: float = 0.25
    target_modules: list[str] | str | None = field(default_factory=lambda: list(DEFAULT_OSFT_TARGETS))
    exclude_modules: list[str] | str | None = field(default_factory=list)
    forward_mode: Literal["auto", "reconstruct", "factored"] = "auto"
    project_gradients_before_clipping: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.unfreeze_rank_ratio < 1.0:
            raise ValueError(f"unfreeze_rank_ratio must be in (0, 1), got {self.unfreeze_rank_ratio}")
        if self.forward_mode not in ("auto", "reconstruct", "factored"):
            raise ValueError(f"forward_mode must be auto, reconstruct or factored, got {self.forward_mode!r}")

    def rank_high(self, out_features: int, in_features: int) -> int:
        """Number of frozen singular directions for a weight of the given shape (mini_trainer rule)."""
        full_rank = min(out_features, in_features)
        rank = int(math.floor(full_rank * (1.0 - self.unfreeze_rank_ratio)))
        return min(rank, full_rank - 1)


class _OSFTReconstructLinear(torch.autograd.Function):
    """``y = x W_eff^T`` with ``W_eff`` rebuilt from the factors; gradients only for the low factors.

    The backward pass recomputes ``W_eff`` instead of saving it, forms ``dW`` once, and projects it onto
    ``U_low``, ``S_low`` and ``V_low``. Saved activations are just ``x``, as for a plain linear layer. Backward runs
    under the forward's autocast state, so the layer also works with ``torch.autocast`` (not only FSDP2 casting).
    """

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx: BackwardCFunction,
        x: torch.Tensor,
        u_high: torch.Tensor,
        s_high: torch.Tensor,
        v_high: torch.Tensor,
        u_low: torch.Tensor,
        s_low: torch.Tensor,
        v_low: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``x W_eff^T``.

        Args:
            ctx: Autograd context; saves ``x`` and the factors (not ``W_eff``).
            x: Input of shape ``[..., M]``.
            u_high: Frozen left singular vectors, ``[N, k]``.
            s_high: Frozen singular values, ``[k]``.
            v_high: Frozen right singular vectors, ``[M, k]``.
            u_low: Trainable left singular vectors, ``[N, r]``.
            s_low: Trainable singular values, ``[r]``.
            v_low: Trainable right singular vectors, ``[M, r]``.

        Returns:
            Output of shape ``[..., N]``. All factors are full (unsharded) tensors on ``x``'s device.
        """
        weight = _merge(u_high, s_high, v_high, u_low, s_low, v_low)
        ctx.save_for_backward(x, u_high, s_high, v_high, u_low, s_low, v_low)
        return F.linear(x, weight)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx: BackwardCFunction, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Recompute ``W_eff``, form ``dW`` once, and project it onto the trainable factors.

        Args:
            ctx: Autograd context holding the forward's saved tensors.
            grad_outputs: Exactly one tensor, the output gradient of shape ``[..., N]``.

        Returns:
            Gradients in the forward's argument order: the input gradient ``[..., M]`` (``None`` when the input
            needs none), ``None`` for the three frozen factors, then ``[N, r]``, ``[r]`` and ``[M, r]`` for
            ``u_low``, ``s_low`` and ``v_low``.
        """
        (grad_out,) = grad_outputs
        # PyTorch annotates saved_tensors as a one-element tuple; its runtime length is variable.
        x, u_high, s_high, v_high, u_low, s_low, v_low = tuple(iter(ctx.saved_tensors))
        weight = _merge(u_high, s_high, v_high, u_low, s_low, v_low)
        grad_x = grad_out @ weight if ctx.needs_input_grad[0] else None
        grad_w = grad_out.reshape(-1, grad_out.shape[-1]).t() @ x.reshape(-1, x.shape[-1])  # [N, M]
        a = grad_w @ v_low  # [N, r]
        grad_u_low = a * s_low
        grad_s_low = (u_low * a).sum(0)
        grad_v_low = (grad_w.t() @ u_low) * s_low  # [M, r]
        return grad_x, None, None, None, grad_u_low, grad_s_low, grad_v_low


def _merge(
    u_high: torch.Tensor,
    s_high: torch.Tensor,
    v_high: torch.Tensor,
    u_low: torch.Tensor,
    s_low: torch.Tensor,
    v_low: torch.Tensor,
) -> torch.Tensor:
    """Return ``U_high S_high V_high^T + U_low S_low V_low^T``.

    Args:
        u_high: ``[N_loc, k]``; ``N_loc = N`` unsharded, or a row shard of ``U_high``.
        s_high: ``[k]``, full.
        v_high: ``[M, k]``, full.
        u_low: ``[N_loc, r]``; the same rows as ``u_high``.
        s_low: ``[r]``, full.
        v_low: ``[M, r]``, full.

    Returns:
        ``[N_loc, M]``: the dense weight, or the same row shard of it. All inputs share one device and dtype.
    """
    return torch.addmm(torch.mm(u_low * s_low, v_low.t()), u_high * s_high, v_high.t())


def _choose_path(tokens: int, n: int, m: int, rank_high: int, rank_low: int) -> str:
    """Pick the cheaper forward/backward path from a FLOP model with a skinny-GEMM discount.

    Validated against H100 microbenchmarks of Qwen3-8B shapes at 4k/16k/32k tokens and
    unfreeze ratios 0.25/0.5: picks the measured-faster path in every case but near-ties.
    """
    full = rank_high + rank_low
    factored = tokens * (n + m) * (4 * full + 2 * rank_low)
    if rank_low < _SKINNY_RANK:
        factored /= _SKINNY_EFFICIENCY
    reconstruct = 6 * tokens * n * m + 4 * n * m * full + 4 * n * m * rank_low
    return "reconstruct" if reconstruct < factored else "factored"


class OSFTLinear(nn.Module):
    """Drop-in replacement for ``nn.Linear`` holding OSFT factors instead of a dense weight.

    Parameters (``N = out_features``, ``M = in_features``, ``k`` frozen rank, ``r`` trainable rank):
        ``osft_U_high (N, k)``, ``osft_S_high (k,)``, ``osft_V_high (M, k)``: frozen.
        ``osft_U_low (N, r)``, ``osft_S_low (r,)``, ``osft_V_low (M, r)``: trainable.

    The module's state dict also carries a dense ``weight`` entry so checkpoints keep the plain
    ``nn.Linear`` layout: loading a base checkpoint delivers ``weight`` (stashed until
    :func:`initialize_osft` decomposes it), and saving emits the merged ``W_eff``. Factor entries are
    authoritative whenever they are present (exact resume).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank_high: int,
        *,
        bias: bool,
        forward_mode: str = "auto",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Create an uninitialized OSFT layer; call :func:`initialize_osft` after loading weights."""
        super().__init__()
        full_rank = min(in_features, out_features)
        if not 0 < rank_high < full_rank:
            raise ValueError(f"rank_high must be in (0, {full_rank}), got {rank_high}")
        rank_low = full_rank - rank_high
        self.in_features = in_features
        self.out_features = out_features
        self.rank_high = rank_high
        self.rank_low = rank_low
        self.forward_mode = forward_mode
        self.osft_U_high = nn.Parameter(
            torch.empty(out_features, rank_high, device=device, dtype=dtype), requires_grad=False
        )
        self.osft_S_high = nn.Parameter(torch.empty(rank_high, device=device, dtype=dtype), requires_grad=False)
        self.osft_V_high = nn.Parameter(
            torch.empty(in_features, rank_high, device=device, dtype=dtype), requires_grad=False
        )
        self.osft_U_low = nn.Parameter(torch.empty(out_features, rank_low, device=device, dtype=dtype))
        self.osft_S_low = nn.Parameter(torch.empty(rank_low, device=device, dtype=dtype))
        self.osft_V_low = nn.Parameter(torch.empty(in_features, rank_low, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(out_features, device=device, dtype=dtype)) if bias else None
        self._base_weight: torch.Tensor | None = None
        self._osft_initialized = False
        self._register_state_dict_hook(OSFTLinear._add_dense_weight_to_state_dict)

    @property
    def weight(self) -> torch.Tensor | None:
        """Base weight stashed during checkpoint loading (``None`` once decomposed).

        Exists so state-dict FQN resolution of the dense ``weight`` key succeeds; the trained weight is
        :meth:`merged_weight`.
        """
        return self._base_weight

    def extra_repr(self) -> str:
        """Shapes, ranks and forward mode for ``repr(module)``."""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, rank_high={self.rank_high}, "
            f"rank_low={self.rank_low}, bias={self.bias is not None}, forward_mode={self.forward_mode}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # ty: ignore[invalid-mutable-override]
        """Return ``x W_eff^T``, plus ``bias`` when the layer has one.

        Under FSDP2 the factors arrive all-gathered (full tensors in the compute dtype) for the forward.

        Args:
            x: Input of shape ``[..., in_features]``.

        Returns:
            Output of shape ``[..., out_features]``.
        """
        factors = (
            self.osft_U_high,
            self.osft_S_high,
            self.osft_V_high,
            self.osft_U_low,
            self.osft_S_low,
            self.osft_V_low,
        )
        path = self.forward_mode
        if path == "auto":
            tokens = x.numel() // x.shape[-1]
            path = _choose_path(tokens, self.out_features, self.in_features, self.rank_high, self.rank_low)
        if path == "reconstruct":
            y = _OSFTReconstructLinear.apply(x, *factors)
        else:
            u_high, s_high, v_high, u_low, s_low, v_low = factors
            y = ((x @ v_high) * s_high) @ u_high.t() + ((x @ v_low) * s_low) @ u_low.t()
        if self.bias is not None:
            y = y + self.bias
        return y

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        """Return the dense ``W_eff``, ``[out_features, in_features]``, in the factors' dtype.

        When the factors are FSDP2-sharded (``Shard(0)`` over a 1-D mesh) the result is a DTensor with the same
        placement: each rank merges its own rows of ``U`` with the all-gathered ``S`` and ``V``. The matmuls run in
        exact fp32 (TF32 off), so checkpoints and exports reproduce the base weight to the SVD's accuracy even
        when the process enables TF32 (as the NGC PyTorch images do by default).
        """
        u_high, u_low = self.osft_U_high, self.osft_U_low
        with _exact_fp32_matmul():
            if not isinstance(u_high, DTensor):
                return _merge(u_high, self.osft_S_high, self.osft_V_high, u_low, self.osft_S_low, self.osft_V_low)
            rows = _merge(
                u_high.to_local(),
                cast(DTensor, self.osft_S_high).full_tensor(),
                cast(DTensor, self.osft_V_high).full_tensor(),
                cast(DTensor, u_low).to_local(),
                cast(DTensor, self.osft_S_low).full_tensor(),
                cast(DTensor, self.osft_V_low).full_tensor(),
            )
        return DTensor.from_local(
            rows,
            device_mesh=u_high.device_mesh,
            placements=u_high.placements,
            shape=torch.Size((self.out_features, self.in_features)),
            stride=(self.in_features, 1),
            run_check=False,
        )

    def _dense_weight_template(self) -> torch.Tensor:
        """Empty tensor with the dense weight's global shape and the factors' sharding."""
        ref = self.osft_U_high
        shape = (self.out_features, self.in_features)
        if isinstance(ref, DTensor):
            return dtensor_empty(shape, dtype=ref.dtype, device_mesh=ref.device_mesh, placements=ref.placements)
        return torch.empty(shape, dtype=ref.dtype, device=ref.device)

    @staticmethod
    def _add_dense_weight_to_state_dict(
        module: "OSFTLinear",
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, int | bool],
    ) -> None:
        """State-dict hook: add the dense ``weight`` (``[out_features, in_features]``) next to the factors.

        It is a meta tensor before materialization (key and shape discovery), ``merged_weight()`` once
        initialized, and an empty template with the factors' sharding before the base checkpoint loads.
        """
        key = prefix + "weight"
        ref = module.osft_U_high
        if ref.device.type == "meta":
            # Key discovery before materialization (e.g. the HF export layout): shape and dtype only.
            state_dict[key] = torch.empty(module.out_features, module.in_features, dtype=ref.dtype, device="meta")
        elif module._osft_initialized:
            state_dict[key] = module.merged_weight()
        else:
            state_dict[key] = module._dense_weight_template()

    def _factors(self) -> tuple[tuple[str, nn.Parameter], ...]:
        """The six factor parameters with their state-dict names (frozen first)."""
        return (
            ("osft_U_high", self.osft_U_high),
            ("osft_S_high", self.osft_S_high),
            ("osft_V_high", self.osft_V_high),
            ("osft_U_low", self.osft_U_low),
            ("osft_S_low", self.osft_S_low),
            ("osft_V_low", self.osft_V_low),
        )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, int | bool],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Accept either a base checkpoint (dense ``weight``, stashed for :func:`initialize_osft`) or factors.

        Factor entries, when present, are authoritative (exact resume) and the dense ``weight`` is ignored.
        """
        dense = state_dict.pop(prefix + "weight", None)
        if not self._osft_initialized:
            # Full-state-dict loaders (e.g. ``set_model_state_dict`` with a base HF checkpoint) fill the model's
            # own state dict and pass every key back, so the factor entries can be this layer's own, still
            # undecomposed parameters. Those carry no checkpoint data: drop them so the dense base weight is kept
            # for ``initialize_osft`` instead of being mistaken for a resume.
            for name, own in self._factors():
                key = prefix + name
                if key in state_dict and _same_storage(state_dict[key], own):
                    del state_dict[key]
        has_factors = any(prefix + name in state_dict for name, _ in self._factors())
        if has_factors:
            self._osft_initialized = True
            self._base_weight = None
        elif dense is not None:
            self._base_weight = dense
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if not has_factors:
            # Factors are produced by initialize_osft(); they are not expected in a base checkpoint.
            missing_keys[:] = [k for k in missing_keys if not k.startswith(prefix + OSFT_PARAM_PREFIX)]


def _same_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two tensors (or the local shards of two DTensors) alias the same memory."""
    a = a.to_local() if isinstance(a, DTensor) else a
    b = b.to_local() if isinstance(b, DTensor) else b
    if a.device != b.device:
        return False
    if a.is_meta:
        return b.is_meta  # meta tensors hold no data, so a meta "checkpoint" value can only be the placeholder
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def _iter_osft_modules(modules: Iterable[nn.Module]) -> Iterator[tuple[str, OSFTLinear]]:
    for root in modules:
        for name, module in root.named_modules():
            if isinstance(module, OSFTLinear):
                yield name, module


def _is_dense_linear(module: nn.Module) -> bool:
    """``nn.Linear``, or a TransformerEngine ``Linear`` (same ``weight``/``bias`` checkpoint keys).

    OSFT replaces the module's compute entirely, so the original kernel backend does not matter; only the dense
    2-D weight layout does. The class must match exactly: subclasses with their own forward semantics (for
    example ``LMHead``, which applies logit softcapping) are not plain linear layers and must not be replaced.
    """
    return type(module) is nn.Linear or (HAS_TE and type(module) is transformer_engine.pytorch.Linear)


def apply_osft(model: nn.Module, config: OSFTConfig) -> int:
    """Replace the targeted ``nn.Linear`` modules with uninitialized :class:`OSFTLinear` modules.

    Call before sharding, like LoRA: on a meta-device model the base weights arrive later through the
    checkpoint load; on a materialized model they are carried over. Non-target parameters stay trainable.

    Returns:
        Number of replaced modules.
    """
    matcher = ModuleMatcher(config.target_modules, config.exclude_modules)
    replaced = 0
    for name, module in list(model.named_modules()):
        if not name or not matcher.match(module, name):
            continue
        if isinstance(module, OSFTLinear):
            continue
        if not _is_dense_linear(module):
            raise TypeError(
                f"OSFT target {name!r} is {type(module).__name__}; expected a dense linear layer "
                "(torch.nn.Linear or transformer_engine.pytorch.Linear)."
            )
        # TransformerEngine's Linear exposes the same in/out features, weight and bias as nn.Linear.
        linear = cast(nn.Linear, module)
        weight = linear.weight
        bias: torch.Tensor | None = linear.bias
        has_bias = bias is not None and bias.numel() > 0
        new = OSFTLinear(
            linear.in_features,
            linear.out_features,
            config.rank_high(linear.out_features, linear.in_features),
            bias=has_bias,
            forward_mode=config.forward_mode,
            device=weight.device,
            dtype=weight.dtype,
        )
        if weight.device.type != "meta":
            # Weights were loaded before the swap (e.g. ``weights_already_loaded``): keep them for
            # initialize_osft instead of relying on a later checkpoint load.
            new._base_weight = weight.detach()
            if new.bias is not None and bias is not None:
                with torch.no_grad():
                    new.bias.copy_(bias)
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        parent.register_module(child_name, new)
        replaced += 1
    if replaced == 0:
        raise ValueError(f"OSFT matched no modules for target_modules={config.target_modules}")
    logger.info("OSFT: replaced %d linear modules", replaced)
    return replaced


def _process_group(module: OSFTLinear) -> dist.ProcessGroup | None:
    """The 1-D FSDP group the factors are sharded over, or ``None`` when they are plain tensors."""
    ref = module.osft_U_high
    if isinstance(ref, DTensor):
        mesh = ref.device_mesh
        if mesh.ndim != 1:
            raise NotImplementedError("OSFT supports 1-D FSDP sharding of its factors")
        return mesh.get_group()
    return None


@torch.no_grad()
def _assign(param: nn.Parameter, full: torch.Tensor) -> None:
    """Copy a full tensor into a parameter; for a ``Shard(0)`` DTensor, each rank copies its own rows."""
    full = full.to(param.dtype)
    if isinstance(param, DTensor):
        # Every rank holds ``full``, so src_data_rank=None slices locally without communication.
        local = distribute_tensor(full, param.device_mesh, param.placements, src_data_rank=None).to_local()
        param.to_local().copy_(local)
    else:
        param.copy_(full)


def osft_parameters(model: nn.Module) -> set[nn.Parameter]:
    """Return every parameter of every :class:`OSFTLinear` in ``model`` (factors and bias).

    The factors keep the model's master dtype: callers pass them to the frozen-module casts as ``keep_storage``.
    Each OSFT layer owns frozen factors next to trainable ones, and casting the layer's plain tensors to the
    compute dtype would leave its factors in a different dtype from the rest of the model on one device.

    Args:
        model: Model or model part, before or after distributed wrapping.

    Returns:
        The currently registered OSFT parameters; empty when ``model`` has no OSFT layers.
    """
    return {p for _, module in _iter_osft_modules([model]) for p in module.parameters()}


def freeze_osft_frozen_factors(model: nn.Module) -> None:
    """Keep the ``osft_*_high`` factors of every :class:`OSFTLinear` in ``model`` frozen.

    A framework invariant, applied after any user trainability policy: a ``freeze_config`` unfreeze selector
    covering an OSFT layer must not make the protected subspace trainable.

    Args:
        model: Model or model part, before or after distributed wrapping.
    """
    for _, module in _iter_osft_modules([model]):
        for _, factor in module._factors()[:3]:
            factor.requires_grad_(False)


def _svd_dtype(module: OSFTLinear) -> torch.dtype:
    """SVD precision: at least fp32 (as mini_trainer), never below the factors' own dtype."""
    return torch.promote_types(module.osft_U_high.dtype, torch.float32)


@torch.no_grad()
def initialize_osft(model_parts: nn.Module | list[nn.Module]) -> int:
    """Decompose every stashed base weight into OSFT factors.

    The SVDs run in (at least) fp32 on GPU, distributed round-robin over the factors' process group: in each round
    every rank all-gathers the next ``world_size`` weights, decomposes the one it owns, and broadcasts
    the factors back over NCCL. Each rank then keeps its own shard.

    Returns:
        Number of initialized modules.
    """
    parts = model_parts if isinstance(model_parts, list) else [model_parts]
    modules = [m for _, m in _iter_osft_modules(parts) if not m._osft_initialized]
    if not modules:
        return 0
    missing = [m for m in modules if m._base_weight is None]
    if missing:
        raise RuntimeError(
            f"{len(missing)} OSFT layers have no base weight to decompose. OSFT fine-tunes pretrained weights: "
            "build the model with from_pretrained (load_base_model=True), not from_config."
        )
    group = _process_group(modules[0])
    world = dist.get_world_size(group) if group is not None else 1
    rank = dist.get_rank(group) if group is not None else 0
    ref = modules[0].osft_U_high
    device = cast(DTensor, ref).to_local().device if group is not None else ref.device
    start_time = time.perf_counter()
    max_rel_err = 0.0
    for start in range(0, len(modules), world):
        batch = modules[start : start + world]
        owned = None
        for owner, module in enumerate(batch):
            base = cast(torch.Tensor, module._base_weight)  # checked non-None above
            full = base.full_tensor() if isinstance(base, DTensor) else base
            if owner == rank:
                owned = full.to(device=device, dtype=_svd_dtype(module))
            del full
        factors = None
        if owned is not None:
            # cuSOLVER's default Jacobi driver (gesvdj) stops at ~1e-3 relative reconstruction error on
            # LLM weights; QR-based gesvd reaches ~1e-5 for ~1.3x the time. Accuracy here sets how exactly
            # W_eff equals W at step 0 and how orthonormal the frozen bases are.
            u, s, vh = torch.linalg.svd(owned, full_matrices=False, driver="gesvd" if owned.is_cuda else None)
            with _exact_fp32_matmul():  # measure the SVD's own error, not TF32 rounding of the check
                recon = (u * s) @ vh
            max_rel_err = max(max_rel_err, (torch.linalg.norm(recon - owned) / torch.linalg.norm(owned)).item())
            factors = (u.contiguous(), s.contiguous(), vh.t().contiguous())
            del recon, owned
        for owner, module in enumerate(batch):
            n, m = module.out_features, module.in_features
            full_rank = min(n, m)
            if owner == rank and factors is not None:
                u, s, v = factors
            else:
                dtype = _svd_dtype(module)
                u = torch.empty(n, full_rank, device=device, dtype=dtype)
                s = torch.empty(full_rank, device=device, dtype=dtype)
                v = torch.empty(m, full_rank, device=device, dtype=dtype)
            if group is not None:
                src = dist.get_global_rank(group, owner)
                for t in (u, s, v):
                    dist.broadcast(t, src=src, group=group)
            k = module.rank_high
            _assign(module.osft_U_high, u[:, :k])
            _assign(module.osft_S_high, s[:k])
            _assign(module.osft_V_high, v[:, :k])
            _assign(module.osft_U_low, u[:, k:])
            _assign(module.osft_S_low, s[k:])
            _assign(module.osft_V_low, v[:, k:])
            module._base_weight = None
            module._osft_initialized = True
    if group is not None:
        err = torch.tensor([max_rel_err], device=device)
        dist.all_reduce(err, op=dist.ReduceOp.MAX, group=group)
        max_rel_err = err.item()
    logger.info(
        "OSFT: decomposed %d weights in %.1fs (max relative SVD reconstruction error %.2e)",
        len(modules),
        time.perf_counter() - start_time,
        max_rel_err,
    )
    return len(modules)


@contextlib.contextmanager
def _exact_fp32_matmul() -> Generator[None, None, None]:
    """Run CUDA fp32 matmuls without TF32 inside the block, then restore the previous setting."""
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


class OSFTProjector:
    """Keeps OSFT updates in the orthogonal complement of the frozen subspaces.

    Call :meth:`project_gradients` after backward (before or after gradient clipping, see
    :attr:`OSFTConfig.project_gradients_before_clipping`) and :meth:`project_parameters` after every
    optimizer step. Each call runs one fp32 coefficient all-reduce per bucket of factors.
    """

    def __init__(self, model_parts: nn.Module | list[nn.Module], bucket_bytes: int = 256 * 2**20) -> None:
        """Collect the OSFT modules of ``model_parts``."""
        parts = model_parts if isinstance(model_parts, list) else [model_parts]
        self.modules = [m for _, m in _iter_osft_modules(parts)]
        if not self.modules:
            raise ValueError("OSFTProjector found no OSFTLinear modules")
        self.group = _process_group(self.modules[0])
        self.distributed = self.group is not None and dist.get_world_size(self.group) > 1
        self.bucket_bytes = bucket_bytes

    @staticmethod
    def _local(t: torch.Tensor) -> torch.Tensor:
        return t.to_local() if isinstance(t, DTensor) else t

    def _pairs(self, use_grad: bool) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Local ``(basis, target)`` pairs to project.

        The pairs are ``(U_high [N_loc, k], U_low or its gradient [N_loc, r])`` and
        ``(V_high [M_loc, k], V_low or its gradient [M_loc, r])``: local row shards of the same ``Shard(0)``
        placement over the factors' 1-D FSDP group, or the full tensors when unsharded. Factors without a
        gradient are skipped when ``use_grad`` is set.
        """
        pairs = []
        for m in self.modules:
            for basis, param in ((m.osft_U_high, m.osft_U_low), (m.osft_V_high, m.osft_V_low)):
                target = param.grad if use_grad else param
                if target is None:
                    continue
                pairs.append((self._local(basis), self._local(target)))
        return pairs

    @torch.no_grad()
    def _project(self, use_grad: bool) -> None:
        """Project every pair in place, in buckets of about ``bucket_bytes`` of coefficients, in exact fp32."""
        pairs = self._pairs(use_grad)
        with _exact_fp32_matmul():
            bucket: list[tuple[torch.Tensor, torch.Tensor]] = []
            size = 0
            for basis, target in pairs:
                bucket.append((basis, target))
                size += basis.shape[1] * target.shape[1] * 4
                if size >= self.bucket_bytes:
                    self._project_bucket(bucket)
                    bucket, size = [], 0
            if bucket:
                self._project_bucket(bucket)

    def _project_bucket(self, bucket: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        """Apply ``target -= basis (basis^T target)`` in place to each local pair of the bucket.

        Each pair is ``basis [R_loc, k]`` and ``target [R_loc, r]``: the same rows of a ``Shard(0)`` placement
        over a 1-D group. So ``basis^T target`` (``[k, r]``) is the sum of the local products over the ranks,
        and one all-reduce of the bucket's flattened coefficients gives every rank the full coefficients. Each
        rank then updates only its own rows. The coefficients are at least fp32 and never below the tensors' own
        precision.
        """
        dtype = torch.promote_types(bucket[0][1].dtype, torch.float32)
        coeffs = [basis.t().to(dtype) @ target.to(dtype) for basis, target in bucket]
        if self.distributed:
            flat = torch.cat([c.reshape(-1) for c in coeffs])
            dist.all_reduce(flat, group=self.group)
            coeffs = list(torch.split(flat, [c.numel() for c in coeffs]))
        for (basis, target), coeff in zip(bucket, coeffs):
            coeff = coeff.view(basis.shape[1], target.shape[1])
            if target.dtype == dtype and basis.dtype == dtype:
                target.addmm_(basis, coeff, alpha=-1.0)
            else:
                target.sub_((basis.to(dtype) @ coeff).to(target.dtype))

    def project_gradients(self) -> None:
        """Remove the frozen-subspace component of the low-rank factor gradients."""
        self._project(use_grad=True)

    def project_parameters(self) -> None:
        """Remove any frozen-subspace component the optimizer step introduced into the factors."""
        self._project(use_grad=False)
