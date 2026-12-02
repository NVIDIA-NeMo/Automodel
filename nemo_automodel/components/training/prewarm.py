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

"""Setup-time prewarm utilities.

Several CUDA runtime components initialize lazily on first use:

- cuBLAS/cuBLASLt allocate their workspaces on the first backward matmul of
  each dtype;
- Triton autotuners benchmark every candidate config on a kernel's first
  launch (flash-linear-attention's gated-delta-rule backward kernels are the
  heavy case, as are Mamba SSD backward kernels);
- NCCL creates a process group's communicator (and cudaMallocs its scratch
  buffers outside the torch caching-allocator pool) on the group's first
  collective.

When that first use happens during step 1 -- at peak activation/gradient
memory -- the out-of-pool allocation can fail with ``NCCL ... Cuda failure 2
'out of memory'`` or ``Triton Error [CUDA]: out of memory`` even though the
run would otherwise fit. Running these warmups at setup time, while the
caching-allocator pool is still small, moves the one-time initialization
costs and their memory spikes out of the first optimization step.

Prewarms are opt-in from the recipe config::

    prewarm:
      cublas_backward: true
      fla_gdn_autotune: true
      mamba_ssd_autotune: true
      comm_groups: true

All prewarms are best-effort: failures are logged and never abort setup.
Warmups that generate synthetic inputs preserve the PyTorch RNG state so
enabling them does not change the subsequent training trajectory.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.training._mamba_ssd_prewarm import _prewarm_mamba_ssd_autotune
from nemo_automodel.components.training._prewarm_utils import _resolve_cuda_device
from nemo_automodel.shared.import_utils import safe_import, safe_import_from

if TYPE_CHECKING:
    from torch.distributed.pipelining import PipelineStage

logger = logging.getLogger(__name__)


@dataclass
class PrewarmConfig:
    """Typed view over the ``prewarm`` recipe config section.

    Attributes:
        cublas_backward: Initialize cuBLAS/cuBLASLt backward-pass workspaces
            with a tiny fwd+bwd matmul per dtype.
        fla_gdn_autotune: Pre-populate the flash-linear-attention
            gated-delta-net Triton autotune caches for every GDN shape in the
            model.
        mamba_ssd_autotune: Pre-populate the Mamba SSD Triton autotune caches
            for every Mamba mixer shape in the model.
        comm_groups: Eagerly create the NCCL communicators that grad-norm
            clipping will use on its first collective.
        pipeline_stage_compile: Under pipeline parallelism, run one forward +
            backward microbatch on every local pipeline stage before the
            training loop, with inputs shaped from the stage's static
            ``inputs_meta``. The first real step otherwise pays each stage's
            one-time compile / JIT / autotune (torch.compile islands, Triton
            kernels, HybridEP, FLA) *serially* along the pipeline, because a
            stage cannot start until its predecessor's first microbatch
            arrives: on a 64-node Kimi-K3 run (pp8) iteration 0 took 600 s
            versus 70 s on the same stack without PP. Stages warm concurrently
            here, so the first step pays one stage's compile, not eight.
            Gradients produced by the warmup are dropped and the RNG state is
            restored; expert-parallel dispatch runs for real within each
            stage's EP group.
    """

    cublas_backward: bool = False
    fla_gdn_autotune: bool = False
    mamba_ssd_autotune: bool = False
    comm_groups: bool = False
    pipeline_stage_compile: bool = False

    def apply(
        self,
        *,
        model_parts: list[torch.nn.Module],
        device: torch.device | int | str | None,
        batch_size: int = 1,
        pp_mesh: DeviceMesh | None = None,
        ep_mesh: DeviceMesh | None = None,
        stages: list[PipelineStage] | None = None,
    ) -> None:
        """Run the enabled prewarms.

        Args:
            model_parts: The (already parallelized) model parts.
            device: The device assigned to this rank, or None when no
                accelerator is available.
            batch_size: Per-rank training batch size. FLA keys its dense GDN
                cumulative-sum autotuner on this value.
            pp_mesh: The pipeline-parallel submesh, if pipeline parallelism is
                enabled (its process group is warmed for the grad-norm
                all-reduce).
            ep_mesh: The flat expert-parallel submesh, if EP is enabled. TE
                grouped expert params never carry the EP axis in their own
                placements, so the enumeration cannot discover this group
                either; grad clipping all-reduces expert norms over it.
            stages: The local ``PipelineStage`` objects (``AutoPipeline.info.stages``)
                when pipeline parallelism is enabled; ``pipeline_stage_compile``
                reads their ``inputs_meta`` and runs their ``submod``.
        """
        if self.cublas_backward:
            try:
                _prewarm_cublas_backward(device)
            except Exception:
                logger.exception("cuBLAS backward prewarm failed; continuing without it.")
        if self.fla_gdn_autotune:
            try:
                _prewarm_fla_gdn_autotune(model_parts, device, batch_size=batch_size)
            except Exception:
                logger.exception("fla GDN autotune prewarm failed; continuing without it.")
        if self.mamba_ssd_autotune:
            try:
                _prewarm_mamba_ssd_autotune(model_parts, device)
            except Exception:
                logger.exception("Mamba SSD autotune prewarm failed; continuing without it.")
        if self.comm_groups:
            try:
                _prewarm_comm_groups(model_parts, device, pp_mesh=pp_mesh, ep_mesh=ep_mesh)
            except Exception:
                logger.exception("Communication-group prewarm failed; continuing without it.")
        if self.pipeline_stage_compile:
            try:
                _prewarm_pipeline_stages(stages, device)
            except Exception:
                logger.exception("Pipeline-stage compile prewarm failed; continuing without it.")


def _prewarm_cublas_backward(device: torch.device | int | str | None, size: int = 16) -> bool:
    """Initialize cuBLAS/cuBLASLt backward-pass state before real activations exist.

    Runs a tiny fwd+bwd matmul per dtype so the library handles and workspaces
    are allocated while the allocator pool is small, instead of at step-1 peak.

    Args:
        device: Target CUDA device (skipped when None or not CUDA).
        size: Side length of the square ``[size, size]`` warmup matmul operands.

    Returns:
        True if the prewarm ran, False if it was skipped.
    """
    device = _resolve_cuda_device(device, "cuBLAS backward")
    if device is None:
        return False

    try:
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        with torch.random.fork_rng(devices=[device_index]), torch.enable_grad():
            for dtype in (torch.float32, torch.bfloat16):
                lhs = torch.randn((size, size), device=device, dtype=dtype, requires_grad=True)
                rhs = torch.randn((size, size), device=device, dtype=dtype, requires_grad=True)
                loss = (lhs @ rhs).float().sum()
                loss.backward()
                torch.cuda.synchronize(device)
                del lhs, rhs, loss
        torch.cuda.empty_cache()
    except Exception:
        logger.exception("Skipping cuBLAS backward prewarm after failure.")
        return False

    logger.info("Finished cuBLAS backward prewarm (size=%d).", size)
    return True


@runtime_checkable
class _GDNAttention(Protocol):
    """Structural type of a gated-delta-net attention module.

    Matches modules (e.g. the qwen3_next / qwen3_5_moe GDN attention layers)
    that expose the head geometry needed to reconstruct the fla kernel shapes
    plus the ``chunk_gated_delta_rule`` op backed by those kernels.
    """

    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    chunk_gated_delta_rule: Callable[..., tuple[torch.Tensor, torch.Tensor | None]]


def _collect_gdn_autotune_shapes(
    model_parts: list[torch.nn.Module],
) -> dict[tuple[int, int, int, torch.dtype], str]:
    """Discover the gated-delta-net kernel shapes present in ``model_parts``.

    A module counts as a GDN attention module when it structurally matches
    :class:`_GDNAttention`. Most fla autotune caches are keyed on
    ``(H, K, V[, BT])`` rather than sequence length. Dense cumulative-sum
    kernels additionally key on batch size; that runtime value is handled by
    the warmup rather than shape discovery.

    Args:
        model_parts: Model parts to scan for GDN modules.

    Returns:
        Mapping of ``(num_v_heads, head_k_dim, head_v_dim, dtype)`` to the
        qualified name of one module with that shape (for logging).
    """
    shapes: dict[tuple[int, int, int, torch.dtype], str] = {}
    for part in model_parts:
        for name, module in part.named_modules():
            if not isinstance(module, _GDNAttention):
                continue

            dtype = torch.bfloat16
            for param in module.parameters(recurse=True):
                if param.dtype in (torch.float16, torch.bfloat16, torch.float32):
                    dtype = param.dtype
                    break
            shape = (int(module.num_v_heads), int(module.head_k_dim), int(module.head_v_dim), dtype)
            shapes.setdefault(shape, name)
    return shapes


def _prewarm_fla_gdn_autotune(
    model_parts: list[torch.nn.Module],
    device: torch.device | int | str | None,
    seq_len: int = 64,
    batch_size: int = 1,
) -> bool:
    """Pre-populate fla gated-delta-net autotune caches before large activations exist.

    On its first launch each Triton-autotuned kernel benchmarks all candidate
    configs; when that first launch is the step-1 backward at peak memory, the
    benchmark allocations can fail with ``Triton Error [CUDA]: out of
    memory``. The autotune cache keys include shape, chunk size, and
    variable-length mode, but not sequence length. Dense cumulative-sum
    kernels additionally key on batch size, so the real per-rank batch size
    is used for that path.

    Three warmup paths run per unique GDN shape found in ``model_parts``:

    1. the context-parallel backward kernels (pre-process and state merge),
       which the end-to-end warmups below cannot reach,
    2. a dense end-to-end fwd+bwd using the real per-rank batch size, and
    3. a packed end-to-end fwd+bwd with ``cu_seqlens``.

    The end-to-end paths cover every autotuned kernel in the public
    ``chunk_gated_delta_rule`` call graph. Per-kernel prewarms alone are
    whack-a-mole: warming one kernel just moves the step-1 autotune OOM to the
    next cold kernel.

    Args:
        model_parts: Model parts to scan for GDN modules.
        device: Target CUDA device (skipped when None or not CUDA).
        seq_len: Warmup sequence length (not part of the autotune key).
        batch_size: Per-rank dense training batch size.

    Returns:
        True if at least the end-to-end prewarm ran, False if skipped.
    """
    device = _resolve_cuda_device(device, "fla GDN autotune")
    if device is None:
        return False

    shapes = _collect_gdn_autotune_shapes(model_parts)
    if not shapes:
        logger.warning("fla GDN autotune prewarm enabled but no gated-delta-net modules were found.")
        return False

    logger.info(
        "Prewarming fla GDN autotune caches for %d unique shape(s): %s",
        len(shapes),
        sorted((h, k, v, str(dtype), name) for (h, k, v, dtype), name in shapes.items()),
    )

    _prewarm_fla_gdn_cp_kernels(shapes, device, seq_len)
    return _prewarm_fla_gdn_end_to_end(shapes, device, seq_len, batch_size)


# Keyword arguments the launches in _prewarm_fla_gdn_cp_kernels pass to the
# private fla CP kernels. pyproject only lower-bounds the fla version, so the
# installed kernels' parameter lists are validated against this hand-derived
# launch contract before launching; on drift the prewarm is skipped.
_FLA_PRE_PROCESS_BWD_KERNEL_ARGS = frozenset(
    (
        "q",
        "k",
        "w",
        "g",
        "gk",
        "do",
        "dhm",
        "dv",
        "cu_seqlens",
        "scale",
        "T",
        "H",
        "HV",
        "K",
        "V",
        "BT",
        "BK1",
        "BLOCK_SIZE",
        "USE_BG",
    )
)
_FLA_MERGE_FWD_BWD_KERNEL_ARGS = frozenset(
    (
        "h",
        "ag_hm",
        "pre_or_post_num_ranks",
        "rank",
        "seq_offsets",
        "init_offsets",
        "h0_seq_ids",
        "h0",
        "HV",
        "K",
        "V",
        "BK",
        "FORWARD",
        "INTRACARD_MODE",
        "NUM_SEQ_ENTRIES",
    )
)


def _triton_kernel_accepts(kernel: object, expected_args: frozenset[str], kernel_name: str) -> bool:
    """Check that a (possibly wrapped) Triton kernel accepts the expected launch arguments.

    Unwraps autotuner/heuristics layers via their ``fn`` attribute until an
    object exposing the JITFunction's ``arg_names`` is found.

    Args:
        kernel: The Triton kernel object (a JITFunction, or an Autotuner /
            Heuristics wrapper around one).
        expected_args: Keyword-argument names the prewarm launch will pass.
        kernel_name: Kernel name used in log messages.

    Returns:
        True when every expected argument is in the kernel's parameter list.
    """
    arg_names = None
    unwrapped = kernel
    for _ in range(8):
        if unwrapped is None:
            break
        arg_names = getattr(unwrapped, "arg_names", None)
        if arg_names is not None:
            break
        unwrapped = getattr(unwrapped, "fn", None)
    if arg_names is None:
        logger.warning(
            "Cannot determine the parameter list of fla kernel %s; skipping its prewarm.",
            kernel_name,
        )
        return False
    missing = expected_args - set(arg_names)
    if missing:
        logger.warning(
            "fla kernel %s does not accept expected parameter(s) %s; the installed fla version has drifted "
            "from the prewarm launch contract, skipping its prewarm.",
            kernel_name,
            sorted(missing),
        )
        return False
    return True


def _prewarm_fla_gdn_cp_kernels(
    shapes: dict[tuple[int, int, int, torch.dtype], str],
    device: torch.device,
    seq_len: int,
) -> None:
    """Warm the fla context-parallel GDN backward kernels (best-effort).

    These kernels only fire on the context-parallel code path, which the
    end-to-end warmup in :func:`_prewarm_fla_gdn_end_to_end` does not reach,
    so they are launched once directly with zero-filled tiny tensors (the
    autotuner only measures timing; values are irrelevant). fla builds without
    CP kernels are skipped, as are kernels whose parameter list no longer
    matches the launch contract here (the kernels are private fla API, so the
    signature is validated before every launch attempt).

    Args:
        shapes: Mapping of ``(num_v_heads, head_k_dim, head_v_dim, dtype)`` to
            a module name, as returned by :func:`_collect_gdn_autotune_shapes`.
        device: Target CUDA device.
        seq_len: Warmup sequence length (not part of the autotune key).
    """
    has_triton, triton = safe_import("triton")
    has_pre_process, pre_process_bwd_kernel_merged = safe_import_from(
        "fla.ops.cp.chunk_delta_h", "pre_process_bwd_kernel_merged"
    )
    if not (has_triton and has_pre_process):
        logger.info("Skipping fla CP GDN kernel prewarm: fla CP kernels not importable.")
        return
    has_merge, merge_fwd_bwd_kernel = safe_import_from("fla.ops.cp.chunk_delta_h", "merge_fwd_bwd_kernel")
    if not has_merge:
        logger.info("fla merge_fwd_bwd_kernel not present in this fla version; skipping its prewarm.")

    warm_pre_process = _triton_kernel_accepts(
        pre_process_bwd_kernel_merged, _FLA_PRE_PROCESS_BWD_KERNEL_ARGS, "pre_process_bwd_kernel_merged"
    )
    warm_merge = has_merge and _triton_kernel_accepts(
        merge_fwd_bwd_kernel, _FLA_MERGE_FWD_BWD_KERNEL_ARGS, "merge_fwd_bwd_kernel"
    )
    if not (warm_pre_process or warm_merge):
        return

    with torch.no_grad():
        # num_heads is the value-head count. The GDN modules repeat q and k to it before
        # calling fla, so the kernels see H == HV.
        for (num_heads, head_k_dim, head_v_dim, dtype), module_name in shapes.items():
            block_size = 32 if head_k_dim <= 64 else 64
            bk1 = triton.next_power_of_2(head_k_dim)

            if warm_pre_process:
                grid = (
                    triton.cdiv(head_v_dim, block_size) + triton.cdiv(head_k_dim, block_size),
                    num_heads,
                )

                q = torch.zeros((1, seq_len, num_heads, head_k_dim), device=device, dtype=dtype)
                k = torch.zeros_like(q)
                w = torch.zeros_like(q)
                g = torch.zeros((1, seq_len, num_heads), device=device, dtype=torch.float32)
                do = torch.zeros((1, seq_len, num_heads, head_v_dim), device=device, dtype=dtype)
                dv = torch.zeros_like(do)
                dhm = torch.zeros((num_heads, head_k_dim, head_v_dim + head_k_dim), device=device, dtype=torch.float32)
                cu_seqlens = torch.tensor([0, seq_len], device=device, dtype=torch.long)

                logger.info(
                    "Prewarming fla CP GDN bwd kernel | module=%s H=%d K=%d V=%d dtype=%s",
                    module_name,
                    num_heads,
                    head_k_dim,
                    head_v_dim,
                    dtype,
                )
                try:
                    pre_process_bwd_kernel_merged[grid](
                        q=q,
                        k=k,
                        w=w,
                        g=g,
                        gk=None,
                        do=do,
                        dhm=dhm,
                        dv=dv,
                        cu_seqlens=cu_seqlens,
                        scale=1.0,
                        T=seq_len,
                        H=num_heads,
                        HV=num_heads,
                        K=head_k_dim,
                        V=head_v_dim,
                        BT=64,
                        BK1=bk1,
                        BLOCK_SIZE=block_size,
                        USE_BG=False,
                    )
                    torch.cuda.synchronize(device)
                except Exception:
                    logger.exception("fla CP GDN pre-process prewarm failed for %s; continuing.", module_name)
                finally:
                    del q, k, w, g, do, dv, dhm, cu_seqlens
                    torch.cuda.empty_cache()

            if not warm_merge:
                continue

            # Also warm the CP-mode state merge kernel. In fla's CP GDN
            # backward the first CP rank skips pre_process_bwd_kernel_merged
            # and hits merge_fwd_bwd_kernel cold; its autotuner then
            # benchmarks its configs at peak backward memory. The autotune
            # key is (HV, K, V) -- num_ranks and rank are not part of it --
            # so a tiny launch here caches the winning config for real world
            # sizes.
            #
            # CP-mode indexing inside the kernel: the BWD variant reads
            # all-gathered rank-slices rank+1 .. rank+num_ranks and the FWD
            # variant reads rank-num_ranks .. rank-1. Allocate 2 rank-slices
            # and launch with num_ranks=1 so BWD (rank=0) touches slice 1 and
            # FWD (rank=1) touches slice 0 -- both in bounds.
            h_state = torch.zeros((num_heads, head_k_dim, head_v_dim), device=device, dtype=torch.float32)
            ag_hm = torch.zeros(
                (2 * num_heads, head_k_dim, head_v_dim + head_k_dim),
                device=device,
                dtype=torch.float32,
            )

            def _merge_grid(meta: dict[str, Any], _V: int = head_v_dim, _H: int = num_heads) -> tuple[int, int]:  # noqa: ANN401
                return (triton.cdiv(_V, meta["BV"]), _H)

            try:
                for forward_mode, warm_rank in ((False, 0), (True, 1)):
                    merge_fwd_bwd_kernel[_merge_grid](
                        h=h_state,
                        ag_hm=ag_hm,
                        pre_or_post_num_ranks=1,
                        rank=warm_rank,
                        seq_offsets=None,
                        init_offsets=None,
                        h0_seq_ids=None,
                        h0=None,
                        HV=num_heads,
                        K=head_k_dim,
                        V=head_v_dim,
                        BK=bk1,
                        FORWARD=forward_mode,
                        INTRACARD_MODE=False,
                        NUM_SEQ_ENTRIES=0,
                    )
                torch.cuda.synchronize(device)
            except Exception:
                logger.exception("fla CP GDN merge prewarm failed for %s; continuing.", module_name)
            finally:
                del h_state, ag_hm
                torch.cuda.empty_cache()


def _prewarm_fla_gdn_end_to_end(
    shapes: dict[tuple[int, int, int, torch.dtype], str],
    device: torch.device,
    seq_len: int,
    batch_size: int = 1,
) -> bool:
    """Run dense and packed fwd+bwd warmups through ``chunk_gated_delta_rule``.

    This caches the autotune config of every kernel in the op's call graph
    (chunk fwd, dqkwg backward, dhu pre-process, ...) for both
    ``IS_VARLEN=False`` and ``IS_VARLEN=True`` while the allocator pool is
    empty. Must run with grad enabled so the backward kernels fire. The dense
    path uses the real per-rank batch size because FLA's cumulative-sum
    autotuner includes it in its cache key; packed GDN always flattens to
    batch size 1.

    Args:
        shapes: Mapping of ``(num_v_heads, head_k_dim, head_v_dim, dtype)`` to
            a module name, as returned by :func:`_collect_gdn_autotune_shapes`.
        device: Target CUDA device.
        seq_len: Warmup sequence length (not part of the autotune key).
        batch_size: Per-rank batch size for the dense path.

    Returns:
        True if the warmup ran for at least one shape.
    """
    has_gdr, chunk_gated_delta_rule = safe_import_from("fla.ops.gated_delta_rule", "chunk_gated_delta_rule")
    if not has_gdr:
        logger.info("Skipping fla GDN end-to-end prewarm: fla is not importable.")
        return False

    ran = False
    rng_devices = []
    if device.type == "cuda":
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        rng_devices = [device_index]
    with torch.random.fork_rng(devices=rng_devices), torch.enable_grad():
        for (num_heads, head_k_dim, head_v_dim, dtype), module_name in shapes.items():
            for mode, warmup_batch_size in (("dense", batch_size), ("packed", 1)):
                q = k = v = g = beta = cu_seqlens = out = None
                try:
                    q = torch.randn(
                        (warmup_batch_size, seq_len, num_heads, head_k_dim),
                        device=device,
                        dtype=dtype,
                        requires_grad=True,
                    )
                    k = torch.randn_like(q, requires_grad=True)
                    v = torch.randn(
                        (warmup_batch_size, seq_len, num_heads, head_v_dim),
                        device=device,
                        dtype=dtype,
                        requires_grad=True,
                    )
                    g = torch.zeros(
                        (warmup_batch_size, seq_len, num_heads),
                        device=device,
                        dtype=torch.float32,
                        requires_grad=True,
                    )
                    beta = torch.full(
                        (warmup_batch_size, seq_len, num_heads),
                        0.5,
                        device=device,
                        dtype=dtype,
                        requires_grad=True,
                    )
                    if mode == "packed":
                        cu_seqlens = torch.tensor([0, seq_len], device=device, dtype=torch.long)
                    logger.info(
                        "Prewarming fla GDN %s path | module=%s B=%d H=%d K=%d V=%d dtype=%s",
                        mode,
                        module_name,
                        warmup_batch_size,
                        num_heads,
                        head_k_dim,
                        head_v_dim,
                        dtype,
                    )
                    out, _ = chunk_gated_delta_rule(
                        q,
                        k,
                        v,
                        g=g,
                        beta=beta,
                        use_qk_l2norm_in_kernel=True,
                        cu_seqlens=cu_seqlens,
                    )
                    out.sum().backward()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    ran = True
                except Exception:
                    logger.exception("fla GDN %s end-to-end prewarm failed for %s; continuing.", mode, module_name)
                finally:
                    del q, k, v, g, beta, cu_seqlens, out
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

    logger.info("Finished fla GDN autotune prewarm.")
    return ran


def _prewarm_comm_groups(
    model_parts: list[torch.nn.Module],
    device: torch.device | int | str | None,
    pp_mesh: DeviceMesh | None = None,
    ep_mesh: DeviceMesh | None = None,
) -> int:
    """Eagerly create the NCCL communicators gradient-norm clipping will use.

    torch creates a process group's NCCL communicator lazily on its first
    collective. ``clip_grad_norm`` all-reduces once per Shard mesh dim of each
    gradient DTensor group, and for some dims that first collective runs at
    step-1 peak memory; NCCL then cudaMallocs its scratch buffers outside the
    torch pool and can die with ``Cuda failure 2 'out of memory'`` after a
    clean forward+backward. Warm exactly those groups here, while the torch
    pool is still small, by replaying ``clip_grad_norm``'s own (mesh,
    shard-dim) enumeration and issuing a one-element all-reduce per group.

    Args:
        model_parts: Model parts whose DTensor parameters define the groups
            (every non-``Replicate`` placement dim of each parameter's mesh).
        device: Device for the scalar warmup all-reduce; falls back to the
            current CUDA device (or CPU) when None.
        pp_mesh: Pipeline-parallel submesh, if enabled. ``clip_grad_norm``
            also all-reduces the total norm across the PP group, but
            parameters are never sharded along pp, so the placement
            enumeration alone cannot discover that group.
        ep_mesh: Flat expert-parallel submesh, if enabled. TE grouped expert
            params never carry the EP axis in their placements either, and
            ``clip_grad_norm`` all-reduces their norm contribution over it.

    Returns:
        The number of process groups warmed.
    """
    if not torch.distributed.is_initialized():
        logger.info("Skipping comm-group prewarm: torch.distributed is not initialized.")
        return 0

    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor.placement_types import Replicate

    if device is None:
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)

    seen: set[int] = set()
    groups = []
    for part in model_parts:
        for p in part.parameters():
            if not isinstance(p, DTensor):
                continue
            mesh = p.device_mesh
            for dim_idx, pl in enumerate(p.placements):
                if isinstance(pl, Replicate):
                    continue
                group = mesh.get_group(mesh_dim=dim_idx)
                if id(group) in seen:
                    continue
                seen.add(id(group))
                groups.append(group)

    for extra_mesh, axis in ((pp_mesh, "PP"), (ep_mesh, "EP")):
        if extra_mesh is None:
            continue
        try:
            group = extra_mesh.get_group()
        except Exception:
            logger.exception("Failed to resolve the %s mesh process group; skipping its prewarm.", axis)
            group = None
        if group is not None and id(group) not in seen:
            seen.add(id(group))
            groups.append(group)

    if not groups:
        return 0
    t = torch.zeros((), dtype=torch.float32, device=device)
    for group in groups:
        torch.distributed.all_reduce(t, group=group)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    logger.info("Prewarmed %d process group(s) for grad-norm clipping.", len(groups))
    return len(groups)


def _prewarm_pipeline_stages(stages: list[PipelineStage] | None, device: torch.device | int | str | None) -> int:
    """Run one forward + backward microbatch on every local pipeline stage.

    Each stage's inputs are built from its static ``inputs_meta`` (set by
    ``pipelining.functional`` before the first step): random ids in
    ``[1, vocab)`` for integer inputs, small random activations for floating
    inputs. All ranks of a stage call this together, so FSDP all-gathers and
    expert-parallel dispatch inside the stage see their full groups; different
    stages run concurrently, which is the whole point. The warmup's gradients
    are discarded, the module's train/eval flag is restored and the CPU and
    device RNG states are forked so data order and initialisation after the
    prewarm are unchanged.

    Args:
        stages: Local ``PipelineStage`` objects; None or empty (no PP) is a no-op.
        device: Device for the synthetic inputs.

    Returns:
        The number of stages warmed.
    """
    if not stages:
        logger.info("Skipping pipeline-stage compile prewarm: no pipeline stages.")
        return 0
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    fork_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    )
    warmed = 0
    t0 = time.perf_counter()
    with torch.random.fork_rng(devices=fork_devices):
        for stage in stages:
            submod = getattr(stage, "submod", None)
            metas = getattr(stage, "inputs_meta", None)
            if submod is None or not metas:
                logger.info("Skipping pipeline-stage compile prewarm for a stage without inputs_meta.")
                continue
            vocab = getattr(getattr(submod, "config", None), "vocab_size", None) or 32000
            inputs: list[torch.Tensor] = []
            for meta in metas:
                if meta.is_floating_point():
                    inputs.append(
                        torch.randn(meta.shape, dtype=meta.dtype, device=device).mul_(0.02).requires_grad_(True)
                    )
                else:
                    inputs.append(torch.randint(1, int(vocab), meta.shape, dtype=meta.dtype, device=device))
            was_training = submod.training
            submod.train()
            t_fwd = time.perf_counter()
            out = submod(*inputs)
            tensors = _floating_tensors(out)
            if not tensors:
                raise RuntimeError(
                    "pipeline-stage compile prewarm: the stage produced no floating-point output to backpropagate"
                )
            loss = torch.sum(torch.stack([t.float().sum() for t in tensors]))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_bwd = time.perf_counter()
            loss.backward()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_end = time.perf_counter()
            for p in submod.parameters():
                p.grad = None
            submod.train(was_training)
            del out, tensors, loss, inputs
            logger.info(
                "Pipeline-stage compile prewarm: stage %d forward %.1f s, backward %.1f s.",
                warmed,
                t_bwd - t_fwd,
                t_end - t_bwd,
            )
            warmed += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    logger.info("Pipeline-stage compile prewarm: %d stage(s) warmed in %.1f s.", warmed, time.perf_counter() - t0)
    _log_compile_times()
    return warmed


def _log_compile_times(max_lines: int = 12) -> None:
    """Log torch.compile's per-phase compile-time table (what the prewarm actually paid for)."""
    try:
        from torch._dynamo.utils import compile_times

        table = compile_times(repr="str", aggregate=True)
    except Exception:  # pragma: no cover - dynamo unavailable or API drift
        return
    if table:
        lines = str(table).splitlines()
        logger.info("torch.compile time by phase (aggregate):\n%s", "\n".join(lines[:max_lines]))


def _floating_tensors(out: Any) -> list[torch.Tensor]:  # noqa: ANN401
    """Collect the floating-point tensors of a stage output (tensor, tuple/list, or a ModelOutput-like object)."""
    if torch.is_tensor(out):
        return [out] if out.is_floating_point() else []
    if isinstance(out, (tuple, list)):
        return [t for item in out for t in _floating_tensors(item)]
    if isinstance(out, dict):
        return [t for item in out.values() for t in _floating_tensors(item)]
    found: list[torch.Tensor] = []
    for name in ("logits", "last_hidden_state", "hidden_states"):
        value = getattr(out, name, None)
        if value is not None:
            found.extend(_floating_tensors(value))
    return found
