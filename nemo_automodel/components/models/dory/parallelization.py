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

"""Model-owned FSDP2, tensor-parallel, context-parallel and activation-checkpointing plan for Dory.

Dory's blocks hold a single mixer (attention or MLP) plus the nGPT SLERP update, so the default submodule
checkpointing, which looks for ``self_attn`` / ``mlp`` / norm children, finds nothing to wrap. This plan checkpoints
whole blocks instead: a block saves only its input, and a recurrent block saves one input per loop.

Blocks listed in the model's ``fsdp_root_layers`` stay in the root FSDP unit instead of getting their own units.
The root unit gathers them once per step and keeps them unsharded through forward, recompute and backward. The model
requires it for the recurrent block in every data-parallel run with a ``loop_schedule`` (ranks may run different
numbers of recurrent loops, and per-block units would then issue mismatched collectives), and it saves the per-loop
all-gathers of the recurrent block otherwise.

Tensor parallelism (:func:`dory_tensor_parallel_plan`) is Megatron-style and keeps the fused projection GEMMs:

* attention: each rank owns a contiguous block of query heads and of KV heads: ``q_proj`` / ``g_proj`` / ``k_proj`` /
  ``v_proj`` are column-parallel (``ColwiseParallel``, rows ``Shard(0)``) and the per-channel ``sqk`` / ``s_gate``
  scales are sharded the same way. The forward keeps its single GEMM over the local ``[q; gate; k; v]`` rows (the
  projections remain ``nn.Linear`` modules that can also be called directly); the output-gate norm, which spans all
  heads, all-reduces its sum of squares. ``o_proj`` is row-parallel (``Shard(1)``, output all-reduced).
* MLP: ``gate_proj`` / ``up_proj`` are column-parallel with the ``suv_gate`` / ``suv_up`` scales sharded alike; the
  norm of the intermediate activation all-reduces its sum of squares; ``down_proj`` is row-parallel.
* the embedding and ``lm_head`` (with its per-vocab ``logit_scale``) are vocabulary-parallel; the logits are a
  vocabulary-sharded DTensor.
* the nGPT ``attn_alpha`` / ``mlp_alpha`` vectors are replicated.

Every nGPT renormalization axis stays shard-local under this plan (row norms of column-parallel weights, column norms
of row-parallel weights). Sequence parallelism is not supported, and the plan requires ``backend.linear="torch"``
without TE quantization.

Context parallelism runs packed (THD) sequences through Transformer Engine attention: the batch is load-balanced
across the context-parallel ranks (two chunks per document and rank), full-attention layers exchange K/V
ring-wise (``p2p``) and sliding-window layers all-gather K/V (``all_gather``, the TE communication type that
supports sliding windows). With head exchange, each rank owns one equal-length interval of the global pack.
Full attention exchanges head groups across the pack. Sliding attention exchanges only local window
overlaps. Unpacked (BSHD) inputs raise under context parallelism.
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, OffloadPolicy
from torch.distributed.tensor import Replicate, Shard, distribute_tensor
from torch.distributed.tensor.parallel import ColwiseParallel, ParallelStyle, RowwiseParallel

from nemo_automodel.components.distributed.mesh_utils import get_flat_mesh
from nemo_automodel.components.distributed.multimodal_fsdp import FrozenMultimodalSharding
from nemo_automodel.components.distributed.optimized_tp_plans import VocabParallelEmbedding
from nemo_automodel.components.distributed.parallelizer import ModelParallelizer

if TYPE_CHECKING:
    from nemo_automodel.components.models.dory.model import DoryAttention, DoryForCausalLM


class _MixerTensorParallel(ParallelStyle):
    """Shard a Dory mixer's per-channel scale vectors along dim 0 and switch the mixer to its per-rank shard.

    The column-parallel projections themselves get ``ColwiseParallel`` (see :func:`dory_tensor_parallel_plan`), so
    they stay ``nn.Linear`` modules that can also be called directly. The scales are the per-output-channel vectors
    of those projections (``sqk`` / ``s_gate`` for the query heads, ``suv_gate`` / ``suv_up`` for the MLP
    intermediate dimension) and take the same ``Shard(0)`` layout. Applying the style records the tensor-parallel
    group on the mixer and, for attention, switches the head counts and Transformer Engine attention to the per-rank
    heads.

    Args:
        param_names: Names of the mixer's per-channel scale parameters.
        is_attention: Whether the mixer is a :class:`DoryAttention` (else a :class:`DoryMLP`).
    """

    def __init__(self, param_names: tuple[str, ...], is_attention: bool) -> None:
        """Record the scale parameters to shard and the mixer kind.

        Args:
            param_names: Names of the mixer's per-channel scale parameters (1-D ``[q_size]`` or ``[intermediate]``).
            is_attention: Whether the mixer is a :class:`DoryAttention` (its head counts then become per-rank).
        """
        super().__init__()
        self.param_names = param_names
        self.is_attention = is_attention

    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
        """Shard the scales and switch ``module`` to its per-rank shard, in place.

        Args:
            module: A :class:`DoryAttention` or :class:`DoryMLP` mixer with full (unsharded) scale parameters.
            device_mesh: 1-D tensor-parallel mesh; its size must divide the head counts (attention).

        Returns:
            ``module`` itself, mutated: each scale is replaced by a ``Shard(0)`` DTensor parameter (rank ``r`` owns
            the ``r``-th contiguous block of channels, matching its column-parallel projection rows), ``tp_group`` is
            set, and for attention ``num_heads`` / ``num_kv_heads`` / ``q_size`` / ``kv_size`` (and the TE attention
            module's GQA groups) become per-rank values.
        """
        for name in self.param_names:
            param = module.get_parameter(name)
            sharded = distribute_tensor(param, device_mesh, [Shard(0)], src_data_rank=self.src_data_rank)
            module.register_parameter(name, nn.Parameter(sharded, requires_grad=param.requires_grad))
        tp_size = device_mesh.size()
        module.tp_group = device_mesh.get_group()
        if self.is_attention:
            attention = cast("DoryAttention", module)
            attention.num_heads //= tp_size
            attention.num_kv_heads //= tp_size
            attention.q_size //= tp_size
            attention.kv_size //= tp_size
            te_attn = attention.te_attn
            if te_attn is not None:
                te_attn.tp_size = tp_size
                te_attn.num_gqa_groups_per_partition = te_attn.num_gqa_groups // tp_size
                te_attn.set_tensor_parallel_group(attention.tp_group)
        return module


def _check_recurrent_block_is_root_owned(dory: "DoryForCausalLM") -> None:
    """Check that every recurrent block is in ``fsdp_root_layers``.

    Args:
        dory: The Dory model.

    Raises:
        ValueError: Listing the recurrent blocks that are missing.
    """
    c = dory.config
    owned = set(dory.fsdp_root_layers)
    missing = [i for i in range(c.n_input_layers, c.n_input_layers + c.n_recurrent_layers) if i not in owned]
    if missing:
        raise ValueError(
            "loop_schedule with data parallelism needs the recurrent block owned by the root FSDP unit: set "
            f"fsdp_root_layers to cover {c.n_input_layers}-{c.n_input_layers + c.n_recurrent_layers - 1} "
            f"(missing {missing})"
        )


def dory_tensor_parallel_plan(model: nn.Module) -> dict[str, ParallelStyle]:
    """Tensor-parallel plan of a :class:`DoryForCausalLM` (see the module docstring).

    Args:
        model: The (unsharded) Dory model; only ``model.config.layer_types`` is read.

    Returns:
        Parallel styles keyed by module path (``backbone.embeddings``, every mixer and its projections, ``lm_head``),
        for ``parallelize_module`` on the tensor-parallel mesh.
    """
    plan: dict[str, ParallelStyle] = {"backbone.embeddings": VocabParallelEmbedding(input_layouts=Replicate())}
    for i, layer_type in enumerate(model.config.layer_types):
        mixer = f"backbone.layers.{i}.mixer"
        if layer_type == "mlp":
            column, row, scales = ("gate_proj", "up_proj"), "down_proj", ("suv_gate", "suv_up")
        else:
            column, row, scales = ("q_proj", "g_proj", "k_proj", "v_proj"), "o_proj", ("sqk", "s_gate")
        plan[mixer] = _MixerTensorParallel(scales, is_attention=layer_type != "mlp")
        plan.update({f"{mixer}.{name}": ColwiseParallel() for name in column})
        plan[f"{mixer}.{row}"] = RowwiseParallel()
    # ColwiseParallel shards every parameter of the head along dim 0: the weight rows and the per-vocab logit_scale.
    plan["lm_head"] = ColwiseParallel(output_layouts=Shard(-1), use_local_output=False)
    return plan


def _configure_context_parallel_attention(model: nn.Module, cp_mesh: DeviceMesh) -> None:
    """Configure packed attention for the requested context-parallel layout.

    Args:
        model: The Dory model, modified in place. Contiguous blocks use explicit halo and head exchanges
            around local TE attention. The default layout uses TE's built-in context parallelism.
        cp_mesh: 1-D context-parallel mesh.

    Returns:
        None.

    Raises:
        ValueError: If attention is not Transformer Engine or the heads cannot be split evenly for head exchange.
    """
    dory = cast("DoryForCausalLM", model)
    if dory.backend.attn != "te":
        raise ValueError(
            "Dory context parallelism requires Transformer Engine attention (backend.attn='te') and packed sequences."
        )
    cp_group = cp_mesh.get_group()
    if dory.head_exchange_cp:
        size = cp_mesh.size()
        if dory.config.num_attention_heads % size or dory.config.num_key_value_heads % size:
            raise ValueError("The CP size for head exchange must evenly divide both query and key/value heads")
        dory.head_exchange_group = cp_group
        for layer in dory.backbone.layers:
            if layer.is_attention:
                attention = cast("DoryAttention", layer.mixer)
                attention.head_exchange_group = cp_group
                attention.cp_size = size
                if attention.window is None:
                    attention.te_attn = attention._make_te_attention(size)
                    if dory.pair_group is not None:
                        attention.paired_te_attn = attention._make_te_attention(2 * size)
        return
    cp_ranks = dist.get_process_group_ranks(cp_group)
    cp_stream = torch.cuda.Stream()
    for layer in dory.backbone.layers:
        if not layer.is_attention:
            continue
        attention = cast("DoryAttention", layer.mixer)
        if attention.te_attn is None:  # created for every attention block when backend.attn == "te"
            raise ValueError("Dory context parallelism requires Transformer Engine attention (backend.attn='te').")
        # TE context parallelism supports sliding windows with the all-gather and all-to-all exchanges only.
        cp_comm_type = "all_gather" if attention.window is not None else "p2p"
        attention.te_attn.set_context_parallel_group(cp_group, cp_ranks, cp_stream, cp_comm_type=cp_comm_type)
        attention.cp_size = cp_mesh.size()


class DoryModelParallelizer(ModelParallelizer):
    """FSDP2 plan with Dory's tensor- and context-parallel plans, whole-block activation checkpointing and optional
    root-owned blocks."""

    def _use_full_layer_activation_checkpointing(self, model: nn.Module) -> bool:
        """Opt into whole-block activation checkpointing (Dory blocks have no attention / MLP children to wrap).

        Args:
            model: The model being parallelized (unused).

        Returns:
            Always ``True``.
        """
        return True

    def _validate_tp_mesh(self, model: nn.Module, tp_mesh: DeviceMesh) -> None:
        """Check that Dory's tensor-parallel plan supports ``model`` on ``tp_mesh``.

        Args:
            model: The Dory model (its ``config`` and ``backend`` are read).
            tp_mesh: Tensor-parallel mesh.

        Returns:
            None.

        Raises:
            ValueError: If the head counts are not divisible by the tensor-parallel size, or the backend uses
                non-torch linears or TE quantization.
        """
        tp_size = tp_mesh.size()
        config = model.config
        if config.num_attention_heads % tp_size or config.num_key_value_heads % tp_size:
            raise ValueError(
                f"Dory tensor parallelism splits whole heads: num_attention_heads ({config.num_attention_heads}) and "
                f"num_key_value_heads ({config.num_key_value_heads}) must be divisible by tp_size ({tp_size})."
            )
        backend = cast("DoryForCausalLM", model).backend
        if backend.linear != "torch" or backend.te_quantization is not None:
            raise ValueError("Dory tensor parallelism requires backend.linear='torch' without te_fp8 / te_nvfp4.")

    def _apply(
        self,
        model: nn.Module,
        device_mesh: DeviceMesh,
        mp_policy: MixedPrecisionPolicy | None = None,
        offload_policy: OffloadPolicy | None = None,
        sequence_parallel: bool = False,
        activation_checkpointing: bool = False,
        tp_shard_plan: dict[str, ParallelStyle] | str | None = None,
        dp_replicate_mesh_name: str = "dp_replicate",
        dp_shard_cp_mesh_name: str = "dp_shard_cp",
        tp_mesh_name: str = "tp",
        enable_async_tensor_parallel: bool = False,
        enable_compile: bool = False,
        enable_fsdp2_prefetch: bool = True,
        fsdp2_backward_prefetch_depth: int = 2,
        fsdp2_forward_prefetch_depth: int = 1,
        reshard_after_forward: bool | None = None,
        # The base annotation is distributed.config.ActivationCheckpointingScope, which that module does not export.
        activation_checkpointing_scope: str | Sequence[str] | None = "all",
        frozen_multimodal_sharding: FrozenMultimodalSharding = "root",
        reapply_trainability: Callable[[nn.Module], None] | None = None,
    ) -> nn.Module:
        """Apply Dory's tensor- and context-parallel plans, then the shared AC / FSDP2 flow.

        Takes the arguments of :meth:`ModelParallelizer._apply` and forwards them all to it; only the ones below
        are read here.

        Args:
            model: The Dory model; parallelized in place.
            device_mesh: Full device mesh with (at least) a tensor-parallel dimension and optionally ``cp``.
            mp_policy: Forwarded unchanged.
            offload_policy: Forwarded unchanged.
            sequence_parallel: Must be ``False`` under tensor parallelism.
            activation_checkpointing: Forwarded unchanged.
            tp_shard_plan: Must be ``None`` under tensor parallelism, where it is replaced by
                :func:`dory_tensor_parallel_plan`; forwarded unchanged otherwise.
            dp_replicate_mesh_name: Forwarded unchanged.
            dp_shard_cp_mesh_name: Forwarded unchanged.
            tp_mesh_name: Name of the tensor-parallel dimension of ``device_mesh``.
            enable_async_tensor_parallel: Forwarded unchanged.
            enable_compile: Forwarded unchanged.
            enable_fsdp2_prefetch: Forwarded unchanged.
            fsdp2_backward_prefetch_depth: Forwarded unchanged.
            fsdp2_forward_prefetch_depth: Forwarded unchanged.
            reshard_after_forward: Forwarded unchanged.
            activation_checkpointing_scope: Forwarded unchanged.
            frozen_multimodal_sharding: Forwarded unchanged.
            reapply_trainability: Forwarded unchanged.

        Returns:
            The parallelized model (parameters become DTensors, sharded over the tensor-parallel and FSDP meshes).

        Raises:
            ValueError: For ``sequence_parallel=True`` or a custom ``tp_shard_plan`` under tensor parallelism, context
                parallelism without Transformer Engine attention, or a ``loop_schedule`` with more than one
                data-parallel rank while ``fsdp_root_layers`` misses a recurrent block.
        """
        dory = cast("DoryForCausalLM", model)
        if dory.loop_schedule is not None and get_flat_mesh(device_mesh, "dp").size() > 1:
            _check_recurrent_block_is_root_owned(dory)
        if device_mesh[tp_mesh_name].size() > 1:
            if dory.head_exchange_cp and "cp" in (device_mesh.mesh_dim_names or ()) and device_mesh["cp"].size() > 1:
                raise ValueError("Head exchange uses the full local projection and requires tp_size=1")
            if sequence_parallel:
                raise ValueError("Dory tensor parallelism does not support sequence_parallel=True.")
            if tp_shard_plan is not None:
                raise ValueError("Dory uses its model-owned tensor-parallel plan; a custom tp_plan is not supported.")
            tp_shard_plan = dory_tensor_parallel_plan(model)
        if "cp" in (device_mesh.mesh_dim_names or ()) and device_mesh["cp"].size() > 1:
            if dory.pair_full_attention_min_delta is not None:
                cp = device_mesh["cp"].size()
                pair_mesh = get_flat_mesh(device_mesh, dp_shard_cp_mesh_name)
                if pair_mesh.size() != 2 * cp:
                    raise ValueError("Paired full attention requires exactly two data shards per replica")
                kv = dory.config.num_key_value_heads
                if dory.config.num_attention_heads % (2 * cp) or (kv != cp and kv % (2 * cp)):
                    raise ValueError(
                        "Paired full attention requires even query head splits and one or even KV heads per CP rank"
                    )
                dory.pair_group = pair_mesh.get_group()
            _configure_context_parallel_attention(model, device_mesh["cp"])
        return super()._apply(
            model=model,
            device_mesh=device_mesh,
            mp_policy=mp_policy,
            offload_policy=offload_policy,
            sequence_parallel=sequence_parallel,
            activation_checkpointing=activation_checkpointing,
            tp_shard_plan=tp_shard_plan,
            dp_replicate_mesh_name=dp_replicate_mesh_name,
            dp_shard_cp_mesh_name=dp_shard_cp_mesh_name,
            tp_mesh_name=tp_mesh_name,
            enable_async_tensor_parallel=enable_async_tensor_parallel,
            enable_compile=enable_compile,
            enable_fsdp2_prefetch=enable_fsdp2_prefetch,
            fsdp2_backward_prefetch_depth=fsdp2_backward_prefetch_depth,
            fsdp2_forward_prefetch_depth=fsdp2_forward_prefetch_depth,
            reshard_after_forward=reshard_after_forward,
            activation_checkpointing_scope=activation_checkpointing_scope,
            frozen_multimodal_sharding=frozen_multimodal_sharding,
            reapply_trainability=reapply_trainability,
        )

    def _apply_fsdp_sharding(
        self,
        module: nn.Module,
        mesh: DeviceMesh,
        mp_policy: MixedPrecisionPolicy | None,
        offload_policy: OffloadPolicy | None = None,
        enable_fsdp2_prefetch: bool = True,
        fsdp2_backward_prefetch_depth: int = 2,
        fsdp2_forward_prefetch_depth: int = 1,
        reshard_after_forward: bool | None = None,
        frozen_multimodal_sharding: FrozenMultimodalSharding = "root",
        ignored_multimodal_params: set[nn.Parameter] | None = None,
    ) -> None:
        """FSDP2-shard the blocks, keeping ``fsdp_root_layers`` in the root unit.

        Without ``fsdp_root_layers`` (or under pipeline parallelism) this is the shared implementation.

        Args:
            module: The Dory model; its non-root blocks are wrapped with ``fully_shard`` in place.
            mesh: FSDP (data-parallel) mesh.
            mp_policy: FSDP2 mixed-precision policy.
            offload_policy: FSDP2 offload policy.
            enable_fsdp2_prefetch: Whether to set explicit forward / backward prefetching between the block units.
            fsdp2_backward_prefetch_depth: Number of preceding block units prefetched in backward.
            fsdp2_forward_prefetch_depth: Number of following block units prefetched in forward.
            reshard_after_forward: Reshard policy of the block units; ``None`` reshards all but the last one.
            frozen_multimodal_sharding: Forwarded to the shared implementation (Dory has no multimodal modules).
            ignored_multimodal_params: Forwarded to the shared implementation.

        Returns:
            None. The root unit itself is created by the caller.
        """
        dory = cast("DoryForCausalLM", module)
        root_layers = frozenset(dory.fsdp_root_layers)
        pp = "pp" in (mesh.mesh_dim_names or ()) and mesh["pp"].size() > 1
        if not root_layers or pp:
            return super()._apply_fsdp_sharding(
                module,
                mesh,
                mp_policy,
                offload_policy,
                enable_fsdp2_prefetch,
                fsdp2_backward_prefetch_depth,
                fsdp2_forward_prefetch_depth,
                reshard_after_forward,
                frozen_multimodal_sharding,
                ignored_multimodal_params,
            )
        units = [layer for layer in dory.backbone.layers if layer.layer_idx not in root_layers]
        for i, layer in enumerate(units):
            self._fully_shard_module(
                layer,
                mesh=mesh,
                mp_policy=mp_policy,
                reshard_after_forward=(
                    reshard_after_forward if reshard_after_forward is not None else i < len(units) - 1
                ),
                offload_policy=offload_policy,
            )
        if not enable_fsdp2_prefetch or reshard_after_forward is False:
            return
        # fully_shard turned every unit into an FSDPModule in place.
        fsdp_units = [cast(FSDPModule, unit) for unit in units]
        for i, unit in enumerate(fsdp_units):
            forward = fsdp_units[i + 1 : i + 1 + fsdp2_forward_prefetch_depth]
            backward = fsdp_units[max(0, i - fsdp2_backward_prefetch_depth) : i][::-1]
            if forward:
                unit.set_modules_to_forward_prefetch(forward)
            if backward:
                unit.set_modules_to_backward_prefetch(backward)


PARALLELIZER = DoryModelParallelizer()

__all__ = ["DoryModelParallelizer", "PARALLELIZER", "dory_tensor_parallel_plan"]
