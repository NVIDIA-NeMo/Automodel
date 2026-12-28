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

"""Model-owned FSDP2, tensor-parallel and activation-checkpointing plan for Dory2.

Activation checkpointing wraps whole layers: a Dory2 layer holds one mixer and no ``self_attn`` / ``mlp`` children
for the default submodule checkpointing to find. For fewer saved activations, use the model's
``checkpoint_group_size`` instead, which checkpoints several layers at a time.

Layers listed in the model's ``fsdp_root_layers`` stay in the root FSDP unit instead of getting their own units. The
root unit gathers them once per step and keeps them unsharded through forward, recompute and backward. The model
requires this for the recurrent block in every data-parallel run with a ``loop_schedule`` (ranks may run different
loop counts, and per-layer units would then issue mismatched collectives); otherwise it saves the recurrent block's
per-loop all-gathers.

Tensor parallelism (:func:`dory2_tensor_parallel_plan`) is Megatron-style:

* attention: ``q_proj`` / ``k_proj`` / ``v_proj`` are column-parallel (each rank owns whole query and KV heads) and
  ``o_proj`` is row-parallel;
* MLP: ``up_proj`` is column-parallel and ``down_proj`` row-parallel;
* the embedding and ``lm_head`` are vocabulary-parallel (the logits are a vocabulary-sharded DTensor);
* GDP mixers, norms and the loop-conditioning modules stay replicated: every rank runs them on the full hidden state.
  (A GDP mixer stacks ``linear_num_householder`` copies of its value and key heads in one projection, so sharding it
  by heads needs a re-ordered checkpoint layout.)

Sequence parallelism is not supported, and the plan requires ``backend.linear="torch"`` without TE quantization.

Context parallelism is set up per batch by the model (``prepare_model_inputs_for_cp``): each rank keeps a contiguous
slice of a packed row, attention exchanges keys and values within each document, and the GDP layers pass their
state between ranks through flash-linear-attention.
"""

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, cast

from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, OffloadPolicy
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import ColwiseParallel, ParallelStyle, RowwiseParallel

from nemo_automodel.components.distributed.mesh_utils import get_flat_mesh
from nemo_automodel.components.distributed.multimodal_fsdp import FrozenMultimodalSharding
from nemo_automodel.components.distributed.optimized_tp_plans import VocabParallelEmbedding
from nemo_automodel.components.distributed.parallelizer import ModelParallelizer

if TYPE_CHECKING:
    from nemo_automodel.components.models.dory2.layers import Dory2Attention
    from nemo_automodel.components.models.dory2.model import Dory2ForCausalLM


class _AttentionTensorParallel(ParallelStyle):
    """Switch a :class:`Dory2Attention`'s Transformer Engine attention to its per-rank heads.

    The projections get ``ColwiseParallel`` / ``RowwiseParallel`` (see :func:`dory2_tensor_parallel_plan`); the torch
    attention paths infer the head counts from the projection outputs.
    """

    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
        """Point the TE attention of ``module`` (if any) at the tensor-parallel group, in place.

        Args:
            module: A :class:`Dory2Attention`.
            device_mesh: 1-D tensor-parallel mesh; its size divides the head counts.

        Returns:
            ``module`` itself, with its TE attention's per-partition GQA groups and tensor-parallel group set.
        """
        te_attn = cast("Dory2Attention", module).te_attn
        if te_attn is not None:
            tp_size = device_mesh.size()
            te_attn.tp_size = tp_size
            te_attn.num_gqa_groups_per_partition = te_attn.num_gqa_groups // tp_size
            te_attn.set_tensor_parallel_group(device_mesh.get_group())
        return module


def _check_recurrent_block_is_root_owned(model: "Dory2ForCausalLM") -> None:
    """Check that every recurrent-block layer is in ``fsdp_root_layers``.

    Args:
        model: The Dory2 model.

    Raises:
        ValueError: Listing the recurrent layers that are missing.
    """
    c = model.config
    owned = set(model.fsdp_root_layers)
    missing = [i for i in range(c.n_input_layers, c.n_input_layers + c.n_recurrent_layers) if i not in owned]
    if missing:
        option = "truncation_depth=1" if model.model.truncation_depth == 1 else "loop_schedule"
        raise ValueError(
            f"{option} with data parallelism needs the recurrent block owned by the root FSDP unit: set "
            f"fsdp_root_layers to cover {c.n_input_layers}-{c.n_input_layers + c.n_recurrent_layers - 1} "
            f"(missing {missing})"
        )


def dory2_tensor_parallel_plan(model: nn.Module) -> dict[str, ParallelStyle]:
    """Tensor-parallel plan of a :class:`Dory2ForCausalLM` (see the module docstring).

    Args:
        model: The (unsharded) Dory2 model; only ``model.config.layer_types`` is read.

    Returns:
        Parallel styles keyed by module path, for ``parallelize_module`` on the tensor-parallel mesh.
    """
    plan: dict[str, ParallelStyle] = {"model.embed_tokens": VocabParallelEmbedding(input_layouts=Replicate())}
    for i, layer_type in enumerate(model.config.layer_types):
        mixer = f"model.layers.{i}.mixer"
        if layer_type == "full_attention":
            plan[mixer] = _AttentionTensorParallel()
            plan.update({f"{mixer}.{name}": ColwiseParallel() for name in ("q_proj", "k_proj", "v_proj")})
            plan[f"{mixer}.o_proj"] = RowwiseParallel()
        elif layer_type == "mlp":
            plan[f"{mixer}.up_proj"] = ColwiseParallel()
            plan[f"{mixer}.down_proj"] = RowwiseParallel()
    plan["lm_head"] = ColwiseParallel(output_layouts=Shard(-1), use_local_output=False)
    return plan


class Dory2ModelParallelizer(ModelParallelizer):
    """FSDP2 plan with Dory2's tensor-parallel plan, whole-layer activation checkpointing and optional root-owned
    layers."""

    def _use_full_layer_activation_checkpointing(self, model: nn.Module) -> bool:
        """Opt into whole-layer activation checkpointing (Dory2 layers have no attention / MLP children to wrap).

        Args:
            model: The model being parallelized (unused).

        Returns:
            Always ``True``.
        """
        return True

    def _validate_tp_mesh(self, model: nn.Module, tp_mesh: DeviceMesh) -> None:
        """Check that Dory2's tensor-parallel plan supports ``model`` on ``tp_mesh``.

        Args:
            model: The Dory2 model (its ``config`` and ``backend`` are read).
            tp_mesh: Tensor-parallel mesh.

        Raises:
            ValueError: If the head counts, the MLP size or the vocabulary are not divisible by the tensor-parallel
                size, or the backend uses non-torch linears or TE quantization.
        """
        tp_size = tp_mesh.size()
        c = model.config
        sizes = {
            "num_attention_heads": c.num_attention_heads,
            "num_key_value_heads": c.num_key_value_heads,
            "intermediate_size": c.intermediate_size,
            "vocab_size": c.vocab_size,
        }
        bad = {name: size for name, size in sizes.items() if size % tp_size}
        if bad:
            raise ValueError(f"Dory2 tensor parallelism needs {bad} divisible by tp_size ({tp_size}).")
        backend = cast("Dory2ForCausalLM", model).backend
        if backend.linear != "torch" or backend.te_quantization is not None:
            raise ValueError("Dory2 tensor parallelism requires backend.linear='torch' without te_fp8 / te_nvfp4.")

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
        """Apply Dory2's tensor-parallel plan and checks, then the shared AC / FSDP2 flow.

        Takes the arguments of :meth:`ModelParallelizer._apply` and forwards them all to it; only the ones below
        are read here.

        Args:
            model: The Dory2 model; parallelized in place.
            device_mesh: Full device mesh with a tensor-parallel dimension and optionally ``cp``.
            mp_policy: Forwarded unchanged.
            offload_policy: Forwarded unchanged.
            sequence_parallel: Must be ``False`` under tensor parallelism.
            activation_checkpointing: Must be ``False`` with the model's ``checkpoint_group_size``.
            tp_shard_plan: Must be ``None`` under tensor parallelism, where it is replaced by
                :func:`dory2_tensor_parallel_plan`; forwarded unchanged otherwise.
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
            The parallelized model.

        Raises:
            ValueError: For ``sequence_parallel=True`` or a custom ``tp_shard_plan`` under tensor parallelism,
                context parallelism without the ``"fla"`` GDP kernel, both activation-checkpointing schemes at once,
                truncation with tensor parallelism, or a loop schedule or truncation with more than one
                data-parallel rank while ``fsdp_root_layers`` misses a recurrent layer.
        """
        dory2 = cast("Dory2ForCausalLM", model)
        truncated = dory2.model.truncation_depth == 1
        if (dory2.loop_schedule is not None or truncated) and get_flat_mesh(device_mesh, "dp").size() > 1:
            _check_recurrent_block_is_root_owned(dory2)
        if activation_checkpointing and dory2.model.checkpoint_group_size:
            raise ValueError("checkpoint_group_size replaces per-layer activation checkpointing: disable one of them")
        if device_mesh[tp_mesh_name].size() > 1:
            if truncated:
                raise ValueError("Dory2 truncation_depth=1 does not support tensor parallelism")
            if sequence_parallel:
                raise ValueError("Dory2 tensor parallelism does not support sequence_parallel=True.")
            if tp_shard_plan is not None:
                raise ValueError("Dory2 uses its model-owned tensor-parallel plan; a custom tp_plan is not supported.")
            tp_shard_plan = dory2_tensor_parallel_plan(model)
        has_cp = "cp" in (device_mesh.mesh_dim_names or ()) and device_mesh["cp"].size() > 1
        if has_cp and dory2.backend.gated_delta_product != "fla":
            raise ValueError("Dory2 context parallelism requires backend.gated_delta_product='fla'")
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
        """FSDP2-shard the layers, keeping ``fsdp_root_layers`` in the root unit.

        Without ``fsdp_root_layers`` (or under pipeline parallelism) this is the shared implementation.

        Args:
            module: The Dory2 model; its non-root layers are wrapped with ``fully_shard`` in place.
            mesh: FSDP (data-parallel) mesh.
            mp_policy: FSDP2 mixed-precision policy.
            offload_policy: FSDP2 offload policy.
            enable_fsdp2_prefetch: Whether to set explicit forward / backward prefetching between the layer units.
            fsdp2_backward_prefetch_depth: Number of preceding layer units prefetched in backward.
            fsdp2_forward_prefetch_depth: Number of following layer units prefetched in forward.
            reshard_after_forward: Reshard policy of the layer units; ``None`` reshards all but the last one.
            frozen_multimodal_sharding: Forwarded to the shared implementation (Dory2 has no multimodal modules).
            ignored_multimodal_params: Forwarded to the shared implementation.

        Returns:
            None. The root unit itself is created by the caller.
        """
        dory2 = cast("Dory2ForCausalLM", module)
        root_layers = frozenset(dory2.fsdp_root_layers)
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
        units = [layer for layer in dory2.model.layers if layer.layer_idx not in root_layers]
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


PARALLELIZER = Dory2ModelParallelizer()

__all__ = ["Dory2ModelParallelizer", "PARALLELIZER", "dory2_tensor_parallel_plan"]
