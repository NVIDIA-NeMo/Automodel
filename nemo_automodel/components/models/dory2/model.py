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

# Provenance: the forward follows the Dory2.0 model of vLLM (Apache License 2.0, Copyright contributors to the vLLM
# project and NVIDIA), vllm-project/vllm#69214 at shan18/vllm@46aa641c55ba7f2462039409f367bfa9d524805c,
# ``vllm/model_executor/models/dory2.py`` and ``vllm/model_executor/layers/mamba/gdn/gated_delta_product.py``.

"""Dory2.0: a looped hybrid of gated delta product (GDP), attention and MLP layers, with looped-training support.

Dory2.0 (``nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16``) stacks one pre-norm residual sublayer per entry of
``config.layer_types``: a GDP mixer (``"linear_attention"``), grouped-query attention without positional embedding
(``"full_attention"``) or a squared-ReLU MLP (``"mlp"``). The layers form an input, a recurrent and an output block.
The recurrent block runs ``num_loops`` times on a latent state:

* the state starts as the input block's output ``h``; loop ``t`` runs the recurrent block on ``state + h``, from the
  second loop on through a loop-conditioned RMSNorm entry plus a conditioned mix of ``h``;
* the state then moves toward the block's output by ``sigmoid(W x + b) * softplus(base_alpha_raw)`` (``x`` is the
  loop input), followed by a conditioned exit gate (open on the first loop, closed at init on later loops);
* every recurrent- and output-block layer is conditioned (AdaLN scale and shift, a gated low-rank adapter and an
  output gate) on a vector of the loop's progress and the loop budget.

The loop count can change between forwards. Packed documents can also use different recurrence depths with
gradients through every executed loop.

All layers work on a flat token stream ``[tokens, hidden]`` with the sequence boundaries ``cu_seqlens``: packed THD
batches arrive in that form, padded batches are flattened to their valid tokens and document-id batches are split
at their document boundaries. Kernels come from ``BackendConfig``: ``gated_delta_product`` (``"fla"`` or ``"torch"``,
see :mod:`.gdp`), ``attn`` (``"te"`` or ``"sdpa"``), ``linear`` (``"torch"`` or ``"te"``, with optional FP8) and
``compile_norm`` (fused element-wise math).

Parameter names match the Hugging Face checkpoint, so it loads without a state-dict adapter.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel

from nemo_automodel.components.distributed.activation_checkpointing import (
    CheckpointInputOffload,
    unwrap_checkpoint_wrapper,
)
from nemo_automodel.components.models.common import BackendConfig, LMHead, slice_logits_to_keep
from nemo_automodel.components.models.common.hf_checkpointing_mixin import HFCheckpointingMixin
from nemo_automodel.components.models.common.packing import PackedMaskType
from nemo_automodel.components.models.common.tie_word_embeddings import (
    TieSupport,
    reject_unsupported_tie_word_embeddings,
)
from nemo_automodel.components.models.common.utils import wait_for_collective
from nemo_automodel.components.models.dory.model import LoopSchedule, _fp8_recipe, parse_layer_ids
from nemo_automodel.components.models.dory2.config import Dory2Config
from nemo_automodel.components.models.dory2.layers import (
    Dory2DecoderLayer,
    Dory2GatedDeltaProduct,
    Dory2LoopConditioner,
    Dory2LoopSeam,
    Dory2RMSNorm,
    Dory2StateUpdate,
    ZeroInitLinear,
)
from nemo_automodel.components.models.dory2.mixed_depth import _MixedDepth
from nemo_automodel.components.models.dory2.parallelization import PARALLELIZER
from nemo_automodel.components.models.dory2.streams import (
    Dory2Cache,
    _current_context_parallel,
    _document_ids,
    _Generation,
    _rows_stream,
    _scatter_rows,
    _shard_batch_for_cp,
    _Stream,
    _thd_stream,
)
from nemo_automodel.components.training.loop_schedule import LoopScheduled

if TYPE_CHECKING:
    pass

__all__ = ["Dory2Cache", "Dory2ForCausalLM", "LoopSchedule"]


class Dory2Model(nn.Module):
    """Embedding, the input / recurrent / output blocks, the final norm and the loop modules."""

    def __init__(
        self,
        config: Dory2Config,
        backend: BackendConfig,
        *,
        checkpoint_group_size: int = 0,
        checkpoint_free_layers: int = 0,
        checkpoint_input_offload: CheckpointInputOffload | None = None,
    ) -> None:
        """Create the modules.

        Args:
            config: Model configuration.
            backend: Kernel selection, passed to every layer.
            checkpoint_group_size: See :class:`Dory2ForCausalLM`.
            checkpoint_free_layers: See :class:`Dory2ForCausalLM`.
            checkpoint_input_offload: Shared pinned budget for the model's checkpoint inputs.
        """
        super().__init__()
        self.config = config
        self.checkpoint_group_size = checkpoint_group_size
        self.checkpoint_free_layers = checkpoint_free_layers
        self._checkpoint_input_offload = checkpoint_input_offload
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Dory2DecoderLayer(config, i, backend) for i in range(config.num_hidden_layers)])
        self.norm_f = Dory2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.loop_conditioner = Dory2LoopConditioner(config.loop_conditioning_hidden_size)
        self.loop_seam = Dory2LoopSeam(config)
        self.state_update = Dory2StateUpdate(config)

    def loop_conditions(self, num_loops: int) -> torch.Tensor:
        """Conditioning vectors of a ``num_loops``-loop forward.

        Row ``t < num_loops`` conditions loop ``t`` (progress ``(t + 1) / num_loops``), row ``num_loops`` the output
        block (progress 1); the budget of every row is ``min(num_loops, max_loops) / max_loops``. Recomputed from the
        weights on every forward, so they are differentiable.

        Args:
            num_loops: Recurrent loops of the forward.

        Returns:
            Tensor of shape [num_loops + 1, cond_dim] in the parameter dtype.
        """
        max_loops = self.config.loop_conditioning_max_loops
        device = self.loop_conditioner.mlp[0].weight.device
        progress = torch.tensor(
            [(t + 1) / num_loops for t in range(num_loops)] + [1.0], device=device, dtype=torch.float32
        )
        budget = torch.full_like(progress, min(num_loops, max_loops) / max_loops)
        return self.loop_conditioner(progress, budget)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        stream: _Stream,
        num_loops: int | None = None,
        output_hidden_states: bool = False,
        document_num_loops: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
        """Input block, ``num_loops`` recurrent loops, output block and final norm.

        Args:
            inputs_embeds: Tensor of shape [tokens, hidden].
            stream: Layout of the token stream.
            num_loops: Recurrent loops; ``None`` uses ``config.n_recurrent_loops``.
            output_hidden_states: Whether to return layer outputs.
            document_num_loops: Packed document loop counts, if supplied.

        Returns:
            The final hidden states of shape [tokens, hidden] and, if requested, the tuple of layer (or checkpoint
            group) outputs, else None.

        Raises:
            ValueError: If ``num_loops < 1``, or ``checkpoint_group_size`` is set in training while the trainer's
                activation checkpointing also wraps layers.
        """
        if (
            self.checkpoint_group_size
            and self.training
            and any(unwrap_checkpoint_wrapper(m) is not m for m in self.modules())
        ):
            raise ValueError(
                "checkpoint_group_size replaces per-layer activation checkpointing: disable the trainer's "
                "activation checkpointing"
            )
        c = self.config
        layout = None
        if document_num_loops is not None:
            layout = _MixedDepth.from_documents(stream, document_num_loops)
            num_loops = layout.groups[0].loops
        num_loops = c.n_recurrent_loops if num_loops is None else int(num_loops)
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        n_in, n_rec = c.n_input_layers, c.n_recurrent_layers
        all_hidden = [] if output_hidden_states and layout is None else None
        # Dory2DecoderLayers, possibly inside the trainer's checkpoint wrappers (which forward attribute access).
        layers = cast(list[Dory2DecoderLayer], list(self.layers))
        input_h = self._run_segment(layers[:n_in], inputs_embeds, stream, None, 0, all_hidden)
        if layout is not None and len(layout.groups) > 1:
            h = self._run_document_loops(layers[n_in : n_in + n_rec], layers[n_in + n_rec :], input_h, layout)
        else:
            conds = self.loop_conditions(num_loops)
            state = input_h
            for loop in range(num_loops):
                entry = state + input_h
                x = entry if loop == 0 else self.loop_seam.entry(entry, input_h, conds[loop])
                x = self._run_segment(
                    layers[n_in : n_in + n_rec], x, stream, conds[loop], loop * c.num_hidden_layers, all_hidden
                )
                state = self.loop_seam.exit(state, self.state_update(state, x, entry), conds[loop], loop)
            if num_loops == 1 and torch.is_grad_enabled():
                # Keep the entry-head gradients present even on ranks that execute only one loop.
                touch = self.loop_seam.entry(state[:1], input_h[:1], conds[0]).sum()
                state = state + 0.0 * touch
            h = self._run_segment(layers[n_in + n_rec :], state, stream, conds[num_loops], 0, all_hidden)
        hidden = tuple(all_hidden) if all_hidden is not None else () if output_hidden_states else None
        return self.norm_f(h), hidden

    def _run_document_loops(
        self,
        recurrent_layers: list[Dory2DecoderLayer],
        output_layers: list[Dory2DecoderLayer],
        input_h: torch.Tensor,
        layout: _MixedDepth,
    ) -> torch.Tensor:
        """Run recurrence on the active prefix and return states in source order.

        Args:
            recurrent_layers: Root-owned recurrent layers in execution order.
            output_layers: Output layers in execution order.
            input_h: Local BF16 or FP32 activations of shape [tokens, hidden], in source row order.
                Read-only. Reordering allocates new storage when needed.
            layout: Local token grouping on the same device, with conditioning indexed by depth.

        Returns:
            Final activations of shape [tokens, hidden] on the input device and in the input dtype.
            Active and finished slices initially share the current state's storage. Finished slices
            remain on the graph until concatenation so every executed recurrent loop receives gradients.
        """
        if layout.order is not None:
            input_h = input_h.index_select(0, layout.order)
        depths = tuple(group.loops for group in layout.groups)
        conditions = tuple(self.loop_conditions(depth) for depth in depths)
        active = len(depths)
        tokens = input_h.shape[0]
        full_stream = stream = layout.prefix_stream(active)
        state = input_h
        finished = []
        for loop in range(depths[0]):
            if loop == depths[active - 1]:
                active -= 1
                tokens -= layout.groups[active].tokens
                # The finished group's state remains on the graph and is used by the output block.
                finished.append(state[tokens:])
                state = state[:tokens]
                stream = layout.prefix_stream(active)
            initial = input_h[:tokens]
            entry = state + initial
            cond = tuple(table[loop] for table in conditions[:active])
            sizes = stream.conditioning_group_sizes
            if loop == 0:
                x = entry
            elif active == 1:
                x = self.loop_seam.entry(entry, initial, cond[0])
            else:
                x = torch.cat(
                    [
                        self.loop_seam.entry(part, residual, c)
                        for part, residual, c in zip(entry.split(sizes), initial.split(sizes), cond, strict=True)
                    ]
                )
            x = self._run_segment(recurrent_layers, x, stream, cond[0] if active == 1 else torch.stack(cond), 0, None)
            updated = self.state_update(state, x, entry)
            if active == 1:
                state = self.loop_seam.exit(state, updated, cond[0], loop)
            else:
                state = torch.cat(
                    [
                        self.loop_seam.exit(old, new, c, loop)
                        for old, new, c in zip(state.split(sizes), updated.split(sizes), cond, strict=True)
                    ]
                )

        state = torch.cat([state, *reversed(finished)])
        cond = torch.stack([table[-1] for table in conditions])
        h = self._run_segment(output_layers, state, full_stream, cond, 0, None)
        return h if layout.inverse_order is None else h.index_select(0, layout.inverse_order)

    def _run_segment(
        self,
        layers: list[Dory2DecoderLayer],
        h: torch.Tensor,
        stream: _Stream,
        cond: torch.Tensor | None,
        slot_offset: int,
        all_hidden: list[torch.Tensor] | None,
    ) -> torch.Tensor:
        """Run consecutive layers of one segment (input block, one recurrent loop or output block).

        With ``checkpoint_group_size = k > 0`` (training), every ``k`` consecutive layers form one activation
        checkpoint, so only one input per group stays resident. Layers with ``layer_idx >= num_hidden_layers -
        checkpoint_free_layers`` are never checkpointed.

        Args:
            layers: The segment's layers in execution order.
            h: Tensor of shape [tokens, hidden].
            stream: Layout of the token stream.
            cond: Conditioning vector of the segment, or None for the input block.
            slot_offset: Added to each layer's index to select its cache slot.
            all_hidden: Optional list that layer (or checkpoint group) outputs are appended to.

        Returns:
            Tensor with the shape of ``h``.
        """
        group_size = self.checkpoint_group_size
        if group_size <= 0 or not (self.training and torch.is_grad_enabled()):
            for layer in layers:
                h = layer(h, stream, cond, layer.layer_idx + slot_offset)
                if all_hidden is not None:
                    all_hidden.append(h)
            return h
        from torch.utils.checkpoint import checkpoint

        def run_group(x: torch.Tensor, group: list[Dory2DecoderLayer], c: torch.Tensor | None) -> torch.Tensor:
            """Run ``group`` on ``x`` of shape [tokens, hidden] with the conditioning vector ``c`` of shape
            [cond_dim] (or None); returns [tokens, hidden]."""
            for layer in group:
                x = layer(x, stream, c, layer.layer_idx + slot_offset)
            return x

        first_free = len(self.layers) - self.checkpoint_free_layers
        offload = self._checkpoint_input_offload
        for start in range(0, len(layers), group_size):
            group = layers[start : start + group_size]
            if all(layer.layer_idx >= first_free for layer in group):
                h = run_group(h, group, cond)
            else:
                with offload.save(h) if offload is not None else nullcontext():
                    h = checkpoint(run_group, h, group, cond, use_reentrant=False)
            if all_hidden is not None:
                all_hidden.append(h)
        return h


# ---------------------------------------------------------------------------------------------------
# Causal LM
# ---------------------------------------------------------------------------------------------------


class Dory2PreTrainedModel(PreTrainedModel):
    """Hugging Face base class of Dory2: configuration class and weight initialization."""

    config_class = Dory2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Dory2DecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_sdpa = True

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize the parameters ``module`` owns directly, skipping those loaded from a checkpoint.

        Projections and embeddings are drawn from ``N(0, initializer_range)``. The loop-conditioning heads, the seam
        and the adapter gates (:class:`ZeroInitLinear`) start at zero, which makes every modulation the identity and
        closes the exit gates of the loops after the first; ``softplus(0) * sigmoid(0)`` is the initial state-update
        step.

        Args:
            module: A submodule visited by ``post_init``.
        """
        from transformers import initialization as init

        std = self.config.initializer_range
        if isinstance(module, ZeroInitLinear):
            init.zeros_(module.weight)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, Dory2StateUpdate):
            init.zeros_(module.base_alpha_raw)
        elif isinstance(module, Dory2GatedDeltaProduct):
            init.ones_(module.dt_bias)
            init.zeros_(module.A_log)
            init.ones_(module.norm.weight)
        elif isinstance(module, Dory2RMSNorm):
            init.ones_(module.weight)
        elif isinstance(module, nn.Embedding):
            init.normal_(module.weight, 0.0, std)
        elif isinstance(module, (nn.Linear, nn.Conv1d)):
            init.normal_(module.weight, 0.0, std)
            if module.bias is not None:
                init.zeros_(module.bias)


class Dory2ForCausalLM(HFCheckpointingMixin, Dory2PreTrainedModel, GenerationMixin, LoopScheduled):
    """Dory2.0 causal LM.

    Args:
        config: The model configuration.
        backend: Kernel selection (see the module docstring). ``None`` uses SDPA, torch linears and the torch GDP
            reference.
        loop_schedule: Training only. Per-step loop count, drawn by the trainer and passed to the step's training
            forwards as ``num_loops`` (see :class:`~nemo_automodel.components.training.loop_schedule.LoopScheduled`;
            in YAML, a block with ``_target_: nemo_automodel.components.models.dory2.LoopSchedule``). ``None`` always
            runs ``config.n_recurrent_loops`` loops.
        checkpoint_group_size: Training only. Every ``checkpoint_group_size`` consecutive layers of a segment form one
            activation checkpoint (``0`` disables it). Replaces the trainer's per-layer activation checkpointing.
        checkpoint_free_layers: Training only. The last ``checkpoint_free_layers`` layers are never checkpointed.
        max_pinned_checkpoint_bytes: Maximum live pinned CPU bytes for activations and conditioning saved by the
            model's grouped checkpoints across all outstanding forwards on this rank. Zero (the default) uses
            accelerator storage. Eligible tensors stay on the accelerator once the budget is exhausted. Copies
            occur on the execution stream and inputs are restored when checkpoint replay requests them.
        gdp_workspace_tokens: Soft token limit per GDP call in local packed training. Splits at physical
            document boundaries, from ``cu_seqlens_padded`` when supplied for THD or the per-token IDs of
            multi-document rows. An oversized document runs intact. Zero keeps the whole-pack path.
        fsdp_root_layers: Layers (``"14-37"``, ``"0,2,4-7"`` or a list of ids) that stay in the root FSDP unit instead
            of their own units. Must cover the recurrent block in every data-parallel run with a ``loop_schedule``:
            ranks may draw different loop counts, and per-layer units would then issue mismatched collectives.
            Also required when passing packed document depths under FSDP2.
        logits_dtype: Dtype of the logits (see :class:`~nemo_automodel.components.models.common.lm_head.LMHead`).
            ``None`` keeps the weight dtype.
    """

    tie_word_embeddings_support: TieSupport = TieSupport.UNTIED_ONLY
    # Packed rows arrive with per-token document ids (``attention_mask`` / ``_packed_seq_ids``), which split them.
    packed_mask_type: PackedMaskType = "document_ids"
    # The model shards context-parallel batches itself and runs every layer type on its slice (see
    # prepare_model_inputs_for_cp), so any attention backend works and packing needs no per-document CP alignment.
    _owns_cp_attention: bool = True
    # Transformer Engine modules carry an ``_extra_state`` buffer that HF checkpoints do not store.
    _keys_to_ignore_on_load_missing = [r"\._extra_state$"]

    @dataclass(frozen=True)
    class ModelCapabilities:
        """Declared parallelism capabilities for this model class."""

        # Model-owned plan in parallelization.py: attention and MLP layers are sharded, GDP layers run replicated.
        supports_tp: bool = True
        # Block-diagonal CP over packed rows with document ids; GDP state passes between ranks through fla.
        supports_cp: bool = True
        supports_pp: bool = False
        supports_ep: bool = False
        supports_thd: bool = True

    def __init__(
        self,
        config: Dory2Config,
        backend: BackendConfig | None = None,
        *,
        loop_schedule: LoopSchedule | None = None,
        checkpoint_group_size: int = 0,
        checkpoint_free_layers: int = 0,
        max_pinned_checkpoint_bytes: int = 0,
        gdp_workspace_tokens: int = 0,
        fsdp_root_layers: str | int | Sequence[int | str] | None = None,
        logits_dtype: torch.dtype | None = None,
    ) -> None:
        """Build the model; the arguments are documented on the class.

        Raises:
            NotImplementedError: If ``config`` ties the word embeddings.
            ValueError: For an invalid ``config`` (checked again here, since overrides can follow its own checks),
                negative checkpoint options, a pinned input budget without grouped checkpointing, an invalid GDP workspace size,
                or unparsable ``fsdp_root_layers``.
        """
        reject_unsupported_tie_word_embeddings(type(self), config)
        config.validate_layer_type()
        config.validate_architecture()
        super().__init__(config)
        if checkpoint_group_size < 0 or checkpoint_free_layers < 0:
            raise ValueError("checkpoint_group_size and checkpoint_free_layers must be >= 0")
        input_offload = CheckpointInputOffload(max_pinned_checkpoint_bytes) if max_pinned_checkpoint_bytes else None
        if input_offload is not None and not checkpoint_group_size:
            raise ValueError("Checkpoint input offload requires grouped activation checkpointing")
        self.backend = (
            backend
            if backend is not None
            else BackendConfig(attn="sdpa", linear="torch", rms_norm="torch", rope_fusion=False)
        )
        if type(gdp_workspace_tokens) is not int or gdp_workspace_tokens < 0:
            raise ValueError("gdp_workspace_tokens must be a nonnegative integer")
        self.gdp_workspace_tokens = gdp_workspace_tokens
        self.loop_schedule = loop_schedule
        self._uses_tensor_parallel = False
        self.fsdp_root_layers = parse_layer_ids(fsdp_root_layers) if fsdp_root_layers is not None else []
        self.model = Dory2Model(
            config,
            self.backend,
            checkpoint_group_size=checkpoint_group_size,
            checkpoint_free_layers=checkpoint_free_layers,
            checkpoint_input_offload=input_offload,
        )
        self.lm_head = LMHead(config.hidden_size, config.vocab_size, logits_dtype=logits_dtype)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        """Return the token embedding.

        Returns:
            The ``nn.Embedding`` with weight [vocab, hidden].
        """
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        """Replace the token embedding.

        Args:
            value: Embedding module mapping token ids to [..., hidden].
        """
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        """Return the LM head.

        Returns:
            The ``nn.Linear`` with weight [vocab, hidden].
        """
        return self.lm_head

    @property
    def requires_thd_batch_preparation(self) -> bool:
        """Request the framework's flattening of packed THD batches when Transformer Engine does not do it.

        Returns:
            ``True`` unless ``backend.attn`` is ``"te"``, whose THD preparation already flattens the batch.
        """
        return self.backend.attn != "te"

    def _supports_default_dynamic_cache(self) -> bool:
        """Tell ``generate`` not to create a ``DynamicCache``.

        Returns:
            ``False``: :meth:`prepare_inputs_for_generation` creates a :class:`Dory2Cache` instead.
        """
        return False

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Dory2Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Prepare one ``generate`` step's model inputs, starting a :class:`Dory2Cache` when caching.

        Args:
            input_ids: Token ids of shape [batch, sequence] generated so far.
            past_key_values: The cache of the previous steps, or None at the first step.
            attention_mask: Tensor of shape [batch, total_sequence] (1 = valid token, left padding).
            inputs_embeds: Optional embeddings of shape [batch, sequence, hidden] for the first step.
            use_cache: Whether to keep a cache.
            **kwargs: Generation model kwargs, forwarded unchanged to ``GenerationMixin.prepare_inputs_for_generation``.

        Returns:
            The keyword arguments of :meth:`forward` for this step.
        """
        if past_key_values is None and use_cache:
            past_key_values = Dory2Cache()
        return super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    def prepare_model_inputs_for_cp(self, batch: dict[str, Any], *, num_chunks: int = 1) -> dict[str, Any]:
        """Return the block-diagonal context-parallel sharder (contiguous token slices, per-document attention).

        Each rank keeps a contiguous slice of the packed row. Attention exchanges keys and values within each
        document (``cp_blockdiag_sdpa``), and the GDP convolution and recurrence pass their state between the ranks
        through fla's context-parallel kernels.

        Args:
            batch: The full-sequence batch; read only.
            num_chunks: Unused (hook signature).

        Returns:
            ``{"cp_sharder": ContextParallelSharder}``.

        Raises:
            ValueError: If ``backend.gated_delta_product`` is not ``"fla"`` (the only kernel that passes state between
                ranks).
        """
        if self.backend.gated_delta_product != "fla":
            raise ValueError("Dory2 context parallelism requires backend.gated_delta_product='fla'")
        from nemo_automodel.components.distributed.blockdiag_cp import configure_cp_varlen
        from nemo_automodel.components.distributed.context_parallel.sharder import (
            ContextParallelSharder,
            contiguous_local_indices,
        )

        configure_cp_varlen(attn_backend="te" if self.backend.attn == "te" else "dense")
        return {
            "cp_sharder": ContextParallelSharder(
                shard_batch=_shard_batch_for_cp, local_token_global_indices=contiguous_local_indices
            )
        }

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Dory2Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        compute_logits: bool = True,
        logits_to_keep: int | torch.Tensor = 0,
        num_loops: int | None = None,
        document_num_loops: Sequence[int] | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast | dict[str, torch.Tensor | tuple[torch.Tensor, ...] | None]:
        """Run the looped decoder and the LM head.

        Args:
            input_ids: Token ids of shape [batch, sequence], or packed [1, tokens] / [tokens] with
                ``qkv_format="thd"``.
            attention_mask: Tensor of shape [batch, total_sequence] (1 = valid token, including cached tokens);
                document ids (``> 1``) split a row into documents. Ignored for packed THD input.
            position_ids: Unused (the model has no positional embedding).
            past_key_values: A :class:`Dory2Cache` when generating.
            inputs_embeds: Tensor of shape [batch, sequence, hidden] (or packed [1, tokens, hidden]); replaces
                ``input_ids``.
            labels: Target ids of the shape of ``input_ids``, shifted inside; ``-100`` is ignored.
            use_cache: Return a cache for generation (not for packed input).
            output_hidden_states: Also return the layer outputs (checkpoint-group outputs with
                ``checkpoint_group_size`` in training), followed by the final hidden states.
            return_dict: Unused; a :class:`CausalLMOutputWithPast` is always returned.
            compute_logits: ``False`` skips the LM head (fused-loss training reads ``hidden_states`` instead).
            logits_to_keep: Number of trailing positions, or integer position indices of shape [kept], whose logits
                are computed; ``0`` computes all of them.
            num_loops: Recurrent loops for this call (in training, the trainer passes the step's ``loop_schedule``
                draw); ``None`` runs ``config.n_recurrent_loops``.
            document_num_loops: Positive recurrence count per THD document, in the input order. Overrides
                ``num_loops``. Gradients flow through every loop. Requires the FSDP2 root unit to own the
                recurrent layers, if sharded. Does not support tensor or context parallelism, FP8 or a KV cache.
                Uses physical document boundaries when ``cu_seqlens_padded`` is supplied. Implicit tail padding
                uses one loop. Only the final hidden states are returned when requested.
            **kwargs: Batch keys from the collater or ``generate``. Read: packed-sequence metadata
                (``qkv_format="thd"``, int32 ``cu_seqlens`` and optional ``cu_seqlens_padded``, each possibly padded
                with ``-1000``, and ``max_seqlen``) and the document ids ``_packed_seq_ids`` of shape
                [batch, sequence] (0 = padding).

        Returns:
            :class:`CausalLMOutputWithPast` with ``logits`` of shape [batch, sequence, vocab] (packed: [1, tokens,
            vocab]; a vocabulary-sharded DTensor under tensor parallelism), the FP32 ``loss`` when ``labels`` are
            given, the cache and the hidden states when requested. With ``compute_logits=False``, a plain dict with
            the same keys and ``logits`` None.

        Raises:
            ValueError: For packed THD input without ``cu_seqlens``, a cache with packed or context-parallel input,
                an incremental forward with padded new tokens, or ``labels`` with ``logits_to_keep``.
        """
        is_thd = kwargs.get("qkv_format") == "thd"
        cp = _current_context_parallel(self.config)
        fp8_recipe = _fp8_recipe()
        if document_num_loops is not None:
            if not is_thd or cp is not None or use_cache or past_key_values is not None:
                raise ValueError("document_num_loops requires THD input without context parallelism or a KV cache")
            if self._uses_tensor_parallel:
                raise ValueError("document_num_loops does not support tensor parallelism")
            if fp8_recipe is not None:
                raise ValueError("document_num_loops does not support FP8 autocast")
            n_in = self.config.n_input_layers
            recurrent = self.model.layers[n_in : n_in + self.config.n_recurrent_layers]
            if any(isinstance(module, FSDPModule) for module in recurrent.modules()):
                raise ValueError("document_num_loops requires fsdp_root_layers to cover the recurrent block")
        if inputs_embeds is None:
            inputs_embeds = wait_for_collective(self.model.embed_tokens(input_ids))
        generation = None
        if is_thd or cp is not None:
            if past_key_values is not None or use_cache:
                if past_key_values is not None:
                    raise ValueError("Dory2 keeps no cache for packed or context-parallel input")
                use_cache = False
            flat = inputs_embeds.reshape(-1, inputs_embeds.shape[-1])
            if cp is not None:
                stream = _Stream(cp.conv.cu_seqlens.to(torch.int32), 0, cp=cp, fp8_recipe=fp8_recipe)
            else:
                workspace_tokens = self.gdp_workspace_tokens if self.training else 0
                offsets = kwargs.get("cu_seqlens")
                max_seqlen = kwargs.get("max_seqlen")
                padded_offsets = (
                    kwargs.get("cu_seqlens_padded") if document_num_loops is not None or workspace_tokens else None
                )
                if offsets is not None and padded_offsets is not None:
                    # Physical spans include inter-document padding and determine the packed kernel bounds.
                    offsets, max_seqlen = padded_offsets, None
                stream = _thd_stream(
                    offsets, max_seqlen, flat.shape[0], fp8_recipe, gdp_workspace_tokens=workspace_tokens
                )
            hidden, all_hidden = self.model(flat, stream, num_loops, bool(output_hidden_states), document_num_loops)
            hidden = hidden.view(*inputs_embeds.shape[:-1], -1)
            if all_hidden is not None:
                all_hidden = tuple(h.view(*inputs_embeds.shape[:-1], -1) for h in all_hidden)
        else:
            rows, new_tokens = inputs_embeds.shape[:2]
            if use_cache and past_key_values is None:
                past_key_values = Dory2Cache()
            cache = past_key_values if use_cache else None
            packed_seq_ids = kwargs.get("_packed_seq_ids")
            document_ids = _document_ids(attention_mask, packed_seq_ids, rows, new_tokens, inputs_embeds.device)
            valid = document_ids > 0
            if cache is not None:
                incremental = cache.tokens > 0
                key_mask = None
                if incremental:
                    if not bool(valid.all()):
                        raise ValueError("Dory2 generation takes padding in the prompt only (left padding)")
                    key_mask = (
                        attention_mask.bool()
                        if attention_mask is not None
                        else torch.ones(rows, cache.tokens + new_tokens, dtype=torch.bool, device=valid.device)
                    )
                generation = _Generation(cache, rows, incremental, new_tokens, valid, key_mask)
            workspace_tokens = (
                self.gdp_workspace_tokens
                if self.training and (packed_seq_ids is not None or attention_mask is not None)
                else 0
            )
            stream = _rows_stream(document_ids, generation, fp8_recipe, gdp_workspace_tokens=workspace_tokens)
            flat_hidden, flat_all = self.model(inputs_embeds[valid], stream, num_loops, bool(output_hidden_states))
            hidden = _scatter_rows(flat_hidden, valid)
            all_hidden = tuple(_scatter_rows(h, valid) for h in flat_all) if flat_all is not None else None
            if cache is not None:
                cache.tokens += new_tokens
        if output_hidden_states:
            all_hidden = all_hidden + (hidden,)
        if labels is not None and not (isinstance(logits_to_keep, int) and logits_to_keep == 0):
            raise ValueError("labels need the logits of every position: pass logits_to_keep=0")
        logits = self.lm_head(slice_logits_to_keep(hidden, logits_to_keep)) if compute_logits else None
        if logits is not None and is_thd and logits.ndim == 2:
            logits = logits.unsqueeze(0)
        loss = None
        if labels is not None and logits is not None:
            # Tensor parallelism returns vocabulary-sharded DTensor logits.
            full_logits = logits.full_tensor() if isinstance(logits, DTensor) else logits
            loss = F.cross_entropy(
                full_logits[..., :-1, :].float().reshape(-1, full_logits.shape[-1]),
                labels.reshape(full_logits.shape[:-1])[..., 1:].reshape(-1),
                ignore_index=-100,
            )
        if logits is None:
            # Fused-CE training path: a plain dict keeps ``out["logits"]`` accessible (HF ModelOutput drops None).
            return {"loss": loss, "logits": None, "hidden_states": all_hidden, "past_key_values": None}
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden,
        )


Dory2ForCausalLM.parallelizer = PARALLELIZER
ModelClass = Dory2ForCausalLM
