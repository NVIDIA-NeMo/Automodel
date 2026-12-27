# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Provenance: the released tensor names and layouts follow the model code of Mistral's vLLM fork at commit
# 16916ca8d880553d3fa46e40715654c1b6d2f2c3, vllm/models/mistral/mistral_large5/nvidia/model.py
# (https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/model.py),
# Apache License 2.0, Copyright contributors to the vLLM project. A reference only: no code is copied.

"""Read the released NemoChonk weights, stored under Mistral's names, into the Nemotron Shortcut modules."""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, distribute_tensor

from nemo_automodel.components.checkpoint.state_dict_adapter import CheckpointLoadPart
from nemo_automodel.components.models.nemochonk.config import sublayer_indices
from nemo_automodel.components.models.nemotron_shortcut.config import Nemotron4TextConfig
from nemo_automodel.components.models.nemotron_shortcut.state_dict_adapter import Nemotron4StateDictAdapter
from nemo_automodel.components.moe.state_dict_utils import get_expert_slice_for_rank
from nemo_automodel.components.quantization.mxfp4 import MXFP4_BLOCK_SIZE, dequantize_mxfp4

_TEXT = "model.language_model."
_LAYERS = _TEXT + "layers."
_MTP = _TEXT + "mtp.layers.0."
_MTP_BLOCK = _MTP + "block."
_VISION_LAYERS = "model.vision_tower.transformer.layers."
_PROJECTOR = "model.multi_modal_projector."

# Published Nemotron Shortcut names (the keys) and the released names (the values) of tensors with one layout in both.
_TOP_LEVEL = {
    _TEXT + "embed_tokens.weight": "tok_embeddings.weight",
    _TEXT + "norm.weight": "norm.weight",
    _TEXT + "residual_readout.logit": "wide_residual_readout.read_logit",
    "lm_head.weight": "output.weight",
    _MTP + "enorm.weight": "mtp_norm_e.weight",
    _MTP + "hnorm.weight": "mtp_norm_h.weight",
    _MTP + "eh_proj.weight": "mtp_linear.weight",
    _MTP + "final_layernorm.weight": "mtp_norm.weight",
    "model.vision_tower.patch_conv.weight": "vision_encoder.patch_conv.weight",
    "model.vision_tower.ln_pre.weight": "vision_encoder.ln_pre.weight",
    _PROJECTOR + "norm.weight": "pre_mm_projector_norm.weight",
    _PROJECTOR + "patch_merger.merging_layer.weight": "patch_merger.merging_layer.weight",
    _PROJECTOR + "linear_1.weight": "vision_language_adapter.w_in.weight",
    _PROJECTOR + "linear_2.weight": "vision_language_adapter.w_out.weight",
}
# Inside a block of the vision tower, without the block's prefix.
_VISION_BLOCK = {
    "attention_norm.weight": "attention_norm.weight",
    "attention.q_proj.weight": "attention.wq.weight",
    "attention.k_proj.weight": "attention.wk.weight",
    "attention.v_proj.weight": "attention.wv.weight",
    "attention.o_proj.weight": "attention.wo.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "feed_forward.gate_proj.weight": "feed_forward.w1.weight",
    "feed_forward.up_proj.weight": "feed_forward.w3.weight",
    "feed_forward.down_proj.weight": "feed_forward.w2.weight",
}
# The projections whose output channels the rotary embedding turns in pairs.
_VISION_ROTATED = ("attention.q_proj.weight", "attention.k_proj.weight")
# Inside a block, without the block's prefix. An MLP block is the released ``ffn`` sublayer, so its norm and
# its residual connection carry the ``ffn`` names; in every other block they belong to the mixer.
_CONNECTION = {
    "read_logit": "reader.read_logit",
    "write_logit": "writer.write_logit",
    "retention_logit": "writer.discount.retention_logit",
}
_MLP_BLOCK = {
    "input_layernorm.weight": "ffn_norm.weight",
    "mlp.up_proj.weight": "ffn.ffn.w1.weight",
    "mlp.down_proj.weight": "ffn.ffn.w2.weight",
    **{f"residual_connection.{ours}": f"ffn_connection.{theirs}" for ours, theirs in _CONNECTION.items()},
}
_BLOCK = {
    "input_layernorm.weight": "attention_norm.weight",
    **{f"residual_connection.{ours}": f"attention_connection.{theirs}" for ours, theirs in _CONNECTION.items()},
    **{f"mixer_residual_connection.{ours}": f"attention_connection.{theirs}" for ours, theirs in _CONNECTION.items()},
    **{f"moe_residual_connection.{ours}": f"ffn_connection.{theirs}" for ours, theirs in _CONNECTION.items()},
    "self_attn.q_proj.weight": "attention.wq.weight",
    "self_attn.k_proj.weight": "attention.wk.weight",
    "self_attn.v_proj.weight": "attention.wv.weight",
    "self_attn.o_proj.weight": "attention.wo.weight",
    **{
        f"self_attn.indexer.{name}": f"attention.indexer.{name}"
        for name in (
            "q_input_norm.weight",
            "q_input_norm.bias",
            "wq_b.weight",
            "wk.weight",
            "weights_proj.weight",
            "k_norm.weight",
            "k_norm.bias",
        )
    },
    "mixer.out_proj.weight": "attention.wo.weight",
    "mixer.norm.weight": "attention.o_norm.weight",
    "mixer.A_log": "attention.decay.A_log",
    "mixer.dt_bias": "attention.decay.dt_bias",
    "shortcut_input_layernorm.weight": "shortcut_moe_pre_norm.weight",
    "shortcut_read.logit": "shortcut_moe_reader.read_logit",
    "pre_moe_layernorm.weight": "ffn_norm.weight",
    "moe.gate.weight": "gate.weight",
    "moe.gate.e_score_correction_bias": "router_biases",
    "moe.fc1_latent_proj.weight": "routed_expert_down_proj.weight",
    "moe.fc2_norm.weight": "routed_expert_norm.weight",
    "moe.fc2_latent_proj.weight": "routed_expert_up_proj.weight",
    "moe.shared_experts.up_proj.weight": "shared_experts.w1.weight",
    "moe.shared_experts.down_proj.weight": "shared_experts.w2.weight",
}
# Routed experts: one packed MXFP4 tensor and one scale tensor per expert.
_EXPERTS = {"moe.experts.up_proj": "w1", "moe.experts.down_proj": "w2"}
# The released file holds BF16 everywhere except these FP32 router biases.
_FP32_NAME = "router_biases"


def _householder_major(weight: torch.Tensor, heads: int, num_householder: int) -> torch.Tensor:
    """Reorder the output rows of a GDP projection from the released order to the order of ``Nemotron4GDP``.

    Args:
        weight: Tensor of shape [heads * num_householder * head_dim, ...]: the released rows, head by head,
            and inside a head one Householder step after the other.
        heads: Number of heads of the projection.
        num_householder: Householder steps per token.

    Returns:
        Tensor of the same shape with the rows one Householder step after the other and inside a step head by
        head.
    """
    return weight.unflatten(0, (heads, num_householder, -1)).transpose(0, 1).flatten(0, 2)


def _half_split_pairs(weight: torch.Tensor, heads: int) -> torch.Tensor:
    """Reorder the output rows of a vision query or key projection to the rotary pairs of the Nemotron Shortcut tower.

    The released tower turns the adjacent channels (2p, 2p + 1) of a head by the angle p; ``Nemotron4VisionTower``
    turns the channels (p, p + head_dim / 2) by the same angle. Moving channel 2p to p and channel 2p + 1 to
    p + head_dim / 2 in both projections leaves every attention score as released.

    Args:
        weight: Tensor of shape [heads * head_dim, hidden]: the released rows, head by head.
        heads: Number of attention heads.

    Returns:
        Tensor of the same shape: inside every head the even released rows, then the odd ones.
    """
    return weight.unflatten(0, (heads, -1, 2)).transpose(1, 2).flatten(0, 2)


def _finish_rotated(pairs: list[tuple[torch.Tensor, torch.Tensor]], heads: int) -> None:
    """Write the released vision query and key projections into model storage in the tower's pair layout."""
    for destination, value in pairs:
        _fill(destination, _half_split_pairs(value, heads).to(destination.dtype))


def _fill(destination: torch.Tensor, value: torch.Tensor) -> None:
    """Write a whole tensor into model storage, into this rank's shard when the storage is a DTensor.

    Args:
        destination: Model tensor of arbitrary shape, optionally a DTensor.
        value: Tensor with the global shape of ``destination``, identical on every rank.
    """
    if isinstance(destination, DTensor):
        value = distribute_tensor(value, destination.device_mesh, destination.placements, src_data_rank=None).to_local()
        destination = destination.to_local()
    destination.copy_(value)


def _finish_fused(
    destination: torch.Tensor, sources: list[torch.Tensor], heads: list[int | None], num_householder: int
) -> None:
    """Concatenate the released projections of one GDP tensor, reordered where they have Householder steps."""
    rows = [
        source if count is None else _householder_major(source, count, num_householder)
        for source, count in zip(sources, heads)
    ]
    _fill(destination, torch.cat(rows).reshape(destination.shape))


def _finish_experts(local: torch.Tensor, packed: list[torch.Tensor], scales: list[torch.Tensor]) -> None:
    """Unpack this rank's experts of one projection into ``local`` of shape [local_experts, input, output]."""
    for index, (values, scale) in enumerate(zip(packed, scales)):
        weight = dequantize_mxfp4(values, scale.view(torch.float8_e8m0fnu), local.dtype)  # [output, input]
        local[index].copy_(weight.transpose(0, 1))


def _finish_casts(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    """Copy tensors read in the file's dtype into model storage of another dtype."""
    for destination, value in pairs:
        _fill(destination, value)


class NemoChonkStateDictAdapter(Nemotron4StateDictAdapter):
    """Load the released NemoChonk weights; save and reload checkpoints in the published Nemotron Shortcut layout.

    The released file names the tensors by sublayer of ``hybrid_layer_pattern``, keeps every routed expert as
    one packed MXFP4 tensor with its scales, and keeps the six input projections and the three convolutions of
    a GDP mixer apart. ``iter_checkpoint_load_parts`` reads them into the model: tensors with one layout in
    both go straight into model storage; each rank unpacks its own experts into its shard of the grouped
    expert parameters; the GDP projections are concatenated into ``in_proj`` and ``conv1d`` after their rows
    are reordered, because the released rows go head by head and ``Nemotron4GDP`` reads them Householder step
    by step. With a vision tower the 276 vision tensors are read too: the tower and projector names are
    translated, and the query and key projections of the tower get the channel order of its rotary pairs
    (``_half_split_pairs``). Without one the vision tensors of the file are not read.

    Checkpoints written during training use the inherited published names and are read back through them.
    """

    def __init__(self, config: Nemotron4TextConfig, keep_mtp: bool, vision_heads: int | None = None) -> None:
        """Record the layer layout the released names depend on.

        Args:
            config: Text decoder configuration.
            keep_mtp: The model holds the multi-token prediction head.
            vision_heads: Attention heads of the vision tower the model holds; None without a vision tower.
        """
        super().__init__(keep_vision=vision_heads is not None, keep_mtp=keep_mtp)
        self.config = config
        self.vision_heads = vision_heads
        self.sublayers = sublayer_indices(config.layer_types)

    def _released_block(self, published: str) -> tuple[str, str, bool]:
        """Split a published block tensor name into its released prefix, its name in the block and "is MLP"."""
        if published.startswith(_MTP_BLOCK):
            return "mtp_layers.0.", published[len(_MTP_BLOCK) :], False
        if not published.startswith(_LAYERS):
            raise ValueError(f"NemoChonk has no released tensor for {published!r}")
        layer, _, name = published[len(_LAYERS) :].partition(".")
        return f"layers.{self.sublayers[int(layer)]}.", name, self.config.layer_types[int(layer)] == "mlp"

    def _fused_sources(self, name: str) -> list[tuple[str, int, int | None]] | None:
        """Return the released projections of a fused GDP tensor as (name, rows, heads with Householder steps)."""
        config = self.config
        steps = config.gdp_num_householder
        value = config.gdp_num_heads * config.gdp_head_dim
        key = config.gdp_num_groups * config.gdp_key_head_dim
        if name == "mixer.in_proj.weight":
            return [
                ("attention.wo_gate.weight", value, None),
                ("attention.wv.weight", steps * value, config.gdp_num_heads),
                ("attention.wk.weight", steps * key, config.gdp_num_groups),
                ("attention.wq.weight", key, None),
                ("attention.w_beta.weight", steps * config.gdp_num_heads, config.gdp_num_heads),
                ("attention.w_decay.weight", config.gdp_num_heads, None),
            ]
        if name == "mixer.conv1d.weight":
            return [
                ("attention.v_conv1d.weight", steps * value, config.gdp_num_heads),
                ("attention.k_conv1d.weight", steps * key, config.gdp_num_groups),
                ("attention.q_conv1d.weight", key, None),
            ]
        return None

    def iter_checkpoint_load_parts(
        self, model_state_dict: dict[str, torch.Tensor], device_mesh: DeviceMesh | None = None
    ) -> Iterator[CheckpointLoadPart]:
        """Read the released weights into the model, one bounded part at a time.

        Args:
            model_state_dict: Native names mapped to the model's tensors, optionally DTensors. The grouped
                expert parameters are [experts, input, output], sharded along axis 0 under expert parallelism.
            device_mesh: Unused: every tensor carries its own placements.

        Yields:
            One part for all tensors read straight into model storage and the tensors that only change dtype
            (the FP32 logits and decay parameters, BF16 in the file), one part for the query and key projections
            of a vision tower, then one part per fused GDP tensor and
            one per routed-expert projection. The temporaries of a part are released before the next is read:
            the six or three projections of one GDP tensor, or the packed bytes of this rank's experts.

        Raises:
            ValueError: If a model tensor has no released source, or a rank holds part of an expert.
        """
        del device_mesh
        direct: dict[str, torch.Tensor] = {}
        direct_keys: set[str] = set()
        casts: list[tuple[torch.Tensor, torch.Tensor]] = []
        cast_names: set[str] = set()
        converted: list[tuple[str, str, str, torch.Tensor]] = []
        rotated: dict[str, torch.Tensor] = {}
        rotated_keys: set[str] = set()
        rotated_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for fqn, tensor in model_state_dict.items():
            ((published, _),) = self.convert_single_tensor_to_hf(fqn, tensor)
            if published in _TOP_LEVEL:
                released = _TOP_LEVEL[published]
            elif published.startswith(_VISION_LAYERS):
                layer, _, name = published[len(_VISION_LAYERS) :].partition(".")
                if name not in _VISION_BLOCK:
                    raise ValueError(f"NemoChonk has no released tensor for {published!r}")
                released = f"vision_encoder.transformer.layers.{layer}.{_VISION_BLOCK[name]}"
                if name in _VISION_ROTATED:
                    rotated[released] = torch.empty(tensor.shape, dtype=torch.bfloat16, device=_local(tensor).device)
                    rotated_keys.add(fqn)
                    rotated_pairs.append((tensor, rotated[released]))
                    continue
            else:
                prefix, name, is_mlp = self._released_block(published)
                if name in _EXPERTS or self._fused_sources(name) is not None:
                    converted.append((fqn, prefix, name, tensor))
                    continue
                table = _MLP_BLOCK if is_mlp else _BLOCK
                if name not in table:
                    raise ValueError(f"NemoChonk has no released tensor for {published!r}")
                released = prefix + table[name]
            direct_keys.add(fqn)
            file_dtype = torch.float32 if released.endswith(_FP32_NAME) else torch.bfloat16
            if tensor.dtype == file_dtype:
                direct[released] = tensor
            else:
                direct[released] = torch.empty(tensor.shape, dtype=file_dtype, device=_local(tensor).device)
                casts.append((tensor, direct[released]))
                cast_names.add(released)
        yield CheckpointLoadPart(
            checkpoint_tensors=direct,
            model_keys=frozenset(direct_keys),
            temporary_checkpoint_keys=frozenset(cast_names),
            finish=partial(_finish_casts, casts),
        )
        del direct, casts
        if rotated:
            yield CheckpointLoadPart(
                checkpoint_tensors=rotated,
                model_keys=frozenset(rotated_keys),
                temporary_checkpoint_keys=frozenset(rotated),
                finish=partial(_finish_rotated, rotated_pairs, self.vision_heads),
            )
        del rotated, rotated_pairs

        for fqn, prefix, name, tensor in converted:
            if name in _EXPERTS:
                yield self._expert_part(fqn, f"{prefix}experts.", _EXPERTS[name], tensor)
                continue
            sources = self._fused_sources(name)
            columns = tensor.shape[1:] if name == "mixer.in_proj.weight" else tensor.shape[2:]
            temporaries = {
                prefix + released: torch.empty((rows, *columns), dtype=torch.bfloat16, device=_local(tensor).device)
                for released, rows, _ in sources
            }
            yield CheckpointLoadPart(
                checkpoint_tensors=temporaries,
                model_keys=frozenset((fqn,)),
                temporary_checkpoint_keys=frozenset(temporaries),
                finish=partial(
                    _finish_fused,
                    tensor,
                    list(temporaries.values()),
                    [heads for _, _, heads in sources],
                    self.config.gdp_num_householder,
                ),
            )
            del temporaries

    def _expert_part(self, fqn: str, prefix: str, projection: str, tensor: torch.Tensor) -> CheckpointLoadPart:
        """Build the part that unpacks this rank's experts of one grouped projection.

        Args:
            fqn: Native name of the grouped parameter.
            prefix: Released prefix of the block's experts, ``layers.<sublayer>.experts.``.
            projection: Released projection name, ``w1`` or ``w2``.
            tensor: Grouped parameter of shape [experts, input, output], optionally a DTensor sharded along
                axis 0.

        Returns:
            Part whose temporaries are, per local expert, the packed uint8 values [output, input / 2] and the
            uint8 E8M0 scale exponents [output, input / 32].
        """
        local, start, end = get_expert_slice_for_rank(tensor, self.config.n_routed_experts)
        if local.shape[0] != end - start or local.shape[1:] != tensor.shape[1:]:
            raise ValueError(f"NemoChonk reads whole routed experts, {fqn} has the local shape {tuple(local.shape)}")
        inputs, outputs = tensor.shape[1:]
        packed = [
            torch.empty((outputs, inputs // 2), dtype=torch.uint8, device=local.device) for _ in range(start, end)
        ]
        scales = [
            torch.empty((outputs, inputs // MXFP4_BLOCK_SIZE), dtype=torch.uint8, device=local.device)
            for _ in range(start, end)
        ]
        temporaries: dict[str, torch.Tensor] = {}
        for expert, values, scale in zip(range(start, end), packed, scales):
            temporaries[f"{prefix}{expert}.{projection}.weight"] = values
            temporaries[f"{prefix}{expert}.{projection}.weight_scale"] = scale
        return CheckpointLoadPart(
            checkpoint_tensors=temporaries,
            model_keys=frozenset((fqn,)),
            temporary_checkpoint_keys=frozenset(temporaries),
            finish=partial(_finish_experts, local, packed, scales),
        )


def _local(tensor: torch.Tensor) -> torch.Tensor:
    """Return this rank's storage of a tensor or DTensor."""
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor
