# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blocks of the Nemotron 4 text decoder.

Every block reads a branch input from the wide residual (``num_streams`` copies of the hidden width, carried
flattened as [batch, sequence, num_streams * hidden]) as a learned mix of the streams, and writes the branch
output back to every stream with a learned per-stream gain after a learned per-stream retention.
"""

from __future__ import annotations

import torch
from torch import nn

from nemo_automodel.components.attention.utils import (
    initialize_attn_module_and_func,
    postprocess_output_for_attn,
    preprocess_args_and_kwargs_for_attn,
)
from nemo_automodel.components.models.common import (
    BackendConfig,
    initialize_linear_module,
    initialize_rms_norm_module,
)
from nemo_automodel.components.models.nemotron4.config import LayerType, Nemotron4TextConfig
from nemo_automodel.components.models.nemotron4.cp import gather_sequence, heads_to_sequence, sequence_to_heads
from nemo_automodel.components.models.nemotron4.gdp import Nemotron4GDPMixer, Nemotron4PackedRows
from nemo_automodel.components.models.nemotron4.moe import Nemotron4MLP, Nemotron4MoE
from nemo_automodel.components.models.nemotron4.regions import StreamRegions, stream_regions
from nemo_automodel.components.moe.config import MoEConfig

_ATTENTION_BACKENDS = ("sdpa", "fa4", "te")


class Nemotron4WideResidualRead(nn.Module):
    """FP32 logits of one read from the wide residual.

    The logits live in their own module, under the checkpoint's name, so that FSDP gathers them in FP32 beside
    the lower-precision weights of the block. ``forward`` returns the read weights for ``read_streams``.
    """

    def __init__(self, num_streams: int) -> None:
        super().__init__()
        self.logit = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32))

    def forward(self, logits: bool = False) -> torch.Tensor:
        """Return the read weights, or the logits for a compiled stream region.

        Args:
            logits: Whether to return the logits; the call still runs the FSDP hooks of the module.

        Returns:
            FP32 tensor of shape [num_streams]: ``sigmoid(logit)``, or a view of ``logit``.
        """
        if logits:
            # A view, not the parameter: FSDP registers a backward hook on every output of the module, and a
            # hook on the parameter itself would stay and run in every later backward pass.
            return self.logit.view_as(self.logit)
        return torch.sigmoid(self.logit.float())


class Nemotron4WideResidualConnection(nn.Module):
    """FP32 read, write and retention logits of one branch on the wide residual.

    ``forward`` returns the gains for ``read_streams`` and ``write_streams``; see ``Nemotron4WideResidualRead``
    for why the logits have a module of their own.
    """

    def __init__(self, num_streams: int, retention_max_forget: float) -> None:
        super().__init__()
        self.retention_max_forget = retention_max_forget
        self.read_logit = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32))
        self.write_logit = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32))
        self.retention_logit = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32))

    def forward(self, logits: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the gains of the branch, or the logits for a compiled stream region.

        Args:
            logits: Whether to return the logits; the call still runs the FSDP hooks of the module.

        Returns:
            Three FP32 tensors of shape [num_streams]: the read weights ``sigmoid(read_logit)``, the write gains
            ``2 * sigmoid(write_logit)`` and the retention ``1 - max_forget * sigmoid(-retention_logit)``; or
            views of the read, write and retention logits.
        """
        if logits:
            # Views, not the parameters; see ``Nemotron4WideResidualRead.forward``.
            return (
                self.read_logit.view_as(self.read_logit),
                self.write_logit.view_as(self.write_logit),
                self.retention_logit.view_as(self.retention_logit),
            )
        read = torch.sigmoid(self.read_logit.float())
        write = 2.0 * torch.sigmoid(self.write_logit.float())
        retention = 1.0 - self.retention_max_forget * torch.sigmoid(-self.retention_logit.float())
        return read, write, retention


def read_streams(streams: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Read one hidden-width tensor from the wide residual as a weighted mix of the streams.

    Args:
        streams: Tensor of shape [batch, sequence, num_streams * hidden]; stream ``i`` is the slice
            ``[..., i * hidden : (i + 1) * hidden]``.
        weights: FP32 tensor of shape [num_streams].

    Returns:
        Tensor of shape [batch, sequence, hidden] in the dtype of ``streams``.
    """
    stacked = streams.unflatten(-1, (weights.shape[0], -1))
    return torch.matmul(weights.to(stacked.dtype), stacked)


def write_streams(
    streams: torch.Tensor, update: torch.Tensor, write: torch.Tensor, retention: torch.Tensor
) -> torch.Tensor:
    """Scale every stream by its retention and add the branch output with the stream's write gain.

    Args:
        streams: Tensor of shape [batch, sequence, num_streams * hidden], stream-major along the last axis.
        update: Tensor of shape [batch, sequence, hidden]; the branch output, cast to the dtype of ``streams``.
        write: FP32 tensor of shape [num_streams]; the write gains.
        retention: FP32 tensor of shape [num_streams]; the retention factors.

    Returns:
        A new tensor with the shape and dtype of ``streams``: ``streams[i] * retention[i] + update * write[i]``.
    """
    stacked = streams.unflatten(-1, (write.shape[0], -1))
    update = update.to(stacked.dtype).unsqueeze(-2)
    stacked = stacked * retention.to(stacked.dtype).unsqueeze(-1)
    return stacked.addcmul_(update, write.to(stacked.dtype).unsqueeze(-1)).flatten(-2)


def block_stream_regions(config: Nemotron4TextConfig, backend: BackendConfig) -> StreamRegions | None:
    """Return the compiled stream regions of ``BackendConfig.compile_hc``, or ``None`` when it is off.

    The regions compute the block norms themselves, in FP32 like ``rms_norm='torch_fp32'``.

    Raises:
        ValueError: If ``compile_hc`` is set with another ``rms_norm`` backend.
    """
    if not backend.compile_hc:
        return None
    if backend.rms_norm != "torch_fp32":
        raise ValueError(
            f"Nemotron 4 compile_hc computes the block norms in FP32 and needs rms_norm='torch_fp32', "
            f"got rms_norm={backend.rms_norm!r}"
        )
    return stream_regions(config.rms_norm_eps, config.wide_residual_retention_max_forget)


class Nemotron4Attention(nn.Module):
    """Causal grouped-query attention without positional encoding."""

    def __init__(self, config: Nemotron4TextConfig, backend: BackendConfig, dtype: torch.dtype) -> None:
        super().__init__()
        if backend.attn not in _ATTENTION_BACKENDS:
            raise ValueError(f"Nemotron 4 attention supports {_ATTENTION_BACKENDS}, got attn={backend.attn!r}")
        self.backend = backend
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        linear = backend.linear
        self.q_proj = initialize_linear_module(linear, config.hidden_size, self.num_heads * self.head_dim, dtype=dtype)
        self.k_proj = initialize_linear_module(
            linear, config.hidden_size, self.num_kv_heads * self.head_dim, dtype=dtype
        )
        self.v_proj = initialize_linear_module(
            linear, config.hidden_size, self.num_kv_heads * self.head_dim, dtype=dtype
        )
        self.o_proj = initialize_linear_module(linear, self.num_heads * self.head_dim, config.hidden_size, dtype=dtype)
        self.attn_module, self.attn_func = initialize_attn_module_and_func(
            backend.attn,
            self.num_heads,
            self.head_dim,
            self.head_dim,
            self.head_dim**-0.5,
            num_gqa_groups=self.num_kv_heads,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        rows: Nemotron4PackedRows | None = None,
    ) -> torch.Tensor:
        """Attend every token to itself and the valid tokens before it in its document.

        Args:
            hidden_states: Tensor of shape [batch, sequence, hidden].
            attention_mask: Optional boolean tensor of shape [batch, sequence], true for valid tokens; rows are
                right-padded. Padded keys are not attended. Unused with ``rows``, whose padding runs are
                segments of their own.
            rows: Optional layout of packed rows; without it every row is one document.

        Returns:
            Tensor with the shape and dtype of ``hidden_states``.
        """
        batch, sequence, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(batch, sequence, self.num_heads, self.head_dim)
        key = self.k_proj(hidden_states).view(batch, sequence, self.num_kv_heads, self.head_dim)
        value = self.v_proj(hidden_states).view(batch, sequence, self.num_kv_heads, self.head_dim)
        attn = self.backend.attn
        cp = None if rows is None else rows.cp
        if cp is not None:
            # Every rank attends over the whole rows for its share of the query heads, with the keys and values
            # of the key heads they read.
            query = sequence_to_heads(query, cp)
            queries_per_key = self.num_heads // self.num_kv_heads
            if query.shape[2] % queries_per_key and queries_per_key % query.shape[2]:
                # A rank's query heads must read whole key heads or share one: the kernels pair the heads of a
                # rank in equal groups.
                raise ValueError(
                    f"Nemotron 4 context parallelism cannot split {self.num_heads} query heads over "
                    f"{self.num_kv_heads} key heads between {cp.size} ranks: {query.shape[2]} query heads per "
                    f"rank and {queries_per_key} query heads per key head must divide one another"
                )
            first = cp.rank * query.shape[2] // queries_per_key
            last = ((cp.rank + 1) * query.shape[2] - 1) // queries_per_key + 1
            key = gather_sequence(key, cp)[:, :, first:last]
            value = gather_sequence(value, cp)[:, :, first:last]
            sequence = query.shape[1]
        if rows is None:
            query, key, value, kwargs = preprocess_args_and_kwargs_for_attn(query, key, value, attention_mask, attn)
        elif attn == "sdpa":
            # Two tokens share a segment when it starts at the same row index; the mask is causal inside it.
            start = torch.arange(sequence, device=hidden_states.device) - rows.position
            mask = (start.unsqueeze(-1) == start.unsqueeze(-2)).tril().unsqueeze(1)
            query, key, value, kwargs = preprocess_args_and_kwargs_for_attn(query, key, value, mask, attn)
        else:
            if attn == "te":
                # Transformer Engine takes the segment offsets with token-major tensors.
                query, key, value = query.flatten(0, 1), key.flatten(0, 1), value.flatten(0, 1)
            # The row length bounds every segment, so no host value is read for the longest one.
            query, key, value, kwargs = preprocess_args_and_kwargs_for_attn(
                query, key, value, None, attn, cu_seqlens=rows.offsets, max_seqlen=sequence
            )
        output = postprocess_output_for_attn(self.attn_func(query, key, value, **kwargs), attn)
        if cp is not None:
            output = heads_to_sequence(output.reshape(batch, sequence, -1, self.head_dim), cp)
            sequence = output.shape[1]
        return self.o_proj(output.reshape(batch, sequence, self.num_heads * self.head_dim))


# The expert parallelizer prepares context parallelism block by block: it wires the attention of the layer types
# it knows and takes a block that names no type for full attention. This model moves the inputs of its mixers
# between the ranks itself (cp.py), so its blocks name a type that needs no wiring.
CP_LAYER_TYPE = "nemotron4"


class Nemotron4Block(nn.Module):
    """Single-branch block: a GDP mixer (``linear_attention``) or a dense MLP (``mlp``).

    The branch module is registered as ``mixer`` or ``mlp``, the names of the checkpoint.
    """

    def __init__(
        self, config: Nemotron4TextConfig, layer_type: LayerType, backend: BackendConfig, dtype: torch.dtype
    ) -> None:
        super().__init__()
        self.is_mixer = layer_type == "linear_attention"
        self.layer_type = CP_LAYER_TYPE
        self.regions = block_stream_regions(config, backend)
        self.input_layernorm = initialize_rms_norm_module(
            backend.rms_norm, config.hidden_size, eps=config.rms_norm_eps, dtype=dtype
        )
        if self.is_mixer:
            self.mixer = Nemotron4GDPMixer(config, backend, dtype)
            # The same setup reads `moe` or `mlp` of every block.
            self.mlp = None
        else:
            self.mlp = Nemotron4MLP(
                config.hidden_size,
                config.intermediate_size,
                config.activation_clamp_value,
                backend.linear,
                dtype,
                backend.compile_norm,
            )
        self.residual_connection = Nemotron4WideResidualConnection(
            config.wide_residual_num_streams, config.wide_residual_retention_max_forget
        )

    def forward(
        self,
        streams: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        rows: Nemotron4PackedRows | None = None,
    ) -> torch.Tensor:
        """Read the branch input, run the branch and write its output back.

        Args:
            streams: Tensor of shape [batch, sequence, num_streams * hidden], stream-major along the last axis.
            attention_mask: Optional boolean tensor of shape [batch, sequence], true for valid tokens.
            padding_mask: Optional boolean tensor of shape [batch, sequence]; unused, accepted so that every
                block takes the same arguments.
            rows: Optional layout of packed rows; without it every row is one document.

        Returns:
            A new tensor with the shape and dtype of ``streams``.
        """
        del padding_mask
        norm = self.input_layernorm
        if self.regions is not None:
            read, write, retention = self.residual_connection(logits=True)
            branch_input = self.regions.read_norm(streams, read, norm.weight)
        else:
            read, write, retention = self.residual_connection()
            branch_input = norm(read_streams(streams, read).to(norm.weight.dtype))
        update = self.mixer(branch_input, attention_mask, rows) if self.is_mixer else self.mlp(branch_input)
        if self.regions is not None:
            return self.regions.write(streams, update, write, retention)
        return write_streams(streams, update, write, retention)


class Nemotron4ShortcutMoEBlock(nn.Module):
    """Sequence mixer followed by a MoE whose routed experts read the residual from before the mixer.

    The router and the routed experts take their input from the block's incoming residual (the shortcut), so
    they do not depend on this block's mixer. The shared expert reads the residual after the mixer wrote to it.
    The mixer is attention (``shortcut_moe_attn``, registered as ``self_attn``) or GDP (``shortcut_moe_gdp``,
    registered as ``mixer``).
    """

    def __init__(
        self,
        config: Nemotron4TextConfig,
        layer_type: LayerType,
        moe_config: MoEConfig,
        backend: BackendConfig,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        num_streams = config.wide_residual_num_streams
        max_forget = config.wide_residual_retention_max_forget
        self.is_attention = layer_type == "shortcut_moe_attn"
        self.layer_type = CP_LAYER_TYPE
        self.regions = block_stream_regions(config, backend)
        self.shortcut_read = Nemotron4WideResidualRead(num_streams)
        self.shortcut_input_layernorm = initialize_rms_norm_module(
            backend.rms_norm, config.hidden_size, eps=config.rms_norm_eps, dtype=dtype
        )
        self.input_layernorm = initialize_rms_norm_module(
            backend.rms_norm, config.hidden_size, eps=config.rms_norm_eps, dtype=dtype
        )
        if self.is_attention:
            self.self_attn = Nemotron4Attention(config, backend, dtype)
        else:
            self.mixer = Nemotron4GDPMixer(config, backend, dtype)
        self.mixer_residual_connection = Nemotron4WideResidualConnection(num_streams, max_forget)
        self.pre_moe_layernorm = initialize_rms_norm_module(
            backend.rms_norm, config.hidden_size, eps=config.rms_norm_eps, dtype=dtype
        )
        self.moe = Nemotron4MoE(config, moe_config, backend)
        self.moe_residual_connection = Nemotron4WideResidualConnection(num_streams, max_forget)

    def forward(
        self,
        streams: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        rows: Nemotron4PackedRows | None = None,
    ) -> torch.Tensor:
        """Run the mixer and the MoE and write both outputs to the wide residual.

        Args:
            streams: Tensor of shape [batch, sequence, num_streams * hidden], stream-major along the last axis.
            attention_mask: Optional boolean tensor of shape [batch, sequence], true for valid tokens.
            padding_mask: Optional boolean tensor of shape [batch, sequence], true for padding; padded tokens
                are not routed to experts.
            rows: Optional layout of packed rows; without it every row is one document.

        Returns:
            A new tensor with the shape and dtype of ``streams``.
        """
        mixer = self.self_attn if self.is_attention else self.mixer
        if self.regions is not None:
            return self._forward_regions(streams, mixer, attention_mask, padding_mask, rows)
        dtype = self.input_layernorm.weight.dtype
        routed_input = self.shortcut_input_layernorm(read_streams(streams, self.shortcut_read()).to(dtype))
        # The routed experts read only the shortcut input, so their dispatch is issued before the mixer.
        routed = self.moe(routed_input, padding_mask)
        read, write, retention = self.mixer_residual_connection()
        mixer_input = self.input_layernorm(read_streams(streams, read).to(dtype))
        streams = write_streams(streams, mixer(mixer_input, attention_mask, rows), write, retention)
        read, write, retention = self.moe_residual_connection()
        shared_input = self.pre_moe_layernorm(read_streams(streams, read).to(dtype))
        return write_streams(streams, routed + self.moe.shared_experts(shared_input), write, retention)

    def _forward_regions(
        self,
        streams: torch.Tensor,
        mixer: nn.Module,
        attention_mask: torch.Tensor | None,
        padding_mask: torch.Tensor | None,
        rows: Nemotron4PackedRows | None,
    ) -> torch.Tensor:
        """``forward`` with the stream arithmetic in three compiled regions (``BackendConfig.compile_hc``).

        The two reads of the incoming streams and their norms are one region; the mixer's write, the read of
        the written streams and its norm are one; the last write is one.
        """
        mixer_read, mixer_write, mixer_retention = self.mixer_residual_connection(logits=True)
        routed_input, mixer_input = self.regions.read_pair_norm(
            streams,
            self.shortcut_read(logits=True),
            mixer_read,
            self.shortcut_input_layernorm.weight,
            self.input_layernorm.weight,
        )
        routed = self.moe(routed_input, padding_mask)
        read, write, retention = self.moe_residual_connection(logits=True)
        streams, shared_input = self.regions.write_read_norm(
            streams,
            mixer(mixer_input, attention_mask, rows),
            mixer_write,
            mixer_retention,
            read,
            self.pre_moe_layernorm.weight,
        )
        return self.regions.write(streams, routed + self.moe.shared_experts(shared_input), write, retention)
