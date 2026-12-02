# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from functools import lru_cache, partial
from hashlib import sha256
from math import prod
from pathlib import Path
from typing import Any, Callable, Protocol, TypedDict, Unpack, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from nemo_automodel.components.attention.flex_attention import FlexAttention
from nemo_automodel.shared.import_utils import safe_import

# Public source checksums, not credentials. Remove this compatibility gate once
# upstream FA4 advertises initialized unused seqused output/gradient rows.
_FA4_PREVIOUS_INTERFACE_SHA256 = (
    "4d31465cd46d1737290862bf99fad54e929d7c37cc36807bf2fe56ac56f26646"  # pragma: allowlist secret
)
_FA4_ORIGINAL_INTERFACE_SHA256 = (
    "c3895b66051bf09ca3e98f63e0f4c84e608d2300e2024eb315db9d4ee77c8cd0"  # pragma: allowlist secret
)
_FA4_PHYSICAL_INTERFACE_SHA256 = (
    "de3781369943fcfa1df9344999c7ad7496bfb607d80e852406e07ebf8e28ed22"  # pragma: allowlist secret
)


@lru_cache(maxsize=1)
def _fa4_interface_sha256() -> str | None:
    """Identify the installed dependency once before selecting a validated layout.

    The external FA4 API does not advertise whether unused physical rows are
    initialized. Source identity is a conservative compatibility boundary until
    the dependency exposes that guarantee; unavailable source uses compact THD.
    """
    available, module = safe_import("flash_attn.cute.interface")
    if not available or not getattr(module, "__file__", None):
        return None
    try:
        return sha256(Path(module.__file__).read_bytes()).hexdigest()
    except OSError:
        return None


class _TEAttentionKwargs(TypedDict, total=False):
    """TE keywords produced by this component's attention preprocessing."""

    qkv_format: str
    attention_mask: torch.Tensor | None
    attn_mask_type: str
    window_size: tuple[int, int]
    cu_seqlens_q: torch.Tensor | None
    cu_seqlens_kv: torch.Tensor | None
    cu_seqlens_q_padded: torch.Tensor | None
    cu_seqlens_kv_padded: torch.Tensor | None
    max_seqlen_q: int
    max_seqlen_kv: int
    pad_between_seqs: bool


class _TEAttentionModule(Protocol):
    """The native TE module contract used by the call adapter."""

    cp_group: torch.distributed.ProcessGroup | list[torch.distributed.ProcessGroup] | None
    qkv_format: str
    attention_dropout: float

    def __call__(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Unpack[_TEAttentionKwargs]
    ) -> torch.Tensor:
        """Call native TE with BSHD or THD Q/K/V and TE sequence metadata.

        Args:
            q: Tensor [batch, sequence, heads, head_dim] or [tokens, heads, head_dim].
            k: Tensor with the same layout as q, with KV heads and KV tokens.
            v: Tensor with the same layout as k, with value head dimension.
            **kwargs: TE keywords; cumulative offsets are int32 [documents + 1],
                attention_mask is [batch, 1, 1, sequence].

        Returns:
            Tensor [batch, sequence, heads * value_dim] or [tokens, heads * value_dim].
        """
        ...


def _call_te_attention(
    module: _TEAttentionModule,
    quantization_enabled: Callable[[], bool],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    **kwargs: Unpack[_TEAttentionKwargs],
) -> torch.Tensor:
    """Reuse TE plans by adding empty trailing documents at the TE boundary.

    Args:
        module: Original TE module, retaining its parameters and parallel setup.
        quantization_enabled: TE's active quantization-context query.
        q: Tensor [batch, sequence, heads, head_dim] or packed [tokens, heads, head_dim].
        k: Tensor with the same layout as q, with KV heads and KV tokens.
        v: Tensor with the same layout as k, with value head dimension.
        **kwargs: TE keywords. Logical and optional physical cumulative offsets
            are int32 [documents + 1] on the input device. Q and KV must have the
            same document count, but may have different lengths and offsets.
            attention_mask, when provided, is [batch, 1, 1, sequence].

    Returns:
        Native TE output [batch, sequence, heads * value_dim] or
        [tokens, heads * value_dim]. Inputs and caller-owned offsets are never
        mutated. Only the private TE call sees [capacity + 1] offset copies.
    """
    if (
        kwargs.get("qkv_format", module.qkv_format) == "thd"
        and module.cp_group is None
        and module.attention_dropout == 0
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.numel() > 0
        and kwargs.get("attention_mask") is None
        and not quantization_enabled()
        and kwargs.keys().isdisjoint(
            ("core_attention_bias", "alibi_slopes", "inference_params", "thd_attention_policies")
        )
    ):
        cu_q, cu_kv = kwargs.get("cu_seqlens_q"), kwargs.get("cu_seqlens_kv")
        if cu_q is not None and cu_kv is not None and cu_q.numel() > 1:
            documents = cu_q.numel() - 1
            keys = ("cu_seqlens_q", "cu_seqlens_kv", "cu_seqlens_q_padded", "cu_seqlens_kv_padded")
            for key in keys:
                offsets = kwargs.get(key)
                if offsets is not None and (
                    offsets.ndim != 1 or offsets.dtype != torch.int32 or offsets.numel() != documents + 1
                ):
                    raise ValueError("TE packed offsets must be int32 vectors with matching document counts")
            # Deterministic geometry also during activation recomputation: a
            # module-level high-water mark could grow between forward/backward.
            # The coarse minimum amortizes rare document-count changes; larger
            # buckets still incur a new plan and extra empty-document overhead.
            capacity = max(128, 1 << (documents - 1).bit_length())
            padded_offsets: dict[int, torch.Tensor] = {}
            for key in keys:
                offsets = kwargs.get(key)
                if offsets is not None and capacity > documents:
                    # TE may infer physical padding from tensor identity. Keep
                    # logical/physical aliases shared inside this call, too.
                    if id(offsets) not in padded_offsets:
                        padded_offsets[id(offsets)] = torch.cat((offsets, offsets[-1:].expand(capacity - documents)))
                    kwargs[key] = padded_offsets[id(offsets)]
    return module(q, k, v, **kwargs)


def initialize_attn_module_and_func(
    attn_impl: str,
    num_attention_heads: int,
    num_qk_channels: int,
    num_v_channels: int,
    softmax_scale: float,
    attn_mask_type: str = "causal",
    qkv_format: str = "bshd",
    num_gqa_groups: int | None = None,
    **kwargs: Any,  # noqa: ANN401
) -> tuple[nn.Module | None, Callable[..., torch.Tensor]]:
    """Initialize an attention backend module and callable."""
    if attn_impl == "te":
        from transformer_engine.pytorch.attention import DotProductAttention
        from transformer_engine.pytorch.quantization import FP8GlobalStateManager

        attn_module = DotProductAttention(
            num_attention_heads=num_attention_heads,
            kv_channels=(num_qk_channels, num_v_channels),
            attn_mask_type=attn_mask_type,
            qkv_format=qkv_format,
            softmax_scale=softmax_scale,
            num_gqa_groups=num_gqa_groups,
            **kwargs,
        )
        # Keep the native module and state-dict paths unchanged. A partial also
        # preserves the module reference correctly when its owner is deep-copied.
        attn_func = partial(_call_te_attention, attn_module, FP8GlobalStateManager.is_fp8_enabled)
        return attn_module, attn_func
    elif attn_impl == "sdpa":
        supported_sdpa_kwargs = {"attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa"}
        unexpected_kwargs = kwargs.keys() - supported_sdpa_kwargs
        if unexpected_kwargs:
            raise TypeError(f"Unsupported SDPA attention kwargs: {sorted(unexpected_kwargs)}")

        default_attn_mask = cast(torch.Tensor | None, kwargs.get("attn_mask", None))
        default_dropout_p = cast(float, kwargs.get("dropout_p", 0.0))
        default_is_causal = cast(bool, kwargs.get("is_causal", attn_mask_type == "causal"))
        default_scale = cast(float | None, kwargs.get("scale", softmax_scale))
        default_enable_gqa = cast(bool, kwargs.get("enable_gqa", num_gqa_groups is not None))

        def attn_func(
            q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **call_kwargs: torch.Tensor | float | bool | None
        ) -> torch.Tensor:
            unexpected_call_kwargs = call_kwargs.keys() - supported_sdpa_kwargs
            if unexpected_call_kwargs:
                raise TypeError(f"Unsupported SDPA attention kwargs: {sorted(unexpected_call_kwargs)}")

            attn_mask = cast(torch.Tensor | None, call_kwargs.get("attn_mask", default_attn_mask))
            dropout_p = cast(float, call_kwargs.get("dropout_p", default_dropout_p))
            is_causal = cast(bool, call_kwargs.get("is_causal", default_is_causal))
            scale = cast(float | None, call_kwargs.get("scale", default_scale))
            enable_gqa = cast(bool, call_kwargs.get("enable_gqa", default_enable_gqa))
            if enable_gqa and attn_mask is not None:
                groups = q.shape[-3] // k.shape[-3]
                k = k.repeat_interleave(groups, dim=-3)
                v = v.repeat_interleave(groups, dim=-3)
                enable_gqa = False
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            )

        return None, attn_func
    elif attn_impl == "fa4":
        # FlashAttention-4 (CuTe). BSHD inputs stay in [b, s, nh, hd] layout;
        # packing gathers them to [t, nh, hd] internally, without transposing heads. FA4 has no
        # dense-mask entry point by design: `causal` plus varlen `cu_seqlens` are its only
        # mask forms, which is what makes it fast. preprocess_args_and_kwargs_for_attn
        # converts a rank-2 binary padding mask to varlen metadata and rejects dense masks.
        try:
            have_fa4, flash_attn_cute = safe_import("flash_attn.cute")
        except Exception as exc:
            # Deliberately broad: flash_attn.cute imports cutlass, which probes the CUDA
            # toolchain at module scope and raises FileNotFoundError (no nvcc) or a cutlass
            # RuntimeError rather than ImportError when the install is incomplete. `from exc`
            # keeps the original traceback.
            raise ImportError(
                "attn_impl='fa4' requires a working FlashAttention-4 (flash_attn.cute) "
                f"install; importing it failed with {type(exc).__name__}: {exc}. Build the "
                "container with INSTALL_FA4=true (docker/Dockerfile)."
            ) from exc
        if not have_fa4:
            raise ImportError(
                "attn_impl='fa4' requires FlashAttention-4 (flash_attn.cute); "
                "build the container with INSTALL_FA4=true (docker/Dockerfile)."
            )
        flash_attn_func = flash_attn_cute.flash_attn_func
        flash_attn_varlen_func = flash_attn_cute.flash_attn_varlen_func

        if qkv_format not in ("bshd", "thd"):
            raise ValueError(f"attn_impl='fa4' requires BSHD or prepared THD inputs, got {qkv_format!r}")

        supported_fa4_kwargs = {
            "causal",
            "window_size",
            "cu_seqlens_q",
            "cu_seqlens_kv",
            "max_seqlen_q",
            "max_seqlen_kv",
            "softcap",
            "learnable_sink",
            "packed_token_indices",
            "_fa4_padded_output_shape",
            "seqused_q",
            "seqused_kv",
        }
        default_causal = attn_mask_type == "causal"

        def attn_func(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **call_kwargs: Any) -> torch.Tensor:  # noqa: ANN401
            """Run dense or varlen FA4 and restore a padded BSHD result when requested.

            Args:
                q: Query tensor of shape [batch, sequence, heads, qk_head_dim]
                    for dense attention or [tokens, heads, qk_head_dim] for
                    varlen attention.
                k: Key tensor of shape [batch, sequence, kv_heads, qk_head_dim]
                    for dense attention or [tokens, kv_heads, qk_head_dim] for
                    varlen attention.
                v: Value tensor with the same leading layout as ``k`` and a
                    trailing dimension of v_head_dim.
                **call_kwargs: FA4 options and optional packed-sequence metadata.
                    ``cu_seqlens_q`` and ``cu_seqlens_kv`` are int32 tensors of
                    shape [documents + 1], indexing the unpadded token stream.
                    ``packed_token_indices`` is an int64 tensor of shape [tokens]
                    indexing the flattened [batch * sequence] axis.
                    ``learnable_sink`` has shape [heads].
                    ``_fa4_padded_output_shape`` is
                    [batch, sequence, heads, v_head_dim] or, for prepared THD,
                    [physical_tokens, heads, v_head_dim].

            Returns:
                Tensor of shape [batch, sequence, heads, v_head_dim] for dense
                or restored packed input, or [tokens, heads, v_head_dim] for
                an unpadded varlen call. Restored padding positions are zero.
                The output does not alias q, k, or v.
            """
            unexpected_call_kwargs = call_kwargs.keys() - supported_fa4_kwargs
            if unexpected_call_kwargs:
                raise TypeError(f"Unsupported FA4 attention kwargs: {sorted(unexpected_call_kwargs)}")

            common: dict[str, Any] = {  # noqa: ANN401
                "softmax_scale": softmax_scale,
                "causal": cast(bool, call_kwargs.get("causal", default_causal)),
                "deterministic": torch.are_deterministic_algorithms_enabled(),
                "window_size": call_kwargs.get("window_size", (None, None)),
            }
            # The pinned FA4 SM100/SM110 dedicated HD256 forward kernel has no
            # local-attention implementation. Remove this guard when that pin
            # supports local HD256 and the Blackwell parity matrix passes.
            if (
                q.shape[-1] == 256
                and v.shape[-1] == 256
                and any(bound is not None for bound in common["window_size"])
                and q.is_cuda
                and torch.cuda.get_device_capability(q.device)[0] in (10, 11)
            ):
                raise ValueError(
                    "attn_impl='fa4' with head_dim=256 does not support local attention on SM100/SM110 "
                    "in the pinned FlashAttention version; use attn_impl='sdpa' for this window."
                )
            for opt in ("softcap", "learnable_sink"):
                if call_kwargs.get(opt) is not None:
                    common[opt] = call_kwargs[opt]

            cu_seqlens_q = call_kwargs.get("cu_seqlens_q")
            if cu_seqlens_q is None:
                output, _lse = flash_attn_func(q, k, v, **common)
                return output

            if q.shape[0] == 0:
                # Empty reductions retain all gradient paths without reading discarded
                # FP16 values, whose full reductions could overflow before multiplying by zero.
                zero = q[:0].sum() + k[:0].sum() + v[:0].sum()
                if call_kwargs.get("learnable_sink") is not None:
                    zero = zero + call_kwargs["learnable_sink"][:0].sum().to(q.dtype)
                empty = q.new_zeros((*q.shape[:-1], v.shape[-1])) + zero
                padded_shape = call_kwargs.get("_fa4_padded_output_shape")
                return empty if padded_shape is None else v.new_zeros(padded_shape) + zero

            cu_seqlens_kv = call_kwargs.get("cu_seqlens_kv", cu_seqlens_q)
            max_seqlen_q = call_kwargs.get("max_seqlen_q")
            used_kwargs = {}
            if call_kwargs.get("seqused_q") is not None:
                if _fa4_interface_sha256() != _FA4_PHYSICAL_INTERFACE_SHA256:
                    raise ValueError("Physical FA4 padding requires the validated zero-allocation dependency patch")
                used_kwargs = {"seqused_q": call_kwargs["seqused_q"], "seqused_k": call_kwargs["seqused_kv"]}
            output, _lse = flash_attn_varlen_func(
                q,
                k,
                v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_kv,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=call_kwargs.get("max_seqlen_kv", max_seqlen_q),
                **used_kwargs,
                **common,
            )
            padded_output_shape = call_kwargs.get("_fa4_padded_output_shape")
            if padded_output_shape is None:
                return output

            unpad_indices = call_kwargs.get("packed_token_indices")
            if unpad_indices is None:
                return output.reshape(padded_output_shape)
            padded_output = output.new_zeros((prod(padded_output_shape[:-2]), *output.shape[1:]))
            padded_output = padded_output.index_copy(0, unpad_indices, output)
            return padded_output.reshape(padded_output_shape)

        attn_module = None
        if kwargs.get("softmax_type") == "learnable":
            # Preserve the existing TE-owned parameter name, dtype and initialization.
            # Only its parameter is used; attention execution stays in the shared FA4 callable.
            attn_module, _ = initialize_attn_module_and_func(
                "te",
                num_attention_heads,
                num_qk_channels,
                num_v_channels,
                softmax_scale,
                attn_mask_type=attn_mask_type,
                qkv_format=qkv_format,
                num_gqa_groups=num_gqa_groups,
                **kwargs,
            )
        return attn_module, attn_func
    elif attn_impl == "flex":
        attn_module = FlexAttention()
        # We still return the module and a reference to its call for parity with other backends
        attn_func = attn_module.__call__
        return attn_module, attn_func
    elif attn_impl == "magi":
        # MagiAttention (Flex-Flash-Attention / context-parallel). The FFA kernel
        # requires q/k/v to share a single head_dim <= 128, so MLA-style attention
        # (e.g. DeepSeek-V3, where num_qk_channels != num_v_channels) is unsupported.
        if num_qk_channels != num_v_channels:
            raise ValueError(
                f"attn_impl='magi' requires equal q/k and v head_dim, got "
                f"num_qk_channels={num_qk_channels} != num_v_channels={num_v_channels}. "
                "MLA-style attention (e.g. DeepSeek-V3 / Moonlight) is not supported by MagiAttention."
            )
        if num_qk_channels > 128:
            raise ValueError(
                f"attn_impl='magi' supports head_dim <= 128, got {num_qk_channels} "
                "(e.g. Gemma3 / Qwen3.5 full-attention layers use 256)."
            )
        # requires magi_attention; the guards above are exercised on CPU but the
        # kernel build is not, so exclude it from coverage.
        from nemo_automodel.components.distributed.context_parallel.magi import (  # pragma: no cover - requires magi_attention
            make_magi_attn_func,
        )

        attn_func = make_magi_attn_func(softmax_scale=softmax_scale)  # pragma: no cover - requires magi_attention
        return None, attn_func  # pragma: no cover - requires magi_attention
    else:
        raise ValueError(f"Unsupported attention implementation: {attn_impl}")


def preprocess_args_and_kwargs_for_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attention_mask: torch.Tensor | None,
    attn_impl: str,
    *,
    fa4_physical_layout: bool = False,
    **kwargs: Any,  # noqa: ANN401
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:  # noqa: ANN401
    """Preprocess attention inputs based on backend requirements.

    Args:
        q: Query tensor of shape [batch, sequence, heads, head_dim] or
            [tokens, heads, head_dim] for THD input.
        k: Key tensor of shape [batch, sequence, kv_heads, head_dim] or
            [tokens, kv_heads, head_dim] for THD input.
        v: Value tensor with the same leading layout as ``k`` and an optional
            distinct value head dimension.
        attention_mask: Optional tensor of shape [batch, sequence] for padding
            or indexed packing, or [batch, 1, sequence, sequence] for an
            explicit dense mask. TE accepts only a binary [batch, sequence]
            padding mask (1/True for valid tokens, 0/False for padding).
            Packed TE inputs require None and THD sequence metadata instead.
        attn_impl: Attention backend name.
        fa4_physical_layout: Model-owned eligibility for physical-prefix THD and
            a conservative host maximum. False preserves compact dispatch. The
            dependency compatibility check still gates physical buffer use.
        **kwargs: Backend metadata. Prepared THD FA4 uses private compact offsets
            [documents + 1] and indices [valid_tokens] computed once at model entry;
            outputs retain [physical_tokens, heads, channels] layout. Packed FA4 accepts ``cu_seqlens`` of shape
            [documents + 1] and ``packed_token_indices`` of shape [tokens].
            For SDPA and FA4, a positive left ``window_size`` counts visible
            keys including the current token; negative/None means unbounded.
            The legacy TE branch forwards its backend-specific distances unchanged.
            Packed TE accepts ``cu_seqlens`` of shape [documents + 1] and
            optional ``cu_seqlens_padded`` with the same shape, both int32,
            together with an integer ``max_seqlen``.

    Returns:
        Query, key, and value tensors in the backend layout plus its keyword
        arguments. SDPA/flex transpose to [batch, heads, sequence, head_dim];
        TE/Magi retain the input layout. FA4 accepts BSHD or model-prepared THD;
        the validated physical-prefix route retains THD tensors, otherwise valid
        tokens are gathered and scattered by the existing compact route.
        Packed BSHD FA4 tensors are unpadded to [tokens, heads,
        head_dim]; the FA4 callable restores its output to BSHD using the value
        head dimension.

    Raises:
        ValueError: If the selected backend cannot consume the input layout.
    """
    attn_kwargs: dict[str, Any]  # noqa: ANN401
    # Create attention kwargs based on backend
    if attn_impl == "te":
        attn_kwargs = {
            "window_size": kwargs.get("window_size", (-1, 0)),
        }
        if attention_mask is not None:
            if attention_mask.ndim != 2:
                raise ValueError(
                    "attn_impl='te' expects a 2D [batch, sequence] padding mask; "
                    f"got attention_mask with shape {tuple(attention_mask.shape)}. "
                    "For packed sequences, use THD with cu_seqlens and attention_mask=None."
                )
            padding_mask = attention_mask.logical_not()
            attn_kwargs.update(
                {
                    "attn_mask_type": "padding_causal",
                    "attention_mask": padding_mask.unsqueeze(1).unsqueeze(2),
                }
            )
        elif "cu_seqlens" in kwargs:
            attn_kwargs.update(
                {
                    "qkv_format": "thd",
                    "attn_mask_type": "padding_causal",
                    "cu_seqlens_q": kwargs["cu_seqlens"],
                    "cu_seqlens_kv": kwargs["cu_seqlens"],
                }
            )
            if kwargs.get("cu_seqlens_padded") is not None:
                pad_between_seqs = kwargs.get("pad_between_seqs")
                if pad_between_seqs is None:
                    # Direct callers may not have run THD batch/model preparation.
                    # Include the final offset so tail-only padding is detected.
                    pad_between_seqs = not torch.equal(kwargs["cu_seqlens_padded"], kwargs["cu_seqlens"])
                attn_kwargs.update(
                    {
                        "cu_seqlens_q_padded": kwargs["cu_seqlens_padded"],
                        "cu_seqlens_kv_padded": kwargs["cu_seqlens_padded"],
                        "pad_between_seqs": pad_between_seqs,
                    }
                )
            if "max_seqlen" in kwargs:
                attn_kwargs.update(
                    {
                        "max_seqlen_q": kwargs["max_seqlen"],
                        "max_seqlen_kv": kwargs["max_seqlen"],
                    }
                )
        elif "cu_seqlens_q" in kwargs and "cu_seqlens_kv" in kwargs:
            attn_kwargs.update(
                {
                    "qkv_format": "thd",
                    "attn_mask_type": "padding_causal",
                    "cu_seqlens_q": kwargs["cu_seqlens_q"],
                    "cu_seqlens_kv": kwargs["cu_seqlens_kv"],
                }
            )
            if "cu_seqlens_q_padded" in kwargs:
                attn_kwargs.update(
                    {
                        "cu_seqlens_q_padded": kwargs["cu_seqlens_q_padded"],
                        "pad_between_seqs": True,
                    }
                )
            if "cu_seqlens_kv_padded" in kwargs:
                attn_kwargs["cu_seqlens_kv_padded"] = kwargs["cu_seqlens_kv_padded"]
            if "max_seqlen_q" in kwargs:
                attn_kwargs["max_seqlen_q"] = kwargs["max_seqlen_q"]
            if "max_seqlen_kv" in kwargs:
                attn_kwargs["max_seqlen_kv"] = kwargs["max_seqlen_kv"]

    elif attn_impl == "fa4":
        is_thd = kwargs.get("qkv_format") == "thd"
        if is_thd:
            if q.ndim != 3 or kwargs.get("_fa4_cu_seqlens") is None or kwargs.get("packed_token_indices") is None:
                raise ValueError("FA4 THD requires [physical_tokens, heads, channels] and model-entry metadata")
            if k.ndim != 3 or v.ndim != 3 or q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
                raise ValueError("FA4 prepared THD requires equal physical Q/K/V token lengths")
        elif q.ndim != 4 or kwargs.get("cu_seqlens_padded") is not None:
            raise ValueError("FA4 requires BSHD or prepared THD inputs")
        if attention_mask is not None and attention_mask.ndim != 2:
            raise ValueError(
                "attn_impl='fa4' cannot consume an explicit attention_mask "
                f"(got shape {tuple(attention_mask.shape)}), even with cu_seqlens. Use attn='te'/'sdpa'."
            )
        # FA4 keeps BSHD axis order and gathers valid tokens below -- no transpose.
        # Window convention differs from the rest of the codebase: here (-1, 0) means
        # "causal, unbounded left context", whereas FA4 spells unbounded as None and
        # derives `local` from a non-None left window (_resolve_causal_local_window).
        attn_kwargs = {"causal": True}
        window_size = kwargs.get("window_size", (-1, 0))
        left_window, right_window = window_size if isinstance(window_size, tuple) else (window_size, 0)
        if left_window == 0:
            raise ValueError("FA4 window_size must include at least the current token (left window >= 1)")
        # SDPA/native callers count the current token in W. CuTe instead
        # accepts an inclusive distance into the past, so its left bound is W-1.
        attn_kwargs["window_size"] = (
            None if left_window is None or left_window < 0 else left_window - 1,
            None if right_window is None or right_window <= 0 else right_window,
        )
        for opt in ("softcap", "learnable_sink"):
            if kwargs.get(opt) is not None:
                attn_kwargs[opt] = kwargs[opt]

        cu_seqlens = kwargs.get("_fa4_cu_seqlens", kwargs.get("cu_seqlens"))
        unpad_indices = kwargs.get("packed_token_indices")
        max_seqlen = kwargs.get("_fa4_max_seqlen", kwargs.get("max_seqlen"))
        if cu_seqlens is None and attention_mask is not None and attention_mask.ndim == 2:
            if attention_mask.numel() == 0:
                raise ValueError("FA4 attention_mask must contain at least one valid token")
            if attention_mask.dtype != torch.bool and int(attention_mask.max().item()) > 1:
                raise ValueError(
                    "Packed FA4 inputs require dataset-provided cu_seqlens, max_seqlen, and packed_token_indices."
                )
            valid_tokens = attention_mask.bool()
            seqlens = valid_tokens.sum(dim=-1)
            seqlens = seqlens[seqlens > 0]
            unpad_indices = torch.nonzero(valid_tokens.flatten(), as_tuple=False).flatten()
            cu_seqlens = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
            max_seqlen = int(seqlens.max().item()) if seqlens.numel() else 0

        if cu_seqlens is not None and unpad_indices is not None and (cu_seqlens.ndim != 1 or unpad_indices.ndim != 1):
            raise ValueError(
                "Packed FA4 metadata must be flattened once at model entry after microbatch splitting; "
                f"got indices={tuple(unpad_indices.shape)} and cu_seqlens={tuple(cu_seqlens.shape)}."
            )

        if cu_seqlens is not None and max_seqlen is None:
            raise ValueError("FA4 cu_seqlens requires max_seqlen")
        if is_thd and isinstance(max_seqlen, int) and fa4_physical_layout:
            interface_sha = _fa4_interface_sha256()
            if interface_sha in (
                _FA4_PREVIOUS_INTERFACE_SHA256,
                _FA4_ORIGINAL_INTERFACE_SHA256,
                _FA4_PHYSICAL_INTERFACE_SHA256,
            ):
                # A conservative host bound selects the existing multi-block specialization.
                # Actual document lengths, masking and native stride guards are unchanged.
                max_seqlen = max(max_seqlen, 129)
            if interface_sha == _FA4_PHYSICAL_INTERFACE_SHA256:
                attn_kwargs.update(
                    cu_seqlens_q=kwargs["_fa4_physical_cu_seqlens"],
                    cu_seqlens_kv=kwargs["_fa4_physical_cu_seqlens"],
                    seqused_q=kwargs["_fa4_seqused"],
                    seqused_kv=kwargs["_fa4_seqused"],
                    max_seqlen_q=max_seqlen,
                    max_seqlen_kv=max_seqlen,
                )
                return q, k, v, attn_kwargs

        if is_thd:
            q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        if cu_seqlens is not None:
            attn_kwargs["cu_seqlens_q"] = cu_seqlens
            attn_kwargs["cu_seqlens_kv"] = cu_seqlens
            attn_kwargs["max_seqlen_q"] = max_seqlen
            attn_kwargs["max_seqlen_kv"] = max_seqlen

            if q.ndim == 4:
                padded_output_shape = (*(q.shape[1:-1] if is_thd else q.shape[:-1]), v.shape[-1])
                flat_q = q.reshape(-1, *q.shape[2:])
                flat_k = k.reshape(-1, *k.shape[2:])
                flat_v = v.reshape(-1, *v.shape[2:])
                if unpad_indices is None:
                    q, k, v = flat_q, flat_k, flat_v
                else:
                    unpad_indices = unpad_indices.to(device=q.device, dtype=torch.long)
                    q = flat_q.index_select(0, unpad_indices)
                    k = flat_k.index_select(0, unpad_indices)
                    v = flat_v.index_select(0, unpad_indices)
                    attn_kwargs["packed_token_indices"] = unpad_indices
                attn_kwargs["_fa4_padded_output_shape"] = padded_output_shape
        elif "cu_seqlens_q" in kwargs and "cu_seqlens_kv" in kwargs:
            attn_kwargs["cu_seqlens_q"] = kwargs["cu_seqlens_q"]
            attn_kwargs["cu_seqlens_kv"] = kwargs["cu_seqlens_kv"]
            if "max_seqlen_q" in kwargs:
                attn_kwargs["max_seqlen_q"] = kwargs["max_seqlen_q"]
            if "max_seqlen_kv" in kwargs:
                attn_kwargs["max_seqlen_kv"] = kwargs["max_seqlen_kv"]

    elif attn_impl == "flex":
        attn_kwargs = kwargs
        # Transpose for SDPA
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
    elif attn_impl == "magi":  # pragma: no cover - requires magi_attention
        # magi's attn_func consumes the native [b, s, nh, hd] / [t, nh, hd] layout
        # directly (no transpose). Forward the genuine mask metadata so the FFA key
        # matches what the other backends would build: an explicit ``magi_attn_spec``
        # (arbitrary AttnSlice mask, e.g. a prefix tree) takes priority, else
        # ``cu_seqlens`` selects a varlen/block-diagonal (packed) mask; absence of
        # both means a single causal sequence.
        attn_kwargs = {}
        for _k in ("magi_attn_spec", "cu_seqlens", "cu_seqlens_q", "window_size"):
            if kwargs.get(_k) is not None:
                attn_kwargs[_k] = kwargs[_k]
    else:  # sdpa
        attn_kwargs = {}
        # Transpose for SDPA
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        window_size = kwargs.get("window_size", (-1, 0))
        left_window, right_window = window_size if isinstance(window_size, tuple) else (window_size, 0)
        has_local_window = (left_window is not None and left_window >= 0) or (
            right_window is not None and right_window > 0
        )
        key_mask = None
        explicit_mask = None
        if attention_mask is not None:
            if attention_mask.dim() <= 2:
                key_mask = attention_mask.to(device=q.device, dtype=torch.bool)
                # Tensor-value branches cannot be captured by fullgraph compilation.
                # Preserve the supplied mask in compiled attention; eager all-valid
                # batches can still use SDPA's implicit causal fast path.
                has_padding_mask = torch.compiler.is_compiling() or not bool(key_mask.all().item())
            else:
                explicit_mask = attention_mask.to(device=q.device)
                has_padding_mask = False
        else:
            has_padding_mask = False

        if has_local_window or has_padding_mask:
            q_len = q.shape[-2]
            kv_len = k.shape[-2]
            kv_offset = max(kv_len - q_len, 0)
            q_pos = torch.arange(q_len, device=q.device) + kv_offset
            kv_pos = torch.arange(kv_len, device=q.device)
            causal_mask = kv_pos.unsqueeze(0) <= q_pos.unsqueeze(1)

            if left_window is not None and left_window >= 0:
                causal_mask = causal_mask & (kv_pos.unsqueeze(0) > q_pos.unsqueeze(1) - left_window)
            if right_window is not None and right_window > 0:
                causal_mask = causal_mask & (kv_pos.unsqueeze(0) <= q_pos.unsqueeze(1) + right_window)

            if has_padding_mask:
                assert key_mask is not None
                if key_mask.shape[-1] != kv_len:
                    key_mask = key_mask[..., -kv_len:]
                causal_mask = causal_mask.unsqueeze(0).unsqueeze(0) & key_mask[:, None, None, :]

            attn_kwargs["attn_mask"] = causal_mask
            attn_kwargs["is_causal"] = False
        elif explicit_mask is not None:
            attn_kwargs["attn_mask"] = explicit_mask
            attn_kwargs["is_causal"] = False
        else:
            attn_kwargs["is_causal"] = True

    return q, k, v, attn_kwargs


def postprocess_output_for_attn(x: torch.Tensor, attn_impl: str) -> torch.Tensor:
    """Postprocess attention output based on attn_impl requirements."""
    if attn_impl in ("sdpa", "flex"):
        x = x.transpose(1, 2).contiguous()
    return x
