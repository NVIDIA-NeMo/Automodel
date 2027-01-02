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

import functools
import logging
import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypedDict, overload

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import BackwardCFunction
from torch.distributed.tensor import DTensor
from transformers import BitsAndBytesConfig

from nemo_automodel.components._peft.config import PeftConfig as PeftConfig
from nemo_automodel.components._peft.lora_experts import (
    GroupedExpertsDeepEPLoRA,
    GroupedExpertsLoRA,
)
from nemo_automodel.components._peft.lora_experts_mxfp4 import (
    GroupedExpertsDeepEPLoRAMXFP4,
    GroupedExpertsLoRAMXFP4,
)
from nemo_automodel.components._peft.lora_experts_nvfp4 import GroupedExpertsDeepEPLoRANVFP4, GroupedExpertsLoRANVFP4
from nemo_automodel.components._peft.lora_kernel import (
    lora_da_dx_update_wrapper,
    lora_db_update_wrapper,
    lora_forward_wrapper,
)
from nemo_automodel.components._peft.module_matcher import ModuleMatcher
from nemo_automodel.components.models.common.lm_head import LMHead
from nemo_automodel.components.moe.layers import GroupedExperts, GroupedExpertsDeepEP, GroupedExpertsTE
from nemo_automodel.components.moe.mok_experts import GroupedExpertsMoK
from nemo_automodel.components.moe.quantized_experts import PackedParameterProvider, packed_expert_parameters
from nemo_automodel.shared.import_utils import safe_import, safe_import_te
from nemo_automodel.shared.tp_linear import tp_linear_forward
from nemo_automodel.shared.utils import dtype_from_str

HAS_BNB, bitsandbytes = safe_import("bitsandbytes")
HAS_TE, transformer_engine = safe_import_te()

if TYPE_CHECKING:
    from transformer_engine.pytorch import Linear as _TELinear
else:
    _TELinear = transformer_engine.pytorch.Linear if HAS_TE else nn.Linear

logger = logging.getLogger(__name__)


class _ExpertAdapterArgs(TypedDict):
    lora_dim: int
    alpha: int
    lora_A_init_method: str
    lora_dtype: torch.dtype | str | None


def _extract_base_dtype(
    quantization_config: BitsAndBytesConfig, default_dtype: torch.dtype = torch.bfloat16
) -> torch.dtype:
    if hasattr(quantization_config, "bnb_4bit_compute_dtype"):
        return quantization_config.bnb_4bit_compute_dtype
    return default_dtype


class LinearLoRA(nn.Linear):
    """
    Linear + LoRA, maintains ckpts structure (i.e. Linear's weight/bias remain at the same FQN).

    The _init_wrapper and _forward methods provide the LoRA functionality. We want to be able to
    use those inside LinearLoRA but also for monkey-patching modules, without repeating the
    same code -> therefore those are decorated with @staticmethod.
    """

    dim: int
    scale: float
    use_dora: bool
    use_memory_efficient_lora: bool
    super_fwd: Callable[[torch.Tensor], torch.Tensor]
    lora_A: nn.Linear | _TELinear
    lora_B: nn.Linear | _TELinear
    dropout_p: float
    dropout_position: Literal["pre", "post"]
    lora_magnitude: nn.Parameter

    # Per-token adapter gate installed by :func:`lora_token_gate`; ``None`` applies LoRA to every token.
    _lora_token_gate: torch.Tensor | None = None
    # Module path set by ``patch_linear_module`` when a ``layer_name`` is given; used in error messages.
    _layer_name: str | None = None

    def __init__(
        self,
        orig_linear: nn.Linear,
        dim: int = 8,
        alpha: int = 32,
        use_dora: bool = False,
        dropout: float = 0.0,
        dropout_position: Literal["pre", "post"] = "post",
        lora_A_init_method: str = "xavier",
        lora_dtype: torch.dtype | str | None = None,
        use_memory_efficient_lora: bool = True,
    ) -> None:
        """
        LinearLora constructor.

        Args:
            orig_linear (nn.Module): the linear module to augment.
            dim (int): lora's dim in_features -> dim -> out_features.
            alpha (int): lora's scaling alpha.
            dropout (float): dropout prob (default: 0.0).
            dropout_position (str): where to apply dropout rel. to lora (choices= ['pre', 'post'], default=post)
            lora_A_init_method (str): init method for lora_A (choices= ['xavier', 'uniform'])
            lora_dtype (torch.dtype): weight's dtype, by default will use orig_linear's but if they
            are quantized weights (e.g. 4bit) needs to be specified explicitly.
        """
        assert isinstance(orig_linear, nn.Linear)
        super(LinearLoRA, self).__init__(
            in_features=orig_linear.in_features,
            out_features=orig_linear.out_features,
            bias=orig_linear.bias is not None,
            device=orig_linear.weight.device,
            dtype=orig_linear.weight.dtype,
        )
        # copy weights
        self.weight.data.copy_(orig_linear.weight.data)
        if orig_linear.bias is not None:
            self.bias.data.copy_(orig_linear.bias.data)
        # initialize the adapte
        LinearLoRA._init_adapter(
            self,
            dim=dim,
            alpha=alpha,
            use_dora=use_dora,
            dropout=dropout,
            dropout_position=dropout_position,
            lora_A_init_method=lora_A_init_method,
            lora_dtype=lora_dtype,
            use_memory_efficient_lora=use_memory_efficient_lora,
        )

    def _adapter_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolve tensor weights at the optional Transformer Engine boundary."""
        a, b = self.lora_A.weight, self.lora_B.weight
        if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
            raise TypeError("LoRA projections must expose tensor weights")
        return a, b

    @torch.no_grad
    def init_lora_weights(self, init_method: str) -> None:
        """
        Initialize the LoRA weights.

        Args:
            init_method (str): Method to initialize the LoRA weights.
        """
        a, b = self._adapter_weights()
        if init_method == "xavier":
            nn.init.xavier_normal_(a.data)
        else:
            nn.init.kaiming_uniform_(a.data, a=math.sqrt(5))
        b.data.fill_(0)

    @torch.no_grad
    @staticmethod
    def _init_adapter(
        obj: "LinearLoRA",
        dim: int = 8,
        alpha: int = 32,
        use_dora: bool = False,
        dropout: float = 0.0,
        dropout_position: Literal["pre", "post"] = "post",
        lora_A_init_method: str = "xavier",
        lora_dtype: torch.dtype | str | None = None,
        use_memory_efficient_lora: bool = True,
    ) -> None:
        """
        Adds LoRA weights to obj. Obj is either a LinearLoRA or an nn.Module (when monkey-patching).

        Args:
            obj (LinearLoRA | nn.Module): input module to adapt.
            dim (int): lora's dim in_features -> dim -> out_features.
            alpha (int): lora's scaling alpha.
            dropout (float): dropout prob (default: 0.0).
            dropout_position (str): where to apply dropout rel. to lora (choices= ['pre', 'post'], default=post)
            lora_A_init_method (str): init method for lora_A (choices= ['xavier', 'uniform'])
            lora_dtype (torch.dtype): weight's dtype, by default will use orig_linear's but if they
            are quantized weights (e.g. 4bit) needs to be specified explicitly.
        """
        obj.dim = dim
        obj.scale = alpha / dim
        obj.use_dora = bool(use_dora)
        obj.use_memory_efficient_lora = bool(use_memory_efficient_lora)

        # Freezer
        device = obj.weight.device
        obj.weight.requires_grad = False
        if obj.bias is not None:
            obj.bias.requires_grad = False

        in_features = obj.in_features
        out_features = obj.out_features
        if isinstance(lora_dtype, str):
            lora_dtype = dtype_from_str(lora_dtype)
        assert lora_dtype is None or isinstance(lora_dtype, torch.dtype)
        dtype = lora_dtype or obj.weight.dtype

        if HAS_TE and isinstance(obj, transformer_engine.pytorch.Linear):
            obj.lora_A = transformer_engine.pytorch.Linear(
                in_features=in_features, out_features=dim, bias=False, device=device, params_dtype=dtype
            )
            obj.lora_B = transformer_engine.pytorch.Linear(
                in_features=dim, out_features=out_features, bias=False, device=device, params_dtype=dtype
            )
        else:
            obj.lora_A = nn.Linear(in_features, dim, bias=False, dtype=dtype, device=device)
            obj.lora_B = nn.Linear(dim, out_features, bias=False, dtype=dtype, device=device)
        LinearLoRA.init_lora_weights(obj, lora_A_init_method)
        obj.dropout_p = dropout
        assert dropout_position in ["pre", "post"], ("dropout position can only be pre/post", dropout_position)
        obj.dropout_position = dropout_position

        if obj.use_dora:
            obj.lora_magnitude = nn.Parameter(
                torch.empty(out_features, dtype=dtype, device=device),
                requires_grad=True,
            )
            LinearLoRA.init_dora_magnitude(obj)

    @torch.no_grad
    def init_dora_magnitude(self) -> None:
        """Set the DoRA magnitude vector to the row-wise L2 norm of the current base weight.

        ``self.weight`` is a Tensor of shape [out_features, in_features] and may be a DTensor
        (for example ``Shard(0)`` under FSDP2, or ``Shard(0)``/``Shard(1)`` under TP).
        ``self.lora_magnitude`` is a Tensor of shape [out_features], updated in place so the
        parameter object is kept; when it is a DTensor, the norm is redistributed to its placements
        first. The norm is computed in the weight's dtype and cast to the magnitude's dtype.

        Called at adapter creation and again after the base checkpoint is loaded, because on
        the meta-device path the weight only gets its real values after the adapter exists.
        """
        weight_norm = torch.linalg.norm(self.weight, dim=1)
        magnitude = self.lora_magnitude
        if isinstance(magnitude, DTensor):
            weight_norm = weight_norm.redistribute(magnitude.device_mesh, magnitude.placements)
        magnitude.copy_(weight_norm)

    def _dora_weight_norm(self) -> torch.Tensor:
        """
        Compute the detached weight norm used by DoRA.
        """
        # ΔW = B @ A, shapes: [out, dim] @ [dim, in] => [out, in]
        a, b = self._adapter_weights()
        delta_w = (b @ a).detach().to(self.weight.dtype)
        weight = self.weight.to(self.weight.dtype)
        weight_norm = torch.linalg.norm(weight + self.scale * delta_w, dim=1).to(weight.dtype)
        return weight_norm.detach()

    def materialize_effective_weight(self) -> torch.Tensor:
        """Return the differentiable dense weight represented by this LoRA layer.

        Returns:
            Tensor of shape [out_features, in_features] containing the frozen base
            weight plus the scaled LoRA update.

        Raises:
            RuntimeError: If training-time dropout makes one fixed effective weight
                unable to represent the layer's stochastic forward pass.
            NotImplementedError: If DoRA, a delegated linear implementation, or an
                unsupported quantized or non-strided weight layout is active.
        """
        if self.training and self.dropout_p > 0.0:
            raise RuntimeError("materialize_effective_weight does not support active LoRA training dropout")
        if self.use_dora:
            raise NotImplementedError("materialize_effective_weight does not support DoRA")
        if getattr(self, "super_fwd", None) is not None or getattr(self, "quant_state", None) is not None:
            raise NotImplementedError(
                "materialize_effective_weight supports only ordinary torch linear weights, not delegated or "
                "quantized linear implementations"
            )
        if self.weight.layout != torch.strided or self.weight.is_quantized:
            raise NotImplementedError(
                "materialize_effective_weight supports only dense, strided, non-quantized linear weights"
            )
        a, b = self._adapter_weights()
        return self.weight + self.scale * (b @ a)

    def _should_use_memory_efficient_lora(self, x: torch.Tensor) -> bool:
        """Return whether this LoRA branch can use the custom autograd path."""
        if not self.use_memory_efficient_lora:
            return False
        if isinstance(x, DTensor):
            return False
        if isinstance(self.lora_A.weight, DTensor):
            return False
        if isinstance(self.lora_B.weight, DTensor):
            return False
        if torch.compiler.is_compiling():
            return False
        if HAS_TE and isinstance(self.lora_A, transformer_engine.pytorch.Linear):
            return False
        return True

    @overload
    def forward(self, input: torch.Tensor) -> torch.Tensor: ...

    @overload
    def forward(self, *, x: torch.Tensor) -> torch.Tensor: ...

    def forward(self, input: torch.Tensor | None = None, *, x: torch.Tensor | None = None) -> torch.Tensor:
        """
        Forward pass through the original linear layer augmented with the LoRA pathway.

        Applies LoRA either before or after the dropout, depending on the configuration.
        The result of the original linear transformation is combined with the LoRA output.

        Args:
            input: Input activations, with the same layout and DTensor contract as ``x``.
                Accepts the standard ``nn.Linear`` keyword; supply either ``input`` or ``x``.
            x (Tensor): Input activations of shape ``[B, S, in_features]``
                (``B`` = batch, ``S`` = sequence) or ``[N, in_features]``
                (``N`` = flattened tokens).  May be a DTensor: a 3-D DTensor
                sharded on dim 0 or 1 (e.g. ``Shard(1)`` from sequence
                parallelism) routes the base projection through ``torch.bmm``;
                replicated or last-dimension-sharded inputs (``Shard(2)`` or
                ``Shard(-1)``) take ``F.linear``, which under async-TP tracing
                is the fusable native linear graph.

        Returns:
            Tensor: Output of shape ``[..., out_features]`` with the same
            leading dimensions as ``x``; a DTensor if ``x`` and the weights
            are DTensors.
        """
        if input is not None:
            if x is not None:
                raise TypeError("Pass either x or input to LoRA forward, not both")
            x = input
        if x is None:
            raise TypeError("LoRA forward requires an input tensor")
        # pylint: disable=C0115,C0116
        # If LinearLoRA is used to monkey-patch a nn.Linear module, we want to use nn.Linear's
        # forward in the case where it uses quantized weights. We store a reference to nn.Linear's
        # forward in `super_fwd` attribute. If the attribute does not exist we do the usual linear.
        if (fwd := getattr(self, "super_fwd", None)) is not None:
            assert fwd != self.forward
            res = fwd(x)
        else:
            # TE Linear can expose an empty .bias tensor (numel()==0) when bias=False; treat as no bias.
            bias = self.bias
            if bias is not None and bias.numel() == 0:
                bias = None
            res = tp_linear_forward(x, self.weight, bias, mm_for_2d_compile=False)

        if self._lora_token_gate is not None:
            return res + self._gated_lora_forward(x)

        if not self.use_dora:
            if self.dropout_position == "pre":
                x = F.dropout(x, p=self.dropout_p, training=self.training)

            # Apply scale before lora_B to keep lora_res as a Partial tensor.
            # This allows both res and lora_res to remain Partial, so only one reduce-scatter is needed after addition.
            # Multiplying after lora_B would convert Partial to Replicate, causing an extra reduce-scatter operation.
            use_memory_efficient_lora = self._should_use_memory_efficient_lora(x)
            if use_memory_efficient_lora:
                a, b = self._adapter_weights()
                if self.dropout_position == "pre" or not self.training or self.dropout_p == 0.0:
                    return apply_memory_efficient_lora(x, a, b, self.scale, False, res)
                lora_res = apply_memory_efficient_lora(x, a, b, self.scale, False)
            else:
                lora_res = self.lora_B(self.lora_A(x) * self.scale)
            if self.dropout_position == "post":
                lora_res = F.dropout(lora_res, p=self.dropout_p, training=self.training)
            if use_memory_efficient_lora:
                return lora_res.add_(res)
            return res + lora_res

        if getattr(self, "lora_magnitude", None) is None:
            raise RuntimeError("use_dora=True but lora_magnitude was not initialized")

        if self.dropout_position == "pre" and self.training and self.dropout_p > 0.0:
            x_lora = F.dropout(x, p=self.dropout_p, training=True)
            base_result = None
        else:
            x_lora = x
            base_result = res

        lora_result = self.lora_B(self.lora_A(x_lora))
        if self.dropout_position == "post":
            lora_result = F.dropout(lora_result, p=self.dropout_p, training=self.training)

        # Compute DoRA scaling factor.
        weight_norm = self._dora_weight_norm()
        mag = self.lora_magnitude.to(x.dtype)
        weight_norm = weight_norm.to(x.dtype)

        # Broadcast magnitude scaling across batch/sequence dimensions.
        mag_norm_scale = mag / weight_norm
        if res.dim() == 3:
            mag_norm_scale = mag_norm_scale.view(1, 1, -1)
        else:
            mag_norm_scale = mag_norm_scale.view(1, -1)

        # HF PEFT subtracts bias from base_result before applying scaling terms.
        if base_result is not None:
            bias = self.bias
            if bias is not None and bias.numel() > 0:
                base_no_bias = base_result - bias
            else:
                base_no_bias = base_result
        else:
            # Recompute base linear output without bias on x_lora (see HF PEFT DoraLinearLayer.forward).
            base_no_bias = F.linear(x_lora, self.weight, None)

        dora_extra = (mag_norm_scale - 1) * base_no_bias + mag_norm_scale * lora_result * self.scale
        return res + dora_extra

    def _gated_lora_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the LoRA update with the per-token gate from :func:`lora_token_gate` applied.

        The gate scales the rank-``dim`` hidden activation ``lora_A(x)``, so tokens with gate 0
        receive no update and contribute no gradient to ``lora_A``/``lora_B``.

        Args:
            x: Input activations, Tensor of shape [batch, sequence, in_features] whose leading
                dimensions equal the installed gate's shape, or flattened [batch * sequence,
                in_features]. DTensor inputs are not supported.

        Returns:
            Tensor of shape [..., out_features] with the same leading dimensions as ``x``: the
            gated LoRA update, without the base projection.
        """
        if self.use_dora:
            raise NotImplementedError("lora_token_gate does not support DoRA adapters.")
        if isinstance(x, DTensor):
            raise NotImplementedError("lora_token_gate does not support DTensor activations (tensor parallelism).")
        gate = self._lora_token_gate
        if gate is None:
            raise RuntimeError("A token gate must be installed before gated LoRA execution.")
        # Only the exact leading shape or the flattened 2-D form: a permuted layout (e.g. a [batch, sequence]
        # gate on a sequence-first input) has the same token count but would route the wrong tokens.
        if gate.shape != x.shape[:-1] and not (x.dim() == 2 and gate.numel() == x.shape[0]):
            raise ValueError(
                f"lora_token_gate of shape {tuple(gate.shape)} does not match the LoRA input "
                f"{self._layer_name or type(self).__name__} of shape {tuple(x.shape)}; expected leading "
                f"dimensions {tuple(gate.shape)} or a flattened [{gate.numel()}, in_features] input."
            )
        if self.dropout_position == "pre":
            x = F.dropout(x, p=self.dropout_p, training=self.training)
        hidden = self.lora_A(x)
        hidden = hidden * (gate.reshape(hidden.shape[:-1]).unsqueeze(-1).to(hidden.dtype) * self.scale)
        lora_res = self.lora_B(hidden)
        if self.dropout_position == "post":
            lora_res = F.dropout(lora_res, p=self.dropout_p, training=self.training)
        return lora_res


class TritonLinearLoRA(LinearLoRA):
    """
    Subclass of LinearLoRA that uses triton kernels for forward and backward passes.

    Args:
        orig_linear (nn.Module): the linear module to augment.
        dim (int): lora's dim in_features -> dim -> out_features.
        alpha (int): lora's scaling alpha.
        dropout (float): dropout prob (default: 0.0).
        dropout_position (str): where to apply dropout rel. to lora (choices= ['pre', 'post'], default=post)
        lora_A_init_method (str): init method for lora_A (choices= ['xavier', 'uniform'])
        lora_dtype (torch.dtype): weight's dtype, by default will use orig_linear's but if they
        are quantized weights (e.g. 4bit) needs to be specified explicitly.
    """

    @overload
    def forward(self, input: torch.Tensor) -> torch.Tensor: ...

    @overload
    def forward(self, *, x: torch.Tensor) -> torch.Tensor: ...

    def forward(self, input: torch.Tensor | None = None, *, x: torch.Tensor | None = None) -> torch.Tensor:
        """
        Forward function for LoRA with triton kernels.

        Args:
            input: Tensor of shape [batch, sequence, input_features] or [tokens, input_features].
                Accepts the standard ``nn.Linear`` keyword; supply either ``input`` or ``x``.
            x: Alias for ``input`` with the same layout, retained for existing callers.

        Returns:
            Tensor of shape [batch, sequence, output_features] or [tokens, output_features],
            matching the input's leading dimensions.
        """
        if input is not None:
            if x is not None:
                raise TypeError("Pass either x or input to LoRA forward, not both")
            x = input
        if x is None:
            raise TypeError("LoRA forward requires an input tensor")
        # If LinearLoRA is used to monkey-patch a nn.Linear module, we want to use nn.Linear's
        # forward in the case where it uses quantized weights. We store a reference to nn.Linear's
        # forward in `super_fwd` attribute. If the attribute does not exist we do the usual linear.
        if (fwd := getattr(self, "super_fwd", None)) is not None:
            assert fwd != self.forward
            res = fwd(x)
        else:
            res = F.linear(x, self.weight, self.bias)

        if self._lora_token_gate is not None:
            return res + self._gated_lora_forward(x)

        if self.dropout_position == "pre":
            x = F.dropout(x, p=self.dropout_p, training=self.training)
        if self.use_memory_efficient_lora:
            a, b = self._adapter_weights()
            if self.dropout_position == "pre" or not self.training or self.dropout_p == 0.0:
                return apply_memory_efficient_lora(x, a, b, self.scale, True, res)
            lora_res = apply_memory_efficient_lora(x, a, b, self.scale, True)
        else:
            lora_res = self.lora_B(self.lora_A(x) * self.scale)
        if self.dropout_position == "post":
            lora_res = F.dropout(lora_res, p=self.dropout_p, training=self.training)
        if self.use_memory_efficient_lora:
            return lora_res.add_(res)

        return res + lora_res


@functools.cache
def _patched_linear_lora_class(linear_lora_cls: type[LinearLoRA], cls: type[nn.Module]) -> type[LinearLoRA]:
    """Return the LoRA subclass shared by every linear patched with this (adapter, base) class pair.

    Cached for the process lifetime and never invalidated; per-module adapter state must stay on the instance.
    """
    return type("PatchedLinearLoRA", (linear_lora_cls, cls), {})


def patch_linear_module(
    orig_linear: nn.Linear | _TELinear,
    dim: int = 8,
    alpha: int = 32,
    use_dora: bool = False,
    dropout: float = 0.0,
    dropout_position: Literal["pre", "post"] = "post",
    lora_A_init_method: str = "xavier",
    lora_dtype: torch.dtype | str | None = None,
    use_memory_efficient_lora: bool = True,
    use_triton: bool = True,
    layer_name: str | None = None,
) -> nn.Linear:
    """
    Monkey-patches a nn.Linear (orig_linear param) to be a LinearLoRA.

    The orig_linear might not contain valid weights, for example, the given orig_linear was
    initialized within a context-manager that uses a "meta" device. Therefore, we cannot copy
    the weight/bias from the orig_linear to the LinearLoRA, since those have not been allocated,

    To circumvent this scenario, LinearLoRA's additional functionality (_init_adapter, _forward)
    is based on static functions, so that we can use them for patching or when allocating a
    new LinearLoRA object.

    Args:
        orig_linear (nn.Linear): the module we add adapter to.
        dim (int, optional): Lora dim. Defaults to 8.
        alpha (int, optional): Lora alpha scale. Defaults to 32.
        dropout (float, optional): dropout prob. Defaults to 0.0.
        dropout_position (str, optional): location to apply dropout wrt lora.
            Defaults to 'post' (choices: 'pre', 'post').
        lora_A_init_method (str, optional): lora_a init method. Defaults to 'xavier'.
        lora_dtype (_type_, optional): Lora weights' dtype. By default will use orig_linear's dtype
            but orig_linear might use non-trainable dtype (e.g., 4bit), in which case the user must
            specify the dtype manually. Defaults to None.
        use_memory_efficient_lora (bool, optional): Use the custom autograd implementation for standard LoRA.
            When Triton is enabled this uses Triton kernels; otherwise it uses PyTorch matmuls. Defaults to True.
        use_triton (bool, optional): By default we use the triton kernel LoRA implementation.

    Returns:
        (nn.Module): the monkey-patched (nn.Linear + LoRA) nn.Module
    """
    linear_types = [nn.Linear]
    if HAS_TE:
        linear_types.append(transformer_engine.pytorch.Linear)
        use_triton = False
    if not isinstance(orig_linear, tuple(linear_types)):
        raise NotImplementedError("Expected isinstance(orig_linear, nn.Linear)")
    if isinstance(orig_linear, LMHead) and orig_linear.logits_dtype is not None:
        raise ValueError(
            "LoRA replaces a linear's projection, which would drop this LM head's logits_dtype; "
            "leave the head out, e.g. with exclude_modules=['*.lm_head']."
        )
    assert not hasattr(orig_linear, "super_fwd"), orig_linear.super_fwd

    packed_base = isinstance(orig_linear, PackedParameterProvider)
    if packed_base and use_dora:
        raise ValueError("DoRA requires a floating-point base weight")
    if packed_base and lora_dtype is None:
        lora_dtype = torch.bfloat16
    if use_dora:
        if HAS_TE and isinstance(orig_linear, transformer_engine.pytorch.Linear):
            raise ValueError("DoRA is not supported for transformer_engine.pytorch.Linear layers.")
        if getattr(orig_linear, "quant_state", None) is not None:
            raise ValueError("DoRA is not supported for quantized linear layers (e.g., BitsAndBytes).")
        use_triton = False

    linear_lora_cls = TritonLinearLoRA if use_triton else LinearLoRA
    cls = orig_linear.__class__
    original_forward = orig_linear.forward
    new_cls = _patched_linear_lora_class(linear_lora_cls, cls)
    # Establish the actual adapter type before initializing its typed state.
    orig_linear.__class__ = new_cls
    if not isinstance(orig_linear, LinearLoRA):
        raise TypeError("Patched linear must implement LinearLoRA")
    try:
        linear_lora_cls._init_adapter(
            orig_linear,
            dim=dim,
            alpha=alpha,
            use_dora=use_dora,
            dropout=dropout,
            dropout_position=dropout_position,
            lora_A_init_method=lora_A_init_method,
            lora_dtype=lora_dtype,
            use_memory_efficient_lora=use_memory_efficient_lora,
        )
    except Exception:
        orig_linear.__class__ = cls
        raise

    # If the model uses quantized weights, we want to use orig_linear's forward
    if (
        getattr(orig_linear, "quant_state", None) is not None
        and orig_linear.quant_state.__class__ == bitsandbytes.functional.QuantState
    ):
        if HAS_TE:
            assert not isinstance(orig_linear, transformer_engine.pytorch.Linear), (
                "quant_state is not supported with transformer_engine.pytorch.Linear"
            )
        orig_linear.super_fwd = original_forward
    elif packed_base or (HAS_TE and isinstance(orig_linear, transformer_engine.pytorch.Linear)):
        # Preserve the base module's quantized forward under the LoRA branch.
        orig_linear.super_fwd = original_forward

    if layer_name is not None:
        orig_linear._layer_name = layer_name
    return orig_linear


def patch_moe_module(
    orig_module: nn.Module,
    dim: int = 8,
    alpha: int = 32,
    lora_A_init_method: str = "xavier",
    lora_dtype: torch.dtype | str | None = None,
    expert_weight_format: Literal["unquantized", "mxfp4", "nvfp4"] = "unquantized",
) -> nn.Module:
    """
    Patches a custom MoE module (GroupedExperts or GroupedExpertsDeepEP) with LoRA.

    Args:
        orig_module (nn.Module): The original MoE module to be patched.
        dim (int, optional): LoRA rank (dimension). Defaults to 8.
        alpha (int, optional): LoRA scaling factor. Defaults to 32.
        lora_A_init_method (str, optional): Initialization method for LoRA A matrix. Defaults to "xavier".
        lora_dtype (torch.dtype or str, optional): Data type for LoRA weights. Defaults to None.
        expert_weight_format (str, optional): Storage mode, not a torch dtype.
            "unquantized" uses ordinary floating-point experts with the model's configured
            precision, including FP32. "mxfp4"
            stores frozen bases as fp4-e2m1 + e8m0 block scales. Meta experts receive
            packed placeholders for direct checkpoint loading; already materialized
            weights are quantized in place of the floating-point base. "nvfp4" keeps
            frozen bases in the ModelOpt NVFP4 checkpoint format (fp4-e2m1 + e4m3 block
            scales + per-tensor scale), loaded as-is from an experts-only NVFP4 export
            after sharding. Defaults to "unquantized".

    Returns:
        nn.Module: The LoRA-wrapped MoE module.
    """
    if expert_weight_format not in ("unquantized", "mxfp4", "nvfp4"):
        raise ValueError(
            f"Unsupported expert_weight_format: {expert_weight_format!r}. Expected 'unquantized', 'mxfp4' or 'nvfp4' "
            "as the storage mode; floating-point dtype is controlled by the model's precision configuration."
        )
    common: _ExpertAdapterArgs = dict(
        lora_dim=dim, alpha=alpha, lora_A_init_method=lora_A_init_method, lora_dtype=lora_dtype
    )
    mxfp4 = expert_weight_format == "mxfp4"
    nvfp4 = expert_weight_format == "nvfp4"
    if isinstance(orig_module, GroupedExpertsMoK):
        raise NotImplementedError("LoRA is not supported for Mixture-of-Kittens expert modules.")
    if isinstance(orig_module, GroupedExpertsTE):
        raise NotImplementedError("LoRA is not supported for Transformer Engine (TE) expert modules.")
    elif isinstance(orig_module, GroupedExpertsDeepEP):
        if mxfp4:
            new_module = GroupedExpertsDeepEPLoRAMXFP4(orig_module, **common)
        elif nvfp4:
            new_module = GroupedExpertsDeepEPLoRANVFP4(orig_module, **common)
        else:
            new_module = GroupedExpertsDeepEPLoRA(orig_module, **common)
    elif isinstance(orig_module, GroupedExperts):
        if mxfp4:
            new_module = GroupedExpertsLoRAMXFP4(orig_module, **common)
        elif nvfp4:
            new_module = GroupedExpertsLoRANVFP4(orig_module, **common)
        else:
            new_module = GroupedExpertsLoRA(orig_module, **common)
    else:
        raise NotImplementedError(f"Unsupported MoE module type: {type(orig_module)}")

    return new_module


# patch a model in-place
def apply_lora_to_linear_modules(
    model: nn.Module,
    peft_config: PeftConfig,
    quantization_config: BitsAndBytesConfig | None = None,
    skip_freeze: bool = False,
) -> int:
    """
    Replace selected nn.Linear layers with LinearLoRA layers (in-place).

    Args:
        model: The model to apply LoRA to.
        peft_config: PEFT configuration for LoRA parameters.
        quantization_config: Optional separate QLoRA quantization configuration.
        skip_freeze: If True, skip the global parameter freeze (caller will handle it later).

    Returns:
        Number of modules that were modified with LoRA.

    Note:
        target_modules accepts wildcard fragments, e.g. ["q_proj", "k_proj", ".*fc.*"].

        When ``use_memory_efficient_lora`` is enabled, after the linear layers are patched this also
        fuses SiLU-SwiGLU (gate/up/down) and ReLU² (up/down) MLPs whose projections were all
        LoRA-patched: their forward is swapped to a single memory-efficient autograd op (see
        ``install_fused_lora_mlp``) that recomputes the activation in backward. It transparently
        falls back to the per-linear path under tensor/expert parallelism (DTensor), DoRA, or active
        dropout.
    """
    # Freeze base model parameters
    if not skip_freeze:
        for w in model.parameters():
            w.requires_grad_(False)

    architectures = getattr(getattr(model, "config", None), "architectures", None)
    is_causal_lm = (
        isinstance(architectures, (list, tuple))
        and bool(architectures)
        and isinstance(architectures[0], str)
        and "CausalLM" in architectures[0]
    )

    matcher = ModuleMatcher(
        peft_config.target_modules, peft_config.exclude_modules, peft_config.match_all_linear, is_causal_lm
    )
    num_modules_matched = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, (GroupedExperts, GroupedExpertsDeepEP, GroupedExpertsTE, GroupedExpertsMoK)):
            if matcher.match(module, name):
                if peft_config.use_dora:
                    raise NotImplementedError("DoRA is not supported for MoE expert modules in Automodel yet.")
                num_modules_matched += 1
                lora_dtype = peft_config.lora_dtype
                if quantization_config is not None and lora_dtype is None:
                    lora_dtype = _extract_base_dtype(quantization_config, torch.bfloat16)

                # Compute effective LoRA rank for MoE modules
                moe_dim = peft_config.dim
                if peft_config.moe_rank_scaling:
                    n_act = module.config.n_activated_experts
                    moe_dim = peft_config.dim // n_act
                    if moe_dim < 1:
                        raise ValueError(
                            f"moe_rank_scaling: dim={peft_config.dim} // n_activated_experts={n_act} "
                            f"gives rank {moe_dim}. Increase dim to at least n_activated_experts."
                        )
                    if peft_config.dim % n_act != 0:
                        logger.warning(
                            "moe_rank_scaling: dim=%d is not evenly divisible by n_activated_experts=%d; "
                            "using floor division rank=%d.",
                            peft_config.dim,
                            n_act,
                            moe_dim,
                        )

                # MXFP4 / NVFP4 meta experts receive packed checkpoint storage before sharding.
                new_module = patch_moe_module(
                    module,
                    dim=moe_dim,
                    alpha=peft_config.alpha,
                    lora_A_init_method=peft_config.lora_A_init,
                    lora_dtype=lora_dtype,
                    expert_weight_format=peft_config.expert_weight_format,
                )

                model.set_submodule(name, new_module)
        else:
            # Standard Linear patching
            linear_types = [nn.Linear] + ([transformer_engine.pytorch.Linear] if HAS_TE else [])
            if isinstance(module, tuple(linear_types)) and matcher.match(module, name):
                num_modules_matched += 1
                # For QLora, set lora_dtype to float16/bfloat16 since base weights are quantized
                lora_dtype = peft_config.lora_dtype
                if quantization_config is not None and lora_dtype is None:
                    lora_dtype = _extract_base_dtype(quantization_config, torch.bfloat16)

                patch_linear_module(
                    module,
                    dim=peft_config.dim,
                    alpha=peft_config.alpha,
                    use_dora=peft_config.use_dora,
                    dropout=peft_config.dropout,
                    dropout_position=peft_config.dropout_position,
                    lora_A_init_method=peft_config.lora_A_init,
                    lora_dtype=lora_dtype,
                    use_memory_efficient_lora=peft_config.use_memory_efficient_lora,
                    use_triton=peft_config.use_triton,
                    layer_name=name,
                )

    if peft_config.use_memory_efficient_lora:
        # Fuse SwiGLU/ReLU² MLPs whose projections were just LoRA-patched into one memory-efficient
        # autograd op (recompute the activation in backward); falls back per-MLP under
        # sharding (DTensor) / DoRA / active dropout.
        from nemo_automodel.components._peft.lora_mlp import install_fused_lora_mlp

        n_fused_mlps = install_fused_lora_mlp(model)
        if n_fused_mlps:
            logger.info("Fused %d LoRA SwiGLU/ReLU2 MLP module(s) for memory-efficient backward.", n_fused_mlps)

    return num_modules_matched


@contextmanager
def lora_token_gate(model: nn.Module, gate: torch.Tensor) -> Generator[None, None, None]:
    """Apply every LoRA linear adapter in ``model`` only to the tokens selected by ``gate``.

    Inside the context, each :class:`LinearLoRA` computes ``base(x) + lora_B(gate * scale * lora_A(x))``;
    tokens with gate 0 see the frozen base projection and contribute no adapter gradient. The fused
    memory-efficient LoRA paths are bypassed while a gate is installed. Run the backward pass inside
    the context too, so activation-checkpoint recomputation sees the same gate.

    Args:
        model: Module whose LoRA-patched linear layers are gated.
        gate: Tensor of shape [batch, sequence] matching the leading dimensions of every gated LoRA
            input (a flattened ``[batch * sequence]`` input is also accepted). Bool or float; float
            values scale the adapter update per token.

    Yields:
        None. The gate is removed from every module on exit, including on error. The context is not
        re-entrant: nesting it leaves the outer gate removed after the inner one exits.

    Raises:
        ValueError: If ``model`` has no LoRA-patched linear layers.
        NotImplementedError: If ``model`` contains LoRA-patched MoE expert modules, which do not
            support per-token gating.
    """
    lora_experts = (
        GroupedExpertsLoRA,
        GroupedExpertsDeepEPLoRA,
        GroupedExpertsLoRAMXFP4,
        GroupedExpertsDeepEPLoRAMXFP4,
        GroupedExpertsLoRANVFP4,
        GroupedExpertsDeepEPLoRANVFP4,
    )
    modules = []
    for module in model.modules():
        if isinstance(module, lora_experts):
            raise NotImplementedError("lora_token_gate does not support LoRA on MoE expert modules.")
        if isinstance(module, LinearLoRA):
            modules.append(module)
    if not modules:
        raise ValueError("lora_token_gate found no LoRA-patched linear layers in the model.")
    for module in modules:
        module._lora_token_gate = gate
    try:
        yield
    finally:
        for module in modules:
            module._lora_token_gate = None


@dataclass(frozen=True)
class _LoRAState:
    scale: float
    dtype: torch.dtype
    use_triton_kernel: bool
    has_residual: bool
    num_inputs: int


_LoRAInputs = (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.dtype]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.dtype, bool]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.dtype, bool, torch.Tensor | None]
)


class LoRATritonFunction(torch.autograd.Function):
    """
    Autograd function that avoids saving the LoRA A activation.

    The default path calls Triton kernel wrappers for forward and backward. Callers can pass
    ``use_triton_kernel=False`` to use PyTorch matmuls while keeping the same memory-efficient
    saved tensor behavior.
    """

    @staticmethod
    def setup_context(ctx: BackwardCFunction, inputs: _LoRAInputs, output: torch.Tensor) -> None:
        """
        Stores context for LoRA backward pass.
        """
        x, lora_A, lora_B, scale, dtype, *rest = inputs
        ctx.save_for_backward(x, lora_A, lora_B)
        setattr(
            ctx,
            "_lora_state",
            _LoRAState(
                scale=scale,
                dtype=dtype,
                use_triton_kernel=bool(rest[0]) if rest else True,
                has_residual=len(rest) > 1 and rest[1] is not None,
                num_inputs=len(inputs),
            ),
        )

    @staticmethod
    def forward(
        x: torch.Tensor,
        lora_A: torch.Tensor,
        lora_B: torch.Tensor,
        scale: float,
        dtype: torch.dtype,
        use_triton_kernel: bool = True,
        res: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward method for memory-efficient LoRA.

        Reshapes 3D tensors into 2D and then calls either Triton kernels or PyTorch matmuls. When ``res`` is
        provided, the residual is added in-place into the LoRA output to avoid allocating a separate add result.

        Always returns a **2D** tensor; the caller restores the original leading dimensions. Keeping the
        ``(N, out) -> (bs, seq, out)`` reshape *outside* this ``autograd.Function`` means the Function's output
        is never a view, so a downstream consumer may safely mutate the LoRA output in place (the reshape done
        by the caller is an ordinary autograd view, which supports in-place ops).
        """
        if x.dim() == 3:
            x = x.reshape(-1, x.shape[-1])
            if res is not None:
                res = res.reshape(-1, res.shape[-1])

        if use_triton_kernel:
            lora_res = lora_forward_wrapper(x, lora_A.t(), lora_B.t(), res=None, scale=scale, dtype=dtype)
        else:
            lora_res = F.linear(F.linear(x, lora_A) * scale, lora_B)

        if res is not None:
            lora_res.add_(res)

        return lora_res

    @staticmethod
    def backward(ctx: BackwardCFunction, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Compute gradients for memory-efficient LoRA.

        Reshapes 3D tensors into 2D and then updates d_lora_a, d_lora_b, and dx. The PyTorch matmul
        path recomputes ``x @ lora_A.T`` here instead of saving it from forward.

        Args:
            ctx: Autograd context containing the saved input and LoRA weights.
            grad_outputs: Exactly one Tensor of shape [tokens, out_features] in the forward compute dtype,
                where tokens flattens the original batch and sequence axes for a 3D input.

        Returns:
            Five gradients (dx, dA, dB, None, None) in forward-input order, with a sixth None when the
            optional use_triton_kernel argument was supplied, and a seventh residual gradient when res
            was supplied. dx is None or Tensor of shape [tokens, in_features] or
            [batch, sequence, in_features], matching the original input. dA and dB are None or Tensors
            of shape [rank, in_features] and [out_features, rank]. These gradients match their
            corresponding input's dtype and device. The residual gradient is None when unrequested;
            otherwise it has shape [tokens, out_features] or [batch, sequence, out_features], matching
            the original residual, and retains the incoming gradient's dtype and device.
        """
        if len(grad_outputs) != 1:
            raise TypeError("LoRA backward requires exactly one output gradient")
        (d_y,) = grad_outputs
        state = getattr(ctx, "_lora_state", None)
        if not isinstance(state, _LoRAState):
            raise TypeError("LoRA backward requires state saved by setup_context")
        # The installed PyTorch stub types this variable-length property as tuple[Tensor].
        x, lora_A, lora_B = tuple(iter(ctx.saved_tensors))
        scale = state.scale

        reshape = x.dim() == 3
        original_shape = x.shape
        # forward now returns a 2D output, so d_y arrives 2D; the residual input kept its original
        # (possibly 3D) shape, so its gradient must be reshaped back to match that input.
        d_res = None
        needs_input_grad = tuple(iter(ctx.needs_input_grad))
        if state.has_residual and needs_input_grad[6]:
            d_res = d_y.reshape(*original_shape[:-1], -1) if reshape else d_y
        if reshape:
            d_y = d_y.reshape(-1, d_y.shape[-1])
            x = x.reshape(-1, original_shape[-1])

        if state.use_triton_kernel:
            d_lora_A, d_x = lora_da_dx_update_wrapper(x.t(), d_y, lora_B, lora_A, scale, dtype=state.dtype)
            d_lora_B = lora_db_update_wrapper(lora_A, x.t(), d_y, scale, state.dtype)
            d_lora_A = d_lora_A.t()
        else:
            d_x = d_lora_A = d_lora_B = None
            needs_x, needs_lora_A, needs_lora_B = needs_input_grad[:3]
            # Custom backward executes outside autocast. Reuse d_y's forward compute dtype for the recomputed
            # matmuls, then cast each returned gradient to the dtype of its corresponding input.
            x_compute = x.to(d_y.dtype) if needs_lora_A or needs_lora_B else x
            lora_A_compute = lora_A.to(d_y.dtype) if needs_x or needs_lora_B else lora_A
            lora_B_compute = lora_B.to(d_y.dtype) if needs_x or needs_lora_A else lora_B
            if needs_x or needs_lora_A:
                d_y_lora_B = torch.matmul(d_y, lora_B_compute)
                d_y_lora_B.mul_(scale)
                if needs_x:
                    d_x = torch.matmul(d_y_lora_B, lora_A_compute).to(x.dtype)
                if needs_lora_A:
                    d_lora_A = torch.matmul(d_y_lora_B.t(), x_compute).to(lora_A.dtype)

            if needs_lora_B:
                x_lora_A = F.linear(x_compute, lora_A_compute)
                x_lora_A.mul_(scale)
                d_lora_B = torch.matmul(d_y.t(), x_lora_A).to(lora_B.dtype)

        if reshape and d_x is not None:
            d_x = d_x.view(original_shape)

        gradients = (d_x, d_lora_A, d_lora_B, None, None)
        if state.num_inputs == 7:
            return gradients + (None, d_res)
        if state.num_inputs == 6:
            return gradients + (None,)
        return gradients


def apply_memory_efficient_lora(
    x: torch.Tensor,
    lora_A: torch.Tensor,
    lora_B: torch.Tensor,
    scale: float,
    use_triton_kernel: bool,
    res: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run :class:`LoRATritonFunction` and restore the input's leading dimensions.

    ``LoRATritonFunction.forward`` returns a 2D tensor (its reshape is intentionally kept outside the
    autograd Function so the output is never a view). Reshape back to the input rank here; the result
    is an ordinary autograd view, which — unlike a custom-Function output view — a downstream consumer
    may mutate in place (e.g. transformers' gemma3n ``project_per_layer_inputs``).

    Args:
        x: Activation tensor of shape ``[tokens, in_features]`` or ``[batch, sequence, in_features]``.
        lora_A: Tensor of shape ``[rank, in_features]``.
        lora_B: Tensor of shape ``[out_features, rank]``.
        scale: LoRA scaling factor (``alpha / rank``).
        use_triton_kernel: Request the Triton kernels; declined when their dtype precondition
            does not hold (see below).
        res: Optional base-projection output to fold in, in ``x``'s leading shape with
            ``out_features`` trailing.

    Returns:
        Tensor with ``x``'s leading dimensions and ``out_features`` trailing.
    """
    if use_triton_kernel and not (x.dtype == lora_A.dtype == lora_B.dtype):
        # The Triton kernels hand their operands straight to ``tl.dot``, which asserts a single dtype
        # ("Both operands must be same dtype. Got fp32 and bf16"), and they run outside autocast, so
        # nothing reconciles the two. Mixed precision reaches here whenever an FSDP2 unit's
        # ``output_dtype=float32`` hands an fp32 activation to bf16 adapters — the layout in #3652,
        # whose recipe does set ``use_triton: true``. Drop to the torch matmul path below, which
        # follows the forward compute dtype and casts explicitly.
        use_triton_kernel = False
    out = LoRATritonFunction.apply(x, lora_A, lora_B, scale, x.dtype, use_triton_kernel, res)
    if x.dim() == 3:
        out = out.reshape(*x.shape[:-1], -1)
    return out


def _require_no_packed_expert_storage(model: nn.Module, what: str) -> None:
    """Refuse exports that would need the floating-point expert weights of packed-expert modules.

    The mxfp4 / nvfp4 storage replaces ``gate_and_up_projs`` / ``down_projs`` with packed codes and
    scales; folding adapters into them or writing them as HF weights is not implemented.

    Raises:
        ValueError: If any module keeps its experts in a packed format.
    """
    if packed_expert_parameters(model):
        raise ValueError(
            f"{what} is not supported for packed-expert storage (PeftConfig.expert_weight_format mxfp4 / nvfp4). "
            "Save the PEFT adapter instead (checkpoint.save_consolidated: false) and merge it into a "
            "floating-point base offline."
        )


def _is_lora_state_key(key: str) -> bool:
    """Return whether a state-dict key belongs to an AutoModel LoRA adapter."""
    return any(part.startswith("lora_") for part in key.split("."))


@torch.no_grad()
def merge_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Fold LoRA into an unsharded model in place and return its native state without adapter keys."""
    _require_no_packed_expert_storage(model, "Merged PEFT export")
    state_dict = dict(model.state_dict())
    dtensor_keys = [key for key, tensor in state_dict.items() if isinstance(tensor, DTensor)]
    if dtensor_keys:
        raise ValueError(
            "Merged PEFT export requires a complete, unsharded model; found DTensor weights "
            f"(examples={dtensor_keys[:5]})"
        )

    lora_modules = []
    supported_prefixes = []
    for name, module in model.named_modules():
        if isinstance(module, (GroupedExpertsLoRA, LinearLoRA)):
            lora_modules.append(module)
            supported_prefixes.append(f"{name}." if name else "")
    unsupported_lora_keys = [
        key
        for key in state_dict
        if _is_lora_state_key(key) and not any(key.startswith(prefix) for prefix in supported_prefixes)
    ]
    if unsupported_lora_keys:
        raise RuntimeError(
            "The model contains LoRA tensors that the merged exporter does not support "
            f"(examples={unsupported_lora_keys[:5]})"
        )
    if not lora_modules:
        raise ValueError("The model contains no supported AutoModel LoRA modules to merge")

    for module in lora_modules:
        if isinstance(module, GroupedExpertsLoRA):
            gate_and_up, down = module.materialize_effective_weights()
            module.gate_and_up_projs.copy_(gate_and_up)
            del gate_and_up
            module.down_projs.copy_(down)
            del down
        elif isinstance(module, LinearLoRA):
            module.weight.copy_(module.materialize_effective_weight())

    return {
        key: tensor
        for key, tensor in state_dict.items()
        if not _is_lora_state_key(key) and not key.endswith("_extra_state")
    }
