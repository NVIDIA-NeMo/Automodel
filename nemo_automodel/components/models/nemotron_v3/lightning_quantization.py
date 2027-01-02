# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

"""Frozen ModelOpt projections for Lightning's and Ultra's mixed-precision checkpoints."""

import logging
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import FunctionCtx
from torch.utils.checkpoint import checkpoint

from nemo_automodel.components.moe.quantized_experts import PackedParameterProvider
from nemo_automodel.components.quantization.nvfp4 import E4M3_MAX, NVFP4_BLOCK_SIZE, dequantize_nvfp4

if TYPE_CHECKING:
    from nemo_automodel.components.models.nemotron_v3.model import NemotronHForCausalLM

logger = logging.getLogger(__name__)


class _Scheme(TypedDict):
    dynamic: bool
    num_bits: int
    type: str
    group_size: NotRequired[int]


class _Group(TypedDict):
    weights: _Scheme
    input_activations: NotRequired[_Scheme]
    targets: list[str]


class _LayerQuantization(TypedDict):
    quant_algo: Literal["W4A16_NVFP4", "NVFP4", "FP8"]
    group_size: NotRequired[int]


class LightningQuantizationConfig(TypedDict):
    """ModelOpt mixed-precision declaration carried by the released config.json."""

    quant_method: str
    quant_algo: str
    quantized_layers: dict[str, _LayerQuantization]
    config_groups: dict[str, _Group]
    ignore: list[str]
    kv_cache_scheme: _Scheme
    producer: dict[str, str]


def _fp8_codes(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Encode activations with the checkpoint's fixed E4M3 scale.

    Args:
        x: Floating-point tensor with arbitrary shape.
        scale: FP32 scalar or singleton vector containing the dequantization multiplier.

    Returns:
        E4M3 codes of the same shape as x.
    """
    return (x.float() / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)


class _StaticFP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: FunctionCtx, x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, input_scale: torch.Tensor
    ) -> torch.Tensor:
        """Apply the native scaled GEMM to a static W8A8 projection.

        Args:
            x: Tensor of shape [..., in_features].
            weight: E4M3 tensor of shape [out_features, in_features].
            weight_scale: FP32 scalar weight scale.
            input_scale: FP32 activation scale of shape [1].

        Returns:
            Tensor of shape [..., out_features] with the input dtype.
        """
        codes = _fp8_codes(x.reshape(-1, x.shape[-1]), input_scale)
        out = torch._scaled_mm(codes, weight.t(), scale_a=input_scale, scale_b=weight_scale, out_dtype=x.dtype)
        ctx.save_for_backward(weight, weight_scale)
        return out.view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx: FunctionCtx, grad: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        """Differentiate the input using the frozen dequantized weight and a straight-through activation gradient.

        Args:
            grad: Output gradient of shape [..., out_features].

        Returns:
            Input gradient of shape [..., in_features] and no gradients for the three frozen operands.
        """
        weight, scale = ctx.saved_tensors
        return grad @ (weight.float() * scale).to(grad.dtype), None, None, None


class ModelOptLinear(nn.Linear, PackedParameterProvider):
    """Bias-free ModelOpt projection with checkpoint-native weight and scale parameters."""

    def __init__(self, linear: nn.Linear, scheme: Literal["W4A16_NVFP4", "FP8"]) -> None:
        nn.Module.__init__(self)
        if linear.bias is not None:
            raise ValueError("ModelOpt projections must be bias-free")
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.register_parameter("bias", None)
        self.scheme = scheme
        self.logits_dtype = None
        n, k = self.out_features, self.in_features
        if scheme == "FP8":
            layout = {
                "weight": ((n, k), torch.float8_e4m3fn),
                "weight_scale": ((), torch.float32),
                "input_scale": ((1,), torch.float32),
            }
        else:
            layout = {
                "weight": ((n, k // 2), torch.uint8),
                "weight_scale": ((n, k // NVFP4_BLOCK_SIZE), torch.float8_e4m3fn),
                "weight_scale_2": ((), torch.float32),
            }
        for name, (shape, dtype) in layout.items():
            self.register_parameter(
                name, nn.Parameter(torch.empty(shape, device=linear.weight.device, dtype=dtype), requires_grad=False)
            )
        self._preserve_parameter_dtypes = {name: dtype for name, (_, dtype) in layout.items()}

    def packed_parameter_names(self) -> tuple[str, ...]:
        """Return the checkpoint operands whose storage precision is intrinsic."""
        return tuple(self._preserve_parameter_dtypes)

    def _w4a16(self, x: torch.Tensor) -> torch.Tensor:
        """Project using the dense W4A16 weights.

        Args:
            x: Tensor of shape [..., in_features].

        Returns:
            Tensor of shape [..., out_features] with x's dtype.
        """
        weight = dequantize_nvfp4(
            self.weight, self.weight_scale, self.weight_scale_2.expand(self.out_features), x.dtype
        )
        return F.linear(x, weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project with the frozen checkpoint operands.

        Args:
            x: Tensor of shape [..., in_features] with arbitrary leading dimensions.

        Returns:
            Tensor of shape [..., out_features] with x's dtype.
        """
        if self.scheme == "FP8":
            return _StaticFP8Linear.apply(x, self.weight, self.weight_scale, self.input_scale)
        if torch.is_grad_enabled() and x.requires_grad:
            return checkpoint(self._w4a16, x, use_reentrant=False, preserve_rng_state=False)
        return self._w4a16(x)


def configure_lightning_quantization(model: "NemotronHForCausalLM", config: LightningQuantizationConfig) -> set[str]:
    """Install checkpoint destinations and verify that every declared target has an implementation.

    The scheme of each projection is read from the checkpoint's declaration. Routed experts are packed NVFP4
    weights, declared ``W4A16_NVFP4`` (Lightning) or ``NVFP4`` with 4-bit input activations (Ultra). Each
    shared-expert, Mamba and LM-head projection is ``W4A16_NVFP4``, ``FP8`` or, when not declared, left dense;
    ``validate_nvfp4_checkpoint_config`` refuses a checkpoint that stores quantized tensors for a projection
    left dense.

    Args:
        model: Native Nemotron model before checkpoint loading and PEFT injection.
        config: ModelOpt declaration from the quantized checkpoint.

    Returns:
        Public checkpoint projection names for the packed routed-expert header check.
    """
    if config["quant_method"] != "modelopt" or config["quant_algo"] != "MIXED_PRECISION":
        raise ValueError("Mixed-precision QLoRA requires a ModelOpt MIXED_PRECISION checkpoint")
    if model.mtp is not None or model.lm_head.logits_dtype is not None:
        raise ValueError("Mixed-precision QLoRA requires num_nextn_predict_layers=0 and the default head dtype")
    fp8_spec = {"dynamic": False, "num_bits": 8, "type": "float"}
    fp4_spec = {"dynamic": False, "num_bits": 4, "type": "float", "group_size": NVFP4_BLOCK_SIZE}
    if config["kv_cache_scheme"] != fp8_spec:
        raise ValueError("A mixed-precision checkpoint must declare static per-tensor FP8 KV-cache scales")
    routed: set[str] = set()
    candidates = ["lm_head"]
    for index, block in model.model.layers.items():
        path = f"backbone.layers.{index}.mixer"
        if block.block_type == "mamba":
            candidates += [f"{path}.in_proj", f"{path}.out_proj"]
        elif block.block_type == "moe":
            for proj in ("up_proj", "down_proj"):
                candidates.append(f"{path}.shared_experts.{proj}")
                routed.update(f"{path}.experts.{i}.{proj}" for i in range(block.mixer.experts.config.n_routed_experts))
            block.mixer.gate.float()
            block.mixer.gate.gate_precision = torch.float32
        elif block.block_type != "attention":
            raise ValueError(f"Unsupported layer {index} in a mixed-precision checkpoint: {block.block_type}")

    declared = config["quantized_layers"]
    w4: _LayerQuantization = {"quant_algo": "W4A16_NVFP4", "group_size": NVFP4_BLOCK_SIZE}
    w4a4: _LayerQuantization = {"quant_algo": "NVFP4", "group_size": NVFP4_BLOCK_SIZE}
    fp8: _LayerQuantization = {"quant_algo": "FP8"}
    dense: dict[str, Literal["FP8", "W4A16_NVFP4"]] = {
        name: declared[name]["quant_algo"] for name in candidates if declared.get(name) in (w4, fp8)
    }
    unmatched = sorted(declared.keys() - routed - dense.keys())
    unmatched += sorted(name for name in routed if declared.get(name) not in (w4, w4a4))
    if unmatched:
        more = f" and {len(unmatched) - 4} more" if len(unmatched) > 4 else ""
        raise ValueError(
            "quantized_layers does not match the model's routed, shared, Mamba and LM head projections: "
            f"{', '.join(unmatched[:4])}{more}"
        )
    grouped: dict[str, _LayerQuantization] = {}
    for group in config["config_groups"].values():
        activations = group.get("input_activations")
        if group["weights"] == fp8_spec and activations == fp8_spec:
            spec = fp8
        elif group["weights"] == fp4_spec and activations is None:
            spec = w4
        elif group["weights"] == fp4_spec and activations == fp4_spec:
            spec = w4a4
        else:
            raise ValueError("Unsupported ModelOpt activation or weight scheme")
        grouped.update(dict.fromkeys(group["targets"], spec))
    if grouped != declared:
        raise ValueError("config_groups disagrees with quantized_layers")
    if any(declared[name] == w4a4 for name in routed):
        logger.warning(
            "The routed experts are declared NVFP4 with 4-bit input activations. Their packed weights are used as "
            "stored and their inputs stay in the compute dtype: the checkpoint's expert input scales are not applied."
        )
    for name, scheme in dense.items():
        native = name.replace("backbone.", "model.", 1)
        model.set_submodule(native, ModelOptLinear(model.get_submodule(native), scheme))
    return routed
