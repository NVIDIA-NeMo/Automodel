# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compiled FP32 chains of Nemotron Shortcut that keep only their inputs between the forward and the backward pass.

A chain is a function of tensors that does its arithmetic in FP32 and rounds once to the dtype of its
activation input. ``input_only_region`` compiles the chain and its vector-Jacobian product: the forward is one
compiled call, and the backward recomputes the chain from the saved inputs inside one compiled call, so no
FP32 tensor of activation size lives between the two passes and autograd sees a single node.
``output_only_region`` is the variant for a chain whose derivative is a function of its output: it keeps the
output, which the consumer keeps anyway, and no input of activation size.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache, partial
from types import FunctionType
from typing import NamedTuple

import torch
import torch.nn.functional as F

Chain = Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]


class InputOnlyRegion(torch.autograd.Function):
    """Autograd node of one chain: saves the inputs and calls the chain's pullback in the backward pass."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        chain: Chain,
        pullback_of: Callable[[tuple[bool, ...]], Chain],
        *inputs: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Run the chain.

        Args:
            ctx: Autograd context.
            chain: Function of ``inputs`` that returns one tensor or a tuple of tensors.
            pullback_of: Maps the flags "this input needs a gradient" to a function of the output gradients (in
                the structure ``chain`` returns) and ``inputs`` that returns the gradients of the flagged inputs.
            *inputs: Floating-point tensors.

        Returns:
            The outputs of ``chain``.
        """
        ctx.pullback_of = pullback_of
        ctx.save_for_backward(*inputs)
        return chain(*inputs)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        """Recompute the chain from its inputs and pull the output gradients back.

        Args:
            ctx: Autograd context of the forward call.
            *grad_outputs: One gradient per output of the chain.

        Returns:
            None for the two functions, then one gradient per input that needs one and None for the others.
        """
        differentiable = tuple(ctx.needs_input_grad[2:])
        cotangents = grad_outputs if len(grad_outputs) > 1 else grad_outputs[0]
        gradients = iter(ctx.pullback_of(differentiable)(cotangents, *ctx.saved_tensors))
        return (None, None, *(next(gradients) if needed else None for needed in differentiable))


def _with_own_code(function: Chain) -> Chain:
    """Return a function that calls ``function`` and has a code object of its own.

    Dynamo keeps its compiled entries per code object and runs a function eager past its recompile limit. The
    pullbacks of all chains share the code of one closure, and all ``functools.partial`` objects are compiled
    through one wrapper of dynamo's, so every function handed to ``torch.compile`` gets its own code here.
    Dynamo records the sizes it has seen change under the code's name, so the code gets a name of its own as
    well: a size that changes in one chain leaves the kernels of the other chains compiled for their shapes.
    """

    def call(*inputs: torch.Tensor | tuple[torch.Tensor, ...]) -> torch.Tensor | tuple[torch.Tensor, ...]:
        return function(*inputs)

    code = call.__code__.replace(co_name=f"{call.__name__}_{id(function)}")
    return FunctionType(code, call.__globals__, code.co_name, None, call.__closure__)


def chain_pullback(chain: Chain, differentiable: tuple[bool, ...]) -> Chain:
    """Return the vector-Jacobian product of ``chain`` with respect to the flagged inputs.

    Args:
        chain: Function of tensors.
        differentiable: One flag per input of ``chain``; the other inputs are constants of the product.

    Returns:
        Function of the output gradients and all inputs of ``chain`` that returns the gradients of the flagged
        inputs, in their order.
    """

    def pullback(
        cotangents: torch.Tensor | tuple[torch.Tensor, ...], *inputs: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        def of_flagged(*flagged: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
            values = iter(flagged)
            return chain(*(next(values) if needed else x for needed, x in zip(differentiable, inputs, strict=True)))

        primals = tuple(x for needed, x in zip(differentiable, inputs, strict=True) if needed)
        return torch.func.vjp(of_flagged, *primals)[1](cotangents)

    return _with_own_code(pullback)


def input_only_region(chain: Chain) -> Chain:
    """Compile ``chain`` and its pullbacks and return the region as a function of the inputs.

    The first shape compiles for that shape. A size that changes afterwards, such as the token count of rows
    that are not packed, compiles once more with that size symbolic; a new dtype or set of inputs that need
    gradients compiles again.
    """
    compiled_chain = torch.compile(_with_own_code(chain))

    @lru_cache
    def compiled_pullback(differentiable: tuple[bool, ...]) -> Chain:
        return torch.compile(chain_pullback(chain, differentiable))

    def region(*inputs: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        return InputOnlyRegion.apply(compiled_chain, compiled_pullback, *inputs)

    return region


class OutputOnlyRegion(torch.autograd.Function):
    """Autograd node of a chain whose derivative is a function of its output: saves the output, not the input.

    The consumer of the output keeps it for its own backward pass anyway, so the node adds no activation to
    what autograd holds, and the chain's first input can be freed after the forward pass.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx, chain: Chain, pullback: Chain, *inputs: torch.Tensor
    ) -> torch.Tensor:
        """Run the chain.

        Args:
            ctx: Autograd context.
            chain: Function of ``inputs`` that returns one tensor.
            pullback: Function of the output gradient, the output and ``inputs[1:]`` that returns one gradient
                per input.
            *inputs: Floating-point tensors; the first one is not kept.

        Returns:
            The output of ``chain``.
        """
        output = chain(*inputs)
        ctx.pullback = pullback
        ctx.save_for_backward(output, *inputs[1:])
        return output

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        """Pull the output gradient back through the derivative written in terms of the output.

        Args:
            ctx: Autograd context of the forward call.
            grad_output: Gradient of the output.

        Returns:
            None for the two functions, then one gradient per input that needs one and None for the others.
        """
        gradients = ctx.pullback(grad_output, *ctx.saved_tensors)
        needed = ctx.needs_input_grad[2:]
        return (None, None, *(gradient if flag else None for gradient, flag in zip(gradients, needed, strict=True)))


def output_only_region(chain: Chain, pullback: Chain) -> Chain:
    """Compile ``chain`` and ``pullback`` as ``input_only_region`` does and return the region as a function of the inputs."""
    compiled_chain = torch.compile(_with_own_code(chain))
    compiled_pullback = torch.compile(_with_own_code(pullback))

    def region(*inputs: torch.Tensor) -> torch.Tensor:
        return OutputOnlyRegion.apply(compiled_chain, compiled_pullback, *inputs)

    return region


def eager_input_only_region(chain: Chain) -> Chain:
    """``input_only_region`` without compilation: the same autograd node around the chain run as written."""
    pullback = lru_cache(partial(chain_pullback, chain))

    def region(*inputs: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        return InputOnlyRegion.apply(chain, pullback, *inputs)

    return region


def _mix(stacked: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Weighted mix of the FP32 streams [..., num_streams, hidden] with the FP32 weights [num_streams]."""
    return (stacked * weights.unsqueeze(-1)).sum(-2)


def _written(stacked: torch.Tensor, update: torch.Tensor, write: torch.Tensor, retention: torch.Tensor) -> torch.Tensor:
    """Retention and write on the FP32 streams [..., num_streams, hidden], with FP32 factors [num_streams]."""
    return stacked * retention.unsqueeze(-1) + update.float().unsqueeze(-2) * write.unsqueeze(-1)


def read_chain(streams: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Read one hidden-width tensor from the streams: FP32 mix with FP32 weights, rounded once.

    Args:
        streams: Tensor of shape [batch, sequence, num_streams * hidden].
        weights: FP32 tensor of shape [num_streams]; the read weights.

    Returns:
        Tensor of shape [batch, sequence, hidden] in the dtype of ``streams``.
    """
    stacked = streams.unflatten(-1, (weights.shape[0], -1)).float()
    return _mix(stacked, weights.float()).to(streams.dtype)


def write_factors_chain(
    streams: torch.Tensor, update: torch.Tensor, write: torch.Tensor, retention: torch.Tensor
) -> torch.Tensor:
    """Scale every stream by its retention and add the branch output with the stream's write gain.

    The streams are taken to FP32 and the factors stay FP32, so a retention just below one is not rounded to
    one on the grid of the streams; the result is rounded once.

    Args:
        streams: Tensor of shape [batch, sequence, num_streams * hidden].
        update: Tensor of shape [batch, sequence, hidden]; the branch output.
        write: FP32 tensor of shape [num_streams]; the write gains.
        retention: FP32 tensor of shape [num_streams]; the retention factors.

    Returns:
        Tensor with the shape and dtype of ``streams``.
    """
    stacked = streams.unflatten(-1, (write.shape[0], -1)).float()
    return _written(stacked, update, write.float(), retention.float()).to(streams.dtype).flatten(-2)


def _read_weights(logit: torch.Tensor) -> torch.Tensor:
    """Read weights ``sigmoid(logit)`` in FP32."""
    return torch.sigmoid(logit.float())


def _write_gains(write_logit: torch.Tensor) -> torch.Tensor:
    """Write gains ``2 * sigmoid(logit)`` in FP32."""
    return 2.0 * torch.sigmoid(write_logit.float())


def read_norm_chain(streams: torch.Tensor, logit: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Read one branch input from the streams and apply its RMSNorm.

    Args:
        streams: Tensor of shape [batch, sequence, num_streams * hidden].
        logit: FP32 tensor of shape [num_streams]; the read logits.
        weight: Tensor of shape [hidden]; the norm weight.
        eps: Epsilon of the norm.

    Returns:
        Tensor of shape [batch, sequence, hidden] in the dtype of ``weight``, the parameter dtype of the branch
        (the streams can be FP32 with ``residual_in_fp32``).
    """
    stacked = streams.unflatten(-1, (logit.shape[0], -1)).float()
    mixed = _mix(stacked, _read_weights(logit))
    normed = mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + eps) * weight.float()
    return normed.to(weight.dtype)


def read_pair_norm_chain(
    streams: torch.Tensor,
    first_logit: torch.Tensor,
    second_logit: torch.Tensor,
    first_weight: torch.Tensor,
    second_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two reads of the same streams, each with its own RMSNorm; see ``read_norm_chain``."""
    stacked = streams.unflatten(-1, (first_logit.shape[0], -1)).float()
    outputs = []
    for logit, weight in ((first_logit, first_weight), (second_logit, second_weight)):
        mixed = _mix(stacked, _read_weights(logit))
        normed = mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + eps) * weight.float()
        outputs.append(normed.to(weight.dtype))
    return outputs[0], outputs[1]


def _retention(retention_logit: torch.Tensor, max_forget: float) -> torch.Tensor:
    """Retention factors ``1 - max_forget * sigmoid(-logit)`` in FP32."""
    return 1.0 - max_forget * torch.sigmoid(-retention_logit.float())


def write_chain(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
) -> torch.Tensor:
    """Scale every stream by its retention and add the branch output with the stream's write gain.

    Args:
        streams: Tensor of shape [batch, sequence, num_streams * hidden].
        update: Tensor of shape [batch, sequence, hidden]; the branch output.
        write_logit: FP32 tensor of shape [num_streams].
        retention_logit: FP32 tensor of shape [num_streams].
        max_forget: Largest share of a stream that one write can remove.

    Returns:
        Tensor with the shape and dtype of ``streams``.
    """
    stacked = streams.unflatten(-1, (write_logit.shape[0], -1)).float()
    written = _written(stacked, update, _write_gains(write_logit), _retention(retention_logit, max_forget))
    return written.to(streams.dtype).flatten(-2)


def write_read_norm_chain(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    max_forget: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``write_chain``, then ``read_norm_chain`` on the streams it wrote (rounded as they are stored).

    Returns:
        The written streams in the dtype of ``streams`` and the normed read in the dtype of ``weight``.
    """
    stacked = streams.unflatten(-1, (write_logit.shape[0], -1)).float()
    written = _written(stacked, update, _write_gains(write_logit), _retention(retention_logit, max_forget)).to(
        streams.dtype
    )
    mixed = _mix(written.float(), _read_weights(read_logit))
    normed = mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + eps) * weight.float()
    return written.flatten(-2), normed.to(weight.dtype)


def clamped_relu2_chain(x: torch.Tensor, clamp_value: float) -> torch.Tensor:
    """``relu(clamp_value * tanh(x / clamp_value)) ** 2`` in FP32, rounded to the dtype of ``x``."""
    return torch.square(F.relu(clamp_value * torch.tanh(x.float() / clamp_value))).to(x.dtype)


def routed_clamped_relu2_chain(x: torch.Tensor, probs: torch.Tensor, clamp_value: float) -> torch.Tensor:
    """``clamped_relu2_chain`` times the routing weight of each row, with one rounding."""
    return (torch.square(F.relu(clamp_value * torch.tanh(x.float() / clamp_value))) * probs).to(x.dtype)


def clamped_relu2_output_pullback(
    grad_output: torch.Tensor, output: torch.Tensor, clamp_value: float
) -> tuple[torch.Tensor]:
    """Gradient of ``clamped_relu2_chain`` from its output.

    With ``u = relu(clamp_value * tanh(x / clamp_value))`` the output is ``u ** 2`` and its derivative is
    ``2 * u * (1 - (u / clamp_value) ** 2)``: zero where the ReLU is closed, and no function of ``x`` beyond
    ``u``.

    Args:
        grad_output: Gradient of the output, with its shape.
        output: Output of the chain, of shape [..., width].
        clamp_value: Positive bound of the soft clamp.

    Returns:
        The gradient of ``x``, in the dtype of ``output``.
    """
    squared = output.float()
    slope = 2 * torch.sqrt(squared) * (1 - squared / clamp_value**2)
    return ((grad_output.float() * slope).to(output.dtype),)


def routed_clamped_relu2_output_pullback(
    grad_output: torch.Tensor, output: torch.Tensor, probs: torch.Tensor, clamp_value: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gradients of ``routed_clamped_relu2_chain`` from its output and the routing weights.

    The output is ``probs * u ** 2`` (see ``clamped_relu2_output_pullback``), so ``u ** 2`` is the output over
    the weight. A row whose weight is zero has a zero output and gets zero gradients.

    Args:
        grad_output: Gradient of the output, with its shape.
        output: Output of the chain, of shape [rows, width].
        probs: FP32 tensor of shape [rows, 1]; the routing weight of each row.
        clamp_value: Positive bound of the soft clamp.

    Returns:
        The gradient of ``x`` in the dtype of ``output`` and the gradient of ``probs``.
    """
    # One reciprocal per row instead of a division per element.
    squared = output.float() * torch.where(probs > 0, 1.0 / probs, 0.0)
    grad = grad_output.float()
    slope = (2 * probs) * torch.sqrt(squared) * (1 - squared * (1 / clamp_value**2))
    return (grad * slope).to(output.dtype), (grad * squared).sum(-1, keepdim=True)


def causal_taps_silu_chain(mixed: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Causal depthwise convolution as one product per tap, then SiLU, in FP32 with one rounding.

    Args:
        mixed: Tensor of shape [batch, sequence, channels].
        weight: Tensor of shape [channels, 1, kernel]; the weight of ``nn.Conv1d`` with one group per channel.

    Returns:
        Tensor with the shape and dtype of ``mixed``.
    """
    sequence = mixed.shape[1]
    width = weight.shape[-1]
    taps = mixed.float()
    scale = weight.float()
    convolved = taps * scale[:, 0, width - 1]
    for lag in range(1, width):
        convolved = convolved + F.pad(taps, (0, 0, lag, 0))[:, :sequence] * scale[:, 0, width - 1 - lag]
    return F.silu(convolved).to(mixed.dtype)


def gated_group_norm_chain(
    hidden_states: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """SiLU gate and RMSNorm over groups of channels in FP32, with one rounding.

    Args:
        hidden_states: Tensor of shape [..., groups, group_size].
        gate: Tensor with the shape of ``hidden_states``.
        weight: Tensor of shape [groups, group_size].
        eps: Epsilon of the norm.

    Returns:
        Tensor with the shape and dtype of ``hidden_states``.
    """
    gated = hidden_states.float() * F.silu(gate.float())
    normed = gated * torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + eps)
    return (normed * weight.float()).to(hidden_states.dtype)


class StreamRegions(NamedTuple):
    """The compiled stream arithmetic of the blocks for one norm epsilon and one retention bound."""

    read_norm: Chain
    read_pair_norm: Chain
    write: Chain
    write_read_norm: Chain


@lru_cache
def stream_regions(eps: float, max_forget: float) -> StreamRegions:
    """Regions of ``BackendConfig.compile_hc``: reads with their norms, and writes.

    Args:
        eps: Epsilon of the block norms.
        max_forget: Largest share of a stream that one write can remove.
    """
    return StreamRegions(
        input_only_region(partial(read_norm_chain, eps=eps)),
        input_only_region(partial(read_pair_norm_chain, eps=eps)),
        input_only_region(partial(write_chain, max_forget=max_forget)),
        input_only_region(partial(write_read_norm_chain, max_forget=max_forget, eps=eps)),
    )


@lru_cache
def clamped_relu2_regions(clamp_value: float, width: int) -> tuple[Chain, Chain]:
    """Regions of ``BackendConfig.compile_norm`` for the clamped ReLU²: the plain one and the routed one.

    Both keep their output instead of their input: the projection that follows keeps it as well, so the
    up-projection output, the widest activation of an expert, is freed after the forward pass. Every
    activation width has its own pair, so each width keeps kernels compiled for its shape.
    """
    return (
        output_only_region(
            partial(clamped_relu2_chain, clamp_value=clamp_value),
            partial(clamped_relu2_output_pullback, clamp_value=clamp_value),
        ),
        output_only_region(
            partial(routed_clamped_relu2_chain, clamp_value=clamp_value),
            partial(routed_clamped_relu2_output_pullback, clamp_value=clamp_value),
        ),
    )


@lru_cache
def gated_group_norm_region(eps: float) -> Chain:
    """Region of ``BackendConfig.compile_norm`` for the gated norm of the GDP mixer."""
    return input_only_region(partial(gated_group_norm_chain, eps=eps))


# Region of ``BackendConfig.compile_norm`` for the convolution of unpacked rows.
causal_taps_silu_region = input_only_region(causal_taps_silu_chain)
