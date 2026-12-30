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

"""Keep the attention result and its backward state across grouped checkpoint replay."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Protocol

import torch
from torch import Tensor
from torch.autograd.graph import saved_tensors_hooks


class _Inputs:
    """Retain auxiliary tensors, but let the enclosing checkpoint regenerate Q, K and V."""

    def __init__(self, q: Tensor, k: Tensor, v: Tensor) -> None:
        self.values: tuple[Tensor, ...] = (q, k, v)

    def pack(self, tensor: Tensor) -> Tensor | int:
        """Record exact input aliases by index and keep the other saved tensors detached."""
        for i, value in enumerate(self.values):
            if tensor.dtype == value.dtype and tensor.is_set_to(value):
                return i
        return tensor.detach()

    def unpack(self, value: Tensor | int) -> Tensor:
        """Resolve an input from checkpoint replay, or return a stored auxiliary tensor."""
        return self.values[value] if isinstance(value, int) else value


class _RestoreContext(Protocol):
    """Autograd state shared by the two passes of :class:`_RestoreInputs`."""

    inputs: weakref.ReferenceType[_Inputs]
    saved_tensors: tuple[Tensor, Tensor, Tensor]

    def save_for_backward(self, *tensors: Tensor) -> None: ...


class _RestoreInputs(torch.autograd.Function):
    """Bridge TE's saved tensor hooks to the enclosing non-reentrant checkpoint."""

    @staticmethod
    def forward(ctx: _RestoreContext, out: Tensor, inputs: _Inputs, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        # TE's hooks own the restored inputs until TE backward releases its saved tensors.
        # A strong reference on ctx would pin them while the result graph remains alive.
        ctx.inputs = weakref.ref(inputs)
        ctx.save_for_backward(q, k, v)
        return out

    @staticmethod
    def backward(ctx: _RestoreContext, *grads: Tensor) -> tuple[Tensor, None, None, None, None]:
        # Accessing saved_tensors triggers normal checkpoint replay if needed.
        # The original TE backward computes all three gradients from this point.
        if (inputs := ctx.inputs()) is not None:
            inputs.values = ctx.saved_tensors
        return grads[0], None, None, None, None


class AttentionReplay:
    """Save one full-attention call for one checkpointed layer visit, including its recomputes."""

    def __init__(self) -> None:
        self._output: Tensor | None = None

    def __call__(self, q: Tensor, k: Tensor, v: Tensor, attend: Callable[[], Tensor]) -> Tensor:
        """Run TE once, keeping the output and backward statistics until the checkpoint releases them.

        Args:
            q: Local queries [tokens, query heads, head dim].
            k: Keys [tokens, KV heads, head dim].
            v: Values of the same shape as keys.
            attend: Dropout-free attention over these projections.

        Returns:
            Attention output [tokens, query heads * head dim].
        """
        inputs = _Inputs(q, k, v)
        if self._output is None:
            # TE can issue a native extension call outside the PyTorch dispatcher.
            # Keep its original backward graph and capture its saved tensors opaquely.
            with saved_tensors_hooks(inputs.pack, inputs.unpack):
                out = attend()
            self._output = out.detach()
        else:
            out = self._output
        inputs.values = ()
        # Both passes save Q/K/V in the same order through the outer checkpoint hooks.
        return _RestoreInputs.apply(out, inputs, q, k, v)
