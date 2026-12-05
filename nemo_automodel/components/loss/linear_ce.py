# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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

# Copyright (C) 2024 Apple Inc. All Rights Reserved.

# IMPORTANT:  This Apple software is supplied to you by Apple
# Inc. ("Apple") in consideration of your agreement to the following
# terms, and your use, installation, modification or redistribution of
# this Apple software constitutes acceptance of these terms.  If you do
# not agree with these terms, please do not use, install, modify or
# redistribute this Apple software.

# In consideration of your agreement to abide by the following terms, and
# subject to these terms, Apple grants you a personal, non-exclusive
# license, under Apple's copyrights in this original Apple software (the
# "Apple Software"), to use, reproduce, modify and redistribute the Apple
# Software, with or without modifications, in source and/or binary forms;
# provided that if you redistribute the Apple Software in its entirety and
# without modifications, you must retain this notice and the following
# text and disclaimers in all such redistributions of the Apple Software.
# Neither the name, trademarks, service marks or logos of Apple Inc. may
# be used to endorse or promote products derived from the Apple Software
# without specific prior written permission from Apple.  Except as
# expressly stated in this notice, no other rights or licenses, express or
# implied, are granted by Apple herein, including but not limited to any
# patent rights that may be infringed by your derivative works or by other
# works in which the Apple Software may be incorporated.

# The Apple Software is provided by Apple on an "AS IS" basis.  APPLE
# MAKES NO WARRANTIES, EXPRESS OR IMPLIED, INCLUDING WITHOUT LIMITATION
# THE IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE, REGARDING THE APPLE SOFTWARE OR ITS USE AND
# OPERATION ALONE OR IN COMBINATION WITH YOUR PRODUCTS.

# IN NO EVENT SHALL APPLE BE LIABLE FOR ANY SPECIAL, INDIRECT, INCIDENTAL
# OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) ARISING IN ANY WAY OUT OF THE USE, REPRODUCTION,
# MODIFICATION AND/OR DISTRIBUTION OF THE APPLE SOFTWARE, HOWEVER CAUSED
# AND WHETHER UNDER THEORY OF CONTRACT, TORT (INCLUDING NEGLIGENCE),
# STRICT LIABILITY OR OTHERWISE, EVEN IF APPLE HAS BEEN ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.


# -------------------------------------------------------------------------------
# SOFTWARE DISTRIBUTED WITH CUT CROSS ENTROPY:

# The Cut Cross Entropy software includes a number of subcomponents with separate
# copyright notices and license terms - please see the file ACKNOWLEDGEMENTS.md.
# -------------------------------------------------------------------------------


from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as metadata_version
from typing import Literal

import torch
import torch.distributed as dist
from packaging.version import Version

from nemo_automodel.components.loss.linear_ce_base import (
    LinearCrossEntropy,
    ShardedLMHeadWeight,
    TorchVocabChunkKernel,
    VocabChunkKernel,
    sharded_linear_cross_entropy,
)
from nemo_automodel.shared.import_utils import MISSING_CUT_CROSS_ENTROPY_MSG, safe_import

_, _cce_backward = safe_import("cut_cross_entropy.cce_backward", msg=MISSING_CUT_CROSS_ENTROPY_MSG)
_, _cce_lse_forward = safe_import("cut_cross_entropy.cce_lse_forward", msg=MISSING_CUT_CROSS_ENTROPY_MSG)
_, _cce_indexed_dot = safe_import("cut_cross_entropy.indexed_dot", msg=MISSING_CUT_CROSS_ENTROPY_MSG)

try:
    import cut_cross_entropy.tl_utils as tl_utils
    from cut_cross_entropy import linear_cross_entropy

    HAVE_CUT_CROSS_ENTROPY = True
except ImportError:  # pragma: no cover
    HAVE_CUT_CROSS_ENTROPY = False  # pragma: no cover


def _get_triton_version():
    for package_name in ("pytorch-triton", "triton"):
        try:
            return metadata_version(package_name), package_name
        except PackageNotFoundError:
            continue

    return None, None


def new_is_triton_greater_or_equal(version_str):
    """
    Check if pytorch-triton/triton version is greater than or equal to the specified version.

    Args:
        version_str: Version string to check

    Returns:
        bool: True if pytorch-triton/triton version >= specified version
    """
    triton_version, package_name = _get_triton_version()
    if triton_version is None:
        print("pytorch-triton/triton not found")
        return False

    current = Version(triton_version)
    required = Version(version_str)
    print(f"Current {package_name} version: {triton_version}, Required triton version: {version_str}")
    return current >= required


def new_is_triton_greater_or_equal_3_2_0():
    """
    Check if pytorch-triton/triton version is greater than or equal to 3.1.0.

    Returns:
        bool: True if pytorch-triton/triton version >= 3.1.0
    """
    return new_is_triton_greater_or_equal("3.1.0")


if HAVE_CUT_CROSS_ENTROPY:
    # Apply the monkey patches
    tl_utils.is_triton_greater_or_equal = new_is_triton_greater_or_equal
    tl_utils.is_triton_greater_or_equal_3_2_0 = new_is_triton_greater_or_equal_3_2_0


class _CCEVocabChunkKernel:
    """cut_cross_entropy kernels for one vocabulary chunk; logits never leave on-chip memory."""

    def __init__(self, softcap: float | None) -> None:
        """Configure the kernels.

        Args:
            softcap: Optional logit softcapping value.
        """
        self.softcap = softcap

    def forward(
        self, hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """See :meth:`VocabChunkKernel.forward`; ``hidden`` and ``weight`` are bf16 or fp16 on CUDA."""
        lse = _cce_lse_forward.cce_lse_forward_kernel(e=hidden, c=weight, softcap=self.softcap)
        in_chunk = targets >= 0
        # Out-of-chunk tokens index row 0 and are masked below, avoiding a host sync.
        neg_dot = _cce_indexed_dot.indexed_neg_dot_forward_kernel(
            e=hidden, c=weight, inds=torch.where(in_chunk, targets, 0), softcap=self.softcap, out_dtype=torch.float32
        )
        # CCE exposes the absolute chunk LSE, i.e. a partition of one relative to that shift.
        return lse, torch.ones_like(lse), torch.where(in_chunk, -neg_dot, 0.0)

    def backward(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        shift: torch.Tensor,
        log_sum_exp: torch.Tensor,
        grad: torch.Tensor,
        *,
        need_hidden: bool,
        need_weight: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """See :meth:`VocabChunkKernel.backward`.

        The kernel subtracts the one-hot target only where ``targets`` matches a
        chunk row, so -1 entries contribute just the softmax term.
        """
        # The kernel allocates exactly the gradients whose operands require grad.
        grad_hidden, grad_weight, _ = _cce_backward.cce_backward_kernel(
            do=grad,
            e=hidden.detach().requires_grad_(need_hidden),
            c=weight.detach().requires_grad_(need_weight),
            bias=None,
            lse=shift + log_sum_exp,
            valids=None,
            softcap=self.softcap,
            filter_eps=None,
            targets=targets,
            accum_e_fp32=True,
            filter_e_grad=False,
            filter_c_grad=False,
        )
        return grad_hidden, grad_weight


@torch.compile(dynamic=True)
def _tile_logit_gradient(
    logits: torch.Tensor,
    lse: torch.Tensor,
    targets: torch.Tensor,
    grad: torch.Tensor,
    softcap: float | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute the derivative for a token tile against the global vocabulary normalization.

    Args:
        logits: FP32 projection of shape [tokens, chunk_vocab].
        lse: Full-vocabulary log-sum-exp of shape [tokens], including any softcapping.
        targets: Row indices of shape [tokens], with -1 for targets outside this chunk.
        grad: Upstream loss gradient of shape [tokens].
        softcap: Optional logit softcapping value used in forward.
        dtype: Projection operand dtype for the gradient GEMMs.

    Returns:
        Logit gradient of shape [tokens, chunk_vocab] in the projection dtype.
    """
    if softcap is not None:
        tanh = (logits / softcap).tanh()
        logits = tanh * softcap
    probability = (logits - lse[:, None]).exp()
    vocab_ids = torch.arange(logits.shape[1], device=logits.device)
    derivative = probability - (targets[:, None] == vocab_ids).float()
    if softcap is not None:
        derivative = derivative * (1 - tanh.square())
    return (derivative * grad[:, None]).to(dtype)


class _TiledCCEVocabChunkKernel(_CCEVocabChunkKernel):
    """Use the CCE forward and GEMMs over bounded tiles for its backward pass."""

    _logit_tile_bytes = 64 * 1024**2

    def backward(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        shift: torch.Tensor,
        log_sum_exp: torch.Tensor,
        grad: torch.Tensor,
        *,
        need_hidden: bool,
        need_weight: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """See :meth:`VocabChunkKernel.backward` for the inputs and outputs.

        Recompute FP32 logits for each token tile and accumulate its contribution
        to the weight gradient in FP32 before casting to the projection dtype.
        """
        # Limit the FP32 logits to 64 MiB (or one vocabulary-chunk row).
        rows = max(1, self._logit_tile_bytes // (4 * weight.shape[0]))
        lse = shift + log_sum_exp
        dh = torch.empty_like(hidden, dtype=torch.float32) if need_hidden else None
        dw = torch.zeros_like(weight, dtype=torch.float32) if need_weight else None
        with torch.autocast(hidden.device.type, enabled=False):
            for start in range(0, hidden.shape[0], rows):
                tile = slice(start, start + rows)
                x = hidden[tile]
                logits = torch.mm(x, weight.T, out_dtype=torch.float32)
                dlogits = _tile_logit_gradient(logits, lse[tile], targets[tile], grad[tile], self.softcap, x.dtype)
                del logits
                if dh is not None:
                    torch.mm(dlogits, weight, out_dtype=torch.float32, out=dh[tile])
                if dw is not None:
                    torch.addmm(dw, dlogits.T, x, out_dtype=torch.float32, out=dw)
        return dh, dw.to(weight.dtype) if dw is not None else None


class FusedLinearCrossEntropy(LinearCrossEntropy):
    """Fused linear-projection and cross-entropy loss module."""

    def __init__(
        self,
        ignore_index: int = -100,
        logit_softcapping: float = 0,
        reduction: str = "sum",
        impl: Literal["cce", "torch_compile"] = "cce",
        *,
        tiled_cce_backward: bool = False,
    ):
        """
        Fused linear cross entropy loss.

        Args:
            ignore_index (int): Target value that is ignored when computing the loss. Defaults to -100.
            logit_softcapping (float): Value for softcapping logits (0 means no capping). Defaults to 0.
            reduction (str): Type of reduction. Defaults to "sum".
            impl: cut_cross_entropy implementation. ``"cce"`` never materializes logits,
                by default, so logit storage stays flat in sequence length. ``"torch_compile"``
                compiles the projection and CE over the supervised tokens. Like
                ``MaskedCrossEntropy``, it rounds their logits to BF16 before the fp32 CE, and memory
                grows as tokens x vocab. It is several times faster than ``"cce"`` and deterministic.
            tiled_cce_backward: For a sharded CCE head, recompute bounded FP32 logits tiles in
                backward and use matrix multiplies for both gradients.
        """
        super().__init__()
        if impl not in ("cce", "torch_compile"):
            raise ValueError(f"impl must be 'cce' or 'torch_compile', got {impl!r}")
        self.ignore_index = ignore_index
        self.logit_softcapping = logit_softcapping
        self.reduction = reduction
        self.impl = impl
        self.tiled_cce_backward = tiled_cce_backward

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        lm_weight: torch.Tensor | ShardedLMHeadWeight,
        num_label_tokens: int | None = None,
        grad_reduce_group: dist.ProcessGroup | None = None,
        loss_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute fused linear cross entropy matching PyTorch behavior.

        Args:
            hidden_states: Rank-local hidden states with shape
                ``[batch, sequence, hidden]`` or packed THD ``[tokens, hidden]`` /
                ``[1, tokens, hidden]``. Token order must match flattened labels.
            labels: Rank-local target token IDs with shape ``[batch, sequence]``.
            lm_weight: LM-head weight with global shape ``[vocab, hidden]``: a
                regular tensor, an FSDP/HSDP DTensor sharded on the vocabulary
                axis, or its :class:`ShardedLMHeadWeight`. A sharded weight is
                streamed in vocabulary chunks and never gathered whole.
            num_label_tokens: Global number of non-padding target tokens used
                to normalize a sum-reduced loss.
            grad_reduce_group: Group that contributes independent loss shards
                when ``lm_weight`` is a sharded DTensor.
            loss_weights: Optional per-token multipliers matching
                ``labels.shape``. Only supported with ``reduction="sum"``.

        Returns:
            Scalar loss tensor on the same device as ``hidden_states``. The
            inputs are not mutated and the result does not alias an input.
        """
        if not HAVE_CUT_CROSS_ENTROPY:
            raise ImportError(MISSING_CUT_CROSS_ENTROPY_MSG)

        if loss_weights is not None:
            if self.reduction != "sum":
                raise ValueError("loss_weights is only supported when reduction is 'sum'")
            if loss_weights.shape != labels.shape:
                raise ValueError(
                    f"loss_weights.shape must match labels.shape, got {tuple(loss_weights.shape)} "
                    f"and {tuple(labels.shape)}"
                )
            loss_weights = loss_weights.to(device=hidden_states.device, dtype=torch.float32)

        lm_weight = self.resolve_lm_weight(lm_weight, grad_reduce_group=grad_reduce_group)
        if self.impl == "cce" and hidden_states.is_cuda:
            # The cce backward kernel only accepts bf16/fp16 operands, so an fp32
            # lm_head weight (FP32 heads such as DeepSeek V4, ``distributed.moe.lm_head_precision``)
            # cannot train through it; fail here with the alternatives instead of
            # inside the Triton kernel.
            for name, tensor in (("hidden_states", hidden_states), ("lm_weight", lm_weight)):
                if tensor.dtype not in (torch.bfloat16, torch.float16):
                    raise ValueError(
                        f"FusedLinearCrossEntropy(impl='cce') requires bf16/fp16 {name}, got {tensor.dtype}. "
                        "An fp32 lm_head is not supported by the cce kernel; use MaskedCrossEntropy or "
                        "ChunkedCrossEntropy instead."
                    )
        if hidden_states.dtype != lm_weight.dtype:
            # Project in the dtype of the weight the loss actually consumes, as the model's own lm_head
            # (``LMHead.linear``) and ChunkedCrossEntropy do: the backbone hands its activations
            # out unchanged, so a bf16 backbone with an fp32 head (DeepSeek V4.1, ``lm_head_precision:
            # float32``) is promoted once here, and a streamed FSDP head, which projects in its policy's
            # compute dtype, meets hidden states of the same dtype. The projection ``e @ c.T`` inside
            # cut-cross-entropy does not align dtypes itself.
            hidden_states = hidden_states.to(lm_weight.dtype)

        # Native THD models flatten packed rows while labels retain [B, S].
        # Restore the target layout without changing token order; CCE requires
        # every leading activation dimension to match targets before flattening.
        hidden_states = hidden_states.reshape(*labels.shape, hidden_states.shape[-1])

        # First compute loss with sum reduction to handle normalization ourselves
        softcap = None if self.logit_softcapping == 0 else self.logit_softcapping
        reduction = "none" if loss_weights is not None else self.reduction

        if isinstance(lm_weight, ShardedLMHeadWeight):
            loss = self._sharded_loss(hidden_states, labels, lm_weight, softcap=softcap, reduction=reduction)
        else:
            # Set filter_eps=None to avoid any token filtering
            # accum_e_fp32 accumulates the hidden-state gradient in fp32. The default
            # atomically adds every vocab block into a bf16 buffer, which leaves the
            # hidden-state gradient ~6x above bf16 rounding error at 150K vocab.
            # Both options only apply to the cce kernel.
            cce_opts = {"filter_eps": None, "accum_e_fp32": True} if self.impl == "cce" else {}

            # Compute loss with shift=False to match PyTorch behavior
            loss = linear_cross_entropy(
                hidden_states,
                lm_weight,
                targets=labels,
                ignore_index=self.ignore_index,
                softcap=softcap,
                reduction=reduction,
                shift=False,  # Match PyTorch behavior
                impl=self.impl,
                **cce_opts,
            )
        if loss_weights is not None:
            loss = (loss * loss_weights).sum()
        if num_label_tokens is not None:
            if self.reduction != "sum":
                raise ValueError("num_label_tokens is only supported when reduction is 'sum'")
            if num_label_tokens == 0:
                return loss * 0.0
            loss = loss / num_label_tokens
        return loss

    def _sharded_loss(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        lm_weight: ShardedLMHeadWeight,
        *,
        softcap: float | None,
        reduction: str,
    ) -> torch.Tensor:
        """Reduce the streamed per-token CE like cut_cross_entropy does.

        Args:
            hidden_states: Tensor of shape [batch, sequence, hidden], or the
                labels' shape plus a trailing hidden axis, in ``lm_weight.dtype``.
            labels: Tensor of shape [batch, sequence] with target ids.
            lm_weight: Sharded LM head of global shape [vocab, hidden].
            softcap: Optional logit softcapping value.
            reduction: ``"sum"``, ``"mean"`` over supervised tokens, or
                ``"none"``.

        Returns:
            FP32 scalar, or FP32 losses of ``labels.shape`` (zero at ignored
            tokens) for ``"none"``.
        """
        kernel: VocabChunkKernel
        if self.impl == "cce":
            kernel = _TiledCCEVocabChunkKernel(softcap) if self.tiled_cce_backward else _CCEVocabChunkKernel(softcap)
        else:
            # Like cut_cross_entropy's torch_compile path: logits for every token
            # at once, rounded to the weight dtype before the FP32 reduction.
            kernel = TorchVocabChunkKernel(token_block=None, softcap=softcap, logits_dtype=None, compile=True)
        losses = sharded_linear_cross_entropy(
            hidden_states.reshape(-1, hidden_states.shape[-1]),
            labels.reshape(-1),
            lm_weight,
            kernel=kernel,
            ignore_index=self.ignore_index,
        )
        if reduction == "none":
            return losses.reshape(labels.shape)
        if reduction == "sum":
            return losses.sum()
        if reduction == "mean":
            return losses.sum() / (labels != self.ignore_index).sum()
        raise ValueError(f"Unknown reduction {reduction!r}")
