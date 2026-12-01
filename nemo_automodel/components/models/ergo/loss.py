# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional fused BF16 training loss for Ergo's FP32 master parameters."""

import torch
import torch.distributed as dist

from nemo_automodel.components.loss.linear_ce import FusedLinearCrossEntropy


class ErgoFusedLinearCrossEntropy(FusedLinearCrossEntropy):
    """Use BF16 head operands while retaining the original optimizer parameters.

    This training approximation uses the shared CCE kernels, with no softcap
    by default. It does not preserve ErgoLMHead's strict FP32 backward math.
    Gather before casting so gradients from a BF16 compute view return to an
    FP32 master before the shared DP/CP reduction. No parameter is replaced.
    """

    def materialize_lm_weight(
        self,
        lm_weight: torch.Tensor,
        *,
        grad_reduce_group: dist.ProcessGroup | None = None,
    ) -> torch.Tensor:
        """Materialize the head in Ergo's BF16 branch-compute precision.

        Args:
            lm_weight: Weight of global shape [vocab, hidden], either a regular
                tensor or an FSDP-sharded DTensor. FP32 master storage is retained.
            grad_reduce_group: Group contributing independent token losses;
                must match the sharded weight's mesh under the shared contract.

        Returns:
            BF16 compute weight of shape [vocab, hidden]. Gradients reach the
            original weight in its storage dtype. Inputs are not mutated; an
            already materialized BF16 input is returned without another copy.
        """
        weight = super().materialize_lm_weight(lm_weight, grad_reduce_group=grad_reduce_group)
        return weight.to(torch.bfloat16)
