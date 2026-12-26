# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Storage and role contracts between model modules and layout-aware optimizers."""


class TransposedMatrixModule:
    """Marker base class for modules whose matrix parameters store ``[..., input, output]``.

    ``nn.Linear`` stores ``[output, input]``. Grouped-GEMM expert modules (``GroupedExperts``,
    ``GroupedExpertsDeepEP`` and their LoRA and MXFP4 subclasses) store every trainable matrix
    parameter, including LoRA factors, as ``[experts, input, output]`` so each expert computes
    ``x @ W``. Optimizers whose update depends on the output-neuron axis (Muown) check
    ``isinstance(module, TransposedMatrixModule)`` to normalize along that axis. Biases are not
    matrices and are routed by the optimizer's own rules. The class carries no state or methods.
    """


class RoutingMatrixModule:
    """Marker base class for modules whose matrix parameter scores routing choices (the MoE ``Gate``).

    The norm of a routing matrix sets the sharpness of the routing distribution, so optimizers that fix the
    Frobenius norm of hidden matrices (AdamH, MuonH) check ``isinstance(module, RoutingMatrixModule)`` and leave
    these parameters to their auxiliary optimizer. The class carries no state or methods.
    """


class PackedMatrixModule:
    """Interface of modules that store several logical matrices side by side in one parameter.

    ``GroupedExperts`` and ``GroupedExpertsDeepEP`` store the gate and up projections of a gated activation as
    one ``[experts, input, 2 * intermediate]`` parameter. Optimizers that act on whole matrices (AdamH, MuonH)
    call :meth:`packed_matrix_counts` to treat each logical matrix separately.
    """

    def packed_matrix_counts(self) -> dict[str, int]:
        """Return how many equal-width logical matrices each packed parameter holds along its last axis.

        Returns:
            Parameter name (as registered on this module) to matrix count. Parameters that are not listed hold
            one matrix.
        """
        raise NotImplementedError
