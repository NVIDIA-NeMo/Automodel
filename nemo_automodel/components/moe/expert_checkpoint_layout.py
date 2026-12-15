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

"""Check a checkpoint's routed-expert tensors against the storage a model built for them.

The base-checkpoint load copies each tensor into the model's storage and converts the dtype on the way, so
4-bit codes read into floating-point experts, or floating-point weights read into packed experts, would load
without an error. A model whose checkpoints come in more than one expert format states which tensors it
expects (``ExpertCheckpointLayout``); the safetensors headers are compared with that before the load.
"""

import glob
import json
import math
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass

FLOAT_SAFETENSORS_DTYPES = ("BF16", "F16", "F32", "F64")


@dataclass(frozen=True)
class ExpertTensorSpec:
    """What one routed-expert checkpoint tensor must look like in the safetensors header.

    Attributes:
        dtypes: Accepted safetensors dtype names, such as ``"U8"``, ``"F8_E4M3"`` or ``"BF16"``.
        shape: Required shape, or ``None`` when only the element count is fixed.
        num_values: Required element count when ``shape`` is ``None`` (a scale stored 0-dim or as ``[1]``).
    """

    dtypes: tuple[str, ...]
    shape: tuple[int, ...] | None = None
    num_values: int | None = None


class ExpertCheckpointLayout(ABC):
    """State-dict adapter of a model that builds its routed-expert storage from the checkpoint's format."""

    @abstractmethod
    def expected_expert_tensors(self) -> dict[str, ExpertTensorSpec]:
        """Return the routed-expert tensors the built model reads, by checkpoint tensor name."""


def validate_expert_checkpoint_tensors(checkpoint_dir: str, expected: dict[str, ExpertTensorSpec]) -> None:
    """Refuse a checkpoint whose routed-expert tensors differ from what the model was built to hold.

    Args:
        checkpoint_dir: Local directory with the checkpoint's ``*.safetensors`` files. A directory without
            safetensors files is not checked.
        expected: The model's ``ExpertCheckpointLayout.expected_expert_tensors()``.

    Raises:
        ValueError: If an expected tensor is missing or has another dtype, shape or element count.
    """
    files = sorted(glob.glob(os.path.join(checkpoint_dir, "*.safetensors")))
    if not files:
        return
    found: dict[str, tuple[str, tuple[int, ...]]] = {}
    for file_name in files:
        with open(file_name, "rb") as stream:
            header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
        for key, entry in header.items():
            if key in expected:
                found[key] = (entry["dtype"], tuple(entry["shape"]))
    missing = [key for key in expected if key not in found]
    if missing:
        raise ValueError(
            f"{checkpoint_dir}: {len(missing)} of {len(expected)} routed-expert tensors the model expects are not "
            f"in the checkpoint; first: {missing[:3]}. The checkpoint's expert format does not match its config."
        )
    for key, spec in expected.items():
        dtype, shape = found[key]
        shape_ok = shape == spec.shape if spec.shape is not None else math.prod(shape) == spec.num_values
        if dtype not in spec.dtypes or not shape_ok:
            wanted = f"shape {list(spec.shape)}" if spec.shape is not None else f"{spec.num_values} value(s)"
            raise ValueError(
                f"{key}: the model expects dtype {' or '.join(spec.dtypes)} and {wanted}, the checkpoint holds "
                f"{dtype} {list(shape)}. The checkpoint's expert format does not match its config."
            )
