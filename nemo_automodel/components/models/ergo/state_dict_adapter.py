# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical floating Ergo checkpoints using standard per-expert storage views."""

from __future__ import annotations

import re
from typing import Any

import torch
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.checkpoint.state_dict_adapter import StateDictAdapter
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.ergo.config import ErgoConfig
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.state_dict_mixin import MoESplitExpertsStateDictMixin


class ErgoStateDictAdapter(MoESplitExpertsStateDictMixin, StateDictAdapter):
    """Read/write canonical floating checkpoints without source-import rounding.

    The preparation tool converts the vendor slab format once. Canonical files
    retain native names except for standard per-expert Linear projection keys.
    Norm scales remain [experts, hidden], with direct DCP views into their
    distributed destination. No full-model quantization or transpose copy is
    needed during a training resume.
    """

    _supports_low_memory_dcp_load = True

    def __init__(self, config: ErgoConfig, moe_config: MoEConfig, backend: BackendConfig, dtype: torch.dtype) -> None:
        self.config = config
        self.moe_config = moe_config
        self.backend = backend
        self.dtype = dtype
        self._uses_model_prefix = True

    @property
    def _expert_path_segment(self) -> str:
        return "feed_forward.experts"

    def convert_single_tensor_to_hf(
        self, fqn: str, tensor: torch.Tensor, **kwargs: Any
    ) -> list[tuple[str, torch.Tensor]]:
        """Expose lossless per-expert storage views; leave all other values intact."""
        result = self._convert_single_merged_expert_to_hf_split_experts(fqn, tensor, **kwargs)
        if result is None:
            result = [(fqn, tensor)]
        exclude = kwargs.get("exclude_key_regex")
        return [(key, value) for key, value in result if exclude is None or not re.search(exclude, key)]

    def to_hf(self, state_dict: dict[str, torch.Tensor], **kwargs: Any) -> dict[str, torch.Tensor]:
        """Export current trained values with no BF16 router re-rounding."""
        return {
            key: value
            for fqn, tensor in state_dict.items()
            for key, value in self.convert_single_tensor_to_hf(fqn, tensor, **kwargs)
        }

    def from_hf(
        self, hf_state_dict: dict[str, torch.Tensor], device_mesh: DeviceMesh | None = None, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        """Use the shared non-gated expert merge and owner-local DCP views."""
        del kwargs
        return self._from_hf_w_merged_experts(dict(hf_state_dict), device_mesh)
