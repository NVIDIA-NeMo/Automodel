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
#
# The standalone rectifier/confidence checkpoint layout in UnoPlusHeadsAddon adapts:
#   https://github.com/MBZUAI-IFM/uno-plus
#   Revision: 288b1b6d15f358a842d9ec6d7c056dbbf5165f18
#   Files:
#     - xllm/modules/rectifier.py
#   License: MIT License
#   Copyright (c) 2024 Max Ma
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Standalone serving-export checkpoint addon for Uno-Plus auxiliary heads."""

from __future__ import annotations

import json
import os
from collections.abc import Collection
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.tensor import DTensor

from nemo_automodel.components.loss.dllm_loss import UnoPlusHeads

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup
    from transformers.processing_utils import ProcessorMixin
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    from nemo_automodel.components._peft.lora import PeftConfig
    from nemo_automodel.components.checkpoint.stateful_wrappers import ModelState

_RECTIFIER_CONFIG_FILE = "rectifier_config.json"
_RECTIFIER_WEIGHTS_FILE = "rectifier_model.safetensors"
_CONFIDENCE_CONFIG_FILE = "confidence_config.json"
_CONFIDENCE_WEIGHTS_FILE = "confidence_model.safetensors"


def _is_group_rank_0(process_group: ProcessGroup | None) -> bool:
    if not dist.is_initialized():
        return True
    return dist.get_rank(process_group) == 0


def _group_barrier(process_group: ProcessGroup | None) -> None:
    if dist.is_initialized():
        dist.barrier(group=process_group)


def _to_full_cpu_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Gather a possibly FSDP2-sharded DTensor on all ranks and return a contiguous CPU tensor."""
    if isinstance(tensor, DTensor):
        tensor = tensor.full_tensor()
    return tensor.detach().cpu().contiguous()


class UnoPlusHeadsAddon:
    """Export standalone Uno-Plus rectifier and confidence files alongside the PEFT adapter.

    Writes ``rectifier_config.json``, ``rectifier_model.safetensors``, ``confidence_config.json``,
    and ``confidence_model.safetensors`` into ``<checkpoint>/model/`` so Uno-Plus serving loaders
    (such as SGLang) can consume the heads directly without unpacking ``modules_to_save``.
    """

    def __init__(self, heads: UnoPlusHeads) -> None:
        self._heads = heads

    def pre_save(
        self,
        *,
        model_state: ModelState | None,
        model_path: str,
        consolidated_path: str | None,
        hf_metadata_dir: str | None,
        tokenizer: PreTrainedTokenizerBase | ProcessorMixin | None,
        peft_config: PeftConfig | None,
        exported_tensor_names: Collection[str],
        fqn_to_file_index_mapping: dict[str, int] | None,
        fqn_to_dtype_mapping: dict[str, str] | None,
        original_model_path: str | None,
        v4_compatible: bool,
        legacy_paramwrapper_layout: bool,
        process_group: ProcessGroup | None,
    ) -> None:
        """Gather FSDP2-sharded head parameters on all ranks and write standalone files on rank 0."""
        del (
            model_state,
            consolidated_path,
            hf_metadata_dir,
            tokenizer,
            peft_config,
            exported_tensor_names,
            fqn_to_file_index_mapping,
            fqn_to_dtype_mapping,
            original_model_path,
            v4_compatible,
            legacy_paramwrapper_layout,
        )
        # Gather DTensors on every rank before branching on rank 0 so collectives never hang.
        rectifier_tensors: dict[str, torch.Tensor] = {
            "markov_w1.weight": _to_full_cpu_tensor(self._heads.markov_w1.weight),
            "markov_w2.weight": _to_full_cpu_tensor(self._heads.markov_w2.weight),
        }
        if self._heads.gate_proj is not None:
            rectifier_tensors["gate_proj.weight"] = _to_full_cpu_tensor(self._heads.gate_proj.weight)
            rectifier_tensors["gate_proj.bias"] = _to_full_cpu_tensor(self._heads.gate_proj.bias)

        conf_tensors: dict[str, torch.Tensor] = {
            "weight": _to_full_cpu_tensor(self._heads.confidence.weight),
            "bias": _to_full_cpu_tensor(self._heads.confidence.bias),
        }

        if _is_group_rank_0(process_group):
            os.makedirs(model_path, exist_ok=True)
            rectifier_cfg = {
                "type": self._heads.rectifier_type,
                "rank": self._heads.rank,
                "vocab_size": self._heads.vocab_size,
                "hidden_size": self._heads.hidden_size,
            }
            with open(os.path.join(model_path, _RECTIFIER_CONFIG_FILE), "w", encoding="utf-8") as f:
                json.dump(rectifier_cfg, f, indent=2, sort_keys=True)
            save_file(rectifier_tensors, os.path.join(model_path, _RECTIFIER_WEIGHTS_FILE))

            input_dim = self._heads.hidden_size + (self._heads.rank if self._heads.confidence_with_rectifier else 0)
            conf_cfg = {
                "input_dim": input_dim,
                "hidden_size": self._heads.hidden_size,
                "with_rectifier": self._heads.confidence_with_rectifier,
                "rectifier_rank": self._heads.rank,
                "detach_features": self._heads.detach_confidence_features,
            }
            with open(os.path.join(model_path, _CONFIDENCE_CONFIG_FILE), "w", encoding="utf-8") as f:
                json.dump(conf_cfg, f, indent=2, sort_keys=True)
            save_file(conf_tensors, os.path.join(model_path, _CONFIDENCE_WEIGHTS_FILE))

        _group_barrier(process_group)

    def post_save(
        self,
        *,
        consolidated_path: str | None,
        hf_metadata_path: str | None,
        process_group: ProcessGroup | None,
    ) -> None:
        """No-op post-save hook satisfying :class:`CheckpointAddon`."""
        del consolidated_path, hf_metadata_path, process_group


__all__ = ["UnoPlusHeadsAddon"]
