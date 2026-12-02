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

import logging
import re
from typing import Any

import torch
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.checkpoint.state_dict_adapter import StateDictAdapter
from nemo_automodel.components.models.common import BackendConfig

logger = logging.getLogger(__name__)


_THINKER_PREFIX = "thinker."
_DROP_PREFIXES = ("talker.", "token2wav.")
# The outer prefix PEFT saves carry (added in ModelState.state_dict); the
# thinker namespace nests inside it on those keys.
_PEFT_PREFIX = "base_model.model."

# Keys the NeMo Thinker class deletes at __init__ time (so the HF base
# checkpoint must not be allowed to repopulate them, otherwise load_state_dict
# would either raise on an unexpected key or silently re-insert the dead
# parameter). Matched as substrings against the post-prefix-strip key.
_DROP_THINKER_KEY_SUBSTRINGS = ("audio_tower.audio_bos_eos_token",)

# (checkpoint prefix, module prefix) pairs below the ``thinker.`` namespace.
# Transformers 5.22 nests the towers and the text model under ``model``
# (``Qwen2_5OmniThinkerModel``), while the published Qwen/Qwen2.5-Omni-*
# checkpoints keep them flat. These are the renames Transformers registers for
# ``Qwen2_5OmniThinkerForConditionalGeneration`` in ``conversion_mapping.py``.
_CHECKPOINT_TO_MODULE_PREFIXES = (
    ("audio_tower.", "model.audio_tower."),
    ("visual.", "model.visual."),
    ("model.", "model.language_model."),
)
_MODULE_PREFIXES = tuple(module for _, module in _CHECKPOINT_TO_MODULE_PREFIXES)


class Qwen2_5OmniStateDictAdapter(StateDictAdapter):
    """HF Qwen2.5-Omni checkpoint adapter (thinker-only path).

    HF Qwen/Qwen2.5-Omni-* checkpoints store keys under three top-level
    prefixes: ``thinker.*``, ``talker.*``, ``token2wav.*``. For ASR/text
    fine-tuning we only train the Thinker, so this adapter:

    - on ``from_hf``: drops ``talker.*`` and ``token2wav.*`` keys, strips
      the ``thinker.`` prefix, and moves the published names
      (``audio_tower.*``, ``visual.*``, ``model.*``) to the module layout of
      Transformers 5.22 (``model.audio_tower.*``, ``model.visual.*``,
      ``model.language_model.*``). Names already in the module layout pass
      through, so checkpoints and adapters written in either layout load.
    - on ``to_hf``: writes base weights under the published names with the
      ``thinker.`` prefix, so the loader requests names the original shards
      contain and saved checkpoints can be merged back with the original
      talker/token2wav shards. PEFT tensors keep the module names, which HF
      PEFT resolves against the Transformers 5.22 model.

    Qwen2.5-Omni-3B is dense (no MoE), so no expert grouping logic is
    needed — this is a thin key-renaming adapter.
    """

    _supports_low_memory_dcp_load = True

    def __init__(
        self,
        config: Any,  # noqa: ANN401
        backend: BackendConfig | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.config = config
        self.backend = backend or BackendConfig()
        self.dtype = dtype
        self._uses_thinker_prefix = True

    def to_hf(
        self,
        state_dict: dict[str, torch.Tensor],
        exclude_key_regex: str | None = None,
        quantization: bool = False,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Rename native keys to the HF Qwen2.5-Omni checkpoint names.

        Args:
            state_dict: Native state dict; tensor values of any shape pass through unchanged.
            exclude_key_regex: Drop converted keys that match this pattern.
            quantization: Unused; the adapter does not quantize.

        Returns:
            The same values under their HF checkpoint names.
        """
        hf_state_dict = {self._to_hf_key(k): v for k, v in state_dict.items()}

        if exclude_key_regex:
            pattern = re.compile(exclude_key_regex)
            hf_state_dict = {k: v for k, v in hf_state_dict.items() if not pattern.match(k)}
        return hf_state_dict

    def from_hf(
        self,
        hf_state_dict: dict[str, torch.Tensor],
        device_mesh: DeviceMesh | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Rename HF Qwen2.5-Omni checkpoint keys to native keys.

        Args:
            hf_state_dict: HF state dict; tensor values of any shape pass through unchanged.
            device_mesh: Unused; the dense model has no expert sharding.

        Returns:
            The thinker's values under native names, without talker, token2wav and deleted keys.
        """
        out: dict[str, torch.Tensor] = {}
        saw_thinker = False
        for key, value in hf_state_dict.items():
            # Drop talker/token2wav keys in either position: bare (full omni
            # checkpoints) or nested inside the PEFT prefix (external
            # full-omni adapters).
            if key.startswith(_DROP_PREFIXES) or key.removeprefix(_PEFT_PREFIX).startswith(_DROP_PREFIXES):
                continue
            stripped = self._strip_thinker_prefix(key)
            # Drop keys for parameters the NeMo Thinker deletes at __init__.
            if any(sub in stripped for sub in _DROP_THINKER_KEY_SUBSTRINGS):
                continue
            # _strip_thinker_prefix changes the key iff it carried the
            # thinker namespace in either position.
            if stripped != key:
                saw_thinker = True
            out[self._to_module_key(stripped)] = value
        self._uses_thinker_prefix = saw_thinker or self._uses_thinker_prefix
        return out

    def convert_single_tensor_to_hf(self, fqn: str, tensor: torch.Tensor, **kwargs) -> list[tuple[str, torch.Tensor]]:
        """Rename one native key to its HF checkpoint name; ``tensor`` passes through unchanged."""
        exclude_key_regex = kwargs.get("exclude_key_regex", None)
        key = self._to_hf_key(fqn)
        if exclude_key_regex:
            if re.match(exclude_key_regex, key):
                return []
        return [(key, tensor)]

    def _to_hf_key(self, key: str) -> str:
        """Name a native key the way the HF omni checkpoint stores it.

        Base weights take the published names. PEFT tensors keep the module
        names, because HF PEFT matches them against the model's modules.
        """
        if not key.startswith(_PEFT_PREFIX):
            key = self._to_checkpoint_layout(key)
        return self._add_thinker_prefix(key) if self._uses_thinker_prefix else key

    @classmethod
    def _to_module_key(cls, key: str) -> str:
        """Move a thinker-relative key, PEFT-prefixed or not, to the module layout."""
        if key.startswith(_PEFT_PREFIX):
            return _PEFT_PREFIX + cls._to_module_layout(key.removeprefix(_PEFT_PREFIX))
        return cls._to_module_layout(key)

    @staticmethod
    def _to_module_layout(name: str) -> str:
        """Map a published thinker name to the Transformers 5.22 module name."""
        if name.startswith(_MODULE_PREFIXES):
            return name
        for checkpoint, module in _CHECKPOINT_TO_MODULE_PREFIXES:
            if name.startswith(checkpoint):
                return module + name.removeprefix(checkpoint)
        return name

    @staticmethod
    def _to_checkpoint_layout(name: str) -> str:
        """Map a Transformers 5.22 thinker module name to the published name."""
        for checkpoint, module in _CHECKPOINT_TO_MODULE_PREFIXES:
            if name.startswith(module):
                return checkpoint + name.removeprefix(module)
        return name

    @staticmethod
    def _add_thinker_prefix(key: str) -> str:
        """Namespace a native key the way the HF omni checkpoint expects.

        PEFT adapter keys keep their ``base_model.model.`` outer prefix, so for
        those the ``thinker.`` namespace goes inside it — matching how PEFT
        names modules on the actual HF omni model.
        """
        if key.startswith(_PEFT_PREFIX):
            return _PEFT_PREFIX + _THINKER_PREFIX + key.removeprefix(_PEFT_PREFIX)
        return _THINKER_PREFIX + key

    @staticmethod
    def _strip_thinker_prefix(key: str) -> str:
        """Remove the omni checkpoint's ``thinker.`` namespace."""
        if key.startswith(_PEFT_PREFIX + _THINKER_PREFIX):
            return _PEFT_PREFIX + key.removeprefix(_PEFT_PREFIX + _THINKER_PREFIX)
        return key.removeprefix(_THINKER_PREFIX)

    def map_peft_target_module_to_hf(self, name: str, *, v4_compatible: bool = False) -> str:
        """Namespace adapter_config.json target_modules the way the tensors are namespaced.

        PEFT suffix-matches target_modules against the receiving model, so on the full
        omni layout an entry without ``thinker.`` also hits the talker's structurally
        identical submodules and injects adapters the saved file has no weights for.
        This follows ``_uses_thinker_prefix`` the same way ``to_hf`` and
        ``convert_single_tensor_to_hf`` do, so the hook and the tensor exporters stay
        aligned.

        Args:
            name: A target-module name in native layout.
            v4_compatible: Legacy export selection; omni uses one module layout for both.

        Returns:
            Target-module name in the layout the exported tensors use.
        """
        return self._add_thinker_prefix(name) if self._uses_thinker_prefix else name
