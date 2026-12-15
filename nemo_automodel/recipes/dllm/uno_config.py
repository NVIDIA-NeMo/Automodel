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

# Adapted in part from MBZUAI-IFM/uno-plus at commit 288b1b6d15f358a842d9ec6d7c056dbbf5165f18:
# - _init_seeded_parameter from
#   https://github.com/MBZUAI-IFM/uno-plus/blob/288b1b6d15f358a842d9ec6d7c056dbbf5165f18/xllm/modules/rectifier.py
# - staged/balanced block-size selection and phase boundary math in UnoBlockScheduleConfig from
#   https://github.com/MBZUAI-IFM/uno-plus/blob/288b1b6d15f358a842d9ec6d7c056dbbf5165f18/xllm/training/dense.py
#
# MIT License
#
# Copyright (c) 2024 Max Ma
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

"""Typed configuration, auxiliary heads, and checkpoint export for Uno / Uno-Plus."""

from __future__ import annotations

import bisect
import hashlib
import json
import os
import random
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, TypedDict

import torch
import torch.nn as nn
from safetensors.torch import save_file
from torch.optim.optimizer import StateDict

from nemo_automodel.components.checkpoint.addons import _group_barrier, _is_group_rank_0
from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.speculative.dspark.common import AcceptRatePredictor
from nemo_automodel.components.speculative.dspark.markov_head import VanillaMarkov, build_markov_head

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup
    from transformers.processing_utils import ProcessorMixin
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    from nemo_automodel.components.checkpoint.stateful_wrappers import ModelState
    from nemo_automodel.components.optim.scheduler import OptimizerParamScheduler
    from nemo_automodel.shared.peft_config import PeftConfig


_RECTIFIER_CONFIG_FILE = "rectifier_config.json"
_RECTIFIER_WEIGHTS_FILE = "rectifier_model.safetensors"
_CONFIDENCE_CONFIG_FILE = "confidence_config.json"
_CONFIDENCE_WEIGHTS_FILE = "confidence_model.safetensors"


def _init_seeded_parameter(parameter: nn.Parameter, *, seed: int, name: str) -> None:
    """Deterministically initialize a parameter across ranks with N(0, 0.02) weights and zero biases.

    Args:
        parameter: Parameter Tensor of arbitrary shape, updated in place under ``torch.no_grad()``.
        seed: Base RNG seed shared across distributed ranks.
        name: Parameter name hashed with ``seed`` for an independent stream per tensor.
    """
    with torch.no_grad():
        if name.endswith("bias"):
            parameter.zero_()
            return
        param_seed = int.from_bytes(
            hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8],
            "little",
        ) % (2**63 - 1)
        generator = torch.Generator(device="cpu").manual_seed(param_seed)
        values = torch.empty(parameter.shape, dtype=torch.float32, device="cpu")
        nn.init.normal_(values, std=0.02, generator=generator)
        parameter.copy_(values.to(device=parameter.device, dtype=parameter.dtype))


class UnoStageSection(TypedDict):
    """One ``{block_size, tokens}`` entry under ``dllm.block_curriculum.stages``."""

    block_size: int
    tokens: int


class UnoCurriculumSection(TypedDict, total=False):
    """The ``dllm.block_curriculum`` YAML section."""

    schedule: str
    choices: Sequence[int] | str
    choice_seed: int
    reset_optimizer_each_stage: bool
    tokens_per_step: int
    stages: Sequence[UnoStageSection]


class UnoRectifierSection(TypedDict, total=False):
    """The ``dllm.rectifier`` YAML section."""

    head_type: str
    type: str
    rank: int
    seed: int


class UnoConfidenceSection(TypedDict, total=False):
    """The ``dllm.confidence`` YAML section."""

    enabled: bool
    alpha: float
    with_rectifier: bool
    detach_features: bool
    seed: int


class UnoDllmSection(TypedDict, total=False):
    """The keys of the ``dllm:`` YAML section that ``uno`` mode reads."""

    mode: str
    block_length: int
    block_curriculum: UnoCurriculumSection
    rectifier: UnoRectifierSection
    confidence: UnoConfidenceSection
    tv_weight: float
    kl_weight: float
    loss_chunk_size: int | None
    draft_window: int


class UnoAuxStateDict(TypedDict, total=False):
    """Contents of ``uno_aux_state.pt``; optimizer and scheduler entries are their own ``state_dict()``."""

    last_reset_step: int | None
    aux_heads: dict[str, torch.Tensor]
    optimizers: list[StateDict]
    lr_schedulers: list[StateDict]


def _parse_block_choices(raw_choices: Sequence[int] | str | None) -> tuple[int, ...]:
    """Parse block-size choices from a comma-separated string or sequence of positive unique ints."""
    if raw_choices is None:
        return ()
    if isinstance(raw_choices, str):
        text = raw_choices.strip()
        if not text:
            return ()
        items = [part.strip() for part in text.split(",")]
        choices = tuple(int(item) for item in items)
    elif isinstance(raw_choices, Sequence):
        choices = tuple(int(item) for item in raw_choices)
    else:
        raise TypeError(f"block_curriculum.choices must be a list[int] or str, got {type(raw_choices).__name__}.")
    if any(value <= 0 for value in choices):
        raise ValueError(f"block_curriculum.choices must contain positive integers, got {choices}.")
    if len(set(choices)) != len(choices):
        raise ValueError(f"block_curriculum.choices must be unique, got {choices}.")
    return choices


@dataclass(frozen=True)
class UnoBlockScheduleConfig:
    """Block-size schedule for Uno / Uno-Plus training.

    Supports four schedule modes:

    - ``"fixed"``: constant ``block_length`` on every optimizer step.
    - ``"token_budget"``: increasing ``(block_size, tokens)`` stages with boundaries at
      ``cumulative_tokens // tokens_per_step``.
    - ``"staged"``: equal step divisions over ``choices`` across ``total_steps``.
    - ``"balanced"``: stateless per-cycle shuffled selection over ``choices`` seeded by
      ``choice_seed + cycle`` so every consecutive cycle visits every block size once.
    """

    schedule: Literal["fixed", "token_budget", "staged", "balanced"] = "fixed"
    block_length: int = 1
    tokens_per_step: int | None = None
    stage_end_steps: tuple[int, ...] = ()
    stage_block_sizes: tuple[int, ...] = ()
    choices: tuple[int, ...] = ()
    choice_seed: int = 42
    reset_optimizer_each_stage: bool = False

    def __post_init__(self) -> None:
        if self.block_length <= 0:
            raise ValueError(f"dllm.block_length must be positive, got {self.block_length}.")
        if self.schedule not in ("fixed", "token_budget", "staged", "balanced"):
            raise ValueError(f"Unsupported Uno block schedule {self.schedule!r}.")
        if self.schedule == "token_budget" and (not self.stage_end_steps or not self.stage_block_sizes):
            raise ValueError("token_budget schedule requires non-empty stage_end_steps and stage_block_sizes.")
        if self.schedule in ("staged", "balanced") and not self.choices:
            raise ValueError(f"{self.schedule!r} block schedule requires non-empty choices.")
        if self.reset_optimizer_each_stage and self.schedule not in ("staged", "token_budget"):
            raise ValueError(
                "reset_optimizer_each_stage requires a 'staged' or 'token_budget' block curriculum schedule."
            )

    @property
    def initial_block_size(self) -> int:
        """Initial block size used before the first optimizer step."""
        if self.schedule == "token_budget":
            return self.stage_block_sizes[0]
        if self.schedule in ("staged", "balanced"):
            return self.choices[0]
        return self.block_length

    def select_block_size(self, optimizer_step: int, *, total_steps: int | None = None) -> int:
        """Select the diffusion block size for a zero-based optimizer step deterministically across ranks."""
        step = int(optimizer_step)
        if self.schedule == "fixed":
            return self.block_length
        if self.schedule == "token_budget":
            clamped = min(step, self.stage_end_steps[-1] - 1)
            return self.stage_block_sizes[bisect.bisect_right(self.stage_end_steps, clamped)]
        if self.schedule == "staged":
            if total_steps is None or int(total_steps) <= 0:
                raise ValueError(
                    "staged block-size scheduling requires positive total_steps (step_scheduler.max_steps)."
                )
            stage = min(step * len(self.choices) // int(total_steps), len(self.choices) - 1)
            return self.choices[stage]
        # balanced
        cycle, offset = divmod(step, len(self.choices))
        shuffled = list(self.choices)
        random.Random(self.choice_seed + cycle).shuffle(shuffled)
        return shuffled[offset]

    def phase_start_steps(self, total_steps: int | None) -> tuple[int, ...]:
        """Return zero-based optimizer steps where later curriculum phases begin."""
        if self.schedule == "token_budget":
            return self.stage_end_steps[:-1]
        if self.schedule != "staged" or len(self.choices) <= 1:
            return ()
        if total_steps is None or int(total_steps) <= 0:
            raise ValueError("Phase-wise optimizer reset requires positive total_steps (step_scheduler.max_steps).")
        num_phases = len(self.choices)
        total = int(total_steps)
        return tuple((phase * total + num_phases - 1) // num_phases for phase in range(1, num_phases))


@dataclass(frozen=True)
class UnoRectifierConfig:
    """Declarative configuration for the Uno-Plus causal Markov rectifier head."""

    head_type: Literal["none", "vanilla", "gated"] = "none"
    rank: int = 256
    seed: int = 42

    def __post_init__(self) -> None:
        if self.head_type not in ("none", "vanilla", "gated"):
            raise ValueError(
                f"Unsupported rectifier head_type {self.head_type!r}; expected 'none', 'vanilla', or 'gated'."
            )
        if self.head_type != "none" and self.rank <= 0:
            raise ValueError(f"rectifier.rank must be positive when enabled, got {self.rank}.")

    @property
    def enabled(self) -> bool:
        """Whether a rectifier head is configured."""
        return self.head_type != "none"

    def build(
        self,
        *,
        vocab_size: int,
        hidden_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> VanillaMarkov | None:
        """Build and deterministically initialize the configured Markov rectifier head."""
        if not self.enabled:
            return None
        spec = SimpleNamespace(
            vocab_size=int(vocab_size),
            hidden_size=int(hidden_size),
            markov_rank=int(self.rank),
            markov_head_type=self.head_type,
        )
        head = build_markov_head(spec)
        if not isinstance(head, VanillaMarkov):
            raise TypeError(f"Expected VanillaMarkov head from build_markov_head, got {type(head).__name__}.")
        head.to(device=device, dtype=dtype)
        for name, param in head.named_parameters():
            _init_seeded_parameter(param, seed=self.seed, name=name)
        return head


@dataclass(frozen=True)
class UnoConfidenceConfig:
    """Declarative configuration for the Uno-Plus acceptance-rate confidence head."""

    enabled: bool = False
    alpha: float = 0.0
    with_rectifier: bool = True
    detach_features: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        if self.alpha < 0.0:
            raise ValueError(f"confidence.alpha must be non-negative, got {self.alpha}.")
        if self.alpha > 0.0 and not self.enabled:
            raise ValueError("confidence.alpha > 0 requires confidence.enabled=true.")

    def build(
        self,
        *,
        hidden_size: int,
        rectifier_rank: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> AcceptRatePredictor | None:
        """Build and deterministically initialize the acceptance-rate predictor head."""
        if not self.enabled:
            return None
        if self.with_rectifier and rectifier_rank <= 0:
            raise ValueError("confidence.with_rectifier=true requires an enabled rectifier with rank > 0.")
        input_dim = int(hidden_size) + (int(rectifier_rank) if self.with_rectifier else 0)
        head = AcceptRatePredictor(input_dim)
        head.to(device=device, dtype=dtype)
        for name, param in head.named_parameters():
            _init_seeded_parameter(param, seed=self.seed, name=f"confidence_head.{name}")
        return head


@dataclass(frozen=True)
class UnoConfig:
    """Typed recipe-level configuration parsed from the ``dllm:`` section in ``uno`` mode."""

    tv_weight: float = 1.0
    kl_weight: float = 0.0
    loss_chunk_size: int | None = 1024
    draft_window: int = 0
    block_schedule: UnoBlockScheduleConfig = field(default_factory=UnoBlockScheduleConfig)
    rectifier: UnoRectifierConfig = field(default_factory=UnoRectifierConfig)
    confidence: UnoConfidenceConfig = field(default_factory=UnoConfidenceConfig)

    def __post_init__(self) -> None:
        if self.draft_window < 0:
            raise ValueError(f"dllm.draft_window must be non-negative, got {self.draft_window}.")
        if self.confidence.enabled and self.confidence.with_rectifier and not self.rectifier.enabled:
            raise ValueError("dllm.confidence.with_rectifier=true requires an enabled dllm.rectifier.")

    @property
    def uno_plus(self) -> bool:
        """Whether an Uno-Plus auxiliary head (rectifier or confidence) is configured."""
        return self.rectifier.enabled or self.confidence.enabled


def parse_uno_config(dllm_cfg: UnoDllmSection | ConfigNode) -> UnoConfig:
    """Parse the ``dllm`` YAML section into a validated :class:`UnoConfig`."""
    block_length_raw = dllm_cfg.get("block_length", None)
    curriculum = dllm_cfg.get("block_curriculum", None)
    if curriculum is not None:
        if block_length_raw is not None:
            raise ValueError("Set either dllm.block_length or dllm.block_curriculum, not both.")
        block_schedule = _parse_block_schedule(curriculum)
    else:
        block_length = 1 if block_length_raw is None else int(block_length_raw)
        block_schedule = UnoBlockScheduleConfig(schedule="fixed", block_length=block_length)

    rectifier_raw = dllm_cfg.get("rectifier", None)
    if rectifier_raw is None:
        rectifier_cfg = UnoRectifierConfig()
    else:
        head_type_raw = str(rectifier_raw.get("head_type", rectifier_raw.get("type", "none"))).lower()
        if head_type_raw == "none":
            head_type: Literal["none", "vanilla", "gated"] = "none"
        elif head_type_raw == "vanilla":
            head_type = "vanilla"
        elif head_type_raw == "gated":
            head_type = "gated"
        else:
            raise ValueError(
                f"Unsupported rectifier head_type {head_type_raw!r}; expected 'none', 'vanilla', or 'gated'."
            )
        rectifier_cfg = UnoRectifierConfig(
            head_type=head_type,
            rank=int(rectifier_raw.get("rank", 256)),
            seed=int(rectifier_raw.get("seed", 42)),
        )

    confidence_raw = dllm_cfg.get("confidence", None)
    if confidence_raw is None:
        confidence_cfg = UnoConfidenceConfig()
    else:
        alpha = float(confidence_raw.get("alpha", 0.0))
        enabled_raw = confidence_raw.get("enabled", None)
        enabled = bool(enabled_raw) if enabled_raw is not None else (alpha > 0.0)
        confidence_cfg = UnoConfidenceConfig(
            enabled=enabled,
            alpha=alpha,
            with_rectifier=bool(confidence_raw.get("with_rectifier", rectifier_cfg.enabled)),
            detach_features=bool(confidence_raw.get("detach_features", True)),
            seed=int(confidence_raw.get("seed", 42)),
        )

    chunk_raw = dllm_cfg.get("loss_chunk_size", 1024)
    return UnoConfig(
        tv_weight=float(dllm_cfg.get("tv_weight", 1.0)),
        kl_weight=float(dllm_cfg.get("kl_weight", 0.0)),
        loss_chunk_size=None if chunk_raw is None else int(chunk_raw),
        draft_window=int(dllm_cfg.get("draft_window", 0)),
        block_schedule=block_schedule,
        rectifier=rectifier_cfg,
        confidence=confidence_cfg,
    )


def _parse_block_schedule(curriculum: UnoCurriculumSection | ConfigNode) -> UnoBlockScheduleConfig:
    """Validate and parse a ``dllm.block_curriculum`` config section."""
    schedule_raw = curriculum.get("schedule", None)
    choices_raw = curriculum.get("choices", None)
    reset_opt = bool(curriculum.get("reset_optimizer_each_stage", False))
    choice_seed = int(curriculum.get("choice_seed", 42))

    if schedule_raw is not None or choices_raw is not None:
        schedule_str = str(schedule_raw or "staged").lower()
        if schedule_str in ("staged", "balanced"):
            choices = _parse_block_choices(choices_raw)
            if not choices:
                raise ValueError(f"dllm.block_curriculum.choices must be non-empty for schedule={schedule_str!r}.")
            schedule_mode: Literal["staged", "balanced"] = "staged" if schedule_str == "staged" else "balanced"
            return UnoBlockScheduleConfig(
                schedule=schedule_mode,
                block_length=choices[0],
                choices=choices,
                choice_seed=choice_seed,
                reset_optimizer_each_stage=reset_opt,
            )
        if schedule_str != "token_budget":
            raise ValueError(f"Unsupported dllm.block_curriculum.schedule {schedule_str!r}.")

    tokens_per_step = int(curriculum.get("tokens_per_step", 0))
    if tokens_per_step <= 0:
        raise ValueError("dllm.block_curriculum.tokens_per_step must be a positive integer.")
    stages = curriculum.get("stages", None)
    if not stages:
        raise ValueError("dllm.block_curriculum.stages must be a non-empty list of {block_size, tokens}.")
    stage_end_steps: list[int] = []
    stage_block_sizes: list[int] = []
    cumulative_tokens, previous_end, previous_block = 0, 0, 0
    for stage in stages:
        block_size = int(stage.get("block_size", 0))
        tokens = int(stage.get("tokens", 0))
        if block_size <= 0 or tokens <= 0:
            raise ValueError(f"Curriculum stage {stage} needs positive block_size and tokens.")
        if block_size <= previous_block:
            raise ValueError("Curriculum block sizes must be strictly increasing.")
        cumulative_tokens += tokens
        end_step = cumulative_tokens // tokens_per_step
        if end_step <= previous_end:
            raise ValueError(f"Curriculum stage block_size={block_size} is shorter than one step.")
        stage_end_steps.append(end_step)
        stage_block_sizes.append(block_size)
        previous_end, previous_block = end_step, block_size
    return UnoBlockScheduleConfig(
        schedule="token_budget",
        block_length=stage_block_sizes[0],
        tokens_per_step=tokens_per_step,
        stage_end_steps=tuple(stage_end_steps),
        stage_block_sizes=tuple(stage_block_sizes),
        reset_optimizer_each_stage=reset_opt,
    )


class UnoAuxHeads(nn.Module):
    """Container owning optional Uno-Plus auxiliary heads outside the base PEFT model.

    Keeping the rectifier and confidence heads outside the base Hugging Face model
    prevents :class:`~nemo_automodel.components.checkpoint.addons.PeftAddon` from
    serializing them into ``adapter_config.json`` as ``modules_to_save``, which would
    break HF PEFT and SGLang ``LoRAManager``. Instead, :class:`UnoHeadsAddon` exports
    them alongside the adapter as separate rectifier and confidence files.
    """

    def __init__(
        self,
        *,
        rectifier: VanillaMarkov | None,
        confidence_head: AcceptRatePredictor | None,
        vocab_size: int,
        hidden_size: int,
        rectifier_cfg: UnoRectifierConfig,
        confidence_cfg: UnoConfidenceConfig,
    ) -> None:
        super().__init__()
        self.rectifier = rectifier
        self.confidence_head = confidence_head
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.rectifier_cfg = rectifier_cfg
        self.confidence_cfg = confidence_cfg

    def has_parameters(self) -> bool:
        """Return True if at least one auxiliary head parameter exists."""
        return any(True for _ in self.parameters())


class UnoAuxTrainingState:
    """Non-``nn.Module`` stateful wrapper tracked by :class:`BaseRecipe` for resume.

    Persists auxiliary head weights, their optimizer and LR scheduler states, and the
    last stage-reset optimizer step in ``uno_aux_state.pt`` without triggering
    ``BaseRecipe``'s ``is_model`` / ``is_optimizer`` special cases.
    """

    def __init__(
        self,
        *,
        aux_heads: UnoAuxHeads | None = None,
        optimizers: list[torch.optim.Optimizer] | None = None,
        lr_schedulers: list[OptimizerParamScheduler] | None = None,
        last_reset_step: int | None = None,
    ) -> None:
        self.aux_heads = aux_heads
        self.optimizers: list[torch.optim.Optimizer] = list(optimizers or [])
        self.lr_schedulers: list[OptimizerParamScheduler] | None = (
            list(lr_schedulers) if lr_schedulers is not None else None
        )
        self.last_reset_step: int | None = last_reset_step

    def state_dict(self) -> UnoAuxStateDict:
        """Serialize auxiliary heads, optimizers, LR schedulers, and stage-reset state."""
        state: UnoAuxStateDict = {
            "last_reset_step": self.last_reset_step,
        }
        if self.aux_heads is not None:
            state["aux_heads"] = {k: v.detach().cpu() for k, v in self.aux_heads.state_dict().items()}
        if self.optimizers:
            state["optimizers"] = [opt.state_dict() for opt in self.optimizers]
        if self.lr_schedulers is not None:
            state["lr_schedulers"] = [sched.state_dict() for sched in self.lr_schedulers]
        return state

    def load_state_dict(self, state_dict: UnoAuxStateDict) -> None:
        """Restore auxiliary heads, optimizers, LR schedulers, and stage-reset state."""
        self.last_reset_step = state_dict.get("last_reset_step", None)
        if self.aux_heads is not None and "aux_heads" in state_dict:
            self.aux_heads.load_state_dict(state_dict["aux_heads"])
        saved_opts = state_dict.get("optimizers", [])
        for opt, opt_state in zip(self.optimizers, saved_opts, strict=False):
            opt.load_state_dict(opt_state)
        saved_scheds = state_dict.get("lr_schedulers", [])
        if self.lr_schedulers is not None:
            for sched, sched_state in zip(self.lr_schedulers, saved_scheds, strict=False):
                sched.load_state_dict(sched_state)

    @torch.no_grad()
    def sync_gradients(self, process_group: ProcessGroup | None, world_size: int) -> None:
        """Average replicated auxiliary-head gradients across DP/CP ranks after accumulation.

        Matches FSDP2/DDP gradient scaling when the backward pass scales per-microbatch
        loss by ``dp_group_size``: summing and dividing by ``world_size`` cancels that
        multiplier and produces the exact global-token-mean gradient on every rank.
        """
        if self.aux_heads is None or world_size <= 1 or not torch.distributed.is_initialized():
            return
        for param in self.aux_heads.parameters():
            if param.grad is None:
                continue
            torch.distributed.all_reduce(param.grad, op=torch.distributed.ReduceOp.SUM, group=process_group)
            param.grad.div_(float(world_size))


class UnoHeadsAddon:
    """Export Uno-Plus rectifier and confidence weights alongside the PEFT adapter.

    The Uno-Plus SGLang loader accepts the vanilla rectifier in ``<checkpoint>/model/``.
    Gated rectifiers and confidence heads require a consumer that supports those heads.
    """

    def __init__(self, aux_heads: UnoAuxHeads) -> None:
        self._aux_heads = aux_heads

    def pre_save(
        self,
        *,
        model_state: ModelState,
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
        """Export rectifier and confidence head configs & safetensors on rank 0."""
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
        if _is_group_rank_0(process_group):
            os.makedirs(model_path, exist_ok=True)
            if self._aux_heads.rectifier is not None:
                rectifier_cfg = {
                    "type": self._aux_heads.rectifier_cfg.head_type,
                    "rank": self._aux_heads.rectifier_cfg.rank,
                    "vocab_size": self._aux_heads.vocab_size,
                    "hidden_size": self._aux_heads.hidden_size,
                }
                with open(os.path.join(model_path, _RECTIFIER_CONFIG_FILE), "w", encoding="utf-8") as f:
                    json.dump(rectifier_cfg, f, indent=2, sort_keys=True)
                rectifier_tensors = {
                    k: v.detach().cpu().contiguous() for k, v in self._aux_heads.rectifier.state_dict().items()
                }
                save_file(rectifier_tensors, os.path.join(model_path, _RECTIFIER_WEIGHTS_FILE))

            if self._aux_heads.confidence_head is not None:
                rectifier_rank = self._aux_heads.rectifier_cfg.rank if self._aux_heads.rectifier_cfg.enabled else 0
                input_dim = self._aux_heads.hidden_size + (
                    rectifier_rank if self._aux_heads.confidence_cfg.with_rectifier else 0
                )
                conf_cfg = {
                    "input_dim": input_dim,
                    "hidden_size": self._aux_heads.hidden_size,
                    "with_rectifier": self._aux_heads.confidence_cfg.with_rectifier,
                    "rectifier_rank": rectifier_rank,
                    "detach_features": self._aux_heads.confidence_cfg.detach_features,
                }
                with open(os.path.join(model_path, _CONFIDENCE_CONFIG_FILE), "w", encoding="utf-8") as f:
                    json.dump(conf_cfg, f, indent=2, sort_keys=True)
                conf_tensors = {
                    k: v.detach().cpu().contiguous() for k, v in self._aux_heads.confidence_head.state_dict().items()
                }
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


__all__ = [
    "UnoAuxHeads",
    "UnoAuxStateDict",
    "UnoAuxTrainingState",
    "UnoBlockScheduleConfig",
    "UnoConfidenceConfig",
    "UnoConfidenceSection",
    "UnoConfig",
    "UnoCurriculumSection",
    "UnoDllmSection",
    "UnoHeadsAddon",
    "UnoRectifierConfig",
    "UnoRectifierSection",
    "UnoStageSection",
    "parse_uno_config",
]
