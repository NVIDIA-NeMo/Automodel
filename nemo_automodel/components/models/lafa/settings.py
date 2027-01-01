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

"""The typed settings of a Lafa training run. ``recipes/dllm/lafa_settings.py`` reads them from the YAML."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import NamedTuple

from nemo_automodel.components.models.lafa.config import LafaFlowSettings
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper


@dataclass(frozen=True)
class LafaStepSettings:
    """What Lafa training does after each optimizer step.

    The recipe reads these while loading the checkpoint, before the strategy exists, so the EMA can be restored with
    the checkpoint.

    Attributes:
        embed_norm_project: Whether every embedding row is rescaled to its captured norm.
        ema_decay: The weight EMA's decay; 0 or less turns the EMA off, as in the original. It comes from the ``dllm``
            section alone.
        ema_start_step: Optimizer steps that must complete before the EMA first updates.
    """

    embed_norm_project: bool
    ema_decay: float
    ema_start_step: int

    def differences(self, flow: LafaFlowSettings) -> list[str]:
        """Describe each setting whose value in this run differs from the checkpoint's."""
        return [
            f"{key}: this run {own!r}, checkpoint {theirs!r}"
            for key, own, theirs in (
                ("embed_norm_project", self.embed_norm_project, flow.embed_norm_project),
                ("ema_decay", self.ema_decay, flow.ema_decay),
            )
            if own != theirs
        ]


@dataclass(frozen=True)
class LafaTrainingSettings:
    """Lafa's training behaviour: the ``dllm`` section's keys.

    A Lafa checkpoint's ``flow_config`` holds the same keys, as the settings it was trained with. A key the ``dllm``
    section leaves out takes the checkpoint's value, and :meth:`differences` reports where the section overrides it.
    """

    flow_ce_weight: float
    flow_ce_enable: bool
    ar_loss: bool
    ar_loss_weight: float
    denoise_mse_weight: float
    sc_drop_rate: float
    time_warp_start_step: int
    warp_uniform_est: bool
    warp_est_every: int
    warp_est_samples: int

    @classmethod
    def from_flow(cls, flow: LafaFlowSettings) -> LafaTrainingSettings:
        """Take the training keys of a checkpoint's flow settings."""
        return cls(
            flow_ce_weight=flow.flow_ce_weight,
            flow_ce_enable=flow.flow_ce_enable,
            ar_loss=flow.ar_loss,
            ar_loss_weight=flow.ar_loss_weight,
            denoise_mse_weight=flow.denoise_mse_weight,
            sc_drop_rate=flow.sc_drop_rate,
            time_warp_start_step=flow.time_warp_start_step,
            warp_uniform_est=flow.warp_uniform_est,
            warp_est_every=flow.warp_est_every,
            warp_est_samples=flow.warp_est_samples,
        )

    def differences(self, checkpoint: LafaTrainingSettings) -> list[str]:
        """Describe each key whose value differs from the checkpoint's."""
        own, theirs = asdict(self), asdict(checkpoint)
        return [f"{key}: dllm {own[key]!r}, checkpoint {theirs[key]!r}" for key in own if own[key] != theirs[key]]


def trained_flow_settings(training: LafaTrainingSettings, step: LafaStepSettings) -> dict[str, bool | int | float]:
    """Return the value a run used for each flow setting its ``dllm`` section can set, by name.

    Args:
        training: The run's training settings.
        step: What the run did after each optimizer step. ``ema_start_step`` is left out: it is not a flow setting.

    Returns:
        The settings, with ``ema_decay`` 0 for a run that kept no EMA.
    """
    used = {**asdict(training), **asdict(step)}
    del used["ema_start_step"]
    return used


class LafaModelSettings(NamedTuple):
    """What :class:`LafaStrategy` reads from the model and the recipe at setup."""

    block_size: int
    hidden_size: int
    noise_std: float
    enable_self_cond: bool
    time_warper: LafaTimeWarper
    defer_fsdp_grad_sync: bool


def check_lafa_flow_settings(flow: LafaFlowSettings) -> None:
    """Refuse the flow settings Lafa training does not support.

    Args:
        flow: The model's flow settings.

    Raises:
        ValueError: If the flow settings freeze the embedding or the LM head, or name a ``time_warp_init_path``.
        NotImplementedError: If the model's time warper is shared by the block positions, which is not ported.
    """
    if flow.freeze_embed or flow.freeze_lm_head:
        raise ValueError(
            "Lafa training with `flow_config.freeze_embed` or `freeze_lm_head` set is not supported; the recipe "
            "does not freeze them. Set both to false in the checkpoint's flow_config, and freeze parameters "
            "through the recipe's `freeze_config` if wanted."
        )
    if flow.time_warp_init_path is not None:
        raise ValueError(
            f"The checkpoint's `flow_config.time_warp_init_path` ({flow.time_warp_init_path!r}) is not read. Set it to "
            "null, and name the time warper to start from in `dllm.time_warp_init_path`."
        )
    if not flow.time_warp_per_position:
        raise NotImplementedError(
            "Lafa training with a time warper shared by the block positions (`time_warp_per_position: false`) "
            "is not ported yet."
        )
