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

"""Read Lafa's typed settings from the ``dllm`` section of a recipe YAML."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import fields

from nemo_automodel.components.models.lafa.config import LafaFlowSettings
from nemo_automodel.components.models.lafa.settings import LafaStepSettings, LafaTrainingSettings

# The keys of the ``dllm`` section that a Lafa run reads, besides those of the two settings dataclasses. The data check
# refuses ``pad_block_size`` and ``supervise_padding`` with its own reasons.
_OTHER_KEYS = (
    "mode",
    "mask_token_id",
    "pad_seq_len_divisible",
    "pad_block_size",
    "supervise_padding",
    "time_warp_init_path",
)


def check_dllm_keys(keys: Iterable[str]) -> None:
    """Refuse a ``dllm`` key that Lafa does not read, which would otherwise be ignored without a word.

    Args:
        keys: The keys of the ``dllm`` section.

    Raises:
        ValueError: If a key is not one Lafa reads, for example a misspelled one.
    """
    known = {f.name for settings in (LafaTrainingSettings, LafaStepSettings) for f in fields(settings)}
    known.update(_OTHER_KEYS)
    unknown = sorted(set(keys) - known)
    if unknown:
        raise ValueError(f"dllm.mode lafa does not read the dllm key(s) {unknown}. It reads: {sorted(known)}.")


def read_training_settings(dllm_cfg: dict, flow: LafaFlowSettings | None = None) -> LafaTrainingSettings:
    """Read the training keys of the ``dllm`` section.

    Args:
        dllm_cfg: The ``dllm`` section.
        flow: The checkpoint's flow settings, which a key the section leaves out takes; None for the original's
            defaults, before the model is known.

    Returns:
        The settings.
    """
    defaults = LafaTrainingSettings.from_flow(LafaFlowSettings() if flow is None else flow)
    return LafaTrainingSettings(
        flow_ce_weight=float(dllm_cfg.get("flow_ce_weight", defaults.flow_ce_weight)),
        flow_ce_enable=bool(dllm_cfg.get("flow_ce_enable", defaults.flow_ce_enable)),
        ar_loss=bool(dllm_cfg.get("ar_loss", defaults.ar_loss)),
        ar_loss_weight=float(dllm_cfg.get("ar_loss_weight", defaults.ar_loss_weight)),
        denoise_mse_weight=float(dllm_cfg.get("denoise_mse_weight", defaults.denoise_mse_weight)),
        sc_drop_rate=float(dllm_cfg.get("sc_drop_rate", defaults.sc_drop_rate)),
        time_warp_start_step=int(dllm_cfg.get("time_warp_start_step", defaults.time_warp_start_step)),
        warp_uniform_est=bool(dllm_cfg.get("warp_uniform_est", defaults.warp_uniform_est)),
        warp_est_every=int(dllm_cfg.get("warp_est_every", defaults.warp_est_every)),
        warp_est_samples=int(dllm_cfg.get("warp_est_samples", defaults.warp_est_samples)),
    )


def read_step_settings(dllm_cfg: dict, flow: LafaFlowSettings) -> LafaStepSettings:
    """Read the ``dllm`` keys of what happens after each optimizer step.

    Args:
        dllm_cfg: The ``dllm`` section.
        flow: The checkpoint's flow settings, which ``embed_norm_project`` takes when the section leaves it out. The
            EMA's keys do not follow the checkpoint: left out, ``ema_decay`` and ``ema_start_step`` are 0, so there is
            no EMA. The original takes them from the checkpoint when it fine-tunes a Lafa model.

    Returns:
        The settings.
    """
    return LafaStepSettings(
        embed_norm_project=bool(dllm_cfg.get("embed_norm_project", flow.embed_norm_project)),
        ema_decay=float(dllm_cfg.get("ema_decay", 0.0)),
        ema_start_step=int(dllm_cfg.get("ema_start_step", 0)),
    )
