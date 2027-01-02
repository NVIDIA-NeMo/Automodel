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
#
# Provenance: adapted from large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   src/lafa/flow_model.py (building the time warper, _ensure_time_warper lines 306-331; the loss components of the
#     training forward, lines 1302-1373)
#   src/lafa/callbacks.py (TimeWarpCallback: saving the warper with each checkpoint and restoring it on resume,
#     on_save lines 114-123 and on_train_begin lines 125-136; EmbedNormProjectCallback, lines 139-150; EMACallback,
#     lines 153-191)
#   src/lafa/flow_model.py (the EMA of the trainable parameters, lines 461-490)
# Changes: the recipe's checkpointing saves and restores the warper and the EMA; a resume whose checkpoint has no EMA
# raises instead of restarting the average; the components are summed over the micro-batches and data-parallel ranks
# of the step, like dllm_loss.

"""Lafa SFT recipe: :class:`DiffusionLMSFTRecipe` with Lafa's time warper and loss components.

It trains with ``dllm.mode: lafa``, whose strategy (:class:`~nemo_automodel.recipes.dllm.strategy.LafaStrategy`) runs
each micro-batch. The recipe keeps what outlives a micro-batch:

- the time warper, built from the model's flow settings before the checkpoint loads, so the checkpoint saves it as
  ``time_warper.pt`` and a resumed run restores it. It starts from the starting model's saved warper, or from
  ``dllm.time_warp_init_path`` (:func:`~nemo_automodel.components.models.lafa.warper_file.find_starting_warper`);
- the embedding-norm projection (``dllm.embed_norm_project``): the row norms are captured once the checkpoint has
  loaded, unless the model already holds them, and every row is rescaled to them after each optimizer step;
- the weight EMA (``dllm.ema_decay``, ``dllm.ema_start_step``): an fp32 shadow of the trainable parameters, copied
  from the starting weights before the checkpoint loads so the checkpoint saves it as ``ema/`` and a resumed run
  restores it, and updated after each optimizer step once ``ema_start_step`` steps are done, after the projection;
- the seeded generators of each sample's draws, from the step and the sample's place in the global batch, so a
  sample's noise and times do not depend on the parallel topology and a resumed run draws the same;
- Lafa's losses in each step's metrics, next to ``loss`` and ``dllm_loss``: ``flow_ce_loss``, and ``ar_loss`` and
  ``denoise_mse_loss`` when they are on;
- the validation loss, which divides each of those losses by its own token count over the whole validation set;
- the warp start step the run resolved, in the ``config.yaml`` of its checkpoints, which the export reads.

Usage: ``automodel <config.yaml>`` with ``recipe: LafaSFTRecipe``.
"""

from __future__ import annotations

import logging
import math
import os

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.loggers.metric_logger import MetricsSample
from nemo_automodel.components.models.lafa.embed_norm import capture_embedding_row_norms, project_embedding_rows
from nemo_automodel.components.models.lafa.model import LafaForCausalLM
from nemo_automodel.components.models.lafa.settings import LafaStepSettings
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper
from nemo_automodel.components.models.lafa.warper_file import find_starting_warper
from nemo_automodel.components.optim.scheduler import OptimizerParamScheduler
from nemo_automodel.components.training.ema import EMAManager
from nemo_automodel.components.training.rng import ScopedRNG
from nemo_automodel.recipes._typed_config import RecipeConfig
from nemo_automodel.recipes.dllm.lafa_settings import read_step_settings
from nemo_automodel.recipes.dllm.strategy import LafaStrategy
from nemo_automodel.recipes.dllm.train_ft import DiffusionLMSFTRecipe, corruption_sample_seed

# Seeds of the estimation streams are this far from the training stream's, so no two streams draw alike.
_STREAM_SEED_STRIDE = 3 << 40

logger = logging.getLogger(__name__)


class LafaSFTRecipe(DiffusionLMSFTRecipe):
    """Fine-tune a Lafa model (:class:`LafaForCausalLM`) by flow matching, with ``dllm.mode: lafa``."""

    # Built by the first ``load_checkpoint`` call.
    time_warper: LafaTimeWarper | None = None
    # The saved warper the run started from, or None for an empty one.
    starting_warper_file: str | None = None
    # Both set by the first ``load_checkpoint`` call; the EMA stays None when ``ema_decay`` is 0.
    step_settings: LafaStepSettings | None = None
    ema: EMAManager | None = None

    def __init__(self, cfg: ConfigNode | RecipeConfig) -> None:
        """Initialize as :class:`DiffusionLMSFTRecipe` does, refusing ``model.subfolder``.

        NeMo's loader takes ``config.json`` from the subfolder but the weights from the top folder, so a run on a
        released model's ``raw`` would train its EMA weights with the raw time warper and raise nothing.

        Args:
            cfg: The recipe's configuration.

        Raises:
            ValueError: If ``model.subfolder`` is set.
        """
        subfolder = cfg.get("model.subfolder", None)
        if subfolder is not None:
            raise ValueError(
                f"Lafa does not train from model.subfolder ({subfolder!r}): the weights would be read from the top "
                "folder. Download the repository and set model.pretrained_model_name_or_path to its local "
                f"{subfolder!r} folder."
            )
        super().__init__(cfg)

    def setup(self) -> None:
        """Build every component as :class:`DiffusionLMSFTRecipe` does, then capture the embedding's row norms.

        With ``embed_norm_project`` the embedding's row norms are captured here, after the checkpoint has loaded: a
        model that holds norms keeps them, and one that holds none (a converted autoregressive model) takes them from
        its loaded weights, before the first step.
        """
        super().setup()
        # A loaded time warper moves the start to step 0 without the YAML saying so. The checkpoints save this config,
        # and the export records what it says.
        self.cfg.set_by_dotted("dllm.time_warp_start_step", self.dllm_strategy.time_warp_start_step)
        self.flow_seed = int(self.cfg.get("seed", 42))
        if self.step_settings.embed_norm_project:
            capture_embedding_row_norms(self.model_parts[0])
        if self.ema is not None and self.step_settings.ema_start_step > self.step_scheduler.max_steps:
            logger.warning(
                "dllm.ema_start_step is %d but the run ends at step %d, so the EMA never updates: the checkpoints' "
                "ema/ will hold the weights the average started from, without this run's training.",
                self.step_settings.ema_start_step,
                self.step_scheduler.max_steps,
            )

    def _create_strategy(self) -> LafaStrategy:
        """Return a :class:`LafaStrategy` holding this recipe's time warper, built by the first ``load_checkpoint``.

        Raises:
            ValueError: If ``dllm.mode`` is not ``lafa``.
        """
        if self.dllm_mode != "lafa":
            raise ValueError(f"LafaSFTRecipe trains with dllm.mode lafa, got {self.dllm_mode!r}.")
        return LafaStrategy(time_warper=self.time_warper)

    def load_checkpoint(self, restore_from: str | None = None) -> None:
        """Build the time warper and the EMA, then load the checkpoint, which restores both on resume.

        The parent's ``setup`` calls this twice: once the model is built, which only records ``restore_from``, and
        again after the strategy is set up, which restores. The warper and the EMA are built by the first call alone, so
        the strategy and the checkpoint share them, and the warper starts from its saved file.

        Args:
            restore_from: The checkpoint to restore, as for :meth:`BaseRecipe.load_checkpoint`.

        Raises:
            ValueError: If the model is not a :class:`LafaForCausalLM`.
            FileNotFoundError: If a starting time warper is expected and is not there.
        """
        model = self.model_parts[0]
        if not isinstance(model, LafaForCausalLM):
            raise ValueError(f"LafaSFTRecipe trains a LafaForCausalLM, got {type(model).__name__}.")
        if self.time_warper is None:
            flow = model.flow
            self.time_warper = LafaTimeWarper(
                num_bins=flow.time_warp_num_bins,
                block_size=flow.bd_size,
                per_position=flow.time_warp_per_position,
                device=self.dist_env.device,
            )
            self._load_starting_warper(model)
            self._build_step_state(model)
        super().load_checkpoint(restore_from)

    def _build_step_state(self, model: LafaForCausalLM) -> None:
        """Resolve what happens after each optimizer step, and build the EMA if it is on."""
        dllm_cfg = self.cfg.get("dllm", None)
        settings = read_step_settings({} if dllm_cfg is None else dllm_cfg, model.flow)
        differences = settings.differences(model.flow)
        if differences:
            logger.warning(
                "This run differs from the checkpoint's flow_config (dllm.ema_decay is never taken from it; left out, "
                "there is no EMA):\n  %s",
                "\n  ".join(differences),
            )
        logger.info(
            "Lafa after each optimizer step: embed_norm_project=%r, ema_decay=%r, ema_start_step=%r",
            settings.embed_norm_project,
            settings.ema_decay,
            settings.ema_start_step,
        )
        self.step_settings = settings
        if settings.ema_decay > 0:
            self.ema = EMAManager(model, settings.ema_decay)

    def _load_checkpoint_tracked_state(
        self, ckpt_dir: str
    ) -> tuple[list[nn.Module] | None, list[Optimizer] | None, list[OptimizerParamScheduler] | None]:
        """Load the tracked state, after checking the checkpoint's EMA against this run's.

        The original re-initialises the EMA from the resumed weights when its file is missing; that would silently
        restart the average, so this raises instead. With the EMA off, a saved one is not loaded, with a warning.

        Args:
            ckpt_dir: The checkpoint directory to restore.

        Returns:
            What :meth:`BaseRecipe._load_checkpoint_tracked_state` returns.

        Raises:
            RuntimeError: If the EMA is on and ``ckpt_dir`` has no ``ema`` directory.
        """
        has_ema = os.path.isdir(os.path.join(ckpt_dir, "ema"))
        if self.ema is not None and not has_ema:
            raise RuntimeError(
                f"dllm.ema_decay is {self.ema.decay} but the checkpoint {ckpt_dir} has no ema/ directory, so the "
                "average cannot continue. Resume from a checkpoint of a run that kept the EMA, or set "
                "dllm.ema_decay to 0."
            )
        if self.ema is None and has_ema:
            logger.warning(
                "The EMA is off but the checkpoint %s has an ema/ directory: the saved average is not loaded, and the "
                "checkpoints of this run will not have one.",
                ckpt_dir,
            )
        return super()._load_checkpoint_tracked_state(ckpt_dir)

    def _load_starting_warper(self, model: LafaForCausalLM) -> None:
        """Load the saved warper the run starts from, if its starting model or the ``dllm`` section has one."""
        path = find_starting_warper(
            self.cfg.get("model.pretrained_model_name_or_path", None),
            init_path=self.cfg.get("dllm.time_warp_init_path", None),
            exported=bool(model.config.provenance),
            revision=self.cfg.get("model.revision", None),
            cache_dir=self.cfg.get("model.cache_dir", None),
        )
        if path is None:
            logger.info("The Lafa time warper starts empty: the starting model has no time_warper.pt.")
            return
        self.time_warper.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.starting_warper_file = path
        logger.info("The Lafa time warper starts from %s.", path)

    def sample_generators(
        self, input_ids: torch.Tensor, *, microbatch_idx: int, stream: int = 0
    ) -> list[torch.Generator]:
        """Return one seeded generator per row of a micro-batch, for the strategy's random draws.

        A row's seed is a function of the step, the row's place in the global batch and ``stream``, as for
        :meth:`DiffusionLMSFTRecipe._apply_corruption`; data-parallel peers that share a shard share the seeds.

        Args:
            input_ids: Token ids, Long Tensor of shape [batch, sequence]; the generators are on its device.
            microbatch_idx: Index of the micro-batch in the step.
            stream: Which independent stream of draws: 0 for the training forward, 1 and up for the time warper's
                estimation forwards.

        Returns:
            ``batch`` generators.
        """
        if torch.distributed.is_initialized():
            dp_rank, dp_size = self._get_dp_rank(), self._get_dp_group_size()
        else:
            dp_rank, dp_size = 0, 1
        batch_size = int(input_ids.size(0))
        return [
            torch.Generator(device=input_ids.device).manual_seed(
                corruption_sample_seed(
                    self.flow_seed + stream * _STREAM_SEED_STRIDE,
                    int(self.step_scheduler.step),
                    dp_rank,
                    dp_size,
                    batch_size,
                    int(self.step_scheduler.grad_acc_steps),
                    microbatch_idx,
                    row,
                )
            )
            for row in range(batch_size)
        ]

    def _finish_optimizer_step(self) -> None:
        """After the optimizer step: project the embedding, then update the EMA.

        The projection comes first, so the average sees the projected weights, as in the original's callback order.
        Both act on the sharded parameters the optimizer updates: the time warper's estimation forwards reshard the
        model themselves (:func:`~nemo_automodel.components.models.lafa.warper_fit.update_time_warper`).
        """
        model = self.model_parts[0]
        if self.step_settings.embed_norm_project:
            project_embedding_rows(model)
        # The step counter has not advanced yet: this is the step with index ``step``, so ``step + 1`` are done.
        if self.ema is not None and int(self.step_scheduler.step) + 1 >= self.step_settings.ema_start_step:
            self.ema.update(model)

    def _run_train_optim_step(self, batches: list[dict], max_grad_norm: float | None = None) -> MetricsSample:
        """Run one optimizer step as :class:`DiffusionLMSFTRecipe` does, and add Lafa's loss components to its metrics.

        Each micro-batch's component is divided by the step's token count already, so its sum over the micro-batches
        and the data-parallel ranks is the step's value, as for ``dllm_loss``. The strategy sums over the
        micro-batches; this reduces over the ranks.

        Args:
            batches: The step's micro-batches.
            max_grad_norm: The gradient-clipping norm, or None.

        Returns:
            The step's metrics.
        """
        sample = super()._run_train_optim_step(batches, max_grad_norm)
        strategy = self.dllm_strategy
        if not isinstance(strategy, LafaStrategy):
            raise ValueError(f"LafaSFTRecipe trains with dllm.mode lafa, got {self.dllm_mode!r}.")
        self._finish_optimizer_step()
        sums = strategy.take_loss_sums()
        components = {name: value for name, value in sums._asdict().items() if value is not None}
        totals = self._dp_allreduce(torch.stack(list(components.values())), include_cp=True).tolist()
        sample.metrics.update(zip(components, totals, strict=True))
        return sample

    @torch.no_grad()
    def _run_validation_epoch(self, val_dataloader: DataLoader) -> MetricsSample:
        """Run one validation pass, dividing each of Lafa's losses by its own token count over the whole set.

        The parent weights each batch's total loss by its flow tokens, which drops the AR loss of a batch whose answers
        fill no block. Here each loss is summed over the batches and data-parallel ranks first. A loss without tokens
        is left out of ``val_loss``, with a warning; with nothing left it is NaN, which never becomes ``LOWEST_VAL``.

        Args:
            val_dataloader: Micro-batch dicts whose ``input_ids`` and ``loss_mask`` are Tensors of shape
                [batch, sequence].

        Returns:
            The step's validation metrics; ``num_label_tokens`` is the flow-token count.
        """
        strategy = self.dllm_strategy
        if not isinstance(strategy, LafaStrategy):
            raise ValueError(f"LafaSFTRecipe trains with dllm.mode lafa, got {self.dllm_mode!r}.")
        device = self.dist_env.device
        # flow cross-entropy, AR and denoising sums, then flow and AR token counts
        totals = torch.zeros(5, dtype=torch.float64, device=device)
        with ScopedRNG(seed=1, ranked=True):
            for model in self.model_parts:
                model.eval()
            for batch in val_dataloader:
                num_flow_tokens, num_ar_tokens = strategy.pre_step(self, [batch])
                # Divided by 1, so the losses come back as sums over the tokens.
                strategy.forward_backward(
                    self,
                    0,
                    batch,
                    loss_buffer=[],
                    num_diffusion_tokens=1,
                    num_ar_tokens=1,
                    num_batches=1,
                    is_train=False,
                )
                sums = strategy.take_loss_sums()
                for index, value in enumerate(sums):
                    if value is not None:
                        totals[index] += value.to(device)
                totals[3] += num_flow_tokens
                totals[4] += num_ar_tokens
        self._dllm_loss_buffer.clear()
        flow_ce, ar, mse, flow_tokens, ar_tokens = self._dp_allreduce(totals, include_cp=True).tolist()

        loss_fn = self.dllm_loss_fn
        terms = []
        if flow_tokens:
            flow_ce_weight = loss_fn.flow_ce_weight if loss_fn.flow_ce_enable else 0.0
            terms.append((flow_ce_weight * flow_ce + loss_fn.denoise_mse_weight * mse) / flow_tokens)
        if loss_fn.ar_loss and ar_tokens:
            terms.append(loss_fn.ar_loss_weight * ar / ar_tokens)
        if not terms:
            logger.warning("The validation set has nothing to score, so val_loss is NaN.")
        elif not flow_tokens:
            logger.warning(
                "The validation set has no complete block of answer tokens, so val_loss is the AR loss alone."
            )
        return MetricsSample(
            step=self.step_scheduler.step,
            epoch=self.step_scheduler.epoch,
            metrics={
                "val_loss": sum(terms) if terms else math.nan,
                "lr": self.optimizer[0].param_groups[0]["lr"],
                "num_label_tokens": int(flow_tokens),
                "mem": torch.cuda.max_memory_allocated() / 1024**3,
            },
        )


def main(config_path: str | None = None) -> None:
    """Train from the command line. ``automodel <config.yaml>`` runs this file when it starts several processes.

    Args:
        config_path: The YAML to use when the command line names none; defaults to the fine-tune example.
    """
    cfg = parse_args_and_load_config(config_path or "examples/dllm_sft/lafa_0.5b_finetune.yaml")
    recipe = LafaSFTRecipe(cfg)
    recipe.setup()
    recipe.run_train_validation_loop()


if __name__ == "__main__":
    main()
