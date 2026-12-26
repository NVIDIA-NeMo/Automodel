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

# Track 3 protocol, MIT, Copyright (c) 2024 Keller Jordan.
# https://github.com/KellerJordan/modded-nanogpt/tree/5b957bb4bc594be249c50a70e350e659b32075fb
# records/track_3_optimization/results/{20260430_adamh,20260430_muonh}/*.txt and
# {a63a68d1-24aa-4a22-af9a-224e43209ea4,1bd8db7a-f3a3-4195-856d-cab7e0816443}.txt.
# See examples/llm_pretrain/track3 for the source manifest and MIT notice.

"""Native AutoModel pretraining recipe for the modded-nanogpt Track 3 optimizer comparison.

The pinned submission scripts under examples/llm_pretrain/track3's source manifest define the
summed-gradient objective and evaluation cadence.
"""

import hashlib
import json
import logging
import time
from collections.abc import Iterable
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.components.loggers.metric_logger import MetricsSample
from nemo_automodel.components.models.track3.optimizer import Track3OptimizerConfig
from nemo_automodel.components.training.batch import move_batch_to_device
from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction


def _sum_bucket(group: dist.ProcessGroup, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
    """Return the all-rank sum of the original-dtype gradient bucket.

    Args:
        group: DDP process group whose ranks hold replicated parameters.
        bucket: DDP bucket; its buffer is a flat 1-D tensor of gradients in their dtype on this rank's device.

    Returns:
        A future of the same flat tensor, summed (not averaged) over ``group`` in place.
    """
    work = dist.all_reduce(bucket.buffer(), op=dist.ReduceOp.SUM, group=group, async_op=True)
    return work.get_future().then(lambda future: future.value()[0])


class Track3Recipe(TrainFinetuneRecipeForNextTokenPrediction):
    """Train the submitted model using the native AutoModel step, evaluation and metric loops."""

    @property
    def ddp(self) -> DistributedDataParallel:
        """DDP wrapper used by the native AutoModel optimizer and checkpoint flows."""
        model = self.model_parts[0]
        if not isinstance(model, DistributedDataParallel):
            raise ValueError("Track 3 requires multi-rank DDP")
        return model

    def setup(self) -> None:
        """Build native DDP training and select the paper's gradient and precision policies."""
        super().setup()
        self.track3_optimizer = self.cfg.optimizer
        if not isinstance(self.track3_optimizer, Track3OptimizerConfig):
            raise TypeError("Track 3 requires Track3OptimizerConfig")
        if self.cfg.lr_scheduler is not None:
            raise ValueError("Track 3 owns its per-group warmup and cooldown")
        if self.step_scheduler.max_steps > self.track3_optimizer.schedule_steps:
            raise ValueError("max_steps exceeds the Track 3 submission duration")
        if len(self.optimizer) != 2:
            raise RuntimeError("Expected both auxiliary AdamW and hidden matrix optimizers after native setup")
        self.max_grad_norm = None
        if self.dist_env.is_main:
            digest = hashlib.sha256()
            for param in self.ddp.module.parameters():
                digest.update(param.detach().float().contiguous().cpu().numpy().tobytes())
            parameter_names = {id(param): name for name, param in self.ddp.module.named_parameters()}
            groups = [
                {
                    "optimizer": type(opt).__name__,
                    "parameters": [parameter_names[id(param)] for param in group["params"]],
                    **{
                        key: group[key]
                        for key in ("initial_lr", "weight_decay", "betas", "eps", "mu", "adjust_lr", "nesterov")
                        if key in group
                    },
                }
                for opt in self.optimizer
                for group in opt.param_groups
            ]
            receipt = {
                "optimizer_groups": groups,
                "init_sha256": digest.hexdigest(),
                "seed": self.cfg.seed,
                "arm": self.track3_optimizer.arm,
                "dp_ranks": dist.get_process_group_ranks(self.ddp.process_group),
                "parameter_dtypes": {n: str(p.dtype) for n, p in self.ddp.module.named_parameters()},
            }
            path = Path(self.checkpointer.config.checkpoint_dir) / "initialization.json"
            path.write_text(json.dumps(receipt, indent=2) + "\n")
            logging.info("Track 3 init_sha256=%s", receipt["init_sha256"])
        self.ddp.register_comm_hook(self.ddp.process_group, _sum_bucket)
        self.ddp.module.compile(dynamic=False)
        self.training_seconds = 0.0
        logging.info(
            "Track 3 arm=%s DDP ranks=%s gradient_reduction=SUM gradient_clipping=disabled",
            self.track3_optimizer.arm,
            dist.get_process_group_ranks(self.ddp.process_group),
        )

    def run_train_validation_loop(self) -> None:
        """Evaluate the initial parameters and enter the native AutoModel training loop."""
        self._run_validation_loaders(step=0)
        self.training_start = time.perf_counter()
        super().run_train_validation_loop()

    def _run_validation_loaders(self, *, step: int | None = None) -> dict[str, float]:
        """Log validation by completed update count and exclude validation from training time."""
        completed = self.step_scheduler.step + 1 if step is None else step
        if completed:
            torch.cuda.synchronize()
            self.training_seconds += time.perf_counter() - self.training_start
        result = super()._run_validation_loaders(step=completed)
        if self.dist_env.is_main:
            for metric_logger in self.metric_logger_valid.values():
                metric_logger.flush()
        dist.barrier(group=self.ddp.process_group)
        self.training_start = time.perf_counter()
        return result

    def _run_validation_epoch(self, val_dataloader: Iterable[dict[str, torch.Tensor]]) -> MetricsSample:
        sample = super()._run_validation_epoch(val_dataloader)
        sample.metrics["training_seconds"] = self.training_seconds
        return sample

    def _run_train_optim_step(
        self, batches: list[dict[str, torch.Tensor]], max_grad_norm: float | None = None
    ) -> MetricsSample:
        """Select the submitted group rates and validation cadence, then take one native update."""
        step = self.step_scheduler.step
        config = self.track3_optimizer
        config.set_learning_rates(self.optimizer, step)
        completed = step + 1
        self.step_scheduler.val_every_steps = (
            25 if config.arm == "muonw" and completed >= 0.9 * config.schedule_steps else 125
        )
        if self.step_scheduler.is_last_step:
            self.step_scheduler.val_every_steps = 1
        sample = super()._run_train_optim_step(batches, max_grad_norm)
        sample.metrics["updates_completed"] = completed
        sample.metrics["matrix_lr"] = self.optimizer[1].param_groups[0]["lr"]
        sample.metrics["training_seconds"] = self.training_seconds + time.perf_counter() - self.training_start
        return sample

    def _forward_backward_step(
        self,
        idx: int,
        batch: dict[str, torch.Tensor],
        *,
        loss_buffer: list[torch.Tensor],
        num_label_tokens: int | None,
        num_batches: int,
        is_train: bool = True,
        num_loops: int | None = None,
    ) -> None:
        """Backpropagate summed token CE and report mean token CE over the native global batch.

        Args:
            idx: Index of this microbatch in the step.
            batch: ``input_ids`` int32 and ``labels`` int64, each ``[batch, seq]``, moved to this rank's device.
            loss_buffer: Receives an FP32 scalar on this rank's device per microbatch.
            num_label_tokens: Global label-token count that divides the summed loss, or None to keep the sum.
            num_batches: Number of microbatches in the step; DDP reduces gradients on the last one.
            is_train: Run backward when True.
            num_loops: Unused; part of the parent signature.
        """
        batch = move_batch_to_device(batch, self.dist_env.device)
        sync = self.ddp.no_sync() if is_train and idx + 1 < num_batches else nullcontext()
        with sync:
            loss = self.ddp(input_ids=batch["input_ids"], labels=batch["labels"])
            if is_train:
                loss.backward()
        # Validation accumulates sums and divides once by the global token count.
        loss_buffer.append(loss.detach() / num_label_tokens if num_label_tokens is not None else loss.detach())


def main(config_path: str | Path | None = None) -> None:
    """Launch the recipe through AutoModel's config parser."""
    recipe = Track3Recipe(parse_args_and_load_config(str(config_path) if config_path else None))
    recipe.setup()
    recipe.run_train_validation_loop()


if __name__ == "__main__":
    main()
