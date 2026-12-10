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

"""Multi-LoRA recipe: train several LoRA adapters on one frozen base model in one run.

The YAML lists the adapters, each with its own rank, alpha, learning rate and dataset. Every
step, every rank's batch holds the same number of sequences of every adapter. One forward and
one backward serve all adapters, and each adapter then takes its own optimizer step.

The adapters do not influence each other. An adapter's loss is the mean over its own supervised
tokens, the step loss is the sum of the adapters' losses, every adapter has its own optimizer and
learning-rate schedule, and gradients are clipped per adapter. Each adapter is saved as a
standard PEFT adapter that the single-LoRA path loads.
"""

from __future__ import annotations

import logging
import os
import pathlib
from contextlib import nullcontext

import torch
from torch import nn

from nemo_automodel.components._peft.multi_lora import AdapterSlots, MultiLoRAConfig
from nemo_automodel.components._peft.multi_lora_state import SlotRouting
from nemo_automodel.components.checkpoint.checkpointing import save_config, save_losses
from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.distributed.utils import get_sync_ctx
from nemo_automodel.components.loggers.metric_logger import MetricsSample
from nemo_automodel.components.loss.linear_ce_base import LinearCrossEntropy
from nemo_automodel.components.loss.utils import (
    _count_label_tokens,
    _get_loss_ignore_index,
    calculate_loss,
    prepare_lm_weight,
)
from nemo_automodel.components.moe.layers import Gate
from nemo_automodel.components.training.batch import move_batch_to_device
from nemo_automodel.components.training.model_output_utils import get_final_hidden_states
from nemo_automodel.components.training.utils import (
    count_tail_padding,
    prepare_after_first_microbatch,
    prepare_for_final_backward,
    prepare_for_grad_accumulation,
    scale_grads_and_clip_grad_norm,
)
from nemo_automodel.components.utils.model_utils import filter_forward_kwargs
from nemo_automodel.recipes._typed_config import RecipeConfig
from nemo_automodel.recipes.llm._multi_lora_config import ADAPTER_ROWS_KEY, AdapterConfig, MultiLoRAConfigView
from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction
from nemo_automodel.shared.peft_config import PeftConfig

logger = logging.getLogger(__name__)


def adapter_token_counts(batches: list[dict[str, torch.Tensor]], num_adapters: int, ignore_index: int) -> torch.Tensor:
    """Count this rank's supervised tokens of every adapter in one optimizer step.

    Args:
        batches: Microbatches of the step. ``labels`` has shape [rows, sequence] with the rows
            ordered by adapter; ``adapter_rows`` of shape [num_adapters] gives the rows of each.
        num_adapters: Number of adapters of the run.
        ignore_index: Label value that is not supervised.

    Returns:
        Integer tensor of shape [num_adapters + 1]: the supervised tokens of every adapter, then
        the number of tokens of the step without tail padding.
    """
    counts = torch.zeros(num_adapters + 1, dtype=torch.long)
    for batch in batches:
        labels = batch["labels"]
        start = 0
        for slot, rows in enumerate(batch[ADAPTER_ROWS_KEY].tolist()):
            counts[slot] += _count_label_tokens(labels[start : start + rows], ignore_index)
            start += rows
        counts[num_adapters] += labels.numel() - count_tail_padding(labels)
    return counts


class MultiLoRARecipeForNextTokenPrediction(TrainFinetuneRecipeForNextTokenPrediction):
    """Train the adapters of the YAML ``adapters`` list together on one frozen base model.

    Adapter ``i`` of the list trains in slot ``i`` of the multi-LoRA model; the number of slots and
    their allocated rank follow from the list. The ``peft`` section selects the adapted modules
    (``target_modules``, ``exclude_modules``, ``match_all_linear``) and ``lora_A_init``.
    """

    def __init__(self, cfg: ConfigNode | RecipeConfig) -> None:
        """Wrap the configuration.

        Args:
            cfg: Configuration of the run, raw or already wrapped.
        """
        if not isinstance(cfg, MultiLoRAConfigView):
            cfg = MultiLoRAConfigView(cfg._raw if isinstance(cfg, RecipeConfig) else cfg)
        super().__init__(cfg)

    def _build_peft_config(self) -> MultiLoRAConfig:
        """Build the multi-LoRA config: one slot per adapter, allocated with the largest rank."""
        adapters: list[AdapterConfig] = self.cfg.adapters
        selectors = self.cfg.get("peft", None)
        selectors = {} if selectors is None else selectors.to_dict()
        unknown = sorted(set(selectors) - {"target_modules", "exclude_modules", "match_all_linear", "lora_A_init"})
        if unknown:
            raise ValueError(
                f"The multi-LoRA `peft` section selects the adapted modules only; remove {unknown}. "
                "Rank and alpha are set per adapter in `adapters`."
            )
        return MultiLoRAConfig(**selectors, num_slots=len(adapters), max_rank=max(adapter.rank for adapter in adapters))

    def _reject_unsupported_settings(self) -> None:
        """Fail before any model is built on settings the recipe does not support.

        Raises:
            NotImplementedError: For tensor, pipeline or context parallelism, packed sequences,
                quantization-aware training, a domain mixture, NEFTune or a resume.
        """
        for axis in ("tp_size", "pp_size", "cp_size"):
            if self.cfg.get(f"distributed.{axis}", 1) not in (None, 1):
                raise NotImplementedError(f"Multi-LoRA does not support distributed.{axis} > 1.")
        if self.cfg.get("packed_sequence.packed_sequence_size", 0) > 0:
            raise NotImplementedError("Multi-LoRA does not support packed sequences; remove packed_sequence.")
        for section in ("qat", "domain_mixture", "neftune"):
            if self.cfg.get(section, None) is not None:
                raise NotImplementedError(f"Multi-LoRA does not support the `{section}` section.")
        if self.cfg.get("checkpoint.restore_from", None) is not None:
            raise NotImplementedError(
                "Multi-LoRA cannot resume a joint run: checkpoint.restore_from is not supported. The adapters of "
                "a checkpoint are standard PEFT adapters and load one at a time with the single-LoRA recipe."
            )
        if self.cfg.get("peft", None) is None:
            raise ValueError("The multi-LoRA recipe needs a `peft` section that selects the adapted modules.")

    def setup(self) -> None:
        """Build the run, claim one slot per adapter and give every adapter its own optimizer."""
        self._reject_unsupported_settings()
        adapters: list[AdapterConfig] = self.cfg.adapters
        super().setup()

        model = self.model_parts[0]
        # The router's load-balancing loss depends on the routing statistics of the whole batch,
        # so it would let one adapter's data change another adapter's gradient.
        for module in model.modules():
            if isinstance(module, Gate) and module.aux_loss_coeff > 0:
                logger.warning("Multi-LoRA disables the router auxiliary loss of %s.", type(module).__name__)
                module.aux_loss_coeff = 0.0

        self.adapter_slots = AdapterSlots(model)
        seed = self.cfg.get("seed", 42)
        for slot, adapter in enumerate(adapters):
            self.adapter_slots.init_slot(
                slot, rank=adapter.rank, alpha=adapter.alpha, seed=seed + slot if adapter.seed is None else adapter.seed
            )
        self._slot_parameters = [
            nn.ParameterList(self.adapter_slots.slot_parameters(slot)) for slot in range(len(adapters))
        ]
        # One optimizer and one schedule per adapter replace those the base recipe built over
        # all trainable parameters.
        self.untrack_state("optimizer", "lr_scheduler")
        self.optimizer = self._build_adapter_optimizers()
        self.lr_scheduler = (
            self.cfg.lr_scheduler.build(self.optimizer, self.step_scheduler)
            if self.cfg.lr_scheduler is not None
            else None
        )

    def _build_adapter_optimizers(self) -> list[torch.optim.Optimizer]:
        """Build one optimizer per adapter over that adapter's slot parameters.

        Returns:
            Optimizers in slot order, built from the ``optimizer`` section with the adapter's
            own learning rate and, when the adapter sets one, its own weight decay.
        """
        return [
            self.cfg.optimizer.build_from_param_groups(
                [
                    {"params": list(parameters), "lr": adapter.lr}
                    | ({} if adapter.weight_decay is None else {"weight_decay": adapter.weight_decay})
                ],
                device_mesh=self.device_mesh,
            )
            for adapter, parameters in zip(self.cfg.adapters, self._slot_parameters)
        ]

    def load_checkpoint(self, restore_from: str | None = None) -> None:
        """Start from freshly initialized adapters; a joint run cannot be resumed.

        Args:
            restore_from: Unused; :meth:`setup` rejects ``checkpoint.restore_from``. Checkpoints
                already in the checkpoint directory are not picked up.
        """

    def _forward_backward_step(
        self,
        idx: int,
        batch: dict[str, torch.Tensor],
        *,
        loss_buffer: list[torch.Tensor],
        num_label_tokens: list[int] | None,
        num_batches: int,
        is_train: bool = True,
        num_loops: int | None = None,
    ) -> None:
        """Run one merged batch through the model and accumulate every adapter's loss and gradient.

        Args:
            idx: Microbatch index in the accumulation window.
            batch: Merged batch. ``input_ids`` and ``labels`` have shape [rows, sequence] with the
                rows ordered by adapter; ``adapter_rows`` of shape [num_adapters] gives the rows
                of each adapter. The mapping is not modified.
            loss_buffer: List receiving the detached losses of this batch, one tensor of shape
                [num_adapters].
            num_label_tokens: Supervised tokens of every adapter over all ranks, by which that
                adapter's summed loss is divided; ``None`` leaves the losses summed (validation).
            num_batches: Number of microbatches in the accumulation window.
            is_train: Whether to backpropagate the sum of the adapters' losses.
            num_loops: Unused; looped language models are not supported.
        """
        batch = dict(batch)
        adapter_rows = batch.pop(ADAPTER_ROWS_KEY).tolist()
        batch = move_batch_to_device(batch, self.dist_env.device)
        labels = batch.pop("labels")
        model = self.model_parts[0]
        # Rows are ordered by adapter, so the tokens of one adapter are one span of the batch.
        routing = SlotRouting(
            slots=tuple(range(len(adapter_rows))),
            token_counts=tuple(rows * labels.shape[1] for rows in adapter_rows),
        )
        sync_ctx = (
            get_sync_ctx(
                model,
                idx == num_batches - 1,
                defer_fsdp_grad_sync=getattr(self.distributed_config, "defer_fsdp_grad_sync", True),
            )
            if is_train
            else nullcontext()
        )
        # The routing also covers the backward: activation checkpointing reruns the forward there.
        with sync_ctx, self.adapter_slots.route(routing):
            batch = filter_forward_kwargs(model, batch)
            loss_kwargs = {}
            lm_weight = None
            if isinstance(self.loss_fn, LinearCrossEntropy):
                out = model(**{**batch, "logits_to_keep": 1, "output_hidden_states": True})
                grad_reduce_group = self._get_dp_group(include_cp=True) if is_train else None
                lm_weight = prepare_lm_weight(self.loss_fn, model, grad_reduce_group=grad_reduce_group)
                loss_kwargs["grad_reduce_group"] = grad_reduce_group
            else:
                out = model(**batch)
            logits = getattr(out, "logits", out)
            hidden_states = get_final_hidden_states(out)
            del out
            losses = []
            start = 0
            for slot, rows in enumerate(adapter_rows):
                if rows == 0:
                    losses.append(torch.zeros((), device=labels.device))
                    continue
                span = slice(start, start + rows)
                start += rows
                losses.append(
                    calculate_loss(
                        self.loss_fn,
                        logits=logits[span],
                        labels=labels[span],
                        model=model,
                        hidden_states=None if hidden_states is None else hidden_states[span],
                        lm_weight=lm_weight,
                        num_label_tokens=None if num_label_tokens is None else max(num_label_tokens[slot], 1),
                        **loss_kwargs,
                    ).float()
                )
            del logits, hidden_states
            adapter_losses = torch.stack(losses)
            loss_buffer.append(adapter_losses.detach().clone())
            if is_train:
                # FSDP2 averages gradients over the data-parallel group; the losses are already
                # divided by the global token counts.
                (adapter_losses.sum() * self._get_dp_group_size(include_cp=True)).backward()

    def _run_train_optim_step(
        self, batches: list[dict[str, torch.Tensor]], max_grad_norm: float | None = None
    ) -> MetricsSample:
        """Run one optimizer step of every adapter.

        Args:
            batches: Merged microbatches of the step (see :meth:`_forward_backward_step`).
            max_grad_norm: Largest gradient norm of one adapter; ``None`` does not clip.

        Returns:
            The step's metrics: the summed loss and, by adapter name, ``loss/<name>``,
            ``grad_norm/<name>``, ``lr/<name>`` and ``num_label_tokens/<name>``.
        """
        adapters: list[AdapterConfig] = self.cfg.adapters
        num_adapters = len(adapters)
        counts = self._dp_allreduce(
            adapter_token_counts(batches, num_adapters, _get_loss_ignore_index(self.loss_fn))
        ).tolist()
        adapter_label_tokens, num_tokens_in_batch = counts[:num_adapters], counts[num_adapters]

        loss_buffer: list[torch.Tensor] = []
        prepare_for_grad_accumulation(self.model_parts, pp_enabled=False)
        for i, batch in enumerate(batches):
            if i == len(batches) - 1:
                prepare_for_final_backward(self.model_parts, pp_enabled=False)
            self._forward_backward_step(
                i, batch, loss_buffer=loss_buffer, num_label_tokens=adapter_label_tokens, num_batches=len(batches)
            )
            if i == 0:
                prepare_after_first_microbatch()

        # A norm over all adapters would make one adapter's update depend on another's data.
        ep_axis_name = "ep" if self.moe_mesh is not None and "ep" in self.moe_mesh.mesh_dim_names else None
        grad_norms = [
            scale_grads_and_clip_grad_norm(
                max_grad_norm,
                [parameters],
                device_mesh=self.device_mesh,
                moe_mesh=self.moe_mesh,
                ep_axis_name=ep_axis_name,
                dp_group_size=self._get_dp_group_size(include_cp=True),
                grad_norm_backend=self.cfg.get("clip_grad_norm.backend", "triton"),
            )
            for parameters in self._slot_parameters
        ]

        for optimizer in self.optimizer:
            optimizer.step()
            optimizer.zero_grad()
        if self.lr_scheduler is not None:
            for scheduler in self.lr_scheduler:
                scheduler.step(1)

        tps, mfu = self._step_throughput(batches, num_tokens_in_batch)
        adapter_losses = self._dp_allreduce(torch.stack(loss_buffer).sum(dim=0), include_cp=True).tolist()
        grad_norms = [float(norm) for norm in grad_norms]
        metrics = {
            "loss": sum(adapter_losses),
            "grad_norm": max(grad_norms),
            "lr": self.optimizer[0].param_groups[0]["lr"],
            "mem": torch.cuda.max_memory_allocated() / 1024**3,
            "tps": tps,
            "tps_per_gpu": tps / max(self.dist_env.world_size, 1),
            "mfu": mfu,
            "num_tokens_per_step": num_tokens_in_batch,
            "num_label_tokens": sum(adapter_label_tokens),
        }
        for slot, adapter in enumerate(adapters):
            metrics[f"loss/{adapter.name}"] = adapter_losses[slot]
            metrics[f"grad_norm/{adapter.name}"] = grad_norms[slot]
            metrics[f"lr/{adapter.name}"] = self.optimizer[slot].param_groups[0]["lr"]
            metrics[f"num_label_tokens/{adapter.name}"] = adapter_label_tokens[slot]
        return MetricsSample(step=self.step_scheduler.step, epoch=self.step_scheduler.epoch, metrics=metrics)

    def log_train_metrics(self, log_data: MetricsSample) -> None:
        """Log the step's metrics, then every adapter's loss by name.

        Args:
            log_data: Metrics of one optimizer step (see :meth:`_run_train_optim_step`).
        """
        super().log_train_metrics(log_data)
        if self.dist_env.is_main:
            logging.info(
                "step {} | adapter loss | {}".format(
                    log_data.step,
                    " | ".join(
                        f"{adapter.name} {log_data.metrics[f'loss/{adapter.name}']:.4f}"
                        for adapter in self.cfg.adapters
                    ),
                )
            )

    def save_checkpoint(
        self,
        epoch: int,
        step: int,
        train_loss: float,
        val_loss: dict[str, float] | None = None,
        best_metric_key: str = "default",
    ) -> None:
        """Save every adapter as a standard PEFT adapter under ``epoch_<e>_step_<s>/<adapter name>/model``.

        Each adapter directory holds ``adapter_model.safetensors`` and ``adapter_config.json`` at
        the adapter's own rank and alpha, as the single-LoRA recipe writes them, and is loaded by
        the single-LoRA path. Optimizer state is not saved.

        Args:
            epoch: The current epoch.
            step: The current step.
            train_loss: The step's summed training loss.
            val_loss: Validation loss of every validated adapter, by adapter name.
            best_metric_key: Unused; no best checkpoint is tracked.
        """
        if not self.checkpointer.config.enabled:
            return
        path = os.path.join(self.checkpointer.config.checkpoint_dir, f"epoch_{epoch}_step_{step}")
        self.checkpointer.lifecycle.reserve(path)
        if self.dist_env.is_main:
            logger.info("Saving checkpoint to %s", path)
            save_losses({"train_loss": train_loss, **(val_loss or {})}, path)
        peft_config = self._build_peft_config()
        for slot, adapter in enumerate(self.cfg.adapters):
            self.checkpointer.save_model(
                self.adapter_slots.single_lora_module(slot),
                os.path.join(path, adapter.name),
                peft_config=PeftConfig(
                    target_modules=peft_config.target_modules,
                    exclude_modules=peft_config.exclude_modules,
                    match_all_linear=peft_config.match_all_linear,
                    dim=adapter.rank,
                    alpha=adapter.alpha,
                    lora_A_init=peft_config.lora_A_init,
                ),
                tokenizer=self.tokenizer,
            )
        save_config(self.cfg.to_yaml_dict(use_orig_values=True), path)
        self.checkpointer.lifecycle.publish(path, best_val_metric=None, metric_key=None)


def main(config_path: str | pathlib.Path | None = None) -> None:
    """Run the multi-LoRA recipe.

    Args:
        config_path: YAML configuration; the default is the Qwen3-30B-A3B example.
    """
    if config_path is None:
        config_path = pathlib.Path(__file__).parents[3] / "examples/llm_finetune/qwen/qwen3_moe_30b_multi_lora.yaml"
    cfg = parse_args_and_load_config(str(config_path))
    trainer = MultiLoRARecipeForNextTokenPrediction(cfg)
    trainer.setup()
    trainer.run_train_validation_loop()


if __name__ == "__main__":
    main()
