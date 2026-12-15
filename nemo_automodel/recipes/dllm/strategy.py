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

"""Model-specific strategies for diffusion LLM (dLLM) training.

Each strategy encapsulates the variation points that differ across dLLM
model families:

1. **Loss function creation** — which loss module to use.
2. **Pre-step processing** — corruption (MDLM) or target-model forwards (DFlash).
3. **Forward-backward** — the per-microbatch forward + loss + backward.
4. **Normalization mode** — loss denominator: supervised tokens or noise tokens.
5. **Extra setup** — loading auxiliary models (e.g. frozen target for DFlash).

To add a new dLLM variant, implement a :class:`DLLMStrategy` subclass and
register it in :data:`DLLM_STRATEGIES`.  No changes to the recipe are required.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, nullcontext
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from nemo_automodel.components._peft.lora import lora_token_gate
from nemo_automodel.components.attention.idlm_mask import (
    create_idlm_block_mask,
    create_idlm_sdpa_mask,
)
from nemo_automodel.components.checkpoint.utils import unwrap_ddp_model
from nemo_automodel.components.datasets.dllm.corruption import (
    corrupt_all_masked,
    corrupt_blockwise,
    corrupt_mix,
    corrupt_uniform,
    corrupt_uniform_random,
)
from nemo_automodel.components.distributed.context_parallel import ContextParallelSharder
from nemo_automodel.components.distributed.utils import get_sync_ctx
from nemo_automodel.components.loss.dllm_loss import (
    BlockDiffusionCrossEntropyLoss,
    DLLMLossOutput,
    HybridDiffusionLLMLoss,
    IDLMLoss,
    MDLMCrossEntropyLoss,
    SCDDLoss,
    UnoDistillLoss,
    scdd_schedule,
)
from nemo_automodel.components.training.model_output_utils import get_final_hidden_states
from nemo_automodel.components.utils.model_utils import filter_forward_kwargs, get_lm_head_module
from nemo_automodel.recipes.dllm.uno_config import (
    UnoAuxHeads,
    UnoAuxTrainingState,
    UnoConfig,
    UnoHeadsAddon,
    parse_uno_config,
)

logger = logging.getLogger(__name__)


def _build_target_layer_ids(num_target_layers: int, num_draft_layers: int) -> list[int]:
    """Evenly-spaced target hidden-layer indices for DFlash feature extraction."""
    if num_draft_layers == 1:
        return [int(num_target_layers // 2)]
    start, end = 1, int(num_target_layers) - 3
    span = end - start
    return [int(round(start + (i * span) / (num_draft_layers - 1))) for i in range(num_draft_layers)]


class DLLMStrategy(ABC):
    """Abstract base for dLLM model strategies."""

    @property
    def normalization_mode(self) -> str:
        """Token count used as the loss denominator: ``"supervised"`` or ``"noise"``.

        * ``"supervised"`` — total ``loss_mask == 1`` positions (default).
        * ``"noise"`` — actually-corrupted positions (``noise_mask == True``).
        """
        return "supervised"

    @property
    def loss_log_key(self) -> str:
        """Metric key used for dLLM loss in MetricsSample and console log lines."""
        return "dllm_loss"

    @abstractmethod
    def create_loss_fn(self, dllm_cfg: dict) -> nn.Module:
        """Return the loss module for this model type."""

    def setup_extra(self, recipe) -> None:
        """Hook called at the end of :meth:`DiffusionLMSFTRecipe.setup`.

        Strategies that need auxiliary models (e.g. a frozen target LM) or
        that resolve ``recipe.mask_token_id`` should do so here.
        """

    def on_step_begin(self, recipe) -> None:
        """Hook called at the start of each training optimizer step before :meth:`pre_step`."""

    def extra_model_parts(self) -> list[nn.Module]:
        """Return auxiliary trainable modules owned by this strategy for clipping and mode toggling."""
        return []

    def sync_extra_gradients(self, recipe) -> None:
        """Synchronize gradients on strategy-owned auxiliary modules before gradient clipping."""

    def step_extra_optimizers(self) -> None:
        """Step and zero optimizers/schedulers owned by strategy auxiliary modules."""

    def collect_step_metrics(self, recipe) -> dict[str, float]:
        """Reduce and return strategy-specific per-step metrics, clearing internal accumulators."""
        return {}

    def clear_step_metrics(self) -> None:
        """Clear any buffered per-step diagnostics (e.g. after a validation epoch)."""

    def pre_step(self, recipe, batches) -> tuple[int, int]:
        """Pre-process all microbatches before the forward-backward loop.

        Called once per training step (and once per val batch) with the full
        list of microbatch dicts.  May mutate batch dicts in-place to stash
        pre-computed tensors for :meth:`forward_backward`.

        Returns:
            ``(num_noise_tokens, num_supervised_tokens)`` — raw (un-allreduced)
            token counts used for loss normalisation and metrics.
        """
        num_noise = 0
        num_supervised = 0
        for microbatch_idx, batch in enumerate(batches):
            noisy_input_ids, noise_mask, p_mask = recipe._apply_corruption(
                batch["input_ids"], batch["loss_mask"], microbatch_idx=microbatch_idx
            )
            batch["_noisy_input_ids"] = noisy_input_ids
            batch["_noise_mask"] = noise_mask
            batch["_p_mask"] = p_mask
            batch["_clean_input_ids"] = batch["input_ids"].clone()
            num_noise += int(noise_mask.sum().item())
            num_supervised += int(batch["loss_mask"].sum().item())
        return num_noise, num_supervised

    def forward_backward(
        self,
        recipe,
        idx: int,
        batch: dict,
        *,
        loss_buffer: list,
        num_diffusion_tokens: int,
        num_ar_tokens: int | None = None,
        num_batches: int,
        is_train: bool = True,
    ) -> None:
        """Run one microbatch forward + loss + (optionally) backward.

        Default implementation delegates to the recipe's existing MDLM
        ``_forward_backward_step`` so that the MDLM code path is unchanged.
        """
        recipe._forward_backward_step(
            idx,
            batch,
            loss_buffer=loss_buffer,
            num_diffusion_tokens=num_diffusion_tokens,
            num_ar_tokens=num_ar_tokens,
            num_batches=num_batches,
            is_train=is_train,
        )

    @abstractmethod
    def apply_corruption(
        self,
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
        mask_token_id: int,
        *,
        eps: float,
        block_size: int | None,
        half_life_ratio: float | None,
        generator: torch.Generator | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(noisy_input_ids, noise_mask, p_mask)``.

        ``generator`` (optional): a step-seeded ``torch.Generator`` for the
        corruption draws so noise reproduces on resume. Strategies that draw from
        the global RNG may ignore it; ``block_diffusion`` threads it through.
        """

    @abstractmethod
    def prepare_batch(
        self,
        batch: Dict[str, torch.Tensor],
        noisy_input_ids: torch.Tensor,
        noise_mask: torch.Tensor,
        clean_input_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Mutate *batch* in-place for the model's forward pass and return it."""


class MDLMStrategy(DLLMStrategy):
    """Strategy for MDLM / LLaDA-style models.

    - Loss: :class:`MDLMCrossEntropyLoss`
    - Corruption: uniform masking (``corrupt_uniform``)
    - Batch: model receives noisy (corrupted) tokens as ``input_ids``
    """

    def create_loss_fn(self, dllm_cfg: dict) -> nn.Module:
        return MDLMCrossEntropyLoss()

    def apply_corruption(
        self, input_ids, loss_mask, mask_token_id, *, eps, block_size, half_life_ratio, generator=None
    ):
        return corrupt_uniform(input_ids, loss_mask, mask_token_id, eps=eps, generator=generator)

    def prepare_batch(self, batch, noisy_input_ids, noise_mask, clean_input_ids):
        batch["input_ids"] = noisy_input_ids
        batch.pop("attention_mask", None)  # MDLM models are bidirectional
        return batch


class SCDDStrategy(DLLMStrategy):
    """Strategy for SCDD (Self-Correcting Discrete Diffusion).

    Paper: https://openreview.net/forum?id=zQKlzKB6I9

    SCDD generalises MDLM by adding a uniform-transition channel to the
    absorbing forward process, so the denoiser is trained on contexts that
    contain wrong-but-plausible tokens and learns to overwrite them. That
    self-correction is what lets it decode many tokens per step without the
    quality collapse a pure absorbing model shows under parallel decoding.

    - Loss: :class:`SCDDLoss` — the discrete-time NELBO with a denoising term at
      ``[MASK]`` positions and a correction term everywhere else.
    - Corruption: :func:`corrupt_mix` driven by :func:`scdd_schedule` at a
      diffusion time drawn on the ``1/T`` grid.
    - Normalization: ``"supervised"`` — the ELBO is supported on every
      supervised position, not only the corrupted ones.
    - Batch: like MDLM, the model receives the corrupted tokens as ``input_ids``
      and attends bidirectionally.

    Time conditioning: the SCDD reference backbone takes the noise level as an
    input. Pretrained masked-dLLM checkpoints in Automodel (LLaDA and friends)
    are time-free — they read the corruption level off the number of visible
    ``[MASK]`` tokens — so no time embedding is threaded into the forward pass
    here, matching :class:`MDLMStrategy`. The schedule still enters the
    objective through the ELBO weights.

    Requires ``dllm.vocab_size`` and ``dllm.mask_token_id``: the uniform channel
    samples replacements over the vocabulary minus ``[MASK]``, and the loss
    re-parameterises the model output over that same domain. Context parallelism
    is unsupported — the ELBO scores the corrupted tokens against the clean
    targets, which the recipe keeps unsharded.
    """

    def __init__(self) -> None:
        # vocab_size and the schedule hyperparameters are not part of the
        # apply_corruption ABC signature, so they are captured from the dllm
        # config in create_loss_fn, which the recipe always calls during setup
        # before any corruption runs.
        self._vocab_size: int | None = None
        self._num_timesteps: int = 1000
        self._max_ratio: float = 0.1
        self._gamma_shape: float = 1.0
        self._t_peak: float = 0.5

    def create_loss_fn(self, dllm_cfg: dict) -> nn.Module:
        vocab_size = dllm_cfg.get("vocab_size", None)
        if vocab_size is None:
            raise ValueError(
                "SCDDStrategy requires dllm.vocab_size to be set in the config "
                "(the uniform-transition channel draws replacements over the "
                "vocabulary excluding [MASK] and the clean token)."
            )
        self._vocab_size = int(vocab_size)
        self._num_timesteps = int(dllm_cfg.get("num_timesteps", 1000))
        self._max_ratio = float(dllm_cfg.get("uniform_ratio", 0.1))
        self._gamma_shape = float(dllm_cfg.get("schedule_shape", 1.0))
        self._t_peak = float(dllm_cfg.get("schedule_peak", 0.5))
        # Positions per checkpointed chunk of the loss's vocabulary reduction;
        # ``null`` in YAML disables chunking. This is the memory knob for long
        # sequences on a large vocabulary.
        chunk_size = dllm_cfg.get("chunk_size", 1024)
        # mask_token_id may still be unresolved here (the recipe falls back to
        # the tokenizer); setup_extra below installs the resolved value.
        return SCDDLoss(
            mask_token_id=int(dllm_cfg.get("mask_token_id", 0)),
            num_timesteps=self._num_timesteps,
            max_ratio=self._max_ratio,
            gamma_shape=self._gamma_shape,
            t_peak=self._t_peak,
            chunk_size=None if chunk_size is None else int(chunk_size),
        )

    def setup_extra(self, recipe) -> None:
        if getattr(recipe.distributed_config, "cp_size", 1) > 1:
            raise ValueError("SCDD does not support context parallelism (cp_size must be 1).")
        if recipe.mask_token_id is None:
            raise ValueError("SCDD requires dllm.mask_token_id, or a tokenizer that resolves a mask token.")
        model_config = getattr(recipe.model_parts[0], "config", None)
        vocab_size = getattr(model_config, "vocab_size", None)
        if vocab_size is not None:
            # A wrong id silently corrupts with a real token and trains garbage.
            if not 0 <= int(recipe.mask_token_id) < int(vocab_size):
                raise ValueError(
                    f"dllm.mask_token_id={recipe.mask_token_id} is outside the model vocab (size {vocab_size})."
                )
            # The uniform channel and the ELBO's non-[MASK] domain must both be
            # the model's own output domain, or the objective is inconsistent.
            if int(vocab_size) != self._vocab_size:
                raise ValueError(f"dllm.vocab_size={self._vocab_size} does not match the model vocab ({vocab_size}).")
        # The recipe may only resolve the mask id from the tokenizer, after
        # create_loss_fn has already built the loss module.
        recipe.dllm_loss_fn.mask_token_id = int(recipe.mask_token_id)

    def apply_corruption(
        self, input_ids, loss_mask, mask_token_id, *, eps, block_size, half_life_ratio, generator=None
    ):
        del block_size, half_life_ratio  # SCDD corrupts the whole sequence at one time
        if self._vocab_size is None:
            raise ValueError("SCDDStrategy.create_loss_fn must run before corruption (it captures dllm.vocab_size).")

        batch = input_ids.shape[0]
        # t ~ U(eps, 1) snapped onto the discrete grid {1/T, ..., 1}: SCDD is
        # derived in discrete time, and the ELBO weights compare t against the
        # previous grid point s = t - 1/T.
        u = torch.rand((batch,), device=input_ids.device, generator=generator)
        u = (1.0 - eps) * u + eps
        t = ((u * self._num_timesteps).to(torch.int64).float() + 1.0) / self._num_timesteps
        # Drop the top point t = 1, where the schedule is fully absorbed and rho
        # is degenerate. Clamping to the previous grid point rather than to
        # 1 - 1e-4 keeps both t and s = t - 1/T on the grid.
        t = t.clamp(max=1.0 - 1.0 / self._num_timesteps)

        sched = scdd_schedule(t, max_ratio=self._max_ratio, gamma_shape=self._gamma_shape, t_peak=self._t_peak)
        # A uniform draw that lands back on the clean token leaves the position
        # unchanged, so only the (K-1)/K share of the uniform mass is routed
        # through the "replace with a different token" channel.
        num_states = self._vocab_size - 1
        uniform_prob = sched.uniform_mass * (num_states - 1) / num_states

        noisy_input_ids, noise_mask = corrupt_mix(
            input_ids,
            loss_mask,
            mask_token_id,
            self._vocab_size,
            mask_prob=sched.absorbed_mass,
            uniform_prob=uniform_prob,
            generator=generator,
        )
        # p_mask carries the diffusion time itself (see SCDDLoss): the mixed
        # kernel's ELBO weights need the full schedule at t, not a single
        # per-position corruption probability.
        p_mask = t[:, None].expand_as(input_ids).float()
        return noisy_input_ids, noise_mask, p_mask

    def prepare_batch(self, batch, noisy_input_ids, noise_mask, clean_input_ids):
        batch["input_ids"] = noisy_input_ids
        batch.pop("attention_mask", None)  # SCDD models are bidirectional
        return batch


class HybridStrategy(DLLMStrategy):
    """Strategy for hybrid diffusion + AR models (e.g., Nemotron-Labs-Diffusion).

    - Loss: :class:`HybridDiffusionLLMLoss` with configurable ``ar_loss_alpha``.
    - Corruption: uniform when ``block_size`` is ``None``, blockwise otherwise.
    - Batch: model receives clean tokens + ``masked_indices`` sidecar; the
      model applies masking internally during its forward pass.
    - Normalization: hybrid models normalize diffusion loss by the corrupted
      (noise) token count, not the full supervised count.
    """

    @property
    def normalization_mode(self) -> str:
        return "noise"

    def create_loss_fn(self, dllm_cfg: dict) -> nn.Module:
        return HybridDiffusionLLMLoss(alpha=float(dllm_cfg.get("ar_loss_alpha", 1.0)))

    def apply_corruption(
        self, input_ids, loss_mask, mask_token_id, *, eps, block_size, half_life_ratio, generator=None
    ):
        if block_size is None:
            return corrupt_uniform(input_ids, loss_mask, mask_token_id, eps=eps, generator=generator)
        return corrupt_blockwise(
            input_ids,
            loss_mask,
            mask_token_id,
            block_size=block_size,
            eps=eps,
            half_life_ratio=half_life_ratio if half_life_ratio is not None else 0.25,
            generator=generator,
        )

    def prepare_batch(self, batch, noisy_input_ids, noise_mask, clean_input_ids):
        batch["input_ids"] = clean_input_ids
        batch["masked_indices"] = noise_mask
        batch.pop("attention_mask", None)
        batch.pop("use_cache", None)
        batch["labels"] = clean_input_ids
        batch["skip_loss"] = True
        return batch


class IDLMStrategy(DLLMStrategy):
    """Strategy for Introspective Diffusion LM (I-DLM) all-masked finetuning.

    Converts an AR causal LM into a diffusion LM (Yu et al., 2026):

    - Corruption: deterministic all-masked over the supervised region
      (:func:`corrupt_all_masked`).
    - Forward: the noisy and clean copies are concatenated into a length-``2L``
      ``[x_t | x_0]`` sequence and run under the block-diffusion attention mask
      (:func:`create_idlm_sdpa_mask` / :func:`create_idlm_block_mask`), so decode
      tokens attend the clean ground-truth prefix and the clean copy stays
      strict-causal.
    - Loss: :class:`IDLMLoss` (Dream-shifted ``CE_noisy + alpha*CE_clean``,
      both supervised on the response).

    The mask is built for ``sdpa``/``eager`` (dense additive) or
    ``flex_attention`` (sparse ``BlockMask``, preferred at scale); FlashAttention-2
    is unsupported (it ignores arbitrary masks), as is context parallelism.
    """

    def __init__(self):
        self.block_size = 1
        self.draft_window = 0

    def create_loss_fn(self, dllm_cfg: dict) -> nn.Module:
        self.block_size = int(dllm_cfg.get("block_length", 1))
        self.draft_window = int(dllm_cfg.get("draft_window", 0))
        return IDLMLoss(
            clean_loss_weight=float(dllm_cfg.get("clean_loss_weight", 0.2)),
            auto_balance=bool(dllm_cfg.get("auto_balance_clean_loss", False)),
        )

    def setup_extra(self, recipe) -> None:
        if getattr(recipe.distributed_config, "cp_size", 1) > 1:
            raise ValueError("I-DLM does not support context parallelism (cp_size must be 1).")
        model_config = getattr(recipe.model_parts[0], "config", None)
        attn_impl = getattr(model_config, "_attn_implementation", None)
        if attn_impl == "flash_attention_2":
            raise ValueError(
                "I-DLM needs the block-diffusion attention mask; set the model's "
                "attn_implementation to 'sdpa' (FlashAttention-2 ignores 4D masks)."
            )
        # A wrong id silently masks with a real token and trains garbage.
        vocab_size = getattr(model_config, "vocab_size", None)
        if recipe.mask_token_id is None:
            raise ValueError("I-DLM requires dllm.mask_token_id to be set explicitly.")
        if vocab_size is not None and not 0 <= int(recipe.mask_token_id) < int(vocab_size):
            raise ValueError(
                f"dllm.mask_token_id={recipe.mask_token_id} is outside the model vocab (size {vocab_size})."
            )

    def apply_corruption(
        self, input_ids, loss_mask, mask_token_id, *, eps, block_size, half_life_ratio, generator=None
    ):
        # `generator` is accepted for interface compatibility but unused: all-masked
        # corruption is deterministic.
        return corrupt_all_masked(input_ids, loss_mask, mask_token_id)

    def prepare_batch(self, batch, noisy_input_ids, noise_mask, clean_input_ids):
        """Required by the abstract interface but unused on the I-DLM path.

        :meth:`forward_backward` is overridden and builds the ``[x_t | x_0]``
        concat itself from the ``pre_step`` sidecars, so the recipe never routes
        an I-DLM batch through here. Kept (and kept correct) only to satisfy
        :class:`DLLMStrategy`; assigning the noisy ids matches what the base
        MDLM path would do if a future edit re-enabled that route.
        """
        batch["input_ids"] = noisy_input_ids
        return batch

    def forward_backward(
        self,
        recipe,
        idx: int,
        batch: dict,
        *,
        loss_buffer: list,
        num_diffusion_tokens: int,
        num_ar_tokens: int | None = None,
        num_batches: int,
        is_train: bool = True,
    ) -> None:
        """I-DLM microbatch: single ``[x_t | x_0]`` forward + two-CE loss."""
        device = recipe.dist_env.device
        batch = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        clean_input_ids = batch.pop("_clean_input_ids")
        noisy_input_ids = batch.pop("_noisy_input_ids")
        noise_mask = batch.pop("_noise_mask")
        batch.pop("_p_mask", None)
        batch.pop("loss_mask", None)
        attn = batch.get("attention_mask")
        if attn is None:
            attn = torch.ones_like(noisy_input_ids)

        model = recipe.model_parts[0]
        sync_ctx = (
            get_sync_ctx(
                model,
                idx == num_batches - 1,
                defer_fsdp_grad_sync=getattr(recipe.distributed_config, "defer_fsdp_grad_sync", True),
            )
            if is_train
            else nullcontext()
        )
        autocast_dtype = getattr(recipe.distributed_config, "autocast_dtype", None)
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=autocast_dtype) if autocast_dtype is not None else nullcontext()
        )
        te_ctx = recipe.te_quantization.maybe_te_autocast() if recipe.te_quantization is not None else nullcontext()
        cp_sharder = ContextParallelSharder(None, recipe.device_mesh, {})
        train_ctx, _ = cp_sharder.shard({})

        L = noisy_input_ids.size(1)
        concat_input_ids = torch.cat([noisy_input_ids, clean_input_ids], dim=1)
        pos = torch.arange(L, device=device)
        concat_position_ids = torch.cat([pos, pos]).unsqueeze(0).expand(concat_input_ids.size(0), -1)
        if getattr(getattr(model, "config", None), "_attn_implementation", None) == "flex_attention":
            block_mask = create_idlm_block_mask(L, self.block_size, attn, device=device, draft_window=self.draft_window)
        else:
            # Build the additive mask in the dtype attention runs in (autocast, else the FSDP2 mixed-precision
            # param dtype): an fp32 mask is not cast for us when ``mp_policy.cast_forward_inputs`` is off.
            mp_policy = getattr(recipe.distributed_config, "mp_policy", None)
            mask_dtype = autocast_dtype or getattr(mp_policy, "param_dtype", None) or torch.float32
            block_mask = create_idlm_sdpa_mask(
                L, self.block_size, attn, device=device, dtype=mask_dtype, draft_window=self.draft_window
            )

        with (
            train_ctx(),
            sync_ctx,
            te_ctx,
            autocast_ctx,
            self._forward_context(model, noisy_input_ids, noise_mask=noise_mask),
        ):
            out = model(
                input_ids=concat_input_ids,
                attention_mask=block_mask,
                position_ids=concat_position_ids,
                use_cache=False,
            )
            logits = out.logits if not torch.is_tensor(out) else out
            loss_result = self._compute_loss(
                recipe, logits, clean_input_ids, noise_mask, attn, seq_len=L, num_diffusion_tokens=num_diffusion_tokens
            )
            microbatch_loss = loss_result.total_loss
            loss_buffer.append(microbatch_loss.detach().clone())
            recipe._dllm_loss_buffer.append(loss_result.dllm_loss)

            if is_train:
                (microbatch_loss * recipe._get_dp_group_size(include_cp=True)).backward()

    def _forward_context(
        self,
        model: nn.Module,
        noisy_input_ids: torch.Tensor,
        *,
        noise_mask: torch.Tensor | None = None,
    ) -> AbstractContextManager:
        """Context entered around the ``[x_t | x_0]`` forward and backward; none for I-DLM.

        Args:
            model: The trained model part.
            noisy_input_ids: Tensor of shape [batch, sequence] holding the ``x_t`` copy.
            noise_mask: Optional bool Tensor of shape [batch, sequence] marking supervised positions.

        Returns:
            A context manager covering both the forward and the backward pass.
        """
        del noise_mask
        return nullcontext()

    def _compute_loss(
        self,
        recipe,
        logits: torch.Tensor,
        clean_input_ids: torch.Tensor,
        noise_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        seq_len: int,
        num_diffusion_tokens: int,
    ) -> DLLMLossOutput:
        """Score the ``[x_t | x_0]`` logits with the configured loss.

        Args:
            recipe: The dLLM recipe owning ``dllm_loss_fn``.
            logits: Tensor of shape [batch, 2 * sequence, vocab] ordered ``[x_t | x_0]``.
            clean_input_ids: Tensor of shape [batch, sequence] with the clean ``x_0`` tokens.
            noise_mask: Bool Tensor of shape [batch, sequence] marking corrupted (supervised) positions.
            valid_mask: Tensor of shape [batch, sequence] marking non-padding positions.
            seq_len: Length ``sequence`` of one copy.
            num_diffusion_tokens: Global supervised-token count used as the loss denominator.

        Returns:
            The loss module's :class:`DLLMLossOutput`.
        """
        return recipe.dllm_loss_fn(
            logits, clean_input_ids, noise_mask, valid_mask, seq_len=seq_len, num_diffusion_tokens=num_diffusion_tokens
        )


def _resolve_total_steps(step_scheduler) -> int | None:
    """Resolve total optimizer steps from a StepScheduler (or minimal test stand-in)."""
    if step_scheduler is None:
        return None
    max_steps = getattr(step_scheduler, "max_steps", None)
    epoch_len = getattr(step_scheduler, "epoch_len", None)
    num_epochs = getattr(step_scheduler, "num_epochs", None)
    if epoch_len is not None and num_epochs is not None:
        total = int(num_epochs) * int(epoch_len)
        return min(total, int(max_steps)) if max_steps is not None else total
    return int(max_steps) if max_steps is not None else None


def _supports_selective_hidden_projection(model: nn.Module) -> bool:
    """Return True when ``model`` exposes an LM head and supports ``logits_to_keep`` + ``output_hidden_states``."""
    unwrapped = unwrap_ddp_model(model)
    if get_lm_head_module(unwrapped) is None:
        return False
    accepted = filter_forward_kwargs(model, {"logits_to_keep": 1, "output_hidden_states": True})
    return "logits_to_keep" in accepted and "output_hidden_states" in accepted


def _extract_lm_head_tensors(lm_head: nn.Module) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Extract (and gather if FSDP2 DTensor) LM-head weight and optional bias once per microbatch.

    Returns:
        Tuple ``(lm_weight, lm_bias)`` where ``lm_weight`` is a Tensor of shape [vocab, hidden]
        and ``lm_bias`` is an optional Tensor of shape [vocab]. Frozen weights are detached so
        chunked checkpointed projection builds no unnecessary weight-grad graph.
    """
    raw_weight = lm_head.weight
    if not isinstance(raw_weight, torch.Tensor):
        raise TypeError(f"Expected LM head weight to be a Tensor, got {type(raw_weight).__name__}.")
    weight = raw_weight.full_tensor() if isinstance(raw_weight, DTensor) else raw_weight
    if not raw_weight.requires_grad:
        weight = weight.detach()

    raw_bias = getattr(lm_head, "bias", None)
    bias: torch.Tensor | None = None
    if isinstance(raw_bias, torch.Tensor):
        bias = raw_bias.full_tensor() if isinstance(raw_bias, DTensor) else raw_bias
        if not raw_bias.requires_grad:
            bias = bias.detach()
    return weight, bias


class UnoStrategy(IDLMStrategy):
    """Strategy for Uno and Uno-Plus diffusion-adapter training.

    Trains a token-gated LoRA adapter (and optional Uno-Plus causal Markov rectifier +
    acceptance-rate confidence head) on a frozen AR model so that, with the adapter on, the
    model drafts a block of tokens in parallel that the adapter-off model verifies losslessly.

    Built on the I-DLM ``[x_t | x_0]`` layout and mask:

    - Corruption: every supervised (response) token in ``x_t`` is replaced by a uniform random id
      in ``[0, vocab_size)`` (resolved from the tokenizer or model config; falls back to the
      microbatch range when neither is present).
    - Forward: the LoRA adapter is gated on strictly for supervised response tokens in ``x_t``
      (:func:`~nemo_automodel.components._peft.lora.lora_token_gate`), leaving prompt tokens and
      the entire clean ``x_0`` half on the frozen AR base model.
    - Projection & Loss: uses selective chunked hidden-state projection via
      :meth:`UnoDistillLoss.forward_from_hidden` when the model supports ``logits_to_keep`` +
      ``output_hidden_states`` + ``lm_head``, avoiding ``[batch, 2 * sequence, vocab]`` logits
      materialization and enabling Uno-Plus rectifier & confidence heads.
    - Block schedule: fixed ``dllm.block_length``, token-budget ``dllm.block_curriculum.stages``,
      or Uno-Plus ``staged`` / ``balanced`` schedules over ``choices`` with optional
      ``reset_optimizer_each_stage``.
    - Draft attention window: optional ``dllm.draft_window`` context trimming in ``M_OBC``.

    Requires a ``peft:`` LoRA config on the model.
    """

    def __init__(self):
        super().__init__()
        self._uno_config: UnoConfig = UnoConfig()
        self._noise_high: int | None = None
        self._vocab_noise_high: int | None = None
        self._aux_heads: UnoAuxHeads | None = None
        self._aux_state: UnoAuxTrainingState | None = None
        self._accept_sum_buffer: list[torch.Tensor] = []
        self._accept_count_buffer: list[torch.Tensor] = []
        self._num_confidence_tokens: int | None = None
        self._metric_sums: list[dict[str, torch.Tensor]] = []

    @property
    def _stage_end_steps(self) -> list[int]:
        return list(self._uno_config.block_schedule.stage_end_steps)

    @property
    def _stage_block_sizes(self) -> list[int]:
        return list(self._uno_config.block_schedule.stage_block_sizes)

    @property
    def _tokens_per_step(self) -> int | None:
        return self._uno_config.block_schedule.tokens_per_step

    def create_loss_fn(self, dllm_cfg: dict) -> nn.Module:
        self._uno_config = parse_uno_config(dllm_cfg)
        self.block_size = self._uno_config.block_schedule.initial_block_size
        self.draft_window = self._uno_config.draft_window
        return UnoDistillLoss(
            tv_weight=self._uno_config.tv_weight,
            kl_weight=self._uno_config.kl_weight,
            chunk_size=self._uno_config.loss_chunk_size,
        )

    def setup_extra(self, recipe) -> None:
        """Validate Uno / Uno-Plus setup, resolve vocab noise range, and build optional aux heads."""
        if recipe.mask_token_id is None:
            recipe.mask_token_id = 0
        super().setup_extra(recipe)
        if recipe.peft_config is None:
            raise ValueError("Uno trains a token-gated LoRA adapter; add a `peft:` LoRA config.")
        if recipe.peft_config.use_dora:
            raise ValueError("Uno does not support DoRA (peft.use_dora must be false).")
        if getattr(recipe.distributed_config, "tp_size", 1) > 1:
            raise ValueError("Uno does not support tensor parallelism (tp_size must be 1).")

        model = recipe.model_parts[0]
        self._vocab_noise_high = self._resolve_vocab_noise_high(recipe)

        schedule = self._uno_config.block_schedule
        if schedule.schedule == "token_budget":
            seq_length = (
                recipe.cfg.get("dataset.seq_length", None) if getattr(recipe, "cfg", None) is not None else None
            )
            gbs = (
                recipe.cfg.get("step_scheduler.global_batch_size", None)
                if getattr(recipe, "cfg", None) is not None
                else None
            )
            if seq_length is not None and gbs is not None:
                expected = int(gbs) * int(seq_length)
                if schedule.tokens_per_step != expected:
                    raise ValueError(
                        f"dllm.block_curriculum.tokens_per_step={schedule.tokens_per_step} must equal "
                        f"step_scheduler.global_batch_size * dataset.seq_length = {expected}."
                    )
            max_steps = getattr(getattr(recipe, "step_scheduler", None), "max_steps", None)
            if max_steps is not None and max_steps != schedule.stage_end_steps[-1]:
                logger.warning(
                    "step_scheduler.max_steps=%d differs from the block curriculum's last stage end step %d.",
                    max_steps,
                    schedule.stage_end_steps[-1],
                )
        elif schedule.schedule == "staged":
            total_steps = _resolve_total_steps(getattr(recipe, "step_scheduler", None))
            if total_steps is None or total_steps <= 0:
                raise ValueError(
                    "dllm.block_curriculum.schedule='staged' requires positive total steps (set step_scheduler.max_steps)."
                )

        if self._uno_config.rectifier.enabled or self._uno_config.confidence.enabled:
            self._setup_aux_heads(recipe, model)
        elif schedule.reset_optimizer_each_stage:
            self._aux_state = UnoAuxTrainingState()
            recipe.uno_aux_state = self._aux_state

    def _setup_aux_heads(self, recipe, model: nn.Module) -> None:
        """Build Uno-Plus rectifier/confidence heads, optimizers, and checkpoint export addon."""
        if not _supports_selective_hidden_projection(model):
            raise ValueError(
                "Uno-Plus rectifier and confidence heads require a causal LM exposing lm_head and "
                "supporting logits_to_keep + output_hidden_states."
            )
        unwrapped = unwrap_ddp_model(model)
        lm_head = get_lm_head_module(unwrapped)
        lm_weight = getattr(lm_head, "weight", None) if lm_head is not None else None
        if not isinstance(lm_weight, torch.Tensor):
            raise ValueError("Uno-Plus auxiliary heads require a model with an accessible lm_head.weight.")
        vocab_size, hidden_size = int(lm_weight.shape[0]), int(lm_weight.shape[1])
        dist_env = getattr(recipe, "dist_env", None)
        device: torch.device = dist_env.device if dist_env is not None else lm_weight.device
        # Keep auxiliary head master weights in float32 (matching LoRA master weights).
        master_dtype = torch.float32

        rectifier = self._uno_config.rectifier.build(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            device=device,
            dtype=master_dtype,
        )
        rectifier_rank = self._uno_config.rectifier.rank if rectifier is not None else 0
        confidence_head = self._uno_config.confidence.build(
            hidden_size=hidden_size,
            rectifier_rank=rectifier_rank,
            device=device,
            dtype=master_dtype,
        )
        self._aux_heads = UnoAuxHeads(
            rectifier=rectifier,
            confidence_head=confidence_head,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            rectifier_cfg=self._uno_config.rectifier,
            confidence_cfg=self._uno_config.confidence,
        )

        aux_optimizers: list[torch.optim.Optimizer] = []
        aux_lr_schedulers = None
        cfg = getattr(recipe, "cfg", None)
        opt_cfg = getattr(cfg, "optimizer", None) if cfg is not None else None
        if opt_cfg is not None and hasattr(opt_cfg, "build") and self._aux_heads.has_parameters():
            aux_optimizers = opt_cfg.build(
                self._aux_heads,
                device_mesh=getattr(recipe, "device_mesh", None),
                is_peft=False,
            )
            lr_cfg = getattr(cfg, "lr_scheduler", None)
            step_sched = getattr(recipe, "step_scheduler", None)
            if lr_cfg is not None and hasattr(lr_cfg, "build") and step_sched is not None:
                aux_lr_schedulers = lr_cfg.build(aux_optimizers, step_sched)

        self._aux_state = UnoAuxTrainingState(
            aux_heads=self._aux_heads,
            optimizers=aux_optimizers,
            lr_schedulers=aux_lr_schedulers,
        )
        recipe.uno_aux_state = self._aux_state

        checkpointer = getattr(recipe, "checkpointer", None)
        if checkpointer is not None and hasattr(checkpointer, "add_addon"):
            checkpointer.add_addon(UnoHeadsAddon(self._aux_heads))

        logger.info(
            "Uno-Plus auxiliary heads initialized: rectifier=%s(rank=%d), confidence=%s(alpha=%.3g, with_rectifier=%s)",
            self._uno_config.rectifier.head_type,
            rectifier_rank,
            self._uno_config.confidence.enabled,
            self._uno_config.confidence.alpha,
            self._uno_config.confidence.with_rectifier,
        )

    @staticmethod
    def _resolve_vocab_noise_high(recipe) -> int | None:
        """Resolve uniform noise upper bound from tokenizer or model config without a device sync."""
        tokenizer = getattr(recipe, "tokenizer", None)
        vocab_size = getattr(tokenizer, "vocab_size", None)
        if vocab_size is not None and int(vocab_size) > 0:
            return int(vocab_size)
        model_parts = getattr(recipe, "model_parts", None)
        if model_parts:
            model_cfg = getattr(unwrap_ddp_model(model_parts[0]), "config", None)
            cfg_vocab = getattr(model_cfg, "vocab_size", None)
            if cfg_vocab is not None and int(cfg_vocab) > 0:
                return int(cfg_vocab)
        return None

    def extra_model_parts(self) -> list[nn.Module]:
        return [self._aux_heads] if self._aux_heads is not None else []

    def sync_extra_gradients(self, recipe) -> None:
        if self._aux_state is None or self._aux_heads is None:
            return
        dp_size = int(recipe._get_dp_group_size(include_cp=True))
        if dp_size <= 1:
            return
        dp_group = recipe._get_dp_group(include_cp=True) if hasattr(recipe, "_get_dp_group") else None
        self._aux_state.sync_gradients(dp_group, dp_size)

    def step_extra_optimizers(self) -> None:
        if self._aux_state is None:
            return
        for opt in self._aux_state.optimizers:
            opt.step()
            opt.zero_grad()
        if self._aux_state.lr_schedulers is not None:
            for sched in self._aux_state.lr_schedulers:
                sched.step(1)

    def on_step_begin(self, recipe) -> None:
        """Reset optimizer moments and LR warmup when crossing a staged curriculum boundary."""
        schedule = self._uno_config.block_schedule
        if not schedule.reset_optimizer_each_stage:
            return
        step_scheduler = getattr(recipe, "step_scheduler", None)
        if step_scheduler is None:
            return
        step = int(step_scheduler.step)
        total_steps = _resolve_total_steps(step_scheduler)
        phase_starts = schedule.phase_start_steps(total_steps)
        if step not in phase_starts:
            return
        if self._aux_state is not None and self._aux_state.last_reset_step == step:
            return

        cfg = getattr(recipe, "cfg", None)
        opt_cfg = getattr(cfg, "optimizer", None) if cfg is not None else None
        if opt_cfg is None or not hasattr(opt_cfg, "build"):
            return

        new_optimizers = opt_cfg.build(
            recipe.model_parts[0],
            device_mesh=getattr(recipe, "device_mesh", None),
            is_peft=getattr(recipe, "peft_config", None) is not None,
        )
        lr_cfg = getattr(cfg, "lr_scheduler", None)
        new_schedulers = lr_cfg.build(new_optimizers, step_scheduler) if lr_cfg is not None else None
        if hasattr(recipe, "untrack_state"):
            recipe.untrack_state("optimizer", "lr_scheduler")
        recipe.optimizer = new_optimizers
        recipe.lr_scheduler = new_schedulers

        if self._aux_state is not None:
            if self._aux_heads is not None and self._aux_heads.has_parameters():
                self._aux_state.optimizers = opt_cfg.build(
                    self._aux_heads,
                    device_mesh=getattr(recipe, "device_mesh", None),
                    is_peft=False,
                )
                self._aux_state.lr_schedulers = (
                    lr_cfg.build(self._aux_state.optimizers, step_scheduler) if lr_cfg is not None else None
                )
            self._aux_state.last_reset_step = step

        logger.info("Uno stage-wise reset: rebuilt optimizer and LR scheduler at step %d", step)

    def pre_step(self, recipe, batches) -> tuple[int, int]:
        """Pick the scheduled block size for this step, then corrupt every microbatch.

        Args:
            recipe: The dLLM recipe (reads ``step_scheduler.step`` and ``_apply_corruption``).
            batches: Microbatch dicts whose ``input_ids`` and ``loss_mask`` are Tensors of shape
                [batch, sequence]; each gains ``_noisy_input_ids``, ``_noise_mask``, ``_p_mask`` and
                ``_clean_input_ids`` of the same shape.

        Returns:
            ``(num_noise_tokens, num_supervised_tokens)`` raw local counts.
        """
        schedule = self._uno_config.block_schedule
        if schedule.schedule != "fixed":
            step_scheduler = getattr(recipe, "step_scheduler", None)
            step = int(step_scheduler.step) if step_scheduler is not None else 0
            total_steps = _resolve_total_steps(step_scheduler)
            block_size = schedule.select_block_size(step, total_steps=total_steps)
            if block_size != self.block_size:
                logger.info(
                    "Uno block-size schedule (%s): step %d uses block_size=%d", schedule.schedule, step, block_size
                )
            self.block_size = block_size

        resolved_vocab = self._vocab_noise_high
        if resolved_vocab is None:
            resolved_vocab = self._resolve_vocab_noise_high(recipe)

        num_noise = 0
        num_supervised = 0
        num_pairs = 0
        for microbatch_idx, batch in enumerate(batches):
            self._noise_high = resolved_vocab if resolved_vocab is not None else int(batch["input_ids"].max()) + 1
            noisy_input_ids, noise_mask, p_mask = recipe._apply_corruption(
                batch["input_ids"], batch["loss_mask"], microbatch_idx=microbatch_idx
            )
            batch["_noisy_input_ids"] = noisy_input_ids
            batch["_noise_mask"] = noise_mask
            batch["_p_mask"] = p_mask
            batch["_clean_input_ids"] = batch["input_ids"].clone()
            num_noise += int(noise_mask.sum().item())
            num_supervised += int(batch["loss_mask"].sum().item())
            if self._uno_config.confidence.enabled:
                supervised = noise_mask.bool()
                if "attention_mask" in batch:
                    supervised = supervised & batch["attention_mask"].bool()
                num_pairs += int((supervised[:, :-1] & supervised[:, 1:]).sum().item())
        if self._uno_config.confidence.enabled:
            self._num_confidence_tokens = int(recipe._dp_allreduce(torch.tensor(num_pairs)).item())
        return num_noise, num_supervised

    def apply_corruption(
        self, input_ids, loss_mask, mask_token_id, *, eps, block_size, half_life_ratio, generator=None
    ):
        """Replace every supervised token with a uniform random id in ``[0, vocab_size)``.

        ``mask_token_id``, ``eps``, ``block_size`` and ``half_life_ratio`` are unused: Uno noise has rate 1 and
        no mask token.

        Args:
            input_ids: Clean token IDs, Tensor of shape [batch, sequence].
            loss_mask: Supervised-position mask, Tensor of shape [batch, sequence].
            generator: Optional seeded generator for the replacement draws.

        Returns:
            ``(noisy_input_ids, noise_mask, p_mask)``, each a Tensor of shape [batch, sequence].
        """
        if self._noise_high is None:
            raise RuntimeError("UnoStrategy.apply_corruption must run inside pre_step, which sets the noise range.")
        return corrupt_uniform_random(
            input_ids, loss_mask, self._noise_high, block_size=None, eps=1.0, generator=generator
        )

    def _forward_context(
        self,
        model: nn.Module,
        noisy_input_ids: torch.Tensor,
        *,
        noise_mask: torch.Tensor | None = None,
    ) -> AbstractContextManager:
        """Gate the LoRA adapter on for supervised response tokens in the ``x_t`` half only.

        Args:
            model: The LoRA-patched model part.
            noisy_input_ids: Tensor of shape [batch, sequence] holding the ``x_t`` copy.
            noise_mask: Optional bool Tensor of shape [batch, sequence] marking supervised response
                tokens. When provided, prompt tokens in ``x_t`` run with LoRA gated off to match
                base-model prefill at inference.

        Returns:
            :func:`lora_token_gate` context with a bool gate of shape [batch, 2 * sequence].
        """
        noisy_half = noise_mask.bool() if noise_mask is not None else torch.ones_like(noisy_input_ids, dtype=torch.bool)
        gate = torch.cat([noisy_half, torch.zeros_like(noisy_half)], dim=1)
        return lora_token_gate(model, gate)

    def forward_backward(
        self,
        recipe,
        idx: int,
        batch: dict,
        *,
        loss_buffer: list,
        num_diffusion_tokens: int,
        num_ar_tokens: int | None = None,
        num_batches: int,
        is_train: bool = True,
    ) -> None:
        """Uno / Uno-Plus microbatch using selective chunked hidden projection when supported."""
        model = recipe.model_parts[0]
        use_hidden_path = isinstance(recipe.dllm_loss_fn, UnoDistillLoss) and _supports_selective_hidden_projection(
            model
        )
        if not use_hidden_path:
            if self._aux_heads is not None:
                raise RuntimeError(
                    "Uno-Plus auxiliary heads require selective hidden-state projection with UnoDistillLoss."
                )
            super().forward_backward(
                recipe,
                idx,
                batch,
                loss_buffer=loss_buffer,
                num_diffusion_tokens=num_diffusion_tokens,
                num_ar_tokens=num_ar_tokens,
                num_batches=num_batches,
                is_train=is_train,
            )
            return

        device = recipe.dist_env.device
        batch = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        clean_input_ids = batch.pop("_clean_input_ids")
        noisy_input_ids = batch.pop("_noisy_input_ids")
        noise_mask = batch.pop("_noise_mask")
        batch.pop("_p_mask", None)
        batch.pop("loss_mask", None)
        attn = batch.get("attention_mask")
        if attn is None:
            attn = torch.ones_like(noisy_input_ids)

        sync_ctx = (
            get_sync_ctx(
                model,
                idx == num_batches - 1,
                defer_fsdp_grad_sync=getattr(recipe.distributed_config, "defer_fsdp_grad_sync", True),
            )
            if is_train
            else nullcontext()
        )
        autocast_dtype = getattr(recipe.distributed_config, "autocast_dtype", None)
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=autocast_dtype) if autocast_dtype is not None else nullcontext()
        )
        te_ctx = recipe.te_quantization.maybe_te_autocast() if recipe.te_quantization is not None else nullcontext()
        cp_sharder = ContextParallelSharder(None, recipe.device_mesh, {})
        train_ctx, _ = cp_sharder.shard({})

        L = noisy_input_ids.size(1)
        concat_input_ids = torch.cat([noisy_input_ids, clean_input_ids], dim=1)
        pos = torch.arange(L, device=device)
        concat_position_ids = torch.cat([pos, pos]).unsqueeze(0).expand(concat_input_ids.size(0), -1)
        if getattr(getattr(model, "config", None), "_attn_implementation", None) == "flex_attention":
            block_mask = create_idlm_block_mask(L, self.block_size, attn, device=device, draft_window=self.draft_window)
        else:
            mp_policy = getattr(recipe.distributed_config, "mp_policy", None)
            mask_dtype = autocast_dtype or getattr(mp_policy, "param_dtype", None) or torch.float32
            block_mask = create_idlm_sdpa_mask(
                L, self.block_size, attn, device=device, dtype=mask_dtype, draft_window=self.draft_window
            )

        lm_head = get_lm_head_module(unwrap_ddp_model(model))
        if lm_head is None:
            raise RuntimeError("Uno selective hidden projection requires a model exposing lm_head.")

        rectifier = self._aux_heads.rectifier if self._aux_heads is not None else None
        confidence_head = self._aux_heads.confidence_head if self._aux_heads is not None else None

        with (
            train_ctx(),
            sync_ctx,
            te_ctx,
            autocast_ctx,
            self._forward_context(model, noisy_input_ids, noise_mask=noise_mask),
        ):
            out = model(
                input_ids=concat_input_ids,
                attention_mask=block_mask,
                position_ids=concat_position_ids,
                use_cache=False,
                logits_to_keep=1,
                output_hidden_states=True,
            )
            hidden_states = get_final_hidden_states(out)
            del out
            if hidden_states is None:
                raise RuntimeError("Model forward with output_hidden_states=True returned no hidden_states.")

            lm_weight, lm_bias = _extract_lm_head_tensors(lm_head)
            hidden_out = recipe.dllm_loss_fn.forward_from_hidden(
                hidden_states,
                lm_weight=lm_weight,
                lm_bias=lm_bias,
                clean_input_ids=clean_input_ids,
                answer_mask=noise_mask,
                valid_mask=attn,
                seq_len=L,
                block_size=self.block_size,
                num_diffusion_tokens=num_diffusion_tokens,
                rectifier=rectifier,
                confidence_head=confidence_head,
                num_confidence_tokens=self._num_confidence_tokens,
                confidence_alpha=self._uno_config.confidence.alpha,
                confidence_with_rectifier=self._uno_config.confidence.with_rectifier,
                confidence_detach_features=self._uno_config.confidence.detach_features,
            )
            loss_result = hidden_out.loss_output
            microbatch_loss = loss_result.total_loss
            loss_buffer.append(microbatch_loss.detach().clone())
            recipe._dllm_loss_buffer.append(loss_result.dllm_loss)
            self._accept_sum_buffer.append(hidden_out.accept_sum_per_pos)
            self._accept_count_buffer.append(hidden_out.accept_count_per_pos)
            totals = hidden_out.metric_sums.copy()
            if hidden_out.confidence_loss is not None:
                totals["confidence_loss"] = hidden_out.confidence_loss
            self._metric_sums.append(totals)

            if is_train:
                (microbatch_loss * recipe._get_dp_group_size(include_cp=True)).backward()

    def collect_step_metrics(self, recipe) -> dict[str, float]:
        """Reduce per-position acceptance, sample-level recall and token-level confidence metrics."""
        metrics: dict[str, float] = {"uno_block_size": float(self.block_size)}
        if self._accept_sum_buffer:
            accept_sum = recipe._dp_allreduce(torch.stack(self._accept_sum_buffer).sum(dim=0), include_cp=True)
            accept_count = recipe._dp_allreduce(torch.stack(self._accept_count_buffer).sum(dim=0), include_cp=True)
            total_count = float(accept_count.sum().item())
            if total_count > 0.0:
                metrics["uno_accept_proxy_mean"] = float(accept_sum.sum().item()) / total_count
                pos_means = (accept_sum / accept_count.clamp_min(1.0)).float()
                valid_pos = accept_count > 0.0
                for k, (val, is_valid) in enumerate(zip(pos_means.tolist(), valid_pos.tolist(), strict=True)):
                    if is_valid:
                        metrics[f"uno_accept_proxy_pos_{k}"] = float(val)
                if bool(valid_pos.all().item()):
                    metrics["uno_tau"] = float(1.0 + pos_means.cumprod(dim=0).sum().item())
        if self._metric_sums:
            names = tuple(self._metric_sums[0])
            local = torch.stack([torch.stack([row[name] for name in names]) for row in self._metric_sums]).sum(0)
            totals = dict(zip(names, recipe._dp_allreduce(local, include_cp=True).tolist(), strict=True))
            metrics["uno_recall_at_16"] = totals.pop("recall_sum") / max(totals.pop("sample_count"), 1)
            if "confidence_loss" in totals:
                # The loss already uses the step-wide denominator computed in pre_step.
                metrics["uno_confidence_loss"] = totals.pop("confidence_loss")
                pairs = max(totals.pop("pair_count"), 1)
                metrics.update({f"uno_{name}": value / pairs for name, value in totals.items()})
        self.clear_step_metrics()
        return metrics

    def clear_step_metrics(self) -> None:
        self._accept_sum_buffer.clear()
        self._accept_count_buffer.clear()
        self._metric_sums.clear()

    def _compute_loss(
        self,
        recipe,
        logits: torch.Tensor,
        clean_input_ids: torch.Tensor,
        noise_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        seq_len: int,
        num_diffusion_tokens: int,
    ) -> DLLMLossOutput:
        return recipe.dllm_loss_fn(
            logits, noise_mask, valid_mask, seq_len=seq_len, num_diffusion_tokens=num_diffusion_tokens
        )


class DFlashStrategy(DLLMStrategy):
    """Strategy for DFlash dual-model draft training.

    DFlash training differs from MDLM in three ways:

    1. A frozen causal target LM provides hidden-state context.
    2. One clean anchor token starts each block; the rest are mask-filled.
    3. Loss is decay-weighted by position within the block (Eq. 4).

    All DFlash-specific logic lives here so :class:`DiffusionLMSFTRecipe`
    requires no subclassing for DFlash.

    YAML configuration (under the ``dflash:`` key):

    - ``target_model_id`` (**required**) — frozen causal LM hub ID.
    - ``target_torch_dtype`` (default ``"bfloat16"``) — target dtype string.
    - ``block_size`` (default 0) — draft block size; 0 reads from draft config.
    - ``loss_decay_gamma`` (default 0.0) — γ for Eq. 4; 0 uses paper defaults.
    - ``loss_type`` (default ``"dflash"``) — ``"dflash"`` or a D-PACE variant.
    - ``dpace_alpha`` (default 0.5) — smoothing alpha for D-PACE variants.
    - ``num_blocks_per_sample`` (default 1) — N anchor blocks per sequence per
      step, enabling the multi-block sparse-attention pass from §4.2. Paper
      default is 512 (Appendix A.1); requires ``attention_backend=flex_attention``.
    - ``attention_backend`` (default ``"sdpa"``) — ``"sdpa"`` materialises a
      dense ``[B, 1, N·bs, S+N·bs]`` mask (OOMs at high N); ``"flex_attention"``
      uses a sparse :class:`BlockMask` and matches the paper's setup.
    - ``overlap_anchors`` (default ``True``) — when ``True``, anchors are
      sampled independently (paper behaviour); when ``False``, anchors are
      forced non-overlapping (stars-and-bars, caps at ``seq_len // block_size``).

    ``loss_type="dflash"`` here uses ``normalize="tokens"`` (a real, globally
    all-reduced token count, ``num_diffusion_tokens``), while
    ``nemo_automodel.recipes.speculative_decoding.train_dflash.TrainDFlashRecipe`` (the
    dedicated DFlash recipe built on the same loss class) hardcodes
    ``normalize="mean"`` (``batch_size * num_anchors`` blocks, not tokens) for
    it. The two therefore divide by denominators that differ by about
    ``block_size - 1``, so the *same* ``loss_decay_gamma`` / learning rate is
    NOT directly comparable, or portable, between this strategy and that
    recipe for ``"dflash"``. D-PACE uses a globally reduced
    batch-times-configured-block denominator here and the equivalent local mean
    in the dedicated recipe, so its hyperparameters are portable between paths.
    """

    def __init__(self):
        self.target_model = None
        self.target_embed = None
        self.target_head = None
        self.block_size: int = 0
        self.num_blocks_per_sample: int = 1
        self.layer_ids: list = []
        self.dflash_loss_fn = None
        self.attention_backend: str = "sdpa"
        self.overlap_anchors: bool = True
        self.use_fused_linear_ce: bool = True
        self.fixed_ctx_len: int = 0

    @property
    def loss_log_key(self) -> str:
        return "dllm_loss"

    def create_loss_fn(self, dllm_cfg: dict) -> nn.Module:
        return MDLMCrossEntropyLoss()  # placeholder; real loss is self.dflash_loss_fn

    # ------------------------------------------------------------------
    # apply_corruption / prepare_batch — not used by DFlash but required
    # by the abstract interface; forward_backward overrides both paths.
    # ------------------------------------------------------------------

    def apply_corruption(
        self, input_ids, loss_mask, mask_token_id, *, eps, block_size, half_life_ratio, generator=None
    ):
        # generator is accepted for signature parity with the base/other strategies
        # (the recipe passes it unconditionally); DFlash draws from the global RNG.
        return corrupt_uniform(input_ids, loss_mask, mask_token_id, eps=eps)

    def prepare_batch(self, batch, noisy_input_ids, noise_mask, clean_input_ids):
        return batch

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup_extra(self, recipe) -> None:
        """Load and freeze the target LM; resolve block_size, layer_ids, decay loss."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from nemo_automodel.components.loss.loss import DFlashDecayLossConfig

        if getattr(getattr(recipe, "distributed_config", None), "cp_size", 1) > 1:
            raise ValueError("DFlash does not support context parallelism (cp_size must be 1).")

        dflash_cfg = recipe.cfg.get("dflash", None) or {}

        # Resolve mask_token_id when the tokenizer (e.g. Qwen3) has none.
        if recipe.mask_token_id is None:
            tok_id = dflash_cfg.get("target_model_id") or recipe.cfg.get("model.pretrained_model_name_or_path")
            if tok_id:
                tok = AutoTokenizer.from_pretrained(tok_id, trust_remote_code=True)
                if tok.mask_token_id is None:
                    tok.add_special_tokens({"mask_token": "<|MASK|>"})
                recipe.mask_token_id = int(tok.mask_token_id)
                logger.info("DFlash: resolved mask_token_id=%d from %s", recipe.mask_token_id, tok_id)

        # --- Frozen target model ---
        target_model_id = dflash_cfg.get("target_model_id")
        if not target_model_id:
            raise ValueError("dflash.target_model_id must be set in config.")

        target_dtype_str = dflash_cfg.get("target_torch_dtype", "bfloat16")
        target_dtype = getattr(torch, target_dtype_str, torch.bfloat16)

        logger.info("DFlash: loading frozen target model %s (%s)", target_model_id, target_dtype_str)
        self.target_model = AutoModelForCausalLM.from_pretrained(
            target_model_id, dtype=target_dtype, trust_remote_code=True
        )
        self.target_model.eval()
        self.target_model.requires_grad_(False)
        self.target_model = self.target_model.to(recipe.dist_env.device)

        self.target_embed = self.target_model.get_input_embeddings()
        self.target_head = self.target_model.get_output_embeddings()
        if self.target_embed is None:
            self.target_embed = getattr(getattr(self.target_model, "model", None), "embed_tokens", None)
        if self.target_head is None:
            self.target_head = getattr(self.target_model, "lm_head", None)
        if self.target_embed is None or self.target_head is None:
            raise ValueError("Target model must expose input embeddings and lm_head.")

        # --- Block size ---
        draft = recipe.model_parts[0]
        block_size = int(dflash_cfg.get("block_size", 0))
        if block_size <= 0:
            draft_cfg = getattr(draft, "config", None)
            block_size = getattr(draft, "block_size", None) or getattr(draft_cfg, "block_size", None)
        if not block_size:
            raise ValueError("Cannot infer block_size from draft config. Set dflash.block_size in the YAML.")
        self.block_size = int(block_size)
        if self.block_size < 2:
            raise ValueError("dflash.block_size must be at least 2.")

        # --- Layer IDs for hidden-state extraction ---
        draft_cfg = getattr(draft, "config", None)
        layer_ids = getattr(draft, "target_layer_ids", None)
        if layer_ids is None and draft_cfg is not None:
            num_tgt = getattr(draft_cfg, "num_target_layers", None)
            num_hid = getattr(draft_cfg, "num_hidden_layers", None)
            if num_tgt is not None and num_hid is not None:
                layer_ids = _build_target_layer_ids(int(num_tgt), int(num_hid))
        if layer_ids is None:
            mid = self.target_model.config.num_hidden_layers // 2
            layer_ids = [mid]
            logger.warning(
                "DFlash: cannot determine target_layer_ids from draft config; falling back to single mid-layer %d.",
                mid,
            )
        self.layer_ids = list(layer_ids)

        # --- Decay loss (paper Eq. 4) ---
        gamma_cfg = float(dflash_cfg.get("loss_decay_gamma", 0.0))
        loss_gamma = (
            gamma_cfg
            if gamma_cfg > 0.0
            else {16: 7.0, 10: 5.0, 8: 4.0}.get(self.block_size, max(2.0, self.block_size / 2.0))
        )
        # Chunked linear cross-entropy: projects the LM head + CE in
        # torch.utils.checkpoint position chunks so the [B, N*(block_size-1), vocab]
        # logits tensor is never materialised — required to fit paper-default
        # num_blocks_per_sample=512 on a full-vocab target. Plain autograd, so it
        # trains correctly under FSDP2. Default on; set
        # dflash.use_fused_linear_ce: false to fall back to dense logits + CE.
        # ce_chunk_size trades peak memory (smaller = lower) against recompute.
        self.use_fused_linear_ce = bool(dflash_cfg.get("use_fused_linear_ce", True))
        ce_chunk_size = int(dflash_cfg.get("ce_chunk_size", 1024))
        loss_type = str(dflash_cfg.get("loss_type", "dflash"))
        # This strategy always consumes a globally reduced denominator. For
        # D-PACE, pre_step reports batch * configured blocks instead of tokens.
        self.dflash_loss_fn = DFlashDecayLossConfig(
            loss_gamma=loss_gamma,
            use_fused_linear_ce=self.use_fused_linear_ce,
            chunk_size=ce_chunk_size,
            loss_type=loss_type,
            dpace_alpha=float(dflash_cfg.get("dpace_alpha", 0.5)),
            normalize="tokens",
        ).build()

        # --- Multi-block ---
        self.num_blocks_per_sample = int(dflash_cfg.get("num_blocks_per_sample", 1))
        self.overlap_anchors = bool(dflash_cfg.get("overlap_anchors", True))

        # Fixed context length for static FlexAttention shapes. The collator pads
        # each batch to its own block-aligned max, so KV_LEN would still vary
        # batch-to-batch and force recompiles. Padding the target context up to a
        # single fixed length (dataset.seq_length) makes Q_LEN/KV_LEN constant
        # across every step → the kernel compiles once. The block-diagonal mask
        # (kv_idx < anchor) never reads the padded tail, so it is loss-neutral.
        ds_cfg = recipe.cfg.get("dataset", None)
        self.fixed_ctx_len = int(ds_cfg.get("seq_length", 0)) if ds_cfg is not None else 0

        # --- Attention backend (sdpa | flex_attention) ---
        backend = str(dflash_cfg.get("attention_backend", "sdpa")).lower()
        if backend not in ("sdpa", "flex_attention"):
            raise ValueError(f"dflash.attention_backend must be 'sdpa' or 'flex_attention', got {backend!r}")
        if backend == "flex_attention":
            # Route the draft model's per-layer attention through transformers'
            # flex_attention dispatcher. The draft model reads
            # ``self.config._attn_implementation`` at runtime via ALL_ATTENTION_FUNCTIONS.
            if draft_cfg is not None:
                draft_cfg._attn_implementation = "flex_attention"
        self.attention_backend = backend

        logger.info(
            "DFlash setup: target=%s, block_size=%d, num_blocks=%d, layer_ids=%s, "
            "loss_gamma=%.1f, attention_backend=%s, overlap_anchors=%s",
            target_model_id,
            self.block_size,
            self.num_blocks_per_sample,
            self.layer_ids,
            loss_gamma,
            self.attention_backend,
            self.overlap_anchors,
        )

    # ------------------------------------------------------------------
    # Pre-step: anchor-block sampling + target forwards
    # ------------------------------------------------------------------

    def _sample_anchor_block(
        self,
        recipe,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
    ) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = input_ids.size(0)
        device = input_ids.device
        valid_len = int(attention_mask.sum(dim=1).min().item())
        max_start = max(1, valid_len - self.block_size)
        start = int(torch.randint(1, max_start + 1, (1,), device=device).item())

        block_output_ids = input_ids.new_full((B, self.block_size), recipe.mask_token_id)
        block_output_ids[:, 0] = input_ids[:, start]
        block_targets = input_ids[:, start + 1 : start + self.block_size]
        effective_mask = attention_mask if loss_mask is None else attention_mask * loss_mask
        block_mask = effective_mask[:, start + 1 : start + self.block_size].float()
        return start, block_output_ids, block_targets, block_mask

    @torch.no_grad()
    def _run_target_forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, start: int) -> torch.Tensor:
        out = self.target_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        offset = 1  # skip embedding layer (index 0)
        return torch.cat([out.hidden_states[lid + offset] for lid in self.layer_ids], dim=-1)[:, :start, :]

    def _sample_anchor_blocks(
        self,
        recipe,
        input_ids: torch.Tensor,
        attn: torch.Tensor,
        num_blocks: int,
        loss_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample ``num_blocks`` anchors **per sample** and gather block tensors.

        Each sequence in the batch independently draws ``N = num_blocks`` anchor
        positions from its own ``[1, valid_len_b - block_size]`` range (paper
        §4.2 "randomly sample anchor tokens"). Per-sample sampling gives more
        position diversity per step than sharing one anchor set across the batch.

        Samples with fewer than ``2 * block_size`` supervised tokens are dropped
        via ``block_keep_mask`` so degenerate short sequences contribute no loss.

        Returns:
            anchor_positions: ``[B, N]`` long — per-sample anchor positions.
            block_keep_mask:  ``[B, N]`` bool — False for dropped/short samples.
            block_output_ids: ``[B, N*block_size]`` — anchor token at each block
                start, ``mask_token_id`` elsewhere.
            block_targets:    ``[B, N*(block_size-1)]`` — gathered target tokens.
            block_mask:       ``[B, N*(block_size-1)]`` — float mask: supervised
                AND in-bounds AND kept.
        """
        B, L = input_ids.shape
        device = input_ids.device
        bs = self.block_size
        N = max(1, num_blocks)

        effective = (attn if loss_mask is None else attn * loss_mask).float()  # [B, L]
        valid_lens = attn.sum(dim=1)  # [B] attended length per sample
        supervised_lens = effective.sum(dim=1)  # [B] supervised tokens per sample
        max_anchor = (valid_lens - bs).clamp(min=1)  # [B] latest valid anchor (>=1 for safe sampling)
        batch_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, N)  # [B, N]

        n_valid = N  # number of real (non-padding) blocks; only < N in non-overlap mode
        if self.overlap_anchors:
            # Per-sample independent anchors in [1, valid_len_b - block_size].
            rand = torch.rand(B, N, device=device)
            anchor_positions = (1 + (rand * (max_anchor - 1).unsqueeze(1).float()).round().long()).clamp(min=1)
            anchor_positions = torch.minimum(anchor_positions, max_anchor.unsqueeze(1))
        else:
            # Legacy batch-shared non-overlapping (stars-and-bars), broadcast to
            # [B, N]; padding blocks (when fewer than N fit) get keep=False below.
            vmin = int(valid_lens.min().item())
            n_valid = min(N, max(1, (vmin - 1) // bs))
            avail = vmin - n_valid * bs
            if avail < 1:
                starts = torch.arange(1, n_valid + 1, device=device)
            else:
                perm = torch.randperm(avail, device=device)[:n_valid].sort().values
                starts = perm + torch.arange(n_valid, device=device) * bs + 1
            if n_valid < N:  # pad to fixed N (keep=False masks the padding)
                starts = torch.cat([starts, starts.new_full((N - n_valid,), int(starts[-1]))])
            anchor_positions = starts.unsqueeze(0).expand(B, N).contiguous()

        # Min-loss-token filter: a sample must hold a block and have at least
        # 2*block_size supervised tokens, else all its blocks are dropped.
        # Padding blocks beyond n_valid (non-overlap mode) are also dropped.
        sample_ok = (supervised_lens >= 2 * bs) & (valid_lens > bs)  # [B]
        block_keep_mask = sample_ok.unsqueeze(1) & (torch.arange(N, device=device).unsqueeze(0) < n_valid)
        block_keep_mask = block_keep_mask.contiguous()  # [B, N]

        # block_output_ids: anchor token at each block start, mask elsewhere.
        block_output_ids = input_ids.new_full((B, N * bs), recipe.mask_token_id)
        anchor_tokens = input_ids[batch_idx, anchor_positions.clamp(max=L - 1)]  # [B, N]
        block_starts = (torch.arange(N, device=device) * bs).unsqueeze(0).expand(B, N)  # [B, N]
        block_output_ids[batch_idx, block_starts] = torch.where(
            block_keep_mask, anchor_tokens, anchor_tokens.new_full(anchor_tokens.shape, recipe.mask_token_id)
        )

        # Targets + mask for predicted positions anchor+1 .. anchor+block_size-1.
        tgt_off = torch.arange(1, bs, device=device).view(1, 1, -1)  # [1, 1, bs-1]
        tgt_idx = anchor_positions.unsqueeze(-1) + tgt_off  # [B, N, bs-1]
        in_bounds = tgt_idx < valid_lens.view(B, 1, 1)  # within attended region
        safe_idx = tgt_idx.clamp(max=L - 1)  # [B, N, bs-1]
        block_targets = torch.gather(input_ids.unsqueeze(1).expand(B, N, L), 2, safe_idx).reshape(B, N * (bs - 1))
        bm = (
            torch.gather(effective.unsqueeze(1).expand(B, N, L), 2, safe_idx)
            * in_bounds.float()
            * block_keep_mask.unsqueeze(-1).float()
        )
        block_mask = bm.reshape(B, N * (bs - 1))

        return anchor_positions, block_keep_mask, block_output_ids, block_targets, block_mask

    def pre_step(self, recipe, batches) -> tuple[int, int]:
        """Sample anchor blocks and run frozen target forwards for all microbatches."""
        device = recipe.dist_env.device
        num_predicted = 0
        num_loss_units = 0
        for batch in batches:
            input_ids = batch["input_ids"].to(device)
            attn = batch.get("attention_mask", torch.ones_like(input_ids)).to(device)
            loss_mask = batch.get("loss_mask")
            if loss_mask is not None:
                loss_mask = loss_mask.to(device)
            anchor_positions, block_keep_mask, block_output_ids, block_targets, block_mask = self._sample_anchor_blocks(
                recipe, input_ids, attn, self.num_blocks_per_sample, loss_mask
            )
            # Run the target over the FULL (constant) sequence length, not up to
            # the deepest anchor. A varying context length would make KV_LEN vary
            # and force FlexAttention to recompile each step; a fixed length lets
            # the kernel compile once. The block-diagonal mask (kv_idx < anchor)
            # still stops any block from reading past its own anchor.
            ctx_len = int(input_ids.shape[1])
            target_hidden = self._run_target_forward(input_ids, attn, ctx_len)
            # Offload to CPU so draft backward has the full VRAM budget.
            batch["_dflash_anchor_positions"] = anchor_positions
            batch["_dflash_block_keep"] = block_keep_mask
            batch["_dflash_target_hidden"] = target_hidden.cpu()
            batch["_dflash_block_output_ids"] = block_output_ids
            batch["_dflash_block_targets"] = block_targets
            batch["_dflash_block_mask"] = block_mask
            num_predicted += int(block_mask.sum().item())
            num_loss_units += int(input_ids.shape[0]) * self.num_blocks_per_sample
        if getattr(self.dflash_loss_fn, "loss_type", "dflash") != "dflash":
            # normalization_mode="supervised" makes the recipe select slot two.
            return num_predicted, num_loss_units
        return num_predicted, num_predicted

    # ------------------------------------------------------------------
    # Forward-backward
    # ------------------------------------------------------------------

    def forward_backward(
        self,
        recipe,
        idx: int,
        batch: dict,
        *,
        loss_buffer: list,
        num_diffusion_tokens: int,
        num_ar_tokens: int | None = None,
        num_batches: int,
        is_train: bool = True,
    ) -> None:
        """DFlash microbatch: draft forward + decay loss + (optional) backward."""
        device = recipe.dist_env.device
        batch = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        # Retrieve pre-computed DFlash tensors (set by pre_step).
        if "_dflash_anchor_positions" in batch:
            anchor_positions = batch.pop("_dflash_anchor_positions")
            block_keep_mask = batch.pop("_dflash_block_keep")
        else:
            # Fallback: compute on the fly (e.g. when called outside pre_step).
            input_ids = batch["input_ids"]
            attn = batch.get("attention_mask", torch.ones_like(input_ids))
            anchor_positions, block_keep_mask, boi, bt, bm = self._sample_anchor_blocks(
                recipe, input_ids, attn, self.num_blocks_per_sample, batch.get("loss_mask")
            )
            target_hidden = self._run_target_forward(input_ids, attn, int(input_ids.shape[1]))
            batch["_dflash_target_hidden"] = target_hidden
            batch["_dflash_block_output_ids"] = boi
            batch["_dflash_block_targets"] = bt
            batch["_dflash_block_mask"] = bm

        target_hidden = batch.pop("_dflash_target_hidden").to(device)
        anchor_positions = anchor_positions.to(device)
        block_keep_mask = block_keep_mask.to(device)
        block_output_ids = batch.pop("_dflash_block_output_ids")
        block_targets = batch.pop("_dflash_block_targets")
        block_mask = batch.pop("_dflash_block_mask")

        B = block_output_ids.size(0)
        N = anchor_positions.shape[1]
        # Pad the target context up to the fixed sequence length so Q_LEN/KV_LEN
        # are constant across every step (the collator pads each batch to its own
        # max, which would otherwise keep changing KV_LEN and recompile the
        # FlexAttention kernel each step). The block-diagonal mask only attends to
        # kv_idx < anchor < valid_len, so the zero-padded tail is never read —
        # loss-neutral, purely a shape stabiliser.
        if self.fixed_ctx_len and target_hidden.shape[1] < self.fixed_ctx_len:
            pad_n = self.fixed_ctx_len - target_hidden.shape[1]
            pad = target_hidden.new_zeros(target_hidden.shape[0], pad_n, target_hidden.shape[2])
            target_hidden = torch.cat([target_hidden, pad], dim=1)
        # ctx_len is now the fixed sequence length → FlexAttention compiles once.
        ctx_len = target_hidden.shape[1]
        noise_embedding = self.target_embed(block_output_ids)  # [B, N*block_size, dim]

        # Per-sample position IDs: shared context positions then each block's own
        # anchor range (RoPE correctness). anchor_positions is [B, N], so block
        # positions differ per sample — no broadcast.
        ctx_pos = torch.arange(ctx_len, device=device).unsqueeze(0).expand(B, -1)  # [B, ctx_len]
        blk_off = torch.arange(self.block_size, device=device).view(1, 1, -1)  # [1, 1, block_size]
        block_pos = (anchor_positions.unsqueeze(-1) + blk_off).reshape(B, N * self.block_size)  # [B, N*block_size]
        position_ids = torch.cat([ctx_pos, block_pos], dim=1)  # [B, ctx_len + N*block_size]

        # Sparse block-diagonal attention mask. For N=1 with the SDPA backend
        # we can skip the mask — the context-prefix slicing in
        # _run_target_forward already prevents post-anchor context leakage. For
        # FlexAttention we always build a BlockMask so the dispatcher gets the
        # expected type. anchor_positions/block_keep_mask are already per-sample
        # [B, N], so the mask is per-sample with no broadcast.
        attn_mask = None
        if N > 1 or self.attention_backend == "flex_attention":
            from nemo_automodel.components.attention.dflash_mask import (
                create_dflash_block_mask,
                create_dflash_sdpa_mask,
            )

            if self.attention_backend == "flex_attention":
                attn_mask = create_dflash_block_mask(
                    anchor_positions=anchor_positions,
                    block_keep_mask=block_keep_mask,
                    ctx_len=ctx_len,
                    block_size=self.block_size,
                    device=device,
                )
            else:
                attn_mask = create_dflash_sdpa_mask(
                    anchor_positions=anchor_positions,
                    block_keep_mask=block_keep_mask,
                    ctx_len=ctx_len,
                    block_size=self.block_size,
                    device=device,
                    dtype=noise_embedding.dtype,
                )

        draft = recipe.model_parts[0]
        sync_ctx = (
            get_sync_ctx(
                draft,
                idx == num_batches - 1,
                defer_fsdp_grad_sync=getattr(recipe.distributed_config, "defer_fsdp_grad_sync", True),
            )
            if is_train
            else nullcontext()
        )
        autocast_dtype = getattr(recipe.distributed_config, "autocast_dtype", None)
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=autocast_dtype) if autocast_dtype is not None else nullcontext()
        )
        te_ctx = recipe.te_quantization.maybe_te_autocast() if recipe.te_quantization is not None else nullcontext()
        cp_sharder = ContextParallelSharder(None, recipe.device_mesh, {})
        train_ctx, _ = cp_sharder.shard({})

        with train_ctx(), sync_ctx, te_ctx, autocast_ctx:
            draft_kwargs = dict(
                target_hidden=target_hidden,
                noise_embedding=noise_embedding,
                position_ids=position_ids,
                use_cache=False,
                is_causal=False,
            )
            if attn_mask is not None:
                draft_kwargs["attention_mask"] = attn_mask

            draft_hidden = draft(**draft_kwargs)
            if not torch.is_tensor(draft_hidden):
                draft_hidden = getattr(draft_hidden, "last_hidden_state", draft_hidden[0])

            # Extract predicted positions (skip the anchor token at index 0 of each
            # block). draft_hidden: [B, N*block_size, dim] → [B, N, block_size-1, dim].
            # The [B, N, k] block layout is kept (not flattened) so the loss's
            # per-block confidence reset is structural.
            k = self.block_size - 1
            pred = draft_hidden.view(B, N, self.block_size, -1)[:, :, 1:, :]  # [B, N, k, dim]
            block_targets = block_targets.view(B, N, k)
            block_mask = block_mask.view(B, N, k)
            if self.use_fused_linear_ce:
                # Fuse the LM-head projection into the CE — avoids materialising
                # the [B, N, k, vocab] logits tensor (the main OOM source at large
                # N on a full-vocab target).
                loss_result = self.dflash_loss_fn.forward_fused(
                    hidden=pred,
                    lm_head_weight=self.target_head.weight,
                    target_ids=block_targets,
                    block_mask=block_mask,
                    num_tokens=num_diffusion_tokens,
                    lm_head_bias=getattr(self.target_head, "bias", None),
                    total_blocks=self.num_blocks_per_sample,
                )
            else:
                logits = self.target_head(pred)
                loss_result = self.dflash_loss_fn(
                    logits=logits,
                    target_ids=block_targets,
                    block_mask=block_mask,
                    num_tokens=num_diffusion_tokens,
                    total_blocks=self.num_blocks_per_sample,
                )
            microbatch_loss = loss_result.total_loss
            loss_buffer.append(microbatch_loss.detach().clone())
            recipe._dllm_loss_buffer.append(loss_result.dllm_loss)
            if loss_result.draft_correct_per_pos is not None:
                recipe._dflash_correct_per_pos_buffer.append(loss_result.draft_correct_per_pos.detach())
                recipe._dflash_count_per_pos_buffer.append(loss_result.draft_count_per_pos.detach())

            if is_train:
                (microbatch_loss * recipe._get_dp_group_size(include_cp=True)).backward()


class BlockDiffusionStrategy(DLLMStrategy):
    """Strategy for ``diffusion_gemma`` block-diffusion SFT (single-turn v1).

    - Loss: :class:`BlockDiffusionCrossEntropyLoss` (flat CE, no ``1/p``, no AR).
    - Corruption: :func:`corrupt_uniform_random` — per-block ``t~U(eps,1)``,
      supervised positions replaced with uniform random vocab tokens (no
      ``[MASK]``). Requires ``vocab_size`` (see :meth:`create_loss_fn`).
    - Normalization: ``"supervised"`` (denominator = all supervised canvas-token
      count, matching Google's all-canvas loss support — NOT corrupted-only).
    - Batch: the encoder sees the **clean full sequence** (prompt + response);
      the decoder canvas is the **noised response region only**, sliced and the
      block-causal mask built by ``DiffusionGemmaSFTRecipe`` (the recipe owns
      the response-window construction because it also needs the sliced loss
      tensors). :meth:`prepare_batch` only assigns the encoder input and the
      full noised sequence; :meth:`split_prompt_response` gives the per-example
      prompt boundary the recipe slices on.

    v1 is **single-turn only**: multi-turn ``ChatDataset`` ``loss_mask`` is
    ``0..0 1..1 0..0 1..1`` (not a contiguous suffix), so the prompt|response
    split is ill-defined. Interleaved multi-turn masking is deferred.
    """

    def __init__(self) -> None:
        # vocab_size is needed by corrupt_uniform_random but is not part of the
        # apply_corruption ABC signature (which passes mask_token_id, unused
        # here). It is captured from the dllm config in create_loss_fn, which the
        # recipe always calls during setup before any corruption runs.
        self._vocab_size: int | None = None

    @property
    def normalization_mode(self) -> str:
        # "supervised": denominator = ALL supervised canvas tokens (corrupted +
        # uncorrupted), matching Google's all-canvas loss support. Was "noise"
        # (corrupted-only) — the loss-support bug.
        return "supervised"

    def create_loss_fn(self, dllm_cfg: dict) -> nn.Module:
        vocab_size = dllm_cfg.get("vocab_size", None)
        if vocab_size is not None:
            self._vocab_size = int(vocab_size)
        return BlockDiffusionCrossEntropyLoss()

    def apply_corruption(
        self, input_ids, loss_mask, mask_token_id, *, eps, block_size, half_life_ratio, generator=None
    ):
        if self._vocab_size is None:
            raise ValueError(
                "BlockDiffusionStrategy requires dllm.vocab_size to be set in the config "
                "(uniform random-token corruption samples replacements over [0, vocab_size); "
                "there is no mask_token_id)."
            )
        # One corruption level t per example (block_size=None), matching Google's
        # scheme: a single canvas is scored per step, so per-block t is moot.
        return corrupt_uniform_random(
            input_ids,
            loss_mask,
            self._vocab_size,
            block_size=None,
            eps=eps,
            generator=generator,
        )

    @staticmethod
    def split_prompt_response(
        input_ids: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-turn boundary: prefix length(s) and a per-position response mask.

        Returns ``(prefix_lengths, response_mask)`` where ``prefix_lengths[b]`` is
        the index of the first supervised (``loss_mask == 1``) position in row
        ``b`` (the start of the response) and ``response_mask`` is the boolean
        mask of response positions (``position >= prefix_length``). Used by the
        ``_forward_backward_step`` override to build ``canvas_ids`` and the
        block-causal mask's ``prefix_lengths``.

        Single-turn assumption: ``loss_mask`` is a single contiguous suffix.
        """
        lm = loss_mask.bool()
        has_sup = lm.any(dim=1)
        first_sup = torch.argmax(lm.int(), dim=1)  # first True index; 0 if none
        # Rows with no supervised token: treat the whole row as prompt.
        prefix_lengths = torch.where(has_sup, first_sup, torch.full_like(first_sup, input_ids.shape[1]))
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)[None, :]
        response_mask = positions >= prefix_lengths[:, None]
        return prefix_lengths, response_mask

    def prepare_batch(self, batch, noisy_input_ids, noise_mask, clean_input_ids):
        # Encoder sees the CLEAN full sequence (prompt + response); the decoder
        # canvas is the noised sequence. Bidirectional model -> drop attention_mask.
        # ``DiffusionGemmaSFTRecipe._forward_backward_step`` then slices
        # ``canvas_ids`` (and the matching loss tensors) to the response region
        # and builds the block-causal ``decoder_attention_mask`` — that slicing
        # lives in the recipe because it must also reshape the loss tensors,
        # which are not visible here.
        batch["input_ids"] = clean_input_ids
        batch["canvas_ids"] = noisy_input_ids
        batch.pop("attention_mask", None)
        batch.pop("use_cache", None)
        return batch


DLLM_STRATEGIES: Dict[str, type] = {
    "mdlm": MDLMStrategy,
    "scdd": SCDDStrategy,
    "hybrid": HybridStrategy,
    "idlm": IDLMStrategy,
    "uno": UnoStrategy,
    "dflash": DFlashStrategy,
    "block_diffusion": BlockDiffusionStrategy,
}


def get_dllm_strategy(mode: str) -> DLLMStrategy:
    """Look up and instantiate a dLLM strategy by mode name.

    Raises:
        ValueError: If *mode* is not registered in :data:`DLLM_STRATEGIES`.
    """
    cls = DLLM_STRATEGIES.get(mode)
    if cls is None:
        raise ValueError(f"Unknown dllm.mode: {mode!r}. Available: {sorted(DLLM_STRATEGIES)}")
    return cls()
