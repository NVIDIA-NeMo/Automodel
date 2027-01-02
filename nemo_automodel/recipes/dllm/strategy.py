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

import bisect
import logging
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Dict, Tuple

import torch
import torch.nn as nn
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from nemo_automodel.components._peft.lora import lora_token_gate
from nemo_automodel.components.attention.idlm_mask import (
    create_idlm_block_mask,
    create_idlm_sdpa_mask,
)
from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.datasets.dllm.corruption import (
    corrupt_all_masked,
    corrupt_blockwise,
    corrupt_mix,
    corrupt_uniform,
    corrupt_uniform_random,
)
from nemo_automodel.components.datasets.llm.chat_dataset import ChatDataset
from nemo_automodel.components.distributed.config import FSDP2Config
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
    UnoPlusDistillLoss,
    UnoPlusHeads,
    scdd_schedule,
)
from nemo_automodel.components.models.lafa.config import LafaConfig, LafaFlowSettings
from nemo_automodel.components.models.lafa.data_checks import check_lafa_data_settings
from nemo_automodel.components.models.lafa.loss import (
    LafaLoss,
    LafaLossSums,
    add_loss_sums,
    count_lafa_tokens,
    lafa_flow_mask,
)
from nemo_automodel.components.models.lafa.model import LafaForCausalLM, LafaOutput
from nemo_automodel.components.models.lafa.sampling import (
    LafaFitDraw,
    LafaFlowDraw,
    draw_fit_inputs,
    draw_flow_inputs,
    self_condition_this_step,
)
from nemo_automodel.components.models.lafa.settings import (
    LafaModelSettings,
    LafaTrainingSettings,
    check_lafa_flow_settings,
)
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper
from nemo_automodel.components.models.lafa.warper_fit import LafaMicroBatch, update_time_warper
from nemo_automodel.recipes.dllm.lafa_settings import check_dllm_keys, read_training_settings

if TYPE_CHECKING:
    # train_lafa imports this module.
    from nemo_automodel.recipes.dllm.train_lafa import LafaSFTRecipe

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

    def create_loss_fn(self, dllm_cfg: dict) -> nn.Module:
        self.block_size = int(dllm_cfg.get("block_length", 1))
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
            block_mask = create_idlm_block_mask(L, self.block_size, attn, device=device)
        else:
            # Build the additive mask in the dtype attention runs in (autocast, else the FSDP2 mixed-precision
            # param dtype): an fp32 mask is not cast for us when ``mp_policy.cast_forward_inputs`` is off.
            mp_policy = getattr(recipe.distributed_config, "mp_policy", None)
            mask_dtype = autocast_dtype or getattr(mp_policy, "param_dtype", None) or torch.float32
            block_mask = create_idlm_sdpa_mask(L, self.block_size, attn, device=device, dtype=mask_dtype)

        with train_ctx(), sync_ctx, te_ctx, autocast_ctx, self._forward_context(model, noisy_input_ids, noise_mask):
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
            if loss_result.draft_correct_per_pos is not None:
                recipe._dflash_correct_per_pos_buffer.append(loss_result.draft_correct_per_pos.detach())
                recipe._dflash_count_per_pos_buffer.append(loss_result.draft_count_per_pos.detach())

            if is_train:
                (microbatch_loss * recipe._get_dp_group_size(include_cp=True)).backward()

    def _forward_context(
        self, model: nn.Module, noisy_input_ids: torch.Tensor, noise_mask: torch.Tensor
    ) -> AbstractContextManager:
        """Context entered around the ``[x_t | x_0]`` forward and backward; none for I-DLM.

        Args:
            model: The trained model part.
            noisy_input_ids: Tensor of shape [batch, sequence] holding the ``x_t`` copy.
            noise_mask: Bool Tensor of shape [batch, sequence] marking the corrupted positions of ``x_t``.

        Returns:
            A context manager covering both the forward and the backward pass.
        """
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


class UnoStrategy(IDLMStrategy):
    """Strategy for Uno diffusion-adapter training (Sahoo et al., 2026; arXiv:2609.04010).

    Trains a LoRA adapter on a frozen AR model so that, with the adapter on, the model drafts a block
    of tokens in parallel that the adapter-off model verifies losslessly. Built on the I-DLM ``[x_t | x_0]``
    layout and mask:

    - Corruption: every supervised (response) token in ``x_t`` is replaced by a uniform random id in
      ``[0, max(input_ids) + 1)`` over the microbatch (noise rate 1) — :func:`corrupt_uniform_random`
      with ``eps=1``.
    - Forward: the LoRA adapter is gated on for the ``x_t`` half only
      (:func:`~nemo_automodel.components._peft.lora.lora_token_gate`), so the ``x_0`` half is the frozen AR teacher in the same forward.
    - Loss: :class:`UnoDistillLoss` (total variation, optional reverse KL) between the two halves.
    - Block size: fixed ``dllm.block_length``, or an increasing block-size curriculum
      ``dllm.block_curriculum``: ``tokens_per_step`` plus ``stages`` of
      ``{block_size, tokens}``; a stage ends at optimizer step ``cumulative_tokens // tokens_per_step``.
      The stage is a pure function of the optimizer step, so resume works at any step.

    Requires a ``peft:`` LoRA config on the model.
    """

    def __init__(self):
        super().__init__()
        self._noise_high: int | None = None
        # Block-size curriculum as parallel lists: stage i covers optimizer steps
        # [_stage_end_steps[i - 1], _stage_end_steps[i]) with block size _stage_block_sizes[i].
        self._stage_end_steps: list[int] = []
        self._stage_block_sizes: list[int] = []
        self._tokens_per_step: int | None = None

    def create_loss_fn(self, dllm_cfg: dict) -> nn.Module:
        self._parse_block_config(dllm_cfg)
        return UnoDistillLoss(
            tv_weight=float(dllm_cfg.get("tv_weight", 1.0)),
            kl_weight=float(dllm_cfg.get("kl_weight", 0.0)),
            chunk_size=dllm_cfg.get("loss_chunk_size", 1024),
        )

    def _parse_block_config(self, dllm_cfg: dict) -> None:
        """Read the fixed ``dllm.block_length`` or the ``dllm.block_curriculum``."""
        self.block_size = int(dllm_cfg.get("block_length", 1))
        curriculum = dllm_cfg.get("block_curriculum", None)
        if curriculum is not None:
            if dllm_cfg.get("block_length", None) is not None:
                raise ValueError("Set either dllm.block_length or dllm.block_curriculum, not both.")
            self._parse_block_curriculum(curriculum)
            self.block_size = self._stage_block_sizes[0]

    def _parse_block_curriculum(self, curriculum) -> None:
        """Validate the curriculum and record each stage's end step.

        Block sizes must strictly increase and every stage must span at least one optimizer step.
        """
        tokens_per_step = int(curriculum.get("tokens_per_step", 0))
        if tokens_per_step <= 0:
            raise ValueError("dllm.block_curriculum.tokens_per_step must be a positive integer.")
        stages = curriculum.get("stages", None)
        if not stages:
            raise ValueError("dllm.block_curriculum.stages must be a non-empty list of {block_size, tokens}.")
        cumulative_tokens, previous_end, previous_block = 0, 0, 0
        for stage in stages:
            block_size, tokens = int(stage.get("block_size", 0)), int(stage.get("tokens", 0))
            if block_size <= 0 or tokens <= 0:
                raise ValueError(f"Curriculum stage {stage} needs positive block_size and tokens.")
            if block_size <= previous_block:
                raise ValueError("Curriculum block sizes must be strictly increasing.")
            cumulative_tokens += tokens
            end_step = cumulative_tokens // tokens_per_step
            if end_step <= previous_end:
                raise ValueError(f"Curriculum stage block_size={block_size} is shorter than one step.")
            self._stage_end_steps.append(end_step)
            self._stage_block_sizes.append(block_size)
            previous_end, previous_block = end_step, block_size
        self._tokens_per_step = tokens_per_step

    def setup_extra(self, recipe) -> None:
        """Run the I-DLM checks, then check the adapter setup and the curriculum budget.

        Uno has no mask token, so a missing ``dllm.mask_token_id`` gets a harmless placeholder (as the
        block-diffusion recipe does) to satisfy the shared checks. The token-gated adapter needs a plain
        LoRA ``peft:`` config without DoRA and ``tp_size == 1``. ``tokens_per_step`` must equal
        ``step_scheduler.global_batch_size * dataset.seq_length`` or every stage boundary lands on the wrong
        step; a ``max_steps`` other than the last stage's end step truncates the curriculum or trains past it
        at the final block size.
        """
        if recipe.mask_token_id is None:
            recipe.mask_token_id = 0
        super().setup_extra(recipe)
        if recipe.peft_config is None:
            raise ValueError("Uno trains a token-gated LoRA adapter; add a `peft:` LoRA config.")
        if recipe.peft_config.use_dora:
            raise ValueError("Uno does not support DoRA (peft.use_dora must be false).")
        if getattr(recipe.distributed_config, "tp_size", 1) > 1:
            raise ValueError("Uno does not support tensor parallelism (tp_size must be 1).")
        if not self._stage_end_steps:
            return
        expected = int(recipe.cfg.get("step_scheduler.global_batch_size")) * int(recipe.cfg.get("dataset.seq_length"))
        if self._tokens_per_step != expected:
            raise ValueError(
                f"dllm.block_curriculum.tokens_per_step={self._tokens_per_step} must equal "
                f"step_scheduler.global_batch_size * dataset.seq_length = {expected}."
            )
        if recipe.step_scheduler.max_steps != self._stage_end_steps[-1]:
            logger.warning(
                "step_scheduler.max_steps=%d differs from the block curriculum's last stage end step %d.",
                recipe.step_scheduler.max_steps,
                self._stage_end_steps[-1],
            )

    def pre_step(self, recipe, batches) -> tuple[int, int]:
        """Pick the curriculum block size for this step, then corrupt every microbatch.

        Args:
            recipe: The dLLM recipe (reads ``step_scheduler.step`` and ``_apply_corruption``).
            batches: Microbatch dicts whose ``input_ids`` and ``loss_mask`` are Tensors of shape
                [batch, sequence]; each gains ``_noisy_input_ids``, ``_noise_mask``, ``_p_mask`` and
                ``_clean_input_ids`` of the same shape.

        Returns:
            ``(num_noise_tokens, num_supervised_tokens)`` raw local counts.
        """
        if self._stage_end_steps:
            # Steps past the last stage keep its block size.
            step = min(int(recipe.step_scheduler.step), self._stage_end_steps[-1] - 1)
            block_size = self._stage_block_sizes[bisect.bisect_right(self._stage_end_steps, step)]
            if block_size != self.block_size:
                logger.info("Uno block-size curriculum: step %d uses block_size=%d", step, block_size)
            self.block_size = block_size
        num_noise = 0
        num_supervised = 0
        for microbatch_idx, batch in enumerate(batches):
            self._noise_high = self._noise_high_for(batch["input_ids"])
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

    def _noise_high_for(self, input_ids: torch.Tensor) -> int:
        """Exclusive upper bound of the replacement ids: ``max(input_ids) + 1`` over the microbatch."""
        return int(input_ids.max()) + 1

    def apply_corruption(
        self, input_ids, loss_mask, mask_token_id, *, eps, block_size, half_life_ratio, generator=None
    ):
        """Replace every supervised token with a uniform random id in ``[0, max(microbatch) + 1)``.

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
        self, model: nn.Module, noisy_input_ids: torch.Tensor, noise_mask: torch.Tensor
    ) -> AbstractContextManager:
        """Gate the LoRA adapter on for the ``x_t`` half of the ``[x_t | x_0]`` sequence.

        Args:
            model: The LoRA-patched model part.
            noisy_input_ids: Tensor of shape [batch, sequence] holding the ``x_t`` copy.
            noise_mask: Unused; Uno gates the whole ``x_t`` copy.

        Returns:
            :func:`lora_token_gate` context with a bool gate of shape [batch, 2 * sequence].
        """
        noisy_half = torch.ones_like(noisy_input_ids, dtype=torch.bool)
        gate = torch.cat([noisy_half, torch.zeros_like(noisy_half)], dim=1)
        return lora_token_gate(model, gate)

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


class UnoPlusStrategy(UnoStrategy):
    """Strategy for Uno-Plus adapter training (https://github.com/MBZUAI-IFM/uno-plus).

    Uno-Plus trains the Uno adapter together with a causal rectifier and a confidence head
    (:class:`UnoPlusHeads`), following the Uno-Plus reference trainer (``xllm/training/dense.py``).
    It differs from :class:`UnoStrategy` as follows:

    - The adapter is gated on for the noisy response tokens only; prompt tokens in ``x_t`` run the base path.
    - Replacement tokens are drawn uniformly from the full vocabulary.
    - The rectifier correction is added to the draft logits at position ``i`` when token ``i + 1`` is supervised
      and ``i`` is not the last position of its block. The confidence head learns ``1 - TV / 2`` on the rows whose
      next token is supervised. See :class:`UnoPlusDistillLoss`.
    - The optimizer state and the LR schedule, warmup included, restart at every block-curriculum stage.
    - Losses are per-microbatch means, averaged over microbatches and data-parallel ranks.

    The heads are attached to the model as ``uno_plus_heads`` (sharded like the model under FSDP2), so they are
    trained, clipped and checkpointed with the adapter. ``draft_acc_k{k}`` logs the acceptance probability
    ``1 - TV / 2`` at block offset ``k - 1``.
    """

    def __init__(self):
        super().__init__()
        self.heads: UnoPlusHeads | None = None
        self._rectifier_rank = 256
        self._num_microbatches = 1
        self._last_restart_step: int | None = None
        self._lm_head_input: torch.Tensor | None = None

    def create_loss_fn(self, dllm_cfg: dict) -> nn.Module:
        self._parse_block_config(dllm_cfg)
        self._rectifier_rank = int(dllm_cfg.get("rectifier_rank", 256))
        return UnoPlusDistillLoss(
            confidence_weight=float(dllm_cfg.get("confidence_weight", 1.0)),
            chunk_size=dllm_cfg.get("loss_chunk_size", 1024),
        )

    def setup_extra(self, recipe) -> None:
        """Run the Uno checks, then attach the heads to the model and add them to the optimizer."""
        super().setup_extra(recipe)
        model = recipe.model_parts[0]
        config = model.config
        self.heads = UnoPlusHeads(
            config.vocab_size, config.hidden_size, self._rectifier_rank, seed=int(recipe.cfg.get("seed", 42))
        ).to(recipe.dist_env.device)
        trained = next(p for p in model.parameters() if p.requires_grad)
        if isinstance(trained, DTensor):
            fully_shard(self.heads, mesh=trained.device_mesh, mp_policy=recipe.distributed_config.mp_policy)
        model.uno_plus_heads = self.heads
        recipe.optimizer[0].add_param_group({"params": list(self.heads.parameters())})
        for scheduler in recipe.lr_scheduler or []:
            scheduler.step(0)  # sets the scheduled LR on the new group too

    def pre_step(self, recipe, batches) -> tuple[int, int]:
        """Restart the optimizer at a curriculum stage boundary, then pick the block size and corrupt."""
        step = int(recipe.step_scheduler.step)
        if step in self._stage_end_steps[:-1] and step != self._last_restart_step:
            logger.info("Uno-Plus: restarting the optimizer state and LR schedule at step %d", step)
            for optimizer in recipe.optimizer:
                optimizer.state.clear()
            for scheduler in recipe.lr_scheduler or []:
                scheduler.num_steps = 0
                scheduler.step(0)
            self._last_restart_step = step
        self._num_microbatches = len(batches)
        return super().pre_step(recipe, batches)

    def _noise_high_for(self, input_ids: torch.Tensor) -> int:
        """Exclusive upper bound of the replacement ids: the vocabulary size.

        Args:
            input_ids: Unused; Tensor of shape [batch, sequence].
        """
        return self.heads.markov_w1.num_embeddings

    def _forward_context(
        self, model: nn.Module, noisy_input_ids: torch.Tensor, noise_mask: torch.Tensor
    ) -> AbstractContextManager:
        """Gate the adapter on for the noisy response tokens and capture the LM-head input for the heads.

        Args:
            model: The LoRA-patched model part.
            noisy_input_ids: Tensor of shape [batch, sequence] holding the ``x_t`` copy.
            noise_mask: Bool Tensor of shape [batch, sequence] marking the corrupted response tokens of ``x_t``.

        Returns:
            A context covering the forward and backward that installs the gate of shape [batch, 2 * sequence]
            and the LM-head input hook.
        """
        stack = ExitStack()
        stack.enter_context(lora_token_gate(model, torch.cat([noise_mask, torch.zeros_like(noise_mask)], dim=1)))
        handle = model.get_output_embeddings().register_forward_pre_hook(self._capture_lm_head_input)
        stack.callback(handle.remove)
        return stack

    def _capture_lm_head_input(self, module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        """Forward pre-hook on the LM head.

        Args:
            module: The LM head.
            args: Its positional inputs; ``args[0]`` is the final normalized hidden state, Tensor of shape
                [batch, 2 * sequence, hidden].
        """
        self._lm_head_input = args[0]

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
        """Select the response rows of both halves and score them with :class:`UnoPlusDistillLoss`.

        Args and return value as in :meth:`IDLMStrategy._compute_loss`; ``num_diffusion_tokens`` is unused
        because Uno-Plus averages over each microbatch's own response rows.
        """
        rows = noise_mask.bool() & valid_mask.bool()
        next_supervised = torch.nn.functional.pad(rows[:, 1:], (0, 1))[rows]
        block_positions = (torch.arange(seq_len, device=rows.device) % self.block_size).expand_as(rows)[rows]
        correction, confidence_logits = self.heads(self._lm_head_input[:, :seq_len][rows], clean_input_ids[rows])
        self._lm_head_input = None
        return recipe.dllm_loss_fn(
            logits[:, :seq_len][rows],
            logits[:, seq_len:][rows].detach(),
            correction,
            next_supervised & (block_positions != self.block_size - 1),
            confidence_logits,
            next_supervised,
            block_positions,
            block_size=self.block_size,
            loss_scale=1.0 / (self._num_microbatches * recipe._get_dp_group_size(include_cp=True)),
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


class LafaStrategy(DLLMStrategy):
    """Strategy for Lafa: block-wise flow matching in embedding space (:class:`LafaForCausalLM`).

    - Corruption: each answer position's embedding becomes ``(1 - t) * noise + t * clean``; prompt and padding stay
      clean. The model interpolates; this strategy draws the Gaussian ``noise``, of standard deviation
      ``noise_sigma * noise_scale_mult``, and the flow time ``t``: one uniform time per block before
      ``dllm.time_warp_start_step``, then one quantile per block that the time warper maps to each position's time.
      Each sample draws from a generator the recipe seeds by the step and the sample's place in the global batch, and
      each micro-batch samples the warper as it stands then.
    - Forward: the model packs ``[clean | noisy]`` into one pass. On a training step whose seeded coin comes up, a
      no-grad self-conditioning pass runs first; the coin is the original's, the same on every rank.
    - Loss: :class:`LafaLoss`. ``"noise"`` normalization: the flow losses divide by the step's flow tokens (answer
      positions whose whole block is answer), the AR loss by its targets (answer positions after a sequence's first).
    - Time warper: after each training micro-batch's backward, its EMA histograms are updated from observed flow
      losses. With ``dllm.warp_uniform_est``, on every ``warp_est_every``-th step each micro-batch runs
      ``warp_est_samples`` extra no-grad forwards at uniform anchor times; otherwise the micro-batch's own losses are
      used. Every rank updates every micro-batch, in the same order, since the update reduces over the data-parallel
      group.

    Training settings are the checkpoint's ``flow_config``, overridden by the ``dllm`` section; setup logs them and
    warns where the two differ. A run that starts from a saved time warper warps from step 0 unless
    ``dllm.time_warp_start_step`` says otherwise. The block size, the noise scale, the self-conditioning layers and the
    warper's shape come from the model. Needs ``LafaSFTRecipe``, which builds the time warper before the checkpoint
    loads and seeds the draws, FSDP2, and no context parallelism.
    """

    def __init__(self, time_warper: LafaTimeWarper | None = None) -> None:
        """Keep the recipe's time warper.

        Args:
            time_warper: The warper ``LafaSFTRecipe`` built, which the strategy samples and updates in place; None
                when another recipe created the strategy, which :meth:`setup_extra` refuses.
        """
        self._time_warper = time_warper
        self._training = LafaTrainingSettings.from_flow(LafaFlowSettings())
        self._loss_fn: LafaLoss | None = None
        self._dllm_cfg: dict = {}
        self._model_settings: LafaModelSettings | None = None
        self._loss_sums: LafaLossSums | None = None

    @property
    def normalization_mode(self) -> str:
        """``"noise"``: the flow losses divide by the step's flow tokens."""
        return "noise"

    @property
    def time_warp_start_step(self) -> int:
        """The first step that samples the time warper, as :meth:`setup_extra` resolved it."""
        return self._training.time_warp_start_step

    def create_loss_fn(self, dllm_cfg: dict) -> nn.Module:
        """Read Lafa's training settings from the ``dllm`` section and build :class:`LafaLoss`.

        The model is not known yet, so a key left out takes the original's default here; :meth:`setup_extra` reads the
        section again with the checkpoint's ``flow_config`` as the defaults and rebuilds the loss.

        Keys: ``flow_ce_weight``, ``flow_ce_enable``, ``ar_loss``,
        ``ar_loss_weight``, ``denoise_mse_weight``, ``sc_drop_rate``, ``time_warp_start_step``,
        ``warp_uniform_est``, ``warp_est_every`` and ``warp_est_samples``.

        Args:
            dllm_cfg: The ``dllm`` section.

        Returns:
            The loss module.

        Raises:
            ValueError: If the section has a key Lafa does not read.
        """
        check_dllm_keys(dllm_cfg.to_dict() if isinstance(dllm_cfg, ConfigNode) else dllm_cfg)
        self._dllm_cfg = dllm_cfg
        self._training = read_training_settings(dllm_cfg)
        return self._build_loss()

    def _build_loss(self) -> LafaLoss:
        self._loss_fn = LafaLoss(
            flow_ce_weight=self._training.flow_ce_weight,
            flow_ce_enable=self._training.flow_ce_enable,
            ar_loss=self._training.ar_loss,
            ar_loss_weight=self._training.ar_loss_weight,
            denoise_mse_weight=self._training.denoise_mse_weight,
        )
        return self._loss_fn

    def _resolve_training(self, recipe: LafaSFTRecipe, flow: LafaFlowSettings) -> None:
        """Take the checkpoint's ``flow_config`` as the default of each training key, and rebuild the loss."""
        training = read_training_settings(self._dllm_cfg, flow)
        differences = training.differences(LafaTrainingSettings.from_flow(flow))
        if differences:
            logger.warning(
                "The dllm section's Lafa training settings differ from the checkpoint's flow_config; the dllm "
                "section's are used:\n  %s",
                "\n  ".join(differences),
            )
        # A loaded warper already holds a learned schedule, so warping starts at once.
        if self._dllm_cfg.get("time_warp_start_step", None) is None and recipe.starting_warper_file is not None:
            training = replace(training, time_warp_start_step=0)
        logger.info("Lafa training settings: %s", ", ".join(f"{k}={v!r}" for k, v in asdict(training).items()))
        self._training = training
        recipe.dllm_loss_fn = self._build_loss()

    def setup_extra(self, recipe: LafaSFTRecipe) -> None:
        """Check the model and the parallel setup, and read the model's flow settings.

        Lafa has no mask token, so a missing ``dllm.mask_token_id`` gets a placeholder, which nothing reads, to
        satisfy the recipe's check. A ``dllm`` training key that differs from the checkpoint's ``flow_config`` is
        logged as a warning: the ``dllm`` value is used, which is deliberate when fine-tuning with other settings. A key
        the section leaves out takes the checkpoint's value.

        Args:
            recipe: The ``LafaSFTRecipe``.

        Raises:
            ValueError: If the model is not one :class:`LafaForCausalLM`, its flow settings freeze the embedding or the
                LM head, a data setting would mistrain it (:func:`check_lafa_data_settings`), the distributed strategy is
                not FSDP2, context parallelism is on, the run has a ``peft:`` section, a parameter group has a
                multiplier but the run has no scheduler, or the recipe gave no time warper.
            NotImplementedError: If the model's time warper is shared by the block positions, which is not ported.
        """
        if recipe.mask_token_id is None:
            recipe.mask_token_id = 0
        model = recipe.model_parts[0]
        if len(recipe.model_parts) != 1 or not isinstance(model, LafaForCausalLM):
            raise ValueError(
                f"dllm.mode lafa trains one LafaForCausalLM, got {[type(m).__name__ for m in recipe.model_parts]}."
            )
        config = model.config
        if not isinstance(config, LafaConfig):
            raise ValueError(f"A LafaForCausalLM has a LafaConfig, got {type(config).__name__}.")
        flow = model.flow
        check_lafa_flow_settings(flow)
        self._check_data(recipe, flow.bd_size)
        distributed_config = recipe.distributed_config
        if not isinstance(distributed_config, FSDP2Config):
            raise ValueError(
                f"Lafa trains with FSDP2 (distributed.strategy: fsdp2), got {type(distributed_config).__name__}."
            )
        if recipe._get_cp_group_size() > 1:
            raise ValueError("Lafa does not support context parallelism (cp_size must be 1).")
        if recipe.peft_config is not None:
            raise ValueError("dllm.mode lafa does not support LoRA: remove the `peft:` section.")
        # Only the scheduler multiplies a group's lr_mult and wd_mult in; without one the 5x layers would train at 1x.
        if recipe.lr_scheduler is None and any(
            group.get("lr_mult", 1.0) != 1.0 or group.get("wd_mult", 1.0) != 1.0
            for optimizer in recipe.optimizer
            for group in optimizer.param_groups
        ):
            raise ValueError(
                "dllm.mode lafa needs an `lr_scheduler:` section to apply the multipliers of `param_group_overrides`. "
                "For a constant rate, set `lr_decay_style: constant` and `lr_warmup_steps: 0`."
            )
        time_warper = self._time_warper
        if time_warper is None:
            raise ValueError("dllm.mode lafa needs `recipe: LafaSFTRecipe`, which builds the time warper.")
        self._resolve_training(recipe, flow)
        self._model_settings = LafaModelSettings(
            block_size=flow.bd_size,
            hidden_size=config.backbone_config.hidden_size,
            noise_std=float(config.noise_sigma) * flow.noise_scale_mult,
            enable_self_cond=flow.enable_self_cond,
            time_warper=time_warper,
            defer_fsdp_grad_sync=distributed_config.defer_fsdp_grad_sync,
        )

    @staticmethod
    def _check_data(recipe: LafaSFTRecipe, block_size: int) -> None:
        """Gather the recipe's data settings for :func:`check_lafa_data_settings`."""
        loaders = {"training": recipe.dataloader, **{f"validation {k!r}": v for k, v in recipe.val_dataloaders.items()}}
        configs = {
            "training": recipe.cfg.dataloader,
            **{f"validation {k!r}": v for k, v in recipe.cfg.validation_dataloaders.items()},
        }
        seq_length = recipe.cfg.get("dataset.seq_length", None)
        check_lafa_data_settings(
            block_size=block_size,
            pad_block_size=recipe.dllm_pad_block_size,
            supervise_padding=bool(recipe.cfg.get("dllm", {}).get("supervise_padding", False)),
            pad_seq_len_divisible=recipe.dllm_pad_seq_len_divisible,
            seq_length=None if seq_length is None else int(seq_length),
            packed_loaders=[name for name, config in configs.items() if config is not None and config.is_packed],
            header_supervising_datasets=[
                name
                for name, loader in loaders.items()
                if isinstance(loader.dataset, ChatDataset) and not loader.dataset.mask_generation_prompt
            ],
        )

    def _settings(self) -> LafaModelSettings:
        if self._model_settings is None:
            raise RuntimeError("LafaStrategy.setup_extra must run before training.")
        return self._model_settings

    def pre_step(self, recipe: LafaSFTRecipe, batches: list[dict[str, torch.Tensor]]) -> tuple[int, int]:
        """Count the step's flow and AR tokens; the draws happen per micro-batch in :meth:`forward_backward`.

        Args:
            recipe: The ``LafaSFTRecipe``; unused.
            batches: Micro-batch dicts whose ``loss_mask`` is a Tensor of shape [batch, sequence], nonzero at answer
                positions; ``sequence`` is a positive multiple of ``bd_size``.

        Returns:
            ``(num_flow_tokens, num_ar_tokens)``, raw local counts: the answer positions whose whole block is answer,
            and the answer positions after a sequence's first. The recipe reports the second as its supervised tokens.
        """
        return count_lafa_tokens(batches, self._settings().block_size)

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Leave the tokens as they are: Lafa corrupts embeddings, which :meth:`sample_flow` and the model do.

        Required by the abstract interface; the Lafa path never calls it.

        Args:
            input_ids: Token ids, Long Tensor of shape [batch, sequence].
            loss_mask: Tensor of shape [batch, sequence], nonzero at answer positions.

        Returns:
            ``(noisy_input_ids, noise_mask, p_mask)``: ``input_ids`` unchanged, the answer positions as a bool Tensor
            of shape [batch, sequence], and a Float32 Tensor of ones of shape [batch, sequence].
        """
        return input_ids.clone(), loss_mask.bool(), torch.ones(input_ids.shape, device=input_ids.device)

    def prepare_batch(
        self,
        batch: dict[str, torch.Tensor],
        noisy_input_ids: torch.Tensor,
        noise_mask: torch.Tensor,
        clean_input_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return ``batch`` unchanged: Lafa's model takes the clean ``input_ids`` and adds the noise itself.

        Unused on the Lafa path, whose :meth:`forward_backward` builds the model's inputs; kept for the abstract
        interface.

        Args:
            batch: Micro-batch Tensors, each of shape [batch, sequence].
            noisy_input_ids: Long Tensor of shape [batch, sequence].
            noise_mask: Bool Tensor of shape [batch, sequence].
            clean_input_ids: Long Tensor of shape [batch, sequence].

        Returns:
            ``batch``.
        """
        return batch

    def sample_flow(self, input_ids: torch.Tensor, generators: list[torch.Generator], *, step: int) -> LafaFlowDraw:
        """Draw the noise and the flow times of a micro-batch, one sample at a time.

        Per sample, one uniform quantile per block, then the noise. Before ``time_warp_start_step`` the quantile is
        the block's time at every position; from then on the time warper maps it to a time for each position.

        Args:
            input_ids: Token ids, Long Tensor of shape [batch, sequence]; ``sequence`` is a positive multiple of
                ``bd_size``.
            generators: One seeded generator per row, on ``input_ids``' device.
            step: The optimizer step.

        Returns:
            The draws; see :class:`LafaFlowDraw`.

        Raises:
            ValueError: If there is not one generator per row.
        """
        return draw_flow_inputs(
            input_ids,
            generators,
            step=step,
            settings=self._settings(),
            time_warp_start_step=self._training.time_warp_start_step,
        )

    def sample_fit(self, input_ids: torch.Tensor, generators: list[torch.Generator]) -> LafaFitDraw:
        """Draw the inputs of one time-warper estimation forward, one sample at a time.

        Per sample: a uniform time and a random anchor position for each block, then the noise.

        Args:
            input_ids: Token ids, Long Tensor of shape [batch, sequence]; ``sequence`` is a positive multiple of
                ``bd_size``.
            generators: One seeded generator per row, on ``input_ids``' device.

        Returns:
            The draws; see :class:`LafaFitDraw`.

        Raises:
            ValueError: If there is not one generator per row.
        """
        return draw_fit_inputs(input_ids, generators, settings=self._settings())

    def take_loss_sums(self) -> LafaLossSums:
        """Return the loss components summed over the micro-batches since the last call on this rank, and reset them.

        Raises:
            RuntimeError: If no micro-batch has run since the last call.
        """
        sums, self._loss_sums = self._loss_sums, None
        if sums is None:
            raise RuntimeError("No Lafa micro-batch has run since the loss components were last taken.")
        return sums

    def forward_backward(
        self,
        recipe: LafaSFTRecipe,
        idx: int,
        batch: dict,
        *,
        loss_buffer: list,
        num_diffusion_tokens: int,
        num_ar_tokens: int | None = None,
        num_batches: int,
        is_train: bool = True,
    ) -> None:
        """Run one micro-batch: draw ``t`` and the noise, run the model, the loss and its backward, then the warper.

        Args:
            recipe: The ``LafaSFTRecipe``.
            idx: Index of the micro-batch in the step; seeds its draws.
            batch: Micro-batch dict; its ``input_ids`` (Long) and ``loss_mask`` (nonzero at answer positions) are
                Tensors of shape [batch, sequence].
            loss_buffer: Receives the micro-batch's total loss, detached.
            num_diffusion_tokens: The step's flow tokens over every micro-batch and data-parallel rank.
            num_ar_tokens: The step's AR tokens likewise; None divides the AR loss by the micro-batch's own.
            num_batches: Micro-batches in the step.
            is_train: Run self-conditioning, the backward and the warper update; False for validation.
        """
        settings = self._settings()
        loss_fn = self._loss_fn
        if loss_fn is None:
            raise RuntimeError("LafaStrategy.create_loss_fn must run before training.")
        device = recipe.dist_env.device
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        answer_mask = batch["loss_mask"].to(device, non_blocking=True).bool()
        flow_mask = lafa_flow_mask(answer_mask, settings.block_size)
        step = int(recipe.step_scheduler.step)
        draw = self.sample_flow(input_ids, recipe.sample_generators(input_ids, microbatch_idx=idx), step=step)
        self_condition = (
            is_train and settings.enable_self_cond and self_condition_this_step(step, self._training.sc_drop_rate)
        )
        if is_train and settings.enable_self_cond:
            # The coin depends on the step alone, so every rank must log the same value; a divergence here would
            # desynchronize the ranks' collectives.
            logger.debug(
                "Lafa self-conditioning coin: step=%d micro_batch=%d dp_rank=%d -> %s",
                step,
                idx,
                recipe._get_dp_rank(),
                self_condition,
            )

        model = recipe.model_parts[0]
        sync_ctx = (
            get_sync_ctx(model, idx == num_batches - 1, defer_fsdp_grad_sync=settings.defer_fsdp_grad_sync)
            if is_train
            else nullcontext()
        )
        te_ctx = recipe.te_quantization.maybe_te_autocast() if recipe.te_quantization is not None else nullcontext()
        autocast_dtype = recipe._forward_autocast_dtype
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=autocast_dtype) if autocast_dtype is not None else nullcontext()
        )
        with sync_ctx, te_ctx, autocast_ctx:
            output: LafaOutput = model(
                input_ids,
                answer_mask,
                t=draw.t,
                noise=draw.noise,
                self_condition=self_condition,
                expected_embeddings=loss_fn.denoise_mse_weight > 0,
            )
            losses = loss_fn(
                output.logits,
                target_ids=input_ids,
                answer_mask=answer_mask,
                flow_mask=flow_mask,
                clean_embeddings=output.clean_embeddings,
                expected_embeddings=output.expected_embeddings,
                num_flow_tokens=num_diffusion_tokens,
                num_ar_tokens=num_ar_tokens,
            )
            loss_buffer.append(losses.total_loss.detach().clone())
            recipe._dllm_loss_buffer.append(losses.dllm_loss)
            self._loss_sums = add_loss_sums(self._loss_sums, losses)
            if is_train:
                (losses.total_loss * recipe._get_dp_group_size(include_cp=True)).backward()
                # After the backward, so the estimation forwards do not add to the autograd graph's memory.
                update_time_warper(
                    model,
                    LafaMicroBatch(
                        input_ids=input_ids,
                        answer_mask=answer_mask,
                        flow_mask=flow_mask,
                        t=draw.t,
                        token_loss=losses.flow_token_loss,
                    ),
                    step=step,
                    training=self._training,
                    settings=settings,
                    loss_fn=loss_fn,
                    draw_fit=lambda stream: self.sample_fit(
                        input_ids, recipe.sample_generators(input_ids, microbatch_idx=idx, stream=stream)
                    ),
                    process_group=recipe._get_dp_process_group(include_cp=True),
                )


DLLM_STRATEGIES: Dict[str, type] = {
    "mdlm": MDLMStrategy,
    "scdd": SCDDStrategy,
    "hybrid": HybridStrategy,
    "idlm": IDLMStrategy,
    "uno": UnoStrategy,
    "uno_plus": UnoPlusStrategy,
    "dflash": DFlashStrategy,
    "block_diffusion": BlockDiffusionStrategy,
    "lafa": LafaStrategy,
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
