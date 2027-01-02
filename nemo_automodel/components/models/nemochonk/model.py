# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NemoChonk: the Nemotron Shortcut text decoder with the multi-head indexer, loaded from the released weights."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.nemochonk.config import NemoChonkConfig
from nemo_automodel.components.models.nemochonk.state_dict_adapter import NemoChonkStateDictAdapter
from nemo_automodel.components.models.nemotron_shortcut.model import Nemotron4ForConditionalGeneration
from nemo_automodel.components.moe.config import MoEOverrides

logger = logging.getLogger(__name__)


class NemoChonkForCausalLM(Nemotron4ForConditionalGeneration):
    """NemoChonk causal language model, for text and with ``build_vision_tower`` for images and text.

    The layers are the Nemotron Shortcut layers; the configuration selects the multi-head indexer of this checkpoint.
    The released routed experts are packed MXFP4 and are unpacked at load into BF16 parameters, which hold
    every released value exactly; training then updates them in BF16. The vision tower and the projector
    are the Nemotron Shortcut ones; without ``build_vision_tower`` the vision tensors of the checkpoint are not loaded
    and a batch with images is an error.
    """

    @dataclass(frozen=True)
    class ModelCapabilities:
        """Parallelism axes of this class. No pipeline parallelism: the released weights load into one model part."""

        supports_tp: bool = False
        supports_cp: bool = True
        supports_thd: bool = True
        supports_pp: bool = False
        supports_ep: bool = True
        supports_mtp_cp: bool = True
        supports_mtp_cp_pp: bool = False

    def __init__(
        self,
        config: NemoChonkConfig,
        backend: BackendConfig | None = None,
        *,
        moe_overrides: MoEOverrides | None = None,
        logits_dtype: torch.dtype | None = torch.float32,
        build_vision_tower: bool = False,
        mtp_loss_scaling_factor: float = 0.1,
        indexer_loss_coeff: float | None = None,
        indexer_use_sparse_loss: bool = False,
    ) -> None:
        """Build the text decoder and, on request, the vision tower and the projector.

        Args:
            config: Configuration translated from the checkpoint's ``params.json``.
            backend: Kernel choices of the layers; the defaults when None.
            moe_overrides: Optional routing replay switch for the shortcut layers.
            logits_dtype: Dtype of the logits; None keeps the compute dtype.
            build_vision_tower: Build and load the checkpoint's vision tower and projector, for image inputs.
            mtp_loss_scaling_factor: Weight of the summed losses of the multi-token prediction depths.
            indexer_loss_coeff: Must be None or 0: the loss that trains the indexer is not implemented for the
                multi-head indexer, which stays frozen.
            indexer_use_sparse_loss: Unused without the indexer loss.

        Raises:
            NotImplementedError: If ``indexer_loss_coeff`` is set.
        """
        super().__init__(
            config,
            backend,
            moe_overrides=moe_overrides,
            logits_dtype=logits_dtype,
            build_vision_tower=build_vision_tower,
            mtp_loss_scaling_factor=mtp_loss_scaling_factor,
            indexer_loss_coeff=indexer_loss_coeff,
            indexer_use_sparse_loss=indexer_use_sparse_loss,
        )
        if self.backend.enable_hf_state_dict_adapter:
            self.state_dict_adapter = NemoChonkStateDictAdapter(
                config.text_config,
                keep_mtp=self.mtp is not None,
                vision_heads=config.vision_config["num_attention_heads"] if build_vision_tower else None,
            )
        if config.mxfp8_projections:
            logger.info(
                "NemoChonk: the checkpoint is served with MXFP8 attention, indexer-query, MLP and shared-expert "
                "projections; this implementation uses their stored BF16 weights in %s and does not read the "
                "qscale_weight block scales.",
                config.dtype,
            )
        if config.fp8_indexer or config.fp8_kv_cache:
            logger.info(
                "NemoChonk: the checkpoint is served with fp8_indexer=%s and fp8_kv_cache=%s; this implementation "
                "selects keys and attends in %s.",
                config.fp8_indexer,
                config.fp8_kv_cache,
                config.dtype,
            )


ModelClass = NemoChonkForCausalLM
