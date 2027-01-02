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

from numbers import Integral
from typing import Any

import torch
import torch.nn as nn

from nemo_automodel.components.loss.chunked_ce import ChunkedCrossEntropy
from nemo_automodel.components.loss.linear_ce_base import LinearCrossEntropy
from nemo_automodel.components.models.common.lm_head import LMHead

_DATASET_IGNORE_INDEX = -100


def _get_loss_ignore_index(loss_fn: nn.Module) -> int:
    """Return the label sentinel consumed by ``loss_fn``."""
    ignore_index = getattr(loss_fn, "ignore_index", _DATASET_IGNORE_INDEX)
    return int(ignore_index) if isinstance(ignore_index, Integral) else _DATASET_IGNORE_INDEX


def _normalize_loss_labels(labels: torch.Tensor, ignore_index: int) -> torch.Tensor:
    """Map dataset padding to a loss's configured ignore index.

    Args:
        labels: Integer target tensor of any shape.
        ignore_index: Label sentinel consumed by the loss.

    Returns:
        Target tensor with the same shape, dtype, and device as ``labels``.
        The input is returned unchanged when ``ignore_index`` is ``-100``;
        otherwise a new tensor maps dataset padding from ``-100`` to the
        configured sentinel.
    """
    if ignore_index == _DATASET_IGNORE_INDEX:
        return labels
    return labels.masked_fill(labels == _DATASET_IGNORE_INDEX, ignore_index)


def _normalize_kd_labels(
    labels: torch.Tensor,
    *,
    loss_ignore_index: int,
    kd_ignore_index: int,
) -> torch.Tensor:
    """Align KD supervision with the main loss mask.

    Args:
        labels: Integer target tensor of any shape.
        loss_ignore_index: Label sentinel consumed by the main loss.
        kd_ignore_index: Label sentinel consumed by the KD loss.

    Returns:
        Target tensor with the same shape, dtype, and device as ``labels``.
        Positions ignored by the dataset or main loss contain
        ``kd_ignore_index``. Valid labels equal to ``kd_ignore_index`` are
        remapped to ``loss_ignore_index`` so they remain supervised.
    """
    labels = _normalize_loss_labels(labels, loss_ignore_index)
    valid_mask = labels != loss_ignore_index
    kd_labels = labels.masked_fill(~valid_mask, kd_ignore_index)
    if kd_ignore_index != loss_ignore_index:
        kd_labels = kd_labels.masked_fill(valid_mask & (kd_labels == kd_ignore_index), loss_ignore_index)
    return kd_labels


def _count_label_tokens(labels: torch.Tensor, ignore_index: int) -> int:
    """Count supervised entries in an integer target tensor of any shape.

    Both the dataset's ``-100`` padding and the configured ``ignore_index``
    are excluded. The return value is a Python integer.
    """
    valid = labels != _DATASET_IGNORE_INDEX
    if ignore_index != _DATASET_IGNORE_INDEX:
        valid = valid & (labels != ignore_index)
    return int(valid.sum().item())


def _get_lm_head_module(model: nn.Module) -> nn.Module | None:
    """Return the model's LM-head module, if one can be found.

    Local copy of ``components.utils.model_utils.get_lm_head_module`` to keep
    ``components/loss/`` import-independent from ``components/utils/`` (see the
    ``Components must not import each other`` import-linter contract).
    """
    if hasattr(model, "get_output_embeddings"):
        lm_head = model.get_output_embeddings()
        if lm_head is not None:
            return lm_head
    for name, module in model.named_modules():
        if (name == "lm_head" or name.endswith(".lm_head")) and hasattr(module, "weight"):
            return module
    return None


def _get_lm_head_weight(model: nn.Module) -> torch.Tensor:
    """Return the model's LM-head weight without changing its distributed layout."""
    lm_head = _get_lm_head_module(model)
    if lm_head is not None:
        return lm_head.weight
    for name, param in model.named_parameters(remove_duplicate=False):
        if "lm_head" in name and name.endswith(".weight"):
            return param
    raise ValueError("lm_head.weight not found in model")


def _get_final_hidden_states(model_output: Any) -> Any | None:
    """Return the final hidden-states tensor from an HF-like model output.

    Local copy of ``components.training.model_output_utils.get_final_hidden_states``
    to keep ``components/loss/`` import-independent from ``components/training/``.
    """
    if model_output is None:
        return None
    if isinstance(model_output, dict):
        hidden_states = model_output.get("hidden_states", None)
    else:
        hidden_states = getattr(model_output, "hidden_states", None)
    if hidden_states is None:
        return None
    if isinstance(hidden_states, (list, tuple)):
        for item in reversed(hidden_states):
            if item is not None:
                return item
        return None
    return hidden_states


def prepare_lm_weight(
    loss_fn: LinearCrossEntropy,
    model: nn.Module,
    *,
    grad_reduce_group: torch.distributed.ProcessGroup | None = None,
) -> torch.Tensor:
    """Prepare one shared projection weight for main and auxiliary losses.

    Args:
        loss_fn: Linear-projection loss that owns materialization semantics.
        model: Model or DDP wrapper whose wrapped module owns the config and
            output head of global shape [vocab, hidden].
        grad_reduce_group: Group contributing independent token losses.

    Returns:
        Dense [vocab, hidden] weight under ``materialize_lm_weight``'s layout
        and gradient contract. Chunked CE also honors the head's compute dtype;
        share this result across loss calls to retain only one converted copy.
    """
    # Match setup's head/config lookup without changing the training wrapper.
    if isinstance(model, nn.parallel.DistributedDataParallel):
        model = model.module
    if isinstance(loss_fn, ChunkedCrossEntropy):
        return loss_fn.prepare_lm_weight(
            _get_lm_head_module(model),
            model_config=getattr(model, "config", None),
            grad_reduce_group=grad_reduce_group,
        )
    return loss_fn.materialize_lm_weight(_get_lm_head_weight(model), grad_reduce_group=grad_reduce_group)


def _validate_output_logit_transform(loss_fn: nn.Module, model: nn.Module) -> None:
    """Reject model logit transforms that a linear-projection loss would silently drop.

    Linear-projection losses compute ``hidden_states @ lm_weight.T`` themselves, so a transform the model applies
    to its logits after the head is not part of their loss. The meaning of such fields is model-specific (for
    example, Granite divides its logits by ``logits_scaling`` while HyperCLOVAX multiplies them by it), so a shared
    loss must not infer it from a field name:

    * a non-unit ``logits_scaling`` or ``logit_scale`` is rejected; ``MaskedCrossEntropy`` goes through the model's
      own head and stays correct;
    * ``final_logit_softcapping`` must equal the loss's own ``logit_softcapping`` (``FusedLinearCrossEntropy``);
      losses without one reject it. ``ChunkedCrossEntropy`` is exempt: it projects through the model's
      ``LMHead``, which applies the softcap itself, and ``validate_lm_head`` already checks it.

    Args:
        loss_fn: The linear-projection loss.
        model: The unwrapped model; its (text) config declares the output transform.

    Raises:
        ValueError: If the loss cannot reproduce the model's logit transform.
    """
    config = getattr(model, "config", None)
    if config is None:
        return
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config

    def numeric(name: str) -> float | None:
        value = getattr(text_config, name, None)
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    for name in ("logits_scaling", "logit_scale"):
        value = numeric(name)
        if value is not None and value != 1.0:
            raise ValueError(
                f"{type(loss_fn).__name__} does not support the model's {name}={value}; use MaskedCrossEntropy to "
                "preserve the model's post-projection logit transform"
            )
    if isinstance(loss_fn, ChunkedCrossEntropy):
        return
    model_softcap = numeric("final_logit_softcapping")
    # Losses that implement softcapping themselves (FusedLinearCrossEntropy) must match the model's value.
    loss_softcap = getattr(loss_fn, "logit_softcapping", None)
    loss_softcap = float(loss_softcap) if isinstance(loss_softcap, (int, float)) and loss_softcap else None
    if model_softcap != loss_softcap:
        if not hasattr(loss_fn, "logit_softcapping"):
            raise ValueError(
                f"{type(loss_fn).__name__} does not support final_logit_softcapping; use MaskedCrossEntropy to "
                "preserve the model's post-projection logit transform"
            )
        raise ValueError(
            f"{type(loss_fn).__name__}.logit_softcapping={loss_softcap or 0} does not match the model's "
            f"final_logit_softcapping={model_softcap}; set loss_fn.logit_softcapping={model_softcap or 0}"
        )


def calculate_loss(loss_fn: nn.Module, **kwargs: Any) -> torch.Tensor:
    """Calculate a logits-based or linear-projection cross-entropy loss.

    Args:
        loss_fn: Loss module. ``LinearCrossEntropy`` implementations consume
            ``hidden_states`` with shape ``[batch, sequence, hidden]``, labels
            with shape ``[batch, sequence]``, and an LM-head weight with global
            shape ``[vocab, hidden]``. Other loss modules consume logits with
            shape ``[batch, sequence, vocab]`` and labels.
        **kwargs: Loss inputs. Rank-local tensors keep their existing layout;
            ``grad_reduce_group`` describes the ranks contributing independent
            linear-loss shards. Chunked CE projects like the model's head. The
            caller's mapping and tensors are not mutated.

    Returns:
        Scalar loss tensor that does not alias an input.
    """
    loss_fn_kwargs = {"num_label_tokens": kwargs.pop("num_label_tokens", None)}
    labels = _normalize_loss_labels(kwargs.pop("labels"), _get_loss_ignore_index(loss_fn))
    loss_weights = kwargs.pop("loss_weights", None)
    if loss_weights is not None:
        loss_fn_kwargs["loss_weights"] = loss_weights
    on_per_token_loss = kwargs.pop("on_per_token_loss", None)
    if on_per_token_loss is not None:
        loss_fn_kwargs["on_per_token_loss"] = on_per_token_loss
    if isinstance(loss_fn, LinearCrossEntropy):
        model = kwargs.pop("model")
        unwrapped = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
        _validate_output_logit_transform(loss_fn, unwrapped)
        # Reuse a caller-materialized LM head when provided so a single
        # full_tensor() all-gather is shared across the main loss and every MTP
        # depth (see calculate_mtp_loss). Re-gathering the (vocab x hidden) head
        # per call leaves a copy retained for backward each time; they accumulate
        # on-device and OOM large-vocab MoE (e.g. Nemotron-Ultra, 256k vocab).
        lm_head = kwargs.pop("lm_weight", None)
        if lm_head is None:
            lm_head = prepare_lm_weight(loss_fn, model, grad_reduce_group=kwargs.get("grad_reduce_group"))
        if isinstance(loss_fn, ChunkedCrossEntropy):
            logits = kwargs.get("logits")
            loss_fn_kwargs["logits_dtype"] = kwargs.pop(
                "logits_dtype", logits.dtype if isinstance(logits, torch.Tensor) else None
            )
            head = _get_lm_head_module(unwrapped)
            loss_fn_kwargs["lm_head"] = head if isinstance(head, LMHead) else None
        loss_fn_kwargs.update(
            {
                "hidden_states": kwargs.pop("hidden_states"),
                "labels": labels,
                "lm_weight": lm_head,
                "grad_reduce_group": kwargs.pop("grad_reduce_group", None),
            }
        )
    else:
        kwargs.pop("lm_weight", None)  # logit-based losses do not need the LM head
        kwargs.pop("grad_reduce_group", None)
        loss_fn_kwargs.update(
            {
                "logits": kwargs.pop("logits"),
                "labels": labels,
            }
        )

    return loss_fn(**loss_fn_kwargs)
