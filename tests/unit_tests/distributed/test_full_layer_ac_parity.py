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

"""Whole-layer activation checkpointing must be numerically identical to no / submodule checkpointing.

Covers every AutoModel dense decoder whose layers subclass Transformers' ``GradientCheckpointingLayer``,
which the parallelizer replays whole.
"""

import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.fsdp import MixedPrecisionPolicy
from transformers import LlamaConfig, PretrainedConfig, Qwen2Config, Qwen3Config

from nemo_automodel.components.distributed.activation_checkpointing import (
    apply_full_layer_checkpointing_to_layers,
    apply_submodule_checkpointing,
)
from nemo_automodel.components.distributed.config import FSDP2Config
from nemo_automodel.components.distributed.mesh import MeshContext
from nemo_automodel.components.distributed.model_parallelizer import (
    _parallelize_unsharded_fsdp2,
    get_model_parallelizer,
)
from nemo_automodel.components.models.baichuan.configuration import BaichuanConfig
from nemo_automodel.components.models.baichuan.model import BaichuanForCausalLM
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.llama.model import LlamaForCausalLM
from nemo_automodel.components.models.mistral3.model import Ministral3Config, Ministral3ForCausalLM
from nemo_automodel.components.models.muse_glimmer.config import MuseGlimmerConfig
from nemo_automodel.components.models.muse_glimmer.model import MuseGlimmerForConditionalGeneration
from nemo_automodel.components.models.qwen2.model import Qwen2ForCausalLM
from nemo_automodel.components.models.qwen3.model import Qwen3ForCausalLM

_TINY = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
)
_BACKEND = dict(attn="sdpa", linear="torch", rms_norm="torch_fp32")
# Baichuan's causal-mask construction does not support float64; CPU recompute is deterministic in fp32 too.
_FP32_ONLY = {"baichuan"}


def _with_attn(config: PretrainedConfig, impl: str = "sdpa") -> PretrainedConfig:
    config._attn_implementation = impl
    return config


_MODELS = {
    "llama": (LlamaForCausalLM, lambda: _with_attn(LlamaConfig(**_TINY, head_dim=8)), True),
    "qwen2": (Qwen2ForCausalLM, lambda: _with_attn(Qwen2Config(**_TINY)), True),
    "qwen3": (Qwen3ForCausalLM, lambda: _with_attn(Qwen3Config(**_TINY, head_dim=8)), True),
    "baichuan": (
        BaichuanForCausalLM,
        lambda: BaichuanConfig(**{k: v for k, v in _TINY.items() if k != "num_key_value_heads"}),
        False,
    ),
    "ministral3": (
        Ministral3ForCausalLM,
        lambda: _with_attn(Ministral3Config(**_TINY, head_dim=8, max_position_embeddings=64), "eager"),
        False,
    ),
    "muse_glimmer": (
        MuseGlimmerForConditionalGeneration,
        lambda: MuseGlimmerConfig(
            **_TINY, head_dim=8, max_position_embeddings=64, qk_scale_factor=4.0, sliding_window=8, has_vision=False
        ),
        True,
    ),
}


def _build(name: str, ac: str | None) -> torch.nn.Module:
    model_cls, make_config, takes_backend = _MODELS[name]
    torch.manual_seed(0)
    kwargs = {"backend": BackendConfig(**_BACKEND)} if takes_backend else {}
    model = model_cls(make_config(), **kwargs)
    dtype = torch.float32 if name in _FP32_ONLY else torch.float64
    model = model.to(dtype)
    layers = list(model.model.layers)
    if ac == "full_layer":
        apply_full_layer_checkpointing_to_layers(model, layers)
    elif ac == "submodule":
        apply_submodule_checkpointing(layers, has_kv_sharing=False)
    elif ac == "parallelizer":
        # The production single-rank FSDP2 path; float32/float64 compute needs no device mesh or autocast.
        strategy = FSDP2Config(mp_policy=MixedPrecisionPolicy(param_dtype=dtype))
        _parallelize_unsharded_fsdp2(
            model,
            MeshContext(strategy_config=strategy, activation_checkpointing=True),
            parallelizer=get_model_parallelizer(model),
        )
    return model


def _loss_and_grads(model: torch.nn.Module) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    torch.manual_seed(1)
    input_ids = torch.randint(0, _TINY["vocab_size"], (2, 12))
    logits = model(input_ids=input_ids).logits
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), input_ids[:, 1:].reshape(-1))
    loss.backward()
    grads = {
        name.replace("._checkpoint_wrapped_module", ""): p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    return loss.detach(), grads


@pytest.mark.parametrize("name", sorted(_MODELS))
def test_parallelizer_checkpoints_whole_decoder_layers(name: str) -> None:
    """The parallelizer replays each decoder layer whole; attention and MLP are not wrapped separately."""
    model = _build(name, "parallelizer")
    assert all(isinstance(layer, CheckpointWrapper) for layer in model.model.layers)
    assert not any(
        isinstance(module, CheckpointWrapper)
        for layer in model.model.layers
        for module in layer._checkpoint_wrapped_module.modules()
    )


@pytest.mark.parametrize("name", sorted(_MODELS))
def test_full_layer_checkpointing_matches_submodule_and_no_checkpointing(name: str) -> None:
    ref_loss, ref_grads = _loss_and_grads(_build(name, None))
    for ac in ("submodule", "full_layer", "parallelizer"):
        loss, grads = _loss_and_grads(_build(name, ac))
        tol = 1e-6 if name in _FP32_ONLY else 1e-12
        torch.testing.assert_close(loss, ref_loss, rtol=tol, atol=tol)
        assert grads.keys() == ref_grads.keys(), f"{ac}: gradient set differs"
        for key, grad in grads.items():
            torch.testing.assert_close(grad, ref_grads[key], rtol=tol * 100, atol=tol, msg=f"{ac}: {key}")
