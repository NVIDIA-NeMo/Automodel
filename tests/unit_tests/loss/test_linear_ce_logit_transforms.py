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

"""Linear-projection losses must not silently drop the model's post-projection logit transform."""

import pytest
import torch
import torch.nn.functional as F
from transformers import Gemma2Config, GraniteConfig, PretrainedConfig

from nemo_automodel.components.loss.chunked_ce import ChunkedCrossEntropy
from nemo_automodel.components.loss.linear_ce import FusedLinearCrossEntropy
from nemo_automodel.components.loss.utils import _validate_output_logit_transform, calculate_loss

pytestmark = pytest.mark.cpu_only


def _model(config: PretrainedConfig) -> torch.nn.Module:
    model = torch.nn.Module()
    model.config = config
    model.lm_head = torch.nn.Linear(16, 32, bias=False)
    return model


def _fused(logit_softcapping: float) -> FusedLinearCrossEntropy:
    """A FusedLinearCrossEntropy carrying only its softcap (the validation reads nothing else)."""
    loss = FusedLinearCrossEntropy.__new__(FusedLinearCrossEntropy)
    loss.logit_softcapping = logit_softcapping
    return loss


def _ddp_wrap(model: torch.nn.Module) -> torch.nn.parallel.DistributedDataParallel:
    """A DistributedDataParallel instance around ``model`` without a process group (only ``.module`` is read)."""
    wrapper = torch.nn.parallel.DistributedDataParallel.__new__(torch.nn.parallel.DistributedDataParallel)
    torch.nn.Module.__init__(wrapper)
    wrapper.module = model
    return wrapper


@pytest.mark.parametrize(
    "config",
    [
        GraniteConfig(hidden_size=16, vocab_size=32, logits_scaling=16.0),  # Granite divides by it
        PretrainedConfig(logits_scaling=0.125),  # HyperCLOVAX multiplies by it
    ],
    ids=["divides", "multiplies"],
)
def test_non_unit_logits_scaling_is_rejected(config: PretrainedConfig) -> None:
    """The field's meaning is model-specific, so the shared loss refuses instead of guessing a direction."""
    with pytest.raises(ValueError, match="logits_scaling.*MaskedCrossEntropy"):
        calculate_loss(
            ChunkedCrossEntropy(4, compile=False),
            model=_model(config),
            hidden_states=torch.randn(1, 3, 16),
            labels=torch.zeros(1, 3, dtype=torch.long),
        )


def test_unit_logits_scaling_leaves_the_loss_unchanged() -> None:
    torch.manual_seed(0)
    model = _model(GraniteConfig(hidden_size=16, vocab_size=32, logits_scaling=1.0))
    hidden = torch.randn(2, 5, 16)
    labels = torch.randint(0, 32, (2, 5))

    actual = calculate_loss(ChunkedCrossEntropy(4, compile=False), model=model, hidden_states=hidden, labels=labels)
    expected = F.cross_entropy(model.lm_head(hidden).flatten(0, 1), labels.flatten(), reduction="sum")
    torch.testing.assert_close(actual, expected)


def test_chunked_ce_leaves_softcapping_to_the_lm_head() -> None:
    """ChunkedCrossEntropy projects through the model's LMHead, which applies the softcap (validate_lm_head)."""
    model = _model(Gemma2Config(hidden_size=16, vocab_size=32, final_logit_softcapping=30.0))
    _validate_output_logit_transform(ChunkedCrossEntropy(4, compile=False), model)


def test_fused_softcapping_must_match_model() -> None:
    """FusedLinearCrossEntropy applies softcapping itself, so it is accepted only with the model's value."""
    model = _model(Gemma2Config(hidden_size=16, vocab_size=32, final_logit_softcapping=30.0))
    _validate_output_logit_transform(_fused(30.0), model)
    with pytest.raises(ValueError, match="set loss_fn.logit_softcapping=30.0"):
        _validate_output_logit_transform(_fused(0), model)


def test_ddp_wrapped_model_is_validated() -> None:
    """Under DDP the recipe passes the wrapper; the checks must read the wrapped model's config."""
    model = _model(Gemma2Config(hidden_size=16, vocab_size=32, final_logit_softcapping=30.0))
    with pytest.raises(ValueError, match="set loss_fn.logit_softcapping=30.0"):
        calculate_loss(
            _fused(0),
            model=_ddp_wrap(model),
            hidden_states=torch.randn(1, 3, 16),
            labels=torch.zeros(1, 3, dtype=torch.long),
        )
