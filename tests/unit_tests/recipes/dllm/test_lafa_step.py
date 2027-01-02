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

"""LafaSFTRecipe's work around each optimizer step: its settings, the EMA's start, resume checks and norm capture."""

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.model import LafaForCausalLM
from nemo_automodel.recipes.base_recipe import BaseRecipe
from nemo_automodel.recipes.dllm.strategy import LafaStrategy
from nemo_automodel.recipes.dllm.train_ft import DiffusionLMSFTRecipe
from nemo_automodel.recipes.dllm.train_lafa import LafaSFTRecipe

pytestmark = pytest.mark.cpu_only

BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope="torch", rope_fusion=False)
BACKBONE = {
    "model_type": "qwen2",
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 65,
    "max_position_embeddings": 64,
}
# What a released checkpoint records; a converted model has neither key.
CONVERTED = {"bd_size": 4, "freeze_embed": False, "freeze_lm_head": False}
RELEASED = {**CONVERTED, "embed_norm_project": True, "ema_decay": 0.999}
EMBEDDING = "backbone.model.embed_tokens.weight"


def _model(flow: dict[str, object]) -> LafaForCausalLM:
    torch.manual_seed(0)
    return LafaForCausalLM(LafaConfig(backbone_config=BACKBONE, flow_config=flow, dtype=torch.bfloat16), BACKEND)


def _recipe(
    flow: dict[str, object], dllm: dict[str, object] | None = None, *, step: int = 0, max_steps: int = 1000
) -> LafaSFTRecipe:
    """A LafaSFTRecipe holding only what the step hooks read, without running its setup."""
    recipe = LafaSFTRecipe.__new__(LafaSFTRecipe)
    recipe.cfg = SimpleNamespace(get=lambda key, default=None: dllm if key == "dllm" and dllm is not None else default)
    recipe.model_parts = [_model(flow)]
    recipe.dist_env = SimpleNamespace(device=torch.device("cpu"))
    recipe.step_scheduler = SimpleNamespace(step=step, max_steps=max_steps)
    return recipe


def _load(recipe: LafaSFTRecipe, monkeypatch, restore_from: str | None = None) -> None:
    """Call ``load_checkpoint`` without the parent's restore."""
    monkeypatch.setattr(DiffusionLMSFTRecipe, "load_checkpoint", lambda self, restore_from=None: None)
    recipe.load_checkpoint(restore_from)


def test_the_ema_comes_from_the_yaml_alone(monkeypatch, caplog):
    """Left out, ``embed_norm_project`` follows the checkpoint; ``ema_decay`` does not, and the run says so."""
    recipe = _recipe(RELEASED)

    with caplog.at_level(logging.WARNING):
        _load(recipe, monkeypatch)

    settings = recipe.step_settings
    assert (settings.embed_norm_project, settings.ema_decay, settings.ema_start_step) == (True, 0.0, 0)
    assert recipe.ema is None
    assert "ema_decay: this run 0.0, checkpoint 0.999" in caplog.text


def test_ema_decay_builds_an_fp32_ema_that_checkpoints_save(monkeypatch):
    recipe = _recipe(RELEASED, {"ema_decay": 0.999})

    _load(recipe, monkeypatch)

    assert recipe.ema is not None and recipe.ema.decay == 0.999
    assert {shadow.dtype for shadow in recipe.ema.state_dict().values()} == {torch.float32}
    # Tracked state: every checkpoint saves it as ema/ and a resumed run loads it back.
    assert "ema" in recipe.__dict__["__state_tracked"]


def test_a_converted_model_has_both_off_unless_the_yaml_turns_them_on(monkeypatch):
    off = _recipe(CONVERTED)
    on = _recipe(CONVERTED, {"embed_norm_project": True, "ema_decay": 0.9, "ema_start_step": 5})

    _load(off, monkeypatch)
    _load(on, monkeypatch)

    assert off.ema is None and not off.step_settings.embed_norm_project
    assert on.ema.decay == 0.9 and on.step_settings.embed_norm_project and on.step_settings.ema_start_step == 5


def test_the_yaml_overrides_the_checkpoint_and_says_so(monkeypatch, caplog):
    recipe = _recipe(RELEASED, {"embed_norm_project": False, "ema_decay": 0})

    with caplog.at_level(logging.WARNING):
        _load(recipe, monkeypatch)

    assert recipe.ema is None and not recipe.step_settings.embed_norm_project
    assert "ema_decay: this run 0.0, checkpoint 0.999" in caplog.text


def test_the_ema_first_updates_after_ema_start_step_steps(monkeypatch):
    recipe = _recipe(CONVERTED, {"ema_decay": 0.5, "ema_start_step": 3})
    _load(recipe, monkeypatch)
    weight = recipe.model_parts[0].get_input_embeddings().weight
    start = recipe.ema.state_dict()[EMBEDDING]
    with torch.no_grad():
        weight.fill_(1.0)

    for index in (0, 1):
        recipe.step_scheduler.step = index
        recipe._finish_optimizer_step()
    assert torch.equal(recipe.ema.state_dict()[EMBEDDING], start), "two steps done: not started"

    recipe.step_scheduler.step = 2
    recipe._finish_optimizer_step()
    torch.testing.assert_close(recipe.ema.state_dict()[EMBEDDING], 0.5 * start + 0.5)


def test_the_average_sees_the_rescaled_embedding(monkeypatch):
    recipe = _recipe(CONVERTED, {"embed_norm_project": True, "ema_decay": 0.5})
    _load(recipe, monkeypatch)
    model = recipe.model_parts[0]
    weight = model.get_input_embeddings().weight
    model.embed_init_norm.copy_(weight.detach().float().norm(dim=-1, keepdim=True))
    start = recipe.ema.state_dict()[EMBEDDING]
    with torch.no_grad():
        weight.mul_(2.0)

    recipe._finish_optimizer_step()

    torch.testing.assert_close(recipe.ema.state_dict()[EMBEDDING], start, atol=1e-2, rtol=1e-2)


def _resume(recipe: LafaSFTRecipe, checkpoint: Path, monkeypatch) -> list[str]:
    loads: list[str] = []
    monkeypatch.setattr(BaseRecipe, "_load_checkpoint_tracked_state", lambda self, ckpt_dir: loads.append(ckpt_dir))
    recipe._load_checkpoint_tracked_state(str(checkpoint))
    return loads


def test_resume_without_a_saved_ema_is_refused(monkeypatch, tmp_path):
    recipe = _recipe(RELEASED, {"ema_decay": 0.999})
    _load(recipe, monkeypatch)

    with pytest.raises(RuntimeError, match="no ema/ directory"):
        _resume(recipe, tmp_path, monkeypatch)


def test_resume_with_the_ema_off_warns_about_a_saved_one(monkeypatch, tmp_path, caplog):
    (tmp_path / "ema").mkdir()
    recipe = _recipe(CONVERTED)
    _load(recipe, monkeypatch)

    with caplog.at_level(logging.WARNING):
        loads = _resume(recipe, tmp_path, monkeypatch)

    assert loads == [str(tmp_path)]
    assert "the saved average is not loaded" in caplog.text


@pytest.mark.parametrize(("start_step", "warns"), [(11, True), (10, False)])
def test_setup_captures_the_norms_and_warns_of_an_ema_that_never_starts(monkeypatch, caplog, start_step, warns):
    dllm = {"ema_decay": 0.999, "ema_start_step": start_step}
    recipe = _recipe(RELEASED, dllm, max_steps=10)

    def parent_setup(self):
        self.dllm_strategy = LafaStrategy()
        self.load_checkpoint()

    monkeypatch.setattr(DiffusionLMSFTRecipe, "setup", parent_setup)
    monkeypatch.setattr(DiffusionLMSFTRecipe, "load_checkpoint", lambda self, restore_from=None: None)
    recipe.cfg = SimpleNamespace(
        get=lambda key, default=None: dllm if key == "dllm" else default, set_by_dotted=lambda key, value: None
    )

    with caplog.at_level(logging.WARNING):
        recipe.setup()

    model = recipe.model_parts[0]
    norms = model.get_input_embeddings().weight.detach().float().norm(dim=-1)
    torch.testing.assert_close(model.embed_init_norm[:, 0].float(), norms, atol=1e-2, rtol=1e-2)
    assert ("the EMA never updates" in caplog.text) is warns
