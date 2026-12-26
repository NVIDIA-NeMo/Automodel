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

"""Read-only optimizer observations during three updates of the native Track 3 recipe."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import yaml

import nemo_automodel
from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.components.datasets.llm.nanogpt_dataset import LEGACY_MAGIC, VERSION
from nemo_automodel.recipes.llm.train_track3 import Track3Recipe


def _observe_updates(config_path: Path) -> None:
    recipe = Track3Recipe(parse_args_and_load_config(str(config_path), argv=[]))
    recipe.setup()
    handles = []
    observations = []
    if dist.get_rank() == 0:
        model = recipe.model_parts[0].module
        head = model.proj.weight
        hidden = [p for p in model.blocks.parameters() if p.ndim == 2]
        initial_radii = torch.stack([p.detach().double().norm() for p in hidden])
        head_before = head.detach().clone()
        hidden_before = [p.detach().clone() for p in hidden]

        def before_aux(opt, args, kwargs):
            observations.append(
                {"step": recipe.step_scheduler.step + 1, "head_grad_norm": head.grad.float().norm().item()}
            )

        def after_aux(opt, args, kwargs):
            observations[-1]["head_max_abs_delta"] = (head.detach() - head_before).abs().max().item()
            head_before.copy_(head.detach())

        def before_hidden(opt, args, kwargs):
            observations[-1]["hidden_max_grad_norm"] = max(p.grad.float().norm().item() for p in hidden)
            observations[-1]["matrix_lr"] = opt.param_groups[0]["lr"]

        def after_hidden(opt, args, kwargs):
            observations[-1]["hidden_max_abs_delta"] = max(
                (p.detach() - previous).abs().max().item() for p, previous in zip(hidden, hidden_before, strict=True)
            )
            radii = torch.stack([p.detach().double().norm() for p in hidden])
            if bool((initial_radii > 0).all()):
                observations[-1]["max_relative_radius_drift"] = ((radii / initial_radii) - 1).abs().max().item()
            for p, previous in zip(hidden, hidden_before, strict=True):
                previous.copy_(p.detach())

        aux, matrix = recipe.optimizer
        handles = [
            aux.register_step_pre_hook(before_aux),
            aux.register_step_post_hook(after_aux),
            matrix.register_step_pre_hook(before_hidden),
            matrix.register_step_post_hook(after_hidden),
        ]

    try:
        recipe.run_train_validation_loop()
        if dist.get_rank() == 0:
            (config_path.parent / "updates.json").write_text(json.dumps(observations, indent=2))
    finally:
        for handle in handles:
            handle.remove()
        dist.destroy_process_group()


def _write_tokens(path: Path, token_count: int) -> None:
    header = np.zeros(256, dtype=np.int32)
    header[:3] = LEGACY_MAGIC, VERSION, token_count
    generator = np.random.default_rng(42)
    with path.open("wb") as stream:
        header.tofile(stream)
        generator.integers(0, 48, token_count, dtype=np.uint16).tofile(stream)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs for native Track 3 DDP")
@pytest.mark.parametrize("arm", ["adamh", "muonh", "adamw", "muonw"])
def test_hidden_and_auxiliary_updates(tmp_path, arm):
    root = Path(nemo_automodel.__file__).resolve().parents[1]
    config = yaml.safe_load((root / "examples/llm_pretrain/track3" / f"{arm}.yaml").read_text())
    config["model"].update(vocab_size=48, model_dim=16, head_dim=8, num_layers=1)
    config["step_scheduler"]["max_steps"] = 3
    config["checkpoint"]["checkpoint_dir"] = str(tmp_path / "metrics")
    config["dataset"]["data_dir"] = str(tmp_path)
    config["validation_dataset"]["data_dir"] = str(tmp_path)
    _write_tokens(tmp_path / "fineweb_train_000001.bin", 3 * 524288 + 2)
    _write_tokens(tmp_path / "fineweb_val_000000.bin", 20 * 524288 + 2)
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(config))
    subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", __file__, str(path)],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root) + os.pathsep + os.environ.get("PYTHONPATH", "")},
        check=True,
        timeout=600,
    )

    steps = json.loads((tmp_path / "updates.json").read_text())
    assert [s["step"] for s in steps] == [1, 2, 3]
    assert steps[0]["head_grad_norm"] > 0 and steps[0]["head_max_abs_delta"] > 0
    # The head is initially zero. A hidden-language-model gradient first arrives after its update.
    assert steps[0]["hidden_max_grad_norm"] == 0
    for step in steps[1:]:
        assert step["hidden_max_grad_norm"] > 0 and step["hidden_max_abs_delta"] > 0
    if arm in {"adamh", "muonh"}:
        assert max(s["max_relative_radius_drift"] for s in steps) < 2e-6
    if arm == "adamh":
        assert steps[0]["matrix_lr"] == 0
        assert steps[0]["hidden_max_abs_delta"] == 0


if __name__ == "__main__":
    _observe_updates(Path(sys.argv[1]))
