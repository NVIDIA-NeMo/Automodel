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

"""Lafa generation against the original's answers.

``fixtures/reference_sampling.{npz,json}`` were recorded from the original ``generate`` and ``generate_ar`` on the tiny
models of the other reference files. The original skips nothing; the port skips the hidden-prompt pass of each block's
last step, so its recorded ``forward_passes`` is lower by one per guided block.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.generate import LafaGenerationSettings, generate_lafa
from nemo_automodel.components.models.lafa.model import LafaForCausalLM
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper

pytestmark = pytest.mark.cpu_only

FIXTURES = Path(__file__).parent / "fixtures"
BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch", rope="torch", rope_fusion=False)
REFERENCE = json.loads((FIXTURES / "reference_sampling.json").read_text())
ARRAYS = np.load(FIXTURES / "reference_sampling.npz", allow_pickle=False)
MODELS = {
    "qwen2": ("qwen2", "reference.json", ["reference.npz", "reference_self_cond.npz"]),
    "qwen3": ("qwen3", "reference_qwen3_shared.json", ["reference_qwen3_shared.npz"]),
}


def _model(name: str, attn: str, end_id: int | None = None) -> LafaForCausalLM:
    model_type, metadata_file, archives = MODELS[name]
    metadata = json.loads((FIXTURES / metadata_file).read_text())
    config = LafaConfig(
        backbone_config={"model_type": model_type, **metadata["backbone_config"], "eos_token_id": end_id},
        flow_config=metadata["flow_settings"],
        noise_sigma=metadata["noise_sigma"],
        dtype=torch.float32,
    )
    config._attn_implementation = attn
    model = LafaForCausalLM(config, BACKEND)
    state = {}
    for archive in archives:
        data = np.load(FIXTURES / archive, allow_pickle=False)
        state.update(
            {key.removeprefix("state."): torch.from_numpy(data[key]) for key in data.files if key.startswith("state.")}
        )
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and set(missing) <= {"_embed_init_norm"}
    return model.eval()


def _warper(model: LafaForCausalLM) -> LafaTimeWarper:
    warper = LafaTimeWarper(num_bins=REFERENCE["num_bins"], block_size=model.flow.bd_size, per_position=True)
    warper.loss_ema = torch.from_numpy(ARRAYS["warper.loss_ema"]).clone()
    return warper


def _generate(name: str, attn: str = "sdpa", **changes: object):
    case = REFERENCE["cases"][name]
    model = _model(case["model"], attn, case["end_id"])
    settings = LafaGenerationSettings(
        **{"noise_scale": REFERENCE["noise_scale"], "seed": REFERENCE["seed"], **case["settings"], **changes}
    )
    prompt = ARRAYS[f"{name}.prompt"].tolist()
    return generate_lafa(model, _warper(model), prompt, settings)


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
@pytest.mark.parametrize("name", sorted(REFERENCE["cases"]))
def test_generation_matches_the_original(name: str, attn: str) -> None:
    case = REFERENCE["cases"][name]

    result = _generate(name, attn)

    assert result.tokens == case["tokens"]
    assert result.forward_passes == case["forward_passes"]
    torch.testing.assert_close(result.logits.float(), torch.from_numpy(ARRAYS[f"{name}.logits"]), atol=1e-4, rtol=1e-4)


def test_the_noise_restarts_from_the_seed_on_every_call() -> None:
    torch.manual_seed(1)
    first = _generate("flow_4_steps")
    torch.manual_seed(2)
    again = _generate("flow_4_steps")
    other = _generate("flow_4_steps", seed=REFERENCE["seed"] + 1)

    assert torch.equal(first.logits, again.logits)
    assert not torch.equal(first.logits, other.logits)


def test_the_end_token_in_the_first_block_ends_the_output_there() -> None:
    case = REFERENCE["cases"]["flow_4_steps"]
    model = _model(case["model"], "sdpa", case["tokens"][0])
    prompt = ARRAYS["flow_4_steps.prompt"].tolist()
    settings = LafaGenerationSettings(noise_scale=REFERENCE["noise_scale"], **case["settings"])

    assert generate_lafa(model, _warper(model), prompt, settings).tokens == case["tokens"][:1]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"mode": "beam"}, "'ar' or 'flow'"),
        ({"max_new_tokens": 0}, "at least 1"),
        ({"num_steps": 0}, "at least 1"),
    ],
)
def test_settings_are_checked(changes: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        LafaGenerationSettings(**changes)


def test_generation_refuses_what_it_cannot_run() -> None:
    model = _model("qwen2", "sdpa")
    with pytest.raises(ValueError, match="at least one token"):
        generate_lafa(model, _warper(model), [], LafaGenerationSettings())
    with pytest.raises(ValueError, match="time warper"):
        generate_lafa(model, None, [1, 2], LafaGenerationSettings())
    with pytest.raises(ValueError, match="time warper"):
        shared = LafaTimeWarper(num_bins=10, block_size=model.flow.bd_size, per_position=False)
        generate_lafa(model, shared, [1, 2], LafaGenerationSettings())


def test_the_training_forward_is_unchanged_by_a_cached_pass() -> None:
    """``decode`` shares the layers with ``forward``; a run of it leaves no state behind."""
    model = _model("qwen2", "sdpa")
    input_ids = torch.arange(1, 9)[None]
    arguments = {"t": torch.full((1, 8), 0.5), "noise": torch.zeros(1, 8, model.get_input_embeddings().weight.shape[1])}
    with torch.no_grad():
        before = model(input_ids, input_ids > 2, **arguments).logits
        generate_lafa(model, _warper(model), [1, 2, 3], LafaGenerationSettings(max_new_tokens=4))
        after = model(input_ids, input_ids > 2, **arguments).logits
    assert torch.equal(before, after)
