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

"""A checkpoint that LafaSFTRecipe saved, exported: each exported folder predicts what the run's weights predict.

The recipe is built from YAML and runs on one CPU rank, in a spawned process so its process group and stubs stay
there. NeMo's model loader and a few memory statistics calls need CUDA: the process replaces the first with a loader
that shards the model on CPU, and stubs the others.
"""

import json
import os
import sys
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from transformers import PreTrainedTokenizerFast

from nemo_automodel.components.config.loader import load_yaml_config
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.model import LafaForCausalLM
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper
from nemo_automodel.components.utils.model_utils import apply_parameter_freezing, parse_freeze_config
from nemo_automodel.recipes.dllm.export_lafa import export_lafa_checkpoint
from nemo_automodel.recipes.dllm.train_lafa import LafaSFTRecipe
from nemo_automodel.recipes.llm import train_ft

# The example scripts are not a package, so they are imported after their folder is on sys.path (hence E402).
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "examples" / "dllm_generate"))

import generate  # noqa: E402
import utils  # noqa: E402

pytestmark = pytest.mark.cpu_only

BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch", rope="torch", rope_fusion=False)
VOCAB = 32


def _write_inputs(root: Path) -> None:
    """A tiny Lafa model with its tokenizer, and a chat dataset."""
    torch.manual_seed(0)
    config = LafaConfig(
        backbone_config={
            "model_type": "qwen2",
            "vocab_size": VOCAB,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 128,
        },
        flow_config={"bd_size": 4, "freeze_embed": False, "freeze_lm_head": False, "time_warp_num_bins": 10},
        noise_sigma=0.02,
        dtype=torch.float32,
    )
    weights = {name: tensor.contiguous() for name, tensor in LafaForCausalLM(config, BACKEND).state_dict().items()}
    config.save_pretrained(root / "model")
    save_file(weights, str(root / "model" / "model.safetensors"), metadata={"format": "pt"})
    words = ["<pad>", "<s>", "<e>", "user", "assistant", "[UNK]"] + [f"w{i}" for i in range(VOCAB - 6)]
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        eos_token="<e>",
        unk_token="[UNK]",
        additional_special_tokens=["<s>"],
    )
    fast.chat_template = (
        "{% for m in messages %}{{ '<s> ' + m['role'] + ' ' + m['content'] + ' <e> ' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<s> assistant ' }}{% endif %}"
    )
    fast.save_pretrained(root / "model")
    row = {"messages": [{"role": "user", "content": "w1 w2 w3"}, {"role": "assistant", "content": "w4 w5 w6 w7 w8 w9"}]}
    (root / "data.jsonl").write_text("\n".join([json.dumps(row)] * 8))


def _config_text(root: Path, *, dllm_extra: str, extra: str) -> str:
    return f"""
recipe: LafaSFTRecipe
step_scheduler: {{global_batch_size: 2, local_batch_size: 2, ckpt_every_steps: 100, val_every_steps: 100,
                 max_steps: 5, num_epochs: 1}}
dist_env: {{backend: gloo, timeout_minutes: 2}}
seed: 42
model:
  _target_: nemo_automodel.NeMoAutoModelForCausalLM.from_pretrained
  pretrained_model_name_or_path: {root}/model
  torch_dtype: float32
  backend: {{attn: sdpa, linear: torch, rms_norm: torch, rope: torch, rope_fusion: false}}
checkpoint:
  enabled: true
  checkpoint_dir: {root}/checkpoints
  model_save_format: safetensors
  save_consolidated: every
distributed: {{strategy: fsdp2, dp_size: none, tp_size: 1, cp_size: 1, pp_size: 1, activation_checkpointing: false}}
loss_fn: {{_target_: nemo_automodel.components.loss.masked_ce.MaskedCrossEntropy}}
dllm:
  mode: lafa
  pad_seq_len_divisible: 4
  embed_norm_project: true
{dllm_extra}
optimizer: {{_target_: torch.optim.AdamW, lr: 1.0e-2, weight_decay: 0.0}}
clip_grad_norm: {{max_norm: 1.0}}
dataset:
  _target_: nemo_automodel.components.datasets.llm.chat_dataset.ChatDataset
  path_or_dataset_id: {root}/data.jsonl
  unshifted: true
  mask_generation_prompt: true
  tokenizer: {{pretrained_model_name_or_path: {root}/model}}
dataloader:
  _target_: torchdata.stateful_dataloader.StatefulDataLoader
  collate_fn: nemo_automodel.components.datasets.utils.default_collater
{extra}
"""


def _build_on_cpu(model_config, peft_config, **kwargs) -> LafaForCausalLM:
    """Stand in for the recipe's ``build_model``: the same weights, ``freeze_config`` and FSDP2 sharding, on CPU."""
    path = Path(model_config.pretrained_model_name_or_path)
    model = LafaForCausalLM(LafaConfig.from_pretrained(path), BACKEND)
    model.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
    freeze_config = kwargs.get("cfg_freeze")
    if freeze_config is not None:
        apply_parameter_freezing(model, parse_freeze_config(freeze_config.to_dict()))
    mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp_shard",))
    for module in [model.backbone.model.embed_tokens, *model.backbone.model.layers, model]:
        fully_shard(module, mesh=mesh)
    return model


def _full(tensor: torch.Tensor) -> torch.Tensor:
    """Return a detached full copy of ``tensor``, a Tensor or DTensor of any shape, in that shape."""
    return (tensor.full_tensor() if isinstance(tensor, DTensor) else tensor).detach().clone()


def _train_and_save(rank: int, root_name: str, dllm_extra: str, extra: str) -> None:
    """Train two steps and save, leaving the run's final weights, raw and averaged, in ``expected.pt``."""
    root = Path(root_name)
    os.chdir(root)
    os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1")
    dist.init_process_group("gloo", init_method=f"file://{root / 'rendezvous'}", rank=0, world_size=1)
    torch.backends.mps.is_available = lambda: False
    # The model is built on CPU, so the recipe must not put the batches on a GPU of the machine.
    torch.cuda.is_available = lambda: False
    torch.cuda.device_count = lambda: 0
    torch.cuda.reset_peak_memory_stats = lambda *args, **kwargs: None
    torch.cuda.max_memory_allocated = lambda *args, **kwargs: 0
    torch.cuda.synchronize = lambda *args, **kwargs: None
    train_ft.build_model = _build_on_cpu
    (root / "run.yaml").write_text(_config_text(root, dllm_extra=dllm_extra, extra=extra))
    recipe = LafaSFTRecipe(load_yaml_config(str(root / "run.yaml")))
    recipe.setup()
    recipe.timestamp = time.time()  # The training loop sets it before the first step, for the throughput metric.
    # Through the step scheduler, as the training loop does, so the checkpoint records the completed steps.
    for index, batches in enumerate(recipe.step_scheduler):
        recipe._run_train_optim_step(batches, 1.0)
        if index == 1:
            recipe.save_checkpoint(0, 2, 1.0)
            break
    recipe.checkpointer.close()
    raw = {name: _full(tensor) for name, tensor in recipe.model_parts[0].state_dict().items()}
    averaged = None
    if recipe.ema is not None:
        averaged = {**raw, **{name: _full(tensor) for name, tensor in recipe.ema.state_dict().items()}}
    torch.save({"raw": raw, "ema": averaged}, root / "expected.pt")
    dist.destroy_process_group()


def _logits(directory_or_state: Path | dict[str, torch.Tensor], config_dir: Path) -> torch.Tensor:
    """The training forward's logits, with the config of ``config_dir`` and the given weights.

    Weights are Tensors by state-dict name; the logits are a Tensor of shape [batch, 2 * sequence, vocab].
    """
    model = LafaForCausalLM(LafaConfig.from_pretrained(config_dir), BACKEND)
    state = directory_or_state
    if isinstance(state, Path):
        state = load_file(str(state / "model.safetensors"))
    model.load_state_dict(state, strict=True)
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, VOCAB, (2, 8), generator=generator)
    answer_mask = torch.arange(8).expand(2, -1) >= 3
    t = torch.rand(2, 8, generator=generator)
    noise = torch.randn(2, 8, 16, generator=generator) * 0.02
    with torch.no_grad():
        return model(input_ids, answer_mask, t=t, noise=noise, self_condition=True).logits


def test_the_export_of_a_recipe_checkpoint_saved_before_the_ema_started_is_refused(tmp_path: Path):
    _write_inputs(tmp_path)
    mp.spawn(_train_and_save, args=(str(tmp_path), "  ema_decay: 0.5\n  ema_start_step: 3", ""), nprocs=1)
    (checkpoint,) = (tmp_path / "checkpoints").glob("epoch_0_step_*")

    with pytest.raises(ValueError, match="after 2 optimizer steps"):
        export_lafa_checkpoint(checkpoint, tmp_path / "export")


@pytest.mark.parametrize(
    ("dllm_extra", "extra"),
    [
        pytest.param("  ema_decay: 0.5", "", id="ema"),
        pytest.param("  ema_decay: 0.5\n  ema_start_step: 2", "", id="ema_from_the_last_step"),
        pytest.param("", "", id="no_ema"),
        pytest.param("  ema_decay: 0.5", "freeze_config: {freeze_modules: [{path: time_embed}]}", id="ema_frozen"),
    ],
)
def test_the_export_of_a_recipe_checkpoint_predicts_as_the_run_did(tmp_path: Path, dllm_extra: str, extra: str):
    _write_inputs(tmp_path)
    mp.spawn(_train_and_save, args=(str(tmp_path), dllm_extra, extra), nprocs=1)
    (checkpoint,) = (tmp_path / "checkpoints").glob("epoch_0_step_*")
    expected = torch.load(tmp_path / "expected.pt", weights_only=True)

    out = export_lafa_checkpoint(checkpoint, tmp_path / "export", dtype=torch.float32)

    source = checkpoint / "model" / "consolidated"
    exported = {"raw": out} if expected["ema"] is None else {"ema": out, "raw": out / "raw"}
    for variant, directory in exported.items():
        torch.testing.assert_close(_logits(directory, directory), _logits(expected[variant], source), atol=0, rtol=0)
        assert (directory / "tokenizer.json").is_file() and (directory / "time_warper.pt").is_file()
    if expected["ema"] is None:
        assert not (out / "raw").exists()
    else:
        assert not torch.equal(_logits(out, out), _logits(out / "raw", out / "raw")), "the average is not the weights"


@pytest.mark.parametrize(
    ("loaded_warper", "dllm_extra", "start_step"),
    [
        pytest.param(True, "", 0, id="loaded_warper"),
        pytest.param(False, "", 500, id="model_default"),
        pytest.param(True, "  time_warp_start_step: 7", 7, id="yaml"),
    ],
)
def test_the_export_records_the_warp_start_step_the_run_used(
    tmp_path: Path, loaded_warper: bool, dllm_extra: str, start_step: int
):
    _write_inputs(tmp_path)
    config_file = tmp_path / "model" / "config.json"
    config = json.loads(config_file.read_text())
    config["flow_config"]["time_warp_start_step"] = 500
    config_file.write_text(json.dumps(config))
    if loaded_warper:
        warper = tmp_path / "start_warper.pt"
        torch.save(LafaTimeWarper(num_bins=10, block_size=4, per_position=True).state_dict(), warper)
        dllm_extra = f"  time_warp_init_path: {warper}\n{dllm_extra}"
    mp.spawn(_train_and_save, args=(str(tmp_path), f"  ema_decay: 0.5\n{dllm_extra}", ""), nprocs=1)
    (checkpoint,) = (tmp_path / "checkpoints").glob("epoch_0_step_*")

    out = export_lafa_checkpoint(checkpoint, tmp_path / "export", dtype=torch.float32)

    for name in ("config.json", "raw/config.json", "export_manifest.json"):
        assert json.loads((out / name).read_text())["flow_config"]["time_warp_start_step"] == start_step, name


def test_the_recipe_refuses_a_model_subfolder(tmp_path: Path):
    text = _config_text(tmp_path, dllm_extra="", extra="")
    text = text.replace("  torch_dtype: float32\n", "  torch_dtype: float32\n  subfolder: raw\n")
    (tmp_path / "run.yaml").write_text(text)

    with pytest.raises(ValueError, match="does not train from model.subfolder"):
        LafaSFTRecipe(load_yaml_config(str(tmp_path / "run.yaml")))


def test_a_trained_run_generates_from_a_yaml_before_and_after_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """Train, then generate from the checkpoint and from its export with ``examples/dllm_generate/generate.py``."""
    _write_inputs(tmp_path)
    mp.spawn(_train_and_save, args=(str(tmp_path), "  ema_decay: 0.5", ""), nprocs=1)
    (checkpoint,) = (tmp_path / "checkpoints").glob("epoch_0_step_*")
    out = export_lafa_checkpoint(checkpoint, tmp_path / "export", dtype=torch.float32)
    loaded = []

    def load_on_cpu(path: str, **kwargs: object) -> LafaForCausalLM:
        loaded.append(Path(path))
        model = LafaForCausalLM(LafaConfig.from_pretrained(path), BACKEND)
        shards = sorted(Path(path).glob("*.safetensors"))
        model.load_state_dict({name: tensor for shard in shards for name, tensor in load_file(str(shard)).items()})
        return model

    monkeypatch.setattr(utils.NeMoAutoModelForCausalLM, "from_pretrained", load_on_cpu)

    for checkpoint_path in (checkpoint, out):
        (tmp_path / "generate.yaml").write_text(
            f"checkpoint: {checkpoint_path}\nsampler: lafa\nprompt: [w1 w2 w3]\nsteps: 2\nmax_new_tokens: 6\n"
            "dtype: float32\n"
        )
        monkeypatch.setattr(sys, "argv", ["generate.py", "-c", str(tmp_path / "generate.yaml")])
        generate.main()
        printed = capsys.readouterr().out
        assert "[Prompt 0] w1 w2 w3" in printed and "CHAT GENERATION (lafa, flow)" in printed
        assert ("This is a training checkpoint" in printed) == (checkpoint_path == checkpoint)

    assert loaded == [checkpoint / "model" / "consolidated", out]
