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

"""A Lafa run resumed from a checkpoint is the run that never stopped: bitwise, on two FSDP2 gloo CPU ranks.

Each rank runs LafaStrategy's training micro-batches (grad accumulation 2) with the recipe's step order: optimizer
step, embedding-norm projection, EMA update. The flow draws, the self-conditioning coin and the time warper's
estimation are all active (the warper starts at step 4, estimates every 3rd step, self-conditioning is on at 0.5).

The run goes 40 steps straight, then again 20 steps, a save, a rebuild of everything, a load and 20 more. Everything
the recipe checkpoints must come back: the sharded model (with its norm buffer), the optimizer, the EMA shadows
(through DCP, as the recipe saves them) and the time warper (``time_warper.pt``). The step counter and the seeds are
functions of the step alone, so a resumed step draws what the uninterrupted step drew.

CUDA's float ``cumsum`` raises under deterministic mode, so a bitwise GPU check is not possible; the recipe-level
GPU check is a tolerance comparison, and this test is the exact one.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor, init_device_mesh

from nemo_automodel.components.distributed.config import FSDP2Config
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.config import LafaConfig
from nemo_automodel.components.models.lafa.embed_norm import capture_embedding_row_norms
from nemo_automodel.components.models.lafa.model import LafaForCausalLM
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper
from nemo_automodel.components.training.ema import EMAManager
from nemo_automodel.recipes.dllm.lafa_settings import read_step_settings
from nemo_automodel.recipes.dllm.strategy import LafaStrategy
from nemo_automodel.recipes.dllm.train_lafa import LafaSFTRecipe

pytestmark = pytest.mark.cpu_only

BACKEND = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope="torch", rope_fusion=False)
WORLD_SIZE = 2
GRAD_ACC = 2
SEQUENCE = 16
VOCAB = 65  # odd: the two ranks hold unequal embedding rows
TOTAL_STEPS = 40
SAVE_STEP = 20
BACKBONE = {
    "model_type": "qwen2",
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": VOCAB,
    "max_position_embeddings": 64,
}
FLOW = {
    "bd_size": 4,
    "enable_self_cond": True,
    "adaln_share_layers": False,
    "adaln_gate_init": 1.0,
    "adaln_init_scale": 0.02,
    "freeze_embed": False,
    "freeze_lm_head": False,
    "time_warp_num_bins": 20,
}
DLLM = {
    "ar_loss": True,
    "denoise_mse_weight": 1.0,
    "sc_drop_rate": 0.5,
    "time_warp_start_step": 4,
    "warp_uniform_est": True,
    "warp_est_every": 3,
    "warp_est_samples": 1,
    "embed_norm_project": True,
    "ema_decay": 0.9,
    "ema_start_step": 5,
}


class _Run(SimpleNamespace):
    """One training run: the model, optimizer, EMA, strategy and the stand-in recipe the strategy reads."""


def _build(mesh) -> _Run:
    """Build every piece of a run from scratch, as a fresh process (a resumed one) would."""
    torch.manual_seed(0)
    config = LafaConfig(backbone_config=BACKBONE, flow_config=FLOW, dtype=torch.float32)
    config._attn_implementation = "eager"
    model = LafaForCausalLM(config, BACKEND)
    fully_shard(model, mesh=mesh)
    flow = model.flow
    warper = LafaTimeWarper(
        num_bins=flow.time_warp_num_bins, block_size=flow.bd_size, per_position=flow.time_warp_per_position
    )
    strategy = LafaStrategy(time_warper=warper)
    recipe = SimpleNamespace(
        dist_env=SimpleNamespace(device=torch.device("cpu")),
        model_parts=[model],
        distributed_config=FSDP2Config(),
        te_quantization=None,
        peft_config=None,
        optimizer=[],
        lr_scheduler=None,
        _forward_autocast_dtype=None,
        mask_token_id=None,
        time_warper=warper,
        dllm_strategy=strategy,
        flow_seed=42,
        step_scheduler=SimpleNamespace(step=0, grad_acc_steps=GRAD_ACC),
        _dllm_loss_buffer=[],
        _get_dp_rank=lambda include_cp=False: dist.get_rank(),
        _get_dp_group_size=lambda include_cp=False: WORLD_SIZE,
        _get_cp_group_size=lambda: 1,
        starting_warper_file=None,
        cfg=SimpleNamespace(
            dataloader=SimpleNamespace(is_packed=False),
            validation_dataloaders={},
            get=lambda key, default=None: default,
        ),
        dataloader=SimpleNamespace(dataset=[]),
        val_dataloaders={},
        dllm_pad_block_size=None,
        dllm_pad_seq_len_divisible=flow.bd_size,
        _get_dp_process_group=lambda include_cp=True: dist.group.WORLD,
    )
    recipe.sample_generators = lambda input_ids, *, microbatch_idx, stream=0: LafaSFTRecipe.sample_generators(
        recipe, input_ids, microbatch_idx=microbatch_idx, stream=stream
    )
    recipe.dllm_loss_fn = strategy.create_loss_fn(DLLM)
    strategy.setup_extra(recipe)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    recipe.step_settings = read_step_settings(DLLM, flow)
    ema = EMAManager(model, recipe.step_settings.ema_decay)
    recipe.ema = ema
    return _Run(model=model, strategy=strategy, recipe=recipe, optimizer=optimizer, ema=ema, warper=warper)


def _micro_batches(step: int) -> list[dict[str, torch.Tensor]]:
    """This rank's micro-batches of ``step``: a function of the step and the rank alone."""
    generator = torch.Generator().manual_seed(1000 * step + dist.get_rank())
    batches = []
    for _ in range(GRAD_ACC):
        input_ids = torch.randint(1, VOCAB, (2, SEQUENCE), generator=generator)
        loss_mask = torch.ones(2, SEQUENCE, dtype=torch.long)
        loss_mask[0, :4] = 0
        loss_mask[1, :3] = 0
        batches.append({"input_ids": input_ids, "loss_mask": loss_mask})
    return batches


def _train(run: _Run, steps: range) -> list[torch.Tensor]:
    """Run ``steps`` in the recipe's order and return each step's summed micro-batch loss."""
    strategy, recipe = run.strategy, run.recipe
    losses = []
    for step in steps:
        recipe.step_scheduler.step = step
        batches = _micro_batches(step)
        flow_tokens, ar_tokens = strategy.pre_step(recipe, batches)
        counts = torch.tensor([flow_tokens, ar_tokens], dtype=torch.float64)
        dist.all_reduce(counts)
        loss_buffer: list[torch.Tensor] = []
        for idx, batch in enumerate(batches):
            strategy.forward_backward(
                recipe,
                idx,
                batch,
                loss_buffer=loss_buffer,
                num_diffusion_tokens=int(counts[0]),
                num_ar_tokens=int(counts[1]),
                num_batches=GRAD_ACC,
            )
        strategy.take_loss_sums()
        recipe._dllm_loss_buffer.clear()
        run.optimizer.step()
        run.optimizer.zero_grad()
        LafaSFTRecipe._finish_optimizer_step(recipe)
        losses.append(torch.stack(loss_buffer).sum())
    return torch.stack(losses)


def _snapshot(run: _Run) -> dict[str, torch.Tensor]:
    """Everything a run's future depends on, gathered to full tensors."""
    snapshot = {}
    for name, parameter in run.model.named_parameters():
        snapshot[f"param.{name}"] = parameter.full_tensor().clone()
    for name, shadow in run.ema.state_dict().items():
        snapshot[f"ema.{name}"] = shadow.full_tensor().clone() if isinstance(shadow, DTensor) else shadow.clone()
    snapshot["embed_init_norm"] = run.model.embed_init_norm.clone()
    snapshot["loss_ema"] = run.warper.loss_ema.clone()
    for key, state in run.optimizer.state_dict()["state"].items():
        for field, value in state.items():
            if isinstance(value, DTensor):
                snapshot[f"optim.{key}.{field}"] = value.full_tensor().clone()
            elif isinstance(value, torch.Tensor):
                snapshot[f"optim.{key}.{field}"] = value.clone()
    return snapshot


def _save(run: _Run, directory: Path) -> None:
    """Save as the recipe does: model and optimizer and EMA through DCP, the warper as time_warper.pt on rank 0."""
    model_state, optimizer_state = get_state_dict(run.model, run.optimizer)
    dcp.save({"model": model_state, "optim": optimizer_state}, checkpoint_id=str(directory / "state"))
    dcp.save(run.ema.state_dict(), checkpoint_id=str(directory / "ema"))
    if dist.get_rank() == 0:
        torch.save(run.warper.state_dict(), directory / "time_warper.pt")
    dist.barrier()


def _load(run: _Run, directory: Path) -> None:
    model_state, optimizer_state = get_state_dict(run.model, run.optimizer)
    state = {"model": model_state, "optim": optimizer_state}
    dcp.load(state, checkpoint_id=str(directory / "state"))
    set_state_dict(run.model, run.optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"])
    ema_state = run.ema.state_dict()
    dcp.load(ema_state, checkpoint_id=str(directory / "ema"))
    run.ema.load_state_dict(ema_state)
    run.warper.load_state_dict(torch.load(directory / "time_warper.pt", weights_only=True))


def _worker(rank: int, init_file: str, directory: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD_SIZE)
    torch.set_num_threads(1)
    try:
        mesh = init_device_mesh("cpu", (WORLD_SIZE,), mesh_dim_names=("dp_shard",))
        saved = Path(directory)

        straight = _build(mesh)
        assert capture_embedding_row_norms(straight.model) is True
        straight_losses = _train(straight, range(TOTAL_STEPS))
        straight_snapshot = _snapshot(straight)

        first_half = _build(mesh)
        capture_embedding_row_norms(first_half.model)
        first_losses = _train(first_half, range(SAVE_STEP))
        _save(first_half, saved)
        torch.testing.assert_close(first_losses, straight_losses[:SAVE_STEP], atol=0.0, rtol=0.0)
        mid_snapshot = _snapshot(first_half)

        resumed = _build(mesh)
        # A fresh build has a zero buffer, a fresh EMA and warper: nothing yet equals the saved run's state.
        assert not torch.equal(resumed.warper.loss_ema, mid_snapshot["loss_ema"])
        _load(resumed, saved)
        assert capture_embedding_row_norms(resumed.model) is False, "the checkpoint's norms are kept"
        for name, value in _snapshot(resumed).items():
            assert torch.equal(value, mid_snapshot[name]), f"after loading, {name} differs from the saved run"
        resumed_losses = _train(resumed, range(SAVE_STEP, TOTAL_STEPS))
        resumed_snapshot = _snapshot(resumed)

        assert torch.equal(resumed_losses, straight_losses[SAVE_STEP:]), "losses of steps 21-40"
        for name, value in straight_snapshot.items():
            assert torch.equal(resumed_snapshot[name], value), f"{name} differs after resuming"
        # The comparison is not vacuous: the state moved after the save, and the warper and the EMA were live.
        assert not torch.equal(straight_snapshot["loss_ema"], mid_snapshot["loss_ema"])
        assert not torch.equal(straight_snapshot["loss_ema"], torch.ones_like(straight_snapshot["loss_ema"]))
        ema_name = "ema.backbone.model.embed_tokens.weight"
        assert not torch.equal(straight_snapshot[ema_name], mid_snapshot[ema_name])
    finally:
        dist.destroy_process_group()


def test_resumed_run_equals_the_uninterrupted_run_bitwise(tmp_path: Path):
    """40 steps straight equal 20 steps, a save, a full rebuild, a load and 20 more: losses, weights, EMA, warper."""
    mp.spawn(_worker, args=(str(tmp_path / "init"), str(tmp_path / "checkpoint")), nprocs=WORLD_SIZE, join=True)
