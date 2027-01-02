# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import json
import logging
import os
import time
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import yaml

from nemo_automodel.components.checkpoint.checkpointing import save_losses
from nemo_automodel.components.checkpoint.lifecycle import (
    _RESERVATION_STAGING_SUFFIX,
    CheckpointLifecycle,
)
from nemo_automodel.components.checkpoint.utils import (
    find_latest_checkpoint,
    is_checkpoint_incomplete,
    list_automodel_checkpoints,
    mark_checkpoint_incomplete,
    read_checkpoint_pointer,
    resolve_restore_from_to_checkpoint_dir,
)
from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.models.common.hf_checkpointing_mixin import HFCheckpointingMixin
from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler
from nemo_automodel.components.training.rng import StatefulRNG
from nemo_automodel.recipes.base_recipe import (
    BaseRecipe,
    _is_checkpoint_model_config_compatible,
    _own_checkpoint_subdir,
    is_distributed_stateful,
)

try:
    import expecttest

    HAS_ET = True
except Exception:
    HAS_ET = False


@pytest.fixture(autouse=True)
def _mock_single_rank(monkeypatch):
    """
    Pretend we are running in a single-process, non-distributed setup.
    """
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False, raising=False)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0, raising=False)
    yield


@pytest.fixture(autouse=True)
def _patch_checkpoint_ops(monkeypatch):
    """
    Replace Checkpointer class with a minimal mock that uses torch.save/torch.load
    so that BaseRecipe can operate without the real checkpoint infrastructure.
    """
    from nemo_automodel.components.checkpoint import checkpointing

    class MockCheckpointer:
        """Mock Checkpointer for testing."""

        def __init__(
            self,
            config,
            dp_rank,
            tp_rank,
            pp_rank,
            moe_mesh=None,
            process_group=None,
            pp_group=None,
        ):
            self.config = config
            self.dp_rank = dp_rank
            self.tp_rank = tp_rank
            self.pp_rank = pp_rank
            self.moe_mesh = moe_mesh
            self.process_group = process_group
            self.pp_group = pp_group
            self.lifecycle = CheckpointLifecycle(config=config, process_group=process_group)
            self.distributed_saves = []
            self.distributed_loads = []
            self.global_rank_saves = []
            self.global_rank_loads = []
            self.staging_waits = 0
            self.model_saves = []

        def save_model(
            self,
            model=None,
            weights_path=None,
            peft_config=None,
            tokenizer=None,
            is_final_checkpoint=False,
        ):
            """Save model state dict."""
            del peft_config, tokenizer
            self.model_saves.append((weights_path, is_final_checkpoint))
            if model is None:
                return
            model_dir = os.path.join(weights_path, "model")
            os.makedirs(model_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(model_dir, "model.pt"))

        def load_model(
            self, model, model_path, is_init_step=False, use_checkpoint_id=True, key_mapping=None, quantization=False
        ):
            """Load model state dict."""
            if model is None:
                return
            model.load_state_dict(torch.load(os.path.join(model_path, "model.pt"), weights_only=False))

        def save_optimizer(self, optimizer, model, weights_path, scheduler=None, *, optimizer_part_ids=None):
            """Save optimizer state dict."""
            del model, optimizer_part_ids
            if optimizer is None or not self.config.save_optimizer:
                return
            optim_dir = os.path.join(weights_path, "optim")
            os.makedirs(optim_dir, exist_ok=True)
            torch.save(optimizer.state_dict(), os.path.join(optim_dir, "optimizer.pt"))

        def load_optimizer(self, optimizer, model, weights_path, scheduler=None, *, optimizer_part_ids=None):
            """Load optimizer state dict."""
            del model, scheduler, optimizer_part_ids
            if optimizer is None:
                return
            optim_path = os.path.join(weights_path, "optim")
            optimizer.load_state_dict(torch.load(os.path.join(optim_path, "optimizer.pt"), weights_only=False))

        def async_wait(self):
            """No-op for tests to satisfy BaseRecipe interface."""
            return

        def close(self):
            """No-op for tests to satisfy BaseRecipe interface."""
            return

        def finalize(self):
            """Publish pending test checkpoints and close."""
            self.async_wait()
            self.lifecycle.complete_pending()
            self.close()

        def maybe_wait_for_staging(self):
            """Record calls that wait for asynchronous checkpoint staging."""
            self.staging_waits += 1

        def save_on_dp_ranks(self, state, state_name, path):
            """Save data-parallel-scoped state such as a dataloader."""
            state_dir = os.path.join(path, state_name)
            os.makedirs(state_dir, exist_ok=True)
            if self.tp_rank == 0 and self.pp_rank == 0:
                torch.save(state.state_dict(), os.path.join(state_dir, f"{state_name}.pt"))

        def load_on_dp_ranks(self, state, state_name, path):
            """Load data-parallel-scoped state such as a dataloader."""
            state_dir = os.path.join(path, state_name)
            state.load_state_dict(torch.load(os.path.join(state_dir, f"{state_name}.pt"), weights_only=False))

        def save_on_global_ranks(self, state, state_name, path):
            """Save state unique to each global process rank."""
            self.global_rank_saves.append((state_name, path))
            state_dir = os.path.join(path, state_name)
            os.makedirs(state_dir, exist_ok=True)
            torch.save(state.state_dict(), os.path.join(state_dir, f"{state_name}.pt"))

        def load_on_global_ranks(self, state, state_name, path):
            """Load state unique to each global process rank."""
            self.global_rank_loads.append((state_name, path))
            state_dir = os.path.join(path, state_name)
            state.load_state_dict(torch.load(os.path.join(state_dir, f"{state_name}.pt"), weights_only=False))

        def save_distributed_state(self, state, state_name, path):
            """Save stateful object through distributed-checkpoint route."""
            self.distributed_saves.append((state_name, path))
            state_dir = os.path.join(path, state_name)
            os.makedirs(state_dir, exist_ok=True)
            torch.save(state.state_dict(), os.path.join(state_dir, f"{state_name}.pt"))

        def load_distributed_state(self, state, state_name, path):
            """Load stateful object through distributed-checkpoint route."""
            self.distributed_loads.append((state_name, path))
            state_dir = os.path.join(path, state_name)
            state.load_state_dict(torch.load(os.path.join(state_dir, f"{state_name}.pt"), weights_only=False))

    monkeypatch.setattr(checkpointing, "Checkpointer", MockCheckpointer)
    yield


class _DummyStateful:
    """
    Lightweight object that mimics the *load_state_dict/state_dict* API.
    """

    def __init__(self):
        """
        ctor
        """
        self.foo = torch.tensor(0.0)

    def state_dict(self):
        """
        retrieve state
        """
        return {"foo": self.foo.clone()}

    def load_state_dict(self, state):
        """
        restore state
        """
        self.foo = state["foo"].clone()


class _DummyDistributedStateful(_DummyStateful):
    """Stateful test object that opts into distributed checkpointing."""

    use_distributed_checkpointing = True


class _ToyModel(HFCheckpointingMixin, nn.Linear):
    """
    Toy model that inherits from HFCheckpointingMixin for testing save_pretrained.
    """

    def __init__(self, in_features, out_features, bias=False):
        nn.Linear.__init__(self, in_features, out_features, bias=bias)


def _checkpoint_dir_names(path):
    """Return AutoModel checkpoint directory names under path sorted by step."""
    names = [p.name for p in path.glob("epoch_*_step_*") if p.is_dir()]
    return sorted(names, key=lambda name: int(name.rsplit("_", maxsplit=1)[1]))


def _simulate_interrupted_save(checkpoint_dir, step, epoch=0):
    """Create the on-disk remains of a save that died before publishing.

    Mirrors what a wall-clock kill leaves behind mid-save: the step directory
    exists and carries the in-progress marker, the model shard is half written,
    and ``optim/`` was never reached.

    Args:
        checkpoint_dir: Checkpoint root the recipe writes into.
        step: Step of the interrupted save.
        epoch: Epoch of the interrupted save.

    Returns:
        Path of the leftover checkpoint directory.
    """
    leftover = checkpoint_dir / f"epoch_{epoch}_step_{step}"
    (leftover / "model").mkdir(parents=True)
    (leftover / "model" / "model.pt").write_bytes(b"truncated")
    mark_checkpoint_incomplete(leftover)
    return leftover


class _ToyRecipe(BaseRecipe):
    """
    Minimal concrete implementation of BaseRecipe for testing.
    """

    def __init__(self, checkpoint_dir, cfg_dict=None, max_recent_checkpoints="default"):
        super().__init__()

        from nemo_automodel.components.checkpoint.checkpointing import Checkpointer, CheckpointingConfig

        checkpoint_config_kwargs = dict(
            enabled=True,
            checkpoint_dir=str(checkpoint_dir),
            model_save_format="safetensors",
            model_cache_dir="",
            model_repo_id="",
            save_consolidated=False,
            is_peft=False,
            model_state_dict_keys=[],
        )
        if max_recent_checkpoints != "default":
            checkpoint_config_kwargs["max_recent_checkpoints"] = max_recent_checkpoints
        checkpoint_config = CheckpointingConfig(**checkpoint_config_kwargs)

        self.checkpointer = Checkpointer(
            config=checkpoint_config,
            dp_rank=0,
            tp_rank=0,
            pp_rank=0,
            moe_mesh=None,
        )

        self.model = _ToyModel(2, 2, bias=False)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        self.custom_state = _DummyStateful()
        self.peft_config = None

        if cfg_dict is None:
            cfg_dict = {"test": "config"}
        self.cfg = ConfigNode(cfg_dict)


def test_save_checkpoint_serializes_effective_config_overrides(tmp_path):
    """Checkpoint YAML records live recipe overrides rather than loaded defaults."""
    recipe = _ToyRecipe(
        tmp_path,
        cfg_dict={
            "step_scheduler": {
                "num_epochs": 1,
                "global_batch_size": 1,
                "local_batch_size": 1,
            },
            "dataset": {"n_passages": 4, "use_text_in_document": False},
            "tokenizer": {"p_max_length": 4096, "image_longest_edge": 1284},
            "optimizer": {"lr": 2e-6},
            "model": {"pretrained_model_name_or_path": "toy/default"},
        },
    )
    recipe.cfg.step_scheduler.num_epochs = 3
    recipe.cfg.step_scheduler.global_batch_size = 8
    recipe.cfg.step_scheduler.local_batch_size = 4
    recipe.cfg.dataset.n_passages = 2
    recipe.cfg.dataset.use_text_in_document = True
    recipe.cfg.tokenizer.p_max_length = 8192
    recipe.cfg.tokenizer.image_longest_edge = 1120
    recipe.cfg.optimizer.lr = 1e-5
    recipe.cfg.model.pretrained_model_name_or_path = "toy/effective"

    recipe.save_checkpoint(epoch=2, step=53, train_loss=0.0)

    with (tmp_path / "epoch_2_step_53" / "config.yaml").open() as config_file:
        saved = yaml.safe_load(config_file)
    assert saved["step_scheduler"] == {
        "num_epochs": 3,
        "global_batch_size": 8,
        "local_batch_size": 4,
    }
    assert saved["dataset"] == {"n_passages": 2, "use_text_in_document": True}
    assert saved["tokenizer"] == {"p_max_length": 8192, "image_longest_edge": 1120}
    assert saved["optimizer"] == {"lr": 1e-5}
    assert saved["model"] == {"pretrained_model_name_or_path": "toy/effective"}
    assert _is_checkpoint_model_config_compatible(recipe.cfg, tmp_path / "epoch_2_step_53") == (
        True,
        "model signature matches",
    )


def test_save_checkpoint_serializes_yaml_safe_runtime_values(tmp_path, monkeypatch):
    """Live targets and dtypes are serialized while environment placeholders stay unresolved."""
    monkeypatch.setenv("CHECKPOINT_TEST_SECRET", "resolved-secret")
    recipe = _ToyRecipe(
        tmp_path,
        cfg_dict={
            "model": {
                "_target_": "builtins.len",
                "torch_dtype": "bfloat16",
            },
            "callback_fn": "builtins.len",
            "secret_token": "${oc.env:CHECKPOINT_TEST_SECRET}",
        },
    )
    recipe.cfg.model._target_ = sorted
    recipe.cfg.model.torch_dtype = torch.float32
    recipe.cfg.callback_fn = sum

    recipe.save_checkpoint(epoch=0, step=1, train_loss=0.0)

    config_path = tmp_path / "epoch_0_step_1" / "config.yaml"
    saved_text = config_path.read_text()
    saved = yaml.safe_load(saved_text)
    assert saved["model"] == {"_target_": "builtins.sorted", "torch_dtype": "float32"}
    assert saved["callback_fn"] == "builtins.sum"
    assert saved["secret_token"] == "${oc.env:CHECKPOINT_TEST_SECRET}"
    assert "resolved-secret" not in saved_text

    roundtrip = ConfigNode(saved)
    assert roundtrip.model._target_ is sorted
    assert roundtrip.model.torch_dtype == "float32"
    assert roundtrip.callback_fn is sum
    assert roundtrip.secret_token == "resolved-secret"


def test_recipe_autocast_preserves_fp32_parameter_storage():
    """Configured compute autocast must not mutate resident/master parameters."""
    recipe = BaseRecipe.__new__(BaseRecipe)
    recipe.__dict__["distributed_config"] = SimpleNamespace(autocast_dtype=torch.bfloat16)
    recipe.__dict__["dist_env"] = SimpleNamespace(device=torch.device("cpu"))
    linear = nn.Linear(2, 2, dtype=torch.float32)

    with recipe._autocast_context():
        output = linear(torch.ones(1, 2, dtype=torch.float32))

    assert output.dtype == torch.bfloat16
    assert linear.weight.dtype == torch.float32


def test_dp_allreduce_uses_world_group_without_device_mesh(tmp_path, monkeypatch):
    """
    DDP does not create a device mesh, so DP reductions should use the default
    process group instead of returning the rank-local tensor unchanged.
    """
    recipe_inst = _ToyRecipe(tmp_path)
    recipe_inst.device_mesh = None
    calls = []

    def fake_all_reduce(tensor, op=None, group=None):
        calls.append((op, group, tensor.device))
        tensor.add_(6.0)

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True, raising=False)
    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False, raising=False)

    reduced = recipe_inst._dp_allreduce(torch.tensor(2.0))

    assert reduced.item() == 8.0
    assert len(calls) == 1
    assert calls[0][0] == torch.distributed.ReduceOp.SUM
    assert calls[0][1] is None


def test_step_throughput_counts_context_parallel_flops_once(monkeypatch):
    """CP ranks hold their DP replica's unsharded batch, so its FLOPs count once, like its tokens."""
    dp_size, cp_size = 2, 2
    recipe = BaseRecipe.__new__(BaseRecipe)
    recipe.__dict__["dist_env"] = SimpleNamespace(device=torch.device("cpu"), world_size=dp_size * cp_size)
    recipe.__dict__["timestamp"] = 10.0
    recipe.__dict__["mfu_calculator"] = SimpleNamespace(
        get_flops=lambda input_ids: 1e12 * input_ids.numel(), reference_mfu=100.0
    )

    def dp_allreduce(tensor, op=torch.distributed.ReduceOp.SUM, include_cp=False):
        # Every rank of the reduced group holds the same per-rank value.
        return tensor * (dp_size * cp_size if include_cp else dp_size)

    recipe.__dict__["_dp_allreduce"] = dp_allreduce
    monkeypatch.setattr(time, "perf_counter", lambda: 12.0)

    tps, mfu = recipe._step_throughput([{"input_ids": torch.ones(1, 8, dtype=torch.long)}], num_tokens_in_batch=16)

    assert tps == pytest.approx(8.0)
    # 8 TFLOPs per DP replica x 2 replicas = 16 TFLOPs, over 2 s on 4 GPUs with a 100 TFLOP/s peak.
    assert mfu == pytest.approx(2.0)


def test_step_throughput_with_null_calculator_keeps_token_rate(monkeypatch):
    recipe = BaseRecipe()
    recipe.timestamp = 10.0
    monkeypatch.setattr(time, "perf_counter", lambda: 12.0)

    tps, mfu = recipe._step_throughput([{"input_ids": torch.ones(1, 8, dtype=torch.long)}], num_tokens_in_batch=16)

    assert tps == 8.0
    assert mfu is None


def test_optimizer_checkpoint_part_ids_use_global_pipeline_stage_indices(tmp_path):
    recipe_inst = _ToyRecipe(tmp_path)
    recipe_inst.pp = SimpleNamespace(
        info=SimpleNamespace(
            stages=[
                SimpleNamespace(stage_index=3),
                SimpleNamespace(stage_index=11),
            ]
        )
    )

    assert recipe_inst._get_optimizer_checkpoint_part_ids() == [3, 11]


def test_find_latest_checkpoint(tmp_path):
    """Verify that latest checkpoint discovery supports legacy step-based directory names."""
    (tmp_path / "epoch_0_step_1").mkdir()
    (tmp_path / "step_20").mkdir()
    (tmp_path / "epoch_3_step_5").mkdir()
    (tmp_path / "misc").mkdir()  # should be ignored

    latest = find_latest_checkpoint(tmp_path)
    assert latest is not None
    assert latest.name == "step_20", "Did not pick the highest step directory"


@pytest.mark.skipif(not HAS_ET, reason="expecttest required")
@pytest.mark.parametrize("symlink_supported", [True, False])
def test_save_and_load_roundtrip(tmp_path, symlink_supported, monkeypatch):
    """
    End-to-end test for BaseRecipe.save_checkpoint/load_checkpoint.

    The test:
      1. Creates a toy recipe.
      2. Performs a single optimizer step and mutates the extra stateful obj.
      3. Saves a checkpoint.
      4. Further mutates the model/extra-state.
      5. Calls load_checkpoint() and asserts that everything was restored to
         the values existing *at save time*.
    """
    print(expecttest)
    recipe_inst = _ToyRecipe(tmp_path)

    # Perform one training step so parameters / optimizer state differ from init.
    x = torch.randn(4, 2)
    recipe_inst.model.train()
    loss = recipe_inst.model(x).sum()
    loss.backward()
    recipe_inst.optimizer.step()

    # Mutate the auxiliary object.
    recipe_inst.custom_state.foo += 1

    # Snapshot for later comparison.
    weight_after_step = recipe_inst.model.weight.clone()
    foo_after_step = recipe_inst.custom_state.foo.clone()

    # Patch os.symlink to raise OSError if symlink_supported is False
    if not symlink_supported:

        def raise_os_error(*args, **kwargs):
            raise OSError("Symlink not supported")

        monkeypatch.setattr(os, "symlink", raise_os_error)

    # Save checkpoint.
    recipe_inst.save_checkpoint(epoch=0, step=0, train_loss=float(loss.item()))

    # Check that the correct indicator exists (symlink or text file)
    latest_link = tmp_path / "LATEST"
    latest_txt = tmp_path / "LATEST.txt"

    if symlink_supported:
        assert latest_link.exists(follow_symlinks=False)
        assert not latest_txt.exists()
    else:
        assert not latest_link.exists(follow_symlinks=False)
        assert latest_txt.exists()

    # Further modify everything so that restore must actually change data back.
    recipe_inst.model.weight.data.add_(42.0)
    recipe_inst.custom_state.foo += 5

    # Sanity check that things are indeed different now.
    assert not torch.allclose(recipe_inst.model.weight, weight_after_step)
    assert not torch.allclose(recipe_inst.custom_state.foo, foo_after_step)

    # Restore from latest checkpoint in the directory using 'LATEST' keyword.
    recipe_inst.load_checkpoint(restore_from="LATEST")

    # Expect exact values from the moment of save().
    assert torch.allclose(recipe_inst.model.weight, weight_after_step)
    assert torch.allclose(recipe_inst.custom_state.foo, foo_after_step)


def test_distributed_stateful_routes_through_distributed_checkpointing(tmp_path):
    """Objects that opt in use checkpointer distributed save/load hooks."""
    recipe_inst = _ToyRecipe(tmp_path)
    recipe_inst.distributed_state = _DummyDistributedStateful()
    recipe_inst.distributed_state.foo += 7
    saved_foo = recipe_inst.distributed_state.foo.clone()

    recipe_inst.save_checkpoint(epoch=0, step=10, train_loss=1.0)

    recipe_inst.distributed_state.foo += 13
    recipe_inst.load_checkpoint(restore_from="LATEST")

    ckpt_dir = str(tmp_path / "epoch_0_step_10")
    assert torch.allclose(recipe_inst.distributed_state.foo, saved_foo)
    assert recipe_inst.checkpointer.distributed_saves == [("distributed_state", ckpt_dir)]
    assert recipe_inst.checkpointer.distributed_loads == [("distributed_state", ckpt_dir)]


def test_ranked_rng_routes_through_global_rank_checkpointing(tmp_path):
    """BaseRecipe saves and loads ranked RNG state through the global-rank helpers."""
    recipe_inst = _ToyRecipe(tmp_path)
    recipe_inst.rng = StatefulRNG(seed=42, ranked=True)

    recipe_inst.save_checkpoint(epoch=0, step=10, train_loss=1.0)
    recipe_inst.load_checkpoint(restore_from="LATEST")

    ckpt_dir = str(tmp_path / "epoch_0_step_10")
    assert recipe_inst.checkpointer.global_rank_saves == [("rng", ckpt_dir)]
    assert recipe_inst.checkpointer.global_rank_loads == [("rng", ckpt_dir)]


@pytest.mark.parametrize("wait_for_staging", [False, True])
def test_save_checkpoint_optionally_waits_for_async_staging(tmp_path, wait_for_staging):
    """The staging wait is opt-in so default async checkpoint behavior is unchanged."""
    recipe_inst = _ToyRecipe(tmp_path)
    recipe_inst.checkpointer.config.wait_for_staging = wait_for_staging

    recipe_inst.save_checkpoint(epoch=0, step=0, train_loss=1.0)

    assert recipe_inst.checkpointer.staging_waits == int(wait_for_staging)


def test_save_checkpoint_skips_optimizer_when_disabled(tmp_path):
    """checkpoint.save_optimizer=False must skip writing optimizer state entirely."""
    recipe_inst = _ToyRecipe(tmp_path)
    recipe_inst.checkpointer.config.save_optimizer = False

    recipe_inst.save_checkpoint(epoch=0, step=0, train_loss=1.0)

    assert not (tmp_path / "epoch_0_step_0" / "optim").exists()
    # Model saving is unaffected.
    assert (tmp_path / "epoch_0_step_0" / "model").exists()


def test_save_checkpoint_writes_optimizer_by_default(tmp_path):
    """Default behavior (save_optimizer=True) is unchanged: optim/ is still written."""
    recipe_inst = _ToyRecipe(tmp_path)

    recipe_inst.save_checkpoint(epoch=0, step=0, train_loss=1.0)

    assert (tmp_path / "epoch_0_step_0" / "optim").exists()


def test_untrack_state_removes_state_from_checkpoint_tracking(tmp_path):
    """untrack_state lets recipes opt out of automatic checkpoint tracking."""
    recipe_inst = _ToyRecipe(tmp_path)
    recipe_inst.distributed_state = _DummyDistributedStateful()

    recipe_inst.untrack_state("distributed_state")
    recipe_inst.save_checkpoint(epoch=0, step=11, train_loss=1.0)

    assert recipe_inst.checkpointer.distributed_saves == []
    assert not (tmp_path / "epoch_0_step_11" / "distributed_state").exists()


def test_is_distributed_stateful_requires_opt_in_and_state_api():
    """The distributed checkpoint route is only for explicit stateful objects."""
    assert is_distributed_stateful(_DummyDistributedStateful()) is True
    assert is_distributed_stateful(_DummyStateful()) is False
    assert is_distributed_stateful(SimpleNamespace(use_distributed_checkpointing=True)) is False


def test_load_checkpoint_fresh_start_empty_dir(tmp_path):
    """
    Test that load_checkpoint() with restore_from=None and empty directory works (fresh start).
    """
    recipe_inst = _ToyRecipe(tmp_path)

    # Should succeed - no checkpoints exist
    recipe_inst.load_checkpoint(restore_from=None)


def test_setup_and_maybe_collect_garbage(tmp_path, monkeypatch):
    recipe_inst = _ToyRecipe(tmp_path)
    recipe_inst.step_scheduler = SimpleNamespace(gc_every_steps=2, step=1)

    class _GC:
        def __init__(self):
            self.run_called = []

        def run(self, step_count):
            self.run_called.append(step_count)

    gc_obj = _GC()
    monkeypatch.setattr("nemo_automodel.recipes.base_recipe.GarbageCollection", lambda gc_every_steps: gc_obj)

    recipe_inst._setup_garbage_collection()
    assert recipe_inst.garbage_collector is gc_obj

    recipe_inst._maybe_collect_garbage()
    assert gc_obj.run_called == [1]

    recipe_inst.step_scheduler.step = 2
    recipe_inst._maybe_collect_garbage()
    assert gc_obj.run_called == [1, 2]


def test_load_checkpoint_auto_detect_restores_latest(tmp_path):
    """
    Test that load_checkpoint() with restore_from=None auto-detects and restores the
    latest checkpoint when one exists (the old default behavior).
    """
    recipe_inst = _ToyRecipe(tmp_path)

    # Perform training and save checkpoint
    x = torch.randn(4, 2)
    loss = recipe_inst.model(x).sum()
    loss.backward()
    recipe_inst.optimizer.step()

    weight_after_step = recipe_inst.model.weight.clone()
    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=float(loss.item()))

    # Modify model
    recipe_inst.model.weight.data.add_(42.0)
    assert not torch.allclose(recipe_inst.model.weight, weight_after_step)

    # Load with restore_from=None should auto-detect and restore
    recipe_inst.load_checkpoint(restore_from=None)

    # Should restore to saved state
    assert torch.allclose(recipe_inst.model.weight, weight_after_step)


def test_load_checkpoint_with_latest_keyword(tmp_path):
    """
    Test that restore_from='LATEST' loads the latest checkpoint.
    """
    recipe_inst = _ToyRecipe(tmp_path)

    # Perform training and save checkpoint
    x = torch.randn(4, 2)
    loss = recipe_inst.model(x).sum()
    loss.backward()
    recipe_inst.optimizer.step()

    weight_after_step = recipe_inst.model.weight.clone()
    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=float(loss.item()))

    # Modify model
    recipe_inst.model.weight.data.add_(42.0)
    assert not torch.allclose(recipe_inst.model.weight, weight_after_step)

    # Load using 'LATEST' keyword
    recipe_inst.load_checkpoint(restore_from="LATEST")

    # Should restore to saved state
    assert torch.allclose(recipe_inst.model.weight, weight_after_step)


def test_load_checkpoint_with_latest_keyword_case_insensitive(tmp_path):
    """
    Test that restore_from='latest' (lowercase) also works.
    """
    recipe_inst = _ToyRecipe(tmp_path)

    # Save checkpoint
    x = torch.randn(4, 2)
    loss = recipe_inst.model(x).sum()
    loss.backward()
    recipe_inst.optimizer.step()

    weight_after_step = recipe_inst.model.weight.clone()
    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=float(loss.item()))

    # Modify model
    recipe_inst.model.weight.data.add_(42.0)

    # Load using lowercase 'latest'
    recipe_inst.load_checkpoint(restore_from="latest")

    # Should restore to saved state
    assert torch.allclose(recipe_inst.model.weight, weight_after_step)


@pytest.mark.parametrize("model,compatible", [("toy/model-a", True), ("toy/model-a2", False)])
def test_load_checkpoint_explicit_restore_incompatible_warns_and_continues(tmp_path, model, compatible):
    """
    When an explicit restore_from is given (e.g. "LATEST"), an incompatible
    checkpoint still proceeds with the restore -- the user explicitly asked
    for that checkpoint, so we honour the request and just warn.
    """
    # Create a checkpoint with a specific model signature
    recipe_a = _ToyRecipe(tmp_path, cfg_dict={"model": {"pretrained_model_name_or_path": "toy/model-a"}})

    x = torch.randn(4, 2)
    loss = recipe_a.model(x).sum()
    loss.backward()
    recipe_a.optimizer.step()
    weight_after_step = recipe_a.model.weight.clone()
    recipe_a.save_checkpoint(epoch=0, step=100, train_loss=float(loss.item()))

    # Attempt to restore with a (possibly different) model signature using the 'LATEST' keyword
    recipe_b = _ToyRecipe(tmp_path, cfg_dict={"model": {"pretrained_model_name_or_path": model}})

    # Should NOT raise - always restores with explicit restore_from; warns if incompatible
    recipe_b.load_checkpoint(restore_from="LATEST")

    # Both compatible and incompatible cases restore the checkpoint weights
    # because restore_from was explicitly set.
    assert torch.allclose(recipe_b.model.weight, weight_after_step)


def test_load_checkpoint_autodetect_skips_incompatible(tmp_path):
    """
    When restore_from is None (auto-detect), an incompatible checkpoint is
    SKIPPED -- this prevents stale/leftover checkpoints from a different
    training run (e.g. PEFT vs full fine-tune) from breaking training.
    """
    # Create a checkpoint with model-a
    recipe_a = _ToyRecipe(tmp_path, cfg_dict={"model": {"pretrained_model_name_or_path": "toy/model-a"}})

    x = torch.randn(4, 2)
    loss = recipe_a.model(x).sum()
    loss.backward()
    recipe_a.optimizer.step()
    weight_after_step = recipe_a.model.weight.clone()
    recipe_a.save_checkpoint(epoch=0, step=100, train_loss=float(loss.item()))

    # Create a new recipe with a DIFFERENT model signature and auto-detect (restore_from=None)
    recipe_b = _ToyRecipe(tmp_path, cfg_dict={"model": {"pretrained_model_name_or_path": "toy/model-b"}})
    weight_before_load = recipe_b.model.weight.clone()

    # Auto-detect should skip the incompatible checkpoint
    recipe_b.load_checkpoint(restore_from=None)

    # Weights should NOT have been restored (incompatible → skipped)
    assert torch.allclose(recipe_b.model.weight, weight_before_load)
    assert not torch.allclose(recipe_b.model.weight, weight_after_step)


@pytest.mark.parametrize(("step", "is_async"), [(100, False), (200, False), (200, True)])
def test_load_checkpoint_moves_run_off_another_models_checkpoints(tmp_path, step, is_async):
    """
    A run whose checkpoint_dir holds another model's checkpoints trains in a
    subdirectory of its own. The configured LATEST follows publication, and
    both runs can still resume from their own checkpoint.
    """
    model_b = {"model": {"pretrained_model_name_or_path": "toy/model-b"}}
    model_a = {"model": {"pretrained_model_name_or_path": "toy/model-a"}}
    recipe_a = _ToyRecipe(tmp_path, cfg_dict=model_a)
    with torch.no_grad():
        recipe_a.model.weight.fill_(0.25)
    recipe_a.save_checkpoint(epoch=0, step=100, train_loss=0.0)

    recipe_b = _ToyRecipe(tmp_path, cfg_dict=model_b)
    weight_before_load = recipe_b.model.weight.clone()
    recipe_b.load_checkpoint(restore_from=None)

    own_dir = recipe_b.checkpointer.config.checkpoint_dir
    assert own_dir == os.path.join(str(tmp_path), _own_checkpoint_subdir(recipe_b.cfg))
    assert torch.equal(recipe_b.model.weight, weight_before_load)
    with torch.no_grad():
        recipe_b.model.weight.fill_(0.5)
    recipe_b.checkpointer.config.is_async = is_async
    recipe_b.save_checkpoint(epoch=0, step=step, train_loss=0.0)
    if is_async:
        assert (tmp_path / "LATEST").resolve() == tmp_path / "epoch_0_step_100"
        recipe_b.checkpointer.lifecycle.complete_pending()

    with open(tmp_path / "epoch_0_step_100" / "config.yaml") as f:
        assert yaml.safe_load(f)["model"]["pretrained_model_name_or_path"] == "toy/model-a"
    published = os.path.join(own_dir, f"epoch_0_step_{step}")
    assert str((tmp_path / "LATEST").resolve()) == published
    assert resolve_restore_from_to_checkpoint_dir(tmp_path, "LATEST") == published

    original = _ToyRecipe(tmp_path, cfg_dict=model_a)
    original.load_checkpoint()
    assert original.checkpointer.config.checkpoint_dir == str(tmp_path)
    assert torch.equal(original.model.weight, torch.full_like(original.model.weight, 0.25))

    relaunch = _ToyRecipe(tmp_path, cfg_dict=model_b)
    relaunch.load_checkpoint(restore_from=None)
    assert relaunch.checkpointer.config.checkpoint_dir == own_dir
    assert torch.equal(relaunch.model.weight, torch.full_like(relaunch.model.weight, 0.5))


def test_load_checkpoint_resumes_redirected_run_with_equivalent_numeric_settings(tmp_path):
    first = _ToyRecipe(tmp_path, cfg_dict={"model": {"pretrained_model_name_or_path": "toy/other"}})
    first.save_checkpoint(epoch=0, step=100, train_loss=0.0)

    def config(theta, factor, tied):
        return {
            "model": {
                "pretrained_model_name_or_path": "toy/model",
                "rope_theta": theta,
                "rope_scaling": {"factor": [factor]},
                "tie_word_embeddings": tied,
            },
        }

    writer = _ToyRecipe(tmp_path, cfg_dict=config(10000, 2, True))
    writer.load_checkpoint()
    with torch.no_grad():
        writer.model.weight.fill_(0.5)
    writer.save_checkpoint(epoch=0, step=100, train_loss=0.0)

    relaunch = _ToyRecipe(tmp_path, cfg_dict=config(10000.0, 2.0, 1))
    relaunch.load_checkpoint()

    assert relaunch.checkpointer.config.checkpoint_dir == writer.checkpointer.config.checkpoint_dir
    assert torch.equal(relaunch.model.weight, torch.full_like(relaunch.model.weight, 0.5))


def test_load_checkpoint_keeps_directory_without_another_models_checkpoint(tmp_path):
    """An empty directory, the run's own checkpoints, an explicit restore_from, or disabled checkpointing keep checkpoint_dir."""
    model_a = {"model": {"pretrained_model_name_or_path": "toy/model-a"}}
    first = _ToyRecipe(tmp_path, cfg_dict=model_a)
    first.load_checkpoint(restore_from=None)
    assert first.checkpointer.config.checkpoint_dir == str(tmp_path)
    first.save_checkpoint(epoch=0, step=100, train_loss=0.0)

    same_model = _ToyRecipe(tmp_path, cfg_dict=model_a)
    same_model.load_checkpoint(restore_from=None)
    assert same_model.checkpointer.config.checkpoint_dir == str(tmp_path)

    other_model = _ToyRecipe(tmp_path, cfg_dict={"model": {"pretrained_model_name_or_path": "toy/model-b"}})
    other_model.load_checkpoint(restore_from="LATEST")
    assert other_model.checkpointer.config.checkpoint_dir == str(tmp_path)
    other_model.checkpointer.config.enabled = False
    other_model.load_checkpoint(restore_from=None)
    assert other_model.checkpointer.config.checkpoint_dir == str(tmp_path)


def test_own_checkpoint_subdir_is_stable_and_separates_incompatible_runs():
    """The subdirectory name repeats on every launch of a run and differs between incompatible runs."""
    lora = {"model": {"pretrained_model_name_or_path": "org/Model-7B"}, "peft": {"dim": 8}}
    name = _own_checkpoint_subdir(ConfigNode(lora))

    assert name.startswith("Model-7B-") and len(name) == len("Model-7B-") + 8
    assert _own_checkpoint_subdir(ConfigNode(lora)) == name
    assert _own_checkpoint_subdir(ConfigNode({"model": {"pretrained_model_name_or_path": "org/Model-7B"}})) != name
    assert _own_checkpoint_subdir(
        ConfigNode({"model": {"pretrained_model_name_or_path": "/data/my model:v2/"}})
    ).startswith("my_model_v2-")
    assert _own_checkpoint_subdir(ConfigNode({})).startswith("model-")


def test_load_checkpoint_autodetect_skips_peft_mismatch(tmp_path):
    """
    A checkpoint saved with PEFT config is incompatible with a non-PEFT run
    (and vice-versa) because the checkpoint format differs (adapter-only vs
    full model). Auto-detect should skip such checkpoints.
    """
    # Save a checkpoint WITH a peft section in config
    recipe_peft = _ToyRecipe(
        tmp_path,
        cfg_dict={
            "model": {"pretrained_model_name_or_path": "toy/model-a"},
            "peft": {"dim": 8, "alpha": 32},
        },
    )
    x = torch.randn(4, 2)
    loss = recipe_peft.model(x).sum()
    loss.backward()
    recipe_peft.optimizer.step()
    recipe_peft.save_checkpoint(epoch=0, step=100, train_loss=float(loss.item()))

    # Create a new recipe WITHOUT peft (same model architecture)
    recipe_no_peft = _ToyRecipe(
        tmp_path,
        cfg_dict={
            "model": {"pretrained_model_name_or_path": "toy/model-a"},
        },
    )
    weight_before_load = recipe_no_peft.model.weight.clone()

    # Auto-detect should skip because PEFT mismatch
    recipe_no_peft.load_checkpoint(restore_from=None)

    # Weights should NOT have been restored
    assert torch.allclose(recipe_no_peft.model.weight, weight_before_load)


def test_load_checkpoint_with_latest_no_checkpoints_warns(tmp_path):
    """
    Test that restore_from='LATEST' with no checkpoints warns and continues.
    """
    recipe_inst = _ToyRecipe(tmp_path)

    # Should not raise, just warn and return
    recipe_inst.load_checkpoint(restore_from="LATEST")


def test_load_checkpoint_with_subdirectory_name(tmp_path):
    """
    Test that restore_from='epoch_0_step_100' (subdirectory name) works.
    This is a convenience feature - it looks in checkpoint_dir for the subdirectory.
    """
    recipe_inst = _ToyRecipe(tmp_path)

    # Perform training and save checkpoint
    x = torch.randn(4, 2)
    loss = recipe_inst.model(x).sum()
    loss.backward()
    recipe_inst.optimizer.step()

    weight_after_step = recipe_inst.model.weight.clone()
    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=float(loss.item()))

    # Modify model
    recipe_inst.model.weight.data.add_(42.0)
    assert not torch.allclose(recipe_inst.model.weight, weight_after_step)

    # Load using just the subdirectory name (no path separator)
    recipe_inst.load_checkpoint(restore_from="epoch_0_step_100")

    # Should restore to saved state
    assert torch.allclose(recipe_inst.model.weight, weight_after_step)


def test_load_checkpoint_with_full_path(tmp_path):
    """
    Test that restore_from with full path works.
    """
    recipe_inst = _ToyRecipe(tmp_path)

    # Perform training and save checkpoint
    x = torch.randn(4, 2)
    loss = recipe_inst.model(x).sum()
    loss.backward()
    recipe_inst.optimizer.step()

    weight_after_step = recipe_inst.model.weight.clone()
    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=float(loss.item()))

    # Modify model
    recipe_inst.model.weight.data.add_(42.0)

    # Load using full path
    ckpt_path = tmp_path / "epoch_0_step_100"
    recipe_inst.load_checkpoint(restore_from=str(ckpt_path))

    # Should restore to saved state
    assert torch.allclose(recipe_inst.model.weight, weight_after_step)


def test_load_checkpoint_nonexistent_subdirectory_fails(tmp_path):
    """
    Test that restore_from with non-existent subdirectory name fails with helpful error.
    """
    recipe_inst = _ToyRecipe(tmp_path)

    # Create some checkpoints for the error message to list
    (tmp_path / "epoch_0_step_100").mkdir()
    (tmp_path / "epoch_0_step_200").mkdir()

    # Try to load non-existent checkpoint
    with pytest.raises(FileNotFoundError, match="Checkpoint directory does not exist"):
        recipe_inst.load_checkpoint(restore_from="epoch_0_step_999")


def test_load_checkpoint_nonexistent_path_fails(tmp_path):
    """
    Test that restore_from with non-existent full path fails with helpful error.
    """
    recipe_inst = _ToyRecipe(tmp_path)

    # Try to load non-existent path
    with pytest.raises(FileNotFoundError, match="Checkpoint directory does not exist"):
        recipe_inst.load_checkpoint(restore_from=str(tmp_path / "nonexistent_checkpoint"))


def test_load_checkpoint_multiple_checkpoints_with_latest(tmp_path):
    """
    Test that 'LATEST' correctly picks the highest step number among multiple checkpoints.
    """
    recipe_inst = _ToyRecipe(tmp_path)

    # Save multiple checkpoints
    for step in [50, 100, 75, 200]:
        x = torch.randn(4, 2)
        loss = recipe_inst.model(x).sum()
        loss.backward()
        recipe_inst.optimizer.step()

        if step == 200:
            # Save the state at step 200 for verification
            weight_at_step_200 = recipe_inst.model.weight.clone()

        recipe_inst.save_checkpoint(epoch=0, step=step, train_loss=float(loss.item()))

    # Modify model
    recipe_inst.model.weight.data.add_(42.0)

    # Load with LATEST - should pick step 200
    recipe_inst.load_checkpoint(restore_from="LATEST")

    # Should restore to step 200 state
    assert torch.allclose(recipe_inst.model.weight, weight_at_step_200)


def test_checkpoint_retention_default_keeps_all_checkpoints(tmp_path):
    """Without checkpoint.max_recent_checkpoints, checkpoint retention preserves existing keep-all behavior."""
    recipe_inst = _ToyRecipe(tmp_path)

    for step in [50, 100, 75, 200]:
        x = torch.randn(4, 2)
        loss = recipe_inst.model(x).sum()
        loss.backward()
        recipe_inst.optimizer.step()
        recipe_inst.save_checkpoint(epoch=0, step=step, train_loss=float(loss.item()))

    assert recipe_inst.checkpointer.config.max_recent_checkpoints is None
    assert _checkpoint_dir_names(tmp_path) == [
        "epoch_0_step_50",
        "epoch_0_step_75",
        "epoch_0_step_100",
        "epoch_0_step_200",
    ]


def test_checkpoint_retention_explicit_none_keeps_all_checkpoints(tmp_path):
    """checkpoint.max_recent_checkpoints=None keeps all checkpoints for users who need the full history."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=None)

    for step in [50, 100, 75, 200]:
        x = torch.randn(4, 2)
        loss = recipe_inst.model(x).sum()
        loss.backward()
        recipe_inst.optimizer.step()
        recipe_inst.save_checkpoint(epoch=0, step=step, train_loss=float(loss.item()))

    assert _checkpoint_dir_names(tmp_path) == [
        "epoch_0_step_50",
        "epoch_0_step_75",
        "epoch_0_step_100",
        "epoch_0_step_200",
    ]


def test_step_scheduler_log_includes_checkpoint_retention_policy(tmp_path, caplog):
    """Startup logs should tell users whether checkpoint retention is bounded or disabled."""
    step_scheduler = SimpleNamespace(
        grad_acc_steps=1,
        ckpt_every_steps=5,
        gc_every_steps=None,
        epoch=0,
        num_epochs=1,
        val_every_steps=10,
        max_steps=20,
    )

    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=2)
    with caplog.at_level(logging.INFO):
        recipe_inst._log_step_scheduler_details(step_scheduler)

    assert "Checkpoint retention" in caplog.text
    assert "keeping the most recent 2 checkpoint directories" in caplog.text
    assert "plus pointer-protected checkpoints" in caplog.text
    assert "checkpoint.max_recent_checkpoints=2" in caplog.text

    caplog.clear()
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=None)
    with caplog.at_level(logging.INFO):
        recipe_inst._log_step_scheduler_details(step_scheduler)

    assert "disabled; keeping all checkpoints" in caplog.text
    assert "checkpoint.max_recent_checkpoints=None" in caplog.text

    caplog.clear()
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=2)
    recipe_inst.checkpointer.config.enabled = False
    with caplog.at_level(logging.INFO):
        recipe_inst._log_step_scheduler_details(step_scheduler)

    assert "inactive because checkpointing is disabled" in caplog.text
    assert "keeping the most recent" not in caplog.text


def test_save_checkpoint_replaces_interrupted_checkpoint_dir(tmp_path):
    """Re-saving a step whose previous save was interrupted replaces the leftover directory.

    Checkpoint directory names are derived from the step, so a resumed run
    recomputes the interrupted step and lands on the same path. Treating that as
    fatal aborted rank 0 while the other ranks blocked in the next collective,
    and every later resume window repeated the same collision.
    """
    recipe_inst = _ToyRecipe(tmp_path)
    leftover = _simulate_interrupted_save(tmp_path, step=100)

    x = torch.randn(4, 2)
    loss = recipe_inst.model(x).sum()
    loss.backward()
    recipe_inst.optimizer.step()
    weight_at_step_100 = recipe_inst.model.weight.clone()
    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=float(loss.item()))

    assert not is_checkpoint_incomplete(leftover)
    assert (leftover / "optim").is_dir()
    assert (leftover / "model" / "model.pt").read_bytes() != b"truncated"

    recipe_inst.model.weight.data.add_(42.0)
    recipe_inst.load_checkpoint(restore_from="LATEST")
    assert torch.allclose(recipe_inst.model.weight, weight_at_step_100)


def test_checkpoint_dir_is_marked_incomplete_while_the_save_is_in_flight(tmp_path, monkeypatch):
    """The in-progress marker covers the whole save window so an interruption stays detectable."""
    recipe_inst = _ToyRecipe(tmp_path)
    observed_during_save = []
    original_save_optimizer = recipe_inst.checkpointer.save_optimizer

    def record_then_save(optimizer, model, weights_path, *args, **kwargs):
        observed_during_save.append(is_checkpoint_incomplete(weights_path))
        return original_save_optimizer(optimizer, model, weights_path, *args, **kwargs)

    monkeypatch.setattr(recipe_inst.checkpointer, "save_optimizer", record_then_save)
    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=1.0)

    assert observed_during_save == [True]
    assert not is_checkpoint_incomplete(tmp_path / "epoch_0_step_100")


def test_async_checkpoint_stays_incomplete_until_it_is_published(tmp_path):
    """An async save is only resumable once the deferred publication runs.

    ``LATEST`` for an async save is advanced on the following call, so a job
    killed in between leaves a directory that resume must skip.
    """
    recipe_inst = _ToyRecipe(tmp_path)
    config = recipe_inst.checkpointer.config
    if not hasattr(config, "is_async"):
        raise ValueError("CheckpointingConfig has no field 'is_async'")
    config.is_async = True

    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=1.0)

    checkpoint = tmp_path / "epoch_0_step_100"
    assert is_checkpoint_incomplete(checkpoint)
    assert find_latest_checkpoint(tmp_path) is None

    recipe_inst.checkpointer.lifecycle.complete_pending()

    assert not is_checkpoint_incomplete(checkpoint)
    assert os.path.basename(str(find_latest_checkpoint(tmp_path))) == "epoch_0_step_100"


def test_find_latest_checkpoint_skips_interrupted_checkpoint(tmp_path):
    """Without a LATEST pointer the step scan must not resume from an interrupted save."""
    (tmp_path / "epoch_0_step_100").mkdir()
    _simulate_interrupted_save(tmp_path, step=200)

    latest = find_latest_checkpoint(tmp_path)

    assert latest is not None
    assert latest.name == "epoch_0_step_100"


def test_find_latest_checkpoint_skips_interrupted_pointer_target(tmp_path):
    """A LATEST pointer aimed at an interrupted save falls back to the newest complete checkpoint.

    Re-saving a step that LATEST already targets rewrites that directory in
    place, so an interruption there leaves the pointer aimed at a partial
    checkpoint. Returning it would resume from half-written state.
    """
    complete = tmp_path / "epoch_0_step_50"
    complete.mkdir()
    interrupted = _simulate_interrupted_save(tmp_path, step=100)
    os.symlink(interrupted.name, tmp_path / "LATEST")

    latest = find_latest_checkpoint(tmp_path)

    assert latest is not None
    assert os.path.basename(str(latest)) == "epoch_0_step_50"


def test_find_latest_checkpoint_returns_none_when_only_pointer_target_is_interrupted(tmp_path):
    """With no complete checkpoint to fall back to, auto-resume starts fresh instead of loading a partial one."""
    interrupted = _simulate_interrupted_save(tmp_path, step=100)
    os.symlink(interrupted.name, tmp_path / "LATEST")

    assert find_latest_checkpoint(tmp_path) is None


def test_restore_from_pointer_skips_interrupted_target(tmp_path):
    """An explicit pointer restore does not resolve to a checkpoint an interrupted save left partial."""
    complete = tmp_path / "epoch_0_step_50"
    complete.mkdir()
    interrupted = _simulate_interrupted_save(tmp_path, step=100)
    os.symlink(interrupted.name, tmp_path / "LATEST")

    resolved = resolve_restore_from_to_checkpoint_dir(tmp_path, "LATEST")

    assert os.path.basename(str(resolved)) == "epoch_0_step_50"


def test_checkpoint_lifecycle_state_machine(tmp_path):
    """Walk a checkpoint through published -> interrupted -> ignored -> replaced -> published.

    Each transition is asserted on the two pieces of state that define it: whether
    the directory carries the in-progress marker, and what resume resolves to.
    """
    recipe_inst = _ToyRecipe(tmp_path)
    checkpoint = tmp_path / "epoch_0_step_100"

    # published: marker cleared, LATEST advanced, resume selects it.
    x = torch.randn(4, 2)
    loss = recipe_inst.model(x).sum()
    loss.backward()
    recipe_inst.optimizer.step()
    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=float(loss.item()))
    assert not is_checkpoint_incomplete(checkpoint)
    assert os.path.basename(str(find_latest_checkpoint(tmp_path))) == "epoch_0_step_100"

    # interrupted: a save that died before publication leaves the marker behind.
    mark_checkpoint_incomplete(checkpoint)
    assert is_checkpoint_incomplete(checkpoint)

    # ignored: neither the LATEST pointer nor the step scan will resume from it.
    assert find_latest_checkpoint(tmp_path) is None
    assert resolve_restore_from_to_checkpoint_dir(tmp_path, "LATEST") is None

    # replaced: re-saving the same step reclaims the directory instead of failing.
    loss = recipe_inst.model(x).sum()
    loss.backward()
    recipe_inst.optimizer.step()
    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=float(loss.item()))

    # published again.
    assert not is_checkpoint_incomplete(checkpoint)
    assert os.path.basename(str(find_latest_checkpoint(tmp_path))) == "epoch_0_step_100"


def test_save_checkpoint_refuses_to_overwrite_a_published_checkpoint(tmp_path):
    """A published checkpoint is never silently destroyed by re-running its step.

    Only unpublished directories are reclaimed. Overwriting a published one would
    discard a restorable checkpoint and change what pointers aimed at it resolve to,
    so the save aborts with an actionable error.
    """
    recipe_inst = _ToyRecipe(tmp_path)
    x = torch.randn(4, 2)
    loss = recipe_inst.model(x).sum()
    loss.backward()
    recipe_inst.optimizer.step()
    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=float(loss.item()))
    published_weights = (tmp_path / "epoch_0_step_100" / "model" / "model.pt").read_bytes()

    with pytest.raises(FileExistsError, match="already holds a published checkpoint"):
        recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=1.0)

    # The existing checkpoint is untouched and still resumable.
    assert (tmp_path / "epoch_0_step_100" / "model" / "model.pt").read_bytes() == published_weights
    assert not is_checkpoint_incomplete(tmp_path / "epoch_0_step_100")


@pytest.mark.parametrize(
    "failing_operation",
    ["shutil.rmtree", "os.makedirs", "mark_checkpoint_incomplete", "clear_checkpoint_incomplete"],
)
def test_rank_0_filesystem_failure_aborts_every_rank(tmp_path, monkeypatch, failing_operation):
    """Every rank-0 filesystem step in the lifecycle aborts collectively when it fails.

    Each of these runs on rank 0 alone and is followed by a collective, so an
    exception escaping there would leave the other ranks blocked until the cluster
    reaps the job. The reduction must fire before the raise.
    """
    recipe_inst = _ToyRecipe(tmp_path)
    if failing_operation == "shutil.rmtree":
        _simulate_interrupted_save(tmp_path, step=100)
    reduce_calls = []

    def fail(*args, **kwargs):
        raise OSError("injected failure")

    def record_all_reduce(tensor, op=None, group=None):
        reduce_calls.append(int(tensor.item()))

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True, raising=False)
    monkeypatch.setattr(torch.distributed, "all_reduce", record_all_reduce, raising=False)
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False, raising=False)
    monkeypatch.setattr(f"nemo_automodel.components.checkpoint.lifecycle.{failing_operation}", fail)

    with pytest.raises(RuntimeError, match="Failed to (prepare|publish)"):
        recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=1.0)

    # Rank 0 reported the failure through the reduction before raising.
    assert reduce_calls[-1] == 1


def test_pointer_unlink_failure_during_pruning_aborts_every_rank(tmp_path, monkeypatch):
    """Removing a stale pointer is a rank-0 unlink, so its failure must also be collective.

    Retention runs on rank 0 between two barriers; an ``os.remove`` error escaping
    there is the same hang pattern as the original bug.
    """
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)
    # A pointer whose target never existed is stale, so pruning tries to remove it.
    os.symlink("epoch_0_step_999", tmp_path / "LOWEST_VAL")
    reduce_calls = []

    def fail_remove(link_name):
        raise OSError("read-only file system")

    monkeypatch.setattr(recipe_inst.checkpointer.lifecycle, "_remove_checkpoint_pointer", fail_remove)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True, raising=False)
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, op=None, group=None: reduce_calls.append(int(tensor.item())),
        raising=False,
    )
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False, raising=False)

    with pytest.raises(RuntimeError, match="Failed to publish checkpoint"):
        recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=1.0)

    assert reduce_calls[-1] == 1


@pytest.mark.parametrize("failure_point", ["latest_pointer", "marker_clear"])
def test_failed_publication_leaves_checkpoint_unpublished_and_replaceable(tmp_path, monkeypatch, failure_point):
    """A partially completed publication never exposes or wedges the new checkpoint.

    Publication has two filesystem mutations: move ``LATEST`` while the directory
    is marked, then clear the marker. If either fails, resume must select the prior
    checkpoint and a later save of the failed step must be able to replace it.
    """
    recipe_inst = _ToyRecipe(tmp_path)
    recipe_inst.save_checkpoint(epoch=0, step=50, train_loss=1.0)

    def fail(*args, **kwargs):
        raise OSError("injected publication failure")

    with monkeypatch.context() as patch:
        if failure_point == "latest_pointer":
            patch.setattr(recipe_inst.checkpointer.lifecycle, "_update_checkpoint_pointer", fail)
        else:
            patch.setattr("nemo_automodel.components.checkpoint.lifecycle.clear_checkpoint_incomplete", fail)

        with pytest.raises(RuntimeError, match="Failed to publish checkpoint"):
            recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=1.0)

    failed_checkpoint = tmp_path / "epoch_0_step_100"
    assert is_checkpoint_incomplete(failed_checkpoint)
    assert os.path.basename(str(find_latest_checkpoint(tmp_path))) == "epoch_0_step_50"

    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=1.0)

    assert not is_checkpoint_incomplete(failed_checkpoint)
    assert os.path.basename(str(find_latest_checkpoint(tmp_path))) == "epoch_0_step_100"


def test_failed_reservation_leaves_no_resumable_checkpoint(tmp_path, monkeypatch):
    """A reservation that fails must not leave a directory that looks published.

    The absence of the marker is what distinguishes a published checkpoint from an
    unpublished one, so a directory created without its marker would be resumed from
    as if complete, and would then block every later save of that step.
    """
    recipe_inst = _ToyRecipe(tmp_path)

    def fail_mark(checkpoint_dir):
        raise OSError("disk quota exceeded")

    monkeypatch.setattr("nemo_automodel.components.checkpoint.lifecycle.mark_checkpoint_incomplete", fail_mark)

    with pytest.raises(RuntimeError, match="Failed to prepare"):
        recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=1.0)

    assert not (tmp_path / "epoch_0_step_100").exists()
    assert find_latest_checkpoint(tmp_path) is None

    # The step stays saveable once the underlying problem clears.
    monkeypatch.undo()
    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=1.0)
    assert os.path.basename(str(find_latest_checkpoint(tmp_path))) == "epoch_0_step_100"


def test_reservation_staging_directory_is_ignored_and_cleaned_up(tmp_path):
    """A staging directory left by a reservation that died is invisible, then cleared.

    Reservation builds the marked directory under a staging name and renames it into
    place, so a process that stops midway leaves the staging directory rather than an
    unmarked checkpoint.
    """
    stale = tmp_path / f"epoch_0_step_100{_RESERVATION_STAGING_SUFFIX}deadbeef"
    stale.mkdir()

    assert find_latest_checkpoint(tmp_path) is None
    assert list_automodel_checkpoints(tmp_path) == []

    recipe_inst = _ToyRecipe(tmp_path)
    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=1.0)

    assert not stale.exists()
    assert os.path.basename(str(find_latest_checkpoint(tmp_path))) == "epoch_0_step_100"


def test_rank_0_non_oserror_failure_aborts_every_rank(tmp_path, monkeypatch):
    """A non-OSError raised by a rank-0 step is still reported to every rank.

    The steps reach ``state_dict()``, ``torch.save``, and pointer publication, which
    raise RuntimeError and pickling errors as well as OSError. Catching only OSError
    let those escape on rank 0 while its peers blocked in the next collective.
    """
    recipe_inst = _ToyRecipe(tmp_path)
    reduce_calls = []

    def fail_torch_save(*args, **kwargs):
        raise RuntimeError("PytorchStreamWriter failed writing file")

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True, raising=False)
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, op=None, group=None: reduce_calls.append(int(tensor.item())),
        raising=False,
    )
    monkeypatch.setattr(torch.distributed, "barrier", lambda group=None: None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False, raising=False)
    monkeypatch.setattr("nemo_automodel.recipes.base_recipe.torch.save", fail_torch_save)

    with pytest.raises(RuntimeError, match="Failed to write custom_state state") as excinfo:
        recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=1.0)

    assert reduce_calls[-1] == 1
    # The original failure is preserved on the rank that observed it.
    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert "PytorchStreamWriter" in str(excinfo.value.__cause__)


def test_rank_0_failure_aborts_ranks_that_did_not_perform_it(tmp_path, monkeypatch):
    """A rank that runs no filesystem work still aborts when rank 0's step failed."""
    recipe_inst = _ToyRecipe(tmp_path)

    def rank_0_reported_failure(tensor, op=None, group=None):
        tensor.fill_(1)

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True, raising=False)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 1, raising=False)
    monkeypatch.setattr(torch.distributed, "all_reduce", rank_0_reported_failure, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False, raising=False)

    with pytest.raises((RuntimeError, FileExistsError)):
        recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=1.0)

    assert not (tmp_path / "epoch_0_step_100").exists()


def test_save_losses_writes_json_for_local_checkpoint_dir(tmp_path):
    """The loss metadata helper still lands next to a local checkpoint."""
    save_losses({"train_loss": 1.5, "val_loss": 0.25}, str(tmp_path))

    with open(tmp_path / "losses.json") as f:
        assert json.load(f) == {"train_loss": 1.5, "val_loss": 0.25}


def test_save_losses_does_not_raise_when_the_directory_is_missing(tmp_path, caplog):
    """A failed loss-metadata write warns instead of raising on rank 0."""
    with caplog.at_level(logging.WARNING):
        save_losses({"train_loss": 1.0}, str(tmp_path / "absent"))

    assert "Failed to write checkpoint loss metadata" in caplog.text


def test_restore_from_named_pointer_rejects_interrupted_target(tmp_path):
    """A non-LATEST pointer at an interrupted save raises instead of resolving to the pointer path.

    Falling through would return ``<checkpoint_dir>/LOWEST_VAL``, which is the
    symlink itself and resolves straight back to the incomplete checkpoint.
    """
    interrupted = _simulate_interrupted_save(tmp_path, step=100)
    os.symlink(interrupted.name, tmp_path / "LOWEST_VAL")

    with pytest.raises(RuntimeError, match="LOWEST_VAL"):
        resolve_restore_from_to_checkpoint_dir(tmp_path, "LOWEST_VAL")


@pytest.mark.parametrize("path_kind", ["name", "absolute"])
def test_restore_from_directory_rejects_interrupted_checkpoint(tmp_path, path_kind):
    """An explicit directory cannot bypass the incomplete-checkpoint marker."""
    interrupted = _simulate_interrupted_save(tmp_path, step=100)
    restore_from = interrupted.name if path_kind == "name" else os.fspath(interrupted)

    with pytest.raises(RuntimeError, match="left incomplete"):
        resolve_restore_from_to_checkpoint_dir(tmp_path, restore_from)


def test_save_losses_does_not_raise_when_multistorageclient_is_missing(tmp_path, monkeypatch, caplog):
    """A missing MSC install warns instead of raising ImportError on rank 0.

    ``save_losses`` runs on rank 0 before a barrier, so any escaping exception
    strands the other ranks.
    """
    import nemo_automodel.components.checkpoint.checkpointing as checkpointing_module

    monkeypatch.setattr(checkpointing_module, "MSC_AVAILABLE", False, raising=False)

    with caplog.at_level(logging.WARNING):
        save_losses({"train_loss": 1.0}, "msc://bucket/run/epoch_0_step_1")

    assert "Failed to write checkpoint loss metadata" in caplog.text


def test_checkpoint_lifecycle_is_skipped_for_msc_checkpoint_dir(tmp_path, monkeypatch, caplog):
    """MSC DCP checkpoints keep their existing behavior without local lifecycle markers."""
    recipe_inst = _ToyRecipe(tmp_path)
    remote_checkpoint = "msc://bucket/run/epoch_0_step_100"
    monkeypatch.chdir(tmp_path)

    def fail(*args, **kwargs):
        raise AssertionError("filesystem-only lifecycle operation used for MSC checkpoint")

    monkeypatch.setattr("nemo_automodel.components.checkpoint.lifecycle.shutil.rmtree", fail)
    monkeypatch.setattr("nemo_automodel.components.checkpoint.lifecycle.mark_checkpoint_incomplete", fail)

    with caplog.at_level(logging.WARNING):
        recipe_inst.checkpointer.lifecycle.reserve(remote_checkpoint)
        recipe_inst.checkpointer.lifecycle.reserve(remote_checkpoint)

    assert (tmp_path / "msc:" / "bucket" / "run" / "epoch_0_step_100").is_dir()
    assert is_checkpoint_incomplete(remote_checkpoint) is False
    assert "interrupted-save detection and automatic stale-directory replacement are unavailable" in caplog.text


def test_publish_msc_checkpoint_does_not_clear_local_marker(tmp_path, monkeypatch):
    """MSC publication keeps the legacy local pointer but skips the filesystem-only commit marker."""
    recipe_inst = _ToyRecipe(tmp_path)
    remote_checkpoint = "msc://bucket/run/epoch_0_step_100"
    published = []

    monkeypatch.setattr(
        recipe_inst.checkpointer.lifecycle,
        "_update_checkpoint_pointer",
        lambda link_name, target_dir: published.append((link_name, target_dir)),
    )

    def fail_clear(*args, **kwargs):
        raise AssertionError("filesystem marker clear used for MSC checkpoint")

    monkeypatch.setattr("nemo_automodel.components.checkpoint.lifecycle.clear_checkpoint_incomplete", fail_clear)

    recipe_inst.checkpointer.lifecycle._publish_checkpoint(remote_checkpoint)

    assert published == [("LATEST", remote_checkpoint)]


def test_interrupted_lowest_val_target_does_not_poison_best_metric_tracking(tmp_path):
    """A marked LOWEST_VAL target must not seed the best-metric baseline.

    Its ``losses.json`` records a metric the run can never restore. Seeding
    ``_best_val_loss`` from it leaves the cached value below every later
    checkpoint, so LOWEST_VAL is never recreated even after pruning removes the
    marked target and its pointer.
    """
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=2)
    interrupted = _simulate_interrupted_save(tmp_path, step=100)
    (interrupted / "losses.json").write_text('{"val_loss": 0.1}')
    recipe_inst.checkpointer.lifecycle._update_checkpoint_pointer("LOWEST_VAL", str(interrupted))

    for step, val in [(200, 0.2), (300, 0.15)]:
        x = torch.randn(4, 2)
        loss = recipe_inst.model(x).sum()
        loss.backward()
        recipe_inst.optimizer.step()
        recipe_inst.save_checkpoint(epoch=0, step=step, train_loss=float(loss.item()), val_loss={"val_loss": val})

    best = read_checkpoint_pointer(tmp_path, "LOWEST_VAL")
    assert best is not None, "LOWEST_VAL was never recreated after the marked target was pruned"
    assert best.name == "epoch_0_step_300"
    assert recipe_inst.checkpointer.lifecycle._best_val_loss == 0.15


def test_checkpoint_retention_still_protects_complete_pointer_target(tmp_path):
    """Pointer protection is unchanged for checkpoints that completed normally."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)
    complete = tmp_path / "epoch_0_step_100"
    complete.mkdir()
    recipe_inst.checkpointer.lifecycle._update_checkpoint_pointer("LOWEST_VAL", str(complete))

    x = torch.randn(4, 2)
    loss = recipe_inst.model(x).sum()
    loss.backward()
    recipe_inst.optimizer.step()
    recipe_inst.save_checkpoint(epoch=0, step=200, train_loss=float(loss.item()))

    assert _checkpoint_dir_names(tmp_path) == ["epoch_0_step_100", "epoch_0_step_200"]
    assert read_checkpoint_pointer(tmp_path, "LOWEST_VAL") is not None


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("restore_source", ["auto", "LATEST", "explicit"])
def test_interrupted_save_lifecycle_resumes_from_the_last_complete_checkpoint(tmp_path, is_async, restore_source):
    """Across sync/async saves and restore sources, resume never lands on a partial checkpoint.

    Saves step 100 normally, then simulates an interruption while re-saving it,
    which is the reported failure: the resumed run recomputes step 100 and the
    leftover directory is what it must not load.
    """
    recipe_inst = _ToyRecipe(tmp_path)
    config = recipe_inst.checkpointer.config
    if not hasattr(config, "is_async"):
        raise ValueError("CheckpointingConfig has no field 'is_async'")
    config.is_async = is_async

    x = torch.randn(4, 2)
    loss = recipe_inst.model(x).sum()
    loss.backward()
    recipe_inst.optimizer.step()
    weight_at_step_100 = recipe_inst.model.weight.clone()
    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=float(loss.item()))
    if is_async:
        recipe_inst.checkpointer.lifecycle.complete_pending()

    # The re-save of step 100 is interrupted after the directory is reserved.
    checkpoint = tmp_path / "epoch_0_step_100"
    mark_checkpoint_incomplete(checkpoint)

    recipe_inst.model.weight.data.add_(42.0)
    if restore_source == "auto":
        assert find_latest_checkpoint(tmp_path) is None
        recipe_inst.load_checkpoint()
        # No complete checkpoint remains, so training legitimately starts fresh.
        assert not torch.allclose(recipe_inst.model.weight, weight_at_step_100)
    elif restore_source == "LATEST":
        assert resolve_restore_from_to_checkpoint_dir(tmp_path, "LATEST") is None
    else:
        with pytest.raises(RuntimeError, match="left incomplete"):
            recipe_inst.load_checkpoint(restore_from="epoch_0_step_100")
        assert not torch.allclose(recipe_inst.model.weight, weight_at_step_100)


def test_checkpoint_retention_evicts_interrupted_checkpoint_dir(tmp_path):
    """An interrupted checkpoint never occupies a retention slot and is not left behind."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=2)
    _simulate_interrupted_save(tmp_path, step=400)

    for step in [100, 200, 300]:
        x = torch.randn(4, 2)
        loss = recipe_inst.model(x).sum()
        loss.backward()
        recipe_inst.optimizer.step()
        recipe_inst.save_checkpoint(epoch=0, step=step, train_loss=float(loss.item()))

    assert _checkpoint_dir_names(tmp_path) == ["epoch_0_step_200", "epoch_0_step_300"]


def test_checkpoint_retention_max_recent_one_preserves_latest_resume(tmp_path):
    """checkpoint.max_recent_checkpoints=1 prunes older checkpoints and keeps LATEST resumable."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)

    for step in [50, 100, 200]:
        x = torch.randn(4, 2)
        loss = recipe_inst.model(x).sum()
        loss.backward()
        recipe_inst.optimizer.step()
        if step == 200:
            weight_at_step_200 = recipe_inst.model.weight.clone()
        recipe_inst.save_checkpoint(epoch=0, step=step, train_loss=float(loss.item()))

    assert _checkpoint_dir_names(tmp_path) == ["epoch_0_step_200"]

    recipe_inst.model.weight.data.add_(42.0)
    recipe_inst.load_checkpoint(restore_from="LATEST")
    assert torch.allclose(recipe_inst.model.weight, weight_at_step_200)


def test_checkpoint_retention_max_recent_two_sliding_window(tmp_path):
    """checkpoint.max_recent_checkpoints=2 keeps the two highest-step checkpoint directories, plus pointer targets."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=2)

    for step in [50, 200, 100, 300]:
        x = torch.randn(4, 2)
        loss = recipe_inst.model(x).sum()
        loss.backward()
        recipe_inst.optimizer.step()
        recipe_inst.save_checkpoint(epoch=0, step=step, train_loss=float(loss.item()))

    assert _checkpoint_dir_names(tmp_path) == ["epoch_0_step_200", "epoch_0_step_300"]


def test_checkpoint_retention_ignores_non_automodel_step_directories(tmp_path):
    """Retention only prunes AutoModel-owned epoch_<n>_step_<n> checkpoint directories."""
    backup_dir = tmp_path / "backup_step_50"
    backup_dir.mkdir()
    (backup_dir / "keep.txt").write_text("not an AutoModel checkpoint")
    legacy_checkpoint = tmp_path / "step_300"
    legacy_checkpoint.mkdir()
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)

    for step in [100, 200]:
        x = torch.randn(4, 2)
        loss = recipe_inst.model(x).sum()
        loss.backward()
        recipe_inst.optimizer.step()
        recipe_inst.save_checkpoint(epoch=0, step=step, train_loss=float(loss.item()))

    assert _checkpoint_dir_names(tmp_path) == ["epoch_0_step_200"]
    assert (backup_dir / "keep.txt").read_text() == "not an AutoModel checkpoint"
    assert legacy_checkpoint.is_dir()


def test_checkpoint_retention_ignores_non_pointer_text_files(tmp_path):
    """Plain text files do not pin old checkpoints unless they look like pointer fallback files."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)

    for step in [100, 200]:
        x = torch.randn(4, 2)
        loss = recipe_inst.model(x).sum()
        loss.backward()
        recipe_inst.optimizer.step()
        recipe_inst.save_checkpoint(epoch=0, step=step, train_loss=float(loss.item()))
        if step == 100:
            (tmp_path / "notes.txt").write_text("epoch_0_step_100/losses.json")

    assert _checkpoint_dir_names(tmp_path) == ["epoch_0_step_200"]
    assert (tmp_path / "notes.txt").exists()


def test_checkpoint_retention_preserves_lowest_val_pointer_target(tmp_path):
    """Retention preserves checkpoints targeted by LOWEST_VAL even outside the latest window."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)

    for step, val_loss in [(100, 0.1), (200, 0.9)]:
        x = torch.randn(4, 2)
        loss = recipe_inst.model(x).sum()
        loss.backward()
        recipe_inst.optimizer.step()
        recipe_inst.save_checkpoint(
            epoch=0,
            step=step,
            train_loss=float(loss.item()),
            val_loss={"val_loss": val_loss},
        )

    assert _checkpoint_dir_names(tmp_path) == ["epoch_0_step_100", "epoch_0_step_200"]
    assert (tmp_path / "LOWEST_VAL").exists(follow_symlinks=False) or (tmp_path / "LOWEST_VAL.txt").exists()
    assert recipe_inst.load_checkpoint(restore_from="epoch_0_step_100") is None


def test_checkpoint_restore_from_lowest_val_text_fallback(tmp_path):
    """restore_from=LOWEST_VAL resolves text fallback pointers, not only symlinks."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)

    x = torch.randn(4, 2)
    loss = recipe_inst.model(x).sum()
    loss.backward()
    recipe_inst.optimizer.step()
    recipe_inst.save_checkpoint(
        epoch=0,
        step=100,
        train_loss=float(loss.item()),
        val_loss={"val_loss": 0.1},
    )
    (tmp_path / "LOWEST_VAL").unlink(missing_ok=True)
    (tmp_path / "LOWEST_VAL.txt").write_text("epoch_0_step_100")

    assert recipe_inst.load_checkpoint(restore_from="LOWEST_VAL") is None


def test_checkpoint_retention_preserves_arbitrary_checkpoint_pointer_target(tmp_path):
    """Retention preserves checkpoints targeted by any top-level checkpoint pointer."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)

    for step in [100, 200, 300]:
        x = torch.randn(4, 2)
        loss = recipe_inst.model(x).sum()
        loss.backward()
        recipe_inst.optimizer.step()
        recipe_inst.save_checkpoint(epoch=0, step=step, train_loss=float(loss.item()))
        if step == 100:
            recipe_inst.checkpointer.lifecycle._update_checkpoint_pointer(
                "PINNED",
                str(tmp_path / "epoch_0_step_100"),
            )

    assert _checkpoint_dir_names(tmp_path) == ["epoch_0_step_100", "epoch_0_step_300"]
    assert (tmp_path / "PINNED").exists(follow_symlinks=False) or (tmp_path / "PINNED.txt").exists()


def test_checkpoint_retention_preserves_pointer_to_file_inside_checkpoint(tmp_path):
    """Retention preserves a checkpoint when a top-level pointer targets a file inside it."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)

    for step in [100, 200, 300]:
        x = torch.randn(4, 2)
        loss = recipe_inst.model(x).sum()
        loss.backward()
        recipe_inst.optimizer.step()
        recipe_inst.save_checkpoint(epoch=0, step=step, train_loss=float(loss.item()))
        if step == 100:
            recipe_inst.checkpointer.lifecycle._update_checkpoint_pointer(
                "PINNED_FILE",
                str(tmp_path / "epoch_0_step_100" / "losses.json"),
            )

    assert _checkpoint_dir_names(tmp_path) == ["epoch_0_step_100", "epoch_0_step_300"]


def test_checkpoint_retention_preserves_text_fallback_pointer_target(tmp_path):
    """Retention preserves checkpoints targeted by symlink fallback text files."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)

    for step in [100, 200, 300]:
        x = torch.randn(4, 2)
        loss = recipe_inst.model(x).sum()
        loss.backward()
        recipe_inst.optimizer.step()
        recipe_inst.save_checkpoint(epoch=0, step=step, train_loss=float(loss.item()))
        if step == 100:
            (tmp_path / "PINNED.txt").write_text("epoch_0_step_100/losses.json")

    assert _checkpoint_dir_names(tmp_path) == ["epoch_0_step_100", "epoch_0_step_300"]


def test_checkpoint_retention_pointer_scan_failure_skips_pruning(tmp_path, monkeypatch, caplog):
    """Pointer discovery failures preserve every checkpoint rather than risking deletion of a pinned target."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)
    for step in [100, 200, 300]:
        (tmp_path / f"epoch_0_step_{step}").mkdir()
    recipe_inst.checkpointer.lifecycle._update_checkpoint_pointer(
        "PINNED",
        str(tmp_path / "epoch_0_step_100"),
    )

    def fail_pointer_scan(_ckpt_root, _checkpoints):
        raise OSError("pointer scan failed")

    monkeypatch.setattr(
        "nemo_automodel.components.checkpoint.lifecycle.find_pointer_protected_checkpoints",
        fail_pointer_scan,
    )
    with caplog.at_level(logging.WARNING):
        recipe_inst.checkpointer.lifecycle._prune_old_checkpoints()

    assert _checkpoint_dir_names(tmp_path) == [
        "epoch_0_step_100",
        "epoch_0_step_200",
        "epoch_0_step_300",
    ]
    assert "skipping pruning" in caplog.text


def test_checkpoint_retention_pointer_classification_failure_skips_pruning(tmp_path, monkeypatch):
    """An I/O error while identifying a top-level pointer must fail closed."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)
    for step in [100, 200, 300]:
        (tmp_path / f"epoch_0_step_{step}").mkdir()
    recipe_inst.checkpointer.lifecycle._update_checkpoint_pointer(
        "PINNED",
        str(tmp_path / "epoch_0_step_100"),
    )
    path_type = type(tmp_path)
    real_lstat = path_type.lstat

    def fail_pinned_lstat(path, *args, **kwargs):
        if path == tmp_path / "PINNED":
            raise OSError("cannot classify pointer")
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(path_type, "lstat", fail_pinned_lstat)

    recipe_inst.checkpointer.lifecycle._prune_old_checkpoints()

    assert _checkpoint_dir_names(tmp_path) == [
        "epoch_0_step_100",
        "epoch_0_step_200",
        "epoch_0_step_300",
    ]


@pytest.mark.parametrize("non_finite_value", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_restored_best_metric_does_not_block_future_best(tmp_path, non_finite_value):
    """A non-finite metric in LOWEST_VAL metadata is ignored when initializing the restored best."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)
    old_checkpoint = tmp_path / "epoch_0_step_100"
    new_checkpoint = tmp_path / "epoch_0_step_200"
    old_checkpoint.mkdir()
    new_checkpoint.mkdir()
    (old_checkpoint / "losses.json").write_text(f'{{"val_loss": {non_finite_value}}}')
    recipe_inst.checkpointer.lifecycle._update_checkpoint_pointer("LOWEST_VAL", str(old_checkpoint))

    recipe_inst.checkpointer.lifecycle._update_best_checkpoint(str(new_checkpoint), 0.5, "val_loss")

    assert read_checkpoint_pointer(tmp_path, "LOWEST_VAL") == new_checkpoint
    assert recipe_inst.checkpointer.lifecycle._best_val_loss == 0.5


@pytest.mark.parametrize("malformed_losses", ["null", "42", "[]", '{"val_loss": 1' + "0" * 400 + "}"])
def test_malformed_restored_best_metric_does_not_block_future_best(tmp_path, malformed_losses):
    """Malformed LOWEST_VAL metadata is ignored when initializing the restored best."""
    recipe_inst = _ToyRecipe(tmp_path)
    old_checkpoint = tmp_path / "epoch_0_step_100"
    new_checkpoint = tmp_path / "epoch_0_step_200"
    old_checkpoint.mkdir()
    new_checkpoint.mkdir()
    (old_checkpoint / "losses.json").write_text(malformed_losses)
    recipe_inst.checkpointer.lifecycle._update_checkpoint_pointer("LOWEST_VAL", str(old_checkpoint))

    recipe_inst.checkpointer.lifecycle._update_best_checkpoint(str(new_checkpoint), 0.5, "val_loss")

    assert read_checkpoint_pointer(tmp_path, "LOWEST_VAL") == new_checkpoint
    assert recipe_inst.checkpointer.lifecycle._best_val_loss == 0.5


def test_non_utf8_restored_best_metric_does_not_block_future_best(tmp_path):
    """Unreadable LOWEST_VAL metadata is ignored when initializing the restored best."""
    recipe_inst = _ToyRecipe(tmp_path)
    old_checkpoint = tmp_path / "epoch_0_step_100"
    new_checkpoint = tmp_path / "epoch_0_step_200"
    old_checkpoint.mkdir()
    new_checkpoint.mkdir()
    (old_checkpoint / "losses.json").write_bytes(b"\xff")
    recipe_inst.checkpointer.lifecycle._update_checkpoint_pointer("LOWEST_VAL", str(old_checkpoint))

    recipe_inst.checkpointer.lifecycle._update_best_checkpoint(str(new_checkpoint), 0.5, "val_loss")

    assert read_checkpoint_pointer(tmp_path, "LOWEST_VAL") == new_checkpoint
    assert recipe_inst.checkpointer.lifecycle._best_val_loss == 0.5


@pytest.mark.parametrize("non_finite_value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_live_metric_does_not_replace_best_pointer(tmp_path, non_finite_value):
    """A live non-finite validation metric is never eligible for LOWEST_VAL."""
    recipe_inst = _ToyRecipe(tmp_path)
    old_checkpoint = tmp_path / "epoch_0_step_100"
    new_checkpoint = tmp_path / "epoch_0_step_200"
    old_checkpoint.mkdir()
    new_checkpoint.mkdir()
    recipe_inst.checkpointer.lifecycle._update_best_checkpoint(str(old_checkpoint), 0.5, "val_loss")

    recipe_inst.checkpointer.lifecycle._update_best_checkpoint(str(new_checkpoint), non_finite_value, "val_loss")

    assert read_checkpoint_pointer(tmp_path, "LOWEST_VAL") == old_checkpoint
    assert recipe_inst.checkpointer.lifecycle._best_val_loss == 0.5


def test_checkpoint_pointer_replace_failure_preserves_existing_target(tmp_path, monkeypatch):
    """A failed atomic pointer swap leaves the previously published pointer intact."""
    recipe_inst = _ToyRecipe(tmp_path)
    old_checkpoint = tmp_path / "epoch_0_step_100"
    new_checkpoint = tmp_path / "epoch_0_step_200"
    old_checkpoint.mkdir()
    new_checkpoint.mkdir()
    recipe_inst.checkpointer.lifecycle._update_checkpoint_pointer("LATEST", str(old_checkpoint))
    real_replace = os.replace

    def fail_latest_replace(source, destination):
        if os.fspath(destination) == os.fspath(tmp_path / "LATEST"):
            raise OSError("filesystem full")
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_latest_replace)

    with pytest.raises(OSError, match="filesystem full"):
        recipe_inst.checkpointer.lifecycle._update_checkpoint_pointer("LATEST", str(new_checkpoint))

    assert read_checkpoint_pointer(tmp_path, "LATEST") == old_checkpoint
    assert not list(tmp_path.glob(".LATEST.*.tmp"))


def test_checkpoint_retention_preserves_lowest_val_after_resume(tmp_path):
    """After resuming, a worse validation checkpoint must not replace the previous LOWEST_VAL target."""
    recipe_a = _ToyRecipe(tmp_path, max_recent_checkpoints=1)

    for step, val_loss in [(100, 0.1), (200, 0.9)]:
        x = torch.randn(4, 2)
        loss = recipe_a.model(x).sum()
        loss.backward()
        recipe_a.optimizer.step()
        recipe_a.save_checkpoint(
            epoch=0,
            step=step,
            train_loss=float(loss.item()),
            val_loss={"val_loss": val_loss},
        )

    recipe_b = _ToyRecipe(tmp_path, max_recent_checkpoints=1)
    recipe_b.load_checkpoint(restore_from="LATEST")
    x = torch.randn(4, 2)
    loss = recipe_b.model(x).sum()
    loss.backward()
    recipe_b.optimizer.step()
    recipe_b.save_checkpoint(
        epoch=0,
        step=300,
        train_loss=float(loss.item()),
        val_loss={"val_loss": 0.8},
    )

    assert _checkpoint_dir_names(tmp_path) == ["epoch_0_step_100", "epoch_0_step_300"]


def test_checkpoint_retention_prune_failure_is_nonfatal(tmp_path, monkeypatch):
    """A failed retention delete leaves extra checkpoints instead of failing the save."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)

    x = torch.randn(4, 2)
    loss = recipe_inst.model(x).sum()
    loss.backward()
    recipe_inst.optimizer.step()
    recipe_inst.save_checkpoint(epoch=0, step=100, train_loss=float(loss.item()))

    def fail_rmtree(_path):
        raise OSError("checkpoint is busy")

    monkeypatch.setattr("nemo_automodel.components.checkpoint.lifecycle.shutil.rmtree", fail_rmtree)

    x = torch.randn(4, 2)
    loss = recipe_inst.model(x).sum()
    loss.backward()
    recipe_inst.optimizer.step()
    recipe_inst.save_checkpoint(epoch=0, step=200, train_loss=float(loss.item()))

    assert _checkpoint_dir_names(tmp_path) == ["epoch_0_step_100", "epoch_0_step_200"]


def test_checkpoint_retention_unreadable_pointer_text_skips_pruning(tmp_path):
    """An unreadable pointer-like text file makes pointer discovery fail closed."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)
    (tmp_path / "PINNED.txt").write_bytes(bytes([0xFF, 0xFE]))

    for step in [100, 200]:
        x = torch.randn(4, 2)
        loss = recipe_inst.model(x).sum()
        loss.backward()
        recipe_inst.optimizer.step()
        recipe_inst.save_checkpoint(epoch=0, step=step, train_loss=float(loss.item()))

    assert _checkpoint_dir_names(tmp_path) == ["epoch_0_step_100", "epoch_0_step_200"]


def test_checkpoint_retention_async_finalization_prunes_pending_checkpoint(tmp_path):
    """Async saves prune only after the pending checkpoint has completed and is published."""
    recipe_inst = _ToyRecipe(tmp_path, max_recent_checkpoints=1)
    recipe_inst.checkpointer.config.is_async = True

    for step in [100, 200]:
        x = torch.randn(4, 2)
        loss = recipe_inst.model(x).sum()
        loss.backward()
        recipe_inst.optimizer.step()
        recipe_inst.save_checkpoint(epoch=0, step=step, train_loss=float(loss.item()))

    assert _checkpoint_dir_names(tmp_path) == ["epoch_0_step_100", "epoch_0_step_200"]

    recipe_inst.checkpointer.finalize()

    assert _checkpoint_dir_names(tmp_path) == ["epoch_0_step_200"]
    assert (tmp_path / "LATEST").exists(follow_symlinks=False) or (tmp_path / "LATEST.txt").exists()


def test_load_checkpoint_path_with_separator_treated_as_full_path(tmp_path):
    """
    Test that restore_from containing path separator is treated as full path,
    not as subdirectory name.
    """
    recipe_inst = _ToyRecipe(tmp_path)

    # Create a nested structure
    nested_dir = tmp_path / "nested"
    nested_dir.mkdir()
    ckpt_dir = nested_dir / "epoch_0_step_100"
    ckpt_dir.mkdir()

    # Manually create checkpoint structure
    model_dir = ckpt_dir / "model"
    model_dir.mkdir()
    torch.save(recipe_inst.model.state_dict(), model_dir / "model.pt")

    optim_dir = ckpt_dir / "optim"
    optim_dir.mkdir()
    torch.save(recipe_inst.optimizer.state_dict(), optim_dir / "optimizer.pt")

    # Also save custom_state since BaseRecipe will try to load it
    torch.save(recipe_inst.custom_state.state_dict(), ckpt_dir / "custom_state.pt")

    # Load using relative path with separator
    recipe_inst.load_checkpoint(restore_from=str(nested_dir / "epoch_0_step_100"))


# ---------------------------------------------------------------------------
# Progress-bar test helpers
# ---------------------------------------------------------------------------


class _FakeRecipe:
    """Minimal stand-in that exposes the two progress-bar helpers."""

    _make_progress_bar = BaseRecipe._make_progress_bar
    _update_progress_bar = BaseRecipe._update_progress_bar


def _make_fake_recipe(max_steps=10, step=0):
    r = _FakeRecipe()
    r.step_scheduler = SimpleNamespace(max_steps=max_steps, step=step)
    return r


# ---------------------------------------------------------------------------
# Tests for MoE auxiliary-loss scaling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pp_enabled", "dp_size", "cp_size", "num_batches", "pp_microbatches", "num_label_tokens"),
    [
        (False, 1, 1, 1, 1, 0),
        (False, 2, 1, 4, 1, 0),
        (False, 1, 2, 3, 1, 0),
        (True, 2, 1, 2, 2, 96),
        (True, 1, 2, 3, 1, 96),
        (True, 2, 1, 3, 1, 0),
    ],
)
def test_moe_aux_gradient_matches_single_process_optimizer_step(
    monkeypatch,
    pp_enabled,
    dp_size,
    cp_size,
    num_batches,
    pp_microbatches,
    num_label_tokens,
):
    """DP/CP/PP accumulation must match one fp32 auxiliary objective."""
    monkeypatch.setattr(MoEAuxLossAutoScaler, "main_loss_backward_scale", None)
    dp_cp_size = dp_size * cp_size
    num_microbatches = num_batches * pp_microbatches
    recipe = SimpleNamespace(
        pp_enabled=pp_enabled,
        pp=SimpleNamespace(
            pp_batch_size=pp_microbatches,
            pp_microbatch_size=1,
            info=SimpleNamespace(schedule=SimpleNamespace(_n_microbatches=pp_microbatches)),
        ),
        _get_cp_group_size=lambda: cp_size,
        _get_dp_group_size=lambda include_cp=False: dp_cp_size,
    )
    BaseRecipe._set_moe_aux_loss_backward_scale(
        recipe,
        num_batches=num_batches,
        num_label_tokens=num_label_tokens,
    )

    initial_value = 1.25
    coefficients = torch.arange(1, dp_cp_size * num_microbatches + 1, dtype=torch.float32).reshape(
        dp_cp_size, num_microbatches
    )
    local_gradients = []
    for rank_coefficients in coefficients:
        local_parameter = nn.Parameter(torch.tensor(initial_value))
        for coefficient in rank_coefficients:
            output = local_parameter * 0.0
            aux_loss = coefficient * local_parameter.square()
            MoEAuxLossAutoScaler.apply(output, aux_loss).backward()
        local_gradients.append(local_parameter.grad.detach().clone())

    distributed_gradient = torch.stack(local_gradients).sum() / dp_cp_size
    if pp_enabled and num_label_tokens > 0:
        distributed_gradient /= num_label_tokens / dp_cp_size

    reference_parameter = nn.Parameter(torch.tensor(initial_value))
    reference_loss = coefficients.sum() * reference_parameter.square() / (dp_size * num_microbatches)
    reference_loss.backward()

    torch.testing.assert_close(distributed_gradient, reference_parameter.grad)
    torch.testing.assert_close(distributed_gradient.abs(), reference_parameter.grad.norm())

    distributed_parameter = nn.Parameter(torch.tensor(initial_value))
    distributed_parameter.grad = distributed_gradient.clone()
    distributed_optimizer = torch.optim.SGD([distributed_parameter], lr=0.05)
    reference_optimizer = torch.optim.SGD([reference_parameter], lr=0.05)
    distributed_optimizer.step()
    reference_optimizer.step()
    torch.testing.assert_close(distributed_parameter, reference_parameter)


# ---------------------------------------------------------------------------
# Tests for _make_progress_bar and _update_progress_bar
# ---------------------------------------------------------------------------


class TestMakeProgressBar:
    def test_returns_tqdm_on_rank0(self, monkeypatch):
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
        r = _make_fake_recipe(max_steps=100, step=5)
        pbar = r._make_progress_bar()
        assert pbar is not None
        assert pbar.total == 100
        assert pbar.n == 5
        pbar.close()

    def test_returns_none_on_non_rank0(self, monkeypatch):
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 1)
        r = _make_fake_recipe()
        assert r._make_progress_bar() is None

    def test_tolerates_missing_max_steps(self, monkeypatch):
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
        r = _FakeRecipe()
        r.step_scheduler = SimpleNamespace()  # no max_steps, no step
        pbar = r._make_progress_bar()
        assert pbar is not None
        assert pbar.total is None
        pbar.close()

    def test_explicit_total_and_initial_skip_step_scheduler(self, monkeypatch):
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
        r = _FakeRecipe()  # deliberately no step_scheduler attribute
        pbar = r._make_progress_bar(total=40, initial=7)
        assert pbar is not None
        assert pbar.total == 40
        assert pbar.n == 7
        pbar.close()


class TestUpdateProgressBar:
    def _make_pbar(self):
        import io

        from tqdm import tqdm

        return tqdm(total=10, file=io.StringIO())

    def test_noop_when_pbar_is_none(self):
        r = _FakeRecipe()
        r._update_progress_bar(None, {"loss": 1.0})  # must not raise

    def test_uses_loss_key(self):
        r = _FakeRecipe()
        pbar = self._make_pbar()
        r._update_progress_bar(pbar, {"loss": 1.2345})
        assert "loss=1.2345" in pbar.postfix
        pbar.close()

    def test_falls_back_to_Loss_Train_Total(self):
        r = _FakeRecipe()
        pbar = self._make_pbar()
        r._update_progress_bar(pbar, {"Loss/Train_Total": 0.5})
        assert "loss=0.5000" in pbar.postfix
        pbar.close()

    def test_uses_lr_key(self):
        r = _FakeRecipe()
        pbar = self._make_pbar()
        r._update_progress_bar(pbar, {"lr": 1e-4})
        assert "lr=" in pbar.postfix
        pbar.close()

    def test_falls_back_to_Train_lr(self):
        r = _FakeRecipe()
        pbar = self._make_pbar()
        r._update_progress_bar(pbar, {"Train/lr": 2e-5})
        assert "lr=" in pbar.postfix
        pbar.close()

    def test_uses_tps_key(self):
        r = _FakeRecipe()
        pbar = self._make_pbar()
        r._update_progress_bar(pbar, {"tps": 512.7})
        assert "tps=513" in pbar.postfix
        pbar.close()

    def test_unknown_keys_produce_no_postfix(self):
        r = _FakeRecipe()
        pbar = self._make_pbar()
        r._update_progress_bar(pbar, {"unknown_metric": 99.0})
        assert not pbar.postfix
        pbar.close()

    # Should succeed without FileNotFoundError


class _FiniteCheckpointStream:
    """One owned iterable whose saved cursor distinguishes periodic and terminal state."""

    synchronized_stream = True
    use_distributed_checkpointing = True

    def __init__(self):
        self.cursor = 0
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if self.cursor == 5:
            raise StopIteration
        self.cursor += 1
        return torch.full((1, 2), float(self.cursor))

    def state_dict(self):
        assert not self.closed, "checkpoint must precede explicit loader cleanup"
        return {"cursor": self.cursor}

    def load_state_dict(self, state):
        self.cursor = state["cursor"]

    def close(self):
        self.closed = True


@pytest.mark.parametrize("recipe_kind", ["llm", "vlm"])
@pytest.mark.parametrize("validate_last_training_step", [False, True])
def test_finite_recipe_publishes_periodic_and_terminal_checkpoints_with_validation(
    tmp_path, recipe_kind, validate_last_training_step
):
    """Real BaseRecipe/lifecycle saves must not collide at the last completed step."""
    from types import MethodType

    from nemo_automodel.components.loggers.metric_logger import MetricsSample
    from nemo_automodel.components.training.step_scheduler import StepSchedulerConfig
    from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction
    from nemo_automodel.recipes.vlm.finetune import FinetuneRecipeForVLM

    recipe_type = TrainFinetuneRecipeForNextTokenPrediction if recipe_kind == "llm" else FinetuneRecipeForVLM
    recipe = _ToyRecipe(tmp_path)
    # Exercise pending publication: terminal save must publish the periodic
    # directory first, then reserve a different directory through real lifecycle.
    recipe.checkpointer.config.is_async = True
    recipe.dataloader = _FiniteCheckpointStream()
    recipe.step_scheduler = StepSchedulerConfig(
        global_batch_size=2,
        max_steps=99,
        ckpt_every_steps=2,
        val_every_steps=2 if validate_last_training_step else 99,
        validate_on_checkpoint=False,
        preemption_signal=None,
    ).build(recipe.dataloader, 1, 1)
    recipe.model_parts = [recipe.model]
    recipe.max_grad_norm = 1.0
    recipe.best_metric_key = "default"
    recipe.pp_enabled = False
    recipe.domain_mixture = None
    recipe.partial_cuda_graph_manager = None
    recipe._partial_cuda_graph_capture_pending = False
    recipe._benchmark_summary = None
    recipe._enable_qat_if_delayed = lambda step: None
    recipe._collect_moe_load_balance = lambda: None
    recipe._make_progress_bar = lambda: None
    recipe.log_train_metrics = lambda sample: None
    recipe._update_progress_bar = lambda *args: None
    recipe._maybe_collect_garbage = lambda: None
    recipe.metric_logger_train = SimpleNamespace(close=lambda: None)
    logger = SimpleNamespace(close=lambda: None)
    validation_loader = [torch.ones(1, 2)]
    validation_calls = []
    validation_logs = []

    def train_step(batches, max_grad_norm):
        recipe.optimizer.zero_grad()
        loss = sum(recipe.model(batch).square().mean() for batch in batches) / len(batches)
        loss.backward()
        recipe.optimizer.step()
        return MetricsSample(
            step=recipe.step_scheduler.step, epoch=recipe.step_scheduler.epoch, metrics={"loss": loss.item()}
        )

    def validate(loader):
        assert loader is validation_loader
        recipe.model.eval()
        with torch.no_grad():
            loss = recipe.model(loader[0]).square().mean().item()
        validation_calls.append((recipe.step_scheduler.step, recipe.step_scheduler.stream_exhausted))
        return MetricsSample(
            step=recipe.step_scheduler.step,
            epoch=recipe.step_scheduler.epoch,
            metrics={"val_loss": loss, "num_label_tokens": 2},
        )

    recipe._run_train_optim_step = train_step
    recipe._run_validation_epoch = validate
    if recipe_kind == "llm":
        recipe.val_dataloaders = {"default": validation_loader}
        recipe.metric_logger_valid = {"default": logger}
        recipe.log_val_metrics = lambda name, sample, logger: validation_logs.append(sample)
        recipe._run_validation_loaders = MethodType(recipe_type._run_validation_loaders, recipe)
    else:
        recipe.val_dataloader = validation_loader
        recipe.metric_logger_valid = logger
        recipe.log_val_metrics = validation_logs.append
        recipe._run_validation_loader = MethodType(recipe_type._run_validation_loader, recipe)

    # Do not replace save_checkpoint: this calls BaseRecipe, real reservation,
    # publication, loss metadata, tracked-state routing and final-export selection.
    recipe_type.run_train_validation_loop(recipe)

    periodic = tmp_path / "epoch_0_step_1"
    terminal = tmp_path / "epoch_1_step_1"
    assert set(_checkpoint_dir_names(tmp_path)) == {periodic.name, terminal.name}
    assert not is_checkpoint_incomplete(periodic) and not is_checkpoint_incomplete(terminal)
    assert read_checkpoint_pointer(tmp_path, "LATEST") == terminal
    assert recipe.checkpointer.model_saves == [(str(periodic), False), (str(terminal), True)]
    assert recipe.checkpointer.distributed_saves == [("dataloader", str(periodic)), ("dataloader", str(terminal))]
    assert torch.load(periodic / "step_scheduler.pt", weights_only=True) == {
        "step": 2,
        "epoch": 0,
        "stream_exhausted": False,
    }
    terminal_scheduler = torch.load(terminal / "step_scheduler.pt", weights_only=True)
    assert terminal_scheduler == {"step": 2, "epoch": 1, "stream_exhausted": True}
    assert torch.load(periodic / "dataloader/dataloader.pt", weights_only=True) == {"cursor": 4}
    assert torch.load(terminal / "dataloader/dataloader.pt", weights_only=True) == {"cursor": 5}
    assert validation_calls == ([(1, False)] if validate_last_training_step else [(2, True)])
    assert [sample.step for sample in validation_logs] == [1]
    losses = json.loads((terminal / "losses.json").read_text())
    assert losses["val_loss"] == validation_logs[0].metrics["val_loss"]
    assert read_checkpoint_pointer(tmp_path, "LOWEST_VAL") == (periodic if validate_last_training_step else terminal)
    assert recipe.model.training and recipe.dataloader.closed
    # Terminal state is resumable and does not reopen a completed pass.
    resumed = StepSchedulerConfig(global_batch_size=2, max_steps=99, preemption_signal=None).build(
        _FiniteCheckpointStream(), 1, 1
    )
    resumed.load_state_dict(terminal_scheduler)
    assert resumed.stream_exhausted and list(resumed.epochs) == []


def test_checkpoint_scan_prefers_closed_epoch_at_equal_step(tmp_path, monkeypatch):
    """Fallback resume and retention must not depend on filesystem order at EOD."""
    from pathlib import Path

    periodic = tmp_path / "epoch_0_step_1"
    terminal = tmp_path / "epoch_1_step_1"
    periodic.mkdir()
    terminal.mkdir()
    for directory_order in ((periodic, terminal), (terminal, periodic)):
        monkeypatch.setattr(Path, "glob", lambda root, pattern: iter(directory_order))
        assert list_automodel_checkpoints(tmp_path) == [periodic, terminal]
        assert find_latest_checkpoint(tmp_path) == terminal
    # Epoch only breaks ties; a later global optimizer step still wins.
    later_step = tmp_path / "epoch_0_step_2"
    later_step.mkdir()
    monkeypatch.setattr(Path, "glob", lambda root, pattern: iter((terminal, later_step, periodic)))
    assert find_latest_checkpoint(tmp_path) == later_step


def test_resume_at_native_stream_eof_publishes_final_without_another_update(tmp_path):
    """The last periodic checkpoint can precede the first observation of EOF."""
    from torchdata.stateful_dataloader import StatefulDataLoader

    from nemo_automodel.components.training.step_scheduler import StepSchedulerConfig
    from nemo_automodel.recipes.vlm.finetune import FinetuneRecipeForVLM

    class TwoBatches(torch.utils.data.IterableDataset):
        def __iter__(self):
            yield from range(2)

    def build():
        recipe = _ToyRecipe(tmp_path)
        recipe.dataloader = StatefulDataLoader(TwoBatches(), batch_size=None)
        recipe.step_scheduler = StepSchedulerConfig(
            global_batch_size=2, num_epochs=1, max_steps=10, ckpt_every_steps=1, preemption_signal=None
        ).build(recipe.dataloader, 1, 1)
        return recipe

    original = build()
    stream = iter(original.step_scheduler)
    assert next(stream) == [0, 1]
    assert original.step_scheduler.is_ckpt_step and not original.step_scheduler.is_last_step
    original.save_checkpoint(epoch=0, step=0, train_loss=0.125)
    original._finalize_and_close_checkpointer()

    resumed = build()
    resumed.load_checkpoint(restore_from="LATEST")
    resumed.model_parts = [resumed.model]
    resumed.untrack_state("model_parts")
    resumed.max_grad_norm = 1.0
    resumed._make_progress_bar = lambda: None
    resumed._run_train_optim_step = lambda *args: pytest.fail("replayed an already trained batch")
    resumed._run_validation_loader = lambda *, step: {}
    resumed.best_metric_key = "default"
    resumed.val_dataloader = None
    resumed.metric_logger_train = resumed.metric_logger_valid = SimpleNamespace(close=lambda: None)
    FinetuneRecipeForVLM.run_train_validation_loop(resumed)

    terminal = tmp_path / "epoch_1_step_0"
    assert read_checkpoint_pointer(tmp_path, "LATEST") == terminal
    assert resumed.checkpointer.model_saves == [(str(terminal), True)]
    assert json.loads((terminal / "losses.json").read_text())["train_loss"] == 0.125
