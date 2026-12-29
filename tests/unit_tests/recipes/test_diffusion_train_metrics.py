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

import json
import logging
import os
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch
import torch.nn as nn

from nemo_automodel.components.checkpoint.config import CheckpointingConfig
from nemo_automodel.components.checkpoint.lifecycle import CheckpointLifecycle
from nemo_automodel.components.checkpoint.utils import read_checkpoint_pointer
from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.datasets.diffusion.loader import DiffusionDataloaderBuild
from nemo_automodel.components.datasets.diffusion.sampler import SequentialBucketSampler
from nemo_automodel.components.distributed.config import DDPConfig, FSDP2Config
from nemo_automodel.components.flow_matching.adapters.simple import SimpleAdapter
from nemo_automodel.components.flow_matching.pipeline import FlowMatchingPipeline
from nemo_automodel.components.training.rng import ScopedRNG
from nemo_automodel.components.training.step_scheduler import StepScheduler
from nemo_automodel.recipes._typed_config import RecipeConfig
from nemo_automodel.recipes.diffusion import train as diffusion_train
from nemo_automodel.recipes.diffusion.train import (
    TrainDiffusionRecipe,
    _build_diffusion_mesh_context,
    _calculate_throughput_metrics,
    _count_local_batch_group_samples,
    _get_diffusion_microbatch_size,
    build_diffusion_pipeline,
)

pytestmark = pytest.mark.cpu_only


def test_get_diffusion_microbatch_size_prefers_video_latents():
    batch = {
        "video_latents": torch.zeros(3, 16, 2, 4, 4),
        "text_embeddings": torch.zeros(9, 5, 64),
    }

    assert _get_diffusion_microbatch_size(batch) == 3


def test_get_diffusion_microbatch_size_uses_image_latents():
    assert _get_diffusion_microbatch_size({"image_latents": torch.zeros(2, 16, 8, 8)}) == 2


def test_get_diffusion_microbatch_size_uses_fallback_keys_and_zero_for_empty_batches():
    assert _get_diffusion_microbatch_size({"latents": torch.zeros(4, 16)}) == 4
    assert _get_diffusion_microbatch_size({"text_embeddings_2": torch.zeros(5, 7, 8)}) == 5
    assert _get_diffusion_microbatch_size({"metadata": "not-a-tensor"}) == 0


def test_count_local_batch_group_samples_sums_microbatches():
    batch_group = [
        {"image_latents": torch.zeros(2, 16, 8, 8)},
        {"video_latents": torch.zeros(3, 16, 1, 4, 4)},
    ]

    assert _count_local_batch_group_samples(batch_group) == 5


def test_calculate_throughput_metrics_uses_measured_counts():
    metrics = _calculate_throughput_metrics(
        elapsed_seconds=2.0,
        optimizer_steps=4,
        global_samples=32,
        world_size=8,
    )

    assert metrics["step_time"] == pytest.approx(0.5)
    assert metrics["optimizer_steps_per_sec"] == pytest.approx(2.0)
    assert metrics["samples_per_sec"] == pytest.approx(16.0)
    assert metrics["samples_per_sec_per_gpu"] == pytest.approx(2.0)
    assert metrics["samples_per_step"] == pytest.approx(8.0)
    assert metrics["log_window_seconds"] == pytest.approx(2.0)
    assert metrics["log_window_steps"] == pytest.approx(4.0)
    assert metrics["log_window_samples"] == pytest.approx(32.0)


def test_calculate_throughput_metrics_clamps_invalid_inputs():
    metrics = _calculate_throughput_metrics(
        elapsed_seconds=0.0,
        optimizer_steps=-1,
        global_samples=-32,
        world_size=0,
    )

    assert metrics["step_time"] == pytest.approx(1e-12)
    assert metrics["optimizer_steps_per_sec"] == pytest.approx(0.0)
    assert metrics["samples_per_sec"] == pytest.approx(0.0)
    assert metrics["samples_per_sec_per_gpu"] == pytest.approx(0.0)
    assert metrics["samples_per_step"] == pytest.approx(0.0)
    assert metrics["log_window_steps"] == pytest.approx(0.0)
    assert metrics["log_window_samples"] == pytest.approx(0.0)


def test_build_transformer_engine_fp8_recipe_dispatches_recipe_names(monkeypatch):
    class DelayedScaling:
        def __init__(self, *, amax_history_len, amax_compute_algo):
            self.amax_history_len = amax_history_len
            self.amax_compute_algo = amax_compute_algo

    class Float8CurrentScaling:
        def __init__(self, *, fp8_gemm_fprop):
            self.fp8_gemm_fprop = fp8_gemm_fprop

    class MMParams:
        def __init__(self, *, use_split_accumulator):
            self.use_split_accumulator = use_split_accumulator

    class MXFP8BlockScaling:
        pass

    recipe_classes = {
        "DelayedScaling": DelayedScaling,
        "Float8CurrentScaling": Float8CurrentScaling,
        "MMParams": MMParams,
        "MXFP8BlockScaling": MXFP8BlockScaling,
    }

    def fake_safe_import_from(module_name, symbol_name, msg):
        assert module_name == "transformer_engine.common.recipe"
        assert "Transformer Engine" in msg
        return True, recipe_classes[symbol_name]

    monkeypatch.setattr(diffusion_train, "safe_import_from", fake_safe_import_from)

    delayed = diffusion_train._build_transformer_engine_fp8_recipe(
        "delayed-scaling",
        amax_history_len=32,
        amax_compute_algo="max",
    )
    current = diffusion_train._build_transformer_engine_fp8_recipe(
        "current",
        amax_history_len=32,
        amax_compute_algo="max",
    )
    current_split = diffusion_train._build_transformer_engine_fp8_recipe(
        "current",
        amax_history_len=32,
        amax_compute_algo="max",
        fprop_split_accumulator=True,
    )
    mxfp8 = diffusion_train._build_transformer_engine_fp8_recipe(
        "mx",
        amax_history_len=32,
        amax_compute_algo="max",
    )

    assert isinstance(delayed, DelayedScaling)
    assert delayed.amax_history_len == 32
    assert delayed.amax_compute_algo == "max"
    assert isinstance(current, Float8CurrentScaling)
    assert current.fp8_gemm_fprop.use_split_accumulator is False
    assert current_split.fp8_gemm_fprop.use_split_accumulator is True
    assert isinstance(mxfp8, MXFP8BlockScaling)


def test_build_transformer_engine_fp8_recipe_rejects_unknown_recipe():
    with pytest.raises(ValueError, match="must be one of"):
        diffusion_train._build_transformer_engine_fp8_recipe(
            "unknown",
            amax_history_len=32,
            amax_compute_algo="max",
        )


def test_build_transformer_engine_fp8_recipe_requires_optional_dependency(monkeypatch):
    monkeypatch.setattr(diffusion_train, "safe_import_from", lambda *_args, **_kwargs: (False, None))

    with pytest.raises(ImportError, match="DelayedScaling"):
        diffusion_train._build_transformer_engine_fp8_recipe(
            "delayed",
            amax_history_len=32,
            amax_compute_algo="max",
        )


def test_resolve_transformer_engine_autocast_returns_imported_context_manager(monkeypatch):
    autocast = object()

    def fake_safe_import_from(module_name, symbol_name, msg):
        assert module_name == "transformer_engine.pytorch.quantization"
        assert symbol_name == "autocast"
        assert "autocast" in msg
        return True, autocast

    monkeypatch.setattr(diffusion_train, "safe_import_from", fake_safe_import_from)

    assert diffusion_train._resolve_transformer_engine_autocast() is autocast


def test_resolve_transformer_engine_autocast_requires_optional_dependency(monkeypatch):
    monkeypatch.setattr(diffusion_train, "safe_import_from", lambda *_args, **_kwargs: (False, None))

    with pytest.raises(ImportError, match="autocast"):
        diffusion_train._resolve_transformer_engine_autocast()


def test_transformer_engine_fp8_context_returns_nullcontext_when_disabled():
    recipe = object.__new__(TrainDiffusionRecipe)
    recipe.transformer_engine_fp8 = False

    with recipe._transformer_engine_fp8_context():
        pass


def test_transformer_engine_fp8_context_calls_transformer_engine_autocast():
    recipe = object.__new__(TrainDiffusionRecipe)
    context = MagicMock()
    context.__enter__.return_value = None
    context.__exit__.return_value = None
    recipe.transformer_engine_fp8 = True
    recipe._te_fp8_autocast = MagicMock(return_value=context)
    recipe._te_fp8_recipe = "recipe"
    recipe._te_fp8_group = "group"

    with recipe._transformer_engine_fp8_context():
        pass

    recipe._te_fp8_autocast.assert_called_once_with(
        enabled=True,
        recipe="recipe",
        amax_reduction_group="group",
    )


def _minimal_diffusion_recipe_cfg(
    *,
    adapter_type="hunyuan",
    attention_backend="flash_varlen",
    optimize_hunyuan_flash_varlen_mask=True,
    fsdp=None,
    checkpoint=None,
    val_every_steps=None,
):
    cfg = {
        "model": {
            "pretrained_model_name_or_path": "dummy-model",
            "attention_backend": attention_backend,
            "optimize_hunyuan_flash_varlen_mask": optimize_hunyuan_flash_varlen_mask,
        },
        "flow_matching": {"adapter_type": adapter_type},
        "optimizer": {"_target_": "torch.optim.AdamW", "lr": 1.0e-4},
        "performance": {},
        "step_scheduler": {
            "num_epochs": 1,
            "local_batch_size": 1,
            "global_batch_size": 1,
            "ckpt_every_steps": 1,
        },
    }
    if fsdp is not None:
        cfg["fsdp"] = fsdp
    if checkpoint is not None:
        cfg["checkpoint"] = checkpoint
    if val_every_steps is not None:
        cfg["step_scheduler"]["val_every_steps"] = val_every_steps
    return ConfigNode(cfg)


def _patch_lightweight_diffusion_recipe_setup(monkeypatch):
    monkeypatch.setattr(
        diffusion_train, "initialize_distributed", lambda *args, **kwargs: SimpleNamespace(is_main=False)
    )
    monkeypatch.setattr(diffusion_train, "setup_logging", lambda: None)
    monkeypatch.setattr(diffusion_train, "StatefulRNG", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(diffusion_train.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(diffusion_train.torch.cuda, "is_available", lambda: False)


@pytest.mark.parametrize(
    ("adapter_type", "attention_backend", "expected_error"),
    [
        ("simple", "flash_varlen", "adapter_type=hunyuan"),
        ("hunyuan", "flash", "attention_backend=flash_varlen"),
    ],
)
def test_diffusion_recipe_validates_hunyuan_flash_varlen_mask_requirements(
    monkeypatch,
    adapter_type,
    attention_backend,
    expected_error,
):
    _patch_lightweight_diffusion_recipe_setup(monkeypatch)
    build_diffusion_pipeline_mock = MagicMock()
    monkeypatch.setattr(diffusion_train, "build_diffusion_pipeline", build_diffusion_pipeline_mock)

    recipe = TrainDiffusionRecipe(
        _minimal_diffusion_recipe_cfg(adapter_type=adapter_type, attention_backend=attention_backend)
    )

    with pytest.raises(ValueError, match=expected_error):
        recipe.setup()

    build_diffusion_pipeline_mock.assert_not_called()


def test_diffusion_recipe_raises_when_hunyuan_flash_varlen_mask_optimization_fails(monkeypatch):
    _patch_lightweight_diffusion_recipe_setup(monkeypatch)
    monkeypatch.setattr(
        diffusion_train,
        "build_diffusion_pipeline",
        MagicMock(return_value=(SimpleNamespace(transformer=nn.Linear(1, 1)), diffusion_train.MeshContext())),
    )

    from nemo_automodel.components.flow_matching.adapters import hunyuan as hunyuan_module

    enable_optimization = MagicMock(return_value=False)
    monkeypatch.setattr(hunyuan_module, "enable_hunyuan_flash_varlen_mask_optimization", enable_optimization)

    recipe = TrainDiffusionRecipe(_minimal_diffusion_recipe_cfg())

    with pytest.raises(RuntimeError, match="Failed to enable Hunyuan flash-varlen mask optimization"):
        recipe.setup()

    enable_optimization.assert_called_once_with()


def test_diffusion_recipe_enables_hunyuan_flash_varlen_mask_optimization_before_checkpoint_setup(monkeypatch):
    _patch_lightweight_diffusion_recipe_setup(monkeypatch)
    monkeypatch.setattr(
        diffusion_train,
        "build_diffusion_pipeline",
        MagicMock(return_value=(SimpleNamespace(transformer=nn.Linear(1, 1)), diffusion_train.MeshContext())),
    )

    from nemo_automodel.components.flow_matching.adapters import hunyuan as hunyuan_module

    enable_optimization = MagicMock(return_value=True)
    monkeypatch.setattr(hunyuan_module, "enable_hunyuan_flash_varlen_mask_optimization", enable_optimization)

    recipe = TrainDiffusionRecipe(_minimal_diffusion_recipe_cfg())

    with pytest.raises(ValueError, match="checkpoint config is required"):
        recipe.setup()

    enable_optimization.assert_called_once_with()


@pytest.mark.parametrize(("tp_size", "cp_size"), [(1, 2), (2, 1)])
def test_diffusion_recipe_reseeds_rng_by_dp_rank_for_tp_or_cp(monkeypatch, tp_size, cp_size):
    """With tp_size > 1 or cp_size > 1, peers sharing a batch re-seed RNG by dp_rank."""
    _patch_lightweight_diffusion_recipe_setup(monkeypatch)
    mesh_context = MagicMock(
        spec=diffusion_train.MeshContext,
        tp_size=tp_size,
        cp_size=cp_size,
        device_mesh=None,
        moe_mesh=None,
    )
    monkeypatch.setattr(
        diffusion_train,
        "build_diffusion_pipeline",
        MagicMock(return_value=(SimpleNamespace(transformer=nn.Linear(1, 1)), mesh_context)),
    )
    init_all_rng = MagicMock()
    monkeypatch.setattr(diffusion_train, "init_all_rng", init_all_rng)

    recipe = TrainDiffusionRecipe(
        _minimal_diffusion_recipe_cfg(
            adapter_type="simple",
            attention_backend=None,
            optimize_hunyuan_flash_varlen_mask=False,
        )
    )
    monkeypatch.setattr(recipe, "_get_dp_rank", lambda: 3)

    with pytest.raises(ValueError, match="checkpoint config is required"):
        recipe.setup()

    assert recipe.cp_size == cp_size
    init_all_rng.assert_called_once_with(recipe.seed + 3, ranked=False)


def test_diffusion_recipe_does_not_reseed_rng_without_model_parallelism(monkeypatch):
    _patch_lightweight_diffusion_recipe_setup(monkeypatch)
    monkeypatch.setattr(
        diffusion_train,
        "build_diffusion_pipeline",
        MagicMock(return_value=(SimpleNamespace(transformer=nn.Linear(1, 1)), diffusion_train.MeshContext())),
    )
    init_all_rng = MagicMock()
    monkeypatch.setattr(diffusion_train, "init_all_rng", init_all_rng)

    recipe = TrainDiffusionRecipe(
        _minimal_diffusion_recipe_cfg(
            adapter_type="simple",
            attention_backend=None,
            optimize_hunyuan_flash_varlen_mask=False,
        )
    )

    with pytest.raises(ValueError, match="checkpoint config is required"):
        recipe.setup()

    assert recipe.cp_size == 1
    init_all_rng.assert_not_called()


def _tp_flow_inputs_worker(rank: int, tmp_path: Path) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{tmp_path / 'rendezvous'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        cfg = ConfigNode(
            {
                "dist_env": {"backend": "gloo"},
                "model": {
                    "pretrained_model_name_or_path": "dummy-model",
                    "torch_dtype": "float32",
                    "compute_dtype": "float32",
                },
                "fsdp": {"tp_size": 2, "dp_size": 1},
                "optimizer": {"_target_": "torch.optim.AdamW", "lr": 1.0e-4},
                "step_scheduler": {"num_epochs": 1, "local_batch_size": 1, "global_batch_size": 1},
                "flow_matching": {"adapter_type": "simple"},
                "data": {
                    "dataloader": {
                        "_target_": "nemo_automodel.components.datasets.diffusion.build_mock_dataloader",
                        "length": 2,
                    }
                },
                "checkpoint": {"enabled": False, "checkpoint_dir": str(tmp_path / "checkpoints")},
            }
        )
        recipe = TrainDiffusionRecipe(cfg)
        with patch.object(
            diffusion_train.NeMoAutoDiffusionPipeline,
            "from_pretrained",
            staticmethod(lambda *_args, **_kwargs: SimpleNamespace(transformer=nn.Linear(1, 1))),
        ):
            recipe.setup()
        latents = torch.ones(1, 2, 1, 2, 2)
        batch = {"video_latents": latents, "text_embeddings": torch.ones(1, 2, 4)}
        capture = MagicMock(return_value=(torch.zeros_like(latents),))
        for step in range(2):
            recipe.flow_matching_pipeline.step(
                capture,
                batch,
                device=recipe.device,
                dtype=torch.float32,
                global_step=step,
                collect_metrics=False,
                check_loss=False,
            )
            for name in ("hidden_states", "timestep"):
                value = capture.call_args.kwargs[name]
                peers = [torch.empty_like(value) for _ in range(2)]
                torch.distributed.all_gather(peers, value.contiguous())
                torch.testing.assert_close(peers[0], peers[1], rtol=0, atol=0, msg=f"{name} differed on TP peers")
        assert not torch.equal(
            capture.call_args_list[0].kwargs["timestep"], capture.call_args_list[1].kwargs["timestep"]
        )
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.runtime_budget(30, hard_timeout=60, reason="Spawn two CPU ranks and compare TP flow-matching inputs")
@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_tp_peers_receive_identical_flow_matching_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch.multiprocessing.spawn(_tp_flow_inputs_worker, args=(tmp_path,), nprocs=2, join=True)


def test_diffusion_recipe_broadcasts_tp_replicas_before_optimizer_setup(monkeypatch):
    """Diffusion aligns pre-parallelization initialization before optimization."""
    _patch_lightweight_diffusion_recipe_setup(monkeypatch)
    transformer = nn.Linear(1, 1)
    monkeypatch.setattr(
        diffusion_train,
        "build_diffusion_pipeline",
        MagicMock(return_value=(SimpleNamespace(transformer=transformer), diffusion_train.MeshContext())),
    )
    broadcast = MagicMock()
    monkeypatch.setattr(diffusion_train, "broadcast_tp_replicas", broadcast)

    recipe = TrainDiffusionRecipe(
        _minimal_diffusion_recipe_cfg(
            adapter_type="simple",
            attention_backend=None,
            optimize_hunyuan_flash_varlen_mask=False,
        )
    )

    with pytest.raises(ValueError, match="checkpoint config is required"):
        recipe.setup()

    broadcast.assert_called_once_with([transformer], None)
    assert recipe.optimizer is not None


class _TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.attention_backend = None

    def set_attention_backend(self, attention_backend):
        self.attention_backend = attention_backend


def test_build_diffusion_mesh_context_uses_shared_fsdp_defaults():
    mesh_context = object()
    with patch.object(diffusion_train.MeshContext, "build", return_value=mesh_context) as build_mesh:
        result = _build_diffusion_mesh_context(
            fsdp_cfg=None,
            ddp_cfg=None,
            world_size=8,
            dtype=torch.float16,
            lora_enabled=False,
        )

    assert result is mesh_context
    kwargs = build_mesh.call_args.kwargs
    assert kwargs["world_size"] == 8
    assert kwargs["parallelism_sizes"].dp_size is None
    assert kwargs["parallelism_sizes"].tp_size == 1
    assert kwargs["parallelism_sizes"].pp_size == 1
    assert kwargs["parallelism_sizes"].cp_size == 1
    assert kwargs["parallelism_sizes"].ep_size == 1
    assert kwargs["activation_checkpointing"] is True
    strategy_config = kwargs["strategy_config"]
    assert isinstance(strategy_config, FSDP2Config)
    assert strategy_config.defer_fsdp_grad_sync is True
    assert strategy_config.enable_fsdp2_prefetch is True
    assert strategy_config.mp_policy.param_dtype == torch.float16
    assert strategy_config.mp_policy.reduce_dtype == torch.float32
    assert strategy_config.mp_policy.output_dtype is None


def test_build_diffusion_mesh_context_keeps_lora_param_dtype_uncast():
    with patch.object(diffusion_train.MeshContext, "build") as build_mesh:
        _build_diffusion_mesh_context(
            fsdp_cfg={},
            ddp_cfg=None,
            world_size=1,
            dtype=torch.bfloat16,
            lora_enabled=True,
        )

    policy = build_mesh.call_args.kwargs["strategy_config"].mp_policy
    assert policy.param_dtype is None
    assert policy.output_dtype is None


def test_build_diffusion_mesh_context_parses_ddp_config():
    with patch.object(diffusion_train.MeshContext, "build") as build_mesh:
        _build_diffusion_mesh_context(
            fsdp_cfg=None,
            ddp_cfg={"activation_checkpointing": True},
            world_size=4,
            dtype=torch.bfloat16,
            lora_enabled=False,
        )

    kwargs = build_mesh.call_args.kwargs
    strategy_config = kwargs["strategy_config"]
    assert isinstance(strategy_config, DDPConfig)
    assert kwargs["world_size"] == 4
    assert kwargs["activation_checkpointing"] is True
    assert strategy_config.activation_checkpointing_scope == ("all",)
    assert strategy_config.find_unused_parameters is False
    assert strategy_config.static_graph is False


def test_build_diffusion_mesh_context_accepts_confignode_fsdp_config():
    with patch.object(diffusion_train.MeshContext, "build") as build_mesh:
        _build_diffusion_mesh_context(
            fsdp_cfg=ConfigNode({"dp_size": 8, "cpu_offload": False}),
            ddp_cfg=None,
            world_size=8,
            dtype=torch.bfloat16,
            lora_enabled=False,
        )

    assert build_mesh.call_args.kwargs["parallelism_sizes"].dp_size == 8


def test_build_diffusion_mesh_context_accepts_confignode_ddp_config():
    with patch.object(diffusion_train.MeshContext, "build") as build_mesh:
        _build_diffusion_mesh_context(
            fsdp_cfg=None,
            ddp_cfg=ConfigNode({"backend": "nccl", "activation_checkpointing": False}),
            world_size=4,
            dtype=torch.bfloat16,
            lora_enabled=False,
        )

    kwargs = build_mesh.call_args.kwargs
    assert isinstance(kwargs["strategy_config"], DDPConfig)
    assert kwargs["activation_checkpointing"] is False


def test_build_diffusion_pipeline_forwards_perf_options(monkeypatch):
    pipe = SimpleNamespace(transformer=_TinyTransformer())
    mesh_context = SimpleNamespace(device_mesh="mesh")
    calls = {}
    build_mesh = MagicMock(return_value=mesh_context)

    def fake_from_pretrained(model_id, **kwargs):
        calls["model_id"] = model_id
        calls.update(kwargs)
        return pipe

    monkeypatch.setattr(
        diffusion_train.NeMoAutoDiffusionPipeline,
        "from_pretrained",
        staticmethod(fake_from_pretrained),
    )
    monkeypatch.setattr(diffusion_train.MeshContext, "build", build_mesh)
    monkeypatch.setattr(diffusion_train.torch.cuda, "is_available", lambda: False)

    built_pipe, built_mesh_context = build_diffusion_pipeline(
        model_id="dummy-model",
        finetune_mode=True,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        fsdp_cfg={
            "dp_size": 1,
            "sequence_parallel": True,
            "tp_plan": {"layers.0": "colwise"},
            "patch_is_packed_sequence": True,
            "defer_fsdp_grad_sync": False,
            "enable_async_tensor_parallel": True,
            "enable_compile": True,
            "enable_fsdp2_prefetch": False,
            "fsdp2_backward_prefetch_depth": 4,
            "fsdp2_forward_prefetch_depth": 3,
            "reduce_dtype": "bfloat16",
        },
        attention_backend="flash",
        transformer_engine_linear=True,
        transformer_engine_fp8_safe_only=True,
        transformer_engine_fp8_exclude=("txt_mlp",),
        fuse_qkv_projections=True,
        compact_fused_qkv_projections=True,
        backend={"attn": "sdpa"},
        config_overrides={"num_hidden_layers": 2},
    )

    strategy_config = build_mesh.call_args.kwargs["strategy_config"]
    assert strategy_config.sequence_parallel is True
    assert strategy_config.tp_plan == {"layers.0": "colwise"}
    assert strategy_config.patch_is_packed_sequence is True
    assert strategy_config.defer_fsdp_grad_sync is False
    assert strategy_config.enable_async_tensor_parallel is True
    assert strategy_config.enable_compile is True
    assert strategy_config.enable_fsdp2_prefetch is False
    assert strategy_config.fsdp2_backward_prefetch_depth == 4
    assert strategy_config.fsdp2_forward_prefetch_depth == 3
    assert strategy_config.mp_policy.reduce_dtype is torch.bfloat16
    assert calls["transformer_engine_linear"] is True
    assert calls["transformer_engine_fp8_safe_only"] is True
    assert calls["transformer_engine_fp8_exclude"] == ("txt_mlp",)
    assert calls["fuse_qkv_projections"] is True
    assert calls["compact_fused_qkv_projections"] is True
    # attention_backend is forwarded to from_pretrained, which applies it via
    # set_attention_backend before sharding (required for context parallelism).
    assert calls["attention_backend"] == "flash"
    assert calls["mesh_context"] is mesh_context
    assert calls["backend"] == {"attn": "sdpa"}
    assert calls["config_overrides"] == {"num_hidden_layers": 2}
    assert built_pipe is pipe
    # The full MeshContext is returned so the recipe can read both device_mesh and moe_mesh.
    assert built_mesh_context is mesh_context
    assert built_mesh_context.device_mesh == "mesh"


def test_build_diffusion_pipeline_raises_when_lora_params_missing(monkeypatch):
    pipe = SimpleNamespace(transformer=_TinyTransformer())
    mesh_context = SimpleNamespace(device_mesh=None)

    monkeypatch.setattr(
        diffusion_train.NeMoAutoDiffusionPipeline,
        "from_pretrained",
        staticmethod(lambda *_args, **_kwargs: pipe),
    )
    monkeypatch.setattr(diffusion_train.MeshContext, "build", MagicMock(return_value=mesh_context))
    monkeypatch.setattr(diffusion_train.torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="no LoRA params found"):
        build_diffusion_pipeline(
            model_id="dummy-model",
            finetune_mode=True,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
            fsdp_cfg={"dp_size": 1},
            peft_cfg=SimpleNamespace(dim=4, alpha=8),
            model_type="wan",
        )


def test_recipe_timing_and_global_sample_helpers_use_distributed_reductions(monkeypatch):
    recipe = object.__new__(TrainDiffusionRecipe)
    recipe.device = torch.device("cpu")
    recipe._sync_device = MagicMock()
    recipe._get_dp_group_size = MagicMock(return_value=2)
    recipe._get_dp_group = MagicMock(return_value="dp-group")
    all_reduce_calls = []

    def fake_all_reduce(tensor, op=None, group=None):
        all_reduce_calls.append((op, group))
        if tensor.dtype.is_floating_point:
            tensor.fill_(7.5)
        else:
            tensor.fill_(23)

    monkeypatch.setattr(diffusion_train.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(diffusion_train.dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(diffusion_train.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(diffusion_train.time, "perf_counter", lambda: 12.0)

    elapsed_seconds, end_time = recipe._elapsed_seconds_since(3.0)
    global_samples = recipe._count_global_samples(11)

    assert elapsed_seconds == pytest.approx(7.5)
    assert end_time == pytest.approx(12.0)
    assert global_samples == 23
    assert all_reduce_calls[0] == (diffusion_train.dist.ReduceOp.MAX, None)
    assert all_reduce_calls[1] == (diffusion_train.dist.ReduceOp.SUM, "dp-group")


def _distributed_sample_count_worker(rank: int, rendezvous: str) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        recipe = object.__new__(TrainDiffusionRecipe)
        # CP ranks share the same three samples; distinct DP ranks can hold unequal batches.
        for dp_size, cp_size, local_samples, expected in ((1, 2, 3, 3), (2, 1, 3 - rank, 5)):
            mesh = _build_diffusion_mesh_context(
                fsdp_cfg={"dp_size": dp_size, "cp_size": cp_size},
                ddp_cfg=None,
                world_size=2,
                dtype=torch.float32,
                lora_enabled=False,
            )
            recipe.device_mesh = mesh.device_mesh
            observed = recipe._count_global_samples(local_samples)
            assert observed == expected, f"DP={dp_size}, CP={cp_size}: counted {observed}, expected {expected}"
        recipe.device_mesh = None
        observed = recipe._count_global_samples(3 - rank)
        assert observed == 5, f"meshless DP: counted {observed}, expected 5"
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.runtime_budget(30, hard_timeout=60, reason="Launch two CPU ranks and count samples on CP and DP meshes")
@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_global_samples_count_each_data_parallel_batch_once(tmp_path: Path) -> None:
    assert object.__new__(TrainDiffusionRecipe)._count_global_samples(3) == 3
    torch.multiprocessing.spawn(
        _distributed_sample_count_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2, join=True
    )


def test_recipe_cuda_helpers_can_be_exercised_without_cuda_runtime(monkeypatch):
    recipe = object.__new__(TrainDiffusionRecipe)
    recipe.device = torch.device("cuda", 0)
    synchronize = MagicMock()

    monkeypatch.setattr(diffusion_train.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(diffusion_train.torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(diffusion_train.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(diffusion_train.dist, "get_backend", lambda: "nccl")

    recipe._sync_device()

    synchronize.assert_called_once_with(recipe.device)
    assert recipe._get_collective_device() == recipe.device


def test_recipe_memory_metrics_use_cuda_counters_and_rank_max(monkeypatch):
    recipe = object.__new__(TrainDiffusionRecipe)
    recipe.device = torch.device("cuda", 0)
    scale = 1024**3

    def fake_all_reduce(tensor, op=None, group=None):
        assert op == diffusion_train.dist.ReduceOp.MAX
        assert group is None
        tensor.add_(0.5)

    monkeypatch.setattr(diffusion_train.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(diffusion_train.torch.cuda, "memory_allocated", lambda device: 1 * scale)
    monkeypatch.setattr(diffusion_train.torch.cuda, "memory_reserved", lambda device: 2 * scale)
    monkeypatch.setattr(diffusion_train.torch.cuda, "max_memory_allocated", lambda device: 3 * scale)
    monkeypatch.setattr(diffusion_train.torch.cuda, "max_memory_reserved", lambda device: 4 * scale)
    monkeypatch.setattr(diffusion_train.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(diffusion_train.dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(diffusion_train.dist, "all_reduce", fake_all_reduce)

    metrics = recipe._get_memory_metrics()

    assert metrics["memory_allocated_gb"] == pytest.approx(1.5)
    assert metrics["memory_reserved_gb"] == pytest.approx(2.5)
    assert metrics["max_memory_allocated_gb"] == pytest.approx(3.5)
    assert metrics["max_memory_reserved_gb"] == pytest.approx(4.5)
    assert metrics["mem"] == pytest.approx(3.5)


class _FakeProgressBar:
    def __init__(self, iterable, desc):
        self.iterable = iterable
        self.desc = desc
        self.postfix = None

    def set_postfix(self, postfix):
        self.postfix = postfix


class _FakeStepScheduler:
    def __init__(self, batch_group, is_val_step=False):
        self.step = 0
        self.epochs = [0]
        self.dataloader = None
        self.is_ckpt_step = False
        self.is_val_step = is_val_step
        self.log_remote_every_steps = 1
        self._batch_group = batch_group

    def __iter__(self):
        self.step = 1
        yield self._batch_group


def test_run_train_validation_loop_uses_hot_path_and_logs_perf_metrics(monkeypatch):
    recipe = object.__new__(TrainDiffusionRecipe)
    model = nn.Linear(1, 1)
    batch_group = [
        {"video_latents": torch.zeros(2, 1), "text_embeddings": torch.zeros(2, 1)},
        {"image_latents": torch.zeros(3, 1), "text_embeddings": torch.zeros(3, 1)},
    ]
    progress_bars = []

    def fake_tqdm(iterable, desc):
        progress_bar = _FakeProgressBar(iterable, desc)
        progress_bars.append(progress_bar)
        return progress_bar

    monkeypatch.setitem(sys.modules, "tqdm", SimpleNamespace(tqdm=fake_tqdm))
    monkeypatch.setattr(diffusion_train, "prepare_for_grad_accumulation", MagicMock())
    monkeypatch.setattr(diffusion_train, "prepare_for_final_backward", MagicMock())
    monkeypatch.setattr(diffusion_train, "prepare_after_first_microbatch", MagicMock())
    monkeypatch.setattr(diffusion_train, "synchronize_tp_replica_gradients", MagicMock())
    monkeypatch.setattr(diffusion_train, "scale_grads_and_clip_grad_norm", MagicMock(return_value=torch.tensor(0.25)))
    monkeypatch.setattr(diffusion_train, "get_expert_tp_replication_factor", MagicMock(return_value=1))
    sync_ctx_mock = MagicMock(wraps=diffusion_train.get_sync_ctx)
    monkeypatch.setattr(diffusion_train, "get_sync_ctx", sync_ctx_mock)
    monkeypatch.setattr(diffusion_train.torch.cuda, "is_available", lambda: False)

    recipe.dist_env = SimpleNamespace(is_main=True)
    recipe.wandb_run = None
    recipe.trackio_logger = None
    recipe.global_batch_size = 5
    recipe.local_batch_size = 2
    recipe.num_nodes = 1
    recipe.dp_size = 1
    recipe.cp_size = 1
    recipe.world_size = 1
    recipe.num_epochs = 1
    recipe.sampler = SimpleNamespace(set_epoch=MagicMock())
    recipe.dataloader = [object()]
    recipe.step_scheduler = _FakeStepScheduler(batch_group)
    recipe.val_dataloader = None
    recipe.optimizer = [
        SimpleNamespace(
            zero_grad=MagicMock(),
            step=MagicMock(),
            param_groups=[{"lr": 0.01}],
        )
    ]
    recipe.lr_scheduler = [SimpleNamespace(step=MagicMock())]
    recipe.model = model
    recipe.device_mesh = object()
    recipe.moe_mesh = None
    recipe._get_cp_group_size = MagicMock(return_value=1)
    recipe._get_dp_group_size = MagicMock(return_value=1)
    recipe.pp_enabled = False
    recipe.device = torch.device("cpu")
    recipe.compute_dtype = torch.float32
    recipe.check_loss = True
    recipe.clip_grad_max_norm = 0.5
    recipe.grad_clip_foreach = False
    recipe.defer_fsdp_grad_sync = True
    recipe.transformer_engine_fp8 = False
    recipe._autocast_dtype = None
    recipe.peft_cfg = None
    recipe._elapsed_seconds_since = MagicMock(return_value=(2.0, 10.0))
    recipe._count_global_samples = MagicMock(return_value=5)
    recipe._get_memory_metrics = MagicMock(
        return_value={
            "mem": 0.0,
            "memory_allocated_gb": 0.0,
            "memory_reserved_gb": 0.0,
            "max_memory_allocated_gb": 0.0,
            "max_memory_reserved_gb": 0.0,
        }
    )
    recipe.save_checkpoint = MagicMock()
    recipe.flow_matching_pipeline = SimpleNamespace(
        step=MagicMock(
            side_effect=[
                (None, torch.tensor(2.0, requires_grad=True), None, {}),
                (None, torch.tensor(4.0, requires_grad=True), None, {}),
            ]
        )
    )

    recipe.run_train_validation_loop()

    diffusion_train.prepare_for_grad_accumulation.assert_called_once_with([model], pp_enabled=False)
    diffusion_train.prepare_for_final_backward.assert_called_once_with([model], pp_enabled=False)
    diffusion_train.prepare_after_first_microbatch.assert_called_once()
    diffusion_train.synchronize_tp_replica_gradients.assert_called_once_with([model], recipe.device_mesh)
    assert sync_ctx_mock.call_args_list == [
        call(model, False, defer_fsdp_grad_sync=True),
        call(model, True, defer_fsdp_grad_sync=True),
    ]
    diffusion_train.scale_grads_and_clip_grad_norm.assert_called_once_with(
        0.5,
        [model],
        device_mesh=recipe.device_mesh,
        moe_mesh=None,
        ep_axis_name=None,
        foreach=False,
        dp_group_size=1,
        expert_tp_replication_factor=1,
    )
    recipe.optimizer[0].zero_grad.assert_called_once_with(set_to_none=True)
    recipe.optimizer[0].step.assert_called_once()
    recipe.lr_scheduler[0].step.assert_called_once_with(1)
    recipe._count_global_samples.assert_called_once_with(5)
    recipe.save_checkpoint.assert_not_called()
    assert recipe.flow_matching_pipeline.step.call_args_list[0].kwargs["collect_metrics"] is False
    assert recipe.flow_matching_pipeline.step.call_args_list[0].kwargs["check_loss"] is True
    assert progress_bars[0].postfix == {
        "loss": "3.0000",
        "avg": "3.0000",
        "lr": "1.00e-02",
        "gn": "0.25",
        "s/s": "2.5",
        "s/s/gpu": "2.50",
    }


class _FakeValidationPipeline:
    """Flow-matching stub recording how each validation batch was executed."""

    def __init__(self, losses):
        self.losses = list(losses)
        self.calls = 0
        self.grad_enabled = []
        self.model_was_training = []
        self.random_draws = []
        self.autocast_dtypes = []

    def step(self, *, model, batch, device, dtype, global_step, collect_metrics, check_loss):
        self.grad_enabled.append(torch.is_grad_enabled())
        self.model_was_training.append(model.training)
        self.autocast_dtypes.append(
            torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else None
        )
        # Flow matching draws timesteps and noise per step; record the draw to check repeatability.
        self.random_draws.append(float(torch.rand(())))
        self.calls += 1
        return None, self.losses[(self.calls - 1) % len(self.losses)], None, {}


def _make_validation_recipe(losses, num_batches=2, dp_rank=0):
    recipe = object.__new__(TrainDiffusionRecipe)
    recipe.model = nn.Linear(1, 1)
    recipe.model.train()
    recipe.device = torch.device("cpu")
    recipe.compute_dtype = torch.float32
    recipe._autocast_dtype = None
    recipe.seed = 1234
    recipe._get_dp_rank = MagicMock(return_value=dp_rank)
    recipe.val_dataloader = [{"video_latents": torch.zeros(1, 1)} for _ in range(num_batches)]
    recipe.flow_matching_pipeline = _FakeValidationPipeline(losses)
    return recipe


class _TinyValidationModel(nn.Module):
    """Trainable identity projection accepting the production SimpleAdapter inputs."""

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(2, 2)
        nn.init.eye_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        self.batch_sizes: list[int] = []
        self.training_modes: list[bool] = []
        self.grad_enabled: list[bool] = []

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_kwargs: dict[str, float] | None = None,
        return_dict: bool = False,
    ) -> tuple[torch.Tensor]:
        """Project the final latent axis while recording validation execution mode.

        Args:
            hidden_states: Tensor of shape [batch, channels, height, width] or
                [batch, channels, frames, height, width], with width equal to 2.
            timestep: Tensor of shape [batch]; accepted but unused by this tiny model.
            encoder_hidden_states: Tensor of shape [batch, sequence, hidden];
                accepted but unused by this tiny model.
            attention_kwargs: Adapter attention options, unused by this tiny model.
            return_dict: Adapter output option; the test uses tuple outputs.

        Returns:
            One-element tuple containing a prediction tensor with the same shape as
            ``hidden_states`` and independent storage.
        """
        self.batch_sizes.append(hidden_states.shape[0])
        self.training_modes.append(self.training)
        self.grad_enabled.append(torch.is_grad_enabled())
        return (self.projection(hidden_states),)


def _make_tiny_validation_recipe(
    *, latent_key: str = "video_latents", num_samples: int = 4, dp_rank: int = 0, dp_world_size: int = 1
) -> TrainDiffusionRecipe:
    """Build a CPU recipe with real bucket batching and an analytically known initial loss."""
    latent_shape = (1, 2, 2) if latent_key == "image_latents" else (1, 1, 2, 2)
    samples = [
        {latent_key: torch.full(latent_shape, float(value)), "text_embeddings": torch.zeros(1, 2)}
        for value in range(1, num_samples + 1)
    ]
    sampler = SequentialBucketSampler(
        SimpleNamespace(
            sorted_bucket_keys=[0],
            bucket_groups={0: {"indices": list(range(num_samples)), "resolution": (2, 2)}},
            calculator=None,
        ),
        base_batch_size=3,
        drop_last=False,
        shuffle_buckets=False,
        shuffle_within_bucket=False,
        num_replicas=dp_world_size,
        rank=dp_rank,
    )
    recipe = object.__new__(TrainDiffusionRecipe)
    model = _TinyValidationModel()
    recipe.model = nn.parallel.DistributedDataParallel(model) if dp_world_size > 1 else model
    recipe.device = torch.device("cpu")
    recipe.device_mesh = None
    recipe.compute_dtype = torch.float32
    recipe._autocast_dtype = None
    recipe.seed = 1234
    recipe.val_dataloader = torch.utils.data.DataLoader(
        samples, batch_sampler=sampler, generator=torch.Generator().manual_seed(0)
    )
    recipe.flow_matching_pipeline = FlowMatchingPipeline(
        model_adapter=SimpleAdapter(),
        device=recipe.device,
        timestep_sampling="uniform",
        flow_shift=1.0,
        sigma_min=1.0,
        sigma_max=1.0,
    )
    # At sigma=1, the initial identity model predicts noise. The target is noise -
    # clean_latents, so each sample's weighted MSE is exactly 2 * clean_latents**2.
    return recipe


class _StopSetupAfterDataloaders(Exception):
    """Ends ``setup()`` right after the dataloader section; the rest needs a real model."""


def _patch_setup_dataloaders(monkeypatch, *, validation_batches=1, with_validation=True):
    """Run ``setup()`` through the dataloader section with stub typed configs.

    Returns the validation config stub so tests can assert how ``build`` was called.
    """
    _patch_lightweight_diffusion_recipe_setup(monkeypatch)
    monkeypatch.setattr(
        diffusion_train,
        "build_diffusion_pipeline",
        MagicMock(return_value=(SimpleNamespace(transformer=nn.Linear(1, 1)), diffusion_train.MeshContext())),
    )

    validation_config = None
    if with_validation:
        validation_config = SimpleNamespace(
            build=MagicMock(
                return_value=DiffusionDataloaderBuild(
                    dataloader=torch.utils.data.DataLoader(range(validation_batches)),
                    sampler=torch.utils.data.SequentialSampler(range(validation_batches)),
                )
            )
        )

    def _stop(self):
        raise _StopSetupAfterDataloaders

    monkeypatch.setattr(RecipeConfig, "checkpoint", property(lambda self: SimpleNamespace(build=MagicMock())))
    monkeypatch.setattr(
        RecipeConfig,
        "diffusion_dataloader",
        property(
            lambda self: SimpleNamespace(
                build=MagicMock(return_value=SimpleNamespace(dataloader=[object()], sampler="train-sampler"))
            )
        ),
    )
    monkeypatch.setattr(RecipeConfig, "diffusion_validation_dataloader", property(lambda self: validation_config))
    monkeypatch.setattr(RecipeConfig, "step_scheduler", property(_stop))
    return validation_config


def _setup_cfg(**kwargs):
    return _minimal_diffusion_recipe_cfg(
        adapter_type="simple",
        attention_backend=None,
        optimize_hunyuan_flash_varlen_mask=False,
        checkpoint={"enabled": False},
        **kwargs,
    )


def test_setup_shards_the_validation_dataloader_like_the_training_one(monkeypatch):
    validation_config = _patch_setup_dataloaders(monkeypatch)
    recipe = TrainDiffusionRecipe(_setup_cfg(val_every_steps=5))

    with pytest.raises(_StopSetupAfterDataloaders):
        recipe.setup()

    # dist is not initialized in the harness, so the data-parallel group is rank 0 of 1.
    validation_config.build.assert_called_once_with(dp_rank=0, dp_world_size=1, batch_size=1)
    assert recipe.val_sampler is validation_config.build.return_value.sampler
    assert len(recipe.val_dataloader) == 1


def test_setup_rejects_an_empty_validation_dataloader(monkeypatch):
    _patch_setup_dataloaders(monkeypatch, validation_batches=0)
    recipe = TrainDiffusionRecipe(_setup_cfg(val_every_steps=5))

    with pytest.raises(RuntimeError, match="Validation dataloader is empty"):
        recipe.setup()


@pytest.mark.parametrize("bucket_sizes,drop_last", [([], False), ([8], True), ([12, 12], True)])
def test_setup_empty_validation_error_reports_bucket_batching(monkeypatch, bucket_sizes, drop_last):
    config = _patch_setup_dataloaders(monkeypatch)
    groups = {}
    offset = 0
    for key, size in enumerate(bucket_sizes):
        groups[key] = {"indices": list(range(offset, offset + size)), "resolution": (256, 256)}
        offset += size
    sampler = SequentialBucketSampler(
        SimpleNamespace(sorted_bucket_keys=list(groups), bucket_groups=groups, calculator=None),
        base_batch_size=16,
        drop_last=drop_last,
        num_replicas=1,
        rank=0,
    )
    loader = torch.utils.data.DataLoader(range(offset), batch_sampler=sampler)
    config.build.return_value = DiffusionDataloaderBuild(dataloader=loader, sampler=sampler, drop_last=drop_last)
    cfg = _setup_cfg(val_every_steps=5)
    cfg.set_by_dotted("step_scheduler.local_batch_size", 16)
    recipe = TrainDiffusionRecipe(cfg)

    with pytest.raises(RuntimeError) as exc:
        recipe.setup()

    message = str(exc.value)
    assert f"dataset_size={offset}" in message
    assert "local_batch_size=16" in message
    assert "dp_size=1" in message
    assert f"drop_last={drop_last}" in message
    assert "data.validation_dataloader.drop_last: false" in message
    assert "resolution bucket" in message


@pytest.mark.parametrize(
    ("with_validation", "val_every_steps", "expected_warning"),
    [
        (True, None, "without step_scheduler.val_every_steps"),
        (False, 100, "no data.validation_dataloader is configured"),
    ],
)
def test_setup_warns_when_the_loader_and_the_cadence_disagree(
    monkeypatch, caplog, with_validation, val_every_steps, expected_warning
):
    _patch_setup_dataloaders(monkeypatch, with_validation=with_validation)
    recipe = TrainDiffusionRecipe(_setup_cfg(val_every_steps=val_every_steps))

    with caplog.at_level(logging.WARNING), pytest.raises(_StopSetupAfterDataloaders):
        recipe.setup()

    assert expected_warning in caplog.text


def test_run_validation_epoch_averages_batch_losses_in_eval_mode(monkeypatch):
    monkeypatch.setattr(diffusion_train.dist, "is_initialized", lambda: False)
    recipe = _make_validation_recipe([torch.tensor(2.0), torch.tensor(4.0)])

    val_loss = recipe._run_validation_epoch(global_step=7)

    assert val_loss == pytest.approx(3.0)
    assert recipe.flow_matching_pipeline.grad_enabled == [False, False]
    assert recipe.flow_matching_pipeline.model_was_training == [False, False]
    assert recipe.model.training is True


@pytest.mark.parametrize("latent_key", ["video_latents", "image_latents", "latents"])
def test_run_validation_epoch_weights_partial_batches_by_sample_count(monkeypatch, latent_key):
    monkeypatch.setattr(diffusion_train.dist, "is_initialized", lambda: False)
    recipe = _make_validation_recipe([torch.tensor(2.0), torch.tensor(8.0)])
    recipe.val_dataloader = [{latent_key: torch.zeros(3, 1)}, {latent_key: torch.zeros(1, 1)}]

    assert recipe._run_validation_epoch(global_step=0) == pytest.approx(3.5)


@pytest.mark.parametrize("latent_key", ["video_latents", "image_latents"])
@pytest.mark.parametrize("num_samples,expected_sizes,expected_loss", [(2, [2], 5.0), (4, [3, 1], 15.0)])
def test_run_validation_epoch_with_tiny_model_keeps_and_weights_tails(
    latent_key: str, num_samples: int, expected_sizes: list[int], expected_loss: float
) -> None:
    recipe = _make_tiny_validation_recipe(latent_key=latent_key, num_samples=num_samples)

    assert recipe._run_validation_epoch(global_step=0) == pytest.approx(expected_loss, rel=1e-6)
    assert recipe.model.batch_sizes == expected_sizes
    assert recipe.model.training_modes == [False] * len(expected_sizes)
    assert recipe.model.grad_enabled == [False] * len(expected_sizes)
    assert recipe.model.training is True
    assert all(parameter.grad is None for parameter in recipe.model.parameters())
    # Repeating validation must traverse all batches again.
    assert recipe._run_validation_epoch(global_step=1) == pytest.approx(expected_loss, rel=1e-6)
    assert recipe.model.batch_sizes == expected_sizes * 2


def test_tiny_model_training_update_is_unchanged_by_validation() -> None:
    recipes = [_make_tiny_validation_recipe(), _make_tiny_validation_recipe()]
    for with_validation, recipe in zip((False, True), recipes):
        optimizer = torch.optim.SGD(recipe.model.parameters(), lr=0.001, momentum=0.9)
        batch = next(iter(recipe.val_dataloader))
        with ScopedRNG(seed=9876, ranked=False):
            for global_step in range(2):
                optimizer.zero_grad(set_to_none=True)
                _, loss, _, _ = recipe.flow_matching_pipeline.step(
                    model=recipe.model,
                    batch=batch,
                    device=recipe.device,
                    dtype=recipe.compute_dtype,
                    global_step=global_step,
                    collect_metrics=False,
                )
                assert torch.isfinite(loss)
                loss.backward()
                optimizer.step()
                if with_validation and global_step == 0:
                    parameters_before = [parameter.detach().clone() for parameter in recipe.model.parameters()]
                    grads_before = [parameter.grad.clone() for parameter in recipe.model.parameters()]
                    assert torch.isfinite(torch.tensor(recipe._run_validation_epoch(global_step)))
                    for parameter, before, grad in zip(recipe.model.parameters(), parameters_before, grads_before):
                        torch.testing.assert_close(parameter, before, rtol=0, atol=0)
                        torch.testing.assert_close(parameter.grad, grad, rtol=0, atol=0)

        assert not torch.equal(recipe.model.projection.weight, torch.eye(2))
        assert all(torch.isfinite(parameter.grad).all() for parameter in recipe.model.parameters())

    assert recipes[1].model.training_modes == [True, False, False, True]
    assert recipes[1].model.grad_enabled == [True, False, False, True]
    for reference, actual in zip(recipes[0].model.parameters(), recipes[1].model.parameters()):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        torch.testing.assert_close(actual.grad, reference.grad, rtol=0, atol=0)


def test_run_validation_epoch_runs_under_the_training_autocast(monkeypatch):
    monkeypatch.setattr(diffusion_train.dist, "is_initialized", lambda: False)
    recipe = _make_validation_recipe([torch.tensor(2.0)], num_batches=1)
    # Split-dtype configs leave parameters in model_dtype when FSDP2 skips sharding; the
    # validation forward needs the same cast the training forward gets.
    recipe._autocast_dtype = torch.bfloat16

    recipe._run_validation_epoch(global_step=0)

    assert recipe.flow_matching_pipeline.autocast_dtypes == [torch.bfloat16]


def test_run_validation_epoch_restores_train_mode_when_a_batch_fails(monkeypatch):
    monkeypatch.setattr(diffusion_train.dist, "is_initialized", lambda: False)
    recipe = _make_validation_recipe([torch.tensor(2.0)])
    recipe.flow_matching_pipeline.step = MagicMock(side_effect=RuntimeError("boom"))

    with pytest.raises(RuntimeError, match="boom"):
        recipe._run_validation_epoch(global_step=0)

    assert recipe.model.training is True


def test_run_validation_epoch_repeats_sampling_and_leaves_training_rng_untouched(monkeypatch):
    monkeypatch.setattr(diffusion_train.dist, "is_initialized", lambda: False)
    recipe = _make_validation_recipe([torch.tensor(1.0), torch.tensor(3.0)])

    torch.manual_seed(7)
    expected_train_draw = float(torch.rand(()))

    torch.manual_seed(7)
    recipe._run_validation_epoch(global_step=0)
    first_draws = list(recipe.flow_matching_pipeline.random_draws)
    train_draw = float(torch.rand(()))
    recipe.flow_matching_pipeline.random_draws.clear()
    recipe._run_validation_epoch(global_step=1)

    assert recipe.flow_matching_pipeline.random_draws == first_draws
    assert train_draw == pytest.approx(expected_train_draw)


def test_run_validation_epoch_raises_when_the_loader_yields_no_batches(monkeypatch):
    monkeypatch.setattr(diffusion_train.dist, "is_initialized", lambda: False)
    recipe = _make_validation_recipe([torch.tensor(1.0)], num_batches=0)

    with pytest.raises(RuntimeError, match="Validation produced no samples"):
        recipe._run_validation_epoch(global_step=0)


def test_run_validation_epoch_decorrelates_sampling_across_dp_ranks(monkeypatch):
    monkeypatch.setattr(diffusion_train.dist, "is_initialized", lambda: False)
    losses = [torch.tensor(1.0), torch.tensor(3.0)]
    # Ranks hold different shards, so drawing the same timesteps and noise everywhere would
    # correlate the estimate; training offsets its seed by the data rank for the same reason.
    rank0 = _make_validation_recipe(losses, dp_rank=0)
    rank1 = _make_validation_recipe(losses, dp_rank=1)

    rank0._run_validation_epoch(global_step=0)
    rank1._run_validation_epoch(global_step=0)

    assert rank0.flow_matching_pipeline.random_draws != rank1.flow_matching_pipeline.random_draws


def test_run_validation_epoch_reduces_sum_and_count_over_dp_group(monkeypatch):
    recipe = _make_validation_recipe([torch.tensor(2.0), torch.tensor(4.0)])
    recipe._get_dp_group = MagicMock(return_value="dp-group")
    all_reduce_calls = []

    def fake_all_reduce(tensor, op=None, group=None):
        all_reduce_calls.append((op, group, tensor.tolist()))
        # Emulate a second data-parallel rank holding an identical shard.
        tensor.mul_(2)

    monkeypatch.setattr(diffusion_train.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(diffusion_train.dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(diffusion_train.dist, "all_reduce", fake_all_reduce)

    val_loss = recipe._run_validation_epoch(global_step=0)

    assert all_reduce_calls == [(diffusion_train.dist.ReduceOp.SUM, "dp-group", [6.0, 2.0])]
    # 12.0 summed loss over 4 summed samples: the mean is invariant to the rank count.
    assert val_loss == pytest.approx(3.0)


@pytest.mark.parametrize(("with_val_dataloader", "is_async"), [(True, False), (True, True), (False, False)])
def test_run_train_validation_loop_saves_current_validation_loss(monkeypatch, tmp_path, with_val_dataloader, is_async):
    batch = {"video_latents": torch.zeros(2, 1), "text_embeddings": torch.zeros(2, 1)}

    monkeypatch.setitem(sys.modules, "tqdm", SimpleNamespace(tqdm=lambda iterable, desc: iterable))
    monkeypatch.setattr(diffusion_train, "prepare_for_grad_accumulation", MagicMock())
    monkeypatch.setattr(diffusion_train, "prepare_for_final_backward", MagicMock())
    monkeypatch.setattr(diffusion_train, "prepare_after_first_microbatch", MagicMock())
    monkeypatch.setattr(diffusion_train, "synchronize_tp_replica_gradients", MagicMock())
    monkeypatch.setattr(diffusion_train, "scale_grads_and_clip_grad_norm", MagicMock(return_value=torch.tensor(0.25)))
    monkeypatch.setattr(diffusion_train, "get_expert_tp_replication_factor", MagicMock(return_value=1))
    monkeypatch.setattr(diffusion_train.torch.cuda, "is_available", lambda: False)

    recipe = object.__new__(TrainDiffusionRecipe)
    recipe.dist_env = SimpleNamespace(is_main=True)
    recipe.wandb_run = MagicMock()
    recipe.trackio_logger = None
    recipe.global_batch_size = 2
    recipe.local_batch_size = 2
    recipe.num_nodes = 1
    recipe.dp_size = 1
    recipe.cp_size = 1
    recipe.world_size = 1
    recipe.num_epochs = 1
    recipe.sampler = None
    recipe.dataloader = [batch] * 4
    recipe.step_scheduler = StepScheduler(
        global_batch_size=2,
        local_batch_size=2,
        dp_size=1,
        dataloader=recipe.dataloader,
        ckpt_every_steps=1,
        num_epochs=1,
        preemption_signal=None,
    )
    recipe.lr_scheduler = None
    recipe.model = nn.Linear(1, 1)
    recipe.optimizer = [torch.optim.SGD(recipe.model.parameters(), lr=0.01)]
    recipe.device_mesh = None
    recipe.moe_mesh = None
    recipe._get_cp_group_size = MagicMock(return_value=1)
    recipe._get_dp_group_size = MagicMock(return_value=1)
    recipe.pp_enabled = False
    recipe.device = torch.device("cpu")
    recipe.compute_dtype = torch.float32
    recipe.check_loss = False
    recipe.clip_grad_max_norm = 0.5
    recipe.grad_clip_foreach = False
    recipe.defer_fsdp_grad_sync = True
    recipe.transformer_engine_fp8 = False
    recipe._autocast_dtype = None
    recipe.peft_cfg = None
    recipe._elapsed_seconds_since = MagicMock(return_value=(2.0, 10.0))
    recipe._count_global_samples = MagicMock(return_value=2)
    recipe._get_memory_metrics = MagicMock(return_value={"mem": 0.0, "max_memory_allocated_gb": 0.0})
    recipe.cfg = ConfigNode({})
    recipe.peft_config = None
    config = CheckpointingConfig(checkpoint_dir=tmp_path, max_recent_checkpoints=1, is_async=is_async)
    lifecycle = CheckpointLifecycle(config=config, process_group=None)
    recipe.checkpointer = SimpleNamespace(
        config=config,
        lifecycle=lifecycle,
        async_wait=MagicMock(),
        save_model=MagicMock(),
        save_optimizer=MagicMock(),
        save_distributed_state=MagicMock(),
        finalize=lifecycle.complete_pending,
    )
    recipe.val_dataloader = [{"video_latents": torch.zeros(1, 1)}] if with_val_dataloader else None
    recipe._run_validation_epoch = MagicMock(side_effect=[1.25, 1.0, 1.5])

    def train_step(**kwargs):
        # An arriving preemption signal requests a final save without validation.
        if recipe.step_scheduler.step == 3:
            recipe.step_scheduler.sigterm_flag = True
        loss = recipe.model.weight.sum() * 0 + 2.5
        return None, loss, None, {}

    recipe.flow_matching_pipeline = SimpleNamespace(step=train_step)
    save_checkpoint = recipe.save_checkpoint
    expected_losses = [1.25, 1.0, 1.5, None] if with_val_dataloader else [None] * 4

    def check_save(epoch, step, train_loss, **kwargs):
        save_checkpoint(epoch, step, train_loss, **kwargs)
        recipe.checkpointer.async_wait()
        lifecycle.complete_pending()
        checkpoint = tmp_path / f"epoch_{epoch}_step_{step}"
        expected = {"train_loss": 2.5}
        if expected_losses[step] is not None:
            expected["val_loss"] = expected_losses[step]
        assert json.loads((checkpoint / "losses.json").read_text()) == expected
        assert read_checkpoint_pointer(tmp_path, "LATEST") == checkpoint
        best_step = min(step, 1) if with_val_dataloader else None
        best = tmp_path / f"epoch_0_step_{best_step}" if best_step is not None else None
        assert read_checkpoint_pointer(tmp_path, "LOWEST_VAL") == best

    recipe.save_checkpoint = check_save
    recipe.run_train_validation_loop()

    recipe.wandb_run.finish.assert_called_once_with()
    if with_val_dataloader:
        assert recipe._run_validation_epoch.call_args_list == [call(0), call(1), call(2)]
        for step, loss in enumerate(expected_losses[:3]):
            assert call({"val_loss": loss}, step=step) in recipe.wandb_run.log.call_args_list
        assert {path.name for path in tmp_path.glob("epoch_*")} == {"epoch_0_step_1", "epoch_0_step_3"}
    else:
        recipe._run_validation_epoch.assert_not_called()
        assert all(call_args.args[0].keys() != {"val_loss"} for call_args in recipe.wandb_run.log.call_args_list)
        assert {path.name for path in tmp_path.glob("epoch_*")} == {"epoch_0_step_3"}


def _distributed_validation_worker(rank: int, rendezvous: str) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        recipe = _make_tiny_validation_recipe(num_samples=8, dp_rank=rank, dp_world_size=2)
        # The real sampler assigns [1, 3, 5, 7] to rank 0 and [2, 4, 6, 8] to rank 1.
        # Mean weighted MSE over all eight samples: 2 * mean([1, 4, 9, 16, 25, 36, 49, 64]).
        assert recipe._run_validation_epoch(global_step=0) == pytest.approx(51.0, rel=1e-6)
        assert recipe.model.module.batch_sizes == [3, 1]
        assert recipe.model.training is True
        # A real DDP backward must still synchronize after the no-grad validation forwards.
        optimizer = torch.optim.SGD(recipe.model.parameters(), lr=0.001)
        _, loss, _, _ = recipe.flow_matching_pipeline.step(
            model=recipe.model,
            batch=next(iter(recipe.val_dataloader)),
            device=recipe.device,
            dtype=recipe.compute_dtype,
            global_step=1,
            collect_metrics=False,
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(parameter.grad).all() for parameter in recipe.model.parameters())
        optimizer.step()
        assert not torch.equal(recipe.model.module.projection.weight, torch.eye(2))
        assert recipe.model.module.training_modes == [False, False, True]
        assert recipe.model.module.grad_enabled == [False, False, True]

        padded_recipe = _make_tiny_validation_recipe(num_samples=5, dp_rank=rank, dp_world_size=2)
        # Padding repeats sample value 1: ranks score [1, 3, 5] and [2, 4, 1].
        # 2 * (1 + 9 + 25 + 4 + 16 + 1) / 6 = 56 / 3, rather than 22 for unique samples.
        assert padded_recipe._run_validation_epoch(global_step=0) == pytest.approx(56.0 / 3.0, rel=1e-6)
        assert padded_recipe.model.module.batch_sizes == [3]
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.runtime_budget(
    30, hard_timeout=60, reason="Spawn two interpreters and run a real Gloo validation reduction"
)
@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_run_validation_epoch_weights_samples_across_real_dp_ranks(tmp_path):
    torch.multiprocessing.spawn(
        _distributed_validation_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2, join=True
    )
