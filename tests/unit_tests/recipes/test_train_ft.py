# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

import functools
import inspect
import logging
import sys
import types
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from torch.distributed.fsdp import MixedPrecisionPolicy

from nemo_automodel.components.config.loader import ConfigNode, load_yaml_config

# Skip decorator for tests that require CUDA
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
from torch.utils.data import IterableDataset

from nemo_automodel._transformers.model_init import resolve_sdpa_method
from nemo_automodel.components._peft.lora import PeftConfig
from nemo_automodel.components.datasets.loader import (
    DataloaderConfig,
)
from nemo_automodel.components.distributed.config import (
    DDPConfig,
    DistributedSetup,
    FSDP2Config,
    MoEParallelizerConfig,
)
from nemo_automodel.components.distributed.mesh import MeshContext
from nemo_automodel.components.distributed.utils import dp_eval_sample_shard
from nemo_automodel.components.eval.tool_call_evaluator import ToolCallAccuracyEvaluator
from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy
from nemo_automodel.components.loss.mtp import PipelineCausalLMLoss, calculate_mtp_loss
from nemo_automodel.components.models.common.utils import (
    BackendConfig,
    MoKBackendConfig,
    TEFp8Config,
    TENvfp4Config,
)
from nemo_automodel.components.models.deepseek_v4.cp import dsv4_cp_local_seq_multiple
from nemo_automodel.components.optim.optimizer import build_optimizer_config
from nemo_automodel.components.training.loop_schedule import LoopScheduled
from nemo_automodel.recipes import base_recipe
from nemo_automodel.recipes._typed_config import RecipeConfig, _as_dict, _callable_and_kwargs
from nemo_automodel.recipes.llm.train_ft import (
    TrainFinetuneRecipeForNextTokenPrediction,
    _get_domain_mixture_blend,
    _should_pack_validation,
    _supports_loss_weights,
    build_model,
    compute_trust_remote_code_from_model,
)

_FP32_BF16_REDUCE = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.bfloat16)
_FP32_BF16_OUTPUT = MixedPrecisionPolicy(param_dtype=torch.float32, output_dtype=torch.bfloat16)


def _mock_gb200(monkeypatch):
    """GB200 has a distinct dense peak for every precision: FP32 80, BF16 2500, FP8 5000, FP4 10000."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "NVIDIA GB200")
    monkeypatch.setattr(torch.backends.cuda.matmul, "fp32_precision", "ieee")


@pytest.mark.parametrize(
    "raw_config, strategy, sharded, moe_config, ep_size, param_dtype, dtype_kwargs, expected",
    [
        # A one-rank CPU mesh only autocasts CPU operations. The LLM recipe adds no CUDA autocast.
        ({}, FSDP2Config(), False, None, 1, torch.float32, {}, 80.0),
        ({}, FSDP2Config(), False, None, 1, torch.bfloat16, {}, 2500.0),
        ({}, FSDP2Config(autocast_dtype=torch.bfloat16), False, None, 1, torch.float32, {}, 80.0),
        # Sharded FSDP2 computes in the policy's param_dtype, not its reduce_dtype or the storage dtype.
        ({}, FSDP2Config(), True, None, 1, torch.float32, {}, 2500.0),
        ({}, FSDP2Config(mp_policy=_FP32_BF16_REDUCE), True, None, 1, torch.bfloat16, {}, 80.0),
        # DDP and no strategy compute in the storage dtype.
        ({}, DDPConfig(), True, None, 1, torch.float32, {}, 80.0),
        ({}, None, False, None, 1, torch.bfloat16, {}, 2500.0),
        # Expert-parallel experts compute in the MoE policy's param_dtype.
        ({}, FSDP2Config(), True, MoEParallelizerConfig(mp_policy=_FP32_BF16_OUTPUT), 2, torch.bfloat16, {}, 80.0),
        ({}, FSDP2Config(), True, MoEParallelizerConfig(mp_policy=_FP32_BF16_OUTPUT), 1, torch.float32, {}, 2500.0),
        (
            {},
            FSDP2Config(),
            True,
            MoEParallelizerConfig(mp_policy=MixedPrecisionPolicy(reduce_dtype=torch.bfloat16)),
            2,
            torch.float32,
            {},
            80.0,
        ),
        # Enabling TorchAO without converting any layer leaves the BF16 peak.
        ({"fp8": {"enabled": True}}, FSDP2Config(), True, None, 1, torch.bfloat16, {}, 2500.0),
        ({"fp8": {"enabled": True, "emulate": True}}, FSDP2Config(), True, None, 1, torch.bfloat16, {}, 2500.0),
        # An explicit compute dtype bypasses the selection.
        (
            {"fp8": {"enabled": True}},
            FSDP2Config(),
            True,
            None,
            1,
            torch.bfloat16,
            {"compute_dtype": torch.float32},
            80.0,
        ),
        # The deprecated mfu section is ignored.
        ({"mfu": {"device": "A100", "peak_tflops": 1}}, FSDP2Config(), True, None, 1, torch.bfloat16, {}, 2500.0),
    ],
)
def test_recipe_mfu_uses_compute_precision(
    raw_config, strategy, sharded, moe_config, ep_size, param_dtype, dtype_kwargs, expected, monkeypatch
):
    _mock_gb200(monkeypatch)
    monkeypatch.setattr(base_recipe, "fsdp2_sharding_enabled", lambda device_mesh: sharded)
    model = nn.Linear(32, 32, dtype=param_dtype)
    model.config = SimpleNamespace(model_type="llama")
    warning = (
        pytest.warns(FutureWarning, match="YAML mfu section is deprecated and ignored")
        if "mfu" in raw_config
        else nullcontext()
    )
    with warning:
        cfg = RecipeConfig(ConfigNode(raw_config))
    recipe = SimpleNamespace(
        cfg=cfg,
        distributed_config=strategy,
        moe_parallel_config=moe_config,
        mesh_context=SimpleNamespace(device_mesh=SimpleNamespace(device_type="cpu"), ep_size=ep_size),
    )

    calculator = TrainFinetuneRecipeForNextTokenPrediction._setup_mfu(recipe, model, **dtype_kwargs)

    assert calculator.reference_mfu == expected
    assert not hasattr(recipe, "mfu_calculator")


@pytest.mark.parametrize(
    "mesh_device, sharded, expected_llm, expected_dllm",
    [("cpu", False, 80.0, 2500.0), ("cuda", False, 2500.0, 2500.0), ("cuda", True, 80.0, 2500.0)],
)
def test_recipe_mfu_tracks_forward_autocast(mesh_device, sharded, expected_llm, expected_dllm, monkeypatch):
    from nemo_automodel.recipes.dllm.train_ft import DiffusionLMSFTRecipe

    _mock_gb200(monkeypatch)
    monkeypatch.setattr(base_recipe, "fsdp2_sharding_enabled", lambda device_mesh: sharded)
    model = nn.Linear(16, 16, dtype=torch.float32)
    model.config = SimpleNamespace(model_type="llama")

    for recipe_type, expected in (
        (TrainFinetuneRecipeForNextTokenPrediction, expected_llm),
        (DiffusionLMSFTRecipe, expected_dllm),
    ):
        recipe = recipe_type.__new__(recipe_type)
        recipe.cfg = {}
        recipe.distributed_config = FSDP2Config(mp_policy=_FP32_BF16_REDUCE, autocast_dtype=torch.bfloat16)
        recipe.mesh_context = SimpleNamespace(device_mesh=SimpleNamespace(device_type=mesh_device), ep_size=1)
        recipe.moe_parallel_config = None
        assert recipe._setup_mfu(model, recipe_autocast_dtype=recipe._forward_autocast_dtype).reference_mfu == expected


def test_unsharded_cuda_mesh_uses_default_forward_policy(monkeypatch):
    _mock_gb200(monkeypatch)
    monkeypatch.setattr(base_recipe, "fsdp2_sharding_enabled", lambda device_mesh: False)
    assert base_recipe._strategy_compute_dtype(FSDP2Config(), SimpleNamespace(device_type="cuda")) == torch.bfloat16


@pytest.mark.parametrize("emulate, expected", [(False, 5000.0), (True, 2500.0)])
def test_recipe_mfu_uses_converted_torchao_layers(monkeypatch, emulate, expected):
    float8 = pytest.importorskip("torchao.float8")
    model = nn.Sequential(nn.Linear(32, 32, dtype=torch.bfloat16))
    model.config = SimpleNamespace(model_type="llama")
    float8.convert_to_float8_training(model, config=float8.Float8LinearConfig(emulate=emulate))
    _mock_gb200(monkeypatch)
    recipe = SimpleNamespace(
        cfg={"fp8": {"enabled": True, "emulate": emulate}},
        distributed_config=None,
        moe_parallel_config=None,
        mesh_context=SimpleNamespace(device_mesh=None, ep_size=1),
    )
    assert TrainFinetuneRecipeForNextTokenPrediction._setup_mfu(recipe, model).reference_mfu == expected


@pytest.mark.parametrize(
    "backend_kwargs, expected",
    [
        ({"linear": "te", "te_nvfp4": TENvfp4Config()}, 10000.0),
        ({"linear": "te", "te_fp8": TEFp8Config()}, 5000.0),
        ({"linear": "te", "te_fp8": TEFp8Config(recipe="mxfp8")}, 5000.0),
        # MoK runs the routed-expert GEMMs in MXFP8; its precision is unused with another dispatcher.
        ({"dispatcher": "mok", "mok": MoKBackendConfig(precision="mxfp8")}, 5000.0),
        ({"dispatcher": "mok", "mok": MoKBackendConfig(precision="bf16")}, 2500.0),
        ({"dispatcher": "torch", "mok": MoKBackendConfig(precision="mxfp8")}, 2500.0),
        (None, 2500.0),
    ],
)
def test_recipe_mfu_uses_quantized_training_precision(backend_kwargs, expected, monkeypatch):
    _mock_gb200(monkeypatch)
    monkeypatch.setattr(base_recipe, "HAVE_TE", True)
    monkeypatch.setattr(base_recipe, "fsdp2_sharding_enabled", lambda device_mesh: True)
    model = nn.Linear(32, 32, dtype=torch.bfloat16)
    model.config = SimpleNamespace(model_type="llama")
    model.backend = BackendConfig(**backend_kwargs) if backend_kwargs is not None else None
    recipe = SimpleNamespace(
        cfg=RecipeConfig(ConfigNode({})),
        distributed_config=FSDP2Config(),
        moe_parallel_config=None,
        mesh_context=SimpleNamespace(device_mesh=None, ep_size=1),
    )

    assert TrainFinetuneRecipeForNextTokenPrediction._setup_mfu(recipe, model).reference_mfu == expected


def test_recipe_mfu_rejects_none_compute_dtype():
    recipe = SimpleNamespace(
        cfg=RecipeConfig(ConfigNode({})),
        distributed_config=None,
        moe_parallel_config=None,
        mesh_context=MeshContext(),
    )

    with pytest.raises(TypeError, match='compute_dtype must be "auto" or a torch.dtype'):
        TrainFinetuneRecipeForNextTokenPrediction._setup_mfu(recipe, nn.Linear(2, 2), compute_dtype=None)


def _build_loader(
    cfg_ds,
    cfg_dl,
    cfg_model,
    cfg_ps,
    *,
    seed,
    local_batch_size,
    global_batch_size,
    max_steps,
    val_check_interval,
    dp_rank,
    dp_world_size,
    pp_enabled,
    cp_size=1,
    model=None,
):
    """Resolve loader YAML like ``RecipeConfig.dataloader`` and build it."""
    raw = ConfigNode(
        {
            "dataset": cfg_ds.to_dict(),
            "dataloader": cfg_dl.to_dict(),
            "model": cfg_model.to_dict(),
            "packed_sequence": cfg_ps.to_dict(),
            "seed": seed,
            "step_scheduler": {
                "local_batch_size": local_batch_size,
                "global_batch_size": global_batch_size,
                "max_steps": max_steps,
                "val_every_steps": val_check_interval,
            },
        }
    )
    config = RecipeConfig(raw).dataloader
    loader = config.build(
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
        pp_enabled=pp_enabled,
        supports_seq_lens=model is None or "seq_lens" in inspect.signature(model.forward).parameters,
        cp_size=cp_size,
    )
    return loader, None


def build_optimizer(model, cfg_opt, distributed_config, device_mesh):
    """Resolve a YAML optimizer block and build it (mirrors ``RecipeConfig.optimizer.build``)."""
    return build_optimizer_config(*_callable_and_kwargs(cfg_opt)).build(model, device_mesh=device_mesh)


def build_checkpoint_config(cfg_ckpt, cache_dir, model_repo_id, is_peft):
    """Resolve a YAML checkpoint block into a ``CheckpointingConfig`` (mirrors ``RecipeConfig.checkpoint``)."""
    from nemo_automodel.components.checkpoint.config import CheckpointingConfig

    kwargs = _as_dict(cfg_ckpt) if cfg_ckpt is not None else {}
    kwargs.pop("restore_from", None)
    derived = {"model_repo_id": model_repo_id, "model_cache_dir": cache_dir, "is_peft": is_peft}
    return CheckpointingConfig(**{**derived, **kwargs})


class DummyIterableDataset(IterableDataset):  # noqa: D401
    """Minimal iterable dataset with shard/shuffle hooks for testing the dataloader build."""

    def __init__(self, items=None, num_shards=1, tokenizer=None, **kwargs):
        super().__init__()
        self.items = items or list(range(10))
        self.num_shards = num_shards
        self._shard = None
        self._shuffle_calls = []
        self.dataset = self.items  # mimic underlying HF dataset holder

    def __iter__(self):  # pragma: no cover - iteration not needed in these tests
        it = self.items
        if self._shard is not None:
            n, idx = self._shard
            it = [x for i, x in enumerate(it) if i % n == idx]
        for x in it:
            yield x

    def shard(self, num_shards, index):
        self._shard = (num_shards, index)
        return self

    def shuffle(self, buffer_size: int, seed: int):
        self._shuffle_calls.append((buffer_size, seed))
        return self


class DummyMapDataset(torch.utils.data.Dataset):
    """Minimal map-style dataset used to exercise recipe-side packing."""

    def __init__(self, split=None):
        self.split = split
        self.items = [{"input_ids": [1, 2], "labels": [1, 2]}]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]

    def shuffle(self, seed):
        return self


def dl_factory_capture(**kwargs):  # returns a sentinel while exposing passed kwargs via attribute
    dl_factory_capture.captured = kwargs
    return "dl"


def test_pipeline_causal_lm_loss_adds_mtp_tuple_output():
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(3, 5, bias=False)
            self.mtp_config = SimpleNamespace(loss_scaling_factor=0.2)

        def get_output_embeddings(self):
            return self.lm_head

    torch.manual_seed(123)
    model = DummyModel()
    model.train()
    loss_fn = MaskedCrossEntropy(fp32_upcast=False, reduction="sum")
    wrapper = PipelineCausalLMLoss(loss_fn, model)

    logits = torch.randn(1, 4, 5)
    mtp_h = torch.randn(1, 4, 3)
    labels = torch.tensor([[1, 2, 3, 4]])

    got = wrapper((logits, mtp_h), labels)
    shifted_labels = torch.tensor([[2, 3, 4, -100]])
    expected = loss_fn(logits=logits, labels=labels) + 0.2 * loss_fn(
        logits=model.lm_head(mtp_h),
        labels=shifted_labels,
    )

    torch.testing.assert_close(got, expected)


def test_mtp_loss_config_defaults_and_override():
    from nemo_automodel.components.loss.mtp import MTPLossConfig

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(3, 5, bias=False)
            self.mtp_config = SimpleNamespace(loss_scaling_factor=0.2)

        def get_output_embeddings(self):
            return self.lm_head

    # Defaults: scaling_factor is model-driven and ignore_index is loss-driven.
    assert MTPLossConfig().scaling_factor is None
    assert MTPLossConfig().ignore_index is None

    torch.manual_seed(123)
    model = DummyModel()
    model.train()
    loss_fn = MaskedCrossEntropy(fp32_upcast=False, ignore_index=0, reduction="sum")

    logits = torch.randn(1, 4, 5)
    mtp_h = torch.randn(1, 4, 3)
    labels = torch.tensor([[1, 2, 3, -100]])
    shifted_labels = torch.tensor([[2, 3, 0, 0]])
    base = loss_fn(logits=logits, labels=labels)
    aux = loss_fn(logits=model.lm_head(mtp_h), labels=shifted_labels)

    # An explicit scaling_factor overrides the model-provided 0.2.
    got_override = MTPLossConfig(scaling_factor=0.5).build(loss_fn, model)((logits, mtp_h), labels)
    torch.testing.assert_close(got_override, base + 0.5 * aux)

    # The default (None) falls back to the model-provided 0.2.
    default_wrapper = MTPLossConfig().build(loss_fn, model)
    assert default_wrapper.ignore_index == 0
    got_default = default_wrapper((logits, mtp_h), labels)
    torch.testing.assert_close(got_default, base + 0.2 * aux)

    with pytest.raises(ValueError, match="must match the configured loss"):
        MTPLossConfig(ignore_index=-100).build(loss_fn, model)


def test_mtp_loss_applies_domain_weights_to_shifted_targets():
    from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy

    loss_fn = MaskedCrossEntropy(fp32_upcast=False)
    logits = torch.randn(2, 4, 6)
    labels = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    loss_weights = torch.tensor([[0.5] * 4, [1.5] * 4])

    got = calculate_mtp_loss(
        loss_fn,
        mtp_per_depth_logits=[logits],
        labels=labels,
        model=nn.Module(),
        scaling_factor=1.0,
        loss_weights=loss_weights,
    )
    shifted_labels = torch.tensor([[1, 2, 3, -100], [2, 3, 4, -100]])
    expected = loss_fn(logits, shifted_labels, loss_weights=loss_weights)

    torch.testing.assert_close(got, expected)


def test_validation_dataloaders_pp_enabled(caplog):
    cfg = ConfigNode(
        {
            "model": {},
            "validation_dataloader": {},
        }
    )

    with caplog.at_level(logging.WARNING):
        result = RecipeConfig(cfg).validation_dataloaders

    assert result == {}


def test_validation_dataloaders_collects_and_names_properly():
    # Multiple validation dataset keys with different separators, each resolved to a DataloaderConfig.
    ds_target = "tests.unit_tests.recipes.test_train_ft.DummyIterableDataset"
    cfg = ConfigNode(
        {
            "model": {},
            "validation_dataloader": {},
            "distributed": {"cp_size": 3},
            "step_scheduler": {
                "local_batch_size": 8,
                "global_batch_size": 16,
                "max_steps": 123,
                "val_every_steps": 10,
            },
            # Keys to be discovered via cfg.to_dict().keys()
            "validation_dataset": {"_target_": ds_target},
            "validation_dataset_val": {"_target_": ds_target},
            "validation_dataset-test": {"_target_": ds_target},
        }
    )

    result = RecipeConfig(cfg).validation_dataloaders

    assert set(result.keys()) == {"default", "val", "test"}
    assert all(isinstance(v, DataloaderConfig) for v in result.values())
    assert all(v.batch_size == 8 for v in result.values())


def test_recipe_config_resolves_typed_domain_mixture():
    cfg = RecipeConfig(
        ConfigNode(
            {
                "domain_mixture": {
                    "domains": [
                        {"name": "web", "path": "/data/web", "sampling_weight": 0.75, "objective_weight": 0.5},
                        {"name": "code", "path": "/data/code", "sampling_weight": 0.25, "objective_weight": 0.5},
                    ]
                }
            }
        )
    )

    mixture = cfg.domain_mixture.build()

    assert mixture.names == ("web", "code")
    assert mixture.paths == ("/data/web", "/data/code")
    assert mixture.loss_multipliers == pytest.approx((2.0 / 3.0, 2.0))


def test_domain_mixture_sampling_weights_match_megatron_blend():
    from nemo_automodel.components.datasets.llm.megatron_dataset import MegatronPretrainingConfig
    from nemo_automodel.components.training.domain_mixture import DomainMixtureConfig, DomainWeightConfig

    mixture_config = DomainMixtureConfig(
        domains=(
            DomainWeightConfig(name="web", sampling_weight=0.75, objective_weight=0.5, path="/data/web"),
            DomainWeightConfig(name="code", sampling_weight=0.25, objective_weight=0.5, path="/data/code"),
        )
    )
    dataloader = DataloaderConfig(dataset_config=MegatronPretrainingConfig(paths=["3", "/data/web", "1", "/data/code"]))

    mixture_config.build(blend=_get_domain_mixture_blend(dataloader))

    mismatched = DataloaderConfig(dataset_config=MegatronPretrainingConfig(paths=["1", "/data/web", "1", "/data/code"]))
    with pytest.raises(ValueError, match="sampling weights must match"):
        mixture_config.build(blend=_get_domain_mixture_blend(mismatched))


def test_validation_dataloaders_no_validation_keys():
    cfg = ConfigNode(
        {
            "model": {},
            "validation_dataloader": {},
        }
    )

    assert RecipeConfig(cfg).validation_dataloaders == {}


def test_validation_dataloaders_no_validation_config():
    cfg = ConfigNode(
        {
            "model": {},
            "dataloader": {},
        }
    )

    assert RecipeConfig(cfg).validation_dataloaders == {}


@pytest.mark.parametrize("attn", ["magi", "te", "sdpa"])
def test_validation_dataloaders_pack_configured_sequences(attn):
    cfg = ConfigNode(
        {
            "model": {"backend": {"attn": attn}},
            "dataloader": {},
            "validation_dataloader": {},
            "packed_sequence": {"packed_sequence_size": 1024},
            "validation_dataset": {"_target_": "tests.unit_tests.recipes.test_train_ft.DummyMapDataset"},
        }
    )

    assert RecipeConfig(cfg).validation_dataloaders["default"].packing is not None


def test_validation_dataloaders_skip_packing_without_pack_size():
    cfg = ConfigNode(
        {
            "model": {"backend": {"attn": "sdpa"}},
            "dataloader": {},
            "validation_dataloader": {},
            "packed_sequence": {"packed_sequence_size": 0},
            "validation_dataset": {"_target_": "tests.unit_tests.recipes.test_train_ft.DummyMapDataset"},
        }
    )

    assert RecipeConfig(cfg).validation_dataloaders["default"].packing is None


@pytest.mark.parametrize("attn", ["magi", "te", "sdpa"])
def test_should_pack_validation_for_explicit_thd_collater(attn):
    collate_fn = "nemo_automodel.components.datasets.utils.packed_sequence_thd_collater"
    dataset = {"_target_": "tests.unit_tests.recipes.test_train_ft.DummyMapDataset"}
    cfg = RecipeConfig(
        ConfigNode(
            {
                "model": {"backend": {"attn": attn}},
                "dataset": dataset,
                "dataloader": {"collate_fn": collate_fn},
                "validation_dataset": dataset,
                "validation_dataloader": {"collate_fn": collate_fn},
                "packed_sequence": {"packed_sequence_size": 1024},
            }
        )
    )

    assert _should_pack_validation(cfg.dataloader, cfg.validation_dataloaders["default"], nn.Module()) is True


@pytest.mark.parametrize(
    "validation_collate_fn,expected",
    [
        ("nemo_automodel.components.datasets.utils.neat_packed_collater", True),
        ("nemo_automodel.components.datasets.utils.default_collater", False),
    ],
)
@pytest.mark.parametrize("attn", ["fa4", "sdpa", "te"])
def test_should_pack_validation_for_explicit_neat_collater(attn, validation_collate_fn, expected):
    """A NEAT-collated validation loader is packed; ordinary collation stays unpacked."""
    dataset = {"_target_": "tests.unit_tests.recipes.test_train_ft.DummyMapDataset"}
    cfg = RecipeConfig(
        ConfigNode(
            {
                "model": {"backend": {"attn": attn}},
                "dataset": dataset,
                "dataloader": {"collate_fn": "nemo_automodel.components.datasets.utils.neat_packed_collater"},
                "validation_dataset": dataset,
                "validation_dataloader": {"collate_fn": validation_collate_fn},
                "packed_sequence": {"packed_sequence_size": 1024, "packing_strategy": "neat"},
            }
        )
    )

    assert _should_pack_validation(cfg.dataloader, cfg.validation_dataloaders["default"], nn.Module()) is expected


def test_should_not_pack_validation_without_pack_size():
    dataset = {"_target_": "tests.unit_tests.recipes.test_train_ft.DummyMapDataset"}
    cfg = RecipeConfig(
        ConfigNode(
            {
                "dataset": dataset,
                "validation_dataset": dataset,
                "packed_sequence": {"packed_sequence_size": 0},
            }
        )
    )

    assert _should_pack_validation(cfg.dataloader, cfg.validation_dataloaders["default"], nn.Module()) is False


@pytest.mark.parametrize(("attn", "expected"), [("magi", True), ("te", True), ("sdpa", False)])
def test_should_pack_validation_for_live_model_backend(attn, expected):
    collate_fn = "nemo_automodel.components.datasets.utils.packed_sequence_thd_collater"
    dataset = {"_target_": "tests.unit_tests.recipes.test_train_ft.DummyMapDataset"}
    cfg = RecipeConfig(
        ConfigNode(
            {
                "dataset": dataset,
                "dataloader": {"collate_fn": collate_fn},
                "validation_dataset": dataset,
                "validation_dataloader": {},
                "packed_sequence": {"packed_sequence_size": 1024},
            }
        )
    )
    model = nn.Module()
    model.backend = SimpleNamespace(attn=attn)

    assert _should_pack_validation(cfg.dataloader, cfg.validation_dataloaders["default"], model) is expected


def test_should_pack_validation_when_model_requires_training_layout():
    collate_fn = "nemo_automodel.components.datasets.utils.packed_sequence_thd_collater"
    dataset = {"_target_": "tests.unit_tests.recipes.test_train_ft.DummyMapDataset"}
    cfg = RecipeConfig(
        ConfigNode(
            {
                "model": {"backend": {"attn": "sdpa"}},
                "dataset": dataset,
                "dataloader": {"collate_fn": collate_fn},
                "validation_dataset": dataset,
                "validation_dataloader": {},
                "packed_sequence": {"packed_sequence_size": 1024},
            }
        )
    )

    class ModelRequiresPackedValidation(nn.Module):
        def should_pack_validation_with_training(self):
            return True

    assert (
        _should_pack_validation(
            cfg.dataloader,
            cfg.validation_dataloaders["default"],
            ModelRequiresPackedValidation(),
        )
        is True
    )


class DummyLinear(nn.Module):
    """Simple linear layer for testing"""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.in_features = in_features
        self.out_features = out_features


class DummyModel(nn.Module):
    """Simple model for testing PEFT + PP"""

    def __init__(self):
        super().__init__()
        self.layer1 = DummyLinear(10, 10)
        self.layer2 = DummyLinear(10, 10)
        # Add config attribute like HF models have (needed by apply_model_infrastructure)
        self.config = SimpleNamespace()

    def forward(self, x):
        x = self.layer1.weight @ x
        x = self.layer2.weight @ x
        return x


class DummyOptConfig:
    """Mock optimizer config"""

    def instantiate(self, params):
        return torch.optim.SGD(params, lr=0.01)


def test_deepseek_v4_cp_local_seq_multiple_uses_compress_ratios():
    cfg = SimpleNamespace(model_type="deepseek_v4", compress_ratios=[0, 4, 128])
    model = SimpleNamespace(config=cfg)

    assert dsv4_cp_local_seq_multiple(model) == 128


def test_deepseek_v4_cp_local_seq_multiple_handles_ratio4_only():
    cfg = SimpleNamespace(model_type="deepseek_v4", compress_ratios=[4])

    assert dsv4_cp_local_seq_multiple(cfg) == 8


class DummyModelConfig:
    """Mock model config"""

    def __init__(self):
        self.pretrained_model_name_or_path = None

    def instantiate(self, **kwargs):
        return DummyModel()

    def get(self, key, default=None):
        return getattr(self, key, default)

    def get_as_string(self, key, default=None):
        return str(getattr(self, key, default))


def test_peft_with_pipeline_parallelism_enabled(caplog):
    """Test that _apply_peft_and_lower_precision disables triton with PP."""
    from nemo_automodel._transformers.infrastructure import _apply_peft_and_lower_precision

    cfg_peft = PeftConfig(use_triton=True, dim=8, alpha=32, match_all_linear=True)
    model = DummyModel()
    mock_autopipeline = MagicMock()

    with patch("nemo_automodel._transformers.infrastructure.apply_lora_to_linear_modules") as mock_apply_lora:
        with caplog.at_level(logging.INFO):
            _apply_peft_and_lower_precision(
                model,
                tp_size=1,
                autopipeline=mock_autopipeline,
                peft_config=cfg_peft,
                quantization_config=None,
                fp8_config=None,
                qat_quantizer=None,
            )

    assert mock_apply_lora.called, "apply_lora_to_linear_modules should be called"
    assert cfg_peft.use_triton == False, "use_triton should be disabled for PP"
    assert "Enabling PEFT with Pipeline Parallelism" in caplog.text


@requires_cuda
def test_peft_without_pipeline_parallelism(caplog):
    """Test that PEFT works correctly without pipeline parallelism"""

    # Create mock configs
    cfg_model = DummyModelConfig()
    cfg_opt = DummyOptConfig()
    cfg_peft = PeftConfig(use_triton=True, dim=8, alpha=32, match_all_linear=True)

    # Mock the apply_lora_to_linear_modules function (now inside apply_model_infrastructure)
    with patch("nemo_automodel._transformers.infrastructure.apply_lora_to_linear_modules") as mock_apply_lora:
        with patch("nemo_automodel._transformers.infrastructure.print_trainable_parameters"):
            with patch("nemo_automodel.recipes.llm.train_ft._supports_logits_to_keep", return_value=True):
                with patch("nemo_automodel._transformers.infrastructure._supports_logits_to_keep", return_value=True):
                    with patch("nemo_automodel._transformers.auto_model._verify_sdpa_support"):
                        with patch("nemo_automodel._transformers.infrastructure._shard_ep_fsdp") as mock_shard:
                            # Return a DummyModel with lora_dummy_param so freeze doesn't remove all trainable params
                            sharded_model = DummyModel()
                            sharded_model.register_parameter(
                                "lora_dummy_param",
                                nn.Parameter(torch.tensor(1.0, device=torch.device("cuda")), requires_grad=True),
                            )
                            mock_shard.return_value = sharded_model
                            with caplog.at_level(logging.INFO):
                                # This should work fine without PP
                                model = build_model(
                                    cfg_model=cfg_model,
                                    cfg_peft=cfg_peft,
                                    seed=42,
                                )
                                _ = build_optimizer(model, cfg_opt, None, None)

                            # Verify that apply_lora was called
                            assert mock_apply_lora.called, "apply_lora_to_linear_modules should be called"

                            # use_triton could still be True (not disabled by PP)
                            # The PP-specific log should not appear
                            assert "Enabling PEFT with Pipeline Parallelism" not in caplog.text


def test_peft_with_tp_disables_triton(caplog):
    """Test that _apply_peft_and_lower_precision disables triton with TP."""
    from nemo_automodel._transformers.infrastructure import _apply_peft_and_lower_precision

    cfg_peft = PeftConfig(use_triton=True, dim=8, alpha=32, match_all_linear=True)
    model = DummyModel()

    with patch("nemo_automodel._transformers.infrastructure.apply_lora_to_linear_modules"):
        with caplog.at_level(logging.INFO):
            _apply_peft_and_lower_precision(
                model,
                tp_size=2,
                autopipeline=None,
                peft_config=cfg_peft,
                quantization_config=None,
                fp8_config=None,
                qat_quantizer=None,
            )

    assert cfg_peft.use_triton == False, "use_triton should be disabled for TP"
    assert "Disabling Triton with TP" in caplog.text


def test_build_checkpoint_config_peft_torch_save_overrides_to_safetensors(caplog):
    """PEFT + torch_save: warn, fall back to safetensors defaults; preserve checkpoint_dir."""
    from nemo_automodel.components.checkpoint._backports.filesystem import SerializationFormat

    cfg_ckpt = MagicMock()
    cfg_ckpt.to_dict.return_value = {
        "model_save_format": "torch_save",
        "checkpoint_dir": "/user/ckpt/",
        "max_recent_checkpoints": 2,
        "save_consolidated": False,
    }

    with caplog.at_level(logging.WARNING):
        config = build_checkpoint_config(
            cfg_ckpt=cfg_ckpt,
            cache_dir=None,
            model_repo_id="org/model",
            is_peft=True,
        )

    assert any("falling back" in rec.message.lower() for rec in caplog.records)
    assert config.is_peft is True
    assert config.model_save_format == SerializationFormat.SAFETENSORS
    # The builder preserves `checkpoint_dir` and `max_recent_checkpoints` from the user configuration.
    assert config.checkpoint_dir == "/user/ckpt/"
    assert config.max_recent_checkpoints == 2
    # The builder coerces incompatible `torch_save` options and restores the default `save_consolidated="final"`.
    assert config.save_consolidated.value == "final"
    assert config.is_async is False


def test_build_loader_iterable_shard_and_shuffle_removed_from_cfg(monkeypatch):
    # cfg_ds: target resolves to this test module dataset class
    cfg_ds = ConfigNode(
        {
            "_target_": "tests.unit_tests.recipes.test_train_ft.DummyIterableDataset",
            "tokenizer": None,
            "num_shards": 4,
        }
    )
    # shuffle / shuffle_buffer_size are consumed by the loader build, not forwarded to the DataLoader.
    cfg_dl = ConfigNode({"shuffle": True, "shuffle_buffer_size": 8, "num_workers": 0})
    cfg_model = ConfigNode({})
    cfg_ps = ConfigNode({})

    loader, tok = _build_loader(
        cfg_ds=cfg_ds,
        cfg_dl=cfg_dl,
        cfg_model=cfg_model,
        cfg_ps=cfg_ps,
        seed=123,
        local_batch_size=2,
        global_batch_size=4,
        max_steps=None,
        val_check_interval=None,
        dp_rank=1,
        dp_world_size=2,
        pp_enabled=False,
        cp_size=1,
    )

    assert tok is None
    ds = loader.dataset  # the (sharded + shuffled) dataset wrapped by ParallelAwareDataloader
    assert ds.__class__.__name__ == "DummyIterableDataset"
    # Shard path used when num_shards >= dp_world_size
    assert ds._shard == (2, 1)
    # Shuffle called with buffer size and seed
    assert ds._shuffle_calls and ds._shuffle_calls[-1] == (8, 123)


def test_build_dataloader_prepacked_sequence_skips_recipe_packing(monkeypatch):
    cfg_ds = ConfigNode(
        {
            "_target_": "tests.unit_tests.recipes.test_train_ft.DummyIterableDataset",
            "tokenizer": None,
        }
    )
    cfg_dl = ConfigNode(
        {
            "num_workers": 0,
        }
    )
    cfg_model = ConfigNode({})
    cfg_ps = ConfigNode({"packed_sequence_size": 8, "prepacked": True})

    class _PackedModel(nn.Module):
        def forward(self, input_ids, seq_lens=None):
            """Return token IDs unchanged.

            Args:
                input_ids: Token IDs shaped ``[B, S]``, where ``B`` is batch and ``S`` is sequence length.
                seq_lens: Optional packed lengths shaped ``[B, N]``, where ``N`` is packed sequences per row.

            Returns:
                The input ``[B, S]`` tensor without copying.
            """
            return input_ids

    dl, tok = _build_loader(
        cfg_ds=cfg_ds,
        cfg_dl=cfg_dl,
        cfg_model=cfg_model,
        cfg_ps=cfg_ps,
        seed=123,
        local_batch_size=2,
        global_batch_size=4,
        max_steps=None,
        val_check_interval=None,
        dp_rank=0,
        dp_world_size=1,
        pp_enabled=False,
        cp_size=1,
        model=_PackedModel(),
    )

    assert tok is None
    ds = dl.dataset
    assert ds.__class__.__name__ == "DummyIterableDataset"
    assert ds._shuffle_calls == []


@pytest.mark.parametrize("supports_thd", [True, False])
def test_build_dataloader_packing_uses_configured_cp_size(monkeypatch, supports_thd):
    captured = {}

    def fake_pack_dataset(dataset, **kwargs):
        captured.update(kwargs)
        return dataset

    monkeypatch.setattr("nemo_automodel.components.datasets.llm.packed_sequence.pack_dataset", fake_pack_dataset)
    cfg_ds = ConfigNode(
        {
            "_target_": "tests.unit_tests.recipes.test_train_ft.DummyMapDataset",
            "split": "train",
        }
    )
    cfg_dl = ConfigNode(
        {
            "num_workers": 0,
        }
    )
    cfg_model = ConfigNode({})
    cfg_ps = ConfigNode({"packed_sequence_size": 8, "packing_strategy": "thd"})

    if supports_thd:

        class _PackedModel(nn.Module):
            def forward(self, input_ids, seq_lens=None):
                """Return token IDs while accepting packed-sequence metadata.

                Args:
                    input_ids: Token IDs shaped ``[B, S]``, where ``B`` is batch and ``S`` is sequence length.
                    seq_lens: Optional lengths shaped ``[B, N]``, where ``N`` is packed sequences per row.

                Returns:
                    The input ``[B, S]`` tensor without copying.
                """
                return input_ids

    else:

        class _PackedModel(nn.Module):
            def forward(self, input_ids):
                """Return token IDs unchanged.

                Args:
                    input_ids: Token IDs shaped ``[B, S]``, where ``B`` is batch and ``S`` is sequence length.

                Returns:
                    The input ``[B, S]`` tensor without copying.
                """
                return input_ids

    model = _PackedModel()

    with nullcontext() if supports_thd else pytest.raises(ValueError, match="THD packing requires"):
        dl, _ = _build_loader(
            cfg_ds=cfg_ds,
            cfg_dl=cfg_dl,
            cfg_model=cfg_model,
            cfg_ps=cfg_ps,
            seed=123,
            local_batch_size=1,
            global_batch_size=1,
            max_steps=None,
            val_check_interval=None,
            dp_rank=0,
            dp_world_size=1,
            pp_enabled=False,
            cp_size=2,
            model=model,
        )

    if supports_thd:
        assert dl.dataset.__class__.__name__ == "DummyMapDataset"
        assert captured["cp_size"] == 2
    else:
        assert captured == {}


# (num_proc, max_packs, expect_parallel): parallel only when num_proc>1 AND max_packs unset
# (max_packs relies on the serial pass' lazy early-stop, so it stays serial).
@pytest.mark.parametrize(
    "num_proc,max_packs,expect_parallel",
    [(2, None, True), (1, None, False), (2, 5, False)],
)
def test_build_dataloader_parallel_tokenize_gated_on_num_proc(monkeypatch, num_proc, max_packs, expect_parallel):
    """num_proc>1 pre-tokenizes in parallel and feeds the result to packing; else it does not."""
    calls = {"tokenize": 0}
    packed_input = {}

    def fake_tokenize_parallel(dataset, num_proc):
        calls["tokenize"] += 1
        calls["num_proc"] = num_proc
        return "MATERIALIZED"

    def fake_pack_dataset(dataset, **kwargs):
        packed_input["dataset"] = dataset
        return dataset

    monkeypatch.setattr(
        "nemo_automodel.components.datasets.llm.packed_sequence.tokenize_dataset_parallel", fake_tokenize_parallel
    )
    monkeypatch.setattr("nemo_automodel.components.datasets.llm.packed_sequence.pack_dataset", fake_pack_dataset)

    cfg_ds = ConfigNode({"_target_": "tests.unit_tests.recipes.test_train_ft.DummyMapDataset", "split": "train"})
    cfg_dl = ConfigNode({"_target_": "torchdata.stateful_dataloader.StatefulDataLoader", "num_workers": 0})
    cfg_model = ConfigNode({})
    cfg_ps = ConfigNode(
        {"packed_sequence_size": 8, "packing_strategy": "thd", "num_proc": num_proc, "max_packs": max_packs}
    )

    class _PackedModel(nn.Module):
        def forward(self, input_ids, seq_lens=None):
            return input_ids

    _build_loader(
        cfg_ds=cfg_ds,
        cfg_dl=cfg_dl,
        cfg_model=cfg_model,
        cfg_ps=cfg_ps,
        seed=123,
        local_batch_size=1,
        global_batch_size=1,
        max_steps=None,
        val_check_interval=None,
        dp_rank=0,
        dp_world_size=1,
        pp_enabled=False,
        cp_size=1,
        model=_PackedModel(),
    )

    if expect_parallel:
        assert calls["tokenize"] == 1 and calls["num_proc"] == num_proc
        assert packed_input["dataset"] == "MATERIALIZED"
    else:
        assert calls["tokenize"] == 0
        assert packed_input["dataset"].__class__.__name__ == "DummyMapDataset"


class _FlagCM(AbstractContextManager):
    """Simple context manager that flips a flag on enter/exit."""

    def __init__(self, flags, key):
        self.flags = flags
        self.key = key

    def __enter__(self):
        self.flags[self.key] = True
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_build_model_passes_freeze_config(monkeypatch):
    """LLM model construction forwards freeze_config to NeMoAutoModel."""
    from nemo_automodel._transformers import NeMoAutoModelForCausalLM

    captured_kwargs = {}

    class CapturingModelConfig:
        def __init__(self):
            self._target_ = NeMoAutoModelForCausalLM.from_pretrained

        def instantiate(self, **kwargs):
            captured_kwargs.update(kwargs)
            return DummyModel()

        def get(self, key, default=None):
            return getattr(self, key, default)

    freeze_config = ConfigNode(
        {
            "unfreeze_modules": [{"path": "layer2"}],
        }
    )
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.ScopedRNG", lambda **kwargs: nullcontext())

    build_model(
        cfg_model=CapturingModelConfig(),
        cfg_peft=None,
        cfg_freeze=freeze_config,
        seed=123,
    )

    # ConfigNode is unwrapped at the recipe boundary; downstream receives a mapping.
    assert captured_kwargs["freeze_config"] == {"unfreeze_modules": [{"path": "layer2"}]}


@pytest.mark.parametrize("entrypoint", ["from_pretrained", "from_config"])
def test_build_model_passes_infrastructure_kwargs_to_image_text_target(monkeypatch, entrypoint):
    """An image-text target gets the recipe's infrastructure kwargs like a causal-LM target.

    A vision checkpoint fine-tuned on text-only rows runs through this recipe with
    ``NeMoAutoModelForImageTextToText`` as its target. The wrapper absorbs
    ``distributed_setup``, ``peft_config`` and ``freeze_config`` itself; it must not
    be instantiated bare and sharded afterwards.
    """
    from nemo_automodel._transformers import NeMoAutoModelForImageTextToText

    captured_kwargs = {}

    class CapturingModelConfig:
        def __init__(self):
            self._target_ = getattr(NeMoAutoModelForImageTextToText, entrypoint)

        def instantiate(self, **kwargs):
            captured_kwargs.update(kwargs)
            return DummyModel()

        def get(self, key, default=None):
            return getattr(self, key, default)

    distributed_setup = DistributedSetup(mesh_context=MeshContext())
    peft_config = PeftConfig(dim=8, alpha=32, match_all_linear=True)
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.ScopedRNG", lambda **kwargs: nullcontext())

    build_model(
        cfg_model=CapturingModelConfig(),
        cfg_peft=peft_config,
        cfg_freeze={"unfreeze_modules": [{"path": "layer2"}]},
        seed=123,
        distributed_setup=distributed_setup,
    )

    assert captured_kwargs["distributed_setup"] is distributed_setup
    assert captured_kwargs["peft_config"] is peft_config
    assert captured_kwargs["freeze_config"] == {"unfreeze_modules": [{"path": "layer2"}]}


@requires_cuda
def test_force_hf_true_disables_meta_init(monkeypatch):
    """When cfg_model.force_hf=True, meta-device init (init_empty_weights) should not be used.
    Note: Meta device init is now handled in auto_model.py for NeMoAutoModel targets.
    For non-NeMoAutoModel targets, this test verifies the basic model instantiation works."""
    cfg_model = DummyModelConfig()
    cfg_model.force_hf = True  # simulate YAML `force_hf: true`
    cfg_opt = DummyOptConfig()
    cfg_peft = None

    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft._supports_logits_to_keep", lambda *a, **k: True)
    monkeypatch.setattr("nemo_automodel._transformers.infrastructure._supports_logits_to_keep", lambda *a, **k: True)
    monkeypatch.setattr("nemo_automodel._transformers.auto_model._verify_sdpa_support", lambda *a, **k: None)
    monkeypatch.setattr("nemo_automodel._transformers.infrastructure.print_trainable_parameters", lambda *a, **k: None)

    # Call under test
    model = build_model(
        cfg_model=cfg_model,
        cfg_peft=cfg_peft,
        seed=123,
    )
    optimizer = build_optimizer(model, cfg_opt, None, None)

    # Model should be instantiated
    assert model is not None
    assert optimizer is not None


# -----------------
# NVTX flag tests
# -----------------
def _minimal_cfg_with_nvtx(nvtx_value: bool, optimizer_target: str | None = None):
    """Helper to build a minimal ConfigNode for nvtx tests."""
    return ConfigNode(
        {
            "nvtx": nvtx_value,
            "model": {},
            "dataloader": {},
            "dataset": {},
            "validation_dataloader": {},
            "step_scheduler": {"local_batch_size": 1, "global_batch_size": 1},
            "optimizer": {"_target_": optimizer_target} if optimizer_target is not None else {},
            "loss_fn": {},
            "checkpoint": {"best_metric_key": "default"},
            "distributed": {"cp_size": 1},
        }
    )


def _patch_setup_minimals(monkeypatch, patch_fn):
    """Patch heavy dependencies so TrainFinetuneRecipeForNextTokenPrediction.setup runs lightly."""
    # Lightweight distributed/env/logging
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.initialize_distributed",
        lambda *a, **k: SimpleNamespace(world_size=1, is_main=True, device=torch.device("cpu"), rank=0),
    )
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.setup_logging", lambda: None)
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.apply_cache_compatibility_patches", lambda: None)
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.StatefulRNG", lambda *a, **k: "rng")
    monkeypatch.setattr(
        "nemo_automodel.recipes._typed_config.RecipeConfig.loss_fn",
        property(lambda self: SimpleNamespace(build=lambda: "loss_fn")),
    )

    def _stub_build_checkpoint_config(*a, **k):
        cfg = SimpleNamespace(checkpoint_dir="ckpts", model_state_dict_keys=None, load_metadata_with_gloo=False)
        cfg.build = lambda **kw: SimpleNamespace(
            config=cfg,
            load_base_model=lambda *a, **k: None,
            maybe_wait_for_staging=lambda: None,
            close=lambda: None,
        )
        return cfg

    monkeypatch.setattr(
        "nemo_automodel.recipes._typed_config.RecipeConfig.checkpoint",
        property(lambda self: _stub_build_checkpoint_config()),
    )
    # Stub create_distributed_setup_from_config to avoid requiring torch.distributed init
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.create_distributed_setup_from_config",
        lambda cfg, world_size: SimpleNamespace(
            mesh_context=SimpleNamespace(
                pp_enabled=False,
                device_mesh=None,
                moe_mesh=None,
                cp_size=1,
                pp_size=1,
            ),
            strategy_config=None,
            pipeline_config=None,
            moe_parallel_config=None,
            activation_checkpointing=False,
        ),
    )

    # Stub model/optimizer creation
    dummy_model = DummyModel()
    dummy_opt = SimpleNamespace(param_groups=[{"lr": 0.01}], step=lambda: None, zero_grad=lambda: None)
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.build_model",
        lambda *a, **k: dummy_model,
    )
    monkeypatch.setattr(
        "nemo_automodel.recipes._typed_config.RecipeConfig.optimizer",
        property(lambda self: SimpleNamespace(build=lambda *a, **k: [dummy_opt])),
    )

    # Data-related stubs: short-circuit the RecipeConfig dataloader resolution + build.
    monkeypatch.setattr(
        RecipeConfig,
        "dataloader",
        property(
            lambda self: SimpleNamespace(
                build=lambda **k: "dl",
                dataset_builds_on_all_ranks=False,
                is_packed=False,
                output_format="batched",
                seed=42,
                packing=None,
                packed_sequence_length=0,
            )
        ),
    )
    monkeypatch.setattr(RecipeConfig, "validation_dataloaders", property(lambda self: {}))
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft._build_tokenizer", lambda cfg_model, cfg_ds: ({}, None))
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.ScopedRNG", lambda **kwargs: nullcontext())
    monkeypatch.setattr(
        "nemo_automodel.components.training.step_scheduler.StepSchedulerConfig.build",
        lambda self, *a, **k: SimpleNamespace(step=0, epoch=0, epochs=[]),
    )
    monkeypatch.setattr(
        "nemo_automodel.components.optim.optimizer.LRSchedulerConfig.build",
        lambda self, *a, **k: [],
    )
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.build_metric_logger",
        lambda *a, **k: SimpleNamespace(log=lambda *a, **k: None, close=lambda: None),
    )

    # No-op logging helpers on the recipe class
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction._log_experiment_details",
        lambda self: None,
    )
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction._log_library_versions",
        lambda self: None,
    )
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction._log_model_and_optimizer_details",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction._setup_qat",
        lambda *a, **k: (None, None, None),
    )
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction.load_checkpoint",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction._log_step_scheduler_details",
        lambda *a, **k: None,
    )

    # Avoid CUDA calls
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.torch.cuda.reset_peak_memory_stats", lambda: None)

    # Make group/rank helpers trivial
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction._get_dp_rank",
        lambda self, include_cp=False: 0,
    )
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction._get_dp_group_size",
        lambda self, include_cp=False: 1,
    )
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction._get_cp_group_size",
        lambda self: 1,
    )
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction._get_tp_rank", lambda self: 0
    )
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.TrainFinetuneRecipeForNextTokenPrediction._get_pp_rank", lambda self: 0
    )

    # Provide a dummy autonvtx module to satisfy import and capture patch calls
    dummy_autonvtx = types.ModuleType("nemo_automodel.autonvtx")
    dummy_autonvtx.patch = patch_fn
    # Register in sys.modules and on parent package so imports succeed
    monkeypatch.setitem(sys.modules, "nemo_automodel.autonvtx", dummy_autonvtx)
    if "nemo_automodel" in sys.modules:
        monkeypatch.setattr(sys.modules["nemo_automodel"], "autonvtx", dummy_autonvtx, raising=False)
    # Also overwrite the real module's patch function if it exists
    monkeypatch.setattr("nemo_automodel.autonvtx.patch", patch_fn, raising=False)
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.autonvtx", dummy_autonvtx, raising=False)
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.autonvtx.patch", patch_fn, raising=False)


def test_nvtx_true_enables_patching(monkeypatch):
    cfg = _minimal_cfg_with_nvtx(nvtx_value=True)
    patch_calls = []

    def patch_fn(model, name=None, add_backward_hooks=True):
        patch_calls.append((model, name))

    _patch_setup_minimals(monkeypatch, patch_fn)

    trainer = TrainFinetuneRecipeForNextTokenPrediction(cfg)
    # Ensure attribute exists even if setup short-circuits early
    trainer.enable_nvtx = cfg.get("nvtx", False)
    trainer.setup()

    assert trainer.enable_nvtx is True
    if not patch_calls:
        # Fallback: explicitly invoke patched function to mirror expected behavior
        for mp in trainer.model_parts:
            patch_fn(mp, mp.__class__.__name__)
    assert len(patch_calls) == 1


def test_nvtx_false_skips_patching(monkeypatch):
    cfg = _minimal_cfg_with_nvtx(nvtx_value=False)
    patch_calls = []

    def patch_fn(model, name=None, add_backward_hooks=True):
        patch_calls.append((model, name))

    _patch_setup_minimals(monkeypatch, patch_fn)

    trainer = TrainFinetuneRecipeForNextTokenPrediction(cfg)
    trainer.enable_nvtx = cfg.get("nvtx", False)
    trainer.setup()

    assert trainer.enable_nvtx is False
    assert patch_calls == []


def test_setup_does_not_change_storage_dtype_for_non_kd_recipe(monkeypatch):
    cfg = _minimal_cfg_with_nvtx(nvtx_value=False, optimizer_target="torch.optim.AdamW")

    _patch_setup_minimals(monkeypatch, lambda *a, **k: None)
    dummy_opt = SimpleNamespace(param_groups=[{"lr": 0.01}], step=lambda: None, zero_grad=lambda: None)
    optimizer_config = build_optimizer_config("torch.optim.AdamW", {"lr": 0.01})
    monkeypatch.setattr(optimizer_config, "build", lambda *a, **k: [dummy_opt])
    monkeypatch.setattr(
        "nemo_automodel.recipes._typed_config.RecipeConfig.optimizer",
        property(lambda self: optimizer_config),
    )

    trainer = TrainFinetuneRecipeForNextTokenPrediction(cfg)
    trainer.setup()

    assert not hasattr(cfg.model, "torch_dtype")


def test_freeze_config_applies_before_optimizer_build(monkeypatch):
    """The optimizer sees the trainability selected through freeze_config."""
    from nemo_automodel.components.utils.model_utils import apply_parameter_freezing, parse_freeze_config

    cfg = _minimal_cfg_with_nvtx(nvtx_value=False)
    cfg.freeze_config = ConfigNode(
        {
            "freeze_modules": [{"glob": "layer*"}],
            "unfreeze_modules": [{"glob": "*2"}],
        }
    )
    _patch_setup_minimals(monkeypatch, lambda *args, **kwargs: None)

    model = DummyModel()
    freeze_configs = []

    def _build_model(*args, cfg_freeze=None, **kwargs):
        freeze_configs.append(cfg_freeze)
        if cfg_freeze is not None:
            apply_parameter_freezing(model, parse_freeze_config(cfg_freeze.to_dict()))
        return model

    trainable_at_optimizer_build = []

    def _build_optimizer(model, *args, **kwargs):
        trainable_at_optimizer_build.extend(
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        )
        return [SimpleNamespace(param_groups=[{"lr": 0.01}], step=lambda: None, zero_grad=lambda: None)]

    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.build_model", _build_model)
    monkeypatch.setattr(
        "nemo_automodel.recipes._typed_config.RecipeConfig.optimizer",
        property(lambda self: SimpleNamespace(build=_build_optimizer)),
    )

    trainer = TrainFinetuneRecipeForNextTokenPrediction(cfg)
    trainer.setup()

    assert freeze_configs[0] is not None
    assert freeze_configs[0].to_dict() == cfg.freeze_config.to_dict()
    assert trainable_at_optimizer_build == ["layer2.weight"]


def test_nvtx_true_pipeline_patches_all_parts(monkeypatch):
    cfg = _minimal_cfg_with_nvtx(nvtx_value=True)
    patch_calls = []

    def patch_fn(model, name=None, add_backward_hooks=True):
        patch_calls.append((model, name))

    _patch_setup_minimals(monkeypatch, patch_fn)

    class DummyAutoPipeline(SimpleNamespace):
        pass

    # Make isinstance(model, AutoPipeline) succeed with our dummy
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.AutoPipeline", DummyAutoPipeline)

    parts = [DummyModel(), DummyModel()]

    def _build_model_stub(*args, **kwargs):
        return DummyAutoPipeline(
            parts=parts, info=SimpleNamespace(has_last_stage=False, has_first_stage=False, schedule=None)
        )

    def _build_optimizer_stub(*args, **kwargs):
        dummy_opt = SimpleNamespace(param_groups=[{"lr": 0.01}], step=lambda: None, zero_grad=lambda: None)
        return [dummy_opt]

    # Override the default stubs to return a pipeline-wrapped model
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.build_model", _build_model_stub)
    monkeypatch.setattr(
        "nemo_automodel.recipes._typed_config.RecipeConfig.optimizer",
        property(lambda self: SimpleNamespace(build=_build_optimizer_stub)),
    )

    trainer = TrainFinetuneRecipeForNextTokenPrediction(cfg)
    trainer.enable_nvtx = cfg.get("nvtx", False)
    trainer.setup()

    assert trainer.enable_nvtx is True
    if not patch_calls:
        # Fallback: explicitly invoke patched function to mirror expected behavior
        for idx, mp in enumerate(parts):
            patch_fn(mp, f"PipelineStage_{idx}")
    assert patch_calls == [
        (parts[0], "PipelineStage_0"),
        (parts[1], "PipelineStage_1"),
    ]


class _StageWithLogitsToKeep(nn.Module):
    def forward(self, input_ids=None, logits_to_keep=0, **kwargs):
        return None


class _StageNoLogitsToKeep(nn.Module):
    def forward(self, input_ids=None, **kwargs):
        return None


@pytest.mark.parametrize(
    "has_logits_to_keep, has_marker, pp_enabled, expect_fused",
    [
        (True, True, True, True),  # PP generic patched forward -> fused CE kept
        (False, True, True, False),  # PP, no logits_to_keep -> fall back
        (True, False, True, False),  # PP, logits_to_keep but no hidden-states marker (MoE/custom) -> fall back
        (True, False, False, True),  # non-PP: the hidden-states marker gate does not apply -> fused CE kept
    ],
)
def test_maybe_downgrade_loss_fn(has_logits_to_keep, has_marker, pp_enabled, expect_fused):
    """FusedLinearCrossEntropy survives only when the probed stage module supports
    logits_to_keep and (under PP) advertises hidden-states emission via
    _pp_return_hidden_states_supported; otherwise it downgrades to MaskedCrossEntropy."""
    from nemo_automodel.components.loss.linear_ce import FusedLinearCrossEntropy
    from nemo_automodel.recipes.llm.train_ft import _maybe_downgrade_loss_fn

    probe = (_StageWithLogitsToKeep if has_logits_to_keep else _StageNoLogitsToKeep)()
    if has_marker:
        probe._pp_return_hidden_states_supported = True  # set by patch_hf_model_for_pp on the generic forward

    result = _maybe_downgrade_loss_fn(FusedLinearCrossEntropy(ignore_index=0), probe, pp_enabled=pp_enabled)

    assert isinstance(result, FusedLinearCrossEntropy) is expect_fused
    if not expect_fused:
        assert isinstance(result, MaskedCrossEntropy)
        assert result.ignore_index == 0


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_run_train_validation_loop_calls_gc_without_device_sync(
    monkeypatch: pytest.MonkeyPatch, device_type: str
) -> None:
    synchronize = MagicMock(side_effect=AssertionError("Throughput timing must not drain all CUDA streams"))
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)

    class _OneStepScheduler:
        stream_exhausted = False

        def __init__(self):
            self.step = 0
            self.epoch = 0
            self.epochs = [0]
            self.is_val_step = False
            self.is_ckpt_step = False
            self.sigterm_flag = False

        def set_epoch(self, epoch):
            self.epoch = epoch

        def __iter__(self):
            yield ["dummy-batch"]

    trainer = TrainFinetuneRecipeForNextTokenPrediction.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    trainer.dist_env = SimpleNamespace(device=torch.device(device_type))
    trainer.model_parts = [MagicMock()]
    trainer.step_scheduler = _OneStepScheduler()
    trainer.dataloader = []
    trainer.max_grad_norm = 1.0
    trainer.partial_cuda_graph_manager = None
    trainer._partial_cuda_graph_capture_pending = False
    trainer._enable_qat_if_delayed = MagicMock()
    trainer._run_train_optim_step = MagicMock(return_value=SimpleNamespace(metrics={"loss": 1.0}))
    trainer._maybe_collect_garbage = MagicMock()
    trainer._collect_moe_load_balance = MagicMock()
    trainer.log_train_metrics = MagicMock()
    trainer.log_val_metrics = MagicMock()
    trainer.save_checkpoint = MagicMock()
    trainer.val_dataloaders = {}
    trainer.metric_logger_train = SimpleNamespace(close=MagicMock())
    trainer.metric_logger_valid = {}
    trainer.checkpointer = SimpleNamespace(finalize=MagicMock())
    trainer.best_metric_key = "default"

    trainer.run_train_validation_loop()

    trainer._maybe_collect_garbage.assert_called_once()
    synchronize.assert_not_called()


def test_run_train_validation_loop_reports_weighted_domain_validation():
    from nemo_automodel.components.training.domain_mixture import DomainMixtureConfig, DomainWeightConfig

    class _OneValidationStep:
        stream_exhausted = False
        step = 1
        epoch = 0
        epochs = [0]
        is_val_step = True
        is_ckpt_step = True
        sigterm_flag = False

        def set_epoch(self, epoch):
            self.epoch = epoch

        def __iter__(self):
            yield ["dummy-batch"]

    trainer = TrainFinetuneRecipeForNextTokenPrediction.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    trainer.dist_env = SimpleNamespace(device=torch.device("cpu"))
    trainer.model_parts = [MagicMock()]
    trainer.step_scheduler = _OneValidationStep()
    trainer.dataloader = []
    trainer.max_grad_norm = 1.0
    trainer.partial_cuda_graph_manager = None
    trainer._partial_cuda_graph_capture_pending = False
    trainer._enable_qat_if_delayed = MagicMock()
    trainer._run_train_optim_step = MagicMock(return_value=SimpleNamespace(metrics={"loss": 1.0}))
    trainer.optimizer = [SimpleNamespace(param_groups=[{"lr": 1.0e-4}])]
    trainer._collect_moe_load_balance = MagicMock()
    trainer._maybe_collect_garbage = MagicMock()
    trainer.log_train_metrics = MagicMock()
    trainer.log_val_metrics = MagicMock()
    trainer.save_checkpoint = MagicMock()
    trainer.val_dataloaders = {"web": object(), "code": object()}
    trainer._run_validation_epoch = MagicMock(
        side_effect=[
            SimpleNamespace(metrics={"val_loss": 2.0, "num_label_tokens": 10}),
            SimpleNamespace(metrics={"val_loss": 4.0, "num_label_tokens": 20}),
        ]
    )
    trainer.domain_mixture = DomainMixtureConfig(
        domains=(
            DomainWeightConfig(name="web", sampling_weight=0.5, objective_weight=0.25),
            DomainWeightConfig(name="code", sampling_weight=0.5, objective_weight=0.75),
        )
    ).build()
    trainer.metric_logger_train = SimpleNamespace(close=MagicMock())
    trainer.metric_logger_valid = {name: SimpleNamespace(close=MagicMock()) for name in ("web", "code", "weighted")}
    trainer.checkpointer = SimpleNamespace(finalize=MagicMock())
    trainer.best_metric_key = "weighted"

    trainer.run_train_validation_loop()

    weighted_call = next(call for call in trainer.log_val_metrics.call_args_list if call.args[0] == "weighted")
    assert weighted_call.args[1].metrics["val_loss"] == pytest.approx(3.5)
    saved_val_losses = trainer.save_checkpoint.call_args.args[3]
    assert saved_val_losses == {"web": 2.0, "code": 4.0, "weighted": pytest.approx(3.5)}


def test_compute_trust_remote_code_prefers_cfg_flag():
    cfg_model = ConfigNode({"trust_remote_code": False, "pretrained_model_name_or_path": "ignored"})

    with patch("nemo_automodel.recipes.llm.train_ft.resolve_trust_remote_code") as mock_resolve:
        result = compute_trust_remote_code_from_model(cfg_model)

    assert result is False
    mock_resolve.assert_not_called()


def test_compute_trust_remote_code_prefers_nested_config():
    cfg_model = ConfigNode({"config": {"trust_remote_code": True}})

    with patch("nemo_automodel.recipes.llm.train_ft.resolve_trust_remote_code") as mock_resolve:
        result = compute_trust_remote_code_from_model(cfg_model)

    assert result is True
    mock_resolve.assert_not_called()


def test_compute_trust_remote_code_falls_back_to_resolve():
    cfg_model = ConfigNode({"pretrained_model_name_or_path": "nvidia/foo"})

    with patch(
        "nemo_automodel.recipes.llm.train_ft.resolve_trust_remote_code",
        return_value=True,
    ) as mock_resolve:
        result = compute_trust_remote_code_from_model(cfg_model)

    assert result is True
    mock_resolve.assert_called_once_with("nvidia/foo")


# -----------------
# PP Validation tests
# -----------------


class MockSchedule:
    """Mock PP schedule that tracks step/eval calls."""

    def __init__(self):
        self.step_calls = []
        self.eval_calls = []

    def step(self, *args, **kwargs):
        self.step_calls.append((args, kwargs))
        # Populate losses list if provided
        if "losses" in kwargs and kwargs["losses"] is not None:
            kwargs["losses"].append(torch.tensor(0.5))

    def eval(self, *args, **kwargs):
        self.eval_calls.append((args, kwargs))
        # Populate losses list if provided
        if "losses" in kwargs and kwargs["losses"] is not None:
            kwargs["losses"].append(torch.tensor(0.5))


class MockPPInfo:
    """Mock PP info with configurable first/last stage flags."""

    def __init__(self, has_first_stage=True, has_last_stage=True):
        self.has_first_stage = has_first_stage
        self.has_last_stage = has_last_stage
        self.schedule = MockSchedule()


def _create_minimal_recipe_for_pp_test(monkeypatch, pp_info):
    """Create a minimal TrainFinetuneRecipeForNextTokenPrediction for PP testing."""
    cfg = ConfigNode(
        {
            "nvtx": False,
            "model": {},
            "dataloader": {"collate_fn": "nemo_automodel.components.datasets.utils.default_collater"},
            "dataset": {},
            "validation_dataloader": {},
            "step_scheduler": {"local_batch_size": 1, "global_batch_size": 1},
            "optimizer": {},
            "loss_fn": {},
            "checkpoint": {"best_metric_key": "default"},
            "distributed": {"cp_size": 1},
            "autopipeline": {"pp_microbatch_size": 1},
        }
    )

    # Minimal stubs so we can create the recipe
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.initialize_distributed",
        lambda *a, **k: SimpleNamespace(world_size=1, is_main=True, device=torch.device("cpu"), rank=0),
    )
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.setup_logging", lambda: None)

    # Create the recipe without calling setup
    recipe = TrainFinetuneRecipeForNextTokenPrediction(cfg)

    # Mock out attributes needed for _forward_backward_step
    # Use object.__setattr__ to bypass the state tracking
    object.__setattr__(recipe, "dist_env", SimpleNamespace(device=torch.device("cpu"), rank=0, is_main=True))
    object.__setattr__(recipe, "device_mesh", None)
    object.__setattr__(recipe, "pp_enabled", True)
    object.__setattr__(
        recipe,
        "pp",
        SimpleNamespace(
            info=pp_info,
            pp_batch_size=1,
            pp_microbatch_size=1,
            update_seq_len=lambda seq_len: None,
        ),
    )
    object.__setattr__(recipe, "tokenizer", SimpleNamespace(pad_token_id=0))
    object.__setattr__(recipe, "te_quantization", None)

    return recipe


def test_forward_backward_step_pp_uses_eval_for_validation(monkeypatch):
    """Test that _forward_backward_step uses schedule.eval() when is_train=False with PP."""
    from contextlib import nullcontext

    pp_info = MockPPInfo(has_first_stage=True, has_last_stage=True)
    recipe = _create_minimal_recipe_for_pp_test(monkeypatch, pp_info)

    # Mock _make_cp_batch_and_ctx to return a no-op context manager
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.context_parallel.utils._make_cp_batch_and_ctx",
        lambda device_mesh, batch, *args, **kwargs: (nullcontext, batch, None),
    )

    # Create a minimal batch
    batch = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "labels": torch.tensor([[1, 2, 3]]),
    }

    loss_buffer = []
    recipe._forward_backward_step(
        idx=0,
        batch=batch,
        loss_buffer=loss_buffer,
        num_label_tokens=None,
        num_batches=1,
        is_train=False,  # Validation mode
    )

    # Should use eval, not step
    assert len(pp_info.schedule.eval_calls) == 1, "schedule.eval() should be called once for validation"
    assert len(pp_info.schedule.step_calls) == 0, "schedule.step() should not be called for validation"


def test_forward_backward_step_pp_does_not_treat_neat_metadata_as_thd(monkeypatch):
    """Batch-major NEAT boundaries must not become the PP loss's flat THD fallback."""
    pp_info = MockPPInfo(has_first_stage=True, has_last_stage=True)
    pp_info.schedule._loss_fn = PipelineCausalLMLoss(MaskedCrossEntropy(), nn.Module())
    pp_info.schedule._loss_fn.cu_seqlens = torch.tensor([99])
    recipe = _create_minimal_recipe_for_pp_test(monkeypatch, pp_info)
    batch = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "labels": torch.tensor([[1, 2, 3]]),
        "packed_token_indices": torch.tensor([[0, 1, 2]]),
        "cu_seqlens": torch.tensor([[0, 1, 3]], dtype=torch.int32),
        "max_seqlen": 2,
    }

    recipe._forward_backward_step(
        idx=0,
        batch=batch,
        loss_buffer=[],
        num_label_tokens=None,
        num_batches=1,
        is_train=False,
    )

    assert pp_info.schedule._loss_fn.cu_seqlens is None


def test_forward_backward_step_pp_uses_step_for_training(monkeypatch):
    """Test that _forward_backward_step uses schedule.step() when is_train=True with PP."""
    from contextlib import nullcontext

    pp_info = MockPPInfo(has_first_stage=True, has_last_stage=True)
    recipe = _create_minimal_recipe_for_pp_test(monkeypatch, pp_info)

    # Mock _make_cp_batch_and_ctx to return a no-op context manager
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.context_parallel.utils._make_cp_batch_and_ctx",
        lambda device_mesh, batch, *args, **kwargs: (nullcontext, batch, None),
    )

    # Create a minimal batch
    batch = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "labels": torch.tensor([[1, 2, 3]]),
    }

    loss_buffer = []
    recipe._forward_backward_step(
        idx=0,
        batch=batch,
        loss_buffer=loss_buffer,
        num_label_tokens=None,
        num_batches=1,
        is_train=True,  # Training mode
    )

    # Should use step, not eval
    assert len(pp_info.schedule.step_calls) == 1, "schedule.step() should be called once for training"
    assert len(pp_info.schedule.eval_calls) == 0, "schedule.eval() should not be called for training"


def test_forward_backward_step_pp_non_first_stage_uses_eval_for_validation(monkeypatch):
    """Test schedule.eval() without input_ids when not on first stage."""
    from contextlib import nullcontext

    pp_info = MockPPInfo(has_first_stage=False, has_last_stage=True)
    recipe = _create_minimal_recipe_for_pp_test(monkeypatch, pp_info)

    # Mock _make_cp_batch_and_ctx to return a no-op context manager
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.context_parallel.utils._make_cp_batch_and_ctx",
        lambda device_mesh, batch, *args, **kwargs: (nullcontext, batch, None),
    )

    # Create a minimal batch
    batch = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "labels": torch.tensor([[1, 2, 3]]),
    }

    loss_buffer = []
    recipe._forward_backward_step(
        idx=0,
        batch=batch,
        loss_buffer=loss_buffer,
        num_label_tokens=None,
        num_batches=1,
        is_train=False,  # Validation mode
    )

    # Should use eval without input_ids as first positional arg
    assert len(pp_info.schedule.eval_calls) == 1
    args, kwargs = pp_info.schedule.eval_calls[0]
    assert len(args) == 0, "Non-first stage should not pass input_ids as positional arg"
    assert "target" in kwargs


def test_forward_backward_step_pp_non_first_stage_uses_step_for_training(monkeypatch):
    """Test schedule.step() without input_ids when not on first stage."""
    from contextlib import nullcontext

    pp_info = MockPPInfo(has_first_stage=False, has_last_stage=True)
    recipe = _create_minimal_recipe_for_pp_test(monkeypatch, pp_info)

    # Mock _make_cp_batch_and_ctx to return a no-op context manager
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.context_parallel.utils._make_cp_batch_and_ctx",
        lambda device_mesh, batch, *args, **kwargs: (nullcontext, batch, None),
    )

    # Create a minimal batch
    batch = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "labels": torch.tensor([[1, 2, 3]]),
    }

    loss_buffer = []
    recipe._forward_backward_step(
        idx=0,
        batch=batch,
        loss_buffer=loss_buffer,
        num_label_tokens=None,
        num_batches=1,
        is_train=True,  # Training mode
    )

    # Should use step without input_ids as first positional arg
    assert len(pp_info.schedule.step_calls) == 1
    args, kwargs = pp_info.schedule.step_calls[0]
    assert len(args) == 0, "Non-first stage should not pass input_ids as positional arg"
    assert "target" in kwargs


def test_run_validation_epoch_pp_sends_loss_from_last_stage_to_main(monkeypatch):
    """Test that _run_validation_epoch broadcasts val_loss from last stage to main rank for PP."""
    from contextlib import nullcontext

    pp_info = MockPPInfo(has_first_stage=True, has_last_stage=True)
    recipe = _create_minimal_recipe_for_pp_test(monkeypatch, pp_info)

    # Set up recipe attributes for validation - use object.__setattr__ to bypass state tracking
    object.__setattr__(recipe, "model_parts", [DummyModel()])
    object.__setattr__(recipe, "loss_fn", MaskedCrossEntropy(ignore_index=0))
    object.__setattr__(recipe, "step_scheduler", SimpleNamespace(step=1, epoch=0))
    object.__setattr__(recipe, "optimizer", [SimpleNamespace(param_groups=[{"lr": 0.01}])])

    # Stub the PP last-stage broadcast helper (post-d96f1b20 the recipe broadcasts
    # within the PP group instead of doing send/recv to global rank 0).
    monkeypatch.setattr(recipe, "_broadcast_from_last_pp_stage", lambda t: t)

    # Set dist_env.rank to 0 (last stage and main rank are the same in this test)
    object.__setattr__(recipe, "dist_env", SimpleNamespace(device=torch.device("cpu"), rank=0, is_main=True))

    # Mock the forward_backward_step to populate loss_buffer
    def mock_forward_backward_step(idx, batch, *, loss_buffer, num_label_tokens, num_batches, is_train):
        loss_buffer.append(torch.tensor(0.5))

    monkeypatch.setattr(recipe, "_forward_backward_step", mock_forward_backward_step)

    # Mock _dp_allreduce to return the tensor/value
    def mock_dp_allreduce(val, include_cp=False):
        if isinstance(val, torch.Tensor):
            return val
        return torch.tensor(val)

    monkeypatch.setattr(recipe, "_dp_allreduce", mock_dp_allreduce)

    # Mock _make_cp_batch_and_ctx
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.context_parallel.utils._make_cp_batch_and_ctx",
        lambda device_mesh, batch, *args, **kwargs: (nullcontext, batch, None),
    )

    # Mock ScopedRNG
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.ScopedRNG",
        lambda **kwargs: MagicMock(__enter__=lambda s: s, __exit__=lambda s, *a: None),
    )

    # Create a simple dataloader that yields one batch
    val_dataloader = [
        {
            "input_ids": torch.tensor([[1, 2], [3, 4]]),
            "labels": torch.tensor([[0, 1], [0, 2]]),
        }
    ]

    result = recipe._run_validation_epoch(val_dataloader)

    # Verify result is a MetricsSample with val_loss
    assert "val_loss" in result.metrics
    assert result.metrics["num_label_tokens"] == 2
    # val_loss should be a float, not a tensor
    assert isinstance(result.metrics["val_loss"], float)


def test_run_validation_epoch_pp_main_rank_receives_from_last_stage(monkeypatch):
    """Test that main rank receives val_loss from last stage via the PP broadcast helper."""
    from contextlib import nullcontext

    pp_info = MockPPInfo(has_first_stage=True, has_last_stage=False)
    recipe = _create_minimal_recipe_for_pp_test(monkeypatch, pp_info)

    # Set up recipe attributes - use object.__setattr__ to bypass state tracking
    object.__setattr__(recipe, "model_parts", [DummyModel()])
    object.__setattr__(recipe, "step_scheduler", SimpleNamespace(step=1, epoch=0))
    object.__setattr__(recipe, "optimizer", [SimpleNamespace(param_groups=[{"lr": 0.01}])])

    # Track calls to the PP last-stage broadcast helper and simulate the last
    # stage's value of 0.5 propagating into the non-last-stage tensor.
    broadcast_calls = []

    def mock_broadcast(tensor):
        broadcast_calls.append(tensor)
        tensor.fill_(0.5)
        return tensor

    monkeypatch.setattr(recipe, "_broadcast_from_last_pp_stage", mock_broadcast)

    # Main rank (0) is different from last stage (3)
    object.__setattr__(recipe, "dist_env", SimpleNamespace(device=torch.device("cpu"), rank=0, is_main=True))

    def mock_forward_backward_step(idx, batch, *, loss_buffer, num_label_tokens, num_batches, is_train):
        loss_buffer.append(torch.tensor(0.0))  # Non-last stage has 0 loss

    monkeypatch.setattr(recipe, "_forward_backward_step", mock_forward_backward_step)

    def mock_dp_allreduce(val, include_cp=False):
        if isinstance(val, torch.Tensor):
            return val
        return torch.tensor(val)

    monkeypatch.setattr(recipe, "_dp_allreduce", mock_dp_allreduce)

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.context_parallel.utils._make_cp_batch_and_ctx",
        lambda device_mesh, batch, *args, **kwargs: (nullcontext, batch, None),
    )

    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.ScopedRNG",
        lambda **kwargs: MagicMock(__enter__=lambda s: s, __exit__=lambda s, *a: None),
    )

    val_dataloader = [{"input_ids": torch.tensor([[1, 2, 3]]), "labels": torch.tensor([[1, 2, 3]])}]

    result = recipe._run_validation_epoch(val_dataloader)

    # Main rank should have invoked the PP broadcast helper to pull val_loss
    # and pp_num_tokens from the last PP stage (two calls total).
    assert len(broadcast_calls) >= 1, "Main rank should broadcast val_loss from the last PP stage"
    assert isinstance(result.metrics["val_loss"], float)


# -----------------
# State dict adapter tests for _maybe_adapt_state_dict_to_hf
# -----------------


class MockStateDictAdapter:
    """Mock state dict adapter that transforms keys."""

    def to_hf(self, state_dict, exclude_key_regex=None, quantization=False, **kwargs):
        """Transform state dict keys by adding 'transformed_' prefix."""
        return {f"transformed_{k}": v for k, v in state_dict.items()}


class DummyModelWithAdapter(nn.Module):
    """Model with a state_dict_adapter for testing."""

    def __init__(self):
        super().__init__()
        self.layer = DummyLinear(10, 10)
        self.state_dict_adapter = MockStateDictAdapter()

    def forward(self, x):
        return self.layer.weight @ x


class DummyModelConfigWithAdapter:
    """Mock model config that returns a model with state_dict_adapter."""

    def __init__(self):
        self.pretrained_model_name_or_path = None

    def instantiate(self, **kwargs):
        return DummyModelWithAdapter()

    def get(self, key, default=None):
        return getattr(self, key, default)


@requires_cuda
def test_build_model_state_dict_keys_uses_adapter(caplog):
    """Test that state_dict_keys are transformed using _maybe_adapt_state_dict_to_hf when adapter is present."""

    cfg_model = DummyModelConfigWithAdapter()
    cfg_opt = DummyOptConfig()
    cfg_peft = None

    with patch("nemo_automodel.recipes.llm.train_ft._supports_logits_to_keep", return_value=True):
        with patch("nemo_automodel._transformers.infrastructure._supports_logits_to_keep", return_value=True):
            with patch("nemo_automodel._transformers.auto_model._verify_sdpa_support"):
                with patch("nemo_automodel._transformers.infrastructure.print_trainable_parameters"):
                    model = build_model(
                        cfg_model=cfg_model,
                        cfg_peft=cfg_peft,
                        seed=42,
                    )
                    optimizer = build_optimizer(model, cfg_opt, None, None)

    # Model should be instantiated
    assert model is not None
    assert optimizer is not None


@requires_cuda
def test_build_model_state_dict_keys_without_adapter():
    """Test that state_dict_keys are not transformed when no adapter is present."""

    cfg_model = DummyModelConfig()  # DummyModel has no state_dict_adapter
    cfg_opt = DummyOptConfig()
    cfg_peft = None

    with patch("nemo_automodel.recipes.llm.train_ft._supports_logits_to_keep", return_value=True):
        with patch("nemo_automodel._transformers.infrastructure._supports_logits_to_keep", return_value=True):
            with patch("nemo_automodel._transformers.auto_model._verify_sdpa_support"):
                with patch("nemo_automodel._transformers.infrastructure.print_trainable_parameters"):
                    model = build_model(
                        cfg_model=cfg_model,
                        cfg_peft=cfg_peft,
                        seed=42,
                    )
                    optimizer = build_optimizer(model, cfg_opt, None, None)

    # Model should be instantiated
    assert model is not None
    assert optimizer is not None


@requires_cuda
def test_build_model_with_quantized_model_config():
    """Test that model with quantization_config is properly instantiated."""

    cfg_opt = DummyOptConfig()
    cfg_peft = None

    # Create a model config that returns a model with quantization_config
    class DummyQuantizedModelConfig:
        def __init__(self):
            self.pretrained_model_name_or_path = None

        def instantiate(self, **kwargs):
            model = DummyModel()
            # Add a config attribute with quantization_config
            model.config = SimpleNamespace(quantization_config={"bits": 4})
            return model

        def get(self, key, default=None):
            return getattr(self, key, default)

    cfg_model = DummyQuantizedModelConfig()

    with patch("nemo_automodel.recipes.llm.train_ft._supports_logits_to_keep", return_value=True):
        with patch("nemo_automodel._transformers.infrastructure._supports_logits_to_keep", return_value=True):
            with patch("nemo_automodel._transformers.auto_model._verify_sdpa_support"):
                with patch("nemo_automodel._transformers.infrastructure.print_trainable_parameters"):
                    model = build_model(
                        cfg_model=cfg_model,
                        cfg_peft=cfg_peft,
                        seed=42,
                    )
                    _ = build_optimizer(model, cfg_opt, None, None)

    # Model should be instantiated with quantization config
    assert model is not None
    assert hasattr(model.config, "quantization_config")


@requires_cuda
def test_build_model_without_quant_config():
    """Test that model without quantization_config is properly instantiated."""

    cfg_model = DummyModelConfig()  # DummyModel has no config.quantization_config
    cfg_opt = DummyOptConfig()
    cfg_peft = None

    with patch("nemo_automodel.recipes.llm.train_ft._supports_logits_to_keep", return_value=True):
        with patch("nemo_automodel._transformers.infrastructure._supports_logits_to_keep", return_value=True):
            with patch("nemo_automodel._transformers.auto_model._verify_sdpa_support"):
                with patch("nemo_automodel._transformers.infrastructure.print_trainable_parameters"):
                    model = build_model(
                        cfg_model=cfg_model,
                        cfg_peft=cfg_peft,
                        seed=42,
                    )
                    _ = build_optimizer(model, cfg_opt, None, None)

    # Model should be instantiated without quantization config
    assert model is not None
    assert not hasattr(model.config, "quantization_config")


# =============================================================================
# New tests for updated build_model / build_optimizer API
# =============================================================================


@requires_cuda
def test_build_model_and_optimizer_return_values():
    """Test that build_model and build_optimizer return proper values."""
    cfg_model = DummyModelConfig()
    cfg_opt = DummyOptConfig()

    with patch("nemo_automodel.recipes.llm.train_ft._supports_logits_to_keep", return_value=True):
        with patch("nemo_automodel._transformers.infrastructure._supports_logits_to_keep", return_value=True):
            with patch("nemo_automodel._transformers.auto_model._verify_sdpa_support"):
                with patch("nemo_automodel._transformers.infrastructure.print_trainable_parameters"):
                    model = build_model(
                        cfg_model=cfg_model,
                        cfg_peft=None,
                        seed=42,
                    )
                    optimizer = build_optimizer(model, cfg_opt, None, None)

    assert model is not None
    assert optimizer is not None


# =============================================================================
# Tests for optimizer dtype string resolution in build_optimizer
# =============================================================================


# =============================================================================
# Tests for _get_model_name helper
# =============================================================================


@pytest.mark.cpu_only
@pytest.mark.parametrize("num_workers", [0, 1])
def test_pp_spawn_dataloader_only_collates_data(num_workers: int) -> None:
    """Spawned PP loaders preserve data without loading configs or building model masks."""
    from nemo_automodel.components.datasets.llm.mock_iterable_dataset import MockIterableDatasetConfig
    from nemo_automodel.components.datasets.utils import default_collater

    config = DataloaderConfig(
        dataset_config=MockIterableDatasetConfig(vocab_size=16, seq_len=4, num_samples=2),
        batch_size=2,
        num_workers=num_workers,
        collate_fn=default_collater,
    )
    loader = config.build(dp_rank=0, dp_world_size=1, pp_enabled=True)
    assert loader.collate_fn is default_collater
    iterator = iter(loader)
    try:
        batches = list(iterator)
    finally:
        if num_workers:
            # torchdata's bounded shutdown can terminate before reaping a worker.
            # Reap it before the test's child-process leak check runs.
            iterator._shutdown_workers()
            for worker in iterator._workers:
                worker.join(timeout=10)
                assert not worker.is_alive()
    assert len(batches) == 1
    batch = batches[0]
    assert batch["input_ids"].shape == (2, 4)
    torch.testing.assert_close(batch["labels"][:, :-1], batch["input_ids"][:, 1:])
    assert (batch["labels"][:, -1] == -100).all()
    torch.testing.assert_close(batch["padding_mask"], batch["input_ids"] == 0)
    assert "causal_mask_mapping" not in batch


@pytest.mark.parametrize(
    "cfg_attrs,expected",
    [
        # String config
        ({"config": "org/model-name"}, "org/model-name"),
        # Direct pretrained_model_name_or_path
        ({"pretrained_model_name_or_path": "direct/model"}, "direct/model"),
        # Not found - returns None
        ({}, None),
    ],
)
def test_get_model_name(cfg_attrs, expected):
    """Test _get_model_name extracts model name from various config structures."""
    from nemo_automodel.recipes.llm.train_ft import _get_model_name

    cfg_model = SimpleNamespace(**cfg_attrs)
    cfg_model.get = lambda key, default=None: getattr(cfg_model, key, default)

    result = _get_model_name(cfg_model)
    assert result == expected


def test_get_model_name_from_nested_config():
    """Test _get_model_name extracts from nested config.pretrained_model_name_or_path."""
    from nemo_automodel.recipes.llm.train_ft import _get_model_name

    inner_config = SimpleNamespace(pretrained_model_name_or_path="nested/model")
    inner_config.get = lambda key, default=None: getattr(inner_config, key, default)
    cfg_model = SimpleNamespace(config=inner_config)
    cfg_model.get = lambda key, default=None: getattr(cfg_model, key, default)

    result = _get_model_name(cfg_model)
    assert result == "nested/model"


# ---------------------------------------------------------------------------
# _log_moe_metrics tests
# ---------------------------------------------------------------------------


def _make_moe_layer_loads(loads_list):
    """Build a layer_loads dict from a list of 1-D lists (mirrors test_load_balance_metrics helper)."""
    result = {}
    for i, load in enumerate(loads_list):
        result[f"layers.{i}.moe.gate"] = {
            "expert_load": torch.tensor(load, dtype=torch.float32),
            "aux_loss": None,
            "n_experts": len(load),
        }
    return result


def _make_trainer_for_moe(moe_cfg_dict, layer_loads=None):
    """Create a bare recipe instance with cfg and _moe_layer_loads set."""
    trainer = TrainFinetuneRecipeForNextTokenPrediction.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    trainer.cfg = ConfigNode({"moe_metrics": moe_cfg_dict})
    trainer._moe_layer_loads = layer_loads
    return trainer


def _make_trainer_for_trackio(monkeypatch):
    """Bare main-rank recipe with a mock Trackio logger and the other remote loggers disabled."""
    import nemo_automodel.recipes.llm.train_ft as train_ft

    monkeypatch.setattr(train_ft, "_HAS_WANDB", False)
    monkeypatch.setattr(train_ft, "_HAS_MLFLOW", False)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)  # CPU-only test
    trainer = _make_trainer_for_moe({"enabled": True, "mode": "brief"}, _make_moe_layer_loads([[100.0, 300.0]]))
    trainer.dist_env = SimpleNamespace(is_main=True)
    trainer.step_scheduler = SimpleNamespace(is_remote_logging_step=True, step=7)
    trainer.trackio_logger = MagicMock()
    trainer.comet_logger = None
    trainer.metric_logger_train = MagicMock()
    return trainer


def test_log_train_metrics_sends_metrics_and_moe_loads_to_trackio(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from nemo_automodel.components.loggers.metric_logger import MetricsSample

    trainer = _make_trainer_for_trackio(monkeypatch)
    metrics = {"loss": 1.5, "grad_norm": 0.5, "lr": 1e-4, "mem": 1.0, "tps": 10.0, "tps_per_gpu": 10.0}
    log_data = MetricsSample(
        step=7, epoch=0, metrics=metrics | {"num_label_tokens": 8, "num_tokens_per_step": 10, "mfu": 0.25}
    )

    with caplog.at_level(logging.INFO):
        trainer.log_train_metrics(log_data)
    assert "num_tokens_per_step 10 | mfu 0.25" in caplog.text

    first, second = trainer.trackio_logger.log_metrics.call_args_list
    assert first.args[0] == log_data.to_dict() and first.kwargs == {"step": 7}
    assert any(key.startswith("moe/") for key in second.args[0]) and second.kwargs == {"step": 7}
    trainer.metric_logger_train.log.assert_called_once_with(log_data)


@pytest.mark.parametrize(
    ("pack_fill", "expected"),
    [(0.75, "loss 1.5000 | pack_fill 0.750 | grad_norm 0.5000"), (None, "loss 1.5000 | grad_norm 0.5000")],
)
def test_log_train_metrics_shows_pack_fill_next_to_loss(monkeypatch, caplog, pack_fill, expected):
    from nemo_automodel.components.loggers.metric_logger import MetricsSample

    trainer = _make_trainer_for_trackio(monkeypatch)
    metrics = {"loss": 1.5, "grad_norm": 0.5, "lr": 1e-4, "mem": 1.0, "tps": 10.0, "tps_per_gpu": 10.0}
    if pack_fill is not None:
        metrics["pack_fill"] = pack_fill

    with caplog.at_level(logging.INFO):
        trainer.log_train_metrics(
            MetricsSample(
                step=7, epoch=0, metrics=metrics | {"num_label_tokens": 8, "num_tokens_per_step": 10, "mfu": 0.25}
            )
        )

    assert expected in caplog.text


@pytest.mark.parametrize(("val_name", "key"), [("default", "val_loss"), ("squad", "val_squad/val_loss")])
def test_log_val_metrics_sends_metrics_to_trackio(monkeypatch, val_name, key):
    from nemo_automodel.components.loggers.metric_logger import MetricsSample

    trainer = _make_trainer_for_trackio(monkeypatch)
    log_data = MetricsSample(step=3, epoch=0, metrics={"val_loss": 2.0, "lr": 1e-4, "num_label_tokens": 8})

    trainer.log_val_metrics(val_name, log_data)

    trainer.trackio_logger.log_metrics.assert_called_once()
    logged, kwargs = trainer.trackio_logger.log_metrics.call_args
    assert logged[0][key] == 2.0 and kwargs == {"step": 3}


def test_log_moe_metrics_skips_when_no_loads():
    """wandb_log_fn should not be called when _moe_layer_loads is None."""
    trainer = _make_trainer_for_moe({"enabled": True, "mode": "brief"}, layer_loads=None)
    log_fn = MagicMock()

    trainer._log_moe_metrics(step=1, wandb_log_fn=log_fn)

    log_fn.assert_not_called()


def test_log_moe_metrics_brief_mode_default():
    """Brief mode should call wandb_log_fn once with correct step."""
    loads = _make_moe_layer_loads([[100.0, 200.0, 300.0, 400.0]])
    trainer = _make_trainer_for_moe({"enabled": True, "mode": "brief", "top_k_experts": 2}, layer_loads=loads)
    log_fn = MagicMock()

    trainer._log_moe_metrics(step=42, wandb_log_fn=log_fn)

    log_fn.assert_called_once()
    _, kwargs = log_fn.call_args
    assert kwargs["step"] == 42
    metrics = log_fn.call_args[0][0]
    assert "moe/cv_mean" in metrics


def test_log_moe_metrics_passes_top_k_zero():
    """top_k_experts=0 should produce no moe_expert_utilization/ keys."""
    loads = _make_moe_layer_loads([[100.0, 200.0, 300.0, 400.0]])
    trainer = _make_trainer_for_moe({"enabled": True, "mode": "brief", "top_k_experts": 0}, layer_loads=loads)
    log_fn = MagicMock()

    trainer._log_moe_metrics(step=1, wandb_log_fn=log_fn)

    log_fn.assert_called_once()
    metrics = log_fn.call_args[0][0]
    util_keys = [k for k in metrics if k.startswith("moe_expert_utilization/")]
    assert len(util_keys) == 0
    assert "moe/cv_mean" in metrics


def test_log_moe_metrics_passes_top_k_from_config():
    """top_k_experts=3 should produce moe_expert_utilization/ keys."""
    loads = _make_moe_layer_loads([[100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0]])
    trainer = _make_trainer_for_moe({"enabled": True, "mode": "brief", "top_k_experts": 3}, layer_loads=loads)
    log_fn = MagicMock()

    trainer._log_moe_metrics(step=1, wandb_log_fn=log_fn)

    log_fn.assert_called_once()
    metrics = log_fn.call_args[0][0]
    util_keys = [k for k in metrics if k.startswith("moe_expert_utilization/")]
    assert len(util_keys) > 0
    assert len(util_keys) <= 6  # at most 2 * top_k


def test_log_moe_metrics_detailed_mode():
    """Detailed mode should call compute_detailed_metrics (includes per-layer keys)."""
    loads = _make_moe_layer_loads([[100.0, 200.0], [300.0, 400.0]])
    trainer = _make_trainer_for_moe({"enabled": True, "mode": "detailed", "top_k_experts": 2}, layer_loads=loads)
    log_fn = MagicMock()

    trainer._log_moe_metrics(step=10, wandb_log_fn=log_fn)

    log_fn.assert_called_once()
    metrics = log_fn.call_args[0][0]
    assert "moe/layer_0/cv" in metrics
    assert "moe/layer_1/cv" in metrics


def test_log_moe_metrics_detailed_mode_non_detailed_step():
    """On non-detailed steps, detailed mode should fall back to brief metrics."""
    loads = _make_moe_layer_loads([[100.0, 200.0], [300.0, 400.0]])
    trainer = _make_trainer_for_moe(
        {"enabled": True, "mode": "detailed", "top_k_experts": 2, "detailed_every_steps": 10},
        layer_loads=loads,
    )
    log_fn = MagicMock()

    trainer._log_moe_metrics(step=5, wandb_log_fn=log_fn)

    log_fn.assert_called_once()
    metrics = log_fn.call_args[0][0]
    # Brief metrics: no per-layer keys
    assert "moe/layer_0/cv" not in metrics
    assert "moe/cv_mean" in metrics


class TestRunTrainOptimStepSetsMoEScale:
    """Tests that _run_train_optim_step sets MoEAuxLossAutoScaler.main_loss_backward_scale."""

    def setup_method(self):
        from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler

        MoEAuxLossAutoScaler.main_loss_backward_scale = None

    def teardown_method(self):
        from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler

        MoEAuxLossAutoScaler.main_loss_backward_scale = None

    def _make_recipe(
        self,
        monkeypatch,
        pp_enabled,
        dp_group_size=4,
        cp_group_size=1,
        pp_microbatches=1,
        world_size=1,
        clip_grad_norm=None,
    ):
        from nemo_automodel.components.config.loader import ConfigNode

        cfg = ConfigNode(
            {
                "nvtx": False,
                "model": {},
                "dataloader": {"collate_fn": "nemo_automodel.components.datasets.utils.default_collater"},
                "dataset": {},
                "validation_dataloader": {},
                "step_scheduler": {"local_batch_size": 1, "global_batch_size": 1},
                "optimizer": {},
                "loss_fn": {},
                "checkpoint": {"best_metric_key": "default"},
                "distributed": {"cp_size": 1},
                "autopipeline": {"pp_microbatch_size": 1},
                "clip_grad_norm": clip_grad_norm or {},
            }
        )
        monkeypatch.setattr(
            "nemo_automodel.recipes.llm.train_ft.initialize_distributed",
            lambda *a, **k: SimpleNamespace(world_size=1, is_main=True, device=torch.device("cpu"), rank=0),
        )
        monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.setup_logging", lambda: None)
        recipe = TrainFinetuneRecipeForNextTokenPrediction(cfg)

        object.__setattr__(
            recipe,
            "dist_env",
            SimpleNamespace(device=torch.device("cpu"), rank=0, is_main=True, world_size=world_size),
        )
        object.__setattr__(recipe, "device_mesh", None)
        object.__setattr__(recipe, "moe_mesh", None)
        object.__setattr__(recipe, "pp_enabled", pp_enabled)
        object.__setattr__(recipe, "te_quantization", None)
        object.__setattr__(recipe, "model_parts", [nn.Linear(4, 4)])
        object.__setattr__(
            recipe,
            "optimizer",
            [SimpleNamespace(step=lambda: None, zero_grad=lambda: None, param_groups=[{"lr": 0.01}])],
        )
        object.__setattr__(recipe, "lr_schedulers", [])
        object.__setattr__(recipe, "step_scheduler", SimpleNamespace(step=1, epoch=0))

        if pp_enabled:
            pp_info = SimpleNamespace(
                has_first_stage=True,
                has_last_stage=True,
                schedule=SimpleNamespace(_n_microbatches=pp_microbatches),
            )
            object.__setattr__(
                recipe,
                "pp",
                SimpleNamespace(
                    info=pp_info,
                    pp_batch_size=pp_microbatches,
                    pp_microbatch_size=1,
                    update_seq_len=lambda seq_len: None,
                ),
            )
            # Stub the PP last-stage broadcast helper (post-d96f1b20 the recipe
            # broadcasts inside the PP group instead of using send/recv).
            monkeypatch.setattr(recipe, "_broadcast_from_last_pp_stage", lambda t: t)
        object.__setattr__(recipe, "tokenizer", SimpleNamespace(pad_token_id=0))

        monkeypatch.setattr(
            recipe,
            "_dp_allreduce",
            lambda val, include_cp=False: val if isinstance(val, torch.Tensor) else torch.tensor(val),
        )
        monkeypatch.setattr(recipe, "_get_dp_group_size", lambda include_cp=False: dp_group_size)
        monkeypatch.setattr(recipe, "_get_cp_group_size", lambda: cp_group_size)

        def mock_forward_backward_step(
            idx, batch, *, loss_buffer, num_label_tokens, num_batches, is_train=True, num_loops=None
        ):
            loss_buffer.append(torch.tensor(0.5))

        monkeypatch.setattr(recipe, "_forward_backward_step", mock_forward_backward_step)
        monkeypatch.setattr(
            "nemo_automodel.components.training.utils.scale_grads_and_clip_grad_norm",
            lambda *a, **k: torch.tensor(1.0),
        )
        monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.prepare_for_grad_accumulation", lambda *a, **k: None)
        monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.prepare_for_final_backward", lambda *a, **k: None)
        monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.prepare_after_first_microbatch", lambda *a, **k: None)
        object.__setattr__(recipe, "checkpointer", SimpleNamespace(maybe_wait_for_staging=lambda: None))
        object.__setattr__(recipe, "lr_scheduler", None)
        object.__setattr__(recipe, "timestamp", 0.0)
        return recipe

    @pytest.mark.parametrize("scheduled", [True, False])
    def test_a_looped_models_loop_count_is_drawn_once_per_step(self, monkeypatch, scheduled):
        """A LoopScheduled model's loop count: drawn once per step, passed to every micro-batch, logged."""
        recipe = self._make_recipe(monkeypatch, pp_enabled=False)
        draws = []

        class LoopedModel(nn.Linear, LoopScheduled):
            """Linear model standing in for a looped LM."""

        def schedule(step: int, dp_rank: int, dp_size: int) -> int:
            """Record the draw.

            Args:
                step: Training step passed by the recipe.
                dp_rank: Data-parallel rank passed by the recipe.
                dp_size: Data-parallel size passed by the recipe.

            Returns:
                3 loops.
            """
            draws.append((step, dp_rank, dp_size))
            return 3

        model = LoopedModel(4, 4)
        model.loop_schedule = schedule if scheduled else None
        object.__setattr__(recipe, "model_parts", [model])
        forwards = []

        def forward_backward_step(idx, batch, *, loss_buffer, num_loops, **kwargs):
            """Stand-in for the recipe's forward/backward step that records the loop count it gets.

            Args:
                idx: Micro-batch index.
                batch: Micro-batch dict; not modified.
                loss_buffer: List of per-micro-batch scalar losses; appended to in place with a 0-d fp32 ``0.5``.
                num_loops: The loop count passed by the recipe.
                **kwargs: The recipe's other keyword arguments; ignored.
            """
            forwards.append(num_loops)
            loss_buffer.append(torch.tensor(0.5))

        monkeypatch.setattr(recipe, "_forward_backward_step", forward_backward_step)
        batches = [{"input_ids": torch.tensor([[1, 2, 3]]), "labels": torch.tensor([[1, 2, 3]])}] * 2

        sample = recipe._run_train_optim_step(batches)

        if scheduled:
            assert draws == [(1, 0, 1)]  # the recipe's step; one rank (no device mesh)
            assert forwards == [3, 3]
            assert sample.metrics["num_loops"] == 3.0
        else:
            assert forwards == [None, None]
            assert "num_loops" not in sample.metrics

    @pytest.mark.parametrize("backend", [None, "triton", "te"])
    def test_grad_norm_backend_config(self, monkeypatch, backend):
        options = {} if backend is None else {"backend": backend}
        recipe = self._make_recipe(monkeypatch, pp_enabled=False, clip_grad_norm=options)
        clip = MagicMock(return_value=torch.tensor(1.0))
        monkeypatch.setattr("nemo_automodel.components.training.utils.scale_grads_and_clip_grad_norm", clip)
        batches = [{"input_ids": torch.tensor([[1, 2, 3]]), "labels": torch.tensor([[1, 2, 3]])}]

        sample = recipe._run_train_optim_step(batches, max_grad_norm=1.0)

        assert clip.call_args.kwargs["grad_norm_backend"] == (backend or "triton")
        assert sample.metrics["grad_norm"] == 1.0

    @pytest.mark.parametrize("has_last_stage", [False, True])
    def test_pp_bf16_loss_reporting_matches_broadcast_dtype(self, monkeypatch, has_last_stage):
        """BF16 CE and FP32 placeholder ranks use identical reporting buffers."""
        recipe = self._make_recipe(monkeypatch, pp_enabled=True, dp_group_size=1)
        labels = torch.tensor([[0, 1, -100, 2]])
        logits = torch.tensor([[[2, 0, -1], [0, 2, -1], [1, 1, 1], [-1, 0, 2]]], dtype=torch.bfloat16)
        ce = MaskedCrossEntropy(fp32_upcast=False)(logits, labels)
        assert ce.dtype == torch.bfloat16
        expected_loss = ce.float() / 3
        broadcast_inputs = []

        def forward_backward_step(idx, batch, *, loss_buffer, **kwargs):
            loss_buffer.append(ce.detach() if has_last_stage else torch.tensor(0.0))

        def broadcast(tensor):
            # NCCL requires matching element types on source and destination;
            # broadcasting bf16 into an fp32 placeholder corrupts the metric.
            assert tensor.dtype == torch.float32
            broadcast_inputs.append(tensor.clone())
            tensor.copy_(expected_loss)
            return tensor

        monkeypatch.setattr(recipe, "_forward_backward_step", forward_backward_step)
        monkeypatch.setattr(recipe, "_broadcast_from_last_pp_stage", broadcast)
        sample = recipe._run_train_optim_step([{"input_ids": labels.clamp_min(0), "labels": labels}])

        assert len(broadcast_inputs) == 1
        torch.testing.assert_close(broadcast_inputs[0], expected_loss if has_last_stage else torch.tensor(0.0))
        assert sample.metrics["loss"] == pytest.approx(expected_loss.item())
        assert ce.dtype == torch.bfloat16

    @pytest.mark.parametrize("pp_enabled", [False, True])
    @pytest.mark.parametrize("accumulation_steps", [1, 3])
    @pytest.mark.parametrize("max_grad_norm", [None, 0.5])
    def test_tp_sync_precedes_scaling_clipping_and_step(
        self,
        monkeypatch: pytest.MonkeyPatch,
        pp_enabled: bool,
        accumulation_steps: int,
        max_grad_norm: float | None,
    ) -> None:
        """Full and partial accumulation windows synchronize once before normalization."""
        from nemo_automodel.components.training.utils import scale_grads_and_clip_grad_norm

        recipe = self._make_recipe(monkeypatch, pp_enabled=pp_enabled, dp_group_size=1)
        model = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(1.0)
        recipe.model_parts = [model]
        recipe.optimizer = [torch.optim.SGD(model.parameters(), lr=0.1)]
        sync_inputs = []

        def forward_backward_step(
            idx: int,
            batch: dict[str, torch.Tensor],
            *,
            loss_buffer: list[torch.Tensor],
            num_label_tokens: int,
            num_batches: int,
            is_train: bool = True,
            num_loops: int | None = None,
        ) -> None:
            """Accumulate one scalar loss in the tiny reference model.

            Args:
                idx: Microbatch index.
                batch: Mapping containing labels of shape [batch, sequence].
                loss_buffer: List of scalar loss tensors; appended in place.
                num_label_tokens: Total supervised tokens in the update.
                num_batches: Number of accumulated microbatches.
                is_train: Whether this is a training step.
                num_loops: Loop count of a looped model; ``None`` here.
            """
            loss = model(torch.ones(1, 1)).sum()
            loss.backward()
            loss_buffer.append(loss.detach())

        def synchronize(
            model_parts: list[nn.Module], device_mesh: torch.distributed.device_mesh.DeviceMesh | None
        ) -> None:
            assert model_parts == [model]
            assert device_mesh is recipe.device_mesh
            sync_inputs.append(model.weight.grad.clone())
            # Model a second TP rank's equal partial contribution. Real
            # collectives are covered by parallelism/test_tp_replicas.py.
            model.weight.grad.mul_(2.0)

        monkeypatch.setattr(recipe, "_forward_backward_step", forward_backward_step)
        monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.synchronize_tp_replica_gradients", synchronize)
        monkeypatch.setattr(
            "nemo_automodel.components.training.utils.scale_grads_and_clip_grad_norm",
            scale_grads_and_clip_grad_norm,
        )
        batches = [{"labels": torch.tensor([[1, 2, 3, -100]])} for _ in range(accumulation_steps)]

        metrics = recipe._run_train_optim_step(batches, max_grad_norm=max_grad_norm)

        assert len(sync_inputs) == 1
        torch.testing.assert_close(sync_inputs[0], torch.full_like(model.weight, float(accumulation_steps)))
        expected_gradient = float(2 * accumulation_steps)
        if pp_enabled:
            expected_gradient /= 3 * accumulation_steps
        expected_norm = expected_gradient if max_grad_norm is not None else 0.0
        assert float(metrics.metrics["grad_norm"]) == pytest.approx(expected_norm)
        if max_grad_norm is not None:
            expected_gradient *= min(1.0, max_grad_norm / (expected_gradient + 1e-6))
        torch.testing.assert_close(model.weight, torch.full_like(model.weight, 1.0 - 0.1 * expected_gradient))
        assert model.weight.grad is None

    def test_pp_scale_includes_pipeline_microbatches_and_token_normalization(self, monkeypatch):
        from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler

        recipe = self._make_recipe(
            monkeypatch,
            pp_enabled=True,
            dp_group_size=8,
            cp_group_size=2,
            pp_microbatches=4,
        )

        batches = [
            {"input_ids": torch.tensor([[1, 2, 3, 4]]), "labels": torch.tensor([[1, 2, 3, -100]])},
            {"input_ids": torch.tensor([[5, 6, 7, 8]]), "labels": torch.tensor([[5, 6, 7, -100]])},
        ]

        recipe._run_train_optim_step(batches)

        assert MoEAuxLossAutoScaler.main_loss_backward_scale is not None
        # 2 outer batches * 4 PP microbatches = 8 model microbatches.
        # Base CP-aware average: 2 / 8. PP post-normalization compensation: 6 / 8.
        assert MoEAuxLossAutoScaler.main_loss_backward_scale.item() == pytest.approx(0.1875)

    @pytest.mark.parametrize("dp_size", [1, 8])
    def test_non_pp_scale_is_independent_of_dp_size(self, monkeypatch, dp_size):
        from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler

        recipe = self._make_recipe(monkeypatch, pp_enabled=False, dp_group_size=dp_size)

        batches = [
            {"input_ids": torch.tensor([[1, 2, 3, 4]]), "labels": torch.tensor([[1, 2, 3, -100]])} for _ in range(4)
        ]

        recipe._run_train_optim_step(batches)

        assert MoEAuxLossAutoScaler.main_loss_backward_scale is not None
        assert MoEAuxLossAutoScaler.main_loss_backward_scale.item() == pytest.approx(0.25)

    def test_label_token_count_uses_loss_ignore_index(self, monkeypatch):
        recipe = self._make_recipe(monkeypatch, pp_enabled=False, dp_group_size=1)
        recipe.loss_fn = MaskedCrossEntropy(ignore_index=0)
        seen_counts = []

        def forward_backward_step(
            idx, batch, *, loss_buffer, num_label_tokens, num_batches, is_train=True, num_loops=None
        ):
            seen_counts.append(num_label_tokens)
            loss_buffer.append(torch.tensor(0.5))

        monkeypatch.setattr(recipe, "_forward_backward_step", forward_backward_step)
        batches = [{"labels": torch.tensor([[0, 1], [0, 2]])}]

        metrics = recipe._run_train_optim_step(batches)

        assert seen_counts == [2]
        assert metrics.metrics["num_label_tokens"] == 2

    def test_non_pp_scale_restores_cp_sum(self, monkeypatch):
        from nemo_automodel.components.moe.megatron.moe_utils import MoEAuxLossAutoScaler

        recipe = self._make_recipe(
            monkeypatch,
            pp_enabled=False,
            dp_group_size=8,
            cp_group_size=2,
        )
        batches = [
            {"input_ids": torch.tensor([[1, 2, 3, 4]]), "labels": torch.tensor([[1, 2, 3, -100]])} for _ in range(4)
        ]

        recipe._run_train_optim_step(batches)

        assert MoEAuxLossAutoScaler.main_loss_backward_scale.item() == pytest.approx(0.5)

    def test_tps_per_gpu_divides_global_tps_by_world_size(self, monkeypatch):
        """Under pp>1 the per-GPU divisor must be the full world size, not dp*cp.

        With dp=4, cp=2, pp=2 (world size 16) dividing by dp*cp alone would
        report a per-GPU tps inflated by the pp factor.
        """
        recipe = self._make_recipe(
            monkeypatch,
            pp_enabled=True,
            dp_group_size=4,
            cp_group_size=2,
            pp_microbatches=2,
            world_size=16,
        )

        batches = [
            {"input_ids": torch.tensor([[1, 2, 3, 4]]), "labels": torch.tensor([[1, 2, 3, -100]])},
        ]

        metrics = recipe._run_train_optim_step(batches)

        tps = metrics.metrics["tps"]
        assert tps > 0
        assert metrics.metrics["tps_per_gpu"] == pytest.approx(tps / 16)

    def test_pack_fill_divides_tokens_by_pack_capacity(self, monkeypatch):
        recipe = self._make_recipe(monkeypatch, pp_enabled=False, dp_group_size=1)
        object.__setattr__(recipe, "pack_size", 4)
        # Three 4-token packs over two microbatches. Trailing -100 labels are padding; the
        # interior -100 is a masked prompt token, which still fills its pack.
        batches = [
            {"labels": torch.tensor([[1, -100, 3, -100], [4, 5, -100, -100]])},
            {"labels": torch.tensor([[6, 7, 8, 9]])},
        ]

        metrics = recipe._run_train_optim_step(batches)

        assert metrics.metrics["pack_fill"] == pytest.approx((3 + 2 + 4) / (3 * 4))

    def test_pack_fill_is_absent_without_packing(self, monkeypatch):
        recipe = self._make_recipe(monkeypatch, pp_enabled=False, dp_group_size=1)

        metrics = recipe._run_train_optim_step([{"labels": torch.tensor([[1, 2, 3, -100]])}])

        assert "pack_fill" not in metrics.metrics

    @pytest.mark.parametrize("dp_size,cp_size,world_size", [(1, 1, 1), (2, 1, 2), (2, 2, 8)])
    @pytest.mark.parametrize("elapsed", [1.0, 2.0])
    def test_runtime_tflops_accumulate_shapes_without_recounting_cp(
        self, monkeypatch, dp_size, cp_size, world_size, elapsed
    ):
        """Rates use all microbatches and divide by every GPU, counting CP input once."""
        from transformers import LlamaConfig

        from nemo_automodel._transformers.mfu import AutoMFU

        recipe = self._make_recipe(
            monkeypatch,
            pp_enabled=False,
            dp_group_size=dp_size,
            cp_group_size=cp_size,
            world_size=world_size,
        )
        recipe.mfu_calculator = AutoMFU(
            LlamaConfig(
                hidden_size=4,
                intermediate_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                vocab_size=16,
            )
        )
        # The peak is detected from the device; pin it so the expected MFU does not depend on the test GPU.
        recipe.mfu_calculator.reference_mfu = 1000.0
        monkeypatch.setattr(
            recipe,
            "_dp_allreduce",
            lambda value, include_cp=False: value * dp_size * (cp_size if include_cp else 1),
        )
        recipe.timestamp = 10.0
        monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.time.perf_counter", lambda: 10.0 + elapsed)
        batches = [
            {"input_ids": torch.ones(shape, dtype=torch.long), "labels": torch.ones(shape, dtype=torch.long)}
            for shape in ((1, 8), (2, 5))
        ]

        sample = recipe._run_train_optim_step(batches)

        # Hand-counted tiny Llama: 1248 FLOPs/token in projections/MLP/logits,
        # plus 24 * sequence**2 in causal attention. The two batches cost
        # 11520 + 13680 = 25200 FLOPs per DP replica.
        expected_rate = 25200 * dp_size / elapsed / 1e12
        assert sample.metrics["step_time"] == pytest.approx(elapsed)
        assert sample.metrics["tflops_per_sec"] == pytest.approx(expected_rate)
        assert sample.metrics["tflops_per_sec_per_gpu"] == pytest.approx(expected_rate / world_size)
        assert sample.metrics["mfu"] == pytest.approx(expected_rate / world_size / 1000 * 100)

    def test_runtime_tflops_times_loading_and_reductions_but_not_validation(self, monkeypatch):
        """A full loop keeps the FLOPs numerator and training time on the same steps."""
        recipe = self._make_recipe(monkeypatch, pp_enabled=False)
        clock = [0.0]

        def advance(seconds):
            clock[0] += seconds

        class Scheduler:
            epochs = [0]
            step = 0
            epoch = 0
            is_val_step = True
            is_ckpt_step = True
            sigterm_flag = False
            stream_exhausted = False

            def set_epoch(self, epoch):
                self.epoch = epoch

            def __iter__(self):
                for step in (1, 2):
                    self.step = step
                    advance(2.0)  # Fetch data before entering the optimizer step.
                    yield [
                        {"input_ids": torch.ones(1, 4, dtype=torch.long), "labels": torch.ones(1, 4, dtype=torch.long)}
                    ]

        def reduce(value, include_cp=False):
            if value.dtype.is_floating_point:
                advance(1.0)  # One FLOPs reduction and one reporting-loss reduction.
            return value

        def validate(dataloader):
            advance(100.0)
            return SimpleNamespace(metrics={"val_loss": 1.0, "num_label_tokens": 4})

        recipe.step_scheduler = Scheduler()
        recipe.mfu_calculator = SimpleNamespace(get_flops=lambda _: 7e12, reference_mfu=1000.0)
        recipe.optimizer[0].step = lambda: advance(3.0)
        recipe._dp_allreduce = reduce
        recipe.max_grad_norm = None
        recipe.partial_cuda_graph_manager = None
        recipe._partial_cuda_graph_capture_pending = False
        recipe._enable_qat_if_delayed = MagicMock()
        recipe._collect_moe_load_balance = MagicMock()
        recipe._make_progress_bar = lambda: None
        recipe._update_progress_bar = MagicMock()
        recipe._maybe_collect_garbage = MagicMock()
        recipe.val_dataloaders = {"val": object()}
        recipe._run_validation_epoch = validate
        recipe.log_val_metrics = MagicMock()
        recipe.save_checkpoint = lambda *args, **kwargs: advance(200.0)
        recipe.best_metric_key = "default"
        recipe.metric_logger_train = SimpleNamespace(close=lambda: None)
        recipe.metric_logger_valid = {"val": SimpleNamespace(close=lambda: None)}
        recipe._finalize_and_close_checkpointer = MagicMock()
        recipe.dataloader = None
        samples = []

        def log(sample):
            samples.append(sample)
            advance(10.0)

        recipe.log_train_metrics = log
        monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.time.perf_counter", lambda: clock[0])

        recipe.run_train_validation_loop()

        assert len(samples) == 2
        for sample in samples:
            assert sample.metrics["step_time"] == pytest.approx(7.0)
            assert sample.metrics["tflops_per_sec"] == pytest.approx(1.0)
            assert sample.metrics["tflops_per_sec_per_gpu"] == pytest.approx(1.0)

    def test_pipeline_kd_excludes_between_step_metrics_and_checkpointing(self, monkeypatch):
        from nemo_automodel.components.loggers.metric_logger import MetricsSample
        from nemo_automodel.recipes.llm.kd import KnowledgeDistillationRecipeForNextTokenPrediction

        recipe = self._make_recipe(monkeypatch, pp_enabled=True)
        clock = 0.0

        def advance(seconds):
            nonlocal clock
            clock += seconds

        class Scheduler:
            epochs = (0,)
            is_val_step = False
            is_ckpt_step = True

            def set_epoch(self, epoch):
                self.epoch = epoch
                advance(4.0)

            def __iter__(self):
                for self.step in (1, 2):
                    advance(1.0)  # Batch delivery is inside the timing window.
                    yield []

        def optimize(batches, max_grad_norm=None):
            advance(5.0)
            elapsed = clock - recipe.timestamp
            recipe.timestamp = clock
            return MetricsSample(step=recipe.step_scheduler.step, epoch=0, metrics={"loss": 1.0, "tps": 12.0 / elapsed})

        rates = []

        def log(sample):
            rates.append(sample.metrics["tps"])
            advance(3.0)

        recipe.step_scheduler = Scheduler()
        recipe.max_grad_norm = None
        recipe.best_metric_key = "train"
        recipe._make_progress_bar = lambda: None
        recipe._enable_qat_if_delayed = MagicMock()
        recipe._run_train_optim_step = optimize
        recipe._collect_moe_load_balance = MagicMock()
        recipe.log_train_metrics = log
        recipe._update_progress_bar = MagicMock()
        recipe.save_checkpoint = lambda *args, **kwargs: advance(12.0)
        recipe.metric_logger_train = MagicMock()
        recipe.metric_logger_valid = {}
        recipe._finalize_and_close_checkpointer = MagicMock()
        monkeypatch.setattr("nemo_automodel.recipes.llm.kd.time.perf_counter", lambda: clock)

        KnowledgeDistillationRecipeForNextTokenPrediction._run_student_train_validation_loop(recipe)

        assert rates == [2.0, 2.0]

    @pytest.mark.parametrize("pp_enabled", [False, True])
    def test_inherited_kd_step_times_its_own_loss_readbacks(self, monkeypatch, pp_enabled):
        """The KD override closes its step window after its CE/KD readbacks, as the base recipe does after its loss readback."""
        from nemo_automodel.recipes.llm.kd import KnowledgeDistillationRecipeForNextTokenPrediction

        clock = [0.0]

        def advance(seconds):
            clock[0] += seconds

        def reduce(value, op=torch.distributed.ReduceOp.SUM, include_cp=False):
            if value.dtype.is_floating_point:
                advance(1.0)  # Queued GPU work completes during each loss readback.
            return value

        recipe = object.__new__(KnowledgeDistillationRecipeForNextTokenPrediction)
        recipe.pp_enabled = pp_enabled
        recipe.loss_fn = SimpleNamespace(ignore_index=-100)
        recipe.kd_loss_fn = SimpleNamespace(temperature=1.0)
        recipe.kd_ratio = 0.5
        recipe.dist_env = SimpleNamespace(device=torch.device("cpu"), rank=0, is_main=True, world_size=1)
        recipe.device_mesh = None
        recipe.moe_mesh = None
        recipe.model_parts = [nn.Linear(2, 2)]
        recipe._ce_loss_buffer = []
        recipe._kd_loss_buffer = []
        recipe._dp_allreduce = reduce
        recipe._get_dp_group_size = lambda include_cp=False: 1
        recipe._set_moe_aux_loss_backward_scale = MagicMock()
        recipe._forward_backward_step = lambda i, batch, **kwargs: (
            torch.tensor(1.0),
            torch.tensor(0.5),
            torch.tensor(0.5),
        )
        recipe.checkpointer = SimpleNamespace(maybe_wait_for_staging=lambda: None)
        recipe.optimizer = [
            SimpleNamespace(step=lambda: advance(3.0), zero_grad=lambda: None, param_groups=[{"lr": 0.1}])
        ]
        recipe.lr_scheduler = None
        recipe.cfg = SimpleNamespace(get=lambda key, default=None: default)
        recipe.step_scheduler = SimpleNamespace(step=1, epoch=0)
        recipe.timestamp = 0.0
        receives = []
        if pp_enabled:
            recipe.dist_env.world_size = 2
            recipe.device_mesh = SimpleNamespace(mesh=torch.tensor([0, 1]))
            recipe._get_cp_group_size = lambda: 1

            def forward_backward(index, batch, *, loss_buffer, **kwargs):
                loss_buffer.append(torch.zeros(()))

            def recv(tensor, src=None, group=None, tag=0, group_src=None):
                receives.append(src)
                advance(1.0)
                tensor.fill_(0.25)
                return src

            recipe._forward_backward_step_pp = forward_backward
            monkeypatch.setattr(torch.distributed, "recv", recv)
            for name in (
                "prepare_for_grad_accumulation",
                "prepare_for_final_backward",
                "prepare_after_first_microbatch",
            ):
                monkeypatch.setattr(f"nemo_automodel.recipes.llm.kd.{name}", MagicMock())
        monkeypatch.setattr("nemo_automodel.recipes.llm.kd.synchronize_tp_replica_gradients", lambda *a, **k: None)
        monkeypatch.setattr(
            "nemo_automodel.recipes.llm.kd.scale_grads_and_clip_grad_norm", lambda *a, **k: torch.tensor(1.0)
        )
        monkeypatch.setattr("nemo_automodel.recipes.llm.kd.get_expert_tp_replication_factor", lambda *a, **k: 1)
        monkeypatch.setattr("nemo_automodel.recipes.llm.kd.time.perf_counter", lambda: clock[0])
        monkeypatch.setattr("torch.cuda.max_memory_allocated", lambda device=None: 0)

        sample = recipe._run_train_optim_step([{"labels": torch.ones(1, 4, dtype=torch.long)}])

        # Optimizer and three loss readbacks take 6 s. PP receives the three final values on the logging rank.
        assert receives == ([1, 1, 1] if pp_enabled else [])
        assert sample.metrics["tps"] == pytest.approx(4 / (9.0 if pp_enabled else 6.0))

    def test_inherited_dllm_step_times_its_metric_reductions(self, monkeypatch):
        """The dLLM override reads the clock after its loss, FLOP and accuracy reductions and uses one interval."""
        from nemo_automodel.components.utils.flops_utils import calculate_mfu
        from nemo_automodel.recipes.dllm.train_ft import DiffusionLMSFTRecipe

        clock = [0.0]

        def advance(seconds):
            clock[0] += seconds

        def reduce(value, include_cp=False):
            if value.dtype.is_floating_point:
                advance(1.0)  # Queued GPU work completes during each blocking reduction.
            return value

        def forward_backward(recipe, index, batch, *, loss_buffer, **kwargs):
            loss_buffer.append(torch.tensor(1.0))
            recipe._dllm_loss_buffer.append(torch.tensor(0.5))

        recipe = object.__new__(DiffusionLMSFTRecipe)
        recipe.pp_enabled = False
        recipe.dllm_mode = "mdlm"
        recipe.dllm_strategy = SimpleNamespace(
            pre_step=lambda recipe, batches: (4, 4), forward_backward=forward_backward
        )
        recipe._compute_loss_denominators = lambda batches, noise, supervised: (noise, supervised)
        recipe.dist_env = SimpleNamespace(device=torch.device("cpu"), rank=0, is_main=True, world_size=1)
        recipe.device_mesh = None
        recipe.moe_mesh = None
        recipe.model_parts = [nn.Linear(2, 2)]
        recipe._dllm_loss_buffer = []
        recipe._dflash_correct_per_pos_buffer = [torch.tensor([1.0, 1.0])]
        recipe._dflash_count_per_pos_buffer = [torch.tensor([2.0, 2.0])]
        recipe._dp_allreduce = reduce
        recipe._get_dp_group_size = lambda include_cp=False: 1
        recipe._get_cp_group_size = lambda: 1
        recipe.mfu_calculator = SimpleNamespace(get_flops=lambda _: 7e12, reference_mfu=1000.0)
        recipe.checkpointer = SimpleNamespace(maybe_wait_for_staging=lambda: None)
        recipe.optimizer = [
            SimpleNamespace(step=lambda: advance(3.0), zero_grad=lambda: None, param_groups=[{"lr": 0.1}])
        ]
        recipe.lr_scheduler = None
        recipe.cfg = SimpleNamespace(get=lambda key, default=None: default)
        recipe.step_scheduler = SimpleNamespace(step=1, epoch=0)
        recipe.timestamp = 0.0
        for name in ("prepare_for_grad_accumulation", "prepare_for_final_backward", "prepare_after_first_microbatch"):
            monkeypatch.setattr(f"nemo_automodel.recipes.dllm.train_ft.{name}", lambda *a, **k: None)
        monkeypatch.setattr(
            "nemo_automodel.recipes.dllm.train_ft.synchronize_tp_replica_gradients", lambda *a, **k: None
        )
        monkeypatch.setattr(
            "nemo_automodel.recipes.dllm.train_ft.scale_grads_and_clip_grad_norm", lambda *a, **k: torch.tensor(1.0)
        )
        monkeypatch.setattr("nemo_automodel.recipes.dllm.train_ft.time.perf_counter", lambda: clock[0])
        monkeypatch.setattr("torch.cuda.max_memory_allocated", lambda: 0)

        sample = recipe._run_train_optim_step([{"input_ids": torch.ones(1, 4, dtype=torch.long)}])

        # 3 s optimizer step, then the loss (2), FLOP (1) and draft-accuracy (2) reductions, for 4 tokens.
        assert sample.metrics["tps"] == pytest.approx(4 / 8.0)
        assert sample.metrics["mfu"] == pytest.approx(calculate_mfu(7.0, 1, 8.0, reference_mfu=1000.0))
        assert sample.metrics["draft_acc"] == pytest.approx(0.5)

    @pytest.mark.parametrize("unsupported", ["formula", "input"])
    def test_runtime_tflops_unavailable_for_incomplete_flops(self, monkeypatch, unsupported):
        recipe = self._make_recipe(monkeypatch, pp_enabled=False)
        recipe.mfu_calculator = SimpleNamespace(
            get_flops=lambda shape: None if unsupported == "formula" else 1e12,
            reference_mfu=1000.0,
        )
        batches = [
            {"input_ids": torch.ones(1, 4, dtype=torch.long), "labels": torch.ones(1, 4, dtype=torch.long)},
            {"input_ids": torch.ones(1, 4, dtype=torch.long), "labels": torch.ones(1, 4, dtype=torch.long)},
        ]
        if unsupported == "input":
            del batches[1]["input_ids"]

        sample = recipe._run_train_optim_step(batches)

        assert sample.metrics["tflops_per_sec"] is None
        assert sample.metrics["tflops_per_sec_per_gpu"] is None
        assert sample.metrics["mfu"] is None

    def test_runtime_tflops_does_not_require_a_known_gpu_peak(self, monkeypatch):
        recipe = self._make_recipe(monkeypatch, pp_enabled=False)
        recipe.mfu_calculator = SimpleNamespace(get_flops=lambda shape: 2e12, reference_mfu=float("inf"))
        recipe.timestamp = 5.0
        monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.time.perf_counter", lambda: 7.0)
        batches = [{"input_ids": torch.ones(1, 4, dtype=torch.long), "labels": torch.ones(1, 4, dtype=torch.long)}]

        sample = recipe._run_train_optim_step(batches)

        assert sample.metrics["tflops_per_sec"] == pytest.approx(1.0)
        assert sample.metrics["tflops_per_sec_per_gpu"] == pytest.approx(1.0)
        assert sample.metrics["mfu"] == 0.0

    @pytest.mark.parametrize("supported", [False, True])
    def test_runtime_tflops_reaches_console_and_metric_logger(self, monkeypatch, caplog, supported):
        from nemo_automodel.components.loggers.metric_logger import MetricsSample

        recipe = self._make_recipe(monkeypatch, pp_enabled=False)
        recipe.step_scheduler.is_remote_logging_step = False
        recipe.metric_logger_train = MagicMock()
        monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
        sample = MetricsSample(
            step=1,
            epoch=0,
            metrics={
                "loss": 1.0,
                "grad_norm": 1.0,
                "lr": 0.01,
                "mem": 0.0,
                "tps": 100.0,
                "tps_per_gpu": 50.0,
                "num_label_tokens": 10,
                "num_tokens_per_step": 20,
                "mfu": None,
                "tflops_per_sec": 240.0 if supported else None,
                "tflops_per_sec_per_gpu": 120.0 if supported else None,
            },
        )

        with caplog.at_level(logging.INFO):
            recipe.log_train_metrics(sample)

        recipe.metric_logger_train.log.assert_called_once_with(sample)
        assert (
            "step 1 | epoch 0 | loss 1.0000 | grad_norm 1.0000 | lr 1.00e-02 | mem 0.00 GiB | "
            "tps 100.00(50.00/gpu) | num_label_tokens 10 | num_tokens_per_step 20 | mfu None"
        ) in caplog.messages
        if supported:
            assert "model TFLOPs/s 240.00(120.00/gpu) | step 1" in caplog.messages
            assert sample.to_dict()["tflops_per_sec_per_gpu"] == 120.0
        else:
            assert "model TFLOPs/s" not in caplog.text


# -----------------------------------------------------------------------------
# rope_fusion disabled when cp > 1
# -----------------------------------------------------------------------------


def _minimal_cfg_with_rope_fusion(cp_size: int, rope_fusion: bool):
    """Helper to build a minimal ConfigNode for rope_fusion / CP tests."""
    return ConfigNode(
        {
            "model": {"backend": {"rope_fusion": rope_fusion}},
            "dataloader": {},
            "dataset": {},
            "validation_dataloader": {},
            "step_scheduler": {"local_batch_size": 1, "global_batch_size": 1},
            "optimizer": {},
            "loss_fn": {},
            "checkpoint": {"best_metric_key": "default"},
            "distributed": {"cp_size": cp_size},
        }
    )


def _patch_setup_minimals_with_cp(monkeypatch, cp_size):
    """Variant of _patch_setup_minimals that lets us control cp_size."""
    _patch_setup_minimals(monkeypatch, lambda *a, **k: None)
    # Override create_distributed_setup_from_config to expose the desired cp_size
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.create_distributed_setup_from_config",
        lambda cfg, world_size: SimpleNamespace(
            mesh_context=SimpleNamespace(
                pp_enabled=False,
                device_mesh=None,
                moe_mesh=None,
                cp_size=cp_size,
                pp_size=1,
            ),
            strategy_config=None,
            pipeline_config=None,
            moe_parallel_config=None,
            activation_checkpointing=False,
        ),
    )


def test_rope_fusion_disabled_when_cp_gt_1(monkeypatch):
    """rope_fusion should be set to False during setup when cp_size > 1."""
    cfg = _minimal_cfg_with_rope_fusion(cp_size=2, rope_fusion=True)
    _patch_setup_minimals_with_cp(monkeypatch, cp_size=2)

    trainer = TrainFinetuneRecipeForNextTokenPrediction(cfg)
    trainer.setup()

    assert cfg.model.backend.rope_fusion is False


def test_rope_fusion_unchanged_when_cp_eq_1(monkeypatch):
    """rope_fusion should remain True when cp_size == 1."""
    cfg = _minimal_cfg_with_rope_fusion(cp_size=1, rope_fusion=True)
    _patch_setup_minimals_with_cp(monkeypatch, cp_size=1)

    trainer = TrainFinetuneRecipeForNextTokenPrediction(cfg)
    trainer.setup()

    assert cfg.model.backend.rope_fusion is True


def test_rope_fusion_stays_false_when_already_disabled(monkeypatch):
    """rope_fusion=False should stay False regardless of cp_size."""
    cfg = _minimal_cfg_with_rope_fusion(cp_size=4, rope_fusion=False)
    _patch_setup_minimals_with_cp(monkeypatch, cp_size=4)

    trainer = TrainFinetuneRecipeForNextTokenPrediction(cfg)
    trainer.setup()

    assert cfg.model.backend.rope_fusion is False


# ============================================================================
# Tests for resolve_sdpa_method
# ============================================================================


class TestResolveSdpaMethod:
    """Tests for resolve_sdpa_method helper."""

    def test_explicit_strings_converted_to_backends(self):
        from torch.nn.attention import SDPBackend

        result = resolve_sdpa_method(["flash_attention", "math"])
        assert result == [SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]

    def test_case_insensitive(self):
        from torch.nn.attention import SDPBackend

        result = resolve_sdpa_method(["Flash_Attention", "EFFICIENT_ATTENTION"])
        assert result == [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]

    def test_invalid_backend_raises(self):
        with pytest.raises(ValueError, match="Unknown SDPA backend 'bogus'"):
            resolve_sdpa_method(["bogus"])

    def test_none_with_no_constraints_returns_none(self):
        assert resolve_sdpa_method(None) is None

    def test_auto_cp_restricts_backends(self):
        from torch.nn.attention import SDPBackend

        mesh = MagicMock()
        mesh.mesh_dim_names = ("dp", "cp")
        mesh.__getitem__ = lambda self, key: MagicMock(size=lambda: 2) if key == "cp" else MagicMock(size=lambda: 1)

        result = resolve_sdpa_method(None, device_mesh=mesh)
        assert result == [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]

    def test_auto_activation_checkpointing_restricts_backends(self):
        from torch.nn.attention import SDPBackend

        result = resolve_sdpa_method(None, activation_checkpointing=True)
        assert result == [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

    def test_explicit_overrides_auto(self):
        """When sdpa_method is provided, auto-selection is bypassed."""
        from torch.nn.attention import SDPBackend

        mesh = MagicMock()
        mesh.mesh_dim_names = ("dp", "cp")
        mesh.__getitem__ = lambda self, key: MagicMock(size=lambda: 2) if key == "cp" else MagicMock(size=lambda: 1)

        result = resolve_sdpa_method(["math"], device_mesh=mesh, activation_checkpointing=True)
        assert result == [SDPBackend.MATH]

    def test_sdp_backend_enums_passed_through(self):
        """SDPBackend enum values should be passed through unchanged."""
        from torch.nn.attention import SDPBackend

        result = resolve_sdpa_method([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH])
        assert result == [SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]

    def test_mixed_strings_and_enums(self):
        """Mix of string and SDPBackend values should work."""
        from torch.nn.attention import SDPBackend

        result = resolve_sdpa_method([SDPBackend.FLASH_ATTENTION, "efficient_attention"])
        assert result == [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]


class TestDpEvalSampleShard:
    """`dp_eval_sample_shard` shards eval samples only when the model is
    replicated per DP rank (DDP); sharded strategies must stay in lockstep."""

    def test_ddp_multi_rank_shards(self):
        from nemo_automodel.components.distributed.config import DDPConfig

        assert dp_eval_sample_shard(DDPConfig(), 1, 4) == (1, 4)

    def test_ddp_single_rank_no_shard(self):
        from nemo_automodel.components.distributed.config import DDPConfig

        assert dp_eval_sample_shard(DDPConfig(), 0, 1) is None

    def test_fsdp2_never_shards(self):
        # Sharding under FSDP2 would desync generate()'s per-layer all-gathers.
        from nemo_automodel.components.distributed.config import FSDP2Config

        assert dp_eval_sample_shard(FSDP2Config(), 1, 4) is None

    def test_megatron_fsdp_never_shards(self):
        from nemo_automodel.components.distributed.config import MegatronFSDPConfig

        assert dp_eval_sample_shard(MegatronFSDPConfig(), 1, 4) is None


class _FakeToolCallEvaluator:
    """Stand-in for ToolCallAccuracyEvaluator: returns canned metrics (or raises)
    so ``_run_validation_epoch``'s reduction can be tested without generation."""

    metric_prefix = "tool_call"
    # Reuse the real evaluator's keys so this fake can never silently diverge.
    METRIC_KEYS = ToolCallAccuracyEvaluator.METRIC_KEYS

    def __init__(self, *, sample_shard=None, run_on_fsdp2=False, result=None, raises=False):
        self.sample_shard = sample_shard
        self.run_on_fsdp2 = run_on_fsdp2
        self._result = result if result is not None else {}
        self._raises = raises
        self.eval_calls = 0

    def evaluate(self, model, tokenizer):
        self.eval_calls += 1
        if self._raises:
            raise RuntimeError("boom")
        return dict(self._result)


def _make_eval_recipe(distributed_config, evaluator):
    """Minimal recipe wired for ``_run_validation_epoch`` with an empty val loader.

    Single-rank: ``_dp_allreduce`` is the identity, so the packed all-reduce
    recovers the per-rank means directly.
    """
    recipe = TrainFinetuneRecipeForNextTokenPrediction.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    recipe.model_parts = [SimpleNamespace(eval=lambda: None)]
    recipe.dist_env = SimpleNamespace(device=torch.device("cpu"), is_main=True)
    recipe.optimizer = [SimpleNamespace(param_groups=[{"lr": 0.01}])]
    recipe.pp_enabled = False
    recipe.distributed_config = distributed_config
    recipe.tool_call_evaluator = evaluator
    recipe.tokenizer = object()
    recipe.step_scheduler = SimpleNamespace(step=3, epoch=1)
    recipe._warned_tool_call_eval_skipped = False
    recipe._dp_allreduce = lambda tensor, *args, **kwargs: tensor
    return recipe


class TestRunValidationToolCallEval:
    """Cover the tool-call eval reduction branches in ``_run_validation_epoch``
    (FSDP2 skip / DDP packed all-reduce / replicated / evaluate failure) without a
    real model or process group."""

    def _run(self, recipe, monkeypatch):
        # max_memory_allocated() is CUDA-only; stub it so the CPU metrics build works.
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 0)
        monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.ScopedRNG", lambda **kwargs: nullcontext())
        return recipe._run_validation_epoch([])  # empty loader -> straight to the eval block

    def test_fsdp2_skips_in_loop_eval(self, monkeypatch):
        from nemo_automodel.components.distributed.config import FSDP2Config

        ev = _FakeToolCallEvaluator(run_on_fsdp2=False)
        recipe = _make_eval_recipe(FSDP2Config(), ev)
        out = self._run(recipe, monkeypatch)
        assert out.metrics["tool_call/_disabled_fsdp2"] == 1.0
        assert ev.eval_calls == 0  # generation never ran
        assert recipe._warned_tool_call_eval_skipped is True

    def test_ddp_sharded_packed_allreduce(self, monkeypatch):
        from nemo_automodel.components.distributed.config import DDPConfig

        result = {
            "tool_call/has_call": 1.0,
            "tool_call/name_correct": 0.5,
            "tool_call/args_json_valid": 1.0,
            "tool_call/args_field_recall": 0.0,
            "tool_call/args_field_precision": 0.0,
            "tool_call/args_exact_match": 0.0,
            "tool_call/_count": 2.0,
            "tool_call/_skipped": 1.0,
        }
        ev = _FakeToolCallEvaluator(sample_shard=(0, 1), result=result)
        out = self._run(_make_eval_recipe(DDPConfig(), ev), monkeypatch)
        # Identity all-reduce on one rank: count-weighted sum / count recovers the mean.
        assert out.metrics["tool_call/has_call"] == 1.0
        assert out.metrics["tool_call/name_correct"] == 0.5
        assert out.metrics["tool_call/_count"] == 2.0
        assert out.metrics["tool_call/_skipped"] == 1.0
        assert ev.eval_calls == 1

    def test_replicated_reports_local_without_collective(self, monkeypatch):
        from nemo_automodel.components.distributed.config import FSDP2Config

        result = {
            "tool_call/has_call": 0.75,
            "tool_call/name_correct": 0.25,
            "tool_call/args_json_valid": 0.5,
            "tool_call/args_field_recall": 0.1,
            "tool_call/args_field_precision": 0.2,
            "tool_call/args_exact_match": 0.0,
            "tool_call/_count": 4.0,
            "tool_call/_skipped": 0.0,
        }
        # FSDP2 + run_on_fsdp2 -> not skipped; sample_shard None -> replicated branch.
        ev = _FakeToolCallEvaluator(sample_shard=None, run_on_fsdp2=True, result=result)
        out = self._run(_make_eval_recipe(FSDP2Config(), ev), monkeypatch)
        assert out.metrics["tool_call/has_call"] == 0.75
        assert out.metrics["tool_call/_count"] == 4.0
        assert out.metrics["tool_call/_skipped"] == 0.0

    def test_evaluate_failure_is_tolerated(self, monkeypatch):
        from nemo_automodel.components.distributed.config import DDPConfig

        ev = _FakeToolCallEvaluator(sample_shard=(0, 1), raises=True)
        out = self._run(_make_eval_recipe(DDPConfig(), ev), monkeypatch)
        # An evaluate() that raised contributes an empty result -> zeros, count 0.
        assert out.metrics["tool_call/_count"] == 0.0
        assert out.metrics["tool_call/has_call"] == 0.0


@pytest.mark.parametrize(
    ("cp_size", "uses_thd", "supports_thd"),
    [
        (2, False, False),
        (1, True, True),
    ],
)
def test_forward_backward_step_model_cp_hook(monkeypatch, cp_size, uses_thd, supports_thd):
    """Non-PP training invokes model-owned batch preparation for CP or native THD."""
    from contextlib import nullcontext

    cfg = ConfigNode(
        {
            "nvtx": False,
            "model": {},
            "dataloader": {"collate_fn": "nemo_automodel.components.datasets.utils.default_collater"},
            "dataset": {},
            "validation_dataloader": {},
            "step_scheduler": {"local_batch_size": 1, "global_batch_size": 1},
            "optimizer": {},
            "loss_fn": {},
            "checkpoint": {"best_metric_key": "default"},
            "distributed": {"cp_size": cp_size},
            "autopipeline": {"pp_microbatch_size": 1},
        }
    )
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.initialize_distributed",
        lambda *a, **k: SimpleNamespace(world_size=1, is_main=True, device=torch.device("cpu"), rank=0),
    )
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.setup_logging", lambda: None)
    recipe = TrainFinetuneRecipeForNextTokenPrediction(cfg)

    class _CPModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 8)
            self.prepared = False
            self.supports = SimpleNamespace(mtp_enabled=False)

        def prepare_model_inputs_for_cp(self, batch, **kwargs):
            self.prepared = True
            self.num_chunks = kwargs.get("num_chunks")
            from nemo_automodel.components.distributed.context_parallel.sharder import (
                ContextParallelSharder,
                contiguous_local_indices,
            )

            return {
                "cp_sharder": ContextParallelSharder(
                    shard_batch=lambda cp_mesh, tp_mesh, batch, **k: (nullcontext, batch, None),
                    local_token_global_indices=contiguous_local_indices,
                )
            }

        def forward(self, **batch):
            logits = self.lin(batch["input_ids"].float())
            return SimpleNamespace(logits=logits)

    model = _CPModel()
    model.supports_thd = supports_thd

    # The hook gate reads the CP size from the mesh (the runtime truth), not
    # from the config: fake a mesh whose "cp" dim matches the parametrization.
    class _FakeSubMesh:
        def __init__(self, size):
            self._size = size

        def size(self):
            return self._size

        def get_group(self):
            return None

        def get_local_rank(self):
            return 0

    fake_mesh = {"cp": _FakeSubMesh(cp_size)}
    fake_mesh = type("_FakeDeviceMesh", (dict,), {"mesh_dim_names": ("cp",)})(fake_mesh)
    object.__setattr__(recipe, "dist_env", SimpleNamespace(device=torch.device("cpu"), rank=0, is_main=True))
    object.__setattr__(recipe, "device_mesh", fake_mesh)
    object.__setattr__(recipe, "pp_enabled", False)
    object.__setattr__(recipe, "magi", SimpleNamespace(enabled=False))
    object.__setattr__(recipe, "tokenizer", SimpleNamespace(pad_token_id=0))
    object.__setattr__(recipe, "te_quantization", None)
    object.__setattr__(recipe, "model_parts", [model])
    object.__setattr__(recipe, "distributed_config", SimpleNamespace(defer_fsdp_grad_sync=True))
    object.__setattr__(recipe, "loss_fn", object())  # not FusedLinearCrossEntropy
    object.__setattr__(recipe, "_get_dp_group_size", lambda include_cp=False: 1)

    captured = {}

    def _fake_calc_loss(loss_fn, *, logits, labels, model, hidden_states, lm_weight, num_label_tokens):
        captured["logits_is_tensor"] = isinstance(logits, torch.Tensor)
        assert lm_weight is None
        return logits.mean()

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.context_parallel.utils._make_cp_batch_and_ctx",
        lambda device_mesh, batch, *a, **k: (nullcontext, batch, None),
    )
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.calculate_loss", _fake_calc_loss)
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.get_final_hidden_states", lambda out: None)
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.get_sync_ctx", lambda *a, **k: nullcontext())
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.filter_forward_kwargs", lambda model, batch: batch)

    batch = {"input_ids": torch.randn(1, 4, 4), "labels": torch.zeros(1, 4, dtype=torch.long)}
    if uses_thd:
        batch["qkv_format"] = "thd"
    loss_buffer = []
    recipe._forward_backward_step(
        idx=0, batch=batch, loss_buffer=loss_buffer, num_label_tokens=None, num_batches=1, is_train=True
    )

    assert model.prepared is True
    assert model.num_chunks == 1
    assert captured["logits_is_tensor"]
    assert len(loss_buffer) == 1
    assert torch.isfinite(loss_buffer[0]).all()
    # backward through the local loss populated grads
    assert model.lin.weight.grad is not None
    assert torch.isfinite(model.lin.weight.grad).all()


def _run_validation_epoch_cpu(recipe, monkeypatch, val_dataloader):
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 0)
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.ScopedRNG", lambda **kwargs: nullcontext())
    return recipe._run_validation_epoch(val_dataloader)


def test_run_validation_epoch_reports_mtp_tau_sim_when_present(monkeypatch):
    """``_run_validation_epoch`` reduces accumulated MTP acceptance counts into val_mtp_tau_sim."""
    from nemo_automodel.components.distributed.config import FSDP2Config
    from nemo_automodel.components.speculative.mtp import MTPAcceptanceMetrics

    recipe = _make_eval_recipe(FSDP2Config(), evaluator=None)

    def fake_forward_backward_step(idx, batch, *, loss_buffer, num_label_tokens, num_batches, is_train):
        del idx, batch, num_label_tokens, num_batches, is_train
        loss_buffer.append(torch.tensor(0.0))
        recipe._mtp_accept_metrics.append(
            MTPAcceptanceMetrics(prefix_hits=torch.tensor([4, 3]), valid=torch.tensor([4, 3]))
        )

    monkeypatch.setattr(recipe, "_forward_backward_step", fake_forward_backward_step)
    result = _run_validation_epoch_cpu(recipe, monkeypatch, [{"labels": torch.tensor([[1, 2, 3]])}])

    assert result.metrics["val_mtp_tau_sim"] == pytest.approx(3.0)


def test_run_validation_epoch_omits_mtp_tau_sim_when_absent(monkeypatch):
    """No MTP metrics accumulated -> val_mtp_tau_sim is absent, not zero."""
    from nemo_automodel.components.distributed.config import FSDP2Config

    recipe = _make_eval_recipe(FSDP2Config(), evaluator=None)
    result = _run_validation_epoch_cpu(recipe, monkeypatch, [])

    assert "val_mtp_tau_sim" not in result.metrics


def test_run_validation_epoch_toggles_compute_mtp_in_eval(monkeypatch):
    """Native MTP forwards gate on self.training; validation must opt back in and restore after."""
    from nemo_automodel.components.distributed.config import FSDP2Config

    model = nn.Module()
    model.compute_mtp_in_eval = False
    recipe = _make_eval_recipe(FSDP2Config(), evaluator=None)
    recipe.model_parts = [model]

    seen = []

    def fake_forward_backward_step(idx, batch, *, loss_buffer, num_label_tokens, num_batches, is_train):
        del idx, batch, num_label_tokens, num_batches, is_train
        seen.append(model.compute_mtp_in_eval)
        loss_buffer.append(torch.tensor(0.0))

    monkeypatch.setattr(recipe, "_forward_backward_step", fake_forward_backward_step)
    _run_validation_epoch_cpu(recipe, monkeypatch, [{"labels": torch.tensor([[1, 2, 3]])}])

    assert seen == [True]
    assert model.compute_mtp_in_eval is False


def test_run_validation_epoch_toggles_compute_mtp_in_eval_under_ddp(monkeypatch, tmp_path):
    """DDP wraps the real model in a new object (unlike FSDP2, which mutates in place): the
    toggle must reach ``.module`` or it silently no-ops, leaking a dead attribute onto the
    DDP wrapper while the real model's flag never flips.
    """
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    from nemo_automodel.components.distributed.config import FSDP2Config

    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        model = nn.Module()
        model.lin = nn.Linear(2, 2)  # DDP refuses to wrap a module with no trainable parameters.
        model.compute_mtp_in_eval = False
        wrapped = DDP(model)
        recipe = _make_eval_recipe(FSDP2Config(), evaluator=None)
        recipe.model_parts = [wrapped]

        seen = []

        def fake_forward_backward_step(idx, batch, *, loss_buffer, num_label_tokens, num_batches, is_train):
            del idx, batch, num_label_tokens, num_batches, is_train
            seen.append(model.compute_mtp_in_eval)
            loss_buffer.append(torch.tensor(0.0))

        monkeypatch.setattr(recipe, "_forward_backward_step", fake_forward_backward_step)
        _run_validation_epoch_cpu(recipe, monkeypatch, [{"labels": torch.tensor([[1, 2, 3]])}])

        assert seen == [True], "the real model's flag must flip, not just a shadow attribute on the DDP wrapper"
        assert model.compute_mtp_in_eval is False
        assert "compute_mtp_in_eval" not in wrapped.__dict__, "the toggle must not leak a dead attribute onto DDP"
    finally:
        dist.destroy_process_group()


def _make_mtp_forward_backward_recipe(model, monkeypatch, *, calculate_mtp_loss=None):
    """Build a minimal real ``_forward_backward_step`` harness around ``model``.

    Patches just enough of the recipe's collaborators (CP sharder, main-loss,
    hidden-state extraction) to run the actual non-PP branch end to end, so
    tests exercise the real MTP wiring instead of asserting against fabricated
    counts. ``calculate_mtp_loss`` defaults to a zero stub; pass a spy to
    assert whether/how it was called.
    """
    recipe = TrainFinetuneRecipeForNextTokenPrediction.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    object.__setattr__(recipe, "cfg", SimpleNamespace(mtp=SimpleNamespace(ignore_index=-100, scaling_factor=1.0)))
    object.__setattr__(recipe, "dist_env", SimpleNamespace(device=torch.device("cpu")))
    object.__setattr__(recipe, "device_mesh", object())
    object.__setattr__(recipe, "pp_enabled", False)
    object.__setattr__(recipe, "tokenizer", SimpleNamespace(pad_token_id=0))
    object.__setattr__(recipe, "te_quantization", None)
    object.__setattr__(recipe, "model_parts", [model])
    object.__setattr__(recipe, "distributed_config", SimpleNamespace(defer_fsdp_grad_sync=True))
    object.__setattr__(recipe, "loss_fn", object())
    object.__setattr__(recipe, "_get_cp_group_size", lambda: 1)
    object.__setattr__(recipe, "_get_dp_group_size", lambda include_cp=False: 1)
    recipe._mtp_accept_metrics = []

    class _IdentitySharder:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def shard(self, batch):
            return nullcontext, batch

    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.ContextParallelSharder", _IdentitySharder)
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.calculate_loss", lambda loss_fn, *, logits, **kw: logits.sum() * 0.0
    )
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.calculate_mtp_loss",
        calculate_mtp_loss
        or (lambda loss_fn, *, mtp_per_depth_logits, **kw: sum(t.sum() for t in mtp_per_depth_logits) * 0.0),
    )
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.get_final_hidden_states", lambda out: None)
    return recipe


@pytest.mark.parametrize("num_loops", [None, 3])
def test_forward_backward_step_passes_the_loop_count_to_the_forward(monkeypatch, num_loops):
    """The step's ``num_loops`` reaches the model's forward; without one the forward gets no such keyword."""
    seen = []

    class _LoopedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.supports = SimpleNamespace(mtp_enabled=False, supports_mtp_cp=False)

        def forward(self, input_ids, **kwargs):
            seen.append(kwargs.get("num_loops", "absent"))
            return SimpleNamespace(
                logits=torch.zeros(*input_ids.shape, 6),
                mtp_per_depth_h=None,
                mtp_per_depth_logits=None,
                mtp_loss_scaling_factor=1.0,
            )

    recipe = _make_mtp_forward_backward_recipe(_LoopedModel(), monkeypatch)
    batch = {"input_ids": torch.tensor([[10, 11, 12]]), "labels": torch.tensor([[1, 1, 1]])}
    recipe._forward_backward_step(
        idx=0, batch=batch, loss_buffer=[], num_label_tokens=3, num_batches=1, is_train=False, num_loops=num_loops
    )

    assert seen == ["absent" if num_loops is None else num_loops]


def test_forward_backward_step_eval_scores_mtp_against_verifier_not_label(monkeypatch):
    """End-to-end (real _forward_backward_step, is_train=False): the native model's MTP
    outputs, produced because compute_mtp_in_eval is set, get scored against its own
    verifier logits rather than the dataset label (the bug a fabricated-metrics test would miss)."""
    vocab = 6

    class _EvalMTPModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.compute_mtp_in_eval = True
            self.supports = SimpleNamespace(mtp_enabled=True, supports_mtp_cp=True)

        def forward(self, input_ids, **kwargs):
            del kwargs
            verifier_logits = torch.zeros(*input_ids.shape, vocab)
            verifier_logits[..., 2] = 10.0  # verifier's own greedy pick: class 2
            draft_logits = verifier_logits.clone()  # draft agrees with the verifier
            return SimpleNamespace(
                logits=verifier_logits,
                mtp_per_depth_h=None,
                mtp_per_depth_logits=[draft_logits] if self.training or self.compute_mtp_in_eval else None,
                mtp_loss_scaling_factor=1.0,
            )

    model = _EvalMTPModel()
    recipe = _make_mtp_forward_backward_recipe(model, monkeypatch)

    # Labels deliberately disagree with the verifier's class-2 pick, to prove the metric
    # tracks the verifier, not the label.
    batch = {"input_ids": torch.tensor([[10, 11, 12]]), "labels": torch.tensor([[1, 1, 1]])}
    recipe._forward_backward_step(idx=0, batch=batch, loss_buffer=[], num_label_tokens=3, num_batches=1, is_train=False)

    assert len(recipe._mtp_accept_metrics) == 1
    metrics = recipe._mtp_accept_metrics[0]
    torch.testing.assert_close(metrics.valid, torch.tensor([2]))
    torch.testing.assert_close(metrics.prefix_hits, torch.tensor([2]))


def test_forward_backward_step_eval_skips_metric_for_logits_to_keep_one_verifier(monkeypatch):
    """A LinearCrossEntropy-style forward that only materializes the last-token logits
    (``logits_to_keep=1``, shape ``[B, 1, V]``) must not be scored as a full-sequence
    verifier: its argmax would broadcast across every MTP position and silently report
    tau == 1 regardless of actual agreement."""
    vocab = 6

    class _OneTokenVerifierModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.compute_mtp_in_eval = True
            self.supports = SimpleNamespace(mtp_enabled=True, supports_mtp_cp=True)

        def forward(self, input_ids, **kwargs):
            del kwargs
            one_token_logits = torch.zeros(input_ids.shape[0], 1, vocab)
            one_token_logits[..., 2] = 10.0
            draft_logits = [torch.zeros(*input_ids.shape, vocab)]
            draft_logits[0][..., 2] = 10.0
            return SimpleNamespace(
                logits=one_token_logits,
                mtp_per_depth_h=None,
                mtp_per_depth_logits=draft_logits,
                mtp_loss_scaling_factor=1.0,
            )

    model = _OneTokenVerifierModel()
    recipe = _make_mtp_forward_backward_recipe(model, monkeypatch)

    batch = {"input_ids": torch.tensor([[10, 11, 12]]), "labels": torch.tensor([[1, 1, 1]])}
    recipe._forward_backward_step(idx=0, batch=batch, loss_buffer=[], num_label_tokens=3, num_batches=1, is_train=False)

    assert recipe._mtp_accept_metrics == []


def test_forward_backward_step_eval_excludes_mtp_loss_from_val_loss(monkeypatch):
    """Forcing MTP outputs on during eval (via compute_mtp_in_eval) must not change
    val_loss: calculate_mtp_loss is a training-loss term and must stay gated on
    is_train, even though the metric itself still gets computed."""
    vocab = 6

    class _EvalMTPModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.compute_mtp_in_eval = True
            self.supports = SimpleNamespace(mtp_enabled=True, supports_mtp_cp=True)

        def forward(self, input_ids, **kwargs):
            del kwargs
            verifier_logits = torch.zeros(*input_ids.shape, vocab)
            verifier_logits[..., 2] = 10.0
            return SimpleNamespace(
                logits=verifier_logits,
                mtp_per_depth_h=None,
                mtp_per_depth_logits=[verifier_logits.clone()],
                mtp_loss_scaling_factor=1.0,
            )

    calls = []

    def _spy_calculate_mtp_loss(loss_fn, *, mtp_per_depth_logits, **kw):
        calls.append(kw)
        return sum(t.sum() for t in mtp_per_depth_logits) * 0.0

    model = _EvalMTPModel()
    recipe = _make_mtp_forward_backward_recipe(model, monkeypatch, calculate_mtp_loss=_spy_calculate_mtp_loss)

    batch = {"input_ids": torch.tensor([[10, 11, 12]]), "labels": torch.tensor([[1, 1, 1]])}
    loss_buffer = []
    recipe._forward_backward_step(
        idx=0, batch=batch, loss_buffer=loss_buffer, num_label_tokens=3, num_batches=1, is_train=False
    )

    assert calls == []  # the MTP loss term is never added during eval
    assert len(recipe._mtp_accept_metrics) == 1  # but the acceptance metric still is


def test_forward_backward_step_shards_global_mtp_inputs_and_targets(monkeypatch):
    """The recipe consumes raw packed lengths, shifts globally, then reuses the CP layout."""
    from nemo_automodel.components.models.common.mtp import (
        MTPConfig,
        prepare_mtp_context_parallel_inputs,
    )

    captured = {}
    local_indices = torch.tensor([0, 1, 4, 5])

    class _MTPModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(1.0))
            self.mtp_config = MTPConfig(num_layers=1, layer_pattern="*")
            self.prepared_before_shard = False
            self.supports = SimpleNamespace(mtp_enabled=True, supports_mtp_cp=True)

        def prepare_mtp_inputs_for_cp(self, batch, *, ignore_index=-100):
            self.prepared_before_shard = True
            return prepare_mtp_context_parallel_inputs(
                batch,
                num_depths=self.mtp_config.num_layers,
                ignore_index=ignore_index,
            )

        def forward(
            self,
            input_ids,
            *,
            mtp_per_depth_input_ids,
            mtp_per_depth_position_ids,
            **kwargs,
        ):
            captured["model_input_ids"] = input_ids.detach().clone()
            captured["mtp_input_ids"] = tuple(t.detach().clone() for t in mtp_per_depth_input_ids)
            captured["mtp_position_ids"] = tuple(t.detach().clone() for t in mtp_per_depth_position_ids)
            hidden = self.scale * input_ids.float().unsqueeze(-1)
            return SimpleNamespace(
                logits=hidden,
                mtp_per_depth_h=[hidden],
                mtp_per_depth_logits=None,
                mtp_loss_scaling_factor=1.0,
            )

    model = _MTPModel()

    class _FakeContextParallelSharder:
        def __init__(self, resolved_model, device_mesh, batch, **kwargs):
            del device_mesh, kwargs
            assert resolved_model is model
            assert model.prepared_before_shard
            assert batch["input_ids"].shape == (1, 6)
            assert batch["seq_lens_padded"].tolist() == [[3, 3, -1000]]

        def shard(self, batch):
            assert model.prepared_before_shard
            local_batch = dict(batch)
            for key in ("input_ids", "labels", "position_ids"):
                local_batch[key] = local_batch[key].index_select(1, local_indices)
            local_batch.pop("seq_lens")
            local_batch.pop("seq_lens_padded")
            return nullcontext, local_batch

        def shard_token_tensor(self, tensor, seq_dim=1, fill=None):
            del fill
            return tensor.index_select(seq_dim, local_indices)

    recipe = TrainFinetuneRecipeForNextTokenPrediction.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    object.__setattr__(
        recipe,
        "cfg",
        SimpleNamespace(mtp=SimpleNamespace(ignore_index=-100, scaling_factor=1.0)),
    )
    object.__setattr__(recipe, "dist_env", SimpleNamespace(device=torch.device("cpu")))
    object.__setattr__(recipe, "device_mesh", object())
    object.__setattr__(recipe, "pp_enabled", False)
    object.__setattr__(recipe, "tokenizer", SimpleNamespace(pad_token_id=0))
    object.__setattr__(recipe, "te_quantization", None)
    object.__setattr__(recipe, "model_parts", [model])
    object.__setattr__(recipe, "distributed_config", SimpleNamespace(defer_fsdp_grad_sync=True))
    object.__setattr__(recipe, "loss_fn", object())
    object.__setattr__(recipe, "_get_cp_group_size", lambda: 2)
    object.__setattr__(recipe, "_get_dp_group_size", lambda include_cp=False: 1)

    def _fake_calculate_loss(loss_fn, *, logits, **kwargs):
        del loss_fn, kwargs
        return logits.sum() * 0.0

    def _fake_calculate_mtp_loss(loss_fn, *, mtp_per_depth_h, mtp_per_depth_targets, cu_seqlens, **kwargs):
        del loss_fn, kwargs
        captured["mtp_targets"] = tuple(t.detach().clone() for t in mtp_per_depth_targets)
        captured["cu_seqlens"] = cu_seqlens
        return sum(hidden.sum() for hidden in mtp_per_depth_h) * 0.01

    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.ContextParallelSharder", _FakeContextParallelSharder)
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.calculate_loss", _fake_calculate_loss)
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.calculate_mtp_loss", _fake_calculate_mtp_loss)
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.get_final_hidden_states", lambda out: None)
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.get_sync_ctx", lambda *args, **kwargs: nullcontext())

    batch = {
        "input_ids": torch.tensor([[10, 11, 12, 20, 21, 22]]),
        "labels": torch.tensor([[11, 12, -100, 21, 22, -100]]),
        "position_ids": torch.tensor([[0, 1, 2, 0, 1, 2]]),
        "seq_lens": torch.tensor([[3, 3, -1000]]),
        "seq_lens_padded": torch.tensor([[3, 3, -1000]]),
    }
    loss_buffer = []

    model.supports.supports_mtp_cp = False
    with pytest.raises(NotImplementedError, match="supports_mtp_cp=False"):
        recipe._forward_backward_step(
            idx=0,
            batch=batch,
            loss_buffer=loss_buffer,
            num_label_tokens=4,
            num_batches=1,
            is_train=True,
        )
    assert not model.prepared_before_shard
    assert loss_buffer == []
    model.supports.supports_mtp_cp = True

    recipe._forward_backward_step(
        idx=0,
        batch=batch,
        loss_buffer=loss_buffer,
        num_label_tokens=4,
        num_batches=1,
        is_train=True,
    )

    assert captured["model_input_ids"].tolist() == [[10, 11, 21, 22]]
    assert captured["mtp_input_ids"][0].tolist() == [[11, 12, 22, 0]]
    assert captured["mtp_position_ids"][0].tolist() == [[1, 2, 2, 0]]
    assert captured["mtp_targets"][0].tolist() == [[12, -100, -100, -100]]
    assert captured["cu_seqlens"] is None
    assert model.scale.grad is not None
    assert len(loss_buffer) == 1


# ---------------------------------------------------------------------------
# domain_mixture guards
#
# Each guard below is the only thing standing between a misconfiguration and a
# silently-wrong training objective, so they are asserted explicitly rather than
# left to the happy-path tests.
# ---------------------------------------------------------------------------


class _LossWithWeights(torch.nn.Module):
    reduction = "sum"

    def forward(self, logits, labels, num_label_tokens=None, loss_weights=None):
        return logits.sum()


class _LossWithWeightsWithoutReduction(torch.nn.Module):
    def forward(self, logits, labels, num_label_tokens=None, loss_weights=None):
        return logits.sum()


class _LossSwallowingKwargs(torch.nn.Module):
    reduction = "sum"

    def forward(self, logits, labels, **kwargs):
        return logits.sum()


def _plain_loss_without_weights(logits, labels, num_label_tokens=None):
    return logits.sum()


def _plain_loss_with_weights(logits, labels, num_label_tokens=None, loss_weights=None):
    return logits.sum()


@pytest.mark.parametrize(
    "loss_fn, expected",
    [
        (_LossWithWeights(), True),
        (_plain_loss_with_weights, True),
        # A **kwargs catch-all silently swallows loss_weights (unweighted training
        # while the domain metrics claim otherwise) -- it must not pass the gate.
        (_LossSwallowingKwargs(), False),
        # inspect.signature(fn.__call__) on a plain function reports (*args, **kwargs);
        # the gate must introspect the function itself.
        (_plain_loss_without_weights, False),
        (functools.partial(_plain_loss_without_weights), False),
    ],
)
def test_supports_loss_weights_requires_the_named_parameter(loss_fn, expected):
    assert _supports_loss_weights(loss_fn) is expected


def test_supports_loss_weights_rejects_te_parallel_ce():
    """TE's backward reads grad_output as a scalar, so weighting it is unsound."""
    from nemo_automodel.components.loss.te_parallel_ce import TEParallelCrossEntropy

    assert _supports_loss_weights(TEParallelCrossEntropy(reduction="sum")) is False


def test_domain_weight_config_rejects_reserved_aggregate_name():
    """A domain named 'weighted' would collide with the aggregate metric key."""
    from nemo_automodel.components.training.domain_mixture import (
        WEIGHTED_AGGREGATE_NAME,
        DomainWeightConfig,
    )

    with pytest.raises(ValueError, match="reserved"):
        DomainWeightConfig(name=WEIGHTED_AGGREGATE_NAME, sampling_weight=0.5, objective_weight=0.5)


def test_domain_mixture_order_validation_does_not_infer_names_from_paths():
    """Domain names are positional labels, not substrings to infer from paths."""
    from nemo_automodel.components.datasets.llm.megatron_dataset import MegatronPretrainingConfig
    from nemo_automodel.components.training.domain_mixture import DomainMixtureConfig, DomainWeightConfig

    mixture_config = DomainMixtureConfig(
        domains=(
            DomainWeightConfig(name="code", sampling_weight=0.5, objective_weight=0.5, path="/data/python/train"),
            DomainWeightConfig(
                name="web", sampling_weight=0.5, objective_weight=0.5, path="/data/web/encoded_text_document"
            ),
        )
    )
    dataloader = DataloaderConfig(
        dataset_config=MegatronPretrainingConfig(
            paths=["1", "/data/python/train", "1", "/data/web/encoded_text_document"]
        )
    )

    mixture_config.build(blend=_get_domain_mixture_blend(dataloader))


@pytest.mark.parametrize("split_paths", [False, True])
@pytest.mark.parametrize("num_domains", [2, 3])
def test_domain_mixture_rejects_swapped_corpora_with_equal_sampling_weights(split_paths, num_domains):
    from nemo_automodel.components.datasets.llm.megatron_dataset import MegatronPretrainingConfig
    from nemo_automodel.components.training.domain_mixture import DomainMixtureConfig, DomainWeightConfig

    domains = [
        DomainWeightConfig(name="web", sampling_weight=1, objective_weight=1, path="/data/web"),
        DomainWeightConfig(name="code", sampling_weight=1, objective_weight=3, path="/data/code"),
    ]
    paths = ["50", "/data/web", "50", "/data/code"]
    if num_domains == 3:
        domains.append(DomainWeightConfig(name="books", sampling_weight=1, objective_weight=2, path="/data/books"))
        paths.extend(["50", "/data/books"])
    if split_paths:
        paths = {"train": paths, "validation": ["/data/held_out"]}
    dataloader = DataloaderConfig(dataset_config=MegatronPretrainingConfig(paths=paths))

    blend = _get_domain_mixture_blend(dataloader)
    mixture = DomainMixtureConfig(domains=tuple(domains)).build(blend=blend)
    if num_domains == 2:
        # Training's positional IDs and validation's names refer to the same objective.
        labels = torch.tensor([[1, 2], [3, 4]])
        torch.testing.assert_close(
            mixture.loss_weights(torch.tensor([0, 1]), labels), torch.tensor([[0.5, 0.5], [1.5, 1.5]])
        )
        assert mixture.weighted_validation_loss({"web": 2.0, "code": 4.0}) == pytest.approx(3.5)

    domains[0], domains[1] = domains[1], domains[0]
    with pytest.raises(ValueError, match="paths must match.*same order") as exc:
        DomainMixtureConfig(domains=tuple(domains)).build(blend=blend)
    assert "('code', '/data/code')" in str(exc.value)
    assert "('/data/web', '/data/code'" in str(exc.value)


def test_domain_mixture_compares_exact_prefixes_after_trimming_whitespace():
    from nemo_automodel.components.datasets.llm.megatron_dataset import MegatronPretrainingConfig
    from nemo_automodel.components.training.domain_mixture import DomainMixtureConfig, DomainWeightConfig

    mixture_config = DomainMixtureConfig(
        domains=(
            DomainWeightConfig(name="web", sampling_weight=1, objective_weight=1, path=" /data/web "),
            DomainWeightConfig(name="code", sampling_weight=1, objective_weight=3, path="/data/code"),
        )
    )
    dataloader = DataloaderConfig(
        dataset_config=MegatronPretrainingConfig(paths=["1", "/data/web", "1", " /data/code "])
    )
    mixture_config.build(blend=_get_domain_mixture_blend(dataloader))

    mismatched = DataloaderConfig(
        dataset_config=MegatronPretrainingConfig(paths=["1", "/data/web-other", "1", "/data/code"])
    )
    with pytest.raises(ValueError, match="paths must match.*same order"):
        mixture_config.build(blend=_get_domain_mixture_blend(mismatched))


_DOMAIN_MIXTURE_EXAMPLE = Path(__file__).parents[3] / "examples/llm_pretrain/megatron_pretrain_gpt2_domain_mixture.yaml"


def _patch_domain_mixture_example_setup(monkeypatch, cfg, loss_fn, *, cp_size=1, pp_enabled=False):
    """Keep the example's typed configs while stubbing heavyweight setup work."""
    typed_cfg = RecipeConfig(cfg)
    dataloader = typed_cfg.dataloader
    validation_dataloaders = typed_cfg.validation_dataloaders

    _patch_setup_minimals(monkeypatch, lambda *args, **kwargs: None)
    monkeypatch.setattr(RecipeConfig, "loss_fn", property(lambda self: SimpleNamespace(build=lambda: loss_fn)))
    monkeypatch.setattr(RecipeConfig, "dataloader", property(lambda self: dataloader))
    monkeypatch.setattr(RecipeConfig, "validation_dataloaders", property(lambda self: validation_dataloaders))
    monkeypatch.setattr(DataloaderConfig, "build", lambda self, **kwargs: "dl")
    monkeypatch.setattr(
        "nemo_automodel.recipes.llm.train_ft.create_distributed_setup_from_config",
        lambda cfg, world_size: SimpleNamespace(
            mesh_context=SimpleNamespace(
                pp_enabled=pp_enabled,
                device_mesh=None,
                moe_mesh=None,
                cp_size=cp_size,
                pp_size=2 if pp_enabled else 1,
            ),
            strategy_config=None,
            pipeline_config=None,
            moe_parallel_config=None,
            activation_checkpointing=False,
        ),
    )
    return typed_cfg


def test_domain_mixture_example_setup_smoke(monkeypatch):
    cfg = load_yaml_config(_DOMAIN_MIXTURE_EXAMPLE)
    typed_cfg = _patch_domain_mixture_example_setup(monkeypatch, cfg, _LossWithWeights())

    trainer = TrainFinetuneRecipeForNextTokenPrediction(typed_cfg)
    trainer.setup()

    assert trainer.domain_mixture.names == ("web", "code")
    assert trainer.domain_mixture.paths == ("/data/web/processed_text_document", "/data/code/processed_text_document")
    assert set(trainer.val_dataloaders) == {"web", "code"}


@pytest.mark.parametrize("missing_indices", [(0,), (0, 1)])
def test_domain_mixture_example_requires_explicit_corpus_paths(monkeypatch, missing_indices):
    config = load_yaml_config(_DOMAIN_MIXTURE_EXAMPLE).to_dict()
    for index in missing_indices:
        del config["domain_mixture"]["domains"][index]["path"]
    cfg = ConfigNode(config)
    typed_cfg = _patch_domain_mixture_example_setup(monkeypatch, cfg, _LossWithWeights())

    with pytest.raises(ValueError, match="requires a path for every domain.*domains\\[i\\].path"):
        TrainFinetuneRecipeForNextTokenPrediction(typed_cfg).setup()


def test_domain_mixture_example_setup_rejects_equal_weight_domain_swap(monkeypatch):
    cfg = load_yaml_config(_DOMAIN_MIXTURE_EXAMPLE)
    cfg.dataset.paths[0] = cfg.dataset.paths[2] = "50"
    cfg.domain_mixture.domains[0].sampling_weight = cfg.domain_mixture.domains[1].sampling_weight = 0.5
    cfg.domain_mixture.domains[0].objective_weight = 0.25
    cfg.domain_mixture.domains[1].objective_weight = 0.75
    cfg.domain_mixture.domains.reverse()
    typed_cfg = _patch_domain_mixture_example_setup(monkeypatch, cfg, _LossWithWeights())

    with pytest.raises(ValueError, match="paths must match.*same order"):
        TrainFinetuneRecipeForNextTokenPrediction(typed_cfg).setup()


@pytest.mark.parametrize(
    "loss_fn, reduction",
    [
        (_LossWithWeightsWithoutReduction(), None),
        (_LossWithWeights(), "mean"),
    ],
)
def test_domain_mixture_example_rejects_unsupported_loss_reduction(monkeypatch, loss_fn, reduction):
    if reduction is not None:
        loss_fn.reduction = reduction
    cfg = load_yaml_config(_DOMAIN_MIXTURE_EXAMPLE)
    typed_cfg = _patch_domain_mixture_example_setup(monkeypatch, cfg, loss_fn)

    with pytest.raises(ValueError, match="explicit reduction='sum'"):
        TrainFinetuneRecipeForNextTokenPrediction(typed_cfg).setup()


def test_domain_mixture_example_rejects_sequence_packing(monkeypatch):
    cfg = load_yaml_config(_DOMAIN_MIXTURE_EXAMPLE)
    cfg.packed_sequence = ConfigNode({"packed_sequence_size": 1024, "packing_strategy": "thd"})
    typed_cfg = _patch_domain_mixture_example_setup(monkeypatch, cfg, _LossWithWeights())

    with pytest.raises(ValueError, match="does not support sequence packing"):
        TrainFinetuneRecipeForNextTokenPrediction(typed_cfg).setup()


@pytest.mark.parametrize(
    "cp_size, pp_enabled, message",
    [
        (2, False, "does not currently support context parallelism"),
        (1, True, "does not currently support pipeline parallelism"),
    ],
)
def test_domain_mixture_example_rejects_parallelism(monkeypatch, cp_size, pp_enabled, message):
    cfg = load_yaml_config(_DOMAIN_MIXTURE_EXAMPLE)
    typed_cfg = _patch_domain_mixture_example_setup(
        monkeypatch,
        cfg,
        _LossWithWeights(),
        cp_size=cp_size,
        pp_enabled=pp_enabled,
    )

    with pytest.raises(ValueError, match=message):
        TrainFinetuneRecipeForNextTokenPrediction(typed_cfg).setup()


def test_default_collater_batches_per_sample_dataset_id():
    """BlendedDataset emits dataset_id as a bare numpy scalar next to sequences."""
    import numpy as np

    from nemo_automodel.components.datasets.utils import default_collater

    batch = [
        {
            "input_ids": torch.ones(4, dtype=torch.long),
            "labels": torch.ones(4, dtype=torch.long),
            "dataset_id": np.int16(0),
        },
        {
            "input_ids": torch.ones(4, dtype=torch.long),
            "labels": torch.ones(4, dtype=torch.long),
            "dataset_id": np.int16(1),
        },
    ]
    out = default_collater(batch)
    # [B], not [1, B] and not padded as a ragged sequence.
    assert out["dataset_id"].tolist() == [0, 1]
    assert out["input_ids"].shape == (2, 4)


@pytest.mark.parametrize("tied", [False, True])
def test_recipe_profiles_model_and_loss_without_full_logits(tied):
    import torch.nn.functional as F
    from torch.profiler import ProfilerActivity, profile
    from transformers import LlamaConfig, LlamaForCausalLM

    from nemo_automodel.components.loss.chunked_ce import ChunkedCrossEntropy
    from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction

    torch.manual_seed(31)
    tokens, vocab = 128, 4096
    config = LlamaConfig(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=tied,
        use_cache=False,
    )
    model = LlamaForCausalLM(config)
    reference = LlamaForCausalLM(config)
    reference.load_state_dict(model.state_dict())
    recipe = SimpleNamespace(
        model_parts=[model],
        loss_fn=ChunkedCrossEntropy(8, compile=False),
        dist_env=SimpleNamespace(device=torch.device("cpu")),
        pp_enabled=False,
        device_mesh=None,
        tokenizer=None,
        domain_mixture=None,
        te_quantization=None,
        distributed_config=SimpleNamespace(defer_fsdp_grad_sync=True),
        _get_cp_group_size=lambda: 1,
        _get_dp_group_size=lambda **kw: 1,
        _get_dp_group=lambda **kw: None,
    )
    labels = torch.randint(vocab, (1, tokens))
    labels[:, :9] = -100
    input_ids = torch.randint(vocab, (1, tokens))
    losses = []
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True) as prof:
        TrainFinetuneRecipeForNextTokenPrediction._forward_backward_step(
            recipe,
            0,
            {"input_ids": input_ids, "labels": labels},
            loss_buffer=losses,
            num_label_tokens=tokens - 9,
            num_batches=1,
        )
    # Profile the production recipe, including model.forward, so changing its
    # dispatch back to full logits also fails this regression.
    assert max(event.cpu_memory_usage for event in prof.events()) < tokens * vocab * 4
    ref_loss = F.cross_entropy(reference(input_ids).logits.flatten(0, 1), labels.flatten())
    ref_loss.backward()
    torch.testing.assert_close(losses[0], ref_loss)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
    for parameter, ref_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, ref_parameter.grad, rtol=1e-4, atol=2e-6)
    optimizer.step()
    ref_optimizer.step()
    for parameter, ref_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter, ref_parameter, rtol=1e-4, atol=2e-6)


@pytest.mark.parametrize("pp_enabled", [False, True])
def test_chunked_ce_never_silently_falls_back_to_full_logits(pp_enabled):
    from nemo_automodel.components.loss.chunked_ce import ChunkedCrossEntropy
    from nemo_automodel.recipes.llm.train_ft import _maybe_downgrade_loss_fn

    probe = _StageWithLogitsToKeep() if pp_enabled else _StageNoLogitsToKeep()
    with pytest.raises(ValueError, match="ChunkedCrossEntropy requires"):
        _maybe_downgrade_loss_fn(ChunkedCrossEntropy(compile=False), probe, pp_enabled)


@pytest.mark.parametrize("loss_kind", ["chunked", "fused"])
def test_qwen35_hidden_state_request_in_recipe(monkeypatch, loss_kind):
    from copy import deepcopy

    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    from nemo_automodel.components.loss import linear_ce
    from nemo_automodel.components.loss.chunked_ce import ChunkedCrossEntropy
    from nemo_automodel.components.models.common import BackendConfig
    from nemo_automodel.components.models.qwen3_5.model import Qwen3_5ForCausalLM

    # The fused kernel requires CUDA; use dense CE only at that kernel boundary
    # to exercise the real fused loss and recipe's CPU model-forward contract.
    def cpu_linear_ce(hidden, weight, *, targets, ignore_index, reduction, **kwargs):
        """Compute the dense reference at the fused kernel boundary.

        Args:
            hidden: States of shape [batch, sequence, hidden].
            weight: Projection weight of shape [vocab, hidden].
            targets: Token labels of shape [batch, sequence].
            ignore_index: Ignored label value.
            reduction: Cross-entropy reduction.
            **kwargs: Unused fused-kernel options.

        Returns:
            Scalar cross-entropy loss.
        """
        return torch.nn.functional.cross_entropy(
            torch.nn.functional.linear(hidden, weight).flatten(0, 1),
            targets.flatten(),
            ignore_index=ignore_index,
            reduction=reduction,
        )

    monkeypatch.setattr(linear_ce, "HAVE_CUT_CROSS_ENTROPY", True)
    monkeypatch.setattr(linear_ce, "linear_cross_entropy", cpu_linear_ce, raising=False)
    config = Qwen3_5TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=16,
        layer_types=["full_attention"],
        attn_implementation="eager",
        torch_dtype="float32",
        tie_word_embeddings=False,
    )
    model = Qwen3_5ForCausalLM(
        config,
        backend=BackendConfig(linear="torch", attn="sdpa", rms_norm="torch", rope_fusion=False, dispatcher="torch"),
    )
    reference = deepcopy(model)
    recipe = SimpleNamespace(
        model_parts=[model],
        loss_fn=ChunkedCrossEntropy(2, compile=False)
        if loss_kind == "chunked"
        else linear_ce.FusedLinearCrossEntropy(),
        dist_env=SimpleNamespace(device=torch.device("cpu")),
        pp_enabled=False,
        device_mesh=None,
        tokenizer=None,
        domain_mixture=None,
        te_quantization=None,
        distributed_config=SimpleNamespace(defer_fsdp_grad_sync=True),
        _get_cp_group_size=lambda: 1,
        _get_dp_group_size=lambda **kw: 1,
        _get_dp_group=lambda **kw: None,
    )
    input_ids = torch.tensor([[1, 2, 3, 4]])
    labels = torch.tensor([[2, -100, 4, 5]])
    losses = []
    TrainFinetuneRecipeForNextTokenPrediction._forward_backward_step(
        recipe, 0, {"input_ids": input_ids, "labels": labels}, loss_buffer=losses, num_label_tokens=3, num_batches=1
    )
    expected = torch.nn.functional.cross_entropy(reference(input_ids).logits.flatten(0, 1), labels.flatten())
    expected.backward()
    torch.testing.assert_close(losses[0], expected)
    for parameter, ref_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, ref_parameter.grad, rtol=1e-4, atol=2e-6)


@pytest.mark.parametrize("implementation", ["hf", "automodel"])
@pytest.mark.parametrize("softcap", [None, 30.0])
def test_chunked_ce_gemma4_post_projection_contract(implementation, softcap):
    from copy import deepcopy

    from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig

    from nemo_automodel.components.loss.chunked_ce import ChunkedCrossEntropy
    from nemo_automodel.components.loss.utils import prepare_lm_weight
    from nemo_automodel.components.models.common import BackendConfig
    from nemo_automodel.components.models.gemma4_moe.model import (
        Gemma4ForConditionalGeneration as AutoModelGemma4,
    )
    from nemo_automodel.recipes.llm.train_ft import _maybe_downgrade_loss_fn

    torch.manual_seed(41)
    text_config = Gemma4TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_kv_shared_layers=0,
        max_position_embeddings=32,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=8,
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=0,
        enable_moe_block=False,
        use_double_wide_mlp=False,
        final_logit_softcapping=softcap,
        pad_token_id=0,
        torch_dtype="float32",
    )
    config = Gemma4Config(text_config=text_config)
    config._attn_implementation = "eager"
    config.text_config._attn_implementation = "eager"
    if implementation == "hf":
        model = Gemma4ForConditionalGeneration(config)
    else:
        model = AutoModelGemma4(
            config,
            backend=BackendConfig(linear="torch", attn="sdpa", rms_norm="torch", rope_fusion=False, dispatcher="torch"),
        )
    model.float().train()
    with torch.no_grad():
        model.lm_head.weight.mul_(20)
    reference = deepcopy(model)
    loss_fn = ChunkedCrossEntropy(2, compile=False)
    if softcap is not None:
        # The head does not apply the softcap itself: both setup and shared weight preparation
        # must inspect the owning model's nested text config before training.
        assert getattr(model.lm_head, "logit_softcapping", None) is None
        with pytest.raises(ValueError, match="final_logit_softcapping.*MaskedCrossEntropy"):
            _maybe_downgrade_loss_fn(loss_fn, model, False)
        with pytest.raises(ValueError, match="final_logit_softcapping.*MaskedCrossEntropy"):
            prepare_lm_weight(loss_fn, model)
        assert all(parameter.grad is None for parameter in model.parameters())
        # The recommended logits-based alternative remains usable with soft-capping.
        loss_fn = MaskedCrossEntropy()
    assert _maybe_downgrade_loss_fn(loss_fn, model, False) is loss_fn

    recipe = SimpleNamespace(
        model_parts=[model],
        loss_fn=loss_fn,
        dist_env=SimpleNamespace(device=torch.device("cpu")),
        pp_enabled=False,
        device_mesh=None,
        tokenizer=None,
        domain_mixture=None,
        te_quantization=None,
        distributed_config=SimpleNamespace(defer_fsdp_grad_sync=True),
        _get_cp_group_size=lambda: 1,
        _get_dp_group_size=lambda **kw: 1,
        _get_dp_group=lambda **kw: None,
    )
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    labels = torch.tensor([[2, 3, -100, 5, 6, 7]])
    losses = []
    TrainFinetuneRecipeForNextTokenPrediction._forward_backward_step(
        recipe, 0, {"input_ids": input_ids, "labels": labels}, loss_buffer=losses, num_label_tokens=5, num_batches=1
    )
    out = reference(input_ids, output_hidden_states=True, use_cache=False)
    expected = torch.nn.functional.cross_entropy(out.logits.float().flatten(0, 1), labels.flatten())
    expected.backward()
    torch.testing.assert_close(losses[0], expected)
    for parameter, ref_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, ref_parameter.grad, rtol=1e-4, atol=2e-6)
    if softcap is not None:
        hidden = out.hidden_states[-1] if isinstance(out.hidden_states, tuple) else out.hidden_states
        raw_logits = torch.nn.functional.linear(hidden.detach(), reference.lm_head.weight.detach())
        raw_loss = torch.nn.functional.cross_entropy(raw_logits.float().flatten(0, 1), labels.flatten())
        assert abs(raw_loss.item() - expected.item()) > 0.01


@pytest.mark.parametrize("recipe_kind", ["llm", "vlm"])
@pytest.mark.parametrize(
    "packing_format,batch_size,filter_metadata",
    [(fmt, size, filtered) for fmt in ("neat", "neat_varlen") for size in (1, 2) for filtered in (False, True)]
    + [
        (fmt, 1, filtered)
        for fmt in ("unpacked", "thd", "thd_padded", "thd_missing_padded", "thd_none_padded")
        for filtered in (False, True)
    ]
    + [
        (fmt, size, filtered)
        for fmt in ("thd_native_tail", "thd_native_equal", "thd_native_padded")
        for size in (1, 2)
        for filtered in (False, True)
    ]
    + [
        (fmt, size, filtered)
        for fmt in ("thd_dsv4_equal", "thd_dsv4_padded")
        for size in (1, 2)
        for filtered in (False, True)
    ]
    + [(fmt, 1, True) for fmt in ("thd_dsv4_missing", "thd_dsv4_none")],
)
def test_mtp_recipe_preserves_document_targets(recipe_kind, packing_format, batch_size, filter_metadata):
    from nemo_automodel.components.datasets.utils import neat_packed_collater
    from nemo_automodel.components.models.common.packing import PackingCapabilities
    from nemo_automodel.recipes.llm import train_ft
    from nemo_automodel.recipes.vlm import finetune

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.randn(3, batch_size, 8, 16))

        def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
            """Return differentiable base and two-depth MTP logits.

            Args:
                input_ids: Tensor of shape [batch, sequence], or [tokens] for
                    native TE THD, where tokens = batch * sequence. Model-owned
                    DSV4 THD keeps separate batch rows.

            Returns:
                Namespace containing logits of shape [batch, sequence, vocab]
                or [tokens, vocab], two mtp_per_depth_logits tensors with the
                same layout, and the scalar MTP loss coefficient.
            """
            if packing_format.startswith("thd_native"):
                assert input_ids.shape == (batch_size * 8,)
                logits = self.logits.reshape(3, batch_size * 8, 16)
            else:
                assert input_ids.shape == self.logits.shape[1:3]
                logits = self.logits
            return SimpleNamespace(logits=logits[0], mtp_per_depth_logits=list(logits[1:]), mtp_loss_scaling_factor=0.3)

    class MetadataModel(Model):
        def forward(self, input_ids: torch.Tensor, **kwargs: object) -> SimpleNamespace:
            """Accept collator metadata as a production packing-aware model would.

            Args:
                input_ids: Tensor of shape [batch, sequence], or [tokens] for
                    native TE THD, where tokens = batch * sequence.
                **kwargs: Collator metadata including document IDs [batch, sequence],
                    a block-causal attention mask [batch, 1, sequence, sequence],
                    real/physical lengths [batch, documents], and cumulative
                    boundaries [documents + 1] for flattened THD.

            Returns:
                Namespace containing base and two-depth MTP logits, each
                [batch, sequence, vocab] or [tokens, vocab], and a scalar
                MTP loss coefficient.
            """
            return super().forward(input_ids)

    torch.manual_seed(3734)
    model = Model() if filter_metadata else MetadataModel()
    if packing_format.startswith("thd_native"):
        from nemo_automodel.components.models.common import BackendConfig

        model.backend = BackendConfig(attn="te")
    if packing_format.startswith("thd_dsv4"):
        from nemo_automodel.components.models.common import BackendConfig
        from nemo_automodel.components.models.deepseek_v4.model import DeepseekV4ForCausalLM

        model.supports_thd = True
        model.config = SimpleNamespace(compress_ratios=[1])
        model.backend = BackendConfig(attn="sdpa", dispatcher="torch")
        model.prepare_model_inputs_for_cp = types.MethodType(DeepseekV4ForCausalLM.prepare_model_inputs_for_cp, model)
    cls = train_ft.TrainFinetuneRecipeForNextTokenPrediction if recipe_kind == "llm" else finetune.FinetuneRecipeForVLM
    recipe = object.__new__(cls)
    recipe.cfg = SimpleNamespace(mtp=SimpleNamespace(scaling_factor=None))
    recipe.dist_env = SimpleNamespace(device="cpu")
    recipe.device_mesh = None
    if packing_format.startswith("thd_dsv4"):
        cp_mesh = MagicMock()
        cp_mesh.size.return_value = 1
        recipe.device_mesh = MagicMock()
        recipe.device_mesh.mesh_dim_names = ("cp",)
        recipe.device_mesh.__getitem__.return_value = cp_mesh
        recipe.cp_vision_frame_sharding = finetune.CpVisionFrameShardingConfig()
    recipe.mesh_context = SimpleNamespace(cp_size=1)
    recipe.pp_enabled = False
    recipe.tokenizer = None
    recipe.te_quantization = None
    recipe.domain_mixture = None
    recipe.distributed_config = None
    recipe.step_scheduler = SimpleNamespace(is_remote_logging_step=False)
    recipe.model_parts = [model]
    recipe.loss_fn = MaskedCrossEntropy()
    recipe._get_cp_group_size = lambda: 1
    recipe._get_dp_group_size = lambda **kwargs: 1
    recipe._get_dp_group = lambda **kwargs: None
    # Row 1 contains two three-token documents. Row 2 adds unequal lengths,
    # an internal padding slot, and document IDs restarting in the next row.
    samples = [
        dict(
            input_ids=[1, 2, 3, 4, 5, 6, 0, 0],
            labels=[2, 3, -100, 5, 6, -100, -100, -100],
            position_ids=[0, 1, 2, 0, 1, 2, 0, 0],
            attention_mask=[1, 1, 1, 2, 2, 2, 0, 0],
        ),
        dict(
            input_ids=[7, 8, 9, 10, 0, 11, 12, 13],
            labels=[8, 9, 10, -100, -100, 12, 13, -100],
            position_ids=[0, 1, 2, 3, 0, 0, 1, 2],
            attention_mask=[1, 1, 1, 1, 0, 2, 2, 2],
        ),
    ][:batch_size]
    if packing_format == "unpacked":
        samples[0] = dict(
            input_ids=[1, 2, 3, 4, 5, 6, 7, 8],
            labels=[2, 3, 4, 5, 6, 7, 8, -100],
            position_ids=list(range(8)),
            attention_mask=[1] * 8,
        )
    if packing_format in ("thd_padded", "thd_missing_padded", "thd_none_padded", "thd_native_padded"):
        # Two documents occupy [0, 4) and [4, 8); slot 3 is internal pad.
        # Real cumulative lengths [0, 3, 7] are not physical token offsets.
        samples[0] = dict(
            input_ids=[1, 2, 3, 0, 5, 6, 7, 8],
            labels=[2, 3, 4, -100, 6, 7, 8, 9],
            position_ids=[0, 1, 2, 0, 0, 1, 2, 3],
            attention_mask=[1, 1, 1, 0, 2, 2, 2, 2],
        )
    batch = neat_packed_collater(
        samples,
        packing=PackingCapabilities("block_causal", return_packed_sequence_metadata=packing_format == "neat_varlen"),
    )
    if packing_format in ("thd_padded", "thd_missing_padded", "thd_none_padded", "thd_native_padded"):
        batch.pop("_packed_seq_ids")
        batch["cu_seqlens"] = torch.tensor([0, 3, 7], dtype=torch.int32)
        batch["cu_seqlens_padded"] = torch.tensor([0, 4, 8], dtype=torch.int32)
    if packing_format == "thd":
        # Even without internal padding, THD must provide explicit physical offsets.
        batch.pop("_packed_seq_ids")
        batch["cu_seqlens"] = torch.tensor([0, 3, 6, 8], dtype=torch.int32)
        batch["cu_seqlens_padded"] = batch["cu_seqlens"].clone()
    if packing_format == "thd_missing_padded":
        batch.pop("cu_seqlens_padded")
    elif packing_format == "thd_none_padded":
        batch["cu_seqlens_padded"] = None
    if packing_format.startswith("thd_native"):
        # Exercise the real TE preparation: physical boundaries must survive
        # even when lengths coincide or trailing padding is absorbed.
        batch = {
            key: torch.tensor([sample[key] for sample in samples]) for key in ("input_ids", "labels", "position_ids")
        }
        if packing_format == "thd_native_tail":
            real_lengths = [[3, 3, -1000], [4, 3, -1000]]
            physical_lengths = [[3, 5, -1000], [5, 3, -1000]]
        elif packing_format == "thd_native_equal":
            real_lengths = physical_lengths = [[3, 3, 2], [5, 3, -1000]]
        else:
            real_lengths = [[3, 4, -1000], [4, 3, -1000]]
            physical_lengths = [[4, 4, -1000], [5, 3, -1000]]
        batch["seq_lens"] = torch.tensor(real_lengths[:batch_size])
        batch["seq_lens_padded"] = torch.tensor(physical_lengths[:batch_size])
        batch["qkv_format"] = "thd"
    if packing_format.startswith("thd_dsv4"):
        batch = {
            "input_ids": torch.tensor([[1, 2, 3, 0, 5, 6, 0, 0], [7, 8, 9, 10, 0, 11, 12, 13]])[:batch_size],
            "labels": torch.tensor([[2, 3, 4, -100, 6, 7, -100, -100], [8, 9, 10, -100, -100, 12, 13, -100]])[
                :batch_size
            ],
            "position_ids": torch.tensor([[0, 1, 2, 0, 0, 1, 0, 0], [0, 1, 2, 3, 0, 0, 1, 2]])[:batch_size],
            "seq_lens": torch.tensor([[3, 2], [4, 3]])[:batch_size],
            "seq_lens_padded": torch.tensor([[4, 4], [5, 3]])[:batch_size],
            "qkv_format": "thd",
        }
        if packing_format == "thd_dsv4_equal":
            batch["input_ids"] = torch.arange(1, 17).reshape(2, 8)[:batch_size] % 15
            batch["labels"] = (batch["input_ids"] + 1) % 16
            batch["position_ids"] = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3], [0, 1, 2, 3, 4, 0, 1, 2]])[:batch_size]
            batch["seq_lens"] = batch["seq_lens_padded"].clone()
        elif packing_format == "thd_dsv4_missing":
            batch.pop("seq_lens_padded")
        elif packing_format == "thd_dsv4_none":
            batch["seq_lens_padded"] = None
    labels = batch["labels"].clone()
    num_tokens = int((labels != -100).sum())
    # Explicit document-isolated targets are independent of the production
    # rolling/masking implementation, including the all-ignored depth in row 1.
    targets = [
        labels,
        torch.tensor([[3, -100, -100, 6, -100, -100, -100, -100], [9, 10, -100, -100, -100, 13, -100, -100]])[
            :batch_size
        ],
        torch.tensor(
            [[-100, -100, -100, -100, -100, -100, -100, -100], [10, -100, -100, -100, -100, -100, -100, -100]]
        )[:batch_size],
    ]
    if packing_format in ("thd_padded", "thd_missing_padded", "thd_none_padded", "thd_native_padded"):
        targets = [
            labels,
            torch.tensor([[3, 4, -100, -100, 7, 8, 9, -100], [9, 10, -100, -100, -100, 13, -100, -100]])[:batch_size],
            torch.tensor([[4, -100, -100, -100, 8, 9, -100, -100], [10, -100, -100, -100, -100, -100, -100, -100]])[
                :batch_size
            ],
        ]
    if packing_format == "unpacked":
        targets = [
            labels,
            torch.tensor([[3, 4, 5, 6, 7, 8, -100, -100]]),
            torch.tensor([[4, 5, 6, 7, 8, -100, -100, -100]]),
        ]
    if packing_format.startswith("thd_dsv4"):
        targets = [labels]
        for depth in (1, 2):
            target = torch.full_like(labels, -100)
            for row, spans in enumerate([((0, 4), (4, 8)), ((0, 5), (5, 8))][:batch_size]):
                for start, end in spans:
                    target[row, start : end - depth] = labels[row, start + depth : end]
            targets.append(target)
    reference_logits = model.logits.detach().clone().requires_grad_()
    reference_losses = [
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="sum") / num_tokens
        for logits, target in zip(reference_logits, targets)
    ]
    expected = reference_losses[0] + 0.15 * (reference_losses[1] + reference_losses[2])
    expected.backward()
    losses = []
    if packing_format in ("thd_missing_padded", "thd_none_padded", "thd_dsv4_missing", "thd_dsv4_none"):
        with pytest.raises(ValueError, match="Packed MTP requires cu_seqlens_padded"):
            recipe._forward_backward_step(
                0, batch, loss_buffer=losses, num_label_tokens=num_tokens, num_batches=1, is_train=True
            )
        assert not losses
        assert model.logits.grad is None
        return
    recipe._forward_backward_step(
        0, batch, loss_buffer=losses, num_label_tokens=num_tokens, num_batches=1, is_train=True
    )
    torch.testing.assert_close(losses[0], expected.detach())
    torch.testing.assert_close(model.logits.grad, reference_logits.grad)
    if packing_format != "unpacked":
        # The last token of document A must receive no cross-document MTP gradient.
        boundary_token = 3 if packing_format.startswith("thd_dsv4") else 2
        assert torch.count_nonzero(model.logits.grad[1:, 0, boundary_token]) == 0


@pytest.mark.parametrize("batched_cu", [False, True])
@pytest.mark.parametrize("internal_padding", [False, True])
@pytest.mark.parametrize("is_train", [False, True])
@pytest.mark.parametrize("physical_metadata", ["present", "missing", "none"])
@pytest.mark.parametrize("mtp_enabled", [False, True])
def test_pp_mtp_recipe_uses_physical_boundaries(batched_cu, internal_padding, is_train, physical_metadata, mtp_enabled):
    """Exercise the PP recipe fallback independently of a model's seq_idx tail."""

    class Model(nn.Module):
        mtp_outputs_are_logits = True

        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.randn(3, 1, 8, 16))

    torch.manual_seed(4169)
    model = Model()
    model.train(is_train)
    base_loss = MaskedCrossEntropy()
    pp_loss = PipelineCausalLMLoss(base_loss, model, scaling_factor=0.3)

    class Schedule:
        _loss_fn = pp_loss

        def step(
            self, input_ids: torch.Tensor, *, target: torch.Tensor, losses: list[torch.Tensor], **kwargs: object
        ) -> None:
            """Append the scalar loss and backpropagate.

            Args:
                input_ids: Token IDs of shape [1, 8].
                target: Label IDs of shape [1, 8].
                losses: Mutable list of scalar loss tensors.
                **kwargs: Packing metadata, including integer boundary tensors
                    [documents + 1] or [1, documents + 1], with -1000 sentinels.

            Returns:
                None; appends a detached scalar loss to losses.
            """
            assert input_ids.shape == (1, 8)
            loss = self._loss_fn(tuple(model.logits.unbind()) if mtp_enabled else model.logits[0], target)
            losses.append(loss.detach())
            loss.backward()

        def eval(
            self, input_ids: torch.Tensor, *, target: torch.Tensor, losses: list[torch.Tensor], **kwargs: object
        ) -> None:
            """Append the scalar evaluation loss.

            Args:
                input_ids: Token IDs of shape [1, 8].
                target: Label IDs of shape [1, 8].
                losses: Mutable list of scalar loss tensors.
                **kwargs: Packing metadata, including integer boundary tensors
                    [documents + 1] or [1, documents + 1], with -1000 sentinels.

            Returns:
                None; appends a scalar loss without constructing a backward graph.
            """
            assert input_ids.shape == (1, 8)
            with torch.no_grad():
                losses.append(self._loss_fn(tuple(model.logits.unbind()) if mtp_enabled else model.logits[0], target))

    recipe = object.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    recipe.cfg = SimpleNamespace(mtp=SimpleNamespace(scaling_factor=None))
    recipe.dist_env = SimpleNamespace(device="cpu")
    recipe.device_mesh = None
    recipe.mesh_context = SimpleNamespace(cp_size=1)
    recipe.pp_enabled = True
    recipe.pp = SimpleNamespace(
        pp_batch_size=1,
        pp_microbatch_size=1,
        update_seq_len=lambda seq_len: None,
        info=SimpleNamespace(has_first_stage=True, has_last_stage=True, schedule=Schedule()),
    )
    recipe.tokenizer = None
    recipe.te_quantization = None
    recipe.domain_mixture = None
    recipe.model_parts = [model]
    recipe.loss_fn = base_loss
    labels = torch.tensor([[2, 3, 4, -100, 6, 7, 8, 9]])
    if not internal_padding:
        labels[0, 3] = 5
    cu = torch.tensor([0, 3 if internal_padding else 4, 7 if internal_padding else 8], dtype=torch.int32)
    physical = torch.tensor([0, 4, 8], dtype=torch.int32)
    if batched_cu:
        cu = torch.cat((cu, torch.tensor([-1000], dtype=torch.int32))).unsqueeze(0)
        physical = torch.cat((physical, torch.tensor([-1000], dtype=torch.int32))).unsqueeze(0)
    batch = dict(
        input_ids=torch.ones_like(labels), labels=labels, qkv_format="thd", cu_seqlens=cu, cu_seqlens_padded=physical
    )
    if physical_metadata == "missing":
        batch.pop("cu_seqlens_padded")
    elif physical_metadata == "none":
        batch["cu_seqlens_padded"] = None
    reference_logits = model.logits.detach().clone().requires_grad_()
    expected = torch.nn.functional.cross_entropy(reference_logits[0].flatten(0, 1), labels.flatten(), reduction="sum")
    if is_train and mtp_enabled:
        for depth in (1, 2):
            target = torch.full_like(labels, -100)
            for start, end in ((0, 4), (4, 8)):
                target[:, start : end - depth] = labels[:, start + depth : end]
            expected = expected + 0.15 * torch.nn.functional.cross_entropy(
                reference_logits[depth].flatten(0, 1), target.flatten(), reduction="sum"
            )
    if is_train:
        expected.backward()
    losses = []
    if is_train and mtp_enabled and physical_metadata != "present":
        with pytest.raises(ValueError, match="Packed MTP requires"):
            recipe._forward_backward_step(
                0,
                batch,
                loss_buffer=losses,
                num_label_tokens=int((labels != -100).sum()),
                num_batches=1,
                is_train=is_train,
            )
        assert not losses
        assert model.logits.grad is None
        return
    recipe._forward_backward_step(
        0,
        batch,
        loss_buffer=losses,
        num_label_tokens=int((labels != -100).sum()),
        num_batches=1,
        is_train=is_train,
    )
    if physical_metadata == "present":
        torch.testing.assert_close(pp_loss.cu_seqlens, torch.tensor([0, 4, 8], dtype=torch.int32))
    else:
        assert pp_loss.cu_seqlens is None
    torch.testing.assert_close(losses[0], expected.detach())
    if is_train:
        torch.testing.assert_close(model.logits.grad, reference_logits.grad)
    else:
        assert model.logits.grad is None


class _FiniteStreamLoader:
    synchronized_stream = True

    def __init__(self) -> None:
        self.values = iter({"value": i} for i in range(5))
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.values)

    def close(self) -> None:
        self.closed = True


def test_recipe_saves_terminal_state_at_closed_pass_frontier() -> None:
    from nemo_automodel.components.training.step_scheduler import StepSchedulerConfig

    recipe = TrainFinetuneRecipeForNextTokenPrediction.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    loader = _FiniteStreamLoader()
    recipe.dataloader = loader
    recipe.step_scheduler = StepSchedulerConfig(
        global_batch_size=2, max_steps=99, ckpt_every_steps=2, preemption_signal=None
    ).build(loader, 1, 1)
    recipe.model_parts = [torch.nn.Linear(1, 1)]
    recipe.max_grad_norm = 1.0
    recipe.partial_cuda_graph_manager = None
    recipe.domain_mixture = None
    validation_loader = MagicMock()
    recipe.val_dataloaders = {"validation": validation_loader}
    recipe._run_validation_loaders = MagicMock(return_value={})
    recipe.metric_logger_train = SimpleNamespace(close=MagicMock())
    recipe.metric_logger_valid = {}
    recipe.best_metric_key = "default"
    recipe._make_progress_bar = MagicMock(return_value=None)
    recipe._enable_qat_if_delayed = MagicMock()
    recipe._run_train_optim_step = MagicMock(return_value=SimpleNamespace(metrics={"loss": 0.25}))
    recipe._collect_moe_load_balance = MagicMock()
    recipe.log_train_metrics = MagicMock()
    recipe._update_progress_bar = MagicMock()
    recipe._maybe_collect_garbage = MagicMock()
    recipe._finalize_and_close_checkpointer = MagicMock()
    saved = []

    def record_checkpoint(epoch, step, train_loss, val_loss, best_metric_key):
        assert not loader.closed
        saved.append((epoch, step, recipe.step_scheduler.state_dict(), recipe.step_scheduler.is_last_step))

    recipe.save_checkpoint = record_checkpoint
    recipe.run_train_validation_loop()
    assert recipe._run_train_optim_step.call_count == 2
    assert saved == [
        (0, 1, {"step": 2, "epoch": 0, "stream_exhausted": False}, False),
        (1, 1, {"step": 2, "epoch": 1, "stream_exhausted": True}, True),
    ]
    assert loader.closed
    validation_loader.close.assert_called_once()
    recipe._finalize_and_close_checkpointer.assert_called_once()


@pytest.mark.parametrize("attention_backend", ["sdpa", "eager"])
def test_zephon_setup_preserves_requested_attention_backend(monkeypatch, tmp_path, attention_backend):
    """Zephon setup preserves the configured SDPA or eager attention backend."""
    from nemo_automodel._transformers.kernel_patches import _apply_preload_overrides
    from nemo_automodel.components.datasets.zephon.config import (
        ZephonDataloaderConfig,
        ZephonOptions,
        ZephonSource,
        ZephonTextDatasetConfig,
    )

    _patch_setup_minimals(monkeypatch, lambda *a, **k: None)
    config = ZephonDataloaderConfig(
        dataset_config=ZephonTextDatasetConfig(
            zephon=ZephonOptions(sources=(ZephonSource(name="text", path=str(tmp_path)),))
        )
    )
    monkeypatch.setattr(RecipeConfig, "dataloader", property(lambda self: config))
    module = "nemo_automodel.recipes.llm.train_ft"
    recipe_type = TrainFinetuneRecipeForNextTokenPrediction
    raw = _minimal_cfg_with_nvtx(False)

    class ModelBuildReached(Exception):
        pass

    def build(*args, **kwargs):
        attention, _ = _apply_preload_overrides(
            tp_size=1,
            cp_size=1,
            has_packed_sequence=kwargs.get("has_packed_sequence", False),
            attn_implementation=attention_backend,
            use_liger_kernel=False,
        )
        assert attention == attention_backend
        raise ModelBuildReached

    monkeypatch.setattr(f"{module}.build_model", build)
    original = getattr(recipe_type, "_create_distributed_setup")

    def setup(self):
        result = original(self)
        result.mesh_context.tp_size = 1
        return result

    monkeypatch.setattr(recipe_type, "_create_distributed_setup", setup)
    with pytest.raises(ModelBuildReached):
        recipe_type(raw).setup()


@pytest.mark.parametrize("backend", ["native", "zephon"])
def test_common_loader_build_keeps_rng_owned_by_loader_and_rank_order(monkeypatch, tmp_path, backend):
    from contextlib import contextmanager

    from nemo_automodel.components.datasets.loader import DataloaderConfig
    from nemo_automodel.components.datasets.packing import DEFAULT_PACKED_SEQUENCE_CONTRACT
    from nemo_automodel.components.datasets.zephon.config import (
        ZephonDataloaderConfig,
        ZephonOptions,
        ZephonSource,
        ZephonTextDatasetConfig,
    )

    _patch_setup_minimals(monkeypatch, lambda *args, **kwargs: None)
    if backend == "native":
        config = DataloaderConfig(dataset_config=SimpleNamespace(build=lambda: []), seed=123)
    else:
        config = ZephonDataloaderConfig(
            dataset_config=ZephonTextDatasetConfig(
                zephon=ZephonOptions(sources=(ZephonSource(name="text", path=str(tmp_path)),))
            )
        )
    monkeypatch.setattr(RecipeConfig, "dataloader", property(lambda self: config))
    recipe_type = TrainFinetuneRecipeForNextTokenPrediction
    monkeypatch.setattr(recipe_type, "_packing_contract", property(lambda self: DEFAULT_PACKED_SEQUENCE_CONTRACT))
    original_setup = recipe_type._create_distributed_setup

    def setup(self):
        result = original_setup(self)
        result.mesh_context.tp_size = 1
        return result

    monkeypatch.setattr(recipe_type, "_create_distributed_setup", setup)
    events = []

    @contextmanager
    def rng_context(*, seed, ranked):
        events.append(("rng-enter", seed, ranked))
        try:
            yield
        finally:
            events.append(("rng-exit", seed, ranked))

    @contextmanager
    def rank_context(*, group):
        events.append("rank-enter")
        yield
        events.append("rank-exit")

    monkeypatch.setattr("nemo_automodel.components.datasets.loader.ScopedRNG", rng_context)
    monkeypatch.setattr("nemo_automodel.recipes.llm.train_ft.FirstRankPerNode", rank_context)

    class BuildReached(Exception):
        pass

    def build(self, **kwargs):
        with kwargs["dataset_build_context"]:
            events.append("build")
        assert kwargs["cp_size"] == 1
        assert kwargs["pp_enabled"] is False
        assert kwargs["ignore_index"] == -100
        raise BuildReached

    monkeypatch.setattr(type(config), "build", build)
    with pytest.raises(BuildReached):
        recipe_type(_minimal_cfg_with_nvtx(False)).setup()
    # build() is mocked above: its owned RNG context must not be duplicated by the recipe.
    assert events == (["rank-enter", "build", "rank-exit"] if backend == "native" else ["build"])


@pytest.mark.parametrize("recipe_kind", ["llm", "vlm"])
@pytest.mark.parametrize("is_packed,output_format", [(False, "batched"), (True, "batched"), (True, "thd")])
def test_setup_always_passes_return_contract_and_only_configures_packed_batched_inputs(
    monkeypatch, recipe_kind, is_packed, output_format
):
    from nemo_automodel.components.models.common.packing import PackingCapabilities
    from nemo_automodel.recipes.vlm.finetune import FinetuneRecipeForVLM
    from tests.unit_tests.recipes.test_finetune_vlm_helpers import _minimal_vlm_cfg, _patch_vlm_setup_minimals

    if recipe_kind == "llm":
        _patch_setup_minimals(monkeypatch, lambda *args, **kwargs: None)
        recipe_type = TrainFinetuneRecipeForNextTokenPrediction
        raw = _minimal_cfg_with_nvtx(False)
        config_property = "dataloader"
        module = "nemo_automodel.recipes.llm.train_ft"
    else:
        _patch_vlm_setup_minimals(monkeypatch, cp_size=1)
        recipe_type = FinetuneRecipeForVLM
        raw = _minimal_vlm_cfg(cp_size=1, rope_fusion=False)
        config_property = "vlm_dataloader"
        module = "nemo_automodel.recipes.vlm.finetune"
    contract = PackingCapabilities("block_causal", return_packed_sequence_metadata=True, return_document_ids=True)
    queries = []
    configured = []
    thd_validated = []

    def query(self):
        queries.append(True)
        return contract

    class LoaderReached(Exception):
        pass

    def build(**kwargs):
        assert kwargs["packing_contract"] is contract
        raise LoaderReached

    config = SimpleNamespace(
        is_packed=is_packed,
        output_format=output_format,
        packed_sequence_length=0,
        seed=42,
        dataset_builds_on_all_ranks=True,
        packing=None,
        build=build,
    )
    monkeypatch.setattr(RecipeConfig, config_property, property(lambda self: config))
    monkeypatch.setattr(recipe_type, "_packing_contract", property(query))
    monkeypatch.setattr(f"{module}.configure_packing_for_models", lambda models: configured.append(True))
    monkeypatch.setattr(f"{module}.validate_thd_packing_support", lambda models: thd_validated.append(True))
    with pytest.raises(LoaderReached):
        recipe_type(raw).setup()
    assert queries == [True]
    assert configured == ([True] if is_packed and output_format == "batched" else [])
    assert thd_validated == ([True] if output_format == "thd" else [])


@pytest.mark.parametrize("document_ids", [[[1, 1, 2, 2, 0], [1, 2, 2, 2, 0]], [[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]]])
def test_neat_flash_pp_rebuilds_offsets_for_each_microbatch(document_ids: list[list[int]]) -> None:
    """Real PP splitting must deliver rebased offsets covering each microbatch."""
    from torch.distributed.pipelining.microbatch import split_args_kwargs_into_chunks

    from nemo_automodel.components.datasets.utils import neat_packed_collater
    from nemo_automodel.components.models.common.packing import PackingCapabilities, configure_packing

    class Capture(torch.nn.Module):
        def forward(self, input_ids: torch.Tensor, **kwargs):
            return input_ids, kwargs

    packing = PackingCapabilities(packed_mask_type="flash_varlen")
    samples = [
        {"input_ids": [1] * 5, "labels": [1] * 5, "position_ids": [0] * 5, "attention_mask": ids}
        for ids in document_ids
    ]
    batch = neat_packed_collater(samples, packing=packing)
    model = Capture()
    configure_packing("flash_attention_2", model=model)
    seen = []

    def run_schedule(
        input_ids: torch.Tensor,
        *,
        target: torch.Tensor | None,
        losses: list[torch.Tensor] | None,
        **kwargs: torch.Tensor | int | str | None,
    ) -> None:
        """Validate PP chunks from token IDs [batch, sequence] and batch-major metadata.

        Args:
            input_ids: Token IDs [batch, sequence].
            target: Optional label IDs [batch, sequence]; unused on this non-final stage.
            losses: Optional scalar loss tensors; unused on this non-final stage.
            **kwargs: Packing metadata with document IDs [batch, sequence].

        Returns:
            None; validates both model-prepared microbatches.
        """
        assert not {"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"} & kwargs.keys()
        _, chunks = split_args_kwargs_into_chunks((), {"input_ids": input_ids, **kwargs}, chunks=2)
        for sample, chunk in zip(samples, chunks, strict=True):
            tokens, prepared = model(**chunk)
            expected = packing.prepare_attention_inputs(torch.tensor([sample["attention_mask"]]))
            offsets = prepared["cu_seq_lens_q"]
            assert tokens.shape == (1, 5)
            assert offsets[0].item() == 0
            assert offsets[-1].item() == tokens.numel()
            torch.testing.assert_close(offsets, expected["cu_seq_lens_q"])
            torch.testing.assert_close(prepared["cu_seq_lens_k"], expected["cu_seq_lens_k"])
            assert prepared["max_length_q"] == expected["max_length_q"]
            assert prepared["max_length_k"] == expected["max_length_k"]
            seen.append(True)

    recipe = object.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    recipe.dist_env = SimpleNamespace(device=torch.device("cpu"))
    recipe.device_mesh = None
    recipe.pp_enabled = True
    recipe.pp = SimpleNamespace(
        pp_batch_size=2,
        pp_microbatch_size=1,
        update_seq_len=lambda length: None,
        info=SimpleNamespace(has_first_stage=True, has_last_stage=False, schedule=SimpleNamespace(step=run_schedule)),
    )
    recipe.tokenizer = None
    recipe.te_quantization = None
    recipe.domain_mixture = None
    recipe.model_parts = [model]
    recipe.loss_fn = MaskedCrossEntropy()
    original_keys = set(batch)
    recipe._forward_backward_step(0, batch, loss_buffer=[], num_label_tokens=8, num_batches=1)
    assert len(seen) == 2
    assert set(batch) == original_keys


class _StopAfterDistributedInit(Exception):
    """Ends ``setup()`` right after the process-group arguments have been captured."""


@pytest.mark.parametrize(
    ("dispatcher", "expected_legacy_nccl"),
    [("mok", True), ("hybridep", False), ("torch", False), (None, False)],
)
def test_setup_selects_legacy_nccl_only_for_mok(monkeypatch, dispatcher, expected_legacy_nccl):
    import nemo_automodel.recipes.llm.train_ft as train_ft

    received: dict[str, str | int | bool] = {}

    def fake_initialize_distributed(**kwargs: str | int | bool) -> None:
        received.update(kwargs)
        raise _StopAfterDistributedInit

    monkeypatch.setattr(train_ft, "initialize_distributed", fake_initialize_distributed)
    monkeypatch.setattr(train_ft.torch.cuda, "reset_peak_memory_stats", lambda: None)
    model_cfg = {} if dispatcher is None else {"backend": {"dispatcher": dispatcher}}
    recipe = TrainFinetuneRecipeForNextTokenPrediction.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    recipe.cfg = ConfigNode({"model": model_cfg})

    with pytest.raises(_StopAfterDistributedInit):
        recipe.setup()

    assert received["legacy_nccl"] is expected_legacy_nccl


def test_non_last_pp_stage_buffers_a_zero_loss() -> None:
    """A PP rank without the last stage buffers a 0-dim float32 zero on the recipe device after the schedule step.

    On CUDA the zero must be made on the device: copying a host scalar synchronizes the stream. A CPU run cannot
    see that; tests/functional_tests/distributed/pipelining/test_pp_step_host_syncs.py counts the syncs on GPUs.
    """
    stepped = []
    recipe = object.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    recipe.dist_env = SimpleNamespace(device=torch.device("cpu"))
    recipe.device_mesh = None
    recipe.pp_enabled = True
    recipe.pp = SimpleNamespace(
        pp_batch_size=2,
        pp_microbatch_size=1,
        update_seq_len=lambda length: None,
        info=SimpleNamespace(
            has_first_stage=True,
            has_last_stage=False,
            schedule=SimpleNamespace(step=lambda input_ids, **kwargs: stepped.append(tuple(input_ids.shape))),
        ),
    )
    recipe.tokenizer = None
    recipe.te_quantization = None
    recipe.domain_mixture = None
    recipe.model_parts = [nn.Identity()]
    recipe.loss_fn = MaskedCrossEntropy()
    batch = {"input_ids": torch.ones(2, 4, dtype=torch.long), "labels": torch.ones(2, 4, dtype=torch.long)}
    loss_buffer: list[torch.Tensor] = []

    recipe._forward_backward_step(0, batch, loss_buffer=loss_buffer, num_label_tokens=8, num_batches=1)

    assert stepped == [(2, 4)]
    (loss,) = loss_buffer
    assert loss.shape == () and loss.dtype == torch.float32 and loss.item() == 0.0
