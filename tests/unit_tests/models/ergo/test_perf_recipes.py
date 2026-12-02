# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the Ergo performance recipes."""

from itertools import islice
from pathlib import Path

import pytest
import yaml

from nemo_automodel.components.datasets.llm.mock_iterable_dataset import MockIterableDatasetConfig
from nemo_automodel.components.datasets.utils import default_collater
from nemo_automodel.components.models.ergo.config import ErgoConfig

pytestmark = pytest.mark.cpu_only

_REPO = Path(__file__).resolve().parents[4]
_PRETRAIN_RECIPE = _REPO / "examples/llm_pretrain/ergo/ergo_ep64_pp2_gb200.yaml"
_PACKED_MAGI_RECIPE = _REPO / "examples/llm_finetune/ergo/ergo_tulu3_packed128k_ep64_pp2_cp16_magi.yaml"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def test_synthetic_pretrain_recipe_builds_the_released_model_from_its_configuration() -> None:
    recipe = _load(_PRETRAIN_RECIPE)
    model = recipe["model"]

    assert recipe["recipe"] == "TrainFinetuneRecipeForNextTokenPrediction"
    assert model["_target_"].endswith("NeMoAutoModelForCausalLM.from_config")
    settings = dict(model["config"])
    assert settings.pop("_target_").endswith("ErgoConfig")
    config = ErgoConfig(**settings)
    # The recipe overrides precision and kernels only; the architecture is the released one.
    assert (config.num_hidden_layers, config.num_experts, config.hidden_size) == (64, 256, 8192)
    assert config.elementwise_backend == "triton"
    assert recipe["dataset"]["vocab_size"] == config.vocab_size
    assert recipe["dataset"]["exclude_token_ids"] == [config.pad_token_id]


def test_synthetic_pretrain_topology_fills_the_allocation_with_one_accumulation_step() -> None:
    recipe = _load(_PRETRAIN_RECIPE)
    distributed, scheduler, ci = recipe["distributed"], recipe["step_scheduler"], recipe["ci"]
    pipeline = distributed["pipeline"]

    assert (distributed["tp_size"], distributed["ep_size"], distributed["cp_size"], distributed["pp_size"]) == (
        1,
        64,
        1,
        2,
    )
    gpus = ci["nodes"] * ci["nproc_per_node"]
    data_parallel = gpus // (distributed["pp_size"] * distributed["cp_size"])
    # Every expert-parallel group is one data-parallel group of a pipeline stage.
    assert data_parallel == distributed["ep_size"]
    assert scheduler["global_batch_size"] == scheduler["local_batch_size"] * data_parallel
    assert scheduler["local_batch_size"] % pipeline["pp_microbatch_size"] == 0
    assert pipeline["layers_per_stage"] * distributed["pp_size"] == 64
    # HybridEP sizes its buffers once, to the tokens one rank dispatches per microbatch.
    tokens_per_microbatch = pipeline["pp_microbatch_size"] * recipe["dataset"]["seq_len"]
    assert recipe["model"]["backend"]["dispatcher_hybridep_max_tokens_per_rank"] == tokens_per_microbatch
    # One EP group stays inside one NVLink domain.
    assert int(ci["env_vars"]["SBATCH_SEGMENT_SIZE"]) * ci["nproc_per_node"] == distributed["ep_size"]


def test_synthetic_pretrain_benchmark_mode_uses_the_balanced_gate_only_under_perf_testing() -> None:
    recipe = _load(_PRETRAIN_RECIPE)
    backend, perf = recipe["model"]["backend"], recipe["ci"]["perf_testing"]

    assert "benchmark" not in recipe
    assert backend["fake_balanced_gate"] is False
    assert backend["benchmark_static_routing"] is False
    assert perf["fake_balanced_gate"] is True
    assert perf["benchmark_static_routing"] is True
    assert perf["dispatcher_equal_token_counts"] is True


def test_synthetic_pretrain_rows_contain_no_padding() -> None:
    """Static routing dispatches the same rows every microbatch, so no mock token may read as padding."""
    dataset = dict(_load(_PRETRAIN_RECIPE)["dataset"])
    assert dataset.pop("_target_").endswith("MockIterableDatasetConfig")
    # Eight ids make the collater's padding id appear in every unfiltered row.
    small = {"vocab_size": 8, "seq_len": 512, "num_samples": 4}

    rows = MockIterableDatasetConfig(**{**dataset, **small}).build()
    assert not default_collater(list(islice(rows, 4)))["padding_mask"].any()

    unfiltered = MockIterableDatasetConfig(**{**dataset, **small, "exclude_token_ids": None}).build()
    assert default_collater(list(islice(unfiltered, 4)))["padding_mask"].any()


def test_packed_magi_topology_splits_every_pack_evenly_and_fills_the_allocation() -> None:
    recipe = _load(_PACKED_MAGI_RECIPE)
    distributed, scheduler, ci = recipe["distributed"], recipe["step_scheduler"], recipe["ci"]
    pipeline, packing = distributed["pipeline"], recipe["packed_sequence"]

    assert recipe["model"]["backend"]["attn"] == "magi"
    gpus = ci["nodes"] * ci["nproc_per_node"]
    ranks_per_stage = gpus // distributed["pp_size"]
    data_parallel = ranks_per_stage // distributed["cp_size"]
    # Every expert-parallel group is one pipeline stage, inside one NVLink domain.
    assert ranks_per_stage == distributed["ep_size"]
    assert int(ci["env_vars"]["SBATCH_SEGMENT_SIZE"]) * ci["nproc_per_node"] == distributed["ep_size"]
    assert scheduler["global_batch_size"] == scheduler["local_batch_size"] * data_parallel
    assert recipe["dataloader"]["batch_size"] == scheduler["local_batch_size"]
    assert scheduler["local_batch_size"] % pipeline["pp_microbatch_size"] == 0
    assert pipeline["layers_per_stage"] * distributed["pp_size"] == 64
    # HybridEP sizes its buffers once, to the tokens one rank holds of a microbatch.
    tokens_per_rank = pipeline["pp_microbatch_size"] * packing["packed_sequence_size"] // distributed["cp_size"]
    assert recipe["model"]["backend"]["dispatcher_hybridep_max_tokens_per_rank"] == tokens_per_rank
    # The Magi dispatch moves whole local-attention windows, so a rank's share is a multiple of the window.
    assert tokens_per_rank % ErgoConfig().local_attention_window == 0
    # Those chunks ignore document boundaries, so the documents carry no alignment padding.
    assert packing["pad_to_multiple_of"] == 1


def test_packed_magi_benchmark_mode_uses_the_balanced_gate_only_under_perf_testing() -> None:
    recipe = _load(_PACKED_MAGI_RECIPE)
    backend, perf = recipe["model"]["backend"], recipe["ci"]["perf_testing"]

    assert "benchmark" not in recipe
    assert backend["fake_balanced_gate"] is False
    assert perf["fake_balanced_gate"] is True
    assert perf["benchmark_static_routing"] is True
    assert perf["dispatcher_equal_token_counts"] is True
