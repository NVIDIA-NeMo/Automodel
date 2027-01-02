# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Useful FLOPs of River-1 training and the contract of its pretraining recipe."""

from dataclasses import fields
from pathlib import Path

import pytest
import yaml

from nemo_automodel.components.models.river1.backend import River1BackendConfig
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.flops import model_flops
from nemo_automodel.components.utils.flops_utils import get_flops_formula_for_hf_config

pytestmark = pytest.mark.cpu_only

_RECIPE = Path(__file__).resolve().parents[4] / "examples/llm_pretrain/river1/river1_base_ep64_pp4_gb300.yaml"


def _recipe() -> dict:
    return yaml.safe_load(_RECIPE.read_text())


def _recipe_config(recipe: dict) -> River1Config:
    settings = dict(recipe["model"]["config"])
    assert settings.pop("_target_").endswith("River1Config")
    return River1Config(**settings)


@pytest.mark.parametrize("length", [1, 3, 7])
def test_model_flops_matches_an_independent_count(length: int) -> None:
    config = River1Config(
        vocab_size=19,
        hidden_size=24,
        num_hidden_layers=3,
        global_every=2,
        num_attention_heads=3,
        head_dim=4,
        local_kv_heads=2,
        global_mla_head_dim=6,
        global_mla_kv_heads=2,
        global_mla_latent_dim=5,
        sliding_window=3,
        gated_norm_rank=7,
        num_experts=11,
        num_experts_per_token=2,
        latent_dim=13,
        expert_intermediate_size=9,
        shared_expert_intermediate_size=17,
        engram_config={"dim": 3, "heads": 2, "max_ngram": 3, "layers": [1], "table_rows": {"1": 50}},
    )
    gate = 2 * 24 * 7
    shared = 11 * 24 + 2 * 24 * 13 + 2 * 3 * 13 * 9 + 2 * 3 * 24 * 17 + 2 * 24 * 96 + 2 * gate
    local = shared + 24 * (12 + 8 + 8 + 12 + 3)
    # Four query heads of six channels over a latent of five.
    mla = shared + 24 * (24 + 24 + 5 + 4) + 2 * 5 * 12
    per_token = local + 2 * mla + 4 * 96 + 24 * 19 + 2 * gate + 12 * 5 * 24
    attention = sum(min(keys, 3) * 3 * 8 + 2 * keys * 4 * 12 for keys in range(1, length + 1))
    assert get_flops_formula_for_hf_config(config) is model_flops
    assert model_flops(config, gbs=2, seq_len=length) == 12 * (length * per_token + attention)


@pytest.mark.parametrize(("depth", "tables"), [(1, 0), (4, 1), (62, 2)])
def test_model_flops_counts_only_built_engram_layers(depth: int, tables: int) -> None:
    with_engram = model_flops(River1Config(num_hidden_layers=depth), seq_len=8)
    without = model_flops(River1Config(num_hidden_layers=depth, engram_config=None), seq_len=8)
    # 3 n-gram orders x 8 heads x 160 channels projected to 5 x 8192.
    assert with_engram - without == tables * 6 * 8 * 3840 * 5 * 8192


def test_model_flops_rejects_empty_steps() -> None:
    with pytest.raises(ValueError, match="positive"):
        model_flops(River1Config(), seq_len=0)


def test_recipe_builds_the_released_model() -> None:
    recipe = _recipe()
    model = recipe["model"]
    assert model["_target_"].endswith("NeMoAutoModelForCausalLM.from_config")
    config = _recipe_config(recipe)
    assert (config.num_hidden_layers, config.num_experts, config.hidden_size) == (62, 1536, 8192)
    assert config.engram_layers == (1, 30) and model["engram_source"]
    assert model_flops(config, seq_len=4096) / 4096 == pytest.approx(335.05e9, rel=1e-4)
    assert recipe["dataset"]["vocab_size"] <= config.pad_token_id
    assert recipe["dataset"]["exclude_token_ids"] == [0]


def test_recipe_topology_fills_the_allocation() -> None:
    recipe = _recipe()
    distributed, scheduler, ci = recipe["distributed"], recipe["step_scheduler"], recipe["ci"]
    pipeline = distributed["pipeline"]
    backend = dict(recipe["model"]["backend"])
    assert backend.pop("_target_").endswith("River1BackendConfig")
    assert set(backend) <= {field.name for field in fields(River1BackendConfig)}

    data_parallel = ci["nodes"] * ci["nproc_per_node"] // (distributed["pp_size"] * distributed["cp_size"])
    assert data_parallel == distributed["ep_size"]
    assert int(ci["env_vars"]["SBATCH_SEGMENT_SIZE"]) * ci["nproc_per_node"] == distributed["ep_size"]
    assert scheduler["global_batch_size"] == scheduler["local_batch_size"] * data_parallel
    assert scheduler["local_batch_size"] % pipeline["pp_microbatch_size"] == 0
    assert backend["dispatcher_hybridep_max_tokens_per_rank"] == pipeline["pp_microbatch_size"] * 4096

    stages = pipeline["module_fqns_per_model_part"]
    layers = [[name for name in stage if name.startswith("model.layers.")] for stage in stages]
    assert [name for stage in layers for name in stage] == [f"model.layers.{i}" for i in range(62)]
    free_layers = backend["checkpoint_free_layers"]
    assert len(stages) == len(free_layers) == distributed["pp_size"]
    assert all(0 <= free <= len(stage) for free, stage in zip(free_layers, layers))

    perf = ci["perf_testing"]
    assert backend["fused"] and not backend["fake_balanced_gate"] and not backend["benchmark_static_routing"]
    assert perf["fake_balanced_gate"] and perf["benchmark_static_routing"] and perf["dispatcher_equal_token_counts"]
