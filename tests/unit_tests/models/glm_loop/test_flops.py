# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent per-position accounting for GLM-5.4 useful text training FLOPs."""

import json
from pathlib import Path

import pytest

from nemo_automodel.components.models.glm_loop.config import GlmLoopConfig
from nemo_automodel.components.models.glm_loop.flops import model_flops
from nemo_automodel.components.models.glm_loop.model import GlmLoopForConditionalGeneration
from nemo_automodel.components.utils.flops_utils import get_flops_formula_for_hf_config

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("length", [1, 3, 4, 5, 12])
@pytest.mark.parametrize("cycles", [2, 3])
def test_matches_explicit_per_query_gemms(length, cycles):
    spec = json.loads((Path(__file__).parent / "fixtures/config.json").read_text())
    spec["text_config"]["loop_cycles"] = cycles
    # Include both dense and MoE inside the repeated region.
    spec["text_config"]["mlp_layer_types"] = ["dense", "dense", "sparse", "sparse"]
    config = GlmLoopConfig(**spec)
    text = config.text_config
    # Enumerate the actual linear matrices of the fixture. Two heads each have key width 8+64, value width 8.
    proj_matrices = [(16, 8), (8, 2 * 72), (16, 8 + 64), (8, 2 * (8 + 8)), (2 * 8, 16)]
    dense_matrices = [(16, 24), (16, 24), (24, 16)]
    expert_matrices = [(16, 8), (16, 8), (8, 16)]
    index_matrices = [(8, 4 * 128), (16, 128), (16, 4)]
    schedule = [(0, 0), *((idx, cycle) for cycle in range(cycles) for idx in (1, 2)), (3, 0)]
    flops = 0
    for q in range(length):
        train_macs = (16 * 32) + cycles * 16  # one vocabulary projection and one learned scalar per loop visit
        index_macs = 0
        for idx, cycle in schedule:
            train_macs += sum(inp * out for inp, out in proj_matrices)
            if idx < 2:
                train_macs += sum(inp * out for inp, out in dense_matrices)
            else:
                train_macs += 16 * 4 + (1 + 2) * sum(inp * out for inp, out in expert_matrices)
            selected = list(range(min(q + 1, 4)))  # which four does not affect the number of products
            if cycle:
                selected.extend(range(max(0, q - 2), q + 1))  # second bank, including positions also in the prefix
            for _ in selected:
                train_macs += 2 * (72 + 8)  # unabsorbed QK and attention-value products
            if idx in (0, 2) and cycle == 0:
                index_macs += sum(inp * out for inp, out in index_matrices)
                for _ in range(q + 1):
                    index_macs += 4 * 128
        flops += 6 * train_macs + 2 * index_macs
    for cfg in (config, text):
        assert get_flops_formula_for_hf_config(cfg) is model_flops
        assert model_flops(cfg, gbs=1, seq_len=length) == flops
        assert model_flops(cfg, gbs=3, seq_len=length) == 3 * flops
    assert GlmLoopForConditionalGeneration.flops_formula is model_flops
    text.num_nextn_predict_layers = 1
    assert model_flops(text, seq_len=length) == flops
