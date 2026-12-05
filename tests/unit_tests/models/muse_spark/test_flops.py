# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Independent useful-FLOPs oracle for Muse Spark Open's training counter."""

from collections.abc import Callable

import pytest

from nemo_automodel._transformers.mfu import AutoMFU
from nemo_automodel.components.models.muse_spark.config import MuseSpark1xOmniConfig
from nemo_automodel.components.models.muse_spark.configuration_muse_spark import MuseSparkConfig
from nemo_automodel.components.models.muse_spark.flops import model_flops
from nemo_automodel.components.models.muse_spark.model import MuseSpark1xOmniForCausalLM
from nemo_automodel.components.utils.flops_utils import get_flops_formula_for_hf_config, transformer_flops
from tests.unit_tests.models.muse_spark.conftest import tiny_backend, tiny_muse_spark_config

# Every width differs, so a formula that reads the wrong one cannot match.
HIDDEN = 24
HEADS = 6
KV_HEADS = 2
HEAD_DIM = 4
EXPERT_HIDDEN = 8  # hidden / compression factor 3
EXPERT_INTERMEDIATE = 5
EXPERTS = 7
TOP_K = 3
VOCAB = 19
LAYERS = 6
WINDOW = 4
# Six layers of the period-four [window, window, window, full] schedule, aligned so the last layer is full.
FULL_ATTENTION_LAYERS = (1, 5)

# The released model at 4096 tokens: 62 layers 8192 wide with 128 query and 16 key/value heads of 64,
# 256 experts of 4096 x 4096 at the pooled width 4096 with eight active per token, and a 202048-way head.
RELEASED_LAYER_WEIGHTS = (
    3 * 8192 * (128 * 64)  # q_proj, o_gate_proj, o_proj
    + 2 * 8192 * (16 * 64)  # k_proj, v_proj
    + 2 * 8192 * 4096  # pooler, unpooler
    + 8192 * 256  # router
    + 8 * 3 * 4096 * 4096  # gate, up and down of each active expert
)
# 16 layers attend every causal key; 46 attend at most 2048 keys, the query included.
RELEASED_PAIRS = 16 * sum(range(1, 4097)) + 46 * sum(min(position, 2048) for position in range(1, 4097))
RELEASED_STEP_FLOPS = 6 * (4096 * (62 * RELEASED_LAYER_WEIGHTS + 8192 * 202048) + RELEASED_PAIRS * 128 * (64 + 64))


def _native_config() -> MuseSpark1xOmniConfig:
    return MuseSpark1xOmniConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        max_position_embeddings=12,
        global_attn_cfg=[WINDOW, WINDOW, WINDOW, 0],
        moe={
            "is_enabled": True,
            "topk": TOP_K,
            "num_experts": EXPERTS,
            "use_shared_expert": False,
            "override_routed_hidden_dim": EXPERT_INTERMEDIATE,
            "compression_factor": 3,
        },
        vision_config=tiny_muse_spark_config().vision_config,
        use_audio_perception=False,
    )


def _release_schema_config() -> MuseSparkConfig:
    return MuseSparkConfig(
        text_config={
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": 2 * HIDDEN,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "moe_hidden_size": EXPERT_HIDDEN,
            "moe_intermediate_size": EXPERT_INTERMEDIATE,
            "num_local_experts": EXPERTS,
            "num_experts_per_tok": TOP_K,
            "sliding_window": WINDOW,
            "max_position_embeddings": 12,
            "layer_types": [
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            "layer_rope_theta": [500000.0, 0, 500000.0, 500000.0, 500000.0, 0],
        }
    )


def _layer_weights() -> int:
    """Sum rows x columns over every GEMM one decoder layer runs for a token."""
    shapes = [
        (HEADS * HEAD_DIM, HIDDEN),  # q_proj
        (KV_HEADS * HEAD_DIM, HIDDEN),  # k_proj
        (KV_HEADS * HEAD_DIM, HIDDEN),  # v_proj
        (HEADS * HEAD_DIM, HIDDEN),  # o_gate_proj
        (HIDDEN, HEADS * HEAD_DIM),  # o_proj
        (EXPERT_HIDDEN, HIDDEN),  # pooler
        (HIDDEN, EXPERT_HIDDEN),  # unpooler
        (EXPERTS, HIDDEN),  # router
    ]
    expert = [(EXPERT_INTERMEDIATE, EXPERT_HIDDEN), (EXPERT_INTERMEDIATE, EXPERT_HIDDEN)]  # gate, up
    expert.append((EXPERT_HIDDEN, EXPERT_INTERMEDIATE))  # down
    return sum(rows * columns for rows, columns in shapes + expert * TOP_K)


def _oracle(length: int) -> int:
    result = 6 * length * (LAYERS * _layer_weights() + VOCAB * HIDDEN)
    for layer in range(LAYERS):
        for query in range(length):
            keys = [key for key in range(query + 1) if layer in FULL_ATTENTION_LAYERS or query - key < WINDOW]
            result += 6 * HEADS * len(keys) * (HEAD_DIM + HEAD_DIM)  # QK^T and PV on every query head
    return result


@pytest.mark.parametrize("build_config", [_native_config, _release_schema_config])
@pytest.mark.parametrize(
    "length",
    [
        pytest.param(1, id="one_token"),
        pytest.param(3, id="shorter_than_window"),
        pytest.param(4, id="exactly_the_window"),
        pytest.param(5, id="one_past_the_window"),
        pytest.param(9, id="longer_than_window"),
        pytest.param(13, id="past_max_position_embeddings"),
    ],
)
def test_counter_matches_enumerated_matrix_shapes_and_permitted_keys(
    build_config: Callable[[], MuseSpark1xOmniConfig], length: int
) -> None:
    config = build_config()
    formula = get_flops_formula_for_hf_config(config)
    assert formula is model_flops
    assert formula(config, gbs=3, seq_len=length) == 3 * _oracle(length)


def test_sliding_window_counts_the_query_token() -> None:
    """The fifth query attends five keys on the two full layers and four, not five, on the four windowed ones."""
    config = _native_config()
    fifth_token = model_flops(config, seq_len=5) - model_flops(config, seq_len=4)
    weights = LAYERS * _layer_weights() + VOCAB * HIDDEN
    assert fifth_token == 6 * (weights + (2 * 5 + 4 * 4) * HEADS * (HEAD_DIM + HEAD_DIM))


@pytest.mark.parametrize("config_class", [MuseSparkConfig, MuseSpark1xOmniConfig])
def test_released_model_at_4096_tokens_matches_hand_count(config_class: type[MuseSpark1xOmniConfig]) -> None:
    config = config_class()
    assert RELEASED_STEP_FLOPS == 4096 * 276_766_212_096
    assert get_flops_formula_for_hf_config(config)(config, gbs=1, seq_len=4096) == RELEASED_STEP_FLOPS


def test_generic_fallback_fails_the_released_hand_count() -> None:
    """Negative control: the formula AutoMFU used before this model owned one overcounts by 1.9x."""
    generic = transformer_flops(MuseSparkConfig(), gbs=1, seq_len=4096)
    assert generic / RELEASED_STEP_FLOPS == pytest.approx(1.9075, abs=1e-4)


@pytest.mark.parametrize("build_config", [_native_config, _release_schema_config])
def test_auto_mfu_resolves_the_model_formula_from_a_config(build_config: Callable[[], MuseSpark1xOmniConfig]) -> None:
    config = build_config()
    meter = AutoMFU.from_config(config)
    assert meter.flops_formula is model_flops
    assert meter.get_flops((3, 9)) == 3 * _oracle(9)
    assert "flops_formula" not in config.to_dict()


def test_auto_mfu_resolves_the_model_formula_from_a_model() -> None:
    model = MuseSpark1xOmniForCausalLM(_native_config(), backend=tiny_backend())
    meter = AutoMFU.from_config(model)
    assert meter.flops_formula is model_flops
    assert meter.get_flops((3, 9)) == 3 * _oracle(9)


def test_sequence_defaults_to_max_position_embeddings() -> None:
    assert model_flops(_native_config()) == _oracle(12)


@pytest.mark.parametrize("gbs,length", [(0, 12), (1, 0), (1, -1)])
def test_invalid_batch_or_sequence_is_rejected(gbs: int, length: int) -> None:
    with pytest.raises(ValueError, match="positive seq_len and gbs"):
        model_flops(_native_config(), gbs=gbs, seq_len=length)
