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

from copy import deepcopy

import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.packed_seq import indexed_mask_to_4d_block_causal
from nemo_automodel.components.models.mimo_v25.config import MiMoV2Config
from nemo_automodel.components.models.mimo_v25.model import MiMoV2ForCausalLM
from nemo_automodel.components.moe.parallelizer import _get_model_moe_config


@pytest.fixture
def single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # This test compares eager stage math; the distributed smoke covers the
        # compiled MoE path without charging CPU compiler startup to each test.
        with torch.compiler.set_stance("force_eager"):
            yield
    finally:
        torch.set_num_threads(previous)


def test_pipeline_stages_match_unsplit_forward_and_gradients(single_torch_thread):
    config = MiMoV2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        v_head_dim=4,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        swa_v_head_dim=4,
        hybrid_layer_pattern=[0, 1, 0, 1],
        moe_layer_freq=[0, 1, 1, 1],
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        sliding_window=4,
        partial_rotary_factor=0.5,
        add_swa_attention_sink_bias=True,
        attention_projection_layout="fused_qkv",
        torch_dtype="float32",
    )
    backend = BackendConfig(
        attn="sdpa",
        linear="torch",
        rms_norm="torch_fp32",
        experts="torch",
        dispatcher="torch",
        fake_balanced_gate=False,
        enable_hf_state_dict_adapter=False,
    )
    reference = MiMoV2ForCausalLM.from_config(config, backend=backend)
    sink_name = "model.layers.1.self_attn.attention_sink_bias"
    assert sink_name not in dict(reference.named_parameters())
    assert dict(reference.named_buffers())[sink_name].dtype == torch.float32
    assert sink_name in reference.state_dict()
    # Supply deterministic weights, as the supported checkpoint-loading path does.
    torch.manual_seed(1234)
    with torch.no_grad():
        for name, param in reference.named_parameters():
            if name.endswith("norm.weight"):
                param.fill_(1)
            elif "bias" in name:
                param.zero_()
            else:
                param.normal_(0, 0.02)

    stages = []
    for stage_idx in range(4):
        stage = deepcopy(reference)
        for layer_idx in list(stage.model.layers):
            if layer_idx != str(stage_idx):
                del stage.model.layers[layer_idx]
        if stage_idx != 0:
            stage.model.embed_tokens = None
        if stage_idx != 3:
            stage.model.norm = None
            stage.lm_head = None
        assert _get_model_moe_config(stage) is stage.model.moe_config
        stages.append(stage)

    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    expected = reference(input_ids).logits
    actual = input_ids
    for stage in stages:
        actual = stage(actual).logits
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    expected.square().mean().backward()
    actual.square().mean().backward()
    reference_params = dict(reference.named_parameters())
    for stage in stages:
        for name, param in stage.named_parameters():
            if not param.requires_grad:
                continue
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name
            torch.testing.assert_close(param.grad, reference_params[name].grad, rtol=1e-5, atol=1e-6)


def _two_layer_model(hybrid_layer_pattern: list[int], sliding_window: int | None) -> MiMoV2ForCausalLM:
    """Build a model whose layers have a sliding window where the pattern is 1, and full attention where it is 0."""
    config = MiMoV2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        v_head_dim=4,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        swa_v_head_dim=4,
        hybrid_layer_pattern=hybrid_layer_pattern,
        moe_layer_freq=[0, 0],
        n_routed_experts=4,
        num_experts_per_tok=2,
        sliding_window=sliding_window,
        torch_dtype="float32",
    )
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", enable_hf_state_dict_adapter=False)
    torch.manual_seed(0)
    return MiMoV2ForCausalLM.from_config(config, backend=backend).eval()


def _logits(model: MiMoV2ForCausalLM, **inputs: torch.Tensor) -> torch.Tensor:
    """Return logits of shape [sequence, vocabulary] for one row."""
    output = model(**inputs)
    return (output if isinstance(output, torch.Tensor) else output.logits)[0]


@pytest.mark.parametrize(("hybrid_layer_pattern", "sliding_window"), [([0, 1], 4), ([0, 0], None)])
def test_packed_documents_keep_their_sliding_window(
    single_torch_thread: None, hybrid_layer_pattern: list[int], sliding_window: int | None
) -> None:
    """A packed document must give the same logits as the document alone, with and without a window.

    The pack has shape [1, 16] and its mask [1, 1, 16, 16].
    """
    model = _two_layer_model(hybrid_layer_pattern, sliding_window)
    # Both documents are longer than the sliding window.
    documents = [torch.arange(1, 10), torch.arange(10, 17)]
    document_ids = torch.cat([torch.full_like(doc, index) for index, doc in enumerate(documents, 1)])[None]

    with torch.no_grad():
        packed = _logits(
            model,
            input_ids=torch.cat(documents)[None],
            attention_mask=indexed_mask_to_4d_block_causal(document_ids),
            position_ids=torch.cat([torch.arange(len(doc)) for doc in documents])[None],
        )
        alone = torch.cat([_logits(model, input_ids=doc[None]) for doc in documents])

    torch.testing.assert_close(packed, alone, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("excluded", [None, float("-inf")], ids=["boolean", "inf"])
def test_sliding_window_hides_every_key_from_an_emptied_query(
    single_torch_thread: None, excluded: float | None
) -> None:
    """Without full attention, a query whose only visible key leaves the window must read no other token.

    The tokens have shape [1, 10] and the mask has shape [1, 1, 10, 10].
    """
    model = _two_layer_model([1, 1], sliding_window=4)
    allowed = torch.ones(10, 10, dtype=torch.bool).tril()
    allowed[5] = torch.arange(10) == 1
    mask = allowed[None, None]
    if excluded is not None:
        mask = torch.zeros(mask.shape).masked_fill(~mask, excluded)
    tokens = torch.arange(3, 13)[None]
    changed = torch.full_like(tokens, 2)
    changed[0, 5] = tokens[0, 5]

    before, after = (_logits(model, input_ids=ids, attention_mask=mask) for ids in (tokens, changed))
    before.sum().backward()

    torch.testing.assert_close(after[5], before[5], rtol=0, atol=0)
    assert all(param.grad.isfinite().all() for param in model.parameters() if param.grad is not None)
