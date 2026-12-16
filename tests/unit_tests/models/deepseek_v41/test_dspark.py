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

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from nemo_automodel.components.checkpoint.checkpointing import Checkpointer, CheckpointingConfig
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.utils import cast_model_to_dtype
from nemo_automodel.components.models.deepseek_v41.config import DeepseekV41DSparkConfig, DeepseekV41TextConfig
from nemo_automodel.components.models.deepseek_v41.dspark import DeepseekV41DSparkBackbone, DeepseekV41DSparkModel
from nemo_automodel.components.models.deepseek_v41.quantization import quantize_cache
from nemo_automodel.recipes.speculative_decoding._dspark_warm_start import load_dspark_draft_weights

# Keep a hard watchdog for draft-model tests; slower cases declare exact runtime budgets below.
pytestmark = pytest.mark.timeout(70)


def _config(*, hidden_size: int = 16, quantization_config: dict[str, object] | None = None) -> DeepseekV41TextConfig:
    return DeepseekV41TextConfig(
        vocab_size=32,
        hidden_size=hidden_size,
        moe_intermediate_size=hidden_size,
        num_hidden_layers=2,
        num_attention_heads=2,
        head_dim=8,
        qk_rope_head_dim=4,
        q_lora_rank=8,
        o_lora_rank=8,
        o_groups=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        compress_ratios=[0, 0, 0, 0, 0],
        kv_source_layer_ids=[],
        index_source_layer_ids=[],
        candidate_source_layer_id=-1,
        engram_layer_ids=[],
        num_nextn_predict_layers=3,
        dspark_noise_token_id=31,
        dspark_target_layer_ids=[0, 1],
        dspark_markov_rank=4,
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        dtype="float32",
        quantization_config=quantization_config,
    )


def _model(attn: str = "eager") -> DeepseekV41DSparkBackbone:
    backend = BackendConfig(attn=attn, linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch")
    model = DeepseekV41DSparkBackbone(_config(), backend)
    model.initialize_weights(torch.device("cpu"))
    return model


@pytest.mark.parametrize("backward_impl", ["atomic", "deterministic"])
def test_dense_draft_does_not_inherit_sparse_backward(backward_impl: str) -> None:
    """Building the dense draft must preserve the target's sparse selection."""
    target = _config()
    target.sparse_attention_backward = backward_impl
    draft = DeepseekV41DSparkConfig(
        text_config=target,
        num_draft_layers=3,
        target_layer_ids=(0, 1),
        block_size=5,
        num_anchors=1,
        mask_token_id=31,
        markov_rank=4,
        markov_head_type="vanilla",
        confidence_head_alpha=1.0,
        confidence_head_with_markov=True,
    ).build()
    assert target.sparse_attention_backward == backward_impl
    assert draft.config.sparse_attention_backward == "atomic"
    assert len(draft.mtp) == 3
    assert all(layer.attn.backend.attn == "sdpa" for layer in draft.mtp)
    assert all(layer.attn.sparse_attention_backward == "atomic" for layer in draft.mtp)


def _official_attention_reference(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    target_hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Translate the released cache path into equivalent cache-free tensor operations.

    Args:
        layer: DSpark attention module under test.
        hidden_states: Draft states of shape [batch, draft_sequence, hidden].
        target_hidden_states: Target states of shape [batch, context_sequence, hidden].
        position_ids: Positions of shape [batch, context_sequence + draft_sequence].
        attention_mask: Additive mask of shape [batch, 1, draft_sequence,
            context_sequence + draft_sequence].

    Returns:
        Projected attention output of shape [batch, draft_sequence, hidden].
    """

    def rotate(values: torch.Tensor, angles: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
        """Apply the released adjacent-pair complex rotation.

        Args:
            values: Tensor of shape [batch, sequence, channels] or
                [batch, sequence, heads, channels].
            angles: Rotation angles of shape [batch, sequence, rotary_pairs].
            inverse: Whether to conjugate the rotation.

        Returns:
            Rotated tensor with the same shape and dtype as ``values``.
        """
        rotary_dim = angles.shape[-1] * 2
        pairs = torch.view_as_complex(values[..., -rotary_dim:].float().unflatten(-1, (-1, 2)).contiguous())
        rotations = torch.polar(torch.ones_like(angles), angles)
        if values.ndim == 4:
            rotations = rotations.unsqueeze(2)
        if inverse:
            rotations = rotations.conj()
        rotated = torch.view_as_real(pairs * rotations).flatten(-2).to(values.dtype)
        return torch.cat((values[..., :-rotary_dim], rotated), dim=-1)

    context_sequence = target_hidden_states.shape[1]
    target_angles = layer.rotary_emb(position_ids[:, :context_sequence])
    draft_angles = layer.rotary_emb(position_ids[:, context_sequence:])
    query = layer.wq_b(layer.q_norm(layer.wq_a(hidden_states))).unflatten(-1, (layer.num_heads, layer.head_dim))
    query = rotate(query, draft_angles)

    target_kv = rotate(layer.kv_norm(layer.wkv(target_hidden_states)), target_angles)
    target_kv = quantize_cache(target_kv, format="fp8", block_size=32)
    draft_kv = rotate(layer.kv_norm(layer.wkv(hidden_states)), draft_angles)
    draft_kv = quantize_cache(draft_kv, format="fp8", block_size=32)
    kv = torch.cat((target_kv, draft_kv, target_kv.new_zeros(target_kv.shape[0], 1, layer.head_dim)), dim=1)

    bias = attention_mask.expand(-1, layer.num_heads, -1, -1).float()
    sink = layer.sinks_param(query).view(1, layer.num_heads, 1, 1).expand(query.shape[0], -1, query.shape[1], -1)
    logits = torch.einsum("bshd,btd->bhst", query.float(), kv.float()) * layer.head_dim**-0.5
    probabilities = (logits + torch.cat((bias, sink), dim=-1)).softmax(dim=-1)
    attended = torch.einsum("bhst,btd->bshd", probabilities, kv.float()).to(query.dtype)
    attended = rotate(attended, draft_angles, inverse=True)
    attended = attended.reshape(*attended.shape[:2], layer.num_groups, -1)
    return layer.wo_b(layer.wo_a(attended).flatten(2))


def test_released_stage_ownership_and_draft_moe_shape() -> None:
    model = _model()
    keys = set(model.state_dict())
    assert "mtp.0.main_proj.weight" in keys
    assert "mtp.0.main_norm.weight" in keys
    assert not any(key.startswith("mtp.1.main_") for key in keys)
    assert "mtp.2.norm.weight" in keys
    assert "mtp.2.markov_head.embed.weight" in keys
    assert "mtp.2.markov_head.head.weight" in keys
    assert "mtp.2.confidence_head.proj.weight" in keys
    assert model.moe_config.n_routed_experts == 4
    assert model.moe_config.n_activated_experts == 2
    assert model.mtp[-1].confidence_head.proj.weight.dtype == torch.float32
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())


def test_released_checkpoint_roundtrip() -> None:
    backend = BackendConfig(attn="eager", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch")
    model = DeepseekV41DSparkModel(_config(), backend, num_anchors=1, enable_confidence_head=True)
    expected = {key: value.detach().clone() for key, value in model.state_dict().items()}

    released = model.state_dict_adapter.to_hf(model.state_dict())
    assert "embed.weight" in released
    assert "head.weight" in released
    assert "mtp.0.ffn.experts.0.w1.weight" in released
    assert "mtp.2.confidence_head.proj.weight" in released

    restored = model.state_dict_adapter.from_hf(released)
    assert released == {}
    assert restored.keys() == expected.keys()
    for key, value in expected.items():
        torch.testing.assert_close(restored[key], value, rtol=0, atol=0)


def test_released_quantized_checkpoint_targets() -> None:
    backend = BackendConfig(attn="eager", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch")
    config = _config(hidden_size=32)
    model = DeepseekV41DSparkModel(config, backend, num_anchors=1, enable_confidence_head=True)

    released = model.state_dict_adapter.to_hf(model.state_dict(), quantization=True, for_checkpoint_load=True)
    assert released["mtp.0.attn.wq_a.weight"].dtype == torch.float8_e4m3fn
    assert released["mtp.0.attn.wq_a.scale"].dtype == torch.float8_e8m0fnu
    assert released["mtp.0.ffn.experts.0.w1.weight"].dtype == torch.int8
    assert released["mtp.0.ffn.experts.0.w1.weight"].shape == (32, 16)
    assert released["mtp.0.ffn.experts.0.w1.scale"].shape == (32, 1)
    assert released["mtp.2.confidence_head.proj.weight"].dtype == torch.float32


def _released_quantized_source(model: DeepseekV41DSparkModel) -> dict[str, torch.Tensor]:
    """Return released-layout tensors: quantized weights decode to 8, the rest are 3."""
    source = {}
    for key, tensor in model.state_dict_adapter.to_hf(
        model.state_dict(), quantization=True, for_checkpoint_load=True
    ).items():
        if key.endswith(".scale"):
            source[key] = torch.full(tensor.shape, 4.0, dtype=torch.float32).to(tensor.dtype)
        elif tensor.dtype == torch.int8:
            source[key] = torch.full(tensor.shape, 0x44, dtype=torch.int8)
        elif tensor.dtype == torch.float8_e4m3fn:
            source[key] = torch.full(tensor.shape, 2.0, dtype=torch.float32).to(tensor.dtype)
        else:
            source[key] = torch.full_like(tensor, 3).contiguous()
    return source


def test_warm_start_reads_the_draft_embedded_in_a_released_checkpoint(tmp_path: Path) -> None:
    config = _config(hidden_size=32, quantization_config={"quant_method": "fp8"})
    backend = BackendConfig(attn="eager", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch")
    model = DeepseekV41DSparkModel(config, backend, num_anchors=1, enable_confidence_head=True)
    embed_before = model.embed_tokens.weight.detach().clone()
    lm_head_before = model.lm_head.weight.detach().clone()
    source = _released_quantized_source(model)
    source["layers.0.attn.wq_a.weight"] = torch.zeros(2, 2)  # a target tensor in the same checkpoint
    save_file(source, tmp_path / "model.safetensors")

    load_dspark_draft_weights(
        model, str(tmp_path), keep_target_embeddings=True, target_layer_ids=[0, 1], mask_token_id=31
    )

    state = model.state_dict()
    assert (state["mtp.0.attn.wq_a.weight"] == 8).all()
    assert (state["mtp.0.ffn.experts.gate_and_up_projs"] == 8).all()
    assert (state["mtp.2.confidence_head.proj.weight"] == 3).all()
    torch.testing.assert_close(state["embed_tokens.weight"], embed_before, rtol=0, atol=0)
    torch.testing.assert_close(state["lm_head.weight"], lm_head_before, rtol=0, atol=0)


def test_warm_start_keeps_fp32_router_biases(tmp_path: Path) -> None:
    """The recipe casts the draft to BF16 before it loads weights; the router bias must stay FP32."""
    backend = BackendConfig(attn="eager", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch")
    source = DeepseekV41DSparkModel(_config(), backend, num_anchors=1, enable_confidence_head=True)
    # Router biases that BF16 cannot hold, stored in FP32 as the release stores them.
    router_bias = torch.arange(4) / 7 + 0.1
    assert not torch.equal(router_bias.to(torch.bfloat16).float(), router_bias)
    released = source.state_dict_adapter.to_hf(source.state_dict())
    released["mtp.0.ffn.gate.bias"] = router_bias.clone()
    save_file({key: value.contiguous() for key, value in released.items()}, tmp_path / "model.safetensors")

    draft = DeepseekV41DSparkModel(_config(), backend, num_anchors=1, enable_confidence_head=True)
    cast_model_to_dtype(draft, torch.bfloat16)
    load_dspark_draft_weights(
        draft, str(tmp_path), keep_target_embeddings=True, target_layer_ids=[0, 1], mask_token_id=31
    )

    torch.testing.assert_close(draft.mtp[0].ffn.gate.e_score_correction_bias, router_bias, rtol=0, atol=0)
    exported = draft.state_dict_adapter.to_hf(draft.state_dict())
    torch.testing.assert_close(exported["mtp.0.ffn.gate.bias"], router_bias, rtol=0, atol=0)


def test_quantized_checkpoint_load_and_training_resume(tmp_path: Path) -> None:
    config = _config(hidden_size=32, quantization_config={"quant_method": "fp8"})
    backend = BackendConfig(attn="eager", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch")
    model = DeepseekV41DSparkModel(config, backend, num_anchors=1, enable_confidence_head=True)

    source = _released_quantized_source(model)
    checkpoint = tmp_path / "released"
    checkpoint.mkdir()
    save_file(source, checkpoint / "model.safetensors")

    checkpointer = Checkpointer(
        CheckpointingConfig(
            checkpoint_dir=str(tmp_path),
            model_save_format="safetensors",
            save_consolidated=False,
            model_cache_dir=str(tmp_path / "cache"),
            model_repo_id="test/deepseek-v41-dspark",
            dequantize_base_checkpoint=True,
        ),
        dp_rank=0,
        tp_rank=0,
        pp_rank=0,
    )
    try:
        checkpointer.load_model(model, str(checkpoint), is_init_step=True)
        loaded = {key: value.detach().clone() for key, value in model.state_dict().items()}
        assert (loaded["mtp.0.attn.wq_a.weight"] == 8).all()
        assert (loaded["mtp.0.ffn.experts.gate_and_up_projs"] == 8).all()
        assert (loaded["embed_tokens.weight"] == 3).all()
        assert (loaded["mtp.2.confidence_head.proj.weight"] == 3).all()

        trained = tmp_path / "trained"
        checkpointer.save_model(model, str(trained))
        for parameter in model.parameters():
            parameter.detach().zero_()
        checkpointer.load_model(model, str(trained / "model"))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, loaded[key], rtol=0, atol=0)
    finally:
        checkpointer.close()


def test_final_consolidated_export_indexes_every_released_draft_tensor(tmp_path: Path) -> None:
    """The recipe's final save must index the draft under the released names it is saved with."""
    backend = BackendConfig(attn="eager", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch")
    model = DeepseekV41DSparkModel(_config(), backend, num_anchors=1, enable_confidence_head=True)
    # The target checkpoint lists the embedding and head under the names the draft also saves them with.
    target = tmp_path / "target"
    target.mkdir()
    save_file(
        {"embed.weight": torch.zeros(32, 16), "head.weight": torch.zeros(32, 16), "norm.weight": torch.ones(16)},
        target / "model.safetensors",
    )

    checkpointer = Checkpointer(
        CheckpointingConfig(
            checkpoint_dir=str(tmp_path),
            model_save_format="safetensors",
            save_consolidated="final",
            model_cache_dir=str(tmp_path / "cache"),
            model_repo_id=str(target),
            # The draft recipes hand the checkpointer the draft's native names.
            model_state_dict_keys=list(model.state_dict()),
        ),
        dp_rank=0,
        tp_rank=0,
        pp_rank=0,
    )
    try:
        checkpointer.save_model(model, str(tmp_path / "trained"), is_final_checkpoint=True)
    finally:
        checkpointer.close()

    consolidated = tmp_path / "trained" / "model" / "consolidated"
    indexed = set(json.loads((consolidated / "model.safetensors.index.json").read_text())["weight_map"])
    exported = set()
    for shard in consolidated.glob("*.safetensors"):
        with safe_open(shard, framework="pt") as handle:
            exported.update(handle.keys())
    expert_names = {
        f"mtp.{stage}.ffn.experts.{expert}.w{projection}.weight"
        for stage in range(3)
        for expert in range(4)
        for projection in (1, 2, 3)
    }
    assert {"embed.weight", "head.weight"} | expert_names <= indexed
    assert indexed == exported


@pytest.mark.runtime_budget(
    15,
    hard_timeout=70,
    reason="Runs a complete three-stage draft forward/backward, including CPU MoE activation compilation.",
)
def test_cache_free_backbone_forward_and_backward() -> None:
    torch.manual_seed(17)
    model = _model()
    context_sequence = 6
    draft_sequence = 5
    noise_embeddings = torch.randn(1, draft_sequence, 16, requires_grad=True)
    target_hidden_states = torch.randn(1, context_sequence, 32)
    position_ids = torch.tensor([[0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6]])
    attention_mask = torch.zeros(1, 1, draft_sequence, context_sequence + draft_sequence)

    output = model(
        noise_embeddings,
        target_hidden_states,
        position_ids=position_ids,
        attention_mask=attention_mask,
    )
    assert output.normalized_hidden_states.shape == (1, draft_sequence, 16)
    assert torch.isfinite(output.normalized_hidden_states).all()
    output.normalized_hidden_states.square().mean().backward()
    assert noise_embeddings.grad is not None and torch.isfinite(noise_embeddings.grad).all()
    assert model.mtp[0].main_proj.weight.grad is not None
    assert model.mtp[0].ffn.experts.gate_and_up_projs.grad is not None


@pytest.mark.runtime_budget(
    15,
    hard_timeout=70,
    reason="Checks confidence-gradient isolation through all three draft stages and compiled MoE activations.",
)
@pytest.mark.parametrize("stop_gradient", [False, True])
def test_confidence_head_stop_gradient_isolates_the_backbone(stop_gradient: bool) -> None:
    """With stop_gradient the confidence loss trains only the head; without it, it reaches the backbone."""
    torch.manual_seed(19)
    model = _model()
    draft_sequence = 5
    noise_embeddings = torch.randn(1, draft_sequence, 16, requires_grad=True)
    target_hidden_states = torch.randn(1, 6, 32)
    position_ids = torch.tensor([[0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6]])
    attention_mask = torch.zeros(1, 1, draft_sequence, 11)
    previous_token_ids = torch.tensor([[1, 2, 3, 4, 5]])

    output = model(
        noise_embeddings,
        target_hidden_states,
        position_ids=position_ids,
        attention_mask=attention_mask,
        previous_token_ids=previous_token_ids,
        confidence_head_stop_gradient=stop_gradient,
    )
    assert output.confidence_pred is not None
    output.confidence_pred.square().mean().backward()

    final = model.mtp[-1]
    assert final.confidence_head.proj.weight.grad is not None
    backbone_grads = [
        noise_embeddings.grad,
        model.mtp[0].main_proj.weight.grad,
        model.mtp[0].ffn.experts.gate_and_up_projs.grad,
        final.norm.weight.grad,
        final.markov_head.embed.weight.grad,
    ]
    if stop_gradient:
        assert all(grad is None for grad in backbone_grads)
    else:
        assert all(grad is not None for grad in backbone_grads)


def test_sdpa_matches_eager_attention() -> None:
    torch.manual_seed(23)
    eager = _model("eager").eval()
    sdpa = _model("sdpa").eval()
    sdpa.load_state_dict(eager.state_dict())
    context_sequence = 4
    draft_sequence = 5
    noise_embeddings = torch.randn(1, draft_sequence, 16)
    target_hidden_states = torch.randn(1, context_sequence, 32)
    position_ids = torch.tensor([[0, 1, 2, 3, 2, 3, 4, 5, 6]])
    attention_mask = torch.zeros(1, 1, draft_sequence, context_sequence + draft_sequence)
    attention_mask[..., 0] = -torch.inf

    eager_output = eager(
        noise_embeddings,
        target_hidden_states,
        position_ids=position_ids,
        attention_mask=attention_mask,
    )
    sdpa_output = sdpa(
        noise_embeddings,
        target_hidden_states,
        position_ids=position_ids,
        attention_mask=attention_mask,
    )
    torch.testing.assert_close(
        sdpa_output.normalized_hidden_states,
        eager_output.normalized_hidden_states,
        rtol=1e-5,
        atol=1e-6,
    )


def test_attention_matches_official_post_rope_fp8_reference() -> None:
    torch.manual_seed(29)
    model = _model("eager").eval()
    layer = model.mtp[0].attn
    hidden_states = torch.randn(1, 5, 16)
    target_hidden_states = torch.randn(1, 4, 16)
    position_ids = torch.tensor([[0, 1, 2, 3, 1, 2, 3, 4, 5]])
    attention_mask = torch.zeros(1, 1, 5, 9)
    attention_mask[..., 3] = -torch.inf

    expected = _official_attention_reference(
        layer,
        hidden_states,
        target_hidden_states,
        position_ids,
        attention_mask,
    )
    actual = layer(
        hidden_states,
        target_hidden_states,
        position_ids=position_ids,
        attention_mask=attention_mask,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)


def test_markov_and_confidence_heads_follow_released_shapes() -> None:
    model = _model()
    final = model.mtp[-1]
    token_ids = torch.tensor([[1, 2, 3, 4, 5]])
    transition_logits, markov_embeddings = final.markov_head(token_ids)
    confidence = final.confidence_head(torch.randn(1, 5, 16), markov_embeddings)
    assert transition_logits.shape == (1, 5, 32)
    assert markov_embeddings.shape == (1, 5, 4)
    assert confidence.shape == (1, 5)
    assert confidence.dtype == torch.float32


def test_confidence_uses_normalized_states_and_trains_final_norm() -> None:
    torch.manual_seed(41)
    model = _model()
    token_ids = torch.tensor([[1, 2, 3, 4, 5]])
    # Large residuals make raw-state confidence logits explode; normalized ones stay bounded.
    output = model(
        torch.randn(1, 5, 16) * 10000.0,
        torch.randn(1, 4, 32),
        position_ids=torch.tensor([[0, 1, 2, 3, 2, 3, 4, 5, 6]]),
        attention_mask=torch.zeros(1, 1, 5, 9),
        previous_token_ids=token_ids,
    )
    final = model.mtp[-1]
    with torch.no_grad():
        _, markov_embeddings = final.markov_head(token_ids)
        expected = final.confidence_head(output.normalized_hidden_states, markov_embeddings)
    torch.testing.assert_close(output.confidence_pred, expected)
    assert output.confidence_pred.abs().max() < 1.0

    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        output.confidence_pred, torch.full_like(output.confidence_pred, 0.25)
    )
    loss.backward()
    for parameter in (final.norm.weight, final.confidence_head.proj.weight, final.markov_head.embed.weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_official_positions_and_swa_mask_end_before_anchor() -> None:
    model = _model()
    anchors = torch.tensor([[1, 5]])
    keep = torch.tensor([[True, True]])
    positions = model.build_position_ids(anchors, context_sequence=8)
    assert positions.tolist() == [[0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9]]

    mask = model.build_attention_mask(anchors, keep, context_sequence=8, dtype=torch.float32)
    visible = mask[:, 0] == 0
    # Both blocks see target context only through the position before their
    # anchor and every slot in their own parallel draft block.
    assert visible[0, 0, 0]
    assert not visible[0, 0, 1]
    assert visible[0, 0, 8:13].all()
    assert not visible[0, 0, 13:].any()
    assert visible[0, 5, :5].all()
    assert not visible[0, 5, 5]
    assert visible[0, 5, 13:18].all()
    assert not visible[0, 5, 8:13].any()


def test_draft_schedule_must_cover_all_native_stages() -> None:
    config = _config()
    config.compress_ratios = [0, 0]
    backend = BackendConfig(attn="eager", linear="torch", rms_norm="torch_fp32")
    with pytest.raises(ValueError, match="compress_ratios"):
        DeepseekV41DSparkBackbone(config, backend)


def test_draft_declares_the_same_cross_block_fsdp_holders_as_the_base_model() -> None:
    """When the draft is sharded on its own, its attention sinks take the cross-block FSDP unit like the base
    model's (HuiyingLi on #4285); every declared name resolves to fp32 parameters in each draft block."""
    from nemo_automodel.components.models.deepseek_v41.model import DeepseekV41ForCausalLM

    assert list(DeepseekV41DSparkModel._fsdp_shard_across_blocks) == list(
        DeepseekV41ForCausalLM._fsdp_shard_across_blocks
    )
    model = DeepseekV41DSparkModel(
        _config(),
        BackendConfig(attn="eager", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch"),
        num_anchors=1,
        enable_confidence_head=True,
    )
    blocks = [m for m in model.modules() if type(m).__name__ == "_DeepseekV41DSparkBlock"]
    assert blocks
    for name in DeepseekV41DSparkModel._fsdp_shard_across_blocks:
        for block in blocks:
            holders = [m for n, m in block.named_modules() if n == name or n.endswith("." + name)]
            assert holders, (name, [n for n, _ in block.named_modules()][:8])
            assert {p.dtype for h in holders for p in h.parameters()} == {torch.float32}


@pytest.mark.parametrize("cuda", [False, True])
def test_default_backend_uses_grouped_experts_only_on_cuda(monkeypatch: pytest.MonkeyPatch, cuda: bool) -> None:
    """Without an explicit backend, the draft's routed experts take torch_mm on CUDA and the loop elsewhere."""
    from nemo_automodel.components.moe.experts import GroupedExperts

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    model = DeepseekV41DSparkModel(_config(), num_anchors=1, enable_confidence_head=True)
    experts = [module for module in model.modules() if isinstance(module, GroupedExperts)]
    assert len(experts) == 3
    assert {module.use_torch_mm for module in experts} == {cuda}

    explicit = BackendConfig(attn="eager", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch")
    model = DeepseekV41DSparkModel(_config(), explicit, num_anchors=1, enable_confidence_head=True)
    assert not any(module.use_torch_mm for module in model.modules() if isinstance(module, GroupedExperts))


@pytest.mark.runtime_budget(
    20,
    hard_timeout=70,
    reason="Runs the three-stage draft forward/backward once per expert backend, including CPU MoE activation compilation.",
)
def test_grouped_experts_match_the_loop_through_the_draft() -> None:
    """In FP32 the torch_mm experts give the loop's draft outputs and gradients."""
    torch.manual_seed(23)
    loop_model = _model()
    mm_backend = BackendConfig(
        attn="eager", linear="torch", rms_norm="torch_fp32", experts="torch_mm", dispatcher="torch"
    )
    mm_model = DeepseekV41DSparkBackbone(_config(), mm_backend)
    mm_model.load_state_dict(loop_model.state_dict())
    noise_embeddings = torch.randn(1, 5, 16)
    target_hidden_states = torch.randn(1, 6, 32)
    position_ids = torch.tensor([[0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6]])
    attention_mask = torch.zeros(1, 1, 5, 11)
    upstream = torch.randn(1, 5, 16)

    results = []
    for model in (loop_model, mm_model):
        inputs = noise_embeddings.clone().requires_grad_(True)
        output = model(inputs, target_hidden_states, position_ids=position_ids, attention_mask=attention_mask)
        output.normalized_hidden_states.backward(upstream)
        grads = {name: param.grad for name, param in model.named_parameters() if param.grad is not None}
        results.append((output.normalized_hidden_states.detach(), inputs.grad, grads))

    (loop_out, loop_input_grad, loop_grads), (mm_out, mm_input_grad, mm_grads) = results
    assert any("experts.gate_and_up_projs" in name for name in loop_grads)
    assert loop_grads.keys() == mm_grads.keys()
    torch.testing.assert_close(mm_out, loop_out, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(mm_input_grad, loop_input_grad, rtol=1e-5, atol=1e-6)
    for name, grad in loop_grads.items():
        torch.testing.assert_close(mm_grads[name], grad, rtol=1e-5, atol=1e-6, msg=name)
