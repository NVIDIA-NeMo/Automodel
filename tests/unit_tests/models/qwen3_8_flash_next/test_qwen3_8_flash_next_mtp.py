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

"""CPU tests for the Qwen3.8-Flash-Next MTP head.

Slot ``t`` of the head predicts token ``t + 2`` from the decoder's HyperConnection
streams at slot ``t`` and the input embedding of token ``t + 1``. The expected
values below rebuild the head's own steps by hand (the two pre-fusion norms, the
two projections, the shift of the embedding stream and the stream mixer) and use
the plain decoder-layer forward for the layer body.
"""

import copy
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh

from nemo_automodel.components.distributed.context_parallel import ContextParallelSharder
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_8_flash_next.config import (
    Qwen3_8_FlashNextConfig,
    Qwen3_8_FlashNextTextConfig,
)
from nemo_automodel.components.models.qwen3_8_flash_next.engram import Qwen3_8_FlashNextEngramTableConfig
from nemo_automodel.components.models.qwen3_8_flash_next.layers import Qwen3_8_FlashNextDecoderLayer
from nemo_automodel.components.models.qwen3_8_flash_next.model import Qwen3_8_FlashNextForConditionalGeneration
from nemo_automodel.components.models.qwen3_8_flash_next.state_dict_adapter import Qwen3_8_FlashNextStateDictAdapter
from nemo_automodel.components.moe.layers import MoEConfig
from nemo_automodel.components.moe.parallelizer import apply_cp
from nemo_automodel.components.utils.model_utils import filter_forward_kwargs

# The 31 tensor names the released checkpoint stores for its MTP head.
_CHECKPOINT_MTP_KEYS = {
    "mtp.fc_embedding.weight",
    "mtp.fc_hidden.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.hyper_connection_mixer.hc_norm.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    *(
        f"mtp.layers.0.{name}"
        for name in (
            "attn_hyper_connection.block_inject_weight.weight",
            "attn_hyper_connection.hc_norm.weight",
            "attn_hyper_connection.input_mix_weight_down.weight",
            "attn_hyper_connection.input_mix_weight_up.weight",
            "mlp_hyper_connection.block_inject_weight.weight",
            "mlp_hyper_connection.hc_norm.weight",
            "mlp_hyper_connection.input_mix_weight_down.weight",
            "mlp_hyper_connection.input_mix_weight_up.weight",
            "mlp.experts.down_proj",
            "mlp.experts.gate_up_proj",
            "mlp.gate.weight",
            "mlp.shared_expert.down_proj.weight",
            "mlp.shared_expert.gate_proj.weight",
            "mlp.shared_expert.up_proj.weight",
            "mlp.shared_expert_gate.weight",
            "self_attn.indexer.index_qk_proj.weight",
            "self_attn.indexer.k_layernorm.weight",
            "self_attn.indexer.q_layernorm.weight",
            "self_attn.k_norm.weight",
            "self_attn.k_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.q_proj.weight",
            "self_attn.v_proj.weight",
        )
    ),
}


def _text_config(**overrides) -> Qwen3_8_FlashNextTextConfig:
    """One QSA decoder layer, two HyperConnection streams, QSA sparse above 8 keys."""
    settings = dict(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["full_attention"],
        full_attention_interval=1,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        num_experts=2,
        num_experts_per_tok=1,
        hc_count=2,
        hc_lowrank=4,
        ple_layer_ids=[],
        indexer_budget=8,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        max_position_embeddings=32,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default", "partial_rotary_factor": 1.0},
        partial_rotary_factor=1.0,
        dtype="float32",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
        tie_word_embeddings=False,
    )
    settings.update(overrides)
    return Qwen3_8_FlashNextTextConfig(**settings)


def _moe_config(config: Qwen3_8_FlashNextTextConfig) -> MoEConfig:
    return MoEConfig(
        dim=config.hidden_size,
        inter_dim=config.hidden_size,
        moe_inter_dim=config.moe_intermediate_size,
        n_routed_experts=config.num_experts,
        n_shared_experts=1,
        n_activated_experts=config.num_experts_per_tok,
        n_expert_groups=0,
        n_limited_groups=0,
        train_gate=True,
        gate_bias_update_factor=0.0,
        score_func="softmax",
        route_scale=1.0,
        # The load-balancing auxiliary loss couples every token of a batch by design; it is off so that
        # gradient isolation between packed documents can be checked exactly.
        aux_loss_coeff=0.0,
        norm_topk_prob=True,
        expert_bias=False,
        router_bias=False,
        expert_activation="swiglu",
        softmax_before_topk=True,
        shared_expert_gate=True,
        shared_expert_inter_dim=config.shared_expert_intermediate_size,
        dtype=torch.float32,
    )


def _backend() -> BackendConfig:
    return BackendConfig(
        linear="torch",
        attn="sdpa",
        rms_norm="torch",
        experts="torch",
        dispatcher="torch",
        enable_hf_state_dict_adapter=False,
    )


def _build_model(
    num_nextn_predict_layers: int = 1, mtp_loss_scaling_factor: float = 0.1, **text_overrides
) -> Qwen3_8_FlashNextForConditionalGeneration:
    """Build a tiny FP32 model in training mode with random norm scales in the MTP head."""
    text = _text_config(**text_overrides)
    config = Qwen3_8_FlashNextConfig(text_config=text, language_model_only=True, tie_word_embeddings=False)
    torch.manual_seed(0)
    model = Qwen3_8_FlashNextForConditionalGeneration.from_config(
        config,
        moe_config=_moe_config(text),
        backend=_backend(),
        num_nextn_predict_layers=num_nextn_predict_layers,
        mtp_loss_scaling_factor=mtp_loss_scaling_factor,
    )
    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)
    if model.mtp is not None:
        # Norm scales start at zero (identity); random values make every norm weight count.
        for name, parameter in model.mtp.named_parameters():
            if "norm" in name:
                torch.nn.init.normal_(parameter, std=0.3)
    model.train()
    return model


def _gemma_rms_norm(states: torch.Tensor, weight: torch.Tensor, groups: int, eps: float) -> torch.Tensor:
    """RMS-normalize ``groups`` equal groups of the last axis of [..., width] and scale by ``1 + weight``."""
    grouped = states.unflatten(-1, (groups, -1))
    grouped = grouped * torch.rsqrt(grouped.pow(2).mean(-1, keepdim=True) + eps)
    return grouped.flatten(-2) * (1.0 + weight)


def _expected_mtp_states(
    model: Qwen3_8_FlashNextForConditionalGeneration,
    input_ids: torch.Tensor,
    has_next: torch.Tensor,
    position_ids: torch.Tensor,
    **forward_kwargs,
) -> torch.Tensor:
    """Rebuild the head's output by hand.

    Args:
        model: Model whose weights are read.
        input_ids: Token IDs of shape [batch, sequence].
        has_next: Bool tensor of shape [batch, sequence]: slot ``t`` has a following token ``t + 1``
            in the same row and document.
        position_ids: Positions of shape [batch, sequence].
        **forward_kwargs: Mask and packing arguments shared by the decoder and the MTP layer.

    Returns:
        Tensor of shape [batch, sequence, hidden].
    """
    text = model.config.text_config
    decoder = model.model.language_model
    layer = model.mtp.layers[0]
    streams_count, hidden_size, eps = text.hc_count, text.hidden_size, text.rms_norm_eps
    trunk = model(input_ids=input_ids, position_ids=position_ids, output_hidden_states=True, **forward_kwargs)
    trunk_streams = trunk.hidden_states[-2]  # the streams that enter the decoder's final mixer

    embeddings = decoder.embed_tokens.weight[input_ids]
    following = torch.zeros_like(embeddings)
    following[:, :-1] = embeddings[:, 1:]
    following = following * has_next.unsqueeze(-1)

    hidden = _gemma_rms_norm(trunk_streams, layer.hnorm.weight, 1, eps)
    embedding = _gemma_rms_norm(following, layer.enorm.weight, 1, eps)
    fused = F.linear(hidden.unflatten(-1, (streams_count, hidden_size)), layer.fc_hidden.weight)
    fused = fused + F.linear(embedding, layer.fc_embedding.weight).unsqueeze(-2)

    cos, sin = decoder.rotary_emb(embeddings, position_ids.unsqueeze(0).expand(3, -1, -1))
    width = cos.shape[-1] // 2
    body = Qwen3_8_FlashNextDecoderLayer.forward(
        layer,
        fused.flatten(-2),
        freqs_cis=torch.cat((cos[..., :width], sin[..., :width]), dim=-1),
        **forward_kwargs,
    )

    mixer = layer.hyper_connection_mixer
    normalized = _gemma_rms_norm(body, mixer.hc_norm.weight, streams_count, eps)
    gates = F.silu(F.linear(normalized, mixer.input_mix_weight_down.weight) / streams_count)
    gates = torch.sigmoid(F.linear(gates, mixer.input_mix_weight_up.weight))
    return (
        gates.unflatten(-1, (streams_count, hidden_size)) * normalized.unflatten(-1, (streams_count, hidden_size))
    ).mean(-2)


def test_padded_rows_match_by_hand_fusion_and_leave_the_decoder_unchanged() -> None:
    model = _build_model(mtp_loss_scaling_factor=0.3)
    # Row 0 fills the row and is long enough for QSA to drop keys (11 visible keys at the end, budget 8);
    # row 1 ends at slot 6, so slot 6 has no following token and slots 7.. are padding.
    input_ids = torch.randint(2, 64, (2, 12))
    attention_mask = torch.ones(2, 12, dtype=torch.long)
    attention_mask[1, 7:] = 0
    position_ids = torch.arange(12).expand(2, -1)
    has_next = torch.ones(2, 12, dtype=torch.bool)
    has_next[0, 11] = False
    has_next[1, 6:] = False

    with torch.compiler.set_stance("force_eager"):
        output = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
        expected = _expected_mtp_states(model, input_ids, has_next, position_ids, attention_mask=attention_mask)

        (states,) = output.mtp_per_depth_h
        assert output.mtp_loss_scaling_factor == 0.3
        valid = attention_mask.bool()
        torch.testing.assert_close(states[valid], expected[valid], rtol=1e-5, atol=1e-6)

        # The head is opt-in and a pure addition: the same weights without it give the same logits,
        # and evaluation does not run it.
        plain = _build_model(num_nextn_predict_layers=0)
        assert plain.mtp is None and not plain.mtp_config.enabled
        assert not any(key.startswith("mtp.") for key in plain.state_dict())
        plain.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("mtp.")})
        plain_output = plain(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
        assert torch.equal(plain_output.logits, output.logits)
        assert plain_output.mtp_per_depth_h is None
        model.eval()
        evaluated = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
        assert evaluated.mtp_per_depth_h is None
        assert torch.equal(evaluated.logits, output.logits)


def test_packed_documents_do_not_see_each_other() -> None:
    model = _build_model()
    # Three documents of 11, 3 and 2 tokens with disjoint vocabularies; the first is long enough for
    # QSA to drop keys. Positions restart in every document.
    documents = [torch.arange(2, 13), torch.arange(20, 23), torch.arange(30, 32)]
    boundaries = [0, 11, 14, 16]
    input_ids = torch.cat(documents).unsqueeze(0)
    position_ids = torch.cat([torch.arange(len(document)) for document in documents]).unsqueeze(0)
    cu_seqlens = torch.tensor(boundaries, dtype=torch.int32)
    has_next = torch.ones(1, 16, dtype=torch.bool)
    has_next[0, [10, 13, 15]] = False

    with torch.compiler.set_stance("force_eager"):
        (packed,) = model(input_ids=input_ids, position_ids=position_ids, cu_seqlens=cu_seqlens).mtp_per_depth_h
        expected = _expected_mtp_states(model, input_ids, has_next, position_ids, cu_seqlens=cu_seqlens)
        torch.testing.assert_close(packed, expected, rtol=1e-5, atol=1e-6)

        for document, start, end in zip(documents, boundaries, boundaries[1:]):
            # Each document's states are what the document gives alone ...
            (alone,) = model(input_ids=document.unsqueeze(0)).mtp_per_depth_h
            torch.testing.assert_close(packed[:, start:end], alone, rtol=1e-5, atol=1e-6)
            # ... and do not move when every other document is replaced.
            other_ids = input_ids.clone()
            other_ids[0, :start] = 40
            other_ids[0, end:] = 41
            (other,) = model(input_ids=other_ids, position_ids=position_ids, cu_seqlens=cu_seqlens).mtp_per_depth_h
            assert torch.equal(other[:, start:end], packed[:, start:end])

        # No gradient crosses a boundary in either direction: a loss on the middle document's MTP
        # states leaves the embedding rows of the other documents' tokens untouched.
        embedding = model.get_input_embeddings().weight
        (gradient,) = torch.autograd.grad(packed[:, 11:14].square().sum(), embedding)
        assert gradient[20:23].abs().sum() > 0
        assert gradient[2:13].abs().sum() == 0
        assert gradient[30:32].abs().sum() == 0


def test_seq_lens_and_document_ids_give_the_same_packed_forward() -> None:
    model = _build_model()
    # Documents of 11, 3 and 2 tokens and two slots of padding at the row tail.
    input_ids = torch.cat([torch.arange(2, 13), torch.arange(20, 23), torch.arange(30, 32), torch.zeros(2).long()])
    row = {
        "input_ids": input_ids.unsqueeze(0),
        "position_ids": torch.cat([torch.arange(length) for length in (11, 3, 2, 2)]).unsqueeze(0),
    }

    def lengths(*real: int) -> dict[str, torch.Tensor | str]:
        # The THD collater's batch: the last document's padded length takes the row tail.
        padded = [*real[:-1], 18 - sum(real[:-1])]
        return {"seq_lens": torch.tensor([real]), "seq_lens_padded": torch.tensor([padded]), "qkv_format": "thd"}

    with torch.compiler.set_stance("force_eager"):
        from_ids = model(**row, _packed_seq_ids=torch.tensor([[1] * 11 + [2] * 3 + [3] * 2 + [0] * 2]))
        from_lengths = model(**row, **lengths(11, 3, 2))
        moved_start = model(**row, **lengths(10, 4, 2))
    assert torch.equal(from_lengths.logits, from_ids.logits)
    assert torch.equal(from_lengths.mtp_per_depth_h[0], from_ids.mtp_per_depth_h[0])
    # A document start moved by one slot is a different batch on this entry too.
    assert not torch.equal(moved_start.logits, from_ids.logits)
    assert not torch.equal(moved_start.mtp_per_depth_h[0], from_ids.mtp_per_depth_h[0])


def test_pipeline_stages_carry_the_next_token_embeddings_to_the_head() -> None:
    model = _build_model(num_hidden_layers=2, layer_types=["full_attention", "full_attention"])
    text = model.config.text_config
    # Mimic the pipeline stage builder: deep-copy, then drop the modules a stage does not own.
    first = copy.deepcopy(model)
    del first.model.language_model.layers["1"]
    first.model.language_model.hyper_connection_mixer = None
    first.lm_head = None
    first.mtp = None
    last = copy.deepcopy(model)
    del last.model.language_model.layers["0"]
    last.model.language_model.embed_tokens = None

    planned = [["model.language_model.embed_tokens", "model.language_model.layers.0"], ["lm_head"]]
    customized = model.customize_pipeline_stage_modules(planned, layers_prefix="model.language_model.")
    assert customized[0] == planned[0]
    assert customized[1] == ["lm_head", "model.language_model.hyper_connection_mixer", "mtp"]

    width = (text.hc_count + 1) * text.hidden_size
    _, first_outputs = first.get_pipeline_stage_metas(is_first=True, microbatch_size=2, seq_len=12, dtype=torch.float32)
    last_inputs, last_outputs = last.get_pipeline_stage_metas(
        is_first=False, microbatch_size=2, seq_len=12, dtype=torch.float32
    )
    assert [tuple(meta.shape) for meta in first_outputs] == [(2, 12, width)]
    assert [tuple(meta.shape) for meta in last_inputs] == [(2, 12, width)]
    assert [tuple(meta.shape) for meta in last_outputs] == [
        (2, 12, text.vocab_size),
        (2, 12, text.hidden_size),
        (2, 12),
    ]
    assert last_outputs[2].dtype == torch.int32

    input_ids = torch.randint(2, 64, (2, 12))
    with torch.compiler.set_stance("force_eager"):
        whole = model(input_ids=input_ids)
        exchanged = first(input_ids=input_ids).logits
        assert exchanged.shape == (2, 12, width)
        logits, states, document_ids = last(exchanged)
        torch.testing.assert_close(logits, whole.logits, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(states, whole.mtp_per_depth_h[0], rtol=1e-5, atol=1e-6)
        assert document_ids.dtype == torch.int32 and not document_ids.any()

        # A packed row: the last stage reports each slot's document, and the documents stay apart.
        packed_ids = torch.tensor([[1] * 5 + [2] * 7])
        packed_whole = model(input_ids=input_ids[:1], _packed_seq_ids=packed_ids)
        _, states, document_ids = last(
            first(input_ids=input_ids[:1], _packed_seq_ids=packed_ids).logits, _packed_seq_ids=packed_ids
        )
        torch.testing.assert_close(states, packed_whole.mtp_per_depth_h[0], rtol=1e-5, atol=1e-6)
        assert document_ids.tolist() == [[0] * 5 + [1] * 7]
        assert not torch.allclose(states, whole.mtp_per_depth_h[0][:1])

        # The MTP loss on the last stage reaches the embedding table on the first stage.
        embedding = first.get_input_embeddings().weight
        (gradient,) = torch.autograd.grad(last(first(input_ids=input_ids).logits)[1].square().sum(), embedding)
        (expected_gradient,) = torch.autograd.grad(
            model(input_ids=input_ids).mtp_per_depth_h[0].square().sum(), model.get_input_embeddings().weight
        )
        torch.testing.assert_close(gradient, expected_gradient, rtol=1e-4, atol=1e-6)

        # Evaluation keeps the stage contract and sends zeros for the states it does not compute.
        first.eval()
        last.eval()
        logits, states, document_ids = last(first(input_ids=input_ids).logits)
        assert logits.shape == (2, 12, text.vocab_size) and not states.any() and not document_ids.any()


def test_adapter_keeps_checkpoint_mtp_keys_only_when_the_head_is_built() -> None:
    model = _build_model()
    text = _text_config(ple_layer_ids=[1], ple_embed_dim=3, split_ngram_parts=4)
    engram = "nemo_automodel.components.models.qwen3_8_flash_next.engram.dist."
    with (
        patch(engram + "is_initialized", return_value=True),
        patch(engram + "get_world_size", return_value=2),
        patch(engram + "get_rank", return_value=1),
    ):
        table = Qwen3_8_FlashNextEngramTableConfig(num_embeddings=16, embedding_dim=3).build(
            process_group=Mock(), dtype=torch.float32
        )

    def adapter(load_mtp: bool) -> Qwen3_8_FlashNextStateDictAdapter:
        return Qwen3_8_FlashNextStateDictAdapter(
            config=text,
            moe_config=_moe_config(text),
            backend=_backend(),
            engram_table=table,
            dtype=torch.float32,
            load_mtp=load_mtp,
        )

    native = {key: torch.randn_like(value) for key, value in model.state_dict().items() if key.startswith("mtp.")}
    assert len(native) == 31

    checkpoint = adapter(True).to_hf(native)
    assert set(checkpoint) == _CHECKPOINT_MTP_KEYS
    assert set(adapter(True).get_hf_state_dict_keys(native)) == _CHECKPOINT_MTP_KEYS
    restored = adapter(True).from_hf(checkpoint)
    assert set(restored) == set(native)
    for key, value in native.items():
        assert torch.equal(restored[key], value), key

    assert adapter(False).to_hf(native) == {}
    assert adapter(False).from_hf(checkpoint) == {}


@pytest.mark.parametrize(
    ("text_overrides", "message"),
    [
        ({"mtp_num_hidden_layers": 2}, "one MTP layer"),
        ({"mtp_use_dedicated_embeddings": True}, "mtp_use_dedicated_embeddings"),
        ({"mtp": {"hybrid": False}}, "mtp.hybrid"),
        ({"mtp": {"layer_types": ["linear_attention"]}}, "mtp.layer_types"),
        ({"mtp": {"mtp_use_hidden_state_from_layer": 3}}, "mtp_use_hidden_state_from_layer"),
        ({"mtp": {"rope_theta": 5.0}}, "mtp.rope_theta"),
        ({"mtp": {"num_hidden_layers": 2}}, "one MTP layer"),
    ],
)
def test_unsupported_mtp_settings_are_rejected(text_overrides: dict, message: str) -> None:
    block = {
        "hybrid": True,
        "layer_types": ["full_attention"],
        "mtp_use_hidden_state_from_layer": None,
        "num_hidden_layers": 1,
        "rope_theta": 10000.0,
    }
    overrides = dict(text_overrides)
    overrides["mtp"] = {**block, **overrides.get("mtp", {})}
    with pytest.raises(ValueError, match=message):
        _build_model(**overrides)
    # The same settings load when the head is not requested.
    assert _build_model(num_nextn_predict_layers=0, **overrides).mtp is None


def test_only_one_mtp_depth_is_accepted() -> None:
    with pytest.raises(ValueError, match="num_nextn_predict_layers=0"):
        _build_model(num_nextn_predict_layers=2)


def _cp_parity_losses(
    model: Qwen3_8_FlashNextForConditionalGeneration,
    logits: torch.Tensor,
    mtp_states: torch.Tensor,
    labels: torch.Tensor,
    mtp_targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the summed next-token and MTP cross-entropies of [batch, sequence] slots."""
    main = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="sum")
    mtp = F.cross_entropy(
        model.lm_head(mtp_states).flatten(0, 1), mtp_targets.flatten(), ignore_index=-100, reduction="sum"
    )
    return main, mtp


def _mtp_cp_parity_worker(rank: int, world_size: int, store_path: str) -> None:
    """Run the recipe's CP steps on one of two ranks and compare with the same model at CP1."""
    try:
        torch.set_num_threads(1)
        dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=world_size)
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("cp",))
        with torch.compiler.set_stance("force_eager"):
            # Rows longer than the QSA budget (8 tokens plus the open block), so most queries drop keys.
            cases = (
                # 22 tokens: CP pads to 24. Slot 11 (rank 0's last) takes the embedding of rank 1's first
                # token; slot 21 is followed by CP padding.
                (22, None),
                # A document ends exactly at the rank boundary (12) and a short one starts there.
                (24, (0, 12, 15, 24)),
                # A document straddles the rank boundary.
                (24, (0, 5, 24)),
            )
            for length, boundaries in cases:
                reference = _build_model(
                    num_hidden_layers=2, layer_types=["full_attention", "full_attention"], max_position_embeddings=64
                )
                cp_model = copy.deepcopy(reference)
                apply_cp(cp_model, mesh["cp"])

                input_ids = (torch.arange(length) * 7 % 61 + 2).view(1, length)
                spans = list(zip(boundaries, boundaries[1:])) if boundaries else [(0, length)]
                labels = torch.full((1, length), -100)
                expected_targets = torch.full((1, length), -100)
                for start, end in spans:
                    labels[0, start : end - 1] = input_ids[0, start + 1 : end]
                    expected_targets[0, start : end - 2] = input_ids[0, start + 2 : end]
                batch = {"input_ids": input_ids.clone(), "labels": labels.clone()}
                reference_kwargs = {}
                if boundaries:
                    position_ids = torch.cat([torch.arange(end - start) for start, end in spans]).view(1, length)
                    cu_seqlens = torch.tensor(boundaries, dtype=torch.int32)
                    # The CP batch carries the loader contract; the reference takes explicit boundaries.
                    document_ids = torch.repeat_interleave(
                        torch.arange(1, len(boundaries)), torch.tensor(boundaries).diff()
                    ).view(1, length)
                    batch.update(position_ids=position_ids.clone(), _packed_seq_ids=document_ids)
                    reference_kwargs = {"position_ids": position_ids, "cu_seqlens": cu_seqlens}

                reference_output = reference(input_ids=input_ids, **reference_kwargs)
                (reference_states,) = reference_output.mtp_per_depth_h
                reference_main, reference_mtp = _cp_parity_losses(
                    reference, reference_output.logits, reference_states, labels, expected_targets
                )
                (reference_main + 0.1 * reference_mtp).backward()

                # The recipe's order: global MTP targets, then the model-owned sharder.
                mtp_inputs = cp_model.prepare_mtp_inputs_for_cp(batch, ignore_index=-100)
                torch.testing.assert_close(mtp_inputs.targets[0], expected_targets, rtol=0, atol=0)
                sharder = ContextParallelSharder(cp_model, mesh, batch, padding_token_id=0)
                train_context, local_batch = sharder.shard(batch)
                local_targets = sharder.shard_token_tensor(mtp_inputs.targets[0], seq_dim=1, fill=-100)
                local_labels = local_batch.pop("labels")
                # FSDP all-gathers a sharded table on every call, so the ranks must make the same lookups.
                lookups = []
                counter = cp_model.model.language_model.embed_tokens.register_forward_hook(
                    lambda module, args, output: lookups.append(output.shape[1])
                )
                with train_context():
                    cp_output = cp_model(**filter_forward_kwargs(cp_model, local_batch))
                counter.remove()
                assert len(lookups) == 1, f"rank {rank} made {len(lookups)} embedding lookups"
                (cp_states,) = cp_output.mtp_per_depth_h

                local_length = cp_states.shape[1]
                start = rank * local_length
                real = max(0, min(length - start, local_length))
                assert real > 0
                torch.testing.assert_close(
                    cp_states[:, :real], reference_states[:, start : start + real], rtol=1e-5, atol=1e-6
                )
                torch.testing.assert_close(
                    cp_output.logits[:, :real], reference_output.logits[:, start : start + real], rtol=1e-5, atol=1e-6
                )

                cp_main, cp_mtp = _cp_parity_losses(cp_model, cp_output.logits, cp_states, local_labels, local_targets)
                (cp_main + 0.1 * cp_mtp).backward()
                losses = torch.stack((cp_main.detach(), cp_mtp.detach()))
                dist.all_reduce(losses)
                torch.testing.assert_close(losses[0], reference_main.detach(), rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(losses[1], reference_mtp.detach(), rtol=1e-5, atol=1e-6)

                # Rank-local parameter gradients sum to the CP1 gradient, the MTP head and the embedding included.
                reference_parameters = dict(reference.named_parameters())
                compared_mtp_gradients = 0
                for name, parameter in cp_model.named_parameters():
                    gradient = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad.clone()
                    dist.all_reduce(gradient)
                    reference_gradient = reference_parameters[name].grad
                    if reference_gradient is None:
                        assert gradient.abs().sum() == 0, name
                        continue
                    torch.testing.assert_close(gradient, reference_gradient, rtol=2e-4, atol=2e-6, msg=name)
                    compared_mtp_gradients += int(name.startswith("mtp.") and bool(reference_gradient.abs().sum() > 0))
                assert compared_mtp_gradients > 0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.timeout(120)
def test_two_rank_context_parallel_mtp_matches_cp1(tmp_path: Path) -> None:
    mp.spawn(_mtp_cp_parity_worker, args=(2, str(tmp_path / "qwen3-8-flash-next-mtp-cp-gloo")), nprocs=2, join=True)


def _preembedded_boundary_worker(rank, store_path):
    from nemo_automodel.components.models.qwen3_8_flash_next.mtp import next_token_embeddings

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2)
    try:
        # Values stand for post-injection embeddings, not vocabulary IDs. Rank one's first
        # token is inside an image. Its gradient must come from rank zero's last slot.
        full = torch.arange(24.0).reshape(1, 8, 3)
        ctx = SimpleNamespace(size=2, rank=rank, group=dist.group.WORLD, local_sequence_start=4 * rank,
                              global_sequence_length=8, global_padding_mask=None, global_cu_seqlens=None)
        for cut in (False, True):
            ctx.global_cu_seqlens = torch.tensor([0, 4, 8]) if cut else None
            local = full[:, rank * 4 : (rank + 1) * 4].clone().requires_grad_()
            ref = full.clone().requires_grad_()
            expected = next_token_embeddings(ref, cu_seqlens=ctx.global_cu_seqlens)
            actual = next_token_embeddings(local, cp_context=ctx)
            torch.testing.assert_close(actual, expected.chunk(2, dim=1)[rank])
            actual.sum().backward()
            expected.sum().backward()
            torch.testing.assert_close(local.grad, ref.grad.chunk(2, dim=1)[rank])
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(60)
def test_preembedded_mtp_boundary_value_and_gradient(tmp_path):
    mp.spawn(_preembedded_boundary_worker, args=(str(tmp_path / "image-mtp"),), nprocs=2, join=True)
