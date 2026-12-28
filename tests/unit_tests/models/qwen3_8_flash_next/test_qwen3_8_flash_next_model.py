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

"""CPU execution tests for the Qwen3.8-Flash-Next HC decoder."""

import pytest
import torch

from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_8_flash_next.config import (
    Qwen3_8_FlashNextConfig,
    Qwen3_8_FlashNextTextConfig,
)
from nemo_automodel.components.models.qwen3_8_flash_next.engram import Qwen3_8_FlashNextEngramTableConfig
from nemo_automodel.components.models.qwen3_8_flash_next.model import (
    ModelClass,
    Qwen3_8_FlashNextForConditionalGeneration,
)
from nemo_automodel.components.moe.layers import MoEConfig


def _tiny_config() -> Qwen3_8_FlashNextConfig:
    text = Qwen3_8_FlashNextTextConfig(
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
        # The main rotary width is 8 here, so the index head must be at least
        # that wide just like the released 64-rope/128-index configuration.
        indexer_head_dim=8,
        max_position_embeddings=16,
        rope_parameters={
            "rope_theta": 10000.0,
            "rope_type": "default",
            "partial_rotary_factor": 1.0,
        },
        partial_rotary_factor=1.0,
        dtype="float32",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
        tie_word_embeddings=False,
    )
    return Qwen3_8_FlashNextConfig(text_config=text, language_model_only=True, tie_word_embeddings=False)


def _tiny_moe_config(config: Qwen3_8_FlashNextTextConfig) -> MoEConfig:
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
        aux_loss_coeff=config.router_aux_loss_coef,
        norm_topk_prob=True,
        expert_bias=False,
        router_bias=False,
        expert_activation="swiglu",
        softmax_before_topk=True,
        shared_expert_gate=True,
        shared_expert_inter_dim=config.shared_expert_intermediate_size,
        dtype=torch.float32,
    )


def test_pretrained_build_preserves_generation_config_in_export(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A from_pretrained build must round-trip the checkpoint's generation metadata into the export."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from transformers.generation import GenerationConfig

    from nemo_automodel._transformers import model_init
    from nemo_automodel.components.checkpoint.addons import ConsolidatedHFAddon

    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    GenerationConfig(
        eos_token_id=[2, 1],
        do_sample=True,
        temperature=0.7,
        top_p=0.95,
        top_k=20,
    ).save_pretrained(checkpoint_dir)

    _tiny_config().save_pretrained(checkpoint_dir)
    backend = BackendConfig(
        linear="torch",
        attn="sdpa",
        rms_norm="torch",
        experts="torch",
        dispatcher="torch",
        enable_hf_state_dict_adapter=False,
    )
    monkeypatch.setattr(
        model_init, "_resolve_custom_model_cls_for_config", lambda _: Qwen3_8_FlashNextForConditionalGeneration
    )
    monkeypatch.setattr(model_init, "_download_model_weights", lambda *args, **kwargs: None)

    is_custom, model = model_init._init_model(
        cls=MagicMock(),
        pretrained_model_name_or_path_or_config=str(checkpoint_dir),
        attn_implementation="sdpa",
        torch_dtype=torch.float32,
        quantization_config=None,
        force_hf=False,
        backend=backend,
    )
    assert is_custom is True

    export_dir = tmp_path / "export"
    export_dir.mkdir()
    ConsolidatedHFAddon().pre_save(
        model_state=SimpleNamespace(model=[model]),
        hf_metadata_dir=str(export_dir),
        fqn_to_file_index_mapping={},
        tokenizer=None,
        original_model_path=str(checkpoint_dir),
        v4_compatible=False,
    )
    exported = GenerationConfig.from_pretrained(export_dir)

    assert exported.eos_token_id == [2, 1]
    assert exported.do_sample is True
    assert exported.temperature == 0.7
    assert exported.top_p == 0.95
    assert exported.top_k == 20


def test_model_class_alias_selects_qwen3_8_flash_next_conditional_generation() -> None:
    assert ModelClass is Qwen3_8_FlashNextForConditionalGeneration


@pytest.mark.parametrize("backend_source", ["shared", "fa4_yaml", "fa4_typed"])
def test_tiny_qwen3_8_flash_next_forward_backward_and_state_layout(backend_source: str) -> None:
    config = _tiny_config()
    settings = dict(
        linear="torch",
        attn="sdpa" if backend_source == "shared" else "fa4",
        rms_norm="torch",
        experts="torch",
        dispatcher="torch",
        enable_hf_state_dict_adapter=False,
    )
    if backend_source == "shared":
        backend = BackendConfig(**settings)
    elif backend_source == "fa4_yaml":
        backend = ConfigNode(
            {
                "_target_": "nemo_automodel.components.models.common.BackendConfig",
                **settings,
            }
        ).instantiate()
    else:
        backend = BackendConfig(**settings)
    if backend_source != "shared":
        assert isinstance(backend, BackendConfig)
        assert backend.attn == "fa4"
    model = Qwen3_8_FlashNextForConditionalGeneration.from_config(
        config,
        moe_config=_tiny_moe_config(config.text_config),
        backend=backend,
    )
    assert model.backend is not backend
    assert model.backend.attn == settings["attn"]
    assert model.model.language_model.layers["0"].self_attn.backend.attn == settings["attn"]
    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)
    model.train()

    input_ids = torch.randint(2, config.text_config.vocab_size, (2, 6))
    # This CPU test checks configuration wiring and model math. Avoid spending
    # its runtime budget compiling the model's internal pointwise helpers.
    with torch.compiler.set_stance("force_eager"):
        output = model(input_ids=input_ids, output_hidden_states=True)
        loss = output.logits.square().mean()
        loss.backward()

    assert output.logits.shape == (2, 6, config.text_config.vocab_size)
    assert output.hidden_states[0].shape == (2, 6, config.text_config.hidden_size)
    assert output.hidden_states[1].shape == (
        2,
        6,
        config.text_config.hc_count * config.text_config.hidden_size,
    )
    assert output.hidden_states[-1].shape == (2, 6, config.text_config.hidden_size)
    assert torch.isfinite(output.logits).all()
    assert model.get_input_embeddings().weight.grad is not None

    keys = model.state_dict()
    prefix = "model.language_model.layers.0"
    assert f"{prefix}.attn_hyper_connection.hc_norm.weight" in keys
    assert f"{prefix}.attn_hyper_connection.block_inject_weight.weight" in keys
    assert f"{prefix}.self_attn.indexer.index_qk_proj.weight" in keys
    assert f"{prefix}.input_layernorm.weight" not in keys
    assert "model.language_model.hyper_connection_mixer.block_inject_weight.weight" not in keys


@pytest.mark.parametrize(("legacy_attn", "expected"), [("cute", "fa4"), ("flex", "flex")])
def test_legacy_backend_target_still_loads(legacy_attn: str, expected: str, caplog: pytest.LogCaptureFixture) -> None:
    """Existing YAMLs that target the removed model-local backend keep loading; ``cute`` maps to ``fa4``."""
    with caplog.at_level("WARNING"):
        backend = ConfigNode(
            {
                "_target_": "nemo_automodel.components.models.qwen3_8_flash_next.backend.Qwen3_8_FlashNextBackendConfig",
                "attn": legacy_attn,
                "linear": "torch",
            }
        ).instantiate()
    assert isinstance(backend, BackendConfig)
    assert backend.attn == expected
    assert "Qwen3_8_FlashNextBackendConfig is deprecated" in caplog.text
    assert ("use backend.attn='fa4'" in caplog.text) is (legacy_attn == "cute")


def test_output_hidden_states_defaults_to_model_config() -> None:
    config = _tiny_config()
    config.output_hidden_states = True
    model = Qwen3_8_FlashNextForConditionalGeneration.from_config(
        config,
        moe_config=_tiny_moe_config(config.text_config),
        backend=BackendConfig(
            linear="torch",
            attn="sdpa",
            rms_norm="torch",
            experts="torch",
            dispatcher="torch",
            enable_hf_state_dict_adapter=False,
        ),
    )
    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)

    output = model(input_ids=torch.randint(2, config.text_config.vocab_size, (1, 6)))

    assert isinstance(output.hidden_states, torch.Tensor)
    assert output.hidden_states.shape == (1, 6, config.text_config.hidden_size)

    explicit_output = model(
        input_ids=torch.randint(2, config.text_config.vocab_size, (1, 6)),
        output_hidden_states=True,
    )
    assert isinstance(explicit_output.hidden_states, tuple)
    assert len(explicit_output.hidden_states) == config.text_config.num_hidden_layers + 2
    assert explicit_output.hidden_states[-1].shape == (1, 6, config.text_config.hidden_size)


def test_qsa_sparse_training_runs_above_budget() -> None:
    config = _tiny_config()
    config.text_config.indexer_budget = 4
    backend = BackendConfig(
        linear="torch",
        attn="sdpa",
        experts="torch",
        dispatcher="torch",
        enable_hf_state_dict_adapter=False,
    )
    model = Qwen3_8_FlashNextForConditionalGeneration.from_config(
        config,
        moe_config=_tiny_moe_config(config.text_config),
        backend=backend,
    )
    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)

    input_ids = torch.randint(2, config.text_config.vocab_size, (1, 9))
    output = model(input_ids=input_ids)
    output.logits.square().mean().backward()

    assert output.logits.shape == (1, 9, config.text_config.vocab_size)
    assert torch.isfinite(output.logits).all()
    attention = model.model.language_model.layers["0"].self_attn
    assert attention.q_proj.weight.grad is not None
    assert all(not parameter.requires_grad for parameter in attention.indexer.parameters())
    assert all(parameter.grad is None for parameter in attention.indexer.parameters())


def test_released_ple_table_requires_distributed_owner_group() -> None:
    config = _tiny_config()
    config.text_config.ple_layer_ids = [1]
    backend = BackendConfig(
        linear="torch",
        attn="sdpa",
        experts="torch",
        dispatcher="torch",
        enable_hf_state_dict_adapter=False,
    )

    with pytest.raises(RuntimeError, match="must be constructed after torch.distributed initialization"):
        Qwen3_8_FlashNextForConditionalGeneration.from_config(
            config,
            moe_config=_tiny_moe_config(config.text_config),
            backend=backend,
        )


@pytest.mark.parametrize(
    ("vocab_size_base", "divisible_by", "first_modulus", "last_offset", "padded_rows"),
    [
        (20_000_000, 128, 20000003, 300001275, 320001536),  # Qwen3.8-Flash-Next
        (10_000_000, 512, 10000019, 150002747, 160003584),  # Qwen4-35B-A3B
    ],
)
def test_ple_table_layout_follows_checkpoint_config(
    monkeypatch: pytest.MonkeyPatch,
    vocab_size_base: int,
    divisible_by: int,
    first_modulus: int,
    last_offset: int,
    padded_rows: int,
) -> None:
    config = _tiny_config()
    config.text_config.ple_layer_ids = [1]
    config.text_config.ngram_size = 3
    config.text_config.heads_per_ngram = 8
    config.text_config.ple_embed_dim = 32
    config.text_config.ngram_vocab_size_base = vocab_size_base
    config.text_config.make_ngram_vocab_size_divisible_by = divisible_by
    backend = BackendConfig(
        linear="torch",
        attn="sdpa",
        experts="torch",
        dispatcher="torch",
        enable_hf_state_dict_adapter=False,
    )
    # A distributed run builds the table without row storage and binds its owner group later, so the
    # full-size layout can be inspected on one CPU process.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    model = Qwen3_8_FlashNextForConditionalGeneration.from_config(
        config,
        moe_config=_tiny_moe_config(config.text_config),
        backend=backend,
    )

    embedding = model.model.language_model.layers["0"].ple.ple_embedding
    assert embedding.ngram_embedding.owner_group_pending
    assert embedding.ngram_embedding.num_embeddings == padded_rows
    assert embedding.ngram_embedding.embedding_dim == 2
    assert embedding.ngram_heads_vocab_sizes[0].item() == first_modulus
    assert embedding.ngram_heads_offsets[-1].item() == last_offset


def test_engram_owner_markers_are_restored_after_meta_materialization() -> None:
    from nemo_automodel.components.checkpoint.checkpointing import to_empty_parameters_only

    config = _tiny_config()
    config.text_config.ple_layer_ids = [1]
    config.text_config.ngram_size = 3
    config.text_config.heads_per_ngram = 8
    config.text_config.ple_embed_dim = 32
    backend = BackendConfig(
        linear="torch",
        attn="sdpa",
        experts="torch",
        dispatcher="torch",
        enable_hf_state_dict_adapter=False,
    )
    table_config = Qwen3_8_FlashNextEngramTableConfig(num_embeddings=36, embedding_dim=2, initializer_range=0.05)
    with torch.device("meta"):
        model = Qwen3_8_FlashNextForConditionalGeneration.from_config(
            config,
            moe_config=_tiny_moe_config(config.text_config),
            backend=backend,
            engram_table_config=table_config,
        )

    table = model.model.language_model.layers["0"].ple.ple_embedding.ngram_embedding
    assert model.model.language_model.layers["0"]._nemo_disable_activation_checkpointing is True
    original_weight = table.weight
    to_empty_parameters_only(model, device=torch.device("cpu"))
    assert table.weight is not original_weight
    assert not hasattr(table.weight, "_nemo_owner_sharded_spec")
    with torch.no_grad():
        table.weight.fill_(torch.nan)

    model.initialize_weights(buffer_device=torch.device("cpu"), dtype=torch.float32)
    assert torch.isfinite(table.weight).all()
    assert torch.count_nonzero(table.weight) > 0
    assert not hasattr(table.weight, "_nemo_model_owned_dtensor_spec")


def test_generation_config_is_initialized_from_model_config() -> None:
    config = _tiny_config()
    config.eos_token_id = [1, 2]
    config.bos_token_id = 1
    config.pad_token_id = 0
    config.do_sample = True
    config.top_p = 0.95
    config.top_k = 20
    backend = BackendConfig(
        linear="torch",
        attn="sdpa",
        rms_norm="torch",
        experts="torch",
        dispatcher="torch",
        enable_hf_state_dict_adapter=False,
    )

    model = Qwen3_8_FlashNextForConditionalGeneration.from_config(
        config,
        moe_config=_tiny_moe_config(config.text_config),
        backend=backend,
    )

    assert model.generation_config.eos_token_id == [1, 2]
    assert model.generation_config.bos_token_id == 1
    assert model.generation_config.pad_token_id == 0
    assert model.generation_config.do_sample is True
    assert model.generation_config.top_p == 0.95
    assert model.generation_config.top_k == 20


def test_from_pretrained_restores_checkpoint_generation_config(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _tiny_config()
    monkeypatch.setattr(
        Qwen3_8_FlashNextConfig,
        "from_pretrained",
        classmethod(lambda cls, *args, **kwargs: config),
    )
    restored: list[tuple[object, str]] = []

    def fake_restore(model: object, checkpoint: str) -> None:
        restored.append((model, checkpoint))

    monkeypatch.setattr(
        "nemo_automodel.components.models.qwen3_8_flash_next.model.restore_pretrained_generation_config",
        fake_restore,
    )
    backend = BackendConfig(
        linear="torch",
        attn="sdpa",
        rms_norm="torch",
        experts="torch",
        dispatcher="torch",
        enable_hf_state_dict_adapter=False,
    )

    model = Qwen3_8_FlashNextForConditionalGeneration.from_pretrained(
        "/tmp/qwen-checkpoint",
        moe_config=_tiny_moe_config(config.text_config),
        backend=backend,
    )

    assert model.generation_config is not None
    assert len(restored) == 1
    assert restored[0][0] is model
    assert restored[0][1] == "/tmp/qwen-checkpoint"
