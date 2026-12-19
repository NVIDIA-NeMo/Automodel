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
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from huggingface_hub import save_torch_state_dict
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM, PretrainedConfig

from nemo_automodel import export_merged_peft_checkpoint
from nemo_automodel._transformers.peft_export import (
    _copy_views_to_own_storage,
    _merge_and_get_hf_state_dict,
    _to_host_preserving_sharing,
)
from nemo_automodel.components._peft.lora import LinearLoRA
from nemo_automodel.components._peft.lora_experts import GroupedExpertsDeepEPLoRA, GroupedExpertsLoRA
from nemo_automodel.components.checkpoint.stateful_wrappers import ModelState
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.nemotron_v3.state_dict_adapter import NemotronV3StateDictAdapter
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.experts import GroupedExperts, GroupedExpertsDeepEP

_NUM_EXPERTS = 4
_REQUESTED_RANK = 6
_ACTIVATED_EXPERTS = 2
_EXPERT_RANK = _REQUESTED_RANK // _ACTIVATED_EXPERTS
_HIDDEN = 8
_INTERMEDIATE = 6


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_host_transfer_preserves_shared_views(device):
    base = torch.arange(24, dtype=torch.float32, device=device).reshape(4, 6)
    state_dict = {
        "weight": base,
        "tied_weight": base,
        "transpose": base.T,
        "slice": base[1:, 1::2],
        "byte_view": base.view(torch.uint8),
        "empty": torch.empty(0, device=device),
        "scalar": torch.tensor(3, device=device),
    }

    host = _to_host_preserving_sharing(state_dict)

    assert host.keys() == state_dict.keys()
    for key, tensor in state_dict.items():
        assert host[key].device.type == "cpu"
        assert host[key].dtype == tensor.dtype
        assert host[key].stride() == tensor.stride()
        assert host[key].storage_offset() == tensor.storage_offset()
        torch.testing.assert_close(host[key], tensor.cpu(), rtol=0, atol=0)
    for key in ("tied_weight", "transpose", "slice", "byte_view"):
        assert host[key].untyped_storage().data_ptr() == host["weight"].untyped_storage().data_ptr()
    if device == "cuda":
        host["slice"].fill_(-1)
        torch.testing.assert_close(base, torch.arange(24, dtype=torch.float32, device=device).reshape(4, 6))


def test_views_are_copied_to_own_storage_and_whole_tensors_are_kept(tmp_path):
    """Views into a shared storage become tensors the Hub writer accepts; tied weights stay one tensor."""
    grouped = torch.arange(48, dtype=torch.float32).reshape(2, 4, 6)
    scale = torch.arange(3, dtype=torch.float32)
    weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    state_dict = {
        "weight": weight,
        "tied_weight": weight,
        "experts.0": grouped[0].T,
        "experts.1": grouped[1].T,
        "alpha_pre": scale[0:1],
        "alpha_post": scale[1:2],
        "empty": torch.empty(0),
        "scalar": torch.tensor(3.0),
    }
    views = ("experts.0", "experts.1", "alpha_pre", "alpha_post")
    expected = {key: tensor.clone() for key, tensor in state_dict.items()}

    consumed = dict(state_dict)
    copied = _copy_views_to_own_storage(consumed)

    assert not consumed
    assert list(copied) == list(state_dict)
    for key, tensor in state_dict.items():
        if key in views:
            assert copied[key].is_contiguous()
            assert copied[key].untyped_storage().nbytes() == copied[key].nbytes
        else:
            assert copied[key] is tensor
        torch.testing.assert_close(copied[key], expected[key], rtol=0, atol=0)

    save_torch_state_dict(copied, tmp_path, shared_tensors_to_discard=["tied_weight"])
    stored = load_file(tmp_path / "model.safetensors")
    assert stored.keys() == state_dict.keys() - {"tied_weight"}
    for key, tensor in stored.items():
        torch.testing.assert_close(tensor, expected[key], rtol=0, atol=0)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_export_tied_embeddings_omits_duplicate_lm_head(tmp_path, device):
    """Export keeps tied embedding storage shared when moving CUDA weights to CPU."""
    torch.manual_seed(1234)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    model = LlamaForCausalLM(config).to(device=device, dtype=torch.bfloat16)
    projection = LinearLoRA(
        model.model.layers[0].self_attn.q_proj,
        dim=2,
        alpha=4,
        use_memory_efficient_lora=False,
    ).to(device=device, dtype=torch.bfloat16)
    model.model.layers[0].self_attn.q_proj = projection
    with torch.no_grad():
        projection.lora_A.weight.normal_()
        projection.lora_B.weight.normal_()
    expected_projection = projection.materialize_effective_weight().detach().cpu().clone()
    expected_embedding = model.model.embed_tokens.weight.detach().cpu().clone()
    assert model.lm_head.weight is model.model.embed_tokens.weight

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    adapter_state = {key: tensor.cpu() for key, tensor in ModelState(model, is_peft=True).state_dict().items()}
    save_file(adapter_state, adapter_dir / "adapter_model.safetensors")
    (adapter_dir / "automodel_peft_config.json").write_text("{}", encoding="utf-8")
    with torch.no_grad():
        projection.lora_A.weight.zero_()
        projection.lora_B.weight.zero_()

    output_dir = export_merged_peft_checkpoint(
        model, adapter_path=adapter_dir, output_dir=tmp_path / "merged", max_shard_size=300
    )

    exported = _load_sharded_state_dict(output_dir)
    assert "lm_head.weight" not in exported
    assert not any("lora_" in key for key in exported)
    torch.testing.assert_close(exported["model.embed_tokens.weight"], expected_embedding, rtol=0, atol=0)
    torch.testing.assert_close(exported["model.layers.0.self_attn.q_proj.weight"], expected_projection, rtol=0, atol=0)
    reloaded, loading_info = AutoModelForCausalLM.from_pretrained(
        output_dir, dtype=torch.bfloat16, local_files_only=True, output_loading_info=True
    )
    assert not loading_info["missing_keys"]
    assert not loading_info["unexpected_keys"]
    assert reloaded.lm_head.weight is reloaded.model.embed_tokens.weight
    torch.testing.assert_close(reloaded.lm_head.weight, expected_embedding, rtol=0, atol=0)


def _llama_with_saved_adapter(adapter_dir, rename=lambda name: name) -> tuple[LlamaForCausalLM, torch.Tensor]:
    """A one-layer Llama whose query projection is a LoRA layer, and its adapter saved in ``adapter_dir``.

    Args:
        adapter_dir: Directory to create for ``adapter_model.safetensors``.
        rename: Applied to each adapter tensor name before saving.

    Returns:
        The model with its factors zeroed after the save, and the trained effective weight of the projection,
        shape [hidden, hidden].
    """
    torch.manual_seed(1234)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(config)
    projection = LinearLoRA(model.model.layers[0].self_attn.q_proj, dim=2, alpha=4, use_memory_efficient_lora=False)
    model.model.layers[0].self_attn.q_proj = projection
    with torch.no_grad():
        projection.lora_A.weight.normal_()
        projection.lora_B.weight.normal_()
    expected = projection.materialize_effective_weight().detach().clone()
    adapter_dir.mkdir()
    adapter_state = ModelState(model, is_peft=True).state_dict()
    save_file({rename(key): tensor for key, tensor in adapter_state.items()}, adapter_dir / "adapter_model.safetensors")
    (adapter_dir / "automodel_peft_config.json").write_text("{}", encoding="utf-8")
    with torch.no_grad():
        projection.lora_A.weight.zero_()
        projection.lora_B.weight.zero_()
    return model, expected


def test_export_applies_the_key_mapping_to_adapter_names(tmp_path):
    """An adapter saved under other module names is merged once its names are mapped onto the model's."""
    model, expected = _llama_with_saved_adapter(
        tmp_path / "adapter", lambda name: name.replace("base_model.model.model.", "base_model.model.backbone.")
    )
    saved = load_file(tmp_path / "adapter" / "adapter_model.safetensors")
    assert "base_model.model.backbone.layers.0.self_attn.q_proj.lora_B.weight" in saved

    output_dir = export_merged_peft_checkpoint(
        model,
        adapter_path=tmp_path / "adapter",
        output_dir=tmp_path / "merged",
        key_mapping={r"^backbone\.": "model."},
    )

    exported = load_file(output_dir / "model.safetensors")
    torch.testing.assert_close(exported["model.layers.0.self_attn.q_proj.weight"], expected, rtol=0, atol=0)


class _BaseFileCopier:
    """A model-owned consolidated-metadata exporter that copies one file of the base checkpoint."""

    def validate(self, *, tokenizer, original_model_path) -> None:
        assert Path(original_model_path, "contract.json").is_file()

    def save(self, *, hf_metadata_dir, tokenizer, original_model_path, v4_compatible) -> None:
        shutil.copy2(Path(original_model_path, "contract.json"), hf_metadata_dir)


def test_export_hands_the_base_path_to_the_models_metadata_exporter(tmp_path):
    """With ``original_model_path``, a model that writes its own checkpoint files can copy them from the base."""
    model, _ = _llama_with_saved_adapter(tmp_path / "adapter")
    base = tmp_path / "base"
    base.mkdir()
    (base / "contract.json").write_text('{"labels": {}}', encoding="utf-8")
    model._get_consolidated_hf_metadata_exporter = lambda *, tokenizer, original_model_path: _BaseFileCopier()

    output_dir = export_merged_peft_checkpoint(
        model, adapter_path=tmp_path / "adapter", output_dir=tmp_path / "merged", original_model_path=str(base)
    )

    assert (output_dir / "contract.json").read_text(encoding="utf-8") == '{"labels": {}}'
    assert (output_dir / "model.safetensors").is_file()


def _moe_config() -> MoEConfig:
    return MoEConfig(
        n_routed_experts=_NUM_EXPERTS,
        n_shared_experts=0,
        n_activated_experts=_ACTIVATED_EXPERTS,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=False,
        gate_bias_update_factor=0.0,
        aux_loss_coeff=0.0,
        score_func="softmax",
        route_scale=1.0,
        dim=_HIDDEN,
        inter_dim=2 * _HIDDEN,
        moe_inter_dim=_INTERMEDIATE,
        norm_topk_prob=False,
        expert_activation="relu2",
        dtype=torch.float32,
    )


class _TinyAutoModelPeftModel(nn.Module):
    def __init__(self, *, dropout: float = 0.0) -> None:
        super().__init__()
        self.config = PretrainedConfig(
            architectures=["NemotronHForCausalLM"],
            hidden_size=_HIDDEN,
            num_hidden_layers=1,
        )
        backend = BackendConfig(linear="torch", attn="sdpa", rms_norm="torch", dispatcher="torch")
        moe_config = _moe_config()

        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Module()])
        mixer = nn.Module()
        mixer.in_proj = LinearLoRA(
            nn.Linear(_HIDDEN, _HIDDEN, bias=False),
            dim=_REQUESTED_RANK,
            alpha=2 * _REQUESTED_RANK,
            dropout=dropout,
            use_memory_efficient_lora=False,
        )
        experts = GroupedExperts(moe_config, backend)
        mixer.experts = GroupedExpertsLoRA(
            experts,
            lora_dim=_EXPERT_RANK,
            alpha=2 * _REQUESTED_RANK,
        )
        self.model.layers[0].mixer = mixer
        self.state_dict_adapter = NemotronV3StateDictAdapter(
            config=SimpleNamespace(num_hidden_layers=1),
            moe_config=moe_config,
            backend=backend,
            dtype=torch.float32,
        )


def _write_legacy_automodel_adapter(model: _TinyAutoModelPeftModel, adapter_dir) -> dict[str, torch.Tensor]:
    """Write a pre-0.19 ParamWrapper checkpoint from native AutoModel LoRA tensors."""
    adapter_dir.mkdir()
    native_state = {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
        if any(part.startswith("lora_") for part in key.split("."))
    }
    peft_state = ModelState(model, is_peft=True).state_dict()
    hf_state = model.state_dict_adapter.to_hf(peft_state, legacy_paramwrapper_layout=True)
    save_file({key: value.contiguous() for key, value in hf_state.items()}, adapter_dir / "adapter_model.safetensors")
    (adapter_dir / "automodel_peft_config.json").write_text(
        json.dumps({"moe_rank_scaling": True, "paramwrapper_layout": "peft-0.18"}),
        encoding="utf-8",
    )
    return native_state


def _load_sharded_state_dict(output_dir) -> dict[str, torch.Tensor]:
    index = json.loads((output_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    state_dict = {}
    for filename in sorted(set(index["weight_map"].values())):
        state_dict.update(load_file(output_dir / filename))
    return state_dict


def test_export_restores_moe_rank_scaled_peft_v5_and_writes_canonical_hf_shards(tmp_path):
    """The public export bypasses PEFT's requested-rank expert construction."""
    torch.manual_seed(1234)
    model = _TinyAutoModelPeftModel(dropout=0.1)
    model.train()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_()

    base_dense = model.model.layers[0].mixer.in_proj.weight.detach().clone()
    base_gate_up = model.model.layers[0].mixer.experts.gate_and_up_projs.detach().clone()
    base_down = model.model.layers[0].mixer.experts.down_projs.detach().clone()
    adapter_dir = tmp_path / "adapter"
    native_lora = _write_legacy_automodel_adapter(model, adapter_dir)

    legacy_checkpoint = load_file(adapter_dir / "adapter_model.safetensors")
    folded_rank_key = "base_model.model.model.layers.0.mixer.experts.base_layer.lora_A.weight"
    assert legacy_checkpoint[folded_rank_key].shape[0] == _NUM_EXPERTS * _EXPERT_RANK
    assert legacy_checkpoint[folded_rank_key].shape[0] != _NUM_EXPERTS * _REQUESTED_RANK

    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if any(part.startswith("lora_") for part in name.split(".")):
                parameter.zero_()

    output_dir = export_merged_peft_checkpoint(
        model,
        adapter_path=adapter_dir,
        output_dir=tmp_path / "merged",
        max_shard_size=300,
    )
    assert model.training is False
    assert (output_dir / "config.json").is_file()
    assert (output_dir / "model.safetensors.index.json").is_file()

    exported = _load_sharded_state_dict(output_dir)
    assert not any("lora_" in key for key in exported)
    assert "backbone.layers.0.mixer.in_proj.weight" in exported
    assert "backbone.layers.0.mixer.experts.0.up_proj.weight" in exported
    assert "backbone.layers.0.mixer.experts.0.down_proj.weight" in exported

    dense_prefix = "model.layers.0.mixer.in_proj"
    expected_dense = base_dense + (
        native_lora[f"{dense_prefix}.lora_B.weight"] @ native_lora[f"{dense_prefix}.lora_A.weight"]
    ) * (2 * _REQUESTED_RANK / _REQUESTED_RANK)
    torch.testing.assert_close(exported["backbone.layers.0.mixer.in_proj.weight"], expected_dense)

    expert_prefix = "model.layers.0.mixer.experts"
    expected_gate_up = base_gate_up + torch.bmm(
        native_lora[f"{expert_prefix}.lora_gate_and_up_A"],
        native_lora[f"{expert_prefix}.lora_gate_and_up_B"],
    ) * (2 * _REQUESTED_RANK / _EXPERT_RANK)
    expected_down = base_down + torch.bmm(
        native_lora[f"{expert_prefix}.lora_down_A"],
        native_lora[f"{expert_prefix}.lora_down_B"],
    ) * (2 * _REQUESTED_RANK / _EXPERT_RANK)
    for expert_id in range(_NUM_EXPERTS):
        torch.testing.assert_close(
            exported[f"backbone.layers.0.mixer.experts.{expert_id}.up_proj.weight"],
            expected_gate_up[expert_id].transpose(0, 1),
        )
        torch.testing.assert_close(
            exported[f"backbone.layers.0.mixer.experts.{expert_id}.down_proj.weight"],
            expected_down[expert_id].transpose(0, 1),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required to exercise in-place expert views")
def test_export_cuda_grouped_experts_writes_serializable_tensors(tmp_path):
    """CUDA export materializes grouped-expert transposes before safetensors serialization."""
    torch.manual_seed(1234)
    model = _TinyAutoModelPeftModel()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_()

    adapter_dir = tmp_path / "adapter"
    _write_legacy_automodel_adapter(model, adapter_dir)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if any(part.startswith("lora_") for part in name.split(".")):
                parameter.zero_()
    model.cuda()

    output_dir = export_merged_peft_checkpoint(
        model,
        adapter_path=adapter_dir,
        output_dir=tmp_path / "merged",
        max_shard_size=300,
    )

    exported = _load_sharded_state_dict(output_dir)
    assert "backbone.layers.0.mixer.experts.0.up_proj.weight" in exported
    assert "backbone.layers.0.mixer.experts.0.down_proj.weight" in exported


def test_merge_rejects_mixed_supported_and_unsupported_lora_before_mutating_weights():
    """A dense adapter must not hide unsupported DeepEP expert adapters."""
    model = _TinyAutoModelPeftModel()
    mixer = model.model.layers[0].mixer
    mixer.experts = GroupedExpertsDeepEPLoRA(GroupedExpertsDeepEP(_moe_config()), lora_dim=_EXPERT_RANK)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.5)
    original_state = {key: tensor.clone() for key, tensor in model.state_dict().items()}

    with pytest.raises(RuntimeError, match="does not support.*mixer.experts.lora_"):
        _merge_and_get_hf_state_dict(model)

    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, original_state[key], rtol=0, atol=0)


def test_export_dequantized_weights_reload_without_stale_fp8_metadata(tmp_path):
    """A dequantized LoRA export reloads as ordinary BF16 with every weight intact."""
    torch.manual_seed(1234)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(config).to(torch.bfloat16)
    projection = LinearLoRA(
        model.model.layers[0].self_attn.q_proj,
        dim=2,
        alpha=4,
        use_memory_efficient_lora=False,
    ).to(torch.bfloat16)
    model.model.layers[0].self_attn.q_proj = projection
    with torch.no_grad():
        projection.lora_A.weight.normal_()
        projection.lora_B.weight.normal_()
    # Custom models retain this source-checkpoint metadata after dequantization.
    config.quantization_config = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    model.generation_config.max_new_tokens = 7
    expected = {key: value.detach().clone() for key, value in model.state_dict().items() if "lora_" not in key}
    expected["model.layers.0.self_attn.q_proj.weight"] = projection.materialize_effective_weight().detach().clone()
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    save_file(ModelState(model, is_peft=True).state_dict(), adapter_dir / "adapter_model.safetensors")
    (adapter_dir / "automodel_peft_config.json").write_text("{}", encoding="utf-8")
    with torch.no_grad():
        projection.lora_A.weight.zero_()
        projection.lora_B.weight.zero_()

    output_dir = export_merged_peft_checkpoint(
        model, adapter_path=adapter_dir, output_dir=tmp_path / "merged", max_shard_size=300
    )

    exported_config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    assert "quantization_config" not in exported_config
    reloaded, loading_info = AutoModelForCausalLM.from_pretrained(
        output_dir, dtype=torch.bfloat16, local_files_only=True, output_loading_info=True
    )
    assert not loading_info["missing_keys"]
    assert not loading_info["unexpected_keys"]
    assert reloaded.generation_config.max_new_tokens == 7
    assert isinstance(reloaded.model.layers[0].self_attn.q_proj, nn.Linear)
    assert reloaded.state_dict().keys() == expected.keys()
    for key, tensor in reloaded.state_dict().items():
        assert tensor.dtype == torch.bfloat16
        torch.testing.assert_close(tensor, expected[key], rtol=0, atol=0)
