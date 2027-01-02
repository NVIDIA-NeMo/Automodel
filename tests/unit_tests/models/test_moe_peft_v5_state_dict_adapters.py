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
from dataclasses import replace
from inspect import unwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from torch import nn

from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules
from nemo_automodel.components._peft.lora_experts import GroupedExpertsLoRA
from nemo_automodel.components.checkpoint.addons import _get_hf_peft_config, _get_paramwrapper_layout_stamp
from nemo_automodel.components.checkpoint.stateful_wrappers import ModelState
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.glm4_moe.state_dict_adapter import Glm4MoeStateDictAdapter
from nemo_automodel.components.models.glm4_moe_lite.model import Glm4MoeLiteForCausalLM as NeMoGlm4MoeLiteForCausalLM
from nemo_automodel.components.models.glm_moe_dsa.state_dict_adapter import GlmMoeDsaStateDictAdapter
from nemo_automodel.components.models.minimax_m2.model import MiniMaxM2ForCausalLM as NeMoMiniMaxM2ForCausalLM
from nemo_automodel.components.models.minimax_m2.state_dict_adapter import MiniMaxM2StateDictAdapter
from nemo_automodel.components.models.nemotron_v3.state_dict_adapter import NemotronV3StateDictAdapter
from nemo_automodel.components.models.qwen3_moe.state_dict_adapter import Qwen3MoeStateDictAdapter
from nemo_automodel.components.models.qwen3_next.state_dict_adapter import Qwen3NextStateDictAdapter
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import GroupedExperts

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MINIMAX_RECIPE = _REPO_ROOT / "examples/llm_finetune/minimax_m2/minimax_m2.7_hellaswag_lora.yaml"

# Families validated for fused PEFT v5 ParamWrapper export, mapped to their HF
# expert module path and the name of the fused input projection parameter.
_FAMILIES = {
    "glm4_moe": ("mlp.experts", "gate_up_proj"),
    "glm4_moe_lite": ("mlp.experts", "gate_up_proj"),
    "glm_moe_dsa": ("mlp.experts", "gate_up_proj"),
    "nemotron_v3": ("mixer.experts", "up_proj"),
    "minimax_m2": ("mlp.experts", "gate_up_proj"),
    "qwen3_moe": ("mlp.experts", "gate_up_proj"),
    "qwen3_next": ("mlp.experts", "gate_up_proj"),
}


def _glm_config_kwargs(num_experts: int, dim: int, inter_dim: int) -> dict[str, int | bool]:
    """Config fields shared by the GLM families: one sparse layer without expert groups."""
    return dict(
        vocab_size=32,
        hidden_size=dim,
        intermediate_size=2 * dim,
        moe_intermediate_size=inter_dim,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        n_routed_experts=num_experts,
        num_experts_per_tok=1,
        first_k_dense_replace=0,
        n_group=1,
        topk_group=1,
        max_position_embeddings=32,
        use_cache=False,
    )


def _glm_mla_kwargs(dim: int) -> dict[str, int]:
    """Latent-attention sizes shared by GLM-4.7-Flash and GLM-5."""
    return dict(q_lora_rank=dim, kv_lora_rank=dim, qk_rope_head_dim=4, qk_nope_head_dim=4, v_head_dim=4)


def _make_transformers_model(family: str, num_experts: int, dim: int, inter_dim: int) -> nn.Module:
    """Instantiate a tiny causal LM using the actual Transformers v5 module hierarchy."""
    if family == "nemotron_v3":
        from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
        from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHForCausalLM

        config = NemotronHConfig(
            vocab_size=32,
            layers_block_type=["moe"],
            n_routed_experts=num_experts,
            hidden_size=dim,
            moe_intermediate_size=inter_dim,
            moe_shared_expert_intermediate_size=inter_dim,
            moe_latent_size=None,
            mlp_hidden_act="relu2",
            num_experts_per_tok=1,
            n_group=1,
            topk_group=1,
            use_mamba_kernels=False,
        )
        return NemotronHForCausalLM(config)
    elif family == "qwen3_moe":
        from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM

        config = Qwen3MoeConfig(
            vocab_size=32,
            hidden_size=dim,
            intermediate_size=2 * dim,
            moe_intermediate_size=inter_dim,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=dim // 2,
            num_experts=num_experts,
            num_experts_per_tok=1,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            norm_topk_prob=False,
            max_position_embeddings=32,
            use_cache=False,
        )
        return Qwen3MoeForCausalLM(config)
    elif family == "qwen3_next":
        from transformers.models.qwen3_next.configuration_qwen3_next import Qwen3NextConfig
        from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextForCausalLM

        config = Qwen3NextConfig(
            vocab_size=32,
            hidden_size=dim,
            intermediate_size=2 * dim,
            moe_intermediate_size=inter_dim,
            shared_expert_intermediate_size=inter_dim,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=dim // 2,
            num_experts=num_experts,
            num_experts_per_tok=1,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            layer_types=["full_attention"],
            max_position_embeddings=32,
            use_cache=False,
        )
        return Qwen3NextForCausalLM(config)
    elif family == "glm4_moe":
        from transformers.models.glm4_moe.configuration_glm4_moe import Glm4MoeConfig
        from transformers.models.glm4_moe.modeling_glm4_moe import Glm4MoeForCausalLM

        return Glm4MoeForCausalLM(Glm4MoeConfig(**_glm_config_kwargs(num_experts, dim, inter_dim), head_dim=dim // 2))
    elif family == "glm4_moe_lite":
        from transformers.models.glm4_moe_lite.configuration_glm4_moe_lite import Glm4MoeLiteConfig
        from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteForCausalLM

        return Glm4MoeLiteForCausalLM(
            Glm4MoeLiteConfig(
                **_glm_config_kwargs(num_experts, dim, inter_dim), **_glm_mla_kwargs(dim), mlp_layer_types=["sparse"]
            )
        )
    elif family == "glm_moe_dsa":
        from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
        from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaForCausalLM

        return GlmMoeDsaForCausalLM(
            GlmMoeDsaConfig(
                **_glm_config_kwargs(num_experts, dim, inter_dim),
                **_glm_mla_kwargs(dim),
                index_topk=4,
                index_head_dim=dim // 2,
                index_n_heads=2,
            )
        )
    else:
        from transformers.models.minimax_m2.configuration_minimax_m2 import MiniMaxM2Config
        from transformers.models.minimax_m2.modeling_minimax_m2 import MiniMaxM2ForCausalLM

        config = MiniMaxM2Config(
            vocab_size=32,
            num_local_experts=num_experts,
            hidden_size=dim,
            intermediate_size=inter_dim,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=dim // 2,
            max_position_embeddings=32,
            num_experts_per_tok=1,
            hidden_act="silu",
            use_cache=False,
        )
        return MiniMaxM2ForCausalLM(config)


def _make_moe_config(*, gated: bool) -> MoEConfig:
    return MoEConfig(
        dim=16,
        inter_dim=32,
        moe_inter_dim=8,
        n_routed_experts=2,
        n_shared_experts=0,
        n_activated_experts=1,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=False,
        gate_bias_update_factor=0.0,
        score_func="softmax",
        route_scale=1.0,
        aux_loss_coeff=0.0,
        norm_topk_prob=False,
        expert_activation="swiglu" if gated else "relu2",
        dtype=torch.float32,
    )


def _make_adapter_and_state(family: str, rank: int):
    """Build the family's adapter and a random native grouped LoRA state dict.

    Native tensor layout (E experts, H model dim, U fused input width, I moe
    intermediate, r rank): ``lora_gate_and_up_A`` [E, H, r],
    ``lora_gate_and_up_B`` [E, r, U], ``lora_down_A`` [E, I, r],
    ``lora_down_B`` [E, r, H]; the keys carry the ``base_model.model.``
    prefix the PEFT save path adds.
    """
    gated = family != "nemotron_v3"
    moe_config = _make_moe_config(gated=gated)
    backend = BackendConfig(linear="torch", attn="sdpa", rms_norm="torch", dispatcher="torch")
    if family == "minimax_m2":
        adapter = MiniMaxM2StateDictAdapter(SimpleNamespace(), moe_config, backend, dtype=torch.float32)
    elif family in ("glm4_moe", "glm4_moe_lite"):
        adapter = Glm4MoeStateDictAdapter(SimpleNamespace(), moe_config, backend, dtype=torch.float32)
    elif family == "glm_moe_dsa":
        adapter = GlmMoeDsaStateDictAdapter(SimpleNamespace(), moe_config, backend, dtype=torch.float32)
    elif family == "qwen3_next":
        adapter = Qwen3NextStateDictAdapter(SimpleNamespace(), moe_config, backend, dtype=torch.float32)
    elif family == "qwen3_moe":
        adapter = Qwen3MoeStateDictAdapter(
            SimpleNamespace(num_hidden_layers=1), moe_config, backend, dtype=torch.float32
        )
    else:
        adapter = NemotronV3StateDictAdapter(
            SimpleNamespace(num_hidden_layers=1), moe_config, backend, dtype=torch.float32
        )
    expert_path, _ = _FAMILIES[family]

    base = f"base_model.model.model.layers.0.{expert_path}"
    input_width = 2 * moe_config.moe_inter_dim if gated else moe_config.moe_inter_dim
    state_dict = {
        f"{base}.lora_gate_and_up_A": torch.randn(moe_config.n_routed_experts, moe_config.dim, rank),
        f"{base}.lora_gate_and_up_B": torch.randn(moe_config.n_routed_experts, rank, input_width),
        f"{base}.lora_down_A": torch.randn(moe_config.n_routed_experts, moe_config.moe_inter_dim, rank),
        f"{base}.lora_down_B": torch.randn(moe_config.n_routed_experts, rank, moe_config.dim),
    }
    return adapter, moe_config, state_dict


def test_nemotron_linear_adapter_export_loads_into_hf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Base checkpoints with backbone keys must export loadable linear adapters.

    Exercise Mamba input, latent projections, shared experts, and lm_head using
    the real export metadata and PEFT loader. Previously only lm_head loaded:
    the built-in HF model silently skipped every backbone-prefixed target.
    """
    from peft import LoraConfig, PeftModel, get_peft_model_state_dict
    from safetensors.torch import save_file
    from transformers.models.nemotron_h import modeling_nemotron_h
    from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHForCausalLM

    # Transformers prefers installed causal-conv1d/mamba-ssm kernels even on
    # CPU. Use its real PyTorch reference functions for this no-cache forward;
    # use_mamba_kernels=False does not control this newer dispatch path.
    for name in ("causal_conv1d_fn", "mamba2_chunk_scan"):
        monkeypatch.setattr(modeling_nemotron_h, name, unwrap(getattr(modeling_nemotron_h, name)))

    torch.manual_seed(42)
    config = NemotronHConfig(
        vocab_size=32,
        hidden_size=16,
        layers_block_type=["mamba", "moe"],
        num_hidden_layers=2,
        n_routed_experts=2,
        moe_intermediate_size=12,
        moe_shared_expert_intermediate_size=12,
        moe_latent_size=8,
        num_experts_per_tok=1,
        n_group=1,
        topk_group=1,
        mamba_num_heads=8,
        mamba_head_dim=4,
        n_groups=1,
        ssm_state_size=4,
        expand=2,
    )
    model = NemotronHForCausalLM(config).eval()
    base_weights = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    backend = BackendConfig(linear="torch", attn="sdpa", rms_norm="torch")
    # Ordinary linear adapters are sufficient for the reported failure; the
    # grouped expert export and merge are exercised by the tests below.
    adapter = NemotronV3StateDictAdapter(config, None, backend, dtype=torch.float32)
    model.state_dict_adapter = adapter
    peft_config = PeftConfig(exclude_modules=["*.out_proj"], dim=2, alpha=2, use_triton=False)
    apply_lora_to_linear_modules(model, peft_config)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_" in name:
                parameter.normal_(std=0.01)
    state = ModelState(model, is_peft=True)
    metadata = _get_hf_peft_config(peft_config, state)
    native_adapter = state.state_dict()
    exported = adapter.to_hf(dict(native_adapter))
    # Explicit legacy export must still preserve both backbone-prefixed
    # target metadata and weight names for remote-code model consumers.
    legacy_metadata = _get_hf_peft_config(peft_config, state, v4_compatible=True)
    legacy_exported = adapter.to_hf(dict(native_adapter), v4_compatible=True)
    assert "backbone.layers.0.mixer.in_proj" in legacy_metadata["target_modules"]
    legacy_key = "base_model.model.backbone.layers.0.mixer.in_proj.lora_A.weight"
    torch.testing.assert_close(
        legacy_exported[legacy_key], exported[legacy_key.replace(".backbone.", ".model.")], rtol=0, atol=0
    )
    streamed = dict(
        item for name, tensor in native_adapter.items() for item in adapter.convert_single_tensor_to_hf(name, tensor)
    )
    assert set(streamed) == set(exported)
    for name in exported:
        torch.testing.assert_close(streamed[name], exported[name], rtol=0, atol=0)
    assert adapter._uses_model_prefix is False
    LoraConfig(**metadata).save_pretrained(tmp_path)
    save_file(exported, str(tmp_path / "adapter_model.safetensors"))

    hf_model = NemotronHForCausalLM(config).eval()
    hf_model.load_state_dict(base_weights)
    loaded = PeftModel.from_pretrained(hf_model, str(tmp_path), key_mapping={}, autocast_adapter_dtype=False)
    loaded_state = get_peft_model_state_dict(loaded, save_embedding_layers=False)
    assert set(loaded_state) == set(exported)
    for name in exported:
        torch.testing.assert_close(loaded_state[name], exported[name], rtol=0, atol=0)

    input_ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        expected_logits = model(input_ids, use_cache=False).logits
        actual_logits = loaded(input_ids, use_cache=False).logits
    torch.testing.assert_close(actual_logits, expected_logits, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("moe_rank_scaling", [False, True], ids=["one-rank", "mixed-ranks"])
def test_glm_expert_lora_export_changes_hf_logits_like_the_native_model(tmp_path: Path, moe_rank_scaling: bool) -> None:
    """A native GLM adapter on routed experts must act the same through HF PEFT.

    Transformers v5 has no per-expert modules for GLM. An export that names them in
    ``target_modules`` loads with warnings only, and the expert update is lost. With
    ``moe_rank_scaling`` the experts train at half the rank of the attention projection.
    """
    pytest.importorskip("peft", minversion="0.19.1")
    from peft import LoraConfig, PeftModel
    from safetensors.torch import save_file
    from transformers.models.glm4_moe_lite.configuration_glm4_moe_lite import Glm4MoeLiteConfig
    from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteForCausalLM

    torch.manual_seed(42)
    config = Glm4MoeLiteConfig(
        **(_glm_config_kwargs(num_experts=4, dim=16, inter_dim=8) | {"num_experts_per_tok": 2}),
        **_glm_mla_kwargs(16),
        mlp_layer_types=["sparse"],
        torch_dtype="float32",
    )
    backend = BackendConfig(
        linear="torch",
        attn="sdpa",
        rms_norm="torch",
        experts="torch_mm",
        dispatcher="torch",
        rope_fusion=False,
        enable_hf_state_dict_adapter=True,
    )
    model = NeMoGlm4MoeLiteForCausalLM(config, backend=backend).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(std=0.05) if parameter.ndim > 1 else parameter.fill_(1.0)
        for name, buffer in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buffer.zero_()

    base_path, adapter_path = tmp_path / "base", tmp_path / "adapter"
    config.save_pretrained(base_path)
    base_weights = model.state_dict_adapter.to_hf(dict(model.state_dict()))
    save_file(
        {name: tensor.contiguous().clone() for name, tensor in base_weights.items()},
        str(base_path / "model.safetensors"),
        metadata={"format": "pt"},
    )

    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.no_grad():
        base_logits = model(input_ids).logits
    # Attention targets keep PEFT from raising for lack of any match, as in the GLM LoRA recipes.
    peft_config = PeftConfig(
        target_modules=["*.self_attn.o_proj", "*.mlp.experts"],
        dim=4,
        alpha=8,
        use_triton=False,
        moe_rank_scaling=moe_rank_scaling,
    )
    apply_lora_to_linear_modules(model, peft_config)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".lora_" in name:
                parameter.normal_(std=0.5)
        expected_logits = model(input_ids).logits
    assert (expected_logits - base_logits).abs().max() > 0.01

    state = ModelState(model, is_peft=True)
    LoraConfig(**_get_hf_peft_config(peft_config, state)).save_pretrained(adapter_path)
    exported = model.state_dict_adapter.to_hf(dict(state.state_dict()))
    save_file(exported, str(adapter_path / "adapter_model.safetensors"))

    hf_model = Glm4MoeLiteForCausalLM.from_pretrained(base_path, dtype=torch.float32).eval()
    with torch.no_grad():
        torch.testing.assert_close(hf_model(input_ids).logits, base_logits, rtol=1e-5, atol=1e-5)
        loaded = PeftModel.from_pretrained(hf_model, str(adapter_path), autocast_adapter_dtype=False)
        torch.testing.assert_close(loaded(input_ids).logits, expected_logits, rtol=1e-5, atol=1e-5)


def _expected_hf_delta(lora_a: torch.Tensor, lora_b: torch.Tensor, scale: float) -> torch.Tensor:
    """Delta the native grouped LoRA math implies for the HF fused expert weight.

    ``GroupedExpertsLoRA`` computes ``x @ W[e] + (x @ A[e] @ B[e]) * scale`` with
    ``A`` [E, in, r] and ``B`` [E, r, out], while the HF fused parameter stores
    each expert as [out, in] and applies it through ``F.linear``. The delta that
    must land on the HF weight is therefore the per-expert transpose of
    ``A[e] @ B[e]``. This is computed from the native tensors alone, independent
    of the export converter and of peft's own delta formula.

    Args:
        lora_a: Native A tensor of shape [E, in, r].
        lora_b: Native B tensor of shape [E, r, out].
        scale: LoRA scaling factor (alpha / rank).

    Returns:
        Tensor of shape [E, out, in], matching the HF fused parameter.
    """
    return torch.einsum("eir,ero->eoi", lora_a, lora_b) * scale


def _pre_flip_peft_delta(lora_a: torch.Tensor, lora_b: torch.Tensor, num_experts: int, scale: float) -> torch.Tensor:
    """Delta peft <= 0.19.0 merges for a 3-D ParamWrapper parameter.

    Before huggingface/peft#3165 peft read a fused expert parameter as
    [E, in, out]; peft 0.20 still ships that reading as the non-swapped branch
    of ``ParamWrapper.get_delta_weight``. No pre-flip peft can be installed
    next to the test floor, so this mirrors that branch to check the legacy
    export against the native math instead of against its own importer.

    Args:
        lora_a: Legacy-layout ``lora_A.weight`` of shape [r * E, in].
        lora_b: Legacy-layout ``lora_B.weight`` of shape [out, r * E].
        num_experts: Number of experts folded into the rank axes.
        scale: LoRA scaling factor (alpha / rank).

    Returns:
        Tensor of shape [E, in, out], the pre-flip reading of the parameter.
    """
    lora_a = lora_a.reshape(num_experts, -1, lora_a.shape[-1])
    lora_b = lora_b.reshape(lora_b.shape[0], -1, num_experts)
    return torch.einsum("ore,eri->eio", lora_b, lora_a) * scale


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_peft_merges_the_same_delta_as_the_native_lora_math(family, tmp_path):
    """Real peft loads the exported adapter and merges exactly the native delta.

    The expected delta comes from the native A/B tensors, not from the exported
    file, so a converter that transposed A and B consistently in both directions
    (invisible to a to_hf -> from_hf round trip) fails the merge comparison.
    """
    pytest.importorskip("peft", minversion="0.19.1")
    from peft import LoraConfig, PeftModel, TaskType
    from safetensors.torch import save_file

    torch.manual_seed(42)
    rank = 4
    alpha = 8
    adapter, moe_config, native_state_dict = _make_adapter_and_state(family, rank)
    # PEFT may fuse W + B @ A for the unmerged forward. Keep the rank-four
    # products and their sums exactly representable in float32 so this test
    # detects layout and scaling errors independently of GEMM rounding order.
    factor_grid = 16
    for factor in native_state_dict.values():
        factor.mul_(factor_grid).round_().div_(factor_grid)
    hf_state_dict = adapter.to_hf(dict(native_state_dict), quantization=family == "minimax_m2")

    expert_path, input_projection = _FAMILIES[family]
    hf_parent = f"base_model.model.model.layers.0.{expert_path}"
    model_parent = f"model.layers.0.{expert_path}"

    assert set(hf_state_dict) == {
        f"{hf_parent}.base_layer.lora_A.weight",
        f"{hf_parent}.base_layer.lora_B.weight",
        f"{hf_parent}.lora_A.weight",
        f"{hf_parent}.lora_B.weight",
    }

    LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        target_modules=[],
        target_parameters=list(adapter._v5_peft_target_parameters),
        bias="none",
    ).save_pretrained(tmp_path)
    save_file(hf_state_dict, str(tmp_path / "adapter_model.safetensors"))

    hf_model = _make_transformers_model(family, moe_config.n_routed_experts, moe_config.dim, moe_config.moe_inter_dim)
    with torch.no_grad():
        for parameter in hf_model.get_submodule(model_parent).parameters():
            parameter.mul_(factor_grid**2).round_().div_(factor_grid**2)
    base_weights = {
        name: parameter.detach().clone()
        for name, parameter in hf_model.named_parameters()
        if name.startswith(model_parent)
    }
    hidden_states = torch.randn(3, moe_config.dim)
    top_k_index = torch.tensor([[0], [1], [0]])
    top_k_weights = torch.ones_like(top_k_index, dtype=hidden_states.dtype)

    peft_model = PeftModel.from_pretrained(hf_model, str(tmp_path))
    loaded_parameters = dict(peft_model.named_parameters())
    for key, expected in hf_state_dict.items():
        loaded_key = key.replace(".lora_A.weight", ".lora_A.default.weight").replace(
            ".lora_B.weight", ".lora_B.default.weight"
        )
        assert loaded_key in loaded_parameters, f"PEFT silently dropped {key}"
        torch.testing.assert_close(loaded_parameters[loaded_key], expected)
    with torch.no_grad():
        adapted_output = peft_model.get_submodule(f"base_model.model.{model_parent}")(
            hidden_states, top_k_index, top_k_weights
        )

    merged = peft_model.merge_and_unload()
    merged_parameters = dict(merged.named_parameters())
    scale = alpha / rank
    expected_input_delta = _expected_hf_delta(
        native_state_dict[f"{hf_parent}.lora_gate_and_up_A"],
        native_state_dict[f"{hf_parent}.lora_gate_and_up_B"],
        scale,
    )
    expected_down_delta = _expected_hf_delta(
        native_state_dict[f"{hf_parent}.lora_down_A"],
        native_state_dict[f"{hf_parent}.lora_down_B"],
        scale,
    )
    torch.testing.assert_close(
        merged_parameters[f"{model_parent}.{input_projection}"],
        base_weights[f"{model_parent}.{input_projection}"] + expected_input_delta,
    )
    torch.testing.assert_close(
        merged_parameters[f"{model_parent}.down_proj"],
        base_weights[f"{model_parent}.down_proj"] + expected_down_delta,
    )
    with torch.no_grad():
        merged_output = merged.get_submodule(model_parent)(hidden_states, top_k_index, top_k_weights)
    torch.testing.assert_close(merged_output, adapted_output)
    assert not any("lora_" in name for name in merged_parameters)

    restored_state_dict = adapter.from_hf(dict(hf_state_dict))
    assert set(restored_state_dict) == set(native_state_dict)
    for key, expected in native_state_dict.items():
        torch.testing.assert_close(restored_state_dict[key], expected)


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_rank_scaled_expert_adapter_loads_and_merges_in_hf_peft(family: str, tmp_path: Path) -> None:
    """``moe_rank_scaling`` adapters load in PEFT and merge the delta that was trained.

    The experts train at ``dim // n_activated_experts`` next to linear adapters at ``dim``.
    With only ``r: dim`` in adapter_config.json, PEFT built the experts at the linear rank
    and failed to load the adapter with a size mismatch.
    """
    from peft import PeftModel
    from safetensors.torch import save_file

    torch.manual_seed(42)
    adapter, moe_config, _ = _make_adapter_and_state(family, rank=1)
    expert_path, input_projection = _FAMILIES[family]
    hf_model = _make_transformers_model(family, moe_config.n_routed_experts, moe_config.dim, moe_config.moe_inter_dim)

    # The native layout of the trained modules: grouped experts and a dense linear.
    parent, leaf = expert_path.split(".")
    model = nn.Module()
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.Module()])
    setattr(model.model.layers[0], parent, nn.Module())
    backend = BackendConfig(linear="torch", attn="sdpa", rms_norm="torch", dispatcher="torch")
    model.model.layers[0].get_submodule(parent).add_module(
        leaf, GroupedExperts(replace(moe_config, n_activated_experts=2), backend)
    )
    model.lm_head = nn.Linear(moe_config.dim, 32, bias=False)
    model.state_dict_adapter = adapter

    peft_config = PeftConfig(target_modules=["*"], dim=8, alpha=16, use_triton=False, moe_rank_scaling=True)
    assert apply_lora_to_linear_modules(model, peft_config) == 2
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.normal_(std=0.1)

    model_state = ModelState(model, is_peft=True)
    native = model_state.state_dict()
    (tmp_path / "adapter_config.json").write_text(json.dumps(_get_hf_peft_config(peft_config, model_state)))
    save_file(adapter.to_hf(dict(native)), str(tmp_path / "adapter_model.safetensors"))

    model_parent = f"model.layers.0.{expert_path}"
    base = {name: parameter.detach().clone() for name, parameter in hf_model.named_parameters()}
    merged = dict(PeftModel.from_pretrained(hf_model, str(tmp_path)).merge_and_unload().named_parameters())

    native_parent = f"base_model.model.{model_parent}"
    for projection, factor in ((input_projection, "lora_gate_and_up"), ("down_proj", "lora_down")):
        delta = _expected_hf_delta(
            native[f"{native_parent}.{factor}_A"], native[f"{native_parent}.{factor}_B"], scale=16 / 4
        )
        name = f"{model_parent}.{projection}"
        torch.testing.assert_close(merged[name], base[name] + delta, rtol=1e-5, atol=1e-6)
    dense_delta = native["base_model.model.lm_head.lora_B.weight"] @ native["base_model.model.lm_head.lora_A.weight"]
    torch.testing.assert_close(
        merged["lm_head.weight"], base["lm_head.weight"] + dense_delta * (16 / 8), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("family", sorted(_FAMILIES))
def test_legacy_layout_option_exports_and_reloads_under_its_stamp(family):
    """``legacy_paramwrapper_layout`` reaches every family's export path.

    Qwen3 overrides ``convert_single_tensor_to_hf``; if that override dropped
    the option, the file would carry the modern layout under a ``peft-0.18``
    stamp: an older peft could not load it, and the loader here rejects the
    stamp/shape mismatch instead of reading the tensors transposed.
    """
    torch.manual_seed(0)
    rank = 4
    scale = 2.0
    adapter, moe_config, native_state_dict = _make_adapter_and_state(family, rank)
    expert_path, _ = _FAMILIES[family]
    hf_parent = f"base_model.model.model.layers.0.{expert_path}"
    n_experts, dim, moe_inter = moe_config.n_routed_experts, moe_config.dim, moe_config.moe_inter_dim
    input_width = 2 * moe_inter if family != "nemotron_v3" else moe_inter
    quantization = family == "minimax_m2"

    legacy = adapter.to_hf(dict(native_state_dict), quantization=quantization, legacy_paramwrapper_layout=True)
    modern = adapter.to_hf(dict(native_state_dict), quantization=quantization)

    # Pre-flip layout: lora_A carries the output features, lora_B the input features.
    assert legacy[f"{hf_parent}.base_layer.lora_A.weight"].shape == (rank * n_experts, input_width)
    assert legacy[f"{hf_parent}.base_layer.lora_B.weight"].shape == (dim, rank * n_experts)
    assert legacy[f"{hf_parent}.lora_A.weight"].shape == (rank * n_experts, dim)
    assert legacy[f"{hf_parent}.lora_B.weight"].shape == (moe_inter, rank * n_experts)
    assert modern[f"{hf_parent}.lora_A.weight"].shape == (rank * n_experts, moe_inter)

    # Read the way pre-flip peft reads them, the legacy tensors must merge the
    # same delta the native tensors define (checked against the native math,
    # not against this converter's own importer).
    torch.testing.assert_close(
        _pre_flip_peft_delta(
            legacy[f"{hf_parent}.base_layer.lora_A.weight"],
            legacy[f"{hf_parent}.base_layer.lora_B.weight"],
            n_experts,
            scale,
        ),
        _expected_hf_delta(
            native_state_dict[f"{hf_parent}.lora_gate_and_up_A"],
            native_state_dict[f"{hf_parent}.lora_gate_and_up_B"],
            scale,
        ),
    )
    torch.testing.assert_close(
        _pre_flip_peft_delta(
            legacy[f"{hf_parent}.lora_A.weight"], legacy[f"{hf_parent}.lora_B.weight"], n_experts, scale
        ),
        _expected_hf_delta(
            native_state_dict[f"{hf_parent}.lora_down_A"], native_state_dict[f"{hf_parent}.lora_down_B"], scale
        ),
    )

    # A legacy export reloads under the stamp the save path writes for it.
    adapter._paramwrapper_layout_hint = _get_paramwrapper_layout_stamp(adapter, False, True)
    try:
        restored = adapter.from_hf(dict(legacy))
    finally:
        adapter._paramwrapper_layout_hint = None
    assert set(restored) == set(native_state_dict)
    for key, expected in native_state_dict.items():
        torch.testing.assert_close(restored[key], expected)


def test_minimax_recipe_does_not_advertise_untrained_expert_adapters():
    """The dense-only MiniMax recipe must not advertise PEFT v5 expert parameters."""
    from transformers.models.minimax_m2.configuration_minimax_m2 import MiniMaxM2Config

    with _MINIMAX_RECIPE.open(encoding="utf-8") as recipe_file:
        recipe_peft = yaml.safe_load(recipe_file)["peft"]
    peft_values = {key: value for key, value in recipe_peft.items() if key != "_target_"}
    peft_values["use_triton"] = False
    peft_config = PeftConfig(**peft_values)

    assert peft_config.target_modules == []
    assert peft_config.match_all_linear is True

    config = MiniMaxM2Config(
        vocab_size=32,
        num_local_experts=2,
        hidden_size=16,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        num_experts_per_tok=1,
        hidden_act="silu",
        use_cache=False,
        torch_dtype="float32",
    )
    backend = BackendConfig(
        linear="torch",
        attn="sdpa",
        rms_norm="torch",
        dispatcher="torch",
        rope_fusion=False,
        enable_hf_state_dict_adapter=True,
    )
    model = NeMoMiniMaxM2ForCausalLM(config, backend=backend)
    apply_lora_to_linear_modules(model, peft_config)

    assert not isinstance(model.model.layers["0"].mlp.experts, GroupedExpertsLoRA)
    model_state = ModelState(model, is_peft=True)
    native_adapter_state = model_state.state_dict()
    hf_adapter_state = model.state_dict_adapter.to_hf(native_adapter_state, v4_compatible=False)
    expert_prefix = "base_model.model.model.layers.0.mlp.experts"
    assert any("lora_" in key for key in hf_adapter_state)
    assert not [key for key in hf_adapter_state if key.startswith(expert_prefix)]

    hf_peft_config = _get_hf_peft_config(peft_config, model_state)
    assert hf_peft_config["target_modules"]
    assert "target_parameters" not in hf_peft_config
