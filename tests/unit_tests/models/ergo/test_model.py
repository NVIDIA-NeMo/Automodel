# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent Ergo forward/backward, precision and lifecycle checks."""

from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.ergo.config import ErgoConfig
from nemo_automodel.components.models.ergo.layers import ErgoAttention, ErgoResidual
from nemo_automodel.components.models.ergo.model import ErgoForCausalLM
from nemo_automodel.components.moe import experts as moe_experts
from tests.unit_tests._peft.test_lora_expert_post_transform import _cpu_grouped_mm


def tiny_config(**overrides: int | float | str | bool) -> ErgoConfig:
    values = dict(
        hidden_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        first_dense_intermediate_size=32,
        moe_intermediate_size=8,
        shared_intermediate_size=16,
        max_position_embeddings=1024,
        local_attention_window=3,
        torch_dtype="float32",
    )
    values.update(overrides)
    return ErgoConfig(**values)


def backend() -> BackendConfig:
    return BackendConfig(attn="sdpa", linear="torch", experts="torch_mm", dispatcher="torch", rope_fusion=False)


def prepare_spawned_worker() -> None:
    """Set up a spawned worker, which the fixtures of the pytest process do not reach.

    The CPU grouped GEMM replaces ``torch._grouped_mm``, which rejects these small CPU operands. The experts'
    ReLU² runs as its uncompiled function: other test modules set ``TORCH_COMPILE_DISABLE`` at collection time,
    a spawned worker inherits it before it imports torch, and torch raises when a ``fullgraph=True`` function is
    called with Dynamo disabled. The worker tests check sharding, precision and gradients, not kernel compilation,
    so they also skip a cold Inductor build in every worker.
    """
    torch._grouped_mm = _cpu_grouped_mm
    moe_experts.relu2_deepep = moe_experts.relu2_deepep._torchdynamo_orig_callable


# Published feed-forward tensors whose name or layout differs from the module state: published name, native name,
# and whether the published matrix is the transpose of the module weight. Stated here independently of the adapter.
PUBLISHED_FEED_FORWARD = {
    "gate_kernel": ("gate.weight", True),
    "router_bias": ("gate.e_score_correction_bias", False),
    "up_proj": ("experts.gate_and_up_projs", False),
    "down_proj": ("experts.down_projs", False),
    "expert_output_norm.scale": ("experts.output_transform.scale", False),
    "shared_up_proj": ("shared.up.weight", True),
    "shared_down_proj": ("shared.down.weight", True),
    "shared_expert_output_norm.scale": ("shared_norm.weight", False),
}


def published_shapes(config: ErgoConfig) -> dict[str, tuple[int, ...]]:
    """Names and shapes of the tensors in a published checkpoint of this configuration."""
    h, e, inner = config.hidden_size, config.num_experts, config.moe_intermediate_size
    result = {
        "tok_embeddings.weight": (config.vocab_size, h),
        "output.weight": (config.vocab_size, h),
        "norm.weight": (h,),
    }
    for layer in range(config.num_hidden_layers):
        prefix = f"layers.{layer}."
        result[prefix + "attention.wqkv.weight"] = (
            (config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim,
            h,
        )
        result[prefix + "attention.wo.weight"] = (h, h)
        for name in ("attention.q_norm", "attention.k_norm"):
            result[prefix + name + ".weight"] = (config.head_dim,)
        for name in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
            result[prefix + name + ".weight"] = (h,)
        for name in ("post_attention_residual", "post_ffn_residual"):
            result[prefix + name + ".scale"] = (h,)
        ffn = prefix + "feed_forward."
        if layer < config.num_dense_blocks:
            result[ffn + "up.weight"] = (config.first_dense_intermediate_size, h)
            result[ffn + "down.weight"] = (h, config.first_dense_intermediate_size)
        else:
            result.update(
                {
                    ffn + "gate_kernel": (h, e),
                    ffn + "router_bias": (e,),
                    ffn + "up_proj": (e, h, inner),
                    ffn + "down_proj": (e, inner, h),
                    ffn + "expert_output_norm.scale": (e, h),
                    ffn + "shared_up_proj": (h, config.shared_intermediate_size),
                    ffn + "shared_down_proj": (config.shared_intermediate_size, h),
                    ffn + "shared_expert_output_norm.scale": (h,),
                }
            )
    return result


def raw_state(config: ErgoConfig) -> dict[str, torch.Tensor]:
    """Random weights under the published names and layouts."""
    torch.manual_seed(17)
    state = {}
    for name, shape in published_shapes(config).items():
        value = torch.randn(shape) * 0.06
        if "norm" in name:
            value = 1 + value
        if name.endswith("router_bias"):
            value = torch.arange(config.num_experts).float() * 0.01
        state[name] = value
    return state


def native_state(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The module state that published weights ``raw`` stand for."""
    result = {}
    for key, value in raw.items():
        if key == "tok_embeddings.weight":
            name, transpose = "model.embed_tokens.weight", False
        elif key == "output.weight":
            name, transpose = "lm_head.weight", False
        else:
            block, separator, leaf = key.partition(".feed_forward.")
            leaf, transpose = PUBLISHED_FEED_FORWARD.get(leaf, (leaf, False))
            name = "model." + block + separator + leaf
        result[name] = (value.t() if transpose else value).clone()
    return result


def make_model(config: ErgoConfig | None = None) -> ErgoForCausalLM:
    model = ErgoForCausalLM(config or tiny_config(), backend=backend())
    model.initialize_weights(torch.device("cpu"), torch.float32)
    return model


def test_extreme_residual_scales_have_finite_gradients() -> None:
    residual = ErgoResidual(7)
    with torch.no_grad():
        residual.scale.copy_(torch.tensor([-1000.0, -100.0, -1.0, 0.0, 1.0, 100.0, 1000.0]))
    branch, stream = torch.randn(3, 7, requires_grad=True), torch.randn(3, 7, requires_grad=True)
    (residual(branch, stream) * torch.randn(3, 7)).sum().backward()
    for gradient in (residual.scale.grad, branch.grad, stream.grad):
        assert torch.isfinite(gradient).all()
    assert residual.scale.grad[2:5].abs().sum() > 0


def test_training_update_roundtrip_preserves_unrounded_router() -> None:
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    ids = torch.tensor([[3, 7, 1, 9, 4]])
    model(ids, labels=ids).loss.backward()
    optimizer.step()
    saved = model.state_dict_adapter.to_hf(model.state_dict())
    restored = make_model()
    restored.load_state_dict(restored.state_dict_adapter.from_hf(saved), strict=True)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
    torch.testing.assert_close(restored(ids).logits, model(ids).logits, rtol=0, atol=0)
    gate = model.model.layers["1"].feed_forward.gate.weight
    assert not torch.equal(gate, gate.bfloat16().float())


def test_document_boundaries_match_separate_forwards() -> None:
    model = make_model()
    first, second = torch.tensor([[3, 9, 4, 7]]), torch.tensor([[5, 6, 8]])
    ids = torch.cat((first, second), dim=1)
    positions = torch.tensor([[0, 1, 2, 3, 0, 1, 2]])
    docs = torch.tensor([[1, 1, 1, 1, 2, 2, 2]])
    packed = model(ids, position_ids=positions, attention_mask=docs).logits
    expected = torch.cat((model(first).logits, model(second).logits), dim=1)
    torch.testing.assert_close(packed, expected, rtol=1e-5, atol=1e-5)


def test_meta_initializer_and_precision() -> None:
    with torch.device("meta"):
        model = ErgoForCausalLM(tiny_config(torch_dtype="bfloat16"), backend=backend())
    model.initialize_weights(torch.device("cpu"))
    for name, value in model.state_dict().items():
        assert value.device.type == "cpu" and value.isfinite().all(), name
    assert model.model.embed_tokens.weight.dtype == torch.float32
    assert model.model.layers["1"].feed_forward.experts.output_transform.scale.dtype == torch.float32
    assert model.model.layers["1"].attention.wqkv.weight.dtype == torch.bfloat16
    assert torch.isfinite(model(torch.tensor([[3, 7, 1, 9]])).logits).all()


def test_initializer_preserves_materialized_storage() -> None:
    model = make_model()
    parameters = {name: (value, value.data_ptr()) for name, value in model.named_parameters()}
    buffers = {name: value.data_ptr() for name, value in model.named_buffers()}
    model.initialize_weights(dtype=torch.float32)
    for name, value in model.named_parameters():
        original, pointer = parameters[name]
        assert value is original and value.data_ptr() == pointer, name
    for name, value in model.named_buffers():
        assert value.data_ptr() == buffers[name], name
    loss = model(torch.tensor([[3, 7, 1, 9]]), labels=torch.tensor([[3, 7, 1, 9]])).loss
    loss.backward()
    assert torch.isfinite(loss)


@pytest.mark.parametrize("compute", [{}, {"compute_dtype": "bfloat16"}], ids=["storage only", "compute_dtype"])
def test_loader_initialization_keeps_configured_storage_precision(compute: dict[str, str]) -> None:
    """The loader's dtype hint is the FP32 embedding; a BF16 configuration keeps BF16 matrices and BF16 compute.

    The published ``config.json`` names the storage dtype only, so the case without ``compute_dtype`` is the one
    a checkpoint loaded with its own configuration takes.
    """
    from nemo_automodel.components.checkpoint.checkpointing import Checkpointer

    config = tiny_config(torch_dtype="bfloat16", **compute)
    with torch.device("meta"):
        model = ErgoForCausalLM(config, backend=backend())
    Checkpointer.initialize_model_weights(model, torch.device("cpu"))
    assert model.compute_dtype == torch.bfloat16
    dtypes = {name: parameter.dtype for name, parameter in model.named_parameters()}
    for name in (
        "model.layers.0.feed_forward.up.weight",
        "model.layers.1.attention.wqkv.weight",
        "model.layers.1.attention.wo.weight",
        "model.layers.1.feed_forward.experts.gate_and_up_projs",
        "model.layers.1.feed_forward.experts.down_projs",
        "model.layers.1.feed_forward.shared.up.weight",
        "lm_head.weight",
    ):
        assert dtypes[name] == torch.bfloat16, name
    for name in (
        "model.embed_tokens.weight",
        "model.layers.1.attention_norm.weight",
        "model.layers.1.post_ffn_residual.scale",
        "model.layers.1.feed_forward.experts.output_transform.scale",
        "model.norm.weight",
    ):
        assert dtypes[name] == torch.float32, name


def test_pipeline_materialization_keeps_fp32_masters_with_bf16_compute() -> None:
    """PP checkpoint loading skips random initialization without changing storage precision."""
    from nemo_automodel.components.checkpoint.checkpointing import Checkpointer

    config = tiny_config(compute_dtype="bfloat16")
    with torch.device("meta"):
        model = ErgoForCausalLM(config, backend=backend())
    model._skip_init_weights_on_load = True
    Checkpointer.initialize_model_weights(model, torch.device("cpu"))
    expected = native_state(raw_state(config))
    model.load_state_dict(expected)
    assert model.compute_dtype == torch.bfloat16
    for name, parameter in model.named_parameters():
        assert parameter.dtype == torch.float32, name
    torch.testing.assert_close(model.state_dict(), expected, rtol=0, atol=0)


def test_published_checkpoint_loads_and_round_trips(tmp_path: Path) -> None:
    """A checkpoint in the published layout loads as it is and is written back with the same tensors."""
    config = tiny_config()
    raw = raw_state(config)
    save_file(raw, tmp_path / "model.safetensors")
    model = make_model(config)
    model.load_state_dict(model.state_dict_adapter.from_hf(load_file(tmp_path / "model.safetensors")), strict=True)
    for key, value in native_state(raw).items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
    exported = model.state_dict_adapter.to_hf(model.state_dict())
    assert {name: tuple(tensor.shape) for name, tensor in exported.items()} == published_shapes(config)
    for name, tensor in exported.items():
        torch.testing.assert_close(tensor, raw[name], rtol=0, atol=0)


@pytest.mark.parametrize(
    "values",
    [
        dict(head_dim=3),
        dict(num_experts_per_tok=5),
        dict(tie_word_embeddings=True),
        dict(moe_expert_output_rms_norm=False),
        dict(global_attention_scale=float("nan")),
        dict(moe_latent_size=64),
    ],
)
def test_invalid_configs_fail_early(values: dict[str, int | float | bool]) -> None:
    with pytest.raises(ValueError):
        tiny_config(**values)


def test_config_registry_and_constructor_from_checkpoint(tmp_path: Path) -> None:
    from nemo_automodel import NeMoAutoModelForCausalLM
    from nemo_automodel._transformers.model_init import _init_model, get_hf_config

    config = tiny_config()
    (tmp_path / "config.json").write_text(config.to_json_string())
    resolved = get_hf_config(str(tmp_path), "sdpa", local_files_only=True)
    assert isinstance(resolved, ErgoConfig)
    for supplied in (resolved, str(tmp_path)):
        is_custom, loaded = _init_model(
            NeMoAutoModelForCausalLM,
            supplied,
            "sdpa",
            torch.float32,
            None,
            False,
            backend=backend(),
            local_files_only=True,
        )
        assert is_custom and isinstance(loaded, ErgoForCausalLM)
        assert loaded.get_input_embeddings().weight is not loaded.get_output_embeddings().weight


def test_low_memory_destinations_write_through_to_final_storage() -> None:
    model = make_model()
    state = model.state_dict()
    exported = model.state_dict_adapter.to_hf(state, for_checkpoint_load=True)
    expected = {}
    for index, (name, tensor) in enumerate(exported.items()):
        tensor.fill_(index + 1)
        expected[name] = tensor.clone()
    for name, tensor in model.state_dict_adapter.to_hf(model.state_dict()).items():
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)
    for name, tensor in state.items():
        assert torch.count_nonzero(tensor) == tensor.numel(), name


@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("active", [False, True])
def test_expert_norm_inactive_routes_and_lora(lora: bool, active: bool) -> None:
    from nemo_automodel.components._peft.lora import patch_moe_module

    moe = make_model().model.layers["1"].feed_forward
    original, norm = moe.experts, moe.experts.output_transform
    if lora:
        # Replacing the experts, as LoRA patching does, keeps the norm with them and freezes it.
        moe.experts = patch_moe_module(original, dim=2)
    experts = moe.experts
    assert experts.output_transform is norm
    assert norm.scale.requires_grad is not lora
    values = torch.randn(3, 16, requires_grad=True)
    weights = torch.full((3, 2), 0.5, requires_grad=True)
    indices = torch.tensor([[0, 1]]).expand(3, 2)
    mask = torch.full((3,), active)
    actual = experts(values, mask, weights, indices, per_expert_output=norm)
    assert actual.shape == values.shape
    assert torch.isfinite(actual).all()
    if lora:
        torch.testing.assert_close(actual, original(values, mask, weights, indices, per_expert_output=norm))
    actual.square().sum().backward()
    assert values.grad is not None and weights.grad is not None
    for name, param in experts.named_parameters():
        if param.requires_grad:
            assert param.grad is not None and torch.isfinite(param.grad).all(), name


@pytest.mark.parametrize("experts,dispatcher", [("torch", "torch"), ("torch", "hybridep"), ("te", "hybridep")])
def test_backends_that_would_skip_the_expert_norm_are_rejected(experts: str, dispatcher: str) -> None:
    from nemo_automodel.components.models.ergo.layers import ErgoMoE

    config = tiny_config()
    with pytest.raises(ValueError, match="torch_mm or gmm"):
        ErgoMoE(config, config.build_moe_config(torch.float32), BackendConfig(experts=experts, dispatcher=dispatcher))


def test_lora_optimizer_resume_preserves_norms_and_router() -> None:
    from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules

    model = make_model()
    base = {k: v.clone() for k, v in model.state_dict().items()}
    peft = PeftConfig(dim=2, alpha=4, target_modules=["*.wqkv", "*.wo", "*.up", "*.down", "*.experts"])
    assert apply_lora_to_linear_modules(model, peft) > 0
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
    ids = torch.tensor([[3, 7, 1, 9, 4]])
    before = model(ids).logits.detach()
    for _ in range(3):
        optimizer.zero_grad()
        model(ids, labels=ids).loss.backward()
        optimizer.step()
    assert not torch.equal(model(ids).logits, before)
    for name, value in model.state_dict().items():
        if "output_transform" in name or ".gate." in name:
            torch.testing.assert_close(value, base[name], rtol=0, atol=0)
    restored = make_model()
    apply_lora_to_linear_modules(restored, peft)
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored(ids).logits, model(ids).logits, rtol=0, atol=0)


def test_fa4_adapter_receives_inclusive_past_distance() -> None:
    """Check the real shared adapter's window conversion without importing CUDA kernels."""
    config = tiny_config(local_attention_window=512)
    reference_attention = ErgoAttention(config, 0, backend(), torch.float32)

    def factory(
        attn: str, heads: int, head_dim: int, value_dim: int, scale: float, **kwargs: int
    ) -> tuple[None, Callable[..., torch.Tensor]]:
        def kernel(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            *,
            window_size: tuple[int, int | None],
            causal: bool,
            deterministic: bool = False,
        ) -> torch.Tensor:
            """Emulate FA4's inclusive distance contract for BSHD Q/K/V tensors."""
            assert window_size == (511, None) and causal
            distance = torch.arange(q.shape[1])[:, None] - torch.arange(k.shape[1])[None, :]
            mask = (distance >= 0) & (distance <= window_size[0])
            return torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=mask,
                scale=scale,
                enable_gqa=True,
            ).transpose(1, 2)

        return None, kernel

    with patch("nemo_automodel.components.models.ergo.layers.initialize_attn_module_and_func", factory):
        fast = ErgoAttention(config, 0, BackendConfig(attn="fa4", linear="torch"), torch.float32)
    fast.load_state_dict(reference_attention.state_dict())
    x = torch.randn(1, 513, config.hidden_size)
    positions = torch.arange(513).unsqueeze(0)
    torch.testing.assert_close(fast(x, positions), reference_attention(x, positions), rtol=1e-5, atol=1e-5)


class _RecordingLayer(torch.nn.Module):
    """Stand-in block that records the attention mask the model hands to its layers."""

    def __init__(self) -> None:
        super().__init__()
        self.masks: list[torch.Tensor | None] = []

    def forward(
        self,
        residual: torch.Tensor,
        positions: torch.Tensor,
        attention_mask: torch.Tensor | None,
        padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Record the mask and return the FP32 residual of shape [batch, sequence, hidden] unchanged."""
        del positions, padding_mask
        self.masks.append(attention_mask)
        return residual


@pytest.mark.parametrize(("attn", "masked"), [("fa4", False), ("sdpa", True)])
def test_fa4_attends_unpadded_rows_without_a_mask(attn: str, masked: bool) -> None:
    """FA4 converts masked rows to variable-length segments in every layer; rows without padding skip that."""
    model = make_model()
    model.backend.attn = attn
    recorder = _RecordingLayer()
    model.model.layers = torch.nn.ModuleDict({"0": recorder})
    ids = torch.tensor([[3, 7, 1, 9]])

    model.model(ids, padding_mask=torch.zeros(1, 4, dtype=torch.bool))
    model.model(ids, padding_mask=torch.tensor([[False, False, False, True]]))

    assert (recorder.masks[0] is not None) == masked
    assert recorder.masks[1].tolist() == [[1, 1, 1, 0]]


def test_te_rejects_document_ids_as_padding_mask() -> None:
    with patch(
        "nemo_automodel.components.models.ergo.layers.initialize_attn_module_and_func", return_value=(None, None)
    ):
        attention = ErgoAttention(tiny_config(), 0, BackendConfig(attn="te", linear="torch"), torch.float32)
    with pytest.raises(ValueError, match="THD document boundaries"):
        attention(torch.randn(1, 4, 16), torch.tensor([[0, 1, 0, 1]]), torch.tensor([[1, 1, 2, 2]]))


def test_pipeline_preserves_fp32_residuals_global_layer_ids_and_gradients() -> None:
    import copy

    full = make_model()
    first, last = copy.deepcopy(full), copy.deepcopy(full)
    first.model.layers = torch.nn.ModuleDict({k: v for k, v in first.model.layers.items() if int(k) < 2})
    first.model.norm = first.lm_head = None
    last.model.layers = torch.nn.ModuleDict({k: v for k, v in last.model.layers.items() if int(k) >= 2})
    last.model.embed_tokens = None
    ids = torch.tensor([[3, 7, 1, 9, 4]])
    residual = first(ids).logits
    assert residual.dtype == torch.float32
    assert not last.model.layers["3"].attention.is_local
    expected, actual = full(ids, labels=ids), last(residual, labels=ids)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
    actual.loss.backward()
    expected.loss.backward()
    for part in (first, last):
        for name, parameter in part.named_parameters():
            torch.testing.assert_close(parameter.grad, full.get_parameter(name).grad, rtol=0, atol=0, msg=name)
    inputs, outputs = first.get_pipeline_stage_metas(is_first=True, microbatch_size=1, seq_len=5, dtype=torch.bfloat16)
    assert inputs[0].dtype == torch.long and outputs[0].dtype == torch.float32
    assert outputs[0].shape == residual.shape


def test_shared_pipeline_split_retains_model_forward_and_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from nemo_automodel.components.distributed.pipelining.functional import split_model_into_stages

    # Exercise shared splitting/forward hooks here; the CUDA runner covers P2P.
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.pipelining.functional.PipelineStage",
        lambda submod, *args, **kwargs: SimpleNamespace(submod=submod),
    )
    model = make_model()
    parts = []
    for rank in range(2):
        mesh = SimpleNamespace(size=lambda: 2, get_local_rank=lambda: rank, get_group=lambda _: None)
        _, local = split_model_into_stages(model, mesh, "pp", "1f1b", torch.device("cpu"))
        parts.extend(local)
    ids = torch.tensor([[3, 7, 1, 9, 4]])
    residual = parts[0](ids)
    assert residual.dtype == torch.float32
    assert list(parts[0].model.layers) == ["0", "1"]
    assert list(parts[1].model.layers) == ["2", "3"]
    actual, expected = parts[1](residual), model(ids).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().sum().backward()
    expected.square().sum().backward()
    for part in parts:
        for name, parameter in part.named_parameters():
            torch.testing.assert_close(parameter.grad, model.get_parameter(name).grad, rtol=0, atol=0, msg=name)


def test_router_bias_selects_but_does_not_weight_and_norm_is_per_expert() -> None:
    from nemo_automodel.components.models.ergo.layers import ErgoExpertOutputNorm
    from nemo_automodel.components.moe.layers import Gate

    config = tiny_config()
    gate = Gate(config.build_moe_config(torch.float32), gate_precision=torch.float32)
    with torch.no_grad():
        gate.e_score_correction_bias.copy_(torch.tensor([0.0, 0.0, 2.0, 3.0]))
    logits = torch.tensor([[2.0, 1.0, -1.0, -2.0]], requires_grad=True)
    weights, indices, _ = gate._route_scores(logits)
    # The bias moves the choice to the two experts with the lowest logits; their order is not defined.
    assert sorted(indices.tolist()[0]) == [2, 3]
    expected = logits.sigmoid().gather(-1, indices)
    expected = expected / expected.sum(-1, keepdim=True) * config.moe_routed_scaling_factor
    torch.testing.assert_close(weights, expected, rtol=0, atol=0)
    norm = ErgoExpertOutputNorm(2, 2, 1e-12)
    with torch.no_grad():
        norm.scale.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    values = torch.tensor([[1.0, 3.0], [4.0, 2.0]], requires_grad=True)
    normalized = norm(values, torch.tensor([1, 1]))
    wanted = torch.stack([torch.nn.functional.rms_norm(values[i], (2,), norm.scale[i], 1e-12) for i in range(2)])
    torch.testing.assert_close(normalized, wanted)
    assert not torch.allclose(normalized.sum(0), torch.nn.functional.rms_norm(values.sum(0), (2,), None, 1e-12))
    torch.autograd.gradcheck(
        lambda x, scale: torch.func.functional_call(norm, {"scale": scale}, (x, torch.tensor([1, 1]))),
        (values.detach().double().requires_grad_(), norm.scale.detach().double().requires_grad_()),
        eps=1e-3,
        atol=2e-4,
        rtol=2e-3,
    )


def test_moe_overrides_give_every_gate_a_router_replay_handle() -> None:
    """``moe_overrides`` reaches every MoE block's gate, as NeMo RL's Router Replay needs."""
    from nemo_automodel._transformers.model_init import _filter_kwargs_for_init

    config = tiny_config()
    num_moe_blocks = config.num_hidden_layers - config.num_dense_blocks

    def replay_gates(model: ErgoForCausalLM) -> list:
        return [
            module
            for name, module in model.named_modules()
            if name.endswith(".gate") and hasattr(module, "router_replay")
        ]

    plain = ErgoForCausalLM(tiny_config(), backend())
    assert len(replay_gates(plain)) == num_moe_blocks
    assert all(gate.router_replay is None for gate in replay_gates(plain))

    replayed = ErgoForCausalLM(tiny_config(), backend(), moe_overrides={"enable_routing_replay": True})
    assert replayed.moe_config.enable_routing_replay
    assert len(replay_gates(replayed)) == num_moe_blocks
    assert all(gate.router_replay is not None for gate in replay_gates(replayed))

    # The loader passes only constructor arguments through; moe_overrides must survive the filter.
    kwargs = _filter_kwargs_for_init(ErgoForCausalLM, {"moe_overrides": {"enable_routing_replay": True}})
    assert kwargs == {"moe_overrides": {"enable_routing_replay": True}}
