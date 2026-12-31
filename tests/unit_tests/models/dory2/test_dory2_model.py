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

"""Single-device Dory2 tests: configuration, reference parity, input layouts, generation and training options."""

import copy
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from packaging.version import Version

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.dory2 import gdp
from nemo_automodel.components.models.dory2.config import Dory2Config
from nemo_automodel.components.models.dory2.layers import Dory2LoopConditioning, ZeroInitLinear
from nemo_automodel.components.models.dory2.model import Dory2ForCausalLM, LoopSchedule
from nemo_automodel.components.models.dory2.streams import _gdp_partitions, _rows_stream

FIXTURES = Path(__file__).parent / "fixtures"
# CUDA-only tests (fla kernels, Transformer Engine, torch.compile): skipped on the CPU runners.
requires_cuda = pytest.mark.run_only_on("GPU")


def tiny_config(**kwargs) -> Dory2Config:
    """Small 9-layer Dory2 configuration: 3 input, 3 recurrent and 3 output layers, each block one GDP, one attention
    and one MLP layer (hidden 32).

    Args:
        **kwargs: Overrides of the default fields.

    Returns:
        The validated configuration.
    """
    defaults = dict(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=9,
        layer_types=["linear_attention", "full_attention", "mlp"] * 3,
        n_input_layers=3,
        n_recurrent_layers=3,
        n_output_layers=3,
        n_recurrent_loops=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=48,
        linear_num_value_heads=4,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_key_head_dim=8,
        linear_num_householder=3,
        loop_conditioning_hidden_size=16,
        loop_adapter_rank=8,
    )
    defaults.update(kwargs)
    return Dory2Config(**defaults)


def reference_backend(**kwargs) -> BackendConfig:
    """SDPA attention, torch linears and the torch GDP kernel (CPU-capable).

    Args:
        **kwargs: Overrides of the backend fields.

    Returns:
        The backend configuration.
    """
    fields = dict(attn="sdpa", linear="torch", rms_norm="torch", rope_fusion=False, gated_delta_product="torch")
    fields.update(kwargs)
    return BackendConfig(**fields)


def conditioned_model(config: Dory2Config | None = None, backend: BackendConfig | None = None, **options):
    """A model whose zero-initialized loop modules are randomized, so tests exercise them.

    Args:
        config: Model configuration (:func:`tiny_config` if None).
        backend: Kernel selection (:func:`reference_backend` if None).
        **options: Training-only constructor arguments.

    Returns:
        The model (seed 0), on CPU in FP32.
    """
    torch.manual_seed(0)
    model = Dory2ForCausalLM(config or tiny_config(), backend=backend or reference_backend(), **options)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if any(key in name for key in ("loop_conditioning", "loop_seam", "base_alpha_raw", "A_log")):
                param.normal_(0, 0.1)
    return model


def _documents(lengths, vocab, seed=1):
    """Random documents and their packed layout.

    Args:
        lengths: Document lengths.
        vocab: Vocabulary size.
        seed: Generator seed.

    Returns:
        ``(documents, packed, cu_seqlens)``: a list of int64 tensors of shape [length], their concatenation of shape
        [1, tokens] and the int32 boundaries of shape [documents + 1].
    """
    generator = torch.Generator().manual_seed(seed)
    documents = [torch.randint(0, vocab, (n,), generator=generator) for n in lengths]
    cu_seqlens = torch.tensor(np.cumsum([0, *lengths]), dtype=torch.int32)
    return documents, torch.cat(documents)[None], cu_seqlens


def test_default_config_is_the_released_layout():
    config = Dory2Config()
    assert len(config.layer_types) == 52
    counts = {t: config.layer_types.count(t) for t in set(config.layer_types)}
    assert counts == {"linear_attention": 23, "full_attention": 6, "mlp": 23}
    assert config.layer_types[:4] == ["linear_attention", "mlp", "linear_attention", "mlp"]


@pytest.mark.parametrize(
    "overrides,match",
    [
        (dict(n_output_layers=2), "n_input_layers"),
        (dict(layer_types=["linear_attention", "full_attention", "conv"] * 3), "layer types"),
        (dict(tie_word_embeddings=True), "untied"),
        (dict(loop_conditioning_hidden_size=15), "even"),
        (dict(linear_num_value_heads=3), "linear_num_value_heads"),
    ],
)
def test_config_rejects_invalid_architectures(overrides, match):
    with pytest.raises(Exception, match=match):
        tiny_config(**overrides)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("hidden_act", "gelu", "squared-ReLU"),
        ("layer_types", ["linear_attention", "full_attention", "conv"] * 3, "layer types"),
        ("n_output_layers", 2, "n_input_layers"),
        ("layer_types", ["mlp"] * 4, "num_hidden_layers entries"),
    ],
)
def test_model_rechecks_a_config_changed_after_its_own_checks(field, value, match):
    """Overrides set after the config was built (e.g. through a recipe's model target) are rejected by the model."""
    config = tiny_config()
    setattr(config, field, value)
    with pytest.raises(ValueError, match=match):
        Dory2ForCausalLM(config, backend=reference_backend())


@pytest.mark.parametrize("version,ok", [(None, False), ("0.4.1", False), ("0.5.2", False), ("0.6.2", True)])
def test_fla_kernel_requires_long_context_support(monkeypatch, version, ok):
    """The fla kernel is checked against the installed fla-core version, not its docstring (stripped by -OO)."""
    pytest.importorskip("fla.ops.gated_delta_rule")
    monkeypatch.setattr(gdp, "_fla_version", lambda: None if version is None else Version(version))
    monkeypatch.setattr(gdp, "_prefer_fla_triton_backward", lambda: None)
    gdp._fla_gated_delta_rule.cache_clear()
    try:
        if ok:
            assert callable(gdp._fla_gated_delta_rule())
        else:
            with pytest.raises(ImportError, match="0.6.2"):
                gdp._fla_gated_delta_rule()
    finally:
        gdp._fla_gated_delta_rule.cache_clear()


def test_dory2_is_registered_and_a_checkpoint_config_resolves(tmp_path):
    from transformers import AutoConfig

    from nemo_automodel._transformers.registry import MODEL_ARCH_MAPPING, _register_custom_configs

    module_path, cls_name, *_ = MODEL_ARCH_MAPPING["Dory2ForCausalLM"]
    assert getattr(importlib.import_module(module_path), cls_name) is Dory2ForCausalLM
    # The keys of the released config.json (nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16), at test size.
    released = json.loads((FIXTURES / "reference.json").read_text())["config"]
    released.update({"bos_token_id": 1, "eos_token_id": 11, "pad_token_id": 11, "dtype": "bfloat16"})
    (tmp_path / "config.json").write_text(json.dumps(released))
    _register_custom_configs()
    config = AutoConfig.from_pretrained(tmp_path)
    assert isinstance(config, Dory2Config)
    assert config.layer_types == released["layer_types"]
    assert (config.n_input_layers, config.n_recurrent_layers, config.n_recurrent_loops) == (3, 3, 3)


def test_random_init_is_finite_and_starts_with_identity_loop_modules():
    """Checkpoint-free init: finite weights, the zero-initialized loop modules make every extra loop a no-op, and
    the conditioning adapters can still start learning."""
    torch.manual_seed(0)
    model = Dory2ForCausalLM(tiny_config(), backend=reference_backend())
    model.initialize_weights()  # as Automodel's loader does for models built without a checkpoint
    assert all(torch.isfinite(p).all() for p in model.parameters())
    zero_init = [m for m in model.modules() if isinstance(m, ZeroInitLinear)]
    assert zero_init and not any(p.any() for m in zero_init for p in m.parameters())
    adapters = [m for m in model.modules() if isinstance(m, Dory2LoopConditioning) and m.adapter_gate is not None]
    assert adapters and all(m.down_proj.weight.any() and m.up_proj.weight.any() for m in adapters)
    ids = torch.randint(0, 64, (2, 7))
    out = model(ids, labels=ids, num_loops=3)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    # The zero gate blocks the projections' gradients at first, but not its own.
    assert any(m.adapter_gate.weight.grad.any() for m in adapters)
    # Closed exit gates after the first loop: the loop count does not change the output yet.
    with torch.no_grad():
        torch.testing.assert_close(model(ids, num_loops=1).logits, model(ids, num_loops=3).logits)


@pytest.mark.parametrize("num_loops", [1, 3])
def test_matches_the_reference_goldens(num_loops):
    """Logits and gradients against the float64 transcription of vLLM's Dory2 (fixtures/generate_reference.py)."""
    meta = json.loads((FIXTURES / "reference.json").read_text())
    reference = np.load(FIXTURES / "reference.npz", allow_pickle=False)
    config = Dory2Config(**{k: v for k, v in meta["config"].items() if k != "model_type"})
    model = Dory2ForCausalLM(config, backend=reference_backend())
    prefix = "weight/"
    weights = {n[len(prefix) :]: torch.from_numpy(reference[n]) for n in reference.files if n.startswith(prefix)}
    model.load_state_dict(weights, strict=True)
    ids = torch.from_numpy(reference["input_ids"])[None]
    cu_seqlens = torch.tensor(np.cumsum([0, *meta["lengths"]]), dtype=torch.int32)
    logits = model(ids, qkv_format="thd", cu_seqlens=cu_seqlens, num_loops=num_loops).logits[0]
    (logits * torch.from_numpy(reference["cotangent"])).sum().backward()

    def relative_error(actual, expected):
        """Relative Frobenius error of two tensors of the same shape (any layout)."""
        return ((actual - expected).norm() / expected.norm()).item()

    # The reference runs in float64, the model in float32 (its norms and GDP state always in float32): measured
    # 8e-6 on the logits and 2e-4 on the gradients. A wrong gate, decay or head mapping gives errors above 1e-1.
    assert relative_error(logits, torch.from_numpy(reference[f"logits/{num_loops}"])) < 1e-4
    params = dict(model.named_parameters())
    for name in meta["gradients"]:
        expected = torch.from_numpy(reference[f"grad/{num_loops}/{name}"])
        assert relative_error(params[name].grad, expected) < 2e-3, name


def test_padded_document_id_and_packed_inputs_match_separate_sequences():
    model = conditioned_model().eval()
    documents, packed, cu_seqlens = _documents([7, 12, 1, 4], 64)
    with torch.no_grad():
        alone = torch.cat([model(d[None]).logits[0] for d in documents])
        # One right-padded row per document.
        rows = torch.zeros(len(documents), 12, dtype=torch.long)
        mask = torch.zeros_like(rows)
        for i, document in enumerate(documents):
            rows[i, : len(document)], mask[i, : len(document)] = document, 1
        padded = model(rows, attention_mask=mask).logits
        torch.testing.assert_close(torch.cat([padded[i, : len(d)] for i, d in enumerate(documents)]), alone)
        assert not padded[mask == 0].any()
        # One packed row with per-token document ids, as the neat-packing collater emits them.
        document_ids = torch.cat([torch.full((len(d),), i + 1) for i, d in enumerate(documents)])[None]
        torch.testing.assert_close(model(packed, attention_mask=document_ids).logits[0], alone)
        torch.testing.assert_close(model(packed, _packed_seq_ids=document_ids).logits[0], alone)
        # Packed THD with -1000 padding in cu_seqlens.
        padded_cu = torch.cat([cu_seqlens, torch.tensor([-1000, -1000], dtype=torch.int32)])
        torch.testing.assert_close(model(packed, qkv_format="thd", cu_seqlens=padded_cu).logits[0], alone)
        # Tokens after the last boundary (collater padding) form their own sequence and leave the rest unchanged.
        tail = torch.cat([packed, torch.zeros(1, 3, dtype=torch.long)], dim=1)
        out = model(tail, qkv_format="thd", cu_seqlens=cu_seqlens).logits[0]
        torch.testing.assert_close(out[: packed.shape[1]], alone)


def test_packed_input_requires_cu_seqlens():
    model = Dory2ForCausalLM(tiny_config(), backend=reference_backend())
    with pytest.raises(ValueError, match="cu_seqlens"):
        model(torch.zeros(1, 4, dtype=torch.long), qkv_format="thd")


@pytest.mark.parametrize("use_inputs_embeds", [False, True])
def test_cached_generation_matches_full_recompute(use_inputs_embeds):
    """Greedy generation with the per-loop attention and GDP caches equals recomputing the whole prefix."""
    model = conditioned_model(gdp_workspace_tokens=5).eval()
    documents, _, _ = _documents([5, 9], 64)
    prompt = torch.zeros(2, 9, dtype=torch.long)
    mask = torch.zeros_like(prompt)
    prompt[0, 4:], mask[0, 4:] = documents[0], 1  # left padding
    prompt[1], mask[1] = documents[1], 1
    inputs = {"inputs_embeds": model.get_input_embeddings()(prompt)} if use_inputs_embeds else {"input_ids": prompt}
    settings = dict(attention_mask=mask, max_new_tokens=6, do_sample=False, pad_token_id=0, eos_token_id=None)
    with torch.no_grad():
        cached = model.generate(**inputs, use_cache=True, **settings)
        recomputed = model.generate(**inputs, use_cache=False, **settings)
    assert torch.equal(cached, recomputed)
    # Every generated token is the argmax of a full forward over its prefix.
    sequence = torch.cat([prompt, cached[:, -6:]], 1)
    with torch.no_grad():
        logits = model(sequence, attention_mask=torch.cat([mask, torch.ones(2, 6, dtype=torch.long)], 1)).logits
    assert torch.equal(logits[:, -7:-1].argmax(-1), sequence[:, -6:])


def test_beam_search_with_the_cache_matches_full_recompute():
    """The recurrent and convolution states follow their beams, as the keys and values do."""
    # Weights large enough that a state left on the wrong beam changes the tokens, not only the scores.
    model = conditioned_model(tiny_config(initializer_range=0.2)).eval()
    documents, _, _ = _documents([5, 9], 64)
    prompt = torch.zeros(2, 9, dtype=torch.long)
    mask = torch.zeros_like(prompt)
    prompt[0, 4:], mask[0, 4:] = documents[0], 1  # left padding
    prompt[1], mask[1] = documents[1], 1
    settings = dict(attention_mask=mask, max_new_tokens=8, num_beams=4, do_sample=False, pad_token_id=0)
    settings |= dict(eos_token_id=None, return_dict_in_generate=True, output_scores=True)
    with torch.no_grad():
        cached = model.generate(prompt, use_cache=True, **settings)
        recomputed = model.generate(prompt, use_cache=False, **settings)
    assert torch.equal(cached.sequences, recomputed.sequences)
    torch.testing.assert_close(cached.sequences_scores, recomputed.sequences_scores)


def test_cache_reorder_moves_every_state():
    model = conditioned_model().eval()
    ids = torch.randint(0, 64, (3, 6), generator=torch.Generator().manual_seed(3))
    order = torch.tensor([2, 0, 0])
    with torch.no_grad():
        cache = model(ids, use_cache=True).past_key_values
        cache.reorder_cache(order)
        expected = model(ids[order], use_cache=True).past_key_values
    assert cache.conv_states.keys() == expected.conv_states.keys()
    for slot in expected.conv_states:
        torch.testing.assert_close(cache.conv_states[slot], expected.conv_states[slot])
        torch.testing.assert_close(cache.recurrent_states[slot], expected.recurrent_states[slot])


def test_num_loops_sets_the_recurrent_loop_count():
    model = conditioned_model().train()
    ids = torch.randint(0, 64, (1, 6))
    seen = []
    handle = model.model.layers[3].register_forward_hook(lambda *_: seen.append(1))  # first recurrent layer
    try:
        for num_loops in (1, 4):
            seen.clear()
            model(ids, num_loops=num_loops)
            assert len(seen) == num_loops
        seen.clear()
        model(ids)
        assert len(seen) == 3  # config.n_recurrent_loops
    finally:
        handle.remove()
    with pytest.raises(ValueError, match="num_loops"):
        model(ids, num_loops=0)
    with torch.no_grad():
        assert not torch.allclose(model(ids, num_loops=1).logits, model(ids, num_loops=2).logits)


def test_logits_to_keep_and_compute_logits():
    model = conditioned_model().eval()
    ids = torch.randint(0, 64, (2, 6))
    with torch.no_grad():
        full = model(ids, output_hidden_states=True)
        last = model(ids, logits_to_keep=1)
        hidden_only = model(ids, compute_logits=False, output_hidden_states=True)
    torch.testing.assert_close(last.logits, full.logits[:, -1:])
    assert hidden_only["logits"] is None
    torch.testing.assert_close(hidden_only["hidden_states"][-1], full.hidden_states[-1])
    torch.testing.assert_close(model.lm_head(full.hidden_states[-1]), full.logits)
    with pytest.raises(ValueError, match="logits_to_keep"):
        model(ids, labels=ids, logits_to_keep=1)


@pytest.mark.parametrize("group_size,free_layers", [(2, 0), (4, 3)])
def test_grouped_activation_checkpointing_gives_identical_gradients(group_size, free_layers):
    base = conditioned_model().train()
    ids = torch.randint(0, 64, (2, 9))

    def gradients(size, free):
        """Gradients of a copy of ``base`` with checkpoint groups of ``size`` layers (``free`` never checkpointed).

        Returns:
            The parameter gradients (each of its parameter's shape) keyed by name.
        """
        model = copy.deepcopy(base)
        model.model.checkpoint_group_size, model.model.checkpoint_free_layers = size, free
        model(ids, labels=ids).loss.backward()
        return {name: p.grad for name, p in model.named_parameters()}

    expected, actual = gradients(0, 0), gradients(group_size, free_layers)
    for name, grad in expected.items():
        assert torch.equal(actual[name], grad), name


@pytest.mark.parametrize(
    "device_type,checkpoint_group_size",
    [
        pytest.param("cpu", 0, marks=pytest.mark.cpu_only),
        pytest.param("cpu", 2, marks=pytest.mark.cpu_only),
        pytest.param("cuda", 2, marks=requires_cuda),
    ],
)
def test_packed_gdp_workspace_preserves_documents_outputs_and_gradients(
    device_type, checkpoint_group_size, monkeypatch
):
    if device_type == "cuda":
        pytest.importorskip("fla")
    dtype = torch.float32 if device_type == "cpu" else torch.bfloat16
    backend = reference_backend(gated_delta_product="torch" if device_type == "cpu" else "fla")
    reference = conditioned_model(backend=backend).to(device=device_type, dtype=dtype)
    model = conditioned_model(backend=backend, checkpoint_group_size=checkpoint_group_size, gdp_workspace_tokens=8).to(
        device=device_type, dtype=dtype
    )
    model.load_state_dict(reference.state_dict())
    _, ids, _ = _documents([3, 4, 13, 2, 2], model.config.vocab_size)
    ids = ids.to(device_type)
    offsets = torch.tensor([[0, 3, 7, 20, 22, -1000]], device=device_type, dtype=torch.int32)
    residual = torch.randn(1, 24, model.config.hidden_size, device=device_type, dtype=dtype)
    recurrence = gdp.gated_delta_product
    calls = []

    def record(query, key, value, log_decay, beta, cu_seqlens, **kwargs):
        calls.append((query.shape[0], cu_seqlens))
        return recurrence(query, key, value, log_decay, beta, cu_seqlens, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(gdp, "gated_delta_product", record)
        inputs = residual.clone().requires_grad_()
        output = model(inputs_embeds=model.model.embed_tokens(ids) + inputs, qkv_format="thd", cu_seqlens=offsets)
    assert calls and len(calls) % 3 == 0
    for index, (tokens, actual) in enumerate(calls):
        lengths, expected = ((7, [0, 3, 7]), (13, [0, 13]), (4, [0, 2, 4]))[index % 3]
        assert tokens == lengths
        torch.testing.assert_close(actual, offsets.new_tensor(expected))
    ref_inputs = residual.clone().requires_grad_()
    expected = reference(
        inputs_embeds=reference.model.embed_tokens(ids) + ref_inputs, qkv_format="thd", cu_seqlens=offsets
    )
    tolerance = dict(atol=2e-6, rtol=2e-5) if device_type == "cpu" else dict(atol=4e-3, rtol=3e-2)
    torch.testing.assert_close(output.logits, expected.logits, **tolerance)
    output.logits.float().square().mean().backward()
    expected.logits.float().square().mean().backward()
    tolerance = dict(atol=2e-6, rtol=2e-5) if device_type == "cpu" else dict(atol=3e-4, rtol=5e-2)
    torch.testing.assert_close(inputs.grad, ref_inputs.grad, **tolerance)
    reference_parameters = dict(reference.named_parameters())
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, reference_parameters[name].grad, **tolerance, msg=name)


@pytest.mark.parametrize(
    "device_type,mask_field",
    [
        pytest.param("cpu", "_packed_seq_ids", marks=pytest.mark.cpu_only, id="native-cpu"),
        pytest.param("cpu", "attention_mask", marks=pytest.mark.cpu_only, id="mask-cpu"),
        pytest.param("cuda", "_packed_seq_ids", marks=requires_cuda, id="native-cuda"),
    ],
)
def test_row_packed_gdp_workspace_matches_whole_pack_with_checkpoint_replay(
    device_type: str, mask_field: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the actual GDP call bounds during forward and checkpoint replay."""
    if device_type == "cuda":
        pytest.importorskip("fla")
    dtype = torch.float32 if device_type == "cpu" else torch.bfloat16
    backend = reference_backend(gated_delta_product="torch" if device_type == "cpu" else "fla")
    reference = conditioned_model(backend=backend).to(device_type, dtype)
    model = conditioned_model(backend=backend, checkpoint_group_size=2, gdp_workspace_tokens=7).to(device_type, dtype)
    model.load_state_dict(reference.state_dict())
    # ID 3 occurs on both sides of a row boundary. Empty rows make the number of documents equal to the number of rows.
    document_ids = torch.tensor(
        [[0, 7, 7, 7, 3, 3, 3, 3], [0] * 8, [3, 3, 3, 3, 3, 9, 9, 0], [0] * 8],
        device=device_type,
    )
    inputs = torch.randint(model.config.vocab_size, document_ids.shape, device=device_type)
    labels = inputs.masked_fill(document_ids == 0, -100)
    labels[0, [1, 4]] = -100
    labels[2, 5] = -100
    metadata = {mask_field: document_ids}
    recurrence = gdp.gated_delta_product
    calls = []

    def record(query, key, value, log_decay, beta, cu_seqlens, **kwargs):
        calls.append((query.shape[0], cu_seqlens.tolist()))
        return recurrence(query, key, value, log_decay, beta, cu_seqlens, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(gdp, "gated_delta_product", record)
        output = model(inputs, labels=labels, **metadata)
        forward_calls = len(calls)
        assert calls == [(7, [0, 3, 7]), (7, [0, 5, 7])] * 5
        output.loss.backward()
        assert len(calls) > forward_calls
        assert all(call in [(7, [0, 3, 7]), (7, [0, 5, 7])] for call in calls[forward_calls:])

        calls.clear()
        with torch.no_grad():
            model.eval()(inputs, **metadata)
        assert calls == [(14, [0, 3, 7, 12, 14])] * 5

    expected = reference(inputs, labels=labels, **metadata)
    expected.loss.backward()
    output_tolerance = dict(atol=2e-6, rtol=2e-5) if dtype == torch.float32 else dict(atol=4e-3, rtol=3e-2)
    grad_tolerance = dict(atol=2e-6, rtol=2e-5) if dtype == torch.float32 else dict(atol=3e-4, rtol=5e-2)
    torch.testing.assert_close(output.logits, expected.logits, **output_tolerance)
    torch.testing.assert_close(output.loss, expected.loss, **output_tolerance)
    assert not output.logits[document_ids == 0].any()
    reference_parameters = dict(reference.named_parameters())
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, reference_parameters[name].grad, **grad_tolerance, msg=name)


@pytest.mark.parametrize(
    "document_ids,limit,boundaries",
    [
        ([[5, 5, 5, 0]], 2, [0, 3]),
        ([[7, 7, 0], [22, 22, 22], [0, 0, 0]], 2, [0, 2, 5]),
        ([[0, 1, 1], [1, 1, 0]], 2, [0, 2, 4]),
        ([[7, 7, 13], [0, 0, 22]], 4, [0, 2, 3, 4]),
    ],
)
@pytest.mark.cpu_only
def test_row_gdp_workspace_keeps_whole_stream_without_a_qualifying_pack(
    document_ids: list[list[int]], limit: int, boundaries: list[int]
) -> None:
    stream = _rows_stream(torch.tensor(document_ids), None, None, gdp_workspace_tokens=limit)
    assert stream.cu_seqlens.tolist() == boundaries
    assert stream.gdp_workspace_tokens == 0
    assert stream.gdp_partitions == ()


@pytest.mark.cpu_only
def test_partitioned_gdp_passes_virtual_offsets_and_releases_virtual_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the local workspace call at the FLA API boundary."""

    def record_fla(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        cu_seqlens_cpu: torch.Tensor,
        **_kwargs,
    ) -> tuple[torch.Tensor, None]:
        """Receive the virtual rows and return a virtual readout.

        Args:
            q: Tensor of shape [1, virtual_tokens, key_heads, key_dim].
            k: Tensor of shape [1, virtual_tokens, key_heads, key_dim].
            v: Tensor of shape [1, virtual_tokens, value_heads, value_dim].
            g: Tensor of shape [1, virtual_tokens, value_heads].
            beta: Tensor of shape [1, virtual_tokens, value_heads].
            cu_seqlens: Tensor of shape [sequences + 1] with the virtual boundaries.
            cu_seqlens_cpu: CPU tensor of shape [sequences + 1] with the same virtual boundaries.
            **_kwargs: Unused FLA options.

        Returns:
            Tensor of shape [1, virtual_tokens, value_heads, value_dim] and no final state.
        """
        assert cu_seqlens.tolist() == cu_seqlens_cpu.tolist() == [0, 6, 15]
        assert cu_seqlens_cpu.dtype == torch.int64 and cu_seqlens_cpu.device.type == "cpu"
        assert not q[:, 0::3].any()
        return v.clone(), None

    monkeypatch.setattr(gdp, "_fla_gated_delta_rule", lambda: record_fla)
    query = torch.ones(5, 2, 4, dtype=torch.bfloat16)
    key = torch.ones(15, 2, 4, dtype=torch.bfloat16)
    value = torch.arange(15 * 4 * 2, dtype=torch.bfloat16).reshape(15, 4, 2).requires_grad_()
    offsets = torch.tensor([0, 2, 5], dtype=torch.int32)
    output, state = gdp.gated_delta_product(
        query,
        key,
        value,
        torch.zeros(5, 4),
        torch.ones(15, 4, dtype=torch.bfloat16),
        offsets,
        kernel="fla",
        cu_seqlens_cpu=offsets.long(),
    )
    assert state is None
    torch.testing.assert_close(output, value[2::3], rtol=0, atol=0)
    assert output.is_contiguous()
    assert output.untyped_storage().nbytes() == output.nbytes
    output.sum().backward()
    expected_grad = torch.zeros_like(value)
    expected_grad[2::3] = 1
    torch.testing.assert_close(value.grad, expected_grad, rtol=0, atol=0)


@pytest.mark.cpu_only
def test_packed_gdp_workspace_skips_empty_partitions() -> None:
    offsets = torch.tensor([0, 0, 13, 13, 15, 15], dtype=torch.int32)
    parts = _gdp_partitions(offsets, limit=8)
    assert [(part.tokens, part.cu_seqlens.tolist()) for part in parts] == [(13, [0, 0, 13, 13]), (2, [0, 2, 2])]
    assert all(part.cu_seqlens_cpu.tolist() == part.cu_seqlens.tolist() for part in parts)
    assert _gdp_partitions(offsets[:4], limit=8) == ()
    assert _gdp_partitions(offsets[:2], limit=8) == ()


@pytest.mark.cpu_only
def test_packed_gdp_workspace_uses_physical_padded_offsets(monkeypatch: pytest.MonkeyPatch) -> None:
    model = conditioned_model(gdp_workspace_tokens=6)
    reference = conditioned_model()
    _, ids, physical = _documents([4, 4, 4], 64)
    logical = torch.tensor([[0, 1, 3, 5, -1000]], dtype=torch.int32)
    recurrence = gdp.gated_delta_product
    seen = []

    def record(query, key, value, log_decay, beta, cu_seqlens, **kwargs):
        seen.append(cu_seqlens.tolist())
        return recurrence(query, key, value, log_decay, beta, cu_seqlens, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(gdp, "gated_delta_product", record)
        out = model(ids, qkv_format="thd", cu_seqlens=logical, cu_seqlens_padded=physical, max_seqlen=2)
    assert seen and all(boundaries == [0, 4] for boundaries in seen)
    expected = reference(ids, qkv_format="thd", cu_seqlens=physical)
    torch.testing.assert_close(out.logits, expected.logits, atol=2e-6, rtol=2e-5)


def test_checkpoint_group_size_rejects_trainer_activation_checkpointing():
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    model = Dory2ForCausalLM(tiny_config(), backend=reference_backend(), checkpoint_group_size=2).train()
    ids = torch.randint(0, 64, (1, 6))
    model(ids)
    model.model.layers[0] = checkpoint_wrapper(model.model.layers[0])
    with pytest.raises(ValueError, match="checkpoint_group_size replaces per-layer activation checkpointing"):
        model(ids)
    with torch.no_grad():
        model.eval()(ids)  # grouped checkpointing applies to training forwards only


def test_training_options_stay_out_of_the_saved_config(tmp_path):
    model = Dory2ForCausalLM(
        tiny_config(),
        backend=reference_backend(),
        loop_schedule=LoopSchedule(max_loops=4),
        checkpoint_group_size=2,
        fsdp_root_layers="3-5",
    )
    assert model.fsdp_root_layers == [3, 4, 5]
    model.config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["n_recurrent_loops"] == 3
    assert not {"loop_schedule", "checkpoint_group_size", "fsdp_root_layers"} & set(saved)
    with pytest.raises(ValueError, match=">= 0"):
        Dory2ForCausalLM(tiny_config(), checkpoint_group_size=-1)


def test_gdp_step_kernels_continue_the_packed_kernels():
    """Decoding token by token from a prefill's final states reproduces the packed kernels on the whole sequence."""
    torch.manual_seed(0)
    tokens, m, key_heads, value_heads, key_dim, value_dim, width = 9, 3, 2, 4, 8, 6, 4
    query = torch.randn(tokens, key_heads, key_dim)
    key = torch.randn(tokens * m, key_heads, key_dim)
    value = torch.randn(tokens * m, value_heads, value_dim)
    log_decay = -torch.rand(tokens, value_heads)
    beta = torch.rand(tokens * m, value_heads)
    cu_seqlens = torch.tensor([0, tokens], dtype=torch.int32)
    expected, _ = gdp.gated_delta_product(query, key, value, log_decay, beta, cu_seqlens, kernel="torch")
    prefix = 5
    _, state = gdp.gated_delta_product(
        query[:prefix],
        key[: prefix * m],
        value[: prefix * m],
        log_decay[:prefix],
        beta[: prefix * m],
        torch.tensor([0, prefix], dtype=torch.int32),
        kernel="torch",
        output_final_state=True,
    )
    for t in range(prefix, tokens):
        out, state = gdp.gated_delta_product_step(
            query[t : t + 1],
            key[t * m : (t + 1) * m][None],
            value[t * m : (t + 1) * m][None],
            log_decay[t : t + 1],
            beta[t * m : (t + 1) * m][None],
            state,
        )
        torch.testing.assert_close(out[0], expected[t])

    x = torch.randn(tokens, 10)
    weight = torch.randn(10, width)
    expected = gdp.causal_conv1d(x, weight, cu_seqlens, kernel="torch")
    state = torch.zeros(1, 10, width - 1)
    for t in range(tokens):
        out, state = gdp.causal_conv1d_step(x[t : t + 1], weight, state)
        torch.testing.assert_close(out[0], expected[t])


def test_torch_gdp_kernel_rejects_a_cp_context():
    query = torch.zeros(1, 1, 4, requires_grad=True)
    with pytest.raises(ValueError, match="fla"):
        gdp.gated_delta_product(
            query,
            torch.zeros(1, 1, 4),
            torch.zeros(1, 1, 4),
            torch.zeros(1, 1),
            torch.zeros(1, 1),
            torch.tensor([0, 1], dtype=torch.int32),
            kernel="torch",
            cp_context=object(),
        )


def test_context_parallel_needs_document_ids_and_the_fla_kernel():
    from nemo_automodel.components.models.dory2.streams import _shard_batch_for_cp

    model = Dory2ForCausalLM(tiny_config(), backend=reference_backend())
    with pytest.raises(ValueError, match="gated_delta_product='fla'"):
        model.prepare_model_inputs_for_cp({})
    mesh = type("Mesh", (), {"size": lambda self: 2})()
    batch = {"input_ids": torch.zeros(1, 8, dtype=torch.long), "qkv_format": "thd", "cu_seqlens": torch.tensor([0, 8])}
    with pytest.raises(ValueError, match="_packed_seq_ids"):
        _shard_batch_for_cp(mesh, None, batch)


def test_declares_its_parallelism_and_packing():
    from types import SimpleNamespace

    from nemo_automodel._transformers.capabilities import ModelSupports
    from nemo_automodel.components.models.common.packing import get_packing_capabilities

    model = Dory2ForCausalLM(tiny_config(), backend=reference_backend())
    supports = ModelSupports(model, SimpleNamespace(cp_size=2, tp_size=2, pp_size=1, ep_size=1))
    assert supports.supports_tp and supports.supports_cp and supports.supports_cp_with_sequence_packing
    assert supports.supports_thd
    assert get_packing_capabilities("sdpa", model=model).packed_mask_type == "document_ids"
    assert model.requires_thd_batch_preparation
    model.backend = SimpleNamespace(attn="te")
    assert not model.requires_thd_batch_preparation


@requires_cuda
def test_automodel_builds_dory2_with_its_training_options():
    from nemo_automodel import NeMoAutoModelForCausalLM

    model = NeMoAutoModelForCausalLM.from_config(
        tiny_config(architectures=["Dory2ForCausalLM"]),
        loop_schedule=LoopSchedule(max_loops=3),
        checkpoint_group_size=2,
        fsdp_root_layers="3-5",
    )
    assert isinstance(model, Dory2ForCausalLM)
    assert model.loop_schedule == LoopSchedule(max_loops=3)
    assert model.model.checkpoint_group_size == 2 and model.fsdp_root_layers == [3, 4, 5]


@pytest.mark.parametrize(
    ("hopper", "triton_fixed", "user_value", "expected"),
    [
        (True, True, None, "0"),  # Hopper with a correct Triton kernel: avoid TileLang
        (True, True, "1", "1"),  # the user's explicit choice is kept
        (True, False, None, None),  # older Triton: TileLang is fla's only correct kernel
        (False, True, None, None),  # other GPUs never use TileLang by default
    ],
)
def test_fla_tilelang_backward_is_avoided_only_on_hopper_with_a_fixed_triton(
    monkeypatch, hopper, triton_fixed, user_value, expected
):
    """``FLA_TILELANG`` is set to ``"0"`` only where fla would pick its TileLang backward and Triton's is correct."""
    fla_utils = pytest.importorskip("fla.utils")
    monkeypatch.setattr(fla_utils, "IS_NVIDIA_HOPPER", hopper)
    monkeypatch.setattr(fla_utils, "TRITON_ABOVE_3_7_1", triton_fixed)
    if user_value is None:
        monkeypatch.delenv("FLA_TILELANG", raising=False)
    else:
        monkeypatch.setenv("FLA_TILELANG", user_value)
    gdp._prefer_fla_triton_backward()
    assert os.environ.get("FLA_TILELANG") == expected


@requires_cuda
def test_fla_kernels_match_the_torch_reference():
    """The fla GDP and convolution kernels (bf16 inside) against the FP32 torch kernels: outputs, final states and
    gradients over several packed sequences with initial states."""
    pytest.importorskip("fla")
    torch.manual_seed(0)
    lengths, m, key_heads, value_heads, key_dim, value_dim = [5, 70, 33], 3, 2, 6, 16, 8
    tokens = sum(lengths)
    cu_seqlens = torch.tensor(np.cumsum([0, *lengths]), dtype=torch.int32, device="cuda")

    def leaf(*shape, scale=1.0):
        """A random CUDA leaf tensor of ``shape`` that requires gradients."""
        return (scale * torch.randn(*shape, device="cuda")).requires_grad_()

    inputs = dict(
        query=leaf(tokens, key_heads, key_dim),
        key=leaf(tokens * m, key_heads, key_dim),
        value=leaf(tokens * m, value_heads, value_dim),
    )
    a, b = leaf(tokens, value_heads), leaf(tokens * m, value_heads)
    initial = torch.randn(len(lengths), value_heads, key_dim, value_dim, device="cuda") * 0.1
    results = {}
    for kernel in ("torch", "fla"):
        log_decay, beta = gdp.gdp_gates(
            a, b, torch.zeros(value_heads, device="cuda"), torch.ones(value_heads, device="cuda"), False
        )
        out, final = gdp.gated_delta_product(
            **inputs,
            log_decay=log_decay,
            beta=beta,
            cu_seqlens=cu_seqlens,
            kernel=kernel,
            initial_state=initial,
            output_final_state=True,
        )
        cotangent = torch.randn_like(out, generator=torch.Generator("cuda").manual_seed(1))
        grads = torch.autograd.grad((out.float() * cotangent).sum(), [*inputs.values(), a, b])
        results[kernel] = (out.float(), final.float(), grads)

    def relative_error(actual, expected):
        """Relative Frobenius error of two tensors of the same shape (any layout)."""
        return ((actual - expected).norm() / expected.norm()).item()

    # fla computes in bf16: measured ~5e-3 on the outputs and ~1e-2 on the key gradients.
    (out_t, final_t, grads_t), (out_f, final_f, grads_f) = results["torch"], results["fla"]
    assert relative_error(out_f, out_t) < 2e-2 and relative_error(final_f, final_t) < 2e-2
    for grad_f, grad_t in zip(grads_f, grads_t):
        assert relative_error(grad_f, grad_t) < 3e-2

    x = leaf(tokens, 24)
    weight = leaf(24, 4, scale=0.5)
    outputs = [gdp.causal_conv1d(x, weight, cu_seqlens, kernel=k) for k in ("torch", "fla")]
    torch.testing.assert_close(outputs[1], outputs[0], rtol=1e-4, atol=1e-5)


@requires_cuda
@pytest.mark.parametrize("compile_norm", [False, True])
def test_fla_model_matches_the_torch_model(compile_norm):
    """The optimized path (fla kernels, optionally compiled element-wise math) against the reference path."""
    pytest.importorskip("fla")
    reference = conditioned_model().cuda()
    model = copy.deepcopy(reference)
    for layer in model.model.layers:
        if hasattr(layer.mixer, "kernel"):
            layer.mixer.kernel, layer.mixer.compiled = "fla", compile_norm
    documents, packed, cu_seqlens = _documents([40, 7, 1, 23], 64)
    packed, cu_seqlens = packed.cuda(), cu_seqlens.cuda()
    outputs = []
    for m in (reference, model):
        logits = m(packed, qkv_format="thd", cu_seqlens=cu_seqlens).logits
        logits.float().square().mean().backward()
        outputs.append((logits.detach(), {n: p.grad for n, p in m.named_parameters()}))
    (expected, expected_grads), (actual, grads) = outputs
    assert ((actual - expected).norm() / expected.norm()) < 1e-3
    for name, grad in grads.items():
        assert ((grad - expected_grads[name]).norm() / expected_grads[name].norm()) < 5e-2, name


@requires_cuda
def test_te_attention_linears_and_fp8_run_the_released_path():
    """Transformer Engine attention and linears match SDPA / torch linears; FP8 trains with grouped checkpointing."""
    pytest.importorskip("transformer_engine.pytorch")
    pytest.importorskip("fla")
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import DelayedScaling

    config = tiny_config(hidden_size=128, intermediate_size=256, num_attention_heads=4, head_dim=32)
    reference = conditioned_model(config).cuda().to(torch.bfloat16)
    model = conditioned_model(config, reference_backend(attn="te", linear="te", gated_delta_product="fla"))
    model = model.cuda().to(torch.bfloat16)
    model.load_state_dict(reference.state_dict(), strict=False)
    _, packed, cu_seqlens = _documents([48, 16], 64)
    packed, cu_seqlens = packed.cuda(), cu_seqlens.cuda()
    with torch.no_grad():
        expected = reference(packed, qkv_format="thd", cu_seqlens=cu_seqlens, max_seqlen=48).logits
        actual = model(packed, qkv_format="thd", cu_seqlens=cu_seqlens, max_seqlen=48).logits
    assert ((actual.float() - expected.float()).norm() / expected.float().norm()) < 3e-2

    model.train()
    model.model.checkpoint_group_size = 3
    with te.fp8_autocast(enabled=True, fp8_recipe=DelayedScaling()):
        with pytest.raises(ValueError, match="does not support FP8 autocast"):
            model(packed, qkv_format="thd", cu_seqlens=cu_seqlens, document_num_loops=(1, 2))
        loss = model(packed, qkv_format="thd", cu_seqlens=cu_seqlens, labels=packed).loss
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    # Unpacked rows keep only their valid tokens (32 + 23 = 55): FP8 GEMMs still get a multiple of 16 rows.
    rows = packed.view(2, 32)
    mask = torch.ones_like(rows)
    mask[1, 23 - 32 :] = 0
    with te.fp8_autocast(enabled=True, fp8_recipe=DelayedScaling()):
        logits = model(rows, attention_mask=mask).logits
    assert torch.isfinite(logits).all()


def test_dory2_imports_and_runs_on_cpu_without_fla_and_transformer_engine():
    """fla and Transformer Engine are optional: blocked at import, Dory2 still builds and runs on CPU."""
    code = """
import sys
import torch
from packaging.version import Version
import transformers.modeling_utils
for name in ("fla", "transformer_engine"):
    sys.modules[name] = None
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.dory2 import layers as dory2_layers
from nemo_automodel.components.models.dory2 import model as dory2_model
from nemo_automodel.components.models.dory2.config import Dory2Config
assert not dory2_layers.HAVE_TE
cfg = Dory2Config(vocab_size=64, hidden_size=32, num_hidden_layers=3, layer_types=["linear_attention",
    "full_attention", "mlp"], n_input_layers=1, n_recurrent_layers=1, n_output_layers=1, num_attention_heads=2,
    num_key_value_heads=1, head_dim=16, intermediate_size=48, linear_num_value_heads=2, linear_value_head_dim=8,
    linear_num_key_heads=1, linear_key_head_dim=8, loop_conditioning_hidden_size=8, loop_adapter_rank=4)
backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch", rope_fusion=False)
out = dory2_model.Dory2ForCausalLM(cfg, backend=backend)(input_ids=torch.randint(0, 64, (2, 7)))
assert out.logits.shape == (2, 7, 64) and torch.isfinite(out.logits).all()
print("ok")
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ))
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr[-2000:]


@pytest.mark.cpu_only
@pytest.mark.parametrize("checkpoint_group_size", [0, 2])
def test_document_depths_match_independent_full_gradient_forwards(checkpoint_group_size):
    """Compare ordered logits and every gradient against independent document forwards."""
    model = conditioned_model(checkpoint_group_size=checkpoint_group_size)
    reference = copy.deepcopy(model)
    reference.model.checkpoint_group_size = 0
    lengths, depths = (5, 3, 4, 2), (2, 1, 4, 2)
    offsets = torch.tensor([[0, 5, 8, 12, 14, -1000]], dtype=torch.int32)
    generator = torch.Generator().manual_seed(3)
    inputs = torch.randn(1, 16, model.config.hidden_size, generator=generator).requires_grad_()
    separate_inputs = inputs.detach().clone().requires_grad_()
    recurrent_calls = []
    hook = model.model.layers[model.config.n_input_layers].register_forward_pre_hook(
        lambda _layer, args: recurrent_calls.append((args[0].shape[0], torch.is_grad_enabled()))
    )

    mixed = model(
        inputs_embeds=inputs,
        qkv_format="thd",
        cu_seqlens=offsets,
        document_num_loops=depths,
        num_loops=1,
        output_hidden_states=True,
    )
    hook.remove()
    assert recurrent_calls == [(16, True), (11, True), (4, True), (4, True)]
    separate = torch.cat(
        [
            reference(inputs_embeds=document, num_loops=depth).logits
            for document, depth in zip(separate_inputs.split((*lengths, 2), dim=1), (*depths, 1), strict=True)
        ],
        dim=1,
    )
    torch.testing.assert_close(mixed.logits, separate, atol=2e-6, rtol=2e-5)
    assert len(mixed.hidden_states) == 1
    torch.testing.assert_close(model.lm_head(mixed.hidden_states[0]), mixed.logits)
    with torch.no_grad():
        hidden_only = model(
            inputs_embeds=inputs,
            qkv_format="thd",
            cu_seqlens=offsets,
            document_num_loops=depths,
            compute_logits=False,
            output_hidden_states=True,
        )
    assert hidden_only["logits"] is None
    torch.testing.assert_close(hidden_only["hidden_states"], mixed.hidden_states)
    loss_weights = torch.randn(mixed.logits.shape, generator=generator)
    (mixed.logits * loss_weights).sum().backward()
    (separate * loss_weights).sum().backward()
    torch.testing.assert_close(inputs.grad, separate_inputs.grad, atol=1e-5, rtol=1e-4)
    reference_parameters = dict(reference.named_parameters())
    for name, parameter in model.named_parameters():
        expected = reference_parameters[name].grad
        if expected is None:
            assert parameter.grad is None, name
        else:
            torch.testing.assert_close(parameter.grad, expected, atol=1e-5, rtol=1e-4, msg=name)


@requires_cuda
def test_document_depths_match_independent_bf16_with_fla_and_te():
    """Check full recurrence gradients on the optimized BF16 mixer and linear paths."""
    pytest.importorskip("transformer_engine.pytorch")
    pytest.importorskip("fla")
    config = tiny_config(hidden_size=128, intermediate_size=256, num_attention_heads=4, head_dim=32)
    backend = reference_backend(attn="te", linear="te", gated_delta_product="fla")
    model = conditioned_model(config, backend, checkpoint_group_size=2).cuda().to(torch.bfloat16)
    reference = conditioned_model(config, backend).cuda().to(torch.bfloat16)
    reference.load_state_dict(model.state_dict())
    documents, packed, offsets = _documents([24, 17, 15, 8], config.vocab_size)
    depths = (2, 1, 4, 2)
    actual = model(packed.cuda(), qkv_format="thd", cu_seqlens=offsets.cuda(), document_num_loops=depths).logits
    expected = torch.cat(
        [reference(doc[None].cuda(), num_loops=depth).logits for doc, depth in zip(documents, depths, strict=True)],
        dim=1,
    )
    # Different token group sizes change the BF16 kernel and reduction order.
    torch.testing.assert_close(actual, expected, atol=4e-3, rtol=3e-2)
    actual.float().square().mean().backward()
    expected.float().square().mean().backward()
    expected_parameters = dict(reference.named_parameters())
    for name, param in model.named_parameters():
        expected_grad = expected_parameters[name].grad
        assert param.grad is not None and expected_grad is not None, name
        error = (param.grad.float() - expected_grad.float()).norm()
        assert error <= 0.05 * expected_grad.float().norm() + 1e-6, name


@pytest.mark.parametrize(
    "device_type",
    [pytest.param("cpu", marks=pytest.mark.cpu_only), pytest.param("cuda", marks=requires_cuda)],
)
def test_packed_gdp_workspace_and_document_depths_match_padded_checkpoint_replay(device_type: str) -> None:
    """Keep limits on reordered and shortened streams and compare the source-order gradients."""
    if device_type == "cuda":
        pytest.importorskip("transformer_engine.pytorch")
        pytest.importorskip("fla")
        config = tiny_config(hidden_size=128, intermediate_size=256, num_attention_heads=4, head_dim=32)
        backend = reference_backend(attn="te", linear="te", gated_delta_product="fla")
        dtype = torch.bfloat16
    else:
        config, backend, dtype = tiny_config(), reference_backend(), torch.float32

    model = conditioned_model(config, backend, checkpoint_group_size=2, gdp_workspace_tokens=8).to(device_type, dtype)
    reference = conditioned_model(config, backend).to(device_type, dtype)
    reference.load_state_dict(model.state_dict())
    inputs = torch.randn(1, 26, config.hidden_size, device=device_type, dtype=dtype).requires_grad_()
    separate_inputs = inputs.detach().clone().requires_grad_()
    logical = torch.tensor([[0, 5, 9, 17, 20, -1000]], device=device_type, dtype=torch.int32)
    physical = logical.new_tensor([[0, 6, 11, 20, 24, -1000]])
    depths = (2, 4, 1, 4)
    labels = torch.randint(config.vocab_size, (1, 26), device=device_type)
    # Ignore targets at boundaries, inside each padded document, and throughout the implicit padding tail.
    labels[:, [0, 5, 6, 10, 11, 19, 20, 23, 24, 25]] = -100

    recurrent_streams, output_streams = [], []
    recurrent_layer = model.model.layers[config.n_input_layers]
    output_layer = model.model.layers[config.n_input_layers + config.n_recurrent_layers]
    with (
        recurrent_layer.register_forward_pre_hook(lambda _layer, args: recurrent_streams.append(args[1])),
        output_layer.register_forward_pre_hook(lambda _layer, args: output_streams.append(args[1])),
    ):
        output = model(
            inputs_embeds=inputs,
            labels=labels,
            qkv_format="thd",
            cu_seqlens=logical,
            cu_seqlens_padded=physical,
            max_seqlen=8,
            document_num_loops=depths,
        )

    assert [tuple(part.tokens for part in stream.gdp_partitions) for stream in recurrent_streams] == [
        (5, 4, 6, 9, 2),
        (5, 4, 6),
        (5, 4),
        (5, 4),
    ]
    assert recurrent_streams[2] is recurrent_streams[3] and output_streams[0] is recurrent_streams[0]

    separate = torch.cat(
        [
            reference(inputs_embeds=document, num_loops=depth).logits
            for document, depth in zip(separate_inputs.split((6, 5, 9, 4, 2), dim=1), (*depths, 1), strict=True)
        ],
        dim=1,
    )
    separate_loss = F.cross_entropy(separate[:, :-1].float().reshape(-1, config.vocab_size), labels[:, 1:].reshape(-1))
    tolerance = dict(atol=2e-6, rtol=2e-5) if dtype == torch.float32 else dict(atol=4e-3, rtol=3e-2)
    torch.testing.assert_close(output.logits, separate, **tolerance)
    torch.testing.assert_close(output.loss, separate_loss, **tolerance)
    output.loss.backward()
    separate_loss.backward()

    gradients = [(inputs.grad, separate_inputs.grad, "input")]
    reference_parameters = dict(reference.named_parameters())
    gradients.extend((param.grad, reference_parameters[name].grad, name) for name, param in model.named_parameters())
    for actual, expected, name in gradients:
        if dtype == torch.float32 or expected is None:
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5, msg=name)
        else:
            assert actual is not None, name
            error = (actual.float() - expected.float()).norm()
            assert error <= 0.05 * expected.float().norm() + 1e-6, name


@pytest.mark.cpu_only
def test_uniform_document_depth_matches_scalar_path():
    model = conditioned_model()
    reference = copy.deepcopy(model)
    _, packed, offsets = _documents([3, 4], model.config.vocab_size)
    labels = packed.clone()
    labels[:, 3] = -100  # Do not predict the first token of the second document from the first.
    kwargs = dict(input_ids=packed, qkv_format="thd", cu_seqlens=offsets, labels=labels)
    actual = model(**kwargs, document_num_loops=(3, 3))
    expected = reference(**kwargs, num_loops=3)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
    torch.testing.assert_close(actual.loss, expected.loss, rtol=0, atol=0)
    actual.loss.backward()
    expected.loss.backward()
    for real, ref in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(real.grad, ref.grad, rtol=0, atol=0)


@pytest.mark.cpu_only
@pytest.mark.parametrize("depths, recurrent_maxima", [((1, 4), [8, 4, 4, 4]), ((4, 4), [8, 8, 8, 8])])
def test_document_depths_use_physical_thd_boundaries(depths, recurrent_maxima):
    """Trailing padding inside a pack must not receive the next document's recurrence budget."""
    model = conditioned_model(checkpoint_group_size=2)
    reference = copy.deepcopy(model)
    reference.model.checkpoint_group_size = 0
    generator = torch.Generator().manual_seed(3)
    inputs = torch.randn(1, 12, model.config.hidden_size, generator=generator).requires_grad_()
    separate_inputs = inputs.detach().clone().requires_grad_()
    maxima = []
    recurrent = model.model.layers[model.config.n_input_layers]
    with recurrent.register_forward_pre_hook(lambda _layer, args: maxima.append(args[1].max_seqlen)):
        mixed = model(
            inputs_embeds=inputs,
            qkv_format="thd",
            cu_seqlens=torch.tensor([[0, 4, 8, -1000]], dtype=torch.int32),
            cu_seqlens_padded=torch.tensor([[0, 8, 12, -1000]], dtype=torch.int32),
            max_seqlen=4,
            document_num_loops=depths,
        ).logits
    real = torch.cat((mixed[:, :4], mixed[:, 8:]), dim=1)
    separate = torch.cat(
        (
            reference(inputs_embeds=separate_inputs[:, :8], num_loops=depths[0]).logits[:, :4],
            reference(inputs_embeds=separate_inputs[:, 8:], num_loops=depths[1]).logits,
        ),
        dim=1,
    )
    torch.testing.assert_close(real, separate, atol=2e-6, rtol=2e-5)
    assert maxima == recurrent_maxima
    weights = torch.randn(real.shape, generator=generator)
    (real * weights).sum().backward()
    (separate * weights).sum().backward()
    torch.testing.assert_close(inputs.grad, separate_inputs.grad, atol=1e-5, rtol=1e-4)
    reference_parameters = dict(reference.named_parameters())
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.grad, reference_parameters[name].grad, atol=1e-5, rtol=1e-4, msg=name)


@pytest.mark.cpu_only
@pytest.mark.parametrize("depths", [(1,), (1, 0), (True, 1)])
def test_document_depths_validate_count_and_value(depths):
    model = conditioned_model()
    _, packed, offsets = _documents([3, 4], model.config.vocab_size)
    with pytest.raises(ValueError, match="document_num_loops"):
        model(input_ids=packed, qkv_format="thd", cu_seqlens=offsets, document_num_loops=depths)


@pytest.mark.cpu_only
def test_document_depths_disallow_cached_generation():
    model = conditioned_model()
    _, packed, offsets = _documents([3, 4], model.config.vocab_size)
    packed_args = dict(input_ids=packed, qkv_format="thd", cu_seqlens=offsets, document_num_loops=(2, 1))
    model.eval()
    with pytest.raises(ValueError, match="without context parallelism or a KV cache"):
        model(**packed_args, use_cache=True)
    with torch.no_grad():
        prefill = model(input_ids=packed[:, :-2], use_cache=True, num_loops=2)
        step = model(input_ids=packed[:, -2:], past_key_values=prefill.past_key_values, use_cache=True, num_loops=2)
        expected = conditioned_model().eval()(input_ids=packed, num_loops=2).logits[:, -2:]
    torch.testing.assert_close(step.logits, expected, atol=2e-6, rtol=2e-5)
