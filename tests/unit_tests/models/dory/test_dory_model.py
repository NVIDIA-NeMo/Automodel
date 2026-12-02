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

import copy
import importlib
import json
import os
import types

import pytest
import torch
from huggingface_hub.errors import StrictDataclassFieldValidationError

from nemo_automodel.components.models.dory import ngpt_kernels
from nemo_automodel.components.models.dory.config import DoryConfig
from nemo_automodel.components.models.dory.model import DoryForCausalLM, LoopSchedule, justnorm
from nemo_automodel.components.models.dory.ngpt import normalize_ngpt_weights

# CUDA-only tests (Triton kernels, TE, FSDP on NCCL): skipped on the CPU runners.
requires_cuda = pytest.mark.run_only_on("GPU")


def tiny_config(**kwargs) -> DoryConfig:
    """Small 8-block Dory configuration (2 input, 4 recurrent, 2 output blocks; hidden 64, 4/2 heads of 16).

    Args:
        **kwargs: Overrides of the default fields.

    Returns:
        The validated configuration.
    """
    defaults = dict(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=8,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        n_input_layers=2,
        n_recurrent_layers=4,
        n_output_layers=2,
        n_recurrent_loops=2,
        sliding_window=5,
        layer_types=["sliding_attention", "mlp", "full_attention", "mlp"] * 2,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "default", "rope_theta": 1e6},
        },
        initializer_range=0.02,
    )
    defaults.update(kwargs)
    return DoryConfig(**defaults)


def _ref_l2(x, eps=1e-6):
    """Reference L2 normalization in the dtype of ``x`` (no fp32 upcast).

    Args:
        x: Tensor ``[..., d]``.
        eps: Added to the sum of squares.

    Returns:
        New tensor with the shape and dtype of ``x``, normalized over the last dimension.
    """
    return x / torch.sqrt(x.square().sum(-1, keepdim=True) + eps)


def test_dory_config_layout_validation():
    with pytest.raises(Exception, match="must equal num_hidden_layers"):
        tiny_config(n_input_layers=3)  # partition no longer sums to num_hidden_layers
    with pytest.raises(Exception):
        tiny_config(layer_types=["mamba"] * 8)


@pytest.mark.parametrize("mode", ["last_loop", "bogus_value"])
def test_dory_config_rejects_unimplemented_recurrent_kv_cache_modes(mode):
    assert tiny_config().recurrent_kv_cache_mode == "per_loop"
    # huggingface_hub's strict dataclass checks the Literal field type and wraps the TypeError.
    with pytest.raises(StrictDataclassFieldValidationError, match="recurrent_kv_cache_mode") as err:
        tiny_config(recurrent_kv_cache_mode=mode)
    assert isinstance(err.value.__cause__, TypeError)


def test_dory_init_puts_canonical_weights_on_unit_sphere():
    torch.manual_seed(0)
    model = DoryForCausalLM(tiny_config())
    for name, weight, axis in model.ngpt_weight_specs():
        norms = weight.float().norm(dim=axis)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=0, msg=name)


def test_dory_forward_shapes_and_hidden_states():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = DoryForCausalLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 11))
    out = model(input_ids=ids, output_hidden_states=True)
    assert out.logits.shape == (2, 11, cfg.vocab_size)
    # input blocks + recurrent blocks per loop + output blocks + final hidden state
    expected = cfg.n_input_layers + cfg.n_recurrent_layers * cfg.n_recurrent_loops + cfg.n_output_layers + 1
    assert len(out.hidden_states) == expected
    # nGPT: every block output lies on the unit sphere
    for h in out.hidden_states:
        torch.testing.assert_close(h.norm(dim=-1), torch.ones(2, 11), atol=1e-4, rtol=0)


def test_dory_left_padding_matches_unpadded():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = DoryForCausalLM(cfg).eval()
    ids = torch.randint(1, cfg.vocab_size, (1, 9))
    padded = torch.cat([torch.zeros(1, 3, dtype=torch.long), ids], dim=1)
    mask = torch.cat([torch.zeros(1, 3, dtype=torch.long), torch.ones(1, 9, dtype=torch.long)], dim=1)
    ref = model(input_ids=ids).logits
    out = model(input_ids=padded, attention_mask=mask).logits[:, 3:]
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def _windowed_attention_reference(q, k, v, window, scale):
    """Explicit masked-softmax attention in fp64: query ``i`` attends to keys ``i - window .. i`` (``window + 1`` keys).

    Args:
        q: Queries ``[batch, sequence, heads, head_dim]``.
        k: Keys ``[batch, sequence, kv_heads, head_dim]``.
        v: Values, same shape as ``k``.
        window: Number of previous keys each query sees besides its own.
        scale: Softmax scale.

    Returns:
        fp64 output ``[batch, sequence, heads, head_dim]``.
    """
    groups = q.shape[2] // k.shape[2]
    k = k.double().repeat_interleave(groups, dim=2)
    v = v.double().repeat_interleave(groups, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q.double(), k) * scale
    i = torch.arange(q.shape[1])[:, None]
    j = torch.arange(k.shape[1])[None, :]
    allowed = (j <= i) & (j >= i - window)
    probs = scores.masked_fill(~allowed, float("-inf")).softmax(-1)
    return torch.einsum("bhqk,bkhd->bqhd", probs, v)


def _sliding_window_attention_inputs(attn, seq, device="cpu", dtype=torch.float32):
    """Random q / k / v for one Dory attention layer.

    Args:
        attn: The :class:`DoryAttention` whose head counts are used.
        seq: Sequence length.
        device: Device of the tensors.
        dtype: Dtype of the tensors.

    Returns:
        ``(q, k, v)``: ``[1, seq, heads, head_dim]`` and ``[1, seq, kv_heads, head_dim]`` (twice).
    """
    g = torch.Generator().manual_seed(0)
    q = torch.randn(1, seq, attn.num_heads, attn.head_dim, generator=g)
    k = torch.randn(1, seq, attn.num_kv_heads, attn.head_dim, generator=g)
    v = torch.randn(1, seq, attn.num_kv_heads, attn.head_dim, generator=g)
    return q.to(device, dtype), k.to(device, dtype), v.to(device, dtype)


def test_dory_sliding_window_attends_to_window_plus_one_keys():
    # Training convention (Megatron-LM -> Transformer Engine window_size=(sliding_window, 0)): query q sees keys
    # q - sliding_window .. q, i.e. sliding_window + 1 keys. Pinned on a sequence three times the window.
    from nemo_automodel.components.models.dory.model import DoryAttention

    window, seq = 5, 16
    cfg = tiny_config(sliding_window=window)
    attn = DoryAttention(cfg, layer_idx=0)
    assert attn.layer_type == "sliding_attention"
    q, k, v = _sliding_window_attention_inputs(attn, seq)
    pos = torch.arange(seq)[None]

    out = attn._core_attention_sdpa(q, k, v, None, pos, pos)
    ref = _windowed_attention_reference(q, k, v, window, attn.softmax_scale)
    torch.testing.assert_close(out.double(), ref, atol=1e-5, rtol=1e-5)

    # Query `last` depends on key `last - window` and not on key `last - window - 1`.
    last = seq - 1
    for key, expect_change in ((last - window, True), (last - window - 1, False)):
        v2 = v.clone()
        v2[:, key] += 1.0
        changed = attn._core_attention_sdpa(q, k, v2, None, pos, pos)[:, last]
        assert torch.equal(changed, out[:, last]) is not expect_change, key


@requires_cuda
def test_dory_te_sliding_window_attends_to_window_plus_one_keys():
    pytest.importorskip("transformer_engine")
    from nemo_automodel.components.models.common import BackendConfig
    from nemo_automodel.components.models.dory.model import DoryAttention

    window, seq = 5, 16
    cfg = tiny_config(sliding_window=window, head_dim=64, num_attention_heads=2, num_key_value_heads=1, hidden_size=128)
    attn = DoryAttention(cfg, layer_idx=0, backend=BackendConfig(attn="te", linear="torch", rope_fusion=False))
    attn = attn.cuda().to(torch.bfloat16)
    q, k, v = _sliding_window_attention_inputs(attn, seq, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        out = attn._core_attention_te(q, k, v, False, {}).view(1, seq, attn.num_heads, attn.head_dim)
    ref = _windowed_attention_reference(q.cpu(), k.cpu(), v.cpu(), window, attn.softmax_scale)
    torch.testing.assert_close(out.double().cpu(), ref, atol=2e-2, rtol=2e-2)
    # One key fewer is clearly distinguishable at bf16 tolerance.
    narrow = _windowed_attention_reference(q.cpu(), k.cpu(), v.cpu(), window - 1, attn.softmax_scale)
    assert (out.double().cpu()[:, window:] - narrow[:, window:]).abs().max() > 0.1


def test_dory_kv_cache_generation_matches_full_recompute():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = DoryForCausalLM(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 6))
    gen = model.generate(input_ids=prompt, max_new_tokens=8, do_sample=False, pad_token_id=0, eos_token_id=None)
    seq = prompt
    for _ in range(8):
        nxt = model(input_ids=seq).logits[:, -1].argmax(-1, keepdim=True)
        seq = torch.cat([seq, nxt], dim=1)
    assert torch.equal(gen, seq)


def test_dory_generate_from_inputs_embeds_matches_input_ids():
    """Multimodal callers generate from embeddings; HF allows that only if the signature names inputs_embeds."""
    torch.manual_seed(0)
    cfg = tiny_config()
    model = DoryForCausalLM(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (2, 6))
    kw = dict(max_new_tokens=8, do_sample=False, pad_token_id=0, eos_token_id=None)
    from_ids = model.generate(input_ids=prompt, **kw)
    from_embeds = model.generate(inputs_embeds=model.get_input_embeddings()(prompt), **kw)
    assert torch.equal(from_embeds, from_ids[:, prompt.shape[1] :])  # embeds-only generation returns new tokens


def test_normalize_ngpt_weights_after_optimizer_step():
    torch.manual_seed(0)
    model = DoryForCausalLM(tiny_config())
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    for p in model.parameters():
        p.grad = torch.randn_like(p) * 0.1  # an update that moves weights off the sphere
    opt.step()
    specs = model.ngpt_weight_specs()
    assert any((w.float().norm(dim=a) - 1).abs().max() > 1e-3 for _, w, a in specs)
    normalize_ngpt_weights(specs, opt)
    for name, weight, axis in specs:
        norms = weight.float().norm(dim=axis)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=0, msg=name)


def test_dory_default_backend_is_resolved_to_the_reference_kernels():
    # Recipes read the model's kernel selection (e.g. ``backend.te_quantization``); ``None`` keeps SDPA + torch.
    backend = DoryForCausalLM(tiny_config()).backend
    assert (backend.attn, backend.linear, backend.te_fp8) == ("sdpa", "torch", None)


def test_dory_training_with_the_optimizer_hook_lowers_loss_and_keeps_weights_on_sphere():
    """Short functional check of the training contract the fine-tuning recipe follows."""
    torch.manual_seed(0)
    cfg = tiny_config()
    model = DoryForCausalLM(cfg).train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, betas=(0.9, 0.95))
    ids = torch.randint(0, cfg.vocab_size, (4, 16))
    losses = []
    for step in range(20):
        model.on_train_step_start(step)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        model.on_optimizer_step(opt)
        losses.append(loss.item())
    assert losses[-1] < 0.8 * losses[0]
    for name, weight, axis in model.ngpt_weight_specs():
        norms = weight.float().norm(dim=axis)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=0, msg=name)


def test_normalize_ngpt_weights_skips_frozen():
    model = DoryForCausalLM(tiny_config())
    emb = model.backbone.embeddings.weight
    emb.requires_grad_(False)
    with torch.no_grad():
        emb.mul_(3.0)
    normalize_ngpt_weights(model.ngpt_weight_specs())
    assert torch.allclose(emb.norm(dim=1), torch.full((emb.shape[0],), 3.0), atol=1e-4)


@requires_cuda
@pytest.mark.parametrize("dim", [64, 2560, 7168])
def test_ngpt_kernels_match_fp64_reference(dim):
    torch.manual_seed(0)
    x = torch.randn(17, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    y = ngpt_kernels.l2norm(x)
    (gx,) = torch.autograd.grad(y, x, dy)
    xr = x.detach().double().requires_grad_()
    yr = _ref_l2(xr)
    (gr,) = torch.autograd.grad(yr, xr, dy.double())
    torch.testing.assert_close(y.double(), yr, atol=8e-3, rtol=8e-3)
    torch.testing.assert_close(gx.double(), gr, atol=2e-2, rtol=2e-2)


@requires_cuda
def test_ngpt_scaled_and_slerp_kernels_match_torch_fallback():
    torch.manual_seed(0)
    q = torch.randn(3, 9, 4, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    s = (torch.rand(4, 16, device="cuda") + 0.5).to(torch.bfloat16).requires_grad_()
    y = ngpt_kernels.scaled_l2norm(q, s)
    y_cpu = ngpt_kernels.scaled_l2norm(q.detach().cpu(), s.detach().cpu())
    torch.testing.assert_close(y.cpu().float(), y_cpu.float(), atol=1e-2, rtol=1e-2)
    gq, gs = torch.autograd.grad(y.float().square().sum(), (q, s))
    qr, sr = q.detach().double().requires_grad_(), s.detach().double().requires_grad_()
    gqr, gsr = torch.autograd.grad((sr.square() * _ref_l2(qr)).square().sum(), (qr, sr))
    torch.testing.assert_close(gq.double(), gqr, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(gs.double(), gsr, atol=5e-1, rtol=5e-2)

    a = torch.randn(5, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(5, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    alpha = torch.full((64,), 0.02, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = ngpt_kernels.slerp_l2norm(a, b, alpha, 2.5)
    ga, gb, galpha = torch.autograd.grad(y.float().sum(), (a, b, alpha))
    ar, br, alr = (t.detach().double().requires_grad_() for t in (a, b, alpha))
    lr = (alr * 2.5).abs()
    ya, yb = _ref_l2(ar), _ref_l2(br)
    yr = _ref_l2(ya + lr * (yb - ya))
    gar, gbr, galr = torch.autograd.grad(yr.sum(), (ar, br, alr))
    torch.testing.assert_close(y.double(), yr, atol=8e-3, rtol=8e-3)
    torch.testing.assert_close(ga.double(), gar, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(gb.double(), gbr, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(galpha.double(), galr, atol=5e-2, rtol=5e-2)


@requires_cuda
def test_dory_thd_packing_matches_per_sequence_bshd():
    pytest.importorskip("transformer_engine")
    torch.manual_seed(0)
    cfg = tiny_config(head_dim=64, num_attention_heads=2, num_key_value_heads=1, hidden_size=128)
    backend = types.SimpleNamespace(attn="te", linear="torch")
    model = DoryForCausalLM(cfg, backend=backend).cuda().to(torch.bfloat16).eval()
    lens = [7, 12, 5]
    ids = torch.randint(0, cfg.vocab_size, (sum(lens),), device="cuda")
    cu = torch.tensor([0, 7, 19, 24], dtype=torch.int32, device="cuda")
    pos = torch.cat([torch.arange(n, device="cuda") for n in lens])
    with torch.no_grad():
        thd = model(
            inputs_embeds=model.backbone.embeddings(ids),
            position_ids=pos,
            qkv_format="thd",
            cu_seqlens=cu,
            max_seqlen=max(lens),
        ).logits[0]
        sep = torch.cat([model(input_ids=ids[None, a:b]).logits[0] for a, b in zip(cu[:-1], cu[1:])])
    torch.testing.assert_close(thd.float(), sep.float(), atol=0.15, rtol=0.05)
    assert (thd.argmax(-1) == sep.argmax(-1)).float().mean() > 0.9


def test_justnorm_cpu():
    x = torch.randn(3, 10)
    torch.testing.assert_close(justnorm(x).norm(dim=-1), torch.ones(3), atol=1e-5, rtol=0)


@requires_cuda
def test_bf16_remainder_split_roundtrip():
    from nemo_automodel.components.models.dory.ngpt import _combine_bf16_remainder, _split_into_bf16_remainder

    x = torch.randn(4096, device="cuda") * 3
    p = torch.empty(4096, device="cuda", dtype=torch.bfloat16)
    r = torch.empty(4096, device="cuda", dtype=torch.int16)
    _split_into_bf16_remainder(x.clone(), p, r)
    assert torch.equal(_combine_bf16_remainder(p, r), x)
    assert (p.float() - x).abs().max() <= x.abs().max() * 2**-8  # bf16 is a nearest rounding of the master


@requires_cuda
@pytest.mark.parametrize("steps", [3])
def test_ngpt_normalization_with_te_param_remainders_matches_fp32_masters(steps):
    te_adam = pytest.importorskip("transformer_engine.pytorch.optimizers.fused_adam")
    from nemo_automodel.components.models.dory.ngpt import _combine_bf16_remainder

    torch.manual_seed(0)
    w0 = _ref_l2(torch.randn(64, 256, device="cuda")).to(torch.bfloat16)
    pa = torch.nn.Parameter(w0.clone())  # remainders
    pb = torch.nn.Parameter(w0.clone())  # explicit fp32 masters
    kw = dict(lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0, master_weights=True)
    opt_a = te_adam.FusedAdam([pa], store_param_remainders=True, **kw)
    opt_b = te_adam.FusedAdam([pb], store_param_remainders=False, **kw)
    for _ in range(steps):
        g = torch.randn_like(pa)
        pa.grad, pb.grad = g.clone(), g.clone()
        opt_a.step()
        opt_b.step()
        normalize_ngpt_weights([("w", pa, 1)], opt_a)
        normalize_ngpt_weights([("w", pb, 1)], opt_b)
        master_a = _combine_bf16_remainder(pa.detach(), opt_a.state[pa]["master_param"])
        master_b = opt_b.state[pb]["master_param"]
        torch.testing.assert_close(master_a, master_b, atol=0, rtol=0)
        torch.testing.assert_close(master_a.norm(dim=1), torch.ones(64, device="cuda"), atol=1e-5, rtol=0)
        # the bf16 parameters agree up to TE's round-half-up vs PyTorch's round-half-even ties
        assert (pa.float() - pb.float()).abs().max() <= 2**-8


@requires_cuda
def test_ngpt_normalization_of_fp32_parameters_ignores_te_unused_master_copy():
    # TE FusedAdam keeps a master_param for fp32 parameters too, but updates the parameter itself and leaves that
    # copy at its initial value: the normalization must start from the updated parameter.
    te_adam = pytest.importorskip("transformer_engine.pytorch.optimizers.fused_adam")
    torch.manual_seed(0)
    p = torch.nn.Parameter(_ref_l2(torch.randn(64, 256, device="cuda")))
    w0 = p.detach().clone()
    opt = te_adam.FusedAdam([p], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0, master_weights=True)
    p.grad = torch.randn_like(p)
    opt.step()
    updated = p.detach().clone()
    assert (updated - w0).abs().max() > 1e-3
    normalize_ngpt_weights([("w", p, 1)], opt)
    expected = updated / (updated.square().sum(dim=1, keepdim=True).sqrt() + 1e-6)
    torch.testing.assert_close(p.detach(), expected, atol=1e-6, rtol=1e-6)


def test_dory_opts_into_full_block_activation_checkpointing():
    """Automodel's submodule AC finds no ``mlp``/``self_attn`` in a single-mixer Dory block; whole blocks are used."""
    from nemo_automodel.components.distributed.model_parallelizer import get_model_parallelizer

    model = DoryForCausalLM(tiny_config())
    assert get_model_parallelizer(model)._use_full_layer_activation_checkpointing(model)


@requires_cuda
@pytest.mark.parametrize("rows", [1, 7, 1029])
def test_scaled_swiglu_kernel_is_bit_identical_to_eager(rows):
    """Fused nGPT SwiGLU (Triton) == the eager fp32/bf16 expression, forward and all gradients."""
    import torch.nn.functional as F

    torch.manual_seed(0)
    f = 384
    gu = (torch.randn(rows, 2 * f, device="cuda") * 3).to(torch.bfloat16).requires_grad_(True)
    sg = (torch.rand(f, device="cuda") * 2).requires_grad_(True)
    su = (torch.rand(f, device="cuda") * 2).requires_grad_(True)
    dy = torch.randn(rows, f, device="cuda").to(torch.bfloat16)

    def eager(gu, sg, su):
        """Eager reference of :func:`ngpt_kernels.scaled_swiglu`.

        Args:
            gu: bf16 ``[rows, 2F]`` fused projection (gate first).
            sg: fp32 gate scale ``[F]``.
            su: fp32 up scale ``[F]``.

        Returns:
            ``[rows, F]`` in ``gu``'s dtype.
        """
        g, u = gu.chunk(2, dim=-1)
        g = (sg * g.float()).to(gu.dtype)
        u = (su * u.float()).to(gu.dtype)
        return (F.silu(g.float()) * u.float()).to(gu.dtype)

    ref = eager(gu, sg, su)
    ref.backward(dy)
    ref_grads = [t.grad.clone() for t in (gu, sg, su)]
    for t in (gu, sg, su):
        t.grad = None
    out = ngpt_kernels.scaled_swiglu(gu, sg, su)
    out.backward(dy)
    assert torch.equal(out, ref)
    for t, g in zip((gu, sg, su), ref_grads):
        assert torch.equal(t.grad, g)


@requires_cuda
def test_ngpt_kernels_frozen_scales_give_identical_input_grads():
    # With a frozen scale / alpha the backward skips the fp32 partial buffers; input grads must not change.
    torch.manual_seed(0)
    q = torch.randn(3, 9, 4, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    s = (torch.rand(4, 16, device="cuda") + 0.5).to(torch.bfloat16)
    dy = torch.randn_like(q)
    (g_trained, _) = torch.autograd.grad(ngpt_kernels.scaled_l2norm(q, s.requires_grad_()), (q, s), dy)
    (g_frozen,) = torch.autograd.grad(ngpt_kernels.scaled_l2norm(q, s.detach()), (q,), dy)
    assert torch.equal(g_trained, g_frozen)

    a = torch.randn(5, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(5, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    alpha = torch.full((64,), 0.02, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(a)
    trained = torch.autograd.grad(ngpt_kernels.slerp_l2norm(a, b, alpha.requires_grad_(), 2.5), (a, b, alpha), dy)
    frozen = torch.autograd.grad(ngpt_kernels.slerp_l2norm(a, b, alpha.detach(), 2.5), (a, b), dy)
    assert torch.equal(trained[0], frozen[0]) and torch.equal(trained[1], frozen[1])


@requires_cuda
@pytest.mark.parametrize("rows,d", [(1, 64), (37, 4096), (300, 1024)])
@pytest.mark.parametrize("train_scale", [True, False])
def test_gated_l2norm_kernel_is_bit_identical_to_unfused(rows, d, train_scale):
    from nemo_automodel.components.models.dory.model import _apply_output_gate

    torch.manual_seed(rows)
    # gate is a strided slice of a fused projection output, as in DoryAttention.
    fused = (torch.randn(2, rows, 3 * d, device="cuda") * 3).to(torch.bfloat16)
    x0 = torch.randn(2, rows, d, device="cuda", dtype=torch.bfloat16)
    s0 = (torch.rand(d, device="cuda") * 4).to(torch.bfloat16)
    dy = torch.randn(2, rows, d, device="cuda", dtype=torch.bfloat16)

    def run(fused_kernel):
        """Forward and backward (with the shared ``dy``) of the fused kernel or the unfused reference.

        Args:
            fused_kernel: Whether to use :func:`ngpt_kernels.gated_l2norm`.

        Returns:
            ``(y, dx, dfused, ds)``: bf16 output ``[2, rows, d]``, its input gradient, the gradient of the fused
            ``[2, rows, 3d]`` projection (nonzero only in the gate slice) and the scale gradient ``[d]`` (``None``
            when the scale is frozen), all computed on fresh clones of the shared inputs.
        """
        f, x, s = fused.clone().requires_grad_(), x0.clone().requires_grad_(), s0.clone().requires_grad_(train_scale)
        gate = f[..., d : 2 * d]
        if fused_kernel:
            y = ngpt_kernels.gated_l2norm(x, gate, s)
        else:
            y = justnorm(_apply_output_gate(x, (gate * s).to(gate.dtype)))
        y.backward(dy)
        return y, x.grad, f.grad, s.grad

    for a, b in zip(run(True), run(False)):
        assert (a is None) == (b is None)
        if a is not None:
            assert torch.equal(a, b)


@requires_cuda
@pytest.mark.parametrize("train_scales", [True, False])
def test_scaled_swiglu_split_matches_fused(train_scales):
    torch.manual_seed(0)
    f = 96
    gu0 = (torch.randn(5, 7, 2 * f, device="cuda") * 3).to(torch.bfloat16)
    sg0, su0 = torch.rand(f, device="cuda") + 0.5, torch.rand(f, device="cuda") + 0.5
    dy = torch.randn(5, 7, f, device="cuda", dtype=torch.bfloat16)

    gu, sg, su = (
        gu0.clone().requires_grad_(),
        sg0.clone().requires_grad_(train_scales),
        su0.clone().requires_grad_(train_scales),
    )
    y = ngpt_kernels.scaled_swiglu(gu, sg, su)
    y.backward(dy)
    g, u = gu0[..., :f].clone().requires_grad_(), gu0[..., f:].clone().requires_grad_()
    sg2, su2 = sg0.clone().requires_grad_(train_scales), su0.clone().requires_grad_(train_scales)
    y2 = ngpt_kernels.scaled_swiglu_split(g, u, sg2, su2)
    y2.backward(dy)
    assert torch.equal(y, y2)
    assert torch.equal(gu.grad, torch.cat([g.grad, u.grad], dim=-1))
    if train_scales:
        assert torch.equal(sg.grad, sg2.grad) and torch.equal(su.grad, su2.grad)


@requires_cuda
def test_fp8_activation_checkpoint_replay_matches_plain_backward():
    # Checkpoint recomputation runs outside TE's FP8 autocast; blocks must replay with the forward's recipe.
    tep = pytest.importorskip("transformer_engine.pytorch")
    available = tep.is_fp8_available()
    if not (available[0] if isinstance(available, tuple) else available):
        pytest.skip("FP8 not available on this GPU")
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, checkpoint_wrapper
    from transformer_engine.common.recipe import Float8CurrentScaling

    torch.manual_seed(0)
    cfg = tiny_config(hidden_size=128, intermediate_size=256, head_dim=32, num_attention_heads=4, num_key_value_heads=2)
    backend = types.SimpleNamespace(attn="te", linear="te")
    model = DoryForCausalLM(cfg, backend=backend).cuda().to(torch.bfloat16)
    ids = torch.randint(0, cfg.vocab_size, (2, 16), device="cuda")

    def grads(checkpointed):
        """Gradients of a squared-logit loss under FP8 autocast.

        Args:
            checkpointed: Whether every block is wrapped in non-reentrant activation checkpointing.

        Returns:
            The non-``None`` parameter gradients of a deep copy of ``model``, in parameter order.
        """
        m = copy.deepcopy(model)
        if checkpointed:
            for i, layer in enumerate(m.backbone.layers):
                m.backbone.layers[i] = checkpoint_wrapper(layer, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
        with tep.autocast(enabled=True, recipe=Float8CurrentScaling()):
            logits = m(input_ids=ids).logits
        logits.float().square().mean().backward()
        return [p.grad for p in m.parameters() if p.grad is not None]

    for a, b in zip(grads(False), grads(True), strict=True):
        assert torch.equal(a, b)


@requires_cuda
@pytest.mark.parametrize("group", [1, 2, 3])
def test_grouped_activation_checkpointing_gives_identical_gradients(group):
    torch.manual_seed(0)
    cfg = tiny_config(hidden_size=128, intermediate_size=256, head_dim=32, num_attention_heads=4, num_key_value_heads=2)
    model = DoryForCausalLM(cfg).cuda().to(torch.bfloat16).train()
    ids = torch.randint(0, cfg.vocab_size, (2, 24), device="cuda")

    def grads(k):
        """Gradients and final hidden states of a deep copy of ``model`` with checkpoint groups of ``k`` blocks.

        Args:
            k: ``checkpoint_group_size`` (0 disables grouped checkpointing).

        Returns:
            ``(grads, hidden)``: the parameter gradients in parameter order (``None`` for unused parameters) and the
            final hidden states ``[2, 24, hidden]``.
        """
        m = copy.deepcopy(model)
        m.backbone.checkpoint_group_size = k
        # Training with fused CE asks for hidden states (uses only the last one): grouping must stay active.
        out = m(input_ids=ids, output_hidden_states=True)
        (out.logits.float().square().mean() + out.hidden_states[-1].float().sum()).backward()
        return [p.grad for p in m.parameters()], out.hidden_states[-1]

    (ga, ha), (gb, hb) = grads(0), grads(group)
    assert torch.equal(ha, hb)
    for a, b in zip(ga, gb, strict=True):
        assert (a is None and b is None) or torch.equal(a, b)


@requires_cuda
def test_grouped_activation_checkpointing_is_active_with_hidden_states():
    cfg = tiny_config(hidden_size=128, intermediate_size=256, head_dim=32, num_attention_heads=4, num_key_value_heads=2)
    model = DoryForCausalLM(cfg).cuda().to(torch.bfloat16).train()
    model.backbone.checkpoint_group_size = 2
    calls = []
    import torch.utils.checkpoint as cp

    original = cp.checkpoint
    cp.checkpoint = lambda *a, **k: calls.append(1) or original(*a, **k)
    try:
        model(input_ids=torch.randint(0, cfg.vocab_size, (1, 8), device="cuda"), output_hidden_states=True)
    finally:
        cp.checkpoint = original
    assert calls  # checkpointing ran even though hidden states were requested


@requires_cuda
def test_checkpoint_free_layers_skips_last_groups_with_identical_gradients():
    import torch.utils.checkpoint as cp

    torch.manual_seed(0)
    cfg = tiny_config(hidden_size=128, intermediate_size=256, head_dim=32, num_attention_heads=4, num_key_value_heads=2)
    model = DoryForCausalLM(cfg).cuda().to(torch.bfloat16).train()
    ids = torch.randint(0, cfg.vocab_size, (2, 24), device="cuda")
    n = len(model.backbone.layers)

    def grads(free):
        """Gradients of a deep copy of ``model`` with groups of 2 blocks and ``free`` never-checkpointed blocks.

        Args:
            free: ``checkpoint_free_layers``.

        Returns:
            ``(grads, calls)``: the parameter gradients in parameter order and the number of checkpoint calls.
        """
        m = copy.deepcopy(model)
        m.backbone.checkpoint_group_size = 2
        m.backbone.checkpoint_free_layers = free
        calls, original = [], cp.checkpoint
        cp.checkpoint = lambda *a, **k: calls.append(1) or original(*a, **k)
        try:
            out = m(input_ids=ids, output_hidden_states=True)
        finally:
            cp.checkpoint = original
        out.logits.float().square().mean().backward()
        return [p.grad for p in m.parameters()], len(calls)

    (ga, ca), (gb, cb), (_, cc) = grads(0), grads(4), grads(n)
    assert ca > cb > cc == 0
    for a, b in zip(ga, gb, strict=True):
        assert (a is None and b is None) or torch.equal(a, b)


@requires_cuda
def test_fsdp_root_layers_skip_per_block_fsdp_units_with_identical_numerics(tmp_path):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard

    dist.init_process_group("nccl", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
    try:
        torch.manual_seed(0)
        mesh = init_device_mesh("cuda", (1,), mesh_dim_names=("dp",))
        cfg = tiny_config(
            hidden_size=128, intermediate_size=256, head_dim=32, num_attention_heads=4, num_key_value_heads=2
        )
        base = DoryForCausalLM(cfg).cuda().train()
        ids = torch.randint(0, cfg.vocab_size, (2, 24), device="cuda")
        n = len(base.backbone.layers)
        # Automodel's training policy (no input casting: the fp32 RoPE angle tables reach every block unchanged).
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False)
        parallelizer = DoryForCausalLM.parallelizer

        def run(root_layers):
            """FSDP2-shard a deep copy of ``base`` with ``root_layers`` in the root unit, then run forward and backward.

            Args:
                root_layers: Block indices kept in the root FSDP unit.

            Returns:
                ``(units, logits, grads)``: indices of the blocks that are their own FSDP units, the detached bf16
                logits ``[2, 24, vocab]`` and the full (unsharded) gradients keyed by parameter name.
            """
            m = copy.deepcopy(base)
            m.fsdp_root_layers = list(root_layers)
            parallelizer._apply_fsdp_sharding(m, mesh, mp)
            m = fully_shard(m, mesh=mesh, mp_policy=mp, reshard_after_forward=False)
            for layer in m.backbone.layers[n // 2 :]:
                layer.requires_grad_(False)
            logits = m(input_ids=ids).logits
            logits.float().square().mean().backward()
            units = [i for i, layer in enumerate(m.backbone.layers) if isinstance(layer, FSDPModule)]
            grads = {k: p.grad.full_tensor() for k, p in m.named_parameters() if p.grad is not None}
            return units, logits.detach(), grads

        units_a, logits_a, grads_a = run(())
        units_b, logits_b, grads_b = run(range(n // 2, n))
        assert units_a == list(range(n)) and units_b == list(range(n // 2))
        assert torch.equal(logits_a, logits_b)
        assert grads_a.keys() == grads_b.keys()
        assert all(torch.equal(grads_a[k], grads_b[k]) for k in grads_a)
    finally:
        dist.destroy_process_group()


@requires_cuda
@pytest.mark.parametrize("enable_compile", [False, True])
def test_sharded_activation_checkpointing_wraps_whole_blocks_with_identical_gradients(tmp_path, enable_compile):
    """The sharded FSDP2 path checkpoints whole Dory blocks, also when per-layer compilation is requested."""
    import torch.distributed as dist
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy

    dist.init_process_group("nccl", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
    try:
        torch.manual_seed(0)
        mesh = init_device_mesh("cuda", (1, 1, 1), mesh_dim_names=("dp_replicate", "dp_shard_cp", "tp"))
        cfg = tiny_config()
        base = DoryForCausalLM(cfg).cuda().train()
        ids = torch.randint(0, cfg.vocab_size, (2, 16), device="cuda")
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False)

        def run(activation_checkpointing):
            """Parallelize a deep copy of ``base`` and run forward and backward.

            Args:
                activation_checkpointing: Whether the parallelizer applies activation checkpointing.

            Returns:
                ``(wrapped, grads)``: the number of checkpoint-wrapped blocks and the full (unsharded) gradients keyed
                by parameter name without the checkpoint-wrapper prefix.
            """
            m = DoryForCausalLM.parallelizer._apply(
                copy.deepcopy(base),
                mesh,
                mp,
                activation_checkpointing=activation_checkpointing,
                enable_compile=enable_compile,
            )
            m(input_ids=ids).logits.float().square().mean().backward()
            wrapped = sum(isinstance(layer, CheckpointWrapper) for layer in m.backbone.layers)
            grads = {
                k.replace("._checkpoint_wrapped_module", ""): p.grad.full_tensor()
                for k, p in m.named_parameters()
                if p.grad is not None
            }
            return wrapped, grads

        wrapped, grads = run(True)
        _, reference = run(False)
        assert wrapped == len(base.backbone.layers)
        assert grads.keys() == reference.keys()
        assert all(torch.equal(grads[k], reference[k]) for k in grads)
    finally:
        dist.destroy_process_group()


def _ngpt_compile_cases():
    """Test cases for the ``torch.compile`` path of every public nGPT kernel.

    Returns:
        Mapping from kernel name to ``(fn, make_inputs)``: ``fn`` calls the kernel (multiplying the activations by 1
        so they are non-leaf graph values) and ``make_inputs(n)`` returns fresh CUDA leaf tensors that require grad,
        with ``n`` rows (bf16 activations; fp32 scales, bf16 for ``gated_l2norm``).
    """
    from nemo_automodel.components.models.dory import ngpt_kernels as K

    bf = torch.bfloat16

    def t(*shape, dtype=bf, scale=False):
        """Random CUDA leaf tensor that requires grad.

        Args:
            *shape: Tensor shape.
            dtype: Dtype of normal samples.
            scale: Draw fp32 uniform ``[0, 1)`` samples (scales) instead of normal ones in ``dtype``.

        Returns:
            The tensor.
        """
        x = torch.rand(*shape, device="cuda") if scale else torch.randn(*shape, device="cuda", dtype=dtype)
        return x.requires_grad_()

    return {
        "l2norm": (lambda x: K.l2norm(x * 1.0), lambda n: [t(n, 4, 64)]),
        "scaled_l2norm": (lambda x, s: K.scaled_l2norm(x * 1.0, s), lambda n: [t(n, 4, 64), t(4, 64, scale=True)]),
        "gated_l2norm": (
            lambda x, g, s: K.gated_l2norm(x * 1.0, g * 1.0, s),
            lambda n: [t(n, 256), t(n, 256), t(256, scale=True).detach().to(bf).requires_grad_()],
        ),
        "slerp_l2norm": (
            lambda a, b, al: K.slerp_l2norm(a * 1.0, b * 1.0, al, 0.05),
            lambda n: [t(n, 128), t(n, 128), t(128, scale=True)],
        ),
        "scaled_swiglu": (
            lambda gu, sg, su: K.scaled_swiglu(gu * 1.0, sg, su),
            lambda n: [t(n, 256), t(128, scale=True), t(128, scale=True)],
        ),
        "scaled_swiglu_split": (
            lambda g, u, sg, su: K.scaled_swiglu_split(g * 1.0, u * 1.0, sg, su),
            lambda n: [t(n, 128), t(n, 128), t(128, scale=True), t(128, scale=True)],
        ),
    }


@requires_cuda
@pytest.mark.parametrize(
    "name", ["l2norm", "scaled_l2norm", "gated_l2norm", "slerp_l2norm", "scaled_swiglu", "scaled_swiglu_split"]
)
def test_ngpt_kernels_under_torch_compile_match_eager_bitwise(name):
    torch.manual_seed(0)
    fn, make = _ngpt_compile_cases()[name]
    compiled = torch.compile(fn, dynamic=True, fullgraph=True)  # custom ops: no graph break, dynamic row count
    for n in (37, 300):
        args = make(n)
        eager_args = [a.detach().clone().requires_grad_() for a in args]
        compiled_args = [a.detach().clone().requires_grad_() for a in args]
        y_eager, y_compiled = fn(*eager_args), compiled(*compiled_args)
        assert torch.equal(y_eager, y_compiled)
        w = torch.randn_like(y_eager, dtype=torch.float32)
        (y_eager.float() * w).sum().backward()
        (y_compiled.float() * w).sum().backward()
        for a, b in zip(eager_args, compiled_args):
            assert torch.equal(a.grad, b.grad)


@requires_cuda
def test_ngpt_kernels_handle_offsets_beyond_int32():
    # 163840 tokens x [gate; up] (2 x 7168) -> row offsets ~2.35e9 > 2^31 (an int32 overflow crashed training).
    if torch.cuda.get_device_properties(0).total_memory < 40 * 2**30:
        pytest.skip("needs a large GPU")
    torch.manual_seed(0)
    rows, f = 163840, 7168
    gu = torch.randn(rows, 2 * f, device="cuda", dtype=torch.bfloat16)
    sg = torch.rand(f, device="cuda") + 0.5
    su = torch.rand(f, device="cuda") + 0.5
    out = ngpt_kernels.scaled_swiglu(gu, sg, su)
    tail = slice(rows - 64, rows)  # the rows past the int32 boundary
    g, u = gu[tail].chunk(2, dim=-1)
    ref = (torch.nn.functional.silu((sg * g.float()).to(gu.dtype).float()) * (su * u.float()).to(gu.dtype).float()).to(
        gu.dtype
    )
    assert torch.equal(out[tail], ref)


@pytest.mark.parametrize("num_loops,depth", [(3, 1), (3, 2), (1, 1), (2, 5)])
def test_truncation_depth_backpropagates_through_last_loops_only(num_loops, depth):
    # Loops before ``num_loops - depth`` run under no_grad; the input-block output
    # still receives gradient through the residual input transform of every loop with grad.
    torch.manual_seed(0)
    cfg = tiny_config()
    model = DoryForCausalLM(cfg).train()
    ids = torch.randint(0, cfg.vocab_size, (2, 9))

    def reference_grads():
        """Hand-rolled truncated backpropagation: loops before ``num_loops - depth`` run under ``no_grad``.

        Returns:
            ``(logits, grads)``: the logits ``[2, 9, vocab]`` of a deep copy of ``model`` and its gradients keyed by
            parameter name (``None`` for parameters without one).
        """
        m = copy.deepcopy(model)
        bb = m.backbone
        positions = torch.arange(ids.shape[1])[None].expand_as(ids)
        rope = bb.rotary_emb(positions)
        kw = dict(attention_mask=None, past_key_values=None, positions=positions, fp8_recipe=None)
        n_in, n_rec = cfg.n_input_layers, cfg.n_recurrent_layers
        input_h = bb._run_segment(list(bb.layers[:n_in]), bb.embeddings(ids), rope, 0, None, **kw)
        state = input_h
        for i in range(num_loops):
            with torch.set_grad_enabled(i >= num_loops - depth):
                h = bb._run_segment(
                    list(bb.layers[n_in : n_in + n_rec]), justnorm(state + input_h), rope, 0, None, **kw
                )
                state = justnorm(h)
        h = bb._run_segment(list(bb.layers[n_in + n_rec :]), state, rope, 0, None, **kw)
        logits = m.lm_head(h)
        logits.float().square().mean().backward()
        return logits, {n: p.grad for n, p in m.named_parameters()}

    def grads(truncation):
        """Logits and gradients of a deep copy of ``model`` with the given ``truncation_depth``.

        Args:
            truncation: ``truncation_depth`` (``None`` backpropagates through every loop).

        Returns:
            ``(logits, grads)``: the logits ``[2, 9, vocab]`` and the gradients keyed by parameter name.
        """
        m = copy.deepcopy(model)
        m.backbone.truncation_depth = truncation
        out = m(input_ids=ids, num_loops=num_loops)
        out.logits.float().square().mean().backward()
        return out.logits, {n: p.grad for n, p in m.named_parameters()}

    ref_logits, ref = reference_grads()
    logits, got = grads(depth)
    full_logits, full = grads(None)
    torch.testing.assert_close(logits, ref_logits)
    torch.testing.assert_close(logits, full_logits)  # truncation never changes the forward
    for name, g in got.items():
        torch.testing.assert_close(g, ref[name], msg=name)
    assert got["backbone.embeddings.weight"] is not None
    if depth < num_loops:
        assert any(not torch.allclose(got[n], full[n]) for n in got if got[n] is not None)
    else:
        for name, g in got.items():
            torch.testing.assert_close(g, full[name], msg=name)
    model.eval()
    model.backbone.truncation_depth = depth
    with torch.enable_grad():
        out = model(input_ids=ids, num_loops=num_loops)
    out.logits.float().sum().backward()  # eval mode ignores truncation (full graph)


def test_truncated_loops_record_no_hidden_states():
    # Training asks for hidden states (fused CE uses the last); no-grad loops must not keep one output per block.
    torch.manual_seed(0)
    cfg = tiny_config()
    model = DoryForCausalLM(cfg, truncation_depth=1).train()
    ids = torch.randint(0, cfg.vocab_size, (1, 7))
    out = model(input_ids=ids, num_loops=3, output_hidden_states=True)
    assert len(out.hidden_states) == cfg.n_input_layers + cfg.n_recurrent_layers + cfg.n_output_layers + 1
    torch.testing.assert_close(
        out.hidden_states[-1], model.eval()(input_ids=ids, num_loops=3, output_hidden_states=True).hidden_states[-1]
    )


# Draws of the original trainer-side implementation, steps 0..23: (sampler, max_loops, fraction, dp_size, dp_rank).
_LOOP_SCHEDULE_REFERENCE = {
    ("hash", 4, 0.1, 8, 0): [1, 4, 4, 4, 3, 4, 1, 3, 1, 2, 4, 2, 4, 4, 3, 3, 1, 2, 2, 1, 3, 1, 3, 1],
    ("hash", 4, 0.1, 8, 3): [4, 4, 4, 1, 3, 4, 1, 3, 4, 2, 4, 1, 4, 4, 3, 3, 4, 2, 2, 1, 3, 1, 3, 1],
    ("hash", 4, 0.1, 1, 0): [4, 4, 4, 4, 3, 4, 1, 3, 4, 2, 4, 2, 4, 4, 3, 3, 4, 2, 2, 1, 3, 1, 3, 1],
    ("hash", 4, 0.0, 8, 2): [4, 4, 4, 4, 3, 4, 1, 3, 4, 2, 4, 2, 4, 4, 3, 3, 4, 2, 2, 1, 3, 1, 3, 1],
    ("torch", 4, 0.1, 8, 0): [1, 4, 4, 4, 1, 4, 4, 2, 1, 4, 1, 4, 3, 3, 3, 4, 1, 1, 3, 3, 1, 1, 2, 1],
    ("torch", 4, 0.25, 8, 5): [4, 4, 1, 4, 1, 4, 1, 2, 4, 4, 1, 4, 3, 3, 1, 4, 2, 1, 1, 3, 1, 1, 1, 1],
    ("torch", 3, 0.0, 1, 0): [1, 2, 3, 2, 1, 1, 1, 2, 3, 3, 3, 3, 2, 3, 3, 1, 1, 2, 3, 1, 1, 1, 1, 3],
    ("hash", 2, 0.5, 4, 1): [1, 1, 2, 2, 1, 1, 1, 2, 1, 1, 2, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 2, 1],
}


@pytest.mark.parametrize("case", sorted(_LOOP_SCHEDULE_REFERENCE))
def test_loop_schedule_reproduces_reference_draws(case):
    sampler, max_loops, fraction, dp_size, dp_rank = case
    schedule = LoopSchedule(max_loops=max_loops, one_loop_rank_fraction=fraction, sampler=sampler)
    assert [schedule(step, dp_rank, dp_size) for step in range(24)] == _LOOP_SCHEDULE_REFERENCE[case]


def test_loop_schedule_single_loop_ranks_rotate():
    schedule = LoopSchedule(max_loops=4, one_loop_rank_fraction=0.25, sampler="hash")
    for step in range(16):
        ks = [schedule(step, rank, 8) for rank in range(8)]
        one = [rank for rank, k in enumerate(ks) if k == 1]
        assert {(step + i) % 8 for i in range(2)} <= set(one)  # the rotating group of round(0.25 * 8) = 2 ranks
        assert len({k for rank, k in enumerate(ks) if rank not in one}) <= 1  # everyone else shares the draw


def test_loop_schedule_validation():
    with pytest.raises(TypeError, match="max_loop"):
        LoopSchedule(max_loop=4)
    with pytest.raises(ValueError, match="sampler"):
        LoopSchedule(sampler="numpy")
    with pytest.raises(ValueError, match="max_loops"):
        LoopSchedule(max_loops=0)
    with pytest.raises(ValueError, match="one_loop_rank_fraction"):
        LoopSchedule(one_loop_rank_fraction=1.5)


def test_loop_schedule_is_built_from_a_yaml_target():
    from nemo_automodel.components.config.loader import ConfigNode

    node = ConfigNode(
        {
            "_target_": "nemo_automodel.components.models.dory.DoryForCausalLM",
            "loop_schedule": {
                "_target_": "nemo_automodel.components.models.dory.LoopSchedule",
                "max_loops": 3,
                "sampler": "hash",
            },
            "fsdp_root_layers": "2-5",
        }
    )
    model = node.instantiate(config=tiny_config())
    assert isinstance(model, DoryForCausalLM)
    assert model.loop_schedule == LoopSchedule(max_loops=3, one_loop_rank_fraction=0.0, sampler="hash", seed=1234)


def test_training_option_validation():
    with pytest.raises(ValueError, match="truncation_depth"):
        DoryForCausalLM(tiny_config(), truncation_depth=0)
    with pytest.raises(ValueError, match="checkpoint_group_size"):
        DoryForCausalLM(tiny_config(), checkpoint_group_size=-1)


def test_fsdp_root_layers_parsing():
    assert DoryForCausalLM(tiny_config(), fsdp_root_layers="2-5").fsdp_root_layers == [2, 3, 4, 5]
    assert DoryForCausalLM(tiny_config(), fsdp_root_layers="0,2-3").fsdp_root_layers == [0, 2, 3]
    assert DoryForCausalLM(tiny_config(), fsdp_root_layers=[5, 2, 2]).fsdp_root_layers == [2, 5]
    assert DoryForCausalLM(tiny_config()).fsdp_root_layers == []


def test_training_options_stay_out_of_the_saved_config(tmp_path):
    model = DoryForCausalLM(
        tiny_config(n_recurrent_loops=3),
        loop_schedule=LoopSchedule(max_loops=4),
        truncation_depth=1,
        checkpoint_group_size=2,
        fsdp_root_layers="2-5",
    )
    model.config.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["n_recurrent_loops"] == 3
    assert not {"loop_schedule", "truncation_depth", "checkpoint_group_size", "fsdp_root_layers"} & set(saved)


class _FakeGroup:
    """Process-group stand-in exposing only ``rank()`` and ``size()``."""

    def __init__(self, rank, size):
        """Record the rank and the group size.

        Args:
            rank: Value of :meth:`rank`.
            size: Value of :meth:`size`.
        """
        self._rank, self._size = rank, size

    def rank(self):
        """Return the recorded rank.

        Returns:
            The rank.
        """
        return self._rank

    def size(self):
        """Return the recorded group size.

        Returns:
            The group size.
        """
        return self._size


def test_on_train_step_start_sets_the_loop_count_used_by_training_forwards():
    torch.manual_seed(0)
    model = DoryForCausalLM(tiny_config(), loop_schedule=LoopSchedule(max_loops=4, sampler="hash")).train()
    ids = torch.randint(0, 128, (1, 6))
    assert model.on_train_step_start(0, None) == {"num_loops": 4.0}  # hash draw at step 0
    assert model.on_train_step_start(6, None) == {"num_loops": 1.0}
    seen = []
    handle = model.backbone.layers[2].register_forward_hook(lambda *_: seen.append(1))  # first recurrent block
    try:
        model(input_ids=ids)
        assert len(seen) == 1  # the drawn single loop
        seen.clear()
        model(input_ids=ids, num_loops=3)
        assert len(seen) == 3  # an explicit num_loops wins
        seen.clear()
        model.eval()(input_ids=ids)
        assert len(seen) == 2  # eval forwards use config.n_recurrent_loops
    finally:
        handle.remove()


def test_on_train_step_start_without_schedule_is_a_no_op():
    model = DoryForCausalLM(tiny_config()).train()
    assert model.on_train_step_start(3, None) is None
    assert model._train_num_loops is None


@pytest.mark.parametrize("loop_schedule", [None, LoopSchedule(max_loops=2)])
def test_checkpoint_group_size_rejects_trainer_activation_checkpointing(loop_schedule):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

    model = DoryForCausalLM(tiny_config(), loop_schedule=loop_schedule, checkpoint_group_size=2).train()
    model.on_train_step_start(0, None)  # no per-block checkpointing: accepted
    model.backbone.layers[0] = checkpoint_wrapper(model.backbone.layers[0])
    with pytest.raises(ValueError, match="checkpoint_group_size replaces per-block activation checkpointing"):
        model.on_train_step_start(0, None)


def test_packed_input_without_te_attention_raises_before_the_forward():
    model = DoryForCausalLM(tiny_config())
    assert model.backend.attn == "sdpa"
    ids = torch.randint(0, 128, (1, 8))
    with pytest.raises(ValueError, match="Packed \\(THD\\) sequences need backend.attn='te'"):
        model(
            input_ids=ids,
            position_ids=torch.arange(8)[None],
            qkv_format="thd",
            cu_seqlens=torch.tensor([0, 3, 8], dtype=torch.int32),
        )


def test_on_train_step_start_requires_root_owned_recurrent_block_with_data_parallel():
    model = DoryForCausalLM(tiny_config(), loop_schedule=LoopSchedule(max_loops=4, one_loop_rank_fraction=0.5))
    with pytest.raises(ValueError, match="fsdp_root_layers to cover 2-5"):
        model.on_train_step_start(0, _FakeGroup(0, 2))
    model.fsdp_root_layers = [2, 3, 4, 5]
    assert model.on_train_step_start(0, _FakeGroup(1, 2)) is not None


def test_on_optimizer_step_renormalizes_ngpt_weights():
    torch.manual_seed(0)
    model = DoryForCausalLM(tiny_config())
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    opt.step()
    specs = model.ngpt_weight_specs()
    assert any(not torch.allclose(w.norm(dim=axis), torch.ones(1), atol=1e-3) for _, w, axis in specs)
    model.on_optimizer_step(opt)
    for name, w, axis in specs:
        torch.testing.assert_close(w.norm(dim=axis), torch.ones_like(w.norm(dim=axis)), atol=1e-5, rtol=0, msg=name)


def test_dory_is_registered_with_its_own_config():
    from nemo_automodel._transformers.registry import (
        _CUSTOM_CONFIG_OVERRIDES_BUILTIN,
        MODEL_ARCH_MAPPING,
        resolve_custom_config_cls,
    )

    module_path, cls_name, *_ = MODEL_ARCH_MAPPING["DoryForCausalLM"]
    assert getattr(importlib.import_module(module_path), cls_name) is DoryForCausalLM
    # Wins over Transformers' built-in "dory" config (5.24+), which counts decoder layers instead of blocks.
    assert "dory" in _CUSTOM_CONFIG_OVERRIDES_BUILTIN
    assert resolve_custom_config_cls("dory") is DoryConfig


def test_released_config_json_resolves_to_block_layout(tmp_path):
    from transformers import AutoConfig

    from nemo_automodel._transformers.registry import _register_custom_configs

    released = {
        "architectures": ["DoryForCausalLM"],
        "model_type": "dory",
        "num_hidden_layers": 8,
        "n_input_layers": 2,
        "n_recurrent_layers": 4,
        "n_output_layers": 2,
        "layer_types": ["sliding_attention", "mlp", "full_attention", "mlp"] * 2,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 128,
        "recurrent_kv_cache_mode": "per_loop",
    }
    (tmp_path / "config.json").write_text(json.dumps(released))
    _register_custom_configs()
    cfg = AutoConfig.from_pretrained(tmp_path)
    assert isinstance(cfg, DoryConfig)
    assert (cfg.num_hidden_layers, cfg.n_input_layers, cfg.n_recurrent_layers) == (8, 2, 4)
    assert cfg.recurrent_kv_cache_mode == "per_loop"
    # from_pretrained keywords are set on the config after construction, so only the field type can reject them.
    with pytest.raises(StrictDataclassFieldValidationError, match="recurrent_kv_cache_mode") as err:
        AutoConfig.from_pretrained(tmp_path, recurrent_kv_cache_mode="last_loop")
    assert isinstance(err.value.__cause__, TypeError)
    released["recurrent_kv_cache_mode"] = "last_loop"
    (tmp_path / "config.json").write_text(json.dumps(released))
    with pytest.raises(StrictDataclassFieldValidationError, match="recurrent_kv_cache_mode") as err:
        AutoConfig.from_pretrained(tmp_path)
    assert isinstance(err.value.__cause__, TypeError)


@requires_cuda  # NeMoAutoModelForCausalLM.from_config queries the current CUDA device
def test_automodel_forwards_training_options_to_the_constructor():
    from nemo_automodel import NeMoAutoModelForCausalLM

    model = NeMoAutoModelForCausalLM.from_config(
        tiny_config(architectures=["DoryForCausalLM"]),
        loop_schedule=LoopSchedule(max_loops=3),
        truncation_depth=1,
        checkpoint_group_size=2,
        fsdp_root_layers="2-5",
    )
    assert isinstance(model, DoryForCausalLM)
    assert model.loop_schedule == LoopSchedule(max_loops=3)
    assert model.backbone.truncation_depth == 1
    assert model.backbone.checkpoint_group_size == 2
    assert model.fsdp_root_layers == [2, 3, 4, 5]


def test_logits_dtype_returns_fp32_scaled_logits():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = DoryForCausalLM(cfg).to(torch.bfloat16).eval()
    fp32 = DoryForCausalLM(cfg, logits_dtype=torch.float32).to(torch.bfloat16).eval()
    fp32.load_state_dict(model.state_dict())
    ids = torch.randint(0, cfg.vocab_size, (2, 7))
    with torch.no_grad():
        ref, got = model(input_ids=ids).logits, fp32(input_ids=ids).logits
    assert ref.dtype == torch.bfloat16 and got.dtype == torch.float32
    torch.testing.assert_close(got, ref.float(), atol=0.1, rtol=0.02)


def test_lm_head_logits_weight_reproduces_the_scaled_logits():
    # Fused linear cross-entropy consumes logits_weight() instead of running the head.
    torch.manual_seed(0)
    model = DoryForCausalLM(tiny_config())
    with torch.no_grad():
        model.lm_head.logit_scale.uniform_(0.01, 0.03)
    hidden = torch.randn(3, model.config.hidden_size)
    torch.testing.assert_close(hidden @ model.lm_head.logits_weight().T, model.lm_head(hidden))


@pytest.mark.parametrize("new_vocab", [132, 120])
def test_resize_token_embeddings_keeps_the_scaled_dory_head(new_vocab):
    from nemo_automodel.components.models.dory.model import DoryLMHead

    torch.manual_seed(0)
    cfg = tiny_config()
    model = DoryForCausalLM(cfg)
    old_vocab = cfg.vocab_size  # the resize updates the (shared) config
    with torch.no_grad():
        model.lm_head.logit_scale.mul_(torch.linspace(1.0, 3.0, old_vocab))  # learned, non-uniform scales
    old_scale = model.lm_head.logit_scale.detach().clone()
    ids = torch.randint(0, min(old_vocab, new_vocab), (2, 9))
    before = model.eval()(input_ids=ids).logits
    model.resize_token_embeddings(new_vocab)

    head = model.get_output_embeddings()
    assert isinstance(head, DoryLMHead) and head.out_features == new_vocab and model.config.vocab_size == new_vocab
    keep = min(old_vocab, new_vocab)
    torch.testing.assert_close(head.logit_scale[:keep], old_scale[:keep], atol=0, rtol=0)
    if new_vocab > old_vocab:
        torch.testing.assert_close(head.logit_scale[keep:], old_scale.mean().expand(new_vocab - keep))
    after = model(input_ids=ids).logits
    torch.testing.assert_close(after[..., :keep], before[..., :keep], atol=0, rtol=0)  # old tokens unchanged
    # Every canonical weight, including the resized embedding and head rows, lies on the unit sphere (up to the
    # normalization epsilon, relatively larger for the small new rows).
    names = [name for name, _, _ in model.ngpt_weight_specs()]
    assert "lm_head.weight" in names and "backbone.embeddings.weight" in names
    for name, weight, axis in model.ngpt_weight_specs():
        norms = weight.float().norm(dim=axis)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-4, rtol=0, msg=name)
    # The post-step normalization still covers the head, and the state round-trips into a fresh model.
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    for p in model.parameters():
        p.grad = torch.randn_like(p) * 0.1
    opt.step()
    model.on_optimizer_step(opt)
    norms = head.weight.float().norm(dim=1)
    torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=0)
    reloaded = DoryForCausalLM(tiny_config(vocab_size=new_vocab))
    reloaded.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(reloaded.eval()(input_ids=ids).logits, model(input_ids=ids).logits)


def test_lora_adapters_on_dory_projections_change_logits_and_receive_gradients():
    """Adapted projections run their own forward: the fused [q;g;k;v] / [gate;up] GEMMs apply to plain linears only."""
    from nemo_automodel.components._peft.lora import apply_lora_to_linear_modules
    from nemo_automodel.shared.peft_config import PeftConfig

    torch.manual_seed(0)
    cfg = tiny_config()
    model = DoryForCausalLM(cfg).train()
    ids = torch.randint(0, cfg.vocab_size, (2, 9))
    base = model(input_ids=ids).logits.detach()
    targets = ["q_proj", "k_proj", "v_proj", "g_proj", "gate_proj", "up_proj"]
    config = PeftConfig(target_modules=[f"*.{t}" for t in targets], dim=4, alpha=8)
    patched = apply_lora_to_linear_modules(model, config)
    assert patched == len(targets) * len(model.backbone.layers) // 2
    adapters = {n: p for n, p in model.named_parameters() if "lora_" in n}
    with torch.no_grad():
        for name, p in adapters.items():
            if "lora_B" in name:
                p.normal_(0.0, 0.05)
    logits = model(input_ids=ids).logits
    assert (logits - base).abs().max() > 1e-3
    logits.float().square().mean().backward()
    missing = [n for n, p in adapters.items() if p.grad is None or not p.grad.abs().sum() > 0]
    assert not missing, missing


def test_only_plain_bias_free_torch_linears_share_one_gemm():
    from nemo_automodel.components.models.dory.model import _fusable

    class Adapted(torch.nn.Linear):
        """``nn.Linear`` subclass standing in for an adapter that overrides ``forward``."""

    plain = torch.nn.Linear(4, 4, bias=False)
    assert _fusable(plain, torch.nn.Linear(4, 2, bias=False))
    assert not _fusable(plain, torch.nn.Linear(4, 2, bias=True))
    assert not _fusable(plain, Adapted(4, 2, bias=False))
    hooked = torch.nn.Linear(4, 2, bias=False)
    hooked.register_forward_hook(lambda *_: None)
    assert not _fusable(plain, hooked)
    assert _fusable(plain, hooked, tensor_parallel=True)  # Dory's own TP hooks are reproduced by the fused path


@requires_cuda
def test_transformer_engine_linears_run_per_module():
    te = pytest.importorskip("transformer_engine.pytorch")
    from nemo_automodel.components.models.dory.model import _fusable

    assert not _fusable(te.Linear(64, 64, bias=False), te.Linear(64, 64, bias=False))


@pytest.mark.parametrize("projection", ["q_proj", "up_proj"])
def test_projection_backward_hooks_run_and_match_module_dispatch(projection):
    """A projection with a module backward hook leaves the fused GEMM: the hook runs once and its gradient
    transformation reaches the inputs and parameters exactly as with ordinary module dispatch."""
    torch.manual_seed(0)
    cfg = tiny_config()
    plain = DoryForCausalLM(cfg).train()
    ids = torch.randint(0, cfg.vocab_size, (2, 9))
    block = 0 if projection == "q_proj" else 1  # input block: runs once per forward (attention, then MLP)

    def run(model, *, backward_hook, force_module_dispatch):
        """Forward and backward of a squared-logit loss with optional hooks on the tested projection.

        Args:
            model: The model; its gradients are reset first and the hooks are removed afterwards.
            backward_hook: Register a full backward hook that doubles the projection's input gradient.
            force_module_dispatch: Register no-op forward hooks that disable the fused projection GEMM.

        Returns:
            ``(loss, grads, calls)``: the detached fp32 scalar loss, cloned gradients keyed by parameter name and the
            number of backward-hook calls.
        """
        model.zero_grad(set_to_none=True)
        mixer = model.backbone.layers[block].mixer
        calls = []
        handles = []
        if backward_hook:

            def double_grad_input(module, grad_input, grad_output):
                """Full backward hook that doubles the projection's input gradient.

                Args:
                    module: The hooked projection.
                    grad_input: Gradients of the module inputs (``[2, 9, hidden]`` or ``None``).
                    grad_output: Gradients of the module outputs (unused).

                Returns:
                    ``grad_input`` with every tensor doubled (new tensors).
                """
                calls.append(1)
                return tuple(None if g is None else 2 * g for g in grad_input)

            handles.append(getattr(mixer, projection).register_full_backward_hook(double_grad_input))
        if force_module_dispatch:  # any forward hook disables the fused path: the reference module dispatch
            for name in ("q_proj", "g_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
                if hasattr(mixer, name):
                    handles.append(getattr(mixer, name).register_forward_hook(lambda *_: None))
        loss = model(input_ids=ids).logits.float().square().mean()
        loss.backward()
        for h in handles:
            h.remove()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        return loss.detach(), grads, len(calls)

    fused_loss, fused_grads, _ = run(plain, backward_hook=False, force_module_dispatch=False)
    module_loss, module_grads, _ = run(plain, backward_hook=False, force_module_dispatch=True)
    torch.testing.assert_close(fused_loss, module_loss)  # plain-path parity of the fused GEMM
    for name, grad in fused_grads.items():
        torch.testing.assert_close(grad, module_grads[name], msg=name)

    hooked_loss, hooked_grads, hooked_calls = run(plain, backward_hook=True, force_module_dispatch=False)
    ref_loss, ref_grads, ref_calls = run(plain, backward_hook=True, force_module_dispatch=True)
    assert hooked_calls == ref_calls == 1
    torch.testing.assert_close(hooked_loss, ref_loss)
    assert hooked_grads.keys() == ref_grads.keys()
    for name, grad in hooked_grads.items():
        torch.testing.assert_close(grad, ref_grads[name], msg=name, rtol=0, atol=0)
    # The hook changed the gradients upstream of the projection (the embedding).
    emb = "backbone.embed_tokens.weight"
    emb = emb if emb in hooked_grads else next(n for n in hooked_grads if "embed" in n)
    assert (hooked_grads[emb] - fused_grads[emb]).abs().max() > 1e-6


def test_dory_imports_and_runs_on_cpu_without_triton_and_transformer_engine():
    """Triton and Transformer Engine are optional: blocked at import, Dory still builds and runs a CPU forward."""
    import subprocess
    import sys

    code = """
import sys
import torch
# Import the third-party stack first: Transformers' quantizers (torchao -> mslk) import triton themselves in some
# environments. Only the imports Dory makes after this point must survive triton / Transformer Engine missing.
import transformers.modeling_utils
for name in ("triton", "transformer_engine"):
    sys.modules[name] = None  # any import of these now raises ImportError
from nemo_automodel.components.models.dory import model as dory_model, ngpt_kernels
from nemo_automodel.components.models.dory.config import DoryConfig
assert not dory_model.HAVE_TE and not ngpt_kernels.HAVE_TRITON
cfg = DoryConfig(vocab_size=64, hidden_size=32, num_hidden_layers=4, intermediate_size=48, num_attention_heads=2,
    num_key_value_heads=1, head_dim=16, n_input_layers=2, n_recurrent_layers=0, n_output_layers=2,
    n_recurrent_loops=1, sliding_window=5, layer_types=["sliding_attention", "mlp", "full_attention", "mlp"],
    rope_parameters={"sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
                     "full_attention": {"rope_type": "default", "rope_theta": 1e6}}, initializer_range=0.02)
model = dory_model.DoryForCausalLM(cfg)
out = model(input_ids=torch.randint(0, 64, (2, 7)))
assert out.logits.shape == (2, 7, 64) and torch.isfinite(out.logits).all()
print("ok")
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ))
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr[-2000:]
