# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Parity tests for the fused LoRA SwiGLU MLP autograd function."""

# ruff: noqa: E741

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from nemo_automodel.components._peft.lora import patch_linear_module
from nemo_automodel.components._peft.lora_mlp import LoRASwiGLUMLPFunction, fused_lora_swiglu_mlp


def _ref_mlp(x, gW, gA, gB, gS, uW, uA, uB, uS, dW, dA, dB, dS):
    e = F.linear(x, gW) + F.linear(F.linear(x, gA) * gS, gB)
    g = F.linear(x, uW) + F.linear(F.linear(x, uA) * uS, uB)
    h = F.silu(e) * g
    return F.linear(h, dW) + F.linear(F.linear(h, dA) * dS, dB)


def _mk(*shape, seed=0):
    g = torch.Generator().manual_seed(sum(shape) + seed)
    return torch.randn(*shape, generator=g) * 0.1


def test_fused_lora_mlp_matches_reference_fp32():
    """Forward output and every gradient match a plain-autograd reference (CPU/float32, strict)."""
    H, I, R, T = 64, 96, 8, 16
    gW, uW, dW = _mk(I, H, seed=1), _mk(I, H, seed=2), _mk(H, I, seed=3)
    gA, uA, dA = _mk(R, H, seed=4), _mk(R, H, seed=5), _mk(R, I, seed=6)
    gB, uB, dB = _mk(I, R, seed=7), _mk(I, R, seed=8), _mk(H, R, seed=9)
    gS, uS, dS = 2.0, 1.5, 0.5
    x0, gout = _mk(2, T, H, seed=10), _mk(2, T, H, seed=11)

    # reference
    xr = x0.clone().requires_grad_(True)
    ref_p = {k: v.clone().requires_grad_(True) for k, v in dict(gA=gA, gB=gB, uA=uA, uB=uB, dA=dA, dB=dB).items()}
    (
        _ref_mlp(
            xr, gW, ref_p["gA"], ref_p["gB"], gS, uW, ref_p["uA"], ref_p["uB"], uS, dW, ref_p["dA"], ref_p["dB"], dS
        )
        * gout
    ).sum().backward()

    # fused
    xf = x0.clone().requires_grad_(True)
    fp = {k: v.clone().requires_grad_(True) for k, v in dict(gA=gA, gB=gB, uA=uA, uB=uB, dA=dA, dB=dB).items()}
    out = LoRASwiGLUMLPFunction.apply(
        xf, gW, fp["gA"], fp["gB"], gS, uW, fp["uA"], fp["uB"], uS, dW, fp["dA"], fp["dB"], dS
    )
    (out * gout).sum().backward()

    def rel(a, b):
        return (a - b).abs().max().item() / (b.abs().max().item() + 1e-9)

    assert rel(xf.grad, xr.grad) < 1e-5
    for k in fp:
        assert rel(fp[k].grad, ref_p[k].grad) < 1e-5, f"grad mismatch for {k}"


def _ref_relu2_mlp(x, uW, uA, uB, uS, dW, dA, dB, dS):
    e = F.linear(x, uW) + F.linear(F.linear(x, uA) * uS, uB)
    f = F.relu(e).pow(2)
    return F.linear(f, dW) + F.linear(F.linear(f, dA) * dS, dB)


def test_fused_relu2_mlp_matches_reference_fp32():
    """ReLU² fused output and all grads match a plain-autograd reference (CPU/float32, strict)."""
    from nemo_automodel.components._peft.lora_mlp import LoRAReLU2MLPFunction

    H, I, R, T = 64, 96, 8, 16
    uW, dW = _mk(I, H, seed=1), _mk(H, I, seed=2)
    uA, dA = _mk(R, H, seed=3), _mk(R, I, seed=4)
    uB, dB = _mk(I, R, seed=5), _mk(H, R, seed=6)
    uS, dS = 1.5, 0.5
    x0, gout = _mk(2, T, H, seed=7), _mk(2, T, H, seed=8)

    xr = x0.clone().requires_grad_(True)
    rp = {k: v.clone().requires_grad_(True) for k, v in dict(uA=uA, uB=uB, dA=dA, dB=dB).items()}
    (_ref_relu2_mlp(xr, uW, rp["uA"], rp["uB"], uS, dW, rp["dA"], rp["dB"], dS) * gout).sum().backward()

    xf = x0.clone().requires_grad_(True)
    fp = {k: v.clone().requires_grad_(True) for k, v in dict(uA=uA, uB=uB, dA=dA, dB=dB).items()}
    out = LoRAReLU2MLPFunction.apply(xf, uW, fp["uA"], fp["uB"], uS, dW, fp["dA"], fp["dB"], dS)
    (out * gout).sum().backward()

    def rel(a, b):
        return (a - b).abs().max().item() / (b.abs().max().item() + 1e-9)

    assert rel(xf.grad, xr.grad) < 1e-5
    for k in fp:
        assert rel(fp[k].grad, rp[k].grad) < 1e-5, k


def test_install_fuses_relu2_mlp():
    """moe.layers.MLP (relu2) routes to the fused ReLU² path once up/down are LoRA-patched."""
    from nemo_automodel.components._peft.lora_mlp import install_fused_lora_mlp
    from nemo_automodel.components.moe.layers import MLP

    torch.manual_seed(0)
    H, I, R = 64, 96, 8
    mlp = MLP(dim=H, inter_dim=I, backend="torch", dtype=torch.float32, activation="relu2")
    mlp.up_proj = patch_linear_module(mlp.up_proj, dim=R, alpha=R, use_triton=False)
    mlp.down_proj = patch_linear_module(mlp.down_proj, dim=R, alpha=R, use_triton=False)
    for m in (mlp.up_proj, mlp.down_proj):
        nn.init.normal_(m.lora_B.weight, std=0.02)

    assert install_fused_lora_mlp(mlp) == 1
    x = torch.randn(2, 16, H)
    out = mlp(x)
    assert type(out.grad_fn).__name__ == "LoRAReLU2MLPFunctionBackward"
    unfused = mlp.down_proj(F.relu(mlp.up_proj(x)).pow(2))
    assert (out - unfused).abs().max().item() < 1e-5


def _make_lora(in_f, out_f, rank, *, dropout=0.0, use_memory_efficient_lora=True, use_triton=False):
    base = nn.Linear(in_f, out_f, bias=False)
    return patch_linear_module(
        base,
        dim=rank,
        alpha=rank,
        dropout=dropout,
        use_memory_efficient_lora=use_memory_efficient_lora,
        use_triton=use_triton,
    )


def test_fused_helper_matches_unfused_linear_lora():
    """fused_lora_swiglu_mlp(gate, up, down, x) == down(silu(gate(x)) * up(x)) via separate LinearLoRA."""
    torch.manual_seed(0)
    H, I, R, T = 64, 96, 8, 16
    gate, up = _make_lora(H, I, R), _make_lora(H, I, R)
    down = _make_lora(I, H, R)
    # randomize lora_B (init is zeros) so the LoRA path is exercised
    for m in (gate, up, down):
        nn.init.normal_(m.lora_B.weight, std=0.02)

    x = torch.randn(2, T, H)
    unfused = down(F.silu(gate(x)) * up(x))
    fused = fused_lora_swiglu_mlp(gate, up, down, x)
    assert fused is not None
    assert (fused - unfused).abs().max().item() < 1e-5


def test_fused_helper_declines_on_dropout_and_dora():
    """Helper returns None (caller falls back) when fusion preconditions aren't met."""
    H, I, R = 64, 96, 8
    drop_gate = _make_lora(H, I, R, dropout=0.5)
    up, down = _make_lora(H, I, R), _make_lora(I, H, R)
    drop_gate.train()
    x = torch.randn(2, 16, H)
    assert fused_lora_swiglu_mlp(drop_gate, up, down, x) is None

    # DoRA flag on one projection also declines
    gate = _make_lora(H, I, R)
    gate.use_dora = True
    assert fused_lora_swiglu_mlp(gate, up, down, x) is None


def test_fused_helper_declines_on_biased_base():
    """A biased base projection must decline fusion: the fused forward has no bias term.

    ``F.linear(x, base_weight)`` in the fused path drops the bias, so fusing a biased MLP would
    train on silently wrong math (models plumb this from ``config.mlp_bias``).
    """
    from nemo_automodel.components._peft.lora_mlp import _fusible, install_fused_lora_mlp
    from nemo_automodel.components.moe.layers import MLP

    torch.manual_seed(0)
    H, I, R = 64, 96, 8
    biased = MLP(dim=H, inter_dim=I, backend="torch", dtype=torch.float32, activation="swiglu", bias=True)
    for proj in ("gate_proj", "up_proj", "down_proj"):
        setattr(biased, proj, patch_linear_module(getattr(biased, proj), dim=R, alpha=R, use_triton=False))
        nn.init.normal_(getattr(biased, proj).lora_B.weight, std=0.02)
        with torch.no_grad():
            getattr(biased, proj).bias.normal_(std=0.5)

    assert not _fusible(biased.gate_proj)
    assert install_fused_lora_mlp(biased) == 0
    assert fused_lora_swiglu_mlp(biased.gate_proj, biased.up_proj, biased.down_proj, torch.randn(2, 16, H)) is None

    # The unbiased counterpart still fuses, so the gate is not over-broad.
    assert install_fused_lora_mlp(_lora_swiglu_mlp(H, I, R)) == 1


def test_fused_helper_declines_on_quantized_base():
    """QLoRA/quantized base weights are packed buffers, not a 2D (out, in) matrix; the fused path
    must decline so the per-linear (dequantizing) path handles them.

    Regression for AM-435: with a 4-bit-packed base, ``F.linear(x, base_weight)`` in the fused
    forward failed with "mat1 and mat2 shapes cannot be multiplied (Nx4096 and 1x14680064)".
    """
    H, I, R = 64, 96, 8
    up, down = _make_lora(H, I, R), _make_lora(I, H, R)
    x = torch.randn(2, 16, H)

    # (a) packed/flattened base weight (shape != (out_features, in_features))
    gate_packed = _make_lora(H, I, R)
    gate_packed.weight = nn.Parameter(torch.zeros(1, I * H // 2), requires_grad=False)
    assert fused_lora_swiglu_mlp(gate_packed, up, down, x) is None

    # (b) bitsandbytes-style quant_state marker on the module
    gate_qs = _make_lora(H, I, R)
    gate_qs.quant_state = object()
    assert fused_lora_swiglu_mlp(gate_qs, up, down, x) is None


def test_fused_helper_declines_on_meta_weights():
    """FSDP/PP graph construction can leave projection params on meta; direct F.linear must not run."""
    H, I, R = 64, 96, 8
    gate, up, down = _make_lora(H, I, R), _make_lora(H, I, R), _make_lora(I, H, R)
    x = torch.randn(2, 16, H)

    gate.weight = nn.Parameter(torch.empty_like(gate.weight, device="meta"), requires_grad=False)
    assert fused_lora_swiglu_mlp(gate, up, down, x) is None


def test_install_skips_meta_weight_mlp():
    """Do not install a fused MLP wrapper when any projection weight is still on meta."""
    from nemo_automodel.components._peft.lora_mlp import install_fused_lora_mlp

    H, I, R = 64, 96, 8
    mlp = _lora_swiglu_mlp(H, I, R)
    mlp.gate_proj.weight = nn.Parameter(torch.empty_like(mlp.gate_proj.weight, device="meta"), requires_grad=False)

    assert install_fused_lora_mlp(mlp) == 0
    assert not getattr(mlp, "_lora_mlp_fused", False)


def _lora_swiglu_mlp(H, I, R):
    """A moe.layers.MLP (swiglu) with all three projections LoRA-patched (torch path, CPU-safe)."""
    from nemo_automodel.components.moe.layers import MLP

    mlp = MLP(dim=H, inter_dim=I, backend="torch", dtype=torch.float32, activation="swiglu")
    for proj in ("gate_proj", "up_proj", "down_proj"):
        setattr(mlp, proj, patch_linear_module(getattr(mlp, proj), dim=R, alpha=R, use_triton=False))
        nn.init.normal_(getattr(mlp, proj).lora_B.weight, std=0.02)
    return mlp


def test_install_fuses_swiglu_and_relu2_together():
    """install_fused_lora_mlp fuses both a SwiGLU MLP and a ReLU² MLP via their respective paths."""
    from nemo_automodel.components._peft.lora_mlp import install_fused_lora_mlp
    from nemo_automodel.components.moe.layers import MLP

    torch.manual_seed(0)
    H, I, R = 64, 96, 8
    swiglu = _lora_swiglu_mlp(H, I, R)
    relu2 = MLP(dim=H, inter_dim=I, backend="torch", dtype=torch.float32, activation="relu2")
    relu2.up_proj = patch_linear_module(relu2.up_proj, dim=R, alpha=R, use_triton=False)
    relu2.down_proj = patch_linear_module(relu2.down_proj, dim=R, alpha=R, use_triton=False)
    for m in (relu2.up_proj, relu2.down_proj):
        nn.init.normal_(m.lora_B.weight, std=0.02)

    assert install_fused_lora_mlp(nn.ModuleList([swiglu, relu2])) == 2
    assert getattr(swiglu, "_lora_mlp_fused", False) and getattr(relu2, "_lora_mlp_fused", False)

    x = torch.randn(2, 16, H)
    assert type(swiglu(x).grad_fn).__name__ == "LoRASwiGLUMLPFunctionBackward"
    assert type(relu2(x).grad_fn).__name__ == "LoRAReLU2MLPFunctionBackward"
    sw_unfused = swiglu.down_proj(F.silu(swiglu.gate_proj(x)) * swiglu.up_proj(x))
    assert (swiglu(x) - sw_unfused).abs().max().item() < 1e-5


def test_is_silu_swiglu_mlp_detects_hf_style_activation():
    """SiLU detection works even when act_fn is not nn.SiLU (HF SiLUActivation / functional silu)."""
    from nemo_automodel.components._peft.lora_mlp import _is_silu_swiglu_mlp

    class _MLP(nn.Module):
        def __init__(self, act):
            super().__init__()
            self.gate_proj = nn.Linear(8, 16, bias=False)
            self.up_proj = nn.Linear(8, 16, bias=False)
            self.down_proj = nn.Linear(16, 8, bias=False)
            self.act_fn = act

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class _HFSiLUActivation(nn.Module):  # mimics transformers SiLUActivation (not nn.SiLU)
        def forward(self, x):
            return F.silu(x)

    assert _is_silu_swiglu_mlp(_MLP(nn.SiLU()))
    assert _is_silu_swiglu_mlp(_MLP(_HFSiLUActivation()))
    assert _is_silu_swiglu_mlp(_MLP(F.silu))
    assert not _is_silu_swiglu_mlp(_MLP(nn.GELU()))  # GeGLU must be excluded


def test_install_fused_lora_mlp_skips_plain_and_is_idempotent():
    """Plain (non-LoRA) MLPs are left alone, and re-running install does not double-swap."""
    from nemo_automodel.components._peft.lora_mlp import install_fused_lora_mlp
    from nemo_automodel.components.moe.layers import MLP

    plain = MLP(dim=64, inter_dim=96, backend="torch", dtype=torch.float32, activation="swiglu")
    assert install_fused_lora_mlp(plain) == 0  # projections are not LoRA-patched

    lora = _lora_swiglu_mlp(64, 96, 8)
    assert install_fused_lora_mlp(lora) == 1
    assert install_fused_lora_mlp(lora) == 0  # idempotent


def test_apply_lora_respects_memory_efficient_lora_toggle():
    """The memory-efficient LoRA opt-out must keep the original per-linear MLP forward."""
    from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules
    from nemo_automodel.components._peft.lora_mlp import install_fused_lora_mlp
    from nemo_automodel.components.moe.layers import MLP

    mlp = MLP(dim=64, inter_dim=96, backend="torch", dtype=torch.float32, activation="swiglu")
    original_forward = mlp.forward.__func__
    config = PeftConfig(
        target_modules=["gate_proj", "up_proj", "down_proj"],
        dim=8,
        alpha=8,
        use_triton=False,
    )
    config.use_memory_efficient_lora = False
    apply_lora_to_linear_modules(mlp, config)

    assert not getattr(mlp, "_lora_mlp_fused", False)
    assert mlp.forward.__func__ is original_forward
    assert install_fused_lora_mlp(mlp) == 0


_PROJS = ("gate_proj", "up_proj", "down_proj")


def _mixed_precision_mlp(activation, memory_efficient, lora_dtype=None):
    """A BF16-weight MLP with LoRA applied through the production entry point.

    ``apply_lora_to_linear_modules`` is what training actually calls: it patches the projections and
    then installs the fused MLP wrapper, so this exercises the real routing rather than reaching for
    the fused helpers directly.
    """
    from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules
    from nemo_automodel.components.moe.layers import MLP

    torch.manual_seed(0)
    # FSDP2 param_dtype=bf16 leaves the frozen base weights in bf16.
    mlp = MLP(dim=32, inter_dim=48, backend="torch", dtype=torch.bfloat16, activation=activation)
    config = PeftConfig(
        target_modules=list(_PROJS),
        dim=4,
        # alpha != dim: PeftConfig.scale is alpha/dim, and scale==1.0 would hide a dropped scale.
        alpha=12,
        use_triton=False,
        use_memory_efficient_lora=memory_efficient,
        lora_dtype=lora_dtype,
    )
    apply_lora_to_linear_modules(mlp, config)
    for proj in _PROJS:
        mod = getattr(mlp, proj, None)
        if mod is not None:  # lora_B inits to zeros; randomize so the LoRA path is exercised
            nn.init.normal_(mod.lora_B.weight, std=0.02)
    return mlp


def _lora_grads(mlp):
    return {
        f"{proj}.{ab}": getattr(getattr(mlp, proj), ab).weight.grad
        for proj in _PROJS
        if getattr(mlp, proj, None) is not None
        for ab in ("lora_A", "lora_B")
    }


def _autocast_backward(mlp, x0, gout):
    """Run one forward/backward under BF16 autocast, as mixed-precision training does."""
    x = x0.clone().requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = mlp(x)
    (out.float() * gout).sum().backward()
    return out, x.grad, _lora_grads(mlp)


def _rel(a, b):
    return (a.float() - b.float()).abs().max().item() / (b.float().abs().max().item() + 1e-9)


@pytest.mark.parametrize(
    ("activation", "expected_backward"),
    [("swiglu", "LoRASwiGLUMLPFunctionBackward"), ("relu2", "LoRAReLU2MLPFunctionBackward")],
)
@pytest.mark.parametrize(
    ("case", "act_dtype", "lora_dtype"),
    [
        # FSDP2 param_dtype=bf16 with output_dtype=fp32: fp32 activations meet bf16 compute weights.
        ("fp32_activations", torch.float32, None),
        # lora_dtype keeps the adapters in another dtype than the (bf16) base weights.
        ("fp32_adapters", torch.bfloat16, torch.float32),
    ],
)
def test_fused_mlp_mixed_dtype_matches_unfused(case, act_dtype, lora_dtype, activation, expected_backward):
    """The fused MLP must handle every mixed-dtype layout the per-linear path handles, and agree with it.

    Both fused paths used to raise "expected m1 and m2 to have the same dtype" here: the custom
    backward recomputed its matmuls outside autocast (so an fp32 saved activation met bf16 weights),
    and the forward's ``addmm_`` is not autocast-eligible (so an fp32 adapter met the bf16 base).
    """
    lora_grad_dtype = lora_dtype or torch.bfloat16
    fused = _mixed_precision_mlp(activation, memory_efficient=True, lora_dtype=lora_dtype)
    unfused = _mixed_precision_mlp(activation, memory_efficient=False, lora_dtype=lora_dtype)
    assert getattr(fused, "_lora_mlp_fused", False), "production entry point did not install the fused MLP"
    assert not getattr(unfused, "_lora_mlp_fused", False)

    x0 = torch.randn(2, 8, 32, dtype=act_dtype)
    gout = torch.randn(2, 8, 32, dtype=torch.float32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert type(fused(x0).grad_fn).__name__ == expected_backward  # fusion is really routed to

    out_f, dx_f, grads_f = _autocast_backward(fused, x0, gout)
    out_u, dx_u, grads_u = _autocast_backward(unfused, x0, gout)

    # Every gradient must come back in the dtype of the input it belongs to.
    assert dx_f.dtype == dx_u.dtype == act_dtype
    for name, grad in grads_f.items():
        assert grad is not None and grad.dtype == lora_grad_dtype, name

    assert _rel(out_f, out_u) < 2e-2
    assert _rel(dx_f, dx_u) < 2e-2
    for name in grads_f:
        assert _rel(grads_f[name], grads_u[name]) < 2e-2, f"grad mismatch for {name}"


def test_is_silu_swiglu_mlp_checks_forward_semantics():
    """HF-style MLPs are fused only when forward is plain ``down(act_fn(gate(x)) * up(x))``."""
    from nemo_automodel.components._peft.lora_mlp import _is_silu_swiglu_mlp, install_fused_lora_mlp

    class _BaseHFMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(8, 16, bias=False)
            self.up_proj = nn.Linear(8, 16, bias=False)
            self.down_proj = nn.Linear(16, 8, bias=False)
            self.act_fn = nn.SiLU()

    class _StandardOneLine(_BaseHFMLP):
        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class _StandardShadowed(_BaseHFMLP):
        def forward(self, x):
            x = self.up_proj(x) * self.act_fn(self.gate_proj(x))
            return self.down_proj(x)

    class _FalconH1Style(_BaseHFMLP):
        def __init__(self):
            super().__init__()
            self.gate_multiplier = 2.0
            self.down_multiplier = 0.5

        def forward(self, x):
            y = self.up_proj(x) * self.act_fn(self.gate_proj(x) * self.gate_multiplier)
            return self.down_proj(y) * self.down_multiplier

    class _SubNormMLP(_BaseHFMLP):
        def __init__(self):
            super().__init__()
            self.sub_norm = nn.LayerNorm(16)

        def forward(self, x):
            return self.down_proj(self.sub_norm(self.act_fn(self.gate_proj(x)) * self.up_proj(x)))

    class _ClampedMLP(_BaseHFMLP):
        def forward(self, x):
            return self.down_proj((self.act_fn(self.gate_proj(x)) * self.up_proj(x)).clamp(-5.0, 5.0))

    class _NoForward(_BaseHFMLP):
        pass

    assert _is_silu_swiglu_mlp(_StandardOneLine())
    assert _is_silu_swiglu_mlp(_StandardShadowed())
    assert not _is_silu_swiglu_mlp(_FalconH1Style())
    assert not _is_silu_swiglu_mlp(_SubNormMLP())
    assert not _is_silu_swiglu_mlp(_ClampedMLP())
    assert not _is_silu_swiglu_mlp(_NoForward())

    # An instance-level forward override must also decline fusion.
    patched = _StandardOneLine()
    patched.forward = lambda x: patched.down_proj(patched.act_fn(patched.gate_proj(x)) * patched.up_proj(x)) * 2.0
    assert not _is_silu_swiglu_mlp(patched)

    # End-to-end: Falcon-H1-style MLP keeps its multipliers when LoRA is installed.
    torch.manual_seed(0)
    mlp = _FalconH1Style()
    x = torch.randn(2, 4, 8)
    expected = mlp(x)
    for proj in ("gate_proj", "up_proj", "down_proj"):
        setattr(mlp, proj, patch_linear_module(getattr(mlp, proj), dim=4, alpha=4, use_triton=False))
    assert install_fused_lora_mlp(mlp) == 0
    assert not getattr(mlp, "_lora_mlp_fused", False)
    torch.testing.assert_close(mlp(x), expected)


def test_liger_patched_plain_swiglu_mlp_remains_fusible(monkeypatch):
    """Liger-patched plain SwiGLU MLPs stay fusible, while non-plain or custom instance overrides do not."""
    import sys
    import types

    from nemo_automodel.components._peft.lora_mlp import _is_silu_swiglu_mlp, install_fused_lora_mlp

    class _PlainHFMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(8, 16, bias=False)
            self.up_proj = nn.Linear(8, 16, bias=False)
            self.down_proj = nn.Linear(16, 8, bias=False)
            self.act_fn = nn.SiLU()

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class _FakeLigerSwiGLUMLP:
        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class _FakeLigerFalconH1SwiGLUMLP:
        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x) * 2.0) * self.up_proj(x)) * 0.5

    fake_swiglu_mod = types.ModuleType("liger_kernel.transformers.swiglu")
    fake_swiglu_mod.LigerSwiGLUMLP = _FakeLigerSwiGLUMLP
    fake_swiglu_mod.LigerFalconH1SwiGLUMLP = _FakeLigerFalconH1SwiGLUMLP
    monkeypatch.setitem(sys.modules, "liger_kernel.transformers.swiglu", fake_swiglu_mod)

    # Plain Liger SwiGLU instance patch (bound via module.__dict__["forward"]) must still fuse.
    liger_plain = _PlainHFMLP()
    liger_plain.__dict__["forward"] = _FakeLigerSwiGLUMLP.forward.__get__(liger_plain, type(liger_plain))
    assert _is_silu_swiglu_mlp(liger_plain)
    for proj in ("gate_proj", "up_proj", "down_proj"):
        setattr(liger_plain, proj, patch_linear_module(getattr(liger_plain, proj), dim=4, alpha=4, use_triton=False))
    assert install_fused_lora_mlp(liger_plain) == 1
    assert getattr(liger_plain, "_lora_mlp_fused", False)

    # Non-plain Liger SwiGLU patch (e.g. LigerFalconH1SwiGLUMLP) must be declined.
    liger_falcon = _PlainHFMLP()
    liger_falcon.__dict__["forward"] = _FakeLigerFalconH1SwiGLUMLP.forward.__get__(liger_falcon, type(liger_falcon))
    assert not _is_silu_swiglu_mlp(liger_falcon)

    # Arbitrary bound-method override must still be declined even when liger_kernel is loaded.
    def _custom_forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x)) * 2.0

    custom = _PlainHFMLP()
    custom.__dict__["forward"] = types.MethodType(_custom_forward, custom)
    assert not _is_silu_swiglu_mlp(custom)


def test_falcon_h1_lora_preserves_mlp_multipliers():
    """Regression for #5380: FalconH1MLP applies mlp_multipliers in forward and must not be fused."""
    transformers = pytest.importorskip("transformers")
    FalconH1Config = getattr(transformers, "FalconH1Config", None)
    if FalconH1Config is None:
        pytest.skip("FalconH1 is not available in installed transformers")
    from transformers.models.falcon_h1.modeling_falcon_h1 import FalconH1MLP

    from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules

    cfg = FalconH1Config(hidden_size=64, intermediate_size=128, mlp_multipliers=[2.0, 0.5])
    x = torch.randn(2, 12, cfg.hidden_size, generator=torch.Generator().manual_seed(0))

    def _run(memory_efficient: bool | None) -> tuple[torch.Tensor, bool]:
        torch.manual_seed(0)
        mlp = FalconH1MLP(cfg).eval()
        if memory_efficient is not None:
            peft = PeftConfig(
                target_modules=["gate_proj", "up_proj", "down_proj"],
                dim=4,
                alpha=8,
                use_triton=False,
                use_memory_efficient_lora=memory_efficient,
            )
            assert apply_lora_to_linear_modules(mlp, peft) == 3
        with torch.no_grad():
            return mlp(x), bool(getattr(mlp, "_lora_mlp_fused", False))

    base_out, _ = _run(None)
    fused_out, fused = _run(True)
    unfused_out, _ = _run(False)

    assert not fused
    torch.testing.assert_close(fused_out, base_out)
    torch.testing.assert_close(fused_out, unfused_out)
