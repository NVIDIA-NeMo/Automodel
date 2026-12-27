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

"""Unit tests for ``draft_attn_implementation`` on EAGLE-3 / 3.1 / 4 draft models."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from transformers import DeepseekV3Config, Gemma4TextConfig, GptOssConfig, LlamaConfig, Qwen3Config

import nemo_automodel.components.speculative.eagle.draft_llama as draft_llama_mod
from nemo_automodel._transformers.kernel_patches import _patch_legacy_flash_attn_flag
from nemo_automodel.components.models.kimi_k3.config import KimiK3TextConfig
from nemo_automodel.components.speculative.eagle.draft_deepseek import DeepseekV3Eagle3DraftModel
from nemo_automodel.components.speculative.eagle.draft_gemma import Gemma4Eagle3DraftModel, gemma4_eagle4_draft_config
from nemo_automodel.components.speculative.eagle.draft_gpt_oss import GptOssEagle3DraftModel
from nemo_automodel.components.speculative.eagle.draft_kimi_k3 import KimiK3Eagle3DraftModel
from nemo_automodel.components.speculative.eagle.draft_llama import (
    _HAS_FA,
    LlamaEagle3DraftModel,
    _FlashEagleMergedAttention,
    _load_flash_attn_func,
    validate_draft_attn_implementation,
)
from nemo_automodel.components.speculative.eagle.draft_llama_v12 import LlamaEagleDraftModel
from nemo_automodel.components.speculative.eagle.eagle4 import Eagle4Config
from nemo_automodel.components.speculative.eagle.parallel_reconsideration import LlamaParallelReconsiderationDraftModel
from nemo_automodel.shared.import_utils import UnavailableMeta


def _draft_spec_case(family: str) -> tuple[type, dict, type]:
    if family == "llama":
        base = LlamaConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
        return LlamaConfig, base.to_dict(), LlamaEagle3DraftModel
    if family == "qwen3":
        base = Qwen3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=64,
        )
        return Qwen3Config, base.to_dict(), LlamaEagle3DraftModel
    if family == "gemma4":
        base = Gemma4TextConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=256,
            global_head_dim=512,
            sliding_window=32,
            layer_types=["sliding_attention", "full_attention"],
        )
        return Gemma4TextConfig, base.to_dict(), Gemma4Eagle3DraftModel
    if family == "gpt_oss":
        base = GptOssConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=64,
        )
        return GptOssConfig, base.to_dict(), GptOssEagle3DraftModel
    if family == "eagle4":
        base = Gemma4TextConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=256,
            global_head_dim=512,
            sliding_window=32,
            layer_types=["sliding_attention", "full_attention"] * 2,
        )
        d = gemma4_eagle4_draft_config(base)
        d.update(Eagle4Config(sliding_window=8).draft_config_updates(aux_layer_ids=[0, 1, 2]))
        return LlamaConfig, d, LlamaEagle3DraftModel
    raise AssertionError(family)


@pytest.mark.parametrize("family", ["llama", "qwen3", "gemma4", "gpt_oss", "eagle4"])
@pytest.mark.parametrize("requested", ["eager", "flash_attention_2"])
def test_from_dict_preserves_draft_attn_implementation(family: str, requested: str) -> None:
    if requested == "flash_attention_2" and not _HAS_FA:
        pytest.skip("flash-attn is not installed")
    cfg_cls, d, draft_cls = _draft_spec_case(family)
    d.update(
        draft_vocab_size=64,
        target_hidden_size=d["hidden_size"],
        architectures=["LlamaEagle3DraftModel"],
        tie_word_embeddings=False,
        draft_attn_implementation=requested,
    )
    cfg = cfg_cls.from_dict(d)
    draft = draft_cls(cfg)
    assert draft.model.layers[0].self_attn.attn_implementation == requested
    if family in ("gemma4", "eagle4"):
        assert draft.model.layers[0].self_attn.head_dim == 256

    reloaded_cfg = cfg_cls.from_dict(draft.config.to_dict())
    reloaded = draft_cls(reloaded_cfg)
    assert reloaded.model.layers[0].self_attn.attn_implementation == requested
    if family in ("gemma4", "eagle4"):
        assert reloaded.model.layers[0].self_attn.head_dim == 256


@pytest.mark.parametrize("overrides", [{}, {"draft_attn_implementation": None}])
def test_missing_or_null_key_defaults_to_eager(overrides: dict) -> None:
    cfg_cls, d, draft_cls = _draft_spec_case("qwen3")
    d.update(draft_vocab_size=64, target_hidden_size=32, tie_word_embeddings=False, **overrides)
    draft = draft_cls(cfg_cls.from_dict(d))
    assert draft.model.layers[0].self_attn.attn_implementation == "eager"


@pytest.mark.parametrize("bad_value", ["", "sdpa"])
def test_invalid_draft_attn_implementation_raises(bad_value: str) -> None:
    cfg_cls, d, draft_cls = _draft_spec_case("llama")
    d.update(draft_vocab_size=64, target_hidden_size=32, draft_attn_implementation=bad_value)
    with pytest.raises(ValueError, match="draft_attn_implementation"):
        draft_cls(cfg_cls.from_dict(d))


def test_missing_flash_attn_raises_import_error() -> None:
    cfg_cls, d, draft_cls = _draft_spec_case("llama")
    d.update(draft_vocab_size=64, target_hidden_size=32, draft_attn_implementation="flash_attention_2")
    cfg = cfg_cls.from_dict(d)
    with patch.object(draft_llama_mod, "_HAS_FA", False):
        with pytest.raises(ImportError, match="flash-attn"):
            draft_cls(cfg)


def test_load_flash_attn_func_rejects_partial_flash_attn_install() -> None:
    """Missing low-level forward/backward wrappers (e.g. flash-attn < 2.7) must disable _HAS_FA."""

    def _fake_safe_import(module: str, symbol: str):
        if symbol in ("flash_attn_func", "flash_attn_varlen_func"):
            return True, object()
        return False, UnavailableMeta(symbol, (), {"_msg": f"{module}.{symbol} missing"})

    with patch.object(draft_llama_mod, "safe_import_from", side_effect=_fake_safe_import):
        assert _load_flash_attn_func() == (False, None, None, None, None, None, None)


@pytest.mark.parametrize("variant", ["deepseek_v3", "kimi_k3", "parallel_reconsideration"])
def test_eager_only_draft_models_reject_flash_attention_2(variant: str) -> None:
    _patch_legacy_flash_attn_flag()
    if variant == "deepseek_v3":
        cfg = DeepseekV3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            kv_lora_rank=16,
            q_lora_rank=16,
            qk_nope_head_dim=8,
            qk_rope_head_dim=8,
            v_head_dim=8,
        )
        d, cfg_cls, draft_cls = cfg.to_dict(), DeepseekV3Config, DeepseekV3Eagle3DraftModel
    elif variant == "kimi_k3":
        cfg = KimiK3TextConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_experts=4,
            num_experts_per_token=2,
            num_shared_experts=1,
            kv_lora_rank=16,
            q_lora_rank=16,
            qk_nope_head_dim=8,
            qk_rope_head_dim=8,
            v_head_dim=8,
            linear_attn_config={"kda_layers": [1, 2, 3], "full_attn_layers": [4]},
        )
        d, cfg_cls, draft_cls = cfg.to_dict(), KimiK3TextConfig, KimiK3Eagle3DraftModel
    else:
        _, d, _ = _draft_spec_case("llama")
        d.update(num_hidden_layers=1, fc_norm=True, norm_output=True)
        cfg_cls, draft_cls = LlamaConfig, LlamaParallelReconsiderationDraftModel

    d.update(draft_vocab_size=64, target_hidden_size=32)
    assert draft_cls(cfg_cls.from_dict({**d, "draft_attn_implementation": "eager"})) is not None
    with pytest.raises(ValueError, match="eager draft attention"):
        draft_cls(cfg_cls.from_dict({**d, "draft_attn_implementation": "flash_attention_2"}))


def test_validate_rejects_unannotated_draft_cls_after_legacy_fa2_patch() -> None:
    """Classes inheriting PreTrainedModel's bridged property must still reject FA2."""
    _patch_legacy_flash_attn_flag()
    with pytest.raises(ValueError, match="LlamaEagleDraftModel only supports eager draft attention"):
        validate_draft_attn_implementation("flash_attention_2", draft_cls=LlamaEagleDraftModel)


@pytest.mark.parametrize("family", ["llama", "gemma4"])
def test_flash_attention_2_rejects_head_dim_above_256(family: str) -> None:
    if family == "llama":
        cfg_cls, draft_cls = LlamaConfig, LlamaEagle3DraftModel
        d = LlamaConfig(
            vocab_size=128,
            hidden_size=1024,
            intermediate_size=2048,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=512,
            max_position_embeddings=64,
        ).to_dict()
    else:
        cfg_cls, draft_cls = Gemma4TextConfig, Gemma4Eagle3DraftModel
        d = Gemma4TextConfig(
            vocab_size=128,
            hidden_size=1024,
            intermediate_size=2048,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=512,
            global_head_dim=512,
            sliding_window=32,
            layer_types=["sliding_attention", "full_attention"],
        ).to_dict()
    d.update(draft_vocab_size=64, target_hidden_size=1024, tie_word_embeddings=False)
    assert draft_cls(cfg_cls.from_dict({**d, "draft_attn_implementation": "eager"})) is not None
    with patch.object(draft_llama_mod, "_HAS_FA", True):
        with pytest.raises(ValueError, match="head_dim <= 256"):
            draft_cls(cfg_cls.from_dict({**d, "draft_attn_implementation": "flash_attention_2"}))


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _HAS_FA,
    reason="FA2 backward test requires CUDA and flash-attn",
)
@pytest.mark.parametrize("packed", [False, True])
def test_flash_attention_2_exact_two_key_backward_counterexample(packed: bool) -> None:
    """Closed-form 2-key joint-softmax check where dropping dL/dlse yields zero dk0/dq."""
    device, dtype = torch.device("cuda"), torch.bfloat16
    head_dim = 16
    q = torch.zeros(1, 1, 1, head_dim, device=device, dtype=dtype)
    q[..., 1] = 1.0
    k0 = torch.zeros(1, 1, 1, head_dim, device=device, dtype=dtype)
    k0[..., 0] = 2.0  # orthogonal to q -> score s0 = 0, but contributes 0.25 * 2 = 0.5 to dq[0]
    v0 = torch.zeros(1, 1, 1, head_dim, device=device, dtype=dtype)
    v0[..., 0] = 1.0
    later_k = torch.zeros(1, 1, 1, 1, head_dim, device=device, dtype=dtype)
    later_v = torch.zeros(1, 1, 1, 1, head_dim, device=device, dtype=dtype)
    for t in (q, k0, v0, later_k, later_v):
        t.requires_grad_(True)

    cu_seqlens = torch.tensor([0, 1], device=device, dtype=torch.int32) if packed else None
    max_seqlen = 1 if packed else None
    out = _FlashEagleMergedAttention.apply(q, k0, v0, later_k, later_v, cu_seqlens, max_seqlen, 1.0, (-1, -1))
    torch.testing.assert_close(out[..., 0].float(), torch.full((1, 1, 1), 0.5, device=device), atol=1e-3, rtol=1e-3)
    out[..., 0].sum().backward()

    # Output is exp(s0)/(exp(s0) + exp(s1)) at s0 = s1 = 0, so dO/ds0 = 0.25, dO/ds1 = -0.25.
    torch.testing.assert_close(
        k0.grad[..., 1].float(), torch.full((1, 1, 1), 0.25, device=device), atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(
        later_k.grad[..., 1].float(), torch.full((1, 1, 1, 1), -0.25, device=device), atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(q.grad[..., 0].float(), torch.full((1, 1, 1), 0.5, device=device), atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _HAS_FA,
    reason="FA2 backward test requires CUDA and flash-attn",
)
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("sliding_window", [None, 5])
@pytest.mark.parametrize("head_dim", [16, 20, 24])
def test_flash_attention_2_multistep_ttt_gradients_match_eager(
    packed: bool,
    sliding_window: int | None,
    head_dim: int,
) -> None:
    torch.manual_seed(7)
    device, dtype = torch.device("cuda"), torch.bfloat16
    hidden_size = 4 * head_dim

    def _build(attn_impl: str) -> LlamaEagle3DraftModel:
        d = Qwen3Config(
            vocab_size=128,
            hidden_size=hidden_size,
            intermediate_size=hidden_size * 2,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=head_dim,
            max_position_embeddings=64,
        ).to_dict()
        d.update(
            draft_vocab_size=64,
            target_hidden_size=hidden_size,
            tie_word_embeddings=False,
            draft_attn_implementation=attn_impl,
        )
        if sliding_window is not None:
            d.update(Eagle4Config(sliding_window=sliding_window).draft_config_updates(aux_layer_ids=[0, 1, 2]))
            cfg = LlamaConfig.from_dict(d)
        else:
            cfg = Qwen3Config.from_dict(d)
        return LlamaEagle3DraftModel(cfg).to(device=device, dtype=dtype)

    eager = _build("eager")
    flash = _build("flash_attention_2")
    flash.load_state_dict(eager.state_dict())

    seq_len = 24
    batch_size = 1 if packed else 2
    input_ids = torch.randint(0, 128, (batch_size, seq_len), device=device)
    aux_base = torch.randn(batch_size, seq_len, hidden_size * 3, device=device, dtype=dtype)
    upstream = [torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=dtype) for _ in range(3)]
    extra: dict = {"attention_mask": torch.ones(batch_size, seq_len, dtype=torch.long, device=device)}
    if packed:
        extra.update(
            seq_lens=torch.tensor([[14, 10]], device=device),
            position_ids=torch.cat([torch.arange(14), torch.arange(10)]).unsqueeze(0).to(device),
        )

    def _run(model: LlamaEagle3DraftModel) -> tuple[list[torch.Tensor], torch.Tensor]:
        aux = aux_base.detach().clone().requires_grad_(True)
        cache: list[list[torch.Tensor]] = [[], []]
        h = model.project_hidden_states(aux)
        outs: list[torch.Tensor] = []
        for _ in range(3):
            h = model(input_ids=input_ids, projected_hidden_states=h, cache_hidden=cache, **extra)
            outs.append(h)
        loss = sum((o.float() * w.float()).sum() for o, w in zip(outs, upstream))
        loss.backward()
        assert aux.grad is not None
        return outs, aux.grad

    outs_eager, aux_grad_eager = _run(eager)
    outs_flash, aux_grad_flash = _run(flash)

    for out_e, out_f in zip(outs_eager, outs_flash):
        torch.testing.assert_close(out_f, out_e, atol=2e-2, rtol=2e-2)

    assert F.cosine_similarity(aux_grad_flash.flatten().float(), aux_grad_eager.flatten().float(), dim=0) > 0.999
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        ge = getattr(eager.model.layers[0].self_attn, name).weight.grad.float()
        gf = getattr(flash.model.layers[0].self_attn, name).weight.grad.float()
        assert F.cosine_similarity(gf.flatten(), ge.flatten(), dim=0) > 0.999, name
        torch.testing.assert_close(gf, ge, atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _HAS_FA,
    reason="FA2 parity test requires CUDA and flash-attn",
)
@pytest.mark.parametrize("packed", [False, True])
def test_flash_attention_2_grad_and_no_grad_forward_match(packed: bool) -> None:
    """Training and torch.no_grad() multi-step FA2 forwards share the same FP32 merge."""
    torch.manual_seed(11)
    device, dtype = torch.device("cuda"), torch.bfloat16
    d = Qwen3Config(
        vocab_size=128,
        hidden_size=80,
        intermediate_size=160,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=20,
        max_position_embeddings=64,
    ).to_dict()
    d.update(
        draft_vocab_size=64,
        target_hidden_size=80,
        tie_word_embeddings=False,
        draft_attn_implementation="flash_attention_2",
    )
    model = LlamaEagle3DraftModel(Qwen3Config.from_dict(d)).to(device=device, dtype=dtype)
    seq_len = 16
    input_ids = torch.randint(0, 128, (1, seq_len), device=device)
    aux = torch.randn(1, seq_len, 80 * 3, device=device, dtype=dtype)
    extra: dict = {"attention_mask": torch.ones(1, seq_len, dtype=torch.long, device=device)}
    if packed:
        extra.update(
            seq_lens=torch.tensor([[9, 7]], device=device),
            position_ids=torch.cat([torch.arange(9), torch.arange(7)]).unsqueeze(0).to(device),
        )

    def _unroll(enable_grad: bool) -> list[torch.Tensor]:
        cache: list[list[torch.Tensor]] = [[], []]
        with torch.set_grad_enabled(enable_grad):
            h = model.project_hidden_states(aux.detach().clone().requires_grad_(enable_grad))
            return [
                model(input_ids=input_ids, projected_hidden_states=h, cache_hidden=cache, **extra) for _ in range(3)
            ]

    for out_grad, out_nograd in zip(_unroll(True), _unroll(False)):
        assert torch.equal(out_grad, out_nograd)
