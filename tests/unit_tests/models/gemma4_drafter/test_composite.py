# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

"""Unit tests for ``Gemma4WithDrafter``

These tests exercise the composite end-to-end against the real HuggingFace
``Gemma4ForConditionalGeneration`` and ``Gemma4AssistantForCausalLM`` on a tiny
config. They cover:

  * forward shapes and the ``Gemma4JointOutput`` contract;
  * the inputs_embeds wiring (``cat(base.embed(input_ids[t]), base.h_final[t - 1])``);
  * parity of the training forward with serving-time drafting, step by step;
  * forwarding of ``shared_kv_states`` from base into drafter;
  * gradient flow on a joint loss
    (``L_base + lambda * L_drafter``) reaches both branches and the base
    KV-store layers / embedding via the drafter pathway;
  * ``Gemma4WithDrafter.from_pretrained`` construction guards
    (PP / PEFT / missing paths, ``pretrained_model_name_or_path`` alias);
  * ``save_pretrained`` dispatches into ``base/`` and ``drafter/`` sub-dirs.

The whole module skips when ``transformers.models.gemma4_assistant`` is not
importable (i.e. transformers < 5.8.0.dev). When CUDA is available the tests
run on GPU in bf16, matching the production recipe's dtype; otherwise they run
on CPU in fp32.
"""

from __future__ import annotations

import importlib
import os
from unittest.mock import MagicMock

import pytest
import torch

from nemo_automodel.components.models.gemma4_drafter.composite import (
    Gemma4JointOutput,
    Gemma4WithDrafter,
)


def _gemma4_assistant_available() -> bool:
    try:
        importlib.import_module("transformers.models.gemma4_assistant")
        importlib.import_module("transformers.models.gemma4")
        return True
    except (ModuleNotFoundError, ImportError):
        return False


_HAS_GEMMA4_ASSISTANT = _gemma4_assistant_available()
_SKIP_REASON = (
    "transformers.models.gemma4_assistant not available "
    "(requires transformers>=5.8.0.dev with the gemma4_assistant module)."
)

pytestmark = pytest.mark.skipif(not _HAS_GEMMA4_ASSISTANT, reason=_SKIP_REASON)


# ---------------------------------------------------------------------------
# Tiny HF Gemma4 base + drafter builders
# ---------------------------------------------------------------------------
def _device_and_dtype():
    """Pick the device/dtype used by all real-model tests in this module.

    GPU + bf16 mirrors what the production recipe uses and exercises the
    bf16 autograd path. Falls back to CPU + fp32 when CUDA is absent.
    """
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def _dtype_str(dtype: torch.dtype) -> str:
    """Map ``torch.bfloat16`` -> ``"bfloat16"``, etc.; HF Gemma4Config wants this."""
    return str(dtype).rsplit(".", 1)[-1]


def _build_tiny_base(device: torch.device, dtype: torch.dtype):
    """Tiny Gemma4 base with 4 layers, 2 KV-shared (so layers 1-2 are 'store'
    layers for the drafter to consume). Layer-types alternate so both
    ``full_attention`` and ``sliding_attention`` end up in ``shared_kv_states``."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config, Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

    text_cfg = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        num_hidden_layers=4,
        num_kv_shared_layers=2,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        sliding_window=8,
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=0,
        enable_moe_block=False,
        use_double_wide_mlp=False,
        torch_dtype=_dtype_str(dtype),
    )
    cfg = Gemma4Config(text_config=text_cfg)
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    model = Gemma4ForConditionalGeneration(cfg).to(device=device, dtype=dtype)
    model.eval()
    return model, text_cfg


def _build_tiny_drafter(base_text_cfg, device: torch.device, dtype: torch.dtype):
    """Tiny drafter (all KV-shared, set automatically by Gemma4AssistantConfig
    when ``num_kv_shared_layers`` is 0). ``backbone_hidden_size`` matches the
    base's text hidden size."""
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4_assistant.configuration_gemma4_assistant import (
        Gemma4AssistantConfig,
    )

    from nemo_automodel.components.models.gemma4_drafter.model import Gemma4DrafterForCausalLM

    draft_text = Gemma4TextConfig(
        vocab_size=base_text_cfg.vocab_size,
        hidden_size=24,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        num_hidden_layers=2,
        intermediate_size=48,
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
        # Transformers forces the last layer to full attention, so the sliding layer comes first.
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=8,
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=0,
        enable_moe_block=False,
        use_double_wide_mlp=False,
        torch_dtype=_dtype_str(dtype),
    )
    cfg = Gemma4AssistantConfig(
        text_config=draft_text,
        backbone_hidden_size=base_text_cfg.hidden_size,
    )
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    model = Gemma4DrafterForCausalLM(cfg).to(device=device, dtype=dtype)
    model.eval()
    return model, draft_text


@pytest.fixture(scope="module")
def device_and_dtype():
    return _device_and_dtype()


@pytest.fixture
def composite(device_and_dtype):
    """Fresh ``Gemma4WithDrafter`` over tiny real HF sub-models, on the
    selected device + dtype. Re-instantiated each test so gradients don't leak."""
    device, dtype = device_and_dtype
    torch.manual_seed(0)
    base, base_text_cfg = _build_tiny_base(device, dtype)
    drafter, draft_text_cfg = _build_tiny_drafter(base_text_cfg, device, dtype)
    composite = Gemma4WithDrafter(
        base,
        drafter,
        drafter_loss_weight=0.5,
        drafter_num_steps=1,
    )
    return composite, base_text_cfg, draft_text_cfg, device, dtype


def _input_ids(base_text_cfg, device: torch.device, batch=1, seq=4):
    return torch.randint(0, base_text_cfg.vocab_size, (batch, seq), device=device)


# ---------------------------------------------------------------------------
# Forward + output dataclass
# ---------------------------------------------------------------------------
class TestCompositeForward:
    def test_output_is_gemma4_joint_output(self, composite):
        comp, base_text_cfg, draft_text_cfg, device, dtype = composite
        ids = _input_ids(base_text_cfg, device, batch=1, seq=4)
        out = comp(input_ids=ids)

        assert isinstance(out, Gemma4JointOutput)
        assert out.logits.shape == (1, 4, base_text_cfg.vocab_size)
        assert out.logits.dtype == dtype
        assert isinstance(out.drafter_logits, list)
        assert len(out.drafter_logits) == 1
        assert out.drafter_logits[0].shape == (1, 4, draft_text_cfg.vocab_size)
        assert out.drafter_logits[0].dtype == dtype
        assert out.drafter_loss_weight == 0.5
        assert out.hidden_states is not None
        assert out.hidden_states[-1].shape == (1, 4, base_text_cfg.hidden_size)

    def test_drafter_pre_projection_input_is_concat_of_embed_and_previous_h_final(self, composite):
        """The composite must concatenate the base's input embeddings (via
        ``get_input_embeddings()``, which already applies the sqrt(H) scale in
        ``Gemma4TextScaledWordEmbedding``) with the base's final hidden state
        of the previous position along ``dim=-1``."""
        comp, base_text_cfg, _, device, _ = composite
        ids = _input_ids(base_text_cfg, device)

        captured = {}

        def hook(_module, args):
            captured["x"] = args[0].detach().clone()

        h = comp.drafter.pre_projection.register_forward_pre_hook(hook)
        try:
            out = comp(input_ids=ids)
        finally:
            h.remove()

        assert "x" in captured
        x = captured["x"]
        H_b = base_text_cfg.hidden_size
        assert x.shape == (1, 4, 2 * H_b)

        with torch.no_grad():
            expected_embed = comp.base.get_input_embeddings()(ids)
        h_final = out.hidden_states[-1].detach()
        torch.testing.assert_close(x[..., :H_b], expected_embed)
        torch.testing.assert_close(x[:, 1:, H_b:], h_final[:, :-1])
        assert not x[:, 0, H_b:].any()

    def test_drafter_receives_base_shared_kv_states(self, composite):
        """The composite must forward the base's ``shared_kv_states`` dict
        verbatim to the drafter (not detach, not flip keys, not drop a side)."""
        comp, base_text_cfg, _, device, _ = composite
        ids = _input_ids(base_text_cfg, device)

        captured = {}
        original_forward = comp.drafter.forward

        def wrapped(**kwargs):
            captured["shared_kv_states"] = kwargs.get("shared_kv_states")
            return original_forward(**kwargs)

        comp.drafter.forward = wrapped  # type: ignore[assignment]
        try:
            comp(input_ids=ids)
        finally:
            comp.drafter.forward = original_forward  # type: ignore[assignment]

        shared_kv = captured["shared_kv_states"]
        assert shared_kv is not None
        # Both layer types are present because the base has both layer kinds.
        assert set(shared_kv.keys()) == {"full_attention", "sliding_attention"}
        for layer_type in ("full_attention", "sliding_attention"):
            k, v = shared_kv[layer_type]
            assert k.requires_grad, f"{layer_type} K must keep requires_grad"
            assert v.requires_grad, f"{layer_type} V must keep requires_grad"

    def test_raises_when_input_ids_missing(self, composite):
        comp, *_ = composite
        with pytest.raises(ValueError, match="input_ids"):
            comp(input_ids=None)

    def test_drafter_num_steps_validates_range(self, device_and_dtype):
        """K < 1 raises ValueError; K >= 1 is supported (1 = single-step, >1 = multi-step recurrence)."""
        device, dtype = device_and_dtype
        torch.manual_seed(0)
        base, base_text_cfg = _build_tiny_base(device, dtype)
        drafter, _ = _build_tiny_drafter(base_text_cfg, device, dtype)
        # K=0 (or any value below 1) is invalid and must be rejected.
        with pytest.raises(ValueError, match="drafter_num_steps"):
            Gemma4WithDrafter(base, drafter, drafter_num_steps=0)
        # K>=2 is the multi-step recurrent path (per the Gemma 4 drafter
        # tech report) and is supported.
        comp = Gemma4WithDrafter(base, drafter, drafter_num_steps=2)
        assert comp.drafter_num_steps == 2


def _serve_drafter(
    comp: Gemma4WithDrafter,
    ids: torch.Tensor,
    num_steps: int,
    *,
    serving_backend: str = "hf",
    position_offset: int = 0,
) -> list[torch.Tensor]:
    """Draft from every prefix the way HF assisted generation and vLLM do.

    After the target sampled ``ids[:, i]`` from its hidden state at ``i - 1``, its KV cache ends at
    ``i - 1``. HF queries from position ``i`` over ``sliding_window + 1`` keys; vLLM queries from
    position ``i - 1`` over ``sliding_window`` keys across every draft round.

    Args:
        comp: ``Gemma4WithDrafter`` whose sub-models are used.
        ids: Tensor of shape ``[1, sequence]`` containing unpadded token ids.
        num_steps: Number of teacher-forced draft steps per prefix.
        serving_backend: ``"hf"`` or ``"vllm"`` serving contract to simulate.
        position_offset: RoPE offset added when comparing unpadded serving to implicit left-padding.

    Returns:
        List of ``num_steps`` tensors, each of shape ``[sequence - 1, vocab]``; row ``i - 1`` is
        drafted from token ``i``, with ``NaN`` past the teacher-forced tail.
    """
    from transformers.models.gemma4_assistant.modeling_gemma4_assistant import Gemma4AssistantForCausalLM

    hf_drafter = Gemma4AssistantForCausalLM(comp.drafter.config).to(device=ids.device, dtype=comp.drafter.dtype).eval()
    hf_drafter.load_state_dict(comp.drafter.state_dict())
    window = comp.drafter.config.get_text_config().sliding_window
    seq = ids.shape[1]
    base_pos = (
        torch.arange(seq, device=ids.device, dtype=torch.long).unsqueeze(0) + position_offset
        if position_offset
        else None
    )
    base_out = comp.base(input_ids=ids, position_ids=base_pos, output_hidden_states=True, return_shared_kv_states=True)
    embed = comp.base.get_input_embeddings()
    steps = [torch.full((seq - 1, embed.weight.shape[0]), float("nan"), device=ids.device) for _ in range(num_steps)]
    for i in range(1, seq):
        start = max(0, i - window) if serving_backend == "vllm" else 0
        kv = {
            name: tuple(state[:, :, (start if name == "sliding_attention" else 0) : i] for state in states)
            for name, states in base_out.shared_kv_states.items()
        }
        hidden = base_out.hidden_states[-1][:, i - 1 : i]
        q_pos = position_offset + (i - 1 if serving_backend == "vllm" else i)
        query_pos = torch.tensor([[q_pos]], device=ids.device)
        for k in range(min(num_steps, seq - i)):
            out = hf_drafter(
                inputs_embeds=torch.cat([embed(ids[:, i + k : i + k + 1]), hidden], dim=-1),
                position_ids=query_pos,
                shared_kv_states=kv,
            )
            steps[k][i - 1] = out.logits[0, 0].float()
            hidden = out.last_hidden_state
    return steps


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
@pytest.mark.parametrize("padding", [0, 3])
def test_training_forward_matches_serving(device_and_dtype, attn_implementation, padding):
    """Every draft step sees the token, hidden state, position and target KV that it gets when served."""
    device, dtype = device_and_dtype
    torch.manual_seed(0)
    base, base_text_cfg = _build_tiny_base(device, dtype)
    drafter, _ = _build_tiny_drafter(base_text_cfg, device, dtype)
    drafter.set_attn_implementation(attn_implementation)
    comp = Gemma4WithDrafter(base, drafter, drafter_num_steps=3)
    text_config = drafter.config.get_text_config()
    assert text_config.layer_types == ["sliding_attention", "full_attention"]
    seq = 14
    assert seq > text_config.sliding_window + 2  # some keys fall outside the window
    ids = _input_ids(base_text_cfg, device, seq=seq)
    batch, mask = ids, None
    if padding:
        batch = torch.cat([ids, ids.new_zeros(1, padding)], dim=1)
        mask = torch.cat([torch.ones_like(ids), ids.new_zeros(1, padding)], dim=1)

    with torch.no_grad():
        trained = comp(input_ids=batch, attention_mask=mask).drafter_logits
        served = _serve_drafter(comp, ids, num_steps=3)

    tolerance = {} if dtype == torch.float32 else {"atol": 5e-2, "rtol": 5e-2}
    assert len(trained) == len(served) == 3
    for k, (train_logits, serve_logits) in enumerate(zip(trained, served)):
        valid = seq - 1 - k
        assert torch.isfinite(train_logits).all()
        torch.testing.assert_close(train_logits[0, 1 : 1 + valid].float(), serve_logits[:valid], **tolerance)


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
@pytest.mark.parametrize("padding_mode", ["none", "right", "left", "left_explicit_pos"])
def test_vllm_training_forward_matches_serving(
    device_and_dtype: tuple[torch.device, torch.dtype],
    attn_implementation: str,
    padding_mode: str,
) -> None:
    device, dtype = device_and_dtype
    torch.manual_seed(0)
    base, base_text_cfg = _build_tiny_base(device, dtype)
    drafter, _ = _build_tiny_drafter(base_text_cfg, device, dtype)
    drafter.set_attn_implementation(attn_implementation)
    comp = Gemma4WithDrafter(base, drafter, drafter_num_steps=3, serving_backend="vllm")
    seq = 14
    assert seq > drafter.config.get_text_config().sliding_window + 2
    ids = _input_ids(base_text_cfg, device, seq=seq)
    pad, offset, position_offset = 3, 0, 0
    batch, mask, pos = ids, None, None
    if padding_mode == "right":
        batch = torch.cat([ids, ids.new_zeros(1, pad)], dim=1)
        mask = torch.cat([torch.ones_like(ids), ids.new_zeros(1, pad)], dim=1)
    elif padding_mode in ("left", "left_explicit_pos"):
        offset = pad
        batch = torch.cat([ids.new_zeros(1, pad), ids], dim=1)
        mask = torch.cat([ids.new_zeros(1, pad), torch.ones_like(ids)], dim=1)
        if padding_mode == "left_explicit_pos":
            pos = (mask.cumsum(dim=-1) - 1).clamp_min(0)
        else:
            position_offset = pad

    with torch.no_grad():
        trained = comp(input_ids=batch, attention_mask=mask, position_ids=pos).drafter_logits
        served = _serve_drafter(comp, ids, num_steps=3, serving_backend="vllm", position_offset=position_offset)

    tolerance = {} if dtype == torch.float32 else {"atol": 5e-2, "rtol": 5e-2}
    assert len(trained) == len(served) == 3
    for k, (train_logits, serve_logits) in enumerate(zip(trained, served, strict=True)):
        valid = seq - 1 - k
        assert torch.isfinite(train_logits).all()
        torch.testing.assert_close(
            train_logits[0, offset + 1 : offset + 1 + valid].float(), serve_logits[:valid], **tolerance
        )


@pytest.mark.parametrize("accepted_drafts", [0, 1])
def test_vllm_training_matches_post_rejection_cache_rollback(
    device_and_dtype: tuple[torch.device, torch.dtype],
    accepted_drafts: int,
) -> None:
    from transformers.models.gemma4_assistant.modeling_gemma4_assistant import Gemma4AssistantForCausalLM

    device, dtype = device_and_dtype
    torch.manual_seed(0)
    base, base_text_cfg = _build_tiny_base(device, dtype)
    drafter, _ = _build_tiny_drafter(base_text_cfg, device, dtype)
    num_steps = 3
    comp = Gemma4WithDrafter(base, drafter, drafter_num_steps=num_steps, serving_backend="vllm")
    hf_drafter = Gemma4AssistantForCausalLM(drafter.config).to(device=device, dtype=dtype).eval()
    hf_drafter.load_state_dict(drafter.state_dict())

    window = drafter.config.get_text_config().sliding_window
    t_next = window + 1 + accepted_drafts
    accepted_seq = _input_ids(base_text_cfg, device, seq=t_next + num_steps)
    speculative_seq = accepted_seq[:, : window + num_steps + 1].clone()
    speculative_seq[:, t_next:] = (speculative_seq[:, t_next:] + 7) % base_text_cfg.vocab_size

    with torch.no_grad():
        spec_base_out = base(input_ids=speculative_seq, output_hidden_states=True, return_shared_kv_states=True)
        start = max(0, t_next - window)
        rolled_back_kv = {
            name: tuple(state[:, :, (start if name == "sliding_attention" else 0) : t_next] for state in states)
            for name, states in spec_base_out.shared_kv_states.items()
        }
        hidden = spec_base_out.hidden_states[-1][:, t_next - 1 : t_next]
        query_pos = torch.tensor([[t_next - 1]], device=device)
        embed = base.get_input_embeddings()
        trained = comp(input_ids=accepted_seq).drafter_logits
        tolerance = {} if dtype == torch.float32 else {"atol": 5e-2, "rtol": 5e-2}
        for k in range(num_steps):
            out = hf_drafter(
                inputs_embeds=torch.cat([embed(accepted_seq[:, t_next + k : t_next + k + 1]), hidden], dim=-1),
                position_ids=query_pos,
                shared_kv_states=rolled_back_kv,
            )
            torch.testing.assert_close(trained[k][0, t_next].float(), out.logits[0, 0].float(), **tolerance)
            hidden = out.last_hidden_state


def test_drafter_logits_do_not_depend_on_later_tokens(composite):
    """A drafter that sees the token it must predict trains to a low loss and drafts badly when served."""
    comp, base_text_cfg, _, device, _ = composite
    ids = _input_ids(base_text_cfg, device, seq=12)
    changed = ids.clone()
    changed[:, 7:] = (changed[:, 7:] + 1) % base_text_cfg.vocab_size
    with torch.no_grad():
        expected = comp(input_ids=ids).drafter_logits[0]
        actual = comp(input_ids=changed).drafter_logits[0]
    torch.testing.assert_close(actual[:, :7], expected[:, :7])
    assert not torch.allclose(actual[:, 7:], expected[:, 7:])


@pytest.mark.parametrize("serving_backend", ["hf", "vllm"])
def test_left_padding_keeps_drafter_loss_and_gradients_finite(device_and_dtype, serving_backend):
    """Queries that see no real target KV must not turn the softmax into NaN."""
    device, dtype = device_and_dtype
    torch.manual_seed(0)
    base, base_text_cfg = _build_tiny_base(device, dtype)
    drafter, _ = _build_tiny_drafter(base_text_cfg, device, dtype)
    drafter.set_attn_implementation("sdpa")
    comp = Gemma4WithDrafter(base, drafter, drafter_num_steps=2, serving_backend=serving_backend)
    ids = _input_ids(base_text_cfg, device, seq=6)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1]], device=device)
    drafter_logits = comp(input_ids=ids, attention_mask=mask).drafter_logits
    loss = sum(step_logits.float().logsumexp(-1).sum() for step_logits in drafter_logits)
    loss.backward()
    assert all(torch.isfinite(step_logits).all() for step_logits in drafter_logits)
    assert drafter.post_projection.weight.grad is not None and torch.any(drafter.post_projection.weight.grad != 0)
    assert all(torch.isfinite(p.grad).all() for p in comp.parameters() if p.grad is not None)


def test_vllm_sliding_window_backward_zeros_evicted_key_gradient(
    device_and_dtype: tuple[torch.device, torch.dtype],
) -> None:
    device, dtype = device_and_dtype
    torch.manual_seed(0)
    _, base_text_cfg = _build_tiny_base(device, dtype)
    drafter, _ = _build_tiny_drafter(base_text_cfg, device, dtype)
    window = drafter.config.get_text_config().sliding_window
    seq = window + 2
    inputs_embeds = torch.randn(1, seq, 2 * base_text_cfg.hidden_size, device=device, dtype=dtype)
    full_k = torch.randn(1, 1, seq, 16, device=device, dtype=dtype)
    full_v = torch.randn(1, 1, seq, 16, device=device, dtype=dtype)
    slide_k = torch.randn(1, 1, seq, 16, device=device, dtype=dtype)

    for backend, expect_key0_grad in (("vllm", False), ("hf", True)):
        slide_v = torch.randn(1, 1, seq, 16, device=device, dtype=dtype, requires_grad=True)
        drafter.zero_grad(set_to_none=True)
        drafter.serving_backend = backend
        kv = {"full_attention": (full_k, full_v), "sliding_attention": (slide_k, slide_v)}
        drafter(inputs_embeds=inputs_embeds, shared_kv_states=kv).logits[0, window + 1].float().sum().backward()
        assert slide_v.grad is not None
        assert bool(torch.any(slide_v.grad[:, :, 0] != 0)) is expect_key0_grad
        assert torch.any(slide_v.grad[:, :, 1 : window + 1] != 0)
        assert not torch.any(slide_v.grad[:, :, window + 1 :] != 0)


def test_drafter_rejects_attention_without_an_explicit_mask(composite):
    comp, base_text_cfg, _, device, _ = composite
    comp.drafter.config.get_text_config()._attn_implementation = "flash_attention_2"
    with pytest.raises(NotImplementedError, match="flash_attention_2"):
        comp(input_ids=_input_ids(base_text_cfg, device))


def test_ordered_drafter_trains_on_full_vocabulary_logits(device_and_dtype):
    """Issue #4022: a drafter with the ordered-embedding head yields the plain full-vocabulary logits."""
    import copy

    from nemo_automodel.components.models.gemma4_drafter.model import Gemma4DrafterForCausalLM

    device, dtype = device_and_dtype
    torch.manual_seed(0)
    base, base_text_cfg = _build_tiny_base(device, dtype)
    plain, _ = _build_tiny_drafter(base_text_cfg, device, dtype)
    ordered_cfg = copy.deepcopy(plain.config)
    ordered_cfg.use_ordered_embeddings = True
    ordered_cfg.num_centroids = 4
    ordered_cfg.centroid_intermediate_top_k = 1
    ordered = Gemma4DrafterForCausalLM(ordered_cfg).to(device=device, dtype=dtype).eval()
    missing, unexpected = ordered.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(key.startswith("masked_embedding.") for key in missing)

    ids = _input_ids(base_text_cfg, device, seq=6)
    with torch.no_grad():
        expected = Gemma4WithDrafter(base, plain)(input_ids=ids).drafter_logits[0]
        actual = Gemma4WithDrafter(base, ordered)(input_ids=ids).drafter_logits[0]
    torch.testing.assert_close(actual, expected)


def test_ordered_drafter_backward_matches_full_vocabulary_head(device_and_dtype):
    """Issue #4022: a target outside the selected centroid cluster gets the full-vocabulary gradient."""
    import copy

    from nemo_automodel.components.models.gemma4_drafter.model import Gemma4DrafterForCausalLM

    device, dtype = device_and_dtype
    torch.manual_seed(0)
    base, base_text_cfg = _build_tiny_base(device, dtype)
    plain, _ = _build_tiny_drafter(base_text_cfg, device, dtype)
    ordered_cfg = copy.deepcopy(plain.config)
    ordered_cfg.use_ordered_embeddings = True
    ordered_cfg.num_centroids = 4
    ordered_cfg.centroid_intermediate_top_k = 1
    ordered = Gemma4DrafterForCausalLM(ordered_cfg).to(device=device, dtype=dtype).eval()
    ordered.load_state_dict(plain.state_dict(), strict=False)
    vocab = base_text_cfg.vocab_size
    with torch.no_grad():
        ordered.masked_embedding.token_ordering.copy_(torch.arange(vocab, device=device))

    head_inputs = []
    ordered.masked_embedding.register_forward_hook(lambda _m, args, _out: head_inputs.append(args[0].detach()))
    ids = _input_ids(base_text_cfg, device, seq=6)
    plain_logits = Gemma4WithDrafter(base, plain)(input_ids=ids).drafter_logits[0]
    ordered_logits = Gemma4WithDrafter(base, ordered)(input_ids=ids).drafter_logits[0]

    # With top-1 of 4 clusters over an identity token ordering, cluster c holds tokens [16c, 16c + 16).
    hidden = head_inputs[0]
    picked = ordered.masked_embedding.centroids(hidden).argmax(-1)
    cluster_size = vocab // ordered_cfg.num_centroids
    targets = ((picked + 1) % ordered_cfg.num_centroids) * cluster_size
    assert not (targets // cluster_size == picked).any()

    loss = torch.nn.functional.cross_entropy
    loss(plain_logits.float().flatten(0, 1), targets.flatten()).backward()
    loss(ordered_logits.float().flatten(0, 1), targets.flatten()).backward()
    expected_grad = plain.model.embed_tokens.weight.grad
    actual_grad = ordered.model.embed_tokens.weight.grad
    assert ordered.lm_head.weight is ordered.model.embed_tokens.weight
    torch.testing.assert_close(actual_grad, expected_grad)
    target_rows = targets.unique()
    assert actual_grad[target_rows].abs().sum(-1).gt(0).all()


# ---------------------------------------------------------------------------
# Gradient flow on a joint loss — the most failure-prone path. Both losses
# must reach the parameters the plan promises will be trained.
# ---------------------------------------------------------------------------
class TestCompositeGradientFlow:
    def test_drafter_loss_reaches_drafter_params(self, composite):
        comp, base_text_cfg, _, device, _ = composite
        ids = _input_ids(base_text_cfg, device)
        out = comp(input_ids=ids)
        out.drafter_logits[0].float().sum().backward()

        # pre_projection is the drafter's signature input-side layer for joint
        # training: it consumes ``cat(base.embed, base.h_final)`` and projects
        # to drafter hidden, so any gradient from the drafter logits MUST land
        # here. (``post_projection`` is the recurrent output layer used only
        # for multi-step drafter chains; we run ``drafter_num_steps=1`` so it
        # is not on the loss path and intentionally receives no gradient.)
        assert comp.drafter.pre_projection.weight.grad is not None
        assert torch.any(comp.drafter.pre_projection.weight.grad != 0)

        # Also confirm at least one drafter decoder body weight (q_proj) is
        # being trained -- catches the failure mode where pre_projection sees
        # gradient but the body is detached for some reason.
        seen_body = False
        for name, p in comp.drafter.named_parameters():
            if ".q_proj." in name and p.grad is not None and torch.any(p.grad != 0):
                seen_body = True
                break
        assert seen_body, "Drafter loss did not reach any drafter decoder q_proj weight"

    def test_drafter_loss_reaches_base_kv_store_layers(self, composite):
        """The drafter loss must propagate through ``shared_kv_states`` back
        into at least one of the base's K/V projection weights for *each*
        ``layer_type`` (the 'store' layer index is picked by HF's KV-share
        logic, so we search across all base k_proj/v_proj weights)."""
        comp, base_text_cfg, _, device, _ = composite
        ids = _input_ids(base_text_cfg, device)
        out = comp(input_ids=ids)
        out.drafter_logits[0].float().sum().backward()

        seen_k = False
        seen_v = False
        for name, p in comp.base.named_parameters():
            if p.grad is None or not torch.any(p.grad != 0):
                continue
            if ".k_proj." in name:
                seen_k = True
            if ".v_proj." in name:
                seen_v = True
        assert seen_k, "Drafter loss did not reach any base k_proj weight"
        assert seen_v, "Drafter loss did not reach any base v_proj weight"

    def test_drafter_loss_reaches_base_embed_tokens(self, composite):
        comp, base_text_cfg, _, device, _ = composite
        ids = _input_ids(base_text_cfg, device)
        out = comp(input_ids=ids)
        out.drafter_logits[0].float().sum().backward()

        embed_grad = comp.base.get_input_embeddings().weight.grad
        assert embed_grad is not None, "base embed_tokens has no gradient from drafter loss"
        assert torch.any(embed_grad != 0), "base embed_tokens gradient is all zeros from drafter loss"

    def test_base_loss_reaches_base_params(self, composite):
        comp, base_text_cfg, _, device, _ = composite
        ids = _input_ids(base_text_cfg, device)
        out = comp(input_ids=ids)
        out.logits.float().sum().backward()

        # Find any base body weight that received a non-zero gradient. We
        # look at q_proj across layers since every layer has one.
        seen = False
        for name, p in comp.base.named_parameters():
            if ".q_proj." in name and p.grad is not None and torch.any(p.grad != 0):
                seen = True
                break
        assert seen, "Base loss did not reach any base q_proj weight"

    def test_joint_loss_routes_to_both_branches(self, composite):
        """A single backward pass on ``L_base + lambda*L_drafter`` must populate
        gradients on both base body params and drafter projection params."""
        comp, base_text_cfg, _, device, _ = composite
        ids = _input_ids(base_text_cfg, device)
        out = comp(input_ids=ids)
        loss = out.logits.float().sum() + out.drafter_loss_weight * out.drafter_logits[0].float().sum()
        loss.backward()

        # Drafter pre_projection is the only place the drafter loss can land
        # without help from the base, so it's a clean drafter-side signal.
        assert comp.drafter.pre_projection.weight.grad is not None
        assert torch.any(comp.drafter.pre_projection.weight.grad != 0)

        # Base side: any q_proj weight grad is enough.
        seen_base = False
        for name, p in comp.base.named_parameters():
            if ".q_proj." in name and p.grad is not None and torch.any(p.grad != 0):
                seen_base = True
                break
        assert seen_base


# ---------------------------------------------------------------------------
# Construction guards — exercise ``Gemma4WithDrafter.from_pretrained`` without
# loading any real weights from disk by monkey-patching the NeMoAuto loaders.
# ---------------------------------------------------------------------------
class TestCompositeGuards:
    def test_pp_config_rejected(self):
        with pytest.raises(ValueError, match="Pipeline parallelism"):
            Gemma4WithDrafter.from_pretrained(
                base_path="ignored",
                drafter_path="ignored",
                pipeline_config=object(),
            )

    def test_peft_config_rejected(self):
        with pytest.raises(NotImplementedError, match="PEFT"):
            Gemma4WithDrafter.from_pretrained(
                base_path="ignored",
                drafter_path="ignored",
                peft_config={"foo": "bar"},
            )

    def test_missing_paths_rejected(self):
        with pytest.raises(ValueError, match="base_path"):
            Gemma4WithDrafter.from_pretrained(drafter_path="x")
        with pytest.raises(ValueError, match="drafter_path"):
            Gemma4WithDrafter.from_pretrained(base_path="x")

    def test_pretrained_alias_forwarded_as_base_path(self, monkeypatch, device_and_dtype):
        """``pretrained_model_name_or_path`` is accepted as an alias for
        ``base_path`` so the recipe's ``_get_model_name`` (which reads
        ``cfg.model.pretrained_model_name_or_path``) keeps finding the
        processor without splitting the joint config into two paths."""
        device, dtype = device_and_dtype
        captured: dict = {}

        torch.manual_seed(0)
        base, base_text_cfg = _build_tiny_base(device, dtype)
        drafter, _ = _build_tiny_drafter(base_text_cfg, device, dtype)

        def _fake_image_load(path, **kwargs):
            captured["base_path"] = path
            return base

        def _fake_causal_load(path, **kwargs):
            captured["drafter_path"] = path
            return drafter

        from nemo_automodel._transformers import auto_model as _auto

        monkeypatch.setattr(_auto.NeMoAutoModelForImageTextToText, "from_pretrained", _fake_image_load)
        monkeypatch.setattr(_auto.NeMoAutoModelForCausalLM, "from_pretrained", _fake_causal_load)

        composite = Gemma4WithDrafter.from_pretrained(
            pretrained_model_name_or_path="alias-path",
            drafter_path="drafter-x",
        )
        assert captured == {"base_path": "alias-path", "drafter_path": "drafter-x"}
        assert isinstance(composite, Gemma4WithDrafter)


# ---------------------------------------------------------------------------
# save_pretrained dispatch
# ---------------------------------------------------------------------------
class TestSavePretrained:
    def test_save_pretrained_writes_two_subdirs(self, composite, tmp_path):
        comp, *_ = composite
        ckpt = MagicMock()
        comp.save_pretrained(str(tmp_path), checkpointer=ckpt)

        # Two save_model calls -- one per sub-module under the right sub-path.
        assert ckpt.save_model.call_count == 2
        seen_paths = sorted(call.kwargs["weights_path"] for call in ckpt.save_model.call_args_list)
        assert seen_paths == [
            os.path.join(str(tmp_path), "base"),
            os.path.join(str(tmp_path), "drafter"),
        ]

        # The base receives ``self.base``; the drafter receives ``self.drafter``.
        models_passed = {call.kwargs["model"] for call in ckpt.save_model.call_args_list}
        assert comp.base in models_passed
        assert comp.drafter in models_passed

    def test_save_pretrained_requires_checkpointer(self, composite, tmp_path):
        comp, *_ = composite
        with pytest.raises(ValueError, match="checkpointer"):
            comp.save_pretrained(str(tmp_path))
