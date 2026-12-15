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

"""CPU smoke test for the Uno dLLM training path.

The full ``DiffusionLMSFTRecipe`` loop is CUDA-only, so this drives the same per-step sequence the recipe
runs — ``UnoStrategy.pre_step`` (uniform noise, curriculum block size) then ``forward_backward`` (token-gated
LoRA over the ``[x_t | x_0]`` forward, total-variation loss, backward) — against a hermetically constructed
tiny Qwen3 with Automodel LoRA. The GPU counterpart is ``tests/functional_tests/dllm/L2_DLLM_Uno_Smoke.sh``.
"""

import types

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules
from nemo_automodel.recipes.dllm.strategy import get_dllm_strategy

VOCAB = 128
SEQ_LEN = 24
BATCH = 2
DLLM_CFG = {
    "mode": "uno",
    "mask_token_id": VOCAB - 1,
    "block_curriculum": {
        "tokens_per_step": BATCH * SEQ_LEN,
        "stages": [
            {"block_size": 2, "tokens": 3 * BATCH * SEQ_LEN},
            {"block_size": 4, "tokens": 3 * BATCH * SEQ_LEN},
        ],
    },
}


def _tiny_lora_model() -> Qwen3ForCausalLM:
    """Build a 2-layer randomly-initialised Qwen3 with LoRA on every projection, no network access."""
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=2 * SEQ_LEN,
        attn_implementation="sdpa",
    )
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(config)
    apply_lora_to_linear_modules(model, PeftConfig(target_modules=["*_proj"], dim=4, alpha=64, use_triton=False))
    return model


def _recipe(model, loss_fn, step: int, seed: int):
    """A stand-in for ``DiffusionLMSFTRecipe`` exposing what ``UnoStrategy`` reads per step."""

    def apply_corruption(input_ids, loss_mask, microbatch_idx=0):
        return recipe.dllm_strategy.apply_corruption(
            input_ids,
            loss_mask,
            DLLM_CFG["mask_token_id"],
            eps=1e-3,
            block_size=None,
            half_life_ratio=None,
            generator=torch.Generator().manual_seed(seed),
        )

    recipe = types.SimpleNamespace(
        dist_env=types.SimpleNamespace(device=torch.device("cpu")),
        model_parts=[model],
        distributed_config=types.SimpleNamespace(defer_fsdp_grad_sync=True, autocast_dtype=None),
        te_quantization=None,
        device_mesh=None,
        dllm_loss_fn=loss_fn,
        _dllm_loss_buffer=[],
        _get_dp_group_size=lambda include_cp=True: 1.0,
        step_scheduler=types.SimpleNamespace(step=step),
        _apply_corruption=apply_corruption,
    )
    return recipe


def _batch() -> dict:
    """Return a batch with ``input_ids`` and ``loss_mask`` of shape ``[batch, sequence]``; the first third is prompt."""
    torch.manual_seed(1)
    input_ids = torch.randint(0, VOCAB - 1, (BATCH, SEQ_LEN))
    loss_mask = torch.zeros(BATCH, SEQ_LEN, dtype=torch.long)
    loss_mask[:, SEQ_LEN // 3 :] = 1
    return {"input_ids": input_ids, "loss_mask": loss_mask}


def _train_step(strategy, loss_fn, model, step: int, seed: int) -> float:
    """Run one optimizer step's worth of the recipe: ``pre_step`` then ``forward_backward``; return the loss."""
    recipe = _recipe(model, loss_fn, step, seed)
    recipe.dllm_strategy = strategy
    batch = _batch()
    num_noise, _ = strategy.pre_step(recipe, [batch])
    loss_buffer = []
    strategy.forward_backward(recipe, 0, batch, loss_buffer=loss_buffer, num_diffusion_tokens=num_noise, num_batches=1)
    return loss_buffer[0].item()


def test_uno_step_trains_only_the_lora_adapter():
    """Noise -> gated forward -> TV loss -> backward must give finite gradients on LoRA weights only."""
    strategy = get_dllm_strategy("uno")
    loss_fn = strategy.create_loss_fn(DLLM_CFG)
    model = _tiny_lora_model()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05)

    loss = _train_step(strategy, loss_fn, model, step=0, seed=0)
    assert torch.isfinite(torch.tensor(loss)) and loss > 0
    with_grad = {name for name, p in model.named_parameters() if p.grad is not None}
    assert with_grad and all("lora_" in name for name in with_grad)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_uno_loss_decreases_under_optimization():
    """With the noise held fixed, a few Adam steps on the adapter must drive the TV loss down."""
    strategy = get_dllm_strategy("uno")
    loss_fn = strategy.create_loss_fn(DLLM_CFG)
    model = _tiny_lora_model()
    base = {name: p.detach().clone() for name, p in model.named_parameters() if "lora_" not in name}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)

    losses = []
    for _ in range(12):
        optimizer.zero_grad()
        losses.append(_train_step(strategy, loss_fn, model, step=0, seed=0))
        optimizer.step()

    assert losses[-1] < losses[0], f"Uno TV loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert all(torch.equal(p, base[name]) for name, p in model.named_parameters() if "lora_" not in name)


def test_uno_curriculum_switches_block_size_across_steps():
    """``pre_step`` applies the curriculum: steps 0-2 use block size 2, steps from 3 on use block size 4."""
    strategy = get_dllm_strategy("uno")
    loss_fn = strategy.create_loss_fn(DLLM_CFG)
    model = _tiny_lora_model()
    seen = []
    for step in range(6):
        _train_step(strategy, loss_fn, model, step=step, seed=step)
        seen.append(strategy.block_size)
    assert seen == [2, 2, 2, 4, 4, 4]


@pytest.mark.parametrize("head_type", ["vanilla", "gated"])
def test_uno_plus_end_to_end_rectifier_confidence_skip_layers_and_export(tmp_path, head_type):
    """End-to-end Uno-Plus CPU smoke: skip-layer LoRA, rectifier, confidence head, metrics, and export."""
    import json

    from safetensors.torch import load_file

    from nemo_automodel.components.optim.optimizer import AdamWConfig, LRSchedulerConfig
    from nemo_automodel.recipes.dllm.uno_config import UnoHeadsAddon

    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=2 * SEQ_LEN,
        attn_implementation="sdpa",
    )
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(config)
    peft_cfg = PeftConfig(target_modules=["*_proj"], skip_layers="1", dim=4, alpha=64, use_triton=False)
    apply_lora_to_linear_modules(model, peft_cfg)

    # Layer 1 must be skipped; layer 0 must have LoRA adapters.
    lora_names = [name for name, _ in model.named_parameters() if "lora_" in name]
    assert lora_names
    assert all("layers.0." in name for name in lora_names)
    assert not any("layers.1." in name for name in lora_names)

    uno_plus_cfg = {
        "mode": "uno",
        "block_length": 4,
        "draft_window": 8,
        "loss_chunk_size": 8,
        "rectifier": {"head_type": head_type, "rank": 8, "seed": 42},
        "confidence": {"enabled": True, "alpha": 0.2, "with_rectifier": True, "detach_features": True, "seed": 42},
    }
    strategy = get_dllm_strategy("uno")
    loss_fn = strategy.create_loss_fn(uno_plus_cfg)

    registered_addons = []

    class _MockCheckpointer:
        def add_addon(self, addon):
            registered_addons.append(addon)

    opt_cfg = AdamWConfig(lr=1e-2, weight_decay=0.0)
    lr_cfg = LRSchedulerConfig(lr_decay_style="constant", init_lr=1e-2, lr_warmup_steps=0)
    step_sched = types.SimpleNamespace(step=0, max_steps=10, epoch_len=None, num_epochs=None)

    def apply_corruption(input_ids, loss_mask, microbatch_idx=0):
        return strategy.apply_corruption(
            input_ids,
            loss_mask,
            0,
            eps=1e-3,
            block_size=None,
            half_life_ratio=None,
            generator=torch.Generator().manual_seed(0),
        )

    recipe = types.SimpleNamespace(
        dist_env=types.SimpleNamespace(device=torch.device("cpu")),
        model_parts=[model],
        distributed_config=types.SimpleNamespace(defer_fsdp_grad_sync=True, autocast_dtype=None, cp_size=1, tp_size=1),
        peft_config=peft_cfg,
        tokenizer=types.SimpleNamespace(vocab_size=VOCAB),
        cfg=types.SimpleNamespace(optimizer=opt_cfg, lr_scheduler=lr_cfg, get=lambda *a, **k: None),
        te_quantization=None,
        device_mesh=None,
        mask_token_id=None,
        dllm_loss_fn=loss_fn,
        _dllm_loss_buffer=[],
        _get_dp_group_size=lambda include_cp=True: 1.0,
        _dp_allreduce=lambda tensor, include_cp=True: tensor,
        step_scheduler=step_sched,
        _apply_corruption=apply_corruption,
        checkpointer=_MockCheckpointer(),
    )
    strategy.setup_extra(recipe)
    assert len(registered_addons) == 1 and isinstance(registered_addons[0], UnoHeadsAddon)
    assert len(strategy.extra_model_parts()) == 1

    base_weights = {name: p.detach().clone() for name, p in model.named_parameters() if "lora_" not in name}
    lora_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)

    losses = []
    for step in range(8):
        step_sched.step = step
        lora_opt.zero_grad()
        batch = _batch()
        num_noise, _ = strategy.pre_step(recipe, [batch])
        loss_buffer = []
        strategy.forward_backward(
            recipe, 0, batch, loss_buffer=loss_buffer, num_diffusion_tokens=num_noise, num_batches=1
        )
        losses.append(loss_buffer[0].item())
        lora_opt.step()
        strategy.step_extra_optimizers()
        step_metrics = strategy.collect_step_metrics(recipe)
        assert "uno_accept_proxy_mean" in step_metrics
        assert "uno_tau" in step_metrics and step_metrics["uno_tau"] >= 1.0
        assert "uno_confidence_loss" in step_metrics
        assert 0 <= step_metrics["uno_recall_at_16"] <= 1
        assert 0 <= step_metrics["uno_confidence_abs_error"] <= 1
        assert step_metrics["uno_confidence_bias"] == pytest.approx(
            step_metrics["uno_confidence_pred_mean"] - step_metrics["uno_confidence_target_mean"], abs=1e-6
        )
        assert step_metrics["uno_block_size"] == 4.0

    assert losses[-1] < losses[0], f"Uno-Plus loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert all(torch.equal(p, base_weights[name]) for name, p in model.named_parameters() if "lora_" not in name)

    # Verify both training formats and the vanilla serving projection.
    export_dir = tmp_path / "model"
    registered_addons[0].pre_save(
        model_state=None,
        model_path=str(export_dir),
        consolidated_path=None,
        hf_metadata_dir=None,
        tokenizer=None,
        peft_config=peft_cfg,
        exported_tensor_names=(),
        fqn_to_file_index_mapping=None,
        fqn_to_dtype_mapping=None,
        original_model_path=None,
        v4_compatible=False,
        legacy_paramwrapper_layout=False,
        process_group=None,
    )
    rect_cfg = json.loads((export_dir / "rectifier_config.json").read_text())
    assert rect_cfg == {"type": head_type, "rank": 8, "vocab_size": VOCAB, "hidden_size": 32}
    rect_weights = load_file(str(export_dir / "rectifier_model.safetensors"))
    expected_keys = {"markov_w1.weight", "markov_w2.weight"}
    if head_type == "gated":
        expected_keys.update({"gate_proj.weight", "gate_proj.bias"})
    else:
        # The UNO serving loader computes candidate biases from the two embedding tables.
        previous = torch.tensor([1, 7])
        candidates = torch.tensor([2, 5, 11])
        bias = rect_weights["markov_w1.weight"][previous] @ rect_weights["markov_w2.weight"][candidates].T
        trained = recipe.uno_aux_state.aux_heads.rectifier.compute_step_bias(previous, torch.zeros(2, 32))
        torch.testing.assert_close(bias, trained[:, candidates])
    assert set(rect_weights) == expected_keys

    conf_cfg = json.loads((export_dir / "confidence_config.json").read_text())
    assert conf_cfg["input_dim"] == 40 and conf_cfg["with_rectifier"] is True
    conf_weights = load_file(str(export_dir / "confidence_model.safetensors"))
    assert set(conf_weights.keys()) == {"proj.weight", "proj.bias"}

    # Verify UnoAuxTrainingState round-trip preserves exact weights and reset marker.
    state = recipe.uno_aux_state
    state.last_reset_step = 4
    path = tmp_path / "uno_aux_state.pt"
    torch.save(state.state_dict(), path)
    expected = torch.load(path, weights_only=True)
    with torch.no_grad():
        for param in strategy.extra_model_parts()[0].parameters():
            param.zero_()
    state.last_reset_step = None
    state.optimizers[0].state.clear()
    state.lr_schedulers[0].step(1)
    state.load_state_dict(torch.load(path, weights_only=True))
    assert state.last_reset_step == 4
    assert expected["optimizers"][0]["state"]
    restored = state.state_dict()
    torch.testing.assert_close(restored["aux_heads"], expected["aux_heads"], rtol=0, atol=0)
    torch.testing.assert_close(restored["optimizers"][0]["state"], expected["optimizers"][0]["state"], rtol=0, atol=0)
    assert restored["lr_schedulers"] == expected["lr_schedulers"]
