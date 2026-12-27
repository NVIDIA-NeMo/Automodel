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

"""BF16 parity with the released Transformers Mistral Large 4 and Pixtral implementations."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pytest
import torch
from transformers.models.mistral_large4 import configuration_mistral_large4, modeling_mistral_large4
from transformers.models.pixtral import PixtralVisionConfig, PixtralVisionModel

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.mistral_large4.config import MistralLarge4Config
from nemo_automodel.components.models.mistral_large4.model import MistralLarge4ForCausalLM
from nemo_automodel.components.models.mistral_large4.rope_utils import FP32LayerNorm, MistralLarge4RMSNorm
from nemo_automodel.components.models.mistral_large4.vision import (
    MistralLarge4PatchMerger,
    MistralLarge4VisionAdapter,
    MistralLarge4VisionConfig,
    MistralLarge4VisionEncoder,
)

LAYERS = 8
NOPE = [i % 4 == 3 for i in range(LAYERS)]
INDEXERS = ["full", "full", "shared", "full", "full", "shared", "shared", "full"]
SHAPE = dict(
    vocab_size=97,
    hidden_size=64,
    intermediate_size=96,
    moe_intermediate_size=48,
    num_hidden_layers=LAYERS,
    num_attention_heads=4,
    n_routed_experts=4,
    num_experts_per_tok=2,
    kv_lora_rank=16,
    qk_rope_head_dim=8,
    qk_nope_head_dim=8,
    v_head_dim=8,
    index_topk=6,
    index_head_dim=16,
    index_n_heads=2,
    kv_source_layers=[0, 1, 2, 3, 4, 5, 6, 3],
)
# 160 tokens span two 128-query indexer chunks; top-6 makes most selections sparse.
TOKENS = 160
DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="fused SDPA kernels need CUDA")
    ),
]


@pytest.fixture
def stable_reference_topk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Break exact reference top-k ties by ascending key, as the native selector does.

    Indexer scores are sums of ReLU terms and are often exactly zero; torch.topk
    orders equal values arbitrarily, which would make the selected sets differ.
    """
    forward = modeling_mistral_large4.MistralLarge4TextIndexer.forward

    def stable_topk(
        scores: torch.Tensor, k: int, dim: int = -1, largest: bool = True, sorted: bool = True
    ) -> torch.return_types.topk:
        values, indices = scores.sort(dim=dim, descending=largest, stable=True)
        return torch.return_types.topk((values.narrow(dim, 0, k), indices.narrow(dim, 0, k)))

    def indexer_forward(self: torch.nn.Module, *args: torch.Tensor, **kwargs: torch.Tensor) -> torch.Tensor:
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "topk", stable_topk)
            return forward(self, *args, **kwargs)

    monkeypatch.setattr(modeling_mistral_large4.MistralLarge4TextIndexer, "forward", indexer_forward)


def text_pair(
    *, dense_layers: int, device: str, index_topk: int = SHAPE["index_topk"]
) -> tuple[modeling_mistral_large4.MistralLarge4TextModel, torch.nn.Linear, MistralLarge4ForCausalLM]:
    """Build the reference text model, its head and the native model with identical BF16 weights."""
    shape = {**SHAPE, "index_topk": index_topk}
    reference_config = configuration_mistral_large4.MistralLarge4TextConfig(
        **shape,
        num_key_value_heads=4,
        first_k_dense_replace=dense_layers,
        no_rope_layers=[int(not nope) for nope in NOPE],
        indexer_types=INDEXERS,
    )
    reference_config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    reference = modeling_mistral_large4.MistralLarge4TextModel(reference_config)
    head = torch.nn.Linear(SHAPE["hidden_size"], SHAPE["vocab_size"], bias=False)
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if parameter.dim() > 1:
                parameter.normal_(0, 0.08)
            elif name.endswith("softmax_scaling.scale"):
                parameter.normal_(0.1, 0.05)
            else:
                parameter.normal_(1.0, 0.1)
        reference.rotary_emb.alpha.normal_(0, 0.1)
        head.weight.normal_(0, 0.3)
    # Load-time precision of the released BF16 checkpoint: BF16 tensors, with the rotary
    # module (including the LeRoPE buffer) and the router kept in FP32.
    rotary = {name: buffer.clone() for name, buffer in reference.rotary_emb.named_buffers()}
    reference.to(torch.bfloat16)
    for name, buffer in rotary.items():
        setattr(reference.rotary_emb, name, buffer)
    for layer in reference.layers:
        if isinstance(layer.mlp, modeling_mistral_large4.MistralLarge4TextMoE):
            layer.mlp.gate.float()
            # The release stores expert weights as [experts, out, in] and the native grouped
            # experts as [experts, in, out]. Give the reference the native memory layout (same
            # values), so both hand the BLAS the same GEMM operands: CPU BLAS libraries may
            # order the reduction by operand layout (NVPL on Arm does, MKL with several threads).
            experts = layer.mlp.experts
            for parameter in (experts.gate_up_proj, experts.down_proj):
                parameter.data = parameter.data.transpose(1, 2).contiguous().transpose(1, 2)
        indexer = layer.self_attn.indexer
        if indexer is not None:
            # The native indexer computes its head weights and key norm in FP32, where the
            # release uses BF16; run the reference modules in FP32 as well. The key norm
            # difference is bounded by test_indexer_key_norm_matches_released_bf16_layer_norm.
            indexer.weights_proj.float()
            indexer.k_norm.float()
            indexer.k_norm.register_forward_pre_hook(lambda module, args: (args[0].float(),))
            indexer.k_norm.register_forward_hook(lambda module, args, output: output.to(torch.bfloat16))
    head.to(torch.bfloat16)

    native = MistralLarge4ForCausalLM(
        MistralLarge4Config(
            **shape,
            first_k_dense_replace=dense_layers,
            nope_layer_flags=NOPE,
            index_sharing=INDEXERS,
            dtype="bfloat16",
        ),
        logits_dtype=None,
    )
    target = native.state_dict()
    state = {"lm_head.weight": head.weight}
    for name, value in reference.state_dict().items():
        if not name.endswith("inv_freq"):
            state[native_name(name)] = value.transpose(1, 2) if value.dim() == 3 else value
    native.load_state_dict({name: value.to(target[name].dtype) for name, value in state.items()}, strict=True)
    return reference.to(device), head.to(device), native.to(device)


def native_name(name: str) -> str:
    """Map a reference text parameter name to the native module path (grouped experts are transposed)."""
    name = name.replace("softmax_scaling.scale", "ssmax.s").replace("softmax_scaling.bias", "ssmax.b")
    name = name.replace(".mlp.experts.gate_up_proj", ".mlp.experts.gate_and_up_projs").replace(
        ".mlp.experts.down_proj", ".mlp.experts.down_projs"
    )
    return "model." + name


def released_logits(head: torch.nn.Linear, hidden: torch.Tensor, cap: float) -> torch.Tensor:
    """Apply the released head: BF16 logits, then the final-logit softcap."""
    return torch.tanh(head(hidden) / cap) * cap


LayerRecord = list[tuple[torch.Tensor, torch.Tensor | None]]


@contextmanager
def record_layers(
    reference: modeling_mistral_large4.MistralLarge4TextModel, native: MistralLarge4ForCausalLM
) -> Iterator[tuple[LayerRecord, LayerRecord]]:
    """Collect (hidden [tokens, hidden], selected keys [tokens, top-k] or None) per decoder layer from both models."""
    reference_outputs: LayerRecord = []
    native_outputs: LayerRecord = []

    def keep(outputs: LayerRecord, index: int) -> Callable[..., None]:
        def hook(module: torch.nn.Module, args: tuple, output: tuple) -> None:
            keys = output[index]
            outputs.append(
                (output[0].detach().reshape(TOKENS, -1), None if keys is None else keys.detach().reshape(TOKENS, -1))
            )

        return hook

    handles = [layer.register_forward_hook(keep(reference_outputs, 1)) for layer in reference.layers]
    handles += [block.register_forward_hook(keep(native_outputs, 2)) for block in native.model.layers]
    try:
        yield reference_outputs, native_outputs
    finally:
        for handle in handles:
            handle.remove()


# A budget of TOKENS keys keeps every allowed key, so the native model skips the indexer.
SELECTIONS = [pytest.param(SHAPE["index_topk"], id="sparse"), pytest.param(TOKENS, id="dense")]


@pytest.mark.parametrize("index_topk", SELECTIONS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.usefixtures("stable_reference_topk")
def test_text_forward_matches_reference_bitwise(device: str, index_topk: int) -> None:
    reference, head, native = text_pair(dense_layers=1, device=device, index_topk=index_topk)
    ids = torch.randint(SHAPE["vocab_size"], (1, TOKENS), generator=torch.Generator().manual_seed(1)).to(device)
    with torch.no_grad(), record_layers(reference, native) as (reference_layers, native_layers):
        hidden = reference(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state
        expected = released_logits(head, hidden, reference.config.final_logit_softcapping)
        actual = native(ids).logits

    assert len(reference_layers) == len(native_layers) == LAYERS
    for layer, ((reference_hidden, reference_keys), (native_hidden, native_keys)) in enumerate(
        zip(reference_layers, native_layers)
    ):
        assert torch.equal(native_hidden, reference_hidden), f"layer {layer} hidden states"
        if index_topk >= TOKENS:
            assert native_keys is None, f"layer {layer} ran the indexer for a dense selection"
            continue
        for query in range(TOKENS):
            # The reference pads short rows with masked future keys; the native selector uses -1.
            expected_keys = {key for key in reference_keys[query].tolist() if key <= query}
            assert set(native_keys[query].tolist()) - {-1} == expected_keys, f"layer {layer} query {query}"
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("index_topk", SELECTIONS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.usefixtures("stable_reference_topk")
def test_text_gradients_match_reference_bitwise_without_routed_experts(device: str, index_topk: int) -> None:
    # Routed experts are excluded: their weight-gradient GEMMs and token
    # scatter accumulate in kernel-dependent order in either implementation.
    reference, head, native = text_pair(dense_layers=LAYERS, device=device, index_topk=index_topk)
    ids = torch.randint(SHAPE["vocab_size"], (1, TOKENS), generator=torch.Generator().manual_seed(2)).to(device)
    upstream = torch.randn(1, TOKENS, SHAPE["vocab_size"], generator=torch.Generator().manual_seed(3)).to(device)
    hidden = reference(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state
    expected = released_logits(head, hidden, reference.config.final_logit_softcapping)
    actual = native(ids).logits
    assert torch.equal(actual, expected)
    (expected.float() * upstream).sum().backward()
    (actual.float() * upstream).sum().backward()

    native_parameters = dict(native.named_parameters())
    # Same trainable set: LeRoPE alpha is a fixed buffer in both implementations.
    assert native_parameters.keys() == {native_name(name) for name, _ in reference.named_parameters()} | {
        "lm_head.weight"
    }
    assert torch.equal(native_parameters["lm_head.weight"].grad, head.weight.grad)
    for name, parameter in reference.named_parameters():
        native_parameter = native_parameters[native_name(name)]
        if ".indexer." in name:
            # Frozen selector in both implementations.
            assert parameter.grad is None and native_parameter.grad is None, name
            continue
        assert torch.equal(native_parameter.grad, parameter.grad), name


@pytest.mark.parametrize("device", DEVICES)
def test_indexer_key_norm_matches_released_bf16_layer_norm(device: str) -> None:
    # The native key norm keeps FP32 parameters and arithmetic; the release normalizes in BF16.
    generator = torch.Generator().manual_seed(4)
    released = torch.nn.LayerNorm(128, eps=1e-6, dtype=torch.bfloat16)
    with torch.no_grad():
        released.weight.normal_(1.0, 0.1, generator=generator)
        released.bias.normal_(0.0, 0.1, generator=generator)
    native = FP32LayerNorm(128, eps=1e-6, dtype=torch.float32)
    native.load_state_dict(released.state_dict())
    keys = (torch.randn(4096, 128, generator=generator) * 3).to(torch.bfloat16).to(device)
    with torch.no_grad():
        expected = released.to(device)(keys)
        actual = native.to(device)(keys)
    assert actual.dtype == expected.dtype == torch.bfloat16
    if device == "cuda":
        # Both kernels accumulate in FP32 and round once.
        assert torch.equal(actual, expected)
    else:
        # The CPU BF16 kernel can round differently, by at most one BF16 ulp.
        torch.testing.assert_close(actual, expected, atol=0, rtol=2**-7)


@pytest.mark.parametrize("device", DEVICES)
def test_vision_tower_and_projector_match_reference_bitwise(device: str) -> None:
    hidden, heads, layers, patch, merge, text_hidden = 128, 4, 2, 14, 2, 96
    reference_config = PixtralVisionConfig(
        hidden_size=hidden,
        intermediate_size=256,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        head_dim=hidden // heads,
        image_size=224,
        patch_size=patch,
        num_channels=3,
        hidden_act="silu",
        rope_parameters={"rope_theta": 10000.0, "rope_type": "axial"},
    )
    reference_config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    reference = PixtralVisionModel(reference_config)
    projector = modeling_mistral_large4.MistralLarge4MultiModalProjector(
        configuration_mistral_large4.MistralLarge4Config(
            vision_config=reference_config.to_dict(),
            text_config=dict(hidden_size=text_hidden, num_hidden_layers=1, num_attention_heads=2),
            spatial_merge_size=merge,
        )
    )
    with torch.no_grad():
        for module in (reference, projector):
            for parameter in module.parameters():
                parameter.normal_(0, 0.08) if parameter.dim() > 1 else parameter.normal_(1.0, 0.1)
    rotary = {name: buffer.clone() for name, buffer in reference.patch_positional_embedding.named_buffers()}
    reference.to(torch.bfloat16)
    for name, buffer in rotary.items():
        setattr(reference.patch_positional_embedding, name, buffer)
    projector.to(torch.bfloat16)

    config = MistralLarge4VisionConfig(
        hidden_size=hidden,
        intermediate_size=256,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        patch_size=patch,
        image_size=224,
        spatial_merge_size=merge,
    )
    encoder = MistralLarge4VisionEncoder(config, backend=BackendConfig(attn="sdpa"), dtype=torch.bfloat16)
    norm = MistralLarge4RMSNorm(hidden, eps=1e-5, dtype=torch.bfloat16)
    merger = MistralLarge4PatchMerger(config, dtype=torch.bfloat16)
    adapter = MistralLarge4VisionAdapter(config, text_hidden, dtype=torch.bfloat16)
    projections = {"q_proj": "wq", "k_proj": "wk", "v_proj": "wv", "o_proj": "wo"}
    projections |= {"gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}
    state = {}
    for name, value in reference.state_dict().items():
        if name.endswith("inv_freq"):
            continue
        if name.endswith(("q_proj.weight", "k_proj.weight")):
            # The reference stores each head's rotary pairs split into halves; undo it.
            rows = value.shape[0]
            value = value.view(heads, 2, rows // heads // 2, -1).transpose(1, 2).reshape(rows, -1)
        for old, new in projections.items():
            name = name.replace(f".{old}.", f".{new}.")
        state[name] = value
    encoder.load_state_dict(state, strict=True)
    norm.load_state_dict({"weight": projector.norm.weight})
    merger.merging_layer.load_state_dict(projector.patch_merger.merging_layer.state_dict())
    adapter.load_state_dict({"w_in.weight": projector.linear_1.weight, "w_out.weight": projector.linear_2.weight})
    for module in (reference, projector, encoder, norm, merger, adapter):
        module.to(device)

    sizes = [(112, 84), (56, 112)]
    generator = torch.Generator().manual_seed(1)
    images = [torch.randn(3, height, width, generator=generator).to(device) for height, width in sizes]
    padded = torch.zeros(len(images), 3, 112, 112, device=device)
    for index, image in enumerate(images):
        padded[index, :, : image.shape[1], : image.shape[2]] = image
    grids = [(height // patch, width // patch) for height, width in sizes]
    with torch.no_grad():
        expected_features = reference(padded, image_sizes=sizes).last_hidden_state[0]
        expected = projector(expected_features, torch.tensor(sizes, device=device))
        features = encoder(images)
        actual = adapter(merger(norm(torch.cat(features)).split([h * w for h, w in grids]), grids))

    assert torch.equal(torch.cat(features), expected_features)
    assert torch.equal(actual, expected)
