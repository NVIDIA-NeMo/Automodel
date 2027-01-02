# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parity of River-1's fused training path with the eager layers."""

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from nemo_automodel.components.distributed.mesh import MeshContext
from nemo_automodel.components.distributed.parallelizer import ModelParallelizer
from nemo_automodel.components.distributed.parallelizer_utils import fully_shard_across_blocks
from nemo_automodel.components.models.river1 import fused
from nemo_automodel.components.models.river1.attention import River1Attention, batch_layout
from nemo_automodel.components.models.river1.backend import River1BackendConfig
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.layers import River1ShortConv, _stream_logits
from nemo_automodel.components.models.river1.mhc import split_projection
from nemo_automodel.components.models.river1.model import River1ForCausalLM
from nemo_automodel.components.moe.layers import FakeBalancedGate
from nemo_automodel.components.moe.parallelizer import apply_ac

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
_DEVICES = [pytest.param("cpu", marks=pytest.mark.cpu_only), pytest.param("cuda", marks=_CUDA)]
_BACKEND = River1BackendConfig(
    attn="sdpa", linear="torch", rms_norm="torch_fp32", experts="torch", dispatcher="torch", rope_fusion=False
)


@pytest.fixture
def eager_chains(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run the chains without Inductor, which CPU hosts may lack and which exceeds the time budget."""
    monkeypatch.setattr(torch, "compile", lambda core, **_: core)
    fused.compiled.cache_clear()
    yield
    fused.compiled.cache_clear()


@pytest.fixture
def device_chains(device: str, request: pytest.FixtureRequest) -> Iterator[None]:
    if device == "cpu":
        request.getfixturevalue("eager_chains")
    fused.compiled.cache_clear()
    yield
    fused.compiled.cache_clear()


def _relative_error(actual: Tensor, expected: Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)).item()


def _pair(
    config: River1Config, asset: Path, device: str, backend: River1BackendConfig
) -> tuple[River1ForCausalLM, River1ForCausalLM]:
    """Build eager and fused models that share weights with every gate and tap active."""
    torch.manual_seed(5)
    # Every expert serves every token, so rounding cannot flip a routing decision.
    config.num_experts_per_token = config.num_experts
    config.initializer_range = 0.2
    # The clipped query scale is exactly one on short rows.
    config.global_ssmax_clipped = False
    source = str(asset.parent)
    eager = River1ForCausalLM(config, backend=backend, engram_source=source).to(device)
    fast = River1ForCausalLM(config, backend=replace(backend, fused=True), engram_source=source).to(device)
    with torch.no_grad():
        for name, parameter in eager.named_parameters():
            if "sconv" in name:
                parameter.normal_(0.25, 0.2)
            elif name.endswith("mhc.scale"):
                parameter.fill_(0.5)
            elif "mhc" in name and "bias" in name:
                parameter.add_(torch.randn_like(parameter))
    state = {k: v for k, v in eager.state_dict().items() if not k.endswith("_extra_state")}
    fast.load_state_dict(state, strict=False)
    return eager, fast


def _step(model: River1ForCausalLM, ids: Tensor, docs: Tensor | None) -> tuple[Tensor, dict[str, Tensor]]:
    model.zero_grad(set_to_none=True)
    logits = model(ids, seq_idx=docs).float()
    weights = torch.linspace(-1, 2, logits.numel(), device=ids.device).view_as(logits)
    (logits * weights).mean().backward()
    grads = {n.replace("_checkpoint_wrapped_module.", ""): p.grad for n, p in model.named_parameters()}
    return logits.detach(), grads


def _assert_parity(
    eager: River1ForCausalLM, fast: River1ForCausalLM, ids: Tensor, tolerance: float, docs: Tensor | None = None
) -> None:
    expected, expected_grads = _step(eager, ids, docs)
    actual, actual_grads = _step(fast, ids, docs)
    assert _relative_error(actual, expected) < tolerance
    assert actual_grads.keys() == expected_grads.keys()
    for name, grad in expected_grads.items():
        # The first layer reads identical streams, which leaves its read controller without signal.
        if "layers.0.attn.mhc" not in name:
            assert _relative_error(actual_grads[name], grad) < 3 * tolerance, name


@pytest.mark.cpu_only
@pytest.mark.usefixtures("eager_chains")
def test_fused_model_matches_eager_on_packed_rows(tiny_config: River1Config, engram_asset: Path) -> None:
    tiny_config.dtype = torch.float32
    eager, fast = _pair(tiny_config, engram_asset, "cpu", _BACKEND)
    ids = torch.randint(3, 12, (2, 9))
    docs = torch.tensor([[0, 0, 0, 0, 1, 1, 2, 2, 2], [0] * 9])
    _assert_parity(eager, fast, ids, 1e-4, docs)
    _assert_parity(eager, fast, ids, 1e-4)

    fast.backend = replace(fast.backend, checkpoint_free_layers=[1])
    with patch.object(ModelParallelizer, "_apply_moe", side_effect=lambda model, _: model):
        fast.parallelizer._apply_moe(fast, MeshContext())
    apply_ac(fast)
    assert isinstance(fast.model.layers["0"], CheckpointWrapper)
    assert not isinstance(fast.model.layers["1"], CheckpointWrapper)
    _assert_parity(eager, fast, ids, 1e-4, docs)


def _attention(config: River1Config, layer_idx: int, attn: str = "sdpa") -> River1Attention:
    torch.manual_seed(5)
    layer = River1Attention(config, layer_idx, replace(_BACKEND, attn=attn, fused=True)).float()
    for parameter in layer.parameters(recurse=False):
        torch.nn.init.normal_(parameter, std=0.3)
    return layer


@pytest.mark.cpu_only
@pytest.mark.usefixtures("eager_chains")
@pytest.mark.parametrize("layer_idx", [0, 1], ids=["local", "global"])
def test_query_scale_applies_to_global_layers_only(layer_idx: int, tiny_config: River1Config) -> None:
    tiny_config.rotary_dim, tiny_config.global_ssmax_clipped = 0, False
    layer = _attention(tiny_config, layer_idx)
    positions, docs = torch.arange(64)[None], torch.zeros(1, 64, dtype=torch.long)
    x = torch.randn(1, 64, tiny_config.hidden_size, requires_grad=True)
    results = []
    for tiny_config.global_ssmax in (True, False):
        out = layer(x, positions, docs, batch_layout(positions, docs, tiny_config))
        results.append((out, torch.autograd.grad(out.square().sum(), x)[0]))
    for scaled, plain in zip(*results):
        assert torch.equal(scaled, plain) == (layer_idx == 0)


@pytest.mark.cpu_only
@pytest.mark.usefixtures("eager_chains")
@pytest.mark.parametrize(("attn", "calls"), [("eager", 0), ("sdpa", 1)])
def test_fused_attention_keeps_the_eager_backend(attn: str, calls: int, tiny_config: River1Config) -> None:
    layer = _attention(tiny_config, 0, attn)
    positions, docs = torch.arange(8)[None], torch.zeros(1, 8, dtype=torch.long)
    x = torch.randn(1, 8, tiny_config.hidden_size)
    with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
        out = layer(x, positions, docs, batch_layout(positions, docs, tiny_config))
    assert sdpa.call_count == calls
    assert _relative_error(out, layer(x, positions, docs)) < 1e-4


@_CUDA
@pytest.mark.usefixtures("eager_chains")
@pytest.mark.parametrize("layer_idx", [0, 1], ids=["local", "global"])
def test_fused_cuda_attention_matches_eager(layer_idx: int, tiny_config: River1Config) -> None:
    pytest.importorskip("transformer_engine.pytorch")
    torch.manual_seed(5)
    tiny_config.hidden_size, tiny_config.num_attention_heads = 512, 4
    tiny_config.head_dim = tiny_config.global_mla_head_dim = 128
    tiny_config.local_kv_heads = tiny_config.global_mla_kv_heads = 2
    tiny_config.global_mla_latent_dim, tiny_config.rotary_dim, tiny_config.sliding_window = 64, 64, 64
    tiny_config.global_ssmax_clipped = False
    backend = replace(_BACKEND, attn="te")
    eager = River1Attention(tiny_config, layer_idx, backend).cuda()
    fast = River1Attention(tiny_config, layer_idx, replace(backend, fused=True)).cuda()
    assert fast.dense_attention is not None
    with torch.no_grad():
        for parameter in eager.parameters(recurse=False):
            parameter.normal_(std=0.05)
        for name, parameter in eager.named_parameters():
            if "sconv" in name:
                parameter.normal_(0.25, 0.2)
            elif name == "mhc.scale":
                parameter.fill_(0.5)
            elif "mhc" in name and "bias" in name:
                parameter.add_(torch.randn_like(parameter))
    fast.load_state_dict({k: v for k, v in eager.state_dict().items() if not k.endswith("_extra_state")}, strict=False)

    x = torch.randn(2, 256, 4, 512, device="cuda").bfloat16().requires_grad_()
    grad = torch.randn_like(x)
    index = torch.arange(256, device="cuda").expand(2, 256)
    for width in (256, 100):
        positions, docs = index % width, index // width
        layout = batch_layout(positions, docs, tiny_config)
        results = []
        for layer, shared in ((eager, None), (fast, layout)):
            read, post, mixing = layer.mhc(x)
            out = layer.mhc.post(x, layer(read, positions, docs, shared), post, mixing)
            inputs = [x, *(p for n, p in layer.named_parameters() if "mhc" not in n)]
            results.append((out, *torch.autograd.grad(out, inputs, grad)))
        for actual, expected in zip(*results):
            assert _relative_error(actual, expected) < 0.03


@pytest.mark.usefixtures("device_chains")
@pytest.mark.parametrize("device", _DEVICES)
def test_split_projection_keeps_fp32_accuracy(device: str) -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 16, 4, 64, device=device).bfloat16().requires_grad_()
    weight = (torch.randn(24, 256, device=device) * 0.06).requires_grad_()
    grad = torch.randn(2, 16, 24, device=device)
    expected = _stream_logits(x, weight, 1e-5)
    expected_dx, expected_dweight = torch.autograd.grad(expected, (x, weight), grad)
    actual = split_projection(x, weight, 1e-5)
    dx, dweight = torch.autograd.grad(actual, (x, weight), grad)
    # Two BF16 parts resolve far more than the 1e-3 of a single BF16 or TF32 rounding.
    assert _relative_error(actual, expected) < 1e-4
    assert _relative_error(dweight, expected_dweight) < 1e-4
    assert _relative_error(dx, expected_dx) < 5e-3


@pytest.mark.usefixtures("device_chains")
@pytest.mark.parametrize("device", _DEVICES)
def test_short_conv_stops_at_documents(device: str, tiny_config: River1Config) -> None:
    torch.manual_seed(0)
    conv = River1ShortConv(16, 4).to(device=device, dtype=torch.bfloat16)
    for tap in conv.weight:
        torch.nn.init.normal_(tap, std=0.5)
    x = torch.randn(2, 32, 16, device=device).bfloat16().requires_grad_()
    inputs = (x, *conv.weight)
    for width in (32, 7):
        index = torch.arange(32, device=device).expand(2, 32)
        docs = index // width
        layout = batch_layout(index % width, docs, tiny_config)
        assert (layout.segments is None) == (width == 32)
        expected, actual = conv(x, docs), conv(x, docs, layout)
        grad = torch.randn_like(x)
        pairs = zip(torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(expected, inputs, grad))
        for a, e in ((actual, expected), *pairs):
            assert _relative_error(a, e) < 0.02


@pytest.mark.cpu_only
def test_batch_layout_offsets_and_stride_check(tiny_config: River1Config) -> None:
    docs = torch.tensor([[0, 0, 1, 1, 1], [0, 0, 0, 0, 0]])
    positions = torch.tensor([[0, 1, 0, 1, 2], [0, 1, 2, 3, 4]])
    layout = batch_layout(positions, docs, tiny_config)
    assert layout.cu_seqlens.tolist() == [0, 2, 5, 10] and layout.max_length == 5
    with pytest.raises(ValueError, match="consecutive positions"):
        batch_layout(positions * 2, docs, tiny_config)


@pytest.mark.cpu_only
def test_compiled_chain_reuses_its_graph_and_restores_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    graphs: list[torch.fx.GraphModule] = []

    def record(graph: torch.fx.GraphModule, _: list[Tensor]) -> Callable[[Tensor], Tensor]:
        graphs.append(graph)
        return graph.forward

    torch._dynamo.reset()
    monkeypatch.setattr(torch, "compile", partial(torch.compile, backend=record))
    fused.compiled.cache_clear()
    threads = torch.get_num_threads()
    x = torch.ones(2, requires_grad=True)

    def recompute() -> int:
        torch.set_num_threads(threads + 1)
        chain(x)
        with pytest.raises(TypeError):
            chain()
        return torch.get_num_threads()

    try:
        chain = fused.compiled(fused.silu)
        chain(x)
        with ThreadPoolExecutor(1) as worker:
            assert worker.submit(recompute).result() == threads + 1
        assert len(graphs) == 1
    finally:
        fused.compiled.cache_clear()
        torch._dynamo.reset()


@pytest.mark.cpu_only
def test_benchmark_options_and_shared_controller_unit(tiny_config: River1Config, tmp_path: Path) -> None:
    tiny_config.dtype = torch.bfloat16
    backend = replace(_BACKEND, fused=True, fake_balanced_gate=True, checkpoint_free_layers=[0, 1])
    model = River1ForCausalLM(tiny_config, backend=backend)
    layers = list(model.model.layers.values())
    assert isinstance(layers[0].moe.gate, FakeBalancedGate)
    with pytest.raises(ValueError, match="one count per pipeline stage"):
        model.parallelizer._apply_moe(model, MeshContext())
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        owned = fully_shard_across_blocks(
            layers,
            model._fsdp_shard_across_blocks,
            mesh=init_device_mesh("cpu", (1,), mesh_dim_names=("dp",)),
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16),
            offload_policy=None,
            shard_module=model.parallelizer._fully_shard_module,
        )
        controllers = [mhc for layer in layers for mhc in (layer.attn.mhc, layer.mlp.mhc)]
        assert owned == {p for mhc in controllers for p in mhc.parameters()}
        assert len({id(fully_shard.state(mhc)) for mhc in controllers}) == 1
        assert fully_shard.state(controllers[0])._mp_policy.param_dtype == torch.float32
    finally:
        dist.destroy_process_group()
