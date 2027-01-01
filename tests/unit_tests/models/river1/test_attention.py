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

"""River-1 rotary embeddings, attention masks, CP gradients and CUDA varlen attention."""

import cmath
import math
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components._peft.lora import apply_lora_to_linear_modules
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.river1.attention import (
    River1Attention,
    _rotary_angles,
    _rotate,
    _ssmax,
    _varlen_attention,
    _visible,
)
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.shared.peft_config import PeftConfig


@pytest.mark.cpu_only
def test_released_rotary_table_and_adjacent_channels():
    positions = [0, 1, 4095, 32767, 1048575]
    width = 64
    angles = _rotary_angles(torch.tensor([positions]), width, 10000)
    x = torch.randn(1, len(positions), 2, 128, generator=torch.Generator().manual_seed(9))
    actual = _rotate(x, angles.cos().float().unsqueeze(2), angles.sin().float().unsqueeze(2))
    expected = x.clone()
    for row, pos in enumerate(positions):
        for pair in range(width // 2):
            frequency = 1 / math.pow(10000, pair / (width // 2))
            phase = cmath.rect(1, pos * frequency)
            for head in range(2):
                index = 2 * pair
                value = complex(*x[0, row, head, index : index + 2].tolist()) * phase
                expected[0, row, head, index : index + 2] = torch.tensor([value.real, value.imag])
    torch.testing.assert_close(actual, expected, atol=3e-7, rtol=1e-6)

    # Inject the half-split pairing used by other model families.
    left, right = x[..., :width].chunk(2, dim=-1)
    cosine, sine = angles.cos().float().unsqueeze(2), angles.sin().float().unsqueeze(2)
    wrong = torch.cat((left * cosine - right * sine, right * cosine + left * sine, x[..., width:]), dim=-1)
    assert torch.equal(wrong[:, 0], expected[:, 0])
    for row in range(1, len(positions)):
        assert (wrong[:, row] - expected[:, row]).abs().max() > 0.1


@pytest.mark.cpu_only
@pytest.mark.parametrize("window, first_key", [(3, 2), (None, 0)])
def test_document_and_window_visibility(window, first_key):
    positions = torch.tensor([[0, 1, 2, 3, 4, 0, 1]])
    docs = torch.tensor([[0, 0, 0, 0, 0, 1, 1]])
    mask = _visible(positions, docs, window)[0, 0]
    assert mask[4].nonzero().flatten().tolist() == list(range(first_key, 5))
    shard = _visible(positions, docs, window, slice(3, 7))
    assert shard.shape == (1, 1, 4, 7)
    torch.testing.assert_close(shard[0, 0], mask[3:])
    assert mask[5].nonzero().flatten().tolist() == [5]
    assert mask[6].nonzero().flatten().tolist() == [5, 6]


@pytest.mark.cpu_only
@pytest.mark.parametrize("clipped", [False, True])
def test_ssmax_restarts_at_each_document(clipped):
    positions = torch.tensor([[7, 9010, 9011, 15155], [0, 6144, 0, 6144]])
    docs = torch.tensor([[0, 0, 1, 1], [3, 3, 4, 4]])
    expected = torch.tensor([[0, 9003, 0, 6144], [0, 6144, 0, 6144]], dtype=torch.float64)
    expected = 1 + (expected + 1) / 2048
    if clipped:
        expected = torch.maximum(expected / 3, torch.ones_like(expected))
    torch.testing.assert_close(_ssmax(positions, docs, clipped)[:, :, 0, 0], expected.pow(0.1).float())


def _tiny_attention(layer: int, backend: str, kernel_size: int = 4, *, use_lora_projections: bool = False):
    config = River1Config(
        use_lora_projections=use_lora_projections,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        head_dim=8,
        rotary_dim=4,
        local_kv_heads=2,
        global_kv_heads=1,
        global_mla_head_dim=8,
        global_mla_kv_heads=1,
        global_mla_latent_dim=12,
        sliding_window=3,
        short_conv_kernel=kernel_size,
        gated_norm_rank=4,
    )
    module = River1Attention(config, layer, BackendConfig(attn=backend)).float()
    generator = torch.Generator().manual_seed(13)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.uniform_(-0.4, 0.4, generator=generator)
    return module


@pytest.mark.cpu_only
@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("backend", ["sdpa", "eager"])
def test_attention_branch_packed_output_and_gradient(layer: int, backend: str) -> None:
    module = _tiny_attention(layer, backend)
    generator = torch.Generator().manual_seed(7)
    read = torch.randn(2, 11, 32, generator=generator, requires_grad=True)
    docs = torch.tensor([[0] * 5 + [1] * 6]).expand(2, -1)
    positions = torch.tensor([list(range(5)) + list(range(6))]).expand_as(docs)
    actual = module(read, positions, docs)
    for region in (slice(0, 5), slice(5, 11)):
        solo = module(read[:, region], positions[:, region], docs[:, region])
        torch.testing.assert_close(actual[:, region], solo, atol=1e-6, rtol=1e-5)
    changed = read.detach().clone()
    changed[:, :5] *= -1
    torch.testing.assert_close(module(changed, positions, docs)[:, 5:], actual[:, 5:], atol=0, rtol=0)
    actual[:, 5:].square().sum().backward()
    assert torch.count_nonzero(read.grad[:, :5]) == 0
    assert torch.count_nonzero(read.grad[:, 5:]) > 0


def _compare_cp_shards(rank: int, rendezvous: str) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        torch.set_num_threads(1)
        mesh = DeviceMesh("cpu", [0, 1])
        shard = slice(rank * 4, (rank + 1) * 4)
        # The first document crosses ranks; the second resets inside rank 1.
        docs = torch.tensor([[0, 0, 0, 0, 0, 0, 1, 1]])
        positions = torch.tensor([[0, 1, 2, 3, 4, 5000, 0, 1]])
        for layer in (0, 1):
            for backend in ("sdpa", "eager"):
                # A single tap isolates KV communication from convolution halo exchange.
                module = _tiny_attention(layer, backend, kernel_size=1)
                gen = torch.Generator().manual_seed(42)
                read = torch.randn(1, 8, 32, generator=gen, requires_grad=True)
                weight = torch.randn(1, 8, 32, generator=gen)
                expected = module(read, positions, docs)
                (expected * weight).sum().backward()
                module.setup_cp_attention(mesh)
                local = read.detach()[:, shard].clone().requires_grad_()
                actual = module(local, positions, docs)
                torch.testing.assert_close(actual, expected[:, shard], atol=1e-6, rtol=1e-5)
                (actual * weight[:, shard]).sum().backward()
                torch.testing.assert_close(local.grad, read.grad[:, shard], atol=1e-6, rtol=1e-5)
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_cp_queries_match_full_attention_with_remote_kv_gradients(tmp_path: Path) -> None:
    mp.spawn(
        _compare_cp_shards,
        args=((tmp_path / "cp").as_uri(),),
        nprocs=2,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("layer", [0, 1])
def test_native_lora_projection_training(layer: int) -> None:
    base = _tiny_attention(layer, "eager")
    model = _tiny_attention(layer, "eager", use_lora_projections=True)
    targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if model.is_mla:
        targets.append("c_proj")
    state = base.state_dict()
    for target in targets:
        state[target + ".weight"] = state.pop("w_" + target[0]).T
    model.load_state_dict(state, strict=True)
    assert sum(p.numel() for p in base.parameters()) == sum(p.numel() for p in model.parameters())

    torch.manual_seed(72)
    read = torch.randn(2, 11, 32)
    docs = torch.zeros((2, 11), dtype=torch.long)
    positions = torch.arange(11).expand_as(docs)
    expected = base(read, positions, docs).detach()
    torch.testing.assert_close(model(read, positions, docs), expected)
    config = PeftConfig(target_modules=targets, dim=2, alpha=2, lora_dtype=torch.float32)
    assert apply_lora_to_linear_modules(model, config) == len(targets)
    torch.testing.assert_close(model(read, positions, docs), expected)
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    assert set(trainable) == {f"{target}.lora_{side}.weight" for target in targets for side in ("A", "B")}
    before = {name: param.detach().clone() for name, param in trainable.items()}
    optimizer = torch.optim.SGD(trainable.values(), lr=0.1)
    for _ in range(2):  # Zero-initialized B starts passing gradients to A after one update.
        optimizer.zero_grad(set_to_none=True)
        model(read, positions, docs).square().sum().backward()
        optimizer.step()
    for name, param in trainable.items():
        assert param.grad.isfinite().all() and param.grad.count_nonzero() > 0, name
        assert not torch.equal(param, before[name]), name
    assert not torch.equal(model(read, positions, docs), expected)


def _varlen_reference(q, k, v, positions, docs, start, window):
    """Compute every GQA head separately using the document and physical query position."""
    rows = slice(start, start + q.size(1))
    delta = positions[:, rows, None] - positions[:, None, :]
    visible = (docs[:, rows, None] == docs[:, None, :]) & (delta >= 0)
    if window is not None:
        visible &= delta < window
    outputs, weights = [], []
    for head in range(q.size(2)):
        kv_head = head // (q.size(2) // k.size(2))
        scores = q[:, :, head] @ k[:, :, kv_head].transpose(-1, -2) / math.sqrt(q.size(-1))
        probs = scores.masked_fill(~visible, -torch.inf).softmax(-1)
        weights.append(probs)
        outputs.append(probs @ v[:, :, kv_head])
    return torch.stack(outputs, dim=2), weights


@torch.no_grad()
def _saved_output_vjp(q, k, v, output, weights, direction):
    """Flash backward centers dP using dot(dO, saved BF16 O), accumulating in FP32."""
    dq, dk, dv = (torch.zeros_like(t) for t in (q, k, v))
    for head, probs in enumerate(weights):
        kv_head = head // (q.size(2) // k.size(2))
        grad = direction[:, :, head].float()
        # Round the independent forward result, so a faulty kernel cannot supply its own reference.
        saved = output[:, :, head].to(direction.dtype).float()
        row_dot = (grad * saved).sum(dim=-1, keepdim=True)
        dprob = grad @ v[:, :, kv_head].transpose(-1, -2)
        ds = probs * (dprob - row_dot) / math.sqrt(q.size(-1))
        dq[:, :, head] = ds @ k[:, :, kv_head]
        dk[:, :, kv_head] += ds.transpose(-1, -2) @ q[:, :, head]
        # The dV tensor-core product takes BF16 probabilities and BF16 dO, accumulating in FP32.
        dv[:, :, kv_head] += probs.to(direction.dtype).float().transpose(-1, -2) @ grad
    return dq, dk, dv


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the CUDA BF16 varlen kernel")
@pytest.mark.parametrize("window", [2048, None], ids=["local-w2048", "global"])
def test_varlen_packed_partial_query_forward_and_backward(
    window: int | None, varlen_backend: str, tiny_config: River1Config
) -> None:
    tiny_config.hidden_size = 512
    tiny_config.num_attention_heads = 4
    tiny_config.head_dim = tiny_config.global_mla_head_dim = 128
    tiny_config.local_kv_heads = tiny_config.global_mla_kv_heads = 2
    tiny_config.sliding_window = 2048
    # Final layer is global MLA, while the first is local GQA.
    layer = River1Attention(tiny_config, int(window is None), BackendConfig(attn=varlen_backend)).cuda()
    assert layer.use_varlen and (layer.te_attention is not None) == (varlen_backend == "te")

    # The shard sees four queries at the end of A and two at the start of B.
    start, end_a, total = 2051, 2055, 2062
    local_a = end_a - start
    generator = torch.Generator(device="cuda").manual_seed(37)

    def random(shape):
        return torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)

    q = random((1, 6, 4, 128))
    k = random((1, total, 2, 128))
    v = random(k.shape)
    # For the first query, keys 3 and 4 straddle W=2048. Equal, high logits make their
    # inclusion directly observable even with BF16 rounding and over two thousand other keys.
    q[:, 0] = 0
    q[:, 0, :, 0] = 16
    k[:, 3:5, :, 0] = 8
    positions = torch.cat((torch.arange(end_a), torch.arange(total - end_a))).cuda()[None, :]
    docs = (torch.arange(total, device="cuda") >= end_a).long()[None, :]
    inputs = tuple(x.requires_grad_() for x in (q, k, v))
    refs = tuple(x.detach().float().requires_grad_() for x in inputs)

    # TE releases its saved backward metadata after each VJP. Exercise each
    # independent gradient on a new forward with the same inputs.
    def attend() -> torch.Tensor:
        return _varlen_attention(*inputs, positions, docs, start, window, layer.te_attention)

    actual = attend()
    expected, weights = _varlen_reference(*refs, positions, docs, start, window)
    torch.testing.assert_close(actual.float(), expected, rtol=0.015, atol=0.012)

    # B-only loss cannot reach A's keys or values. The first query's loss separately
    # distinguishes the local/global boundary and catches a top-left aligned causal mask.
    dk_b, dv_b = torch.autograd.grad(attend()[:, local_a:].float().sum(), (k, v))
    assert not dk_b[:, :end_a].count_nonzero() and not dv_b[:, :end_a].count_nonzero()
    (dv_first,) = torch.autograd.grad(attend()[:, 0].float().sum(), (v,))
    assert dv_first[:, 4].min() > 0.25
    if window is None:
        assert dv_first[:, 3].min() > 0.25
    else:
        assert dv_first[:, 3].count_nonzero() == 0
    assert dv_first[:, start + 1 :].count_nonzero() == 0

    direction = random(actual.shape)
    grads = torch.autograd.grad(actual, inputs, direction)
    expected_grads = torch.autograd.grad(expected, refs, direction.float())
    rounded_grads = _saved_output_vjp(*refs, expected, weights, direction)
    for grad, ref, rounded in zip(grads, expected_grads, rounded_grads, strict=True):
        torch.testing.assert_close(grad.float(), rounded, rtol=0.03, atol=0.02)
        assert torch.linalg.vector_norm(grad.float() - ref) < 0.025 * torch.linalg.vector_norm(ref)

    with torch.no_grad():
        changed_v = v.clone()
        changed_v[:, :end_a] += 2
        changed = _varlen_attention(q, k, changed_v, positions, docs, start, window, layer.te_attention)
        assert (changed[:, :local_a] - actual[:, :local_a]).abs().max() > 1
        torch.testing.assert_close(changed[:, local_a:], actual[:, local_a:], atol=0, rtol=0)
        for q_slice, kv_slice, doc_start in [
            (slice(0, local_a), slice(0, end_a), start),
            (slice(local_a, 6), slice(end_a, total), 0),
        ]:
            solo = _varlen_attention(
                q[:, q_slice],
                k[:, kv_slice],
                v[:, kv_slice],
                positions[:, kv_slice],
                docs[:, kv_slice],
                doc_start,
                window,
                layer.te_attention,
            )
            torch.testing.assert_close(solo, actual[:, q_slice], atol=0.01, rtol=0.01)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the CUDA BF16 varlen kernel")
def test_cp_preserves_document_relative_key_blocks(varlen_backend: str, tiny_config: River1Config) -> None:
    """A cropped CP shard must retain the document's softmax reduction boundaries."""
    tiny_config.num_attention_heads = 4
    tiny_config.head_dim = 128
    tiny_config.local_kv_heads = 2
    tiny_config.sliding_window = 2048
    te = River1Attention(tiny_config, 0, BackendConfig(attn=varlen_backend)).cuda().te_attention
    # The first CP16 shard after the window is full starts at 2176 in a 4352-token
    # document. A 17-token prefix distinguishes document alignment from pack alignment.
    prefix, start, length = 17, 2176, 272
    end = start + length
    generator = torch.Generator(device="cuda").manual_seed(1027)

    def draw(heads: int) -> torch.Tensor:
        return torch.randn(1, prefix + end, heads, 128, device="cuda", dtype=torch.bfloat16, generator=generator)

    q, k, v = draw(4), draw(2), draw(2)
    positions = torch.cat((torch.arange(prefix), torch.arange(end))).cuda()[None, :]
    docs = torch.arange(prefix + end, device="cuda").ge(prefix).long()[None, :]
    full = _varlen_attention(q, k, v, positions, docs, 0, 2048, te)
    local = _varlen_attention(q[:, -length:], k, v, positions, docs, prefix + start, 2048, te)
    torch.testing.assert_close(local, full[:, -length:], rtol=0, atol=0)
