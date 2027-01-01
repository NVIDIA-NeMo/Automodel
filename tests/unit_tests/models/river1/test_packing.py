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

from pathlib import Path

import pytest
import torch

from nemo_automodel.components.datasets.utils import neat_packed_collater, packed_sequence_thd_collater
from nemo_automodel.components.distributed.thd_utils import process_input_for_thd
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.common.packing import PackingCapabilities
from nemo_automodel.components.models.river1.backend import River1BackendConfig
from nemo_automodel.components.models.river1.config import River1Config
from nemo_automodel.components.models.river1.mhc import tile_mhc_available
from nemo_automodel.components.models.river1.model import River1ForCausalLM
from nemo_automodel.components.models.river1.packing import prepare_inputs
from tests.unit_tests.models.river1.test_engram import _asset

_DEVICES = [
    pytest.param("cpu", marks=pytest.mark.cpu_only),
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@pytest.mark.parametrize("layout", ["neat", "thd", "thd_flat"])
def test_real_collator_model_isolation(
    layout: str, attention: str, device: str, tmp_path: Path, tiny_config: River1Config
) -> None:
    torch.manual_seed(44)
    backend = BackendConfig(attn=attention, linear="torch", experts="torch", dispatcher="torch")
    model = River1ForCausalLM(tiny_config, backend=backend).float().to(device).eval()
    model.model.layers["1"].engram.attach_asset(_asset(tmp_path / "engram.json"))
    _check_documents(model, layout, device, [3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4])


@pytest.mark.parametrize("layout", ["neat", "thd", "thd_flat"])
@pytest.mark.parametrize("attention", ["torch", "te"])
@pytest.mark.skipif(not torch.cuda.is_available() or not tile_mhc_available(), reason="requires CUDA and TileKernels")
def test_tile_mhc_varlen_collator_isolation(
    layout: str, attention: str, tmp_path: Path, tiny_config: River1Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    if attention == "te":
        pytest.importorskip("transformer_engine.pytorch")
        monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
        monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
        monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    torch.manual_seed(104)
    tiny_config.dtype = torch.bfloat16
    tiny_config.num_hidden_layers = 6
    tiny_config.final_layer_global = False
    tiny_config.num_attention_heads = 4
    tiny_config.hidden_size = 512
    tiny_config.global_mla_head_dim = tiny_config.head_dim = 128
    tiny_config.rotary_dim = 64
    tiny_config.sliding_window = 2048
    tiny_config.num_experts_per_token = 2
    backend = River1BackendConfig(
        attn=attention, linear="torch", experts="torch", dispatcher="torch", mhc="tile_kernels"
    )
    model = River1ForCausalLM(tiny_config, backend=backend).cuda().eval()
    model.model.layers["1"].engram.attach_asset(_asset(tmp_path / "engram.json"))
    assert all((layer.attn.te_attention is not None) == (attention == "te") for layer in model.model.layers.values())
    assert all(layer.attn.mhc.use_tile and layer.mlp.mhc.use_tile for layer in model.model.layers.values())
    _check_documents(model, layout, "cuda", [3, 4, 5, 6, 7, 8] * 343, [8, 7, 6, 5, 4] * 413)


def _check_documents(model: River1ForCausalLM, layout: str, device: str, a: list[int], b: list[int]) -> None:
    if layout == "neat":
        start_b = len(a)
        ids = a + b + [0, 0]
        row = dict(input_ids=ids, labels=ids, position_ids=[*range(len(a)), *range(len(b)), 0, 0])
        row["attention_mask"] = [1] * len(a) + [2] * len(b) + [0, 0]
        batch = neat_packed_collater([row], packing=PackingCapabilities("block_causal"))
        assert batch["attention_mask"].shape == (1, 1, len(ids), len(ids))
        kwargs = {"attention_mask": batch["attention_mask"]}
    else:
        start_b = len(a) + 2
        ids = a + [0, 0] + b + [0]
        row = dict(input_ids=ids, labels=ids, position_ids=[*range(len(a) + 2), *range(len(b) + 1)])
        row.update(seq_lens=[len(a), len(b)], seq_lens_padded=[len(a) + 2, len(b) + 1])
        batch = packed_sequence_thd_collater([row])
        if layout == "thd_flat":
            batch = process_input_for_thd(batch)
            kwargs = {k: batch[k] for k in ("cu_seqlens", "cu_seqlens_padded", "padding_mask")}
        else:
            kwargs = {k: batch[k] for k in ("seq_lens", "seq_lens_padded")}
    tokens = batch["input_ids"].to(device)
    kwargs = {key: tensor.to(device) for key, tensor in kwargs.items()}
    # Exercise the structural metadata independently of the collator's position resets.
    positions, docs = prepare_inputs(tokens, **kwargs)
    b_span = slice(start_b, start_b + len(b))
    assert docs[0, len(a) - 1] != docs[0, start_b]
    assert positions[0, b_span].tolist() == list(range(len(b)))
    if layout != "neat":
        assert docs[0, len(a)] != docs[0, len(a) - 1]
    kwargs["position_ids"] = batch["position_ids"].to(device)
    with torch.no_grad():
        solo_a, solo_b = (model(input_ids=torch.tensor([s], device=device)) for s in (a, b))
        changed = tokens.clone()
        changed[..., : len(a)] = 9
        changed_logits = model(input_ids=changed, **kwargs).reshape(1, len(ids), -1)

    embeddings = []

    def capture_embedding(module, args, output):
        output.retain_grad()
        embeddings.append(output)

    handle = model.model.embed_tokens.register_forward_hook(capture_embedding)
    try:
        packed = model(input_ids=tokens, **kwargs).reshape(1, len(ids), -1)
    finally:
        handle.remove()
    for doc, packed_doc, solo in [(a, packed[:, : len(a)], solo_a), (b, packed[:, b_span], solo_b)]:
        if model.model.embed_tokens.weight.dtype == torch.bfloat16:
            # Changing the GEMM row count can change BF16 rounding. Also require exact
            # equality to the document alone with only causal tail padding at the pack width.
            tail = [0] * (len(ids) - len(doc))
            with torch.no_grad():
                padded = model(input_ids=torch.tensor([doc + tail], device=device))
            torch.testing.assert_close(packed_doc, padded[:, : len(doc)], rtol=0, atol=0)
            assert (packed_doc - solo).norm() < torch.finfo(torch.bfloat16).eps * solo.norm()
        else:
            torch.testing.assert_close(packed_doc, solo, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(packed[:, b_span], changed_logits[:, b_span], atol=0, rtol=0)
    packed[:, b_span].square().mean().backward()
    grad = embeddings[0].grad.reshape(1, len(ids), -1)
    assert grad[:, b_span].abs().sum() > 0
    assert torch.count_nonzero(grad[:, :start_b]) == 0
