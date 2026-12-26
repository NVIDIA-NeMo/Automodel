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

"""Packed (THD) document isolation of DeepSeek V4 MTP hidden states."""

import pytest
import torch

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.deepseek_v4.config import DeepseekV4Config
from nemo_automodel.components.models.deepseek_v4.model import DeepseekV4ForCausalLM

pytestmark = [
    pytest.mark.timeout(120),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="MoE.forward allocates a torch.cuda.Stream()"),
]

BOUNDS = [0, 7, 15, 24]


def _make_model() -> tuple[DeepseekV4ForCausalLM, DeepseekV4Config]:
    cfg = DeepseekV4Config(
        vocab_size=256,
        hidden_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        qk_rope_head_dim=8,
        q_lora_rank=32,
        o_lora_rank=32,
        o_groups=2,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        routed_scaling_factor=1.5,
        norm_topk_prob=True,
        scoring_func="sqrtsoftplus",
        topk_method="noaux_tc",
        max_position_embeddings=128,
        rope_theta=10000.0,
        rope_scaling=None,
        hc_mult=4,
        num_hash_layers=0,
        compress_ratios=[0, 0],
        sliding_window=16,
        num_nextn_predict_layers=2,
        rms_norm_eps=1e-6,
        torch_dtype="float32",
    )
    torch.manual_seed(0)
    backend = BackendConfig(
        attn="sdpa",
        linear="torch",
        rms_norm="torch",
        rope_fusion=False,
        enable_hf_state_dict_adapter=False,
        dispatcher="torch",
        experts="torch_mm",
    )
    model = DeepseekV4ForCausalLM(cfg, backend=backend).float()
    model.initialize_weights(buffer_device=torch.device("cpu"))
    return model.cuda().train(), cfg


def _packed_forward(model, ids, cu_seqlens=None):
    device = ids.device
    cu_padded = torch.tensor(BOUNDS, dtype=torch.int32, device=device)
    position_ids = torch.cat([torch.arange(e - s) for s, e in zip(BOUNDS[:-1], BOUNDS[1:])]).unsqueeze(0).to(device)
    out = model(
        ids,
        position_ids=position_ids,
        qkv_format="thd",
        cu_seqlens=cu_padded if cu_seqlens is None else cu_seqlens,
        cu_seqlens_padded=cu_padded,
    )
    return out.logits, list(out.mtp_per_depth_h)


def _input_ids(vocab_size):
    generator = torch.Generator().manual_seed(1)
    return torch.randint(1, vocab_size, (1, BOUNDS[-1]), generator=generator).cuda()


@pytest.mark.parametrize(
    "cu_seqlens",
    [None, [0, 5, 11, 18]],
    ids=["no_padding", "internal_padding"],
)
def test_packed_mtp_later_documents_ignore_first_document(cu_seqlens):
    model, cfg = _make_model()
    ids = _input_ids(cfg.vocab_size)
    perturbed = ids.clone()
    first_doc_end = 5 if cu_seqlens is not None else BOUNDS[1]
    perturbed[0, :first_doc_end] = (perturbed[0, :first_doc_end] + 37) % cfg.vocab_size + 1
    cu = None if cu_seqlens is None else torch.tensor(cu_seqlens, dtype=torch.int32, device=ids.device)

    with torch.no_grad():
        logits, mtp = _packed_forward(model, ids, cu)
        logits_p, mtp_p = _packed_forward(model, perturbed, cu)

    torch.testing.assert_close(logits[:, BOUNDS[1] :], logits_p[:, BOUNDS[1] :], rtol=0, atol=0)
    for depth, (h, h_p) in enumerate(zip(mtp, mtp_p)):
        assert (h[:, : BOUNDS[1]] - h_p[:, : BOUNDS[1]]).abs().max() > 0, f"depth {depth} did not see the perturbation"
        torch.testing.assert_close(h[:, BOUNDS[1] :], h_p[:, BOUNDS[1] :], rtol=0, atol=0)


def test_packed_mtp_matches_per_document_forward_away_from_boundaries():
    model, cfg = _make_model()
    ids = _input_ids(cfg.vocab_size)
    device = ids.device

    with torch.no_grad():
        _, packed = _packed_forward(model, ids)
        separate = []
        for s, e in zip(BOUNDS[:-1], BOUNDS[1:]):
            out = model(ids[:, s:e], position_ids=torch.arange(e - s, device=device).unsqueeze(0))
            separate.append(list(out.mtp_per_depth_h))

    num_depths = len(packed)
    for depth in range(num_depths):
        expected = torch.cat([doc[depth] for doc in separate], dim=1)
        # MTP depth d consumes tokens rolled left by d + 1, so the last d + 1 positions of
        # every document except the final one read the next document's leading tokens.
        interior = [
            i for s, e in zip(BOUNDS[:-1], BOUNDS[1:]) for i in range(s, e if e == BOUNDS[-1] else e - num_depths)
        ]
        torch.testing.assert_close(packed[depth][:, interior], expected[:, interior], rtol=1e-4, atol=1e-5)


def test_packed_mtp_gradient_does_not_reach_previous_document():
    model, cfg = _make_model()
    ids = _input_ids(cfg.vocab_size)
    ids[0, :7] = torch.arange(1, 8, device=ids.device)
    ids[0, 7:15] = torch.arange(20, 28, device=ids.device)
    ids[0, 15:] = torch.arange(40, 49, device=ids.device)

    _, mtp = _packed_forward(model, ids)
    loss = sum(h[:, BOUNDS[1] :].float().pow(2).sum() for h in mtp)
    grad = torch.autograd.grad(loss, model.model.embed_tokens.weight)[0]

    assert grad[20:28].abs().max() > 0
    assert grad[1:8].abs().max() == 0
