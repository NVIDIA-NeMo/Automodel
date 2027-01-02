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

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("transformers.models.qwen3_5_moe")

from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig, Qwen3_5MoeTextConfig

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_5_moe.model import Qwen3_5MoeForConditionalGeneration
from tests.unit_tests.models.passthrough_layers import passthrough_layers


def _tiny_vl_config(**text_kwargs):
    text_config = Qwen3_5MoeTextConfig(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=32,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        num_experts=2,
        num_experts_per_tok=1,
        max_position_embeddings=16,
        rms_norm_eps=1e-6,
        pad_token_id=0,
        layer_types=["full_attention"],
        **text_kwargs,
    )
    vision_config = dict(
        depth=1,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        in_channels=3,
        patch_size=2,
        spatial_merge_size=1,
        temporal_patch_size=1,
        out_hidden_size=16,
        num_position_embeddings=8,
    )
    return Qwen3_5MoeConfig(text_config=text_config.to_dict(), vision_config=vision_config)


def _backend():
    return BackendConfig(
        linear="torch",
        attn="sdpa",
        rms_norm="torch",
        dispatcher="torch",
        fake_balanced_gate=False,
        enable_hf_state_dict_adapter=True,
    )


class TestQwen3_5MoeMTP:
    def test_text_mtp_uses_token_zero_for_each_future_depth(self):
        """Masked tail tokens still contribute to the MoE router auxiliary loss."""
        model = Qwen3_5MoeForConditionalGeneration(_tiny_vl_config(mtp_num_hidden_layers=2), backend=_backend())
        model.train()
        table = model.get_input_embeddings()
        # Make row 0 trainable even if it is the checkpoint's padding row.
        table.padding_idx = None
        with torch.no_grad():
            table.weight[0].fill_(0.125)
        ids = torch.tensor([[3, 2, 1, 4], [8, 7, 6, 5]])
        lookups = []
        table.register_forward_pre_hook(lambda _, args: lookups.append(args[0]))
        with (
            patch("nemo_automodel.components.models.qwen3_5_moe.model.fully_shard.state", side_effect=lambda module: True if module is model else None),
            patch.object(model.mtp, "forward", return_value=[]) as mtp,
            patch.object(model.model, "forward", return_value=SimpleNamespace(last_hidden_state=table.weight[ids])) as decoder,
        ):
            model(input_ids=ids)

        assert len(lookups) == 1
        torch.testing.assert_close(decoder.call_args.kwargs["inputs_embeds"], table.weight[ids])
        first, second = mtp.call_args.kwargs["embed_inputs"]
        torch.testing.assert_close(first, table.weight[torch.tensor([[2, 1, 4, 0], [7, 6, 5, 0]])])
        torch.testing.assert_close(second, table.weight[torch.tensor([[1, 4, 0, 0], [6, 5, 0, 0]])])
        (first.sum() + second.sum()).backward()
        torch.testing.assert_close(table.weight.grad[0], torch.full_like(table.weight[0], 6))

    def test_vlm_declares_mtp_cp_and_prepares_multi_axis_inputs(self):
        model = Qwen3_5MoeForConditionalGeneration(_tiny_vl_config(mtp_num_hidden_layers=1), backend=_backend())
        batch = {
            "input_ids": torch.tensor([[10, 11, 20, 21]]),
            "labels": torch.tensor([[11, 12, 21, 22]]),
            "position_ids": torch.tensor(
                [
                    [[0, 1, 0, 1]],
                    [[10, 11, 20, 21]],
                    [[30, 31, 40, 41]],
                ]
            ),
            "_packed_seq_ids": torch.tensor([[0, 0, 1, 1]]),
        }

        prepared = model.prepare_mtp_inputs_for_cp(batch, ignore_index=-100)

        assert model.ModelCapabilities().supports_mtp_cp
        assert prepared.position_ids_seq_dim == 2
        torch.testing.assert_close(prepared.input_ids[0], torch.tensor([[11, 0, 21, 0]]))
        torch.testing.assert_close(
            prepared.position_ids[0],
            torch.tensor(
                [
                    [[1, 0, 1, 0]],
                    [[11, 0, 21, 0]],
                    [[31, 0, 41, 0]],
                ]
            ),
        )
        torch.testing.assert_close(prepared.targets[0], torch.tensor([[12, -100, 22, -100]]))
        torch.testing.assert_close(prepared.valid_masks[0], torch.tensor([[True, False, True, False]]))

    def test_moe_mtp_builds_full_attention_moe_block(self):
        model = Qwen3_5MoeForConditionalGeneration(_tiny_vl_config(mtp_num_hidden_layers=1), backend=_backend())

        assert model.mtp is not None
        mtp_layer = model.mtp.layers[0]
        assert mtp_layer.layer_type == "full_attention"
        assert hasattr(mtp_layer, "self_attn")
        assert hasattr(mtp_layer, "eh_proj")
        assert hasattr(mtp_layer, "final_layernorm")

        mtp_keys = [key for key in model.state_dict() if key.startswith("mtp.")]
        assert "mtp.layers.0.mlp.gate.weight" in mtp_keys
        assert "mtp.layers.0.mlp.experts.gate_and_up_projs" in mtp_keys
        assert "mtp.layers.0.mlp.shared_experts.gate_proj.weight" in mtp_keys

    def test_moe_mtp_emits_with_media_token_ids(self, monkeypatch):
        cfg = _tiny_vl_config(mtp_num_hidden_layers=1)
        cfg.image_token_id = 1
        cfg.vision_start_token_id = 2
        model = Qwen3_5MoeForConditionalGeneration(cfg, backend=_backend())
        model.train()

        hidden_states = torch.randn(1, 4, cfg.text_config.hidden_size, dtype=model.lm_head.weight.dtype)

        def fake_model_forward(**kwargs):
            assert "pixel_values" in kwargs
            return SimpleNamespace(last_hidden_state=hidden_states)

        def fake_mtp_forward(hidden_states, **kwargs):
            assert "pixel_values" not in kwargs
            assert "image_grid_thw" not in kwargs
            return [hidden_states]

        monkeypatch.setattr(model.model, "forward", fake_model_forward)
        monkeypatch.setattr(model.mtp, "forward", fake_mtp_forward)

        out = model(
            input_ids=torch.tensor([[3, 2, 1, 4]], dtype=torch.long),
            pixel_values=torch.empty(0),
            image_grid_thw=torch.empty((0, 3), dtype=torch.long),
        )

        assert out.logits.shape == (1, 4, cfg.text_config.vocab_size)
        assert out.mtp_per_depth_h is not None
        assert len(out.mtp_per_depth_h) == 1
        assert out.mtp_per_depth_h[0].shape == (1, 4, cfg.text_config.hidden_size)

    def test_moe_vlm_mtp_train_forward_builds_mrope_positions(self):
        """The MTP train forward splices the image itself and drops input_ids and the grids before the
        backbone runs, so it must build the M-RoPE positions first; otherwise the backbone and the MTP
        head get 1-D positions for the image tokens."""
        cfg = _tiny_vl_config(mtp_num_hidden_layers=1)
        cfg.image_token_id, cfg.video_token_id = 5, 6
        cfg.vision_start_token_id, cfg.vision_end_token_id = 7, 8
        model = Qwen3_5MoeForConditionalGeneration(cfg, backend=_backend())
        model.train()

        grid_h, grid_w = 3, 4  # spatial_merge_size=1: one image token per patch
        input_ids = torch.tensor([[1, 7] + [5] * (grid_h * grid_w) + [8, 2, 3]])
        vision = cfg.vision_config
        patch_dim = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
        # [T, H, W] positions: text at 0-1, the 3x4 image from 2, then text from 6.
        expected = torch.tensor(
            [
                [0, 1] + [2] * 12 + [6, 7, 8],
                [0, 1] + [2] * 4 + [3] * 4 + [4] * 4 + [6, 7, 8],
                [0, 1] + [2, 3, 4, 5] * 3 + [6, 7, 8],
            ]
        ).unsqueeze(1)

        backbone = model.model.language_model
        with (
            passthrough_layers([*backbone.layers.values(), *model.mtp.layers]),
            patch.object(backbone, "forward", wraps=backbone.forward) as backbone_forward,
            patch.object(model.mtp, "forward", wraps=model.mtp.forward) as mtp_forward,
        ):
            model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                pixel_values=torch.randn(grid_h * grid_w, patch_dim),
                image_grid_thw=torch.tensor([[1, grid_h, grid_w]]),
                mm_token_type_ids=(input_ids == 5).long(),
            )

        mtp_forward.assert_called_once()
        torch.testing.assert_close(backbone_forward.call_args.kwargs["position_ids"], expected)
        torch.testing.assert_close(mtp_forward.call_args.kwargs["position_ids"], expected)

    def test_moe_vlm_packed_forward_keeps_a_batch_axis(self):
        cfg = _tiny_vl_config(mtp_num_hidden_layers=1)
        model = Qwen3_5MoeForConditionalGeneration(cfg, backend=_backend())
        model.train()
        tokens = 6
        # Two packed documents of 3 tokens; M-RoPE positions are [axes, batch, tokens].
        positions = torch.arange(3).repeat(2).expand(3, 1, tokens)

        layers = [*model.model.language_model.layers.values(), *model.mtp.layers]

        with passthrough_layers(layers) as layer_inputs:
            out = model(
                input_ids=torch.randint(1, 50, (1, tokens)),
                position_ids=positions,
                qkv_format="thd",
                cu_seqlens=torch.tensor([[0, 3, 6]], dtype=torch.int32),
                max_seqlen=torch.tensor([3]),
            )

        hidden_size = cfg.text_config.hidden_size
        # The decoder and the MTP blocks run on packed states; the MTP blocks embed the packed ids.
        assert layer_inputs == [(tokens, hidden_size)] * len(layers)
        assert out.logits.shape == (1, tokens, cfg.text_config.vocab_size)
        assert [tuple(h.shape) for h in out.mtp_per_depth_h] == [(tokens, hidden_size)]

    @pytest.mark.parametrize("logits_dtype", [None, torch.float32])
    def test_moe_vlm_stage_metas_declare_the_head_logits_dtype(self, logits_dtype):
        model = Qwen3_5MoeForConditionalGeneration(_tiny_vl_config(), backend=_backend(), logits_dtype=logits_dtype)

        _, outputs = model.get_pipeline_stage_metas(
            is_first=False, microbatch_size=1, seq_len=6, dtype=torch.bfloat16
        )

        assert [output.dtype for output in outputs] == [logits_dtype or torch.bfloat16]
