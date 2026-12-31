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


"""Exercise batched packing through the collator, model entry and real CPU attention."""

import pytest
import torch
from transformers import Qwen2Config, Qwen3Config

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.mistral3.model import Ministral3Config, Ministral3ForCausalLM
from nemo_automodel.components.models.qwen2.model import Qwen2ForCausalLM
from nemo_automodel.components.models.qwen3.model import Qwen3ForCausalLM
from nemo_automodel.components.models.relic_y2k import Y2kSwaForCausalLM
from tests.unit_tests.models.common.neat_windows import assert_neat_matches_documents, packed_batch

pytestmark = pytest.mark.cpu_only


def _decoder(family: str, implementation: str) -> torch.nn.Module:
    options = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        max_position_embeddings=64,
        pad_token_id=0,
        use_cache=False,
        sliding_window=4,
        attn_implementation=implementation,
    )
    mixed = ["sliding_attention", "full_attention"]
    backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch_fp32", rope_fusion=False)
    if family == "qwen2":
        config = Qwen2Config(**options, use_sliding_window=True, layer_types=mixed)
        return Qwen2ForCausalLM(config, backend)
    if family in ("qwen3", "relic"):
        config = Qwen3Config(
            **options, head_dim=8, use_sliding_window=True, layer_types=mixed, rope_local_base_freq=1e4
        )
        return (Y2kSwaForCausalLM if family == "relic" else Qwen3ForCausalLM)(config, backend)
    if family == "ministral3":
        return Ministral3ForCausalLM(Ministral3Config(**options, head_dim=8))
    raise ValueError(family)


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
@pytest.mark.parametrize("family", ["qwen2", "qwen3", "relic", "ministral3"])
def test_neat_matches_separate_documents(family: str, implementation: str) -> None:
    torch.manual_seed(12)
    model = _decoder(family, implementation).float().train()
    assert model.config._attn_implementation == implementation
    assert_neat_matches_documents(model)


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
@pytest.mark.parametrize("family", ["qwen3", "ministral3"])
@pytest.mark.parametrize("excluded", [None, float("-inf"), torch.finfo(torch.float32).min])
def test_neat_empty_rows_cannot_read_other_tokens(family: str, implementation: str, excluded: float | None) -> None:
    torch.manual_seed(17)
    model = _decoder(family, implementation).float().eval()
    batch = packed_batch(model)
    allowed = batch["attention_mask"]
    # An originally empty query and one whose only visible key falls outside the window.
    allowed[..., 7, :] = False
    if family == "ministral3":
        allowed[..., 8, 1:] = False
    if excluded is not None:
        batch["attention_mask"] = torch.zeros(allowed.shape).masked_fill(~allowed, excluded)
    changed = batch["input_ids"].clone()
    changed[:, :7] += 20
    before = model(**batch).logits
    after = model(**{**batch, "input_ids": changed}).logits
    rows = [7, 8, 21] if family == "ministral3" else [7, 21]
    torch.testing.assert_close(before[:, rows], after[:, rows], rtol=0, atol=0)
    before.sum().backward()
    assert before.isfinite().all()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
def test_custom_and_per_layer_masks_remain_authoritative(implementation: str) -> None:
    torch.manual_seed(12)
    model = _decoder("qwen3", implementation).float().eval()
    batch = packed_batch(model)
    keep = batch.pop("attention_mask")
    # An explicit mask without NEAT metadata can intentionally allow remote keys.
    custom = torch.zeros(keep.shape).masked_fill(~keep, torch.finfo(torch.float32).min)
    custom[..., 9, 0] = 4.0
    custom[..., 9, 7] = 2.0
    custom[..., 9, 8] = float("-inf")
    indices = torch.arange(keep.shape[-1])
    local = custom.masked_fill(indices[:, None] - indices >= 4, float("-inf"))
    by_layer = {"sliding_attention": custom, "full_attention": custom}
    with torch.no_grad():
        expected = model(input_ids=batch["input_ids"], position_ids=batch["position_ids"], attention_mask=custom).logits
        prepared = model(**batch, attention_mask=by_layer).logits
        neat = model(**batch, attention_mask=custom).logits
        reference = model(**batch, attention_mask={"sliding_attention": local, "full_attention": custom}).logits
    torch.testing.assert_close(neat[:, :-1], reference[:, :-1])
    torch.testing.assert_close(prepared[:, :-1], expected[:, :-1])
    assert not torch.allclose(neat[:, 9], expected[:, 9])


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "ministral3"])
@torch.no_grad()
def test_neat_prefill_preserves_cache_and_window(family: str) -> None:
    torch.manual_seed(12)
    model = _decoder(family, "sdpa").float().eval()
    batch = packed_batch(model)
    prefill = model(**batch, use_cache=True)
    assert prefill.past_key_values.get_seq_length() == batch["input_ids"].shape[1]
    doc = batch["input_ids"][:, 10:21]
    alone = model(input_ids=doc, use_cache=False)
    torch.testing.assert_close(prefill.logits[:, 10:21], alone.logits)
    # Ordinary 2D masks and incremental decoding still use the model's cache-aware builder.
    prefix = model(input_ids=doc[:, :-1], attention_mask=torch.ones_like(doc[:, :-1]), use_cache=True)
    last = model(input_ids=doc[:, -1:], past_key_values=prefix.past_key_values, use_cache=True)
    torch.testing.assert_close(last.logits, alone.logits[:, -1:])


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
@pytest.mark.parametrize("family", ["inkling", "spark"])
def test_neat_multimodal_text_documents(family: str, implementation: str) -> None:
    from nemo_automodel.components.models.inkling.model import InklingForConditionalGeneration
    from nemo_automodel.components.models.muse_spark.model import MuseSpark1xOmniForCausalLM
    from tests.unit_tests.models.inkling.parity_check_inkling import build_tiny_config
    from tests.unit_tests.models.muse_spark.conftest import tiny_backend, tiny_muse_spark_config

    torch.manual_seed(11)
    if family == "inkling":
        cfg = build_tiny_config()
        cfg.text_config.layer_types = ["hybrid_sliding", "hybrid"]
        cfg.text_config.mlp_layer_types = ["dense", "dense"]
        cfg.text_config.num_hidden_layers = 2
        cfg.text_config._attn_implementation = implementation
        cfg.text_config.log_scaling_n_floor = 4
        backend = BackendConfig(attn="sdpa", linear="torch", rms_norm="torch", experts="torch", dispatcher="torch")
        model = InklingForConditionalGeneration.from_config(cfg, backend=backend).float()
        model.initialize_weights(buffer_device=torch.device("cpu"))
    else:
        backend = tiny_backend()
        backend.attn = implementation
        spark_config = tiny_muse_spark_config()
        # The default zero-centered output norm has zero gain before checkpoint loading.
        spark_config.output_norm_gain_center_type = "one"
        model = MuseSpark1xOmniForCausalLM(spark_config, backend=backend)
        model.initialize_weights(torch.device("cpu"), dtype=torch.float32)
    model.train()
    assert_neat_matches_documents(model)


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
def test_neat_full_and_sliding_boundaries(implementation: str) -> None:
    torch.manual_seed(14)
    model = _decoder("qwen3", implementation).float().eval()
    batch = packed_batch(model)
    with torch.no_grad():
        reference = model(**batch, output_hidden_states=True)
        for key in (9, 15, 16):
            # At query 19 in document two, W=4 includes key 16 but excludes key 15.
            changed = batch["input_ids"].clone()
            changed[:, key] = 45
            other = model(**{**batch, "input_ids": changed}, output_hidden_states=True)
            if key == 16:
                assert not torch.equal(reference.hidden_states[1][:, 19], other.hidden_states[1][:, 19])
            else:
                torch.testing.assert_close(
                    reference.hidden_states[1][:, 19], other.hidden_states[1][:, 19], rtol=0, atol=0
                )
            if key == 9:
                torch.testing.assert_close(reference.logits[:, 10:], other.logits[:, 10:], rtol=0, atol=0)
            else:
                assert not torch.equal(reference.logits[:, 19], other.logits[:, 19])
