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

"""Unit tests for per-channel SFT loss tracking, packing, CP sharding, and loss hooks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset as HFDataset
from datasets import DatasetDict

from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.datasets.llm.chat_dataset import (
    ChatDataset,
    extract_channel_vocabulary,
    normalize_channel_name,
)
from nemo_automodel.components.datasets.llm.neat_packing import neat_pack_dataset
from nemo_automodel.components.datasets.llm.packed_cache import packed_dataset_key
from nemo_automodel.components.datasets.llm.packed_sequence import pack_dataset
from nemo_automodel.components.datasets.utils import (
    default_collater,
    neat_packed_collater,
    neat_packs_thd_collater,
    packed_sequence_thd_collater,
    thd_packs_batched_collater,
)
from nemo_automodel.components.loss.chunked_ce import ChunkedCrossEntropy
from nemo_automodel.components.loss.linear_ce import FusedLinearCrossEntropy
from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy
from nemo_automodel.components.loss.utils import calculate_loss
from nemo_automodel.components.training.channel_loss import (
    ChannelLossConfig,
    ChannelLossTracker,
)
from nemo_automodel.recipes._typed_config import RecipeConfig


class _DummyChatTokenizer:
    """Minimal chat tokenizer for offline ChatDataset tests."""

    eos_token_id = 2
    pad_token_id = 0
    chat_template = "dummy"

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool = False,
        return_dict: bool = False,
        return_assistant_tokens_mask: bool = False,
        **kwargs,
    ):
        # 2 prompt tokens + 3 assistant tokens per sample
        if tokenize and return_dict:
            return {
                "input_ids": [10, 11, 20, 21, 22, 2],
                "assistant_masks": [0, 0, 1, 1, 1, 1],
            }
        return "prompt assistant"


def test_normalize_and_extract_channel_vocabulary():
    assert normalize_channel_name(None) == "default"
    assert normalize_channel_name("   ") == "default"
    assert normalize_channel_name(" tool ") == "tool"

    hf_ds = HFDataset.from_dict(
        {
            "text": ["a", "b", "c", "d"],
            "channel": ["tool", None, "general", "multi-turn"],
        }
    )
    names, mapping = extract_channel_vocabulary(hf_ds, channel_key="channel", default_channel="default")
    assert names == ("default", "general", "multi-turn", "tool")
    assert mapping == {"default": 1, "general": 2, "multi-turn": 3, "tool": 4}

    # Missing column falls back cleanly to default_channel
    no_col = HFDataset.from_dict({"text": ["a", "b"]})
    names2, mapping2 = extract_channel_vocabulary(no_col, channel_key="channel", default_channel="unknown")
    assert names2 == ("unknown",)
    assert mapping2 == {"unknown": 1}


def test_channel_vocabulary_preserves_local_and_split_behavior():
    names, _ = extract_channel_vocabulary([{"channel": "tool"}, None, 7, "text", ["other"]])
    assert names == ("default", "tool")
    splits = DatasetDict({"train": HFDataset.from_dict({"channel": ["agent"]})})
    assert extract_channel_vocabulary(splits["train"])[0] == ("agent",)
    assert extract_channel_vocabulary(splits)[0] == ("default",)


def test_channel_loss_config_validation():
    with pytest.raises(ValueError, match="channel_key"):
        ChannelLossConfig(enabled=True, channel_key=" ")
    with pytest.raises(ValueError, match="default_channel"):
        ChannelLossConfig(enabled=True, default_channel="")
    with pytest.raises(TypeError, match="weights"):
        RecipeConfig(ConfigNode({"channel_loss": {"enabled": True, "weights": {"tool": 2.0}}})).channel_loss


def test_recipe_config_channel_loss_and_dataloader_injection(tmp_path: Path):
    # Disabled channel_loss returns None and leaves dataset config untouched
    disabled = RecipeConfig(
        ConfigNode(
            {
                "channel_loss": {"enabled": False},
                "dataset": {
                    "_target_": "nemo_automodel.components.datasets.llm.chat_dataset.ChatDataset",
                    "path_or_dataset_id": str(tmp_path / "dummy.jsonl"),
                },
            }
        )
    )
    assert disabled.channel_loss is None
    assert disabled.dataloader is not None
    assert disabled.dataloader.dataset_config.channel_key is None

    # Enabled channel_loss injects channel_key into training dataset_config, NOT validation
    enabled = RecipeConfig(
        ConfigNode(
            {
                "channel_loss": {"enabled": True, "channel_key": "src_channel", "default_channel": "other"},
                "dataset": {
                    "_target_": "nemo_automodel.components.datasets.llm.chat_dataset.ChatDataset",
                    "path_or_dataset_id": str(tmp_path / "train.jsonl"),
                },
                "validation_dataset": {
                    "_target_": "nemo_automodel.components.datasets.llm.chat_dataset.ChatDataset",
                    "path_or_dataset_id": str(tmp_path / "val.jsonl"),
                },
            }
        )
    )
    assert enabled.channel_loss is not None
    assert enabled.dataloader.dataset_config.channel_key == "src_channel"
    assert enabled.dataloader.dataset_config.default_channel == "other"
    assert enabled.validation_dataloaders["default"].dataset_config.channel_key is None


def test_chat_dataset_emits_channel_id(tmp_path: Path):
    jsonl = tmp_path / "chat.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}], "channel": "tool"},
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}], "channel": "general"},
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "np"}]},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    tok = _DummyChatTokenizer()
    # Without channel_key: no channel_id emitted (zero behavior change)
    ds_plain = ChatDataset(str(jsonl), tok)
    assert ds_plain.channel_names is None
    assert "channel_id" not in ds_plain[0]

    # With channel_key: channel_names sorted and channel_id emitted per row
    ds_ch = ChatDataset(str(jsonl), tok, channel_key="channel", default_channel="default")
    assert ds_ch.channel_names == ("default", "general", "tool")
    assert ds_ch[0]["channel_id"] == 3  # tool
    assert ds_ch[1]["channel_id"] == 2  # general
    assert ds_ch[2]["channel_id"] == 1  # default


def test_pack_dataset_collater_and_cache_key_with_channels():
    samples = [
        {"input_ids": [1, 2, 3], "labels": [-100, 2, 3], "channel_id": 1},
        {"input_ids": [4, 5, 6, 7], "labels": [-100, -100, 6, 7], "channel_id": 2},
        {"input_ids": [8, 9, 10], "labels": [-100, 9, 10], "channel_id": 1},
    ]
    samples_no_ch = [{k: v for k, v in s.items() if k != "channel_id"} for s in samples]

    # Cache key distinguishes channel vs non-channel datasets
    k_with = packed_dataset_key(samples, {"packed_sequence_size": 8})
    k_without = packed_dataset_key(samples_no_ch, {"packed_sequence_size": 8})
    assert k_with != k_without

    # Pack with CP alignment (cp_size=2 -> divisibility=4): 3 docs of padded len 4 -> 2 packs of size 8
    packed = pack_dataset(samples, split="train", packed_sequence_size=8, cp_size=2)
    assert "channel_ids" in packed.column_names
    assert len(packed) == 2
    assert packed[0]["channel_ids"] == [1, 2]
    assert packed[1]["channel_ids"] == [1]

    # Collate both packs via packed_sequence_thd_collater and expand to [B, S]
    batch = packed_sequence_thd_collater([packed[0], packed[1]])
    assert "channel_ids" in batch
    assert batch["channel_ids"].shape == batch["seq_lens_padded"].shape

    expanded = ChannelLossTracker.expand_batch_channel_ids(batch, batch["labels"])
    assert expanded is not None
    assert "channel_ids" not in batch
    assert expanded.shape == batch["labels"].shape
    # Pack 0: doc 0 padded len 4 (channel 1), doc 1 padded len 4 (channel 2)
    assert expanded[0, :4].tolist() == [1, 1, 1, 1]
    assert expanded[0, 4:8].tolist() == [2, 2, 2, 2]
    # Pack 1: single doc channel 1 (padded to 8, tail labels are -100)
    assert expanded[1, :4].tolist() == [1, 1, 1, 1]
    assert (batch["labels"][1, 3:] == -100).all()

    # Unpacked scalar channel_id through default_collater
    unpacked_batch = default_collater(samples[:2])
    assert unpacked_batch["channel_id"].tolist() == [1, 2]
    expanded_unpacked = ChannelLossTracker.expand_batch_channel_ids(unpacked_batch, unpacked_batch["labels"])
    assert expanded_unpacked is not None
    assert "channel_id" not in unpacked_batch
    assert expanded_unpacked.shape == unpacked_batch["labels"].shape
    assert (expanded_unpacked[0] == 1).all()
    assert (expanded_unpacked[1] == 2).all()


def test_masked_and_chunked_ce_observer_parity_and_cp_reduction():
    torch.manual_seed(0)
    bsz, seq, hidden, vocab = 2, 6, 8, 16
    hidden_states = torch.randn(bsz, seq, hidden, requires_grad=True)
    lm_weight = torch.randn(vocab, hidden, requires_grad=True)
    labels = torch.tensor(
        [
            [-100, 1, 2, 3, -100, -100],
            [-100, -100, 4, 5, 6, -100],
        ],
        dtype=torch.long,
    )
    # Channel 1 ("general") on row 0 (3 supervised tokens), channel 2 ("tool") on row 1 (3 tokens),
    # channel 3 ("unused") has 0 tokens in this step.
    channel_ids = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0],
            [2, 2, 2, 2, 2, 0],
        ],
        dtype=torch.long,
    )
    num_label_tokens = int((labels != -100).sum().item())

    # Reference unweighted per-token CE
    logits_ref = hidden_states @ lm_weight.t()
    per_tok_ref = F.cross_entropy(
        logits_ref.reshape(-1, vocab), labels.reshape(-1), ignore_index=-100, reduction="none"
    ).reshape(bsz, seq)
    expected_general = per_tok_ref[0, 1:4].mean().item()
    expected_tool = per_tok_ref[1, 2:5].mean().item()

    # 1. MaskedCrossEntropy with unweighted tracker: exact loss & grad parity
    tracker = ChannelLossConfig(enabled=True).build(["general", "tool", "unused"])
    tracker.reset_step("cpu")
    mce = MaskedCrossEntropy(fp32_upcast=True, reduction="sum")

    h1 = hidden_states.detach().clone().requires_grad_(True)
    w1 = lm_weight.detach().clone().requires_grad_(True)
    base_loss = mce(h1 @ w1.t(), labels, num_label_tokens=num_label_tokens)
    base_loss.backward()

    h2 = hidden_states.detach().clone().requires_grad_(True)
    w2 = lm_weight.detach().clone().requires_grad_(True)
    obs_loss = calculate_loss(
        mce,
        logits=h2 @ w2.t(),
        labels=labels,
        num_label_tokens=num_label_tokens,
        on_per_token_loss=lambda pt: tracker.accumulate(pt, channel_ids, labels),
    )
    obs_loss.backward()

    assert torch.allclose(obs_loss, base_loss, atol=1e-6)
    assert torch.allclose(h2.grad, h1.grad, atol=1e-6)
    assert torch.allclose(w2.grad, w1.grad, atol=1e-6)

    metrics = tracker.reduce_and_format_metrics()
    assert metrics["tokens_general"] == 3
    assert metrics["tokens_tool"] == 3
    assert metrics["tokens_unused"] == 0
    assert "loss_unused" not in metrics
    assert metrics["loss_general"] == pytest.approx(expected_general, rel=1e-5)
    assert metrics["loss_tool"] == pytest.approx(expected_tool, rel=1e-5)

    # 2. Simulate 2-rank CP sharding (even/odd token split) + ChunkedCrossEntropy
    class _DummyModel(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.lm_head = nn.Linear(hidden, vocab, bias=False)
            self.lm_head.weight = nn.Parameter(w.detach().clone())

    cce = ChunkedCrossEntropy(chunk_len=3, reduction="sum")
    tracker_r0 = ChannelLossConfig(enabled=True).build(["general", "tool"])
    tracker_r1 = ChannelLossConfig(enabled=True).build(["general", "tool"])
    tracker_r0.reset_step("cpu")
    tracker_r1.reset_step("cpu")

    idx_r0 = torch.tensor([0, 2, 4])
    idx_r1 = torch.tensor([1, 3, 5])
    model_dummy = _DummyModel(lm_weight)
    loss_r0 = calculate_loss(
        cce,
        model=model_dummy,
        hidden_states=hidden_states.detach()[:, idx_r0, :],
        labels=labels[:, idx_r0],
        lm_weight=lm_weight.detach(),
        num_label_tokens=num_label_tokens,
        on_per_token_loss=lambda pt: tracker_r0.accumulate(pt, channel_ids[:, idx_r0], labels[:, idx_r0]),
    )
    loss_r1 = calculate_loss(
        cce,
        model=model_dummy,
        hidden_states=hidden_states.detach()[:, idx_r1, :],
        labels=labels[:, idx_r1],
        lm_weight=lm_weight.detach(),
        num_label_tokens=num_label_tokens,
        on_per_token_loss=lambda pt: tracker_r1.accumulate(pt, channel_ids[:, idx_r1], labels[:, idx_r1]),
    )

    assert (loss_r0 + loss_r1).item() == pytest.approx(per_tok_ref.sum().item() / num_label_tokens, rel=1e-5)
    cp_metrics = tracker_r0.reduce_and_format_metrics(
        lambda stats: stats + tracker_r1._stats, expected_tokens=num_label_tokens
    )
    assert cp_metrics["tokens_general"] == 3
    assert cp_metrics["tokens_tool"] == 3
    assert cp_metrics["loss_general"] == pytest.approx(expected_general, rel=1e-5)
    assert cp_metrics["loss_tool"] == pytest.approx(expected_tool, rel=1e-5)


def test_chunked_ce_precompute_grads_forwards_per_token_observer():
    torch.manual_seed(17)
    vocab, hidden = 19, 8
    hidden_base = torch.randn(2, 6, hidden)
    weight_base = torch.randn(vocab, hidden)
    labels = torch.tensor(
        [
            [-100, 1, 2, 3, -100, -100],
            [-100, -100, 4, 5, 6, -100],
        ],
        dtype=torch.long,
    )
    channel_ids = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1],
            [2, 2, 2, 2, 2, 2],
        ],
        dtype=torch.long,
    )
    num_label_tokens = int((labels != -100).sum().item())

    h_ref = hidden_base.clone().requires_grad_(True)
    w_ref = weight_base.clone().requires_grad_(True)
    ref_tracker = ChannelLossTracker(["general", "tool"])
    ref_tracker.reset_step("cpu")
    cce_ref = ChunkedCrossEntropy(chunk_len=2, compile=False, reduction="sum", precompute_grads=False)
    ref_loss = cce_ref(
        h_ref,
        labels,
        w_ref,
        num_label_tokens=num_label_tokens,
        on_per_token_loss=lambda pt: ref_tracker.accumulate(pt, channel_ids, labels),
    )
    ref_loss.backward()

    h_pre = hidden_base.clone().requires_grad_(True)
    w_pre = weight_base.clone().requires_grad_(True)
    pre_tracker = ChannelLossTracker(["general", "tool"])
    pre_tracker.reset_step("cpu")
    cce_pre = ChunkedCrossEntropy(chunk_len=2, compile=False, reduction="sum", precompute_grads=True)
    pre_loss = cce_pre(
        h_pre,
        labels,
        w_pre,
        num_label_tokens=num_label_tokens,
        on_per_token_loss=lambda pt: pre_tracker.accumulate(pt, channel_ids, labels),
    )
    pre_loss.backward()

    assert torch.allclose(pre_loss, ref_loss, atol=1e-6)
    assert torch.allclose(h_pre.grad, h_ref.grad, atol=1e-6)
    assert torch.allclose(w_pre.grad, w_ref.grad, atol=1e-6)
    assert pre_tracker.reduce_and_format_metrics() == pytest.approx(ref_tracker.reduce_and_format_metrics(), rel=1e-5)

    # All-ignored edge case under precompute_grads=True
    empty_labels = torch.full_like(labels, -100)
    empty_tracker = ChannelLossTracker(["general", "tool"])
    empty_tracker.reset_step("cpu")
    h_empty = hidden_base.clone().requires_grad_(True)
    w_empty = weight_base.clone().requires_grad_(True)
    empty_loss = cce_pre(
        h_empty,
        empty_labels,
        w_empty,
        num_label_tokens=0,
        on_per_token_loss=lambda pt: empty_tracker.accumulate(pt, channel_ids, empty_labels),
    )
    empty_loss.backward()
    assert empty_loss.item() == 0.0
    assert empty_tracker.reduce_and_format_metrics() == {"tokens_general": 0, "tokens_tool": 0}


def test_fused_linear_ce_forwards_per_token_observer_and_weights():
    flce = FusedLinearCrossEntropy(reduction="sum", impl="torch_compile")
    hidden = torch.randn(1, 4, 8)
    lm_weight = torch.randn(16, 8)
    labels = torch.tensor([[-100, 2, 5, 7]], dtype=torch.long)
    fake_per_tok = torch.tensor([[0.0, 1.5, 2.5, 3.0]], dtype=torch.float32)
    weights = torch.tensor([[0.0, 1.0, 2.0, 2.0]], dtype=torch.float32)
    observed: list[torch.Tensor] = []

    with (
        mock.patch("nemo_automodel.components.loss.linear_ce.HAVE_CUT_CROSS_ENTROPY", True),
        mock.patch(
            "nemo_automodel.components.loss.linear_ce.linear_cross_entropy", create=True, return_value=fake_per_tok
        ) as m,
    ):
        loss = flce(
            hidden,
            labels,
            lm_weight,
            num_label_tokens=3,
            loss_weights=weights,
            on_per_token_loss=lambda t: observed.append(t.clone()),
        )

    assert m.call_args.kwargs["reduction"] == "none"
    assert len(observed) == 1
    assert torch.equal(observed[0], fake_per_tok)  # unweighted before loss_weights
    assert loss.item() == pytest.approx((1.5 * 1.0 + 2.5 * 2.0 + 3.0 * 2.0) / 3.0, rel=1e-6)


def test_dataloader_config_preserves_channel_names_through_packing(tmp_path: Path):
    jsonl = tmp_path / "packed_chat.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], "channel": "tool"},
        {"messages": [{"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}], "channel": "general"},
        {"messages": [{"role": "user", "content": "e"}, {"role": "assistant", "content": "f"}], "channel": "tool"},
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cfg = RecipeConfig(
        ConfigNode(
            {
                "channel_loss": {"enabled": True},
                "dataset": {
                    "_target_": "nemo_automodel.components.datasets.llm.chat_dataset.ChatDataset",
                    "path_or_dataset_id": str(jsonl),
                },
                "packed_sequence": {
                    "packed_sequence_size": 16,
                    "packing_strategy": "thd",
                    "num_proc": 1,
                },
                "dataloader": {"batch_size": 1},
            }
        )
    )
    tok = _DummyChatTokenizer()
    loader = cfg.dataloader.build(dp_rank=0, dp_world_size=1, tokenizer=tok, cp_size=1)
    assert getattr(loader, "channel_names", None) == ("general", "tool")
    batch = next(iter(loader))
    assert "channel_ids" in batch
    expanded = ChannelLossTracker.expand_batch_channel_ids(batch, batch["labels"])
    assert expanded is not None
    assert expanded.shape == batch["labels"].shape
    assert set(expanded[batch["labels"] != -100].tolist()).issubset({1, 2})


@pytest.mark.parametrize("neat", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_channel_ids_follow_packed_tokens(neat, batched):
    samples = [
        {"input_ids": [i] * size, "labels": [-100] + [i] * (size - 1), "channel_id": i}
        for i, size in [(1, 3), (2, 4), (3, 5)]
    ]
    if neat:
        packs = neat_pack_dataset(samples, split="train", pack_size=8)
        collate = neat_packed_collater if batched else neat_packs_thd_collater
    else:
        packs = pack_dataset(samples, split="train", packed_sequence_size=8)
        collate = thd_packs_batched_collater if batched else packed_sequence_thd_collater
    contract = SimpleNamespace(packed_mask_type="flash_varlen", return_packed_sequence_metadata=False)
    batch = collate(list(packs), packing=contract) if batched else collate(list(packs))
    labels = batch["labels"]
    ids = ChannelLossTracker.expand_batch_channel_ids(batch, labels)
    valid = labels != -100
    assert ids is not None
    assert torch.equal(ids[valid], labels[valid])
    assert ids[valid].bincount().tolist() == [0, 2, 3, 4]


def test_channel_step_counts_both_ignore_values_and_resets():
    tracker = ChannelLossConfig(enabled=True).build(["a"])
    for labels in (torch.tensor([[-100, -1, 0]]), torch.tensor([[1, 1, 0]])):
        logits = torch.zeros(1, 3, 2, requires_grad=True)
        kwargs = dict(labels=labels, logits=logits, num_label_tokens=4)
        ce = MaskedCrossEntropy(ignore_index=-1, reduction="sum")
        baseline = calculate_loss(ce, **kwargs)
        observed = calculate_loss(
            ce,
            **kwargs,
            on_per_token_loss=lambda x: tracker.accumulate(x, torch.ones_like(labels), labels, ignore_index=-1),
        )
        torch.testing.assert_close(baseline, observed)
        torch.testing.assert_close(torch.autograd.grad(baseline, logits), torch.autograd.grad(observed, logits))
    assert tracker.reduce_and_format_metrics() == {"tokens_a": 4, "loss_a": pytest.approx(0.69314718)}
    tracker.reset_step("cpu")
    assert tracker.reduce_and_format_metrics() == {"tokens_a": 0}


def test_recipe_channel_metrics_leave_gradients_unchanged_across_microbatches():
    from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lookup = nn.Embedding(4, 4)

        def forward(self, input_ids):
            return SimpleNamespace(logits=self.lookup(input_ids))

    model = TinyLM()
    tracker = ChannelLossConfig(enabled=True).build(["a", "b"])
    recipe = SimpleNamespace(
        model_parts=[model],
        loss_fn=MaskedCrossEntropy(reduction="sum"),
        dist_env=SimpleNamespace(device=torch.device("cpu")),
        pp_enabled=False,
        device_mesh=None,
        tokenizer=None,
        domain_mixture=None,
        te_quantization=None,
        distributed_config=None,
        _get_cp_group_size=lambda: 1,
        _get_dp_group_size=lambda **kw: 1,
    )
    inputs = torch.tensor([[0, 1, 2], [2, 3, 1]])
    labels = torch.tensor([[-100, 2, 3], [3, 2, 1]])
    expected = F.cross_entropy(model(inputs).logits.flatten(0, 1), labels.flatten(), reduction="none").view_as(labels)
    expected_grad = torch.autograd.grad(expected.sum() / 5, model.lookup.weight)[0]
    recipe.channel_loss = tracker
    losses = []
    for idx in range(2):
        batch = {
            "input_ids": inputs[idx : idx + 1],
            "labels": labels[idx : idx + 1],
            "channel_id": torch.tensor([idx + 1]),
        }
        TrainFinetuneRecipeForNextTokenPrediction._forward_backward_step(
            recipe,
            idx,
            batch,
            loss_buffer=losses,
            num_label_tokens=5,
            num_batches=2,
        )
    torch.testing.assert_close(sum(losses), expected.sum() / 5)
    torch.testing.assert_close(model.lookup.weight.grad, expected_grad)
    assert tracker.reduce_and_format_metrics() == {
        "tokens_a": 2,
        "tokens_b": 3,
        "loss_a": pytest.approx(expected[0, 1:].mean().item()),
        "loss_b": pytest.approx(expected[1].mean().item()),
    }
    tracker.reset_step("cpu")
    TrainFinetuneRecipeForNextTokenPrediction._forward_backward_step(
        recipe,
        0,
        {"input_ids": inputs, "labels": labels},
        loss_buffer=[],
        num_label_tokens=5,
        num_batches=1,
    )
    with pytest.raises(ValueError, match="channel_id"):
        tracker.reduce_and_format_metrics(expected_tokens=5)


@pytest.mark.parametrize("invalid_id", [0, -1, 3])
def test_invalid_supervised_channel_is_reported_after_reduction(invalid_id):
    tracker = ChannelLossTracker(["a", "b"])
    labels = torch.tensor([[-100, -1, 4, 5]])
    ids = torch.tensor([[0, invalid_id, 1, invalid_id]])
    tracker.accumulate(torch.ones_like(labels).float(), ids, labels, ignore_index=-1)
    reduce = mock.Mock(side_effect=lambda stats: stats)
    with pytest.raises(ValueError, match="1 supervised token"):
        tracker.reduce_and_format_metrics(reduce, expected_tokens=2)
    reduce.assert_called_once()
    tracker.reset_step("cpu")
    tracker.accumulate(torch.ones(1, 4), ids, torch.tensor([[-100, -1, 4, -100]]), ignore_index=-1)
    assert tracker.reduce_and_format_metrics(expected_tokens=1) == {"tokens_a": 1, "tokens_b": 0, "loss_a": 1.0}


def test_channel_coverage_checks_remote_errors_and_missing_observations():
    tracker = ChannelLossTracker(["a"])
    tracker.reset_step("cpu")
    with pytest.raises(ValueError, match="counted 0 supervised tokens, expected 2"):
        tracker.reduce_and_format_metrics(expected_tokens=2)
    remote = torch.tensor([[0.0, 2.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="outside 1..1"):
        tracker.reduce_and_format_metrics(lambda local: local + remote, expected_tokens=2)


def test_thd_document_ids_take_precedence_when_shapes_coincide():
    batch = {
        "channel_ids": torch.tensor([[1, 2, 1], [2, 1, 0]]),
        "seq_lens_padded": torch.tensor([[1, 1, 1], [2, 1, -1000]]),
    }
    ids = ChannelLossTracker.expand_batch_channel_ids(batch, torch.ones(2, 3))
    assert ids.tolist() == [[1, 2, 1], [2, 2, 1]]


def test_scalar_channel_id_and_ignored_padding():
    tracker = ChannelLossTracker(["a"])
    labels = torch.tensor([[-100, 1, 2]])
    ids = tracker.training_ids({"labels": labels, "channel_id": 1})
    tracker.accumulate(torch.tensor([[float("nan"), 2.0, 4.0]]), ids, labels)
    assert tracker.reduce_and_format_metrics(expected_tokens=2) == {"tokens_a": 2, "loss_a": 3.0}


def test_channel_names_must_match_across_ranks(monkeypatch):
    from nemo_automodel.recipes.llm.train_ft import _validate_channel_names

    def gather(names, local):
        names[:] = [local, tuple(reversed(local))]

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(ValueError, match="identical channel names"):
        _validate_channel_names(("a", "b"))


def _channel_batches(samples):
    thd = list(pack_dataset(samples, split="train", packed_sequence_size=8))
    neat = list(neat_pack_dataset(samples, split="train", pack_size=8))
    contract = SimpleNamespace(packed_mask_type="flash_varlen", return_packed_sequence_metadata=False)
    return (
        default_collater(samples),
        packed_sequence_thd_collater(samples),
        packed_sequence_thd_collater(thd),
        thd_packs_batched_collater(thd, packing=contract),
        neat_packs_thd_collater(neat),
        neat_packed_collater(neat, packing=contract),
    )


@pytest.mark.parametrize("missing_first", [True, False])
@pytest.mark.parametrize("supervised", [True, False])
def test_partial_channels_across_collators(missing_first, supervised):
    missing = {"input_ids": [1, 2], "labels": [-100, 2 if supervised else -100]}
    present = {"input_ids": [1, 3], "labels": [-100, 3], "channel_id": 1}
    samples = [missing, present] if missing_first else [present, missing]
    for batch in _channel_batches(samples):
        tracker = ChannelLossTracker(["a"])
        labels = batch["labels"]
        ids = tracker.training_ids(batch)
        assert ids[labels == 3].tolist() == [1]
        tracker.accumulate(torch.ones_like(labels), ids, labels)
        if supervised:
            with pytest.raises(ValueError, match="1 supervised token"):
                tracker.reduce_and_format_metrics(expected_tokens=2)
        else:
            assert tracker.reduce_and_format_metrics(expected_tokens=1) == {"tokens_a": 1, "loss_a": 1.0}


def test_late_channel_metadata_backfills_previous_packs_only_when_needed():
    row = {"input_ids": [1, 2], "labels": [-100, -100]}
    samples = [dict(row) for _ in range(5)]
    assert "channel_ids" not in pack_dataset(samples, split="train", packed_sequence_size=4).column_names
    assert "channel_id" not in default_collater(samples)
    samples[3]["channel_id"] = 2
    packs = pack_dataset(samples, split="train", packed_sequence_size=4)
    assert list(packs["channel_ids"]) == [[0, 0], [0, 2], [0]]


@pytest.mark.parametrize(
    "channel",
    [1, 1.0, 1.9, True, None, "1", 2**70],
    ids=["valid", "float", "fraction", "bool", "null", "string", "overflow"],
)
def test_channel_validation_across_collators(channel):
    samples = [{"input_ids": [1, 2], "labels": [-100, 2], "channel_id": value} for value in (2, channel)]
    for batch in _channel_batches(samples):
        tracker = ChannelLossTracker(["a", "b"])
        labels = batch["labels"]
        ids = tracker.training_ids(batch)
        tracker.accumulate(torch.ones_like(labels), ids, labels)
        if type(channel) is int and channel == 1:
            assert tracker.reduce_and_format_metrics(expected_tokens=2) == {
                "tokens_a": 1,
                "tokens_b": 1,
                "loss_a": 1.0,
                "loss_b": 1.0,
            }
        else:
            with pytest.raises(ValueError, match="1 supervised token"):
                tracker.reduce_and_format_metrics(expected_tokens=2)


@pytest.mark.parametrize(
    "metadata",
    [
        {"channel_id": [None]},
        {"channel_ids": [[1, True]]},
        {"channel_ids": [[1, 1.9]]},
        {"channel_ids": [[1]], "seq_lens": [[None]]},
        {"channel_ids": [[1], [2, 1]]},
    ],
)
def test_malformed_host_metadata_defers_failure_until_reduction(metadata):
    tracker = ChannelLossTracker(["a"])
    labels = torch.ones(1, 2, dtype=torch.long)
    ids = tracker.training_ids({"labels": labels, **metadata})
    tracker.accumulate(torch.ones_like(labels), ids, labels)
    reduce = mock.Mock(side_effect=lambda stats: stats)
    with pytest.raises(ValueError, match="channel_loss"):
        tracker.reduce_and_format_metrics(reduce, expected_tokens=2)
    reduce.assert_called_once()


@pytest.mark.parametrize("sizes", [(2, 2), (1, 3)])
def test_prebatched_sample_channels_match_per_token_channels(sizes):
    labels = torch.ones(4, 2, dtype=torch.long)
    losses = torch.arange(8, dtype=torch.float32).reshape_as(labels)
    channels = torch.tensor([1, 2, 1, 2], dtype=torch.int32)
    for key, ids in (("channel_id", channels), ("channel_ids", channels[:, None].expand_as(labels))):
        batch = default_collater(
            [{"labels": y, key: c} for y, c in zip(labels.split(sizes), ids.split(sizes), strict=True)]
        )
        torch.testing.assert_close(batch[key], ids)
        tracker = ChannelLossTracker(["a", "b"])
        tracker.accumulate(losses, tracker.training_ids(batch), batch["labels"])
        assert tracker.reduce_and_format_metrics(expected_tokens=8) == {
            "tokens_a": 4,
            "tokens_b": 4,
            "loss_a": 2.5,
            "loss_b": 4.5,
        }


def test_prebatched_channel_lengths_cannot_cancel_across_records():
    labels = torch.ones(2, 2, dtype=torch.long)
    batch = default_collater(
        [
            {"labels": labels, "channel_id": torch.tensor([1])},
            {"labels": labels, "channel_id": torch.tensor([1, 2, 2])},
        ]
    )
    tracker = ChannelLossTracker(["a", "b"])
    targets = batch["labels"]
    tracker.accumulate(torch.ones_like(targets), tracker.training_ids(batch), targets)
    with pytest.raises(ValueError, match="8 supervised token"):
        tracker.reduce_and_format_metrics(expected_tokens=8)


def test_default_collater_keeps_prebatched_channel_shapes_and_rejects_bool_promotion():
    labels = torch.tensor([[1, 2], [2, 1]])
    ids = torch.tensor([[1, 1], [2, 2]])
    row = {"labels": labels, "channel_ids": ids}
    valid = default_collater([row, row])
    assert torch.equal(valid["channel_ids"], ids.repeat(2, 1))
    mixed = default_collater([row, {"labels": labels, "channel_ids": ids.bool()}])
    tracker = ChannelLossTracker(["a", "b"])
    targets = mixed["labels"]
    tracker.accumulate(torch.ones_like(targets), tracker.training_ids(mixed), targets)
    with pytest.raises(ValueError, match="4 supervised token"):
        tracker.reduce_and_format_metrics(expected_tokens=8)


def test_neat_packed_collater_handles_partial_and_malformed_channel_ids():
    contract = SimpleNamespace(packed_mask_type="flash_varlen", return_packed_sequence_metadata=False)
    base_pack = {
        "input_ids": [10, 11, 20, 21],
        "labels": [-100, 11, -100, 21],
        "position_ids": [0, 1, 0, 1],
        "attention_mask": [1, 1, 2, 2],
    }

    # Partial batches in either order never raise KeyError or silently drop channel_ids.
    for rows in (
        [{**base_pack, "channel_ids": [1, 2]}, dict(base_pack)],
        [dict(base_pack), {**base_pack, "channel_ids": [1, 2]}],
        # Short or malformed channel_ids on a 2-doc pack never raise IndexError in collation.
        [{**base_pack, "channel_ids": [1]}, {**base_pack, "channel_ids": None}],
    ):
        batch = neat_packed_collater(rows, packing=contract)
        assert "channel_ids" in batch
        assert batch["channel_ids"].shape == batch["labels"].shape
        tracker = ChannelLossTracker(["a", "b"])
        labels = batch["labels"]
        ids = tracker.training_ids(batch)
        tracker.accumulate(torch.ones_like(labels, dtype=torch.float32), ids, labels)
        with pytest.raises(ValueError, match="supervised token"):
            tracker.reduce_and_format_metrics(expected_tokens=4)


def _gloo_channel_loss_worker(rank: int, init_file: str) -> None:
    from nemo_automodel.recipes.llm.train_ft import _validate_channel_names

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        # 1. Matching vocabularies pass; mismatched ordering raises on every rank.
        _validate_channel_names(("general", "tool"))
        mismatched = ("general", "tool") if rank == 0 else ("tool", "general")
        with pytest.raises(ValueError, match="identical channel names"):
            _validate_channel_names(mismatched)

        def allreduce(tensor: torch.Tensor) -> torch.Tensor:
            """Sum an FP64 [2, num_channels + 1] stats tensor across Gloo ranks."""
            out = tensor.clone()
            dist.all_reduce(out, op=dist.ReduceOp.SUM)
            return out

        # 2. Token-weighted reduction across ranks with unequal token counts per channel.
        tracker = ChannelLossTracker(["general", "tool"])
        tracker.reset_step("cpu")
        if rank == 0:
            labels = torch.tensor([[-100, 1, -100]])
            ids = torch.tensor([[0, 1, 0]])
            losses = torch.tensor([[0.0, 2.0, 0.0]])
        else:
            labels = torch.tensor([[1, 2, 3]])
            ids = torch.tensor([[1, 1, 2]])
            losses = torch.tensor([[5.0, 5.0, 3.0]])
        tracker.accumulate(losses, ids, labels)
        metrics = tracker.reduce_and_format_metrics(allreduce, expected_tokens=4)
        assert metrics["tokens_general"] == 3
        assert metrics["tokens_tool"] == 1
        assert metrics["loss_general"] == pytest.approx(4.0)
        assert metrics["loss_tool"] == pytest.approx(3.0)

        # 3. A single-rank invalid supervised channel ID fails on both ranks without hanging.
        tracker.reset_step("cpu")
        bad_ids = torch.tensor([[0, 1, 0]]) if rank == 0 else torch.tensor([[1, 0, 2]])
        tracker.accumulate(losses, bad_ids, labels)
        with pytest.raises(ValueError, match="1 supervised token"):
            tracker.reduce_and_format_metrics(allreduce, expected_tokens=4)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_channel_loss_gloo_allreduce_and_synchronized_errors(tmp_path: Path):
    mp.spawn(_gloo_channel_loss_worker, args=(str(tmp_path / "gloo_init"),), nprocs=2)
