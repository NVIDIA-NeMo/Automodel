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

"""Decision examples resolve their native recipes without creating models."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from nemo_automodel.recipes.base_recipe import BaseRecipe


@pytest.mark.parametrize(
    "filename",
    [
        "clm_soc_triage.yaml",
        "clef_soc_triage_lora.yaml",
        "clef_soc_triage_heads.yaml",
        "nemotron_decision_soc_triage_lora.yaml",
        "nemotron_decision_support_routing_lora.yaml",
        "gs1_distribution_sft.yaml",
    ],
)
def test_example_recipe_targets_resolve(filename):
    root = Path(__file__).resolve().parents[3]
    config = yaml.safe_load((root / "examples" / "decision" / filename).read_text())
    module, _, name = config["recipe"].rpartition(".")
    recipe = getattr(importlib.import_module(module), name)
    assert issubclass(recipe, BaseRecipe)
    assert callable(recipe.setup)
    assert callable(recipe.run_train_validation_loop)


@pytest.mark.parametrize("local_batch,global_batch", [(0, 4), (2, 0), (2, 3), (2, 2)])
def test_clef_rejects_nonpositive_or_nondivisible_batches(local_batch, global_batch):
    from nemo_automodel.components.loss.decision import DecisionLossConfig
    from nemo_automodel.recipes.decision.train_clef import TrainClefDecisionRecipe

    recipe = TrainClefDecisionRecipe.__new__(TrainClefDecisionRecipe)
    recipe.loss_config = DecisionLossConfig()
    recipe.cfg = {"train.local_batch_size": local_batch, "train.global_batch_size": global_batch}
    recipe._get_dp_group_size = lambda: 2
    with pytest.raises(ValueError, match="batch_size"):
        recipe._train()


def test_clef_tiny_training_split_cannot_report_success_without_an_optimizer_step(tmp_path):
    from nemo_automodel.components.loss.decision import DecisionLossConfig
    from nemo_automodel.recipes.decision.train_clef import TrainClefDecisionRecipe

    recipe = TrainClefDecisionRecipe.__new__(TrainClefDecisionRecipe)
    recipe.loss_config = DecisionLossConfig()
    recipe.cfg = {"train.local_batch_size": 2, "train.global_batch_size": 32}
    recipe._get_dp_group_size = lambda: 1
    recipe._get_dp_rank = lambda: 0
    recipe.splits = {"train": list(range(16))}
    recipe.output_dir = tmp_path / "run"
    with pytest.raises(ValueError, match="no complete optimizer batch"):
        recipe._train()
    assert not recipe.output_dir.exists()


def test_clef_reward_only_validation_does_not_require_accuracy():
    from nemo_automodel.recipes.decision.train_clef import TrainClefDecisionRecipe

    recipe = TrainClefDecisionRecipe.__new__(TrainClefDecisionRecipe)
    recipe.splits = {"validation": []}
    recipe.evaluate = lambda split: {"overall": {"reward": 0.75}}
    assert recipe._val_score("reward") == 0.75
    with pytest.raises(ValueError, match="validation metric 'accuracy' is unavailable"):
        recipe._val_score("accuracy")


@pytest.mark.parametrize("metric", ["brier", "nll", "ece", "records", "n"])
def test_native_recipes_reject_metrics_that_cannot_be_maximized(metric):
    from nemo_automodel.components.config.loader import ConfigNode
    from nemo_automodel.components.loss.decision import DecisionLossConfig
    from nemo_automodel.components.models.clm.heads import CLMHeadConfig
    from nemo_automodel.recipes.decision.train_clef import TrainClefDecisionRecipe
    from nemo_automodel.recipes.decision.train_clm_heads import TrainCLMHeadsRecipe

    clef = TrainClefDecisionRecipe.__new__(TrainClefDecisionRecipe)
    with pytest.raises(ValueError, match="train.eval_metric"):
        clef._val_score(metric)
    clm = TrainCLMHeadsRecipe(ConfigNode({"train": {"eval_metric": metric}}))
    clm.loss_config = DecisionLossConfig()
    heads = CLMHeadConfig(4, 4, 2, 2, "gelu", False, False).build()
    with pytest.raises(ValueError, match="train.eval_metric"):
        clm._train(heads)


def test_clm_reward_only_training_and_validation_use_explicit_utilities(tmp_path):
    import torch

    from nemo_automodel.components.config.loader import ConfigNode
    from nemo_automodel.components.loss.decision import DecisionLossConfig
    from nemo_automodel.components.models.clm.heads import CLMHeadConfig, CLMHeadPair, EmbeddingTable, collect_clm_texts
    from nemo_automodel.recipes.decision.train_clm_heads import TrainCLMHeadsRecipe

    record = {
        "id": "reward-only",
        "state": "A fictional event",
        "questions": {"pick": {"type": "choice", "criteria": {"a": "A", "b": "B"}}},
        "rewards": {"pick": {"a": 0.0, "b": 1.0}},
    }
    torch.manual_seed(7)
    recipe = TrainCLMHeadsRecipe(
        ConfigNode(
            {
                "train": {"epochs": 1, "batch_size": 1, "eval_metric": "reward", "train_logit_scale": False},
                "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.1},
                "lr_scheduler": {"lr_decay_style": "constant", "lr_warmup_steps": 0},
            }
        )
    )
    recipe.loss_config = DecisionLossConfig(mode="rl", kl_coef=0.0)
    recipe.tag = "rl"
    recipe.seed = 7
    recipe.device = torch.device("cpu")
    recipe.output_dir = tmp_path
    recipe.slice_keys = []
    recipe.splits = {"train": [record], "validation": [record]}
    texts = collect_clm_texts([record])
    recipe.table = EmbeddingTable(texts, torch.randn(len(texts), 8))
    head = CLMHeadConfig(
        hidden_size=8, width=8, depth=2, projection_dim=4, activation="gelu", layer_norm=False, residual=False
    ).build()
    before = {name: value.detach().clone() for name, value in head.named_parameters()}
    trained = recipe._train(head)
    assert isinstance(trained, CLMHeadPair)
    assert (tmp_path / "training_log.jsonl").exists()
    assert not head.logit_scale.requires_grad
    assert head.logit_scale.grad is None
    torch.testing.assert_close(head.logit_scale, before["logit_scale"], atol=0, rtol=0)
    assert any(not torch.equal(value, before[name]) for name, value in head.named_parameters() if name != "logit_scale")


def test_primary_and_head_optimizers_resolve_independently_from_yaml():
    import torch

    from nemo_automodel.components.config.loader import ConfigNode
    from nemo_automodel.recipes._typed_config import RecipeConfig

    raw = ConfigNode(
        {
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.02},
            "head_optimizer": {"_target_": "torch.optim.AdamW", "lr": 0.003, "weight_decay": 0.0},
        }
    )
    config = RecipeConfig(raw)
    first = torch.nn.Linear(2, 1)
    second = torch.nn.Linear(2, 1)
    primary = config.optimizer.build(first)
    head = config.head_optimizer.build(second)
    assert isinstance(primary[0], torch.optim.SGD)
    assert isinstance(head[0], torch.optim.AdamW)
    assert primary[0].param_groups[0]["lr"] == 0.02
    assert head[0].param_groups[0]["lr"] == 0.003
    assert config.head_optimizer is config.head_optimizer
    assert config.optimizer is config.optimizer
    assert config.head_optimizer is not config.optimizer
    assert RecipeConfig(ConfigNode({})).head_optimizer is None


def test_clm_example_native_optimizer_and_schedule_build_without_gpu():
    import torch

    from nemo_automodel.components.config.loader import ConfigNode
    from nemo_automodel.components.training.step_scheduler import StepSchedulerConfig
    from nemo_automodel.recipes._typed_config import RecipeConfig

    root = Path(__file__).resolve().parents[3]
    config = RecipeConfig(ConfigNode(yaml.safe_load((root / "examples/decision/clm_soc_triage.yaml").read_text())))
    model = torch.nn.Linear(2, 1)
    optimizer = config.optimizer.build(model)
    schedule = StepSchedulerConfig(global_batch_size=2, num_epochs=2, max_steps=6, preemption_signal=None).build(
        dataloader=None, dp_group_size=1, local_batch_size=2
    )
    schedulers = config.lr_scheduler.build(optimizer, schedule)
    assert len(schedulers) == 1
    assert schedulers[0].lr_decay_steps == 6
    assert schedulers[0].lr_warmup_steps == 0
    schedulers[0].step(1)
    assert 0 < optimizer[0].param_groups[0]["lr"] < 5e-4


def test_clm_configured_sgd_update_matches_unpadded_ce_reference(tmp_path):
    import copy

    import torch
    from torch.nn import functional

    from nemo_automodel.components.config.loader import ConfigNode
    from nemo_automodel.components.loss.decision import DecisionLossConfig
    from nemo_automodel.components.models.clm.heads import CLMHeadConfig, EmbeddingTable, collect_clm_texts
    from nemo_automodel.recipes.decision.train_clm_heads import TrainCLMHeadsRecipe

    record = {
        "id": "sgd-step",
        "state": "A fictional event",
        "questions": {"pick": {"type": "choice", "criteria": {"a": "A", "b": "B"}}},
        "answers": {"pick": "b"},
    }
    torch.manual_seed(11)
    recipe = TrainCLMHeadsRecipe(
        ConfigNode(
            {
                "train": {"epochs": 1, "batch_size": 1, "grad_clip": 1e6},
                "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.03},
            }
        )
    )
    recipe.loss_config = DecisionLossConfig(label_smoothing=0.0, brier_weight=0.0, ordinal_weight=0.0)
    recipe.tag = "sft"
    recipe.seed = 11
    recipe.device = torch.device("cpu")
    recipe.output_dir = tmp_path
    recipe.splits = {"train": [record]}
    texts = collect_clm_texts([record])
    recipe.table = EmbeddingTable(texts, torch.randn(len(texts), 8))
    head = CLMHeadConfig(
        hidden_size=8, width=8, depth=2, projection_dim=4, activation="gelu", layer_norm=False, residual=False
    ).build()
    reference = copy.deepcopy(head)
    reference_logits, targets = recipe._forward(reference, [record])
    loss = functional.cross_entropy(reference_logits[0][0].values[None], torch.tensor([targets[0][0].label]))
    loss.backward()
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.03)
    reference_optimizer.step()
    trained = recipe._train(head)
    for name, parameter in reference.named_parameters():
        torch.testing.assert_close(dict(trained.named_parameters())[name], parameter, atol=1e-7, rtol=1e-6)


def test_clm_setup_rejects_empty_split_before_loading_encoder(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import torch

    from nemo_automodel.components.config.loader import ConfigNode
    from nemo_automodel.recipes.decision import train_clm_heads

    empty = tmp_path / "empty.jsonl"
    empty.touch()
    monkeypatch.setattr(
        train_clm_heads, "initialize_distributed", lambda **kwargs: SimpleNamespace(device=torch.device("cpu"))
    )
    recipe = train_clm_heads.TrainCLMHeadsRecipe(ConfigNode({"data": {"train": str(empty)}}))
    with pytest.raises(ValueError, match="data.train must contain at least one record"):
        recipe.setup()


def test_clef_setup_preserves_normalized_checkpoint_config(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import torch

    from nemo_automodel import NeMoAutoModelForImageTextToText
    from nemo_automodel.components.config.loader import ConfigNode
    from nemo_automodel.components.models.clef.joint_schema_head import ClefHeadConfig
    from nemo_automodel.recipes.decision import train_clef

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output = torch.nn.Embedding(8, 8).requires_grad_(False)

        def get_output_embeddings(self) -> torch.nn.Embedding:
            """Return the frozen output table with weight of shape [vocabulary, hidden]."""
            return self.output

    root = Path(train_clef.__file__).resolve().parents[3]
    config = yaml.safe_load((root / "examples/decision/clef_soc_triage_heads.yaml").read_text())
    config.update(mode="eval", output_dir=str(tmp_path / "run"))
    record = {"id": "one", "state": "text", "questions": {"pick": {"type": "choice", "criteria": {"a": "A", "b": "B"}}}}
    data = tmp_path / "data.jsonl"
    import json

    data.write_text(json.dumps(record) + "\n")
    for split in ("train", "validation", "test"):
        config["data"][split] = str(data)
    monkeypatch.setattr(
        train_clef, "initialize_distributed", lambda **kwargs: SimpleNamespace(device=torch.device("cpu"), world_size=1)
    )
    monkeypatch.setattr(train_clef, "create_distributed_setup_from_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        train_clef.TrainClefDecisionRecipe,
        "_distributed_setup_attributes",
        lambda *args: (None, SimpleNamespace(tp_size=1, cp_size=1), None, None, None, False, None, None, False),
    )
    monkeypatch.setattr(train_clef.TrainClefDecisionRecipe, "_get_dp_rank", lambda *args: 0)
    monkeypatch.setattr(train_clef.TrainClefDecisionRecipe, "_dp_group", lambda *args: None)
    monkeypatch.setattr(NeMoAutoModelForImageTextToText, "from_pretrained", lambda *args, **kwargs: Backbone())

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=[1])

    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: Tokenizer())
    head = ClefHeadConfig(hidden_size=8, width=8, routing_layers=1, layers=1, heads=2, feedforward=16).build()
    monkeypatch.setattr(train_clef, "load_joint_head", lambda *args, **kwargs: head)
    recipe = train_clef.TrainClefDecisionRecipe(ConfigNode(config))
    try:
        recipe.setup()
        assert recipe.checkpointer.config is not recipe.cfg.checkpoint
        assert recipe.checkpointer.config.checkpoint_dir == str(tmp_path / "run")
        assert str(recipe.cfg.checkpoint.checkpoint_dir) == "checkpoints/"
        assert recipe.checkpointer.config.model_save_format == recipe.cfg.checkpoint.model_save_format
        assert len(recipe.splits["train"]) == 1
        assert recipe.lexical.rows.shape == (1, 8)
    finally:
        if hasattr(recipe, "checkpointer"):
            recipe.checkpointer.close()


@pytest.mark.parametrize("entrypoint", ["setup", "run_train_validation_loop"])
@pytest.mark.parametrize("stale_pointer", [False, True])
def test_clef_training_rejects_disabled_checkpoints_before_training_or_loading_old_stage(
    tmp_path, monkeypatch, entrypoint, stale_pointer
):
    from types import SimpleNamespace

    from nemo_automodel.components.config.loader import ConfigNode
    from nemo_automodel.recipes.decision import train_clef

    output = tmp_path / "run"
    if stale_pointer:
        old_stage = output / "old-stage"
        old_stage.mkdir(parents=True)
        (output / "LOWEST_VAL").symlink_to(old_stage.name)
    recipe = train_clef.TrainClefDecisionRecipe(ConfigNode({"mode": "train", "checkpoint": {"enabled": False}}))
    recipe.mode = "train"
    recipe.output_dir = output
    recipe.splits = {}
    observed = []
    recipe._train = lambda: observed.append("train")
    recipe._load_stage = lambda path: observed.append(path)
    recipe.checkpointer = SimpleNamespace(finalize=lambda: None)
    monkeypatch.setattr(train_clef, "initialize_distributed", lambda **kwargs: SimpleNamespace(world_size=1))
    with pytest.raises(ValueError, match="checkpoint.enabled=true"):
        getattr(recipe, entrypoint)()
    assert observed == []
    assert not (output / "metrics_test.json").exists()
    assert (output / "LOWEST_VAL").is_symlink() == stale_pointer


def test_nemotron_decision_selection_prefers_accuracy_then_lower_cross_entropy():
    from nemo_automodel.recipes.decision.train_nemotron_decision import selection_value

    assert selection_value(9, 0.3) < selection_value(9, 0.4)
    assert selection_value(9, 1000.0) < selection_value(8, 0.0)  # one more correct row outranks any CE
    # exact at any validation size: 90,000 vs 89,999 correct of 100,000 rows
    assert selection_value(90_000, 99.0) < selection_value(89_999, 0.0)
    assert selection_value(10**9, 99.0) < selection_value(10**9 - 1, 0.0)


@pytest.mark.parametrize("batch,world", [(0, 1), (6, 4), (-4, 2)])
def test_nemotron_decision_rejects_batches_that_do_not_split_over_dp(batch, world):
    from nemo_automodel.recipes.decision.train_nemotron_decision import TrainNemotronDecisionRecipe

    recipe = TrainNemotronDecisionRecipe.__new__(TrainNemotronDecisionRecipe)
    recipe.cfg = {"train.global_batch_size": batch}
    recipe._get_dp_group_size = lambda: world
    recipe._get_dp_rank = lambda: 0
    with pytest.raises(ValueError, match="global_batch_size"):
        recipe._train()


def test_nemotron_decision_examples_keep_the_reference_training_contract():
    root = Path(__file__).resolve().parents[3] / "examples" / "decision"
    for name in ("nemotron_decision_soc_triage_lora.yaml", "nemotron_decision_support_routing_lora.yaml"):
        config = yaml.safe_load((root / name).read_text())
        assert "dlm_paradigm" not in config["model"] and not config["model"].get("trust_remote_code")
        assert (config["peft"]["dim"], config["peft"]["alpha"], config["peft"]["dropout"]) == (32, 64, 0.0)
        assert config["optimizer"]["lr"] == 1.0e-4 and config["optimizer"]["betas"] == [0.9, 0.95]
        assert config["seed"] == 101 and config["train"]["global_batch_size"] == 16
        assert config["train"]["canonical_fraction"] == 0.5
        # Plain (soft-)cross-entropy over the options: the shared objective with its extra SFT terms disabled.
        loss = config["loss"]
        assert loss["mode"] == "sft" and loss["soft_label_kl_weight"] == 0.0
        assert (loss["label_smoothing"], loss["brier_weight"], loss["ordinal_weight"]) == (0.0, 0.0, 0.0)
        assert not any("head" in module or "embed" in module for module in config["peft"]["target_modules"])


def test_gs1_example_trains_the_former_gs1_objective_on_the_shared_recipe():
    from nemo_automodel.components.config.loader import ConfigNode
    from nemo_automodel.components.loss.decision import DecisionLossConfig
    from nemo_automodel.components.models.gs1.reader import GS1ReaderConfig

    config = yaml.safe_load(
        (Path(__file__).resolve().parents[3] / "examples/decision/gs1_distribution_sft.yaml").read_text()
    )
    assert config["recipe"] == "nemo_automodel.recipes.decision.train_nemotron_decision.TrainNemotronDecisionRecipe"
    assert isinstance(ConfigNode(config["reader"]).instantiate(), GS1ReaderConfig)
    assert config["peft"] is None and config["train"]["canonical_fraction"] == 1.0
    assert config["model"]["revision"] == config["model"]["code_revision"]
    assert config["checkpoint"]["save_consolidated"] == "every"
    assert config["lr_scheduler"]["lr_decay_style"] == "constant" and config["train"]["warmup_fraction"] == 0.0
    # Soft labels replace the gold target: distribution NLL + brier_weight * Brier (GS1DecisionObjective's gradients).
    loss = ConfigNode(config["loss"]).instantiate()
    assert isinstance(loss, DecisionLossConfig) and loss.mode == "sft"
    assert (loss.label_smoothing, loss.brier_weight, loss.ordinal_weight) == (0.0, 1.0, 0.0)
    assert loss.soft_label_kl_weight == 0.0 and not loss.soft_label_gold_mask


class _TinyNemotronDecision(torch.nn.Module):
    """The parameter layout and accessors ``NemotronDecisionReaderConfig`` reads; no forward."""

    def __init__(self, vocab: int, mask_token_id: int, max_position_embeddings: int) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            architectures=["NemotronForDecision"],
            model_type="ministral3",
            is_causal=False,
            mask_token_id=mask_token_id,
            max_position_embeddings=max_position_embeddings,
        )
        self.encoder = torch.nn.Module()
        self.encoder.embed_tokens = torch.nn.Embedding(vocab, 4)
        self.encoder.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
        self.encoder.norm = torch.nn.LayerNorm(4)
        self.head = torch.nn.Linear(4, vocab, bias=False)

    def get_input_embeddings(self) -> torch.nn.Module:
        return self.encoder.embed_tokens

    def get_output_embeddings(self) -> torch.nn.Module:
        return self.head


def _nemotron_reader(checkpoint: Path, *, max_tokens: int, max_position_embeddings: int = 8192):
    from nemo_automodel.components.models.nemotron_decision.reader import NemotronDecisionReaderConfig
    from tests.unit_tests.models.nemotron_decision.char_tokenizer import MASK, char_tokenizer

    tokenizer = char_tokenizer()
    model = _TinyNemotronDecision(len(tokenizer), tokenizer.convert_tokens_to_ids(MASK), max_position_embeddings)
    reader = NemotronDecisionReaderConfig().build(
        model,
        tokenizer,
        model_path=str(checkpoint),
        revision=None,
        max_tokens=max_tokens,
        peft=False,
        device=torch.device("cpu"),
    )
    return reader, model, tokenizer


def test_nemotron_reader_keeps_the_trainable_scope_read_limit_and_stage_identity(tmp_path):
    import hashlib
    import json

    from nemo_automodel.components.models.nemotron_decision.serving_prompt import DecisionContract, readout_token_ids
    from tests.unit_tests.models.nemotron_decision.char_tokenizer import MASK, write_contract

    checkpoint = write_contract(tmp_path / "ckpt")
    reader, model, tokenizer = _nemotron_reader(checkpoint, max_tokens=64, max_position_embeddings=64)
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable == {"encoder.layers.0.weight", "encoder.layers.0.bias", "encoder.norm.weight", "encoder.norm.bias"}
    contract = DecisionContract.from_pretrained(checkpoint)
    token_ids = list(readout_token_ids(tokenizer, contract))
    torch.testing.assert_close(torch.stack([reader.head_rows[t] for t in token_ids]), model.head.weight[token_ids])
    # The values the recipe wrote to stage.json before the reader existed, so existing stages still load.
    assert reader.identity() == {
        "format": "nemotron-decision-stage-v1",
        "mask_token_id": tokenizer.convert_tokens_to_ids(MASK),
        "readout_token_ids_sha256": hashlib.sha256(json.dumps(token_ids).encode()).hexdigest(),
        "decision_contract_sha256": contract.sha256,
    }
    # The read limit is min(decision.json max_input_tokens, max_position_embeddings).
    assert reader.max_input_tokens == 64
    with pytest.raises(ValueError, match=r"data.max_tokens must be in \[1, 64\]"):
        _nemotron_reader(checkpoint, max_tokens=65, max_position_embeddings=64)


@pytest.mark.parametrize("soft_label_kl_weight,trained", [(0.0, ["gold", "soft"]), (0.5, ["gold"])])
def test_nemotron_decision_reads_each_supervised_question_and_counts_unreadable_ones(
    tmp_path, soft_label_kl_weight, trained
):
    from nemo_automodel.components.datasets.decision.records import validate_record
    from nemo_automodel.components.loss.decision import DecisionLossConfig
    from nemo_automodel.recipes.decision.train_nemotron_decision import TrainNemotronDecisionRecipe
    from tests.unit_tests.models.nemotron_decision.char_tokenizer import write_contract

    record = {
        "id": "r1",
        "state": {"alert": "x"},
        "questions": {
            "gold": {"type": "noul", "instructions": "Escalate?"},
            "soft": {"type": "noul", "instructions": "Page?"},
            "reward": {"type": "noul", "instructions": "Close?"},
            "unsupervised": {"type": "noul", "instructions": "Notify?"},
            "unreadable": {"type": "noul"},  # the decision contract needs instructions
        },
        "answers": {"gold": "true"},
        "soft_labels": {"soft": {"true": 0.9, "false": 0.1}},
        "rewards": {"reward": {"true": 1.0, "false": 0.0}},
    }
    validate_record(record)
    recipe = TrainNemotronDecisionRecipe.__new__(TrainNemotronDecisionRecipe)
    recipe.reader, _, _ = _nemotron_reader(write_contract(tmp_path / "ckpt"), max_tokens=4096)
    recipe.loss_config = DecisionLossConfig(mode="sft", soft_label_kl_weight=soft_label_kl_weight)
    recipe.loss_fn = recipe.loss_config.build()

    decisions, skipped = recipe._encode_split([record], train=True)
    assert [d.prompt.question_id for d in decisions] == trained and skipped == 1
    for decision in decisions:
        assert decision.target.option_ids == decision.prompt.labels
    if "soft" in trained:
        soft = decisions[trained.index("soft")]
        assert dict(zip(soft.prompt.labels, soft.target.soft_labels, strict=True)) == pytest.approx(
            {"true": 0.9, "false": 0.1}
        )
    decisions, skipped = recipe._encode_split([record], train=False)
    assert [d.prompt.question_id for d in decisions] == ["gold", "reward"] and skipped == 1


def test_nemotron_decision_setup_rejects_a_mismatched_readout(tmp_path: Path) -> None:
    """Recipe setup rejects a checkpoint whose declared readout differs from its model mask."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch
    from transformers.models.ministral3.configuration_ministral3 import Ministral3Config

    from nemo_automodel.components.config.loader import ConfigNode
    from nemo_automodel.components.models.nemotron_decision.model import NemotronForDecision
    from nemo_automodel.recipes.decision.train_nemotron_decision import TrainNemotronDecisionRecipe
    from tests.unit_tests.models.nemotron_decision.char_tokenizer import write_contract

    config = Ministral3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=128,
        mask_token_id=3,
        architectures=["NemotronForDecision"],
        attn_implementation="sdpa",
    )
    model = NemotronForDecision(config)
    checkpoint = write_contract(tmp_path / "checkpoint", readout_token_id=4)
    model.config.save_pretrained(checkpoint)
    recipe = TrainNemotronDecisionRecipe(
        ConfigNode(
            {
                "mode": "eval",
                "output_dir": str(tmp_path / "run"),
                "model": {
                    "_target_": "nemo_automodel.NeMoAutoModelForCausalLM.from_pretrained",
                    "pretrained_model_name_or_path": str(checkpoint),
                },
            }
        )
    )
    topology = (None, SimpleNamespace(tp_size=1, cp_size=1), None, None, None, False, None, None, False)
    recipe_module = "nemo_automodel.recipes.decision.train_nemotron_decision"
    with (
        patch(
            f"{recipe_module}.initialize_distributed",
            return_value=SimpleNamespace(device=torch.device("cpu"), world_size=1),
        ),
        patch(f"{recipe_module}.setup_logging"),
        patch(f"{recipe_module}.create_distributed_setup_from_config"),
        patch.object(recipe, "_distributed_setup_attributes", return_value=topology),
        patch.object(recipe.cfg.model, "instantiate", return_value=model),
        pytest.raises(ValueError, match="readout_token_id 4 differs from the model config's mask_token_id 3"),
    ):
        recipe.setup()


def test_nemotron_decision_packed_eval_reports_validation_and_test(tmp_path):
    """Packed ``mode: eval`` writes metrics and predictions for both splits (they live in packed_decisions)."""
    from nemo_automodel.recipes.decision.train_nemotron_decision import TrainNemotronDecisionRecipe

    recipe = TrainNemotronDecisionRecipe.__new__(TrainNemotronDecisionRecipe)
    recipe.mode = "eval"
    recipe.packed_layout = True
    recipe.decisions = {}
    recipe.packed_decisions = {"validation": [object()], "test": [object()]}
    recipe.skipped = {"validation": 0, "test": 0}
    recipe.output_dir = tmp_path / "run"
    recipe.dist_env = SimpleNamespace(is_main=True)
    recipe.cfg = SimpleNamespace(get=lambda key, default=None: default)
    recipe.checkpointer = SimpleNamespace(finalize=lambda: None)
    recipe.evaluate = lambda split: ({"overall": {"accuracy": 1.0, "nll": 0.1}}, [{"split": split}])

    recipe.run_train_validation_loop()

    for split in ("validation", "test"):
        assert (recipe.output_dir / f"metrics_{split}.json").exists()
        assert (recipe.output_dir / f"predictions_{split}.jsonl").exists()


@pytest.mark.parametrize(
    "identity,stage",
    [
        ({"base": "ckpt"}, {"base": "ckpt", "layout": "packed", "validation": None}),
        ({"base": "ckpt", "layout": "packed"}, {"base": "ckpt", "validation": None}),
    ],
)
def test_nemotron_decision_stage_guard_refuses_layout_mismatch_both_ways(tmp_path, identity, stage):
    """A packed stage refuses a single-question run and the other way round; neither loads silently."""
    import json

    from nemo_automodel.recipes.decision.train_nemotron_decision import TrainNemotronDecisionRecipe

    stage_dir = tmp_path / "step_00000003"
    stage_dir.mkdir()
    (stage_dir / "stage.json").write_text(json.dumps(stage))
    recipe = TrainNemotronDecisionRecipe.__new__(TrainNemotronDecisionRecipe)
    recipe.identity = identity
    with pytest.raises(ValueError, match=r"different \['layout'\]; refusing to load it"):
        recipe._load_stage(stage_dir)
