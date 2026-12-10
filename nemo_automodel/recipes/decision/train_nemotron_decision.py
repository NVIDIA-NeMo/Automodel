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

"""Post-train Nemotron 3.5 Decision checkpoints on SystemOne records (LoRA or backbone fine-tuning).

Every question of a record is its own read. The model-specific part of a read is a ``DecisionReader`` chosen by the
``reader:`` block (default: ``NemotronDecisionReaderConfig``; GS1 checkpoints use ``GS1ReaderConfig``). For Nemotron
3.5 Decision, a read is rendered with the checkpoint's own decision contract
(``decision_template.jinja`` and ``decision.json``: the question's option order and the checkpoint's codes), which
ends in the mask token. The bidirectional Ministral 3 encoder reads it, and the frozen decision head's logits at the
mask, restricted to the option codes, give the answer distribution. Supervision, the objective and the metrics are the shared decision
components: ``question_targets`` aligns answers, rewards and soft labels with each prompt's option order,
``assemble_decision_batch`` and ``DecisionLoss`` (``loss.mode: sft``) compute the loss, and ``DecisionEvaluator``
scores validation and test. Training reads keep the checkpoint's option order unless ``train.canonical_fraction`` is
below 1, in which case the remaining share is shuffled and re-coded by position.

* ``peft`` set: LoRA on the attention/MLP projections; embeddings and the decision head stay frozen.
* ``peft: null``: backbone fine-tuning of the encoder blocks and final norm; embeddings and the decision head stay frozen.
* ``mode: eval`` scores the configured checkpoint (or ``init_from`` stage) on validation and test.
* ``train.packed_layout: true``: the packed layout -- one read per record instead of one read per question. The
  state is rendered once, every question of the record follows with its own mask, and
  ``train.global_batch_size`` counts states (records). Needs the Nemotron reader, a checkpoint with a state
  separator (``state_end_token_id``) and SDPA attention (``model.attn_implementation: sdpa``; the bool pair
  mask is not applied by eager attention). A stage trained packed records ``"layout": "packed"`` in its
  identity, and evaluation scores the same per-question rows through the packed reads. Default false: every
  question is its own read, exactly as above.

Validation selects the published stage (``LOWEST_VAL``): most correct validation decisions, then lowest NLL; for LoRA
the starting checkpoint (step 0) is a saved, selectable stage; backbone fine-tuning selects among trained stages. Report
the test split separately; the validation split is not an untouched test. Export a selected stage as a complete
servable checkpoint with ``examples/decision/export_nemotron_decision.py``.

Run with::

    automodel examples/decision/nemotron_decision_support_routing_lora.yaml --nproc-per-node 1
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from nemo_automodel.components.checkpoint.utils import (
    is_checkpoint_incomplete,
    read_checkpoint_pointer,
    unwrap_ddp_model,
)
from nemo_automodel.components.config._arg_parser import parse_args_and_load_config
from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.datasets.decision.records import (
    QuestionTarget,
    load_records,
    pad_and_shard_records,
    question_targets,
    validate_record,
)
from nemo_automodel.components.distributed.init_utils import initialize_distributed
from nemo_automodel.components.eval.decision.metrics import DecisionEvaluator, save_summary
from nemo_automodel.components.loggers.log_utils import setup_logging
from nemo_automodel.components.loss.decision import DecisionLossConfig
from nemo_automodel.components.loss.decision_batch import DecisionTargets, QuestionLogits, assemble_decision_batch
from nemo_automodel.components.models.common.decision_reader import DecisionRead, DecisionReader
from nemo_automodel.components.models.nemotron_decision.export import checkpoint_fingerprint
from nemo_automodel.components.models.nemotron_decision.packed_layout import PackedRead
from nemo_automodel.components.models.nemotron_decision.reader import (
    NemotronDecisionReader,
    NemotronDecisionReaderConfig,
)
from nemo_automodel.components.training.step_scheduler import StepSchedulerConfig
from nemo_automodel.components.training.utils import clip_grad_norm
from nemo_automodel.recipes._dist_utils import create_distributed_setup_from_config
from nemo_automodel.recipes._typed_config import RecipeConfig
from nemo_automodel.recipes.base_recipe import BaseRecipe

logger = logging.getLogger(__name__)

MODES = ("eval", "train")


def selection_value(correct: int, cross_entropy: float) -> float:
    """Lower-is-better scalar that orders stages by correct validation decisions, then by lower cross-entropy.

    The cross-entropy term lies in ``[0, 0.99]``, below the gap of one correct decision, so the order is exactly
    lexicographic for any validation size (every stage is scored on the same validation decisions).

    Args:
        correct: Number of correctly decided labelled validation questions.
        cross_entropy: Mean validation cross-entropy, the evaluator's ``nll`` (clipped to 99).
    """
    return -float(correct) + min(cross_entropy, 99.0) / 100.0


@dataclasses.dataclass(frozen=True)
class _Decision:
    """One supervised question of a record, encoded in the checkpoint's option order.

    Attributes:
        record: The validated SystemOne record that holds the question.
        prompt: Serving prompt of the question (option labels and codes in prompt order).
        target: Supervision aligned with ``prompt.labels``.
    """

    record: dict[str, Any]
    prompt: DecisionRead
    target: QuestionTarget


@dataclasses.dataclass(frozen=True)
class _PackedDecision:
    """One record in the packed layout: its packed read and every kept question's supervision.

    Attributes:
        record: The validated SystemOne record.
        read: Packed read of the record (state once, every kept question with its own mask).
        targets: Supervision of ``read.questions``, in the same order.
    """

    record: dict[str, Any]
    read: PackedRead
    targets: tuple[QuestionTarget, ...]


@dataclasses.dataclass(frozen=True)
class _PreparedUnit:
    """One training unit encoded and ready to score in the loss loop.

    Attributes:
        record_id: ID of the unit's record.
        questions: The unit's questions in target order (one in the single-question layout).
        targets: Loss targets of the unit, on the recipe device.
        packed_read: The record's packed read in the packed layout; ``None`` otherwise.
    """

    record_id: str
    questions: tuple[DecisionRead, ...]
    targets: DecisionTargets
    packed_read: PackedRead | None = None


class TrainNemotronDecisionRecipe(BaseRecipe):
    """LoRA or full post-training of Nemotron 3.5 Decision checkpoints (see module docstring)."""

    # Set from ``train.packed_layout`` in ``setup``; the class default keeps a recipe that was not set up
    # through ``setup`` (tests build them by hand) on the single-question layout.
    packed_layout: bool = False

    def __init__(self, cfg: RecipeConfig | ConfigNode) -> None:
        """Store the recipe configuration."""
        self.cfg = cfg if isinstance(cfg, RecipeConfig) else RecipeConfig(cfg)

    # ------------------------------------------------------------------ setup
    def setup(self) -> None:
        """Check the checkpoint contract, build the model, encode the splits and the optimizer."""
        self.dist_env = initialize_distributed(
            backend=self.cfg.get("dist_env.backend", "nccl"),
            timeout_minutes=self.cfg.get("dist_env.timeout_minutes", 30),
        )
        setup_logging()
        self.mode = self.cfg.get("mode", "train")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.mode == "train" and not self.cfg.checkpoint.enabled:
            raise ValueError("training requires checkpoint.enabled=true for validation-selected stages")
        self.loss_config: DecisionLossConfig = (
            self.cfg.loss.instantiate() if self.cfg.get("loss", None) is not None else DecisionLossConfig()
        )
        if self.loss_config.mode != "sft":
            raise ValueError("Nemotron Decision post-training supports loss.mode=sft only")
        self.loss_fn = self.loss_config.build()
        self.seed = int(self.cfg.get("seed", 101))
        self.output_dir = Path(self.cfg.get("output_dir", f"runs/nemotron_decision_{self.mode}"))
        self.device = self.dist_env.device
        torch.manual_seed(self.seed)

        model_path = self.cfg.get("model.pretrained_model_name_or_path")
        revision = self.cfg.get("model.revision", None)
        reader_config = (
            self.cfg.reader.instantiate()
            if self.cfg.get("reader", None) is not None
            else NemotronDecisionReaderConfig()
        )
        reader_config.prepare(model_path, revision)

        (
            self.distributed_setup,
            self.mesh_context,
            self.distributed_config,
            self.device_mesh,
            self.moe_mesh,
            self.pp_enabled,
            self.pipeline_config,
            self.moe_parallel_config,
            self.activation_checkpointing,
        ) = self._distributed_setup_attributes(
            create_distributed_setup_from_config(self.cfg, world_size=self.dist_env.world_size)
        )
        if self.pp_enabled or self.mesh_context.tp_size > 1 or self.mesh_context.cp_size > 1:
            raise ValueError("Nemotron Decision post-training supports data parallelism only (tp=cp=pp=1)")

        self.peft_config = self.cfg.peft.instantiate() if self.cfg.get("peft", None) is not None else None
        self.model = self.cfg.model.instantiate(peft_config=self.peft_config, distributed_setup=self.distributed_setup)
        from transformers import AutoTokenizer

        self.max_tokens = int(self.cfg.get("data.max_tokens", 8192))
        self.canonical_fraction = float(self.cfg.get("train.canonical_fraction", 1.0))
        self.reader: DecisionReader[Any] = reader_config.build(
            self.model,
            AutoTokenizer.from_pretrained(
                model_path, revision=revision, trust_remote_code=self.cfg.get("model.trust_remote_code", None)
            ),
            model_path=model_path,
            revision=revision,
            max_tokens=self.max_tokens,
            peft=self.peft_config is not None,
            device=self.device,
        )
        self.packed_layout = bool(self.cfg.get("train.packed_layout", False))
        if self.packed_layout:
            nemotron = self._nemotron_reader()
            if nemotron.contract.state_end_token_id is None:
                raise ValueError(
                    "train.packed_layout needs a checkpoint with state_end_token_id (a separator contract)"
                )
            # The pair mask is a bool 4D mask, which SDPA applies; eager attention adds a 4D mask to the scores,
            # so a bool mask would mask nothing there.
            attention = unwrap_ddp_model(self.model).config._attn_implementation
            if attention != "sdpa":
                raise ValueError(f"train.packed_layout needs model.attn_implementation: sdpa, got {attention!r}")
        self.slice_keys = list(self.cfg.get("data.slice_keys", []) or [])
        self.records: dict[str, list[dict[str, Any]]] = {}
        self.decisions: dict[str, list[_Decision]] = {}
        self.packed_decisions: dict[str, list[_PackedDecision]] = {}
        self.skipped: dict[str, int] = {}
        for split in ("train", "validation", "test"):
            path = self.cfg.get(f"data.{split}", None)
            if not path:
                continue
            records = load_records(path)
            if not records:
                raise ValueError(f"data.{split} must contain at least one record")
            for record in records:
                validate_record(record)
            self.records[split] = records
            if self.packed_layout:
                self.packed_decisions[split], self.skipped[split] = self._encode_split_packed(
                    records, train=split == "train"
                )
                encoded = self.packed_decisions[split]
            else:
                self.decisions[split], self.skipped[split] = self._encode_split(records, train=split == "train")
                encoded = self.decisions[split]
            if not encoded:
                raise ValueError(f"data.{split} has no supervised text decisions")
            if self.skipped[split] and self.dist_env.is_main:
                logger.warning(
                    "data.%s: skipped %d questions (media, outside the decision contract, or over data.max_tokens=%d)",
                    split,
                    self.skipped[split],
                    self.max_tokens,
                )
        if self.mode == "train" and "train" not in (self.packed_decisions if self.packed_layout else self.decisions):
            raise ValueError("data.train is required for mode=train")
        if self.packed_layout:
            validation_labelled = any(
                target.label >= 0
                for decision in self.packed_decisions.get("validation", [])
                for target in decision.targets
            )
            has_validation = "validation" in self.packed_decisions
        else:
            validation_labelled = any(d.target.label >= 0 for d in self.decisions.get("validation", []))
            has_validation = "validation" in self.decisions
        if self.mode == "train" and has_validation and not validation_labelled:
            raise ValueError("data.validation needs gold answers: stages are selected by validation accuracy")

        checkpoint_config = copy.copy(self.cfg.checkpoint)
        checkpoint_config.checkpoint_dir = str(self.output_dir)
        self.checkpointer = checkpoint_config.build(
            dp_rank=self._get_dp_rank(),
            tp_rank=0,
            pp_rank=0,
            moe_mesh=self.moe_mesh,
            process_group=self._get_dp_group(),
        )
        self.identity = {
            "base": str(model_path),
            "revision": revision,
            "base_fingerprint": checkpoint_fingerprint(model_path) if Path(model_path).is_dir() else None,
            "method": "lora" if self.peft_config is not None else "full",
            "max_tokens": self.max_tokens,
            **self.reader.identity(),
        }
        if self.packed_layout:
            # A packed-trained stage must not be loaded silently by a single-question run, or the other way.
            self.identity["layout"] = "packed"
        init_from = self.cfg.get("init_from", None)
        if init_from:
            self._load_stage(Path(init_from))
        self.optimizer = None
        if self.mode == "train":
            self.optimizer = self.cfg.optimizer.build(
                self.model, device_mesh=self.device_mesh, is_peft=self.peft_config is not None
            )

    def _encode_split(self, records: list[dict[str, Any]], *, train: bool) -> tuple[list[_Decision], int]:
        """Encode every supervised question of ``records`` in the checkpoint's option order.

        Training keeps the questions the objective weights (a gold answer, or soft labels when they replace the
        gold target); evaluation keeps the questions the evaluator scores (a gold answer or rewards).

        Args:
            records: Validated SystemOne records of one split.
            train: Whether the split trains the model.

        Returns:
            The decisions, and the number of questions this model cannot read (media, a question that does not fit
            the checkpoint's decision contract, or a prompt longer than ``data.max_tokens``).
        """
        decisions, skipped = [], 0
        for record in records:
            for question_id in record["questions"]:
                prompt = self.reader.encode(record, question_id)
                if prompt is None:
                    skipped += 1
                    continue
                target = self._target(record, prompt)
                if train:
                    keep = float(self.loss_fn.normalization_weight(self._targets(record, target))) > 0
                else:
                    keep = target.label >= 0 or target.rewards is not None
                if keep:
                    decisions.append(_Decision(record, prompt, target))
        return decisions, skipped

    def _nemotron_reader(self) -> NemotronDecisionReader:
        """The configured reader as the Nemotron reader (packed reads are a Nemotron Decision layout).

        Raises:
            ValueError: If a different reader is configured.
        """
        if not isinstance(self.reader, NemotronDecisionReader):
            raise ValueError("train.packed_layout needs the Nemotron decision reader")
        return self.reader

    def _encode_split_packed(self, records: list[dict[str, Any]], *, train: bool) -> tuple[list[_PackedDecision], int]:
        """Encode every record of ``records`` as one packed read (packed layout only).

        Questions are kept or dropped as a record: a record is kept when at least one of its questions is
        readable and carries weight for training (a gold answer, or soft labels when they replace the gold
        target), or is scored for evaluation (a gold answer or rewards). The loss still weights each question
        as configured, so a zero-weight question inside a kept record contributes nothing. Questions this
        model cannot read, and records whose packed read is longer than ``data.max_tokens``, are counted as
        skipped questions.

        Args:
            records: Validated SystemOne records of one split.
            train: Whether the split trains the model.

        Returns:
            The packed decisions, and the number of skipped questions.
        """
        reader = self._nemotron_reader()
        decisions, skipped = [], 0
        for record in records:
            read = reader.encode_packed(record)
            if read is None:
                skipped += len(record["questions"])
                continue
            skipped += len(record["questions"]) - len(read.questions)
            targets = tuple(question_targets(record, {q.question_id: q.labels for q in read.questions}))
            if train:
                keep = float(self.loss_fn.normalization_weight(self._packed_targets(record, targets))) > 0
            else:
                keep = any(target.label >= 0 or target.rewards is not None for target in targets)
            if keep:
                decisions.append(_PackedDecision(record, read, targets))
        return decisions, skipped

    def _packed_targets(
        self,
        record: dict[str, Any],
        targets: tuple[QuestionTarget, ...],
        device: torch.device | None = None,
    ) -> DecisionTargets:
        """Loss targets of one packed record: all of its questions, with the configured question weights."""
        return DecisionTargets.from_questions(
            record_ids=[str(record["id"])],
            questions=[list(targets)],
            question_weights=self.loss_config.question_weights,
            device=device,
        )

    @staticmethod
    def _target(record: dict[str, Any], prompt: DecisionRead) -> QuestionTarget:
        """Supervision of ``prompt``'s question, aligned with the prompt's option order."""
        return question_targets(record, {prompt.question_id: prompt.labels})[0]

    def _targets(
        self, record: dict[str, Any], target: QuestionTarget, device: torch.device | None = None
    ) -> DecisionTargets:
        """One-question loss targets with the configured question weights, on ``device`` (CPU by default)."""
        return DecisionTargets.from_questions(
            record_ids=[str(record["id"])],
            questions=[[target]],
            question_weights=self.loss_config.question_weights,
            device=device,
        )

    # ------------------------------------------------------------------ scoring
    def _logits(self, prompt: DecisionRead) -> torch.Tensor:
        """Option logits of ``prompt``, fp32 tensor of shape ``[options]`` in ``prompt.labels`` order."""
        with self._autocast_context():
            return self.reader.logits(prompt)

    def _packed_logits(self, read: PackedRead) -> list[torch.Tensor]:
        """Option logits of every question of a packed read, one fp32 tensor of shape ``[options]`` per question."""
        with self._autocast_context():
            return self._nemotron_reader().packed_logits(read)

    def _prepare_question_unit(self, unit: _Decision, *, shuffle_seed: int | None) -> _PreparedUnit:
        """Encode one question and build its loss targets (no forward; scoring happens in the loss loop).

        Args:
            unit: The question to prepare.
            shuffle_seed: When set, re-encode with shuffled, re-coded options.

        Returns:
            The question in target order and its loss targets on the recipe device.
        """
        record = unit.record
        prompt = unit.prompt
        if shuffle_seed is not None:
            prompt = self.reader.encode(record, unit.prompt.question_id, shuffle_seed=shuffle_seed) or unit.prompt
        targets = self._targets(record, self._target(record, prompt), self.device)
        return _PreparedUnit(str(record["id"]), (prompt,), targets)

    def _prepare_packed_unit(self, unit: _PackedDecision, *, shuffle_seed: int | None) -> _PreparedUnit:
        """Encode one packed record and build its loss targets (no forward; scoring happens in the loss loop).

        Args:
            unit: The packed record to prepare (every kept question, one shared forward).
            shuffle_seed: When set, re-encode with shuffled, re-coded options; a packed re-encode that no
                longer fits keeps the unit's original read.

        Returns:
            The record's questions in target order, its loss targets on the recipe device, and the packed
            read to score them with.
        """
        record = unit.record
        read, targets = unit.read, unit.targets
        if shuffle_seed is not None:
            repacked = self._nemotron_reader().encode_packed(record, shuffle_seed=shuffle_seed)
            if repacked is not None:
                read = repacked
                targets = tuple(question_targets(record, {q.question_id: q.labels for q in read.questions}))
        packed_targets = self._packed_targets(record, targets, self.device)
        return _PreparedUnit(str(record["id"]), read.questions, packed_targets, read)

    def _score_unit(self, prepared: _PreparedUnit) -> list[QuestionLogits]:
        """Option logits of a prepared unit, one ``QuestionLogits`` per question in target order.

        Args:
            prepared: A unit returned by ``_prepare_question_unit`` or ``_prepare_packed_unit``; a packed
                unit carries its packed read, a single-question unit does not. Each value is an fp32 tensor
                of shape ``[options]`` in its question's prompt order.
        """
        if prepared.packed_read is not None:
            values = self._packed_logits(prepared.packed_read)
        else:
            values = [self._logits(prepared.questions[0])]
        return [
            QuestionLogits(prepared.record_id, question.question_id, question.labels, value)
            for question, value in zip(prepared.questions, values)
        ]

    @torch.no_grad()
    def evaluate(self, split: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Score every decision of ``split`` with the shared ``DecisionEvaluator``.

        Every rank runs the same number of forwards; padded duplicates are scored once. In the packed layout
        the forwards are per record (see ``_evaluate_packed``); the evaluator rows are the same per-question
        rows either way.

        Returns:
            The evaluator summary and its per-decision predictions, identical on every rank.
        """
        if self.packed_layout:
            return self._evaluate_packed(split)
        self.model.eval()
        decisions = self.decisions[split]
        world = self._get_dp_group_size()
        shard = pad_and_shard_records(range(len(decisions)), rank=self._get_dp_rank(), world_size=world)
        local = {index: self._logits(decisions[index].prompt).log_softmax(-1).tolist() for index in shard}
        gathered: list[dict[int, list[float]]] = [local]
        if dist.is_initialized() and world > 1:
            gathered = [{} for _ in range(world)]
            dist.all_gather_object(gathered, local, group=self._get_dp_group())
        log_probs: dict[int, list[float]] = {}
        for part in gathered:
            log_probs.update(part)
        evaluator = DecisionEvaluator(slice_keys=self.slice_keys)
        for index, decision in enumerate(decisions):
            target = decision.target
            evaluator.add(
                str(decision.record["id"]),
                target.question_id,
                target.option_ids,
                [math.exp(value) for value in log_probs[index]],
                target.label,
                target.rewards,
                decision.record.get("meta"),
            )
        self.model.train()
        return evaluator.summary(), evaluator.predictions()

    @torch.no_grad()
    def _evaluate_packed(self, split: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Score every packed record of ``split`` with the shared ``DecisionEvaluator`` (packed layout).

        One forward per record; every rank runs the same number of forwards and padded duplicates are scored
        once, as in the single-question layout.

        Returns:
            The evaluator summary and its per-decision predictions, identical on every rank.
        """
        self.model.eval()
        decisions = self.packed_decisions[split]
        world = self._get_dp_group_size()
        shard = pad_and_shard_records(range(len(decisions)), rank=self._get_dp_rank(), world_size=world)
        local = {
            index: [logits.log_softmax(-1).tolist() for logits in self._packed_logits(decisions[index].read)]
            for index in shard
        }
        gathered: list[dict[int, list[list[float]]]] = [local]
        if dist.is_initialized() and world > 1:
            gathered = [{} for _ in range(world)]
            dist.all_gather_object(gathered, local, group=self._get_dp_group())
        log_probs: dict[int, list[list[float]]] = {}
        for part in gathered:
            log_probs.update(part)
        evaluator = DecisionEvaluator(slice_keys=self.slice_keys)
        for index, decision in enumerate(decisions):
            for target, probs in zip(decision.targets, log_probs[index]):
                evaluator.add(
                    str(decision.record["id"]),
                    target.question_id,
                    target.option_ids,
                    [math.exp(value) for value in probs],
                    target.label,
                    target.rewards,
                    decision.record.get("meta"),
                )
        self.model.train()
        return evaluator.summary(), evaluator.predictions()

    # ------------------------------------------------------------------ stage I/O
    def _save_stage(self, path: Path, validation: dict[str, Any] | None) -> None:
        """Publish the trainable weights (LoRA adapter or consolidated full weights) as an immutable stage."""
        self.checkpointer.lifecycle.reserve(str(path))
        self.checkpointer.save_model(unwrap_ddp_model(self.model), str(path), peft_config=self.peft_config)
        value = selection_value(validation["correct"], validation["nll"]) if validation else None

        def write_metadata() -> None:
            (path / "stage.json").write_text(json.dumps({**self.identity, "validation": validation}, indent=2))
            if value is not None:
                (path / "losses.json").write_text(json.dumps({"selection": value}))

        self.checkpointer.lifecycle.run_coordinator_step(write_metadata, description="write decision stage metadata")
        self.checkpointer.async_wait()
        self.checkpointer.lifecycle.publish(str(path), best_val_metric=value, metric_key="selection")

    def _load_stage(self, path: Path) -> None:
        """Initialize weights from a published stage of the same base, method and readout contract."""
        if path.name in {"LOWEST_VAL", "LATEST"}:
            resolved = read_checkpoint_pointer(path.parent, path.name)
            if resolved is None:
                raise FileNotFoundError(f"stage pointer {path} has no published target")
            path = Path(resolved)
        if is_checkpoint_incomplete(path) or not (path / "stage.json").exists():
            raise ValueError(f"{path} is not a complete decision stage")
        saved = json.loads((path / "stage.json").read_text())
        # Compare both key sets: a key only the stage has (a packed stage's "layout") refuses a run without it.
        stage_keys = set(saved) - {"validation"}
        mismatched = sorted(k for k in set(self.identity) | stage_keys if saved.get(k) != self.identity.get(k))
        if mismatched:
            raise ValueError(f"stage {path} was trained with a different {mismatched}; refusing to load it")
        self.checkpointer.load_model(self.model, str(path / "model"))
        if self.dist_env.is_main:
            logger.info("Initialized weights from stage %s; optimizer and schedule are fresh", path)

    # ------------------------------------------------------------------ main loop
    def run_train_validation_loop(self) -> None:
        """Evaluate (``mode: eval``) or train, then report validation and test metrics of the selected weights."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.mode == "train":
            self._load_stage(self._train())
        decisions = self.packed_decisions if self.packed_layout else self.decisions
        for split in ("validation", "test"):
            if split in decisions:
                self._report(split)
        self.checkpointer.finalize()
        if dist.is_initialized():
            dist.barrier()

    def _report(self, split: str) -> None:
        """Write ``metrics_{split}.json`` (evaluator summary) and ``predictions_{split}.jsonl`` on the main rank."""
        summary, predictions = self.evaluate(split)
        summary["run"] = {
            "mode": self.mode,
            "split": split,
            "init_from": str(self.cfg.get("init_from", None)),
            "skipped_questions": self.skipped[split],
        }
        if self.dist_env.is_main:
            save_summary(summary, self.output_dir / f"metrics_{split}.json")
            with (self.output_dir / f"predictions_{split}.jsonl").open("w") as handle:
                for row in predictions:
                    handle.write(json.dumps(row) + "\n")
            overall = summary["overall"]
            logger.info(
                "[%s] %s accuracy=%.4f nll=%.4f",
                self.mode,
                split,
                overall.get("accuracy", float("nan")),
                overall.get("nll", float("nan")),
            )

    def _log(self, name: str, record: dict[str, Any]) -> None:
        if self.dist_env.is_main:
            with (self.output_dir / name).open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            logger.info("%s %s", name.split(".")[0], json.dumps(record))

    def _validate(self, step: int) -> dict[str, Any] | None:
        """Selection record of the current weights on the validation split, or ``None`` without one."""
        if "validation" not in (self.packed_decisions if self.packed_layout else self.decisions):
            return None
        overall = self.evaluate("validation")[0]["overall"]
        if self.packed_layout:
            labelled = sum(
                target.label >= 0 for decision in self.packed_decisions["validation"] for target in decision.targets
            )
        else:
            labelled = sum(decision.target.label >= 0 for decision in self.decisions["validation"])
        record = {
            "accuracy": overall["accuracy"],
            "correct": round(overall["accuracy"] * labelled),
            "nll": overall["nll"],
            "decisions": labelled,
        }
        self._log("validation.jsonl", {"step": step, **record})
        return record

    def _train(self) -> Path:
        """Train; returns the validation-selected stage (the last stage when there is no validation split)."""
        world = self._get_dp_group_size()
        rank = self._get_dp_rank()
        batch = int(self.cfg.get("train.global_batch_size", 16))
        if batch <= 0 or batch % world:
            raise ValueError(f"train.global_batch_size={batch} must be a positive multiple of the DP size {world}")
        # A batch counts training units: questions in the single-question layout, states (records) packed.
        question_units = [] if self.packed_layout else self.decisions["train"]
        packed_units = self.packed_decisions["train"] if self.packed_layout else []
        unit_count = len(packed_units) if self.packed_layout else len(question_units)
        if unit_count < batch:
            kind = "training states" if self.packed_layout else "training decisions"
            raise ValueError(f"{unit_count} {kind} < train.global_batch_size {batch}")
        accum = batch // world
        steps_per_epoch = unit_count // batch
        total = int(self.cfg.get("train.max_steps", 0) or 0) or max(
            1, int(steps_per_epoch * float(self.cfg.get("train.epochs", 1.0)))
        )
        warmup = max(1, int(float(self.cfg.get("train.warmup_fraction", 0.05)) * total))
        val_every = int(self.cfg.get("train.val_every_steps", 50))
        max_grad_norm = float(self.cfg.get("train.max_grad_norm", 1.0))
        is_lora = self.peft_config is not None

        step_schedule = StepSchedulerConfig(
            global_batch_size=batch, num_epochs=1, max_steps=total, preemption_signal=None
        ).build(dataloader=None, dp_group_size=world, local_batch_size=1, process_group=self._get_dp_group())
        lr = self.optimizer[0].param_groups[0]["lr"]
        scheduler_config = dataclasses.replace(
            self.cfg.lr_scheduler,
            lr_warmup_steps=warmup,
            lr_decay_steps=total,
            init_lr=0.0,
            max_lr=lr,
            min_lr=float(self.cfg.get("train.min_lr_ratio", 0.1)) * lr,
        )
        schedulers = scheduler_config.build(self.optimizer, step_schedule)
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        if self.dist_env.is_main:
            config = {
                "total_steps": total,
                "warmup_steps": warmup,
                "accumulation": accum,
                "train_decisions": (
                    sum(len(unit.targets) for unit in packed_units) if self.packed_layout else unit_count
                ),
                "train_records": len(self.records["train"]),
                "packed_layout": self.packed_layout,
                "skipped_train_questions": self.skipped["train"],
                "trainable_parameters": sum(p.numel() for p in trainable),
                **self.identity,
            }
            (self.output_dir / "run_config.json").write_text(json.dumps(config, indent=2))

        start = self._validate(0)
        # LoRA: the start is a saved, selectable stage (B is zero, so the adapter equals the base). Full fine-tuning
        # does not save the base weights, so selection is among trained stages, matching LOWEST_VAL.
        best: tuple[dict[str, Any] | None, int] = (start, 0) if is_lora else (None, 0)
        if is_lora:
            self._save_stage(self.output_dir / "step_00000000", start)
        order = list(range(unit_count))
        random.Random(self.seed).shuffle(order)
        step, epoch, cursor = 0, 0, 0
        self.model.train()
        while step < total:
            started = time.monotonic()
            if cursor + batch > len(order):
                epoch += 1
                cursor = 0
                order = list(range(unit_count))
                random.Random(self.seed + epoch).shuffle(order)
            window = order[cursor : cursor + batch]
            cursor += batch
            reads = []
            for j in range(accum):
                index = window[j * world + rank]
                seed = index * 1000003 + self.seed + epoch
                shuffle = None if random.Random(seed).random() < self.canonical_fraction else seed
                prepared = (
                    self._prepare_packed_unit(packed_units[index], shuffle_seed=shuffle)
                    if self.packed_layout
                    else self._prepare_question_unit(question_units[index], shuffle_seed=shuffle)
                )
                reads.append((prepared, self.loss_fn.normalization_weight(prepared.targets)))
            # Normalize over the eligible question weights of the whole window on every DP rank.
            window_weight = torch.stack([weight for _, weight in reads]).sum()
            if dist.is_initialized() and world > 1:
                dist.all_reduce(window_weight, group=self._get_dp_group())
            window_loss = torch.zeros((), device=self.device)
            for prepared, weight in reads:
                assembled = assemble_decision_batch(logits=[self._score_unit(prepared)], targets=prepared.targets)
                loss, _ = self.loss_fn(assembled.logits, assembled.targets)
                share = weight / window_weight
                # FSDP averages gradients over the DP ranks; scaling by the DP size keeps each read's window share.
                (loss * (world * share)).backward()
                window_loss += loss.detach() * share
            grad_norm = clip_grad_norm(max_grad_norm, [self.model], device_mesh=self.device_mesh)
            for scheduler in schedulers:
                scheduler.step(1)  # lr for this update: warmup (step+1)/warmup, then cosine to min_lr
            for optimizer in self.optimizer:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            step += 1
            if dist.is_initialized() and world > 1:
                dist.all_reduce(window_loss, group=self._get_dp_group())
            grad_norm = grad_norm.full_tensor() if isinstance(grad_norm, DTensor) else grad_norm
            self._log(
                "training.jsonl",
                {
                    "step": step,
                    "epoch": epoch + 1,
                    "loss": round(float(window_loss), 5),
                    "grad_norm": round(float(grad_norm), 4),
                    "lr": self.optimizer[0].param_groups[0]["lr"],
                    "seconds": round(time.monotonic() - started, 2),
                },
            )
            if step % val_every == 0 or step == total:
                record = self._validate(step)
                self._save_stage(self.output_dir / f"step_{step:08d}", record)
                if record is not None and (
                    best[0] is None
                    or selection_value(record["correct"], record["nll"])
                    < selection_value(best[0]["correct"], best[0]["nll"])
                ):
                    best = (record, step)
        if self.dist_env.is_main:
            selected = {"step": best[1], "validation": best[0]}
            (self.output_dir / "selected.json").write_text(json.dumps(selected, indent=2))
        if best[0] is None:
            return self.output_dir / f"step_{total:08d}"
        return self.output_dir / f"step_{best[1]:08d}"


def main(config_path: str | None = None) -> None:
    """CLI entry point: ``python -m nemo_automodel.recipes.decision.train_nemotron_decision --config <yaml>``."""
    cfg = parse_args_and_load_config(config_path)
    recipe = TrainNemotronDecisionRecipe(cfg)
    recipe.setup()
    recipe.run_train_validation_loop()


if __name__ == "__main__":
    main()
