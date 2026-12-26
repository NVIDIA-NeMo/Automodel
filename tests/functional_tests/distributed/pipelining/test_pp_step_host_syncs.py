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

"""Pipeline-parallel steps make no host-blocking CUDA call around the schedule, on eight GPUs.

Every pipeline-parallel training step runs recipe and runtime code around ``schedule.step()``. A host
synchronization there makes the host wait for the GPU. The HybridEP capacity check before the schedule
waited for all queued work. The zero loss of a rank without the last stage waited for the whole backward.

One eight-rank spawn counts the synchronizing CUDA runtime calls with torch.profiler
(``tests/utils/cuda_syncs.py``), using real process groups, models and pipelines:

- ``HybridEPPipelineRuntimeInitializer.prepare()`` over a real four-rank HybridEP group makes none with
  ``moe_hybridep_equal_token_counts``. Without it, the group maximum costs two, which shows that the
  counter sees synchronizations on this path.
- ``TrainFinetuneRecipeForNextTokenPrediction._forward_backward_step`` on a real 1F1B pipeline of a small
  Llama makes none, both on ranks with the last stage and on ranks without it.
- ``KnowledgeDistillationRecipeForNextTokenPrediction._forward_backward_step_pp`` on real student and
  teacher pipelines makes none.

The mesh is PP2 x 4. The four ranks of each pipeline stage form the HybridEP group, as in a PP2 x EP4 run.
"""

import datetime
import faulthandler
import functools
import gc
import json
import os
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from transformers import LlamaConfig, LlamaForCausalLM

from nemo_automodel.components.distributed.pipelining.autopipeline import AutoPipeline
from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy
from nemo_automodel.components.moe.megatron.fused_a2a import reset_hybrid_ep_buffer
from nemo_automodel.components.moe.megatron.token_dispatcher import MoEFlexTokenDispatcher, TokenDispatcherConfig
from nemo_automodel.recipes.llm.kd import KnowledgeDistillationRecipeForNextTokenPrediction
from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction
from tests.utils.cuda_syncs import cuda_host_syncs

_WORLD_SIZE = 8
_PP_SIZE = 2
_EP_SIZE = _WORLD_SIZE // _PP_SIZE

pytestmark = [
    pytest.mark.skipif(torch.cuda.device_count() < _WORLD_SIZE, reason="requires eight CUDA GPUs"),
    # The first test also pays for the shared eight-rank spawn, including the HybridEP kernel compilation.
    pytest.mark.timeout(900),
]

# Bounds the rendezvous, which waits for every rank's CUDA context.
_RENDEZVOUS_TIMEOUT = datetime.timedelta(minutes=5)
# Dumps the stacks of a rank stuck in a collective that its peers never post, and ends it, before NCCL's
# ten-minute watchdog aborts the process without them.
_HANG_TIMEOUT_SECONDS = 480

# HybridEP shapes, as in tests/functional_tests/moe/run_hybridep_unequal_tokens.py.
_HIDDEN = 512
_NUM_EXPERTS = 8
_TOPK = 2
_PREPARE_TOKENS = 1024

# Pipeline model and batch: two microbatches of one sequence each.
_VOCAB_SIZE = 1024
_SEQ_LEN = 64
_BATCH_SIZE = 2

# Records a rank writes: the synchronizing runtime calls of a HybridEP prepare() per setting, and of a step
# with whether the rank holds the last stage and the step's loss.
_PrepareRecord = dict[str, list[str]]
_StepRecord = dict[str, list[str] | bool | float]


def _hybridep_prepare_syncs(ep_group: dist.ProcessGroup, device: torch.device) -> _PrepareRecord:
    """Count the synchronizing calls of a steady-state ``prepare()``, with and without equal token counts.

    Args:
        ep_group: This rank's four-rank HybridEP group.
        device: This rank's CUDA device.

    Returns:
        The synchronizing runtime calls of one ``prepare()`` after the runtime exists, keyed by setting.
    """
    ep_rank = dist.get_rank(ep_group)
    num_local = _NUM_EXPERTS // _EP_SIZE
    syncs = {}
    for name, equal_token_counts in (("equal_token_counts", True), ("default", False)):
        dispatcher = MoEFlexTokenDispatcher(
            num_local_experts=num_local,
            local_expert_indices=list(range(ep_rank * num_local, (ep_rank + 1) * num_local)),
            config=TokenDispatcherConfig(
                moe_flex_dispatcher_backend="hybridep",
                num_moe_experts=_NUM_EXPERTS,
                moe_router_topk=_TOPK,
                moe_share_token_dispatcher=False,
                moe_hybridep_equal_token_counts=equal_token_counts,
            ),
            ep_group=ep_group,
            hidden_dim=_HIDDEN,
        )
        (initializer,) = dispatcher.get_pipeline_runtime_initializers(hidden_dim=_HIDDEN, dtype=torch.bfloat16)
        prepare = functools.partial(initializer.prepare, num_tokens=_PREPARE_TOKENS, device=device)
        # The first call builds the process-global HybridEP runtime; every later step only checks its capacity.
        prepare()
        syncs[name] = cuda_host_syncs(prepare)
    return syncs


def _llama() -> LlamaForCausalLM:
    """Build a small float32 Llama on the CPU with fixed weights."""
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=_VOCAB_SIZE,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=_SEQ_LEN,
        tie_word_embeddings=False,
        use_cache=False,
    )
    return LlamaForCausalLM(config).to(dtype=torch.float32)


def _cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Token-mean cross-entropy of one microbatch.

    Args:
        logits: Tensor of shape [batch, sequence, vocab].
        target: Tensor of shape [batch, sequence] holding token IDs.

    Returns:
        Scalar float32 tensor.
    """
    return F.cross_entropy(logits.flatten(0, 1).float(), target.flatten(0, 1))


def _pipeline(
    mesh: DeviceMesh, device: torch.device, loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
) -> AutoPipeline:
    """Split the small Llama into a two-stage 1F1B pipeline over the mesh's ``pp`` axis.

    Args:
        mesh: Eight-rank mesh with axes ``("pp", "ep")``.
        device: This rank's CUDA device.
        loss_fn: Loss of the last stage, called with logits [batch, sequence, vocab] and targets [batch, sequence].

    Returns:
        The built pipeline; this rank holds one stage, on ``device``.
    """
    pipeline = AutoPipeline(
        world_mesh=mesh,
        pp_axis_name="pp",
        dp_axis_names=("ep",),
        pp_schedule="1f1b",
        pp_microbatch_size=1,
        pp_batch_size=_BATCH_SIZE,
        device=device,
        dtype=torch.float32,
    ).build(_llama(), loss_fn=loss_fn)
    # Without a parallelize_fn the stages stay where the model was built.
    for part in pipeline.parts:
        part.to(device)
    return pipeline


def _batch() -> dict[str, torch.Tensor]:
    """Return token IDs and labels of shape [batch, sequence] on the CPU, as the dataloader yields them."""
    tokens = torch.randint(_VOCAB_SIZE, (_BATCH_SIZE, _SEQ_LEN), generator=torch.Generator().manual_seed(0))
    return {"input_ids": tokens, "labels": tokens.clone()}


def _step_record(step: Callable[[], None], has_last_stage: bool, loss_buffer: list[torch.Tensor]) -> _StepRecord:
    """Run two warm-up steps, then count the synchronizing calls of a third.

    The first step sets the pipeline's stage shapes and creates its point-to-point communicators.

    Args:
        step: Runs one recipe step and appends its loss to ``loss_buffer``.
        has_last_stage: Whether this rank holds the last pipeline stage.
        loss_buffer: Receives one scalar loss per step.

    Returns:
        Whether this rank holds the last stage, the synchronizing calls of the third step, and its loss.
    """
    step()
    step()
    syncs = cuda_host_syncs(step)
    return {"has_last_stage": has_last_stage, "syncs": syncs, "loss": loss_buffer[-1].item()}


def _train_ft_step_syncs(mesh: DeviceMesh, device: torch.device) -> _StepRecord:
    """Count the synchronizing calls of the LLM recipe's pipeline-parallel step.

    Args:
        mesh: Eight-rank mesh with axes ``("pp", "ep")``.
        device: This rank's CUDA device.

    Returns:
        See ``_step_record``.
    """
    pipeline = _pipeline(mesh, device, _cross_entropy)
    recipe = object.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    recipe.dist_env = SimpleNamespace(device=device)
    recipe.device_mesh = None
    recipe.pp_enabled = True
    recipe.pp = pipeline
    recipe.model_parts = pipeline.parts
    recipe.tokenizer = None
    recipe.te_quantization = None
    recipe.domain_mixture = None
    recipe.loss_fn = MaskedCrossEntropy()
    loss_buffer: list[torch.Tensor] = []

    def step() -> None:
        recipe._forward_backward_step(
            0, _batch(), loss_buffer=loss_buffer, num_label_tokens=_BATCH_SIZE * _SEQ_LEN, num_batches=1
        )

    return _step_record(step, pipeline.info.has_last_stage, loss_buffer)


def _kd_step_syncs(mesh: DeviceMesh, device: torch.device) -> _StepRecord:
    """Count the synchronizing calls of the KD recipe's pipeline-parallel step.

    The teacher pipeline hands its last-stage logits to the recipe as the KD recipe's capture loss does. The
    student's loss is plain cross-entropy: the step's host synchronizations do not depend on the loss.

    Args:
        mesh: Eight-rank mesh with axes ``("pp", "ep")``.
        device: This rank's CUDA device.

    Returns:
        See ``_step_record``.
    """
    capture: list[torch.Tensor | None] = [None]

    def capture_teacher_logits(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Keep the teacher logits [batch, sequence, vocab] for the student; the teacher has no loss."""
        capture[0] = logits.detach()
        return logits.new_zeros(())

    student = _pipeline(mesh, device, _cross_entropy)
    teacher = _pipeline(mesh, device, capture_teacher_logits)
    # The KD step does not reset the stage shapes itself.
    student.update_seq_len(_SEQ_LEN)
    teacher.update_seq_len(_SEQ_LEN)
    recipe = object.__new__(KnowledgeDistillationRecipeForNextTokenPrediction)
    recipe.model_parts = student.parts
    recipe.teacher_model = SimpleNamespace(_teacher_logits_capture=capture)
    recipe.device_mesh = None
    recipe.tokenizer = None
    recipe.dist_env = SimpleNamespace(device=device)
    recipe.te_quantization = None
    recipe.pp = student
    recipe.teacher_pp = teacher
    loss_buffer: list[torch.Tensor] = []

    def step() -> None:
        recipe._forward_backward_step_pp(
            0, _batch(), loss_buffer=loss_buffer, num_label_tokens=_BATCH_SIZE * _SEQ_LEN, num_batches=1
        )

    return _step_record(step, student.info.has_last_stage, loss_buffer)


def _run_checks(rank: int, results_dir: str) -> None:
    """Run every check on this rank, dumping the stacks of a rank that hangs."""
    with open(Path(results_dir, f"rank{rank}.stacks"), "w") as stacks:
        faulthandler.dump_traceback_later(_HANG_TIMEOUT_SECONDS, exit=True, file=stacks)
        try:
            _run_checks_on_gpu(rank, results_dir)
        finally:
            faulthandler.cancel_dump_traceback_later()


def _run_checks_on_gpu(rank: int, results_dir: str) -> None:
    """Join the eight-rank group on this rank's GPU and write this rank's records after every check."""
    os.environ["LOCAL_RANK"] = str(rank)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{results_dir}/store",
        rank=rank,
        world_size=_WORLD_SIZE,
        timeout=_RENDEZVOUS_TIMEOUT,
    )
    records: dict[str, _PrepareRecord | _StepRecord] = {}
    checks = (
        ("hybridep_prepare", lambda mesh: _hybridep_prepare_syncs(mesh["ep"].get_group(), device)),
        ("train_ft_step", lambda mesh: _train_ft_step_syncs(mesh, device)),
        ("kd_step", lambda mesh: _kd_step_syncs(mesh, device)),
    )
    try:
        mesh = init_device_mesh("cuda", (_PP_SIZE, _EP_SIZE), mesh_dim_names=("pp", "ep"))
        for name, check in checks:
            records[name] = check(mesh)
            Path(results_dir, f"rank{rank}.json").write_text(json.dumps(records))
            gc.collect()
            # Start every check together.
            dist.barrier()
    finally:
        reset_hybrid_ep_buffer()
        dist.destroy_process_group()


@pytest.fixture(scope="module")
def rank_records(tmp_path_factory: pytest.TempPathFactory) -> tuple[list[dict], str | None]:
    """Spawn eight ranks once.

    Returns:
        Each rank's records, keyed by check, and a report of the spawn failure with the stacks of any rank
        that hung, or None when every rank finished.
    """
    results_dir = tmp_path_factory.mktemp("pp_step_host_syncs")
    failure = None
    try:
        mp.spawn(_run_checks, args=(str(results_dir),), nprocs=_WORLD_SIZE, join=True)
    except Exception as error:  # Reported by the checks the failure cut short.
        hung = [(rank, results_dir / f"rank{rank}.stacks") for rank in range(_WORLD_SIZE)]
        stacks = [f"rank {rank} stacks:\n{path.read_text()}" for rank, path in hung if path.stat().st_size]
        failure = "\n".join([f"{type(error).__name__}: {error}", *stacks])
    per_rank = []
    for rank in range(_WORLD_SIZE):
        path = results_dir / f"rank{rank}.json"
        per_rank.append(json.loads(path.read_text()) if path.exists() else {})
    return per_rank, failure


def _records(rank_records: tuple[list[dict], str | None], check: str) -> list[dict]:
    """Return every rank's record of one check, failing with the spawn report when a rank did not finish it."""
    per_rank, failure = rank_records
    missing = [rank for rank, records in enumerate(per_rank) if check not in records]
    assert not missing, f"ranks {missing} did not finish {check}:\n{failure}"
    return [records[check] for records in per_rank]


def test_hybridep_prepare_makes_no_sync_with_equal_token_counts(rank_records: tuple[list[dict], str | None]) -> None:
    """With equal token counts the local capacity is the group maximum: no upload, collective or read-back."""
    for rank, record in enumerate(_records(rank_records, "hybridep_prepare")):
        assert record["equal_token_counts"] == [], (rank, record)
        # Without it, the capacity is uploaded and the all-reduced maximum read back: two stream syncs.
        assert record["default"] == ["cudaStreamSynchronize", "cudaStreamSynchronize"], (rank, record)


@pytest.mark.parametrize("check", ["train_ft_step", "kd_step"])
def test_pipeline_step_makes_no_sync(rank_records: tuple[list[dict], str | None], check: str) -> None:
    """No rank synchronizes the host in a recipe's pipeline step; ranks without the last stage buffer zero."""
    records = _records(rank_records, check)
    assert sorted(record["has_last_stage"] for record in records) == [False] * _EP_SIZE + [True] * _EP_SIZE
    for rank, record in enumerate(records):
        assert record["syncs"] == [], (rank, record)
        if record["has_last_stage"]:
            assert record["loss"] > 0, (rank, record)
        else:
            assert record["loss"] == 0.0, (rank, record)
