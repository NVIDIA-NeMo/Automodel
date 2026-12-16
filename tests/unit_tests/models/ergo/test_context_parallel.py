# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real CP2 forward, backward and optimizer parity against the CP1 model."""

import copy
from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor

from nemo_automodel.components.distributed.config import FSDP2Config
from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder
from nemo_automodel.components.distributed.mesh import MeshContext, ParallelismSizes
from nemo_automodel.components.models.ergo.context_parallel import shard_batch
from nemo_automodel.shared.parameter_names import canonical_parameter_fqn
from tests.unit_tests.models.ergo.test_model import (
    make_model,
    native_state,
    prepare_spawned_worker,
    raw_state,
    tiny_config,
)

pytestmark = pytest.mark.cpu_only


def _worker(rank: int, rendezvous: str, fsdp: bool) -> None:
    torch.set_num_threads(1)
    prepare_spawned_worker()
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        context = MeshContext.build(
            FSDP2Config(
                mp_policy=MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32),
                enable_fsdp2_prefetch=False,
            ),
            parallelism_sizes=ParallelismSizes(cp_size=2),
            world_size=2,
            activation_checkpointing=True,
        )
        mesh = context.device_mesh
        for packed, empty_supervision in ((False, False), (True, False), (True, True)):
            model = make_model(tiny_config())
            model.load_state_dict(native_state(raw_state(model.config)))
            reference = copy.deepcopy(model)
            if fsdp:
                model.parallelizer.parallelize(model, context)
            else:
                model.parallelizer._prepare_model(model, context)
            ids = (torch.arange(26).reshape(2, 13) * 3 + 1) % 63
            docs = torch.tensor([[1] * 5 + [2] * 8, [1] * 10 + [0] * 3]) if packed else torch.ones_like(ids)
            positions = torch.tensor([[37, 38, 39, 40, 41, 0, 1, 2, 3, 4, 5, 6, 7], list(range(13))])
            labels = ((ids + 1) % 64).masked_fill(docs == 0, -100)
            # Rank zero has no local supervision but still owns keys needed by rank one.
            if empty_supervision:
                labels[:, :8] = -100
            weights = torch.linspace(0.3, 1.1, 13).expand_as(ids).clone()
            batch = {
                "input_ids": ids,
                "position_ids": positions,
                "attention_mask": docs,
                "labels": labels,
                "loss_mask": weights,
            }
            original = {name: value.clone() for name, value in batch.items()}
            sharder = ContextParallelSharder(model, mesh, batch)
            ctx, batch = sharder.shard(batch)
            local_labels, local_weights = batch.pop("labels"), batch.pop("loss_mask")
            assert batch["input_ids"].shape == (2, 13)
            assert batch["position_ids"].shape == (2, 8)
            assert local_labels.shape == local_weights.shape == (2, 8)
            with ctx():
                actual = model(**batch).logits
                expected = reference(ids, position_ids=positions, attention_mask=docs).logits
                gathered = sharder.gather_token_tensor(actual.detach(), trim=True)
                torch.testing.assert_close(gathered, expected, rtol=1e-5, atol=1e-5)
                denominator = (weights * (labels != -100)).sum()
                local_loss = F.cross_entropy(
                    actual.flatten(0, 1), local_labels.flatten(), ignore_index=-100, reduction="none"
                ).reshape_as(local_weights)
                (2 * (local_loss * local_weights).sum() / denominator).backward()
            full_loss = F.cross_entropy(
                expected.flatten(0, 1), labels.flatten(), ignore_index=-100, reduction="none"
            ).reshape_as(weights)
            ((full_loss * weights).sum() / denominator).backward()
            for name, parameter in model.named_parameters():
                assert parameter.grad is not None, name
                if not fsdp:
                    dist.all_reduce(parameter.grad)
                    parameter.grad.div_(2)
                gradient = parameter.grad.full_tensor() if isinstance(parameter.grad, DTensor) else parameter.grad
                wanted = reference.get_parameter(canonical_parameter_fqn(name))
                torch.testing.assert_close(gradient, wanted.grad, rtol=2e-4, atol=2e-5, msg=name)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            wanted_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-4)
            optimizer.step()
            wanted_optimizer.step()
            for name, parameter in model.named_parameters():
                value = parameter.full_tensor() if isinstance(parameter, DTensor) else parameter
                torch.testing.assert_close(
                    value, reference.get_parameter(canonical_parameter_fqn(name)), rtol=2e-4, atol=2e-5, msg=name
                )
            for name, value in original.items():
                source = {
                    "input_ids": ids,
                    "position_ids": positions,
                    "attention_mask": docs,
                    "labels": labels,
                    "loss_mask": weights,
                }[name]
                torch.testing.assert_close(source, value, rtol=0, atol=0)
            with pytest.raises(ValueError, match="external loss"):
                model(**batch, labels=local_labels)
            inputs, outputs = model.get_pipeline_stage_metas(
                is_first=True, microbatch_size=2, seq_len=13, dtype=torch.float32
            )
            assert inputs[0].shape == (2, 13)
            assert outputs[0].shape == (2, 8, 64)
            inputs, _ = model.get_pipeline_stage_metas(
                is_first=False, microbatch_size=2, seq_len=13, dtype=torch.float32
            )
            assert inputs[0].shape == (2, 8, 16)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("fsdp", [False, True])
@pytest.mark.timeout(180)
def test_cp_logits_all_gradients_and_adamw(tmp_path: Path, fsdp: bool) -> None:
    """Exercise padding, packed boundaries, remote keys and empty supervision."""
    mp.spawn(_worker, args=(str(tmp_path / "rendezvous"), fsdp), nprocs=2, join=True)


@pytest.mark.parametrize("case", ["thd", "dense_mask", "float_mask", "negative_docs", "missing_positions", "padding"])
def test_cp_rejects_unsupported_inputs_before_collectives(case: str) -> None:
    """Fail at the model-owned sharding boundary instead of entering collectives."""
    ids = torch.ones(1, 7, dtype=torch.long)
    batch = dict(input_ids=ids, labels=ids)
    if case == "thd":
        batch["qkv_format"] = "thd"
    elif case == "dense_mask":
        batch["attention_mask"] = torch.ones(1, 1, 7, 7, dtype=torch.bool)
    elif case == "float_mask":
        batch["attention_mask"] = ids.float()
    elif case == "negative_docs":
        batch["attention_mask"] = -ids
    elif case == "missing_positions":
        batch["attention_mask"] = ids * 2
    else:
        batch["padding_mask"] = ids
    mesh = MagicMock()
    with pytest.raises(ValueError, match="Ergo"):
        shard_batch(mesh, None, batch)
    mesh.get_group.assert_not_called()
