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

"""Tensor-, context- and data-parallel Dory2 against the single-device model.

Each distributed test runs one multi-process world and compares, on every rank, the parallel model with an unsharded
copy of the same weights: logits, loss, gradients (gathered with ``full_tensor``) and, for TP and FSDP2, the
parameters after SGD steps.
"""

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Shard

from nemo_automodel.components.distributed.config import DistributedSetup, FSDP2Config
from nemo_automodel.components.distributed.mesh import ParallelismSizes
from nemo_automodel.components.models.dory2.model import Dory2ForCausalLM, LoopSchedule
from nemo_automodel.components.models.dory2.parallelization import PARALLELIZER
from tests.unit_tests.models.dory2.test_dory2_model import conditioned_model, reference_backend, tiny_config

requires_two_gpus = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="Requires two CUDA devices"
)


def _full(tensor: torch.Tensor) -> torch.Tensor:
    """Gather a DTensor into a full plain tensor.

    Args:
        tensor: A ``DTensor`` (any placements) or a plain tensor.

    Returns:
        The full tensor (``full_tensor()``, a collective over the mesh), or ``tensor`` itself when it is plain.
    """
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def _model_pair(device, backend=None, config=None, **options):
    """A reference model with randomized loop modules and a copy to parallelize.

    Args:
        device: Device of both models.
        backend: Kernel selection (the CPU reference kernels if None).
        config: Model configuration (``tiny_config()`` if None).
        **options: Training-only constructor arguments of both models.

    Returns:
        ``(reference, copy)``: two identical FP32 :class:`Dory2ForCausalLM` instances.
    """
    reference = conditioned_model(config, backend=backend, **options).to(device)
    return reference, copy.deepcopy(reference)


def _parallelize(model, world_size, **sizes):
    """Parallelize ``model`` with Automodel's FP32 FSDP2 setup.

    Args:
        model: The model; parallelized in place.
        world_size: Number of ranks.
        **sizes: Parallelism sizes (``tp_size``, ``cp_size``); the data-parallel size takes the rest.

    Returns:
        ``(model, device_mesh)``: the parallelized model and the full device mesh.
    """
    policy = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=False)
    setup = DistributedSetup.build(FSDP2Config(mp_policy=policy), ParallelismSizes(**sizes), world_size=world_size)
    return model.parallelizer.parallelize(model, setup.mesh_context), setup.mesh_context.device_mesh


def _tp_placement(param):
    """Placement of ``param`` on the tensor-parallel mesh dimension.

    Args:
        param: A parameter (``DTensor`` or plain tensor).

    Returns:
        The ``"tp"`` placement, or ``None`` for a plain tensor or a mesh without ``"tp"``.
    """
    names = param.device_mesh.mesh_dim_names if isinstance(param, DTensor) else ()
    return param.placements[names.index("tp")] if "tp" in names else None


def _tensor_parallel_worker(rank: int, world_size: int, rendezvous: str, device_type: str, tp_size: int) -> None:
    """One rank of the TP (x FSDP2) parity test: three FP32 SGD steps against a single-device reference.

    Args:
        rank: Global rank.
        world_size: Number of ranks (``tp_size`` times the data-parallel size).
        rendezvous: ``init_method`` URL of the process group.
        device_type: ``"cuda"`` (NCCL) or ``"cpu"`` (gloo).
        tp_size: Tensor-parallel size.

    Raises:
        AssertionError: If the layout, logits [2, 12, vocab] (this data-parallel rank's rows), loss, gradients or
            updated weights differ from the reference.
    """
    if device_type == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if device_type == "cuda" else "gloo", init_method=rendezvous, rank=rank, world_size=world_size
    )
    try:
        device = torch.device(device_type, rank) if device_type == "cuda" else torch.device("cpu")
        rejected = conditioned_model(tiny_config(num_key_value_heads=1)).to(device)
        tokens = torch.arange(8, device=device).view(1, -1)
        packed = dict(qkv_format="thd", cu_seqlens=tokens.new_tensor([0, 4, 8]), document_num_loops=(1, 4))
        with torch.no_grad():
            before = rejected(tokens, **packed).logits
            with pytest.raises(ValueError, match="num_key_value_heads"):
                _parallelize(rejected, world_size, tp_size=tp_size)
            torch.testing.assert_close(rejected(tokens, **packed).logits, before, atol=0, rtol=0)
        del rejected
        reference, model = _model_pair(device)
        model, mesh = _parallelize(model, world_size, tp_size=tp_size)
        params = dict(model.named_parameters())
        expected_layout = {
            "model.embed_tokens.weight": Shard(0),
            "lm_head.weight": Shard(0),
            "model.layers.1.mixer.q_proj.weight": Shard(0),
            "model.layers.1.mixer.k_proj.weight": Shard(0),
            "model.layers.1.mixer.v_proj.weight": Shard(0),
            "model.layers.1.mixer.o_proj.weight": Shard(1),
            "model.layers.2.mixer.up_proj.weight": Shard(0),
            "model.layers.2.mixer.down_proj.weight": Shard(1),
            # GDP mixers, norms and loop modules stay replicated over the TP group.
            "model.layers.0.mixer.v_proj.weight": None,
            "model.layers.0.mixer.A_log": None,
            "model.layers.4.loop_conditioning.gamma_head.weight": None,
            "model.norm_f.weight": None,
        }
        assert {name: _tp_placement(params[name]) for name in expected_layout} == expected_layout

        dp_size = world_size // tp_size
        dp_rank = mesh["dp"].get_local_rank() if dp_size > 1 else 0
        ids = torch.randint(0, 64, (2 * dp_size, 12), generator=torch.Generator().manual_seed(1)).to(device)
        rows = slice(2 * dp_rank, 2 * dp_rank + 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.5)
        # FP32 everywhere: the parallel model differs from the reference only by the order of the TP / DP
        # reductions (~1e-7 relative on activations, ~1e-5 on gradients summed over tokens and loops). On GPU the
        # sharded GEMMs also pick other kernels than the full ones (H100: up to 4e-5 on the logits after a step).
        if device_type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            tolerance = dict(rtol=1e-4, atol=1e-4)
            grad_tolerance = dict(rtol=1e-3, atol=1e-4)
        else:
            tolerance = dict(rtol=1e-5, atol=1e-5)
            grad_tolerance = dict(rtol=1e-4, atol=1e-5)
        for _ in range(3):
            out = model(input_ids=ids[rows], labels=ids[rows])
            expected = reference(input_ids=ids, labels=ids)
            assert isinstance(out.logits, DTensor) and out.logits.placements == (Shard(2),)
            torch.testing.assert_close(_full(out.logits), expected.logits[rows], **tolerance)
            loss = out.loss.detach().clone()
            dist.all_reduce(loss)  # TP ranks hold the same loss; each DP rank the mean over equally many tokens
            torch.testing.assert_close(loss / world_size, expected.loss, **tolerance)
            out.loss.backward()
            expected.loss.backward()
            reference_params = dict(reference.named_parameters())
            for name, param in model.named_parameters():
                torch.testing.assert_close(
                    _full(param.grad), reference_params[name].grad, **grad_tolerance, msg=lambda m, n=name: f"{n}: {m}"
                )
            optimizer.step()
            reference_optimizer.step()
            for name, param in model.named_parameters():
                torch.testing.assert_close(_full(param.detach()), reference_params[name].detach(), **grad_tolerance)
            optimizer.zero_grad()
            reference_optimizer.zero_grad()
        with pytest.raises(ValueError, match="does not support tensor parallelism"):
            model(ids[rows][:1], qkv_format="thd", cu_seqlens=ids.new_tensor([0, 12]), document_num_loops=(2,))
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize("world_size,tp_size", [(2, 2), (4, 2)], ids=["tp2", "dp2_tp2"])
def test_tensor_parallel_matches_single_device_cpu(tmp_path: Path, world_size: int, tp_size: int) -> None:
    """TP2 and FSDP2 x TP2 (gloo): logits, loss, gradients and SGD steps match the single-device model."""
    mp.spawn(
        _tensor_parallel_worker,
        args=(world_size, (tmp_path / "rendezvous").as_uri(), "cpu", tp_size),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.run_only_on("GPU")
@requires_two_gpus
def test_tensor_parallel_matches_single_device_gpu(tmp_path: Path) -> None:
    """TP2 on NCCL: logits, loss, gradients and SGD steps match the single-device model."""
    mp.spawn(_tensor_parallel_worker, args=(2, (tmp_path / "rendezvous").as_uri(), "cuda", 2), nprocs=2, join=True)


def _loop_schedule_worker(rank: int, world_size: int, rendezvous: str, checkpoint_group_size: int) -> None:
    """One gloo rank of FSDP2 mixed-depth training against a single-device model, driven as the trainer drives it.

    The recurrent block (layers 3-5) is in the root FSDP unit, as a ``loop_schedule`` with data parallelism requires.
    Every step each rank runs ``num_loops = schedule(step, rank, world_size)``; with ``one_loop_rank_fraction=0.5``
    the two ranks run different loop counts.

    Args:
        rank: Global rank.
        world_size: Number of (data-parallel) ranks.
        rendezvous: ``init_method`` URL of the process group.
        checkpoint_group_size: Grouped activation checkpointing (0: off).

    Raises:
        AssertionError: If a step runs another loop count than the rank's draw, the ranks never run different counts,
            or the loss or the parameters after the SGD step differ from the reference.
    """
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:
        schedule = LoopSchedule(max_loops=3, one_loop_rank_fraction=0.5)
        reference, model = _model_pair(
            "cpu", loop_schedule=schedule, fsdp_root_layers="3-5", checkpoint_group_size=checkpoint_group_size
        )
        model, _ = _parallelize(model, world_size)
        ids = torch.randint(0, 64, (2 * world_size, 12), generator=torch.Generator().manual_seed(1))
        rows = [slice(2 * r, 2 * r + 2) for r in range(world_size)]
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.5)
        calls = []
        model.model.layers[3].register_forward_hook(lambda *_: calls.append(1))
        counts_per_step = []
        for step in range(3):
            counts = [schedule(step, r, world_size) for r in range(world_size)]
            counts_per_step.append(counts)
            calls.clear()
            out = model(input_ids=ids[rows[rank]], labels=ids[rows[rank]], num_loops=counts[rank])
            assert len(calls) == counts[rank]
            # Every rank's micro-batch at its own count, averaged as FSDP2 averages the gradients.
            expected = (
                sum(reference(input_ids=ids[r], labels=ids[r], num_loops=k).loss for r, k in zip(rows, counts))
                / world_size
            )
            loss = out.loss.detach().clone()
            dist.all_reduce(loss)
            torch.testing.assert_close(loss / world_size, expected, rtol=1e-5, atol=1e-5)
            out.loss.backward()
            expected.backward()
            optimizer.step()
            reference_optimizer.step()
            optimizer.zero_grad()
            reference_optimizer.zero_grad()
            reference_params = dict(reference.named_parameters())
            for name, param in model.named_parameters():
                torch.testing.assert_close(
                    _full(param.detach()), reference_params[name].detach(), rtol=1e-4, atol=1e-5, msg=name
                )
        assert any(len(set(counts)) > 1 for counts in counts_per_step)
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize("checkpoint_group_size", [0, 2])
def test_loop_schedule_under_fsdp2_matches_single_device(tmp_path: Path, checkpoint_group_size: int) -> None:
    """FSDP2 over 2 ranks (gloo), recurrent block in the root unit: per-rank loop counts match the reference."""
    args = (2, (tmp_path / "rendezvous").as_uri(), checkpoint_group_size)
    mp.spawn(_loop_schedule_worker, args=args, nprocs=2, join=True)


def _context_parallel_worker(rank: int, world_size: int, rendezvous: str) -> None:
    """One NCCL rank of the CP2 parity test on a packed row with document ids (the neat-packing collater's format).

    Each rank keeps a contiguous slice of the row; attention exchanges keys and values within each document and
    the GDP convolution and recurrence pass their state to the next rank through fla. The documents (24, 16 and 9
    tokens, padded to 52) cross the rank boundary.

    Args:
        rank: Global rank (also the CUDA device).
        world_size: Number of ranks (the context-parallel size).
        rendezvous: ``init_method`` URL of the process group.

    Raises:
        AssertionError: If this rank's logits, the loss or the gradients differ from the single-device reference.
    """
    from nemo_automodel.components.distributed.context_parallel.sharder import (
        ContextParallelSharder,
        contiguous_local_indices,
    )

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=world_size)
    try:
        backend = reference_backend(gated_delta_product="fla")
        # fla's context-parallel recurrence needs key heads of at least 16 channels (the released model has 64).
        reference, model = _model_pair("cuda", backend=backend, config=tiny_config(linear_key_head_dim=16))
        model, mesh = _parallelize(model, world_size, cp_size=world_size)
        lengths = [24, 16, 9]
        tokens = sum(lengths)
        ids = torch.randint(0, 64, (1, tokens), generator=torch.Generator().manual_seed(3)).cuda()
        document_ids = torch.cat([torch.full((n,), i + 1) for i, n in enumerate(lengths)])[None].cuda()
        expected = reference(ids, attention_mask=document_ids).logits[0]

        def batch():
            """A fresh neat-packed batch: ``input_ids``, ``attention_mask`` and ``_packed_seq_ids`` of shape [1,
            tokens] (document ids, 0 = padding)."""
            return {"input_ids": ids.clone(), "attention_mask": document_ids.clone(), "_packed_seq_ids": document_ids}

        sharder = ContextParallelSharder(model, mesh, batch())
        context, local_batch = sharder.shard(batch())
        with context():
            logits = model(**local_batch).logits[0]
        padded = sharder.shard_layout.padded_seq_len
        local = contiguous_local_indices(mesh["cp"], padded, "cuda")
        real = local < tokens
        # fla computes the GDP in bf16 on both sides; the CP run only splits its chunks at the rank boundary.
        error = (logits[real] - expected[local[real]]).norm() / expected[local[real]].norm()
        assert error < 2e-3, error.item()

        targets = torch.roll(ids[0], -1)
        # Each rank's share of the global token-mean loss; FSDP averages the gradients over the cp ranks.
        share = F.cross_entropy(logits[real], targets[local[real]], reduction="sum") / tokens
        (world_size * share).backward()
        expected_loss = F.cross_entropy(expected, targets)
        expected_loss.backward()
        loss = share.detach().clone()
        dist.all_reduce(loss)
        torch.testing.assert_close(loss, expected_loss.detach(), rtol=1e-3, atol=0)
        reference_params = dict(reference.named_parameters())
        for name, param in model.named_parameters():
            grad, reference_grad = _full(param.grad), reference_params[name].grad
            error = (grad - reference_grad).norm() / reference_grad.norm()
            assert error < 2e-2, (name, error.item())
    finally:
        dist.destroy_process_group()


@pytest.mark.run_only_on("GPU")
@requires_two_gpus
def test_context_parallel_matches_single_device(tmp_path: Path) -> None:
    """CP2 on a packed row with document ids: logits, loss and gradients match the single-device model."""
    pytest.importorskip("fla.ops.cp")
    mp.spawn(_context_parallel_worker, args=(2, (tmp_path / "rendezvous").as_uri()), nprocs=2, join=True)


class _FakeMesh:
    """Device-mesh stand-in for the validation paths, which only read sizes and dimension names."""

    def __init__(self, **sizes: int):
        """Record the mesh dimensions.

        Args:
            **sizes: Size per mesh dimension name.
        """
        self.mesh_dim_names = tuple(sizes)
        self._sizes = sizes

    def __getitem__(self, name: str):
        """Return a sub-mesh stand-in.

        Args:
            name: Mesh dimension name.

        Returns:
            An object whose ``size()`` is that dimension's size.
        """
        return SimpleNamespace(size=lambda: self._sizes[name])

    def size(self) -> int:
        """Return the tensor-parallel size (the mesh is used as the TP mesh).

        Returns:
            The ``"tp"`` size.
        """
        return self._sizes["tp"]


def test_parallelizer_rejects_unsupported_configurations():
    model = Dory2ForCausalLM(tiny_config(), backend=reference_backend())
    with pytest.raises(ValueError, match="sequence_parallel"):
        PARALLELIZER._apply(model, _FakeMesh(tp=2), sequence_parallel=True)
    with pytest.raises(ValueError, match="model-owned tensor-parallel plan"):
        PARALLELIZER._apply(model, _FakeMesh(tp=2), tp_shard_plan={})
    with pytest.raises(ValueError, match="divisible by tp_size"):
        PARALLELIZER._validate_tp_mesh(model, _FakeMesh(tp=4))
    with pytest.raises(ValueError, match="gated_delta_product='fla'"):
        PARALLELIZER._apply(model, _FakeMesh(tp=1, cp=2))
    model.backend = SimpleNamespace(linear="te", te_quantization=None)
    with pytest.raises(ValueError, match="backend.linear='torch'"):
        PARALLELIZER._validate_tp_mesh(model, _FakeMesh(tp=2))
    grouped = Dory2ForCausalLM(tiny_config(), backend=reference_backend(), checkpoint_group_size=2)
    with pytest.raises(ValueError, match="checkpoint_group_size"):
        PARALLELIZER._apply(grouped, _FakeMesh(tp=1), activation_checkpointing=True)


def test_loop_schedule_with_data_parallelism_needs_the_recurrent_block_in_the_root_unit():
    model = Dory2ForCausalLM(
        tiny_config(), backend=reference_backend(), loop_schedule=LoopSchedule(max_loops=4, one_loop_rank_fraction=0.5)
    )
    with pytest.raises(ValueError, match="fsdp_root_layers to cover 3-5"):
        PARALLELIZER._apply(model, _FakeMesh(dp=2, tp=1))


def test_tensor_parallel_plan_covers_attention_and_mlp_only():
    from nemo_automodel.components.models.dory2.parallelization import dory2_tensor_parallel_plan

    plan = dory2_tensor_parallel_plan(Dory2ForCausalLM(tiny_config(), backend=reference_backend()))
    sharded_layers = {int(key.split(".")[2]) for key in plan if key.startswith("model.layers.")}
    layer_types = np.array(tiny_config().layer_types)
    assert sharded_layers == set(np.flatnonzero(layer_types != "linear_attention").tolist())


def _document_depth_worker(rank: int, world_size: int, rendezvous: str, dp_replicate_size: int) -> None:
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:
        reference, model = _model_pair("cpu", fsdp_root_layers="3-5", checkpoint_group_size=2)
        reference.model.checkpoint_group_size = 0
        model, _ = _parallelize(model, world_size, dp_replicate_size=dp_replicate_size)
        documents = torch.randint(0, 64, (world_size, 2, 4), generator=torch.Generator().manual_seed(7))
        offsets = torch.tensor([0, 4, 8], dtype=torch.int32)
        depths = [(1, 1), (3, 2), (2, 1), (4, 4)][:world_size]
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        expected_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
        for _ in range(2):
            packed = documents[rank].flatten()[None]
            logits = model(
                input_ids=packed, qkv_format="thd", cu_seqlens=offsets, document_num_loops=depths[rank]
            ).logits
            reference_logits = [
                torch.cat(
                    [
                        reference(input_ids=doc[None], num_loops=depth).logits
                        for doc, depth in zip(docs, rank_depths, strict=True)
                    ],
                    dim=1,
                )
                for docs, rank_depths in zip(documents, depths, strict=True)
            ]
            torch.testing.assert_close(logits, reference_logits[rank], atol=2e-6, rtol=2e-5)
            logits.square().mean().backward()
            (sum(output.square().mean() for output in reference_logits) / world_size).backward()
            reference_params = dict(reference.named_parameters())
            for name, param in model.named_parameters():
                torch.testing.assert_close(
                    _full(param.grad), reference_params[name].grad, atol=1e-5, rtol=1e-4, msg=name
                )
            optimizer.step()
            expected_optimizer.step()
            for (name, actual), expected in zip(model.named_parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(_full(actual.detach()), expected.detach(), atol=1e-5, rtol=1e-4, msg=name)
            optimizer.zero_grad()
            expected_optimizer.zero_grad()
            depths.reverse()

        if dp_replicate_size == 1:
            unsupported, _ = _parallelize(conditioned_model(), world_size)
            with pytest.raises(ValueError, match="fsdp_root_layers to cover the recurrent block"):
                unsupported(packed, qkv_format="thd", cu_seqlens=offsets, document_num_loops=depths[rank])
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize("world_size,dp_replicate_size", [(2, 1), (4, 2)], ids=["fsdp2", "hsdp"])
def test_packed_document_depths_under_fsdp2_match_independent_forwards(
    tmp_path: Path, world_size: int, dp_replicate_size: int
) -> None:
    """Alternate local loop depths across ranks with grouped activation recomputation."""
    mp.spawn(
        _document_depth_worker,
        args=(world_size, (tmp_path / "rendezvous").as_uri(), dp_replicate_size),
        nprocs=world_size,
        join=True,
    )
