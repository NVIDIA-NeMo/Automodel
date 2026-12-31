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

"""Tensor-, context- and data-parallel Dory against the single-device model.

Each distributed test runs one multi-process world and compares, on every rank, the parallel model with an unsharded
copy of the same weights: logits, loss, gradients (gathered with ``full_tensor``) and the parameters after optimizer
steps, which end with the projection onto the unit hypersphere that the optimizer configs register.
"""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor.parallel import parallelize_module

from nemo_automodel.components.distributed.config import DistributedSetup, FSDP2Config
from nemo_automodel.components.distributed.mesh import ParallelismSizes
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.dory.model import DoryForCausalLM, LoopSchedule
from nemo_automodel.components.models.dory.parallelization import (
    PARALLELIZER,
    _configure_context_parallel_attention,
    dory_tensor_parallel_plan,
)
from nemo_automodel.components.optim.optimizer import build_optimizer_config
from tests.unit_tests.models.dory.test_dory_model import tiny_config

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


def _model_pair(config, backend, device, dtype, **options):
    """A reference model and a copy to parallelize. The per-channel vectors are randomized, so a scale sharded out of
    step with its projection rows changes the result.

    Args:
        config: Dory configuration.
        backend: Kernel selection.
        device: Device of both models.
        dtype: Parameter dtype of both models.
        **options: Training-only constructor arguments of both models (e.g. ``loop_schedule``).

    Returns:
        ``(reference, copy)``: two identical :class:`DoryForCausalLM` instances (seed 0).
    """
    torch.manual_seed(0)
    reference = DoryForCausalLM(config, backend=backend, **options)
    with torch.no_grad():
        for param in reference.parameters():
            if param.ndim == 1:
                param.mul_(1 + 0.3 * torch.randn_like(param))
    reference = reference.to(device=device, dtype=dtype)
    return reference, copy.deepcopy(reference)


def _parallelize(model, world_size, param_dtype, **sizes):
    """Parallelize ``model`` with Automodel's FSDP2 setup (no input casting, fp32 gradient reduction).

    Args:
        model: The model; parallelized in place.
        world_size: Number of ranks.
        param_dtype: FSDP2 compute dtype of the parameters.
        **sizes: Parallelism sizes (``tp_size``, ``cp_size``, ...); the data-parallel size takes the rest.

    Returns:
        ``(model, device_mesh)``: the parallelized model and the full device mesh.
    """
    policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32, cast_forward_inputs=False)
    setup = DistributedSetup.build(FSDP2Config(mp_policy=policy), ParallelismSizes(**sizes), world_size=world_size)
    return model.parallelizer.parallelize(model, setup.mesh_context), setup.mesh_context.device_mesh


def _tp_placement(param):
    """Placement of ``param`` on the tensor-parallel mesh dimension.

    Args:
        param: A parameter (``DTensor`` or plain tensor).

    Returns:
        The ``"tp"`` placement (e.g. ``Shard(0)``), or ``None`` for a plain tensor or a mesh without ``"tp"``.
    """
    names = param.device_mesh.mesh_dim_names if isinstance(param, DTensor) else ()
    return param.placements[names.index("tp")] if "tp" in names else None


def _assert_tensor_parallel_layout(model):
    """Column-parallel rows and their scales on Shard(0), row-parallel weights on Shard(1), alphas replicated.

    Args:
        model: The tensor-parallel model (parameters are read only).

    Raises:
        AssertionError: If a checked parameter has another tensor-parallel placement.
    """
    expected = {
        "backbone.embeddings.weight": Shard(0),
        "lm_head.weight": Shard(0),
        "lm_head.logit_scale": Shard(0),
        "backbone.layers.0.attn_alpha": None,
        "backbone.layers.1.mlp_alpha": None,
        "backbone.layers.1.mixer.down_proj.weight": Shard(1),
        "backbone.layers.0.mixer.o_proj.weight": Shard(1),
    }
    expected.update({f"backbone.layers.0.mixer.{n}": Shard(0) for n in ("q_proj.weight", "sqk", "s_gate")})
    expected.update({f"backbone.layers.0.mixer.{n}.weight": Shard(0) for n in ("g_proj", "k_proj", "v_proj")})
    expected.update({f"backbone.layers.1.mixer.{n}": Shard(0) for n in ("gate_proj.weight", "up_proj.weight")})
    expected.update({f"backbone.layers.1.mixer.{n}": Shard(0) for n in ("suv_gate", "suv_up")})
    params = dict(model.named_parameters())
    assert {name: _tp_placement(params[name]) for name in expected} == expected


def _assert_projections_run_as_tensor_parallel_modules(reference, tp_mesh, device):
    """The plan keeps every projection a callable module: column-parallel ones return this rank's output columns,
    row-parallel ones the full (all-reduced) output, as the fused forward computes them.

    Args:
        reference: The unparallelized model; a deep copy is parallelized (``reference`` is not modified).
        tp_mesh: 1-D tensor-parallel mesh.
        device: Device of the random ``[2, 5, hidden]`` / ``[2, 5, in_features]`` inputs.

    Raises:
        AssertionError: If a projection output differs from the matching slice of the reference.
    """
    model = copy.deepcopy(reference)
    parallelize_module(model, tp_mesh, dory_tensor_parallel_plan(model))
    tp_size, tp_rank = tp_mesh.size(), tp_mesh.get_local_rank()
    x = torch.randn(2, 5, reference.config.hidden_size, generator=torch.Generator().manual_seed(2)).to(device)
    for layer, expected_layer in zip(model.backbone.layers[:2], reference.backbone.layers[:2]):
        columns = ("gate_proj", "up_proj") if hasattr(layer.mixer, "suv_gate") else ("q_proj", "g_proj", "k_proj")
        for name in columns:
            local_weight = getattr(expected_layer.mixer, name).weight.chunk(tp_size)[tp_rank]
            torch.testing.assert_close(getattr(layer.mixer, name)(x), F.linear(x, local_weight))
        row = "down_proj" if hasattr(layer.mixer, "suv_gate") else "o_proj"
        expected_row = getattr(expected_layer.mixer, row)
        full_input = torch.randn(2, 5, expected_row.in_features, generator=torch.Generator().manual_seed(4))
        full_input = full_input.to(device)
        local_input = full_input.chunk(tp_size, dim=-1)[tp_rank]
        torch.testing.assert_close(getattr(layer.mixer, row)(local_input), expected_row(full_input))


def _tensor_parallel_worker(rank: int, world_size: int, rendezvous: str, device_type: str, tp_size: int) -> None:
    """One rank of the TP (x FSDP2) parity test: three fp32 SGD steps against a single-device reference.

    Args:
        rank: Global rank.
        world_size: Number of ranks (``tp_size`` times the data-parallel size).
        rendezvous: ``init_method`` URL of the process group.
        device_type: ``"cuda"`` (NCCL, Triton kernels) or ``"cpu"`` (gloo, PyTorch kernels).
        tp_size: Tensor-parallel size.

    Raises:
        AssertionError: If the layout, logits ``[2, 12, vocab]`` (this data-parallel rank's rows), loss, gradients
            or renormalized weights differ from the reference.
    """
    if device_type == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl" if device_type == "cuda" else "gloo", init_method=rendezvous, rank=rank, world_size=world_size
    )
    try:
        device = torch.device(device_type, rank) if device_type == "cuda" else torch.device("cpu")
        config = tiny_config()
        backend = BackendConfig(attn="sdpa", linear="torch", rope_fusion=False)
        reference, model = _model_pair(config, backend, device, torch.float32)
        model, mesh = _parallelize(model, world_size, torch.float32, tp_size=tp_size)
        _assert_tensor_parallel_layout(model)
        _assert_projections_run_as_tensor_parallel_modules(reference, mesh["tp"], device)
        assert all(layer.mixer.tp_group is not None for layer in model.backbone.layers)
        assert model.backbone.layers[0].mixer.num_heads == config.num_attention_heads // tp_size

        dp_size = world_size // tp_size
        dp_rank = mesh["dp"].get_local_rank() if dp_size > 1 else 0
        ids = torch.randint(0, config.vocab_size, (2 * dp_size, 12), generator=torch.Generator().manual_seed(1))
        ids = ids.to(device)
        rows = slice(2 * dp_rank, 2 * dp_rank + 2)
        # Built as the recipes build a YAML ``_target_`` optimizer: every step ends by projecting the weights (here the
        # sharded DTensors) back onto the unit hypersphere.
        sgd = build_optimizer_config(torch.optim.SGD, {"lr": 0.5})
        (optimizer,) = sgd.build(model, device_mesh=mesh)
        (reference_optimizer,) = sgd.build(reference)
        # FP32 everywhere: the parallel model differs from the reference only by the order of the TP / DP reductions
        # (all-reduced norms and row-parallel outputs, FSDP gradient averages): ~1e-7 relative on the activations.
        # Gradients are sums over all tokens (the recurrent weights also over loops) whose GPU kernels split the
        # reduction by the local shard shape, ~1e-5 relative; 1e-4 leaves margin and is far below a missing reduction.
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

            # The update leaves the weights off the unit hypersphere; the projection that ends each step puts them
            # back, reducing the norms over the mesh dimensions that shard them.
            optimizer.step()
            reference_optimizer.step()
            for name, param in model.named_parameters():
                torch.testing.assert_close(
                    _full(param.detach()),
                    reference_params[name].detach(),
                    **grad_tolerance,
                    msg=lambda m, n=name: f"{n}: {m}",
                )
            optimizer.zero_grad()
            reference_optimizer.zero_grad()
        for name, weight, axis in model.weight_specs():
            norms = _full(weight.detach()).norm(dim=axis)
            torch.testing.assert_close(
                norms, torch.ones_like(norms), rtol=0, atol=1e-5, msg=lambda m, n=name: f"{n}: {m}"
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
@pytest.mark.parametrize("world_size,tp_size", [(2, 2), (4, 2)], ids=["tp2", "dp2_tp2"])
def test_tensor_parallel_matches_single_device_cpu(tmp_path: Path, world_size: int, tp_size: int) -> None:
    """TP2 and FSDP2 x TP2 (gloo, CPU kernels): logits, loss, gradients and renormalized SGD steps match."""
    mp.spawn(
        _tensor_parallel_worker,
        args=(world_size, (tmp_path / "rendezvous").as_uri(), "cpu", tp_size),
        nprocs=world_size,
        join=True,
    )


@pytest.mark.run_only_on("GPU")
@requires_two_gpus
def test_tensor_parallel_matches_single_device_gpu(tmp_path: Path) -> None:
    """TP2 on NCCL with the Triton nGPT kernels: logits, loss, gradients and renormalized SGD steps match."""
    mp.spawn(_tensor_parallel_worker, args=(2, (tmp_path / "rendezvous").as_uri(), "cuda", 2), nprocs=2, join=True)


def _loop_schedule_worker(rank: int, world_size: int, rendezvous: str) -> None:
    """One gloo rank of FSDP2 mixed-depth training against a single-device model, driven as the trainer drives it.

    The recurrent block (blocks 2-5) is in the root FSDP unit, as a ``loop_schedule`` with data parallelism requires.
    Every step each rank runs ``num_loops = schedule(step, rank, world_size)``: with ``one_loop_rank_fraction=0.5``
    one of the two ranks runs a single loop, so the ranks run different loop counts.

    Args:
        rank: Global rank.
        world_size: Number of (data-parallel) ranks.
        rendezvous: ``init_method`` URL of the process group.

    Raises:
        AssertionError: If a step runs another loop count than the rank's draw, the ranks never run different counts,
            or the loss or the parameters after the SGD step differ from the reference.
    """
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size)
    try:
        config = tiny_config()
        backend = BackendConfig(attn="sdpa", linear="torch", rope_fusion=False)
        schedule = LoopSchedule(max_loops=3, one_loop_rank_fraction=0.5)
        reference, model = _model_pair(
            config, backend, torch.device("cpu"), torch.float32, loop_schedule=schedule, fsdp_root_layers="2-5"
        )
        model, _ = _parallelize(model, world_size, torch.float32)
        ids = torch.randint(0, config.vocab_size, (2 * world_size, 12), generator=torch.Generator().manual_seed(1))
        rows = [slice(2 * r, 2 * r + 2) for r in range(world_size)]
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.5)
        calls = []
        model.backbone.layers[config.n_input_layers].register_forward_hook(lambda *_: calls.append(1))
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
            dist.all_reduce(loss)  # each rank holds the mean over equally many tokens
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
                    _full(param.detach()),
                    reference_params[name].detach(),
                    rtol=1e-4,
                    atol=1e-5,
                    msg=lambda m, n=name: f"{n}: {m}",
                )
        assert any(len(set(counts)) > 1 for counts in counts_per_step)
    finally:
        dist.destroy_process_group()


@pytest.mark.cpu_only
def test_loop_schedule_under_fsdp2_matches_single_device(tmp_path: Path) -> None:
    """FSDP2 over 2 ranks (gloo, CPU kernels), recurrent block in the root unit: per-rank loop counts match."""
    mp.spawn(_loop_schedule_worker, args=(2, (tmp_path / "rendezvous").as_uri()), nprocs=2, join=True)


def _packed_batch(config, lengths, device):
    """A packed (THD) batch of random documents.

    Args:
        config: Dory configuration (``vocab_size``).
        lengths: Document lengths, packed in order.
        device: Device of the batch tensors.

    Returns:
        ``(ids, batch, make_cp_batch_for_te)``: the packed token IDs ``[tokens]``, a factory of fresh batch dicts
        (see the nested ``batch``) and Automodel's context-parallel batch sharder.
    """
    from nemo_automodel.components.distributed.context_parallel.utils import make_cp_batch_for_te

    total = sum(lengths)
    ids = torch.randint(0, config.vocab_size, (1, total), generator=torch.Generator().manual_seed(3)).to(device)
    positions = torch.cat([torch.arange(n) for n in lengths])[None].to(device)

    def batch():
        """Fresh copies of the packed batch tensors.

        Returns:
            ``input_ids`` / ``labels`` / ``position_ids`` ``[1, tokens]`` (positions restart at 0 for every document)
            and ``seq_lens`` / ``seq_lens_padded`` ``[1, documents]``, all int64.
        """
        return {
            "input_ids": ids.clone(),
            "labels": ids.clone(),
            "position_ids": positions.clone(),
            "seq_lens": torch.tensor([lengths], device=device),
            "seq_lens_padded": torch.tensor([lengths], device=device),
        }

    return ids[0], batch, make_cp_batch_for_te


def _thd_logits(model, batch):
    """Logits of a packed batch prepared by ``make_cp_batch_for_te``.

    Args:
        model: Dory model with Transformer Engine attention.
        batch: Dict with ``input_ids`` / ``position_ids`` ``[1, tokens]`` (this rank's tokens under context
            parallelism), ``cu_seqlens`` / ``cu_seqlens_padded`` and ``max_seqlen``.

    Returns:
        Logits ``[tokens, vocab]`` (a vocabulary-sharded DTensor under tensor parallelism).
    """
    keys = ("input_ids", "position_ids", "cu_seqlens", "cu_seqlens_padded", "max_seqlen")
    return model(**{key: batch[key] for key in keys}, qkv_format="thd").logits.squeeze(0)


def _packed_worker(
    rank: int, world_size: int, rendezvous: str, tp_size: int, cp_size: int, head_exchange: bool, window: int | None
) -> None:
    """One rank of the packed TE-attention parity test under TP or CP (NCCL, bf16).

    Args:
        rank: Global rank (also the CUDA device).
        world_size: Number of ranks.
        rendezvous: ``init_method`` URL of the process group.
        tp_size: Tensor-parallel size.
        cp_size: Context-parallel size.
        head_exchange: Use head exchange for full attention and exchange window overlaps for local attention.
        window: Number of preceding keys, or None for full attention even on sliding layers.

    Raises:
        AssertionError: If this rank's logits (its context-parallel token shard), the loss or the gradients differ
            from the single-device reference beyond the bf16 tolerances.
    """
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=world_size)
    try:
        # Cut inside the first document for head exchange so both sliding attention
        # and full attention need remote tokens on every recurrent visit.
        config = tiny_config(n_recurrent_loops=3, sliding_window=window)
        backend = BackendConfig(attn="te", linear="te" if head_exchange else "torch", rope_fusion=False)
        reference, model = _model_pair(
            config,
            backend,
            "cuda",
            torch.bfloat16,
            head_exchange_cp=head_exchange,
            checkpoint_group_size=2 if head_exchange else 0,
            fsdp_root_layers="2-5" if head_exchange else None,
        )
        model, mesh = _parallelize(model, world_size, torch.bfloat16, tp_size=tp_size, cp_size=cp_size)
        cp_mesh = mesh["cp"] if cp_size > 1 else None
        lengths = [28, 12, 8] if head_exchange else [24, 16, 8]
        ids, batch, make_cp_batch_for_te = _packed_batch(config, lengths, "cuda")
        expected = _thd_logits(reference, make_cp_batch_for_te(None, batch()))
        if head_exchange:
            local_indices = torch.arange(ids.numel(), device="cuda").chunk(cp_size)[rank]
            args = dict(
                input_ids=ids[local_indices],
                position_ids=batch()["position_ids"][0, local_indices],
                cu_seqlens=torch.tensor([0, 28, 40, 48], device="cuda", dtype=torch.int32),
                max_seqlen=max(lengths),
                qkv_format="thd",
            )
            with pytest.raises(ValueError, match="head_exchange_cp"):
                model(**args)
            with pytest.raises(ValueError, match="Shift targets"):
                model(**args, head_exchange_cp=True, labels=ids[local_indices])
            logits = model(**args, head_exchange_cp=True).logits.squeeze(0)
        else:
            local_batch, local_indices = make_cp_batch_for_te(cp_mesh, batch(), return_local_indices=True)
            logits = _full(_thd_logits(model, local_batch))

        # BF16 Transformer Engine attention on both sides; the parallel run only reorders reductions (ring /
        # all-gather softmax merges, TP all-reduces). Measured: <= 1 BF16 ulp of the |logits| <= 0.5 here and ~1%
        # relative gradient error. Without the context-parallel K/V exchange the logits differ by ~7e-2.
        torch.testing.assert_close(logits.float(), expected[local_indices].float(), rtol=0, atol=8e-3)
        targets = torch.roll(ids, -1)
        # Each rank's share of the global token-mean loss. FSDP averages the gradients over the cp_size ranks that
        # hold different tokens, hence the cp_size factor; TP ranks hold the same tokens.
        share = F.cross_entropy(logits.float(), targets[local_indices], reduction="sum") / ids.numel()
        (cp_size * share).backward()
        expected_loss = F.cross_entropy(expected.float(), targets)
        expected_loss.backward()
        loss = share.detach().clone()
        if cp_mesh is not None:
            dist.all_reduce(loss, group=cp_mesh.get_group())
        torch.testing.assert_close(loss, expected_loss.detach(), rtol=2e-3, atol=0)
        reference_params = dict(reference.named_parameters())
        for name, param in model.named_parameters():
            grad, reference_grad = _full(param.grad).float(), reference_params[name].grad.float()
            error = (grad - reference_grad).norm() / reference_grad.norm()
            assert error < 3e-2, (name, error.item())

        if cp_size > 1:
            with pytest.raises(ValueError, match="packed"):
                model(input_ids=ids[None, :8])
    finally:
        dist.destroy_process_group()


@pytest.mark.run_only_on("GPU")
@requires_two_gpus
@pytest.mark.parametrize(
    "tp_size,cp_size,head_exchange,window",
    [(1, 2, False, 5), (2, 1, False, 5), (1, 2, True, 5), (1, 2, True, None)],
    ids=["cp2", "tp2", "head_exchange", "head_exchange_no_window"],
)
def test_packed_te_attention_parallel_matches_single_device(
    tmp_path: Path, tp_size: int, cp_size: int, head_exchange: bool, window: int | None
) -> None:
    """Check packed TE attention with CP2 (default and block layouts) and TP2."""
    pytest.importorskip("transformer_engine.pytorch")
    mp.spawn(
        _packed_worker,
        args=(2, (tmp_path / "rendezvous").as_uri(), tp_size, cp_size, head_exchange, window),
        nprocs=2,
        join=True,
    )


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


def test_tensor_parallel_rejects_unsupported_configurations():
    model = DoryForCausalLM(tiny_config())
    with pytest.raises(ValueError, match="sequence_parallel"):
        PARALLELIZER._apply(model, _FakeMesh(tp=2), sequence_parallel=True)
    with pytest.raises(ValueError, match="model-owned tensor-parallel plan"):
        PARALLELIZER._apply(model, _FakeMesh(tp=2), tp_shard_plan={})
    with pytest.raises(ValueError, match="divisible by tp_size"):
        PARALLELIZER._validate_tp_mesh(model, _FakeMesh(tp=4))
    model.backend = SimpleNamespace(linear="te", te_quantization=None)
    with pytest.raises(ValueError, match="backend.linear='torch'"):
        PARALLELIZER._validate_tp_mesh(model, _FakeMesh(tp=2))


def test_loop_schedule_with_data_parallelism_needs_the_recurrent_block_in_the_root_unit():
    model = DoryForCausalLM(tiny_config(), loop_schedule=LoopSchedule(max_loops=4, one_loop_rank_fraction=0.5))
    with pytest.raises(ValueError, match="fsdp_root_layers to cover 2-5"):
        PARALLELIZER._apply(model, _FakeMesh(dp=2, tp=1))


def test_context_parallel_requires_te_attention_and_packed_input():
    model = DoryForCausalLM(tiny_config())
    with pytest.raises(ValueError, match="backend.attn='te'"):
        _configure_context_parallel_attention(model, _FakeMesh(cp=2))
    for layer in model.backbone.layers:
        if layer.is_attention:
            layer.mixer.cp_size = 2
    with pytest.raises(ValueError, match="packed"):
        model(input_ids=torch.zeros(1, 8, dtype=torch.long))


def test_head_exchange_cp_checks_ownership_and_final_hidden_contract() -> None:
    """The input layout flag must match the active context-parallel layout."""
    model = DoryForCausalLM(tiny_config(), head_exchange_cp=True)
    ids = torch.arange(8).unsqueeze(0)
    with pytest.raises(ValueError, match="head_exchange_cp"):
        model(input_ids=ids, head_exchange_cp=True)
    complete = model(input_ids=ids, output_hidden_states=True)
    final = model(input_ids=ids, output_hidden_states=True, final_hidden_only=True, compute_logits=False)
    assert len(final["hidden_states"]) == 1
    torch.testing.assert_close(final["hidden_states"][0], complete.hidden_states[-1])


def test_context_parallel_with_packing_is_declared_for_te_attention():
    from nemo_automodel._transformers.capabilities import ModelSupports

    model = DoryForCausalLM(tiny_config())
    model.backend = SimpleNamespace(attn="te")
    supports = ModelSupports(model, SimpleNamespace(cp_size=2, tp_size=1, pp_size=1, ep_size=1))
    assert supports.supports_tp and supports.supports_cp and supports.supports_cp_with_sequence_packing
    model.backend = SimpleNamespace(attn="sdpa")
    assert not supports.supports_cp and not supports.supports_cp_with_sequence_packing


def _paired_head_worker(rank: int, rendezvous: str) -> None:
    """Compare two independent packs against shared full attention with grouped replay."""
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, world_size=8, rank=rank)
    try:
        config = tiny_config(
            num_attention_heads=8, num_key_value_heads=4, head_dim=64, hidden_size=512, intermediate_size=768
        )
        reference, model = _model_pair(
            config,
            BackendConfig(attn="te", linear="te", rope_fusion=False),
            "cuda",
            torch.bfloat16,
            head_exchange_cp=True,
            pair_full_attention_min_delta=100,
            checkpoint_group_size=2,
            truncation_depth=1,
            fsdp_root_layers="2-5",
        )
        model, mesh = _parallelize(model, 8, torch.bfloat16, tp_size=1, cp_size=4)
        cp = mesh["cp"].get_local_rank()
        lengths = [64, 32] if rank < 4 else [16] * 4
        ids = torch.arange(sum(lengths), device="cuda")
        positions = torch.cat([torch.arange(n, device="cuda") for n in lengths])
        offsets = torch.tensor([0, *lengths], device="cuda").cumsum(0, dtype=torch.int32)
        rows = ids.chunk(4)[cp]
        # The output block shares both packs even when recurrent visits differ.
        # Guard against a false pass from silently staying in independent CP.
        query_shapes: list[torch.Size] = []

        def record_shape(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            query_shapes.append(args[0].shape)

        model.backbone.layers[-2].mixer.paired_te_attn.register_forward_pre_hook(record_shape)
        for loops in (2, 1 if rank < 4 else 2):
            query_shapes.clear()
            reference.zero_grad(set_to_none=True)
            model.zero_grad(set_to_none=True)
            batch = dict(qkv_format="thd", cu_seqlens=offsets, max_seqlen=max(lengths), num_loops=loops)
            expected = reference(input_ids=ids, position_ids=positions, **batch).logits[0]
            actual = model(input_ids=ids[rows], position_ids=positions[rows], head_exchange_cp=True, **batch).logits[0]
            assert query_shapes == [(160, 1, 64)]
            torch.testing.assert_close(actual.float(), expected[rows].float(), atol=8e-3, rtol=0)
            targets = ids.roll(-1)
            targets[offsets[1:].long() - 1] = -100
            targets[:20] = -100
            loss = F.cross_entropy(actual.float(), targets[rows], reduction="sum")
            full_loss = F.cross_entropy(expected.float(), targets, reduction="sum")
            (4 * loss).backward()
            full_loss.backward()
            reduced = loss.detach().clone()
            dist.all_reduce(reduced, group=mesh["cp"].get_group())
            torch.testing.assert_close(reduced, full_loss.detach(), rtol=2e-3, atol=0)
            for name, p in model.named_parameters():
                grad = _full(p.grad).float()
                ref = reference.get_parameter(name).grad.float()
                dist.all_reduce(ref)
                ref.div_(8)
                assert (grad - ref).norm() <= 0.03 * ref.norm(), name
    finally:
        dist.destroy_process_group()


@pytest.mark.run_only_on("GPU")
@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="Requires two CP4 packs")
def test_paired_heads_with_fsdp_and_different_loop_counts(tmp_path: Path) -> None:
    """Exercise TE forward, loss and FSDP gradients with matched and unmatched recurrent visits."""
    pytest.importorskip("transformer_engine.pytorch")
    mp.spawn(_paired_head_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=8)
