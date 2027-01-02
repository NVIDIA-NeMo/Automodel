# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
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

from types import SimpleNamespace
from typing import List, Tuple
from unittest.mock import MagicMock, Mock

import pytest
import torch
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.fsdp import MixedPrecisionPolicy

from nemo_automodel.components.distributed import parallelizer_utils
from nemo_automodel.components.distributed.fsdp_patches import (
    _fsdp_state_param_groups,
    patch_fsdp_restore_unused_param_grads,
    patch_fsdp_uniform_reduce_dtype,
    patch_fsdp_unused_param_reduction,
)
from nemo_automodel.components.distributed.parallelizer_utils import (
    _fully_shard,
    _get_module_from_path,
    _group_params_by_dtype,
    _make_compute_dtype_fn,
    _mp_policy_with_param_dtype,
    configure_fsdp_prefetch,
    configure_fsdp_unused_param_reduction,
    fully_shard_by_dtype,
    get_internal_fsdp_mp_policy,
    iter_maximal_uniform_dtype_subtrees,
    reject_unsupported_mtp_cp,
    reject_unsupported_mtp_cp_pp,
)


def test_reject_unsupported_mtp_cp_pp_allows_disabled_model():
    model = nn.Linear(2, 2)
    model.supports = SimpleNamespace(mtp_enabled=False, supports_mtp_cp_pp=False)
    reject_unsupported_mtp_cp_pp(model)


@pytest.mark.parametrize("pp_size", [None, 1, 2])
@pytest.mark.parametrize("stage_hook", [None, False, True])
@pytest.mark.parametrize("mtp_enabled, supported", [(True, False), (False, False), (True, True)])
def test_reject_unsupported_mtp_cp_pp_topology(pp_size, stage_hook, mtp_enabled, supported):
    model = nn.Module()
    model.supports = SimpleNamespace(mtp_enabled=mtp_enabled, supports_mtp_cp_pp=supported)
    if stage_hook is not None:
        model._is_pipeline_parallel_stage = lambda: stage_hook

    must_reject = mtp_enabled and not supported and (pp_size == 2 or stage_hook is True)
    if must_reject:
        with pytest.raises(NotImplementedError, match="use PP size 1 or CP size 1"):
            reject_unsupported_mtp_cp_pp(model, pp_size=pp_size)
    else:
        reject_unsupported_mtp_cp_pp(model, pp_size=pp_size)


def test_reject_unsupported_mtp_cp_rejects_enabled_unsupported_model():
    model = nn.Module()
    model.mtp_config = SimpleNamespace(enabled=True)
    model.supports = SimpleNamespace(mtp_enabled=True, supports_mtp_cp=False)

    with pytest.raises(RuntimeError, match="does not support MTP with context parallelism"):
        reject_unsupported_mtp_cp(model)


def test_reject_unsupported_mtp_cp_allows_supported_or_disabled_model():
    model = nn.Module()
    model.mtp_config = SimpleNamespace(enabled=True)
    model.supports = SimpleNamespace(mtp_enabled=True, supports_mtp_cp=True)
    reject_unsupported_mtp_cp(model)

    model.mtp_config.enabled = False
    model.supports.mtp_enabled = False
    model.supports.supports_mtp_cp = False
    reject_unsupported_mtp_cp(model)


def test_configure_fsdp_unused_param_reduction_uses_public_fsdp_api(monkeypatch):
    from nemo_automodel.components.distributed import parallelizer_utils

    class FakeFSDPModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def set_reduce_scatter_unused_params(self, enabled, *, recurse):
            self.calls.append((enabled, recurse))

    install_fallback = Mock()
    install_restore = Mock()
    monkeypatch.setattr(parallelizer_utils, "FSDPModule", FakeFSDPModule)
    monkeypatch.setattr(parallelizer_utils, "_patch_fsdp_unused_param_reduction", install_fallback)
    monkeypatch.setattr(parallelizer_utils, "_patch_fsdp_restore_unused_param_grads", install_restore)
    model = nn.Sequential(FakeFSDPModule(), nn.Sequential(FakeFSDPModule()))

    assert configure_fsdp_unused_param_reduction(model) == 2
    install_fallback.assert_not_called()
    install_restore.assert_called_once_with()
    assert model[0].calls == [(True, False)]
    assert model[1][0].calls == [(True, False)]


def test_configure_fsdp_unused_param_reduction_uses_legacy_fallback(monkeypatch):
    from nemo_automodel.components.distributed import parallelizer_utils

    class LegacyFSDPModule(nn.Module):
        pass

    install_fallback = Mock()
    install_restore = Mock()
    monkeypatch.setattr(parallelizer_utils, "FSDPModule", LegacyFSDPModule)
    monkeypatch.setattr(parallelizer_utils, "_patch_fsdp_unused_param_reduction", install_fallback)
    monkeypatch.setattr(parallelizer_utils, "_patch_fsdp_restore_unused_param_grads", install_restore)
    model = nn.Sequential(LegacyFSDPModule(), nn.Sequential(LegacyFSDPModule()))

    assert configure_fsdp_unused_param_reduction(model) == 2
    install_fallback.assert_called_once_with()
    install_restore.assert_called_once_with()


def test_legacy_fsdp_unused_param_reduction_fills_missing_local_grad(monkeypatch):
    from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
    from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

    calls = []

    def original_post_backward(self, *args, **kwargs):
        calls.append((self, args, kwargs))
        return "post-backward-result"

    monkeypatch.setattr(FSDPParamGroup, "post_backward", original_post_backward)
    patch_fsdp_unused_param_reduction()
    patched_post_backward = FSDPParamGroup.post_backward

    param = torch.nn.Parameter(torch.ones(2))
    fsdp_param = SimpleNamespace(
        _unsharded_param=param,
        unsharded_accumulated_grad=None,
        unsharded_param=param,
    )
    param_group = SimpleNamespace(
        reduce_grads=True,
        _training_state=TrainingState.PRE_BACKWARD,
        fsdp_params=[fsdp_param, SimpleNamespace()],
    )

    result = patched_post_backward(param_group, "arg", flag=True)
    patch_fsdp_unused_param_reduction()

    assert result == "post-backward-result"
    assert torch.equal(param.grad, torch.zeros_like(param))
    assert calls == [(param_group, ("arg",), {"flag": True})]
    assert FSDPParamGroup.post_backward is patched_post_backward


def _fake_fsdp_param(
    *, used_locally: bool = False, grad_before: torch.Tensor | None = None, requires_grad: bool = True
):
    """FSDP2 parameter stand-in with a sharded parameter and an optional local unsharded gradient."""
    sharded = nn.Parameter(torch.zeros(2), requires_grad=requires_grad)
    sharded.grad = grad_before
    unsharded = nn.Parameter(torch.zeros(2))
    unsharded.grad = torch.ones(2) if used_locally else None
    return SimpleNamespace(
        sharded_param=sharded, _unsharded_param=unsharded, unsharded_param=unsharded, unsharded_accumulated_grad=None
    )


def _fake_param_group(fsdp_params, *, mesh_info_cls=None, zero_fills: bool = True, reduce_grads: bool = True):
    """FSDP2 parameter group stand-in over the given parameters, sharded over one FSDP mesh by default."""
    from torch.distributed.fsdp._fully_shard._fsdp_common import FSDPMeshInfo, TrainingState

    return SimpleNamespace(
        fsdp_params=fsdp_params,
        reduce_scatter_unused_params=zero_fills,
        reduce_grads=reduce_grads,
        _training_state=TrainingState.PRE_BACKWARD,
        mesh_info=object.__new__(mesh_info_cls or FSDPMeshInfo),
        _reduce_scatter_process_group="shard-group",
        _all_reduce_process_group="replicate-group",
        device=torch.device("cpu"),
        _partial_reduce_output=None,
    )


def _install_restore_patch(monkeypatch, *, legacy_fill: bool = False):
    """Install the restore patch over stub FSDP2 hooks that reduce like a zero-filling reduce-scatter."""
    from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState
    from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
    from torch.distributed.fsdp._fully_shard._fsdp_state import FSDPState

    def post_backward(self, *args, **kwargs):
        # Every requires-grad parameter takes part, so a missing sharded gradient becomes a reduced zero.
        for fsdp_param in self.fsdp_params:
            if fsdp_param.sharded_param.requires_grad and fsdp_param.sharded_param.grad is None:
                fsdp_param.sharded_param.grad = torch.zeros(2)
        self._training_state = TrainingState.POST_BACKWARD
        return "post-backward-result"

    post_backward._automodel_reduce_scatter_unused_params = legacy_fill
    monkeypatch.setattr(FSDPParamGroup, "post_backward", post_backward)
    monkeypatch.setattr(FSDPState, "_root_post_backward_final_callback", lambda self: "final-callback-result")
    patch_fsdp_restore_unused_param_grads()
    return FSDPParamGroup, FSDPState


def _fake_all_reduce(monkeypatch, peer_flags):
    """Make ``dist.all_reduce`` take the elementwise max with one peer's usage flags; return the calls."""
    calls = []

    def all_reduce(tensor, op, group):
        calls.append((op, group))
        tensor.copy_(torch.maximum(tensor, torch.tensor(peer_flags, dtype=tensor.dtype)))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    return calls


def _root(groups):
    """FSDP2 root state stand-in whose single state holds ``groups``."""
    return SimpleNamespace(_state_ctx=SimpleNamespace(all_states=[SimpleNamespace(_fsdp_param_groups=groups)]))


def _backward_through(param_group_cls, state_cls, groups):
    """Run each group's post-backward, then the root final callback over one state holding them."""
    for group in groups:
        assert param_group_cls.post_backward(group) == "post-backward-result"
    return state_cls._root_post_backward_final_callback(_root(groups))


def test_restore_unused_param_grads_resets_only_grads_no_rank_used(monkeypatch):
    param_group_cls, state_cls = _install_restore_patch(monkeypatch)
    unused_everywhere = _fake_fsdp_param()
    used_by_peer = _fake_fsdp_param()
    used_here = _fake_fsdp_param(used_locally=True)
    earlier_contribution = torch.full((2,), 3.0)
    used_earlier = _fake_fsdp_param(grad_before=earlier_contribution)
    frozen = _fake_fsdp_param(requires_grad=False)
    # A unit that never ran forward on this rank has no unsharded parameter yet.
    never_unsharded = _fake_fsdp_param()
    del never_unsharded._unsharded_param
    group = _fake_param_group([unused_everywhere, used_by_peer, used_here, used_earlier, frozen, never_unsharded])
    calls = _fake_all_reduce(monkeypatch, peer_flags=[0, 1, 0, 0, 0])

    assert _backward_through(param_group_cls, state_cls, [group]) == "final-callback-result"

    assert unused_everywhere.sharded_param.grad is None
    assert torch.equal(used_by_peer.sharded_param.grad, torch.zeros(2))
    assert torch.equal(used_here.sharded_param.grad, torch.zeros(2))
    assert used_earlier.sharded_param.grad is earlier_contribution
    assert frozen.sharded_param.grad is None
    assert never_unsharded.sharded_param.grad is None
    assert calls == [(torch.distributed.ReduceOp.MAX, "shard-group")]
    assert group._automodel_unused_param_probe is None


def test_restore_unused_param_grads_reduces_usage_over_both_hsdp_groups(monkeypatch):
    from torch.distributed.fsdp._fully_shard._fsdp_common import HSDPMeshInfo

    param_group_cls, state_cls = _install_restore_patch(monkeypatch)
    fsdp_param = _fake_fsdp_param()
    group = _fake_param_group([fsdp_param], mesh_info_cls=HSDPMeshInfo)
    calls = _fake_all_reduce(monkeypatch, peer_flags=[1])

    _backward_through(param_group_cls, state_cls, [group])

    assert torch.equal(fsdp_param.sharded_param.grad, torch.zeros(2))
    assert calls == [
        (torch.distributed.ReduceOp.MAX, "shard-group"),
        (torch.distributed.ReduceOp.MAX, "replicate-group"),
    ]


@pytest.mark.parametrize(
    ("group_kwargs", "pending_partial_reduce", "expected_calls"),
    [({"reduce_grads": False}, False, 0), ({"zero_fills": False}, False, 0), ({}, True, 1)],
    ids=["no-reduction-this-backward", "group-without-zero-fill", "deferred-hsdp-all-reduce"],
)
def test_restore_unused_param_grads_keeps_zeros_this_reduction_did_not_create(
    monkeypatch, group_kwargs, pending_partial_reduce, expected_calls
):
    param_group_cls, state_cls = _install_restore_patch(monkeypatch)
    fsdp_param = _fake_fsdp_param()
    group = _fake_param_group([fsdp_param], **group_kwargs)
    if pending_partial_reduce:
        # Earlier micro-batches' reduce-scatter output still waits for its deferred all-reduce.
        group._partial_reduce_output = torch.ones(2)
    calls = _fake_all_reduce(monkeypatch, peer_flags=[0])

    _backward_through(param_group_cls, state_cls, [group])

    assert len(calls) == expected_calls
    assert torch.equal(fsdp_param.sharded_param.grad, torch.zeros(2))


def test_restore_unused_param_grads_probes_legacy_fill_and_ignores_repeated_post_backward(monkeypatch):
    param_group_cls, state_cls = _install_restore_patch(monkeypatch, legacy_fill=True)
    # The legacy fill is process-global, so a group without the public flag still zero-fills.
    fsdp_param = _fake_fsdp_param()
    group = _fake_param_group([fsdp_param], zero_fills=False)
    calls = _fake_all_reduce(monkeypatch, peer_flags=[0])

    param_group_cls.post_backward(group)
    probe = group._automodel_unused_param_probe
    # A repeated post-backward in the same backward must not overwrite the first probe.
    param_group_cls.post_backward(group)
    assert group._automodel_unused_param_probe is probe
    state_cls._root_post_backward_final_callback(_root([group]))

    assert len(calls) == 1
    assert fsdp_param.sharded_param.grad is None
    assert param_group_cls.post_backward._automodel_reduce_scatter_unused_params is True


def test_restore_unused_param_grads_survives_tolerated_post_backward_failures(monkeypatch):
    param_group_cls, state_cls = _install_restore_patch(monkeypatch)
    reduced = _fake_fsdp_param()
    reduced_group = _fake_param_group([reduced])
    never_forwarded = _fake_param_group([_fake_fsdp_param()])
    calls = _fake_all_reduce(monkeypatch, peer_flags=[0])
    assert param_group_cls.post_backward(reduced_group) == "post-backward-result"

    # Re-install over raising originals, the way the MoE pipeline path meets a never-forwarded FSDP unit.
    def raising_post_backward(self, *args, **kwargs):
        raise AttributeError("'FSDPCommContext' object has no attribute 'post_forward_order'")

    def raising_final_callback(self):
        raise AttributeError("'FSDPCommContext' object has no attribute 'post_forward_order'")

    monkeypatch.setattr(param_group_cls, "post_backward", raising_post_backward)
    monkeypatch.setattr(state_cls, "_root_post_backward_final_callback", raising_final_callback)
    patch_fsdp_restore_unused_param_grads()

    with pytest.raises(AttributeError, match="post_forward_order"):
        param_group_cls.post_backward(never_forwarded)
    assert never_forwarded._automodel_unused_param_probe is None
    with pytest.raises(AttributeError, match="post_forward_order"):
        state_cls._root_post_backward_final_callback(_root([reduced_group, never_forwarded]))

    assert reduced.sharded_param.grad is None
    assert len(calls) == 1
    assert reduced_group._automodel_unused_param_probe is None


def test_patch_fsdp_restore_unused_param_grads_is_idempotent(monkeypatch):
    param_group_cls, state_cls = _install_restore_patch(monkeypatch)
    post_backward = param_group_cls.post_backward
    final_callback = state_cls._root_post_backward_final_callback

    patch_fsdp_restore_unused_param_grads()

    assert param_group_cls.post_backward is post_backward
    assert state_cls._root_post_backward_final_callback is final_callback


def test_patch_fsdp_unused_param_reduction_refuses_to_wrap_outside_the_probe(monkeypatch):
    param_group_cls, _ = _install_restore_patch(monkeypatch)  # public-API build: no legacy fill underneath
    probe = param_group_cls.post_backward

    with pytest.raises(RuntimeError, match="must be installed before patch_fsdp_restore_unused_param_grads"):
        patch_fsdp_unused_param_reduction()

    assert param_group_cls.post_backward is probe


def test_patch_fsdp_unused_param_reduction_stays_idempotent_under_the_probe(monkeypatch):
    param_group_cls, _ = _install_restore_patch(monkeypatch, legacy_fill=True)
    probe = param_group_cls.post_backward

    patch_fsdp_unused_param_reduction()

    assert param_group_cls.post_backward is probe


def test_patch_fsdp_restore_unused_param_grads_requires_fsdp2_internals(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torch.distributed.fsdp._fully_shard._fsdp_state", None)

    with pytest.raises(RuntimeError, match="keeps gradients of parameters no rank used as None"):
        patch_fsdp_restore_unused_param_grads()


def test_fsdp_state_param_groups_supports_single_and_multiple_group_states():
    group = object()

    assert _fsdp_state_param_groups(SimpleNamespace(_fsdp_param_groups=(group,))) == [group]
    assert _fsdp_state_param_groups(SimpleNamespace(_fsdp_param_group=group)) == [group]
    assert _fsdp_state_param_groups(SimpleNamespace(_fsdp_param_group=None)) == []


def _install_uniform_reduce_dtype(monkeypatch, recorder):
    """Install the patch over a stub foreach_reduce that records what it receives."""
    import torch.distributed.fsdp._fully_shard._fsdp_collectives as collectives
    import torch.distributed.fsdp._fully_shard._fsdp_param_group as param_group

    def stub(fsdp_params, unsharded_grads, *args, **kwargs):
        recorder.append([g.dtype for g in unsharded_grads])
        return "reduced"

    monkeypatch.setattr(collectives, "foreach_reduce", stub)
    monkeypatch.setattr(param_group, "foreach_reduce", stub)
    patch_fsdp_uniform_reduce_dtype()
    return collectives


def test_uniform_reduce_dtype_widens_mixed_group(monkeypatch):
    """A bf16 straggler is widened to match its fp32 peers before the reduce."""
    seen = []
    collectives = _install_uniform_reduce_dtype(monkeypatch, seen)

    grads = [torch.ones(2, dtype=torch.float32), torch.full((2,), 5.0, dtype=torch.bfloat16)]
    result = collectives.foreach_reduce(["p0", "p1"], grads)

    assert result == "reduced"
    assert seen == [[torch.float32, torch.float32]]
    # Mutated in place so foreach_reduce's list.clear() still frees the caller's refs.
    assert [g.dtype for g in grads] == [torch.float32, torch.float32]
    assert torch.equal(grads[1], torch.full((2,), 5.0))


def test_uniform_reduce_dtype_localizes_residual_dtensor(monkeypatch):
    """The old public unused-param zero is localized before ``chunk_cat``."""
    import torch.distributed.fsdp._fully_shard._fsdp_collectives as collectives
    import torch.distributed.fsdp._fully_shard._fsdp_param_group as param_group
    import torch.distributed.tensor as tensor_module

    class FakeDTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, tensor):
            return torch.Tensor._make_subclass(cls, tensor, False)

        def to_local(self):
            # Model an EP-local tensor with half of the global expert storage.
            return self.as_subclass(torch.Tensor)[:2]

    seen = []

    def stub(fsdp_params, unsharded_grads, *args, **kwargs):
        seen.append([(type(grad), grad.numel()) for grad in unsharded_grads])
        return "reduced"

    monkeypatch.setattr(tensor_module, "DTensor", FakeDTensor)
    monkeypatch.setattr(collectives, "foreach_reduce", stub)
    monkeypatch.setattr(param_group, "foreach_reduce", stub)
    patch_fsdp_uniform_reduce_dtype()

    grads = [torch.ones(2), FakeDTensor(torch.ones(4))]
    result = collectives.foreach_reduce(["used", "unused"], grads)

    assert result == "reduced"
    assert seen == [[(torch.Tensor, 2), (torch.Tensor, 2)]]
    assert all(type(grad) is torch.Tensor for grad in grads)


def test_uniform_reduce_dtype_leaves_uniform_group_untouched(monkeypatch):
    """Uniform groups pass straight through, preserving upstream's own checks."""
    seen = []
    collectives = _install_uniform_reduce_dtype(monkeypatch, seen)

    grads = [torch.ones(2, dtype=torch.bfloat16), torch.ones(2, dtype=torch.bfloat16)]
    original = [g for g in grads]
    collectives.foreach_reduce(["p0", "p1"], grads)

    assert seen == [[torch.bfloat16, torch.bfloat16]]
    assert all(a is b for a, b in zip(grads, original))


def test_uniform_reduce_dtype_ignores_non_float_mixtures(monkeypatch):
    """Non-float gradients are left alone so the upstream assertion still fires."""
    seen = []
    collectives = _install_uniform_reduce_dtype(monkeypatch, seen)

    grads = [torch.ones(2, dtype=torch.float32), torch.ones(2, dtype=torch.int32)]
    collectives.foreach_reduce(["p0", "p1"], grads)

    assert seen == [[torch.float32, torch.int32]]


def test_uniform_reduce_dtype_patch_is_idempotent(monkeypatch):
    """Re-installing must not stack a second wrapper."""
    seen = []
    collectives = _install_uniform_reduce_dtype(monkeypatch, seen)
    wrapped = collectives.foreach_reduce

    patch_fsdp_uniform_reduce_dtype()

    assert collectives.foreach_reduce is wrapped


def test_configure_fsdp_unused_param_reduction_installs_dtype_alignment_first(monkeypatch):
    """The zero fill must wrap the alignment so filled zeros are aligned too."""
    from nemo_automodel.components.distributed import parallelizer_utils

    class LegacyFSDPModule(nn.Module):
        pass

    order = []
    monkeypatch.setattr(parallelizer_utils, "FSDPModule", LegacyFSDPModule)
    monkeypatch.setattr(parallelizer_utils, "_patch_fsdp_uniform_reduce_dtype", lambda: order.append("uniform_dtype"))
    monkeypatch.setattr(parallelizer_utils, "_patch_fsdp_unused_param_reduction", lambda: order.append("zero_fill"))
    monkeypatch.setattr(parallelizer_utils, "_patch_fsdp_restore_unused_param_grads", lambda: order.append("restore"))

    assert configure_fsdp_unused_param_reduction(nn.Sequential(LegacyFSDPModule())) == 1
    # The restore probe wraps the fill so it sees gradients before the zero fill.
    assert order == ["uniform_dtype", "zero_fill", "restore"]


def _tag_hf_compute_dtype(model: nn.Module) -> None:
    """Simulate an HF checkpoint load by recording each float tensor's dtype.

    ``_restore_loaded_model_dtype`` does this in production; tagging here lets the
    compute-dtype grouping mirror storage dtype (as it would for a loaded model).
    """
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.dtype.is_floating_point:
            tensor._hf_compute_dtype = tensor.dtype


class Block(nn.Module):
    def __init__(
        self,
        dtype_l1: torch.dtype = torch.float16,
        dtype_l2: torch.dtype = torch.float16,
        add_misleading_buffer: bool = False,
        buffer_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.l1 = nn.Linear(4, 4, bias=False).to(dtype_l1)
        self.l2 = nn.Linear(4, 4, bias=False).to(dtype_l2)
        if add_misleading_buffer:
            # Add a floating-point buffer that can break subtree uniformity when included
            self.register_buffer("buf", torch.zeros(1, dtype=buffer_dtype))


class ToyModel(nn.Module):
    def __init__(
        self,
        a_dtype: torch.dtype = torch.float32,
        b_dtype_l1: torch.dtype = torch.float16,
        b_dtype_l2: torch.dtype = torch.float16,
        c_dtype: torch.dtype | None = None,
        block_has_misleading_buffer: bool = False,
        block_buffer_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.a = nn.Linear(4, 4, bias=False).to(a_dtype)
        self.b = Block(
            dtype_l1=b_dtype_l1,
            dtype_l2=b_dtype_l2,
            add_misleading_buffer=block_has_misleading_buffer,
            buffer_dtype=block_buffer_dtype,
        )
        if c_dtype is not None:
            # Optional third distinct subtree for >2 dtype scenarios
            self.c = nn.Linear(4, 4, bias=False).to(c_dtype)


def _collect_return_paths_items(items: List[Tuple[str, nn.Module, torch.dtype]]) -> dict[str, torch.dtype]:
    return {path: dtype for path, _mod, dtype in items}


def _collect_return_modules_items(items: List[Tuple[nn.Module, torch.dtype]]) -> dict[int, torch.dtype]:
    return {id(mod): dtype for mod, dtype in items}


def _make_mp_policy() -> MixedPrecisionPolicy:
    return MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        output_dtype=torch.float32,
    )


def test_iter_maximal_uniform_dtype_subtrees_basic_paths():
    model = ToyModel(
        a_dtype=torch.float32,
        b_dtype_l1=torch.float16,
        b_dtype_l2=torch.float16,
    )
    # return_paths=True
    items_with_paths = list(
        iter_maximal_uniform_dtype_subtrees(
            model, include_buffers=True, tensor_pred=torch.is_floating_point, return_paths=True
        )
    )
    paths_to_dtype = _collect_return_paths_items(items_with_paths)
    assert paths_to_dtype == {
        "a": torch.float32,
        "b": torch.float16,
    }

    # return_paths=False
    items_no_paths = list(
        iter_maximal_uniform_dtype_subtrees(
            model, include_buffers=True, tensor_pred=torch.is_floating_point, return_paths=False
        )
    )
    mods_to_dtype = _collect_return_modules_items(items_no_paths)
    expected = {id(model.a): torch.float32, id(model.b): torch.float16}
    assert mods_to_dtype == expected


def test_iter_maximal_uniform_dtype_subtrees_include_buffers_effect():
    # Block has a float32 buffer but float16 parameters; including buffers should break uniformity of 'b'
    model = ToyModel(
        a_dtype=torch.float32,
        b_dtype_l1=torch.float16,
        b_dtype_l2=torch.float16,
        block_has_misleading_buffer=True,
        block_buffer_dtype=torch.float32,
    )
    # include_buffers=True: expect 'a', 'b.l1', 'b.l2'
    items_with_buffers = list(
        iter_maximal_uniform_dtype_subtrees(
            model, include_buffers=True, tensor_pred=torch.is_floating_point, return_paths=True
        )
    )
    paths_to_dtype_with_buffers = _collect_return_paths_items(items_with_buffers)
    assert paths_to_dtype_with_buffers == {
        "a": torch.float32,
        "b.l1": torch.float16,
        "b.l2": torch.float16,
    }

    # include_buffers=False: buffer ignored, expect maximal 'b' again
    items_no_buffers = list(
        iter_maximal_uniform_dtype_subtrees(
            model, include_buffers=False, tensor_pred=torch.is_floating_point, return_paths=True
        )
    )
    paths_to_dtype_no_buffers = _collect_return_paths_items(items_no_buffers)
    assert paths_to_dtype_no_buffers == {
        "a": torch.float32,
        "b": torch.float16,
    }


def test_group_params_by_dtype_counts():
    model = ToyModel(
        a_dtype=torch.float32,
        b_dtype_l1=torch.float16,
        b_dtype_l2=torch.float16,
    )
    grouped = _group_params_by_dtype(model)
    # Expect 1 param tensor in float32 ('a.weight'), 2 param tensors in float16 ('b.l1.weight', 'b.l2.weight')
    assert set(grouped.keys()) == {torch.float32, torch.float16}
    assert len(grouped[torch.float32]) == 1
    assert len(grouped[torch.float16]) == 2


def test_get_module_from_path():
    model = ToyModel()
    mod = _get_module_from_path(model, "b.l1")
    assert mod is model.b.l1
    mod2 = _get_module_from_path(model, "b.l2")
    assert mod2 is model.b.l2


def test__fully_shard_calls_for_single_module():
    calls: list[tuple[nn.Module, object, object, object]] = []

    def fake_fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None):
        calls.append((mod, mesh, mp_policy, offload_policy))

    mod = nn.Linear(2, 2, bias=False)
    mesh, mp_policy, offload_policy = object(), object(), object()
    _fully_shard(
        mod,
        mesh=mesh,
        mp_policy=mp_policy,
        offload_policy=offload_policy,
        shard_module=fake_fully_shard,
    )

    assert len(calls) == 1
    called_mod, called_mesh, called_mp, called_offload = calls[0]
    assert called_mod is mod
    assert called_mesh is mesh and called_mp is mp_policy and called_offload is offload_policy


def test__fully_shard_calls_for_modulelist():
    calls: list[nn.Module] = []

    def fake_fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None):
        calls.append(mod)

    ml = nn.ModuleList([nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)])
    mesh, mp_policy, offload_policy = object(), object(), object()
    _fully_shard(
        ml,
        mesh=mesh,
        mp_policy=mp_policy,
        offload_policy=offload_policy,
        shard_module=fake_fully_shard,
    )

    # Should call for each child, not the ModuleList itself
    assert len(calls) == 2
    assert calls[0] is ml[0]
    assert calls[1] is ml[1]


@pytest.mark.parametrize("output_dtype", [None, torch.bfloat16, torch.float32])
def test_mp_policy_with_param_dtype_copies_policy(output_dtype: torch.dtype | None) -> None:
    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        output_dtype=output_dtype,
        cast_forward_inputs=True,
    )

    copied_policy = _mp_policy_with_param_dtype(mp_policy, torch.float32)

    assert copied_policy is not mp_policy
    assert copied_policy.param_dtype == torch.float32
    assert copied_policy.reduce_dtype == torch.float32
    assert copied_policy.output_dtype == output_dtype
    assert copied_policy.cast_forward_inputs is False
    assert mp_policy.param_dtype == mp_policy.reduce_dtype == torch.bfloat16
    assert mp_policy.output_dtype == output_dtype
    assert mp_policy.cast_forward_inputs is True


def test_mp_policy_with_bf16_param_dtype_preserves_policy():
    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.float32,
        reduce_dtype=torch.float32,
        output_dtype=torch.bfloat16,
        cast_forward_inputs=True,
    )

    copied_policy = _mp_policy_with_param_dtype(mp_policy, torch.bfloat16)

    assert copied_policy is not mp_policy
    assert copied_policy.param_dtype == torch.bfloat16
    assert copied_policy.reduce_dtype == torch.float32
    assert copied_policy.output_dtype == torch.bfloat16
    assert copied_policy.cast_forward_inputs is True


def test_internal_fsdp_mp_policy_drops_only_output_dtype():
    mp_policy = _make_mp_policy()

    internal_policy = get_internal_fsdp_mp_policy(mp_policy)

    assert internal_policy is not mp_policy
    assert internal_policy.param_dtype == mp_policy.param_dtype
    assert internal_policy.reduce_dtype == mp_policy.reduce_dtype
    assert internal_policy.output_dtype is None
    assert internal_policy.cast_forward_inputs == mp_policy.cast_forward_inputs
    assert mp_policy.output_dtype == torch.float32
    assert get_internal_fsdp_mp_policy(None) is None


def test_fully_shard_by_dtype_no_params(monkeypatch):
    fully_calls: list[nn.Module] = []
    sub_calls: list[nn.Module] = []

    def fake_fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None):
        fully_calls.append(mod)

    def fake__fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None, **_kwargs):
        sub_calls.append(mod)

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard", fake_fully_shard, raising=True
    )
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils._fully_shard", fake__fully_shard, raising=True
    )

    model = nn.Identity()
    fully_shard_by_dtype(model, mesh=object(), mp_policy=object(), offload_policy=object())
    assert fully_calls == []
    assert sub_calls == []


def test_fully_shard_by_dtype_single_dtype(monkeypatch):
    fully_calls: list[tuple[nn.Module, MixedPrecisionPolicy, bool | None]] = []
    sub_calls: list[tuple[nn.Module, MixedPrecisionPolicy]] = []

    def fake_fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None):
        fully_calls.append((mod, mp_policy, reshard_after_forward))

    def fake__fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None, **_kwargs):
        sub_calls.append((mod, mp_policy))

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard", fake_fully_shard, raising=True
    )
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils._fully_shard", fake__fully_shard, raising=True
    )

    # All parameters are float32 storage, but the policy requests bf16 compute
    # (fp32 master weights). Compute dtype is decoupled from storage: the bulk
    # computes in mp_policy.param_dtype (bf16), NOT the fp32 storage dtype.
    model = ToyModel(a_dtype=torch.float32, b_dtype_l1=torch.float32, b_dtype_l2=torch.float32)
    mp_policy = _make_mp_policy()
    fully_shard_by_dtype(
        model,
        mesh=object(),
        mp_policy=mp_policy,
        offload_policy=object(),
        reshard_after_forward=False,
    )

    assert [mod for mod, _policy, _reshard in fully_calls] == [model]  # whole module sharded once
    assert fully_calls[0][1] is not mp_policy
    assert fully_calls[0][1].param_dtype == torch.bfloat16
    assert fully_calls[0][1].reduce_dtype == mp_policy.reduce_dtype
    assert fully_calls[0][1].output_dtype == mp_policy.output_dtype
    assert fully_calls[0][2] is False
    assert mp_policy.param_dtype == torch.bfloat16
    assert sub_calls == []  # no fp32-compute carve-outs declared


def test_fully_shard_by_dtype_omits_none_reshard_kwarg(monkeypatch):
    calls: list[tuple[nn.Module, dict]] = []

    def fake_fully_shard(mod, **kwargs):
        calls.append((mod, kwargs))

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard",
        fake_fully_shard,
        raising=True,
    )

    # Single-dtype branch.
    uniform = ToyModel(
        a_dtype=torch.bfloat16,
        b_dtype_l1=torch.bfloat16,
        b_dtype_l2=torch.bfloat16,
    )
    fully_shard_by_dtype(
        uniform,
        mesh=object(),
        mp_policy=_make_mp_policy(),
        offload_policy=object(),
        reshard_after_forward=None,
    )
    assert len(calls) == 1
    assert calls[0][0] is uniform
    assert "reshard_after_forward" not in calls[0][1]

    # Two-dtype branch: both the minority subtree and parent call must omit
    # the kwarg. Older supported PyTorch releases and some vendor builds
    # reject an explicit ``None``.
    calls.clear()
    mixed = ToyModel(
        a_dtype=torch.float32,
        b_dtype_l1=torch.float16,
        b_dtype_l2=torch.float16,
    )
    _tag_hf_compute_dtype(mixed)
    fully_shard_by_dtype(
        mixed,
        mesh=object(),
        mp_policy=_make_mp_policy(),
        offload_policy=object(),
        reshard_after_forward=None,
    )
    assert {mod for mod, _ in calls} == {mixed.a, mixed}
    assert all("reshard_after_forward" not in kwargs for _, kwargs in calls)


def test_fully_shard_by_dtype_storage_equals_compute_keeps_storage_dtype(monkeypatch):
    """Uniform storage that matches the requested compute dtype shards as before."""
    fully_calls: list[tuple[nn.Module, MixedPrecisionPolicy]] = []

    def fake_fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None):
        fully_calls.append((mod, mp_policy))

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard", fake_fully_shard, raising=True
    )

    # bf16 storage and bf16 compute -> param_dtype stays bf16 (no decoupling needed).
    model = ToyModel(a_dtype=torch.bfloat16, b_dtype_l1=torch.bfloat16, b_dtype_l2=torch.bfloat16)
    mp_policy = _make_mp_policy()
    fully_shard_by_dtype(model, mesh=object(), mp_policy=mp_policy, offload_policy=object())

    assert [mod for mod, _ in fully_calls] == [model]
    assert fully_calls[0][1].param_dtype == torch.bfloat16


def test_fully_shard_by_dtype_frozen_bf16_base_joins_fp32_trainable_adapter(monkeypatch):
    fully_calls: list[tuple[nn.Module, MixedPrecisionPolicy]] = []

    def fake_fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None):
        fully_calls.append((mod, mp_policy))

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard", fake_fully_shard, raising=True
    )

    experts = nn.Module()
    experts.base = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16), requires_grad=False)
    experts.lora = nn.Parameter(torch.zeros(4, dtype=torch.float32), requires_grad=True)
    policy = _make_mp_policy()

    fully_shard_by_dtype(experts, mesh=object(), mp_policy=policy, offload_policy=object())

    assert [module for module, _ in fully_calls] == [experts]
    assert fully_calls[0][1].param_dtype == torch.bfloat16


def test_fully_shard_by_dtype_keeps_distinct_trainable_storage_dtypes_split(monkeypatch):
    fully_calls: list[tuple[nn.Module, MixedPrecisionPolicy]] = []
    sub_calls: list[tuple[nn.Module, MixedPrecisionPolicy]] = []

    def fake_fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None):
        fully_calls.append((mod, mp_policy))

    def fake__fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None, **_kwargs):
        sub_calls.append((mod, mp_policy))

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard", fake_fully_shard, raising=True
    )
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils._fully_shard", fake__fully_shard, raising=True
    )

    model = nn.Module()
    model.base = nn.Linear(4, 4, bias=False).to(torch.bfloat16)
    model.base.requires_grad_(False)
    model.lora_fp32 = nn.Linear(4, 4, bias=False).to(torch.float32)
    model.lora_bf16 = nn.Linear(4, 4, bias=False).to(torch.bfloat16)

    fully_shard_by_dtype(model, mesh=object(), mp_policy=_make_mp_policy(), offload_policy=object())

    assert [module for module, _ in sub_calls] == [model.lora_fp32]
    assert fully_calls[0][0] == model
    assert fully_calls[0][1].param_dtype == torch.bfloat16


def test_fully_shard_by_dtype_genuine_fp32_compute_unchanged(monkeypatch):
    """Uniform fp32 storage with an fp32-compute policy keeps fp32 compute."""
    fully_calls: list[tuple[nn.Module, MixedPrecisionPolicy]] = []

    def fake_fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None):
        fully_calls.append((mod, mp_policy))

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard", fake_fully_shard, raising=True
    )

    model = ToyModel(a_dtype=torch.float32, b_dtype_l1=torch.float32, b_dtype_l2=torch.float32)
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32, output_dtype=torch.float32)
    fully_shard_by_dtype(model, mesh=object(), mp_policy=mp_policy, offload_policy=object())

    assert [mod for mod, _ in fully_calls] == [model]
    assert fully_calls[0][1].param_dtype == torch.float32


def test_make_compute_dtype_fn_precedence():
    """Resolver precedence: pinned fp32 > HF-recorded > mp_policy.param_dtype."""

    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(2, dtype=torch.float32))

    class Mixer(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = nn.Linear(4, 4, bias=False).to(torch.float32)  # master-weight fp32 storage
            self.recorded_fp32 = nn.Linear(4, 4, bias=False).to(torch.float32)
            self.recorded_bf16 = nn.Linear(4, 4, bias=False).to(torch.float32)
            self._fp32_params = Holder()

    mixer = Mixer()
    # Simulate HF load: in_proj had bf16 in the checkpoint, the others fp32/bf16.
    mixer.in_proj.weight._hf_compute_dtype = torch.bfloat16
    mixer.recorded_fp32.weight._hf_compute_dtype = torch.float32
    mixer.recorded_bf16.weight._hf_compute_dtype = torch.bfloat16

    fn = _make_compute_dtype_fn(mixer, _make_mp_policy(), ("_fp32_params",))

    # Pinned wins even though storage is fp32 and nothing was recorded.
    assert fn(mixer._fp32_params.weight) == torch.float32
    # HF-recorded bf16 beats the fp32 master storage.
    assert fn(mixer.in_proj.weight) == torch.bfloat16
    assert fn(mixer.recorded_bf16.weight) == torch.bfloat16
    # HF-recorded fp32 is honored.
    assert fn(mixer.recorded_fp32.weight) == torch.float32


def test_make_compute_dtype_fn_fallback_to_policy_then_storage():
    model = ToyModel(a_dtype=torch.float32, b_dtype_l1=torch.float32, b_dtype_l2=torch.float32)

    # No record, no pin, bf16 policy -> fall back to policy (bf16) despite fp32 storage.
    fn = _make_compute_dtype_fn(model, _make_mp_policy(), ())
    assert fn(model.a.weight) == torch.bfloat16

    # No policy -> fall back to storage dtype.
    fn_no_policy = _make_compute_dtype_fn(model, None, ())
    assert fn_no_policy(model.a.weight) == torch.float32


def test_fully_shard_by_dtype_fp32_master_pins_compute(monkeypatch):
    """fp32 master weights (uniform fp32 storage): pinned param keeps fp32, bulk gets bf16."""
    fully_calls: list[tuple[nn.Module, MixedPrecisionPolicy, bool | None]] = []
    sub_calls: list[tuple[nn.Module, MixedPrecisionPolicy, bool | None]] = []

    def fake_fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None):
        fully_calls.append((mod, mp_policy, reshard_after_forward))

    def fake__fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None, **_kwargs):
        sub_calls.append((mod, mp_policy, reshard_after_forward))

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard", fake_fully_shard, raising=True
    )
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils._fully_shard", fake__fully_shard, raising=True
    )

    class Fp32Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(2, dtype=torch.float32))

    class Mixer(nn.Module):
        def __init__(self):
            super().__init__()
            # Two bulk linears so the bf16-compute group is the strict majority.
            self.in_proj = nn.Linear(4, 4, bias=False).to(torch.float32)
            self.out_proj = nn.Linear(4, 4, bias=False).to(torch.float32)
            self._fp32_params = Fp32Holder()

    mixer = Mixer()
    fully_shard_by_dtype(
        mixer,
        mesh=object(),
        mp_policy=_make_mp_policy(),
        offload_policy=object(),
        fp32_compute_module_names=("_fp32_params",),
        reshard_after_forward=True,
    )

    # Minority fp32 holder sharded on its own; the bf16 bulk is the parent unit.
    assert [mod for mod, _policy, _reshard in sub_calls] == [mixer._fp32_params]
    assert sub_calls[0][1].param_dtype == torch.float32
    assert sub_calls[0][2] is True
    assert [mod for mod, _policy, _reshard in fully_calls] == [mixer]
    assert fully_calls[0][1].param_dtype == torch.bfloat16
    assert fully_calls[0][2] is True


def test_fully_shard_by_dtype_fp32_master_hf_recorded_compute(monkeypatch):
    """fp32 master weights with HF-recorded dtypes: recorded-fp32 param stays fp32, no pin needed."""
    fully_calls: list[tuple[nn.Module, MixedPrecisionPolicy, bool | None]] = []
    sub_calls: list[tuple[nn.Module, MixedPrecisionPolicy, bool | None]] = []

    def fake_fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None):
        fully_calls.append((mod, mp_policy, reshard_after_forward))

    def fake__fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None, **_kwargs):
        sub_calls.append((mod, mp_policy, reshard_after_forward))

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard", fake_fully_shard, raising=True
    )
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils._fully_shard", fake__fully_shard, raising=True
    )

    # Uniform fp32 storage (master weights), but the checkpoint recorded 'a' as fp32
    # and the rest as bf16 -> 'a' computes fp32 automatically, bulk computes bf16.
    model = ToyModel(a_dtype=torch.float32, b_dtype_l1=torch.float32, b_dtype_l2=torch.float32)
    model.a.weight._hf_compute_dtype = torch.float32
    model.b.l1.weight._hf_compute_dtype = torch.bfloat16
    model.b.l2.weight._hf_compute_dtype = torch.bfloat16

    fully_shard_by_dtype(
        model,
        mesh=object(),
        mp_policy=_make_mp_policy(),
        offload_policy=object(),
        reshard_after_forward=True,
    )

    assert [mod for mod, _policy, _reshard in sub_calls] == [model.a]
    assert sub_calls[0][1].param_dtype == torch.float32
    assert [mod for mod, _policy, _reshard in fully_calls] == [model]
    assert fully_calls[0][1].param_dtype == torch.bfloat16
    assert sub_calls[0][2] is True
    assert fully_calls[0][2] is True


def test_fully_shard_by_dtype_two_dtypes(monkeypatch):
    fully_calls: list[tuple[nn.Module, MixedPrecisionPolicy]] = []
    sub_calls: list[tuple[nn.Module, MixedPrecisionPolicy]] = []

    def fake_fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None):
        fully_calls.append((mod, mp_policy))

    def fake__fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None, **_kwargs):
        sub_calls.append((mod, mp_policy))

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard", fake_fully_shard, raising=True
    )
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils._fully_shard", fake__fully_shard, raising=True
    )

    # Make float32 the least common (1 param) vs float16 (2 params)
    model = ToyModel(a_dtype=torch.float32, b_dtype_l1=torch.float16, b_dtype_l2=torch.float16)
    _tag_hf_compute_dtype(model)  # compute dtype mirrors storage (as for a loaded checkpoint)
    fully_shard_by_dtype(model, mesh=object(), mp_policy=_make_mp_policy(), offload_policy=object())

    # Expect subtree sharding for the least common dtype subtree(s) and full sharding once
    assert [mod for mod, _ in fully_calls] == [model]
    assert fully_calls[0][1].param_dtype == torch.float16
    # The least common dtype is float32 ('a'), so only 'a' subtree should be sharded individually
    assert [mod for mod, _ in sub_calls] == [model.a]
    assert sub_calls[0][1].param_dtype == torch.float32


def test_fully_shard_by_dtype_equal_counts_keep_policy_dtype_with_parent(monkeypatch):
    fully_calls: list[tuple[nn.Module, MixedPrecisionPolicy]] = []
    sub_calls: list[tuple[nn.Module, MixedPrecisionPolicy]] = []
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard",
        lambda mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None: fully_calls.append(
            (mod, mp_policy)
        ),
        raising=True,
    )
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils._fully_shard",
        lambda mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None, **_kwargs: sub_calls.append(
            (mod, mp_policy)
        ),
        raising=True,
    )
    # One weight in the policy dtype, listed first, and one fp32 parameter.
    model = nn.ModuleDict(
        {"bulk": nn.Linear(4, 4, bias=False).to(torch.bfloat16), "state": nn.Linear(4, 4, bias=False).to(torch.float32)}
    )
    _tag_hf_compute_dtype(model)
    fully_shard_by_dtype(model, mesh=object(), mp_policy=_make_mp_policy(), offload_policy=object())

    assert [mod for mod, _ in sub_calls] == [model["state"]]
    assert sub_calls[0][1].param_dtype == torch.float32
    assert [mod for mod, _ in fully_calls] == [model]
    assert fully_calls[0][1].param_dtype == torch.bfloat16


def test_fully_shard_by_dtype_internal_child_preserves_natural_output_dtype(monkeypatch):
    fully_calls: list[tuple[nn.Module, MixedPrecisionPolicy]] = []
    sub_calls: list[tuple[nn.Module, MixedPrecisionPolicy]] = []

    def fake_fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None):
        fully_calls.append((mod, mp_policy))

    def fake__fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None, **_kwargs):
        sub_calls.append((mod, mp_policy))

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard", fake_fully_shard, raising=True
    )
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils._fully_shard", fake__fully_shard, raising=True
    )

    # The minority FP32-compute module becomes an internal child unit while the
    # BF16 majority remains owned by the enclosing FSDP boundary.
    model = ToyModel(a_dtype=torch.float32, b_dtype_l1=torch.bfloat16, b_dtype_l2=torch.bfloat16)
    _tag_hf_compute_dtype(model)
    mp_policy = _make_mp_policy()
    fully_shard_by_dtype(model, mesh=object(), mp_policy=mp_policy, offload_policy=object())

    assert [mod for mod, _ in sub_calls] == [model.a]
    assert sub_calls[0][1].param_dtype == torch.float32
    assert sub_calls[0][1].reduce_dtype == torch.float32
    assert sub_calls[0][1].output_dtype is None
    assert sub_calls[0][1].cast_forward_inputs is False
    assert [mod for mod, _ in fully_calls] == [model]
    assert fully_calls[0][1].param_dtype == torch.bfloat16
    assert fully_calls[0][1].output_dtype == torch.float32
    assert mp_policy.output_dtype == torch.float32


@pytest.mark.parametrize(
    ("use_policy", "output_dtype"),
    [(False, None), (True, None), (True, torch.bfloat16), (True, torch.float32)],
)
@pytest.mark.parametrize("mixed_parent", [False, True], ids=["uniform", "mixed"])
def test_fully_shard_by_dtype_fp32_parent_preserves_caller_output_dtype(
    monkeypatch: pytest.MonkeyPatch, use_policy: bool, output_dtype: torch.dtype | None, mixed_parent: bool
) -> None:
    """FP32 compute must preserve the parent output contract regardless of grouping."""
    calls: list[tuple[nn.Module, MixedPrecisionPolicy | None]] = []

    def fake_fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None):
        calls.append((mod, mp_policy))

    monkeypatch.setattr("nemo_automodel.components.distributed.parallelizer_utils.fully_shard", fake_fully_shard)
    model = ToyModel(
        a_dtype=torch.bfloat16 if mixed_parent else torch.float32,
        b_dtype_l1=torch.float32,
        b_dtype_l2=torch.float32,
    )
    _tag_hf_compute_dtype(model)
    policy = (
        MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            output_dtype=output_dtype,
            cast_forward_inputs=True,
        )
        if use_policy
        else None
    )
    fully_shard_by_dtype(model, mesh=object(), mp_policy=policy, offload_policy=object())

    assert [module for module, _ in calls] == ([model.a, model] if mixed_parent else [model])
    parent_policy = calls[-1][1]
    if policy is None:
        assert all(call_policy is None for _, call_policy in calls)
        return
    if mixed_parent:
        child_policy = calls[0][1]
        assert child_policy.param_dtype == child_policy.reduce_dtype == torch.bfloat16
        assert child_policy.output_dtype is None
        assert child_policy.cast_forward_inputs is True
    assert parent_policy.param_dtype == parent_policy.reduce_dtype == torch.float32
    assert parent_policy.output_dtype == output_dtype
    assert parent_policy.cast_forward_inputs is False
    assert parent_policy is not policy
    assert policy.param_dtype == policy.reduce_dtype == torch.bfloat16
    assert policy.output_dtype == output_dtype
    assert policy.cast_forward_inputs is True


def test_fully_shard_by_dtype_excludes_ep_params(monkeypatch):
    """Ignored EP experts do not affect grouping and remain excluded from the block unit."""

    class Router(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.register_buffer("e_score_correction_bias", torch.zeros(4, dtype=torch.float32))

    class MoEBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.bulk_1 = nn.Linear(4, 4, bias=False).to(torch.bfloat16)
            self.bulk_2 = nn.Linear(4, 4, bias=False).to(torch.bfloat16)
            self.gate = Router()
            self.experts = nn.Linear(4, 4, bias=False).to(torch.bfloat16)

    block = MoEBlock()
    expert_params = set(block.experts.parameters())
    calls: list[tuple[nn.Module, dict]] = []

    def custom_fully_shard(module, **kwargs):
        calls.append((module, kwargs))

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard",
        custom_fully_shard,
    )
    fully_shard_by_dtype(
        block,
        mesh=object(),
        mp_policy=_make_mp_policy(),
        offload_policy=object(),
        fp32_compute_module_names=("gate.weight", "gate.e_score_correction_bias"),
        reshard_after_forward=False,
        ignored_params=expert_params,
    )

    assert [module for module, _ in calls] == [block.gate, block]
    assert calls[0][1]["mp_policy"].param_dtype == torch.float32
    assert "ignored_params" not in calls[0][1]
    assert calls[1][1]["mp_policy"].param_dtype == torch.bfloat16
    assert calls[1][1]["ignored_params"] == expert_params
    assert all(module is not block.experts for module, _ in calls)


def test_fully_shard_by_dtype_fp32_holder_preserves_natural_output_dtype(monkeypatch):
    """Internal fp32 holders keep fp32 compute without forcing their output dtype."""

    class Fp32Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4, dtype=torch.float32))

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return value.float() * self.weight

    class HybridBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_projection = nn.Linear(4, 4, bias=False).to(torch.bfloat16)
            self.output_projection = nn.Linear(4, 4, bias=False).to(torch.bfloat16)
            self._fp32_params = Fp32Holder()

    block = HybridBlock()
    calls: list[tuple[nn.Module, dict]] = []
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard",
        lambda module, **kwargs: calls.append((module, kwargs)),
    )

    fully_shard_by_dtype(
        block,
        mesh=object(),
        mp_policy=MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            output_dtype=torch.bfloat16,
            cast_forward_inputs=True,
        ),
        offload_policy=object(),
        fp32_compute_module_names=("_fp32_params",),
    )

    holder_policy = next(kwargs["mp_policy"] for module, kwargs in calls if module is block._fp32_params)
    assert holder_policy.param_dtype == torch.float32
    assert holder_policy.reduce_dtype == torch.float32
    assert holder_policy.output_dtype is None
    assert holder_policy.cast_forward_inputs is False


def test_fully_shard_by_dtype_ignored_params_do_not_change_uniform_storage_fallback(monkeypatch):
    """An ignored expert dtype must not make uniform managed master weights look mixed."""

    class BlockWithIgnoredExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.managed = nn.Linear(4, 4, bias=False).to(torch.float32)
            self.experts = nn.Linear(4, 4, bias=False).to(torch.bfloat16)

    block = BlockWithIgnoredExperts()
    expert_params = set(block.experts.parameters())
    calls: list[tuple[nn.Module, dict]] = []
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard",
        lambda module, **kwargs: calls.append((module, kwargs)),
    )

    fully_shard_by_dtype(
        block,
        mesh=object(),
        mp_policy=_make_mp_policy(),
        offload_policy=object(),
        ignored_params=expert_params,
    )

    assert [module for module, _ in calls] == [block]
    assert calls[0][1]["mp_policy"].param_dtype == torch.bfloat16
    assert calls[0][1]["ignored_params"] == expert_params


def test_fully_shard_by_dtype_rejects_unisolatable_mixed_parameter_owner():
    """A direct fp32 parameter sharing an owner with bf16 siblings fails early."""

    class MixedRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.bias = nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))

    router = MixedRouter()

    with pytest.raises(ValueError, match="could not isolate parameters with a distinct dtype"):
        fully_shard_by_dtype(
            router,
            mesh=object(),
            mp_policy=_make_mp_policy(),
            offload_policy=object(),
            fp32_compute_module_names=("weight",),
        )


def test_fully_shard_by_dtype_three_dtypes(monkeypatch):
    fully_calls: list[tuple[nn.Module, MixedPrecisionPolicy]] = []
    sub_calls: list[tuple[nn.Module, MixedPrecisionPolicy]] = []

    def fake_fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None):
        fully_calls.append((mod, mp_policy))

    def fake__fully_shard(mod, *, mesh, mp_policy, offload_policy, reshard_after_forward=None, **_kwargs):
        sub_calls.append((mod, mp_policy))

    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils.fully_shard", fake_fully_shard, raising=True
    )
    monkeypatch.setattr(
        "nemo_automodel.components.distributed.parallelizer_utils._fully_shard", fake__fully_shard, raising=True
    )

    # Distinct dtypes across three subtrees: a=float32, b=float16, c=bfloat16
    model = ToyModel(
        a_dtype=torch.float32,
        b_dtype_l1=torch.float16,
        b_dtype_l2=torch.float16,
        c_dtype=torch.bfloat16,
    )
    _tag_hf_compute_dtype(model)  # compute dtype mirrors storage (as for a loaded checkpoint)
    fully_shard_by_dtype(model, mesh=object(), mp_policy=_make_mp_policy(), offload_policy=object())

    # For >2 dtypes: only subtree sharding, no whole-module sharding
    assert fully_calls == []
    # Expect all three subtrees to be individually sharded
    # Note: the 'b' subtree should be sharded as a whole since it is uniform float16
    assert {mod for mod, _ in sub_calls} == {model.a, model.b, model.c}
    assert {mod: policy.param_dtype for mod, policy in sub_calls} == {
        model.a: torch.float32,
        model.b: torch.float16,
        model.c: torch.bfloat16,
    }


def test_compute_dtype_pins_logical_names_through_activation_checkpointing():
    """Checkpoint wrappers preserve strict FP32 parameter and buffer matching."""
    attention = nn.Module()
    attention.sinks_param = nn.Linear(4, 4, bias=False)
    attention.sinks_param.register_buffer("scale", torch.ones(4))
    attention.proj = nn.Linear(4, 4, bias=False)
    model = nn.Module()
    model.attn = checkpoint_wrapper(attention)

    compute_dtype_of = _make_compute_dtype_fn(model, _make_mp_policy(), ("attn.sinks_param",))

    assert compute_dtype_of(attention.sinks_param.weight) == torch.float32
    assert compute_dtype_of(attention.sinks_param.scale) == torch.float32
    assert compute_dtype_of(attention.proj.weight) == torch.bfloat16


class _RecordingFSDPUnit(nn.Module):
    """FSDP-unit double that records the prefetch setters."""

    def __init__(self) -> None:
        super().__init__()
        self.set_modules_to_forward_prefetch = MagicMock()
        self.set_modules_to_backward_prefetch = MagicMock()


def _prefetch_units(monkeypatch: pytest.MonkeyPatch, count: int) -> list[_RecordingFSDPUnit]:
    monkeypatch.setattr(parallelizer_utils, "FSDPModule", _RecordingFSDPUnit)
    return [_RecordingFSDPUnit() for _ in range(count)]


def test_configure_fsdp_prefetch_installs_ordered_targets(monkeypatch):
    a, b, c, d = _prefetch_units(monkeypatch, 4)

    configure_fsdp_prefetch([a, b, c, d], forward_depth=2, backward_depth=2)

    a.set_modules_to_forward_prefetch.assert_called_once_with([b, c])
    b.set_modules_to_forward_prefetch.assert_called_once_with([c, d])
    c.set_modules_to_forward_prefetch.assert_called_once_with([d])
    d.set_modules_to_forward_prefetch.assert_not_called()
    a.set_modules_to_backward_prefetch.assert_not_called()
    b.set_modules_to_backward_prefetch.assert_called_once_with([a])
    c.set_modules_to_backward_prefetch.assert_called_once_with([b, a])
    d.set_modules_to_backward_prefetch.assert_called_once_with([c, b])


def test_configure_fsdp_prefetch_forward_only(monkeypatch):
    a, b, c = _prefetch_units(monkeypatch, 3)

    configure_fsdp_prefetch([a, b, c], forward_depth=2, backward_depth=0)

    a.set_modules_to_forward_prefetch.assert_called_once_with([b, c])
    b.set_modules_to_forward_prefetch.assert_called_once_with([c])
    c.set_modules_to_forward_prefetch.assert_not_called()
    for unit in (a, b, c):
        unit.set_modules_to_backward_prefetch.assert_not_called()


def test_configure_fsdp_prefetch_backward_only_with_depth_beyond_count(monkeypatch):
    a, b, c = _prefetch_units(monkeypatch, 3)

    configure_fsdp_prefetch([a, b, c], forward_depth=0, backward_depth=3)

    a.set_modules_to_backward_prefetch.assert_not_called()
    b.set_modules_to_backward_prefetch.assert_called_once_with([a])
    c.set_modules_to_backward_prefetch.assert_called_once_with([b, a])
    for unit in (a, b, c):
        unit.set_modules_to_forward_prefetch.assert_not_called()


def test_configure_fsdp_prefetch_forward_depth_beyond_count(monkeypatch):
    a, b = _prefetch_units(monkeypatch, 2)

    configure_fsdp_prefetch([a, b], forward_depth=5, backward_depth=0)

    a.set_modules_to_forward_prefetch.assert_called_once_with([b])
    b.set_modules_to_forward_prefetch.assert_not_called()


def test_configure_fsdp_prefetch_zero_depths_keep_native_scheduling(monkeypatch):
    units = _prefetch_units(monkeypatch, 3)

    configure_fsdp_prefetch(units, forward_depth=0, backward_depth=0)

    for unit in units:
        unit.set_modules_to_forward_prefetch.assert_not_called()
        unit.set_modules_to_backward_prefetch.assert_not_called()


@pytest.mark.parametrize("count", [0, 1])
def test_configure_fsdp_prefetch_empty_or_single_unit_sets_nothing(monkeypatch, count):
    units = _prefetch_units(monkeypatch, count)

    configure_fsdp_prefetch(units, forward_depth=2, backward_depth=2)

    for unit in units:
        unit.set_modules_to_forward_prefetch.assert_not_called()
        unit.set_modules_to_backward_prefetch.assert_not_called()


def test_configure_fsdp_prefetch_skips_non_fsdp_modules(monkeypatch):
    a, b, c = _prefetch_units(monkeypatch, 3)
    plain = nn.Linear(2, 2)

    configure_fsdp_prefetch([a, plain, b, c], forward_depth=1, backward_depth=1)

    a.set_modules_to_forward_prefetch.assert_called_once_with([b])
    b.set_modules_to_forward_prefetch.assert_called_once_with([c])
    c.set_modules_to_forward_prefetch.assert_not_called()
    a.set_modules_to_backward_prefetch.assert_not_called()
    b.set_modules_to_backward_prefetch.assert_called_once_with([a])
    c.set_modules_to_backward_prefetch.assert_called_once_with([b])


@pytest.mark.parametrize("forward_depth, backward_depth", [(-1, 0), (0, -1)])
def test_configure_fsdp_prefetch_rejects_negative_depth(monkeypatch, forward_depth, backward_depth):
    units = _prefetch_units(monkeypatch, 3)

    with pytest.raises(ValueError, match="nonnegative"):
        configure_fsdp_prefetch(units, forward_depth=forward_depth, backward_depth=backward_depth)

    for unit in units:
        unit.set_modules_to_forward_prefetch.assert_not_called()
        unit.set_modules_to_backward_prefetch.assert_not_called()


@pytest.mark.parametrize("forward_depth, backward_depth", [(1.5, 0), (1, "2"), (True, 1)])
def test_configure_fsdp_prefetch_rejects_non_integer_depth(monkeypatch, forward_depth, backward_depth):
    units = _prefetch_units(monkeypatch, 3)
    with pytest.raises(TypeError, match="integers"):
        configure_fsdp_prefetch(units, forward_depth=forward_depth, backward_depth=backward_depth)
    for unit in units:
        unit.set_modules_to_forward_prefetch.assert_not_called()
        unit.set_modules_to_backward_prefetch.assert_not_called()
