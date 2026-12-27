# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

"""Unit tests for the MagiAttention integration helpers.

The mask-spec builders and the MagiState/setup_magi wiring are pure Python and
need neither a GPU nor the optional ``magi_attention`` package, so they run on a
CPU CI runner. CUDA kernel parity lives in ``tests/functional_tests/kernel_parity``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import get_type_hints

import pytest
import torch
import torch.nn as nn

import nemo_automodel.components.distributed.context_parallel.magi as mu
from nemo_automodel.components.distributed.context_parallel.magi import AttnMaskSpec, MagiState, setup_magi
from nemo_automodel.components.distributed.context_parallel.sharder import ContextParallelSharder


class _FakeCfg:
    """Minimal stand-in for the recipe ConfigNode (dotted ``.get``)."""

    def __init__(self, values: dict):
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


class _FakeGroup:
    def __init__(self, size):
        self._size = size

    def size(self):
        return self._size


class _FakeMesh:
    """Stand-in for a DeviceMesh exposing ``mesh_dim_names`` and ``mesh["cp"]``."""

    def __init__(self, dim_names, group=None):
        self.mesh_dim_names = dim_names
        self._group = group

    def __getitem__(self, name):
        assert name == "cp"
        return SimpleNamespace(get_group=lambda: self._group, size=self._group.size)


class _FakeAttention(nn.Module):
    """Module whose class name contains 'Attention' (matched by the stampers)."""


class _LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _FakeAttention()
        self.config = SimpleNamespace(_attn_implementation="magi", num_attention_heads=2, head_dim=4)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        """Run the registered HF attention.

        Args:
            q: Query, key and value of shape [batch, heads, sequence, head_dim].

        Returns:
            Output of shape [batch, sequence, heads * head_dim].
        """
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        return ALL_ATTENTION_FUNCTIONS["magi"](self.self_attn, q, q, q, scaling=0.5)[0]


class _VLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = _LM()
        self.visual = nn.Linear(4, 4)  # vision tower: must NOT be stamped


# --------------------------------------------------------------------------- #
# AttnMaskSpec builders (pure Python)
# --------------------------------------------------------------------------- #
class TestAttnMaskSpec:
    def test_causal(self):
        spec = AttnMaskSpec.causal(10)
        assert spec.q_ranges == [[0, 10]]
        assert spec.k_ranges == [[0, 10]]
        assert spec.mask_types == ["causal"]
        assert spec.total_seqlen == 10

    def test_varlen_causal(self):
        spec = AttnMaskSpec.varlen([3, 5, 2], causal=True)
        assert spec.q_ranges == [[0, 3], [3, 8], [8, 10]]
        assert spec.k_ranges == [[0, 3], [3, 8], [8, 10]]
        assert spec.mask_types == ["causal", "causal", "causal"]
        assert spec.total_seqlen == 10

    def test_varlen_full(self):
        spec = AttnMaskSpec.varlen([4, 4], causal=False)
        assert spec.mask_types == ["full", "full"]

    def test_prefix_tree_shared_prefix(self):
        # flat layout [node0 | node1 | node2], samples S0={n0,n1}, S1={n0,n2}.
        node_lengths = [4, 2, 3]
        spec, sample_ranges = AttnMaskSpec.prefix_tree(node_lengths, [[0, 1], [0, 2]])
        # each node attends CAUSAL to itself and FULL to its ancestors; deduped.
        assert spec.q_ranges == [[0, 4], [4, 6], [4, 6], [6, 9], [6, 9]]
        assert spec.k_ranges == [[0, 4], [4, 6], [0, 4], [6, 9], [0, 4]]
        assert spec.mask_types == ["causal", "causal", "full", "causal", "full"]
        assert spec.total_seqlen == 9
        # the shared prefix (node0) self-rectangle appears exactly once.
        assert spec.q_ranges.count([0, 4]) == 1
        # per-sample reconstruction ranges (prefix + own leaf).
        assert sample_ranges == [[[0, 4], [4, 6]], [[0, 4], [6, 9]]]

    def test_fingerprint_distinguishes_masks(self):
        a = AttnMaskSpec.causal(8)
        b = AttnMaskSpec.varlen([4, 4])
        assert a.fingerprint() != b.fingerprint()
        assert a.fingerprint() == AttnMaskSpec.causal(8).fingerprint()


# --------------------------------------------------------------------------- #
# MagiState
# --------------------------------------------------------------------------- #
class TestMagiState:
    def test_defaults_disabled(self):
        st = MagiState()
        assert st.enabled is False
        assert st.custom is False
        assert st.cp_group is None
        assert st.cp_size == 1
        assert st.hf_dispatch is False

    @pytest.mark.parametrize(
        "enabled,custom,expected",
        [(True, False, True), (True, True, False), (False, False, False), (False, True, False)],
    )
    def test_hf_dispatch(self, enabled, custom, expected):
        assert MagiState(enabled=enabled, custom=custom).hf_dispatch is expected

    def test_prepare_llm_batch_hf_prefix_tree_rejects_cp_gt_one(self) -> None:
        st = MagiState(enabled=True, cp_group=_FakeGroup(2), cp_size=2)
        batch = {"input_ids": torch.zeros(1, 3, dtype=torch.long), "prefix_tree": ([1, 1, 1], [[0, 1], [0, 2]])}
        with pytest.raises(NotImplementedError, match="cp_size==1"):
            st.make_cp_batch(None, batch, model=_LM())

    def test_prepare_llm_batch_hf_prefix_tree_requires_matching_sequence(self) -> None:
        st = MagiState(enabled=True, cp_group=_FakeGroup(1))
        batch = {"input_ids": torch.zeros(1, 4, dtype=torch.long), "prefix_tree": ([1, 1, 1], [[0, 1], [0, 2]])}
        with pytest.raises(ValueError, match="input_ids"):
            st.make_cp_batch(None, batch, model=_LM())

    def test_prepare_llm_batch_custom_prefix_tree_ok(self):
        # Custom backend (cp=1, no THD packing) accepts the prefix-tree mask: it
        # activates the spec out-of-band and returns the batch with the key popped.
        st = MagiState(enabled=True, custom=True, cp_group=None, cp_size=1)
        batch = {"input_ids": torch.zeros(1, 4, dtype=torch.long), "prefix_tree": ([1, 1, 1], [[0, 1], [0, 2]])}
        try:
            _, out, local_indices = st.prepare_llm_batch(
                model=None, batch=batch, device_mesh=None, is_thd=False, pad_id=0, num_chunks=1
            )
            assert "prefix_tree" not in out
            # no dispatch ran on this path -> no local-token index map
            assert local_indices is None
            assert mu.get_active_attn_spec() is not None
        finally:
            mu.set_active_attn_spec(None)


# --------------------------------------------------------------------------- #
# setup_magi
# --------------------------------------------------------------------------- #
class TestSetupMagi:
    def test_disabled_when_not_configured(self):
        st = setup_magi(_FakeCfg({}), device_mesh=None)
        assert st.enabled is False and st.custom is False and st.cp_size == 1

    def test_raises_when_magi_unavailable(self, monkeypatch):
        monkeypatch.setattr(mu, "is_magi_available", lambda: False)
        with pytest.raises(RuntimeError, match="not importable"):
            setup_magi(_FakeCfg({"model.attn_implementation": "magi"}), device_mesh=object())

    def test_hf_backend_enabled(self, monkeypatch):
        calls = {"register": 0, "active": []}
        monkeypatch.setattr(mu, "is_magi_available", lambda: True)
        monkeypatch.setattr(mu, "register_magi_attention", lambda: calls.__setitem__("register", calls["register"] + 1))
        monkeypatch.setattr(mu, "get_cp_group", lambda mesh: _FakeGroup(1))
        monkeypatch.setattr(mu, "set_active_cp_group", lambda g: calls["active"].append(g))

        st = setup_magi(_FakeCfg({"model.attn_implementation": "magi"}), device_mesh=object())
        assert st.enabled and not st.custom and st.hf_dispatch
        assert st.cp_size == 1
        assert calls["register"] == 1
        assert calls["active"] == []  # HF path does not set the active cp_group

    def test_custom_backend_enabled_sets_active_group(self, monkeypatch):
        grp = _FakeGroup(2)
        active = []
        monkeypatch.setattr(mu, "is_magi_available", lambda: True)
        monkeypatch.setattr(mu, "register_magi_attention", lambda: None)
        monkeypatch.setattr(mu, "get_cp_group", lambda mesh: grp)
        monkeypatch.setattr(mu, "set_active_cp_group", lambda g: active.append(g))

        st = setup_magi(_FakeCfg({"model.backend.attn": "magi"}), device_mesh=object())
        assert st.enabled and st.custom and not st.hf_dispatch
        assert st.cp_size == 2
        assert active == [grp]  # custom path wires the active cp_group


# --------------------------------------------------------------------------- #
# CPU-coverable helpers (no GPU / no magi_attention package)
# --------------------------------------------------------------------------- #
class TestGetCpGroup:
    def test_none_mesh(self):
        assert mu.get_cp_group(None) is None

    def test_mesh_without_cp_dim(self):
        assert mu.get_cp_group(_FakeMesh(("dp", "tp"))) is None

    def test_mesh_with_cp_dim(self):
        grp = _FakeGroup(1)
        assert mu.get_cp_group(_FakeMesh(("dp", "cp"), grp)) is grp


class TestGetHeadConfig:
    def test_plain_llm_config(self):
        cfg = SimpleNamespace(num_attention_heads=32, num_key_value_heads=8, head_dim=128)
        assert mu._get_head_config(SimpleNamespace(config=cfg)) == (32, 8, 128)

    def test_head_dim_derived_from_hidden_size(self):
        cfg = SimpleNamespace(num_attention_heads=16, hidden_size=2048, head_dim=None)
        # no num_key_value_heads -> falls back to num_attention_heads; head_dim = 2048/16.
        assert mu._get_head_config(SimpleNamespace(config=cfg)) == (16, 16, 128)

    def test_vlm_uses_text_config(self):
        text = SimpleNamespace(num_attention_heads=24, num_key_value_heads=4, head_dim=64)
        outer = SimpleNamespace(text_config=text)  # no top-level num_attention_heads
        assert mu._get_head_config(SimpleNamespace(config=outer)) == (24, 4, 64)


class TestStampCpGroup:
    def test_set_cp_group_on_all_attention(self):
        model = _VLM()
        sentinel = object()
        mu._set_cp_group_on_attention(model, sentinel)
        # every "*Attention" module is stamped, regardless of subtree.
        assert model.language_model.self_attn.cp_group is sentinel
        assert not hasattr(model.visual, "cp_group")

    def test_iter_language_model_attention_skips_vision(self):
        model = _VLM()
        mods = list(mu._iter_language_model_attention(model))
        assert mods == [model.language_model.self_attn]


class TestMagiPrepareVlm:
    """magi_prepare_vlm is pure Python (no magi import) for the cp_size==1 path."""

    def test_stamps_language_backbone_only(self):
        model = _VLM()
        batch = {"input_ids": torch.zeros(1, 8, dtype=torch.long)}
        out_batch, key = mu.magi_prepare_vlm(model, batch, cp_group=None)
        assert key is None
        assert out_batch is batch
        attn = model.language_model.self_attn
        assert attn.cp_group is None and attn._magi_self_key is True
        assert not hasattr(model.visual, "cp_group")

    def test_rejects_batch_dim_gt_1(self):
        model = _VLM()
        with pytest.raises(ValueError, match=r"\[1, S\]"):
            mu.magi_prepare_vlm(model, {"input_ids": torch.zeros(2, 8, dtype=torch.long)}, cp_group=None)

    def test_rejects_cp_gt_1(self):
        model = _VLM()
        with pytest.raises(NotImplementedError, match="cp_size==1"):
            mu.magi_prepare_vlm(model, {"input_ids": torch.zeros(1, 8, dtype=torch.long)}, cp_group=_FakeGroup(2))


class TestMagiStateVlmBatch:
    def test_prepare_vlm_batch_non_custom_stamps_backbone(self):
        model = _VLM()
        st = MagiState(enabled=True, custom=False, cp_group=None, cp_size=1)
        train_ctx, batch = st.prepare_vlm_batch(model, {"input_ids": torch.zeros(1, 4, dtype=torch.long)})
        from contextlib import nullcontext

        assert train_ctx is nullcontext
        assert model.language_model.self_attn._magi_self_key is True

    def test_prepare_vlm_batch_custom_is_noop(self):
        # custom VLMs use the factory attn_func (active cp_group); no stamping here.
        model = _VLM()
        st = MagiState(enabled=True, custom=True)
        _, batch = st.prepare_vlm_batch(model, {"input_ids": torch.zeros(1, 4, dtype=torch.long)})
        assert not hasattr(model.language_model.self_attn, "_magi_self_key")


class TestPackedCpDocSeqlens:
    """Regression for the packed-CP key spanning the padded THD layout.

    The custom-model CP packed path must build its dist key from
    ``cu_seqlens_padded`` (spans the flat input) not ``cu_seqlens`` (real tokens
    only); otherwise the dispatched shard length disagrees with get_position_ids
    and the model hits a RoPE q vs cos/sin length mismatch.
    """

    def test_prefers_cu_seqlens_padded(self):
        # padded layout sums to 1024 (matches input); real cu_seqlens sums to 944.
        batch = {
            "cu_seqlens": torch.tensor([0, 400, 944]),
            "cu_seqlens_padded": torch.tensor([0, 440, 1024]),
        }
        assert mu._packed_cp_doc_seqlens(batch, 1024) == [440, 584]

    def test_falls_back_to_cu_seqlens(self):
        batch = {"cu_seqlens": torch.tensor([0, 300, 1024])}
        assert mu._packed_cp_doc_seqlens(batch, 1024) == [300, 724]

    def test_drops_padding_sentinels(self):
        batch = {"cu_seqlens_padded": torch.tensor([0, 512, 1024, -1000, -1000])}
        assert mu._packed_cp_doc_seqlens(batch, 1024) == [512, 512]

    def test_raises_when_layout_mismatches_input(self):
        # cu_seqlens (944) would not span the 1024 flat input -> guard fires.
        batch = {"cu_seqlens": torch.tensor([0, 400, 944])}
        with pytest.raises(ValueError, match="!= flat input length 1024"):
            mu._packed_cp_doc_seqlens(batch, 1024)


class TestActiveStateAccessors:
    def test_attn_spec_roundtrip(self):
        spec = AttnMaskSpec.causal(4)
        mu.set_active_attn_spec(spec)
        try:
            assert mu.get_active_attn_spec() is spec
        finally:
            mu.set_active_attn_spec(None)
        assert mu.get_active_attn_spec() is None

    def test_cp_group_roundtrip(self):
        grp = object()
        mu.set_active_cp_group(grp)
        try:
            assert mu.get_active_cp_group() is grp
        finally:
            mu.set_active_cp_group(None)
        assert mu.get_active_cp_group() is None

    def test_is_magi_available_returns_bool(self):
        assert isinstance(mu.is_magi_available(), bool)


class TestAttnSpecOnModule:
    def test_stamp_type_hints(self) -> None:
        hints = get_type_hints(mu._set_attn_spec_on_attention)
        assert hints["model"] is nn.Module
        assert hints["spec"] == AttnMaskSpec | None

    def test_stamps_only_attention_modules(self) -> None:
        model = _VLM()
        model.visual = _FakeAttention()
        spec = AttnMaskSpec.causal(8)
        mu._set_attn_spec_on_attention(model, spec)
        assert model.language_model.self_attn._magi_attn_spec.spec is spec
        assert not hasattr(model.visual, "_magi_attn_spec")

    def test_none_clears_and_does_not_arm(self) -> None:
        model = _LM()
        mu._set_attn_spec_on_attention(model, None)
        assert model.self_attn._magi_attn_spec is None

    def test_guard_raises_when_armed_spec_not_consumed(self) -> None:
        model = _LM()
        mu._set_attn_spec_on_attention(model, AttnMaskSpec.causal(8))
        with pytest.raises(RuntimeError, match="no magi attention consumed it"):
            mu._set_attn_spec_on_attention(model, AttnMaskSpec.causal(8))

    @pytest.mark.parametrize("custom", [False, True])
    def test_bypassed_mask_fails_on_first_forward(self, custom: bool) -> None:
        model = nn.Identity()
        st = MagiState(enabled=True, custom=custom, cp_group=_FakeGroup(1))
        batch = {"input_ids": torch.arange(3)[None], "prefix_tree": ([1, 1, 1], [[0, 1], [0, 2]])}
        try:
            st.make_cp_batch(None, batch, model=model)
            with pytest.raises(RuntimeError, match="no magi attention consumed it"):
                model(batch["input_ids"])
        finally:
            mu.set_active_attn_spec(None)


class TestHFForwardKeySelection:
    """The registered "magi" HF forward picks its dist key from module state.

    magi_attention is stubbed so register_magi_attention() and the forward run on
    CPU; the key builders are spied to assert which branch is taken.
    """

    def _register_with_stub(self, monkeypatch):
        import sys
        import types

        api = types.ModuleType("magi_attention.api")
        picked = []
        api.calc_attn = lambda q, k, v, key, **kw: (picked.append(key) or q,)
        api.get_most_recent_key = lambda cp_group: "RECENT_KEY"
        api.magi_attn_varlen_key = lambda **kwargs: "RECENT_KEY"
        api.get_position_ids = lambda key: torch.arange(3)
        api.dispatch = lambda tensor, **kwargs: tensor
        utils = types.ModuleType("magi_attention.api.functools")
        utils.compute_pad_size = lambda *args, **kwargs: 0
        monkeypatch.setitem(sys.modules, "magi_attention.api.functools", utils)
        monkeypatch.setitem(sys.modules, "magi_attention", types.ModuleType("magi_attention"))
        monkeypatch.setitem(sys.modules, "magi_attention.api", api)
        monkeypatch.setattr(mu, "_MAGI_REGISTERED", False)
        monkeypatch.setattr(mu, "_FLEX_KEY_CACHE", {})
        monkeypatch.setattr(mu, "_MAGI_SELF_KEY_LEN", {})
        monkeypatch.setattr(mu, "build_flex_key", lambda spec, **kwargs: spec)
        monkeypatch.setattr(mu, "_build_self_key", lambda *args, **kwargs: "SELF_KEY")

        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface

        monkeypatch.setattr(AttentionInterface, "_global_mapping", AttentionInterface._global_mapping.copy())
        mu.register_magi_attention()
        return ALL_ATTENTION_FUNCTIONS["magi"], picked

    def test_module_spec_selects_flex_key_and_marks_consumed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, picked = self._register_with_stub(monkeypatch)
        group = _FakeGroup(1)
        mesh = _FakeMesh(("cp",), group)
        model = _LM()
        q = torch.randn(1, 2, 3, 4)
        positions = torch.tensor([[0, 1, 1]])
        inputs = {
            "input_ids": torch.arange(3)[None],
            "labels": torch.tensor([[-100, 2, -100]]),
            "position_ids": positions,
        }
        batch = dict(inputs, prefix_tree=([1, 1, 1], [[0, 1], [0, 2]]))
        sharder = ContextParallelSharder(model, mesh, batch)
        _, prepared = sharder.shard(batch)
        assert prepared.keys() == inputs.keys()
        for name, tensor in inputs.items():
            torch.testing.assert_close(prepared[name], tensor)
        assert sharder.shard_layout is None
        assert model.self_attn.cp_group is group
        assert model(q).shape == (1, 3, 8)
        assert picked == [AttnMaskSpec.prefix_tree([1, 1, 1], [[0, 1], [0, 2]])[0]]

        # Same length, new layout, then plain causal dispatch.
        other = dict(inputs, prefix_tree=([1, 2], [[0, 1]]))
        ContextParallelSharder(model, mesh, other).shard(other)
        model(q)
        assert picked[-1] == AttnMaskSpec.prefix_tree([1, 2], [[0, 1]])[0]
        _, plain = ContextParallelSharder(model, mesh, inputs).shard(inputs)
        torch.testing.assert_close(plain["position_ids"], torch.arange(3)[None])
        model(q)
        assert picked[-1] == "RECENT_KEY"

    def test_guard_is_model_local(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._register_with_stub(monkeypatch)
        model, other = _LM(), _LM()
        spec = AttnMaskSpec.causal(3)
        mu._set_attn_spec_on_attention(model, spec)
        mu._set_attn_spec_on_attention(other, spec)
        other.self_attn.cp_group = _FakeGroup(1)
        other(torch.randn(1, 2, 3, 4))
        mu._set_attn_spec_on_attention(other, None)
        with pytest.raises(RuntimeError, match="no magi attention consumed it"):
            mu._set_attn_spec_on_attention(model, None)

    def test_factory_cannot_consume_another_models_spec(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._register_with_stub(monkeypatch)
        monkeypatch.setattr(mu, "_ACTIVE_CP_GROUP", _FakeGroup(1))
        model = _LM()
        mu._set_attn_spec_on_attention(model, AttnMaskSpec.causal(3))
        q = torch.randn(3, 2, 4)
        mu.make_magi_attn_func()(q, q, q, cu_seqlens=torch.tensor([0, 1, 3]))
        with pytest.raises(RuntimeError, match="no magi attention consumed it"):
            mu._set_attn_spec_on_attention(model, None)

    def test_same_length_self_key_after_flex(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, picked = self._register_with_stub(monkeypatch)
        model = _LM()
        mu.magi_prepare_vlm(model, {"input_ids": torch.arange(3)[None]}, _FakeGroup(1))
        q = torch.randn(1, 2, 3, 4)
        spec = AttnMaskSpec.varlen([1, 2])
        for mask in (None, spec, None):
            mu._set_attn_spec_on_attention(model, mask)
            model(q)
        assert picked == ["SELF_KEY", spec, "SELF_KEY"]

    def test_stamped_spec_cannot_use_a_local_shard(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._register_with_stub(monkeypatch)
        model = _LM()
        model.self_attn.cp_group = _FakeGroup(2)
        mu._set_attn_spec_on_attention(model, AttnMaskSpec.causal(6))
        with pytest.raises(NotImplementedError, match="cp_size==1"):
            model(torch.randn(1, 2, 3, 4))
        mu._set_attn_spec_on_attention(model, None)
        model(torch.randn(1, 2, 3, 4))

    def test_no_spec_falls_back_to_dispatched_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fwd, picked = self._register_with_stub(monkeypatch)
        module = nn.Module()
        module.cp_group = _FakeGroup(2)
        q = torch.randn(1, 2, 3, 4)
        fwd(module, q, q, q, scaling=0.5)
        assert picked == ["RECENT_KEY"]
