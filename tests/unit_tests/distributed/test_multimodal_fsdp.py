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

"""Selection tests for the shared multimodal module taxonomy.

These use real ``nn.Module`` trees (not doubles) so they exercise the same
``named_modules`` path production takes.
"""

import torch
import torch.nn as nn

from nemo_automodel.components.distributed.multimodal_fsdp import (
    MULTIMODAL_MODULE_NAMES,
    MULTIMODAL_PROJECTOR_NAMES,
    MULTIMODAL_TOWER_NAMES,
    VisionBatch,
    _prepare_vision_batch,
    configure_vision_fsdp,
    is_empty_forward_bound_to_fsdp,
    is_multimodal_module_name,
    iter_multimodal_modules,
    merge_vision_features,
    module_is_fully_frozen,
    register_vision_tower,
    skip_vision,
    supports_empty_forward,
    vision_batches,
)


class _Leaf(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(2, 2)


def _selected(model):
    return {name for name, _ in iter_multimodal_modules(model)}


class TestTaxonomy:
    def test_tower_and_projector_groups_are_disjoint(self):
        assert not set(MULTIMODAL_TOWER_NAMES) & set(MULTIMODAL_PROJECTOR_NAMES)
        assert set(MULTIMODAL_MODULE_NAMES) == set(MULTIMODAL_TOWER_NAMES) | set(MULTIMODAL_PROJECTOR_NAMES)

    def test_embed_vision_and_embed_audio_are_both_projectors(self):
        """Gemma4 builds these as two instances of one Gemma4MultimodalEmbedder class.

        Listing only one gave the siblings different FSDP treatment under every
        policy: under ``replicate`` one was replicated and the other stayed
        sharded in the root.
        """
        assert "embed_vision" in MULTIMODAL_PROJECTOR_NAMES
        assert "embed_audio" in MULTIMODAL_PROJECTOR_NAMES

    def test_vit_model_is_a_tower(self):
        """Was present only in moe/parallelizer's private copy of the list (BAGEL)."""
        assert "vit_model" in MULTIMODAL_TOWER_NAMES
        assert is_multimodal_module_name("vit_model")


class TestIterMultimodalModules:
    def test_selects_all_four_gemma4_submodules(self):
        class Gemma4Like(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.vision_tower = _Leaf()
                self.model.audio_tower = _Leaf()
                self.model.embed_vision = _Leaf()
                self.model.embed_audio = _Leaf()
                self.model.language_model = _Leaf()

        assert _selected(Gemma4Like()) == {
            "model.vision_tower",
            "model.audio_tower",
            "model.embed_vision",
            "model.embed_audio",
        }

    def test_selects_vit_model(self):
        class BagelLike(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.vit_model = _Leaf()
                self.model.language_model = _Leaf()

        assert _selected(BagelLike()) == {"model.vit_model"}

    def test_selection_is_maximal(self):
        """A nested tower inside a selected tower must not be yielded separately."""

        class Nested(nn.Module):
            def __init__(self):
                super().__init__()
                self.vision_tower = nn.Module()
                self.vision_tower.vision_model = _Leaf()

        assert _selected(Nested()) == {"vision_tower"}

    def test_ignores_non_multimodal_modules(self):
        class TextOnly(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([_Leaf()])
                self.lm_head = nn.Linear(2, 2)

        assert _selected(TextOnly()) == set()


class TestModuleIsFullyFrozen:
    def test_requires_parameters(self):
        assert not module_is_fully_frozen(nn.Module())

    def test_true_when_no_parameter_requires_grad(self):
        leaf = _Leaf()
        leaf.requires_grad_(False)
        assert module_is_fully_frozen(leaf)

    def test_false_when_any_parameter_requires_grad(self):
        leaf = _Leaf()
        leaf.requires_grad_(False)
        leaf.proj.bias.requires_grad_(True)
        assert not module_is_fully_frozen(leaf)


class TestVisionTower:
    def test_registration_preserves_plain_tower_and_checkpoint(self):
        tower = _Leaf()
        params = dict(tower.named_parameters())
        keys = list(tower.state_dict())
        register_vision_tower(tower)
        assert type(tower) is _Leaf
        assert list(tower.state_dict()) == keys
        assert all(tower.get_parameter(n) is p for n, p in params.items())
        assert supports_empty_forward(tower) and not is_empty_forward_bound_to_fsdp(tower)
        assert not supports_empty_forward(_Leaf())
        assert _prepare_vision_batch(tower, None) == (False, False)

    def test_empty_call_belongs_to_the_copied_tower(self):
        import pickle
        from copy import deepcopy

        tower = _Leaf()
        register_vision_tower(tower)
        for clone in (deepcopy(tower), pickle.loads(pickle.dumps(tower))):  # noqa: S301 - local test fixture
            clone._vision_state.trainable = True
            assert clone.empty_vision_forward(torch.device("cpu"), torch.float32).requires_grad
        assert not tower.empty_vision_forward(torch.device("cpu"), torch.float32).requires_grad

    def test_last_active_microbatch_can_precede_text_tail(self):
        assert vision_batches([0, 1, 2, 1, 0, 0]) == [
            VisionBatch(False, True, False),
            VisionBatch(True, True, True),
            VisionBatch(False, False, False),
        ]

    def test_text_only_has_no_final_vision_backward(self):
        assert vision_batches([0, 0, 0, 0]) == [VisionBatch(False, False, False)] * 2

    def test_empty_forward_preserves_embeddings_and_backward(self):
        tower = _Leaf()
        register_vision_tower(tower)
        tower._vision_state.trainable = True
        embeddings = torch.randn(3, 8, requires_grad=True)
        result = skip_vision(tower, embeddings)
        assert result.data_ptr() == embeddings.data_ptr()
        upstream = torch.randn_like(result)
        result.backward(upstream)
        torch.testing.assert_close(embeddings.grad, upstream, rtol=0, atol=0)

    def test_frozen_prefetch_uses_decoder_exposed_by_non_module_proxy(self, monkeypatch):
        from copy import deepcopy
        from types import SimpleNamespace

        from nemo_automodel.components.distributed import multimodal_fsdp

        class Unit(_Leaf):
            def set_modules_to_backward_prefetch(self, modules):
                self.prefetch = modules

        def prefetch_modules(stage):
            text = stage.model.language_model
            return next(text.layers.children(), None), text.embed_tokens

        model = nn.Module()
        model.visual = Unit().requires_grad_(False)
        states = {model.visual: object()}
        monkeypatch.setattr(multimodal_fsdp.fully_shard, "state", states.get)
        register_vision_tower(model.visual, prefetch_modules=prefetch_modules)
        configure_vision_fsdp(model.visual)
        decoder = nn.Module()
        model.language_model = nn.Module()
        model.language_model.model = decoder
        model.model = SimpleNamespace(language_model=decoder)
        decoder.layers = nn.ModuleList([Unit()])
        decoder.embed_tokens = Unit()
        states.update({decoder.layers[0]: object(), decoder.embed_tokens: object()})

        assert multimodal_fsdp.configure_vision_schedule(model)
        assert decoder.layers[0].prefetch == [decoder.embed_tokens]

        # Resolve the local layer at setup, even after partitioning and EP wrapping.
        stage = deepcopy(model)
        local = stage.model.language_model
        local.layers = nn.ModuleDict({"4": Unit()})
        first = local.layers["4"]
        first.experts = Unit()
        states.update({first: object(), first.experts: object(), local.embed_tokens: object()})
        assert multimodal_fsdp.configure_vision_schedule(stage)
        assert first.experts.prefetch == [local.embed_tokens]

    def test_frozen_empty_forward_keeps_text_graph(self):
        tower = _Leaf().requires_grad_(False)
        register_vision_tower(tower)
        tower._vision_state.trainable = False
        embeddings = torch.randn(3, 8, requires_grad=True)
        hooks = []
        embeddings.register_hook(lambda _: hooks.append("embedding"))
        output = skip_vision(tower, embeddings)
        assert output.data_ptr() == embeddings.data_ptr()
        output.register_hook(lambda _: hooks.append("stage"))
        output.sum().backward()
        assert hooks == ["stage", "embedding"]
        torch.testing.assert_close(embeddings.grad, torch.ones_like(embeddings))


def test_last_media_backward_releases_weights_before_text_tail():
    """The next optimizer step must gather updated shards, even with a text tail."""
    tower = _Leaf()
    register_vision_tower(tower)
    tower._vision_state.trainable = True
    calls = []
    tower.set_requires_gradient_sync = lambda enabled, *, recurse: calls.append(("sync", enabled, recurse))
    tower.set_reshard_after_backward = lambda enabled, *, recurse: calls.append(("reshard", enabled, recurse))
    tower.set_reduce_scatter_unused_params = lambda enabled, *, recurse: None
    for plan in vision_batches([1, 0, 0, 1, 0, 0]):
        _prepare_vision_batch(tower, plan)
    assert calls == [("sync", True, False), ("reshard", True, False)]


class TestPipelineVision:
    def test_lagging_backward_with_text_tail(self, monkeypatch):
        from nemo_automodel.components.distributed import multimodal_fsdp

        reductions = []

        class RecordingFSDP(nn.Module):
            def set_reduce_scatter_unused_params(self, enabled, *, recurse):
                assert not recurse
                reductions.append(enabled)

        monkeypatch.setattr(multimodal_fsdp, "FSDPModule", RecordingFSDP)
        tower = RecordingFSDP()
        monkeypatch.setattr(multimodal_fsdp.fully_shard, "state", {tower: object()}.get)
        register_vision_tower(tower)
        configure_vision_fsdp(tower)
        reductions.clear()

        plans = vision_batches([0, 2, 1, 0, 0, 0], pipeline=True)
        assert [_prepare_vision_batch(tower, plan) for plan in plans] == [(False, True), (True, False), (False, False)]
        assert reductions == [True] * 3

        text = vision_batches([0, 0], pipeline=True)[0]
        assert _prepare_vision_batch(tower, text) == (False, False)
        assert reductions[-1] is False
        # An unplanned caller following a text-only step must restore symmetric participation.
        assert _prepare_vision_batch(tower, None) == (True, True)
        assert reductions[-1] is True


def test_feature_indices_preserve_text_gradients_and_global_row_order():
    embeddings = torch.arange(12.0).reshape(2, 3, 2).requires_grad_()
    features = torch.tensor([[100.0, 110.0], [120.0, 130.0], [140.0, 150.0]], requires_grad=True)
    indices = torch.tensor([[-1, 2, -1], [0, -1, -1]])
    result = merge_vision_features(embeddings, features, indices)
    expected = embeddings.detach().clone()
    expected[0, 1] = features.detach()[2]
    expected[1, 0] = features.detach()[0]
    torch.testing.assert_close(result, expected)
    result.sum().backward()
    torch.testing.assert_close(embeddings.grad, (indices < 0).unsqueeze(-1).expand_as(embeddings).float())
    torch.testing.assert_close(features.grad, torch.tensor([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]]))


def test_text_only_cp_slice_keeps_gather_backward():
    embeddings = torch.randn(2, 5, 3)
    features = torch.randn(4, 3, requires_grad=True)
    output = merge_vision_features(embeddings, features, torch.full((2, 5), -1))
    torch.testing.assert_close(output, embeddings)
    output.sum().backward()
    torch.testing.assert_close(features.grad, torch.zeros_like(features))


def test_placeholder_mask_across_documents():
    embeddings = torch.zeros(2, 3, 2)
    mask = torch.tensor([[False, False, False], [True, False, True]])
    features = torch.arange(4.0).reshape(2, 2).requires_grad_()
    actual = merge_vision_features(embeddings, features, mask)
    expected = torch.tensor([[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [0.0, 0.0], [2.0, 3.0]]])
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    torch.testing.assert_close(features.grad, torch.ones_like(features))
