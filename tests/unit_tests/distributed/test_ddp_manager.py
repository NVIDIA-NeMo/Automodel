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

from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from nemo_automodel.components.distributed import ddp as ddp_mod
from nemo_automodel.components.distributed.config import DDPConfig
from nemo_automodel.components.distributed.multimodal_fsdp import register_vision_tower


def test_ddp_manager_forwards_ddp_constructor_flags(monkeypatch):
    monkeypatch.setattr(ddp_mod.dist, "is_available", MagicMock(return_value=True), raising=True)
    monkeypatch.setattr(ddp_mod.dist, "is_initialized", MagicMock(return_value=True), raising=True)
    monkeypatch.setattr(ddp_mod.dist, "get_rank", MagicMock(return_value=0), raising=True)
    monkeypatch.setattr(ddp_mod.dist, "get_world_size", MagicMock(return_value=2), raising=True)
    monkeypatch.setattr(ddp_mod.dist, "get_backend", MagicMock(return_value="gloo"), raising=True)

    ddp_ctor = MagicMock(return_value="wrapped")
    monkeypatch.setattr(ddp_mod, "DDP", ddp_ctor, raising=True)

    manager = ddp_mod.DDPManager(
        DDPConfig(
            broadcast_buffers=True,
            find_unused_parameters=True,
            static_graph=True,
            bucket_cap_mb=64,
            gradient_as_bucket_view=True,
        )
    )

    model = nn.Linear(2, 2)
    assert manager.parallelize(model) == "wrapped"

    ddp_ctor.assert_called_once()
    assert ddp_ctor.call_args.args[0] is model
    assert ddp_ctor.call_args.kwargs["device_ids"] is None
    assert ddp_ctor.call_args.kwargs["broadcast_buffers"] is True
    assert ddp_ctor.call_args.kwargs["find_unused_parameters"] is True
    assert ddp_ctor.call_args.kwargs["static_graph"] is True
    assert ddp_ctor.call_args.kwargs["bucket_cap_mb"] == 64
    assert ddp_ctor.call_args.kwargs["gradient_as_bucket_view"] is True


def test_ddp_manager_reapplies_trainability_before_constructor(monkeypatch):
    monkeypatch.setattr(ddp_mod.dist, "is_available", lambda: True, raising=True)
    monkeypatch.setattr(ddp_mod.dist, "is_initialized", lambda: True, raising=True)
    monkeypatch.setattr(ddp_mod.dist, "get_rank", lambda: 0, raising=True)
    monkeypatch.setattr(ddp_mod.dist, "get_world_size", lambda: 2, raising=True)
    monkeypatch.setattr(ddp_mod.dist, "get_backend", lambda: "gloo", raising=True)

    model = nn.Linear(2, 2)
    model.weight.requires_grad_(False)
    events = []

    def reapply_trainability(module):
        events.append("reapply")
        module.weight.requires_grad_(True)

    def construct_ddp(module, **_kwargs):
        events.append("ddp")
        assert module.weight.requires_grad
        return "wrapped"

    monkeypatch.setattr(ddp_mod, "DDP", construct_ddp, raising=True)
    manager = ddp_mod.DDPManager(DDPConfig())

    assert manager.parallelize(model, reapply_trainability=reapply_trainability) == "wrapped"
    assert events == ["reapply", "ddp"]


def test_ddp_manager_applies_selective_activation_checkpointing(monkeypatch):
    monkeypatch.setattr(ddp_mod.dist, "is_available", lambda: True, raising=True)
    monkeypatch.setattr(ddp_mod.dist, "is_initialized", lambda: True, raising=True)
    monkeypatch.setattr(ddp_mod.dist, "get_rank", lambda: 0, raising=True)
    monkeypatch.setattr(ddp_mod.dist, "get_world_size", lambda: 2, raising=True)
    monkeypatch.setattr(ddp_mod.dist, "get_backend", lambda: "gloo", raising=True)

    ddp_ctor = MagicMock(return_value="wrapped")
    apply_selective_ac = MagicMock()
    monkeypatch.setattr(ddp_mod, "DDP", ddp_ctor, raising=True)
    monkeypatch.setattr(ddp_mod, "apply_selective_activation_checkpointing", apply_selective_ac, raising=True)

    manager = ddp_mod.DDPManager(DDPConfig(activation_checkpointing="selective"))

    model = nn.Linear(2, 2)
    assert manager.parallelize(model) == "wrapped"

    apply_selective_ac.assert_called_once_with(model, activation_checkpointing_scope=("all",))
    ddp_ctor.assert_called_once()


def test_ddp_manager_forwards_activation_checkpointing_scope(monkeypatch):
    monkeypatch.setattr(ddp_mod.dist, "is_available", lambda: True, raising=True)
    monkeypatch.setattr(ddp_mod.dist, "is_initialized", lambda: True, raising=True)
    monkeypatch.setattr(ddp_mod.dist, "get_rank", lambda: 0, raising=True)
    monkeypatch.setattr(ddp_mod.dist, "get_world_size", lambda: 2, raising=True)
    monkeypatch.setattr(ddp_mod.dist, "get_backend", lambda: "gloo", raising=True)

    ddp_ctor = MagicMock(return_value="wrapped")
    apply_selective_ac = MagicMock()
    monkeypatch.setattr(ddp_mod, "DDP", ddp_ctor, raising=True)
    monkeypatch.setattr(ddp_mod, "apply_selective_activation_checkpointing", apply_selective_ac, raising=True)

    manager = ddp_mod.DDPManager(
        DDPConfig(activation_checkpointing="selective", activation_checkpointing_scope="vision")
    )

    model = nn.Linear(2, 2)
    assert manager.parallelize(model) == "wrapped"

    apply_selective_ac.assert_called_once_with(model, activation_checkpointing_scope=("vision",))
    ddp_ctor.assert_called_once()


@pytest.mark.parametrize(
    "registered, trainable, static",
    [(True, True, False), (True, True, True), (True, False, True), (False, True, False)],
)
def test_ddp_tracks_optional_trainable_parameters_after_freezing(monkeypatch, registered, trainable, static):
    model = nn.Module()
    model.visual = nn.Linear(2, 2)
    if registered:
        register_vision_tower(model.visual)
    model.visual.requires_grad_(not trainable)
    monkeypatch.setattr(ddp_mod.dist, "get_world_size", lambda: 2)
    ctor = MagicMock()
    monkeypatch.setattr(ddp_mod, "DDP", ctor)
    config = DDPConfig(static_graph=static)
    ddp_mod.parallelize_ddp(
        model,
        config,
        device=torch.device("cpu"),
        reapply_trainability=lambda module: module.visual.requires_grad_(trainable),
    )
    dynamic = registered and trainable
    assert ctor.call_args.kwargs["find_unused_parameters"] is dynamic
    assert ctor.call_args.kwargs["static_graph"] is (static and not dynamic)
    assert config.static_graph is static and not config.find_unused_parameters
