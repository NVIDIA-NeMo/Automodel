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


from types import SimpleNamespace
from unittest.mock import patch

import pytest
from torch import nn

from nemo_automodel.components.distributed import model_parallelizer
from nemo_automodel.components.distributed.config import FSDP2Config, MoEParallelizerConfig


def test_parallelize_moe_forwards_the_moe_checkpointing_mode() -> None:
    """The activation-checkpointing mode and the router knob must reach parallelize_model unchanged."""
    model = nn.Linear(2, 2)
    moe = MoEParallelizerConfig(ignore_router_for_ac=True)
    mesh_context = SimpleNamespace(
        device_mesh=object(),
        moe_mesh=object(),
        moe_parallel_config=moe,
        strategy_config=None,
        activation_checkpointing="moe",
        reapply_trainability=None,
        parallelize_axis_kwargs=lambda: {},
    )
    parallelizer = SimpleNamespace(_customizes_moe_fsdp=False)

    with patch("nemo_automodel.components.moe.parallelizer.parallelize_model", return_value=model) as parallelize:
        assert model_parallelizer._parallelize_moe(model, mesh_context, parallelizer=parallelizer) is model

    kwargs = parallelize.call_args.kwargs
    assert kwargs["activation_checkpointing"] == "moe"
    assert kwargs["ignore_router_for_ac"] is True
    assert kwargs["enable_fsdp2_prefetch"] is False
    assert "checkpoint_moe_only" not in kwargs


@pytest.mark.parametrize(
    ("strategy_config", "pp_enabled", "expected_prefetch"),
    [
        (FSDP2Config(), False, False),
        (
            FSDP2Config(enable_fsdp2_prefetch=True, fsdp2_forward_prefetch_depth=3, fsdp2_backward_prefetch_depth=0),
            False,
            True,
        ),
        (FSDP2Config(enable_fsdp2_prefetch=True), True, False),
        (FSDP2Config(enable_fsdp2_prefetch=False), False, False),
        (FSDP2Config(enable_fsdp2_prefetch=False), True, False),
        (None, False, False),
    ],
)
def test_parallelize_moe_gates_fsdp2_prefetch_on_config_and_pipeline_parallel(
    strategy_config: FSDP2Config | None,
    pp_enabled: bool,
    expected_prefetch: bool,
) -> None:
    """``_parallelize_moe`` enables FSDP2 prefetch only when requested on FSDP2Config and PP is disabled."""
    model = nn.Linear(2, 2)
    mesh_context = SimpleNamespace(
        device_mesh=object(),
        moe_mesh=object(),
        moe_parallel_config=MoEParallelizerConfig(),
        strategy_config=strategy_config,
        pp_enabled=pp_enabled,
        activation_checkpointing=False,
        reapply_trainability=None,
        parallelize_axis_kwargs=lambda: {},
    )
    parallelizer = SimpleNamespace(_customizes_moe_fsdp=False)

    with patch("nemo_automodel.components.moe.parallelizer.parallelize_model", return_value=model) as parallelize:
        assert model_parallelizer._parallelize_moe(model, mesh_context, parallelizer=parallelizer) is model

    assert parallelize.call_args.kwargs["enable_fsdp2_prefetch"] is expected_prefetch
    if strategy_config is not None:
        assert (
            parallelize.call_args.kwargs["fsdp2_forward_prefetch_depth"] == strategy_config.fsdp2_forward_prefetch_depth
        )
        assert (
            parallelize.call_args.kwargs["fsdp2_backward_prefetch_depth"]
            == strategy_config.fsdp2_backward_prefetch_depth
        )
