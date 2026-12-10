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

"""Unit tests for ``MoEConfigOverrides``."""

from dataclasses import fields

from nemo_automodel.components.moe.config import MoEConfig, MoEConfigOverrides


def test_overrides_keys_match_moe_config_fields():
    assert set(MoEConfigOverrides.__annotations__) == {f.name for f in fields(MoEConfig)}
    assert MoEConfigOverrides.__required_keys__ == frozenset()
