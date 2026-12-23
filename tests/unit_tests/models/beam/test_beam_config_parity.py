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

"""The local Beam config matches the class Transformers ships."""

import pytest
from transformers.models.beam.configuration_beam import BeamConfig as HFBeamConfig

from nemo_automodel.components.models.beam.config import BeamConfig


@pytest.mark.parametrize("overrides", [{}, {"num_hidden_layers": 8}, {"num_hidden_layers": 2}])
def test_defaults_match_upstream(overrides):
    assert BeamConfig(**overrides).to_dict() == HFBeamConfig(**overrides).to_dict()


@pytest.mark.parametrize(
    "attribute",
    ["model_type", "keys_to_ignore_at_inference", "base_model_tp_plan", "base_model_ep_plan", "base_model_pp_plan"],
)
def test_class_metadata_matches_upstream(attribute):
    """The Hugging Face Beam model reads its parallel plans from the config class."""
    assert getattr(BeamConfig, attribute) == getattr(HFBeamConfig, attribute)
