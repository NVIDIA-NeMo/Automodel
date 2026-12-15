#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION.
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

set -xeuo pipefail # Exit immediately if a command exits with a non-zero status

export PYTHONPATH=${PYTHONPATH:-}:$(pwd)
export CUDA_VISIBLE_DEVICES="0"

PYTEST_S_FLAG=""
if [ "${PYTEST_PROPAGATE_S:-}" = "1" ]; then
    PYTEST_S_FLAG="-s"
fi

# Tiny public checkpoint + the committed SCDD chat fixture: the point is to prove the
# Uno wiring runs on one GPU, not to converge.
UNO_SMOKE_MODEL=${UNO_SMOKE_MODEL:-hf-internal-testing/tiny-random-LlamaForCausalLM}

python \
-m coverage run \
-m pytest $PYTEST_S_FLAG tests/functional_tests/training/test_uno_smoke.py::test_uno_smoke \
    --config tests/functional_tests/dllm/uno_smoke.yaml \
    --model.pretrained_model_name_or_path "$UNO_SMOKE_MODEL" \
    --dataset.tokenizer.pretrained_model_name_or_path "$UNO_SMOKE_MODEL"
