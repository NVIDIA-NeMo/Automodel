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
export CUDA_VISIBLE_DEVICES="0,1"
# examples/dllm_generate/utils.py imports NeMo AutoModel from here.
export AUTOMODEL_ROOT=$(pwd)

# Train, export and generate with Lafa from YAML on a tiny local model: the point is to prove the three commands fit
# together on two GPUs, not to converge.
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
python tests/functional_tests/dllm/lafa_smoke_inputs.py "$WORK"

python -m torch.distributed.run --nproc_per_node=2 --nnodes=1 \
    -m coverage run examples/dllm_sft/finetune.py -c tests/functional_tests/dllm/lafa_smoke.yaml \
    --model.pretrained_model_name_or_path "$WORK/model" \
    --dataset.path_or_dataset_id "$WORK/data.jsonl" \
    --dataset.tokenizer.pretrained_model_name_or_path "$WORK/model" \
    --checkpoint.checkpoint_dir "$WORK/checkpoints"

python -m coverage run -m nemo_automodel.recipes.dllm.export_lafa \
    --checkpoint "$WORK/checkpoints/LATEST" --output "$WORK/export" --dtype float32

for mode in flow ar; do
    python -m coverage run examples/dllm_generate/generate.py --sampler lafa --checkpoint "$WORK/export" \
        --prompt "w1 w2" --gen_mode "$mode" --max_new_tokens 8 --dtype float32
done
