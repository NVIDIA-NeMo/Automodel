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

#!/bin/bash
# Tensor-parallel parity for the dense Qwen3.5 recipes, which ship tp_size 4.
#
# The dense decoder runs its norms, SwiGLU and decay gate through compiled
# kernels. Under tensor parallelism, attention and linear-attention outputs
# arrive from row- and column-parallel projections whose all-reduce or
# all-gather is still in flight; compiling over them broke backward with
# "'Tensor' object has no attribute '_local_tensor'".
#
# The proxy checkpoint is written at test time and the model trains on synthetic
# token sequences, so this test stages nothing.

set -xeuo pipefail

export PYTHONPATH=${PYTHONPATH:-}:$(pwd)
export CUDA_VISIBLE_DEVICES="0,1"

RUN_DIR=$(mktemp -d)
PROXY_CKPT="$RUN_DIR/proxy"
cleanup() { rm -rf "$RUN_DIR"; }
trap cleanup EXIT
source tests/functional_tests/parallelism/parity_legs.sh

# Both legs load these weights, so they start from the same model.
python tests/functional_tests/parallelism/make_qwen3_5_proxy_checkpoint.py --output-dir "$PROXY_CKPT"

COMMON_ARGS=(
    --config tests/functional_tests/parallelism/qwen3_5_dense_proxy.yaml
    --model.pretrained_model_name_or_path "$PROXY_CKPT"
    --step_scheduler.global_batch_size 4
    --step_scheduler.local_batch_size 2
    --distributed.cp_size 1
    --distributed.pp_size 1
)

# --- Baseline: single rank, no parallelism ---
start_leg baseline env TRANSFORMERS_OFFLINE=1 python -m torch.distributed.run --standalone --nproc_per_node=1 --nnodes=1 -m coverage run \
    examples/llm_finetune/finetune.py \
    "${COMMON_ARGS[@]}" \
    --checkpoint.checkpoint_dir "$RUN_DIR/baseline" \
    --distributed.tp_size 1

# --- Tensor parallel: 2 ranks ---
start_leg tp2 env TRANSFORMERS_OFFLINE=1 python -m torch.distributed.run --standalone --nproc_per_node=2 --nnodes=1 -m coverage run \
    examples/llm_finetune/finetune.py \
    "${COMMON_ARGS[@]}" \
    --checkpoint.checkpoint_dir "$RUN_DIR/tp2" \
    --distributed.tp_size 2

wait_legs

# Both legs load the same checkpoint, so the bounds only absorb numerics: the
# baseline runs unwrapped (FSDP2Manager skips parallelization at world_size 1),
# while the tp2 run adds FSDP2's bf16 mixed precision and the tensor-parallel
# reductions. On H100 the legs agree within 2.2e-4 in loss and 2e-4 relative in
# gradient norm.
python tests/functional_tests/parallelism/compare_parallel_parity.py \
    "$RUN_DIR/baseline/training.jsonl" \
    "$RUN_DIR/tp2/training.jsonl" \
    --axis tp \
    --loss-tol 0.005 \
    --grad-norm-rtol 0.01
