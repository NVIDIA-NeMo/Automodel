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

set -euo pipefail

# Environment variables expected from CI template:
#   CONFIG_PATH, TEST_LEVEL, NPROC_PER_NODE, TEST_NODE_COUNT,
#   MASTER_ADDR, MASTER_PORT, SLURM_JOB_ID, PIPELINE_DIR, TEST_NAME
# Slurm runs this script once per node and sets SLURM_NODEID for each.
# Optional recipe metadata overrides the node's default GPU rank count.
NPROC_PER_NODE=${CONFIG_NPROC_PER_NODE:-$NPROC_PER_NODE}
NODE_ID=${SLURM_NODEID:-0}

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/diffusion_finetune_recipe_config.sh"

# Every node prepares its own copy of the dataset and latent cache, so no two
# nodes write the same files; the checkpoint directory is shared.
DATA_DIR="$PIPELINE_DIR/$TEST_NAME/data/node$NODE_ID"
CKPT_DIR="$PIPELINE_DIR/$TEST_NAME/checkpoint"
INFER_DIR="$PIPELINE_DIR/$TEST_NAME/inference_output"

cd /opt/Automodel

# ============================================
# Derive model-specific settings from config
# ============================================
RECIPE_NAME=$(basename "$CONFIG_PATH" .yaml)
configure_diffusion_finetune_recipe "$RECIPE_NAME"

# LoRA recipes are named *_lora.yaml — they save PEFT adapter artifacts
# (adapter_model.safetensors + adapter_config.json) that generate.py loads via
# model.lora_weights, not model.checkpoint.
IS_LORA=false
if [[ "$RECIPE_NAME" == *_lora ]]; then
    IS_LORA=true
fi
echo "[config] Recipe=$RECIPE_NAME  MediaType=$MEDIA_TYPE  Processor=$PROCESSOR  Model=$MODEL_NAME  LoRA=$IS_LORA"

# Video decodes via imageio-ffmpeg (opt-in diffusion-media extra, kept out of the image).
DIFFUSION_EXTRAS="--extra diffusion --extra diffusion-media"

# ============================================
# Stage 1: Download dataset
# ============================================
# Resolve raw data via the HF cache (HF_HOME) so the dataset is reused across
# pipeline runs and works under HF_HUB_OFFLINE=1. The image path materializes
# loose files (the preprocessor expects PNGs + a sidecar JSON), while the video
# path can point straight at the cached snapshot.
echo "============================================"
echo "[data] Resolving dataset..."
echo "============================================"
if [ "$MEDIA_TYPE" = "image_edit" ]; then
    # The image-edit preprocess CLI resolves its HF dataset itself (via
    # HF_HOME), so there is no separate download stage.
    echo "[data] image-edit dataset is resolved by the preprocess stage"
elif [ "$MEDIA_TYPE" = "image" ]; then
    RAW_DATA_DIR="$DATA_DIR/raw"
    uv run $DIFFUSION_EXTRAS python -c "
from datasets import load_dataset
from pathlib import Path
import json

ds = load_dataset('diffusers/tuxemon', split='train')
out_dir = Path('$RAW_DATA_DIR')
out_dir.mkdir(parents=True, exist_ok=True)

jsonl_entries = []
for i, row in enumerate(ds):
    fname = f'tuxemon_sample_{i:04d}.png'
    row['image'].save(out_dir / fname)
    jsonl_entries.append({'file_name': fname, 'internvl': row['gpt4_turbo_caption']})

jsonl_path = out_dir / 'tuxemon_internvl.json'
with open(jsonl_path, 'w') as jf:
    for entry in jsonl_entries:
        jf.write(json.dumps(entry) + '\n')

print(f'Extracted {len(ds)} images to {out_dir}')
"
else
    RAW_DATA_DIR=$(uv run $DIFFUSION_EXTRAS python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('modal-labs/dissolve', repo_type='dataset'))
" | tail -n 1)
    echo "[data] Using cached snapshot: $RAW_DATA_DIR"
fi

# ============================================
# Stage 2: Preprocess to latents
# ============================================
echo "============================================"
echo "[preprocess] Converting ${MEDIA_TYPE}s to latents..."
echo "============================================"
if [ "$MEDIA_TYPE" = "image_edit" ]; then
    uv run $DIFFUSION_EXTRAS python -m tools.diffusion.preprocessing_multiprocess image-edit \
        --output_dir "$DATA_DIR/cache" \
        --processor "$PROCESSOR" \
        --model_name "$MODEL_NAME" \
        --num_gpus "$NPROC_PER_NODE" \
        $PREPROCESS_EXTRA_ARGS
elif [ "$MEDIA_TYPE" = "image" ]; then
    uv run $DIFFUSION_EXTRAS python -m tools.diffusion.preprocessing_multiprocess image \
        --image_dir "$RAW_DATA_DIR" \
        --output_dir "$DATA_DIR/cache" \
        --processor "$PROCESSOR" \
        $PREPROCESS_EXTRA_ARGS
else
    uv run $DIFFUSION_EXTRAS python -m tools.diffusion.preprocessing_multiprocess video \
        --video_dir "$RAW_DATA_DIR" \
        --output_dir "$DATA_DIR/cache" \
        --processor "$PROCESSOR" \
        --resolution_preset 512p \
        --caption_format sidecar \
        $PREPROCESS_EXTRA_ARGS
fi

# ============================================
# Stage 3: Finetune
# ============================================
echo "============================================"
echo "[finetune] Running finetuning..."
echo "============================================"
# The recipe rejects configs that contain both 'fsdp' and 'ddp' sections, and
# a --fsdp.* CLI override injects an 'fsdp' section. Only pass it for FSDP
# recipes; DDP replicates across all ranks and needs no dp_size. FSDP's data
# parallel group spans the ranks of every node.
DIST_OVERRIDE="--fsdp.dp_size $((NPROC_PER_NODE * TEST_NODE_COUNT))"
if grep -qE '^ddp:' "/opt/Automodel/${CONFIG_PATH}"; then
    DIST_OVERRIDE=""
fi

CONFIG="--config /opt/Automodel/${CONFIG_PATH} \
    --model.pretrained_model_name_or_path $MODEL_NAME \
    --data.dataloader.cache_dir $DATA_DIR/cache \
    --checkpoint.checkpoint_dir $CKPT_DIR \
    --step_scheduler.max_steps ${MAX_STEPS:-100} \
    --step_scheduler.ckpt_every_steps 100 \
    --step_scheduler.save_checkpoint_every_epoch false \
    --lr_scheduler.lr_warmup_steps ${LR_WARMUP_STEPS:-10} \
    ${DIST_OVERRIDE} \
    --wandb.mode disabled"

CMD="uv run $DIFFUSION_EXTRAS torchrun --nproc-per-node=${NPROC_PER_NODE} \
              --nnodes=${TEST_NODE_COUNT} \
              --rdzv_backend=c10d \
              --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
              --rdzv_id=${SLURM_JOB_ID}"

eval $CMD examples/diffusion/finetune/finetune.py $CONFIG

# ============================================
# Stage 4: Inference smoke test
# ============================================
# Training has written the shared checkpoint; one node samples from it.
if [[ "$NODE_ID" != "0" ]]; then
    echo "[inference] Node $NODE_ID skips the inference smoke test; node 0 runs it."
    exit 0
fi
echo "============================================"
echo "[inference] Running inference smoke test..."
echo "============================================"
CKPT_STEP_DIR=$(ls -d $CKPT_DIR/epoch_*_step_* | sort -t_ -k4 -n | tail -1)

# A generate config that shards the transformer across ranks needs one process
# per rank; the recipe config sets GENERATE_NPROC for those.
GENERATE_RUNNER="python"
if [[ "${GENERATE_NPROC:-1}" -gt 1 ]]; then
    GENERATE_RUNNER="torchrun --standalone --nproc-per-node=${GENERATE_NPROC}"
fi

# generate.py loads LoRA adapters from model.lora_weights and consolidated
# full-finetune checkpoints from model.checkpoint — they are distinct code paths.
# PEFT saves adapter_model.safetensors + adapter_config.json under the `model/`
# subdirectory of the step checkpoint; generate.py reads those files from the
# directory passed to --model.lora_weights without descending further.
if [ "$IS_LORA" = "true" ]; then
    CKPT_FLAG="--model.lora_weights"
    CKPT_STEP_DIR="$CKPT_STEP_DIR/model"
else
    # Two-transformer pipelines (Wan2.2) reject --model.checkpoint; their recipe
    # config sets CKPT_FLAG_OVERRIDE to the stage flag matching model.stage and
    # GENERATE_EXTRA_ARGS to reset the other stage to hub-pretrained weights.
    CKPT_FLAG="${CKPT_FLAG_OVERRIDE:---model.checkpoint}"
fi

if [ "$MEDIA_TYPE" = "image" ] || [ "$MEDIA_TYPE" = "image_edit" ]; then
    # Edit pipelines require one source image per prompt; reuse a source image
    # materialized by the image-edit preprocess stage.
    INPUT_IMAGES_OVERRIDE=""
    if [ "$MEDIA_TYPE" = "image_edit" ]; then
        # -print -quit avoids a SIGPIPE from `find | head` under pipefail.
        SOURCE_IMAGE=$(find "$DATA_DIR/cache/_hf_dataset" \( -name '*.png' -o -name '*.jpg' \) -print -quit)
        INPUT_IMAGES_OVERRIDE="--inference.input_images [\"$SOURCE_IMAGE\"]"
    fi
    uv run $DIFFUSION_EXTRAS $GENERATE_RUNNER examples/diffusion/generate/generate.py \
        --config "$GENERATE_CONFIG" \
        --model.pretrained_model_name_or_path "$MODEL_NAME" \
        $CKPT_FLAG "$CKPT_STEP_DIR" \
        --inference.num_inference_steps 5 \
        $INPUT_IMAGES_OVERRIDE \
        --output.output_dir "$INFER_DIR" \
        --vae.enable_slicing true \
        --vae.enable_tiling true

    if ls $INFER_DIR/sample_*.png 1>/dev/null 2>&1; then
        echo "[inference] SUCCESS: Output image(s) generated"
    else
        echo "[inference] FAILURE: No output images found"
        exit 1
    fi
else
    uv run $DIFFUSION_EXTRAS $GENERATE_RUNNER examples/diffusion/generate/generate.py \
        --config "$GENERATE_CONFIG" \
        --model.pretrained_model_name_or_path "$MODEL_NAME" \
        $CKPT_FLAG "$CKPT_STEP_DIR" \
        ${GENERATE_EXTRA_ARGS:-} \
        --inference.num_inference_steps 5 \
        --inference.pipeline_kwargs.num_frames "$INFER_NUM_FRAMES" \
        --output.output_dir "$INFER_DIR" \
        --vae.enable_slicing true \
        --vae.enable_tiling true

    if ls $INFER_DIR/sample_*.mp4 1>/dev/null 2>&1; then
        echo "[inference] SUCCESS: Output video(s) generated"
    else
        echo "[inference] FAILURE: No output videos found"
        exit 1
    fi
fi
