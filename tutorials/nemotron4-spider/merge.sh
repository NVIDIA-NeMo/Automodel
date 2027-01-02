#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Run from the AutoModel checkout on one node with the training environment active.
set -euo pipefail

if [[ $# != 2 || ( $1 != lightning && $1 != super ) ]]; then
    echo "Usage: $0 {lightning|super} BASE_SNAPSHOT" >&2
    exit 2
fi
size=$1
base=$(realpath -e "$2")
adapter="checkpoints/$size-lora/LATEST/model"
output="merged/$size"
if [[ ! -f "$adapter/adapter_model.safetensors" || -e "$output" ]]; then
    echo "Expected an adapter in $adapter and a new output directory $output" >&2
    exit 1
fi

# Transformers validates sampling settings when saving a model. Stage the base
# with the inactive top_p removed, leaving the pinned snapshot untouched.
mkdir -p merged
stage=$(mktemp -d "merged/${size}_base_XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
python - "$base" "$stage" <<'PY'
import json
import sys
from pathlib import Path

base, stage = map(Path, sys.argv[1:])
for source in base.iterdir():
    if not source.is_file():
        continue
    dest = stage / source.name
    if source.name == "generation_config.json":
        config = json.loads(source.read_text())
        if not config.get("do_sample", False):
            config.pop("top_p", None)
        dest.write_text(json.dumps(config, indent=2) + "\n")
    else:
        dest.symlink_to(source)
PY

python tools/merge_lora.py --base-model "$stage" \
    --model-class AutoModelForImageTextToText --trust-remote-code \
    --device auto --dtype bfloat16 \
    --adapter-path "$adapter" --output-dir "$output"

# Keep the same model and processor metadata for all three vLLM runs.
for file in config.json generation_config.json processor_config.json preprocessor_config.json image_processing_pil_nemotron4.py; do
    cp "$base/$file" "$output/"
done
