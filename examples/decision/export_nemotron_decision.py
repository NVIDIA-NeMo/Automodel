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

"""Export a validation-selected Nemotron Decision stage as a complete, servable checkpoint.

  uv run python examples/decision/export_nemotron_decision.py --base /path/to/nemotron-3.5-decision-8b \
      --stage runs/support/lora/LOWEST_VAL --output exports/support_lora

A LoRA stage is merged into the base weights by ``export_merged_peft_checkpoint`` (W += alpha / r * B @ A, formed and
added in fp32, stored in the base dtype). A backbone fine-tuning stage is already a complete checkpoint
(``<stage>/model/consolidated``, in the base dtypes) and is copied. The stage must have been trained on this exact
base. The base configuration is kept unchanged, except for a stage trained with
``data.prompt_format: json-sep`` or
``data.packed_read: true``: its ``config.json`` then records ``prompt_format``, ``packed_read`` (the default read;
``--packed-read on|off`` overrides it, since a state-blind stage also reads one question per sequence) and the
``read_layout`` block (state-end and mask tokens, attention, positions and read-slot rules), and ``config.json`` and
``decision.json`` record the serving default read as ``decision_attention_layout`` (``state_sees_no_questions`` when
packed).
"""

import argparse
import json
import shutil
from pathlib import Path

from nemo_automodel import export_merged_peft_checkpoint
from nemo_automodel.components._peft.lora import PeftConfig, apply_lora_to_linear_modules
from nemo_automodel.components.checkpoint.addons import load_automodel_peft_config_dict
from nemo_automodel.components.checkpoint.utils import read_checkpoint_pointer
from nemo_automodel.components.models.nemotron_decision.model import (
    EARLIER_WEIGHT_NAMES,
    NemotronForDecision,
    write_read_layout,
)
from nemo_automodel.components.models.nemotron_decision.packed import ReadLayout
from nemo_automodel.components.models.nemotron_decision.serving_prompt import (
    DECISION_CONFIG_FILE,
    checkpoint_fingerprint,
)


def main() -> None:
    """Resolve the stage, verify its base, and export it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="the local checkpoint the stage was trained from")
    parser.add_argument("--stage", required=True, help="stage directory, or its LOWEST_VAL / LATEST pointer")
    parser.add_argument("--output", required=True, help="new directory for the complete checkpoint")
    parser.add_argument(
        "--packed-read",
        choices=["stage", "on", "off"],
        default="stage",
        help="default read written to config.json: as trained (stage), packed (on) or one question per read (off)",
    )
    args = parser.parse_args()
    if Path(args.output).exists():
        raise SystemExit(f"{args.output} already exists")
    stage = Path(args.stage)
    if stage.name in {"LOWEST_VAL", "LATEST"}:
        resolved = read_checkpoint_pointer(stage.parent, stage.name)
        if resolved is None:
            raise SystemExit(f"{stage} has no published target")
        stage = Path(resolved)
    manifest = json.loads((stage / "stage.json").read_text())
    expected = manifest.get("base_fingerprint")
    if expected is None or checkpoint_fingerprint(args.base) != expected:
        raise SystemExit(f"{args.base} is not the base this stage was trained from (fingerprint mismatch)")
    read_layout: ReadLayout | None = manifest.get("read_layout")
    if args.packed_read != "stage":
        if read_layout is None or read_layout["prompt_format"] != "json-sep":
            raise SystemExit("--packed-read needs a stage trained with data.prompt_format: json-sep")
        read_layout = {**read_layout, "packed_read": args.packed_read == "on"}
    if manifest["method"] == "lora":
        adapter = stage / "model"
        model = NemotronForDecision.from_pretrained(args.base, dtype="auto")
        # FP32 factors beside weights of the base dtype: each layer then forms W + scale * B @ A in FP32, which the
        # merge rounds once into the weight.
        peft = {**load_automodel_peft_config_dict(str(adapter)), "lora_dtype": "float32"}
        apply_lora_to_linear_modules(model, PeftConfig(**peft))
        model.read_layout = read_layout
        export_merged_peft_checkpoint(
            model,
            adapter_path=adapter,
            output_dir=args.output,
            key_mapping=EARLIER_WEIGHT_NAMES,  # a stage saved before the encoder and head took the standard names
            original_model_path=args.base,
        )
        receipt = {"base": args.base, "adapter": str(adapter)}
    else:
        consolidated = stage / "model" / "consolidated"
        if not (consolidated / DECISION_CONFIG_FILE).exists():
            raise SystemExit(f"{consolidated} is not a complete checkpoint (a stage saved by an earlier version?)")
        shutil.copytree(consolidated, args.output)
        if args.packed_read != "stage":
            write_read_layout(Path(args.output), read_layout)
        receipt = {"base": args.base, "weights": str(consolidated)}
    print(json.dumps({"stage": str(stage), **receipt}, indent=2))


if __name__ == "__main__":
    main()
