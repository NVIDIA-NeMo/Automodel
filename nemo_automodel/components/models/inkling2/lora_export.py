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

"""Write an Inkling2 attention LoRA adapter under the released checkpoint's projection names.

LoRA runs save Inkling2 adapters in the native layout (``base_model.model.layers.N.attn.qkvr.lora_{A,B}.weight``
for the fused [Q, K, V, R, gate, sink, padding] projection, and ``attn.wo_ud``). Runtimes that load adapters by
the released checkpoint's names, such as vLLM, expect one adapter per released projection
(``base_model.model.model.llm.layers.N.attn.{wq_du,wk_dv,wv_dv,wr_du,gate_attn,attn_sink_proj,wo_ud}``) and reject
the fused name. This module rewrites such a save::

    python -m nemo_automodel.components.models.inkling2.lora_export \\
        --released thinkingmachines/Inkling-2-Mini \\
        --adapters /path/to/checkpoints/epoch_0_step_99/model \\
        --out /path/to/inkling2-mini-attention-lora

``qkvr.lora_B`` is split by rows exactly like the base ``qkvr`` weight and its padding rows are dropped; each of the
six projections gets a copy of ``qkvr.lora_A``, so ``B_i @ A`` equals the rows of ``B @ A`` that projection owns.
``wo_ud`` keeps its tensors. ``r`` and ``lora_alpha`` are unchanged and ``target_modules`` lists the released
projection names. Adapters on the routed experts are rejected: the released experts are NVFP4/MXFP8, and the
export covers attention adapters only, so train with ``target_modules: ["*.attn.qkvr", "*.attn.wo_ud"]``.
"""

import argparse
import json
import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import NotRequired, TypedDict, get_origin, get_type_hints

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from nemo_automodel.components.models.inkling2.config import Inkling2TextConfig
from nemo_automodel.components.models.inkling2.state_dict_adapter import Inkling2StateDictAdapter

ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
_PREFIX = "base_model.model."
_ATTENTION = re.compile(r"layers\.(\d+)\.attn\.(qkvr|wo_ud)\.lora_([AB])\.weight")


class AdapterConfig(TypedDict):
    """``adapter_config.json`` as the PEFT checkpointer writes it (``checkpoint/addons.py``)."""

    task_type: str
    peft_type: str
    r: int
    lora_alpha: int
    use_dora: bool
    target_modules: list[str]
    bias: str
    base_model_name_or_path: str
    target_parameters: NotRequired[list[str]]
    modules_to_save: NotRequired[list[str]]


def convert_attention_adapter(
    state: Mapping[str, torch.Tensor], config: Inkling2TextConfig, rank: int
) -> dict[str, torch.Tensor]:
    """Map a native Inkling2 attention adapter to the released projection names.

    Args:
        state: Saved adapter tensors keyed ``base_model.model.layers.N.attn.{qkvr,wo_ud}.lora_{A,B}.weight``.
            ``lora_A`` is a Tensor of shape [rank, input] and ``lora_B`` a Tensor of shape [output, rank]. For
            ``qkvr`` the output axis is the fused [Q, K, V, R, gate, sink, padding] rows of layer N, the padding
            making the row count a multiple of 8; for ``wo_ud`` it is [hidden].
        config: Text config of the base checkpoint; gives each layer's projection sizes.
        rank: ``r`` of the adapter config; every ``lora_A`` must have this many rows.

    Returns:
        Tensors keyed ``base_model.model.model.llm.layers.N.attn.<projection>.lora_{A,B}.weight``, in their saved
        dtype. Each ``qkvr`` projection gets ``lora_A`` [rank, hidden] and the ``lora_B`` rows of that projection
        [projection_rows, rank]; ``wo_ud`` keeps both tensors. Outputs are new tensors that share no storage
        with ``state`` or with each other.

    Raises:
        ValueError: For keys other than attention adapters (expert adapters, DoRA magnitudes), a module with
            only one of ``lora_A``/``lora_B``, a layer out of range or tensor shapes that disagree with the
            config or the rank.
    """
    adapter = Inkling2StateDictAdapter(config)
    pairs: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    for key, tensor in state.items():
        match = _ATTENTION.fullmatch(key.removeprefix(_PREFIX)) if key.startswith(_PREFIX) else None
        if match is None:
            if ".mlp.experts." in key:
                raise ValueError(
                    f"{key} is an expert adapter. Only attention adapters are exported: the released experts are "
                    'NVFP4/MXFP8; train with target_modules ["*.attn.qkvr", "*.attn.wo_ud"]'
                )
            raise ValueError(f"{key} is not an Inkling2 attention LoRA tensor")
        layer, module, side = int(match[1]), match[2], match[3]
        if layer >= config.num_hidden_layers:
            raise ValueError(f"{key}: layer {layer} is out of range for {config.num_hidden_layers} layers")
        pairs.setdefault((layer, module), {})[side] = tensor
    out: dict[str, torch.Tensor] = {}
    for (layer, module), pair in sorted(pairs.items()):
        if pair.keys() != {"A", "B"}:
            raise ValueError(f"layers.{layer}.attn.{module} has lora_{''.join(pair)} only")
        lora_a, lora_b = pair["A"], pair["B"]
        # The same per-layer sizes the base qkvr export splits by; wo_ud maps [Q] back to [hidden].
        sizes = adapter.qkvr_split_sizes(layer)
        if module == "qkvr":
            expected = {"A": [rank, config.hidden_size], "B": [sum(sizes) + (-sum(sizes) % 8), rank]}
        else:
            expected = {"A": [rank, sizes[0]], "B": [config.hidden_size, rank]}
        for side, tensor in pair.items():
            if list(tensor.shape) != expected[side]:
                raise ValueError(
                    f"layers.{layer}.attn.{module}.lora_{side} has shape {list(tensor.shape)}, "
                    f"expected {expected[side]} for rank {rank}"
                )
        # The base weight's own mapping names the projections and splits the rows, so both follow one layout.
        for name, rows_b in adapter.convert_single_tensor_to_hf(f"layers.{layer}.attn.{module}.weight", lora_b):
            stem = name.removesuffix(".weight")
            out[f"{_PREFIX}{stem}.lora_A.weight"] = lora_a.clone()
            out[f"{_PREFIX}{stem}.lora_B.weight"] = rows_b.clone()
    return out


def _released_targets(state: Mapping[str, torch.Tensor]) -> list[str]:
    """Released projection names of an exported adapter, for ``target_modules``.

    Args:
        state: Output of :func:`convert_attention_adapter`, keyed
            ``base_model.model.model.llm.layers.N.attn.<projection>.lora_{A,B}.weight``; tensor values are not read.

    Returns:
        The sorted distinct ``<projection>`` names.
    """
    return sorted({key.split(".")[-3] for key in state})


def _read_adapter_config(path: Path) -> AdapterConfig:
    """Read an ``adapter_config.json`` and check its fields against :class:`AdapterConfig`.

    The ``AdapterConfig`` annotation is not checked at run time, so this checks the file before the export reads
    ``r`` or copies the other fields to its output. Each required field must be present, and each declared field
    that is present must have the declared type. A ``list[...]`` field is checked to be a list but its items are
    not: the export replaces ``target_modules`` and rejects a non-empty ``target_parameters`` or
    ``modules_to_save``.

    Args:
        path: The LoRA run's ``adapter_config.json``.

    Returns:
        The parsed file. Fields that ``AdapterConfig`` does not declare are kept.

    Raises:
        ValueError: If the file is not a JSON object, a required field is missing, or a field has another type.
    """
    config = json.loads(path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    # Reflection is confined here, at the JSON boundary. typing has no runtime check for a TypedDict (isinstance and
    # runtime_checkable reject one), so get_type_hints reads AdapterConfig's fields and types, and this check cannot
    # drift from the static type.
    for key, hint in get_type_hints(AdapterConfig).items():
        if key in config or key in AdapterConfig.__required_keys__:
            kind = get_origin(hint) or hint  # list[str] -> list
            if not isinstance(config.get(key), kind):
                raise ValueError(f"{path}: {key} must be {kind.__name__}, got {config.get(key)!r}")
    return config


def export_adapter(*, released: str | Path, adapters: str | Path, out: str | Path) -> list[str]:
    """Write the attention adapter saved in ``adapters`` under the released names to the new directory ``out``.

    Args:
        released: Released checkpoint directory or Hugging Face repo id the run started from; only its
            ``config.json`` is read.
        adapters: The LoRA run's ``<step>/model`` directory with ``adapter_model.safetensors`` and
            ``adapter_config.json``.
        out: Output directory; it must not exist. It receives ``adapter_model.safetensors`` and
            ``adapter_config.json``, written next to it and renamed into place once complete.

    Returns:
        The released projection names in the exported ``target_modules``.

    Raises:
        FileExistsError: If ``out`` or a partial export from an interrupted run exists.
        ValueError: If the adapter config lacks a field the PEFT checkpointer writes or has one of another type,
            uses features a released-name adapter cannot carry (DoRA, ``modules_to_save``, ``target_parameters``),
            or the tensors are not attention adapters.
    """
    released, adapters, out = str(released), Path(adapters), Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    partial = out.with_name(f".{out.name}.partial")
    if partial.exists():
        raise FileExistsError(f"{partial} is left from an interrupted export; remove it and run again")
    peft = _read_adapter_config(adapters / ADAPTER_CONFIG)
    for field in ("use_dora", "modules_to_save", "target_parameters"):
        if peft.get(field):
            raise ValueError(f"{ADAPTER_CONFIG} sets {field}; only plain LoRA on attention projections is exported")
    with safe_open(str(adapters / ADAPTER_WEIGHTS), framework="pt") as source:
        state = {key: source.get_tensor(key) for key in source.keys()}
        metadata = source.metadata()
    tensors = convert_attention_adapter(state, Inkling2TextConfig.from_pretrained(released), peft["r"])
    targets = _released_targets(tensors)
    partial.mkdir(parents=True)
    try:
        save_file(tensors, str(partial / ADAPTER_WEIGHTS), metadata=metadata)
        (partial / ADAPTER_CONFIG).write_text(json.dumps({**peft, "target_modules": targets}, indent=2) + "\n")
        partial.rename(out)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return targets


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; see the module docstring.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        Process exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--released", required=True, help="released checkpoint directory or Hugging Face repo id")
    parser.add_argument("--adapters", required=True, type=Path, help="the LoRA run's <step>/model directory")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    args = parser.parse_args(argv)
    targets = export_adapter(released=args.released, adapters=args.adapters, out=args.out)
    print(f"wrote {args.out} with target_modules {targets}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
