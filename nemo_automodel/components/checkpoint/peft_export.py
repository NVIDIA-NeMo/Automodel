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

"""Serve-ready Hugging Face export for native AutoModel PEFT checkpoints."""

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import save_torch_state_dict
from torch import nn

from nemo_automodel.components.checkpoint.addons import ConsolidatedHFAddon
from nemo_automodel.components.checkpoint.config import CheckpointingConfig
from nemo_automodel.components.checkpoint.stateful_wrappers import ModelState


def _to_host_preserving_sharing(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Copy state-dict storages to CPU while preserving tensor views.

    Args:
        state_dict: Mapping of names to dense tensors of arbitrary shape, dtype,
            and stride. Tensors may share storage with different offsets.

    Returns:
        CPU tensors with the same shapes, dtypes, offsets, strides, and storage
        sharing. CPU inputs remain aliased; other devices' storages are copied.
        Input tensors are not mutated.
    """
    moved_storages: dict[tuple[int, torch.device], torch.UntypedStorage] = {}
    host_state_dict = {}
    for key, tensor in state_dict.items():
        source_storage = tensor.untyped_storage()
        storage_key = (source_storage.data_ptr(), tensor.device)
        if storage_key not in moved_storages:
            moved_storages[storage_key] = source_storage.cpu()
        host_state_dict[key] = torch.empty(0, dtype=tensor.dtype, device="cpu").set_(
            moved_storages[storage_key], tensor.storage_offset(), tensor.shape, tensor.stride()
        )
    return host_state_dict


def _copy_views_to_own_storage(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Replace every tensor that is non-contiguous or covers only part of its storage by a contiguous copy.

    A state-dict adapter may return views of the model's weights, such as transposed slices of a grouped
    expert tensor or slices of one vector. ``save_torch_state_dict`` takes tensors in one storage for names
    of the same data: it fails on such views, or drops one when another tensor covers the whole storage.
    The checkpointer's ``_materialize_to_hf_views_for_save`` copies only non-contiguous tensors, which is
    enough for its storage writer but not for this one, which also refuses a contiguous slice of a storage.

    Args:
        state_dict: Mapping of names to dense CPU tensors of arbitrary shape, dtype, and stride. Tensors
            may share storage. The mapping is emptied, so that it keeps no reference to a view that has
            been copied.

    Returns:
        The same names in the same order. A contiguous tensor that covers its whole storage is returned
        unchanged, so tied weights still share one storage. Every other tensor is a contiguous copy in a
        new storage. Input tensors are not mutated.
    """
    copied = {}
    for key in list(state_dict):
        tensor = state_dict.pop(key)
        if not (tensor.is_contiguous() and tensor.nbytes == tensor.untyped_storage().nbytes()):
            tensor = tensor.clone(memory_format=torch.contiguous_format)
        copied[key] = tensor
    return copied


def _get_hf_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert merged native weights to serializable Hugging Face tensors on the host."""
    # Move the merged tensors to host memory before the canonical-HF layout
    # conversion. ``to_hf`` allocates a full copy of the state dict on the
    # input device while the model stays resident for the whole export, so
    # converting on the model's device needs ~2x the model bytes there: a
    # 61 GiB bf16 model cannot export on a single 80 GiB GPU
    # (torch.OutOfMemoryError at 78.45 GiB). Conversion and serialization
    # are pure state-dict work; host memory is sized for the extra copy.
    # Copy each storage once so tied weights remain shared for HF serialization.
    state_dict = _to_host_preserving_sharing(state_dict)

    adapter = getattr(model, "state_dict_adapter", None)
    if adapter is not None:
        state_dict = adapter.to_hf(
            state_dict,
            exclude_key_regex=r".*_extra_state.*",
            quantization=False,
        )

    return _copy_views_to_own_storage(state_dict)


@torch.no_grad()
def export_peft_checkpoint(
    model: nn.Module,
    *,
    adapter_path: str | Path,
    output_dir: str | Path,
    merge_state_dict: Callable[[nn.Module], dict[str, torch.Tensor]],
    max_shard_size: int | str,
) -> Path:
    """Restore an adapter, merge its weights in native layout and write a Hugging Face checkpoint.

    Args:
        model: Unsharded base model with adapter modules installed.
        adapter_path: Directory containing the adapter weights.
        output_dir: Destination for model metadata and safetensors.
        merge_state_dict: Folds adapters in place and returns the native model state.
        max_shard_size: Maximum shard size in bytes or a Hugging Face size string.

    Returns:
        The output directory.
    """
    adapter_dir = Path(adapter_path)
    adapter_weights = adapter_dir / "adapter_model.safetensors"
    if not adapter_weights.is_file():
        raise FileNotFoundError(f"AutoModel PEFT weights not found at {adapter_weights}")

    config = getattr(model, "config", None)
    if config is None or not callable(getattr(config, "save_pretrained", None)):
        raise ValueError("The model config must provide save_pretrained() for Hugging Face export")

    checkpointer = CheckpointingConfig(is_peft=True, save_consolidated=False).build(0, 0, 0)
    try:
        checkpointer.load_model(model, str(adapter_dir))
    finally:
        checkpointer.close()

    model.eval()
    state_dict = _get_hf_state_dict(model, merge_state_dict(model))
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    # Use the checkpoint metadata path so dequantized weights do not retain
    # stale quantization settings. Only public HF assets reach the output.
    metadata = ConsolidatedHFAddon()
    with TemporaryDirectory() as metadata_dir:
        metadata.pre_save(
            model_state=ModelState(model),
            hf_metadata_dir=metadata_dir,
            fqn_to_file_index_mapping={},
            original_model_path=None,
        )
        metadata.post_save(consolidated_path=str(destination), hf_metadata_path=metadata_dir)

    save_torch_state_dict(
        state_dict,
        destination,
        max_shard_size=max_shard_size,
        safe_serialization=True,
        shared_tensors_to_discard=getattr(model, "_tied_weights_keys", None),
    )
    return destination
