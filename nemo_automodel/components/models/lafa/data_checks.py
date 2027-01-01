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

"""Refuse the data settings that would train Lafa wrongly without any error.

Lafa learns the tokens its ``loss_mask`` marks, in blocks of ``bd_size`` positions. The settings refused here mark
tokens the model should not learn (role headers, padding), leave a block half filled, or put several conversations in
one row, which Lafa's attention mask does not keep apart. The functions take plain values, since model code does not
import datasets or recipes.
"""

from __future__ import annotations

from collections.abc import Sequence


def check_lafa_data_settings(
    *,
    block_size: int,
    pad_block_size: int | None,
    supervise_padding: bool,
    pad_seq_len_divisible: int | None,
    seq_length: int | None,
    packed_loaders: Sequence[str],
    header_supervising_datasets: Sequence[str],
) -> None:
    """Refuse data settings that would mistrain Lafa.

    Args:
        block_size: The model's ``bd_size``.
        pad_block_size: ``dllm.pad_block_size``, or None.
        supervise_padding: ``dllm.supervise_padding``.
        pad_seq_len_divisible: ``dllm.pad_seq_len_divisible``, or None.
        seq_length: ``dataset.seq_length``, the collator's length cap, or None.
        packed_loaders: The names of the data loaders that emit packed rows.
        header_supervising_datasets: The names of the chat datasets built without ``mask_generation_prompt``.

    Raises:
        ValueError: Listing every setting that is refused.
    """
    problems = []
    if header_supervising_datasets:
        problems.append(
            f"Set `mask_generation_prompt: true` on the {', '.join(header_supervising_datasets)} dataset: without it "
            "the chat template's role headers are learned as part of the answer."
        )
    if pad_block_size is not None:
        problems.append(
            "Remove `dllm.pad_block_size`: it appends supervised end-of-sequence tokens to every answer. Lafa's losses "
            "skip a block that is only partly answer."
        )
    if supervise_padding:
        problems.append("Set `dllm.supervise_padding: false`: Lafa must not learn padding.")
    if pad_seq_len_divisible is None or pad_seq_len_divisible % block_size:
        problems.append(
            f"Set `dllm.pad_seq_len_divisible` to a multiple of bd_size ({block_size}), got {pad_seq_len_divisible}: "
            "a batch's length must divide into blocks."
        )
    if seq_length is not None and seq_length % block_size:
        problems.append(
            f"Set `dataset.seq_length` to a multiple of bd_size ({block_size}), got {seq_length}: the collator cuts "
            "batches to it after padding them."
        )
    if packed_loaders:
        problems.append(
            f"Turn sequence packing off for the {', '.join(packed_loaders)} data: Lafa's attention mask does not keep "
            "the conversations of a packed row apart."
        )
    if problems:
        raise ValueError("Lafa cannot train with these data settings:\n  " + "\n  ".join(problems))
