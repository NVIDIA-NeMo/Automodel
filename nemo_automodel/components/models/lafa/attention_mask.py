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
#
# Provenance: the masking rules are adapted from large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at
# commit 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   src/lafa/attention.py (create_packed_attention_mask, lines 7-83, with block_causal and noisy_causal off)

"""Dense attention mask for Lafa's packed ``[clean | noisy]`` training sequence.

A Lafa training forward packs two copies of a length-``L`` sequence into one of length ``2L``: the clean tokens,
then their noisy copies. Positions are split into blocks of ``block_size`` (the last block is shorter when ``L`` is not
a multiple of it). Query position ``q`` may attend to key position ``k`` when:

- both are clean and ``k <= q`` (the clean half is causal);
- ``q`` is noisy, ``k`` is clean, and ``k`` lies in a block before ``q``'s block (the clean prefix);
- both are noisy and in the same block (bidirectional within the block).

Clean positions never attend to noisy ones.
"""

import torch


def create_lafa_packed_attention_mask(
    seq_len: int,
    block_size: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build the additive attention mask for the packed ``[clean | noisy]`` sequence.

    Args:
        seq_len: Length ``L`` of one copy; the packed sequence has length ``2L``.
        block_size: Lafa block size (``flow_config.bd_size``).
        device: Device of the mask.
        dtype: Dtype of the mask, typically the model's.

    Returns:
        Tensor of shape [1, 1, 2 * seq_len, 2 * seq_len], ``0`` where the query (row) may attend to the key (column)
        and ``-inf`` elsewhere, for eager and SDPA attention.

    Raises:
        ValueError: If ``seq_len`` or ``block_size`` is below 1.
    """
    if seq_len < 1:
        raise ValueError(f"Lafa attention mask needs seq_len of at least 1, got {seq_len}.")
    if block_size < 1:
        raise ValueError(f"Lafa attention mask needs block_size of at least 1, got {block_size}.")

    position = torch.arange(seq_len, device=device)
    block = position // block_size
    query_block, key_block = block[:, None], block[None, :]

    clean_to_clean = position[None, :] <= position[:, None]
    clean_to_noisy = torch.zeros_like(clean_to_clean)
    noisy_to_clean = key_block < query_block
    noisy_to_noisy = key_block == query_block
    visible = torch.cat(
        [torch.cat([clean_to_clean, clean_to_noisy], dim=1), torch.cat([noisy_to_clean, noisy_to_noisy], dim=1)],
        dim=0,
    )

    zero = torch.zeros((), device=device, dtype=dtype)
    blocked = torch.full((), float("-inf"), device=device, dtype=dtype)
    return torch.where(visible, zero, blocked)[None, None]
