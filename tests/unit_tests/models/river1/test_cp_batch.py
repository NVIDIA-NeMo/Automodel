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

from unittest.mock import Mock

import pytest
import torch

from nemo_automodel.components.datasets.utils import neat_packed_collater, packed_sequence_thd_collater
from nemo_automodel.components.distributed.thd_utils import process_input_for_thd
from nemo_automodel.components.models.common.packing import PackingCapabilities
from nemo_automodel.components.models.river1.cp import prepare_cp_inputs

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("layout", ["neat", "thd_rows", "thd_flat"])
def test_documents_keep_global_identity_across_rank_boundary(layout):
    # Document B begins on rank 0 and continues onto rank 1.
    ids = [1, 2, 0, 3, 4, 5, 6]
    labels = ids.copy()
    positions = [0, 1, 2, 0, 1, 2, 3]
    row = dict(input_ids=ids, labels=labels, position_ids=positions)
    if layout == "neat":
        batch = neat_packed_collater(
            [{**row, "attention_mask": [1, 1, 0, 2, 2, 2, 2]}], packing=PackingCapabilities("block_causal")
        )
        # Only the dense mask carries document boundaries.
        del batch["_packed_seq_ids"], batch["position_ids"]
    else:
        batch = packed_sequence_thd_collater([{**row, "seq_lens": [2, 4], "seq_lens_padded": [3, 4]}])
        if layout == "thd_flat":
            batch = process_input_for_thd(batch)
    batch["loss_mask"] = torch.ones_like(batch["input_ids"])
    sharder = prepare_cp_inputs(batch)["cp_sharder"]
    outputs = []
    for rank in range(2):
        mesh = Mock()
        mesh.size.return_value = 2
        mesh.get_local_rank.return_value = rank
        _, output, shard_layout = sharder.shard_batch(mesh, None, batch.copy(), padding_token_id=9)
        assert (shard_layout.original_seq_len, shard_layout.padded_seq_len) == (7, 8)
        assert set(output) == {"input_ids", "labels", "river_doc_ids", "position_ids", "padding_mask", "loss_mask"}
        assert all(item.shape == (1, 4) for item in output.values())
        outputs.append(output)
    full = {k: torch.cat([out[k] for out in outputs], dim=1)[0].tolist() for k in outputs[0]}
    assert full["input_ids"] == [*ids, 9]
    assert full["labels"] == [1, 2, -100, 3, 4, 5, 6, -100]
    assert full["padding_mask"] == [False, False, True, False, False, False, False, True]
    assert full["loss_mask"] == [1, 1, 0, 1, 1, 1, 1, 0]
    assert full["river_doc_ids"][:7] == [0, 0, 1, 2, 2, 2, 2]
    assert full["river_doc_ids"][7] > full["river_doc_ids"][6]
    assert full["position_ids"][3:7] == [0, 1, 2, 3]


def test_cumulative_offsets_without_padding_mask_exclude_physical_padding():
    ids = torch.arange(8)
    batch = {
        "input_ids": ids,
        "labels": ids.clone(),
        "loss_mask": torch.ones_like(ids),
        "cu_seqlens": torch.tensor([0, 2, 4]),
        "cu_seqlens_padded": torch.tensor([0, 4, 8]),
    }
    sharder = prepare_cp_inputs(batch)["cp_sharder"]
    outputs = []
    for rank in range(2):
        mesh = Mock()
        mesh.size.return_value = 2
        mesh.get_local_rank.return_value = rank
        _, output, _ = sharder.shard_batch(mesh, None, batch.copy())
        outputs.append(output)
    full = {key: torch.cat([out[key] for out in outputs], dim=1)[0].tolist() for key in outputs[0]}
    assert full["labels"] == [0, 1, -100, -100, 4, 5, -100, -100]
    assert full["loss_mask"] == [1, 1, 0, 0, 1, 1, 0, 0]
    assert full["padding_mask"] == [False, False, True, True, False, False, True, True]
    assert full["river_doc_ids"] == [0, 0, 1, 1, 2, 2, 3, 3]
