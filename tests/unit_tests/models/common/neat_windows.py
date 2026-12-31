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


"""Small real collator batches for packed window regressions."""

import torch

from nemo_automodel.components.datasets.utils import neat_packed_collater
from nemo_automodel.components.models.common.packing import configure_packing_for_models
from nemo_automodel.components.utils.model_utils import filter_forward_kwargs


def packed_batch(model: torch.nn.Module, splits: tuple[int, ...] = (10,)) -> dict[str, torch.Tensor]:
    """Collate two documents and a padding token per row with the model's packing contract."""
    contract = configure_packing_for_models([model])
    batch = neat_packed_collater(
        [
            {
                "input_ids": list(range(1, 22)) + [0],
                "labels": [-100] * 22,
                "position_ids": [*range(split), *range(21 - split), 0],
                "attention_mask": [1] * split + [2] * (21 - split) + [0],
            }
            for split in splits
        ],
        packing=contract,
    )
    batch.pop("labels")
    return filter_forward_kwargs(model, batch)


def assert_neat_matches_documents(model: torch.nn.Module) -> None:
    """Compare each valid logit with the same model on isolated, unpadded documents."""
    splits = (10, 11)
    batch = packed_batch(model, splits)
    mask = batch["attention_mask"].clone()
    packed = model(**batch, use_cache=False).logits
    assert torch.equal(batch["attention_mask"], mask)
    with torch.no_grad():
        for row, split in enumerate(splits):
            for doc in (slice(0, split), slice(split, 21)):
                tokens = batch["input_ids"][row : row + 1, doc]
                alone = model(input_ids=tokens, use_cache=False).logits
                assert alone.abs().max() > 1e-4
                torch.testing.assert_close(packed[row : row + 1, doc], alone, rtol=1e-4, atol=1e-5)
    assert packed.isfinite().all()
    packed.square().mean().backward()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
