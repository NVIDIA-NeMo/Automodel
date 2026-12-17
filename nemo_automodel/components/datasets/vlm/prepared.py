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

"""Image-text rows tokenized and preprocessed before training, read from disk."""

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from datasets import load_from_disk


class PreparedImageTextSample(TypedDict):
    """One tokenized row with its image, in the layout the VLM packer reads."""

    input_ids: torch.Tensor
    """Token IDs of shape [tokens], not shifted."""
    attention_mask: torch.Tensor
    """Ones of shape [tokens]."""
    labels: torch.Tensor
    """Token IDs of shape [tokens] with -100 on unsupervised tokens, not shifted."""
    pixel_values: torch.Tensor
    """Preprocessed pixels of shape [1, 3, height, width]."""
    image_sizes: torch.Tensor
    """Integer tensor of shape [1, 2] with the height and width in pixels."""
    _text_tokens: int
    """Number of tokens of the row, which the packer plans the packs with."""


class PreparedImageTextDataset(torch.utils.data.Dataset):
    """Rows of one image and one tokenized conversation each, written by a preparation script.

    The directory holds two datasets saved with ``save_to_disk``: ``rows`` with ``input_ids``, ``labels``,
    ``image`` (index into ``images``) and ``_text_tokens`` (the row length), and ``images`` with ``pixel_values``
    (float32 bytes of [3, height, width]), ``height`` and ``width``. Samples need no processor: the VLM
    dataloader passes them to the packer as they are.
    """

    yields_tokenized_samples = True

    def __init__(self, path: str | Path) -> None:
        self.rows = load_from_disk(str(Path(path) / "rows"))
        images = load_from_disk(str(Path(path) / "images"))
        self.sizes = list(zip(images["height"], images["width"]))
        # The Arrow column stays memory-mapped: a sample's pixels are read from disk when a pack copies them, not
        # when the packer asks every row for its length.
        self.pixels = images.data.column("pixel_values")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> PreparedImageTextSample:
        row = self.rows[index]
        height, width = self.sizes[row["image"]]
        with warnings.catch_warnings():
            # The memory map is read-only; nothing writes to the tensor.
            warnings.simplefilter("ignore", UserWarning)
            pixels = torch.from_numpy(np.frombuffer(self.pixels[row["image"]].as_buffer(), dtype=np.float32))
        input_ids = torch.tensor(row["input_ids"], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": torch.tensor(row["labels"], dtype=torch.long),
            "pixel_values": pixels.view(1, 3, height, width),
            "image_sizes": torch.tensor([[height, width]], dtype=torch.long),
            "_text_tokens": row["_text_tokens"],
        }


@dataclass
class PreparedImageTextDatasetConfig:
    """Construction-time configuration for :class:`PreparedImageTextDataset`."""

    path: str
    """Directory written by the preparation script."""

    def build(self) -> PreparedImageTextDataset:
        """Open the prepared rows and images."""
        return PreparedImageTextDataset(self.path)
