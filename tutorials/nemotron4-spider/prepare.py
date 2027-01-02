# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build training chats and ordered evaluation inputs from the same Spider schemas."""

import json
import random
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from nemo_automodel.components.datasets.vlm.datasets import make_spider_dataset


def main() -> None:
    """Write Spider conversations and the official evaluator's tab-separated gold file."""
    out = Path("data/spider")
    out.mkdir(parents=True, exist_ok=True)
    schemas = hf_hub_download(
        "richardr1126/spider-schema",
        "spider_schema_rows_v2.json",
        repo_type="dataset",
        revision="e383e6f78716d2e50db5e80f084ece642ecb150f",  # pragma: allowlist secret (public dataset revision)
    )
    for split, count in (("train", 7000), ("validation", 1034)):
        path = hf_hub_download(
            "xlangai/spider",
            f"spider/{split}-00000-of-00001.parquet",
            repo_type="dataset",
            revision="0c350918f3f29ec754f1181c65cdce76cd6c133c",  # pragma: allowlist secret (public dataset revision)
        )
        rows = make_spider_dataset(path_or_dataset=path, schema_dataset=schemas, split="train")
        if len(rows) != count:
            raise ValueError(f"Unexpected {split} size {len(rows)}")
        order = list(range(count))
        if split == "train":
            random.Random(42).shuffle(order)
        else:
            raw = load_dataset("parquet", data_files=path, split="train")
            with (out / "gold.txt").open("w", encoding="utf-8") as gold:
                for row in raw:
                    print(" ".join(row["query"].splitlines()), row["db_id"], sep="\t", file=gold)
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
            for index in order:
                messages = [
                    {"role": turn["role"], "content": turn["content"][0]["text"]}
                    for turn in rows[index]["conversation"]
                ]
                print(json.dumps({"messages": messages}, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    main()
