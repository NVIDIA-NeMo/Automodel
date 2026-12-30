# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

"""
Unroll training data with multiple positive documents into records with one supervised positive first.

This script takes training data where each question has multiple positive documents
and creates a new dataset where each (question, pos_doc[0]) pair becomes its own
record. The remaining known positives stay in pos_doc after the supervised positive
so hard-negative mining can exclude the full positive set. AutoModel retrieval
training uses pos_doc[0] by default; leave cycle_positive_docs disabled when
training on the expanded records.

Input Format:
    Expects NeMo Retriever training data format (train.json):

    {
        "corpus": {"path": "/path/to/corpus/"},
        "data": [
            {
                "question_id": "q0",
                "question": "...",
                "corpus_id": "corpus_name",
                "pos_doc": [{"id": "d1"}, {"id": "d2"}],
                "neg_doc": []
            }
        ]
    }

Output:
    Same format, but each record starts with a different supervised positive:
    {"question_id": "q0_0", "original_question_id": "q0", "pos_doc": [{"id": "d1"}, {"id": "d2"}]}
    {"question_id": "q0_1", "original_question_id": "q0", "pos_doc": [{"id": "d2"}, {"id": "d1"}]}

Usage:
    uv run python examples/retrieval/data_utils/unroll_pos_docs.py data/nv_pp_dd_sdg_train_eval/train.json
    uv run python examples/retrieval/data_utils/unroll_pos_docs.py \
        data/nv_pp_dd_sdg_train_eval/train.json \
        --output data/nv_pp_dd_sdg_train_eval/train_unrolled.json
    uv run python examples/retrieval/data_utils/unroll_pos_docs.py \
        data/nv_pp_dd_sdg_train_eval/train.json \
        --suffix _unrolled
"""

import argparse
import json
import logging
from pathlib import Path

if __package__:
    from .retrieval_json import JSONObject, JSONValue, get_doc_id, write_training_json
else:
    from retrieval_json import JSONObject, JSONValue, get_doc_id, write_training_json

logger = logging.getLogger(__name__)


def _drop_known_positives_from_negatives(neg_docs: list[JSONValue], pos_docs: list[JSONValue]) -> list[JSONValue]:
    """Remove any negative whose ID is already known to be positive."""
    pos_ids = {get_doc_id(doc) for doc in pos_docs}
    return [doc for doc in neg_docs if get_doc_id(doc) not in pos_ids]


def unroll_training_data(data: list[JSONObject]) -> list[dict[str, JSONValue]]:
    """
    Unroll training records with multiple positive docs into individual records.

    Each output row keeps one supervised positive first, while retaining sibling
    positives after it for false-negative filtering in downstream mining.

    Args:
        data: List of training records with potentially multiple pos_doc entries

    Returns:
        List of training records where each row has a different pos_doc[0]
    """
    unrolled = []
    existing_ids = {(record["corpus_id"], str(record["question_id"])) for record in data}

    for record in data:
        pos_docs = record.get("pos_doc", [])
        neg_docs = record.get("neg_doc", [])
        if not isinstance(pos_docs, list) or not isinstance(neg_docs, list):
            raise ValueError(f"Expected pos_doc and neg_doc lists for question {record['question_id']}")
        neg_docs = _drop_known_positives_from_negatives(neg_docs, pos_docs)

        if len(pos_docs) <= 1:
            # Arrow requires the same ID type as the generated question_ids.
            new_record = dict(record)
            new_record["question_id"] = str(record["question_id"])
            if "original_question_id" in record:
                new_record["original_question_id"] = str(record["original_question_id"])
            new_record["neg_doc"] = neg_docs
            unrolled.append(new_record)
        else:
            # Unroll into multiple records
            base_question_id = record["question_id"]

            for idx, pos_doc in enumerate(pos_docs):
                question_id = f"{base_question_id}_{idx}"
                key = (record["corpus_id"], question_id)
                if key in existing_ids:
                    raise ValueError(f"Expanded question_id {question_id!r} collides in corpus {key[0]!r}")
                existing_ids.add(key)
                ordered_pos_docs = [pos_doc] + [other_pos_doc for j, other_pos_doc in enumerate(pos_docs) if j != idx]
                new_record = {
                    **record,
                    "question_id": question_id,
                    "original_question_id": str(record.get("original_question_id", base_question_id)),
                    "pos_doc": ordered_pos_docs,
                    "neg_doc": neg_docs,
                }
                unrolled.append(new_record)

    return unrolled


def main() -> int:
    """Unroll a retrieval dataset and write one record per positive document."""
    parser = argparse.ArgumentParser(
        description="Unroll training data so each sibling positive is supervised first while preserving all positives"
    )
    parser.add_argument("input_file", type=str, help="Path to input training JSON file")
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Path to output JSON file. If not specified, uses input filename with '_unrolled' suffix",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="_unrolled",
        help="Suffix to add to input filename for output (default: '_unrolled')",
    )

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    input_path = Path(args.input_file)

    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        return 1

    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.parent / f"{input_path.stem}{args.suffix}{input_path.suffix}"

    if output_path.resolve() == input_path.resolve():
        parser.error("Output must differ from input_file; write a separate expanded copy")

    logger.info("Reading input: %s", input_path)

    with open(input_path, "r") as f:
        training_data = json.load(f)

    # Extract corpus info and data
    if not isinstance(training_data, dict):
        parser.error("Retrieval JSON must be an object")
    corpus_info = training_data.get("corpus", {})
    data = training_data.get("data")
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        parser.error("Retrieval JSON must contain a 'data' list of objects")

    original_count = len(data)

    logger.info("Original records: %s", original_count)

    # Unroll the data
    unrolled_data = unroll_training_data(data)

    unrolled_count = len(unrolled_data)

    logger.info("Total pos_doc entries: %s", sum(len(r.get("pos_doc", [])) for r in data))
    logger.info("Unrolled records: %s", unrolled_count)
    logger.info("Expansion ratio: %.2fx", unrolled_count / original_count if original_count else 0)

    # Create output structure
    output_data = {**training_data, "corpus": corpus_info, "data": unrolled_data}

    logger.info("Writing output: %s", output_path)

    write_training_json(output_data, input_path, output_path)

    logger.info("Done!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
