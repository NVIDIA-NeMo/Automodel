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

"""Convert native GS1 training JSONL into single-question SystemOne records for the decision recipe.

  uv run python examples/decision/prepare_gs1_data.py --input distribution-v4.5/train.jsonl \
      --output data/gs1/train.jsonl --max-questions 3000 --seed 42

Each native line is ``{"request": {"state", "questions"}, "targets": {question_id: {"candidate_ids",
"distribution"}}}``. Every text-only question with 2-255 candidates becomes one record whose ``soft_labels`` hold its
target distribution; ``--max-questions`` keeps a seeded reservoir sample of them (0 keeps all). Malformed lines are
reported and skipped.
"""

import argparse
import json
import random
import sys
from pathlib import Path

from nemo_automodel.components.datasets.decision.records import validate_record
from nemo_automodel.components.models.gs1.records import (
    MAX_CANDIDATES,
    candidate_ids,
    contains_media,
    convert_gs1_line,
)


def main() -> None:
    """Convert, validate and sample native GS1 questions; print a JSON summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="native GS1 JSONL")
    parser.add_argument("--output", required=True, help="SystemOne JSONL to write")
    parser.add_argument("--max-questions", type=int, default=3000, help="reservoir sample size; 0 keeps every question")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    selected: list[dict] = []
    eligible = media_or_size = malformed = 0
    with open(args.input, encoding="utf-8") as source:  # file iteration splits on "\n" only, unlike str.splitlines
        for number, text in enumerate(source, 1):
            if not text.strip():
                continue
            try:
                records = convert_gs1_line(json.loads(text), number)
                for record in records:
                    validate_record(record)
            except (ValueError, KeyError, TypeError) as error:
                malformed += 1
                print(f"{args.input}:{number}: skipped: {error}", file=sys.stderr)
                continue
            for record in records:
                (question,) = record["questions"].values()
                if contains_media(record["state"]) or not 2 <= len(candidate_ids(question)) <= MAX_CANDIDATES:
                    media_or_size += 1
                    continue
                eligible += 1
                if not args.max_questions or len(selected) < args.max_questions:
                    selected.append(record)
                else:
                    index = rng.randrange(eligible)
                    if index < args.max_questions:
                        selected[index] = record
    if len({record["id"] for record in selected}) != len(selected):
        raise SystemExit(f"{args.input}: request IDs must be unique")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as sink:
        for record in selected:
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = {
        "eligible_questions": eligible,
        "written": len(selected),
        "skipped_media_or_candidate_count": media_or_size,
        "malformed_lines": malformed,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
