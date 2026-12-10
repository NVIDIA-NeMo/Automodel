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

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from nemo_automodel.components.datasets.decision.gs1 import contains_media, convert_gs1_line
from nemo_automodel.components.datasets.decision.records import question_targets, validate_record

pytestmark = pytest.mark.cpu_only


def _line(state="state", request_id=None):
    request = {
        "state": state,
        "questions": {
            "decision": {"type": "choice", "instructions": "Choose one.", "criteria": {"a": "Option A", "b": "B"}},
            "flag": {"type": "noul", "instructions": "Escalate?"},
        },
    }
    if request_id is not None:
        request["id"] = request_id
    return {
        "request": request,
        "targets": {
            "decision": {"candidate_ids": ["b", "a"], "distribution": [0.25, 0.75]},
            "flag": {"candidate_ids": ["false", "true"], "distribution": [0.6, 0.4]},
        },
    }


def test_each_question_becomes_a_valid_record_with_its_distribution_as_soft_labels():
    records = convert_gs1_line(_line(request_id="req-7"), number=3)
    for record in records:
        validate_record(record)
    assert [record["id"] for record in records] == ["req-7/decision", "req-7/flag"]
    decision, flag = records
    assert decision["state"] == "state" and list(decision["questions"]) == ["decision"]
    assert decision["soft_labels"] == {"decision": {"b": 0.25, "a": 0.75}}
    assert decision["answers"] == {"decision": "a"} and flag["answers"] == {"flag": "false"}
    # The shared targets align the distribution with the compiler's candidate order by identity.
    (target,) = question_targets(decision, {"decision": ["a", "b"]})
    assert target.soft_labels == pytest.approx((0.75, 0.25)) and target.label == 0


def test_records_without_a_request_id_use_the_line_number():
    assert convert_gs1_line(_line(), number=12)[0]["id"] == "line-12/decision"


@pytest.mark.parametrize(
    "targets, message",
    [
        (
            {
                "decision": {"candidate_ids": ["a", "b"], "distribution": [0.5, 0.5]},
                "extra": {"candidate_ids": ["a", "b"], "distribution": [0.5, 0.5]},
            },
            "question IDs",
        ),
        ({"decision": {"candidate_ids": ["a", "c"], "distribution": [0.5, 0.5]}}, "each candidate once"),
        ({"decision": {"candidate_ids": ["a", "a"], "distribution": [0.5, 0.5]}}, "each candidate once"),
        ({"decision": {"candidate_ids": ["a", "b"], "distribution": [0.5]}}, "each candidate once"),
        ({"decision": {"candidate_ids": ["a", "b"], "distribution": [0.2, 0.2]}}, "sum to 1"),
        ({"decision": {"candidate_ids": ["a", "b"], "distribution": [1.5, -0.5]}}, "nonnegative"),
        ({"decision": {"candidate_ids": ["a", "b"], "distribution": [float("nan"), 1.0]}}, "finite"),
    ],
)
def test_targets_must_match_the_request(targets, message):
    line = _line()
    del line["request"]["questions"]["flag"]
    line["targets"] = targets
    with pytest.raises(ValueError, match=message):
        convert_gs1_line(line)


def test_a_null_state_is_not_a_gs1_request():
    with pytest.raises(ValueError, match="not null"):
        convert_gs1_line(_line(state=None))


@pytest.mark.parametrize(
    "question, message",
    [
        ({"type": "choice", "instructions": "Pick.", "criteria": ["x"]}, "choice criteria"),
        ({"type": "rank", "instructions": "Rank."}, "type must be one of"),
    ],
)
def test_questions_must_be_systemone_questions(question, message):
    line = _line()
    line["request"]["questions"]["decision"] = question
    with pytest.raises(ValueError, match=message):
        convert_gs1_line(line)


def test_media_filter_only_matches_top_level_state_blocks():
    assert contains_media([{"type": "image", "path": "x.png"}])
    assert contains_media([{"type": "video", "path": "x.mp4"}])
    assert not contains_media({"metadata": {"type": "image"}})
    assert not contains_media({"attachment_metadata": {"type": "image"}})
    assert not contains_media([{"type": ["billing", "refund"]}])


def test_prepare_script_samples_text_questions_like_the_former_loader(tmp_path):
    """Reservoir sampling over eligible questions in file order, seeded as ``load_gs1_examples`` was."""
    lines = [_line(state=f"state {i}", request_id=f"r{i}") for i in range(6)]
    lines[2]["request"]["state"] = [{"type": "image", "path": "x.png"}]  # media: never sampled
    lines[4]["request"]["questions"]["decision"]["criteria"] = {"only": "One option"}  # one candidate: never sampled
    lines[4]["targets"]["decision"] = {"candidate_ids": ["only"], "distribution": [1.0]}
    lines.append(_line(state=None, request_id="r6"))  # not a GS1 request: the former loader skipped it uncounted
    source = tmp_path / "native.jsonl"
    source.write_text("".join(json.dumps(line) + "\n" for line in lines) + "not json\n")
    output = tmp_path / "out" / "train.jsonl"
    script = Path(__file__).resolve().parents[3] / "examples" / "decision" / "prepare_gs1_data.py"
    result = subprocess.run(
        [sys.executable, str(script), "--input", str(source), "--output", str(output), "--max-questions", "4"],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(result.stdout)
    assert summary == {
        "eligible_questions": 9,
        "written": 4,
        "skipped_media_or_candidate_count": 3,
        "malformed_lines": 2,
    }
    written = [json.loads(line)["id"] for line in output.read_text().splitlines()]

    # The former loader's selection: same eligible order, same RNG calls.
    eligible = [f"r{i}/{q}" for i in range(6) for q in ("decision", "flag") if i != 2 and (i, q) != (4, "decision")]
    rng, selected = random.Random(42), []
    for seen, row in enumerate(eligible, 1):
        if len(selected) < 4:
            selected.append(row)
        elif (index := rng.randrange(seen)) < 4:
            selected[index] = row
    assert written == selected
