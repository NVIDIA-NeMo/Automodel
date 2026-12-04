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

"""Native GS1 training lines as single-question SystemOne records.

A native line is ``{"request": {"state", "questions", optional "id"}, "targets": {question_id: {"candidate_ids",
"distribution"}}}``. Its request is a SystemOne request, so a record keeps the state and question unchanged and adds
the target distribution as ``soft_labels``.
"""

from __future__ import annotations

import math
from typing import Any

MAX_CANDIDATES = 255


def contains_media(state: Any) -> bool:
    """Whether a request state holds image or video blocks (top-level list items only, as the GS1 compiler reads it).

    Args:
        state: The ``state`` of a request.

    Returns:
        ``True`` for a list state with an ``{"type": "image"}`` or ``{"type": "video"}`` item.
    """
    return isinstance(state, list) and any(
        isinstance(item, dict) and item.get("type") in ("image", "video") for item in state
    )


def candidate_ids(question: dict[str, Any]) -> list[str]:
    """Candidate IDs of a question, in the order the GS1 compiler gives them.

    Args:
        question: One question of a request.

    Returns:
        The choice criteria keys, ``["false", "true"]`` for ``noul``, or ``"0".."K-1"`` for ``score``.

    Raises:
        ValueError: If the question type is unsupported or its criteria are malformed.
    """
    kind = question.get("type")
    criteria = question.get("criteria")
    if kind == "choice" and isinstance(criteria, dict):
        return list(criteria)
    if kind == "noul":
        return ["false", "true"]
    if kind == "score" and isinstance(criteria, list):
        return [str(index) for index in range(len(criteria))]
    raise ValueError(f"unsupported or malformed GS1 question type: {kind!r}")


def convert_gs1_line(line: dict[str, Any], number: int = 0) -> list[dict[str, Any]]:
    """Convert one native GS1 training line into single-question SystemOne records.

    Args:
        line: A native line (see the module docstring).
        number: Line number, used for the record IDs when the request has no ``id``.

    Returns:
        One record per question, with ID ``"<request id>/<question id>"``: the request's state and that question, its
        target distribution as ``soft_labels``, and the most probable candidate as its ``answers`` entry. The answer is
        used only by metrics and validation selection; with ``loss.soft_label_kl_weight: 0`` the soft labels replace it
        in the loss.

    Raises:
        ValueError: If the state is null (not a GS1 request), the targets do not name exactly the request's questions
            and each question's candidates, or a distribution is not finite, nonnegative and normalized.
    """
    request = line["request"]
    questions = request["questions"]
    targets = line["targets"]
    if request["state"] is None:
        raise ValueError("a GS1 request state must be text, an object or a list, not null")
    if not isinstance(questions, dict) or set(questions) != set(targets):
        raise ValueError("GS1 question IDs must match target IDs")
    request_id = str(request.get("id", f"line-{number}"))
    records = []
    for question_id, question in questions.items():
        target = targets[question_id]
        ids = [str(candidate) for candidate in target["candidate_ids"]]
        values = [float(value) for value in target["distribution"]]
        if len(ids) != len(values) or sorted(ids) != sorted(candidate_ids(question)):
            raise ValueError(f"question {question_id!r}: targets must name each candidate once, with one probability")
        if any(not math.isfinite(value) or value < 0 for value in values) or not math.isclose(
            sum(values), 1.0, rel_tol=0, abs_tol=1e-6
        ):
            raise ValueError(
                f"question {question_id!r}: the target distribution must be finite, nonnegative and sum to 1"
            )
        soft_labels = dict(zip(ids, values, strict=True))
        records.append(
            {
                "id": f"{request_id}/{question_id}",
                "state": request["state"],
                "questions": {question_id: question},
                "answers": {question_id: max(ids, key=soft_labels.__getitem__)},
                "soft_labels": {question_id: soft_labels},
            }
        )
    return records
