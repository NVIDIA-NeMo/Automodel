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

"""Audit mined retrieval negatives for common false-negative and score issues."""

import argparse
import json
import math
from pathlib import Path

if __package__:
    from .retrieval_json import JSONObject, JSONValue, get_doc_id, write_training_json
else:
    from retrieval_json import JSONObject, JSONValue, get_doc_id, write_training_json


def _score_state(doc: JSONValue) -> str:
    """Classify a mined document score as finite, missing, or non-finite."""
    if not isinstance(doc, dict) or "score" not in doc:
        return "missing"
    raw_score = doc["score"]
    if not isinstance(raw_score, (str, int, float)):
        return "non_finite"
    try:
        score = float(raw_score)
    except (OverflowError, ValueError):
        return "non_finite"
    return "finite" if math.isfinite(score) else "non_finite"


def _audit_records(
    records: list[JSONValue],
    *,
    drop_invalid_negatives: bool = False,
    max_findings: int = 20,
    min_negatives: int = 0,
) -> tuple[dict[str, int], list[dict[str, JSONValue]], list[dict[str, JSONValue]]]:
    """Audit retrieval records and optionally drop invalid mined negatives.

    Args:
        records: Retrieval training records from the top-level ``data`` field.
        drop_invalid_negatives: Drop negatives that duplicate positives, duplicate
            another negative in the same row, or have a missing/non-finite score.
        max_findings: Maximum example findings to return.
        min_negatives: Minimum number of negatives each row must retain after optional cleanup.

    Returns:
        A tuple of ``(summary, cleaned_records, finding_examples)``.
    """
    summary = {
        "records": len(records),
        "negatives": 0,
        "rows_with_findings": 0,
        "missing_positive_score": 0,
        "non_finite_positive_score": 0,
        "negative_is_known_positive": 0,
        "duplicate_negative": 0,
        "missing_negative_score": 0,
        "non_finite_negative_score": 0,
        "rows_with_too_few_negatives": 0,
        "dropped_negatives": 0,
        "total_findings": 0,
    }
    cleaned_records = []
    findings = []

    for row_idx, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Record {row_idx} must be an object")
        pos_docs = record.get("pos_doc", [])
        neg_docs = record.get("neg_doc", [])
        if not isinstance(pos_docs, list) or not isinstance(neg_docs, list):
            raise ValueError(f"Record {row_idx} must have lists for pos_doc and neg_doc")
        pos_ids = {get_doc_id(doc) for doc in pos_docs}
        seen_neg_ids = set()
        retained_neg_ids = set()
        cleaned_negatives = []
        row_has_findings = False

        for pos_doc in pos_docs:
            pos_id = get_doc_id(pos_doc)
            score_state = _score_state(pos_doc)
            if score_state == "missing":
                summary["missing_positive_score"] += 1
                row_has_findings = True
                _append_finding(
                    findings, max_findings, row_idx, record, pos_id, "missing_positive_score", doc_role="positive"
                )
            elif score_state == "non_finite":
                summary["non_finite_positive_score"] += 1
                row_has_findings = True
                _append_finding(
                    findings, max_findings, row_idx, record, pos_id, "non_finite_positive_score", doc_role="positive"
                )

        for neg_doc in neg_docs:
            summary["negatives"] += 1
            neg_id = get_doc_id(neg_doc)
            should_drop = False

            if neg_id in pos_ids:
                summary["negative_is_known_positive"] += 1
                should_drop = True
                row_has_findings = True
                _append_finding(findings, max_findings, row_idx, record, neg_id, "negative_is_known_positive")

            if neg_id in seen_neg_ids:
                summary["duplicate_negative"] += 1
                should_drop = should_drop or neg_id in retained_neg_ids
                row_has_findings = True
                _append_finding(findings, max_findings, row_idx, record, neg_id, "duplicate_negative")
            seen_neg_ids.add(neg_id)

            score_state = _score_state(neg_doc)
            if score_state == "missing":
                summary["missing_negative_score"] += 1
                should_drop = True
                row_has_findings = True
                _append_finding(findings, max_findings, row_idx, record, neg_id, "missing_negative_score")
            elif score_state == "non_finite":
                summary["non_finite_negative_score"] += 1
                should_drop = True
                row_has_findings = True
                _append_finding(findings, max_findings, row_idx, record, neg_id, "non_finite_negative_score")

            if drop_invalid_negatives and should_drop:
                summary["dropped_negatives"] += 1
                continue
            retained_neg_ids.add(neg_id)
            cleaned_negatives.append(neg_doc)

        if len(cleaned_negatives) < min_negatives:
            summary["rows_with_too_few_negatives"] += 1
            row_has_findings = True
            _append_finding(findings, max_findings, row_idx, record, None, "too_few_negatives")

        if row_has_findings:
            summary["rows_with_findings"] += 1
        cleaned_record = dict(record)
        cleaned_record["neg_doc"] = cleaned_negatives
        cleaned_records.append(cleaned_record)

    summary["total_findings"] = (
        summary["missing_positive_score"]
        + summary["non_finite_positive_score"]
        + summary["negative_is_known_positive"]
        + summary["duplicate_negative"]
        + summary["missing_negative_score"]
        + summary["non_finite_negative_score"]
        + summary["rows_with_too_few_negatives"]
    )
    return summary, cleaned_records, findings


def _append_finding(
    findings: list[dict[str, JSONValue]],
    max_findings: int,
    row_idx: int,
    record: JSONObject,
    doc_id: str | None,
    issue: str,
    *,
    doc_role: str = "negative",
) -> None:
    """Append a compact finding example up to the configured limit."""
    if len(findings) >= max_findings:
        return
    id_key = "positive_id" if doc_role == "positive" else "negative_id"
    finding = {
        "row": row_idx,
        "question_id": record.get("question_id"),
        id_key: doc_id,
        "issue": issue,
    }
    if "original_question_id" in record:
        finding["original_question_id"] = record["original_question_id"]
    findings.append(finding)


def audit_training_data(
    training_data: JSONObject,
    *,
    drop_invalid_negatives: bool = False,
    max_findings: int = 20,
    min_negatives: int = 0,
) -> tuple[dict[str, int], dict[str, JSONValue], list[dict[str, JSONValue]]]:
    """Audit the scored documents in a retrieval dataset.

    Args:
        training_data: Retrieval JSON object with a list of records in ``data``.
        drop_invalid_negatives: Remove known positives, repeated negatives and
            negatives with missing or non-finite scores from the returned copy.
        max_findings: Maximum number of example findings to return.
        min_negatives: Required number of negatives per row after optional cleanup.

    Returns:
        A tuple of finding counts, a copy of the dataset with the processed
        records and example findings. Counts include issues detected before cleanup.

    Raises:
        ValueError: The data or document lists are malformed or an ID is missing.

    Example:
        >>> data = {"data": [{"neg_doc": [{"id": "d1"}, {"id": "d2", "score": 0.4}]}]}
        >>> summary, cleaned, findings = audit_training_data(data, drop_invalid_negatives=True)
        >>> summary["dropped_negatives"], cleaned["data"][0]["neg_doc"]
        (1, [{'id': 'd2', 'score': 0.4}])
    """
    records = training_data.get("data")
    if not isinstance(records, list):
        raise ValueError("Retrieval JSON must contain a 'data' list")
    summary, cleaned_records, findings = _audit_records(
        records,
        drop_invalid_negatives=drop_invalid_negatives,
        max_findings=max_findings,
        min_negatives=min_negatives,
    )
    cleaned_training_data = dict(training_data)
    cleaned_training_data["data"] = cleaned_records
    return summary, cleaned_training_data, findings


def main() -> int:
    """Run the mined-negative audit CLI."""
    parser = argparse.ArgumentParser(description="Audit mined retrieval negatives before reusing them for training")
    parser.add_argument("input_file", type=str, help="Path to mined retrieval JSON")
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Optional path to write a cleaned retrieval JSON",
    )
    parser.add_argument(
        "--drop-invalid-negatives",
        action="store_true",
        help=(
            "Drop negatives that are known positives, duplicate row negatives, or have missing/non-finite scores. "
            "When used with --output, the exit code is based on the cleaned output."
        ),
    )
    parser.add_argument("--max-findings", type=int, default=20, help="Maximum finding examples to print")
    parser.add_argument(
        "--min-negatives",
        type=int,
        default=0,
        help="Require at least this many negatives per row after optional cleanup.",
    )
    parser.add_argument(
        "--allow-findings",
        action="store_true",
        help="Exit with status 0 even when the audit reports findings",
    )
    args = parser.parse_args()
    if args.min_negatives < 0:
        parser.error("--min-negatives must be non-negative")

    input_path = Path(args.input_file)
    if args.output is not None and Path(args.output).resolve() == input_path.resolve():
        parser.error("--output must differ from input_file; write a separate cleaned copy")
    with open(input_path, "r") as f:
        training_data = json.load(f)

    if not isinstance(training_data, dict) or not isinstance(training_data.get("data"), list):
        parser.error("Retrieval JSON must contain a 'data' list")

    summary, cleaned_training_data, findings = audit_training_data(
        training_data,
        drop_invalid_negatives=args.drop_invalid_negatives,
        max_findings=args.max_findings,
        min_negatives=args.min_negatives,
    )

    exit_summary = summary
    payload = {"summary": summary, "findings": findings}
    if args.output is not None:
        output_path = Path(args.output)
        write_training_json(cleaned_training_data, input_path, output_path)

        if args.drop_invalid_negatives:
            remaining_summary, _, remaining_findings = audit_training_data(
                cleaned_training_data,
                drop_invalid_negatives=False,
                max_findings=args.max_findings,
                min_negatives=args.min_negatives,
            )
            payload["remaining_summary"] = remaining_summary
            payload["remaining_findings"] = remaining_findings
            exit_summary = remaining_summary

    print(json.dumps(payload, indent=2))

    return 1 if exit_summary["total_findings"] and not args.allow_findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
