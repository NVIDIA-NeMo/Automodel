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

"""Run the pinned Spider evaluator with read-only SQLite inside the score sandbox."""

import json
import runpy
import sqlite3
import sys
import time
from contextlib import closing
from importlib import import_module
from pathlib import Path

DB_ROOT = Path("/database")
EVALUATOR = Path("/evaluator")
READ_ACTIONS = {sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE}
UNSAFE_FUNCTIONS = {"load_extension", "readfile", "writefile", "fts3_tokenizer"}
original_connect = sqlite3.connect
# The pinned archive contains multiple test instances per development schema.
# Upstream silently scores whatever subset of these files it finds.
INSTANCE_COUNTS = {
    "battle_death": 28,
    "car_1": 60,
    "concert_singer": 32,
    "course_teach": 25,
    "cre_Doc_Template_Mgt": 25,
    "dog_kennels": 48,
    "employee_hire_evaluation": 27,
    "flight_2": 56,
    "museum_visit": 35,
    "network_1": 29,
    "orchestra": 28,
    "pets_1": 27,
    "poker_player": 31,
    "real_estate_properties": 32,
    "singer": 26,
    "student_transcripts_tracking": 55,
    "tvshow": 25,
    "voter_1": 27,
    "world_1": 46,
    "wta_1": 33,
}


def authorize(action: int, arg1: str | None, arg2: str | None, database: str | None, trigger: str | None) -> int:
    """Allow read-only SQL and the schema introspection used by upstream."""
    if action in READ_ACTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() not in UNSAFE_FUNCTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and arg1 == "table_info":
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def connect(filename: str) -> sqlite3.Connection:
    """Open a suite DB and interrupt queries that exceed the upstream 60-second limit."""
    path = Path(filename).resolve(strict=True)
    if not path.is_relative_to(DB_ROOT) or path.suffix != ".sqlite":
        raise ValueError("Expected a SQLite database inside the test suite")
    conn = original_connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA trusted_schema=OFF")
    conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 64 * 1024 * 1024)
    conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    conn.set_authorizer(authorize)
    deadline = time.monotonic() + 60
    conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 10000)
    return conn


def check_instances(db_id: str) -> None:
    """Reject incomplete test suites before evaluating a prediction."""
    if db_id not in INSTANCE_COUNTS:
        raise ValueError(f"Unknown Spider development database {db_id!r}")
    directory = DB_ROOT / db_id
    expected = INSTANCE_COUNTS[db_id]
    actual = sum(path.is_file() and path.suffix == ".sqlite" for path in directory.iterdir())
    if not (directory / f"{db_id}.sqlite").is_file() or actual != expected:
        raise ValueError(f"Expected the original and all variants for {db_id} ({expected} files), found {actual}")


def report_executability() -> int:
    """Report which predictions return a complete result on their original database."""
    errors = {}
    checked = set()
    successful = []
    count = 0
    with Path("/gold").open() as gold, Path("/pred").open() as predictions:
        for index, (reference, statement) in enumerate(zip(gold, predictions, strict=True)):
            db_id = reference.rstrip("\n").split("\t")[1]
            if db_id not in checked:
                check_instances(db_id)
                checked.add(db_id)
            filename = DB_ROOT / db_id / f"{db_id}.sqlite"
            with closing(connect(str(filename))) as connection:
                # Some wta_1 player names contain invalid UTF-8. Executability needs only SQLite's rows.
                connection.text_factory = bytes
                try:
                    cursor = connection.execute(statement)
                    if cursor.description is not None:
                        for _ in cursor:
                            pass
                        successful.append(index)
                    else:
                        errors[index] = "No result columns"
                except sqlite3.Error as exc:
                    errors[index] = str(exc)
            count += 1
    print(
        json.dumps(
            {
                "executable": len(successful),
                "total": count,
                "executable_indices_zero_based": successful,
                "errors_zero_based": errors,
            }
        ),
        flush=True,
    )
    return count


if __name__ == "__main__":
    expected = report_executability()
    sqlite3.connect = connect
    sys.path.insert(0, str(EVALUATOR))
    # Keep upstream's decisions so two runs can be compared question by question.
    evaluator = import_module("exec_eval")
    evaluate_one = evaluator.eval_exec_match
    matches: list[int] = []

    def record_match(**kwargs: str | bool) -> int:
        """Return the original scorer's verdict unchanged."""
        verdict = evaluate_one(**kwargs)
        matches.append(verdict)
        return verdict

    evaluator.eval_exec_match = record_match
    runpy.run_path(str(EVALUATOR / "evaluation.py"), run_name="__main__")

    if len(matches) != expected:
        raise ValueError(f"Scored {len(matches)} questions, expected {expected}")
    indices = [index for index, verdict in enumerate(matches) if verdict]
    print(json.dumps({"correct": len(indices), "total": expected, "correct_indices_zero_based": indices}))
