# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the Spider tutorial's request, result format and SQLite guard."""

import io
import json
import runpy
import sqlite3
import subprocess
import urllib.request
from contextlib import closing
from pathlib import Path

import pytest

TUTORIAL = Path(__file__).resolve().parents[3] / "tutorials" / "nemotron4-spider"
pytestmark = pytest.mark.cpu_only


def test_only_the_user_turn_reaches_vllm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep each request free of the reference, including when a completion is empty or cut off."""
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data" / "spider"
    data.mkdir(parents=True)
    with (data / "validation.jsonl").open("w") as stream:
        for i in range(1034):
            messages = [{"role": "user", "content": str(i)}, {"role": "assistant", "content": f"SELECT {i}"}]
            print(json.dumps({"messages": messages}), file=stream)

    def respond(request: urllib.request.Request, *, timeout: int) -> io.BytesIO:
        payload = json.loads(request.data)
        (turn,) = payload["messages"]
        assert turn["role"] == "user" and payload["chat_template_kwargs"] == {"enable_thinking": False}
        assert payload["temperature"] == 0 and payload["max_tokens"] == 256
        i = int(turn["content"])
        answer = {0: "", 1: "SELECT 1", 2: "```sql\nSELECT 2\n```"}.get(i, f"select\n\t{i};")
        choice = {"message": {"content": answer}, "finish_reason": "length" if i == 1 else "stop"}
        return io.BytesIO(json.dumps({"choices": [choice]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", respond)
    monkeypatch.setattr("sys.argv", ["generate.py", "result"])
    runpy.run_path(str(TUTORIAL / "generate.py"), run_name="__main__")
    out = tmp_path / "result"
    lines = (out / "predictions.sql").read_text().splitlines()
    assert len(lines) == 1034
    assert lines[:3] == ["__invalid_prediction__"] * 3
    assert lines[-1].split() == ["select", "1033;"]
    assert json.loads((out / "counts.json").read_text()) == {
        "questions": 1034,
        "normalized_matches": 1031,
        "truncated": 1,
    }


def test_one_line_format_cannot_change_sql_semantics() -> None:
    """Keep SQL after a line comment from disappearing during serialization."""
    prediction = runpy.run_path(str(TUTORIAL / "generate.py"))["_prediction"]
    for answer in ("SELECT 1 -- comment\nFROM missing", "SELECT 'a\tb'", 'SELECT "a\nb"'):
        assert prediction(answer, "stop") == "__invalid_prediction__"
    assert prediction("SELECT 'a'\nFROM t", "stop") == "SELECT 'a' FROM t"


def test_query_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow a read while denying state changes and opening a second database."""
    guard = runpy.run_path(str(TUTORIAL / "guarded_evaluation.py"))
    path = tmp_path / "main.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE result (value INT)")
    connect = guard["connect"]
    monkeypatch.setitem(connect.__globals__, "DB_ROOT", tmp_path)
    with closing(connect(str(path))) as db:
        assert db.execute("SELECT count(*) FROM result").fetchone() == (0,)
        for statement in ("DROP TABLE result", "ATTACH ':memory:' AS other", "SELECT load_extension('extra')"):
            with pytest.raises(sqlite3.DatabaseError):
                db.execute(statement)


def test_incomplete_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A single working database is insufficient for test suite accuracy."""
    guard = runpy.run_path(str(TUTORIAL / "guarded_evaluation.py"))
    check = guard["check_instances"]
    monkeypatch.setitem(check.__globals__, "DB_ROOT", tmp_path)
    assert sum(guard["INSTANCE_COUNTS"].values()) == 695
    directory = tmp_path / "concert_singer"
    directory.mkdir()
    (directory / "concert_singer.sqlite").touch()
    with pytest.raises(ValueError, match="original and all variants"):
        check("concert_singer")
    for number in range(31):
        (directory / f"{number}.sqlite").touch()
    check("concert_singer")


@pytest.mark.parametrize("predictions", ["SELECT 1\n", "SELECT 1\n\n", "SELECT 1\nSELECT 2\tother\n"])
def test_score_rejects_misaligned_rows(tmp_path: Path, predictions: str) -> None:
    """Reject rows that upstream would truncate or parse as session boundaries."""
    gold = tmp_path / "gold"
    pred = tmp_path / "pred"
    gold.write_text("SELECT 1\tconcert_singer\nSELECT 2\tconcert_singer\n")
    pred.write_text(predictions)
    result = subprocess.run(
        ["bash", TUTORIAL / "score.sh", tmp_path, gold, pred], capture_output=True, text=True, check=False
    )
    assert result.returncode == 1
    assert result.stderr in ("", "Prediction and gold row counts differ.\n")
