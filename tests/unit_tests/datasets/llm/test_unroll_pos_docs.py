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

import json
import sys
from pathlib import Path

import pytest

from examples.retrieval.data_utils.unroll_pos_docs import main, unroll_training_data


def test_guide_lists_retrieval_data_commands() -> None:
    repo = Path(__file__).resolve().parents[4]
    guide = (repo / "docs/guides/llm/retrieval-finetune.mdx").read_text()
    for utility in ("materialize_hf_retrieval_subset", "unroll_pos_docs", "audit_mined_negatives"):
        script = f"examples/retrieval/data_utils/{utility}.py"
        assert (repo / script).is_file()
        assert f"uv run python {script} " in guide


def test_unroll_preserves_sibling_positives_and_filters_stringified_negatives():
    records = [
        {
            "question_id": "q0",
            "question": "Which documents are positive?",
            "corpus_id": "demo",
            "pos_doc": [{"id": 1}, {"id": "2"}],
            "neg_doc": [{"id": "1"}, {"id": 2}, {"id": "3"}],
        }
    ]

    unrolled = unroll_training_data(records)

    assert unrolled == [
        {
            "question_id": "q0_0",
            "original_question_id": "q0",
            "question": "Which documents are positive?",
            "corpus_id": "demo",
            "pos_doc": [{"id": 1}, {"id": "2"}],
            "neg_doc": [{"id": "3"}],
        },
        {
            "question_id": "q0_1",
            "original_question_id": "q0",
            "question": "Which documents are positive?",
            "corpus_id": "demo",
            "pos_doc": [{"id": "2"}, {"id": 1}],
            "neg_doc": [{"id": "3"}],
        },
    ]


def test_unroll_keeps_single_positive_question_id_and_filters_negatives():
    records = [
        {
            "question_id": "q0",
            "question": "Which document is positive?",
            "corpus_id": "demo",
            "pos_doc": [{"id": 1}],
            "neg_doc": [{"id": "1"}, {"id": "2"}],
        }
    ]

    assert unroll_training_data(records) == [
        {
            "question_id": "q0",
            "question": "Which document is positive?",
            "corpus_id": "demo",
            "pos_doc": [{"id": 1}],
            "neg_doc": [{"id": "2"}],
        }
    ]


def test_unroll_raises_for_missing_document_id():
    records = [
        {
            "question_id": "q0",
            "question": "Which document is positive?",
            "corpus_id": "demo",
            "pos_doc": [{"id": "1"}],
            "neg_doc": [{}],
        }
    ]

    with pytest.raises(ValueError, match="missing an id"):
        unroll_training_data(records)


def test_unroll_preserves_query_metadata_and_original_lineage():
    record = {
        "question_id": "q0",
        "original_question_id": "root",
        "question": "Which documents?",
        "corpus_id": "demo",
        "pos_doc": [{"id": "1"}, {"id": "2"}],
        "query_instruction": "Find evidence",
        "source": "curated",
    }
    rows = unroll_training_data([record])
    assert len(rows) == 2
    assert all(row["query_instruction"] == "Find evidence" for row in rows)
    assert all(row["source"] == "curated" and row["original_question_id"] == "root" for row in rows)
    assert record["question_id"] == "q0"


@pytest.mark.cpu_only
@pytest.mark.parametrize("payload", [[], {}, {"data": ["bad"]}])
def test_unroll_rejects_missing_or_malformed_records(payload, tmp_path, monkeypatch):
    source = tmp_path / "train.json"
    source.write_text(json.dumps(payload))
    output = tmp_path / "expanded.json"
    monkeypatch.setattr(sys, "argv", ["unroll", str(source), "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not output.exists()


def test_unroll_rejects_expanded_id_collision_in_same_corpus():
    record = {"question_id": "q", "question": "Which?", "corpus_id": "demo", "pos_doc": ["a", "b"]}
    existing = {**record, "question_id": "q_0", "pos_doc": ["c"]}

    with pytest.raises(ValueError, match="q_0.*collides"):
        unroll_training_data([record, existing])
    assert len(unroll_training_data([record, {**existing, "corpus_id": "other"}])) == 3


def test_unroll_preserves_corpus_target_and_refuses_to_overwrite_input(tmp_path, monkeypatch):
    source = tmp_path / "train.json"
    destination = tmp_path / "other" / "expanded.json"
    destination.parent.mkdir()
    data = {"corpus": [{"path": "./FEVER_corpus"}], "data": []}
    source.write_text(json.dumps(data))
    monkeypatch.setattr(sys, "argv", ["unroll", str(source), "--output", str(destination)])
    assert main() == 0
    entry = json.loads(destination.read_text())["corpus"][0]
    assert (destination.parent / entry["path"]).resolve() == tmp_path / "FEVER_corpus"
    monkeypatch.setattr(sys, "argv", ["unroll", str(source), "--suffix", ""])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert json.loads(source.read_text()) == data


def test_unroll_integer_ids_load_as_arrow_with_single_and_multi_positive_rows(tmp_path):
    from nemo_automodel.components.datasets.llm.retrieval_dataset import load_datasets

    record = {"question_id": 1, "question": "Which?", "corpus_id": "demo", "pos_doc": ["a"]}
    records = unroll_training_data([record, {**record, "question_id": 2, "pos_doc": ["a", "b"]}])
    source = tmp_path / "expanded.json"
    source.write_text(json.dumps({"corpus": [], "data": records}))
    dataset, _ = load_datasets(str(source))
    assert list(dataset["question_id"]) == ["1", "2_0", "2_1"]
    assert list(dataset["original_question_id"]) == ["1", "2", "2"]
