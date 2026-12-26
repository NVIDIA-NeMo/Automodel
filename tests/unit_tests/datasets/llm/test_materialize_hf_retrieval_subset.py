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
import os
import sys

import pytest
from datasets import config as datasets_config

from examples.retrieval.data_utils import materialize_hf_retrieval_subset
from examples.retrieval.data_utils.retrieval_json import write_training_json
from nemo_automodel.components.datasets.llm.retrieval_dataset import load_datasets


class _FakeCorpusInfo:
    metadata = {"corpus_id": "demo", "query_instruction": "query:"}
    corpus_id = "demo"

    def get_all_ids(self):
        return ["d0"]

    def get_document_by_id(self, doc_id):
        return {"text": f"document {doc_id}"}


def test_materialize_hf_retrieval_subset_writes_local_corpus_json(tmp_path, monkeypatch):
    data_list = [
        {
            "question_id": "q0",
            "original_question_id": "q0",
            "question": "What is the document?",
            "corpus_id": "demo",
            "pos_doc": [{"id": "d0"}],
            "neg_doc": [{"id": "d1"}],
        }
    ]
    monkeypatch.setattr(
        materialize_hf_retrieval_subset,
        "load_hf_subset",
        lambda repo_id, subset: (data_list, _FakeCorpusInfo()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "materialize_hf_retrieval_subset.py",
            "nvidia/embed-nemotron-dataset-v1",
            "FEVER",
            str(tmp_path),
        ],
    )

    assert materialize_hf_retrieval_subset.main() == 0

    train_json = json.loads((tmp_path / "train.json").read_text())
    metadata = json.loads((tmp_path / "FEVER_corpus" / "merlin_metadata.json").read_text())

    assert train_json["corpus"] == [{"path": "./FEVER_corpus"}]
    assert train_json["data"] == data_list
    assert metadata["class"] == "TextQADataset"
    assert metadata["corpus_id"] == "demo"
    assert (tmp_path / "FEVER_corpus" / "train.parquet").exists()
    monkeypatch.setattr(datasets_config, "HF_DATASETS_CACHE", tmp_path / "hf_cache")
    reloaded, corpora = load_datasets(str(tmp_path / "train.json"))
    assert list(reloaded) == data_list
    assert corpora["demo"].get_document_by_id("d0")["text"] == "document d0"
    assert corpora["demo"].metadata["query_instruction"] == "query:"


def test_materialize_hf_retrieval_subset_rejects_non_empty_output_dir(tmp_path, monkeypatch):
    (tmp_path / "existing.txt").write_text("keep me")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "materialize_hf_retrieval_subset.py",
            "nvidia/embed-nemotron-dataset-v1",
            "FEVER",
            str(tmp_path),
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        materialize_hf_retrieval_subset.main()

    assert exc_info.value.code == 2


def test_materialize_hf_retrieval_subset_overwrites_when_requested(tmp_path, monkeypatch):
    (tmp_path / "existing.txt").write_text("replace allowed")
    stale_corpus = tmp_path / "FEVER_corpus"
    stale_corpus.mkdir()
    (stale_corpus / "train-00000-of-00001.parquet").write_text("stale")
    data_list = [
        {
            "question_id": "q0",
            "question": "What is the document?",
            "corpus_id": "demo",
            "pos_doc": [{"id": "d0"}],
            "neg_doc": [],
        }
    ]
    monkeypatch.setattr(
        materialize_hf_retrieval_subset,
        "load_hf_subset",
        lambda repo_id, subset: (data_list, _FakeCorpusInfo()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "materialize_hf_retrieval_subset.py",
            "nvidia/embed-nemotron-dataset-v1",
            "FEVER",
            str(tmp_path),
            "--overwrite",
        ],
    )

    assert materialize_hf_retrieval_subset.main() == 0
    assert (tmp_path / "train.json").exists()
    assert not (tmp_path / "FEVER_corpus" / "train-00000-of-00001.parquet").exists()
    assert (tmp_path / "FEVER_corpus" / "train.parquet").exists()


def test_materialize_hf_retrieval_subset_overwrite_keeps_existing_output_when_load_fails(tmp_path, monkeypatch):
    existing_train_json = tmp_path / "train.json"
    existing_train_json.write_text('{"corpus": [{"path": "./FEVER_corpus"}], "data": []}')
    stale_corpus = tmp_path / "FEVER_corpus"
    stale_corpus.mkdir()
    (stale_corpus / "train.parquet").write_text("still valid")

    def raise_load_error(repo_id, subset):
        raise RuntimeError("temporary load failure")

    monkeypatch.setattr(materialize_hf_retrieval_subset, "load_hf_subset", raise_load_error)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "materialize_hf_retrieval_subset.py",
            "nvidia/embed-nemotron-dataset-v1",
            "FEVER",
            str(tmp_path),
            "--overwrite",
        ],
    )

    with pytest.raises(RuntimeError, match="temporary load failure"):
        materialize_hf_retrieval_subset.main()

    assert existing_train_json.read_text() == '{"corpus": [{"path": "./FEVER_corpus"}], "data": []}'
    assert (stale_corpus / "train.parquet").read_text() == "still valid"


@pytest.mark.parametrize("interrupt_at", ["before_backup", "before_publish"])
def test_materialize_hf_retrieval_subset_overwrite_restores_existing_corpus_on_interruption(
    tmp_path, monkeypatch, interrupt_at
):
    existing_train_json = tmp_path / "train.json"
    existing_train_json.write_text('{"corpus": [{"path": "./FEVER_corpus"}], "data": []}')
    stale_corpus = tmp_path / "FEVER_corpus"
    stale_corpus.mkdir()
    (stale_corpus / "train.parquet").write_text("still valid")
    data_list = [
        {
            "question_id": "q0",
            "question": "What is the document?",
            "corpus_id": "demo",
            "pos_doc": [{"id": "d0"}],
            "neg_doc": [],
        }
    ]
    monkeypatch.setattr(
        materialize_hf_retrieval_subset,
        "load_hf_subset",
        lambda repo_id, subset: (data_list, _FakeCorpusInfo()),
    )
    original_rename = materialize_hf_retrieval_subset.Path.rename
    original_replace = materialize_hf_retrieval_subset.Path.replace

    def interrupt_backup(self, target):
        if interrupt_at == "before_backup" and self == stale_corpus:
            raise KeyboardInterrupt("stop during commit")
        return original_rename(self, target)

    monkeypatch.setattr(materialize_hf_retrieval_subset.Path, "rename", interrupt_backup)

    def interrupt_train_replace(self, target):
        if interrupt_at == "before_publish" and target == existing_train_json:
            raise KeyboardInterrupt("stop during commit")
        return original_replace(self, target)

    monkeypatch.setattr(materialize_hf_retrieval_subset.Path, "replace", interrupt_train_replace)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "materialize_hf_retrieval_subset.py",
            "nvidia/embed-nemotron-dataset-v1",
            "FEVER",
            str(tmp_path),
            "--overwrite",
        ],
    )

    with pytest.raises(KeyboardInterrupt, match="stop during commit"):
        materialize_hf_retrieval_subset.main()

    assert existing_train_json.read_text() == '{"corpus": [{"path": "./FEVER_corpus"}], "data": []}'
    assert (stale_corpus / "train.parquet").read_text() == "still valid"
    assert not list(tmp_path.glob(".FEVER_corpus.*"))


@pytest.mark.parametrize("mask", [0o022, 0o002])
def test_shared_dataset_modes_on_create_and_overwrite(tmp_path, monkeypatch, mask):
    monkeypatch.setattr(materialize_hf_retrieval_subset, "load_hf_subset", lambda *_: ([], _FakeCorpusInfo()))
    monkeypatch.setattr(sys, "argv", ["materialize", "org/demo", "FEVER", str(tmp_path), "--overwrite"])
    corpus = tmp_path / "FEVER_corpus"
    train = tmp_path / "train.json"
    cleaned = tmp_path / "cleaned.json"
    files = [train, cleaned, corpus / "train.parquet", corpus / "merlin_metadata.json"]
    original = os.umask(mask)
    try:
        assert materialize_hf_retrieval_subset.main() == 0
        write_training_json({"data": []}, train, cleaned)
        assert corpus.stat().st_mode & 0o777 == 0o777 & ~mask
        for path in files:
            assert path.stat().st_mode & 0o777 == 0o666 & ~mask
            path.chmod(0o640)
        corpus.chmod(0o750)
        assert materialize_hf_retrieval_subset.main() == 0
        write_training_json({"data": []}, train, cleaned)
        assert corpus.stat().st_mode & 0o777 == 0o750
        for path in files:
            assert path.stat().st_mode & 0o777 == 0o640
        assert not list(tmp_path.glob(".*"))
    finally:
        os.umask(original)


@pytest.mark.parametrize("symlink_input", [True, False])
def test_relocated_json_reloads_with_symlinked_directories(tmp_path, monkeypatch, symlink_input):
    monkeypatch.setattr(datasets_config, "HF_DATASETS_CACHE", tmp_path / "hf_cache")
    record = {"question_id": "q", "question": "query", "corpus_id": "demo", "pos_doc": ["d0"], "neg_doc": []}
    monkeypatch.setattr(materialize_hf_retrieval_subset, "load_hf_subset", lambda *_: ([record], _FakeCorpusInfo()))
    monkeypatch.setattr(sys, "argv", ["materialize", "org/demo", "FEVER", str(tmp_path), "--overwrite"])
    assert materialize_hf_retrieval_subset.main() == 0
    real = tmp_path / "deep/nested/real"
    real.mkdir(parents=True)
    alias = tmp_path / "view"
    alias.symlink_to(real, target_is_directory=True)
    other = tmp_path / "other"
    other.mkdir()
    source, target = (alias, other) if symlink_input else (other, alias)
    data = {"corpus": [{"path": "../FEVER_corpus"}], "data": [record]}
    source_file, target_file = source / "train.json", target / "cleaned.json"
    source_file.write_text(json.dumps(data))
    write_training_json(data, source_file, target_file)
    for path in (source_file, target_file):
        _, corpora = load_datasets(str(path))
        assert corpora["demo"].get_document_by_id("d0")["text"] == "document d0"
