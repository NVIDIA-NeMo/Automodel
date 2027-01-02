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

"""Built-in SFT tokenization, supervision and replay through real CPU pipelines."""

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

from nemo_automodel.components.datasets.llm.formatting_utils import format_prompt_completion
from nemo_automodel.components.datasets.loader import DataloaderConfig, DatasetBuildSchedule
from nemo_automodel.components.datasets.zephon.config import (
    ZephonInstructionDatasetConfig,
    ZephonPretokenizedTextDatasetConfig,
)
from nemo_automodel.components.datasets.zephon.llm import resolve_token_ids
from nemo_automodel.components.datasets.zephon.pipeline import prepare_instructions
from tests.utils.zephon_text_fixtures import config as config
from tests.utils.zephon_text_fixtures import tokenizer as tokenizer

TAGGED = "{% for message in messages %}{% if message['role'] == 'assistant' %}{% generation %}{{ message['content'] }} [EOS]{% endgeneration %}{% else %}{{ message['content'] }} {% endif %}{% endfor %}"
PREFIX = "{% for message in messages %}{% if message['role'] == 'assistant' %}w4 {% endif %}{{ message['content'] }} {% endfor %}"


def _training_schedule(config: DataloaderConfig) -> DatasetBuildSchedule:
    return DatasetBuildSchedule(config.batch_size, config.batch_size, max_steps=1, val_check_interval=None)


def _instruction_config(config, payloads, **settings):
    path = Path(config.dataset_config.zephon.sources[0].path) / "text.jsonl"
    path.write_text("".join(json.dumps(payload) + "\n" for payload in payloads))
    return replace(
        config,
        batch_size=1,
        dataset_config=ZephonInstructionDatasetConfig(
            column_mapping={"question": "q", "answer": "a"},
            **settings,
            zephon=replace(
                config.dataset_config.zephon,
                packing=replace(
                    config.dataset_config.zephon.packing,
                    seq_len=15,
                    pack_algorithm="best_fit",
                    pack_num_bins=2,
                    max_num_documents=1,
                    max_num_documents_scope="bin",
                ),
                source=replace(config.dataset_config.zephon.source, chunk_size=1),
            ),
        ),
    )


@pytest.mark.parametrize("apply_template", [False, True])
def test_chat_tokens_masks_and_positions_stay_numpy_through_packing(config, tokenizer, apply_template):
    tokenizer.chat_template = TAGGED
    dataset = _instruction_config(
        config,
        [{"q": "w0 w1", "a": "w2 w3"}, {"q": "w4", "a": "w5"}],
        use_hf_chat_template=apply_template,
    ).dataset_config
    dataset = replace(dataset, zephon=replace(dataset.zephon, source=replace(dataset.zephon.source, chunk_size=2)))
    pipeline = prepare_instructions(
        dataset,
        tokenizer=tokenizer,
        ids=resolve_token_ids(tokenizer, pad_token_id=None),
        seed=42,
        dp_rank=0,
        dp_world_size=1,
    )
    tokens = [2, 3, 4, 5, 1, 6, 7, 1]
    mask = [0, 0, 1, 1, 1, 0, 1, 1]
    positions = [0, 1, 2, 3, 4, 0, 1, 2]
    pipeline.pack_flat(max_length=len(tokens), algorithm="wrap").batch(1).options(runner="threads", mtp_mode=False)
    with closing(pipeline):
        with closing(iter(pipeline)) as batches:
            payload = next(batches).records[0].payload
            for name in ("input_ids", "loss_mask", "positions"):
                assert isinstance(payload[name], np.ndarray)
            assert payload["input_ids"].dtype == np.int64
            assert payload["loss_mask"].dtype == np.uint8
            np.testing.assert_array_equal(payload["input_ids"], tokens)
            np.testing.assert_array_equal(payload["loss_mask"], mask)
            np.testing.assert_array_equal(payload["positions"], positions)


@pytest.mark.parametrize(
    "template,answer_only,tokens,labels",
    [
        (TAGGED, True, [2, 3, 4, 5, 1], [-100, 4, 5, 1]),
        (PREFIX, True, [2, 3, 6, 4, 5], [-100, 6, 4, 5]),
        ({"default": PREFIX}, False, [2, 3, 6, 4, 5], [3, 6, 4, 5]),
        ({"named_only": TAGGED}, True, [2, 3, 4, 5, 1], [-100, 4, 5, 1]),
    ],
)
def test_chat_supervision_is_selected_inside_zephon(config, tokenizer, template, answer_only, tokens, labels):
    tokenizer.chat_template = template
    payload = {"q": "w0 w1", "a": "w2 w3"}
    config = _instruction_config(config, [payload], use_hf_chat_template=True, answer_only_loss_mask=answer_only)
    with closing(
        config.build(tokenizer=tokenizer, dp_rank=0, dp_world_size=1, training_schedule=_training_schedule(config))
    ) as loader:
        batch = next(loader)
        length = len(tokens) - 1
        assert batch["input_ids"][0, :length].tolist() == tokens[:-1]
        assert batch["labels"][0, :length].tolist() == labels
        assert batch["labels"][0, length:].eq(-100).all()
        assert list(loader) == []


@pytest.mark.parametrize("messages_field", ["messages", "dialogue"])
def test_multiturn_parquet_matches_native_after_truncation(
    config: DataloaderConfig, tokenizer: PreTrainedTokenizerFast, tmp_path: Path, messages_field: str
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from nemo_automodel.components.datasets.llm.formatting_utils import format_chat_template

    tokenizer.chat_template = PREFIX
    messages = [
        {"role": "system", "content": "w0"},
        {"role": "user", "content": "w1"},
        {"role": "assistant", "content": "w2"},
        {"role": "user", "content": "w3"},
        {"role": "assistant", "content": "w5 w6 w7 w8"},
    ]
    prompt_only_after_cut = [{"role": "user", "content": "w9 " * 10}, {"role": "assistant", "content": "w10"}]
    directory = tmp_path / "tulu"
    directory.mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"id": str(i), messages_field: turns, "source": "test"}
                for i, turns in enumerate((messages, prompt_only_after_cut))
            ]
        ),
        directory / "train.parquet",
    )
    dataset = ZephonInstructionDatasetConfig(
        path_or_dataset_id=str(directory),
        messages_field=messages_field,
        use_hf_chat_template=True,
        max_length=8,
        zephon=replace(
            config.dataset_config.zephon,
            sources=(),
            source=replace(config.dataset_config.zephon.source, chunk_size=2),
            packing=replace(config.dataset_config.zephon.packing, seq_len=15, pack_algorithm="best_fit"),
        ),
    )
    config = replace(config, dataset_config=dataset, batch_size=1)
    ids, mask = [], []
    for turns in (messages, prompt_only_after_cut):
        native = format_chat_template(
            tokenizer,
            turns,
            tokenizer.eos_token_id,
            tokenizer.pad_token_id,
            seq_length=8,
            truncation=True,
            padding="do_not_pad",
            unshifted=True,
        )
        ids.append(native["input_ids"])
        mask.append(native["loss_mask"])
    assert mask == [[0, 0, 1, 1, 0, 1, 1, 1], [0] * 8]
    labels = [token if supervise else -100 for token, supervise in zip(ids[0][1:], mask[0][1:])]
    with closing(
        config.build(tokenizer=tokenizer, dp_rank=0, dp_world_size=1, training_schedule=_training_schedule(config))
    ) as loader:
        batch = next(loader)
        assert batch["input_ids"][0, :7].tolist() == ids[0][:-1]
        assert batch["labels"][0, :7].tolist() == labels
        assert batch["labels"][0, 7:].eq(-100).all()
        assert batch["_packed_seq_ids"].max().item() == 1
        assert list(loader) == []


def test_chat_template_keeps_its_turn_marker_without_canonical_eos(config, tokenizer):
    tokenizer.add_special_tokens({"additional_special_tokens": ["[EOT]"]})
    turn_end = tokenizer.convert_tokens_to_ids("[EOT]")
    assert turn_end != tokenizer.eos_token_id
    tokenizer.chat_template = TAGGED.replace("[EOS]", "[EOT]")
    config = _instruction_config(config, [{"q": "w0 w1", "a": "w2 w3"}], use_hf_chat_template=True)
    with closing(
        config.build(tokenizer=tokenizer, dp_rank=0, dp_world_size=1, training_schedule=_training_schedule(config))
    ) as loader:
        batch = next(loader)
        assert batch["input_ids"][0, :4].tolist() == [2, 3, 4, 5]
        assert batch["labels"][0, :4].tolist() == [-100, 4, 5, turn_end]
        assert batch["labels"][0, 4:].eq(-100).all()
        assert list(loader) == []


def test_sft_explicit_ids_override_bracketing_without_changing_template_or_tokenizer(
    config: DataloaderConfig, tokenizer: PreTrainedTokenizerFast
) -> None:
    tokenizer.add_special_tokens({"bos_token": "[BOS]", "additional_special_tokens": ["[INSERT_BOS]", "[INSERT_EOS]"]})
    original_bos, original_eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    inserted_bos = tokenizer.convert_tokens_to_ids("[INSERT_BOS]")
    inserted_eos = tokenizer.convert_tokens_to_ids("[INSERT_EOS]")
    tokenizer.chat_template = TAGGED
    config = _instruction_config(
        config,
        [{"q": "w0 w1", "a": "w2 w3"}],
        use_hf_chat_template=True,
        special_tokens="bos_eos",
        bos_token_id=inserted_bos,
        eos_token_id=inserted_eos,
    )
    with closing(
        config.build(tokenizer=tokenizer, dp_rank=0, dp_world_size=1, training_schedule=_training_schedule(config))
    ) as loader:
        batch = next(loader)
        assert batch["input_ids"][0, :6].tolist() == [inserted_bos, 2, 3, 4, 5, original_eos]
        assert batch["labels"][0, :6].tolist() == [-100, -100, 4, 5, original_eos, inserted_eos]
        assert batch["labels"][0, 6:].eq(-100).all()
        assert list(loader) == []
    assert tokenizer.bos_token_id == original_bos
    assert tokenizer.eos_token_id == original_eos
    assert tokenizer.chat_template == TAGGED


def test_prompt_worker_and_pretokenized_tokens_have_identical_delivery_and_replay(config, tokenizer):
    payloads = [{"q": f"w{i} w{i + 1}", "a": f"w{i + 2} w{i + 3}"} for i in range(10)]
    config = _instruction_config(config, payloads)
    config = replace(
        config,
        dataset_config=replace(
            config.dataset_config,
            zephon=replace(
                config.dataset_config.zephon,
                runtime=replace(config.dataset_config.zephon.runtime, runner="process", mtp_mode=True),
                workers=replace(
                    config.dataset_config.zephon.workers, map_parallelism=2, tokenize_parallelism=2, pack_parallelism=2
                ),
            ),
        ),
    )
    pretokenized_path = Path(config.dataset_config.zephon.sources[0].path).parent / "pretokenized"
    pretokenized_path.mkdir()
    (pretokenized_path / "tokens.jsonl").write_text(
        "".join(
            json.dumps({"tokens": [i + 2, i + 3, i + 4, i + 5, 1], "loss_mask": [0, 0, 1, 1, 1]}) + "\n"
            for i in range(10)
        )
    )
    pretokenized_config = replace(
        config,
        dataset_config=ZephonPretokenizedTextDatasetConfig(
            tokens_field="tokens",
            zephon=replace(
                config.dataset_config.zephon,
                sources=(replace(config.dataset_config.zephon.sources[0], path=str(pretokenized_path)),),
            ),
        ),
    )
    raw = config.build(tokenizer=tokenizer, dp_rank=0, dp_world_size=1, training_schedule=_training_schedule(config))
    tokens = pretokenized_config.build(
        tokenizer=tokenizer, dp_rank=0, dp_world_size=1, training_schedule=_training_schedule(pretokenized_config)
    )
    resumed = config.build(
        tokenizer=tokenizer, dp_rank=0, dp_world_size=1, training_schedule=_training_schedule(config)
    )
    try:
        torch.testing.assert_close(next(tokens), next(raw))
        checkpoint = raw.state_dict()
        resumed.load_state_dict(checkpoint)
        for expected in raw:
            torch.testing.assert_close(next(tokens), expected)
            torch.testing.assert_close(next(resumed), expected)
    finally:
        raw.close()
        tokens.close()
        resumed.close()


@pytest.mark.parametrize(
    "tokenizer_eos,special_tokens", [(True, None), (False, "bos_eos")], ids=["tokenizer-specials", "explicit-bos-eos"]
)
def test_plain_sft_preserves_special_tokens_without_duplicates(
    config: DataloaderConfig,
    tokenizer: PreTrainedTokenizerFast,
    tokenizer_eos: bool,
    special_tokens: str | None,
) -> None:
    tokenizer.add_special_tokens({"bos_token": "[BOS]"})
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    tokenizer.backend_tokenizer.post_processor = processors.TemplateProcessing(
        single="[BOS] $A [EOS]" if tokenizer_eos else "[BOS] $A",
        special_tokens=[("[BOS]", bos), ("[EOS]", eos)],
    )
    tokenizer.add_bos_token = True
    tokenizer.add_eos_token = tokenizer_eos
    assert tokenizer("w0 w1 w2 w3")["input_ids"] == [bos, 2, 3, 4, 5] + ([eos] if tokenizer_eos else [])
    config = _instruction_config(config, [{"q": "w0 w1", "a": "w2 w3"}], special_tokens=special_tokens)
    with closing(
        config.build(tokenizer=tokenizer, dp_rank=0, dp_world_size=1, training_schedule=_training_schedule(config))
    ) as loader:
        batch = next(loader)
        assert batch["input_ids"][0, :5].tolist() == [bos, 2, 3, 4, 5]
        assert batch["labels"][0, :5].tolist() == [-100, -100, 4, 5, eos]
        assert batch["labels"][0, 5:].eq(-100).all()
        assert list(loader) == []


@pytest.mark.parametrize(
    "post_processor,max_length,answer_end",
    [
        ("$A", None, [5, 1]),
        ("[BOS] $A", None, [5, 1]),
        ("[BOS] $A [EOS]", None, [5, 1]),
        ("[BOS] $A", 6, [5, 1]),
        ("[BOS] $A", 4, [4]),
    ],
)
def test_plain_sft_matches_native_prompt_completion(
    config: DataloaderConfig,
    tokenizer: PreTrainedTokenizerFast,
    post_processor: str,
    max_length: int | None,
    answer_end: list[int],
) -> None:
    """Both backends supervise EOS after a complete answer and never after a truncated one."""
    tokenizer.add_special_tokens({"bos_token": "[BOS]"})
    tokenizer.backend_tokenizer.post_processor = processors.TemplateProcessing(
        single=post_processor,
        special_tokens=[("[BOS]", tokenizer.bos_token_id), ("[EOS]", tokenizer.eos_token_id)],
    )
    native = format_prompt_completion(
        tokenizer,
        "w0 w1 ",
        "w2 w3",
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        seq_length=max_length,
        truncation=max_length is not None,
    )
    assert native["labels"][-len(answer_end) :] == answer_end
    config = _instruction_config(config, [{"q": "w0 w1", "a": "w2 w3"}], max_length=max_length)
    with closing(
        config.build(tokenizer=tokenizer, dp_rank=0, dp_world_size=1, training_schedule=_training_schedule(config))
    ) as loader:
        batch = next(loader)
        length = len(native["input_ids"])
        assert batch["input_ids"][0, :length].tolist() == native["input_ids"]
        assert batch["labels"][0, :length].tolist() == native["labels"]
        assert batch["labels"][0, length:].eq(-100).all()


def test_plain_sft_supervises_answer_token_merged_with_prompt_whitespace(config):
    backend = Tokenizer(models.BPE(unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.train_from_iterator(
        ["hello world", "hello ", "lead hello world"] * 10,
        trainers.BpeTrainer(vocab_size=100, special_tokens=["[UNK]", "[EOS]"]),
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]", pad_token="[EOS]"
    )
    prompt = tokenizer("hello ", add_special_tokens=False)["input_ids"]
    full = tokenizer("hello world", add_special_tokens=False)["input_ids"]
    assert len(prompt) == len(full) == 2 and prompt[-1] != full[-1]
    config = _instruction_config(config, [{"q": "hello", "a": "world"}])
    with closing(
        config.build(tokenizer=tokenizer, dp_rank=0, dp_world_size=1, training_schedule=_training_schedule(config))
    ) as loader:
        batch = next(loader)
        assert batch["input_ids"][0, 0].item() == full[0]
        assert batch["labels"][0, :2].tolist() == [full[1], tokenizer.eos_token_id]
        assert batch["labels"][0, 2:].eq(-100).all()


def test_instruction_mixture_uses_builtin_token_calibration(config, tokenizer, tmp_path):
    from nemo_automodel.components.datasets.zephon.config import ZephonSource

    sources = []
    for name, payload in (("short", {"q": "w0", "a": "w1"}), ("long", {"q": "w2 w2 w2", "a": "w3 " * 5})):
        path = tmp_path / name
        path.mkdir()
        (path / "data.jsonl").write_text((json.dumps(payload) + "\n") * 64)
        sources.append(ZephonSource(name=name, path=str(path), fmt="jsonl"))
    config = replace(
        config,
        batch_size=1,
        dataset_config=ZephonInstructionDatasetConfig(
            column_mapping={"question": "q", "answer": "a"},
            special_tokens="none",
            zephon=replace(
                config.dataset_config.zephon,
                sources=tuple(sources),
                packing=replace(config.dataset_config.zephon.packing, seq_len=31),
                source=replace(
                    config.dataset_config.zephon.source,
                    chunk_size=8,
                    exhausted_policy="repeat",
                    stop_after_passes=4,
                    token_estimation={
                        "calibration_samples": 8,
                        "calibration_shards_min": 1,
                        "calibration_shards_max": 1,
                    },
                ),
            ),
        ),
    )
    with closing(
        config.build(tokenizer=tokenizer, dp_rank=0, dp_world_size=1, training_schedule=_training_schedule(config))
    ) as loader:
        short = total = 0
        for batch in loader:
            tokens = batch["input_ids"]
            short += int((tokens.eq(2) | tokens.eq(3)).sum())
            total += tokens.numel()
        assert 0.42 < short / total < 0.58
        assert 0 < total < 5000


def test_instruction_tokenization_without_packing_keeps_answer_supervision(
    config: DataloaderConfig, tokenizer: PreTrainedTokenizerFast
) -> None:
    Path(config.dataset_config.zephon.sources[0].path, "text.jsonl").write_text('{"q":"w0 w1","a":"w2 w3"}\n' * 2)
    selected = replace(
        config,
        dataset_config=ZephonInstructionDatasetConfig(
            column_mapping={"question": "q", "answer": "a"},
            zephon=replace(
                config.dataset_config.zephon,
                packing=replace(config.dataset_config.zephon.packing, pack_algorithm=None),
                source=replace(config.dataset_config.zephon.source, chunk_size=1),
            ),
        ),
    )
    with closing(
        selected.build(tokenizer=tokenizer, dp_rank=0, dp_world_size=1, training_schedule=_training_schedule(selected))
    ) as loader:
        batch = next(loader)
        assert batch["input_ids"].tolist() == [[2, 3, 4, 5, 1, 1, 1]] * 2
        assert batch["labels"].tolist() == [[-100, 4, 5, 1, -100, -100, -100]] * 2
        assert batch["_packed_seq_ids"].tolist() == [[1, 1, 1, 1, 1, 0, 0]] * 2
