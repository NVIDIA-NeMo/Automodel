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

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers
from transformers import PreTrainedTokenizerFast


def test_hellaswag_batch_with_string_and_integer_labels():
    from nemo_automodel.components.datasets.llm.hellaswag import HellaSwag

    dataset = HellaSwag("ignored", object())
    batch = {"ctx": ["first", "second"], "endings": [["A", "B"], ["C", "D"]], "label": ["1", 0]}
    assert dataset.get_context(batch) == ["first", "second"]
    assert dataset.get_target(batch) == [" B", " C"]


def _build_tiny_dataset():
    return Dataset.from_dict(
        {
            "ctx": ["ctx 1", "ctx 2"],
            "endings": [
                ["e1_a", "e1_b", "e1_c", "e1_d"],
                ["e2_a", "e2_b", "e2_c", "e2_d"],
            ],
            "label": [2, 0],  # → e1_c, e2_a
            "attention_mask": [[1, 1], [1, 1]],
        }
    )


@pytest.fixture(autouse=True)
def _patch_external_libs(monkeypatch):
    # Patch the consumer's bindings even when another test imported HellaSwag first.
    import nemo_automodel.components.datasets.llm.hellaswag as hellaswag_mod

    def _fake_load_dataset(path_or_dataset, split=None, trust_remote_code=True):
        # We only check that the slice expression is propagated
        assert split in (None, "train", "train[:1]")
        return _build_tiny_dataset().select(range(1)) if split == "train[:1]" else _build_tiny_dataset()

    monkeypatch.setattr(hellaswag_mod, "load_dataset", _fake_load_dataset)

    class _DummyPreprocessor:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer
            self.pad_to_max_length = True  # Default value

        def joins_with_space(self):
            return False

        def process(self, ds, _parent):
            # Return dataset unchanged
            return ds

    monkeypatch.setattr(hellaswag_mod, "SFTSingleTurnPreprocessor", _DummyPreprocessor)

    yield


def test_dataset_basic():
    # Import after patching so the class sees the fakes
    from nemo_automodel.components.datasets.llm.hellaswag import HellaSwag

    dummy_tokenizer = object()
    ds = HellaSwag(path_or_dataset="ignored", tokenizer=dummy_tokenizer)

    # Length
    assert len(ds) == 2

    # Context
    ctxs = ds.get_context(_build_tiny_dataset())
    assert ctxs == ["ctx 1", "ctx 2"]

    # Target
    tgts = ds.get_target(_build_tiny_dataset())
    assert tgts == [" e1_c", " e2_a"]

    row = ds[0]
    assert row["ctx"] == "ctx 1"


def _gpt2_type_tokenizer():
    """Like GPT-2, Llama 3 and Qwen: a space is part of the word after it, and none is added."""
    vocab = {"<unk>": 0, "<pad>": 1, "a": 2, "\u0120knife": 3, "\u0120is": 4, "\u0120used": 5, "is": 6, "\u0120a": 7}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    return backend


def _phi3_type_tokenizer():
    """Like Phi-3: a space is put before every text, so a second one becomes a token of its own."""
    vocab = {"<unk>": 0, "<pad>": 1, "\u2581a": 2, "\u2581knife": 3, "\u2581is": 4, "\u2581used": 5, "\u2581": 6}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.normalizer = normalizers.Sequence([normalizers.Prepend("\u2581"), normalizers.Replace(" ", "\u2581")])
    backend.pre_tokenizer = pre_tokenizers.Split("\u2581", "merged_with_next")
    backend.decoder = decoders.Metaspace()
    return backend


@pytest.mark.parametrize("build_backend", [_gpt2_type_tokenizer, _phi3_type_tokenizer])
def test_context_and_ending_are_separate_words(monkeypatch, build_backend):
    """HellaSwag endings have no leading space, so the join with the context must have exactly one."""
    import nemo_automodel.components.datasets.llm.hellaswag as hellaswag_mod
    from nemo_automodel.components.datasets.utils import SFTSingleTurnPreprocessor

    tokenizer = PreTrainedTokenizerFast(tokenizer_object=build_backend(), unk_token="<unk>", pad_token="<pad>")
    raw = Dataset.from_dict({"ctx": ["a knife"], "endings": [["is used", "a", "a", "a"]], "label": ["0"]})
    monkeypatch.setattr(hellaswag_mod, "load_dataset", lambda *args, **kwargs: raw)
    monkeypatch.setattr(hellaswag_mod, "SFTSingleTurnPreprocessor", SFTSingleTurnPreprocessor)

    row = hellaswag_mod.HellaSwag("ignored", tokenizer, pad_to_max_length=False)[0]

    assert tokenizer.decode(row["input_ids"]) == "a knife is used"
    assert row["input_ids"] == tokenizer("a knife is used")["input_ids"] == [2, 3, 4, 5]
    assert row["labels"] == [-100, 4, 5, -100]


def test_sample_limiting():
    from nemo_automodel.components.datasets.llm.hellaswag import HellaSwag

    dummy_tokenizer = object()
    ds = HellaSwag(
        path_or_dataset="ignored",
        tokenizer=dummy_tokenizer,
        limit_dataset_samples=1,  # forces split 'train[:1]'
    )
    # The canonical limit reaches the dataset loader.
    assert len(ds) == 1


def test_pad_to_max_length_control():
    """Test that pad_to_max_length parameter is properly passed to processor."""
    from nemo_automodel.components.datasets.llm.hellaswag import HellaSwag

    # Import after the autouse fixture has already patched
    dummy_tokenizer = object()

    # Test with pad_to_max_length=True (default)
    ds1 = HellaSwag(path_or_dataset="ignored", tokenizer=dummy_tokenizer, pad_to_max_length=True)
    # The fixture's _DummyPreprocessor will be used, we just verify no crash

    # Test with pad_to_max_length=False
    ds2 = HellaSwag(path_or_dataset="ignored", tokenizer=dummy_tokenizer, pad_to_max_length=False)
    # The fixture's _DummyPreprocessor will be used, we just verify no crash

    # Both should complete without errors
    assert len(ds1) == 2
    assert len(ds2) == 2


def test_load_dataset_called_without_trust_remote_code(monkeypatch):
    """HellaSwag should call ``load_dataset`` WITHOUT a trust_remote_code kwarg.

    The kwarg was removed from ``HellaSwag.__init__`` and from the wrapped
    ``load_dataset`` call in this branch — modern HF datasets reject it
    on script-less repos.
    """
    captured: dict = {"kwargs": None}

    def _capturing_load_dataset(path_or_dataset, *args, **kwargs):
        captured["path"] = path_or_dataset
        captured["args"] = args
        captured["kwargs"] = kwargs
        return _build_tiny_dataset()

    # hellaswag.py does ``from datasets import load_dataset`` — patching
    # ``datasets.load_dataset`` does NOT update the bound local symbol once
    # the module is cached in sys.modules.  Patch the module-local binding
    # directly to be robust.
    import nemo_automodel.components.datasets.llm.hellaswag as hellaswag_mod

    monkeypatch.setattr(hellaswag_mod, "load_dataset", _capturing_load_dataset)

    hellaswag_mod.HellaSwag(path_or_dataset="ignored", tokenizer=object())

    assert captured["kwargs"] is not None, "load_dataset was not called"
    assert "trust_remote_code" not in captured["kwargs"], (
        f"trust_remote_code should NOT be passed to load_dataset; got {captured['kwargs']!r}"
    )


def test_init_does_not_accept_trust_remote_code_kwarg():
    """Passing ``trust_remote_code`` to ``HellaSwag(...)`` must raise TypeError after this branch."""
    from nemo_automodel.components.datasets.llm.hellaswag import HellaSwag

    with pytest.raises(TypeError):
        HellaSwag(
            path_or_dataset="ignored",
            tokenizer=object(),
            trust_remote_code=True,  # removed kwarg
        )


@pytest.mark.parametrize("use_config", [False, True])
def test_deprecated_limit_is_compatible(use_config: bool) -> None:
    from nemo_automodel.components.datasets.llm.hellaswag import HellaSwag, HellaSwagConfig

    with pytest.warns(FutureWarning, match="num_samples_limit is deprecated"):
        ds = (
            HellaSwagConfig(path_or_dataset="ignored", num_samples_limit=1).build(tokenizer=object())
            if use_config
            else HellaSwag("ignored", object(), "train", 1)
        )
    assert len(ds) == 1


def test_canonical_config_build_preserves_configuration() -> None:
    from nemo_automodel.components.datasets.llm.hellaswag import HellaSwagConfig

    config = HellaSwagConfig(path_or_dataset="ignored", limit_dataset_samples=1)
    assert len(config.build(tokenizer=object())) == 1
    assert len(config.build(tokenizer=object())) == 1
    assert config.limit_dataset_samples == 1
    assert config.num_samples_limit is None


@pytest.mark.parametrize("canonical", [1, 2])
def test_both_limit_spellings(canonical: int) -> None:
    from nemo_automodel.components.datasets.llm.hellaswag import HellaSwag

    with pytest.warns(FutureWarning):
        if canonical == 1:
            assert len(HellaSwag("ignored", object(), num_samples_limit=1, limit_dataset_samples=1)) == 1
        else:
            with pytest.raises(ValueError, match="must agree"):
                HellaSwag("ignored", object(), num_samples_limit=1, limit_dataset_samples=2)
