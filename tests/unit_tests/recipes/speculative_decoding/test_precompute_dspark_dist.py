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

"""CPU unit tests for the distributed DSpark precompute entry point.

Covers the config-driven glue in ``precompute_dspark_dist``: cache-setting
validation, the manifest schema, existing-directory compatibility guarding, target
dispatch (large sharded targets vs replicated text targets vs the multimodal
rejection), the all-reduce reducer gating, and a world_size=1 end-to-end ``run`` that
writes a cache the DSpark reader loads back -- all without CUDA or a process group.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import Qwen3Config

import nemo_automodel.recipes.speculative_decoding._dspark_target_build as tdb
import nemo_automodel.recipes.speculative_decoding.precompute_dspark_dist as pdd
from nemo_automodel.components.datasets.llm.dspark_cache import (
    CachedDSparkDataset,
    read_manifest,
    read_target_weight_modules,
    tokenizer_chat_template_sha256,
)
from nemo_automodel.components.speculative.dspark.target_utils import (
    DEEPSEEK_V4_MODEL_TYPE,
    DEEPSEEK_V41_MODEL_TYPE,
    GLM_5_2_MODEL_TYPE,
    KIMI_K3_MODEL_TYPES,
    MINIMAX_M3_MODEL_TYPES,
)

_VOCAB = 16
_HIDDEN = 8
_SEQ = 4
_LAYERS = [1, 3]


class _Cfg(dict):
    """A minimal ConfigNode stand-in: dict with attribute access and ``get``."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def _recipe_cfg(**overrides):
    base = {
        "target_model_name_or_path": "tiny-qwen3",
        "train_data_path": "data.jsonl",
        "seq_length": _SEQ,
        "micro_batch_size": 2,
        "cache_output_dir": None,
        "cache_dtype": "fp32",
        "cache_shard_size": 2,
        "target_layer_ids": list(_LAYERS),
        "draft_num_hidden_layers": 5,
        "num_workers": 0,
        "trust_remote_code": False,
    }
    base.update(overrides)
    return _Cfg(base)


# ---------------------------------------------------------------------------
# _resolve_cache_settings
# ---------------------------------------------------------------------------


def test_resolve_cache_settings_happy_path():
    output_dir, dtype, shard_size = pdd._resolve_cache_settings(_recipe_cfg(cache_output_dir="/tmp/c"))
    assert (output_dir, dtype, shard_size) == ("/tmp/c", "fp32", 2)


def test_resolve_cache_settings_requires_output_dir():
    with pytest.raises(ValueError, match="cache_output_dir is required"):
        pdd._resolve_cache_settings(_recipe_cfg())


def test_resolve_cache_settings_rejects_bad_dtype():
    with pytest.raises(ValueError, match="cache_dtype"):
        pdd._resolve_cache_settings(_recipe_cfg(cache_output_dir="/tmp/c", cache_dtype="int8"))


def test_resolve_cache_settings_rejects_unaligned_shard_size():
    with pytest.raises(ValueError, match="multiple of micro_batch_size"):
        pdd._resolve_cache_settings(_recipe_cfg(cache_output_dir="/tmp/c", cache_shard_size=3, micro_batch_size=2))


def test_resolve_cache_settings_rejects_nonpositive_shard_size():
    with pytest.raises(ValueError, match="cache_shard_size must be >= 1"):
        pdd._resolve_cache_settings(_recipe_cfg(cache_output_dir="/tmp/c", cache_shard_size=0, micro_batch_size=1))


# ---------------------------------------------------------------------------
# build_cache_manifest / _ensure_output_dir_compatible
# ---------------------------------------------------------------------------


def _config_stub():
    return SimpleNamespace(hidden_size=_HIDDEN, vocab_size=_VOCAB, num_hidden_layers=6)


_IDENTITY_KWARGS = dict(
    train_data_path="data/train.jsonl",
    train_split="train",
    shuffle_seed=42,
    mask_reasoning_content=False,
    chat_template_sha256="0" * 64,
    mask_generation_prompt=False,
)


def _manifest_kwargs(**overrides):
    kwargs = dict(
        target_model="tiny",
        target_model_type="qwen3",
        target_text_config=_config_stub(),
        seq_length=_SEQ,
        dtype="fp32",
        num_samples=4,
        shard_size=2,
        target_layer_ids=_LAYERS,
        **_IDENTITY_KWARGS,
    )
    kwargs.update(overrides)
    return kwargs


def test_build_manifest_schema():
    manifest = pdd.build_cache_manifest(**_manifest_kwargs(num_samples=10))
    assert manifest["target_hidden_dim"] == _HIDDEN * len(_LAYERS)
    assert manifest["target_last_hidden_dim"] == _HIDDEN
    assert manifest["num_hidden_layers"] == 6
    assert manifest["target_layer_ids"] == _LAYERS
    assert manifest["num_samples"] == 10
    assert manifest["train_data_path"] == "data/train.jsonl"
    assert manifest["train_split"] == "train"
    assert manifest["shuffle_seed"] == 42
    assert manifest["mask_reasoning_content"] is False
    assert manifest["mask_generation_prompt"] is False
    assert manifest["chat_template_sha256"] == "0" * 64
    assert manifest["chat_template_kwargs"] == {}


@pytest.mark.cpu_only
def test_v4_flash_example_cache_matches_training() -> None:
    """The offline example must produce a manifest accepted by draft training."""
    from nemo_automodel.recipes.speculative_decoding.train_dspark import _validate_cached_dspark_manifest

    examples = Path(__file__).resolve().parents[4] / "examples/speculative/dspark"
    precompute = yaml.safe_load((examples / "deepseek_v4_flash_dspark_precompute.yaml").read_text())["recipe_args"]
    training = yaml.safe_load((examples / "deepseek_v4_flash_dspark.yaml").read_text())["recipe_args"]
    target_config = SimpleNamespace(vocab_size=32, hidden_size=8, num_hidden_layers=43)
    precompute_layers = tdb.resolve_dspark_target_layer_ids(precompute, 43)
    training_layers = tdb.resolve_dspark_target_layer_ids(training, 43)
    manifest = pdd.build_cache_manifest(
        target_model=precompute["target_model_name_or_path"],
        target_model_type=DEEPSEEK_V4_MODEL_TYPE,
        target_text_config=target_config,
        seq_length=precompute["seq_length"],
        dtype=precompute["cache_dtype"],
        num_samples=256,
        shard_size=precompute["cache_shard_size"],
        target_layer_ids=precompute_layers,
        train_data_path=training["train_data_path"],
        train_split=precompute["train_split"],
        shuffle_seed=precompute["shuffle_seed"],
        mask_reasoning_content=precompute.get("mask_reasoning_content", False),
        chat_template_sha256=tokenizer_chat_template_sha256(SimpleNamespace(chat_template=precompute["chat_template"])),
        mask_generation_prompt=precompute.get("mask_generation_prompt", False),
        chat_template_kwargs=precompute.get("chat_template_kwargs"),
    )
    _validate_cached_dspark_manifest(
        precompute["cache_output_dir"],
        manifest,
        target_config,
        training_layers,
        target_model=training["target_model_name_or_path"],
        target_model_type=DEEPSEEK_V4_MODEL_TYPE,
        seq_length=training["seq_length"],
        compute_dtype=torch.bfloat16,
        chat_template_sha256=tokenizer_chat_template_sha256(SimpleNamespace(chat_template=training["chat_template"])),
        chat_template_kwargs=training.get("chat_template_kwargs"),
    )
    assert precompute_layers == training_layers == [39, 40, 41]


def test_ensure_output_dir_compatible_absent_manifest_is_noop(tmp_path):
    pdd._ensure_output_dir_compatible(str(tmp_path), {"num_samples": 1})  # no manifest -> ok


def test_ensure_output_dir_compatible_matching_manifest_ok(tmp_path):
    from nemo_automodel.components.datasets.llm.dspark_cache import write_manifest

    manifest = pdd.build_cache_manifest(**_manifest_kwargs())
    write_manifest(str(tmp_path), manifest)
    pdd._ensure_output_dir_compatible(str(tmp_path), manifest)  # identical -> ok


def test_ensure_output_dir_compatible_mismatch_raises(tmp_path):
    from nemo_automodel.components.datasets.llm.dspark_cache import write_manifest

    write_manifest(str(tmp_path), pdd.build_cache_manifest(**_manifest_kwargs(num_samples=4)))
    with pytest.raises(ValueError, match="different configuration"):
        pdd._ensure_output_dir_compatible(str(tmp_path), pdd.build_cache_manifest(**_manifest_kwargs(num_samples=8)))


def test_ensure_output_dir_compatible_rejects_different_input_identity(tmp_path):
    """A same-shape rerun over a DIFFERENT dataset must be rejected, not interleaved."""
    from nemo_automodel.components.datasets.llm.dspark_cache import write_manifest

    write_manifest(str(tmp_path), pdd.build_cache_manifest(**_manifest_kwargs()))
    for field, value in [
        ("train_data_path", "data/other.jsonl"),
        ("train_split", "train[:50]"),
        ("shuffle_seed", 7),
        ("mask_reasoning_content", True),
        ("mask_generation_prompt", True),
        ("chat_template_sha256", "f" * 64),
        ("chat_template_kwargs", {"enable_thinking": False}),
    ]:
        with pytest.raises(ValueError, match=field):
            pdd._ensure_output_dir_compatible(
                str(tmp_path), pdd.build_cache_manifest(**_manifest_kwargs(**{field: value}))
            )


@pytest.mark.parametrize(
    ("recorded", "current"),
    [
        ({"mode": False}, {"mode": 0}),
        ({"mode": True}, {"mode": 1}),
        ({"mode": 1}, {"mode": 1.0}),
        ({"opts": {"mode": False}}, {"opts": {"mode": 0}}),
        ({"opts": [True]}, {"opts": [1]}),
        # A template can iterate a nested mapping, so its order changes the render.
        ({"opts": {"b": 2, "a": 1}}, {"opts": {"a": 1, "b": 2}}),
        ({"opts": [{"b": 2, "a": 1}]}, {"opts": [{"a": 1, "b": 2}]}),
    ],
)
def test_ensure_output_dir_compatible_rejects_kwargs_that_only_python_equality_merges(tmp_path, recorded, current):
    """``False == 0``, ``1 == 1.0`` and reordered mappings compare equal in Python, but render differently."""
    from nemo_automodel.components.datasets.llm.dspark_cache import write_manifest

    write_manifest(str(tmp_path), pdd.build_cache_manifest(**_manifest_kwargs(chat_template_kwargs=recorded)))
    with pytest.raises(ValueError, match="chat_template_kwargs"):
        pdd._ensure_output_dir_compatible(
            str(tmp_path), pdd.build_cache_manifest(**_manifest_kwargs(chat_template_kwargs=current))
        )


def test_ensure_output_dir_compatible_ignores_kwargs_key_order(tmp_path):
    from nemo_automodel.components.datasets.llm.dspark_cache import write_manifest

    # Top-level kwargs are template variables read by name; only nested order is rendered.
    recorded = {"a": 1, "b": 2, "opts": {"y": 1, "x": 2}}
    write_manifest(str(tmp_path), pdd.build_cache_manifest(**_manifest_kwargs(chat_template_kwargs=recorded)))
    pdd._ensure_output_dir_compatible(
        str(tmp_path),
        pdd.build_cache_manifest(**_manifest_kwargs(chat_template_kwargs={"opts": {"y": 1, "x": 2}, "b": 2, "a": 1})),
    )  # no raise


def test_read_manifest_does_not_share_a_mutable_default(tmp_path):
    from nemo_automodel.components.datasets.llm.dspark_cache import read_manifest, write_manifest

    current = pdd.build_cache_manifest(**_manifest_kwargs())
    write_manifest(str(tmp_path), {k: v for k, v in current.items() if k != "chat_template_kwargs"})
    read_manifest(str(tmp_path), allow_incomplete=True)["chat_template_kwargs"]["leaked"] = True
    assert read_manifest(str(tmp_path), allow_incomplete=True)["chat_template_kwargs"] == {}


def test_ensure_output_dir_compatible_allows_rerun_into_incomplete_dir(tmp_path):
    """An interrupted run's directory accepts a same-config rerun (complete flag is not an identity field)."""
    from nemo_automodel.components.datasets.llm.dspark_cache import write_manifest

    manifest = pdd.build_cache_manifest(**_manifest_kwargs())
    write_manifest(str(tmp_path), {**manifest, "complete": False})
    pdd._ensure_output_dir_compatible(str(tmp_path), manifest)


def test_incomplete_manifest_rejected_by_consumers(tmp_path):
    from nemo_automodel.components.datasets.llm.dspark_cache import read_manifest, write_manifest

    manifest = pdd.build_cache_manifest(**_manifest_kwargs())
    write_manifest(str(tmp_path), {**manifest, "complete": False})
    with pytest.raises(ValueError, match="incomplete"):
        read_manifest(str(tmp_path))
    assert read_manifest(str(tmp_path), allow_incomplete=True)["complete"] is False

    write_manifest(str(tmp_path), {**manifest, "complete": True})
    assert read_manifest(str(tmp_path))["complete"] is True


def test_tokenizer_chat_template_sha256():
    from nemo_automodel.components.datasets.llm.dspark_cache import tokenizer_chat_template_sha256

    with_template = tokenizer_chat_template_sha256(SimpleNamespace(chat_template="{{ messages }}"))
    without_template = tokenizer_chat_template_sha256(SimpleNamespace(chat_template=None))
    assert with_template != without_template
    assert with_template == tokenizer_chat_template_sha256(SimpleNamespace(chat_template="{{ messages }}"))


def test_tokenizer_chat_template_sha256_accepts_named_templates():
    from nemo_automodel.components.datasets.llm.dspark_cache import tokenizer_chat_template_sha256

    templates = {"default": "{{ messages }}", "tool_use": "{{ tools }}"}
    digest = tokenizer_chat_template_sha256(SimpleNamespace(chat_template=templates))
    reordered = {"tool_use": "{{ tools }}", "default": "{{ messages }}"}
    assert digest == tokenizer_chat_template_sha256(SimpleNamespace(chat_template=reordered))
    assert digest != tokenizer_chat_template_sha256(SimpleNamespace(chat_template={"default": "{{ messages }}"}))


class _NamedTemplateTokenizer:
    """Renders ``user -> [1, 2]`` and ``assistant -> [3, 7, 8]``; only ``7`` is inside the generation block."""

    eos_token_id = 0
    pad_token_id = 0
    bos_token_id = None
    padding_side = "right"

    def __init__(self, chat_template):
        self.chat_template = chat_template

    def apply_chat_template(self, messages, return_assistant_tokens_mask=False, add_generation_prompt=False, **kwargs):
        ids, mask = [], []
        for message in messages:
            if message["role"] == "assistant":
                ids += [3, 7, 8]
                mask += [0, 1, 0]
            else:
                ids += [1, 2]
                mask += [0, 0]
        if add_generation_prompt:
            ids.append(3)
            mask.append(0)
        out = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        if return_assistant_tokens_mask:
            out["assistant_masks"] = mask
        return out


def test_tokenizer_chat_template_sha256_keeps_order_without_default():
    """Without a ``default`` template, the order of named templates changes the loss mask and the hash."""
    from nemo_automodel.components.datasets.llm.dspark_cache import tokenizer_chat_template_sha256
    from nemo_automodel.components.datasets.llm.formatting_utils import format_chat_template

    generation = "{% generation %}{{ messages }}{% endgeneration %}tail"
    plain = "{{ messages }}"
    conversation = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    tool_first = _NamedTemplateTokenizer({"tool_use": generation, "other": plain})
    other_first = _NamedTemplateTokenizer({"other": plain, "tool_use": generation})

    def labels(tokenizer):
        return format_chat_template(tokenizer, conversation, eos_token_id=0, pad_token_id=0)["labels"]

    assert labels(tool_first) == [-100, -100, 7, -100]
    assert labels(other_first) == [-100, 3, 7, 8]
    assert tokenizer_chat_template_sha256(tool_first) != tokenizer_chat_template_sha256(other_first)
    assert tokenizer_chat_template_sha256(tool_first) == tokenizer_chat_template_sha256(
        SimpleNamespace(chat_template=dict(tool_first.chat_template))
    )


# ---------------------------------------------------------------------------
# build_dspark_target dispatch
# ---------------------------------------------------------------------------


def test_build_target_rejects_minimax():
    with pytest.raises(ValueError, match="multimodal"):
        tdb.build_dspark_target(
            cfg=_Cfg(),
            recipe_cfg=_recipe_cfg(),
            world_size=8,
            device=torch.device("cpu"),
            compute_dtype=torch.float32,
            model_type=list(MINIMAX_M3_MODEL_TYPES)[0],
            target_path="mm",
            trust_remote_code=False,
        )


@pytest.mark.parametrize(
    "model_type,builder_attr",
    [
        (DEEPSEEK_V4_MODEL_TYPE, "build_deepseek_v4_target"),
        (GLM_5_2_MODEL_TYPE, "build_glm_5_2_target"),
        (KIMI_K3_MODEL_TYPES[0], "build_kimi_k3_target"),
    ],
)
def test_build_target_dispatches_sharded_builders(monkeypatch, model_type, builder_attr):
    captured = {}

    def _fake_builder(**kwargs):
        captured.update(kwargs)
        return "target-config", "target-model", "distributed-setup"

    monkeypatch.setattr(tdb, builder_attr, _fake_builder)
    config, model = tdb.build_dspark_target(
        cfg=_Cfg({"x": 1}),
        recipe_cfg=_recipe_cfg(),
        world_size=16,
        device=torch.device("cuda"),
        compute_dtype=torch.bfloat16,
        model_type=model_type,
        target_path="big",
        trust_remote_code=True,
    )
    assert (config, model) == ("target-config", "target-model")
    assert captured["world_size"] == 16
    assert captured["target_path"] == "big"
    assert captured["trust_remote_code"] is True


@pytest.mark.parametrize("custom_backends", [False, True])
def test_build_target_dispatches_model_owned_v41_config(monkeypatch, custom_backends):
    captured = {}
    setup = object()
    model = SimpleNamespace(config=SimpleNamespace(text_config="target-text-config"))

    def _fake_setup(cfg, world_size):
        captured["world_size"] = world_size
        return setup

    def _fake_build(self, **kwargs):
        captured["options"] = self
        captured.update(kwargs)
        return model

    monkeypatch.setattr(tdb, "create_distributed_setup_from_config", _fake_setup)
    monkeypatch.setattr(tdb.DeepseekV41DSparkTargetConfig, "build", _fake_build)
    overrides = (
        dict(
            target_attn_backend="eager",
            target_dispatcher="torch",
            target_experts="torch",
            target_enable_fsdp_optimizations=False,
        )
        if custom_backends
        else {}
    )
    config, actual = tdb.build_dspark_target(
        cfg=_Cfg(),
        recipe_cfg=_recipe_cfg(**overrides),
        world_size=64,
        device=torch.device("cuda"),
        compute_dtype=torch.bfloat16,
        model_type=DEEPSEEK_V41_MODEL_TYPE,
        target_path="deepseek-v41",
        trust_remote_code=True,
    )
    assert config == "target-text-config"
    assert actual is model
    assert captured["world_size"] == 64
    assert captured["distributed_setup"] is setup
    assert captured["device"] == torch.device("cuda")
    assert captured["compute_dtype"] == torch.bfloat16
    options = captured["options"]
    assert options.target_path == "deepseek-v41"
    assert options.trust_remote_code is True
    assert options.attn_backend == ("eager" if custom_backends else "tilelang")
    assert options.dispatcher == ("torch" if custom_backends else "hybridep")
    assert options.experts == ("torch" if custom_backends else "torch_mm")
    assert options.enable_fsdp_optimizations is not custom_backends


def test_build_target_generic_replicated_path(monkeypatch):
    fake_model = SimpleNamespace(config=_config_stub(), to=lambda _d: fake_model)
    captured = {}

    def _fake_from_pretrained(path, **kwargs):
        captured["path"] = path
        captured.update(kwargs)
        return fake_model

    monkeypatch.setattr(tdb.NeMoAutoModelForCausalLM, "from_pretrained", _fake_from_pretrained)
    config, model = tdb.build_dspark_target(
        cfg=_Cfg(),
        recipe_cfg=_recipe_cfg(target_attn_implementation="eager"),
        world_size=4,
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
        model_type="qwen3",
        target_path="tiny-qwen3",
        trust_remote_code=False,
    )
    assert model is fake_model
    assert config is fake_model.config
    assert captured["path"] == "tiny-qwen3"
    assert captured["torch_dtype"] == torch.float32
    assert captured["attn_implementation"] == "eager"


# ---------------------------------------------------------------------------
# _make_sync_max_steps
# ---------------------------------------------------------------------------


def test_make_sync_max_steps_identity_without_process_group():
    import torch.distributed as dist

    if dist.is_initialized():
        pytest.skip("a process group is already initialized in this session")
    assert pdd._make_sync_max_steps(1, torch.device("cpu")) is None
    # world_size > 1 but no initialized process group also falls back to identity.
    assert pdd._make_sync_max_steps(8, torch.device("cpu")) is None


def test_make_sync_max_steps_all_reduce_over_single_process_group():
    """With a live (single-process gloo) group, the reducer all-reduces MAX."""
    import torch.distributed as dist

    if dist.is_initialized():
        pytest.skip("a process group is already initialized in this session")
    store = dist.HashStore()
    dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    try:
        sync = pdd._make_sync_max_steps(2, torch.device("cpu"))
        assert sync is not None
        assert sync(5) == 5  # MAX over the single rank is the rank's own value
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# run() end-to-end (world_size == 1, no process group)
# ---------------------------------------------------------------------------


class _TokenDataset(Dataset):
    def __init__(self, num_samples):
        self._n = num_samples

    def __len__(self):
        return self._n

    def __getitem__(self, index):
        return {
            "input_ids": torch.full((_SEQ,), index, dtype=torch.long),
            "attention_mask": torch.ones(_SEQ, dtype=torch.long),
            "loss_mask": torch.ones(_SEQ, dtype=torch.long),
        }


class _FakeTargetModel:
    def __init__(self):
        self.config = Qwen3Config(
            vocab_size=_VOCAB,
            hidden_size=_HIDDEN,
            intermediate_size=2 * _HIDDEN,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
        )
        self.embed = torch.nn.Embedding(_VOCAB, _HIDDEN)
        self.head = torch.nn.Linear(_HIDDEN, _VOCAB, bias=False)

    def to(self, _device):
        return self

    def eval(self):
        return self

    def requires_grad_(self, _requires_grad):
        return self

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head


class _FakeWrapper:
    def __init__(self, _model, target_layer_ids):
        self.target_layer_ids = list(target_layer_ids)

    def generate_batch(self, input_ids, attention_mask, loss_mask):
        bsz, seq_len = input_ids.shape
        return SimpleNamespace(
            input_ids=input_ids,
            loss_mask=loss_mask,
            target_hidden_states=torch.ones(bsz, seq_len, _HIDDEN * len(self.target_layer_ids)),
            target_last_hidden_states=torch.ones(bsz, seq_len, _HIDDEN),
        )


def test_run_writes_cache_single_process(monkeypatch, tmp_path):
    fake_model = _FakeTargetModel()
    monkeypatch.setattr(
        pdd,
        "initialize_distributed",
        lambda **_kw: SimpleNamespace(device=torch.device("cpu"), world_size=1, rank=0, is_main=True),
    )
    monkeypatch.setattr(pdd, "_read_target_model_type", lambda *_a, **_k: "qwen3")
    monkeypatch.setattr(tdb.NeMoAutoModelForCausalLM, "from_pretrained", lambda *_a, **_k: fake_model)
    monkeypatch.setattr(
        pdd.NeMoAutoTokenizer,
        "from_pretrained",
        lambda *_a, **_k: SimpleNamespace(chat_template="{{ messages }}", apply_chat_template=lambda *a, **k: None),
    )
    monkeypatch.setattr(pdd, "HFDSparkTargetModel", _FakeWrapper)
    loader_kwargs = {}
    monkeypatch.setattr(
        pdd,
        "build_eagle3_dataloader",
        lambda **_kw: (
            loader_kwargs.update(_kw)
            or DataLoader(
                _TokenDataset(3),
                batch_size=2,
                shuffle=False,
                collate_fn=lambda fs: {k: torch.stack([f[k] for f in fs], 0) for k in fs[0]},
                drop_last=False,
            )
        ),
    )

    cache_dir = str(tmp_path / "cache")
    cfg = _Cfg(
        {
            "dist_env": {"backend": "gloo"},
            "recipe_args": _recipe_cfg(
                cache_output_dir=cache_dir,
                mask_generation_prompt=True,
                chat_template_kwargs={"enable_thinking": False},
            ),
        }
    )
    assert pdd.run(cfg) == 0

    manifest = read_manifest(cache_dir)
    assert manifest["num_samples"] == 3
    # The loss-mask option reaches both the dataloader and the recorded input identity.
    assert loader_kwargs["mask_generation_prompt"] is True
    assert manifest["mask_generation_prompt"] is True
    assert loader_kwargs["chat_template_kwargs"] == {"enable_thinking": False}
    assert manifest["chat_template_kwargs"] == {"enable_thinking": False}
    assert manifest["target_layer_ids"] == _LAYERS
    dataset = CachedDSparkDataset(cache_dir)
    assert len(dataset) == 3
    assert dataset[0]["target_hidden_states"].shape == (_SEQ, _HIDDEN * len(_LAYERS))
    for i in range(3):
        assert torch.equal(dataset[i]["input_ids"], torch.full((_SEQ,), i, dtype=torch.long))
    loaded_embed, loaded_head = read_target_weight_modules(cache_dir)
    torch.testing.assert_close(loaded_embed.weight, fake_model.embed.weight.detach().float())
    torch.testing.assert_close(loaded_head.weight, fake_model.head.weight.detach().float())

    # Re-running the same config is idempotent: it overwrites the present shards and
    # still yields a valid cache (exercises the existing-shards overwrite path).
    assert pdd.run(cfg) == 0
    assert len(CachedDSparkDataset(cache_dir)) == 3


def test_main_parses_config_and_runs(monkeypatch):
    sentinel_cfg = object()
    monkeypatch.setattr(pdd, "parse_args_and_load_config", lambda config_path: sentinel_cfg)
    seen = {}

    def _fake_run(cfg):
        seen["cfg"] = cfg
        return 0

    monkeypatch.setattr(pdd, "run", _fake_run)
    assert pdd.main("some.yaml") == 0
    assert seen["cfg"] is sentinel_cfg


@pytest.mark.parametrize(
    ("field", "default", "other"),
    [("mask_generation_prompt", False, True), ("chat_template_kwargs", {}, {"enable_thinking": False})],
)
def test_manifest_without_a_later_field_matches_its_default(tmp_path, field, default, other):
    """Caches written before a field existed compare as its default (``MANIFEST_DEFAULTS``)."""
    from nemo_automodel.components.datasets.llm.dspark_cache import (
        manifest_mismatch_fields,
        read_manifest,
        write_manifest,
    )

    current = pdd.build_cache_manifest(**_manifest_kwargs())
    legacy = {k: v for k, v in current.items() if k != field}
    write_manifest(str(tmp_path), legacy)

    # The reader fills the field in, so the legacy cache compares (and trains) as the default.
    recorded = read_manifest(str(tmp_path), allow_incomplete=True)
    assert recorded[field] == default
    assert manifest_mismatch_fields(recorded, current) == []
    assert manifest_mismatch_fields(recorded, pdd.build_cache_manifest(**_manifest_kwargs(**{field: other}))) == [field]
    pdd._ensure_output_dir_compatible(str(tmp_path), current)  # no raise
