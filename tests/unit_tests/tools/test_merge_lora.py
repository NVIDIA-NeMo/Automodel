# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

TOOLS_DIR = Path(__file__).resolve().parents[3] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))


# ---------------------------------------------------------------------------
# _resolve_auto_cls
# ---------------------------------------------------------------------------


class TestResolveAutoCls:
    def test_explicit_model_class(self, tmp_path):
        from transformers import AutoModel

        from tools.merge_lora import _resolve_auto_cls

        cls = _resolve_auto_cls(str(tmp_path), model_class="AutoModel")
        assert cls is AutoModel

    def test_explicit_model_class_causal_lm(self, tmp_path):
        from transformers import AutoModelForCausalLM

        from tools.merge_lora import _resolve_auto_cls

        cls = _resolve_auto_cls(str(tmp_path), model_class="AutoModelForCausalLM")
        assert cls is AutoModelForCausalLM

    def test_explicit_invalid_class_raises(self, tmp_path):
        from tools.merge_lora import _resolve_auto_cls

        with pytest.raises(ValueError, match="Unknown model class"):
            _resolve_auto_cls(str(tmp_path), model_class="NoSuchAutoModel")

    def test_task_type_causal_lm(self, tmp_path):
        from transformers import AutoModelForCausalLM

        from tools.merge_lora import _resolve_auto_cls

        config = {"task_type": "CAUSAL_LM", "r": 8}
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))

        cls = _resolve_auto_cls(str(tmp_path))
        assert cls is AutoModelForCausalLM

    def test_task_type_feature_extraction(self, tmp_path):
        from transformers import AutoModel

        from tools.merge_lora import _resolve_auto_cls

        config = {"task_type": "FEATURE_EXTRACTION", "r": 8}
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))

        cls = _resolve_auto_cls(str(tmp_path))
        assert cls is AutoModel

    def test_task_type_seq_cls(self, tmp_path):
        from transformers import AutoModelForSequenceClassification

        from tools.merge_lora import _resolve_auto_cls

        config = {"task_type": "SEQ_CLS", "r": 8}
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))

        cls = _resolve_auto_cls(str(tmp_path))
        assert cls is AutoModelForSequenceClassification

    def test_task_type_seq_2_seq_lm(self, tmp_path):
        from transformers import AutoModelForSeq2SeqLM

        from tools.merge_lora import _resolve_auto_cls

        config = {"task_type": "SEQ_2_SEQ_LM", "r": 8}
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))

        cls = _resolve_auto_cls(str(tmp_path))
        assert cls is AutoModelForSeq2SeqLM

    def test_task_type_token_cls(self, tmp_path):
        from transformers import AutoModelForTokenClassification

        from tools.merge_lora import _resolve_auto_cls

        config = {"task_type": "TOKEN_CLS", "r": 8}
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))

        cls = _resolve_auto_cls(str(tmp_path))
        assert cls is AutoModelForTokenClassification

    def test_task_type_question_ans(self, tmp_path):
        from transformers import AutoModelForQuestionAnswering

        from tools.merge_lora import _resolve_auto_cls

        config = {"task_type": "QUESTION_ANS", "r": 8}
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))

        cls = _resolve_auto_cls(str(tmp_path))
        assert cls is AutoModelForQuestionAnswering

    def test_unknown_task_type_falls_back(self, tmp_path):
        from transformers import AutoModelForCausalLM

        from tools.merge_lora import _resolve_auto_cls

        config = {"task_type": "SOME_FUTURE_TASK", "r": 8}
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))

        cls = _resolve_auto_cls(str(tmp_path))
        assert cls is AutoModelForCausalLM

    def test_no_adapter_config_falls_back(self, tmp_path):
        from transformers import AutoModelForCausalLM

        from tools.merge_lora import _resolve_auto_cls

        cls = _resolve_auto_cls(str(tmp_path))
        assert cls is AutoModelForCausalLM

    def test_no_task_type_key_falls_back(self, tmp_path):
        from transformers import AutoModelForCausalLM

        from tools.merge_lora import _resolve_auto_cls

        config = {"r": 8, "lora_alpha": 16}
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))

        cls = _resolve_auto_cls(str(tmp_path))
        assert cls is AutoModelForCausalLM

    def test_explicit_overrides_adapter_config(self, tmp_path):
        from transformers import AutoModel

        from tools.merge_lora import _resolve_auto_cls

        config = {"task_type": "CAUSAL_LM", "r": 8}
        (tmp_path / "adapter_config.json").write_text(json.dumps(config))

        cls = _resolve_auto_cls(str(tmp_path), model_class="AutoModel")
        assert cls is AutoModel


# ---------------------------------------------------------------------------
# _clean_quantization_config
# ---------------------------------------------------------------------------


class TestCleanQuantizationConfig:
    def test_removes_quantization_config(self, tmp_path):
        from tools.merge_lora import _clean_quantization_config

        config = {"hidden_size": 64, "quantization_config": {"bits": 4}}
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))

        _clean_quantization_config(str(tmp_path))

        result = json.loads(config_path.read_text())
        assert "quantization_config" not in result
        assert result["hidden_size"] == 64

    def test_removes_pretraining_tp(self, tmp_path):
        from tools.merge_lora import _clean_quantization_config

        config = {"hidden_size": 64, "pretraining_tp": 2}
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))

        _clean_quantization_config(str(tmp_path))

        result = json.loads(config_path.read_text())
        assert "pretraining_tp" not in result

    def test_removes_both_keys(self, tmp_path):
        from tools.merge_lora import _clean_quantization_config

        config = {"hidden_size": 64, "quantization_config": {}, "pretraining_tp": 1}
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))

        _clean_quantization_config(str(tmp_path))

        result = json.loads(config_path.read_text())
        assert "quantization_config" not in result
        assert "pretraining_tp" not in result
        assert result["hidden_size"] == 64

    def test_no_op_when_keys_absent(self, tmp_path):
        from tools.merge_lora import _clean_quantization_config

        config = {"hidden_size": 64, "num_layers": 2}
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps(config))

        _clean_quantization_config(str(tmp_path))

        result = json.loads(config_path.read_text())
        assert result == config

    def test_no_op_when_config_missing(self, tmp_path):
        from tools.merge_lora import _clean_quantization_config

        _clean_quantization_config(str(tmp_path / "nonexistent"))


# ---------------------------------------------------------------------------
# dequantize_model
# ---------------------------------------------------------------------------


class _FakeQuantState:
    """Mimics ``bitsandbytes.functional.QuantState``: attributes plus a read-only ``__getitem__``."""

    def __init__(self, dtype: torch.dtype) -> None:
        self.dtype = dtype

    def __getitem__(self, idx: int) -> torch.dtype | None:
        return [None, None, self.dtype][idx]


class _FakeLinear4bit(nn.Module):
    """Mimics ``bnb.nn.Linear4bit`` as a real ``nn.Module`` subclass."""

    def __init__(self, in_features, out_features, bias=True, quant_state=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.weight.quant_state = quant_state or _FakeQuantState(torch.float16)
        if bias:
            self.bias = nn.Parameter(torch.randn(out_features))
        else:
            self.bias = None


class TestDequantizeModel:
    def _patch_bnb(self, fake_dequant):
        """Context manager that patches bitsandbytes so ``dequantize_model`` can import it."""
        mock_bnb = MagicMock()
        mock_bnb.nn.Linear4bit = _FakeLinear4bit
        mock_functional = MagicMock()
        mock_functional.dequantize_4bit = fake_dequant
        return patch.dict(
            "sys.modules",
            {
                "bitsandbytes": mock_bnb,
                "bitsandbytes.nn": mock_bnb.nn,
                "bitsandbytes.functional": mock_functional,
            },
        )

    def test_replaces_linear4bit_with_linear(self):
        from tools.merge_lora import dequantize_model

        model = nn.Module()
        model.add_module("layer", _FakeLinear4bit(16, 32, bias=False))

        fake_dequant = MagicMock(return_value=torch.randn(32, 16).to(torch.float16))
        with self._patch_bnb(fake_dequant):
            result = dequantize_model(model, dtype=torch.float16, device="cpu")

        assert isinstance(result.layer, nn.Linear)
        assert result.layer.weight.dtype == torch.float16
        assert result.layer.bias is None
        assert result.is_loaded_in_4bit is False

    def test_dequantizes_to_requested_dtype(self) -> None:
        """The requested dtype reaches ``dequantize_4bit`` without changing the stored quant state."""
        from tools.merge_lora import dequantize_model

        layer = _FakeLinear4bit(16, 32, bias=False)
        stored_state = layer.weight.quant_state
        model = nn.Module()
        model.add_module("layer", layer)

        fake_dequant = MagicMock(return_value=torch.randn(32, 16).to(torch.bfloat16))
        with self._patch_bnb(fake_dequant):
            result = dequantize_model(model, dtype=torch.bfloat16, device="cpu")

        assert fake_dequant.call_args.kwargs["quant_state"].dtype == torch.bfloat16
        assert stored_state.dtype == torch.float16
        assert result.layer.weight.dtype == torch.bfloat16

    def test_handles_nested_module_replacement(self):
        """Verify that a 4-bit module nested inside a submodule gets replaced."""
        from tools.merge_lora import dequantize_model

        parent = nn.Module()
        child = nn.Module()
        parent.add_module("sub", child)
        child.add_module("proj", _FakeLinear4bit(8, 8, bias=False))

        fake_dequant = MagicMock(return_value=torch.randn(8, 8).to(torch.float16))
        with self._patch_bnb(fake_dequant):
            dequantize_model(parent, dtype=torch.float16, device="cpu")

        assert isinstance(parent.sub.proj, nn.Linear)
        assert parent.sub.proj.weight.dtype == torch.float16

    def test_preserves_bias(self):
        """When the 4-bit module has a bias, the replacement keeps it."""
        from tools.merge_lora import dequantize_model

        model = nn.Module()
        model.add_module("biased", _FakeLinear4bit(4, 4, bias=True))

        fake_dequant = MagicMock(return_value=torch.randn(4, 4).to(torch.float32))
        with self._patch_bnb(fake_dequant):
            dequantize_model(model, dtype=torch.float32, device="cpu")

        assert isinstance(model.biased, nn.Linear)
        assert model.biased.bias is not None
        assert model.biased.weight.shape == (4, 4)

    def test_skips_non_4bit_modules(self):
        """Regular ``nn.Linear`` modules should not be touched."""
        from tools.merge_lora import dequantize_model

        model = nn.Module()
        original = nn.Linear(4, 4)
        model.add_module("regular", original)

        fake_dequant = MagicMock()
        with self._patch_bnb(fake_dequant):
            dequantize_model(model, dtype=torch.float16, device="cpu")

        fake_dequant.assert_not_called()
        assert model.regular is original

    def test_top_level_module_replacement(self):
        """A 4-bit module registered at the top level (no dot in name) is replaced."""
        from tools.merge_lora import dequantize_model

        model = nn.Module()
        model.add_module("top", _FakeLinear4bit(4, 8, bias=False))

        fake_dequant = MagicMock(return_value=torch.randn(8, 4).to(torch.float16))
        with self._patch_bnb(fake_dequant):
            dequantize_model(model, dtype=torch.float16, device="cpu")

        assert isinstance(model.top, nn.Linear)
        assert model.top.in_features == 4
        assert model.top.out_features == 8


# ---------------------------------------------------------------------------
# parse_args
# ---------------------------------------------------------------------------


class TestParseArgs:
    def test_required_args(self, monkeypatch):
        from tools.merge_lora import parse_args

        monkeypatch.setattr(
            sys,
            "argv",
            ["prog", "--base-model", "my-model", "--adapter-path", "/a", "--output-dir", "/o"],
        )
        args = parse_args()
        assert args.base_model == "my-model"
        assert args.adapter_path == "/a"
        assert args.output_dir == "/o"

    def test_defaults(self, monkeypatch):
        from tools.merge_lora import parse_args

        monkeypatch.setattr(
            sys,
            "argv",
            ["prog", "-m", "m", "-a", "/a", "-o", "/o"],
        )
        args = parse_args()
        assert args.qlora is False
        assert args.dtype == "float16"
        assert args.device == "auto"
        assert args.no_save_tokenizer is False
        assert args.trust_remote_code is False
        assert args.model_class is None
        assert args.automodel_native_export is False

    def test_all_flags(self, monkeypatch):
        from tools.merge_lora import parse_args

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "-m",
                "model",
                "-a",
                "/adapter",
                "-o",
                "/out",
                "--qlora",
                "--dtype",
                "bfloat16",
                "--device",
                "cpu",
                "--no-save-tokenizer",
                "--trust-remote-code",
                "--model-class",
                "AutoModel",
            ],
        )
        args = parse_args()
        assert args.qlora is True
        assert args.dtype == "bfloat16"
        assert args.device == "cpu"
        assert args.no_save_tokenizer is True
        assert args.trust_remote_code is True
        assert args.model_class == "AutoModel"

    def test_short_flags(self, monkeypatch):
        from tools.merge_lora import parse_args

        monkeypatch.setattr(
            sys,
            "argv",
            ["prog", "-m", "base", "-a", "adapter", "-o", "output"],
        )
        args = parse_args()
        assert args.base_model == "base"
        assert args.adapter_path == "adapter"
        assert args.output_dir == "output"

    def test_missing_required_arg_exits(self, monkeypatch):
        from tools.merge_lora import parse_args

        monkeypatch.setattr(sys, "argv", ["prog", "--base-model", "m"])
        with pytest.raises(SystemExit):
            parse_args()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


class TestMain:
    def test_main_delegates_to_merge_lora(self, monkeypatch):
        from tools import merge_lora as merge_mod

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "-m",
                "/model",
                "-a",
                "/adapter",
                "-o",
                "/out",
                "--qlora",
                "--dtype",
                "bfloat16",
                "--device",
                "cpu",
                "--no-save-tokenizer",
                "--trust-remote-code",
                "--model-class",
                "AutoModel",
            ],
        )

        captured = {}

        def fake_merge(**kwargs):
            captured.update(kwargs)

        monkeypatch.setattr(merge_mod, "merge_lora", fake_merge)
        merge_mod.main()

        assert captured["base_model"] == "/model"
        assert captured["adapter_path"] == "/adapter"
        assert captured["output_dir"] == "/out"
        assert captured["qlora"] is True
        assert captured["dtype"] == "bfloat16"
        assert captured["device"] == "cpu"
        assert captured["save_tokenizer"] is False
        assert captured["trust_remote_code"] is True
        assert captured["model_class"] == "AutoModel"

    def test_main_default_save_tokenizer_true(self, monkeypatch):
        from tools import merge_lora as merge_mod

        monkeypatch.setattr(
            sys,
            "argv",
            ["prog", "-m", "/m", "-a", "/a", "-o", "/o"],
        )

        captured = {}

        def fake_merge(**kwargs):
            captured.update(kwargs)

        monkeypatch.setattr(merge_mod, "merge_lora", fake_merge)
        merge_mod.main()

        assert captured["save_tokenizer"] is True
        assert captured["model_class"] is None


# ---------------------------------------------------------------------------
# merge_lora
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tied,target_modules,multimodal",
    [
        (True, ["lm_head"], False),
        (False, ["lm_head"], False),
        (True, ["q_proj"], False),
        (True, ["embed_tokens"], False),
        (True, ["embed_tokens", "lm_head"], False),
        (True, ["lm_head"], True),
    ],
    ids=["tied-head", "untied-head", "tied-projection", "tied-input", "tied-input-and-head", "tied-vlm-head"],
)
def test_merge_lora_preserves_tied_embedding_outputs(
    tmp_path: Path, tied: bool, target_modules: list[str], multimodal: bool
) -> None:
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        LlamaConfig,
        LlamaForCausalLM,
        SmolVLMConfig,
        SmolVLMForConditionalGeneration,
    )

    from tools.merge_lora import merge_lora

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=tied,
        pad_token_id=0,
    )
    auto_cls = AutoModelForCausalLM
    if multimodal:
        config = SmolVLMConfig(
            text_config=config.to_dict(),
            vision_config={
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "image_size": 16,
                "patch_size": 4,
            },
            tie_word_embeddings=tied,
            pad_token_id=0,
            image_token_id=31,
        )
        base = SmolVLMForConditionalGeneration(config).eval()
        auto_cls = AutoModelForImageTextToText
    else:
        base = LlamaForCausalLM(config).eval()
    original_embeddings = base.get_input_embeddings().weight.detach().clone()
    base_dir, adapter_dir, output_dir = (tmp_path / name for name in ("base", "adapter", "merged"))
    base.save_pretrained(base_dir)
    model = get_peft_model(
        base, LoraConfig(r=2, lora_alpha=4, target_modules=target_modules, task_type="CAUSAL_LM")
    ).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.normal_(0, 0.1)
        input_ids = torch.tensor([[1, 4, 5, 6]])
        expected_embeddings = model.get_input_embeddings()(input_ids)
        expected_logits = model(input_ids).logits
    model.save_pretrained(adapter_dir, save_embedding_layers=False)

    merge_lora(
        str(base_dir),
        str(adapter_dir),
        str(output_dir),
        dtype="float32",
        device="cpu",
        save_tokenizer=False,
        model_class=auto_cls.__name__ if multimodal else None,
    )

    merged = auto_cls.from_pretrained(output_dir).eval()
    torch.testing.assert_close(merged.get_input_embeddings()(input_ids), expected_embeddings, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(merged(input_ids).logits, expected_logits, rtol=1e-5, atol=1e-6)
    if "embed_tokens" not in target_modules:
        torch.testing.assert_close(merged.get_input_embeddings().weight, original_embeddings, rtol=0, atol=0)
    expected_tied = tied and target_modules == ["q_proj"]
    assert merged.config.tie_word_embeddings is expected_tied
    assert merged.config.get_text_config().tie_word_embeddings is expected_tied
    assert (merged.get_input_embeddings().weight is merged.get_output_embeddings().weight) is expected_tied
    assert ("lm_head.weight" in load_file(output_dir / "model.safetensors")) is not expected_tied


class TestMergeLoraFunction:
    def _make_mock_model(self):
        mock_model = MagicMock()
        mock_model.named_parameters.return_value = []
        mock_model.named_modules.return_value = []
        return mock_model

    def test_opt_in_automodel_export_uses_torch_backend(self, tmp_path, monkeypatch):
        import nemo_automodel
        from nemo_automodel.components.models.common import BackendConfig
        from tools import merge_lora as merge_mod

        adapter_dir = tmp_path / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 192, "lora_alpha": 384}),
            encoding="utf-8",
        )
        (adapter_dir / "automodel_peft_config.json").write_text(
            json.dumps({"moe_rank_scaling": True}), encoding="utf-8"
        )
        model = self._make_mock_model()
        automodel_cls = MagicMock()
        automodel_cls.from_pretrained.return_value = model
        native_export = MagicMock()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "prog",
                "-m",
                "/fake/model",
                "-a",
                str(adapter_dir),
                "-o",
                str(tmp_path / "merged"),
                "--dtype",
                "bfloat16",
                "--no-save-tokenizer",
                "--automodel-native-export",
            ],
        )

        with patch.dict(
            nemo_automodel.__dict__,
            {
                "NeMoAutoModelForCausalLM": automodel_cls,
                "export_merged_peft_checkpoint": native_export,
            },
        ):
            merge_mod.main()

        load_kwargs = automodel_cls.from_pretrained.call_args.kwargs
        # Without --backend only the linear kernel is set; the other fields keep the defaults of the machine.
        assert load_kwargs["backend"] == BackendConfig(linear="torch")
        assert load_kwargs["peft_config"].dim == 192
        assert load_kwargs["peft_config"].moe_rank_scaling is True
        native_export.assert_called_once_with(
            model,
            adapter_path=str(adapter_dir),
            output_dir=str(tmp_path / "merged"),
        )

    @pytest.mark.parametrize(
        ("backend_args", "expected", "error"),
        [
            (
                ["attn=sdpa", "experts=torch", "dispatcher=torch"],
                {"attn": "sdpa", "experts": "torch", "dispatcher": "torch"},
                None,
            ),
            # Values that are the default on no machine, so the case fails when the option, or any item
            # after the first, is ignored. The case above passes values that are the defaults without CUDA.
            (["attn=eager", "rms_norm=torch"], {"attn": "eager", "rms_norm": "torch"}, None),
            (["kernel=torch"], None, "--backend expects FIELD=VALUE"),
            (["attn"], None, "--backend expects FIELD=VALUE"),
            (["attn="], None, "--backend expects FIELD=VALUE"),
            (["fake_balanced_gate=false"], None, "string-valued BackendConfig field"),
        ],
    )
    def test_automodel_export_backend_option_replaces_backend_fields(
        self, tmp_path, monkeypatch, backend_args, expected, error
    ):
        import nemo_automodel
        from nemo_automodel.components.models.common import BackendConfig
        from tools import merge_lora as merge_mod

        adapter_dir = tmp_path / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 8, "lora_alpha": 32}), encoding="utf-8"
        )
        (adapter_dir / "automodel_peft_config.json").write_text("{}", encoding="utf-8")
        automodel_cls = MagicMock()
        argv = ["prog", "-m", "/fake/model", "-a", str(adapter_dir), "-o", str(tmp_path / "merged")]
        monkeypatch.setattr(
            sys, "argv", [*argv, "--no-save-tokenizer", "--automodel-native-export", "--backend", *backend_args]
        )

        with patch.dict(
            nemo_automodel.__dict__,
            {"NeMoAutoModelForCausalLM": automodel_cls, "export_merged_peft_checkpoint": MagicMock()},
        ):
            if error is not None:
                with pytest.raises(ValueError, match=error):
                    merge_mod.main()
                automodel_cls.from_pretrained.assert_not_called()
                return
            merge_mod.main()

        assert automodel_cls.from_pretrained.call_args.kwargs["backend"] == BackendConfig(linear="torch", **expected)

    def test_backend_option_requires_automodel_native_export(self, monkeypatch):
        from tools import merge_lora as merge_mod

        monkeypatch.setattr(
            sys, "argv", ["prog", "-m", "/model", "-a", "/adapter", "-o", "/out", "--backend", "attn=sdpa"]
        )
        with pytest.raises(ValueError, match="--backend requires --automodel-native-export"):
            merge_mod.main()

    def test_automodel_native_export_rejects_qlora(self, monkeypatch):
        from tools import merge_lora as merge_mod

        monkeypatch.setattr(
            sys,
            "argv",
            ["prog", "-m", "/model", "-a", "/adapter", "-o", "/out", "--qlora", "--automodel-native-export"],
        )
        with pytest.raises(ValueError, match="--qlora cannot be combined"):
            merge_mod.main()

    @patch("tools.merge_lora.gc")
    @patch("tools.merge_lora.torch")
    def test_lora_merge_basic_path(self, mock_torch, mock_gc, tmp_path, monkeypatch):
        from tools.merge_lora import merge_lora

        mock_torch.float16 = torch.float16
        mock_torch.no_grad.return_value.__enter__ = MagicMock()
        mock_torch.no_grad.return_value.__exit__ = MagicMock()

        mock_model = self._make_mock_model()
        mock_peft_model = MagicMock()
        mock_peft_model.merge_and_unload.return_value = mock_model

        mock_auto = MagicMock()
        mock_auto.__name__ = "AutoModelForCausalLM"
        mock_auto.from_pretrained.return_value = mock_model
        mock_peft_cls = MagicMock()
        mock_peft_cls.from_pretrained.return_value = mock_peft_model

        with patch("tools.merge_lora._resolve_auto_cls", return_value=mock_auto):
            with patch.dict(
                "sys.modules",
                {
                    "peft": MagicMock(PeftModel=mock_peft_cls),
                    "transformers": MagicMock(
                        AutoTokenizer=MagicMock(),
                    ),
                },
            ):
                merge_lora(
                    base_model="/fake/model",
                    adapter_path="/fake/adapter",
                    output_dir=str(tmp_path / "out"),
                    qlora=False,
                    dtype="float16",
                    device="cpu",
                    save_tokenizer=False,
                )

        mock_auto.from_pretrained.assert_called_once()
        mock_peft_cls.from_pretrained.assert_called_once()
        mock_peft_model.merge_and_unload.assert_called_once()
        mock_model.save_pretrained.assert_called_once()

    @patch("tools.merge_lora.gc")
    @patch("tools.merge_lora.torch")
    def test_lora_merge_qlora_path(self, mock_torch, mock_gc, tmp_path):
        from tools.merge_lora import merge_lora

        mock_torch.float16 = torch.float16
        mock_torch.no_grad.return_value.__enter__ = MagicMock()
        mock_torch.no_grad.return_value.__exit__ = MagicMock()

        mock_model = self._make_mock_model()
        mock_peft_model = MagicMock()
        mock_peft_model.merge_and_unload.return_value = mock_model

        mock_auto = MagicMock()
        mock_auto.__name__ = "AutoModelForCausalLM"
        mock_auto.from_pretrained.return_value = mock_model
        mock_peft_cls = MagicMock()
        mock_peft_cls.from_pretrained.return_value = mock_peft_model
        mock_tokenizer_cls = MagicMock()
        mock_bnb_config_cls = MagicMock()
        mock_dequantize = MagicMock(return_value=mock_model)

        with patch("tools.merge_lora._resolve_auto_cls", return_value=mock_auto):
            with patch.dict(
                "sys.modules",
                {
                    "peft": MagicMock(PeftModel=mock_peft_cls),
                    "transformers": MagicMock(
                        AutoTokenizer=mock_tokenizer_cls,
                        BitsAndBytesConfig=mock_bnb_config_cls,
                    ),
                },
            ):
                with patch("tools.merge_lora.dequantize_model", mock_dequantize):
                    merge_lora(
                        base_model="/fake/model",
                        adapter_path="/fake/adapter",
                        output_dir=str(tmp_path / "out"),
                        qlora=True,
                        dtype="float16",
                        device="cpu",
                        save_tokenizer=False,
                    )

        mock_dequantize.assert_called_once()
        load_kwargs = mock_auto.from_pretrained.call_args
        assert "quantization_config" in load_kwargs.kwargs or any(
            "quantization_config" in str(a) for a in load_kwargs.args
        )

    @patch("tools.merge_lora.gc")
    @patch("tools.merge_lora.torch")
    def test_lora_merge_saves_tokenizer(self, mock_torch, mock_gc, tmp_path):
        from tools.merge_lora import merge_lora

        mock_torch.float16 = torch.float16

        mock_model = self._make_mock_model()
        mock_peft_model = MagicMock()
        mock_peft_model.merge_and_unload.return_value = mock_model

        mock_auto = MagicMock()
        mock_auto.__name__ = "AutoModelForCausalLM"
        mock_auto.from_pretrained.return_value = mock_model
        mock_peft_cls = MagicMock()
        mock_peft_cls.from_pretrained.return_value = mock_peft_model
        mock_tokenizer_cls = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer

        with patch("tools.merge_lora._resolve_auto_cls", return_value=mock_auto):
            with patch.dict(
                "sys.modules",
                {
                    "peft": MagicMock(PeftModel=mock_peft_cls),
                    "transformers": MagicMock(
                        AutoTokenizer=mock_tokenizer_cls,
                    ),
                },
            ):
                merge_lora(
                    base_model="/fake/model",
                    adapter_path="/fake/adapter",
                    output_dir=str(tmp_path / "out"),
                    dtype="float16",
                    device="cpu",
                    save_tokenizer=True,
                )

        mock_tokenizer_cls.from_pretrained.assert_called_once()
        mock_tokenizer.save_pretrained.assert_called_once()

    @patch("tools.merge_lora.gc")
    @patch("tools.merge_lora.torch")
    def test_vlm_processor_artifacts_are_saved(self, mock_torch, mock_gc, tmp_path):
        """The merged output contains processor artifacts if save_tokenizer is True."""
        from tools.merge_lora import merge_lora

        mock_torch.float16 = torch.float16

        mock_model = self._make_mock_model()
        mock_peft_model = MagicMock()
        mock_peft_model.merge_and_unload.return_value = mock_model

        mock_auto = MagicMock()
        mock_auto.__name__ = "AutoModelForImageTextToText"
        mock_auto.from_pretrained.return_value = mock_model
        mock_peft_cls = MagicMock()
        mock_peft_cls.from_pretrained.return_value = mock_peft_model

        mock_processor = MagicMock()
        mock_processor_cls = MagicMock()
        mock_processor_cls.from_pretrained.return_value = mock_processor

        mock_tokenizer = MagicMock()
        mock_tokenizer_cls = MagicMock()
        mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer

        output_dir = tmp_path / "out"
        with patch("tools.merge_lora._resolve_auto_cls", return_value=mock_auto):
            with patch.dict(
                "sys.modules",
                {
                    "peft": MagicMock(PeftModel=mock_peft_cls),
                    "transformers": MagicMock(
                        AutoTokenizer=mock_tokenizer_cls,
                        AutoProcessor=mock_processor_cls,
                    ),
                },
            ):
                merge_lora(
                    base_model="/fake/vlm",
                    adapter_path="/fake/adapter",
                    output_dir=str(output_dir),
                    dtype="float16",
                    device="cpu",
                    save_tokenizer=True,
                    trust_remote_code=True,
                )

        mock_processor_cls.from_pretrained.assert_called_once_with("/fake/vlm", trust_remote_code=True)
        mock_processor.save_pretrained.assert_called_once_with(str(output_dir))
        mock_tokenizer_cls.from_pretrained.assert_called_once()
        mock_tokenizer.save_pretrained.assert_called_once()

    @patch("tools.merge_lora.gc")
    @patch("tools.merge_lora.torch")
    def test_vlm_processor_artifacts_are_reloadable(self, mock_torch, mock_gc, tmp_path):
        """The merged output contains processor artifacts that AutoProcessor can reload."""
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import (
            AutoProcessor,
            CLIPImageProcessor,
            CLIPProcessor,
            PreTrainedTokenizerFast,
        )

        from tools.merge_lora import merge_lora

        mock_torch.float16 = torch.float16

        tokenizer_backend = Tokenizer(
            WordLevel(
                vocab={"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "a": 4},
                unk_token="<unk>",
            )
        )
        tokenizer_backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer_backend,
            unk_token="<unk>",
            pad_token="<pad>",
            bos_token="<s>",
            eos_token="</s>",
        )
        image_processor = CLIPImageProcessor(
            size={"shortest_edge": 32},
            crop_size={"height": 32, "width": 32},
        )
        base_dir = tmp_path / "base"
        CLIPProcessor(
            image_processor=image_processor,
            tokenizer=tokenizer,
        ).save_pretrained(base_dir)

        mock_model = self._make_mock_model()
        mock_peft_model = MagicMock()
        mock_peft_model.merge_and_unload.return_value = mock_model

        mock_auto = MagicMock()
        mock_auto.__name__ = "AutoModelForImageTextToText"
        mock_auto.from_pretrained.return_value = mock_model
        mock_peft_cls = MagicMock()
        mock_peft_cls.from_pretrained.return_value = mock_peft_model
        mock_tokenizer_cls = MagicMock()
        mock_tokenizer_cls.from_pretrained.return_value = MagicMock()

        output_dir = tmp_path / "out"
        with patch("tools.merge_lora._resolve_auto_cls", return_value=mock_auto):
            with patch.dict(
                "sys.modules",
                {
                    "peft": MagicMock(PeftModel=mock_peft_cls),
                    "nemo_automodel._transformers.auto_tokenizer": MagicMock(NeMoAutoTokenizer=mock_tokenizer_cls),
                },
            ):
                merge_lora(
                    base_model=str(base_dir),
                    adapter_path="/fake/adapter",
                    output_dir=str(output_dir),
                    dtype="float16",
                    device="cpu",
                    save_tokenizer=True,
                )

        reloaded = AutoProcessor.from_pretrained(output_dir)
        assert isinstance(reloaded, CLIPProcessor)
        assert reloaded.image_processor is not None
        assert reloaded.image_processor.size["shortest_edge"] == 32
        assert reloaded.image_processor.crop_size["height"] == 32

    @patch("tools.merge_lora.gc")
    @patch("tools.merge_lora.torch")
    def test_processor_save_failure_still_saves_tokenizer(self, mock_torch, mock_gc, tmp_path):
        """A processor that loads but fails to serialize must not block tokenizer saving."""
        from tools.merge_lora import merge_lora

        mock_torch.float16 = torch.float16

        mock_model = self._make_mock_model()
        mock_peft_model = MagicMock()
        mock_peft_model.merge_and_unload.return_value = mock_model

        mock_auto = MagicMock()
        mock_auto.__name__ = "AutoModelForMultimodalLM"
        mock_auto.from_pretrained.return_value = mock_model
        mock_peft_cls = MagicMock()
        mock_peft_cls.from_pretrained.return_value = mock_peft_model

        # Processor loads successfully but raises during save_pretrained.
        mock_processor = MagicMock()
        mock_processor.save_pretrained.side_effect = OSError("disk full")
        mock_processor_cls = MagicMock()
        mock_processor_cls.from_pretrained.return_value = mock_processor

        output_dir = tmp_path / "out"

        def save_tok(path, **kwargs):
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "StubTokenizer"}))

        mock_tokenizer = MagicMock()
        mock_tokenizer.save_pretrained.side_effect = save_tok
        mock_tokenizer_cls = MagicMock()
        mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer

        with patch("tools.merge_lora._resolve_auto_cls", return_value=mock_auto):
            with patch.dict(
                "sys.modules",
                {
                    "peft": MagicMock(PeftModel=mock_peft_cls),
                    "transformers": MagicMock(
                        AutoTokenizer=mock_tokenizer_cls,
                        AutoProcessor=mock_processor_cls,
                    ),
                },
            ):
                merge_lora(
                    base_model="/fake/vlm",
                    adapter_path="/fake/adapter",
                    output_dir=str(output_dir),
                    dtype="float16",
                    device="cpu",
                    save_tokenizer=True,
                )

        mock_processor.save_pretrained.assert_called_once()
        # The processor failure is contained: tokenizer artifacts are still written.
        mock_tokenizer.save_pretrained.assert_called_once()
        assert (output_dir / "tokenizer_config.json").is_file()

    @patch("tools.merge_lora.gc")
    @patch("tools.merge_lora.torch")
    def test_processor_load_failure_falls_back_to_tokenizer(self, mock_torch, mock_gc, tmp_path):
        """A processor load failure still allows tokenizer artifacts to be saved."""
        from tools.merge_lora import merge_lora

        mock_torch.float16 = torch.float16

        mock_model = self._make_mock_model()
        mock_peft_model = MagicMock()
        mock_peft_model.merge_and_unload.return_value = mock_model

        mock_auto = MagicMock()
        mock_auto.__name__ = "AutoModelForCausalLM"
        mock_auto.from_pretrained.return_value = mock_model
        mock_peft_cls = MagicMock()
        mock_peft_cls.from_pretrained.return_value = mock_peft_model

        mock_processor_cls = MagicMock()
        mock_processor_cls.from_pretrained.side_effect = ValueError("no processor")

        mock_tokenizer = MagicMock()
        mock_tokenizer_cls = MagicMock()
        mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer

        with patch("tools.merge_lora._resolve_auto_cls", return_value=mock_auto):
            with patch.dict(
                "sys.modules",
                {
                    "peft": MagicMock(PeftModel=mock_peft_cls),
                    "transformers": MagicMock(
                        AutoTokenizer=mock_tokenizer_cls,
                        AutoProcessor=mock_processor_cls,
                    ),
                },
            ):
                merge_lora(
                    base_model="/fake/text-model",
                    adapter_path="/fake/adapter",
                    output_dir=str(tmp_path / "out"),
                    dtype="float16",
                    device="cpu",
                    save_tokenizer=True,
                )

        mock_processor_cls.from_pretrained.assert_called_once()
        mock_tokenizer.save_pretrained.assert_called_once()

    @patch("tools.merge_lora.gc")
    @patch("tools.merge_lora.torch")
    def test_lora_merge_tokenizer_failure_is_warning(self, mock_torch, mock_gc, tmp_path):
        """If tokenizer save fails, merge_lora logs a warning but does not raise."""
        from tools.merge_lora import merge_lora

        mock_torch.float16 = torch.float16

        mock_model = self._make_mock_model()
        mock_peft_model = MagicMock()
        mock_peft_model.merge_and_unload.return_value = mock_model

        mock_auto = MagicMock()
        mock_auto.__name__ = "AutoModelForCausalLM"
        mock_auto.from_pretrained.return_value = mock_model
        mock_peft_cls = MagicMock()
        mock_peft_cls.from_pretrained.return_value = mock_peft_model
        mock_tokenizer_cls = MagicMock()
        mock_tokenizer_cls.from_pretrained.side_effect = RuntimeError("no tokenizer")

        with patch("tools.merge_lora._resolve_auto_cls", return_value=mock_auto):
            with patch.dict(
                "sys.modules",
                {
                    "peft": MagicMock(PeftModel=mock_peft_cls),
                    "transformers": MagicMock(
                        AutoTokenizer=mock_tokenizer_cls,
                    ),
                },
            ):
                merge_lora(
                    base_model="/fake/model",
                    adapter_path="/fake/adapter",
                    output_dir=str(tmp_path / "out"),
                    dtype="float16",
                    device="cpu",
                    save_tokenizer=True,
                )

    @patch("tools.merge_lora.gc")
    @patch("tools.merge_lora.torch")
    def test_qlora_cleans_quantization_config(self, mock_torch, mock_gc, tmp_path):
        from tools.merge_lora import merge_lora

        mock_torch.float16 = torch.float16

        mock_model = self._make_mock_model()
        mock_peft_model = MagicMock()
        mock_peft_model.merge_and_unload.return_value = mock_model

        output_dir = str(tmp_path / "out")

        def fake_save(path, **kwargs):
            import os

            os.makedirs(path, exist_ok=True)
            config = {"hidden_size": 64, "quantization_config": {"bits": 4}}
            with open(os.path.join(path, "config.json"), "w") as f:
                json.dump(config, f)

        mock_model.save_pretrained.side_effect = fake_save

        mock_auto = MagicMock()
        mock_auto.__name__ = "AutoModelForCausalLM"
        mock_auto.from_pretrained.return_value = mock_model
        mock_peft_cls = MagicMock()
        mock_peft_cls.from_pretrained.return_value = mock_peft_model
        mock_bnb_config = MagicMock()
        mock_dequantize = MagicMock(return_value=mock_model)

        with patch("tools.merge_lora._resolve_auto_cls", return_value=mock_auto):
            with patch.dict(
                "sys.modules",
                {
                    "peft": MagicMock(PeftModel=mock_peft_cls),
                    "transformers": MagicMock(
                        AutoTokenizer=MagicMock(),
                        BitsAndBytesConfig=mock_bnb_config,
                    ),
                },
            ):
                with patch("tools.merge_lora.dequantize_model", mock_dequantize):
                    merge_lora(
                        base_model="/fake/model",
                        adapter_path="/fake/adapter",
                        output_dir=output_dir,
                        qlora=True,
                        dtype="float16",
                        device="cpu",
                        save_tokenizer=False,
                    )

        config_path = Path(output_dir) / "config.json"
        result = json.loads(config_path.read_text())
        assert "quantization_config" not in result

    @patch("tools.merge_lora.gc")
    @patch("tools.merge_lora.torch")
    def test_trust_remote_code_forwarded(self, mock_torch, mock_gc, tmp_path):
        from tools.merge_lora import merge_lora

        mock_torch.float16 = torch.float16

        mock_model = self._make_mock_model()
        mock_peft_model = MagicMock()
        mock_peft_model.merge_and_unload.return_value = mock_model

        mock_auto = MagicMock()
        mock_auto.__name__ = "AutoModelForCausalLM"
        mock_auto.from_pretrained.return_value = mock_model
        mock_peft_cls = MagicMock()
        mock_peft_cls.from_pretrained.return_value = mock_peft_model

        with patch("tools.merge_lora._resolve_auto_cls", return_value=mock_auto):
            with patch.dict(
                "sys.modules",
                {
                    "peft": MagicMock(PeftModel=mock_peft_cls),
                    "transformers": MagicMock(
                        AutoTokenizer=MagicMock(),
                    ),
                },
            ):
                merge_lora(
                    base_model="/fake/model",
                    adapter_path="/fake/adapter",
                    output_dir=str(tmp_path / "out"),
                    dtype="float16",
                    device="cpu",
                    save_tokenizer=False,
                    trust_remote_code=True,
                )

        call_kwargs = mock_auto.from_pretrained.call_args
        assert call_kwargs.kwargs.get("trust_remote_code") is True or call_kwargs[1].get("trust_remote_code") is True

    @patch("tools.merge_lora.gc")
    @patch("tools.merge_lora.torch")
    def test_dtype_bfloat16(self, mock_torch, mock_gc, tmp_path):
        from tools.merge_lora import merge_lora

        mock_torch.bfloat16 = torch.bfloat16

        mock_model = self._make_mock_model()
        mock_peft_model = MagicMock()
        mock_peft_model.merge_and_unload.return_value = mock_model

        mock_auto = MagicMock()
        mock_auto.__name__ = "AutoModelForCausalLM"
        mock_auto.from_pretrained.return_value = mock_model
        mock_peft_cls = MagicMock()
        mock_peft_cls.from_pretrained.return_value = mock_peft_model

        with patch("tools.merge_lora._resolve_auto_cls", return_value=mock_auto):
            with patch.dict(
                "sys.modules",
                {
                    "peft": MagicMock(PeftModel=mock_peft_cls),
                    "transformers": MagicMock(
                        AutoTokenizer=MagicMock(),
                    ),
                },
            ):
                merge_lora(
                    base_model="/fake/model",
                    adapter_path="/fake/adapter",
                    output_dir=str(tmp_path / "out"),
                    dtype="bfloat16",
                    device="cpu",
                    save_tokenizer=False,
                )

        call_kwargs = mock_auto.from_pretrained.call_args
        assert (
            call_kwargs.kwargs.get("torch_dtype") == torch.bfloat16
            or call_kwargs[1].get("torch_dtype") == torch.bfloat16
        )
