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

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from pydantic import BaseModel, ConfigDict, JsonValue
from torch import nn

from nemo_automodel.components.datasets.decision.gs1 import convert_gs1_line
from nemo_automodel.components.datasets.decision.records import question_targets
from nemo_automodel.components.models.gs1 import reader as gs1_reader
from nemo_automodel.components.models.gs1.compat import ensure_gs1_transformers_compat
from nemo_automodel.components.models.gs1.reader import GS1DecisionReader, GS1ReaderConfig

pytestmark = pytest.mark.cpu_only

CPU = torch.device("cpu")


@dataclass(frozen=True)
class _Branch:
    suffix: tuple[int, ...]
    token_roles: tuple[str, ...]
    candidates: tuple[str, ...]
    decision_position: int = 0
    option_spans: tuple[tuple[int, int], ...] = ()
    option_starts: tuple[int, ...] = ()
    question_end_position: int = 0
    question_start_position: int = 0
    question_span: tuple[int, int] = (0, 0)
    state_evidence_start: int = 0
    visual_inputs: dict | None = None


@dataclass(frozen=True)
class _Compiled:
    state: tuple[int, ...]
    branches: tuple[_Branch, ...]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str
    state: str | dict[str, JsonValue] | list[JsonValue]
    questions: dict[str, dict[str, JsonValue]]


class _Compiler:
    """Compiles state ``(1, 2, 3)`` and suffix ``(8, 9)``; like the native compiler, raises past ``max_context`` and
    attaches visual inputs to the branch of an image state."""

    def __init__(self, max_context: int = 64) -> None:
        self.max_context = max_context
        self.requests: list[_Request] = []

    def compile(self, request: BaseModel) -> _Compiled:
        value = _Request.model_validate(request.model_dump())
        self.requests.append(value)
        question = next(iter(value.questions.values()))
        criteria = question.get("criteria")
        candidates = tuple(criteria) if isinstance(criteria, dict) else ("false", "true")
        if 5 > self.max_context:
            raise ValueError(f"Branch exceeds {self.max_context} tokens; no truncation")
        image = isinstance(value.state, list) and any(
            isinstance(item, dict) and item.get("type") == "image" for item in value.state
        )
        visual_inputs = {"pixel_values": torch.zeros(1, 3)} if image else None
        roles = ("question_context", "decision_head_query")
        return _Compiled((1, 2, 3), (_Branch((8, 9), roles, candidates, visual_inputs=visual_inputs),))


class _Model(nn.Module):
    """Single-branch forward with the native signature; returns bf16 logits of shape ``[candidates]``."""

    def __init__(self, compiler: _Compiler | None = None) -> None:
        super().__init__()
        self.config = SimpleNamespace(inference_limits={"max_context": 32})
        self.scale = nn.Parameter(torch.tensor([0.5, -1.0, 0.25]))
        self.compiler = compiler or _Compiler()
        self.calls: list[tuple] = []
        self.compiler_calls: list[int] = []

    def forward(self, input_ids: torch.Tensor, *, branch: _Branch, state_length: int) -> SimpleNamespace:
        self.calls.append((input_ids.tolist(), branch, state_length))
        return SimpleNamespace(logits=(input_ids.sum() * self.scale[: len(branch.candidates)]).to(torch.bfloat16))

    def decision_compiler(self, tokenizer, *, max_context: int) -> _Compiler:
        self.compiler_calls.append(max_context)
        return self.compiler


def _record(state: JsonValue = "state", criteria: dict[str, str] | None = None) -> dict:
    criteria = criteria or {"a": "Option A", "b": "Option B"}
    line = {
        "request": {
            "state": state,
            "questions": {"decision": {"type": "choice", "instructions": "Choose one.", "criteria": criteria}},
        },
        "targets": {"decision": {"candidate_ids": list(criteria)[::-1], "distribution": [0.25, 0.75][: len(criteria)]}},
    }
    if len(criteria) == 1:
        line["targets"]["decision"]["distribution"] = [1.0]
    (record,) = convert_gs1_line(line)
    return record


def _reader(model: nn.Module, compiler: _Compiler | None = None) -> GS1DecisionReader:
    return GS1DecisionReader(
        model, compiler or _Compiler(), _Request, model_id="bigai/GS1-0.8B", max_input_tokens=32, device=CPU
    )


def test_reads_follow_the_compiler_and_score_one_unpadded_branch():
    model = _Model()
    compiler = _Compiler()
    reader = _reader(model, compiler)
    record = _record()
    read = reader.encode(record, "decision")
    assert read.labels == ("a", "b") and read.input_ids == (1, 2, 3, 8, 9) and read.state_length == 3
    assert compiler.requests[0].model_dump() == {
        "model": "bigai/GS1-0.8B",
        "state": "state",
        "questions": {"decision": record["questions"]["decision"]},
    }
    # Soft targets follow the branch's candidate order by identity, as load_gs1_examples aligned them.
    (target,) = question_targets(record, {"decision": read.labels})
    assert target.soft_labels == pytest.approx((0.75, 0.25))

    logits = reader.logits(read)
    assert logits.dtype == torch.float32 and logits.shape == (2,)
    ((input_ids, branch, state_length),) = model.calls
    assert input_ids == [[1, 2, 3, 8, 9]] and branch is read.branch and state_length == 3


@pytest.mark.parametrize("state", [{"attachment_metadata": {"type": "image"}}, [{"type": ["billing", "refund"]}]])
def test_structured_text_states_are_read(state):
    assert _reader(_Model()).encode(_record(state), "decision") is not None


def test_unreadable_questions_are_skipped():
    reader = _reader(_Model())
    image = [{"type": "image", "image": "data:image/png;base64,AAAA"}]
    assert reader.encode(_record(image), "decision") is None  # needs visual inputs, which reads do not pass
    assert reader.encode({**_record(), "state": None}, "decision") is None  # rejected by the request schema
    assert reader.encode(_record(criteria={"only": "One option"}), "decision") is None  # one candidate
    assert _reader(_Model(), _Compiler(max_context=4)).encode(_record(), "decision") is None  # over max_tokens


def test_shuffled_reads_are_rejected():
    with pytest.raises(ValueError, match="canonical_fraction"):
        _reader(_Model()).encode(_record(), "decision", shuffle_seed=3)


def test_config_builds_the_reader_from_the_checkpoint_code(monkeypatch):
    from transformers import dynamic_module_utils

    loaded = []

    def load_type(class_reference, pretrained_model_name_or_path, *, revision=None):
        loaded.append((class_reference, pretrained_model_name_or_path, revision))
        return _Request

    monkeypatch.setattr(dynamic_module_utils, "get_class_from_dynamic_module", load_type)
    model = _Model()
    arguments = dict(model_path="bigai/GS1-0.8B", revision="rev", peft=False, device=CPU)
    reader = GS1ReaderConfig().build(model, object(), max_tokens=16, **arguments)
    assert model.compiler_calls == [16] and loaded == [("schema.DecisionRequest", "bigai/GS1-0.8B", "rev")]
    assert reader.max_input_tokens == 32 and reader.request_type is _Request and reader.model is model
    assert reader.identity() == {"format": "gs1-decision-stage-v1"}
    with pytest.raises(ValueError, match=r"data.max_tokens must be in \[1, 32\]"):
        GS1ReaderConfig().build(model, object(), max_tokens=64, **arguments)
    with pytest.raises(ValueError, match="full fine-tuning"):
        GS1ReaderConfig().build(model, object(), max_tokens=16, **{**arguments, "peft": True})


def test_reads_run_through_a_ddp_wrapper(tmp_path, monkeypatch):
    """The compiler and read limit come from the wrapped model; the forward runs through the wrapper."""
    from transformers import dynamic_module_utils

    monkeypatch.setattr(dynamic_module_utils, "get_class_from_dynamic_module", lambda *args, **kwargs: _Request)
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1)
    try:
        model = _Model()
        wrapped = nn.parallel.DistributedDataParallel(model)
        reader = GS1ReaderConfig().build(
            wrapped, object(), model_path="bigai/GS1-0.8B", revision=None, max_tokens=16, peft=False, device=CPU
        )
        reader.logits(reader.encode(_record(), "decision")).sum().backward()
        assert model.compiler_calls == [16] and len(model.calls) == 1 and model.scale.grad is not None
    finally:
        dist.destroy_process_group()


def test_prepare_requires_typesafe_sdk_and_patches_transformers(monkeypatch):
    patched = []
    monkeypatch.setattr(gs1_reader, "ensure_gs1_transformers_compat", lambda: patched.append(True))
    monkeypatch.setattr(gs1_reader, "safe_import", lambda name: (False, None))
    with pytest.raises(RuntimeError, match="typesafe-sdk"):
        GS1ReaderConfig().prepare("bigai/GS1-0.8B", None)
    assert patched == []
    monkeypatch.setattr(gs1_reader, "safe_import", lambda name: (True, None))
    GS1ReaderConfig().prepare("bigai/GS1-0.8B", None)
    assert patched == [True]


def test_causal_conv1d_compat_passes_the_input_positionally(monkeypatch) -> None:
    """The causal-conv1d kernel calls its input ``x``, and Transformers' fallback calls it ``hidden_states``."""
    ensure_gs1_transformers_compat()
    from transformers.models.qwen3_5 import modeling_qwen3_5

    calls = []

    def kernel(x, weight, bias=None, seq_idx=None, initial_states=None, activation=None):
        calls.append((x, weight, bias, activation))
        return x

    monkeypatch.setattr(modeling_qwen3_5, "causal_conv1d_fn", kernel)
    x, weight = torch.randn(1, 4, 5), torch.randn(4, 3)
    assert modeling_qwen3_5.Qwen3_5GatedDeltaNet.causal_conv1d_fn(x=x, weight=weight, bias=None, activation="silu") is x
    assert len(calls) == 1 and calls[0][0] is x and calls[0][1] is weight and calls[0][2:] == (None, "silu")


def test_transformers_cache_compatibility() -> None:
    ensure_gs1_transformers_compat()
    from transformers import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache, Qwen3_5GatedDeltaNet

    assert callable(Qwen3_5GatedDeltaNet.causal_conv1d_fn)
    assert callable(Qwen3_5GatedDeltaNet.chunk_gated_delta_rule)
    conv = Qwen3_5GatedDeltaNet.causal_conv1d_fn(
        x=torch.randn(1, 4, 5), weight=torch.randn(4, 3), bias=None, activation="silu"
    )
    assert conv.shape == (1, 4, 5) and torch.isfinite(conv).all()
    cache = Qwen3_5DynamicCache(Qwen3_5Config())
    linear_layer = next(index for index, layer in enumerate(cache.layers) if hasattr(layer, "conv_states"))
    conv_state = torch.randn(1, 3, 4)
    recurrent_state = torch.randn(1, 2, 3, 5)
    cache.update_conv_state(conv_state, layer_idx=linear_layer, conv_kernel_size=4)
    cache.update_recurrent_state(recurrent_state, layer_idx=linear_layer)

    assert torch.equal(cache.conv_states[linear_layer], conv_state)
    assert torch.equal(cache.recurrent_states[linear_layer], recurrent_state)
    full_attention_layer = next(index for index, layer in enumerate(cache.layers) if not hasattr(layer, "conv_states"))
    assert full_attention_layer not in cache.conv_states
