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

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from transformers.modeling_outputs import CausalLMOutputWithPast

from nemo_automodel.components.config.loader import ConfigNode
from nemo_automodel.components.datasets.loader import DataloaderConfig, NeatPackingConfig, ThdPackingConfig
from nemo_automodel.components.loss.kd_loss import KDLoss
from nemo_automodel.components.loss.linear_ce import FusedLinearCrossEntropy
from nemo_automodel.components.loss.masked_ce import MaskedCrossEntropy
from nemo_automodel.recipes._typed_config import RecipeConfig
from nemo_automodel.recipes.llm import kd as llm_kd
from nemo_automodel.recipes.vlm import kd as vlm_kd

pytestmark = pytest.mark.cpu_only


class _Cfg:
    def __init__(self, **values):
        self._values = values

    def get(self, key, default=None):
        return self._values.get(key, default)


class _Teacher(nn.Module):
    def forward(self, input_ids):
        return SimpleNamespace(logits=torch.nn.functional.one_hot(input_ids, num_classes=4).float())


class _TensorHiddenStateStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("hidden_states", torch.arange(24, dtype=torch.float32).reshape(2, 3, 4))
        self.logits_to_keep = None

    def forward(self, input_ids: torch.Tensor, logits_to_keep: int | None = None) -> CausalLMOutputWithPast:
        """Return logits and a tensor-valued final hidden state.

        Args:
            input_ids: Tensor of shape [batch, sequence].
            logits_to_keep: Number of trailing logits requested by the fused-loss path.

        Returns:
            Model output with logits of shape [batch, sequence, vocab] and
            tensor-valued hidden states of shape [batch, sequence, hidden].
        """
        self.logits_to_keep = logits_to_keep
        logits = torch.ones(*input_ids.shape, 4, dtype=torch.float32) * self.scale
        if logits_to_keep is not None:
            logits = logits[:, -logits_to_keep:]
        return CausalLMOutputWithPast(logits=logits, hidden_states=self.hidden_states)


class _KDLogitsModel(nn.Module):
    def __init__(self, logits: torch.Tensor, *, trainable: bool):
        """Register logits used by the KD recipe regression.

        Args:
            logits: Tensor of shape [batch, sequence, vocab].
            trainable: Whether to register ``logits`` as a parameter.
        """
        super().__init__()
        if trainable:
            self.logits = nn.Parameter(logits)
        else:
            self.register_buffer("logits", logits)

    def forward(self, input_ids: torch.Tensor) -> CausalLMOutputWithPast:
        """Return fixed logits for a matching token layout.

        Args:
            input_ids: Tensor of shape [batch, sequence].

        Returns:
            Model output with logits of shape [batch, sequence, vocab].
        """
        if self.logits.shape[:-1] != input_ids.shape:
            raise ValueError(
                f"logits shape {tuple(self.logits.shape[:-1])} does not match input shape {tuple(input_ids.shape)}"
            )
        return CausalLMOutputWithPast(logits=self.logits)


_RECIPE_CASES = (
    pytest.param(
        llm_kd,
        llm_kd.KnowledgeDistillationRecipeForNextTokenPrediction,
        llm_kd.TrainFinetuneRecipeForNextTokenPrediction,
        id="llm",
    ),
    pytest.param(
        vlm_kd,
        vlm_kd.KnowledgeDistillationRecipeForVLM,
        vlm_kd.FinetuneRecipeForVLM,
        id="vlm",
    ),
)


def test_llm_kd_rejects_stream_datasets_before_model_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    from nemo_automodel.components.datasets.loader import StreamDatasetConfig
    from tests.unit_tests.datasets.test_dataset_loader import StreamDataloaderConfig

    class StreamConfig(StreamDatasetConfig):
        def build(self, *, context):
            raise AssertionError("Stream construction must not start for an unsupported recipe")

    verify_tokenizers = Mock()
    monkeypatch.setattr(llm_kd, "_verify_tokenizer_compatibility", verify_tokenizers)
    recipe = object.__new__(llm_kd.KnowledgeDistillationRecipeForNextTokenPrediction)
    recipe.cfg = SimpleNamespace(dataloader=StreamDataloaderConfig(dataset_config=StreamConfig()))

    with pytest.raises(ValueError, match="Stream-loader knowledge distillation"):
        recipe.setup()
    verify_tokenizers.assert_not_called()


@pytest.mark.parametrize("recipe_module,recipe_cls,_", _RECIPE_CASES)
def test_kd_fused_loss_preserves_tensor_valued_hidden_states(monkeypatch, recipe_module, recipe_cls, _):
    def no_op_sharder(model, mesh, batch, **kwargs):
        """Return a context-parallel sharder that preserves the input batch.

        Args:
            model: Student model under test.
            mesh: Unused device mesh.
            batch: Mapping containing tensors of shape [batch, sequence].
            **kwargs: Unused context-parallel options.

        Returns:
            Object whose shard operation returns the unchanged batch.
        """
        del model, mesh, kwargs
        return SimpleNamespace(shard=lambda actual_batch: (nullcontext, actual_batch))

    grad_reduce_group = object()
    calculate_loss = Mock(return_value=torch.tensor(2.0, requires_grad=True))
    monkeypatch.setattr(recipe_module, "ContextParallelSharder", no_op_sharder)
    monkeypatch.setattr(recipe_module, "get_sync_ctx", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(recipe_module, "calculate_loss", calculate_loss)

    student = _TensorHiddenStateStudent()
    recipe = object.__new__(recipe_cls)
    recipe.dist_env = SimpleNamespace(device="cpu")
    recipe.device_mesh = None
    recipe.pp_enabled = False
    recipe.distributed_config = SimpleNamespace(defer_fsdp_grad_sync=True)
    recipe.model_parts = [student]
    recipe.teacher_model = _Teacher()
    recipe.loss_fn = FusedLinearCrossEntropy()
    recipe.kd_loss_fn = KDLoss()
    recipe.kd_ratio = 0.5
    recipe._offload_teacher_model = False
    recipe.te_quantization = None
    recipe.separate_meshes = False
    recipe._get_dp_group = lambda include_cp=True: grad_reduce_group
    recipe._get_dp_group_size = lambda include_cp=True: 1

    batch = {
        "input_ids": torch.tensor([[0, 1, 2], [1, 2, 3]]),
        "labels": torch.tensor([[0, 1, 2], [1, 2, -100]]),
        "max_seqlen": 3,
    }
    if recipe_module is vlm_kd:
        recipe._ce_loss_buffer = []
        recipe._kd_loss_buffer = []
        recipe._forward_backward_step(
            0,
            batch,
            loss_buffer=[],
            num_label_tokens=5,
            num_batches=1,
            is_train=True,
        )
    else:
        recipe._forward_backward_step(
            0,
            batch,
            num_label_tokens=5,
            num_batches=1,
            is_train=True,
        )

    received_hidden_states = calculate_loss.call_args.kwargs["hidden_states"]
    assert student.logits_to_keep is None
    assert received_hidden_states is student.hidden_states
    assert received_hidden_states.shape[:-1] == batch["labels"].shape
    assert calculate_loss.call_args.kwargs["grad_reduce_group"] is grad_reduce_group


@pytest.mark.parametrize("recipe_module,recipe_cls,_", _RECIPE_CASES)
@pytest.mark.parametrize(
    ("labels", "num_label_tokens"),
    [
        (torch.tensor([[0, 1], [0, 2]]), 2),
        (torch.zeros(2, 2, dtype=torch.long), 0),
    ],
    ids=("mixed", "fully-masked"),
)
def test_kd_uses_main_loss_mask_and_denominator(
    monkeypatch: pytest.MonkeyPatch,
    recipe_module,
    recipe_cls,
    _,
    labels: torch.Tensor,
    num_label_tokens: int,
):
    """LLM and VLM KD use the main loss mask with the real KD loss.

    Args:
        monkeypatch: Pytest fixture used to replace distributed helpers.
        recipe_module: LLM or VLM KD recipe module under test.
        recipe_cls: LLM or VLM KD recipe class under test.
        _: Unused parent recipe class from the shared parameter set.
        labels: Tensor of shape [batch, sequence].
        num_label_tokens: Number of positions supervised by the main loss.
    """

    def no_op_sharder(model, mesh, batch, **kwargs):
        """Return a sharder that preserves tensors in the input mapping.

        Args:
            model: Student model under test.
            mesh: Unused device mesh.
            batch: Mapping containing tensors of shape [batch, sequence].
            **kwargs: Unused context-parallel options.

        Returns:
            Object whose shard operation returns the unchanged batch.
        """
        del model, mesh, kwargs
        return SimpleNamespace(shard=lambda actual_batch: (nullcontext, actual_batch))

    monkeypatch.setattr(recipe_module, "ContextParallelSharder", no_op_sharder)
    monkeypatch.setattr(recipe_module, "get_sync_ctx", lambda *args, **kwargs: nullcontext())

    student_values = torch.tensor(
        [
            [[0.2, -0.1, 0.4], [0.5, 0.0, -0.3]],
            [[-0.2, 0.3, 0.1], [0.7, -0.4, 0.2]],
        ]
    )
    teacher_values = torch.tensor(
        [
            [[0.8, -0.2, 0.1], [0.1, 0.4, -0.5]],
            [[0.6, -0.3, 0.2], [-0.1, 0.9, 0.0]],
        ]
    )
    student = _KDLogitsModel(student_values.clone(), trainable=True)
    teacher = _KDLogitsModel(teacher_values, trainable=False)
    recipe = object.__new__(recipe_cls)
    recipe.dist_env = SimpleNamespace(device="cpu")
    recipe.device_mesh = None
    recipe.pp_enabled = False
    recipe.distributed_config = SimpleNamespace(defer_fsdp_grad_sync=True)
    recipe.model_parts = [student]
    recipe.teacher_model = teacher
    recipe.loss_fn = MaskedCrossEntropy(ignore_index=0)
    recipe.kd_loss_fn = KDLoss()
    recipe.kd_ratio = 1.0
    recipe._offload_teacher_model = False
    recipe.te_quantization = None
    recipe.separate_meshes = False
    recipe._get_dp_group_size = lambda include_cp=True: 1

    aligned_labels = labels.masked_fill(labels == 0, -100)
    reference_logits = student_values.clone().requires_grad_(True)
    expected_loss = KDLoss()(
        reference_logits,
        teacher_values,
        aligned_labels,
        num_batch_labels=num_label_tokens,
    )
    expected_loss.backward()

    batch = {"input_ids": torch.ones_like(labels), "labels": labels}
    if recipe_module is vlm_kd:
        recipe._ce_loss_buffer = []
        recipe._kd_loss_buffer = []
        loss_buffer = []
        recipe._forward_backward_step(
            0,
            batch,
            loss_buffer=loss_buffer,
            num_label_tokens=num_label_tokens,
            num_batches=1,
            is_train=True,
        )
        actual_loss = recipe._kd_loss_buffer[-1]
    else:
        _, actual_loss, _ = recipe._forward_backward_step(
            0,
            batch,
            num_label_tokens=num_label_tokens,
            num_batches=1,
            is_train=True,
        )

    torch.testing.assert_close(actual_loss, expected_loss.detach())
    torch.testing.assert_close(student.logits.grad, reference_logits.grad)


@pytest.mark.parametrize("recipe_module,recipe_cls,parent_cls", _RECIPE_CASES)
@pytest.mark.parametrize("model_settings", [{}, {"dtype": "bfloat16"}, {"torch_dtype": "float32"}])
def test_kd_setup_preserves_requested_storage_dtype(monkeypatch, recipe_module, recipe_cls, parent_cls, model_settings):
    class SetupStopped(Exception):
        pass

    cfg = ConfigNode(
        {
            "model": model_settings,
            "teacher_model": {},
            "dataloader": None,
            "optimizer": {"_target_": "torch.optim.AdamW", "lr": 0.01},
        }
    )

    def stop_parent_setup(self):
        raise SetupStopped

    monkeypatch.setattr(recipe_module, "_verify_tokenizer_compatibility", lambda *args, **kwargs: None)
    monkeypatch.setattr(parent_cls, "setup", stop_parent_setup)

    recipe = object.__new__(recipe_cls)
    recipe.cfg = RecipeConfig(cfg)

    with pytest.raises(SetupStopped):
        recipe.setup()

    assert cfg.model.to_dict() == model_settings


@pytest.mark.parametrize("recipe_module,recipe_cls,_", _RECIPE_CASES)
@pytest.mark.parametrize("is_student", (True, False), ids=("student", "teacher"))
def test_create_distributed_setup_assigns_the_role_process_group(monkeypatch, recipe_module, recipe_cls, _, is_student):
    student_setup = SimpleNamespace(mesh_context=SimpleNamespace(process_group=None))
    teacher_setup = SimpleNamespace(mesh_context=SimpleNamespace(process_group=None))
    setups = SimpleNamespace(separate=True, student=student_setup, teacher=teacher_setup)
    bridge = SimpleNamespace(
        is_student=is_student,
        is_teacher=not is_student,
        student_group="student-group",
        teacher_group="teacher-group",
    )
    monkeypatch.setattr(recipe_module, "create_kd_distributed_setups", lambda cfg, world_size: setups)
    monkeypatch.setattr(recipe_module, "KDMeshBridge", lambda built_setups, device: bridge)

    recipe = object.__new__(recipe_cls)
    recipe.cfg = object()
    recipe.dist_env = SimpleNamespace(world_size=4, device="cpu")

    result = recipe._create_distributed_setup()

    assert result is (student_setup if is_student else teacher_setup)
    assert recipe._training_process_group == "student-group"
    expected_group = "student-group" if is_student else "teacher-group"
    assert result.mesh_context.process_group == expected_group
    assert recipe._should_setup_training_components() is is_student


@pytest.mark.parametrize("recipe_module,recipe_cls,_", _RECIPE_CASES)
def test_create_distributed_setup_reuses_the_shared_student_mesh(monkeypatch, recipe_module, recipe_cls, _):
    student_setup = object()
    setups = SimpleNamespace(separate=False, student=student_setup)
    monkeypatch.setattr(recipe_module, "create_kd_distributed_setups", lambda cfg, world_size: setups)

    recipe = object.__new__(recipe_cls)
    recipe.cfg = object()
    recipe.dist_env = SimpleNamespace(world_size=2, device="cpu")

    assert recipe._create_distributed_setup() is student_setup
    assert recipe.kd_mesh_bridge is None
    assert recipe._should_setup_training_components() is True


@pytest.mark.parametrize("recipe_module,recipe_cls,_", _RECIPE_CASES)
def test_setup_kd_state_builds_loss_and_resets_buffers(monkeypatch, recipe_module, recipe_cls, _):
    loss = object()
    monkeypatch.setattr(recipe_module, "_build_kd_loss_fn", lambda cfg: loss)
    recipe = object.__new__(recipe_cls)
    recipe.cfg = _Cfg(kd_loss_fn="loss-config", kd_ratio=0.75)

    recipe._setup_kd_state()

    assert recipe.kd_loss_fn is loss
    assert recipe.kd_ratio == 0.75
    assert recipe._kd_loss_buffer == []
    assert recipe._ce_loss_buffer == []


@pytest.mark.parametrize("_,recipe_cls,__", _RECIPE_CASES)
def test_get_separate_teacher_logits_returns_the_received_wave(_, recipe_cls, __):
    expected = torch.ones(1, 2, 4)
    received = iter((None, expected))
    calls = []
    bridge = SimpleNamespace(
        num_waves=2,
        broadcast_command=lambda command: calls.append(("command", command)),
        send_batch=lambda wave, batch: calls.append(("batch", wave, batch)),
        send_logits=lambda wave, logits: next(received),
    )
    recipe = object.__new__(recipe_cls)
    recipe.kd_mesh_bridge = bridge
    batch = {"input_ids": torch.tensor([[1, 2]]), "labels": torch.tensor([[1, 2]])}

    assert recipe._get_separate_teacher_logits(batch) is expected
    assert calls[0][0] == "command"
    assert [call[1] for call in calls if call[0] == "batch"] == [0, 1]


@pytest.mark.parametrize("_,recipe_cls,__", _RECIPE_CASES)
def test_get_separate_teacher_logits_rejects_missing_output(_, recipe_cls, __):
    recipe = object.__new__(recipe_cls)
    recipe.kd_mesh_bridge = SimpleNamespace(
        num_waves=1,
        broadcast_command=lambda command: None,
        send_batch=lambda wave, batch: None,
        send_logits=lambda wave, logits: None,
    )

    with pytest.raises(RuntimeError, match="did not receive teacher logits"):
        recipe._get_separate_teacher_logits({})


@pytest.mark.parametrize("recipe_module,recipe_cls,_", _RECIPE_CASES)
def test_teacher_worker_serves_each_wave_until_stop(monkeypatch, recipe_module, recipe_cls, _):
    commands = iter((recipe_module.RUN_TEACHER, recipe_module.STOP_TEACHER))
    sent = []

    class _SignalHandler:
        def __init__(self, group):
            assert group == "teacher-group"

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    monkeypatch.setattr(recipe_module, "DistributedSignalHandler", _SignalHandler)
    recipe = object.__new__(recipe_cls)
    recipe.kd_mesh_bridge = SimpleNamespace(
        teacher_group="teacher-group",
        num_waves=2,
        broadcast_command=lambda: next(commands),
        send_batch=lambda wave, batch: {"wave": wave},
        send_logits=lambda wave, logits: sent.append((wave, logits)),
    )
    recipe._teacher_forward_separate = lambda batch: torch.tensor(batch["wave"])

    recipe._run_teacher_worker()

    assert [wave for wave, _ in sent] == [0, 1]


@pytest.mark.parametrize("recipe_module,recipe_cls,_", _RECIPE_CASES)
def test_teacher_forward_separate_materializes_logits(monkeypatch, recipe_module, recipe_cls, _):
    monkeypatch.setattr(
        recipe_module,
        "ContextParallelSharder",
        lambda model, mesh, batch, **kwargs: SimpleNamespace(
            shard=lambda actual: (nullcontext, actual), restore_token_order=lambda logits: logits
        ),
    )
    materialized = []
    monkeypatch.setattr(
        recipe_module,
        "materialize_teacher_logits",
        lambda logits, *, device_mesh, sequence_length: materialized.append((device_mesh, sequence_length)) or logits,
    )
    recipe = object.__new__(recipe_cls)
    recipe.kd_mesh_bridge = SimpleNamespace(device=torch.device("cpu"))
    recipe.device_mesh = None
    recipe.teacher_model = _Teacher()
    if recipe_module is llm_kd:
        recipe.pp_enabled = False

    logits = recipe._teacher_forward_separate({"input_ids": torch.tensor([[1, 2]]), "labels": torch.tensor([[1, 2]])})

    assert logits.shape == (1, 2, 4)
    assert materialized == [(None, 2)]


def test_llm_teacher_pp_updates_stage_shapes_for_variable_length_waves(monkeypatch):
    monkeypatch.setattr(
        llm_kd,
        "ContextParallelSharder",
        lambda model, mesh, batch, **kwargs: SimpleNamespace(
            shard=lambda actual: (nullcontext, actual), restore_token_order=lambda logits: logits
        ),
    )
    monkeypatch.setattr(llm_kd, "materialize_teacher_logits", lambda logits, **kwargs: logits)

    calls = []

    def schedule_eval(input_ids, **kwargs):
        calls.append(("eval", input_ids.shape[1]))

    teacher_model = SimpleNamespace(_teacher_logits_capture=[None])
    teacher_pp = SimpleNamespace(
        info=SimpleNamespace(
            has_first_stage=True,
            has_last_stage=True,
            schedule=SimpleNamespace(eval=schedule_eval),
        ),
        update_seq_len=lambda sequence_length: calls.append(("update", sequence_length)),
    )
    recipe = object.__new__(llm_kd.KnowledgeDistillationRecipeForNextTokenPrediction)
    recipe.kd_mesh_bridge = SimpleNamespace(device=torch.device("cpu"))
    recipe.device_mesh = None
    recipe.teacher_model = teacher_model
    recipe.teacher_pp = teacher_pp
    recipe.pp_enabled = True

    for sequence_length in (195, 186):
        teacher_model._teacher_logits_capture[0] = [torch.ones(1, sequence_length, 4)]
        logits = recipe._teacher_forward_separate(
            {
                "input_ids": torch.ones(1, sequence_length, dtype=torch.long),
                "attention_mask": torch.ones(1, sequence_length, dtype=torch.long),
                "labels": torch.ones(1, sequence_length, dtype=torch.long),
            }
        )
        assert logits.shape == (1, sequence_length, 4)

    assert calls == [("update", 195), ("eval", 195), ("update", 186), ("eval", 186)]


@pytest.mark.parametrize("recipe_module,recipe_cls,base_cls", _RECIPE_CASES)
def test_run_loop_routes_teacher_and_stops_after_student(monkeypatch, recipe_module, recipe_cls, base_cls):
    parent_calls = []
    monkeypatch.setattr(base_cls, "run_train_validation_loop", lambda self: parent_calls.append(self) or "trained")

    teacher = object.__new__(recipe_cls)
    teacher.separate_meshes = True
    teacher.kd_mesh_bridge = SimpleNamespace(is_teacher=True)
    teacher_calls = []
    teacher._run_teacher_worker = lambda: teacher_calls.append("served")
    assert teacher.run_train_validation_loop() is None
    assert teacher_calls == ["served"]

    commands = []
    student = object.__new__(recipe_cls)
    student.separate_meshes = True
    student.pp_enabled = False
    student.kd_mesh_bridge = SimpleNamespace(
        is_teacher=False,
        broadcast_command=lambda command: commands.append(command),
    )
    assert student.run_train_validation_loop() == "trained"
    assert commands == [recipe_module.STOP_TEACHER]

    shared = object.__new__(recipe_cls)
    shared.separate_meshes = False
    shared.pp_enabled = False
    assert shared.run_train_validation_loop() == "trained"
    assert parent_calls == [student, shared]


@pytest.mark.parametrize("recipe_module,recipe_cls,_", _RECIPE_CASES)
@pytest.mark.parametrize("is_train", [False, True])
def test_chunked_kd_real_llama_loss_and_gradients(recipe_module, recipe_cls, _, is_train):
    from copy import deepcopy

    from transformers import LlamaConfig, LlamaForCausalLM

    from nemo_automodel.components.loss.chunked_ce import ChunkedCrossEntropy

    torch.manual_seed(23)
    student = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            use_cache=False,
        )
    )
    reference = deepcopy(student)
    teacher = deepcopy(student).eval()
    batch = {"input_ids": torch.tensor([[1, 2, 3, 4]]), "labels": torch.tensor([[2, -100, 4, 5]])}
    results = []
    for model, loss_fn in [(student, ChunkedCrossEntropy(2, compile=False)), (reference, MaskedCrossEntropy())]:
        model.train(is_train)
        recipe = object.__new__(recipe_cls)
        recipe.dist_env = SimpleNamespace(device="cpu")
        recipe.device_mesh = None
        recipe.pp_enabled = False
        recipe.distributed_config = SimpleNamespace(defer_fsdp_grad_sync=True)
        recipe.model_parts = [model]
        recipe.teacher_model = teacher
        recipe.loss_fn = loss_fn
        recipe.kd_loss_fn = KDLoss()
        recipe.kd_ratio = 0.5
        recipe._offload_teacher_model = False
        recipe.te_quantization = None
        recipe.separate_meshes = False
        recipe._get_dp_group = lambda **kw: None
        recipe._get_dp_group_size = lambda **kw: 1
        recipe._ce_loss_buffer = []
        recipe._kd_loss_buffer = []
        if recipe_module is vlm_kd:
            buffer = []
            recipe._forward_backward_step(
                0, dict(batch), loss_buffer=buffer, num_label_tokens=3, num_batches=1, is_train=is_train
            )
            result = (buffer[0], recipe._kd_loss_buffer[0], recipe._ce_loss_buffer[0])
        else:
            result = recipe._forward_backward_step(0, dict(batch), num_label_tokens=3, num_batches=1, is_train=is_train)
        results.append(result)
    for actual, expected in zip(*results):
        torch.testing.assert_close(actual, expected)
    if is_train:
        for actual, expected in zip(student.parameters(), reference.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad, atol=2e-6, rtol=1e-4)


@pytest.mark.parametrize("recipe_module,recipe_cls,_", _RECIPE_CASES)
@pytest.mark.parametrize("teacher_backend", ["sdpa", "fa4"])
def test_kd_packing_covers_teacher_metadata_and_hooks(teacher_backend, recipe_module, recipe_cls, _):
    from nemo_automodel.components.datasets.utils import neat_packed_collater
    from nemo_automodel.components.models.common import BackendConfig

    class Model(nn.Module):
        packed_mask_type = "document_ids"
        _uses_native_fa4 = True
        requires_packed_sequence_metadata = True

        def __init__(self, backend):
            super().__init__()
            self.backend = BackendConfig(attn=backend)

        def forward(self, input_ids, packed_token_indices, cu_seqlens, **kwargs):
            """Expose the metadata received at the model boundary.

            Args:
                input_ids: Tokens of shape [batch, sequence].
                packed_token_indices: Row-local indices [batch, sequence] or flat [tokens].
                cu_seqlens: Row-local boundaries [batch, documents + 1] or flat [documents + 1].
                **kwargs: Remaining collated fields, unchanged.

            Returns:
                The two input metadata tensors in their received layouts.
            """
            return packed_token_indices, cu_seqlens

    recipe = object.__new__(recipe_cls)
    recipe.cfg = _Cfg(**{"packed_sequence.packed_sequence_size": 6, "packed_sequence.packing_strategy": "neat"})
    recipe.cfg.vlm_dataloader = SimpleNamespace(packing=SimpleNamespace(packing_format="neat"))
    recipe.cfg.dataloader = DataloaderConfig(dataset_config=None, packing=NeatPackingConfig(packed_sequence_size=6))
    recipe.model_parts = [Model("sdpa")]
    recipe.teacher_model = Model(teacher_backend)
    recipe.teacher_pp = None
    recipe.separate_meshes = False
    contract = recipe._packing_contract
    assert contract.return_packed_sequence_metadata
    recipe._configure_teacher_packing()
    batch = neat_packed_collater(
        [
            dict(
                input_ids=[1, 2, 3, 0],
                labels=[2, -100, -100, -100],
                position_ids=[0, 1, 0, 0],
                attention_mask=[1, 1, 2, 0],
            ),
            dict(
                input_ids=[2, 3, 1, 0],
                labels=[3, -100, -100, -100],
                position_ids=[0, 1, 0, 0],
                attention_mask=[1, 1, 2, 0],
            ),
        ],
        packing=contract,
    )
    assert isinstance(batch["max_seqlen"], int)
    indices, boundaries = recipe.teacher_model(**batch)
    if teacher_backend == "fa4":
        assert indices.tolist() == [0, 1, 2, 4, 5, 6]
        assert boundaries.tolist() == [0, 2, 3, 5, 6]
    else:
        assert indices.shape == (2, 4)
        assert boundaries.shape == (2, 3)


@pytest.mark.parametrize("output_format", ["thd", "batched"])
def test_llm_kd_configures_the_teacher_for_what_the_loader_emits(monkeypatch, output_format):
    configured = []
    monkeypatch.setattr(llm_kd, "configure_kd_teacher_packing", lambda *args, **kwargs: configured.append(args))
    recipe = object.__new__(llm_kd.KnowledgeDistillationRecipeForNextTokenPrediction)
    recipe.cfg = _Cfg()
    packing = ThdPackingConfig(packed_sequence_size=6, output_format=output_format)
    recipe.cfg.dataloader = DataloaderConfig(dataset_config=None, packing=packing)
    recipe.model_parts = [nn.Module()]
    recipe.teacher_model = nn.Module()
    recipe.teacher_pp = None
    recipe.separate_meshes = False
    recipe._configure_teacher_packing()
    assert len(configured) == (output_format == "batched")


@pytest.mark.parametrize("separate_meshes", [False, True])
def test_llm_kd_packing_rejects_incompatible_mask_layouts(monkeypatch, separate_meshes):
    from nemo_automodel.components.models.common import BackendConfig

    student = nn.Module()
    student.backend = BackendConfig(attn="sdpa")
    teacher = nn.Module()
    teacher.backend = BackendConfig(attn="fa4")
    teacher._uses_native_fa4 = True
    recipe = object.__new__(llm_kd.KnowledgeDistillationRecipeForNextTokenPrediction)
    recipe.cfg = _Cfg()
    recipe.cfg.dataloader = DataloaderConfig(dataset_config=None, packing=NeatPackingConfig(packed_sequence_size=6))
    recipe.model_parts = [student]
    recipe.teacher_model = teacher if not separate_meshes else None
    recipe.teacher_pp = None
    recipe.separate_meshes = separate_meshes
    if separate_meshes:
        group = object()
        recipe.kd_mesh_bridge = SimpleNamespace(is_student=True, control_group=group)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda actual: 2 if actual is group else 0)

        def gather(outputs, local, *, group):
            assert local == ["block_causal"]
            outputs[:] = [local, ["document_ids"]]

        monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(ValueError, match="same packed mask layout"):
        recipe._configure_teacher_packing()


def _packing_contract_worker(rank, rendezvous):
    import torch.distributed as dist

    from nemo_automodel.components.models.common import BackendConfig
    from nemo_automodel.recipes.kd_utils import configure_kd_teacher_packing

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        control = dist.new_group(backend="gloo")
        local = nn.Module()
        local.backend = BackendConfig(attn="sdpa")
        teacher_parts, student_parts = ([local], []) if rank == 1 else ([], [local])
        configure_kd_teacher_packing(teacher_parts, student_parts, control_group=control)
        if rank == 1:
            local.packed_mask_type = "document_ids"
        with pytest.raises(ValueError, match="same packed mask layout"):
            configure_kd_teacher_packing(teacher_parts, student_parts, control_group=control)
    finally:
        dist.destroy_process_group()


@pytest.mark.runtime_budget(
    30,
    hard_timeout=60,
    reason="Two spawned CPU ranks import both recipe stacks; measured up to 21.48s in CI",
)
def test_kd_packing_contract_agreement_across_real_cpu_ranks(tmp_path):
    # Process startup imports both recipe stacks; leave room for cold CI workers.
    torch.multiprocessing.spawn(_packing_contract_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2)


@pytest.mark.parametrize("recipe_module,recipe_cls,_", _RECIPE_CASES)
@pytest.mark.parametrize("student_requires,teacher_requires", [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize("attn_implementation", ["sdpa", "flash_attention_2"])
def test_kd_only_delivers_neat_offsets_to_consumers_that_require_them(
    monkeypatch, recipe_module, recipe_cls, _, student_requires, teacher_requires, attn_implementation
):
    from nemo_automodel.components.datasets.utils import neat_packed_collater
    from nemo_automodel.components.models.common.packing import configure_packing_for_models

    class Model(nn.Module):
        def __init__(self, requires_metadata):
            super().__init__()
            self.config = SimpleNamespace(_attn_implementation=attn_implementation)
            self.requires_packed_sequence_metadata = requires_metadata
            self.scale = nn.Parameter(torch.tensor(1.0))
            self.calls = 0

        def forward(self, input_ids, **kwargs):
            """Assert consumer-specific metadata, then compute differentiable logits.

            Args:
                input_ids: Token IDs of shape [batch, sequence].
                **kwargs: Shared NEAT fields. Consumers require indices [batch, sequence]
                    and boundaries [batch, documents + 1]; legacy THD consumers must
                    not receive those NEAT offsets.

            Returns:
                Logits of shape [batch, sequence, 8].
            """
            self.calls += 1
            if self.requires_packed_sequence_metadata:
                assert kwargs["packed_token_indices"].shape == input_ids.shape
                assert kwargs["cu_seqlens"].shape == (2, 3)
            else:
                assert not {"cu_seqlens", "packed_token_indices", "max_seqlen"}.intersection(kwargs)
            if attn_implementation == "flash_attention_2":
                assert kwargs["cu_seq_lens_q"].tolist() == kwargs["cu_seq_lens_k"].tolist() == [0, 2, 3, 4, 6, 7, 8]
                assert kwargs["max_length_q"] == kwargs["max_length_k"] == 2
            return SimpleNamespace(logits=torch.nn.functional.one_hot(input_ids, num_classes=8).float() * self.scale)

    recipe = object.__new__(recipe_cls)
    recipe.cfg = _Cfg(**{"packed_sequence.packed_sequence_size": 4, "packed_sequence.packing_strategy": "neat"})
    recipe.cfg.vlm_dataloader = SimpleNamespace(packing=SimpleNamespace(packing_format="neat"))
    recipe.cfg.dataloader = DataloaderConfig(dataset_config=None, packing=NeatPackingConfig(packed_sequence_size=6))
    recipe.model_parts = [Model(student_requires)]
    recipe.teacher_model = Model(teacher_requires)
    recipe.teacher_pp = None
    recipe.separate_meshes = False
    contract = recipe._packing_contract
    configure_packing_for_models(recipe.model_parts)
    recipe._configure_teacher_packing()
    recipe.dist_env = SimpleNamespace(device="cpu")
    recipe.device_mesh = None
    recipe.pp_enabled = False
    recipe.distributed_config = SimpleNamespace(defer_fsdp_grad_sync=True)
    recipe.loss_fn = MaskedCrossEntropy()
    recipe.kd_loss_fn = KDLoss()
    recipe.kd_ratio = 0.5
    recipe._offload_teacher_model = False
    recipe.te_quantization = None
    recipe._get_dp_group = lambda **kwargs: None
    recipe._get_dp_group_size = lambda **kwargs: 1
    recipe._ce_loss_buffer = []
    recipe._kd_loss_buffer = []
    batch = neat_packed_collater(
        [
            dict(
                input_ids=[1, 2, 3, 0],
                labels=[2, -100, -100, -100],
                position_ids=[0, 1, 0, 0],
                attention_mask=[1, 1, 2, 0],
            )
        ]
        * 2,
        packing=contract,
    )
    monkeypatch.setattr(
        recipe_module,
        "ContextParallelSharder",
        lambda *args, **kwargs: SimpleNamespace(shard=lambda actual: (nullcontext, actual)),
    )
    monkeypatch.setattr(recipe_module, "get_sync_ctx", lambda *args, **kwargs: nullcontext())
    extra = {"loss_buffer": []} if recipe_module is vlm_kd else {}
    recipe._forward_backward_step(0, batch, num_label_tokens=2, num_batches=1, is_train=True, **extra)
    assert recipe.model_parts[0].calls == recipe.teacher_model.calls == 1
    assert recipe.model_parts[0].scale.grad is not None
    assert "cu_seqlens" in batch  # A model-entry hook must not mutate the shared batch.


@pytest.mark.parametrize(
    ("recipe_module", "step"),
    [
        (llm_kd, "_forward_backward_step"),
        (llm_kd, "_forward_backward_step_pp"),
        (vlm_kd, "_forward_backward_step"),
        (llm_kd, "_teacher_forward_separate"),
        (vlm_kd, "_teacher_forward_separate"),
    ],
)
def test_kd_transfers_compute_inputs_but_keeps_deferred_flash_ids_on_cpu(monkeypatch, recipe_module, step):
    from nemo_automodel.components.datasets.utils import neat_packed_collater
    from nemo_automodel.components.models.common.packing import PackingCapabilities
    from nemo_automodel.recipes.kd_utils import KDMeshBridge

    class ReachedSharder(Exception):
        """Stop at the first model-input consumer so meta tensors avoid compute."""

    device = torch.device("meta")
    recipe_cls = (
        llm_kd.KnowledgeDistillationRecipeForNextTokenPrediction
        if recipe_module is llm_kd
        else vlm_kd.KnowledgeDistillationRecipeForVLM
    )
    recipe = object.__new__(recipe_cls)
    recipe.dist_env = SimpleNamespace(device=device)
    recipe.device_mesh = None
    recipe.model_parts = [nn.Module()]
    recipe.teacher_model = nn.Module()
    recipe.separate_meshes = step == "_teacher_forward_separate"
    recipe.pp_enabled = step.endswith("_pp")
    recipe.tokenizer = None
    recipe.pp = SimpleNamespace(pp_batch_size=2, pp_microbatch_size=1)
    recipe.kd_mesh_bridge = object.__new__(KDMeshBridge)
    recipe.kd_mesh_bridge.device = device
    batch = neat_packed_collater(
        [
            dict(
                input_ids=[1, 2, 3, 0],
                labels=[2, -100, -100, -100],
                position_ids=[0, 1, 0, 0],
                attention_mask=[1, 1, 2, 0],
            )
        ],
        packing=PackingCapabilities(packed_mask_type="flash_varlen"),
    )
    host_ids = batch["_packed_seq_ids"]

    def check_inputs(model, mesh, inputs, **kwargs):
        assert inputs["input_ids"].device == device
        labels = kwargs["loss_mask"] if "loss_mask" in kwargs else inputs["labels"]
        assert labels.device == device
        assert inputs["_packed_seq_ids"] is host_ids
        raise ReachedSharder

    monkeypatch.setattr(recipe_module, "ContextParallelSharder", check_inputs)
    with pytest.raises(ReachedSharder):
        if step == "_teacher_forward_separate":
            # The bridge receives NCCL tensor payloads on its compute device.
            # A meta stand-in models the device tensor and its host copy.
            class ReceivedIds(torch.Tensor):
                def cpu(self) -> torch.Tensor:
                    return host_ids

            batch = {key: value.to(device) for key, value in batch.items()}
            batch["_packed_seq_ids"] = batch["_packed_seq_ids"].as_subclass(ReceivedIds)
            recipe._teacher_forward_separate(batch)
        else:
            extra = {"loss_buffer": []} if recipe_module is vlm_kd or recipe.pp_enabled else {}
            getattr(recipe, step)(0, batch, num_label_tokens=1, num_batches=1, is_train=False, **extra)
