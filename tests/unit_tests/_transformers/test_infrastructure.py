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

import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal
from unittest.mock import MagicMock, call, patch

import pytest
import torch

from nemo_automodel._transformers.utils import _should_load_before_shard

if TYPE_CHECKING:
    from nemo_automodel.components._peft.config import PeftConfig
    from nemo_automodel.components._peft.osft import OSFTConfig
    from nemo_automodel.components.distributed import DDPConfig, FSDP2Config

# Over the default 5s budget on purpose: this module spawns worker processes; every child re-imports torch from scratch.
# Shrink the work or the process count before raising this further.
pytestmark = pytest.mark.timeout(70)


class TestShouldLoadBeforeShard:
    """Tests for _should_load_before_shard.

    load_before_shard should be True only when ALL of these hold:
      - no pipeline parallelism (autopipeline is None)
      - no tensor parallelism (tp_size <= 1)
      - no expert parallelism (ep_size <= 1)
      - checkpoint needs loading (pretrained_model_name_or_path and load_base_model)
      - no PEFT (peft_config is None)
    """

    # Defaults that satisfy all conditions (single-GPU checkpoint load, no PEFT).
    _DEFAULTS = dict(
        autopipeline=None,
        tp_size=1,
        ep_size=1,
        pretrained_model_name_or_path="/some/path",
        load_base_model=True,
        peft_config=None,
    )

    def test_single_gpu_loads_before_shard(self):
        """With no parallelism and a valid checkpoint path, should load before shard."""
        assert _should_load_before_shard(**self._DEFAULTS) is True

    def test_ep_greater_than_1_skips_load_before_shard(self):
        """With EP > 1, should NOT load before shard."""
        assert _should_load_before_shard(**{**self._DEFAULTS, "ep_size": 2}) is False

    def test_tp_greater_than_1_skips_load_before_shard(self):
        """With TP > 1, should NOT load before shard."""
        assert _should_load_before_shard(**{**self._DEFAULTS, "tp_size": 2}) is False

    def test_pp_skips_load_before_shard(self):
        """With pipeline parallelism, should NOT load before shard."""
        assert _should_load_before_shard(**{**self._DEFAULTS, "autopipeline": object()}) is False

    def test_peft_skips_load_before_shard(self):
        """With PEFT config, should NOT load before shard."""
        assert _should_load_before_shard(**{**self._DEFAULTS, "peft_config": object()}) is False

    def test_no_pretrained_path_skips_load_before_shard(self):
        """Without a pretrained path, should NOT load before shard."""
        assert _should_load_before_shard(**{**self._DEFAULTS, "pretrained_model_name_or_path": ""}) is False

    def test_load_base_model_false_skips_load_before_shard(self):
        """With load_base_model=False, should NOT load before shard."""
        assert _should_load_before_shard(**{**self._DEFAULTS, "load_base_model": False}) is False

    @pytest.mark.parametrize(
        "tp_size,ep_size",
        [
            (2, 2),
            (4, 1),
            (1, 4),
            (2, 4),
        ],
        ids=["tp2_ep2", "tp4_ep1", "tp1_ep4", "tp2_ep4"],
    )
    def test_any_parallelism_skips_load_before_shard(self, tp_size, ep_size):
        """Any TP or EP > 1 should skip load-before-shard."""
        assert _should_load_before_shard(**{**self._DEFAULTS, "tp_size": tp_size, "ep_size": ep_size}) is False

    def test_all_conditions_false(self):
        """When every condition blocks, result is still False."""
        assert (
            _should_load_before_shard(
                tp_size=2,
                ep_size=4,
                autopipeline=object(),
                pretrained_model_name_or_path="",
                load_base_model=False,
                peft_config=object(),
            )
            is False
        )

    def test_ep_size_exactly_1_allows_load(self):
        """ep_size=1 should not block load-before-shard."""
        assert _should_load_before_shard(**{**self._DEFAULTS, "ep_size": 1}) is True


@pytest.mark.parametrize("lm_head_precision", [torch.float32, "float32"])
def test_frozen_storage_preparation_skips_conflicting_moe_compute_policy(lm_head_precision):
    from nemo_automodel._transformers.infrastructure import _get_frozen_storage_compute_dtype

    strategy_config = SimpleNamespace(mp_policy=SimpleNamespace(param_dtype=torch.bfloat16))
    assert (
        _get_frozen_storage_compute_dtype(strategy_config, SimpleNamespace(moe_parallel_config=None)) == torch.bfloat16
    )

    mesh = SimpleNamespace(moe_parallel_config=SimpleNamespace(mp_policy=SimpleNamespace(param_dtype=torch.float32)))
    assert _get_frozen_storage_compute_dtype(strategy_config, mesh) is None

    mesh = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(
            mp_policy=SimpleNamespace(param_dtype=torch.bfloat16), lm_head_precision=lm_head_precision
        )
    )
    assert _get_frozen_storage_compute_dtype(strategy_config, mesh) is None


def test_moe_infrastructure_routes_fsdp2_through_model_parallelizer_contract():
    """EP and FSDP2 share the model-owned parallelization contract."""
    from nemo_automodel._transformers.infrastructure import instantiate_infrastructure, parallelize_for_pp
    from nemo_automodel.components.distributed import FSDP2Config, MeshContext

    context = MeshContext(strategy_config=FSDP2Config())
    mesh = SimpleNamespace(ep_size=2)

    with (
        patch(f"{_INFRA_MODULE}._with_parallelization_policy", return_value=context),
        patch(f"{_INFRA_MODULE}._instantiate_pipeline", return_value=None),
        patch(f"{_INFRA_MODULE}._instantiate_qat", return_value=None),
    ):
        returned_context, _, parallelize_fn, _ = instantiate_infrastructure(
            distributed_config=SimpleNamespace(activation_checkpointing=False),
            mesh=mesh,
        )

    assert returned_context is context
    assert parallelize_fn.func is parallelize_for_pp
    assert parallelize_fn.keywords == {"mesh_context": context}


def test_mesh_context_includes_moe_policy():
    """The model parallelizer context carries the resolved MoE policy."""
    from nemo_automodel._transformers.infrastructure import _with_parallelization_policy
    from nemo_automodel.components.distributed import MeshContext
    from nemo_automodel.components.distributed.config import FSDP2Config, MoEParallelizerConfig

    config = FSDP2Config()
    moe_config = MoEParallelizerConfig()
    fake_mesh = SimpleNamespace(mesh_dim_names=())
    mesh = MeshContext(device_mesh=fake_mesh, moe_mesh=fake_mesh)

    context = _with_parallelization_policy(config, mesh, moe_config)

    assert context is not None
    assert context.strategy_config is config
    assert context.device_mesh is mesh.device_mesh
    assert context.moe_parallel_config is moe_config


def test_pipeline_parallelizer_forwards_trainability_rebind():
    """Each PP stage receives the same pre-wrapper trainability policy."""
    from nemo_automodel._transformers import infrastructure
    from nemo_automodel.components.distributed import FSDP2Config, MeshContext

    model = torch.nn.Linear(2, 2)
    callback = MagicMock()
    context = MeshContext(strategy_config=FSDP2Config())

    with patch.object(infrastructure, "parallelize_model", return_value=model) as parallelize:
        assert infrastructure.parallelize_for_pp(model, mesh_context=context, reapply_trainability=callback) is model

    forwarded_context = parallelize.call_args.args[1]
    assert forwarded_context.reapply_trainability is callback


# =============================================================================
# Tests for apply_model_infrastructure: post-shard initialize_model_weights
# =============================================================================


class _DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.config = SimpleNamespace()


class _TinyTrainabilityModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base = torch.nn.Linear(1, 1, bias=False)
        self.extension = torch.nn.Linear(1, 1, bias=False)
        self.extension.requires_grad_(False)
        self.model_constant = torch.nn.Parameter(torch.ones(1), requires_grad=False)
        self.config = SimpleNamespace()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply both projections.

        Args:
            inputs: Tensor of shape [batch, features].

        Returns:
            Tensor of shape [batch, features].
        """
        return self.base(inputs) + self.extension(inputs)


class _TinyClassifierModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.nn.Linear(2, 2)
        self.classifier = torch.nn.Linear(2, 1)
        self.config = SimpleNamespace()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply the backbone and classifier.

        Args:
            inputs: Tensor of shape [batch, features].

        Returns:
            Tensor of shape [batch, 1].
        """
        return self.classifier(self.backbone(inputs))


_GENERIC_FREEZE_CONFIG = {
    "freeze_modules": [{"glob": "b*"}, {"glob": "ext*"}],
    "unfreeze_modules": [{"glob": "ext*"}],
}


def _run_freeze_config_ddp(rank: int, world_size: int, init_file: str, result_dir: str) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        from nemo_automodel._transformers.infrastructure import apply_model_infrastructure
        from nemo_automodel.components.distributed import DDPConfig, MeshContext

        model = apply_model_infrastructure(
            model=_TinyTrainabilityModel(),
            is_meta_device=False,
            device=torch.device("cpu"),
            load_base_model=False,
            model_wrapper=MeshContext(strategy_config=DDPConfig()),
            freeze_config=_GENERIC_FREEZE_CONFIG,
        )

        for _ in range(2):
            model.zero_grad(set_to_none=True)
            model(torch.tensor([[float(rank + 1)]])).sum().backward()

        assert model.module.base.weight.grad is None
        assert model.module.extension.weight.grad is not None
        Path(result_dir, f"rank_{rank}.txt").write_text(
            str(model.module.extension.weight.grad.item()),
            encoding="utf-8",
        )
    finally:
        torch.distributed.destroy_process_group()


def test_freeze_config_applies_before_ddp_reducer_construction(tmp_path: Path):
    """Configured trainable parameters participate in DDP gradient synchronization."""
    torch.multiprocessing.spawn(
        _run_freeze_config_ddp,
        args=(2, str(tmp_path / "gloo_init"), str(tmp_path)),
        nprocs=2,
        join=True,
    )

    gradients = [float((tmp_path / f"rank_{rank}.txt").read_text(encoding="utf-8")) for rank in range(2)]
    assert gradients == [1.5, 1.5]


def _replace_and_wrap_parameters(model, *_args, **_kwargs):
    """Simulate parallelization surgery: replace Parameters and change their FQNs.

    Wrapping ``extension`` in a Sequential changes its parameter FQN from
    ``extension.weight`` to ``extension.0.weight`` and installs a new Parameter
    object (which defaults to requires_grad=True), mirroring grouped-expert
    regrouping and wrapper-injecting transforms.
    """
    model.base.weight = torch.nn.Parameter(model.base.weight.detach().clone())
    model.extension = torch.nn.Sequential(model.extension)
    model.extension[0].weight = torch.nn.Parameter(model.extension[0].weight.detach().clone())
    if hasattr(model, "lora_weight"):
        model.lora_weight = torch.nn.Parameter(model.lora_weight.detach().clone())
        model.vision_adapter.lora_weight = torch.nn.Parameter(model.vision_adapter.lora_weight.detach().clone())
    model.register_parameter("parallel_parameter", torch.nn.Parameter(torch.ones(1)))
    return model


def _run_trainability_infrastructure(model, freeze_config, peft_config=None):
    from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

    class _ReplacingWrapper:
        mp_policy = None

        def parallelize(self, model, reapply_trainability=None):
            model = _replace_and_wrap_parameters(model)
            assert reapply_trainability is not None
            reapply_trainability(model)
            model.trainability_at_wrapper_construction = {
                name: param.requires_grad for name, param in model.named_parameters(remove_duplicate=False)
            }
            return model

    freeze_kwargs = {"freeze_config": freeze_config} if freeze_config is not None else {}
    with (
        patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
        patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
        patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
        patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
        patch(f"{_INFRA_MODULE}._apply_peft_and_lower_precision", return_value=model),
        patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
    ):
        MockCheckpointer.return_value.config.dequantize_base_checkpoint = False
        return apply_model_infrastructure(
            model=model,
            is_meta_device=False,
            device=torch.device("cpu"),
            load_base_model=False,
            model_wrapper=_ReplacingWrapper(),
            peft_config=peft_config,
            **freeze_kwargs,
        )


@pytest.mark.parametrize(
    ("freeze_config", "extension_trainable", "vision_lora_trainable"),
    [
        pytest.param(None, False, True, id="no-freeze-config"),
        pytest.param({"freeze_vision_tower": False}, False, True, id="disabled-legacy-alias"),
        pytest.param({"freeze_vision_tower": True}, False, False, id="enabled-legacy-alias"),
        pytest.param(_GENERIC_FREEZE_CONFIG, True, True, id="generic-freeze-config"),
    ],
)
def test_peft_freeze_config_survives_name_changing_parameter_replacement(
    freeze_config: dict | None, extension_trainable: bool, vision_lora_trainable: bool
):
    """Under PEFT, selector overrides rebind after surgery while new non-LoRA parameters freeze."""
    model = _TinyTrainabilityModel()
    model.register_parameter("lora_weight", torch.nn.Parameter(torch.ones(1)))
    model.vision_adapter = torch.nn.Module()
    model.vision_adapter.register_parameter("lora_weight", torch.nn.Parameter(torch.ones(1)))
    peft_config = SimpleNamespace(lora_A_init=None, use_triton=False)

    _run_trainability_infrastructure(model, freeze_config, peft_config=peft_config)

    assert not model.base.weight.requires_grad
    assert model.extension[0].weight.requires_grad is extension_trainable
    assert model.lora_weight.requires_grad
    assert model.vision_adapter.lora_weight.requires_grad is vision_lora_trainable
    assert not model.parallel_parameter.requires_grad
    assert model.trainability_at_wrapper_construction["extension.0.weight"] is extension_trainable
    assert model.trainability_at_wrapper_construction["vision_adapter.lora_weight"] is vision_lora_trainable
    assert not model.trainability_at_wrapper_construction["parallel_parameter"]


def test_peft_rejects_training_a_lora_adapted_module_in_full():
    """A module that holds LoRA adapters cannot also be trained in full.

    The adapter checkpoint cannot restore both, so the configuration fails when the model is
    built instead of at the first checkpoint save.
    """
    model = _TinyTrainabilityModel()
    model.extension.register_parameter("lora_weight", torch.nn.Parameter(torch.ones(1)))
    peft_config = SimpleNamespace(lora_A_init=None, use_triton=False)

    with pytest.raises(ValueError, match="module also holds LoRA adapters"):
        _run_trainability_infrastructure(model, {"unfreeze_modules": [{"path": "extension"}]}, peft_config=peft_config)


def test_freeze_config_rebinds_after_name_changing_replacement_under_full_finetuning():
    """Under full fine-tuning, selectors re-resolve on the post-surgery module hierarchy."""
    freeze_config = {
        "freeze_modules": [{"path": "base"}, {"glob": "ext*"}],
        "unfreeze_modules": [{"path": "extension"}],
    }

    model = _run_trainability_infrastructure(_TinyTrainabilityModel(), freeze_config)

    assert not model.base.weight.requires_grad
    # The renamed extension parameter is re-selected through its parent module path.
    assert model.extension[0].weight.requires_grad
    # Parameters the policy does not select retain their model-owned trainability.
    assert not model.model_constant.requires_grad
    assert model.parallel_parameter.requires_grad
    assert not model.trainability_at_wrapper_construction["base.weight"]
    assert model.trainability_at_wrapper_construction["extension.0.weight"]
    assert not model.trainability_at_wrapper_construction["model_constant"]
    assert model.trainability_at_wrapper_construction["parallel_parameter"]


def test_freeze_config_unfreeze_keeps_parameter_storage_dtype():
    """Freeze configuration controls requires_grad only; it never casts trainable params."""
    from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

    model = _TinyClassifierModel()
    peft_config = SimpleNamespace(lora_A_init=None, use_triton=False)
    model_wrapper = SimpleNamespace(mp_policy=SimpleNamespace(param_dtype=torch.bfloat16))

    with (
        patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
        patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
        patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
        patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
        patch(f"{_INFRA_MODULE}._apply_peft_and_lower_precision", return_value=model),
        patch(f"{_INFRA_MODULE}._shard_ep_fsdp", return_value=model),
        patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
    ):
        MockCheckpointer.return_value.config.dequantize_base_checkpoint = False
        result = apply_model_infrastructure(
            model=model,
            is_meta_device=False,
            device=torch.device("cpu"),
            load_base_model=False,
            model_wrapper=model_wrapper,
            peft_config=peft_config,
            freeze_config={"unfreeze_modules": [{"path": "classifier"}]},
        )

    assert not result.backbone.weight.requires_grad
    # Frozen plain params are cast to the compute dtype to avoid a mixed-dtype seam.
    assert result.backbone.weight.dtype == torch.bfloat16
    assert result.classifier.weight.requires_grad
    # Unfreezing must not turn fp32 resident/master parameters into bf16 storage;
    # the compute dtype is owned by autocast or the distributed mp policy.
    assert result.classifier.weight.dtype == torch.float32


def test_safe_moe_tp_requires_real_checkpoint_source_and_rejects_peft():
    from nemo_automodel._transformers.infrastructure import (
        _validate_safe_moe_tp_weight_source,
        _verify_safe_moe_tp_weights_loaded,
    )

    model = _DummyModel()
    model._nemo_moe_tp_requires_pretrained_weights = True

    with pytest.raises(ValueError, match="from_config/random initialization"):
        _validate_safe_moe_tp_weight_source(
            model,
            checkpoint_source_available=False,
            peft_config=None,
        )
    with pytest.raises(ValueError, match="does not support PEFT"):
        _validate_safe_moe_tp_weight_source(
            model,
            checkpoint_source_available=True,
            peft_config=object(),
        )

    _validate_safe_moe_tp_weight_source(
        model,
        checkpoint_source_available=True,
        peft_config=None,
    )
    with pytest.raises(RuntimeError, match="without a completed checkpoint"):
        _verify_safe_moe_tp_weights_loaded(model, checkpoint_loaded=False)
    _verify_safe_moe_tp_weights_loaded(model, checkpoint_loaded=True)


_INFRA_MODULE = "nemo_automodel._transformers.infrastructure"


def _nvfp4_resident_model() -> torch.nn.Module:
    """A model with ``te_nvfp4.resident_weights`` experts, created without Transformer Engine."""
    from nemo_automodel.components.moe.quantized_experts import GroupedExpertsTENVFP4

    model = _DummyModel()
    experts = object.__new__(GroupedExpertsTENVFP4)
    torch.nn.Module.__init__(experts)
    model.experts = experts
    return model


@pytest.mark.parametrize(("world_size", "ep_size", "pp_size"), [(2, 2, 1), (4, 2, 2)])
def test_nvfp4_resident_experts_accept_full_expert_parallelism(world_size: int, ep_size: int, pp_size: int) -> None:
    from nemo_automodel.components.moe.quantized_experts import validate_nvfp4_resident_experts

    validate_nvfp4_resident_experts(
        _nvfp4_resident_model(),
        device_mesh=SimpleNamespace(size=lambda: world_size),
        ep_size=ep_size,
        pp_size=pp_size,
        loads_base_checkpoint=True,
    )


@pytest.mark.parametrize(("ep_size", "match"), [(2, "expert-shard"), (1, "ep_size == 1")])
def test_nvfp4_resident_experts_reject_layouts_that_shard_them(ep_size: int, match: str) -> None:
    from nemo_automodel.components.moe.quantized_experts import validate_nvfp4_resident_experts

    mesh = SimpleNamespace(size=lambda: 4)
    with pytest.raises(ValueError, match=match):
        validate_nvfp4_resident_experts(
            _nvfp4_resident_model(), device_mesh=mesh, ep_size=ep_size, pp_size=1, loads_base_checkpoint=True
        )
    # Experts with floating-point weights keep every layout.
    validate_nvfp4_resident_experts(
        _DummyModel(), device_mesh=mesh, ep_size=ep_size, pp_size=1, loads_base_checkpoint=True
    )


def test_nvfp4_resident_experts_need_expert_parallelism() -> None:
    """A student on one rank with its teacher on another: Transformer Engine experts need an expert-parallel group."""
    from nemo_automodel.components.moe.quantized_experts import (
        validate_nvfp4_resident_experts,
        validate_packed_expert_topology,
    )

    with pytest.raises(ValueError, match="expert parallelism"):
        validate_nvfp4_resident_experts(
            _nvfp4_resident_model(),
            device_mesh=SimpleNamespace(size=lambda: 1),
            ep_size=1,
            pp_size=1,
            loads_base_checkpoint=True,
        )
    # Torch packed experts keep the allowance of one rank.
    validate_packed_expert_topology("nvfp4", world_size=1, ep_size=1)


def test_nvfp4_resident_experts_count_the_ranks_of_their_own_mesh() -> None:
    from nemo_automodel.components.moe.quantized_experts import validate_nvfp4_resident_experts

    # A student on two of the job's four ranks, as with a teacher on a separate mesh.
    with patch("nemo_automodel.components.moe.quantized_experts.get_world_size_safe", return_value=4):
        validate_nvfp4_resident_experts(
            _nvfp4_resident_model(),
            device_mesh=SimpleNamespace(size=lambda: 2),
            ep_size=2,
            pp_size=1,
            loads_base_checkpoint=True,
        )
        # Without a mesh the model runs on all four ranks, and EP2 leaves an expert-shard axis.
        with pytest.raises(ValueError, match="expert-shard"):
            validate_nvfp4_resident_experts(
                _nvfp4_resident_model(), device_mesh=None, ep_size=2, pp_size=1, loads_base_checkpoint=True
            )


def test_nvfp4_resident_experts_need_the_base_checkpoint() -> None:
    from nemo_automodel.components.moe.quantized_experts import validate_nvfp4_resident_experts

    with pytest.raises(ValueError, match="load_base_model=True"):
        validate_nvfp4_resident_experts(
            _nvfp4_resident_model(), device_mesh=None, ep_size=1, pp_size=1, loads_base_checkpoint=False
        )
    validate_nvfp4_resident_experts(_DummyModel(), device_mesh=None, ep_size=1, pp_size=1, loads_base_checkpoint=False)


@pytest.mark.parametrize(
    ("world_size", "load_base_model", "match"), [(4, True, "ep_size == 1"), (1, False, "load_base_model=True")]
)
def test_unsupported_nvfp4_resident_setups_stop_before_sharding(
    world_size: int, load_base_model: bool, match: str
) -> None:
    from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

    with (
        patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=world_size),
        patch("nemo_automodel.components.moe.quantized_experts.get_world_size_safe", return_value=world_size),
        patch(f"{_INFRA_MODULE}._shard_ep_fsdp") as shard,
        patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
    ):
        with pytest.raises(ValueError, match=match):
            apply_model_infrastructure(
                model=_nvfp4_resident_model(),
                is_meta_device=True,
                device=torch.device("cpu"),
                load_base_model=load_base_model,
                pretrained_model_name_or_path="test/model",
            )

    shard.assert_not_called()
    MockCheckpointer.return_value.initialize_model_weights.assert_not_called()
    MockCheckpointer.return_value.load_base_model.assert_not_called()


def test_nvfp4_resident_experts_on_part_of_the_job_pass_the_topology_check() -> None:
    """A student on two ranks of a four-rank job, with its teacher on a separate mesh: EP2 spans the student's mesh."""
    from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

    mesh = SimpleNamespace(
        tp_size=1,
        ep_size=2,
        pp_size=1,
        cp_size=1,
        dp_shard_size=1,
        process_group=None,
        device_mesh=SimpleNamespace(size=lambda: 2),
    )
    with (
        patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=4),
        patch(f"{_INFRA_MODULE}.Checkpointer"),
        # The step that follows the topology check.
        patch(f"{_INFRA_MODULE}.select_nvfp4_expert_storage_format", side_effect=RuntimeError("check passed")),
    ):
        with pytest.raises(RuntimeError, match="check passed"):
            apply_model_infrastructure(
                model=_nvfp4_resident_model(),
                is_meta_device=True,
                device=torch.device("cpu"),
                mesh=mesh,
                load_base_model=True,
                pretrained_model_name_or_path="test/model",
            )


def _run_apply_model_infrastructure(*, is_meta_device, load_base_model, model_wrapper=None):
    """Helper that invokes apply_model_infrastructure with heavy dependencies stubbed out."""
    from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

    model = _DummyModel()

    with (
        patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
        patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
        patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
        patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
        patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
    ):
        mock_ckpt = MockCheckpointer.return_value
        mock_ckpt.config = MagicMock()
        mock_ckpt.config.dequantize_base_checkpoint = False

        result = apply_model_infrastructure(
            model=model,
            is_meta_device=is_meta_device,
            device=torch.device("cpu"),
            load_base_model=load_base_model,
            model_wrapper=model_wrapper,
            pretrained_model_name_or_path="test/model" if load_base_model else "",
        )

        return result, mock_ckpt


def test_apply_model_infrastructure_handles_unwrapped_single_rank_ddp_model():
    """Single-rank DDP skips wrapping, so the returned model may not have ``.module``."""
    from nemo_automodel._transformers.infrastructure import apply_model_infrastructure
    from nemo_automodel.components.distributed import DDPConfig, MeshContext

    model = _DummyModel()
    model_wrapper = MeshContext(strategy_config=DDPConfig())

    with (
        patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
        patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
        patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
        patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
        patch(f"{_INFRA_MODULE}._shard_ep_fsdp", return_value=model),
        patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
    ):
        mock_ckpt = MockCheckpointer.return_value
        mock_ckpt.config = MagicMock()
        mock_ckpt.config.dequantize_base_checkpoint = False

        result = apply_model_infrastructure(
            model=model,
            is_meta_device=False,
            device=torch.device("cpu"),
            load_base_model=False,
            model_wrapper=model_wrapper,
        )

    assert result is model
    assert hasattr(model, "_pre_shard_hf_state_dict_keys")


class TestApplyModelInfrastructurePostShardInit:
    """Tests for initialize_model_weights being called in apply_model_infrastructure."""

    @pytest.mark.parametrize("load_metadata_with_gloo", [False, True])
    def test_load_only_checkpointer_disables_consolidated_export(self, load_metadata_with_gloo: bool) -> None:
        """Infrastructure checkpointer loads base weights only and should not warn about consolidated saves."""
        from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

        model = _DummyModel()

        with (
            patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
            patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
            patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
            patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
            patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
        ):
            mock_ckpt = MockCheckpointer.return_value
            mock_ckpt.config = MagicMock()
            mock_ckpt.config.dequantize_base_checkpoint = False

            apply_model_infrastructure(
                model=model,
                is_meta_device=True,
                device=torch.device("cpu"),
                load_base_model=True,
                load_metadata_with_gloo=load_metadata_with_gloo,
                pretrained_model_name_or_path="test/model",
            )

        checkpoint_config = MockCheckpointer.call_args.args[0]
        assert checkpoint_config.save_consolidated.value == "false"
        assert checkpoint_config.load_metadata_with_gloo is load_metadata_with_gloo
        mock_ckpt.close.assert_called_once()

    @pytest.mark.parametrize("load_before_shard", [False, True])
    def test_failed_base_load_closes_owned_checkpointer(self, load_before_shard: bool) -> None:
        from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

        with (
            patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
            patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
            patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
            patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=load_before_shard),
            patch(f"{_INFRA_MODULE}.Checkpointer") as constructor,
        ):
            checkpointer = constructor.return_value
            checkpointer.config.dequantize_base_checkpoint = False
            checkpointer.load_base_model.side_effect = RuntimeError("failed checkpoint read")
            with pytest.raises(RuntimeError, match="failed checkpoint read"):
                apply_model_infrastructure(
                    model=_DummyModel(),
                    is_meta_device=True,
                    device=torch.device("cpu"),
                    load_base_model=True,
                    load_metadata_with_gloo=True,
                    pretrained_model_name_or_path="test/model",
                )
            checkpointer.close.assert_called_once()

    def test_from_config_meta_calls_initialize_model_weights(self):
        """from_config path (load_base_model=False) on meta device should call initialize_model_weights."""
        _, mock_ckpt = _run_apply_model_infrastructure(is_meta_device=True, load_base_model=False)

        mock_ckpt.initialize_model_weights.assert_called_once()

    def test_from_config_meta_does_not_call_load_base_model(self):
        """from_config path should NOT call load_base_model (no checkpoint to load)."""
        _, mock_ckpt = _run_apply_model_infrastructure(is_meta_device=True, load_base_model=False)

        mock_ckpt.load_base_model.assert_not_called()

    def test_from_pretrained_meta_calls_both(self):
        """from_pretrained path on meta device should call both initialize_model_weights and load_base_model."""
        _, mock_ckpt = _run_apply_model_infrastructure(is_meta_device=True, load_base_model=True)

        mock_ckpt.initialize_model_weights.assert_called_once()
        mock_ckpt.load_base_model.assert_called_once()

    def test_non_meta_skips_initialize_model_weights(self):
        """Non-meta device model should not call initialize_model_weights."""
        _, mock_ckpt = _run_apply_model_infrastructure(is_meta_device=False, load_base_model=False)

        mock_ckpt.initialize_model_weights.assert_not_called()

    def test_calls_model_to_device_when_checkpoint_loaded_without_dtensor(self):
        """Unsharded post-shard checkpoint loads should still move buffers with model.to(device)."""
        from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

        model = _DummyModel()

        with (
            patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
            patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
            patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
            patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
            patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
            patch.object(model, "to", wraps=model.to) as mock_to,
        ):
            mock_ckpt = MockCheckpointer.return_value
            mock_ckpt.config = MagicMock()
            mock_ckpt.config.dequantize_base_checkpoint = False

            # from_pretrained on meta device: should_load_checkpoint = True
            apply_model_infrastructure(
                model=model,
                is_meta_device=True,
                device=torch.device("cpu"),
                load_base_model=True,
                pretrained_model_name_or_path="test/model",
            )

            mock_to.assert_called_once_with(torch.device("cpu"), non_blocking=True)

    def test_skips_model_to_device_when_checkpoint_loaded_with_dtensor(self, monkeypatch):
        """DTensor-sharded post-shard checkpoint loads should skip model.to(device)."""
        import torch.distributed.tensor as dist_tensor

        from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

        class FakeDTensor:
            pass

        class ModelWithShardedParameter(_DummyModel):
            def parameters(self, recurse=True):
                return iter([FakeDTensor()])

        monkeypatch.setattr(dist_tensor, "DTensor", FakeDTensor)
        model = ModelWithShardedParameter()

        with (
            patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
            patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
            patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
            patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
            patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
            patch.object(model, "to", wraps=model.to) as mock_to,
        ):
            mock_ckpt = MockCheckpointer.return_value
            mock_ckpt.config = MagicMock()
            mock_ckpt.config.dequantize_base_checkpoint = False

            apply_model_infrastructure(
                model=model,
                is_meta_device=True,
                device=torch.device("cpu"),
                load_base_model=True,
                pretrained_model_name_or_path="test/model",
            )

            mock_to.assert_not_called()

    def test_calls_model_to_device_when_from_config_meta(self):
        """model.to(device) should still be called on the from_config meta path (no checkpoint loaded)."""
        from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

        model = _DummyModel()

        with (
            patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
            patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
            patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
            patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
            patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
            patch.object(model, "to", wraps=model.to) as mock_to,
        ):
            mock_ckpt = MockCheckpointer.return_value
            mock_ckpt.config = MagicMock()
            mock_ckpt.config.dequantize_base_checkpoint = False

            # from_config on meta device: need_post_shard_init = True,
            # but should_load_checkpoint = False (no pretrained path).
            # model.to(device) should still be called to move buffers.
            apply_model_infrastructure(
                model=model,
                is_meta_device=True,
                device=torch.device("cpu"),
                load_base_model=False,
                pretrained_model_name_or_path="",
            )

            mock_to.assert_called_once_with(torch.device("cpu"), non_blocking=True)

    def test_model_to_falls_back_to_to_empty_on_meta_tensor_error(self):
        """model.to() raising 'Cannot copy out of meta tensor' should fall back to model.to_empty()."""
        from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

        model = _DummyModel()

        with (
            patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
            patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
            patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
            patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
            patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
            patch.object(model, "to", side_effect=NotImplementedError("Cannot copy out of meta tensor; no data!")),
            patch.object(model, "to_empty") as mock_to_empty,
        ):
            mock_ckpt = MockCheckpointer.return_value
            mock_ckpt.config = MagicMock()
            mock_ckpt.config.dequantize_base_checkpoint = False

            apply_model_infrastructure(
                model=model,
                is_meta_device=False,
                device=torch.device("cpu"),
                load_base_model=False,
                pretrained_model_name_or_path="",
            )

            mock_to_empty.assert_called_once_with(device=torch.device("cpu"))

    def test_model_to_reraises_other_not_implemented_error(self):
        """model.to() raising NotImplementedError without meta tensor message should re-raise."""
        from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

        model = _DummyModel()

        with (
            patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
            patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
            patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
            patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
            patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
            patch.object(model, "to", side_effect=NotImplementedError("Some other error")),
        ):
            mock_ckpt = MockCheckpointer.return_value
            mock_ckpt.config = MagicMock()
            mock_ckpt.config.dequantize_base_checkpoint = False

            with pytest.raises(NotImplementedError, match="Some other error"):
                apply_model_infrastructure(
                    model=model,
                    is_meta_device=False,
                    device=torch.device("cpu"),
                    load_base_model=False,
                    pretrained_model_name_or_path="",
                )

    def test_peft_init_method_forwarded_to_initialize_model_weights(self):
        """peft_config.lora_A_init should be forwarded as peft_init_method."""
        from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

        model = _DummyModel()
        peft_config = SimpleNamespace(lora_A_init="xavier", use_triton=False)

        with (
            patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
            patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
            patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
            patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
            patch(f"{_INFRA_MODULE}._apply_peft_and_lower_precision", return_value=model),
            patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
        ):
            mock_ckpt = MockCheckpointer.return_value
            mock_ckpt.config = MagicMock()
            mock_ckpt.config.dequantize_base_checkpoint = False

            apply_model_infrastructure(
                model=model,
                is_meta_device=True,
                device=torch.device("cpu"),
                load_base_model=False,
                peft_config=peft_config,
                pretrained_model_name_or_path="",
            )

            mock_ckpt.initialize_model_weights.assert_called_once_with(
                model, torch.device("cpu"), peft_init_method="xavier", host_parameters=None
            )

    @pytest.mark.parametrize("experts_only", [False, True])
    def test_cpu_offload_chooses_where_the_model_is_materialized(self, experts_only: bool) -> None:
        """A whole-model offload materializes in host memory; an offload of the experts alone on the device."""
        from torch.distributed.fsdp import CPUOffloadPolicy

        from nemo_automodel._transformers.infrastructure import apply_model_infrastructure
        from nemo_automodel.components.distributed import FSDP2Config, MeshContext

        model = _DummyModel()
        device = torch.device("meta")  # stands for the device: anything that is not host memory
        in_host = {model.linear.weight}
        model.register_buffer("built_in_host", torch.zeros(2))
        config = FSDP2Config(offload_policy=CPUOffloadPolicy(), offload_packed_experts=experts_only)

        with (
            patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
            patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
            patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
            patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
            patch(f"{_INFRA_MODULE}._shard_ep_fsdp", return_value=model),
            patch(f"{_INFRA_MODULE}.host_resident_packed_parameters", return_value=in_host) as host_parameters,
            patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
        ):
            mock_ckpt = MockCheckpointer.return_value
            mock_ckpt.config = MagicMock()
            mock_ckpt.config.dequantize_base_checkpoint = False

            apply_model_infrastructure(
                model=model,
                is_meta_device=True,
                device=device,
                load_base_model=False,
                model_wrapper=MeshContext(strategy_config=config),
                pretrained_model_name_or_path="",
            )

        if experts_only:
            host_parameters.assert_called_once_with(model)
            mock_ckpt.initialize_model_weights.assert_called_once_with(
                model, device, peft_init_method=None, host_parameters=in_host
            )
            # model.to(device) is not called for the experts in host memory; the buffers reach the device alone.
            assert model.built_in_host.device == device
            assert model.linear.weight.device == torch.device("cpu")
        else:
            host_parameters.assert_not_called()
            mock_ckpt.initialize_model_weights.assert_called_once_with(
                model, torch.device("cpu"), peft_init_method=None, host_parameters=None
            )
            assert model.built_in_host.device == torch.device("cpu")

    def test_offload_of_the_experts_alone_is_refused_for_a_model_that_is_not_materialized_here(self) -> None:
        """The weights are placed when they are materialized, so a model built on a real device is refused."""
        from torch.distributed.fsdp import CPUOffloadPolicy

        from nemo_automodel._transformers.infrastructure import apply_model_infrastructure
        from nemo_automodel.components.distributed import FSDP2Config, MeshContext

        model = _DummyModel()
        config = FSDP2Config(offload_policy=CPUOffloadPolicy(), offload_packed_experts=True)

        with (
            patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
            patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
            patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
            patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
            patch(f"{_INFRA_MODULE}._shard_ep_fsdp", return_value=model),
            patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
        ):
            mock_ckpt = MockCheckpointer.return_value
            mock_ckpt.config = MagicMock()
            mock_ckpt.config.dequantize_base_checkpoint = False

            with pytest.raises(ValueError, match="offload_packed_experts places the weights"):
                apply_model_infrastructure(
                    model=model,
                    is_meta_device=False,
                    device=torch.device("cpu"),
                    load_base_model=False,
                    model_wrapper=MeshContext(strategy_config=config),
                    pretrained_model_name_or_path="",
                )
            mock_ckpt.initialize_model_weights.assert_not_called()

    def test_applies_rotary_fix_automatically_when_needed(self):
        """Nemotron Flash rotary workaround should run from shared infrastructure, not the train loop."""
        from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

        model = _DummyModel()

        with (
            patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
            patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
            patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
            patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
            patch(f"{_INFRA_MODULE}.should_fix_rotary_embeddings", return_value=True) as mock_should_fix,
            patch(f"{_INFRA_MODULE}.fix_rotary_embeddings") as mock_fix_rotary,
            patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
        ):
            mock_ckpt = MockCheckpointer.return_value
            mock_ckpt.config = MagicMock()
            mock_ckpt.config.dequantize_base_checkpoint = False

            apply_model_infrastructure(
                model=model,
                is_meta_device=False,
                device=torch.device("cpu"),
                load_base_model=False,
                pretrained_model_name_or_path="",
            )

            mock_should_fix.assert_called_once_with([model])
            mock_fix_rotary.assert_called_once_with([model])

    def test_skips_rotary_fix_when_not_needed(self):
        """Shared infrastructure should leave non-Nemotron models untouched."""
        from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

        model = _DummyModel()

        with (
            patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
            patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
            patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
            patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
            patch(f"{_INFRA_MODULE}.should_fix_rotary_embeddings", return_value=False) as mock_should_fix,
            patch(f"{_INFRA_MODULE}.fix_rotary_embeddings") as mock_fix_rotary,
            patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
        ):
            mock_ckpt = MockCheckpointer.return_value
            mock_ckpt.config = MagicMock()
            mock_ckpt.config.dequantize_base_checkpoint = False

            apply_model_infrastructure(
                model=model,
                is_meta_device=False,
                device=torch.device("cpu"),
                load_base_model=False,
                pretrained_model_name_or_path="",
            )

            mock_should_fix.assert_called_once_with([model])
            mock_fix_rotary.assert_not_called()


# =============================================================================
# Tests for load_before_shard path in apply_model_infrastructure
# =============================================================================


def _run_apply_model_infrastructure_load_before_shard(
    *, peft_config=None, is_meta_device=True, weights_already_loaded=False
):
    """Helper that invokes apply_model_infrastructure with load_before_shard=True."""
    from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

    model = _DummyModel()

    with (
        patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
        patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
        patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
        patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=True),
        patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
    ):
        mock_ckpt = MockCheckpointer.return_value
        mock_ckpt.config = MagicMock()
        mock_ckpt.config.dequantize_base_checkpoint = False

        result = apply_model_infrastructure(
            model=model,
            is_meta_device=is_meta_device,
            device=torch.device("cpu"),
            load_base_model=True,
            peft_config=peft_config,
            pretrained_model_name_or_path="test/model",
            cache_dir="/tmp/cache",
            weights_already_loaded=weights_already_loaded,
        )

        return result, mock_ckpt, model


class TestLoadBeforeShardPath:
    """Tests for the load_before_shard code path in apply_model_infrastructure."""

    def test_load_before_shard_calls_initialize_then_load(self):
        """load_before_shard should call initialize_model_weights before load_base_model."""
        _, mock_ckpt, model = _run_apply_model_infrastructure_load_before_shard()

        mock_ckpt.initialize_model_weights.assert_called_once_with(model, torch.device("cpu"), peft_init_method=None)
        mock_ckpt.load_base_model.assert_called_once_with(
            model, torch.device("cpu"), "/tmp/cache", "test/model", load_base_model=True
        )

        init_idx = mock_ckpt.method_calls.index(
            call.initialize_model_weights(model, torch.device("cpu"), peft_init_method=None)
        )
        load_idx = mock_ckpt.method_calls.index(
            call.load_base_model(model, torch.device("cpu"), "/tmp/cache", "test/model", load_base_model=True)
        )
        assert init_idx < load_idx

    def test_load_before_shard_skips_post_shard_init(self):
        """When load_before_shard is True, post-shard initialize_model_weights should not run again."""
        _, mock_ckpt, _ = _run_apply_model_infrastructure_load_before_shard()

        assert mock_ckpt.initialize_model_weights.call_count == 1

    def test_load_before_shard_does_not_call_load_base_model_with_peft_init_method(self):
        """load_base_model should NOT receive peft_init_method (moved to initialize_model_weights)."""
        _, mock_ckpt, _ = _run_apply_model_infrastructure_load_before_shard()

        _, kwargs = mock_ckpt.load_base_model.call_args
        assert "peft_init_method" not in kwargs

    def test_load_before_shard_loads_checkpoint_when_init_left_weights_unloaded(self):
        """A non-meta model whose init did not load weights must still read the checkpoint.

        ``is_meta_device`` is False for every model built under DDP or MegatronFSDP,
        including AutoModel's own implementations, whose constructor only creates the
        architecture. Gating the read on it left those models randomly initialized.
        """
        _, mock_ckpt, model = _run_apply_model_infrastructure_load_before_shard(
            is_meta_device=False, weights_already_loaded=False
        )

        mock_ckpt.load_base_model.assert_called_once_with(
            model, torch.device("cpu"), "/tmp/cache", "test/model", load_base_model=True
        )
        # Nothing is on meta, so there are no parameter shells to materialize.
        mock_ckpt.initialize_model_weights.assert_not_called()

    def test_load_before_shard_skips_checkpoint_when_init_already_loaded_weights(self):
        """HF's from_pretrained already populated the weights; only re-tie, do not re-read."""
        _, mock_ckpt, model = _run_apply_model_infrastructure_load_before_shard(
            is_meta_device=False, weights_already_loaded=True
        )

        mock_ckpt.load_base_model.assert_called_once_with(
            model, torch.device("cpu"), "/tmp/cache", "test/model", load_base_model=False
        )
        mock_ckpt.initialize_model_weights.assert_not_called()


def test_load_before_shard_populates_unloaded_model_from_checkpoint(tmp_path):
    """End-to-end guard on CPU: the model must end up holding the checkpoint's values.

    The mocked tests above pin the call; this one pins the outcome, using the real
    Checkpointer and a real safetensors checkpoint whose every tensor is 0.5.
    """
    from transformers import LlamaConfig
    from transformers import LlamaForCausalLM as HFLlamaForCausalLM

    from nemo_automodel._transformers.infrastructure import apply_model_infrastructure
    from nemo_automodel.components.models.llama.model import LlamaForCausalLM

    config = LlamaConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    reference = HFLlamaForCausalLM(config)
    with torch.no_grad():
        for param in reference.parameters():
            param.fill_(0.5)
    reference.save_pretrained(tmp_path, safe_serialization=True)

    config.torch_dtype = torch.float32
    model = apply_model_infrastructure(
        model=LlamaForCausalLM(config),
        is_meta_device=False,
        device=torch.device("cpu"),
        load_base_model=True,
        pretrained_model_name_or_path=str(tmp_path),
        weights_already_loaded=False,
    )

    for name, param in model.named_parameters():
        assert torch.equal(param.detach(), torch.full_like(param, 0.5)), f"{name} was not loaded"


# =============================================================================
# Tests for from_config load_base_model kwarg forwarding
# =============================================================================


class TestFromConfigLoadBaseModelKwarg:
    """Tests for from_config accepting and forwarding load_base_model as a kwarg."""

    def test_from_config_defaults_load_base_model_to_false(self):
        """from_config should default load_base_model to False when not provided."""
        from nemo_automodel._transformers.auto_model import _BaseNeMoAutoModelClass

        with patch.object(_BaseNeMoAutoModelClass, "_build_model", return_value=MagicMock()) as mock_build:
            _BaseNeMoAutoModelClass.from_config(
                config=MagicMock(name_or_path="test"),
                trust_remote_code=False,
            )

        _, build_kwargs = mock_build.call_args
        assert build_kwargs["load_base_model"] is False

    @pytest.mark.usefixtures("mock_hub_revision")
    def test_from_config_forwards_load_base_model_true(self):
        """from_config should forward load_base_model=True when provided as kwarg."""
        from nemo_automodel._transformers.auto_model import _BaseNeMoAutoModelClass

        with patch.object(_BaseNeMoAutoModelClass, "_build_model", return_value=MagicMock()) as mock_build:
            _BaseNeMoAutoModelClass.from_config(
                config=MagicMock(name_or_path="test"),
                trust_remote_code=False,
                load_base_model=True,
            )

        _, build_kwargs = mock_build.call_args
        assert build_kwargs["load_base_model"] is True


def test_apply_model_infrastructure_attaches_cp_hooks_for_non_te(monkeypatch):
    """When mesh.cp_size>1 and attention is non-TE, apply_model_infrastructure
    attaches the mask-strip CP hook to every model part.
    The DTensor-SDPA hook is gated on torch.compile; this case has no compile
    (model_wrapper=None), so it is not attached.
    Guards infrastructure.py:apply_model_infrastructure CP branch."""
    from nemo_automodel._transformers import infrastructure as infra

    model = _DummyModel()
    mesh = SimpleNamespace(
        cp_size=2,
        pp_size=1,
        tp_size=1,
        ep_size=1,
        dp_size=1,
        dp_shard_size=1,
        dp_replicate_size=1,
        device_mesh={"cp": SimpleNamespace(size=lambda: 2)},
        moe_mesh=None,
    )

    attached = {"ctx": 0, "attn": 0}

    with (
        patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
        patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
        patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
        patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
        patch(f"{_INFRA_MODULE}._uses_te_attention", return_value=False),
        patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
        patch(
            "nemo_automodel.components.distributed.context_parallel.utils.attach_context_parallel_hooks",
            side_effect=lambda mp: attached.__setitem__("ctx", attached["ctx"] + 1),
        ),
        patch(
            "nemo_automodel.components.distributed.context_parallel.utils.attach_cp_sdpa_hooks",
            side_effect=lambda mp, cp_mesh: attached.__setitem__("attn", attached["attn"] + 1),
        ),
    ):
        mock_ckpt = MockCheckpointer.return_value
        mock_ckpt.config = MagicMock()
        mock_ckpt.config.dequantize_base_checkpoint = False
        infra.apply_model_infrastructure(
            model=model,
            is_meta_device=False,
            device=torch.device("cpu"),
            load_base_model=False,
            model_wrapper=None,
            mesh=mesh,
            pretrained_model_name_or_path="",
        )

    assert attached == {"ctx": 1, "attn": 0}


def test_apply_model_infrastructure_configures_dense_thd_te_and_bshd_sdpa_cp():
    """THD-only TE models need both TE and BSHD SDPA context-parallel setup."""
    from nemo_automodel._transformers import infrastructure as infra

    model = _DummyModel()
    cp_mesh = SimpleNamespace(size=lambda: 2)
    mesh = SimpleNamespace(
        cp_size=2,
        pp_size=1,
        tp_size=1,
        ep_size=1,
        dp_size=1,
        dp_shard_size=1,
        dp_replicate_size=1,
        device_mesh={"cp": cp_mesh},
        moe_mesh=None,
    )

    with (
        patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
        patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
        patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
        patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
        patch(f"{_INFRA_MODULE}._uses_te_attention", return_value=True),
        patch(f"{_INFRA_MODULE}._uses_thd_only_te_attention", return_value=True),
        patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
        patch(
            "nemo_automodel.components.distributed.context_parallel.utils.attach_te_context_parallel",
            return_value=1,
        ) as attach_te,
        patch(
            "nemo_automodel.components.distributed.context_parallel.utils.attach_context_parallel_hooks",
        ) as attach_sdpa,
    ):
        mock_ckpt = MockCheckpointer.return_value
        mock_ckpt.config = MagicMock()
        mock_ckpt.config.dequantize_base_checkpoint = False
        infra.apply_model_infrastructure(
            model=model,
            is_meta_device=False,
            device=torch.device("cpu"),
            load_base_model=False,
            model_wrapper=None,
            mesh=mesh,
            pretrained_model_name_or_path="",
        )

    attach_te.assert_called_once_with(model, cp_mesh, None)
    attach_sdpa.assert_called_once_with(model)


def test_apply_model_infrastructure_configures_dense_thd_te_for_tp_without_cp():
    """Packed TP-only models must configure TE's tensor-parallel group."""
    from nemo_automodel._transformers import infrastructure as infra

    model = _DummyModel()
    tp_mesh = SimpleNamespace(size=lambda: 2)
    mesh = SimpleNamespace(
        cp_size=1,
        pp_size=1,
        tp_size=2,
        ep_size=1,
        dp_size=1,
        dp_shard_size=1,
        dp_replicate_size=1,
        device_mesh={"tp": tp_mesh},
        moe_mesh=None,
    )

    with (
        patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
        patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
        patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
        patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
        patch(f"{_INFRA_MODULE}._uses_te_attention", return_value=True),
        patch(f"{_INFRA_MODULE}._uses_thd_only_te_attention", return_value=True),
        patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
        patch(
            "nemo_automodel.components.distributed.context_parallel.utils.attach_te_context_parallel",
            return_value=1,
        ) as attach_te,
        patch(
            "nemo_automodel.components.distributed.context_parallel.utils.attach_context_parallel_hooks",
        ) as attach_sdpa,
    ):
        mock_ckpt = MockCheckpointer.return_value
        mock_ckpt.config = MagicMock()
        mock_ckpt.config.dequantize_base_checkpoint = False
        infra.apply_model_infrastructure(
            model=model,
            is_meta_device=False,
            device=torch.device("cpu"),
            load_base_model=False,
            model_wrapper=None,
            mesh=mesh,
            pretrained_model_name_or_path="",
        )

    attach_te.assert_called_once_with(model, None, tp_mesh)
    attach_sdpa.assert_not_called()


# =============================================================================
# Tests for instantiate_infrastructure: MoE parallelize_fn option threading
# =============================================================================


def test_instantiate_infrastructure_threads_ac_scope_into_moe_parallelize_fn():
    """Expert-parallel configs must inherit the strategy config's normalized AC scope."""
    from nemo_automodel._transformers.infrastructure import instantiate_infrastructure, parallelize_for_pp
    from nemo_automodel.components.distributed import MeshContext
    from nemo_automodel.components.distributed.config import DDPConfig
    from nemo_automodel.components.distributed.mesh import MeshAxisName

    distributed_config = DDPConfig(activation_checkpointing=True, activation_checkpointing_scope="vision")
    moe_mesh = MagicMock()
    moe_mesh.mesh_dim_names = (MeshAxisName.EP,)
    moe_mesh.__getitem__.return_value.size.return_value = 2
    mesh = MeshContext(moe_mesh=moe_mesh)

    context, _, parallelize_fn, _ = instantiate_infrastructure(
        distributed_config=distributed_config,
        mesh=mesh,
    )

    assert context is not None
    assert parallelize_fn.func is parallelize_for_pp
    assert parallelize_fn.keywords["mesh_context"] is context
    assert context.activation_checkpointing is True
    assert context.strategy_config.activation_checkpointing_scope == ("vision",)


@pytest.mark.parametrize("dp_shard_size,cp_size", [(1, 1), (1, 8), (2, 1), (2, 4)])
def test_checkpoint_load_order_includes_cp_sharding(dp_shard_size: int, cp_size: int) -> None:
    """CP-only FSDP must shard before allocating and loading model weights."""
    from nemo_automodel._transformers.infrastructure import apply_model_infrastructure

    model = _DummyModel()
    mesh = SimpleNamespace(
        tp_size=1,
        ep_size=1,
        pp_size=1,
        cp_size=cp_size,
        dp_shard_size=dp_shard_size,
        process_group=None,
        device_mesh=None,
    )
    wrapper = SimpleNamespace(parallelize=MagicMock(), offload_policy=None)
    events = MagicMock()
    with (
        patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=dp_shard_size * cp_size),
        patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
        patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
        patch(f"{_INFRA_MODULE}._uses_te_attention", return_value=False),
        patch("nemo_automodel.components.distributed.context_parallel.utils.attach_context_parallel_hooks"),
        patch(f"{_INFRA_MODULE}._shard_ep_fsdp", return_value=model) as shard,
        patch(f"{_INFRA_MODULE}.Checkpointer") as checkpointer,
    ):
        checkpoint = checkpointer.return_value
        checkpoint.config.dequantize_base_checkpoint = False
        events.attach_mock(shard, "shard")
        events.attach_mock(checkpoint.initialize_model_weights, "initialize")
        events.attach_mock(checkpoint.load_base_model, "load")
        apply_model_infrastructure(
            model,
            is_meta_device=True,
            device=torch.device("cpu"),
            model_wrapper=wrapper,
            mesh=mesh,
            load_base_model=True,
            pretrained_model_name_or_path="test/model",
        )
    expected = (
        ["initialize", "load", "shard"] if (dp_shard_size, cp_size) == (1, 1) else ["shard", "initialize", "load"]
    )
    assert [event[0] for event in events.mock_calls] == expected


class _TinyOSFTTargetModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = torch.nn.Linear(8, 12, bias=True)
        self.lm_head = torch.nn.Linear(12, 5, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.q_proj(x))


def _apply_single_rank(
    model: torch.nn.Module,
    osft_config: "OSFTConfig",
    peft_config: "PeftConfig | None" = None,
    strategy_config: "DDPConfig | FSDP2Config | None" = None,
) -> torch.nn.Module:
    from nemo_automodel._transformers.infrastructure import apply_model_infrastructure
    from nemo_automodel.components.distributed import DDPConfig, MeshContext

    with (
        patch(f"{_INFRA_MODULE}.get_world_size_safe", return_value=1),
        patch(f"{_INFRA_MODULE}._supports_logits_to_keep", return_value=True),
        patch(f"{_INFRA_MODULE}.print_trainable_parameters"),
        patch(f"{_INFRA_MODULE}._should_load_before_shard", return_value=False),
        patch(f"{_INFRA_MODULE}._shard_ep_fsdp", side_effect=lambda model, *a, **k: model),
        patch(f"{_INFRA_MODULE}.Checkpointer") as MockCheckpointer,
    ):
        MockCheckpointer.return_value.config = MagicMock(dequantize_base_checkpoint=False)
        return apply_model_infrastructure(
            model=model,
            is_meta_device=False,
            device=torch.device("cpu"),
            load_base_model=False,
            model_wrapper=MeshContext(strategy_config=strategy_config or DDPConfig()),
            osft_config=osft_config,
            peft_config=peft_config,
        )


def test_apply_model_infrastructure_applies_osft_to_materialized_model() -> None:
    """Targets are decomposed from already-loaded weights and the HF export layout keeps dense keys only."""
    from nemo_automodel.components._peft.osft import OSFTConfig, OSFTLinear

    torch.manual_seed(0)
    model = _TinyOSFTTargetModel()
    x = torch.randn(3, 8)
    expected = model(x).detach()

    result = _apply_single_rank(model, osft_config=OSFTConfig(target_modules=["q_proj"]))

    assert isinstance(result.q_proj, OSFTLinear) and result.q_proj._osft_initialized
    assert type(result.lm_head) is torch.nn.Linear
    torch.testing.assert_close(result(x), expected, rtol=1e-5, atol=1e-5)
    keys = set(result._pre_shard_hf_state_dict_keys)
    assert {"q_proj.weight", "q_proj.bias", "lm_head.weight"} <= keys
    assert not any(".osft_" in key for key in keys)


def test_apply_model_infrastructure_keeps_osft_factors_fp32_on_one_process() -> None:
    """On one process, the final frozen-dtype cast keeps every OSFT factor in the fp32 master dtype.

    FSDP2Config's default mixed-precision policy computes in bf16, so the cast at the end of
    apply_model_infrastructure runs; without the OSFT keep_storage the factors would become bf16.
    """
    from nemo_automodel.components._peft.osft import OSFTConfig
    from nemo_automodel.components.distributed import FSDP2Config

    result = _apply_single_rank(
        _TinyOSFTTargetModel(), osft_config=OSFTConfig(target_modules=["q_proj"]), strategy_config=FSDP2Config()
    )

    assert {p.dtype for p in result.q_proj.parameters()} == {torch.float32}
    result(torch.randn(3, 8))


def test_apply_model_infrastructure_rejects_unsupported_osft_before_surgery() -> None:
    """The support check runs inside apply_model_infrastructure, before any module is swapped."""
    from nemo_automodel.components._peft.osft import OSFTConfig

    model = _TinyOSFTTargetModel()
    with pytest.raises(NotImplementedError, match="OSFT does not support peft"):
        _apply_single_rank(model, osft_config=OSFTConfig(target_modules=["q_proj"]), peft_config=MagicMock())
    assert type(model.q_proj) is torch.nn.Linear


def _mesh(tp_size: int = 1, ep_size: int = 1, dp_replicate_size: int | None = None) -> MagicMock:
    return MagicMock(tp_size=tp_size, ep_size=ep_size, dp_replicate_size=dp_replicate_size)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("peft", "peft"),
        ("fp8", "fp8"),
        ("tp", "tensor parallelism"),
        ("ep", "expert parallelism"),
        ("hsdp", "hybrid sharding"),
    ],
)
def test_osft_rejects_unsupported_combinations(case: Literal["peft", "fp8", "tp", "ep", "hsdp"], message: str) -> None:
    from nemo_automodel._transformers.infrastructure import _validate_osft_support
    from nemo_automodel.components.quantization.fp8 import FP8Config

    peft_config = MagicMock() if case == "peft" else None
    fp8_config = FP8Config(enabled=True) if case == "fp8" else None
    mesh = {"tp": _mesh(tp_size=2), "ep": _mesh(ep_size=2), "hsdp": _mesh(dp_replicate_size=2)}.get(case, _mesh())
    with pytest.raises(NotImplementedError, match=message):
        _validate_osft_support(peft_config, None, fp8_config, None, mesh, None)


def test_osft_accepts_default_mesh_and_disabled_fp8() -> None:
    from nemo_automodel._transformers.infrastructure import _validate_osft_support
    from nemo_automodel.components.distributed import MeshContext
    from nemo_automodel.components.quantization.fp8 import FP8Config

    _validate_osft_support(None, None, None, None, MeshContext(), None)
    _validate_osft_support(None, None, FP8Config(enabled=False), None, _mesh(), None)


@pytest.mark.parametrize(("config_kwargs", "expected"), [({}, True), ({"pp_p2p_per_edge": False}, False)])
def test_instantiate_pipeline_forwards_per_edge_p2p(config_kwargs, expected):
    from nemo_automodel._transformers.infrastructure import _instantiate_pipeline
    from nemo_automodel.components.distributed.pipelining.config import PipelineConfig

    pp_mesh = SimpleNamespace(size=lambda: 2, get_local_rank=lambda: 0, get_group=lambda *_, **__: None)
    mesh = SimpleNamespace(
        device_mesh={"pp": pp_mesh},
        moe_mesh=None,
        pp_size=2,
        pipeline_axis_kwargs=lambda: {"pp_axis_name": "pp"},
    )

    pipeline = _instantiate_pipeline(PipelineConfig(**config_kwargs), mesh, device=torch.device("cpu"))

    assert pipeline.pp_p2p_per_edge is expected
