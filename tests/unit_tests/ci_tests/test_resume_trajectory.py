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
import math
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import TensorDataset
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

from nemo_automodel.components.training.rng import StatefulRNG
from nemo_automodel.components.training.step_scheduler import StepScheduler
from tests.functional_tests.checkpoint_robustness import resume_trajectory
from tests.functional_tests.checkpoint_robustness.resume_trajectory import (
    _checkpoint_state_snapshot,
    _compare_training_reproducibility,
    _configure_resumed_run,
    _configure_uninterrupted_run,
    _disable_checkpoint_saves_after_restore,
    _gradient_relative_difference,
    _gradient_sketches,
    _gradient_state_digests,
    _optimizer_step_summary,
    _report_resume_comparison,
    _report_training_reproducibility,
    _resolve_resume_loss_tolerance,
    _restored_state_mismatch,
    _resume_comparison_report,
    _resume_plan_from_config,
    _ResumePlan,
    _state_digest,
    _TrainingReproducibilityRecorder,
    _trajectory_mismatch,
    _TrajectoryRecorder,
)


def _config(max_steps: int = 5) -> SimpleNamespace:
    return SimpleNamespace(
        step_scheduler=SimpleNamespace(
            max_steps=max_steps,
            num_epochs=1,
            ckpt_every_steps=max_steps,
            save_checkpoint_every_epoch=True,
        ),
        lr_scheduler=SimpleNamespace(lr_decay_steps=None),
        checkpoint=SimpleNamespace(
            checkpoint_dir="/tmp/checkpoint-robustness",
            restore_from=None,
            save_consolidated=True,
        ),
    )


_GRADIENT = torch.linspace(-1.0, 1.0, 4096)


def _model_with_gradients(*gradients: torch.Tensor | None) -> torch.nn.ParameterList:
    """Return one parameter per entry of ``gradients``, with that gradient installed.

    Args:
        gradients: Tensors of shape [elements], where elements is ``_GRADIENT.numel()``. ``None`` leaves the
            parameter without a gradient.

    Returns:
        ParameterList of tensors of shape [elements]. Each ``.grad`` aliases its input tensor.
    """
    model = torch.nn.ParameterList(torch.nn.Parameter(torch.zeros(_GRADIENT.shape)) for _ in gradients)
    for parameter, gradient in zip(model, gradients):
        parameter.grad = gradient
    return model


def _trajectory(
    *,
    first_loss: float,
    second_loss: float,
    first_batch: str = "batch-5",
    first_gradient: torch.Tensor | None = _GRADIENT,
) -> dict:
    """Build a two-step trajectory whose first step carries the update diagnostics of one parameter.

    Args:
        first_loss: Loss of the first resumed step.
        second_loss: Loss of the step after the first update.
        first_batch: Batch digest of the first resumed step.
        first_gradient: Tensor of shape [elements], where elements is ``_GRADIENT.numel()``, holding the
            parameter's gradient at the first resumed step. ``None`` records a parameter without one.

    Returns:
        Trajectory in the layout ``_TrajectoryRecorder`` persists.
    """
    model = _model_with_gradients(first_gradient)
    return {
        "boundary_step": 5,
        "continuation_steps": 2,
        "boundary_state": {},
        "steps": {
            "5": {
                "batch_digest": first_batch,
                "loss": first_loss,
                "lr": 1e-4,
                "diagnostics": {
                    "pre_update_model_digests": {"model_part_0.parameter.weight": "model"},
                    "pre_update_optimizer_digests": {"optimizer_0.model_part_0.parameter.weight.step": "optimizer"},
                    "gradient_digests": _gradient_state_digests(model),
                    "gradient_sketches": _gradient_sketches(model),
                    "post_step_model_digests": {"model_part_0.parameter.weight": "updated model"},
                    "post_step_optimizer_digests": {"optimizer_0.model_part_0.parameter.weight.step": "updated"},
                },
            },
            "6": {"batch_digest": "batch-6", "loss": second_loss, "lr": 5e-5},
        },
    }


def _training_run(
    *,
    fingerprint: dict[str, str] | None = None,
    first_batch: str = "batch-0",
    first_loss: float = 1.0,
    second_loss: float = 0.9,
) -> dict:
    return {
        "fingerprint_components": fingerprint or {"model": "same", "dataset": "same"},
        "steps": {
            "0": {"batch_digest": first_batch, "loss": first_loss, "lr": 1e-4},
            "1": {"batch_digest": "batch-1", "loss": second_loss, "lr": 5e-5},
        },
    }


def test_shared_resume_plan_extends_phase_one_from_the_checkpoint_boundary(tmp_path):
    cfg = _config()
    cfg.checkpoint.checkpoint_dir = str(tmp_path)
    plan = _resume_plan_from_config(cfg, continuation_steps=3)

    _configure_uninterrupted_run(cfg, plan)

    assert plan.boundary_step == 5
    assert plan.comparison_steps == (5, 6, 7)
    assert cfg.step_scheduler.max_steps == 8
    assert cfg.step_scheduler.num_epochs == 8
    assert cfg.step_scheduler.ckpt_every_steps == 5
    assert cfg.step_scheduler.save_checkpoint_every_epoch is False
    assert cfg.lr_scheduler.lr_decay_steps == 5
    assert cfg.checkpoint.save_consolidated == "final"

    checkpoint_path = tmp_path / "epoch_0_step_4"
    _configure_resumed_run(cfg, plan, checkpoint_path)
    assert cfg.checkpoint.restore_from == str(checkpoint_path)
    assert cfg.checkpoint.checkpoint_dir == str(plan.resume_checkpoint_dir)
    assert cfg.checkpoint.save_consolidated is False
    assert cfg.step_scheduler.num_epochs == 8
    assert cfg.step_scheduler.save_checkpoint_every_epoch is False


def test_resume_continuation_disables_checkpoint_writes_after_restore():
    trainer = SimpleNamespace(checkpointer=SimpleNamespace(config=SimpleNamespace(enabled=True)))

    _disable_checkpoint_saves_after_restore(trainer)

    assert trainer.checkpointer.config.enabled is False


def test_resume_state_check_detects_omitted_rng_state():
    reference = {
        "step_scheduler": {"step": 5, "epoch": 0},
        "optimizer_steps": [{"5.0": 2}],
        "optimizer_groups": [[{"lr": 1e-4, "weight_decay": 0.01}]],
        "optimizer_group_digest": "optimizer-groups",
        "lr_scheduler_digest": "lr",
        "rng_digest": "rng",
    }
    restored = {key: value for key, value in reference.items() if key != "rng_digest"}

    mismatch = _restored_state_mismatch(reference, restored)

    assert mismatch == "restored snapshot omitted required RNG state (rng_digest)"


def test_optimizer_step_summary_treats_missing_adam_state_as_effective_zero():
    class PartiallyUsedModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.used = torch.nn.Linear(2, 1, bias=False)
            self.unused = torch.nn.Linear(2, 1, bias=False)

    model = PartiallyUsedModel()
    optimizer = torch.optim.AdamW(model.parameters())
    model.used(torch.ones(1, 2)).sum().backward()
    optimizer.step()

    before_materialization = _optimizer_step_summary(optimizer)
    optimizer.state[model.unused.weight] = {
        "step": torch.tensor(0.0),
        "exp_avg": torch.zeros_like(model.unused.weight),
        "exp_avg_sq": torch.zeros_like(model.unused.weight),
    }

    assert before_materialization == [{"0.0": 1, "1.0": 1}]
    assert _optimizer_step_summary(optimizer) == before_materialization


@pytest.mark.parametrize(
    ("profile", "expected"),
    [
        ("strict", (1e-6, 0.0, 1e-6, 0.0)),
        ("standard", (1e-5, 2e-3, 5e-3, 2e-3)),
        ("relaxed", (1e-4, 7.5e-3, 1e-2, 7.5e-3)),
    ],
)
def test_resume_loss_tolerance_profiles(profile, expected):
    tolerance = _resolve_resume_loss_tolerance(profile)

    assert tolerance.profile == profile
    assert (
        tolerance.first_step_atol,
        tolerance.first_step_rtol,
        tolerance.later_step_atol,
        tolerance.later_step_rtol,
    ) == expected


def test_resume_loss_tolerance_numeric_overrides_take_precedence():
    tolerance = _resolve_resume_loss_tolerance(
        "relaxed",
        first_step_override="2e-4",
        later_step_override=3e-2,
    )

    assert tolerance.profile == "relaxed"
    assert tolerance.first_step_atol == 2e-4
    assert tolerance.first_step_rtol == 0.0
    assert tolerance.later_step_atol == 3e-2
    assert tolerance.later_step_rtol == 0.0


def test_resume_loss_tolerance_rejects_unknown_profile():
    with pytest.raises(ValueError, match="unknown resume tolerance profile 'model_specific'"):
        _resolve_resume_loss_tolerance("model_specific")


@pytest.mark.parametrize("override", [-1e-4, float("nan"), float("inf")])
def test_resume_loss_tolerance_rejects_invalid_numeric_override(override):
    with pytest.raises(ValueError, match="must be finite and non-negative"):
        _resolve_resume_loss_tolerance("standard", first_step_override=override)


def test_stateful_sampler_restore_uses_next_batch_instead_of_raw_state_digest():
    dataset = TensorDataset(torch.arange(8))

    def make_dataloader() -> StatefulDataLoader:
        sampler = StatefulDistributedSampler(
            dataset,
            seed=42,
            drop_last=True,
            num_replicas=1,
            rank=0,
            shuffle=True,
        )
        return StatefulDataLoader(dataset, batch_size=2, sampler=sampler, num_workers=0)

    uninterrupted = make_dataloader()
    uninterrupted_iterator = iter(uninterrupted)
    next(uninterrupted_iterator)
    checkpoint_state = uninterrupted.state_dict()
    checkpoint_digest = _state_digest(checkpoint_state)

    resumed = make_dataloader()
    resumed.load_state_dict(checkpoint_state)

    assert _state_digest(resumed.state_dict()) != checkpoint_digest
    expected_batch = next(uninterrupted_iterator)
    resumed_batch = next(iter(resumed))
    assert torch.equal(resumed_batch[0], expected_batch[0])


@pytest.mark.parametrize("rows, global_batch_size", [(6, 2), pytest.param(18, 4, marks=pytest.mark.cpu_only)])
def test_shared_trajectory_harness_runs_checkpoint_and_resume_locally(
    tmp_path, rows: int, global_batch_size: int
) -> None:
    # Step five is either mid-epoch or the last partial accumulation window.
    plan = _ResumePlan(checkpoint_dir=tmp_path, boundary_step=5, continuation_steps=3)
    checkpoints: dict[int, dict[str, object]] = {}

    def make_trainer() -> SimpleNamespace:
        dataset = TensorDataset(torch.arange(rows, dtype=torch.float32))
        sampler = StatefulDistributedSampler(
            dataset,
            seed=42,
            drop_last=True,
            num_replicas=1,
            rank=0,
            shuffle=True,
        )
        dataloader = StatefulDataLoader(dataset, batch_size=2, sampler=sampler, num_workers=0)
        model = torch.nn.Linear(1, 1, bias=False)
        parameter = model.weight
        with torch.no_grad():
            parameter.fill_(1.0)
        optimizer = torch.optim.Adam([parameter], lr=1e-3)
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        trainer = SimpleNamespace(
            dataloader=dataloader,
            model_parts=[model],
            parameter=parameter,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            rng=StatefulRNG(seed=123),
            step_scheduler=StepScheduler(
                global_batch_size=global_batch_size,
                local_batch_size=2,
                dp_size=1,
                dataloader=dataloader,
                ckpt_every_steps=plan.boundary_step,
                save_checkpoint_every_epoch=False,
                max_steps=plan.final_max_steps,
                preemption_signal=None,
            ),
        )

        def train_step(batches: list[tuple[torch.Tensor]]) -> SimpleNamespace:
            """Run one deterministic optimizer step over scalar sample tensors.

            Args:
                batches: List of microbatches, each containing a tensor of shape [batch].

            Returns:
                Namespace containing scalar loss and learning-rate metrics.
            """
            optimizer.zero_grad()
            target = batches[0][0].mean()
            loss = (parameter - target).square()
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            return SimpleNamespace(metrics={"loss": float(loss.detach()), "lr": optimizer.param_groups[0]["lr"]})

        def save_checkpoint(
            epoch: int,
            step: int,
            train_loss: float,
            val_loss: dict[str, float] | None = None,
            best_metric_key: str = "default",
        ) -> None:
            del epoch, train_loss, val_loss, best_metric_key
            checkpoints[int(step)] = {
                "model": parameter.detach().clone(),
                "optimizer": deepcopy(optimizer.state_dict()),
                "lr_scheduler": deepcopy(lr_scheduler.state_dict()),
                "rng": deepcopy(trainer.rng.state_dict()),
                "dataloader": deepcopy(dataloader.state_dict()),
                "step_scheduler": deepcopy(trainer.step_scheduler.state_dict()),
            }

        trainer._run_train_optim_step = train_step
        trainer.save_checkpoint = save_checkpoint
        return trainer

    def run(trainer: SimpleNamespace) -> None:
        for epoch in trainer.step_scheduler.epochs:
            trainer.step_scheduler.set_epoch(epoch)
            for batches in trainer.step_scheduler:
                log_data = trainer._run_train_optim_step(batches)
                if trainer.step_scheduler.is_ckpt_step:
                    trainer.save_checkpoint(
                        epoch,
                        trainer.step_scheduler.step,
                        log_data.metrics["loss"],
                    )

    uninterrupted = make_trainer()
    reference_recorder = _TrajectoryRecorder(plan, capture_boundary_state=True)
    reference_recorder.attach(uninterrupted)
    run(uninterrupted)
    reference = reference_recorder.to_dict()

    resumed = make_trainer()
    checkpoint = checkpoints[plan.boundary_step - 1]
    with torch.no_grad():
        resumed.parameter.copy_(checkpoint["model"])
    resumed.optimizer.load_state_dict(checkpoint["optimizer"])
    resumed.lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
    resumed.rng.load_state_dict(checkpoint["rng"])
    resumed.dataloader.load_state_dict(checkpoint["dataloader"])
    resumed.step_scheduler.load_state_dict(checkpoint["step_scheduler"])

    restored_state = _checkpoint_state_snapshot(resumed, state_is_being_saved=False)
    assert _restored_state_mismatch(reference["boundary_state"], restored_state) is None

    resumed_recorder = _TrajectoryRecorder(plan, capture_boundary_state=False)
    resumed_recorder.attach(resumed)
    run(resumed)
    resumed_trajectory = resumed_recorder.to_dict()
    exact_tolerance = _resolve_resume_loss_tolerance(
        "strict",
        first_step_override=0.0,
        later_step_override=0.0,
    )
    assert (
        _trajectory_mismatch(
            reference,
            resumed_trajectory,
            tolerance=exact_tolerance,
        )
        is None
    )
    comparison = _report_resume_comparison(
        plan,
        reference,
        resumed_trajectory,
        exact_tolerance,
    )
    assert comparison["status"] == "passed"
    assert comparison["first_update"]["gradients_match"]
    assert comparison["first_update"]["gradient_relative_difference"] == 0.0
    assert comparison["steps"][0]["absolute_difference"] == 0.0
    assert all(diagnostic["matches"] for diagnostic in comparison["first_step_diagnostics"].values())
    assert (plan.artifact_dir / "resumed_trajectory_rank_0.json").exists()
    assert (plan.artifact_dir / "resume_comparison.json").exists()

    changed_trajectory = deepcopy(resumed_trajectory)
    first_step = str(plan.comparison_steps[0])
    model_digests = changed_trajectory["steps"][first_step]["diagnostics"]["pre_update_model_digests"]
    changed_model_key = next(key for key in model_digests if ".parameter." in key)
    model_digests[changed_model_key] = "changed"
    mismatch = _trajectory_mismatch(
        reference,
        changed_trajectory,
        tolerance=exact_tolerance,
    )
    assert "pre-update model parameters" in mismatch
    assert changed_model_key in mismatch

    changed_trajectory = deepcopy(resumed_trajectory)
    optimizer_digests = changed_trajectory["steps"][first_step]["diagnostics"]["pre_update_optimizer_digests"]
    changed_optimizer_key = next(iter(optimizer_digests))
    optimizer_digests[changed_optimizer_key] = "changed"
    mismatch = _trajectory_mismatch(
        reference,
        changed_trajectory,
        tolerance=exact_tolerance,
    )
    assert "pre-update optimizer tensor state" in mismatch
    assert changed_optimizer_key in mismatch


def test_shared_trajectory_detects_shifted_dataloader_position():
    reference = _trajectory(first_loss=1.0, second_loss=0.9)
    resumed = _trajectory(first_loss=1.0, second_loss=0.9, first_batch="batch-6")

    mismatch = _trajectory_mismatch(
        reference,
        resumed,
        tolerance=_resolve_resume_loss_tolerance("standard"),
    )

    assert mismatch == "resumed batch identity differs at step 5; stateful dataloader position was not restored"


def test_shared_trajectory_uses_stricter_first_loss_threshold():
    reference = _trajectory(first_loss=1.0, second_loss=0.9)
    resumed = _trajectory(first_loss=1.0 + 5e-7, second_loss=0.904)
    tolerance = _resolve_resume_loss_tolerance(
        "standard",
        first_step_override=1e-6,
        later_step_override=5e-3,
    )

    assert (
        _trajectory_mismatch(
            reference,
            resumed,
            tolerance=tolerance,
        )
        is None
    )

    resumed["steps"]["5"]["loss"] = 1.0 + 2e-6
    mismatch = _trajectory_mismatch(
        reference,
        resumed,
        tolerance=tolerance,
    )
    assert "allowed_diff=1.000000e-06" in mismatch
    assert "rtol=0.000000e+00" in mismatch


def test_scale_aware_profiles_classify_observed_49b_loss_drift():
    full_model_reference = _trajectory(first_loss=0.165309, second_loss=0.9)
    full_model_resumed = _trajectory(first_loss=0.165890, second_loss=0.9)

    standard_mismatch = _trajectory_mismatch(
        full_model_reference,
        full_model_resumed,
        tolerance=_resolve_resume_loss_tolerance("standard"),
    )
    assert "shared-trajectory loss mismatch at step 5" in standard_mismatch
    assert (
        _trajectory_mismatch(
            full_model_reference,
            full_model_resumed,
            tolerance=_resolve_resume_loss_tolerance("relaxed"),
        )
        is None
    )

    peft_reference = _trajectory(first_loss=1.0, second_loss=3.608548)
    peft_resumed = _trajectory(first_loss=1.0, second_loss=3.603262)
    assert (
        _trajectory_mismatch(
            peft_reference,
            peft_resumed,
            tolerance=_resolve_resume_loss_tolerance("standard"),
        )
        is None
    )


# Losses of a nightly run in which every restored-state gate and the first resumed loss matched bitwise, while
# the first resumed gradients differed in their last bits and the next loss left the standard envelope.
_NIGHTLY_FIRST_LOSS = 0.068359375
_NIGHTLY_UNINTERRUPTED_LATER_LOSS = 0.196289062
_NIGHTLY_RESUMED_LATER_LOSS = 0.210937500


def _kernel_noise(scale: float) -> torch.Tensor:
    return scale * torch.randn(_GRADIENT.shape, generator=torch.Generator().manual_seed(7))


def test_later_loss_drift_after_kernel_noise_in_the_first_gradients_is_not_a_resume_failure():
    reference = _trajectory(first_loss=_NIGHTLY_FIRST_LOSS, second_loss=_NIGHTLY_UNINTERRUPTED_LATER_LOSS)
    resumed = _trajectory(
        first_loss=_NIGHTLY_FIRST_LOSS,
        second_loss=_NIGHTLY_RESUMED_LATER_LOSS,
        first_gradient=_GRADIENT + _kernel_noise(1e-4),
    )
    tolerance = _resolve_resume_loss_tolerance("standard")

    assert _trajectory_mismatch(reference, resumed, tolerance=tolerance) is None

    resumed["steps"]["5"]["loss"] = _NIGHTLY_FIRST_LOSS + 1e-3
    assert "loss mismatch at step 5" in _trajectory_mismatch(reference, resumed, tolerance=tolerance)


@pytest.mark.parametrize(
    "first_gradient",
    [_GRADIENT, 0.5 * _GRADIENT, _GRADIENT + _kernel_noise(0.1), torch.zeros_like(_GRADIENT), None],
    ids=["bitwise_equal", "halved", "ten_percent_off", "zeroed", "missing"],
)
def test_later_losses_stay_gated_unless_the_first_gradients_differ_only_by_kernel_noise(first_gradient):
    """Keep the later-step envelope for every first gradient that kernel noise does not explain.

    Args:
        first_gradient: Tensor of shape [elements], where elements is ``_GRADIENT.numel()``, recorded by the
            resumed run, or ``None`` when its parameter received no gradient.
    """
    reference = _trajectory(first_loss=_NIGHTLY_FIRST_LOSS, second_loss=_NIGHTLY_UNINTERRUPTED_LATER_LOSS)
    resumed = _trajectory(
        first_loss=_NIGHTLY_FIRST_LOSS,
        second_loss=_NIGHTLY_RESUMED_LATER_LOSS,
        first_gradient=first_gradient,
    )

    mismatch = _trajectory_mismatch(reference, resumed, tolerance=_resolve_resume_loss_tolerance("standard"))

    assert "shared-trajectory loss mismatch at step 6" in mismatch


@pytest.mark.parametrize(
    ("digests", "label"),
    [
        ("post_step_model_digests", "post-update model parameters"),
        ("post_step_optimizer_digests", "post-update optimizer tensor state"),
    ],
)
def test_bitwise_equal_gradients_require_a_bitwise_equal_update(digests, label):
    reference = _trajectory(first_loss=1.0, second_loss=0.9)
    resumed = _trajectory(first_loss=1.0, second_loss=0.9)
    changed_key = next(iter(resumed["steps"]["5"]["diagnostics"][digests]))
    resumed["steps"]["5"]["diagnostics"][digests][changed_key] = "changed"

    mismatch = _trajectory_mismatch(reference, resumed, tolerance=_resolve_resume_loss_tolerance("standard"))

    assert "step 5 update differs although its gradients matched bitwise" in mismatch
    assert label in mismatch
    assert changed_key in mismatch

    # After a gradient difference the two updates are expected to differ.
    resumed = _trajectory(first_loss=1.0, second_loss=0.9, first_gradient=_GRADIENT + _kernel_noise(1e-4))
    resumed["steps"]["5"]["diagnostics"][digests][changed_key] = "changed"
    assert _trajectory_mismatch(reference, resumed, tolerance=_resolve_resume_loss_tolerance("standard")) is None


def test_deterministic_kernels_reject_any_gradient_difference():
    reference = _trajectory(first_loss=1.0, second_loss=0.9)
    resumed = _trajectory(first_loss=1.0, second_loss=0.9, first_gradient=_GRADIENT + _kernel_noise(1e-4))
    tolerance = _resolve_resume_loss_tolerance("standard")

    assert _trajectory_mismatch(reference, resumed, tolerance=tolerance) is None
    mismatch = _trajectory_mismatch(reference, resumed, tolerance=tolerance, require_bitwise_gradients=True)
    assert "gradients differ at step 5" in mismatch
    assert "deterministic kernels were requested" in mismatch


@pytest.mark.parametrize("relative_difference", [1e-7, 1e-4, 1e-2, 0.5])
def test_gradient_sketches_measure_the_difference_between_two_runs(monkeypatch, relative_difference):
    # Sixteen tensors of 4096 elements, each sketched over five chunks.
    monkeypatch.setattr(resume_trajectory, "_GRADIENT_SKETCH_CHUNK", 1000)
    generator = torch.Generator().manual_seed(0)
    reference = [torch.randn(_GRADIENT.shape, generator=generator) for _ in range(16)]
    difference = [relative_difference * torch.randn(_GRADIENT.shape, generator=generator) for _ in range(16)]
    resumed = [gradient + delta for gradient, delta in zip(reference, difference)]
    norms = [torch.cat(tensors).double().norm() for tensors in (difference, reference, resumed)]
    exact = norms[0] / max(norms[1], norms[2])

    estimate = _gradient_relative_difference(
        _gradient_sketches(_model_with_gradients(*reference)),
        _gradient_sketches(_model_with_gradients(*resumed)),
    )

    assert estimate == pytest.approx(float(exact), rel=0.3)


def test_gradient_sketches_tell_a_missing_gradient_from_a_zero_gradient():
    missing = _gradient_sketches(_model_with_gradients(None, _GRADIENT))
    zeroed = _gradient_sketches(_model_with_gradients(torch.zeros_like(_GRADIENT), _GRADIENT))
    present = _gradient_sketches(_model_with_gradients(_GRADIENT, _GRADIENT))

    assert _gradient_relative_difference(missing, zeroed) == math.inf
    assert _gradient_relative_difference(missing, present) == math.inf
    assert _gradient_relative_difference(missing, missing) == 0.0
    assert _gradient_relative_difference(zeroed, present) == pytest.approx(2**-0.5, rel=0.3)


@pytest.mark.parametrize("missing_in", ["reference", "resumed"])
def test_later_losses_stay_gated_when_one_run_has_no_gradient_where_the_other_has_zeros(missing_in):
    # AdamW skips a parameter without a gradient, but decays the weights and moments of one whose gradient is zero.
    gradients = {"reference": torch.zeros_like(_GRADIENT), "resumed": torch.zeros_like(_GRADIENT), missing_in: None}
    reference = _trajectory(
        first_loss=_NIGHTLY_FIRST_LOSS,
        second_loss=_NIGHTLY_UNINTERRUPTED_LATER_LOSS,
        first_gradient=gradients["reference"],
    )
    resumed = _trajectory(
        first_loss=_NIGHTLY_FIRST_LOSS,
        second_loss=_NIGHTLY_RESUMED_LATER_LOSS,
        first_gradient=gradients["resumed"],
    )
    tolerance = _resolve_resume_loss_tolerance("standard")

    assert "shared-trajectory loss mismatch at step 6" in _trajectory_mismatch(reference, resumed, tolerance=tolerance)
    mismatch = _trajectory_mismatch(reference, resumed, tolerance=tolerance, require_bitwise_gradients=True)
    assert "gradients differ at step 5" in mismatch


@pytest.mark.parametrize("non_finite_in", ["reference", "resumed", "both"])
@pytest.mark.parametrize("loss", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_later_loss_fails_after_kernel_noise_in_the_first_gradients(loss, non_finite_in):
    reference = _trajectory(
        first_loss=_NIGHTLY_FIRST_LOSS,
        second_loss=_NIGHTLY_UNINTERRUPTED_LATER_LOSS if non_finite_in == "resumed" else loss,
    )
    resumed = _trajectory(
        first_loss=_NIGHTLY_FIRST_LOSS,
        second_loss=_NIGHTLY_RESUMED_LATER_LOSS if non_finite_in == "reference" else loss,
        first_gradient=_GRADIENT + _kernel_noise(1e-4),
    )
    tolerance = _resolve_resume_loss_tolerance("standard")

    assert "shared-trajectory loss mismatch at step 6" in _trajectory_mismatch(reference, resumed, tolerance=tolerance)
    assert _resume_comparison_report(reference, resumed, tolerance)["status"] == "failed"


def test_training_reproducibility_requires_matching_configuration_fingerprint():
    normal = _training_run()
    checkpoint = _training_run(fingerprint={"model": "same", "dataset": "different"})

    report = _compare_training_reproducibility(normal, checkpoint, loss_threshold=5e-3)

    assert report == {
        "status": "not_comparable",
        "reason": "configuration fingerprint mismatch",
        "mismatched_components": ["dataset"],
    }


def test_training_reproducibility_reports_nonblocking_loss_envelope():
    normal = _training_run()
    checkpoint = _training_run(first_loss=1.001, second_loss=0.91)

    report = _compare_training_reproducibility(normal, checkpoint, loss_threshold=5e-3)

    assert report["status"] == "outside_tolerance"
    assert report["overlapping_steps"] == [0, 1]
    assert report["max_difference_step"] == 1
    assert abs(report["max_loss_difference"] - 1e-2) < 1e-12


def test_training_reproducibility_persists_prominent_nonblocking_alert(tmp_path, capsys):
    (tmp_path / "normal_rank_0.json").write_text(json.dumps(_training_run()))
    checkpoint_recorder = SimpleNamespace(to_dict=lambda: _training_run(second_loss=0.96))

    _report_training_reproducibility(tmp_path, checkpoint_recorder, loss_threshold=5e-2)

    output = capsys.readouterr().out
    assert "[Training reproducibility][non-blocking][ALERT]" in output
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["blocking"] is False
    assert report["status"] == "alert"
    assert report["reports"][0]["status"] == "outside_tolerance"


def test_training_reproducibility_detects_independent_batch_order_divergence():
    normal = _training_run()
    checkpoint = _training_run(first_batch="different-batch")

    report = _compare_training_reproducibility(normal, checkpoint, loss_threshold=5e-3)

    assert report["status"] == "diverged"
    assert report["reason"] == "batch identity mismatch"
    assert report["step"] == 0


def test_training_reproducibility_recorder_captures_runtime_batch_and_metrics():
    step_scheduler = StepScheduler(
        global_batch_size=2,
        local_batch_size=1,
        dp_size=1,
        dataloader=[0, 1],
        max_steps=2,
        preemption_signal=None,
    )
    assert not hasattr(step_scheduler, "global_batch_size")
    assert not hasattr(step_scheduler, "local_batch_size")
    trainer = SimpleNamespace(
        cfg=SimpleNamespace(
            to_dict=lambda: {
                "model": {"name": "tiny"},
                "rng": {"seed": 123},
                "dataset": {"name": "samples"},
                "dataloader": {"shuffle": True},
                "distributed": {"tp_size": 1},
                "optimizer": {"lr": 1e-4},
                "lr_scheduler": {"lr_decay_steps": 2},
                "loss_fn": {"name": "loss"},
                "step_scheduler": {"global_batch_size": 2, "local_batch_size": 1},
            }
        ),
        step_scheduler=step_scheduler,
        lr_scheduler=SimpleNamespace(state_dict=lambda: {"last_epoch": 0}),
    )
    trainer._run_train_optim_step = lambda batches: SimpleNamespace(metrics={"loss": 0.75, "lr": 1e-4})
    recorder = _TrainingReproducibilityRecorder(trainer)
    recorder.attach()

    trainer._run_train_optim_step([{"input_ids": [1, 2, 3]}])

    payload = recorder.to_dict()
    assert set(payload["fingerprint_components"]) == {
        "model_and_initialization",
        "seed",
        "dataset_and_ordering",
        "batch_and_topology",
        "optimizer",
        "lr_scheduler",
        "loss_and_backend",
    }
    assert payload["steps"]["0"]["loss"] == 0.75
    assert payload["steps"]["0"]["lr"] == 1e-4
    assert len(payload["steps"]["0"]["batch_digest"]) == 64
