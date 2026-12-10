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

"""Check recipe logits consumers with the in-place CUDA cross-entropy kernels."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from nemo_automodel.components.loss.kd_loss import KDLoss
from nemo_automodel.components.loss.te_parallel_ce import HAVE_TE_PARALLEL_CE, TEParallelCrossEntropy
from nemo_automodel.recipes.llm.kd import KnowledgeDistillationRecipeForNextTokenPrediction
from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction
from nemo_automodel.recipes.vlm.kd import KnowledgeDistillationRecipeForVLM

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not HAVE_TE_PARALLEL_CE, reason="requires CUDA/Triton")


class _AgreeingDraft(torch.nn.Module):
    def forward(self, input_ids):
        logits = F.one_hot(input_ids, num_classes=4).float()
        return SimpleNamespace(logits=logits, mtp_per_depth_logits=[logits.clone()])


@torch.no_grad()
def test_mtp_eval_scores_original_logits_before_te_ce():
    recipe = TrainFinetuneRecipeForNextTokenPrediction.__new__(TrainFinetuneRecipeForNextTokenPrediction)
    recipe.dist_env = SimpleNamespace(device=torch.device("cuda"))
    recipe.model_parts = [_AgreeingDraft().eval()]
    recipe.device_mesh = None
    recipe.pp_enabled = False
    recipe.te_quantization = None
    recipe.tokenizer = None
    recipe.loss_fn = TEParallelCrossEntropy()
    recipe._mtp_accept_metrics = []

    # Both heads predict 2. After CE overwrites the verifier, its argmax becomes 0.
    ids = torch.full((2, 4), 2, device="cuda", dtype=torch.long)
    expected_loss = F.cross_entropy(F.one_hot(ids, num_classes=4).float().flatten(0, 1), ids.flatten())
    losses = []
    recipe._forward_backward_step(
        0,
        {"input_ids": ids, "labels": ids},
        loss_buffer=losses,
        num_label_tokens=ids.numel(),
        num_batches=1,
        is_train=False,
    )

    (metrics,) = recipe._mtp_accept_metrics
    torch.testing.assert_close(metrics.valid, ids.new_tensor([6]))
    torch.testing.assert_close(metrics.prefix_hits, metrics.valid)
    torch.testing.assert_close(losses[0], expected_loss)


@pytest.mark.parametrize("shifted", [False, True], ids=["reuse", "flatten-copy"])
def test_te_ce_detects_overwrite_of_saved_logits(shifted):
    original = torch.randn(2, 4, 8, device="cuda", requires_grad=True)
    logits = original[:, :-1] if shifted else original
    saved_branch = logits.square().sum()
    labels = torch.zeros(logits.shape[:-1], dtype=torch.long, device="cuda")
    ref = logits.detach().clone().requires_grad_()
    expected = F.cross_entropy(ref.flatten(0, 1), labels.flatten())
    loss = TEParallelCrossEntropy(reduction="mean")(logits, labels)
    (grad,) = torch.autograd.grad(loss, logits)
    (expected_grad,) = torch.autograd.grad(expected, ref)
    torch.testing.assert_close(grad, expected_grad)

    if shifted:
        (aux_grad,) = torch.autograd.grad(saved_branch, logits)
        torch.testing.assert_close(aux_grad, 2 * ref)
    else:
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            saved_branch.backward()


def test_te_ce_retained_backward_detects_rescaled_gradient():
    logits = torch.randn(2, 4, 8, device="cuda", requires_grad=True)
    labels = torch.zeros_like(logits[..., 0], dtype=torch.long)
    loss = TEParallelCrossEntropy(reduction="mean")(logits, labels)
    (loss * 0.5).backward(retain_graph=True)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


class _TokenHead(torch.nn.Embedding):
    def forward(self, input_ids):
        return super().forward(input_ids)


@pytest.mark.parametrize("path", ["llm", "llm_pipeline_loss", "vlm"])
def test_mixed_kd_and_te_ce_matches_original_student_logits(path):
    torch.manual_seed(17)
    student = _TokenHead(5, 8, device="cuda")
    teacher = _TokenHead(5, 8, device="cuda")
    ids = torch.tensor([[0, 1, 2], [1, 3, 4]], device="cuda")
    labels = torch.tensor([[2, 4, -100], [0, 2, 3]], device="cuda")
    valid = labels != -100
    kd_ratio = 0.4

    # The pipeline loss returns a sum. The ordinary step normalizes by valid tokens.
    divisor = 1 if path == "llm_pipeline_loss" else 5
    ref_weight = student.weight.detach().clone().requires_grad_()
    ref_logits = F.embedding(ids, ref_weight)[valid]
    target_probs = teacher(ids).detach()[valid].softmax(-1)
    ref_kd = F.kl_div(ref_logits.log_softmax(-1), target_probs, reduction="sum") / divisor
    ref_ce = F.cross_entropy(ref_logits, labels[valid], reduction="sum") / divisor
    expected = kd_ratio * ref_kd + (1 - kd_ratio) * ref_ce
    expected.backward()

    recipe_cls = (
        KnowledgeDistillationRecipeForVLM if path == "vlm" else KnowledgeDistillationRecipeForNextTokenPrediction
    )
    recipe = recipe_cls.__new__(recipe_cls)
    recipe.model_parts = [student]
    recipe.teacher_model = teacher
    recipe.kd_ratio = kd_ratio
    recipe.loss_fn = TEParallelCrossEntropy()
    recipe.kd_loss_fn = KDLoss()
    recipe._kd_loss_buffer = []
    recipe._ce_loss_buffer = []
    if path == "llm_pipeline_loss":
        recipe._current_teacher_logits = [teacher(ids).detach()]
        loss = recipe._make_pp_kd_loss_wrapper()(student(ids), labels)
        loss.backward()
    else:
        recipe.pp_enabled = False
        recipe.dist_env = SimpleNamespace(device=ids.device)
        recipe.device_mesh = None
        recipe.distributed_config = None
        recipe.te_quantization = None
        recipe._offload_teacher_model = False
        batch = {"input_ids": ids, "labels": labels}
        if path == "vlm":
            losses = []
            recipe._forward_backward_step(0, batch, loss_buffer=losses, num_batches=1, num_label_tokens=divisor)
            (loss,) = losses
        else:
            loss, _, _ = recipe._forward_backward_step(0, batch, num_batches=1, num_label_tokens=divisor)

    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(student.weight.grad, ref_weight.grad)


def test_eagle3_lk_reuses_logits_and_matches_pytorch_backward():
    from tests.unit_tests.speculative.test_eagle3 import _build_tiny_draft_model, _lk_trainer

    trainer = _lk_trainer(_build_tiny_draft_model(), "lambda")
    torch.manual_seed(31)
    ref = torch.randn(1, 3, trainer.draft_model.config.draft_vocab_size, requires_grad=True)
    targets = torch.randn_like(ref).softmax(-1)
    mask = torch.tensor([[[True], [True], [False]]])
    logits = ref.detach().cuda().requires_grad_()

    expected = trainer._lk_step_loss(ref, targets, mask)
    loss = trainer._lk_step_loss(logits, targets.cuda(), mask.cuda())
    expected.backward()
    loss.backward()

    torch.testing.assert_close(loss.cpu(), expected)
    torch.testing.assert_close(logits.grad.cpu(), ref.grad)
    # Reuse replaces the masked row with its zero CE gradient.
    torch.testing.assert_close(logits[0, 2], torch.zeros_like(logits[0, 2]))
