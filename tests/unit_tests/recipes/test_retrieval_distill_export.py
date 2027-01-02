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
"""The exported student of the embedding-distillation recipe must reload as it was trained."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoModel, LlamaConfig, LlamaModel

from nemo_automodel._transformers.retrieval import BiEncoderModel, RetrieverStudentWithProjection
from nemo_automodel.recipes.retrieval.distill_bi_encoder import EmbeddingDistillRecipe
from nemo_automodel.recipes.retrieval.train_bi_encoder import TrainBiEncoderRecipe


@pytest.mark.parametrize("model_id", [None, "org/student"], ids=["local-dir", "hub-id"])
def test_exported_student_reloads_with_the_trained_embeddings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_id: str | None
) -> None:
    """AutoModel must rebuild the bidirectional student from ``step_<S>/student``.

    Compares mean-pooled embeddings of shape [batch, hidden] of the exported and the trained student.
    """
    source = tmp_path / "source"
    config = LlamaConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, vocab_size=32
    )
    LlamaModel(config).save_pretrained(source)
    student = BiEncoderModel.build(str(source), pooling="avg", l2_normalize=False, attn_implementation="eager")
    # The constructor puts the projection on the current GPU when there is one.
    model = RetrieverStudentWithProjection(student.float(), teacher_hidden_size=8).cpu().eval()

    def save_weights(self: TrainBiEncoderRecipe, epoch: int, step: int, *args: object, **kwargs: object) -> None:
        consolidated = tmp_path / "ckpt" / f"epoch_{epoch}_step_{step}" / "model" / "consolidated"
        consolidated.mkdir(parents=True)
        save_file(model.state_dict(), consolidated / "model.safetensors")

    monkeypatch.setattr(TrainBiEncoderRecipe, "save_checkpoint", save_weights)
    recipe = EmbeddingDistillRecipe.__new__(EmbeddingDistillRecipe)
    recipe.cfg = {"model.pretrained_model_name_or_path": model_id or str(source)}
    recipe.model_parts = [model]
    recipe.dist_env = SimpleNamespace(is_main=True)
    recipe.checkpointer = SimpleNamespace(config=SimpleNamespace(enabled=True, checkpoint_dir=str(tmp_path / "ckpt")))

    recipe.save_checkpoint(epoch=0, step=3, train_loss=1.0)

    reloaded = AutoModel.from_pretrained(
        tmp_path / "ckpt" / "step_3" / "student", dtype=torch.float32, attn_implementation="eager"
    )
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 0]]),
        "attention_mask": torch.tensor([[1] * 4, [1, 1, 1, 0]]),
    }
    with torch.no_grad():
        hidden = reloaded.eval()(**batch).last_hidden_state
        expected, _, _ = model(batch)
    mask = batch["attention_mask"].unsqueeze(-1)
    torch.testing.assert_close((hidden * mask).sum(1) / mask.sum(1), expected)
