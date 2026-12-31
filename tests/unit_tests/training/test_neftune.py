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

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from nemo_automodel.components.training.neftune import NEFTune, _get_input_embeddings


class SimpleModel(nn.Module):
    """Minimal model with an embedding layer for testing."""

    def __init__(self, vocab_size=100, hidden_dim=32):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_dim)
        self.linear = nn.Linear(hidden_dim, vocab_size)

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(self, input_ids):
        x = self.embed_tokens(input_ids)
        return self.linear(x)


class TestNEFTune:
    def test_noise_applied_during_training(self):
        model = SimpleModel()
        model.train()
        input_ids = torch.randint(0, 100, (2, 16))

        torch.manual_seed(42)
        out_clean = model(input_ids)

        neftune = NEFTune(noise_alpha=5.0)
        neftune.activate(model)
        torch.manual_seed(42)
        out_noisy = model(input_ids)

        assert not torch.allclose(out_clean, out_noisy), "NEFTune should change output compared to clean forward"

        neftune.deactivate(model)

    @pytest.mark.parametrize(
        ("shape", "row_length", "seq_len"),
        [((2, 16), None, 16), ((2, 16), 7, 16), ((32,), 16, 16), ((32,), None, 32)],
        ids=["batch_seq", "batch_seq_ignores_row_length", "thd_rows", "thd_single_row"],
    )
    def test_noise_magnitude_uses_row_length_and_hidden_dims(self, shape, row_length, seq_len):
        """Noise is bounded by alpha / sqrt(row_length * hidden), including flattened THD token ids."""
        model = SimpleModel(hidden_dim=32)
        model.train()
        input_ids = torch.randint(0, 100, shape)
        clean = model.embed_tokens(input_ids)

        neftune = NEFTune(noise_alpha=5.0)
        neftune.row_length = row_length
        neftune.activate(model)
        torch.manual_seed(0)
        noisy = model.embed_tokens(input_ids)
        neftune.deactivate(model)

        noise = (noisy - clean).abs()
        bound = 5.0 / (seq_len * 32) ** 0.5
        assert noisy.shape == clean.shape
        assert noise.max() <= bound * (1 + 1e-5)
        assert noise.max() > 0.9 * bound

    def test_thd_noise_matches_batched_rows(self):
        """THD-flattened rows get the same noise as the [batch, seq, hidden] layout of the same rows."""
        model = SimpleModel(hidden_dim=32)
        model.train()
        input_ids = torch.randint(0, 100, (2, 16))
        neftune = NEFTune(noise_alpha=5.0)
        neftune.activate(model)

        torch.manual_seed(0)
        batched = model.embed_tokens(input_ids)
        neftune.row_length = input_ids.shape[1]
        torch.manual_seed(0)
        flattened = model.embed_tokens(input_ids.flatten())
        neftune.deactivate(model)

        torch.testing.assert_close(flattened, batched.flatten(0, 1), rtol=0, atol=0)

    def test_train_ft_step_sets_row_length_before_thd_flattening(self, monkeypatch):
        """The fine-tune step records the row length before the sharder flattens THD batches."""
        from nemo_automodel.recipes.llm import train_ft

        class _StopAtSharder(Exception):
            pass

        neftune = NEFTune(noise_alpha=5.0)
        seen = {}

        def _sharder(*args, **kwargs):
            seen["row_length"] = neftune.row_length
            raise _StopAtSharder

        monkeypatch.setattr(train_ft, "ContextParallelSharder", _sharder)
        recipe = SimpleNamespace(
            model_parts=[SimpleModel()],
            neftune=neftune,
            channel_loss=None,
            loss_fn=None,
            dist_env=SimpleNamespace(device=torch.device("cpu")),
            pp_enabled=False,
            device_mesh=None,
            tokenizer=None,
            _get_cp_group_size=lambda: 1,
        )
        with pytest.raises(_StopAtSharder):
            train_ft.TrainFinetuneRecipeForNextTokenPrediction._forward_backward_step(
                recipe,
                0,
                {"input_ids": torch.zeros(4, 24, dtype=torch.long), "labels": torch.zeros(4, 24, dtype=torch.long)},
                loss_buffer=[],
                num_label_tokens=1,
                num_batches=1,
            )
        assert seen["row_length"] == 24

    def test_no_noise_during_eval(self):
        model = SimpleModel()
        neftune = NEFTune(noise_alpha=5.0)
        neftune.activate(model)

        model.eval()
        input_ids = torch.randint(0, 100, (2, 16))
        torch.manual_seed(42)
        out1 = model(input_ids)
        torch.manual_seed(42)
        out2 = model(input_ids)
        assert torch.allclose(out1, out2), "NEFTune should not add noise during eval"

        neftune.deactivate(model)

    def test_deactivate_restores_behavior(self):
        model = SimpleModel()
        model.train()

        input_ids = torch.randint(0, 100, (2, 16))
        torch.manual_seed(42)
        original_out = model(input_ids)

        neftune = NEFTune(noise_alpha=5.0)
        neftune.activate(model)
        neftune.deactivate(model)

        torch.manual_seed(42)
        restored_out = model(input_ids)
        assert torch.allclose(original_out, restored_out), "Deactivation should restore original behavior"

    def test_zero_alpha_no_noise(self):
        model = SimpleModel()
        model.train()
        neftune = NEFTune(noise_alpha=0.0)
        neftune.activate(model)

        input_ids = torch.randint(0, 100, (2, 16))
        torch.manual_seed(42)
        out1 = model(input_ids)
        torch.manual_seed(42)
        out2 = model(input_ids)
        assert torch.allclose(out1, out2), "Zero alpha should produce no noise"

        neftune.deactivate(model)

    def test_negative_alpha_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            NEFTune(noise_alpha=-1.0)

    def test_double_activate_raises(self):
        model = SimpleModel()
        neftune = NEFTune(noise_alpha=5.0)
        neftune.activate(model)
        with pytest.raises(RuntimeError, match="already active"):
            neftune.activate(model)
        neftune.deactivate(model)

    def test_deactivate_when_inactive_is_noop(self):
        model = SimpleModel()
        neftune = NEFTune(noise_alpha=5.0)
        neftune.deactivate(model)  # should not raise

    def test_is_active_property(self):
        model = SimpleModel()
        neftune = NEFTune(noise_alpha=5.0)
        assert not neftune.is_active
        neftune.activate(model)
        assert neftune.is_active
        neftune.deactivate(model)
        assert not neftune.is_active


class TestGetInputEmbeddings:
    def test_finds_via_method(self):
        model = SimpleModel()
        emb = _get_input_embeddings(model)
        assert emb is model.embed_tokens

    def test_finds_via_attribute(self):
        model = nn.Module()
        model.embed_tokens = nn.Embedding(100, 32)
        emb = _get_input_embeddings(model)
        assert emb is model.embed_tokens

    def test_returns_none_for_no_embeddings(self):
        model = nn.Linear(10, 10)
        emb = _get_input_embeddings(model)
        assert emb is None
