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

import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from transformers import LlamaConfig, PretrainedConfig

from nemo_automodel.components.training.timers import Timers
from nemo_automodel.components.utils.flops_utils import llama2_flops
from nemo_automodel.recipes.llm.benchmark import BenchmarkingRecipeForNextTokenPrediction, _infer_vocab_size, main


class ConfigNamespace(SimpleNamespace):
    """A SimpleNamespace that also supports dict-like .get() method."""

    def get(self, key, default=None):
        """Get attribute with a default, supporting dotted keys (like ConfigNode/RecipeConfig.get)."""
        obj = self
        for part in key.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                return default
        return obj


@pytest.fixture
def patch_torch_distributed_for_benchmark():
    """
    Patch torch.distributed for benchmark tests.

    This fixture provides stubs for torch.distributed methods that are commonly used
    in the benchmarking code but require a multi-GPU/multi-process environment.
    """
    # Save original torch.distributed
    original_distributed = torch.distributed

    # Distributed stubs
    dist_stub = types.ModuleType("torch.distributed")

    # Minimal API surface
    dist_stub.get_world_size = lambda: 1
    dist_stub.get_rank = lambda: 0
    dist_stub.barrier = lambda group=None: None
    dist_stub.is_initialized = lambda: False
    dist_stub.send = lambda tensor, dst: None
    dist_stub.recv = lambda tensor, src: None

    def _all_gather(dest: torch.Tensor, src: torch.Tensor, group=None, async_op=False):
        """Dummy all_gather for single process."""
        dest.copy_(src)
        return None

    dist_stub.all_gather_into_tensor = _all_gather
    dist_stub._all_gather_base = _all_gather

    # Patch torch.distributed
    torch.distributed = dist_stub

    yield

    # Restore original
    torch.distributed = original_distributed


@pytest.fixture
def mock_config(monkeypatch):
    """Create a mock configuration for testing."""
    monkeypatch.setattr(
        "transformers.AutoConfig.from_pretrained",
        lambda *_args, **_kwargs: SimpleNamespace(vocab_size=50257),
    )
    config = ConfigNamespace(
        benchmark=SimpleNamespace(
            warmup_steps=10,
            nsys_start=-1,
            nsys_end=-1,
            nsys_ranks=[],
        ),
        step_scheduler=SimpleNamespace(
            max_steps=30,
            global_batch_size=256,
            local_batch_size=4,
            ckpt_every_steps=1000,
            val_every_steps=1000,
            num_epochs=1,
        ),
        dataset=SimpleNamespace(
            seq_len=2048,
            vocab_size=50257,
            batch_size=4,
        ),
        model=SimpleNamespace(
            config=SimpleNamespace(
                pretrained_model_name_or_path="gpt2",
            ),
        ),
    )
    return config


@pytest.fixture
def mock_recipe(mock_config, monkeypatch):
    """Create a mock benchmarking recipe instance."""
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", MagicMock())
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", MagicMock())
    monkeypatch.setattr(torch.cuda, "set_device", MagicMock())
    with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.__init__"):
        recipe = BenchmarkingRecipeForNextTokenPrediction(mock_config)
        recipe.cfg = mock_config
        recipe.timers = MagicMock()
        recipe.dist_env = MagicMock()
        recipe.dist_env.rank = 0
        recipe.dist_env.world_size = 8
        recipe.dist_env.device = torch.device("cpu")
        recipe.dist_env.is_main = True
        recipe.model_parts = [MagicMock()]
        recipe.model_parts[0].config = SimpleNamespace(
            hidden_size=768,
            num_hidden_layers=12,
            vocab_size=50257,
            num_attention_heads=12,
            intermediate_size=3072,
        )
        recipe.optimizer = [MagicMock()]
        recipe.dataloader = MagicMock()
        recipe.val_dataloader = None
        recipe.pp_enabled = False
        recipe.tflops = 1000.0
        # Set benchmark-specific attributes
        recipe._bench_steps = 30
        recipe._bench_warmup_steps = 10
        recipe.mfu_calculator = SimpleNamespace(reference_mfu=989)
        recipe._bench_nsys_start = -1
        recipe._bench_nsys_end = -1
        recipe._bench_nsys_ranks = []
        recipe._bench_seq_len = 2048
        recipe._bench_json_output_path = None
        recipe._wandb_enabled = False
        recipe.wandb_run = None
        recipe.trackio_logger = None
        recipe.partial_cuda_graph_manager = None
        recipe._partial_cuda_graph_capture_pending = False
        recipe.step_scheduler = SimpleNamespace(step=0, gc_every_steps=None)
        recipe._dp_allreduce = MagicMock(side_effect=lambda x, include_cp=False: x)
        recipe.device_mesh = None
        return recipe


@pytest.mark.usefixtures("patch_torch_distributed_for_benchmark")
class TestBenchmarkingRecipeInitialization:
    """Test initialization of BenchmarkingRecipeForNextTokenPrediction."""

    @pytest.mark.cpu_only
    def test_init_warns_about_migration(
        self,
        mock_config: ConfigNamespace,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Direct construction explains how to launch the canonical benchmark workload."""
        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.__init__"):
            recipe = BenchmarkingRecipeForNextTokenPrediction(mock_config)

        notices = [record.getMessage() for record in caplog.records if "is deprecated" in record.getMessage()]
        assert recipe._bench_steps == mock_config.step_scheduler.max_steps
        assert len(notices) == 1
        for instruction in (
            "BenchmarkingRecipeForNextTokenPrediction is deprecated",
            "TrainFinetuneRecipeForNextTokenPrediction",
            "examples/llm_pretrain",
            "examples/llm_finetune",
            "automodel <canonical-config.yaml> --benchmark",
            "ci.perf_testing",
            "examples/llm_benchmark/README.md",
            "https://github.com/NVIDIA-NeMo/Automodel/pull/4637",
        ):
            assert instruction in notices[0]

    @pytest.mark.parametrize("peak_tflops", [None, 989])
    def test_init_extracts_benchmark_params(self, mock_config, peak_tflops):
        """Test that __init__ correctly extracts benchmarking parameters from benchmark section."""
        if peak_tflops is not None:
            mock_config.benchmark.peak_tflops = peak_tflops
        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.__init__"):
            if peak_tflops is None:
                recipe = BenchmarkingRecipeForNextTokenPrediction(mock_config)
            else:
                with pytest.warns(FutureWarning, match=r"benchmark\.peak_tflops is deprecated"):
                    recipe = BenchmarkingRecipeForNextTokenPrediction(mock_config)

            assert recipe._bench_steps == 30  # from step_scheduler.max_steps
            assert recipe._bench_warmup_steps == 10  # from benchmark.warmup_steps
            assert recipe._bench_nsys_start == -1  # from benchmark.nsys_start
            assert recipe._bench_nsys_end == -1  # from benchmark.nsys_end
            assert recipe._bench_nsys_ranks == []  # from benchmark.nsys_ranks
            assert recipe._bench_seq_len == 2048  # from dataset.seq_len

    @pytest.mark.parametrize("scope", ["model", "text"])
    def test_init_accepts_flops_scope(self, mock_config: ConfigNamespace, scope: str) -> None:
        mock_config.benchmark.flops_scope = scope
        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.__init__"):
            recipe = BenchmarkingRecipeForNextTokenPrediction(mock_config)
        assert recipe._bench_flops_scope == scope

    def test_init_rejects_invalid_flops_scope(self, mock_config: ConfigNamespace) -> None:
        mock_config.benchmark.flops_scope = "vision"
        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.__init__") as parent:
            with pytest.raises(ValueError, match="benchmark.flops_scope must be"):
                BenchmarkingRecipeForNextTokenPrediction(mock_config)
        parent.assert_not_called()

    def test_init_infers_max_steps_from_step_scheduler(self, mock_config):
        """Test that max_steps is inferred from step_scheduler."""
        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.__init__"):
            recipe = BenchmarkingRecipeForNextTokenPrediction(mock_config)

            assert recipe._bench_steps == mock_config.step_scheduler.max_steps

    def test_init_infers_vocab_size(self, mock_config):
        """Test that vocab_size is inferred from model config."""
        mock_model_config = MagicMock()
        mock_model_config.vocab_size = 50257

        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.__init__"):
            with patch("transformers.AutoConfig.from_pretrained", return_value=mock_model_config):
                BenchmarkingRecipeForNextTokenPrediction(mock_config)

                assert mock_config.dataset.vocab_size == 50257

    def test_infer_vocab_size_string_target(self, mock_config):
        """Test _infer_vocab_size with a string _target_ (custom config class)."""
        mock_model_config = MagicMock()
        mock_model_config.vocab_size = 131072

        model_cfg = ConfigNamespace(
            config=ConfigNamespace(
                _target_="some.package.module.CustomConfig",
                pretrained_model_name_or_path="some-model",
            )
        )

        with patch("importlib.import_module") as mock_import:
            mock_module = MagicMock()
            mock_module.CustomConfig.from_pretrained.return_value = mock_model_config
            mock_import.return_value = mock_module

            vocab_size = _infer_vocab_size(model_cfg)

            mock_import.assert_called_once_with("some.package.module")
            mock_module.CustomConfig.from_pretrained.assert_called_once_with("some-model")
            assert vocab_size == 131072

    def test_infer_vocab_size_trust_remote_code_at_model_level(self, mock_config):
        """trust_remote_code at model level (not nested under config) must flow to AutoConfig."""
        mock_model_config = MagicMock(spec=["vocab_size"])
        mock_model_config.vocab_size = 163840

        model_cfg = ConfigNamespace(
            trust_remote_code=True,
            config=ConfigNamespace(
                _target_="transformers.AutoConfig.from_pretrained",
                pretrained_model_name_or_path="moonshotai/Kimi-K2-Base",
            ),
        )

        with patch("transformers.AutoConfig.from_pretrained", return_value=mock_model_config) as mock_autoconfig:
            vocab_size = _infer_vocab_size(model_cfg)
            assert vocab_size == 163840
            mock_autoconfig.assert_called_once_with("moonshotai/Kimi-K2-Base", trust_remote_code=True)

    def test_infer_vocab_size_retries_layer_type_validation_error(self, mock_config):
        """Step-style MTP metadata should not prevent benchmark vocab inference."""
        model_cfg = ConfigNamespace(
            trust_remote_code=True,
            config=ConfigNamespace(
                _target_="transformers.AutoConfig.from_pretrained",
                pretrained_model_name_or_path="stepfun-ai/Step-3.5-Flash",
            ),
        )
        model_config = MagicMock(spec=["vocab_size"])
        model_config.vocab_size = 151936
        validation_error = ValueError("num_hidden_layers must equal layer_types")

        with (
            patch(
                "transformers.AutoConfig.from_pretrained",
                side_effect=[validation_error, model_config],
            ) as mock_autoconfig,
            patch("nemo_automodel._transformers.v4_patches.layer_types.relax_layer_types_validator") as relax,
        ):
            assert _infer_vocab_size(model_cfg) == 151936

        relax.assert_called_once()
        assert mock_autoconfig.call_count == 2

    def test_infer_vocab_size_method_target(self, mock_config):
        """`_target_` resolved to a classmethod (e.g. `Class.from_pretrained`) should be invoked directly."""
        mock_model_config = MagicMock(spec=["vocab_size"])
        mock_model_config.vocab_size = 129280

        def factory(path):
            assert path == "deepseek-ai/DeepSeek-V3.2"
            return mock_model_config

        model_cfg = ConfigNamespace(
            config=ConfigNamespace(
                _target_=factory,
                pretrained_model_name_or_path="deepseek-ai/DeepSeek-V3.2",
            )
        )

        vocab_size = _infer_vocab_size(model_cfg)
        assert vocab_size == 129280

    def test_infer_vocab_size_vl_text_config(self, mock_config):
        """Test _infer_vocab_size falls back to text_config.vocab_size for VL models."""
        mock_model_config = MagicMock(spec=[])
        mock_model_config.text_config = MagicMock()
        mock_model_config.text_config.vocab_size = 151936

        model_cfg = ConfigNamespace(
            config=ConfigNamespace(
                _target_="transformers.AutoConfig.from_pretrained",
                pretrained_model_name_or_path="some-vl-model",
            )
        )

        with patch("transformers.AutoConfig.from_pretrained", return_value=mock_model_config):
            vocab_size = _infer_vocab_size(model_cfg)
            assert vocab_size == 151936

    def test_init_sets_batch_size_from_scheduler(self, mock_config):
        """Test that batch_size is set from step_scheduler."""
        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.__init__"):
            BenchmarkingRecipeForNextTokenPrediction(mock_config)

            assert mock_config.dataset.batch_size == 4


@pytest.mark.usefixtures("patch_torch_distributed_for_benchmark")
class TestBenchmarkingRecipeSetup:
    """Test setup method of BenchmarkingRecipeForNextTokenPrediction."""

    @pytest.mark.parametrize(
        "initialized,cuda_available,local_rank,current_device",
        [(False, True, 3, 0), (True, True, 1, 3), (False, False, 3, 0)],
    )
    def test_setup_selects_device_before_timer(
        self,
        mock_recipe: BenchmarkingRecipeForNextTokenPrediction,
        monkeypatch: pytest.MonkeyPatch,
        initialized: bool,
        cuda_available: bool,
        local_rank: int,
        current_device: int,
    ) -> None:
        events: list[tuple[str, int]] = []
        mock_recipe.timers = Timers(log_level=2, log_option="minmax")
        monkeypatch.setenv("LOCAL_RANK", str(local_rank))
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: initialized)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)

        def select_device(device: int) -> None:
            nonlocal current_device
            current_device = device
            events.append(("set_device", device))

        def synchronize() -> None:
            events.append(("synchronize", current_device))

        def parent_setup() -> None:
            events.append(("parent_setup", current_device))
            raise RuntimeError("stop before constructing the model")

        monkeypatch.setattr(torch.cuda, "set_device", select_device)
        monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
        with patch(
            "nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.setup",
            side_effect=parent_setup,
        ):
            with pytest.raises(RuntimeError, match="stop before constructing the model"):
                mock_recipe.setup()

        expected_device = local_rank if cuda_available and not initialized else current_device
        binding = [("set_device", local_rank)] if cuda_available and not initialized else []
        assert events == binding + [
            ("synchronize", expected_device),
            ("parent_setup", expected_device),
            ("synchronize", expected_device),
        ]

    @pytest.mark.parametrize("scope", ["model", "text"])
    def test_setup_requires_explicit_text_scope_for_composite(
        self, mock_recipe: BenchmarkingRecipeForNextTokenPrediction, scope: str
    ) -> None:
        text = LlamaConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=256,
        )
        mock_recipe.model_parts[0].config = PretrainedConfig(text_config=text)
        mock_recipe._bench_flops_scope = scope
        with (
            patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.setup"),
            patch.object(mock_recipe, "_mtp_tflops", return_value=0.0),
        ):
            if scope == "model":
                with pytest.raises(ValueError, match="No FLOPs formula.*flops_scope='model'"):
                    mock_recipe.setup()
            else:
                mock_recipe.setup()
                expected = llama2_flops(text, gbs=256, seq_len=2048) / 1e12
                assert mock_recipe.tflops == pytest.approx(expected)

    @patch("nemo_automodel.recipes.llm.benchmark.get_flops_formula_for_hf_config")
    def test_setup_clears_val_dataloader(self, mock_get_flops, mock_recipe):
        """Test that setup clears the validation dataloader."""
        mock_flops_formula = MagicMock(return_value=1e15)
        mock_get_flops.return_value = mock_flops_formula

        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.setup"):
            mock_recipe.setup()

            assert mock_recipe.val_dataloader is None

    @patch("nemo_automodel.recipes.llm.benchmark.get_flops_formula_for_hf_config")
    def test_setup_calculates_tflops(self, mock_get_flops, mock_recipe):
        """Test that setup calculates TFLOPs correctly."""
        expected_flops = 1e15
        mock_flops_formula = MagicMock(return_value=expected_flops)
        mock_get_flops.return_value = mock_flops_formula

        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.setup"):
            mock_recipe.setup()

            expected_tflops = expected_flops / (10**12)
            assert mock_recipe.tflops == expected_tflops
            mock_flops_formula.assert_called_once()


@pytest.mark.usefixtures("patch_torch_distributed_for_benchmark")
class TestBenchmarkingRecipeRunBenchmark:
    """Test run_benchmark method of BenchmarkingRecipeForNextTokenPrediction."""

    def test_run_benchmark_sets_models_to_train_mode(self, mock_recipe):
        """Test that run_benchmark sets all models to training mode."""
        mock_recipe._get_dp_group_size = MagicMock(return_value=8)

        # Mock _forward_backward_step to append loss to loss_buffer
        def mock_forward_backward_step(ga_step_idx, batch, loss_buffer=None, **kwargs):
            if loss_buffer is not None:
                loss_buffer.append(torch.tensor(0.5))

        mock_recipe._forward_backward_step = MagicMock(side_effect=mock_forward_backward_step)
        # Mock timers to return a dict with the expected structure
        mock_recipe.timers._get_global_min_max_time = MagicMock(
            return_value={"iteration_warmup": (0.0, 1.0), "iteration": (0.0, 1.0)}
        )
        # Mock timer objects for active_time calls
        mock_timer = MagicMock()
        mock_timer.active_time.return_value = 1.0
        mock_recipe.timers._timers = {
            "setup": mock_timer,
            "iteration": mock_timer,
            "iteration_warmup": mock_timer,
        }
        # Need 30 iterations * 8 ga_steps = 240 batches
        mock_recipe.dataloader.__iter__ = MagicMock(
            return_value=iter(
                [
                    {
                        "input_ids": torch.tensor([[1, 2, 3]]),
                        "labels": torch.tensor([[1, 2, 3]]),
                        "position_ids": torch.tensor([[0, 1, 2]]),
                    }
                ]
                * 240
            )
        )

        mock_recipe.cfg.benchmark.peak_tflops = 1
        with (
            patch("torch.distributed.barrier"),
            patch.object(mock_recipe, "_log_benchmark_summary") as log_summary,
        ):
            mock_recipe.run_benchmark()

            log_summary.assert_called_once_with(30, 10, 989, 0)
            for model_part in mock_recipe.model_parts:
                model_part.train.assert_called_once()

    def test_run_benchmark_calculates_gradient_accumulation_steps(self, mock_recipe):
        """Test that gradient accumulation steps are calculated correctly."""
        mock_recipe._get_dp_group_size = MagicMock(return_value=8)

        # Mock _forward_backward_step to append loss to loss_buffer
        def mock_forward_backward_step(ga_step_idx, batch, loss_buffer=None, **kwargs):
            if loss_buffer is not None:
                loss_buffer.append(torch.tensor(0.5))

        mock_recipe._forward_backward_step = MagicMock(side_effect=mock_forward_backward_step)
        # Mock timers to return a dict with the expected structure
        mock_recipe.timers._get_global_min_max_time = MagicMock(
            return_value={"iteration_warmup": (0.0, 1.0), "iteration": (0.0, 1.0)}
        )
        # Mock timer objects for active_time calls
        mock_timer = MagicMock()
        mock_timer.active_time.return_value = 1.0
        mock_recipe.timers._timers = {
            "setup": mock_timer,
            "iteration": mock_timer,
            "iteration_warmup": mock_timer,
        }
        # Need 30 iterations * 8 ga_steps = 240 batches
        mock_recipe.dataloader.__iter__ = MagicMock(
            return_value=iter(
                [
                    {
                        "input_ids": torch.tensor([[1, 2, 3]]),
                        "labels": torch.tensor([[1, 2, 3]]),
                        "position_ids": torch.tensor([[0, 1, 2]]),
                    }
                ]
                * 240
            )
        )

        with patch("torch.distributed.barrier"):
            mock_recipe.run_benchmark()

            # global_batch_size=256, local_batch_size=4, dp_size=8
            # ga_steps = 256 / (4 * 8) = 8
            expected_ga_steps = 8
            # Verify forward_backward_step was called expected_ga_steps times per iteration
            assert mock_recipe._forward_backward_step.call_count == 30 * expected_ga_steps

    def test_run_benchmark_zero_grads_per_iteration(self, mock_recipe):
        """Test that gradients are zeroed at the start of each iteration."""
        mock_recipe._get_dp_group_size = MagicMock(return_value=8)

        # Mock _forward_backward_step to append loss to loss_buffer
        def mock_forward_backward_step(ga_step_idx, batch, loss_buffer=None, **kwargs):
            if loss_buffer is not None:
                loss_buffer.append(torch.tensor(0.5))

        mock_recipe._forward_backward_step = MagicMock(side_effect=mock_forward_backward_step)
        # Mock timers to return a dict with the expected structure
        mock_recipe.timers._get_global_min_max_time = MagicMock(
            return_value={"iteration_warmup": (0.0, 1.0), "iteration": (0.0, 1.0)}
        )
        # Mock timer objects for active_time calls
        mock_timer = MagicMock()
        mock_timer.active_time.return_value = 1.0
        mock_recipe.timers._timers = {
            "setup": mock_timer,
            "iteration": mock_timer,
            "iteration_warmup": mock_timer,
        }
        # Need 30 iterations * 8 ga_steps = 240 batches
        mock_recipe.dataloader.__iter__ = MagicMock(
            return_value=iter(
                [
                    {
                        "input_ids": torch.tensor([[1, 2, 3]]),
                        "labels": torch.tensor([[1, 2, 3]]),
                        "position_ids": torch.tensor([[0, 1, 2]]),
                    }
                ]
                * 240
            )
        )

        with patch("torch.distributed.barrier"):
            mock_recipe.run_benchmark()

            # Should be called 30 times (once per iteration)
            assert mock_recipe.optimizer[0].zero_grad.call_count == 30

    def test_run_benchmark_optimizer_step_per_iteration(self, mock_recipe):
        """Test that optimizer step is called once per iteration."""
        mock_recipe._get_dp_group_size = MagicMock(return_value=8)
        graph_manager = MagicMock()
        sync_tp_replicas = MagicMock()
        mock_recipe.partial_cuda_graph_manager = graph_manager
        mock_recipe._partial_cuda_graph_capture_pending = True

        # Mock _forward_backward_step to append loss to loss_buffer
        def mock_forward_backward_step(ga_step_idx, batch, loss_buffer=None, **kwargs):
            if loss_buffer is not None:
                loss_buffer.append(torch.tensor(0.5))

        mock_recipe._forward_backward_step = MagicMock(side_effect=mock_forward_backward_step)
        # Mock timers to return a dict with the expected structure
        mock_recipe.timers._get_global_min_max_time = MagicMock(
            return_value={"iteration_warmup": (0.0, 1.0), "iteration": (0.0, 1.0)}
        )
        # Mock timer objects for active_time calls
        mock_timer = MagicMock()
        mock_timer.active_time.return_value = 1.0
        mock_recipe.timers._timers = {
            "setup": mock_timer,
            "iteration": mock_timer,
            "iteration_warmup": mock_timer,
        }
        # Need 30 iterations * 8 ga_steps = 240 batches
        mock_recipe.dataloader.__iter__ = MagicMock(
            return_value=iter(
                [
                    {
                        "input_ids": torch.tensor([[1, 2, 3]]),
                        "labels": torch.tensor([[1, 2, 3]]),
                        "position_ids": torch.tensor([[0, 1, 2]]),
                    }
                ]
                * 240
            )
        )

        with (
            patch("torch.distributed.barrier"),
            patch(
                "nemo_automodel.recipes.llm.benchmark.synchronize_tp_replica_gradients",
                sync_tp_replicas,
            ),
        ):
            mock_recipe.run_benchmark()

            # Should be called 30 times (once per iteration)
            assert mock_recipe.optimizer[0].step.call_count == 30
            assert sync_tp_replicas.call_count == 30
            sync_tp_replicas.assert_called_with(mock_recipe.model_parts, mock_recipe.device_mesh)
            graph_manager.capture.assert_called_once_with()
            assert mock_recipe._partial_cuda_graph_capture_pending is False

    def test_run_benchmark_calls_gc_hook_per_iteration(self, mock_recipe):
        mock_recipe._get_dp_group_size = MagicMock(return_value=8)
        mock_recipe._maybe_collect_garbage = MagicMock()

        def mock_forward_backward_step(ga_step_idx, batch, loss_buffer=None, **kwargs):
            if loss_buffer is not None:
                loss_buffer.append(torch.tensor(0.5))

        mock_recipe._forward_backward_step = MagicMock(side_effect=mock_forward_backward_step)
        mock_recipe.timers._get_global_min_max_time = MagicMock(
            return_value={"iteration_warmup": (0.0, 1.0), "iteration": (0.0, 1.0)}
        )
        mock_timer = MagicMock()
        mock_timer.active_time.return_value = 1.0
        mock_recipe.timers._timers = {
            "setup": mock_timer,
            "iteration": mock_timer,
            "iteration_warmup": mock_timer,
        }
        mock_recipe.dataloader.__iter__ = MagicMock(
            return_value=iter(
                [
                    {
                        "input_ids": torch.tensor([[1, 2, 3]]),
                        "labels": torch.tensor([[1, 2, 3]]),
                        "position_ids": torch.tensor([[0, 1, 2]]),
                    }
                ]
                * 240
            )
        )

        with patch("torch.distributed.barrier"):
            mock_recipe.run_benchmark()

        assert mock_recipe._maybe_collect_garbage.call_count == 30


@pytest.mark.usefixtures("patch_torch_distributed_for_benchmark")
class TestBenchmarkingRecipeHelpers:
    """Test helper methods and edge cases."""

    def test_benchmark_with_invalid_ga_config(self, mock_recipe):
        """Test that invalid gradient accumulation config raises assertion."""
        mock_recipe._get_dp_group_size = MagicMock(return_value=8)
        # Set invalid batch sizes that will cause assertion error
        # global_batch_size=16, local_batch_size=4, dp_size=8
        # ga_steps = 16 / (4 * 8) = 0.5 (not divisible)
        mock_recipe.cfg.step_scheduler.local_batch_size = 4
        mock_recipe.cfg.step_scheduler.global_batch_size = 16

        with pytest.raises(AssertionError, match="Global batch size must be divisible"):
            mock_recipe.run_benchmark()

    def test_init_requires_benchmark_section(self):
        """Test that __init__ raises error if benchmark section is missing."""
        config_without_benchmark = ConfigNamespace(
            step_scheduler=SimpleNamespace(max_steps=30),
            dataset=SimpleNamespace(seq_len=2048),
        )

        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.__init__"):
            with pytest.raises(AttributeError):
                BenchmarkingRecipeForNextTokenPrediction(config_without_benchmark)

    def test_main_closes_partial_cuda_graphs_when_setup_fails(self):
        recipe = MagicMock()
        graph_manager = MagicMock()
        recipe.partial_cuda_graph_manager = graph_manager
        recipe.setup.side_effect = RuntimeError("setup failed")

        with (
            patch("nemo_automodel.recipes.llm.benchmark.parse_args_and_load_config", return_value=MagicMock()),
            patch(
                "nemo_automodel.recipes.llm.benchmark.BenchmarkingRecipeForNextTokenPrediction",
                return_value=recipe,
            ),
            pytest.raises(RuntimeError, match="setup failed"),
        ):
            main("config.yaml")

        recipe.run_benchmark.assert_not_called()
        graph_manager.close.assert_called_once_with()
        assert recipe.partial_cuda_graph_manager is None


@pytest.mark.usefixtures("patch_torch_distributed_for_benchmark")
class TestBenchmarkingRecipeWandBIntegration:
    """Test WandB integration features."""

    def test_wandb_enabled_when_config_present(self, mock_config):
        """Test that wandb is enabled when wandb config is present."""
        mock_config.wandb = SimpleNamespace(project="test-project", name="test-run")

        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.__init__"):
            recipe = BenchmarkingRecipeForNextTokenPrediction(mock_config)

            assert recipe._wandb_enabled is True

    def test_wandb_disabled_when_config_absent(self, mock_config):
        """Test that wandb is disabled when wandb config is absent."""
        # mock_config doesn't have wandb attribute by default

        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.__init__"):
            recipe = BenchmarkingRecipeForNextTokenPrediction(mock_config)

            assert recipe._wandb_enabled is False

    @patch("nemo_automodel.recipes.llm.benchmark.get_flops_formula_for_hf_config")
    @patch("wandb.run")
    def test_setup_logs_to_wandb_when_enabled(self, mock_wandb_run, mock_get_flops, mock_recipe):
        """Test that setup logs timers to wandb when enabled."""
        mock_recipe._wandb_enabled = True
        # Use __dict__ to bypass state tracking
        mock_recipe.__dict__["wandb_run"] = mock_wandb_run

        mock_flops_formula = MagicMock(return_value=1e15)
        mock_get_flops.return_value = mock_flops_formula

        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.setup"):
            mock_recipe.setup()

            # Verify wandb logging was called
            mock_recipe.timers.write_to_wandb.assert_called_once_with(
                names=["setup"],
                writer=mock_wandb_run,
                iteration=0,
                normalizer=1.0,
                reset=False,
                barrier=True,
            )

    @patch("nemo_automodel.recipes.llm.benchmark.get_flops_formula_for_hf_config")
    def test_setup_skips_wandb_when_disabled(self, mock_get_flops, mock_recipe):
        """Test that setup skips wandb logging when disabled."""
        mock_recipe._wandb_enabled = False
        mock_recipe.wandb_run = None

        mock_flops_formula = MagicMock(return_value=1e15)
        mock_get_flops.return_value = mock_flops_formula

        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.setup"):
            mock_recipe.setup()

            # Verify wandb logging was NOT called
            mock_recipe.timers.write_to_wandb.assert_not_called()

    def test_log_iteration_metrics_with_wandb(self, mock_recipe):
        """Test that iteration metrics are logged to wandb."""
        mock_recipe._wandb_enabled = True
        mock_recipe.wandb_run = MagicMock()
        mock_recipe.timers._get_global_min_max_time = MagicMock(return_value={"iteration": (0.0, 1.5)})

        with patch("nemo_automodel.recipes.llm.benchmark.calculate_mfu", return_value=50.0):
            mock_recipe._log_iteration_metrics("iteration", ga_steps=4, peak_tflops=989, rank=0, iteration=10)

            # Verify wandb logging was called with correct parameters
            expected_timer_names = [
                "iteration",
                "optimizer",
                "forward_backward_0",
                "forward_backward_1",
                "forward_backward_2",
                "forward_backward_3",
            ]
            mock_recipe.timers.write_to_wandb.assert_called_once_with(
                names=expected_timer_names,
                writer=mock_recipe.wandb_run,
                iteration=10,
                normalizer=1.0,
                reset=False,
                barrier=False,
            )

    def test_log_iteration_mfu_uses_global_flops_once(
        self, mock_recipe: BenchmarkingRecipeForNextTokenPrediction, caplog: pytest.LogCaptureFixture
    ) -> None:
        mock_recipe.timers._get_global_min_max_time.return_value = {"iteration": (0.5, 1.5)}
        with caplog.at_level("INFO", logger="nemo_automodel.recipes.llm.benchmark"):
            mock_recipe._log_iteration_metrics("iteration", ga_steps=4, peak_tflops=989, rank=0, iteration=10)
        expected_mfu = mock_recipe.tflops / (mock_recipe.dist_env.world_size * 1.5 * 989) * 100
        assert f"MFU: {expected_mfu:.6f}%" in caplog.text


@pytest.mark.usefixtures("patch_torch_distributed_for_benchmark")
class TestBenchmarkingRecipeJSONOutput:
    """Test JSON output functionality."""

    def test_json_output_path_stored(self, mock_config):
        """Test that json_output_path is stored from config."""
        mock_config.benchmark.json_output_path = "/tmp/benchmark_results.json"

        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.__init__"):
            recipe = BenchmarkingRecipeForNextTokenPrediction(mock_config)

            assert recipe._bench_json_output_path == "/tmp/benchmark_results.json"

    def test_json_output_default_none(self, mock_config):
        """Test that json_output_path defaults to None."""
        # mock_config.benchmark doesn't have json_output_path

        with patch("nemo_automodel.recipes.llm.benchmark.TrainFinetuneRecipeForNextTokenPrediction.__init__"):
            recipe = BenchmarkingRecipeForNextTokenPrediction(mock_config)

            assert recipe._bench_json_output_path is None

    @pytest.mark.parametrize("scope, peak_tflops", [("model", 989), ("text", 989), ("model", float("inf"))])
    def test_log_benchmark_summary_creates_json_file(
        self,
        mock_recipe: BenchmarkingRecipeForNextTokenPrediction,
        tmp_path: Path,
        scope: str,
        peak_tflops: float,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Test that benchmark summary is written to JSON file."""
        json_file = tmp_path / "benchmark_summary.json"
        mock_recipe._bench_json_output_path = str(json_file)
        mock_recipe._bench_flops_scope = scope

        # Mock timers
        mock_timer = MagicMock()
        mock_timer.active_time.return_value = 10.0
        mock_recipe.timers._timers = {
            "setup": mock_timer,
            "iteration": mock_timer,
            "iteration_warmup": mock_timer,
        }

        with (
            patch("torch.distributed.barrier"),
            caplog.at_level("INFO", logger="nemo_automodel.recipes.llm.benchmark"),
        ):
            mock_recipe._log_benchmark_summary(steps=30, warmup_steps=10, peak_tflops=peak_tflops, rank=0)

        # The CI artifact collector reads the peak from this line.
        assert ("MFU peak: 989 TFLOPs/s per device" if peak_tflops == 989 else "MFU peak: unknown") in caplog.text

        # Verify JSON file was created
        assert json_file.exists()

        # Verify JSON content
        import json

        with open(json_file) as f:
            summary_data = json.load(f)

        assert summary_data["flops_scope"] == scope
        assert summary_data["total_steps"] == 30
        assert summary_data["warmup_steps"] == 10
        assert summary_data["training_steps"] == 20
        assert summary_data["peak_tflops"] == (989 if peak_tflops == 989 else None)
        assert summary_data["world_size"] == 8
        assert summary_data["tflops_total"] == mock_recipe.tflops
        assert summary_data["tflops_per_gpu"] == mock_recipe.tflops / 8
        assert summary_data["global_batch_size"] == 256
        assert summary_data["local_batch_size"] == 4
        assert summary_data["seq_len"] == 2048
        assert summary_data["avg_iter_time_seconds"] == pytest.approx(10.0 / 20)
        assert summary_data["avg_mfu_percent"] == pytest.approx(
            mock_recipe.tflops / (8 * (10.0 / 20) * peak_tflops) * 100
        )

    def test_log_benchmark_summary_skips_json_when_none(self, mock_recipe, tmp_path):
        """Test that JSON output is skipped when path is None."""
        mock_recipe._bench_json_output_path = None

        # Mock timers
        mock_timer = MagicMock()
        mock_timer.active_time.return_value = 10.0
        mock_recipe.timers._timers = {
            "setup": mock_timer,
            "iteration": mock_timer,
            "iteration_warmup": mock_timer,
        }

        with patch("torch.distributed.barrier"):
            mock_recipe._log_benchmark_summary(steps=30, warmup_steps=10, peak_tflops=989, rank=0)

        # Verify no JSON file was created
        assert not any(tmp_path.glob("*.json"))


@pytest.mark.usefixtures("patch_torch_distributed_for_benchmark")
class TestBenchmarkingRecipeSummaryData:
    """Test benchmark summary data structure and WandB logging."""

    @pytest.mark.parametrize("scope", ["model", "text"])
    @patch("wandb.log")
    @patch("wandb.Table")
    def test_summary_wandb_table_structure(
        self,
        mock_table_class: MagicMock,
        mock_wandb_log: MagicMock,
        mock_recipe: BenchmarkingRecipeForNextTokenPrediction,
        scope: str,
    ) -> None:
        """Test that wandb table identifies the selected FLOPs scope."""
        mock_recipe._bench_flops_scope = scope
        mock_recipe.wandb_run = MagicMock()
        mock_table_instance = MagicMock()
        mock_table_class.return_value = mock_table_instance

        # Mock timers
        mock_timer = MagicMock()
        mock_timer.active_time.return_value = 100.0
        mock_recipe.timers._timers = {
            "setup": mock_timer,
            "iteration": mock_timer,
            "iteration_warmup": mock_timer,
        }

        with patch("torch.distributed.barrier"):
            with patch("wandb.finish"):
                mock_recipe._log_benchmark_summary(steps=30, warmup_steps=10, peak_tflops=989, rank=0)

        # Verify Table was created with correct columns
        mock_table_class.assert_called_once()
        call_kwargs = mock_table_class.call_args[1]
        assert call_kwargs["columns"] == ["Metric", "Value"]

        # Verify data includes expected metrics
        data = call_kwargs["data"]
        metric_names = [row[0] for row in data]
        assert "Total Steps" in metric_names
        assert "Warmup Steps" in metric_names
        assert "Training Steps" in metric_names
        expected_mfu_label = "Avg MFU (%)" if scope == "model" else "Avg text-backbone MFU (%)"
        assert expected_mfu_label in metric_names
        assert "TFLOPs/GPU/s" in metric_names
        assert "World Size" in metric_names
        assert "Global Batch Size" in metric_names
        assert "Sequence Length" in metric_names
        metrics = dict(data)
        avg_iter_time = 100.0 / 20
        per_gpu_tflops_per_second = mock_recipe.tflops / (mock_recipe.dist_env.world_size * avg_iter_time)
        assert metrics["Avg Iteration Time (s)"] == pytest.approx(avg_iter_time)
        assert metrics[expected_mfu_label] == pytest.approx(per_gpu_tflops_per_second / 989 * 100)
        assert metrics["TFLOPs/GPU/s"] == pytest.approx(per_gpu_tflops_per_second)

    @pytest.mark.parametrize("scope", ["model", "text"])
    @patch("wandb.log")
    def test_summary_wandb_scalar_metrics(
        self, mock_wandb_log: MagicMock, mock_recipe: BenchmarkingRecipeForNextTokenPrediction, scope: str
    ) -> None:
        """Test that scalar metrics retain their FLOPs scope in W&B."""
        mock_recipe._bench_flops_scope = scope
        mock_recipe.wandb_run = MagicMock()

        # Mock timers
        mock_timer = MagicMock()
        mock_timer.active_time.return_value = 100.0
        mock_recipe.timers._timers = {
            "setup": mock_timer,
            "iteration": mock_timer,
            "iteration_warmup": mock_timer,
        }

        with patch("torch.distributed.barrier"):
            with patch("wandb.Table"):
                with patch("wandb.finish"):
                    mock_recipe._log_benchmark_summary(steps=30, warmup_steps=10, peak_tflops=989, rank=0)

        # Verify scalar metrics were logged
        calls = mock_wandb_log.call_args_list
        # Find the call with scalar metrics
        scalar_call = None
        for call in calls:
            if "summary/avg_iter_time_seconds" in call[0][0]:
                scalar_call = call
                break

        assert scalar_call is not None
        scalar_metrics = scalar_call[0][0]
        avg_iter_time = 100.0 / 20
        assert scalar_metrics["summary/avg_iter_time_seconds"] == pytest.approx(avg_iter_time)
        assert scalar_metrics["summary/avg_mfu_percent"] == pytest.approx(
            mock_recipe.tflops / (mock_recipe.dist_env.world_size * avg_iter_time * 989) * 100
        )
        assert scalar_metrics["summary/flops_scope"] == scope
        assert "summary/training_time_seconds" in scalar_metrics
        assert scalar_metrics["summary/tflops_total"] == mock_recipe.tflops
        assert scalar_metrics["summary/tflops_per_gpu"] == mock_recipe.tflops / mock_recipe.dist_env.world_size

    @patch("wandb.finish")
    def test_wandb_finish_called(self, mock_wandb_finish, mock_recipe):
        """Test that wandb.finish() is called at the end."""
        mock_recipe.wandb_run = MagicMock()

        # Mock timers
        mock_timer = MagicMock()
        mock_timer.active_time.return_value = 100.0
        mock_recipe.timers._timers = {
            "setup": mock_timer,
            "iteration": mock_timer,
            "iteration_warmup": mock_timer,
        }

        with patch("torch.distributed.barrier"):
            with patch("wandb.log"):
                with patch("wandb.Table"):
                    mock_recipe._log_benchmark_summary(steps=30, warmup_steps=10, peak_tflops=989, rank=0)

        # Verify wandb.finish was called
        mock_wandb_finish.assert_called_once()


@pytest.mark.usefixtures("patch_torch_distributed_for_benchmark")
class TestBenchmarkingRecipeLossCalculation:
    """Test loss calculation and synchronization."""

    def test_loss_buffer_accumulation(self, mock_recipe):
        """Test that losses are accumulated in buffer during gradient accumulation."""
        mock_recipe._get_dp_group_size = MagicMock(return_value=8)

        # Track loss_buffer contents
        captured_loss_buffers = []

        def mock_forward_backward_step(ga_step_idx, batch, loss_buffer=None, **kwargs):
            if loss_buffer is not None:
                loss_buffer.append(torch.tensor(0.5 + ga_step_idx * 0.1))
                captured_loss_buffers.append(list(loss_buffer))

        mock_recipe._forward_backward_step = MagicMock(side_effect=mock_forward_backward_step)

        # Mock timers
        mock_recipe.timers._get_global_min_max_time = MagicMock(
            return_value={"iteration_warmup": (0.0, 1.0), "iteration": (0.0, 1.0)}
        )
        mock_timer = MagicMock()
        mock_timer.active_time.return_value = 1.0
        mock_recipe.timers._timers = {
            "setup": mock_timer,
            "iteration": mock_timer,
            "iteration_warmup": mock_timer,
        }

        # Run only 1 iteration to test
        mock_recipe._bench_steps = 1
        mock_recipe._bench_warmup_steps = 0

        mock_recipe.dataloader.__iter__ = MagicMock(
            return_value=iter(
                [
                    {
                        "input_ids": torch.tensor([[1, 2, 3]]),
                        "labels": torch.tensor([[1, 2, 3]]),
                        "position_ids": torch.tensor([[0, 1, 2]]),
                    }
                ]
                * 8
            )
        )

        with patch("torch.distributed.barrier"):
            mock_recipe.run_benchmark()

        # Verify loss_buffer was populated correctly (8 GA steps)
        assert len(captured_loss_buffers[-1]) == 8

    def test_dp_allreduce_called_for_loss(self, mock_recipe):
        """Test that DP allreduce is called for loss synchronization."""
        mock_recipe._get_dp_group_size = MagicMock(return_value=8)
        dp_allreduce_calls = []

        def track_allreduce(tensor, include_cp=False):
            dp_allreduce_calls.append({"tensor_shape": tensor.shape, "include_cp": include_cp})
            return tensor

        # Use __dict__ to bypass state tracking
        mock_recipe.__dict__["_dp_allreduce"] = MagicMock(side_effect=track_allreduce)

        # Mock forward_backward_step
        def mock_forward_backward_step(ga_step_idx, batch, loss_buffer=None, **kwargs):
            if loss_buffer is not None:
                loss_buffer.append(torch.tensor(0.5))

        mock_recipe._forward_backward_step = MagicMock(side_effect=mock_forward_backward_step)

        # Mock timers
        mock_recipe.timers._get_global_min_max_time = MagicMock(
            return_value={"iteration_warmup": (0.0, 1.0), "iteration": (0.0, 1.0)}
        )
        mock_timer = MagicMock()
        mock_timer.active_time.return_value = 1.0
        mock_recipe.timers._timers = {
            "setup": mock_timer,
            "iteration": mock_timer,
            "iteration_warmup": mock_timer,
        }

        # Run only 1 iteration
        mock_recipe._bench_steps = 1
        mock_recipe._bench_warmup_steps = 0

        mock_recipe.dataloader.__iter__ = MagicMock(
            return_value=iter(
                [
                    {
                        "input_ids": torch.tensor([[1, 2, 3]]),
                        "labels": torch.tensor([[1, 2, 3]]),
                        "position_ids": torch.tensor([[0, 1, 2]]),
                    }
                ]
                * 8
            )
        )

        with patch("torch.distributed.barrier"):
            mock_recipe.run_benchmark()

        # Verify DP allreduce was called
        # Should be called twice per iteration: once for num_label_tokens, once for loss
        assert len(dp_allreduce_calls) >= 2

        # Verify loss reduction includes context parallelism
        loss_reduction_calls = [call for call in dp_allreduce_calls if call["include_cp"]]
        assert len(loss_reduction_calls) >= 1


@pytest.mark.parametrize("pp_enabled,expected", [(False, 8192), (True, 2048)])
def test_mock_dataset_infers_hybridep_capacity(mock_recipe, monkeypatch, pp_enabled, expected):
    from nemo_automodel.components.datasets.llm.mock_iterable_dataset import MockIterableDataset

    mock_recipe.dataloader.dataset = MockIterableDataset(seq_len=2048, batch_size=4)
    mock_recipe.dataloader.batch_size = None
    mock_recipe.pp_enabled = pp_enabled
    mock_recipe.pp = SimpleNamespace(pp_microbatch_size=1)
    context = MagicMock()
    monkeypatch.setattr("nemo_automodel.recipes.llm.benchmark.hybrid_ep_token_capacity", context)
    mock_recipe._run_benchmark = MagicMock()
    mock_recipe.run_benchmark()
    context.assert_called_once_with(expected)
    context.return_value.__enter__.assert_called_once()
    context.return_value.__exit__.assert_called_once()
    mock_recipe._run_benchmark.assert_called_once()


@pytest.mark.parametrize("axis", ["tp_size", "cp_size"])
def test_sharded_token_layout_retains_negotiation(mock_recipe, monkeypatch, axis):
    from nemo_automodel.components.datasets.llm.mock_iterable_dataset import MockIterableDataset

    mock_recipe.dataloader.dataset = MockIterableDataset(seq_len=2048, batch_size=4)
    mock_recipe.dataloader.batch_size = None
    mock_recipe.cfg.distributed = SimpleNamespace(**{axis: 2})
    context = MagicMock()
    monkeypatch.setattr("nemo_automodel.recipes.llm.benchmark.hybrid_ep_token_capacity", context)
    mock_recipe._run_benchmark = MagicMock()
    mock_recipe.run_benchmark()
    context.assert_called_once_with(None)


@pytest.mark.parametrize("loader_batch_size,expected_rows", [(None, 34), (1, 34), (2, 68)])
@pytest.mark.parametrize("custom_collator", [False, True])
def test_mock_capacity_respects_real_loader_contract(
    mock_recipe, monkeypatch, loader_batch_size, expected_rows, custom_collator
):
    """Infer slots only when the real loader preserves the dataset's prebatched shape."""
    from torch.utils.data import default_convert

    import nemo_automodel.components.moe.megatron.token_dispatcher as td
    from nemo_automodel.components.datasets.llm.mock_iterable_dataset import MockIterableDatasetConfig
    from nemo_automodel.components.datasets.loader import DataloaderConfig
    from nemo_automodel.components.datasets.utils import default_collater

    collator = (default_convert if loader_batch_size is None else default_collater) if custom_collator else None
    mock_recipe.cfg.dataloader = DataloaderConfig(
        dataset_config=MockIterableDatasetConfig(seq_len=17, batch_size=2),
        batch_size=loader_batch_size,
        collate_fn=collator,
    )
    mock_recipe.untrack_state("dataloader")
    mock_recipe.dataloader = mock_recipe.cfg.dataloader.build(dp_rank=0, dp_world_size=1)
    batch = next(iter(mock_recipe.dataloader))

    def dispatch(x, routing_map, probs, **kwargs):
        """Retain input rows and record the slots passed to the downstream kernel.

        Args:
            x: Tensor of shape [tokens, hidden].
            routing_map: Boolean tensor of shape [tokens, experts].
            probs: Tensor of shape [tokens, experts].
            **kwargs: Scalar dispatch settings, including the slot extent.

        Returns:
            The input hidden tensor of shape [tokens, hidden], input probability tensor of shape
            [tokens, experts], no scaling metadata, counts of shape [experts], and no handle.
        """
        seen_slots.append(kwargs["num_of_tokens_per_rank"])
        return x, probs, None, routing_map.sum(0), None

    monkeypatch.setattr(td, "hybrid_ep_dispatch", dispatch)
    manager = td._HybridEPManager(group=None, num_local_experts=2, num_experts=8, router_topk=2)
    seen_slots = []
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    reduce = MagicMock()
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)

    def run_batch():
        rows = batch["input_ids"].numel()
        assert rows == expected_rows
        hidden = torch.ones(rows, 4)
        manager.routing_map = torch.ones(rows, 8, dtype=torch.bool)
        manager.token_probs = torch.full((rows, 8), 0.125)
        assert manager.dispatch(hidden) is hidden

    mock_recipe._run_benchmark = run_batch
    mock_recipe.run_benchmark()
    assert seen_slots == [expected_rows]
    assert reduce.call_count == int(loader_batch_size is not None or custom_collator)
