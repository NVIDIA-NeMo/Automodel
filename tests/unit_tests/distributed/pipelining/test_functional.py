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

import importlib
import types
from collections.abc import Iterator
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from torch.distributed.pipelining import PipelineStage
from torch.distributed.pipelining.schedules import (
    PipelineScheduleMulti,
    PipelineScheduleSingle,
)

from nemo_automodel.components.distributed.pipelining.functional import (
    _check_stage_reinit_is_static,
    _get_hidden_and_vocab_size,
    _precompute_stage_shapes,
    _preserve_grads_across_stage_reinit,
    _set_stage_metas,
    _use_static_pipeline_stage_metadata,
    _warmup_pipeline_stage_neighbors,
    _wrap_stage_forward_to_emit_tensor,
    build_pipeline_schedule,
    calculate_virtual_stages,
    generate_hf_model_fqn_per_model_part,
    pipeline_model,
    reset_pp_stage_shapes,
    split_model_into_stages,
    stage_ids_this_rank,
)


class TestStageIdsThisRank:
    """Test stage_ids_this_rank function - no mocks needed as it's pure calculation."""

    def test_loop_style_single_stage_per_rank(self):
        # Test with 1 stage per rank
        assert stage_ids_this_rank(0, 4, 4, "loop") == (0,)
        assert stage_ids_this_rank(1, 4, 4, "loop") == (1,)
        assert stage_ids_this_rank(2, 4, 4, "loop") == (2,)
        assert stage_ids_this_rank(3, 4, 4, "loop") == (3,)

    def test_loop_style_multiple_stages_per_rank(self):
        # Test with 2 stages per rank
        assert stage_ids_this_rank(0, 4, 8, "loop") == (0, 4)
        assert stage_ids_this_rank(1, 4, 8, "loop") == (1, 5)
        assert stage_ids_this_rank(2, 4, 8, "loop") == (2, 6)
        assert stage_ids_this_rank(3, 4, 8, "loop") == (3, 7)

    def test_v_style(self):
        # Test V-style scheduling (assumes 2 stages per rank)
        assert stage_ids_this_rank(0, 4, 8, "v") == (0, 7)
        assert stage_ids_this_rank(1, 4, 8, "v") == (1, 6)
        assert stage_ids_this_rank(2, 4, 8, "v") == (2, 5)
        assert stage_ids_this_rank(3, 4, 8, "v") == (3, 4)

    def test_invalid_stage_distribution(self):
        # Test when stages not evenly divisible by pp_size
        with pytest.raises(AssertionError):
            stage_ids_this_rank(0, 4, 5, "loop")

    def test_v_style_invalid_stages_per_rank(self):
        # Test V-style with != 2 stages per rank
        with pytest.raises(AssertionError):
            stage_ids_this_rank(0, 4, 12, "v")  # 3 stages per rank


class TestGenerateHfModelFqnPerModelPart:
    """Test generate_hf_model_fqn_per_model_part function - no mocks needed."""

    def test_single_stage(self):
        result = generate_hf_model_fqn_per_model_part(
            num_stages=1,
            num_layers=4,
            include_embeddings=True,
            include_lm_head=True,
            include_rotary_emb=True,
        )
        assert len(result) == 1
        assert "model.embed_tokens" in result[0]
        assert "model.layers.0" in result[0]
        assert "model.layers.3" in result[0]
        assert "model.norm" in result[0]
        assert "lm_head" in result[0]
        assert "model.rotary_emb" in result[0]

    def test_multiple_stages_even_distribution(self):
        result = generate_hf_model_fqn_per_model_part(
            num_stages=4,
            num_layers=8,
        )
        assert len(result) == 4
        # First stage has embeddings + 2 layers
        assert "model.embed_tokens" in result[0]
        assert "model.layers.0" in result[0]
        assert "model.layers.1" in result[0]
        # Middle stages have 2 layers each
        assert "model.layers.2" in result[1]
        assert "model.layers.3" in result[1]
        # Last stage has layers + norm + lm_head
        assert "model.layers.6" in result[3]
        assert "model.layers.7" in result[3]
        assert "model.norm" in result[3]
        assert "lm_head" in result[3]

    def test_uneven_distribution(self):
        # 10 layers across 3 stages: 4, 3, 3
        result = generate_hf_model_fqn_per_model_part(
            num_stages=3,
            num_layers=10,
        )
        assert len(result) == 3
        # First stage gets extra layer (4 layers)
        assert len([m for m in result[0] if "layers." in m]) == 4
        # Other stages get 3 layers each
        assert len([m for m in result[1] if "layers." in m]) == 3
        assert len([m for m in result[2] if "layers." in m]) == 3

    def test_without_embeddings_and_lm_head(self):
        result = generate_hf_model_fqn_per_model_part(
            num_stages=2,
            num_layers=4,
            include_embeddings=False,
            include_lm_head=False,
            include_rotary_emb=False,
        )
        # First stage should not have embeddings
        assert "model.embed_tokens" not in result[0]
        # Last stage should not have lm_head
        assert "lm_head" not in result[1]
        # No stage should have rotary_emb
        assert all("model.rotary_emb" not in stage for stage in result)

    def test_custom_fqn_prefix(self):
        result = generate_hf_model_fqn_per_model_part(
            num_stages=2,
            num_layers=4,
            fqn_prefix="custom.",
        )
        assert "custom.embed_tokens" in result[0]
        assert "custom.layers.0" in result[0]
        assert "custom.norm" in result[1]

    def test_invalid_num_stages(self):
        with pytest.raises(ValueError):
            generate_hf_model_fqn_per_model_part(0, 4)

        with pytest.raises(ValueError):
            generate_hf_model_fqn_per_model_part(5, 4)  # More stages than layers

    def test_include_multimodal_encoders(self):
        """Test that multimodal encoder suffixes are included in stage 0 when enabled."""
        from nemo_automodel.components.distributed.pipelining.hf_utils import MULTIMODAL_SUFFIXES

        result = generate_hf_model_fqn_per_model_part(
            num_stages=2,
            num_layers=4,
            include_multimodal_encoders=True,
        )
        # Check multimodal suffixes are in first stage
        for suffix in MULTIMODAL_SUFFIXES:
            assert f"model.{suffix}" in result[0]

    def test_exclude_multimodal_encoders(self):
        """Test that multimodal encoder suffixes are excluded when disabled."""
        from nemo_automodel.components.distributed.pipelining.hf_utils import MULTIMODAL_SUFFIXES

        result = generate_hf_model_fqn_per_model_part(
            num_stages=2,
            num_layers=4,
            include_multimodal_encoders=False,
        )
        # Check multimodal suffixes are NOT in first stage
        for suffix in MULTIMODAL_SUFFIXES:
            assert f"model.{suffix}" not in result[0]

    def test_extra_module_fqns(self):
        """Test that extra_module_fqns are included in stage 0."""
        extra_fqns = ["model.custom_encoder", "model.special_module"]
        result = generate_hf_model_fqn_per_model_part(
            num_stages=2,
            num_layers=4,
            extra_module_fqns=extra_fqns,
        )
        # Check extra FQNs are in first stage
        for fqn in extra_fqns:
            assert fqn in result[0]
        # Check they are NOT in other stages
        assert "model.custom_encoder" not in result[1]

    def test_custom_lm_head_fqn(self):
        """Test that custom lm_head_fqn is used in last stage."""
        result = generate_hf_model_fqn_per_model_part(
            num_stages=2,
            num_layers=4,
            include_lm_head=True,
            lm_head_fqn="model.language_model.lm_head",
        )
        # Check custom lm_head FQN is in last stage
        assert "model.language_model.lm_head" in result[1]
        # Check the bare "lm_head" (default) is NOT present as a standalone entry
        lm_head_entries = [m for m in result[1] if m == "lm_head"]
        assert len(lm_head_entries) == 0


class TestCalculateVirtualStages:
    """Test calculate_virtual_stages function - no mocks needed."""

    def test_with_layers_per_stage_single_schedule(self):
        # Single stage schedule with valid config - needs rounding
        num_virtual, stages_per_rank = calculate_virtual_stages(
            num_layers=32,
            layers_per_stage=32,  # This will give exactly 1 stage per rank
            pp_size=4,
            is_single_stage_schedule=True,
            round_to_pp_multiple="up",
        )
        assert num_virtual == 4  # ceil(32/32) = 1, rounded up to 4
        assert stages_per_rank == 1

    def test_with_layers_per_stage_multi_schedule(self):
        # Multi stage schedule with valid config
        num_virtual, stages_per_rank = calculate_virtual_stages(
            num_layers=32,
            layers_per_stage=4,
            pp_size=4,
            is_single_stage_schedule=False,
            round_to_pp_multiple="down",
        )
        assert num_virtual == 8  # ceil(32/4) = 8 (already divisible, no rounding needed)
        assert stages_per_rank == 2

    def test_round_up(self):
        # Test rounding up when not divisible
        num_virtual, stages_per_rank = calculate_virtual_stages(
            num_layers=32,
            layers_per_stage=5,
            pp_size=4,
            is_single_stage_schedule=False,
            round_to_pp_multiple="up",
        )
        assert num_virtual == 8  # ceil(32/5) = 7, rounded up to 8
        assert stages_per_rank == 2

    def test_round_down(self):
        # Test rounding down
        num_virtual, stages_per_rank = calculate_virtual_stages(
            num_layers=32,
            layers_per_stage=3,
            pp_size=4,
            is_single_stage_schedule=False,
            round_to_pp_multiple="down",
        )
        assert num_virtual == 8  # ceil(32/3) = 11, rounded down to 8
        assert stages_per_rank == 2

    def test_invalid_round_option(self):
        with pytest.raises(ValueError, match="Invalid value for round_to_pp_multiple"):
            calculate_virtual_stages(
                num_layers=32,
                layers_per_stage=7,  # ceil(32/7) = 5, not divisible by 4
                pp_size=4,
                is_single_stage_schedule=False,
                round_to_pp_multiple="invalid",  # Invalid option should trigger error
            )

    def test_invalid_stages_not_divisible(self):
        with pytest.raises(ValueError, match="must be divisible by"):
            calculate_virtual_stages(
                num_layers=32,
                layers_per_stage=7,  # ceil(32/7) = 5, not divisible by 4
                pp_size=4,
                is_single_stage_schedule=False,
                round_to_pp_multiple=None,  # Explicitly set to None to ensure error is raised
            )

    def test_single_schedule_multiple_stages_error(self):
        with pytest.raises(ValueError, match="Single stage schedule requires exactly 1 stage"):
            calculate_virtual_stages(
                num_layers=32,
                layers_per_stage=6,  # This gives 6 stages total (ceil(32/6) = 6)
                pp_size=4,
                is_single_stage_schedule=True,
                round_to_pp_multiple="up",  # Round 6 up to 8, giving 2 stages per rank
            )

    def test_multi_schedule_single_stage_error(self):
        with pytest.raises(ValueError, match="Multi-stage schedule requires at least 2 stages"):
            calculate_virtual_stages(
                num_layers=32,
                layers_per_stage=16,  # This gives 2 stages total (ceil(32/16) = 2)
                pp_size=2,  # With 2 PP ranks, that's 1 stage per rank
                is_single_stage_schedule=False,
            )

    def test_without_layers_per_stage(self):
        # Default behavior when layers_per_stage is None
        num_virtual, stages_per_rank = calculate_virtual_stages(
            num_layers=32,
            layers_per_stage=None,
            pp_size=4,
            is_single_stage_schedule=True,
        )
        assert num_virtual == 4
        assert stages_per_rank == 1

        num_virtual, stages_per_rank = calculate_virtual_stages(
            num_layers=32,
            layers_per_stage=None,
            pp_size=4,
            is_single_stage_schedule=False,
        )
        assert num_virtual == 8
        assert stages_per_rank == 2


class TestSplitModelIntoStages:
    """Test split_model_into_stages function with mocks."""

    @patch("nemo_automodel.components.distributed.pipelining.functional.get_text_module")
    @patch("nemo_automodel.components.distributed.pipelining.functional.calculate_virtual_stages")
    @patch("nemo_automodel.components.distributed.pipelining.functional.generate_hf_model_fqn_per_model_part")
    def test_auto_generate_module_names(self, mock_generate_fqn, mock_calc_stages, mock_get_text_module):
        # Setup mocks
        mock_pp_mesh = Mock()
        mock_pp_mesh.get_local_rank.return_value = 0
        mock_pp_mesh.size.return_value = 2

        # Create a mock text_model that get_text_module will return
        mock_text_model = Mock()
        mock_text_model.layers = [Mock() for _ in range(4)]
        mock_text_model.rotary_emb = Mock()
        # Ensure text_model doesn't have 'model' attr (simple model structure)
        del mock_text_model.model

        mock_get_text_module.return_value = mock_text_model

        mock_model = Mock()
        mock_model.model = Mock()
        mock_model.model.layers = [Mock() for _ in range(4)]
        mock_model.model.rotary_emb = Mock()
        mock_model.lm_head = Mock()
        # Ensure model doesn't have TEXT_MODULE_ATTRS attributes
        del mock_model.language_model
        del mock_model.text_model
        del mock_model.text_decoder
        del mock_model.model.language_model
        del mock_model.model.text_model
        del mock_model.model.text_decoder

        # Mock virtual stages calculation
        mock_calc_stages.return_value = (2, 1)

        # Mock FQN generation
        mock_generate_fqn.return_value = [
            ["model.embed_tokens", "model.layers.0"],
            ["model.layers.1", "model.norm"],
        ]

        with (
            patch("nemo_automodel.components.distributed.pipelining.functional.PipelineStage"),
            patch(
                "nemo_automodel.components.distributed.pipelining.functional.get_schedule_class"
            ) as mock_get_schedule_class,
            patch("nemo_automodel.components.distributed.pipelining.functional.stage_ids_this_rank") as mock_stage_ids,
            patch("copy.deepcopy") as mock_deepcopy,
        ):
            # Make sure get_schedule_class returns an actual class
            mock_get_schedule_class.return_value = PipelineScheduleSingle

            # Mock stage_ids_this_rank
            mock_stage_ids.return_value = (0,)

            # Mock deepcopy to return a mock with proper structure
            mock_copy = Mock()
            mock_copy.named_children.return_value = []
            mock_deepcopy.return_value = mock_copy

            stages, models = split_model_into_stages(
                mock_model,
                mock_pp_mesh,
                "pp",
                "PipelineScheduleSingle",
                torch.device("cuda:0"),
                layers_per_stage=2,
            )

            # Verify FQN generation was called
            mock_generate_fqn.assert_called_once()

    @patch("nemo_automodel.components.distributed.pipelining.functional.get_text_module")
    @patch("nemo_automodel.components.distributed.pipelining.functional.calculate_virtual_stages")
    @patch("nemo_automodel.components.distributed.pipelining.functional.generate_hf_model_fqn_per_model_part")
    @pytest.mark.parametrize("lm_head_on_top_level", [True, False])
    def test_nested_language_model_structure(
        self, mock_generate_fqn, mock_calc_stages, mock_get_text_module, lm_head_on_top_level
    ):
        """Test split_model_into_stages with nested language_model structure (covers lines 311-318)."""
        mock_pp_mesh = Mock()
        mock_pp_mesh.get_local_rank.return_value = 0
        mock_pp_mesh.size.return_value = 2

        # Create mock text_model with nested .model attribute (like LlamaForCausalLM)
        mock_text_model = Mock()
        mock_text_model.model = Mock()  # Has .model attr -> text_model_has_model_attr=True
        mock_text_model.model.layers = [Mock() for _ in range(4)]
        mock_text_model.rotary_emb = Mock()

        mock_get_text_module.return_value = mock_text_model

        # Create model with language_model attribute (triggers nested path)
        mock_model = Mock()
        mock_model.model = Mock()
        mock_model.model.language_model = mock_text_model  # TEXT_MODULE_ATTRS match

        # Configure lm_head location
        if lm_head_on_top_level:
            mock_model.lm_head = Mock()
            del mock_text_model.lm_head
        else:
            mock_text_model.lm_head = Mock()
            del mock_model.lm_head

        # Remove other TEXT_MODULE_ATTRS to ensure language_model is matched
        del mock_model.text_model
        del mock_model.text_decoder
        del mock_model.model.text_model
        del mock_model.model.text_decoder

        mock_calc_stages.return_value = (2, 1)
        mock_generate_fqn.return_value = [
            ["model.language_model.model.embed_tokens", "model.language_model.model.layers.0"],
            ["model.language_model.model.layers.1", "model.language_model.model.norm"],
        ]

        with (
            patch("nemo_automodel.components.distributed.pipelining.functional.PipelineStage"),
            patch(
                "nemo_automodel.components.distributed.pipelining.functional.get_schedule_class"
            ) as mock_get_schedule,
            patch("nemo_automodel.components.distributed.pipelining.functional.stage_ids_this_rank") as mock_stage_ids,
            patch("copy.deepcopy") as mock_deepcopy,
        ):
            mock_get_schedule.return_value = PipelineScheduleSingle
            mock_stage_ids.return_value = (0,)
            mock_copy = Mock()
            mock_copy.named_children.return_value = []
            mock_deepcopy.return_value = mock_copy

            stages, models = split_model_into_stages(
                mock_model,
                mock_pp_mesh,
                "pp",
                "PipelineScheduleSingle",
                torch.device("cuda:0"),
                layers_per_stage=2,
            )

            # Verify generate_fqn was called with correct parameters for nested model
            call_kwargs = mock_generate_fqn.call_args[1]
            assert call_kwargs["include_multimodal_encoders"] is False
            assert any("model." in fqn for fqn in call_kwargs["extra_module_fqns"])
            if lm_head_on_top_level:
                assert call_kwargs["lm_head_fqn"] == "lm_head"
            else:
                assert "language_model.lm_head" in call_kwargs["lm_head_fqn"]


@pytest.fixture
def one_rank_gloo_group() -> Iterator[None]:
    """Initialize a one-rank Gloo process group and destroy it after the test."""
    torch.distributed.init_process_group("gloo", rank=0, world_size=1, store=torch.distributed.HashStore())
    try:
        yield
    finally:
        torch.distributed.destroy_process_group()


class _StepRecordingSchedule(PipelineScheduleSingle):
    """Schedule stub that records the keyword arguments its ``step()`` receives."""

    def __init__(self, *args, **kwargs):
        self.step_kwargs = []

    def step(self, **kwargs: bool) -> None:
        self.step_kwargs.append(kwargs)

    def _step_microbatches(self, *args, **kwargs):
        pass


class TestBuildPipelineSchedule:
    """Test build_pipeline_schedule function."""

    @pytest.mark.cpu_only
    # 1F1B runs PipelineScheduleSingle.step(); interleaved 1F1B runs PipelineScheduleMulti.step().
    @pytest.mark.parametrize("schedule_name", ["1f1b", "interleaved1f1b"])
    def test_last_stage_outputs_are_not_kept_or_returned_by_default(
        self, one_rank_gloo_group: None, schedule_name: str
    ) -> None:
        # One stage on one rank is both the first and the last stage.
        model = torch.nn.Linear(4, 6)
        stage = PipelineStage(model, stage_index=0, num_stages=1, device=torch.device("cpu"))
        schedule = build_pipeline_schedule(
            pipeline_parallel_schedule_csv=None,
            pipeline_parallel_schedule=schedule_name,
            microbatch_size=2,
            local_batch_size=8,
            stages=[stage],
            loss_fn=torch.nn.MSELoss(),
        )
        inputs = torch.randn(8, 4)
        target = torch.randn(8, 6)

        for run in (schedule.step, schedule.eval):
            losses = []
            assert run(inputs, target=target, losses=losses) is None
            assert stage.output_chunks == []
            assert len(losses) == 4

        merged = schedule.step(inputs, target=target, losses=[], return_outputs=True)
        assert len(stage.output_chunks) == 4
        torch.testing.assert_close(merged, model(inputs))

    @pytest.mark.cpu_only
    @pytest.mark.parametrize(
        ("call_kwargs", "received_kwargs"),
        [
            ({}, {"return_outputs": False}),
            ({"return_outputs": True}, {"return_outputs": True}),
        ],
    )
    def test_step_return_outputs_default(
        self,
        call_kwargs: dict[str, bool],
        received_kwargs: dict[str, bool],
    ) -> None:
        with patch(
            "nemo_automodel.components.distributed.pipelining.functional.get_schedule_class",
            return_value=_StepRecordingSchedule,
        ):
            schedule = build_pipeline_schedule(
                pipeline_parallel_schedule_csv=None,
                pipeline_parallel_schedule="1f1b",
                microbatch_size=2,
                local_batch_size=8,
                stages=[Mock()],
                loss_fn=Mock(),
            )

        schedule.step(**call_kwargs)

        assert schedule.step_kwargs == [received_kwargs]

    @patch("nemo_automodel.components.distributed.pipelining.functional.get_schedule_class")
    def test_build_schedule_single(self, mock_get_schedule):
        # Create a mock schedule class that properly inherits from PipelineScheduleSingle
        class MockScheduleSingle(PipelineScheduleSingle):
            def __init__(self, *args, **kwargs):
                self.stage = args[0] if args else None
                self.n_microbatches = kwargs.get("n_microbatches", 0)
                self.loss_fn = kwargs.get("loss_fn", None)

            def _step_microbatches(self, *args, **kwargs):
                # Mock implementation of abstract method
                pass

        mock_get_schedule.return_value = MockScheduleSingle

        # Mock stages
        mock_stage = Mock()
        stages = [mock_stage]

        # Mock loss function
        loss_fn = Mock()

        # Call function
        schedule = build_pipeline_schedule(
            pipeline_parallel_schedule_csv=None,
            pipeline_parallel_schedule="PipelineScheduleSingle",
            microbatch_size=2,
            local_batch_size=8,
            stages=stages,
            loss_fn=loss_fn,
        )

        # Verify schedule was created correctly
        assert isinstance(schedule, MockScheduleSingle)
        assert schedule.stage == mock_stage
        assert schedule.n_microbatches == 4
        assert schedule.loss_fn == loss_fn

    @patch("nemo_automodel.components.distributed.pipelining.functional.get_schedule_class")
    def test_build_schedule_multi(self, mock_get_schedule):
        # Create a mock schedule class that properly inherits from PipelineScheduleMulti
        class MockScheduleMulti(PipelineScheduleMulti):
            def __init__(self, *args, **kwargs):
                self.stages = args[0] if args else None
                self.n_microbatches = kwargs.get("n_microbatches", 0)
                self.loss_fn = kwargs.get("loss_fn", None)

        mock_get_schedule.return_value = MockScheduleMulti

        # Mock stages
        stages = [Mock(), Mock()]

        # Mock loss function
        loss_fn = Mock()

        # Call function
        schedule = build_pipeline_schedule(
            pipeline_parallel_schedule_csv=None,
            pipeline_parallel_schedule="PipelineScheduleMulti",
            microbatch_size=2,
            local_batch_size=8,
            stages=stages,
            loss_fn=loss_fn,
        )

        # Verify schedule was created correctly
        assert isinstance(schedule, MockScheduleMulti)
        assert schedule.stages == stages
        assert schedule.n_microbatches == 4
        assert schedule.loss_fn == loss_fn

    def test_invalid_batch_size(self):
        # Test when batch size not divisible by microbatch size
        with pytest.raises(ValueError, match="must be divisible by"):
            build_pipeline_schedule(
                pipeline_parallel_schedule_csv=None,
                pipeline_parallel_schedule="PipelineScheduleSingle",
                microbatch_size=3,
                local_batch_size=8,
                stages=[Mock()],
                loss_fn=Mock(),
            )

    @patch("os.path.isfile")
    def test_csv_schedule(self, mock_isfile):
        # Mock file exists
        mock_isfile.return_value = True

        # Create a mock _PipelineScheduleRuntime class that can be used with issubclass
        class MockPipelineScheduleRuntime:
            def __init__(self, *args, **kwargs):
                self.stage = args[0] if args else None
                self.n_microbatches = kwargs.get("n_microbatches", 0)
                self.loss_fn = kwargs.get("loss_fn", None)
                self._load_csv = Mock()
                self.step = Mock()
                self._mock_instance = self  # Store reference for assertions

        # Patch _PipelineScheduleRuntime with our mock class
        with patch(
            "nemo_automodel.components.distributed.pipelining.functional._PipelineScheduleRuntime",
            MockPipelineScheduleRuntime,
        ):
            # Call with CSV
            schedule = build_pipeline_schedule(
                pipeline_parallel_schedule_csv="/path/to/schedule.csv",
                pipeline_parallel_schedule=None,
                microbatch_size=2,
                local_batch_size=8,
                stages=[Mock()],
                loss_fn=Mock(),
            )

            # Verify CSV was loaded
            schedule._load_csv.assert_called_once_with("/path/to/schedule.csv")
            assert isinstance(schedule, MockPipelineScheduleRuntime)

    def test_csv_file_not_found(self):
        with patch("os.path.isfile", return_value=False):
            with pytest.raises(FileNotFoundError):
                build_pipeline_schedule(
                    pipeline_parallel_schedule_csv="/nonexistent/file.csv",
                    pipeline_parallel_schedule=None,
                    microbatch_size=2,
                    local_batch_size=8,
                    stages=[Mock()],
                    loss_fn=Mock(),
                )


class TestPipelineModel:
    """Test pipeline_model function."""

    @patch("nemo_automodel.components.distributed.pipelining.functional.split_model_into_stages")
    @patch("nemo_automodel.components.distributed.pipelining.functional.build_pipeline_schedule")
    def test_basic_pipeline_model(self, mock_build_schedule, mock_split_stages):
        # Setup mocks
        mock_world_mesh = MagicMock()
        mock_pp_mesh = Mock()
        mock_pp_mesh.size.return_value = 2
        mock_world_mesh.__getitem__.return_value = mock_pp_mesh

        mock_moe_mesh = Mock()

        # Mock model
        mock_model = Mock()

        # Mock split_model_into_stages return
        mock_stage1 = Mock()
        mock_stage1.is_first = True
        mock_stage1.is_last = False
        mock_stage1.submod = Mock()

        mock_stage2 = Mock()
        mock_stage2.is_first = False
        mock_stage2.is_last = True
        mock_stage2.submod = Mock()

        mock_model1 = Mock()
        mock_model2 = Mock()

        mock_split_stages.return_value = ([mock_stage1, mock_stage2], [mock_model1, mock_model2])

        # Mock schedule
        mock_schedule = Mock()
        mock_build_schedule.return_value = mock_schedule

        # Call function
        schedule, models, has_first, has_last, stages = pipeline_model(
            model=mock_model,
            world_mesh=mock_world_mesh,
            moe_mesh=mock_moe_mesh,
            pp_axis_name="pp",
            dp_axis_names=("dp",),
            layers_per_stage=4,
            pipeline_parallel_schedule_csv=None,
            pipeline_parallel_schedule="PipelineScheduleSingle",
            microbatch_size=2,
            local_batch_size=8,
            device=torch.device("cuda:0"),
            loss_fn=Mock(),
        )

        assert schedule == mock_schedule
        assert models == [mock_model1, mock_model2]
        assert has_first is True
        assert has_last is True
        assert stages == [mock_stage1, mock_stage2]

    def test_pipeline_size_validation(self):
        # Test assertion when pp_size <= 1
        mock_world_mesh = MagicMock()
        mock_pp_mesh = Mock()
        mock_pp_mesh.size.return_value = 1
        mock_world_mesh.__getitem__.return_value = mock_pp_mesh

        with pytest.raises(AssertionError):
            pipeline_model(
                model=Mock(),
                world_mesh=mock_world_mesh,
                moe_mesh=Mock(),
                pp_axis_name="pp",
                dp_axis_names=("dp",),
                layers_per_stage=4,
                pipeline_parallel_schedule_csv=None,
                pipeline_parallel_schedule="PipelineScheduleSingle",
                microbatch_size=2,
                local_batch_size=8,
                device=torch.device("cuda:0"),
            )

    @patch("nemo_automodel.components.distributed.pipelining.functional.split_model_into_stages")
    @patch("nemo_automodel.components.distributed.pipelining.functional.build_pipeline_schedule")
    def test_with_parallelization_fn(self, mock_build_schedule, mock_split_stages):
        # Setup mocks
        mock_world_mesh = MagicMock()
        mock_pp_mesh = Mock()
        mock_pp_mesh.size.return_value = 2
        mock_world_mesh.__getitem__.return_value = mock_pp_mesh

        # Mock parallelization function
        mock_parallelize_fn = Mock()

        # Mock stages and models
        mock_stage = Mock()
        mock_stage.is_first = True
        mock_stage.is_last = False
        mock_stage.submod = Mock()

        mock_model = Mock()
        mock_split_stages.return_value = ([mock_stage], [mock_model])

        # Call with parallelization
        pipeline_model(
            model=Mock(),
            world_mesh=mock_world_mesh,
            moe_mesh=Mock(),
            pp_axis_name="pp",
            dp_axis_names=("dp",),
            layers_per_stage=4,
            pipeline_parallel_schedule_csv=None,
            pipeline_parallel_schedule="PipelineScheduleSingle",
            microbatch_size=2,
            local_batch_size=8,
            device=torch.device("cuda:0"),
            parallelize_fn=mock_parallelize_fn,
        )

        # Verify parallelize_fn was called
        mock_parallelize_fn.assert_called_once()
        call_kwargs = mock_parallelize_fn.call_args[1]
        assert call_kwargs["dp_axis_names"] == ("dp",)


class TestPrecomputeStageShapes:
    """Test _precompute_stage_shapes function."""

    def _make_stage(self, is_first, is_last, has_lm_head, param_dtype=torch.bfloat16):
        """Create a mock stage that mimics PipelineStage attributes."""
        stage = Mock()
        stage.is_first = is_first
        stage.is_last = is_last
        stage.inputs_meta = None
        stage._outputs_meta = None

        # Build a minimal submod with parameters of the right dtype
        submod = Mock()
        param = torch.empty(1, dtype=param_dtype)
        submod.parameters.return_value = iter([param])
        if has_lm_head:
            submod.lm_head = Mock()
        else:
            submod.lm_head = None
        stage.submod = submod
        return stage

    def _make_config(self, hidden_size=64, vocab_size=128):
        import types

        return types.SimpleNamespace(hidden_size=hidden_size, vocab_size=vocab_size)

    def test_sets_static_metadata_for_new_pipeline_stage_api(self, monkeypatch):
        """New PipelineStage stores static metadata in _user_meta."""
        stage_module = __import__("torch.distributed.pipelining.stage", fromlist=["extract_tensor_metas"])

        def extract_tensor_metas(tensors):
            return tuple(
                types.SimpleNamespace(shape=tensor.shape, dtype=tensor.dtype, requires_grad=tensor.requires_grad)
                for tensor in tensors
            )

        monkeypatch.setattr(stage_module, "extract_tensor_metas", extract_tensor_metas, raising=False)
        stage = types.SimpleNamespace(_user_meta=types.SimpleNamespace(inputs=None, outputs=None))
        inputs = (
            torch.empty(2, 16, device="meta", dtype=torch.long),
            torch.empty(2, 16, 64, device="meta", dtype=torch.bfloat16),
        )
        outputs = (torch.empty(2, 16, 64, device="meta", dtype=torch.bfloat16),)

        _set_stage_metas(stage, inputs, outputs)

        assert stage._user_meta.inputs[0].requires_grad is False
        assert stage._user_meta.inputs[1].requires_grad is True
        assert stage._user_meta.outputs[0].requires_grad is True

    @pytest.mark.parametrize("reset", [False, True])
    def test_unsupported_pipeline_stage_api_uses_dynamic_metadata_inference(self, reset):
        """PipelineStage APIs without a static metadata hook retain the dynamic fallback."""

        class _Submod:
            pass

        stage = types.SimpleNamespace(is_first=True, submod=_Submod())
        config = self._make_config(hidden_size=64, vocab_size=128)

        if reset:
            num_tokens = reset_pp_stage_shapes(types.SimpleNamespace(), [stage], config, microbatch_size=2, seq_len=16)
        else:
            num_tokens = _precompute_stage_shapes([stage], config, microbatch_size=2, seq_len=16)

        assert num_tokens == 32
        assert not hasattr(stage, "inputs_meta")
        assert not hasattr(stage, "_outputs_meta")

    def test_first_stage_shapes(self):
        """First stage input should be [mb, seq_len] int64, output [mb, seq_len, hidden]."""
        stage = self._make_stage(is_first=True, is_last=False, has_lm_head=False)
        config = self._make_config(hidden_size=64, vocab_size=128)

        _precompute_stage_shapes([stage], config, microbatch_size=2, seq_len=16)

        # inputs_meta: input_ids [mb, seq_len] long
        stage_inputs = stage.inputs_meta
        assert len(stage_inputs) == 1
        assert stage_inputs[0].shape == (2, 16)
        assert stage_inputs[0].dtype == torch.long

        # outputs_meta: hidden_states [mb, seq_len, hidden]
        out_call = stage._configure_outputs_meta.call_args[0][0]
        assert len(out_call) == 1
        assert out_call[0].shape == (2, 16, 64)
        assert out_call[0].dtype == torch.bfloat16

    @pytest.mark.parametrize("reset", [False, True])
    def test_empty_stages_return_global_token_fallback(self, reset):
        config = self._make_config()
        if reset:
            num_tokens = reset_pp_stage_shapes(types.SimpleNamespace(), [], config, 3, 17)
        else:
            num_tokens = _precompute_stage_shapes([], config, 3, 17)
        assert num_tokens == 51

    @pytest.mark.parametrize("reset", [False, True])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_returns_maximum_local_stage_token_count(self, reset, reverse):
        class LocalStageModel(torch.nn.Module):
            def __init__(self, shape):
                super().__init__()
                self.shape = shape

            def get_pipeline_stage_metas(self, **kwargs):
                output = torch.empty(self.shape, device="meta", dtype=kwargs["dtype"])
                return (output,), (output,)

        # Include ordinary batch-major and hyper-connection layouts. The maximum
        # (18) differs from the first/last value, their sum, and the global count.
        shapes = [(2, 3, 64), (2, 9, 4, 64), (2, 5, 64)]
        if reverse:
            shapes.reverse()
        stages = [
            types.SimpleNamespace(is_first=False, submod=LocalStageModel(shape), _configure_outputs_meta=Mock())
            for shape in shapes
        ]
        config = self._make_config()
        if reset:
            num_tokens = reset_pp_stage_shapes(types.SimpleNamespace(), stages, config, 2, 32)
        else:
            num_tokens = _precompute_stage_shapes(stages, config, 2, 32)
        assert num_tokens == 18
    def test_packed_thd_stage_shapes_omit_batch_axis(self):
        stages = [
            self._make_stage(is_first=True, is_last=False, has_lm_head=False),
            self._make_stage(is_first=False, is_last=True, has_lm_head=True),
        ]
        config = self._make_config(hidden_size=64, vocab_size=128)

        _precompute_stage_shapes(
            stages,
            config,
            microbatch_size=1,
            seq_len=8192,
            packed_sequence=True,
        )

        # Stage0's declared input keeps the singleton batch axis: the schedule's
        # TensorChunkSpec(0) slices [num_chunks, T] on dim 0 before the model's
        # own THD squeeze, so PipelineStage's runtime validation sees [1, T].
        assert stages[0].inputs_meta[0].shape == (1, 8192)
        # Inter-stage activations are flat [T, H].
        first_output = stages[0]._configure_outputs_meta.call_args[0][0]
        assert first_output[0].shape == (8192, 64)
        assert stages[1].inputs_meta[0].shape == (8192, 64)
        last_output = stages[1]._configure_outputs_meta.call_args[0][0]
        assert last_output[0].shape == (8192, 128)

    def test_middle_stage_shapes(self):
        """Middle stage input/output should be [mb, seq_len, hidden]."""
        stage = self._make_stage(is_first=False, is_last=False, has_lm_head=False)
        config = self._make_config(hidden_size=64, vocab_size=128)

        _precompute_stage_shapes([stage], config, microbatch_size=4, seq_len=32)

        # inputs_meta: hidden_states [mb, seq_len, hidden]
        assert stage.inputs_meta[0].shape == (4, 32, 64)
        assert stage.inputs_meta[0].dtype == torch.bfloat16

        # outputs_meta: hidden_states [mb, seq_len, hidden]
        out_call = stage._configure_outputs_meta.call_args[0][0]
        assert out_call[0].shape == (4, 32, 64)

    def test_last_stage_with_lm_head(self):
        """Last stage with lm_head should output [mb, seq_len, vocab_size]."""
        stage = self._make_stage(is_first=False, is_last=True, has_lm_head=True)
        config = self._make_config(hidden_size=64, vocab_size=128)

        _precompute_stage_shapes([stage], config, microbatch_size=2, seq_len=16)

        # inputs_meta: hidden_states
        assert stage.inputs_meta[0].shape == (2, 16, 64)

        # outputs_meta: logits [mb, seq_len, vocab_size]
        out_call = stage._configure_outputs_meta.call_args[0][0]
        assert out_call[0].shape == (2, 16, 128)
        assert out_call[0].dtype == torch.bfloat16

    def test_last_stage_declares_the_head_logits_dtype(self):
        """An LMHead with a logits_dtype returns logits in it, so the stage must declare that dtype."""
        stage = self._make_stage(is_first=False, is_last=True, has_lm_head=True)
        stage.submod.lm_head.logits_dtype = torch.float32
        config = self._make_config(hidden_size=64, vocab_size=128)

        _precompute_stage_shapes([stage], config, microbatch_size=2, seq_len=16)

        assert stage.inputs_meta[0].dtype == torch.bfloat16
        out_call = stage._configure_outputs_meta.call_args[0][0]
        assert out_call[0].shape == (2, 16, 128)
        assert out_call[0].dtype == torch.float32

    def test_last_stage_without_lm_head(self):
        """Last stage without lm_head should output [mb, seq_len, hidden]."""
        stage = self._make_stage(is_first=False, is_last=True, has_lm_head=False)
        config = self._make_config(hidden_size=64, vocab_size=128)

        _precompute_stage_shapes([stage], config, microbatch_size=2, seq_len=16)

        out_call = stage._configure_outputs_meta.call_args[0][0]
        assert out_call[0].shape == (2, 16, 64)

    def test_last_stage_fused_ce_emits_hidden_states(self):
        """Fused-CE last stage keeps lm_head but skips its projection, so its
        output is [mb, seq_len, hidden] rather than [mb, seq_len, vocab]."""
        stage = self._make_stage(is_first=False, is_last=True, has_lm_head=True)
        stage.submod._pp_return_hidden_states = True
        config = self._make_config(hidden_size=64, vocab_size=128)

        _precompute_stage_shapes([stage], config, microbatch_size=2, seq_len=16)

        out_call = stage._configure_outputs_meta.call_args[0][0]
        # Last dim is hidden (64), not vocab (128): the flag skips the lm_head projection
        assert out_call[0].shape == (2, 16, 64)

    def test_multi_stage_pipeline(self):
        """Test with 3 stages (first, middle, last with lm_head)."""
        stages = [
            self._make_stage(is_first=True, is_last=False, has_lm_head=False),
            self._make_stage(is_first=False, is_last=False, has_lm_head=False),
            self._make_stage(is_first=False, is_last=True, has_lm_head=True),
        ]
        config = self._make_config(hidden_size=128, vocab_size=256)

        _precompute_stage_shapes(stages, config, microbatch_size=1, seq_len=64)

        # Stage 0: input_ids → hidden_states
        assert stages[0].inputs_meta[0].shape == (1, 64)
        assert stages[0].inputs_meta[0].dtype == torch.long

        # Stage 1: hidden_states → hidden_states
        assert stages[1].inputs_meta[0].shape == (1, 64, 128)
        assert stages[1].inputs_meta[0].dtype == torch.bfloat16

        # Stage 2: hidden_states → logits
        assert stages[2].inputs_meta[0].shape == (1, 64, 128)
        out_call = stages[2]._configure_outputs_meta.call_args[0][0]
        assert out_call[0].shape == (1, 64, 256)

    def test_dtype_inference_from_params(self):
        """Test that model dtype is inferred from stage parameters."""
        stage = self._make_stage(is_first=False, is_last=False, has_lm_head=False, param_dtype=torch.float16)
        config = self._make_config(hidden_size=64, vocab_size=128)

        _precompute_stage_shapes([stage], config, microbatch_size=2, seq_len=16)

        assert stage.inputs_meta[0].dtype == torch.float16

    def test_all_meta_device(self):
        """All precomputed tensors should be on meta device."""
        stage = self._make_stage(is_first=True, is_last=False, has_lm_head=False)
        config = self._make_config()

        _precompute_stage_shapes([stage], config, microbatch_size=2, seq_len=16)

        assert stage.inputs_meta[0].device.type == "meta"
        out_call = stage._configure_outputs_meta.call_args[0][0]
        assert out_call[0].device.type == "meta"

    def test_vl_composite_config_fallback(self):
        """VL composite configs (no hidden_size on root) should fall back to text_config."""
        import types

        text_config = types.SimpleNamespace(hidden_size=64, vocab_size=128)
        vl_config = types.SimpleNamespace(text_config=text_config)

        stage = self._make_stage(is_first=True, is_last=False, has_lm_head=False)
        _precompute_stage_shapes([stage], vl_config, microbatch_size=2, seq_len=16)

        out_call = stage._configure_outputs_meta.call_args[0][0]
        assert out_call[0].shape == (2, 16, 64)

    @patch("nemo_automodel.components.distributed.pipelining.functional._warmup_pipeline_stage_neighbors")
    @patch("nemo_automodel.components.distributed.pipelining.functional.split_model_into_stages")
    @patch("nemo_automodel.components.distributed.pipelining.functional.build_pipeline_schedule")
    def test_pipeline_model_with_seq_len(self, mock_build_schedule, mock_split_stages, mock_warmup_neighbors):
        """Test that pipeline_model calls _precompute_stage_shapes when seq_len is provided."""
        mock_world_mesh = MagicMock()
        mock_pp_mesh = Mock()
        mock_pp_mesh.size.return_value = 2
        mock_world_mesh.__getitem__.return_value = mock_pp_mesh

        mock_model = Mock()
        mock_model.config = self._make_config(hidden_size=64, vocab_size=128)

        mock_stage1 = self._make_stage(is_first=True, is_last=False, has_lm_head=False)
        mock_stage2 = self._make_stage(is_first=False, is_last=True, has_lm_head=True)
        mock_split_stages.return_value = ([mock_stage1, mock_stage2], [Mock(), Mock()])
        mock_build_schedule.return_value = Mock()

        pipeline_model(
            model=mock_model,
            world_mesh=mock_world_mesh,
            moe_mesh=Mock(),
            pp_axis_name="pp",
            dp_axis_names=("dp",),
            layers_per_stage=4,
            pipeline_parallel_schedule_csv=None,
            pipeline_parallel_schedule="PipelineScheduleSingle",
            microbatch_size=2,
            local_batch_size=8,
            device=torch.device("cuda:0"),
            seq_len=16,
        )

        # Verify shapes were precomputed
        assert mock_stage1.inputs_meta is not None
        assert mock_stage1.inputs_meta[0].shape == (2, 16)  # input_ids for first stage
        assert mock_stage2.inputs_meta is not None
        assert mock_stage2.inputs_meta[0].shape == (2, 16, 64)  # hidden_states
        mock_warmup_neighbors.assert_called_once_with(mock_stage1)

    @patch("nemo_automodel.components.distributed.pipelining.functional.split_model_into_stages")
    @patch("nemo_automodel.components.distributed.pipelining.functional.build_pipeline_schedule")
    def test_pipeline_model_without_seq_len(self, mock_build_schedule, mock_split_stages):
        """Test that pipeline_model skips precomputation when seq_len is None."""
        mock_world_mesh = MagicMock()
        mock_pp_mesh = Mock()
        mock_pp_mesh.size.return_value = 2
        mock_world_mesh.__getitem__.return_value = mock_pp_mesh

        mock_stage = Mock()
        mock_stage.is_first = True
        mock_stage.is_last = True
        mock_stage.inputs_meta = None
        mock_stage.submod = Mock()

        mock_split_stages.return_value = ([mock_stage], [Mock()])
        mock_build_schedule.return_value = Mock()

        pipeline_model(
            model=Mock(),
            world_mesh=mock_world_mesh,
            moe_mesh=Mock(),
            pp_axis_name="pp",
            dp_axis_names=("dp",),
            layers_per_stage=4,
            pipeline_parallel_schedule_csv=None,
            pipeline_parallel_schedule="PipelineScheduleSingle",
            microbatch_size=2,
            local_batch_size=8,
            device=torch.device("cuda:0"),
            # seq_len not provided — should skip precomputation
        )

        # inputs_meta should remain None (serial shape inference at runtime)
        assert mock_stage.inputs_meta is None


@pytest.mark.skipif(
    not hasattr(importlib.import_module("torch.distributed.pipelining._utils"), "InferenceMode"),
    reason="requires the torch>=2.12 pipelining InferenceMode internals",
)
class TestStaticPipelineStageMetadata:
    """Test the Torch 2.12 static metadata warm-up compatibility path."""

    @pytest.mark.parametrize(
        ("group_rank", "send_peers", "recv_peers"),
        [(0, [1, 3], [1, 3]), (1, [0, 2], [0, 2])],
    )
    @patch("nemo_automodel.components.distributed.pipelining.functional.time.sleep")
    @patch("torch.cuda.device_count", return_value=8)
    @patch("torch.distributed.get_process_group_ranks", return_value=[8, 72, 136, 200])
    @patch("torch.distributed.pipelining._utils.InferenceMode.needs_dynamic", return_value=False)
    @patch("torch.cuda.synchronize")
    @patch("torch.distributed.irecv")
    @patch("torch.distributed.isend")
    def test_warms_neighbor_communicators(
        self,
        isend,
        irecv,
        synchronize,
        _needs_dynamic,
        _get_group_ranks,
        _device_count,
        sleep,
        group_rank,
        send_peers,
        recv_peers,
    ):
        from torch.distributed.pipelining._utils import InferenceMode

        class Schedule:
            _has_backward = True

            def _warmup_p2p(self):
                raise AssertionError("native Torch 2.12 warm-up should be replaced")

        class Stage:
            _user_meta = object()
            _inference_mode = None
            device = torch.device("cpu")
            group = Mock()
            group_size = 4

        Stage.group.rank.return_value = group_rank
        schedule = Schedule()
        stages = [Stage(), Stage()]

        _warmup_pipeline_stage_neighbors(stages[0])
        _use_static_pipeline_stage_metadata(schedule, stages)
        schedule._warmup_p2p(stages, has_backward=True, p2p_done=False)

        assert all(stage._inference_mode == InferenceMode.STATIC for stage in stages)
        assert [mock_call.kwargs["group_dst"] for mock_call in isend.call_args_list] == send_peers
        assert [mock_call.kwargs["group_src"] for mock_call in irecv.call_args_list] == recv_peers
        assert all(mock_call.kwargs["group"] is stages[0].group for mock_call in isend.call_args_list)
        assert all(mock_call.kwargs["group"] is stages[0].group for mock_call in irecv.call_args_list)
        assert isend.return_value.wait.call_count == len(send_peers)
        assert irecv.return_value.wait.call_count == len(recv_peers)
        synchronize.assert_called_once_with(stages[0].device)
        sleep.assert_called_once_with(2)

    @patch("torch.distributed.pipelining._utils.InferenceMode.needs_dynamic", return_value=True)
    def test_keeps_native_warmup_for_dynamic_metadata(self, _needs_dynamic):
        class Schedule:
            _has_backward = True

            def _warmup_p2p(self):
                return "native"

        class Stage:
            _user_meta = object()

        schedule = Schedule()
        original_warmup = schedule._warmup_p2p

        _use_static_pipeline_stage_metadata(schedule, [Stage()])

        assert schedule._warmup_p2p == original_warmup


class TestGetHiddenAndVocabSize:
    """Test _get_hidden_and_vocab_size helper."""

    def _make_config(self, hidden_size=None, vocab_size=None, text_config=None):
        import types

        cfg = types.SimpleNamespace()
        if hidden_size is not None:
            cfg.hidden_size = hidden_size
        if vocab_size is not None:
            cfg.vocab_size = vocab_size
        if text_config is not None:
            cfg.text_config = text_config
        return cfg

    def test_flat_config(self):
        """LLM-style config with hidden_size and vocab_size at top level."""
        cfg = self._make_config(hidden_size=4096, vocab_size=32000)
        h, v = _get_hidden_and_vocab_size(cfg)
        assert h == 4096
        assert v == 32000

    def test_nested_text_config(self):
        """VLM-style config where sizes live under text_config."""
        import types

        text_cfg = types.SimpleNamespace(hidden_size=2048, vocab_size=128256)
        cfg = self._make_config(text_config=text_cfg)
        h, v = _get_hidden_and_vocab_size(cfg)
        assert h == 2048
        assert v == 128256

    def test_partial_nested_config(self):
        """Top-level hidden_size with vocab_size only in text_config."""
        import types

        text_cfg = types.SimpleNamespace(vocab_size=50000)
        cfg = self._make_config(hidden_size=1024, text_config=text_cfg)
        h, v = _get_hidden_and_vocab_size(cfg)
        assert h == 1024
        assert v == 50000

    def test_top_level_takes_precedence(self):
        """When both top-level and text_config have values, top-level wins."""
        import types

        text_cfg = types.SimpleNamespace(hidden_size=999, vocab_size=999)
        cfg = self._make_config(hidden_size=4096, vocab_size=32000, text_config=text_cfg)
        h, v = _get_hidden_and_vocab_size(cfg)
        assert h == 4096
        assert v == 32000

    def test_missing_hidden_size_raises(self):
        """Should raise ValueError when hidden_size cannot be found."""
        cfg = self._make_config(vocab_size=32000)
        with pytest.raises(ValueError, match="Cannot determine hidden_size"):
            _get_hidden_and_vocab_size(cfg)

    def test_missing_vocab_size_raises(self):
        """Should raise ValueError when vocab_size cannot be found."""
        cfg = self._make_config(hidden_size=4096)
        with pytest.raises(ValueError, match="Cannot determine vocab_size"):
            _get_hidden_and_vocab_size(cfg)

    def test_both_missing_raises(self):
        """Should raise ValueError when both are missing and no text_config."""
        import types

        cfg = types.SimpleNamespace()
        with pytest.raises(ValueError, match="Cannot determine hidden_size"):
            _get_hidden_and_vocab_size(cfg)

    def test_text_config_missing_both_raises(self):
        """text_config exists but doesn't have the attributes either."""
        import types

        text_cfg = types.SimpleNamespace()
        cfg = self._make_config(text_config=text_cfg)
        with pytest.raises(ValueError, match="Cannot determine hidden_size"):
            _get_hidden_and_vocab_size(cfg)


class TestResetPpStageShapes:
    """Test reset_pp_stage_shapes function."""

    def _make_stage(self, is_first, is_last, has_lm_head, param_dtype=torch.bfloat16):
        """Create a mock stage that mimics PipelineStage attributes."""
        stage = Mock()
        stage.is_first = is_first
        stage.is_last = is_last
        stage.inputs_meta = None
        stage._outputs_meta = None
        stage.args_recv_info = {"some_key": "some_val"}
        stage.grad_recv_info = {"grad_key": "grad_val"}
        stage.grad_send_info = Mock()

        submod = Mock()
        param = torch.empty(1, dtype=param_dtype)
        submod.parameters.return_value = iter([param])
        if has_lm_head:
            submod.lm_head = Mock()
        else:
            submod.lm_head = None
        stage.submod = submod
        return stage

    def _make_config(self, hidden_size=64, vocab_size=128):
        import types

        return types.SimpleNamespace(hidden_size=hidden_size, vocab_size=vocab_size)

    def _make_schedule(self, initialized=True):
        schedule = Mock()
        schedule._stage_forward_initialized = initialized
        schedule._stage_backward_initialized = initialized
        schedule._stages_forward_initialized = initialized
        schedule._stages_backward_initialized = initialized
        return schedule

    def test_clears_stage_state(self):
        """reset should clear _outputs_meta, inputs_meta, and recv/send buffers."""
        stage = self._make_stage(is_first=True, is_last=False, has_lm_head=False)
        # Pre-populate state to simulate a previously-initialized stage
        stage._outputs_meta = (torch.empty(2, 16, 64, device="meta"),)
        stage.inputs_meta = (torch.empty(2, 16, device="meta", dtype=torch.long),)
        schedule = self._make_schedule()
        config = self._make_config()

        reset_pp_stage_shapes(schedule, [stage], config, microbatch_size=2, seq_len=32)

        # After reset, inputs_meta should be set to new shapes (seq_len=32)
        assert stage.inputs_meta[0].shape == (2, 32)
        # _configure_outputs_meta should have been called with new shapes
        stage._configure_outputs_meta.assert_called_once()

    def test_schedule_reinitialized(self):
        """_stages_initialized should be set to False after reset."""
        stage = self._make_stage(is_first=True, is_last=True, has_lm_head=True)
        schedule = self._make_schedule(initialized=True)
        config = self._make_config()

        reset_pp_stage_shapes(schedule, [stage], config, microbatch_size=1, seq_len=64)

        assert schedule._stage_forward_initialized is False
        assert schedule._stage_backward_initialized is False
        assert schedule._stages_forward_initialized is False
        assert schedule._stages_backward_initialized is False

    def test_recv_buffers_cleared(self):
        """args_recv_info, grad_recv_info, grad_send_info should be cleared."""
        stage = self._make_stage(is_first=False, is_last=False, has_lm_head=False)
        schedule = self._make_schedule()
        config = self._make_config()

        reset_pp_stage_shapes(schedule, [stage], config, microbatch_size=2, seq_len=16)

        assert stage.args_recv_info == {}
        assert stage.grad_recv_info == {}
        assert stage.grad_send_info is None

    def test_multi_stage_reset(self):
        """Reset should work across a full 3-stage pipeline."""
        stages = [
            self._make_stage(is_first=True, is_last=False, has_lm_head=False),
            self._make_stage(is_first=False, is_last=False, has_lm_head=False),
            self._make_stage(is_first=False, is_last=True, has_lm_head=True),
        ]
        schedule = self._make_schedule()
        config = self._make_config(hidden_size=128, vocab_size=256)

        reset_pp_stage_shapes(schedule, stages, config, microbatch_size=4, seq_len=64)

        # Stage 0: input_ids [4, 64]
        assert stages[0].inputs_meta[0].shape == (4, 64)
        assert stages[0].inputs_meta[0].dtype == torch.long

        # Stage 1: hidden [4, 64, 128]
        assert stages[1].inputs_meta[0].shape == (4, 64, 128)

        # Stage 2: hidden → logits [4, 64, 256]
        out_call = stages[2]._configure_outputs_meta.call_args[0][0]
        assert out_call[0].shape == (4, 64, 256)

        # All recv/send buffers should be cleared
        for stage in stages:
            assert stage.args_recv_info == {}
            assert stage.grad_recv_info == {}
            assert stage.grad_send_info is None

        assert schedule._stage_forward_initialized is False
        assert schedule._stage_backward_initialized is False
        assert schedule._stages_forward_initialized is False
        assert schedule._stages_backward_initialized is False

    def test_shapes_change_on_new_seq_len(self):
        """Calling reset twice with different seq_lens should produce different shapes."""
        stage = self._make_stage(is_first=True, is_last=False, has_lm_head=False)
        schedule = self._make_schedule()
        config = self._make_config()

        reset_pp_stage_shapes(schedule, [stage], config, microbatch_size=2, seq_len=16)
        assert stage.inputs_meta[0].shape == (2, 16)

        # Reset for new call — need a fresh stage since _configure_outputs_meta tracks calls
        stage2 = self._make_stage(is_first=True, is_last=False, has_lm_head=False)
        schedule2 = self._make_schedule()
        reset_pp_stage_shapes(schedule2, [stage2], config, microbatch_size=2, seq_len=128)
        assert stage2.inputs_meta[0].shape == (2, 128)

    def test_vlm_nested_config(self):
        """reset_pp_stage_shapes should work with VLM-style nested text_config."""
        import types

        text_cfg = types.SimpleNamespace(hidden_size=2048, vocab_size=128256)
        config = types.SimpleNamespace(text_config=text_cfg)

        stage = self._make_stage(is_first=False, is_last=True, has_lm_head=True)
        schedule = self._make_schedule()

        reset_pp_stage_shapes(schedule, [stage], config, microbatch_size=1, seq_len=512)

        # Should use text_config's sizes
        assert stage.inputs_meta[0].shape == (1, 512, 2048)
        out_call = stage._configure_outputs_meta.call_args[0][0]
        assert out_call[0].shape == (1, 512, 128256)


# =============================================================================
# DeepSeek V4: extra hc_mult axis between blocks (4-D inter-stage activations)
# =============================================================================


class TestPrecomputeStageShapesModelHook:
    """Models with non-standard PP tensor contracts can provide their own metas."""

    def test_new_pipeline_api_preserves_value_sensitive_carry_metadata(self, monkeypatch):
        """PyTorch's new metadata API must keep model-declared index-carry tensors static."""
        import torch.nn as nn

        stage_module = __import__("torch.distributed.pipelining.stage", fromlist=["extract_tensor_metas"])

        def extract_tensor_metas(tensors):
            """Capture shape metadata for tensors of arbitrary rank.

            Args:
                tensors: Tensors of shape [...], with arbitrary ranks and no constrained axes.

            Returns:
                Tuple of metadata records preserving each tensor's shape, dtype, and requires-grad state.
            """
            return tuple(
                types.SimpleNamespace(shape=tensor.shape, dtype=tensor.dtype, requires_grad=tensor.requires_grad)
                for tensor in tensors
            )

        monkeypatch.setattr(stage_module, "extract_tensor_metas", extract_tensor_metas, raising=False)

        class _Submod(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_parameter("_dummy", nn.Parameter(torch.empty(1, dtype=torch.bfloat16)))

            def get_pipeline_stage_metas(self, *, is_first, microbatch_size, seq_len, dtype):
                assert not is_first
                hidden = torch.empty(microbatch_size, seq_len, 64, device="meta", dtype=dtype)
                topk_indices = torch.empty(microbatch_size, seq_len, 8, device="meta", dtype=torch.float32)
                return (hidden, topk_indices), (hidden, topk_indices)

        stage = types.SimpleNamespace(
            is_first=False,
            submod=_Submod(),
            _user_meta=types.SimpleNamespace(inputs=None, outputs=None),
        )
        config = types.SimpleNamespace(hidden_size=64, vocab_size=128)

        _precompute_stage_shapes([stage], config, microbatch_size=2, seq_len=16)

        assert [meta.shape for meta in stage._user_meta.inputs] == [(2, 16, 64), (2, 16, 8)]
        assert [meta.dtype for meta in stage._user_meta.inputs] == [torch.bfloat16, torch.float32]
        assert all(meta.requires_grad for meta in stage._user_meta.inputs)
        assert [meta.shape for meta in stage._user_meta.outputs] == [(2, 16, 64), (2, 16, 8)]
        assert all(meta.requires_grad for meta in stage._user_meta.outputs)

    def test_uses_model_supplied_pipeline_stage_metas(self):
        import torch.nn as nn

        class _Submod(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_parameter("_dummy", nn.Parameter(torch.empty(1, dtype=torch.float16)))
                self.calls = []

            def get_pipeline_stage_metas(self, *, is_first, microbatch_size, seq_len, dtype):
                self.calls.append((is_first, microbatch_size, seq_len, dtype))
                inputs = (torch.empty(microbatch_size, seq_len, 3, device="meta", dtype=dtype),)
                outputs = (torch.empty(microbatch_size, seq_len, 5, device="meta", dtype=dtype),)
                return inputs, outputs

        stage = Mock()
        stage.is_first = False
        stage.submod = _Submod()

        config = types.SimpleNamespace(hidden_size=64, vocab_size=128)
        _precompute_stage_shapes([stage], config, microbatch_size=2, seq_len=16)

        assert stage.submod.calls == [(False, 2, 16, torch.float16)]
        assert stage.inputs_meta[0].shape == (2, 16, 3)
        assert stage.inputs_meta[0].dtype == torch.float16
        out = stage._configure_outputs_meta.call_args[0][0]
        assert out[0].shape == (2, 16, 5)
        assert out[0].device.type == "meta"

    def test_non_hook_model_ignores_hc_mult_attribute(self):
        cfg = types.SimpleNamespace(
            model_type="any_nonstandard_model",
            hidden_size=64,
            vocab_size=128,
            hc_mult=4,
        )
        stage = Mock()
        stage.is_first = False
        stage.submod = Mock()
        stage.submod.parameters.return_value = iter(())
        del stage.submod.lm_head

        _precompute_stage_shapes([stage], cfg, microbatch_size=1, seq_len=8)

        assert stage.inputs_meta[0].shape == (1, 8, 64)
        out = stage._configure_outputs_meta.call_args[0][0]
        assert out[0].shape == (1, 8, 64)


# =============================================================================
# Model keep-list customization hook in split_model_into_stages
# =============================================================================


class TestSplitModelIntoStagesKeepListHook:
    """Models can customize the generated PP module keep-list without generic model checks."""

    def _capture_module_names(
        self,
        *,
        with_hook,
        num_stages=2,
    ):
        """Run split_model_into_stages with mocks and return generated keep-lists."""
        import torch.nn as nn

        class _TextModel(nn.Module):
            pass

        text_model = _TextModel()
        text_model.layers = nn.ModuleList([nn.Identity() for _ in range(4)])
        text_model.rotary_emb = nn.Identity()

        class _Wrapper(nn.Module):
            pass

        model = _Wrapper()
        model.model = text_model  # has_model_attr=True, layers_prefix="model."
        model.lm_head = nn.Identity()
        model.config = types.SimpleNamespace(model_type="custom")

        captured = {"hook_args": None, "lists": None}
        if with_hook:

            def customize_pipeline_stage_modules(self, module_names_per_stage, *, layers_prefix, text_model):
                captured["hook_args"] = (layers_prefix, text_model)
                for stage_modules in module_names_per_stage:
                    stage_modules.append(f"{layers_prefix}custom_shared")
                module_names_per_stage[-1].append("custom_last")
                return module_names_per_stage

            model.customize_pipeline_stage_modules = types.MethodType(customize_pipeline_stage_modules, model)

        mock_pp_mesh = Mock()
        mock_pp_mesh.get_local_rank.return_value = 0
        mock_pp_mesh.size.return_value = num_stages

        # Generated FQNs (BEFORE V4 post-processing)
        base_fqns = [
            ["model.embed_tokens", "model.layers.0", "model.layers.1"],
            ["model.layers.2", "model.layers.3", "model.norm", "lm_head"],
        ]

        def generate_side_effect(**kwargs):
            del kwargs
            captured["lists"] = [list(s) for s in base_fqns]
            return captured["lists"]

        with (
            patch(
                "nemo_automodel.components.distributed.pipelining.functional.get_text_module",
                return_value=text_model,
            ),
            patch(
                "nemo_automodel.components.distributed.pipelining.functional.calculate_virtual_stages",
                return_value=(num_stages, 1),
            ),
            patch(
                "nemo_automodel.components.distributed.pipelining.functional.generate_hf_model_fqn_per_model_part",
                side_effect=generate_side_effect,
            ),
            patch("nemo_automodel.components.distributed.pipelining.functional.PipelineStage"),
            patch(
                "nemo_automodel.components.distributed.pipelining.functional.get_schedule_class",
                return_value=PipelineScheduleSingle,
            ),
            patch(
                "nemo_automodel.components.distributed.pipelining.functional.stage_ids_this_rank",
                return_value=(0,),
            ),
            patch("copy.deepcopy") as mock_deepcopy,
        ):
            mock_copy = Mock()
            mock_copy.named_children.return_value = []
            mock_deepcopy.return_value = mock_copy

            with patch(
                "nemo_automodel.components.distributed.pipelining.functional.patch_hf_model_for_pp",
                lambda *a, **kw: None,
            ):
                try:
                    split_model_into_stages(
                        model,
                        mock_pp_mesh,
                        "pp",
                        "PipelineScheduleSingle",
                        torch.device("cpu"),
                        layers_per_stage=2,
                    )
                except Exception:
                    # The build-stages portion needs more scaffolding than we provide;
                    # we only care about keep-list generation/customization.
                    pass

        return captured["lists"], captured["hook_args"]

    def test_model_hook_can_extend_generated_keep_list(self):
        lists, hook_args = self._capture_module_names(with_hook=True)
        assert lists is not None
        assert hook_args is not None
        layers_prefix, text_model = hook_args
        assert layers_prefix == "model."
        assert text_model is not None
        for stage_fqns in lists:
            assert "model.custom_shared" in stage_fqns
        assert "custom_last" in lists[-1]
        assert "custom_last" not in lists[0]

    def test_without_model_hook_keep_list_is_unchanged(self):
        lists, hook_args = self._capture_module_names(with_hook=False)
        assert lists is not None
        assert hook_args is None
        for stage_fqns in lists:
            assert "model.custom_shared" not in stage_fqns
            assert "custom_last" not in stage_fqns


class TestWrapStageForwardToEmitTensor:
    """A PP stage forward must emit tensors, not a HF ModelOutput.

    Regression test for the ``CausalLMOutputWithPast' object has no attribute
    'shape'`` crash: custom ``*ForCausalLM`` forwards return a
    ``CausalLMOutputWithPast`` (fused-linear-CE), but ``torch.distributed.pipelining``
    calls ``.shape`` on each output leaf. The kept outer forward (``_pp_keep_self_forward``
    models, and MoE configs with ``patch_causal_lm_model=False``) must be unwrapped.
    """

    def test_unwraps_model_output_to_logits(self):
        from transformers.modeling_outputs import CausalLMOutputWithPast

        logits = torch.randn(2, 3, 8)

        class FinalStage(torch.nn.Module):
            def forward(self, x, position_ids=None):
                return CausalLMOutputWithPast(logits=logits, hidden_states=None)

        m = FinalStage()
        _wrap_stage_forward_to_emit_tensor(m)
        out = m(torch.randn(2, 3, 8))
        assert isinstance(out, torch.Tensor)
        assert torch.equal(out, logits)

    def test_nonfinal_stage_passthrough_hidden_states(self):
        # lm_head is None on non-final stages -> the forward returns
        # CausalLMOutputWithPast(logits=hidden_states); unwrap must yield that tensor.
        from transformers.modeling_outputs import CausalLMOutputWithPast

        hidden = torch.randn(2, 3, 8)

        class MidStage(torch.nn.Module):
            def forward(self, x):
                return CausalLMOutputWithPast(logits=hidden, hidden_states=None)

        m = MidStage()
        _wrap_stage_forward_to_emit_tensor(m)
        assert torch.equal(m(torch.randn(2, 3, 8)), hidden)

    def test_grad_flows_through_unwrapped_logits(self):
        from transformers.modeling_outputs import CausalLMOutputWithPast

        class FinalStage(torch.nn.Module):
            def forward(self, x):
                return CausalLMOutputWithPast(logits=x * 2, hidden_states=None)

        m = FinalStage()
        _wrap_stage_forward_to_emit_tensor(m)
        x = torch.randn(2, 3, 8, requires_grad=True)
        m(x).sum().backward()
        assert x.grad is not None

    def test_bare_tensor_return_is_unchanged(self):
        # Patched-forward path (create_pipeline_forward_causal_lm) already returns a tensor.
        class TensorStage(torch.nn.Module):
            def forward(self, x):
                return x + 1

        m = TensorStage()
        _wrap_stage_forward_to_emit_tensor(m)
        x = torch.randn(2, 3, 8)
        assert torch.equal(m(x), x + 1)

    def test_tuple_return_is_preserved(self):
        # MTP last stage emits (logits, *mtp_per_depth_h, seq_idx); must not be unwrapped.
        class TupleStage(torch.nn.Module):
            def forward(self, x):
                return (x, x * 3, torch.zeros(2, 3, dtype=torch.int32))

        m = TupleStage()
        _wrap_stage_forward_to_emit_tensor(m)
        out = m(torch.randn(2, 3, 8))
        assert isinstance(out, tuple) and len(out) == 3

    def test_idempotent(self):
        from transformers.modeling_outputs import CausalLMOutputWithPast

        class FinalStage(torch.nn.Module):
            def forward(self, x):
                return CausalLMOutputWithPast(logits=x, hidden_states=None)

        m = FinalStage()
        _wrap_stage_forward_to_emit_tensor(m)
        first = m.forward
        _wrap_stage_forward_to_emit_tensor(m)
        assert m.forward is first  # second call is a no-op

    def test_forward_signature_is_preserved(self):
        # PP / kwarg-filtering introspects the forward signature; it must survive wrapping.
        import inspect

        from transformers.modeling_outputs import CausalLMOutputWithPast

        class FinalStage(torch.nn.Module):
            def forward(self, input_ids, position_ids=None, attention_mask=None):
                return CausalLMOutputWithPast(logits=input_ids, hidden_states=None)

        m = FinalStage()
        _wrap_stage_forward_to_emit_tensor(m)
        params = list(inspect.signature(m.forward).parameters)
        assert params == ["input_ids", "position_ids", "attention_mask"]


class _MetadataRecordingSubmod:
    """Stage submodule stand-in exposing only what _precompute_stage_shapes reads.

    A real class rather than a ``Mock`` because ``_precompute_stage_shapes``
    probes for an optional ``get_pipeline_stage_metas`` hook; a ``Mock`` would
    auto-create it and silently route the test down the model-owned path.
    """

    def __init__(self, *, has_lm_head: bool, dtype: torch.dtype) -> None:
        self._dtype = dtype
        self.lm_head = object() if has_lm_head else None

    def parameters(self):
        """Yield one parameter carrying the stage's dtype.

        Returns:
            Iterator over a single tensor of shape [1], used only for dtype
            resolution.
        """
        return iter([torch.empty(1, dtype=self._dtype)])


class _MetadataRecordingStage:
    """PipelineStage stand-in that records the static metadata installed on it."""

    def __init__(self, *, is_first: bool, has_lm_head: bool, dtype: torch.dtype = torch.bfloat16) -> None:
        self.is_first = is_first
        self.inputs_meta: tuple[torch.Tensor, ...] | None = None
        self._outputs_meta: tuple[torch.Tensor, ...] | None = None
        self.submod = _MetadataRecordingSubmod(has_lm_head=has_lm_head, dtype=dtype)

    def _configure_outputs_meta(self, outputs_meta: tuple[torch.Tensor, ...]) -> None:
        """Record the stage output metadata.

        Args:
            outputs_meta: Meta tensors describing this stage's outputs, each of
                shape [microbatch, sequence, hidden] for a non-final stage or
                [microbatch, sequence, vocab] for a stage owning the LM head.
        """
        self._outputs_meta = outputs_meta


def _make_pipeline_stages(pp_size: int) -> list[_MetadataRecordingStage]:
    """Build a linear chain of recording stages for a given pipeline depth.

    Args:
        pp_size: Number of pipeline stages; the first receives token ids and the
            last owns the LM head.

    Returns:
        List of ``pp_size`` stages ordered first to last.
    """
    return [_MetadataRecordingStage(is_first=(i == 0), has_lm_head=(i == pp_size - 1)) for i in range(pp_size)]


class TestPrecomputeStageShapesCompositeAndDepth:
    """Static metadata must reach every stage, including VLM composite configs.

    These cases cover topologies the 2-GPU PR runners cannot execute -- the real
    recipes run gemma4_31b at tp4/pp2 and tp4/pp4, and mistral3p5_128b at
    tp8/pp8. Stage metadata is independent of the tensor-parallel size, so the
    pipeline depth can be exercised faithfully on CPU.
    """

    def _vlm_config(self, hidden_size: int = 512, vocab_size: int = 262144):
        """Build a VLM composite config exposing dims only under ``text_config``.

        Mirrors ``Gemma4Config``, which has no top-level ``hidden_size`` or
        ``vocab_size``; the pipeline must resolve both from the text config.
        """
        return types.SimpleNamespace(
            text_config=types.SimpleNamespace(hidden_size=hidden_size, vocab_size=vocab_size),
        )

    def test_vlm_composite_config_resolves_text_config_dims(self):
        """VLM configs without top-level dims resolve through text_config."""
        hidden_size, vocab_size = _get_hidden_and_vocab_size(self._vlm_config())

        assert hidden_size == 512
        assert vocab_size == 262144

    @pytest.mark.parametrize("pp_size", [2, 4, 8])
    def test_every_stage_receives_static_metadata(self, pp_size):
        """No stage is left on dynamic inference at any supported pipeline depth."""
        stages = _make_pipeline_stages(pp_size)

        _precompute_stage_shapes(stages, self._vlm_config(), microbatch_size=1, seq_len=512)

        for index, stage in enumerate(stages):
            assert stage.inputs_meta is not None, f"stage {index} of {pp_size} left without input metadata"
            assert stage._outputs_meta is not None, f"stage {index} of {pp_size} left without output metadata"

    @pytest.mark.parametrize("pp_size", [2, 4, 8])
    def test_stage_boundary_shapes_chain(self, pp_size):
        """Each stage's output metadata matches the next stage's input metadata."""
        stages = _make_pipeline_stages(pp_size)

        _precompute_stage_shapes(stages, self._vlm_config(), microbatch_size=1, seq_len=512)

        # First stage consumes token ids; every later stage consumes hidden states.
        assert stages[0].inputs_meta[0].shape == (1, 512)
        assert stages[0].inputs_meta[0].dtype == torch.long
        for stage in stages[1:]:
            assert stage.inputs_meta[0].shape == (1, 512, 512)

        for producer, consumer in zip(stages[:-1], stages[1:]):
            assert producer._outputs_meta[0].shape == consumer.inputs_meta[0].shape, (
                "inter-stage hidden-state shape mismatch would deadlock the p2p exchange"
            )

        # Only the LM-head stage emits vocab-width logits.
        assert stages[-1]._outputs_meta[0].shape == (1, 512, 262144)


class _UserMetaStage:
    """PipelineStage stand-in exposing only PyTorch 2.13's ``_user_meta`` API.

    PyTorch 2.13 removed ``PipelineStage._configure_outputs_meta``. Stages that
    expose ``_user_meta`` instead are the ones that regressed in commit 00f40419
    of PR #2983.
    """

    def __init__(self, *, is_first: bool, has_lm_head: bool, dtype: torch.dtype = torch.bfloat16) -> None:
        self.is_first = is_first
        self.submod = _MetadataRecordingSubmod(has_lm_head=has_lm_head, dtype=dtype)
        self._user_meta = types.SimpleNamespace(inputs=None, outputs=None)


class TestPrecomputeStageShapesNewStageApi:
    """The PyTorch 2.13 stage API must still receive static metadata.

    Regression guard for commit 00f40419 of PR #2983 on the generic (no
    ``get_pipeline_stage_metas`` hook) path that gemma4 and mistral3p5 take.
    """

    def _vlm_config(self):
        """Build a Gemma4-shaped composite config with dims only under text_config."""
        return types.SimpleNamespace(
            text_config=types.SimpleNamespace(hidden_size=512, vocab_size=262144),
        )

    @pytest.mark.parametrize("pp_size", [2, 4, 8])
    def test_generic_path_installs_static_metadata_on_user_meta_stages(self, pp_size):
        """Stages without the legacy attribute still get static metadata."""
        stages = [_UserMetaStage(is_first=(i == 0), has_lm_head=(i == pp_size - 1)) for i in range(pp_size)]

        _precompute_stage_shapes(stages, self._vlm_config(), microbatch_size=1, seq_len=512)

        for index, stage in enumerate(stages):
            assert stage._user_meta.inputs is not None, (
                f"stage {index} of {pp_size} fell back to dynamic inference instead of static metadata"
            )
            assert stage._user_meta.outputs is not None, (
                f"stage {index} of {pp_size} fell back to dynamic inference instead of static metadata"
            )

        assert stages[0]._user_meta.inputs[0].shape == (1, 512)
        assert stages[-1]._user_meta.outputs[0].shape == (1, 512, 262144)

    def test_activations_are_marked_requires_grad(self):
        """Inter-stage float activations must carry requires_grad for the backward pass."""
        stages = [
            _UserMetaStage(is_first=True, has_lm_head=False),
            _UserMetaStage(is_first=False, has_lm_head=True),
        ]

        _precompute_stage_shapes(stages, self._vlm_config(), microbatch_size=1, seq_len=512)

        # Token ids are integral and must not be marked; hidden states must be.
        assert stages[0]._user_meta.inputs[0].requires_grad is False
        assert stages[1]._user_meta.inputs[0].requires_grad is True
        assert stages[0]._user_meta.outputs[0].requires_grad is True


class TestPreserveGradsAcrossStageReinit:
    """Stage re-initialization must stay free of FSDP side effects in static metadata mode.

    ``_initialize_pp_stages`` always ends by calling ``_post_metadata_inference_cleanup``,
    which reshards FSDP modules and nulls parameter gradients. ``reset_pp_stage_shapes``
    re-initializes on every local sequence-length change, so that cleanup would drop
    accumulated gradients and reshard only the rank that re-initialized.
    """

    def _make_stage(self, inference_mode):
        """Build a stage stand-in whose cleanup reshards and nulls its submodule's gradients.

        Args:
            inference_mode: Value to expose as the stage's ``_inference_mode``.

        Returns:
            Tuple of (stage, param, calls) where ``param`` is a tensor of shape [1, 2] whose
            ``.grad`` is also shape [1, 2], and ``calls`` counts cleanup invocations.
        """
        submod = torch.nn.Linear(2, 1, bias=False)
        param = submod.weight
        param.grad = torch.ones_like(param)
        calls = []

        stage = types.SimpleNamespace(submod=submod, _inference_mode=inference_mode)

        def _cleanup():
            calls.append("reshard")
            for p in submod.parameters():
                p.grad = None

        stage._post_metadata_inference_cleanup = _cleanup
        return stage, param, calls

    def test_static_mode_skips_cleanup(self):
        """With static metadata no inference ran, so neither the reshard nor the grad wipe may run."""
        from torch.distributed.pipelining._utils import InferenceMode

        stage, param, calls = self._make_stage(InferenceMode.STATIC)
        expected = param.grad.clone()

        _preserve_grads_across_stage_reinit([stage])
        stage._post_metadata_inference_cleanup()

        assert calls == []
        torch.testing.assert_close(param.grad, expected)

    @pytest.mark.parametrize("mode_name", ["DYNAMIC", None])
    def test_non_static_mode_still_runs_cleanup(self, mode_name):
        """Dynamic inference runs a throwaway forward/backward, so its cleanup must still run."""
        from torch.distributed.pipelining._utils import InferenceMode

        stage, param, calls = self._make_stage(getattr(InferenceMode, mode_name) if mode_name else None)

        _preserve_grads_across_stage_reinit([stage])
        stage._post_metadata_inference_cleanup()

        assert calls == ["reshard"]
        assert param.grad is None

    def test_stage_without_cleanup_hook_is_skipped(self):
        """Older PyTorch stages have no cleanup hook and must not raise."""
        stage = types.SimpleNamespace(submod=torch.nn.Linear(2, 1))

        _preserve_grads_across_stage_reinit([stage])

        assert not hasattr(stage, "_post_metadata_inference_cleanup")


class TestCheckStageReinitIsStatic:
    """A sequence-length reset must not lead to rank-local dynamic metadata inference."""

    @staticmethod
    def _user_meta(has_dtensors, grads=None):
        """Return torch stage metadata with complete forward metadata and optional DTensor activations."""
        from torch.distributed.pipelining._utils import _StageMeta

        class _FakeDTensorStageMeta(_StageMeta):
            def has_dtensors(self):
                return has_dtensors

        return _FakeDTensorStageMeta(inputs=(), outputs=(), input_grads=grads, output_grads=grads)

    def test_dtensor_stage_with_backward_and_no_grad_metadata_raises(self):
        stage = types.SimpleNamespace(stage_index=1, _user_meta=self._user_meta(has_dtensors=True))

        with pytest.raises(ValueError, match="needs dynamic metadata inference after a sequence-length reset"):
            _check_stage_reinit_is_static(types.SimpleNamespace(_has_backward=True), [stage])

    @pytest.mark.parametrize(
        ("has_dtensors", "grads", "has_backward"),
        [(False, None, True), (True, None, False), (True, (None,), True)],
    )
    def test_static_stage_metadata_passes(self, has_dtensors, grads, has_backward):
        stage = types.SimpleNamespace(stage_index=0, _user_meta=self._user_meta(has_dtensors, grads))

        _check_stage_reinit_is_static(types.SimpleNamespace(_has_backward=has_backward), [stage])

    def test_stage_without_torch_stage_meta_is_skipped(self):
        """Stages on the older metadata API carry no ``_StageMeta`` and are not checked."""
        _check_stage_reinit_is_static(types.SimpleNamespace(_has_backward=True), [Mock()])

    def test_reset_raises_before_reinitializing_schedule(self):
        """reset_pp_stage_shapes runs the check before it marks the schedule for re-initialization."""

        class _StageModel(torch.nn.Module):
            def get_pipeline_stage_metas(self, **kwargs):
                hidden = torch.empty(2, 8, 4, device="meta", dtype=kwargs["dtype"])
                return (hidden,), (hidden,)

        stage = types.SimpleNamespace(
            stage_index=1, is_first=False, submod=_StageModel(), _user_meta=self._user_meta(has_dtensors=True)
        )
        schedule = types.SimpleNamespace(
            _has_backward=True, _stage_forward_initialized=True, _stage_backward_initialized=True
        )
        config = types.SimpleNamespace(hidden_size=4, vocab_size=16)

        with pytest.raises(ValueError, match="dynamic metadata inference"):
            reset_pp_stage_shapes(schedule, [stage], config, microbatch_size=2, seq_len=8)

        assert schedule._stage_forward_initialized is True


def test_explicit_partition_must_list_every_decoder_layer_once():
    from nemo_automodel.components.distributed.pipelining.functional import _check_partition_lists_every_layer_once

    _check_partition_lists_every_layer_once(
        [["model.embed_tokens", "model.layers.0", "model.layers.1"], ["model.layers.2", "model.lm_head"]], "model.", 3
    )
    with pytest.raises(ValueError, match=r"missing \[1\]"):
        _check_partition_lists_every_layer_once([["model.layers.0"], ["model.layers.2"]], "model.", 3)
    with pytest.raises(ValueError, match=r"repeated \[1\]"):
        _check_partition_lists_every_layer_once(
            [["model.layers.0", "model.layers.1"], ["model.layers.1", "model.layers.2"]], "model.", 3
        )
    with pytest.raises(ValueError, match=r"beyond the model \[3\]"):
        _check_partition_lists_every_layer_once([[f"model.layers.{i}" for i in range(4)]], "model.", 3)
    # A listed ancestor retains the whole container, as the splitter does.
    _check_partition_lists_every_layer_once(
        [["model.embed_tokens", "model.rotary_emb", "model.layers"], ["model.norm", "lm_head"]], "model.", 3
    )
    _check_partition_lists_every_layer_once([["model"], ["lm_head"]], "model.", 3)
    with pytest.raises(ValueError, match=r"repeated \[0, 1, 2\]"):
        _check_partition_lists_every_layer_once(
            [["model.layers"], ["model.layers.0", "model.layers.1", "model.layers.2"]], "model.", 3
        )
    # Only the canonical decimal key retains a ModuleDict layer: "04" is not "4".
    with pytest.raises(ValueError, match=r"missing \[4\]"):
        _check_partition_lists_every_layer_once(
            [[f"model.layers.{i}" for i in range(4)], ["model.layers.04", "model.layers.5"]], "model.", 6
        )
    # The whole FQN must match: with a trailing newline it is another string than the ModuleDict key.
    with pytest.raises(ValueError, match=r"missing \[4\]"):
        _check_partition_lists_every_layer_once(
            [[f"model.layers.{i}" for i in range(4)], ["model.layers.4\n", "model.layers.5"]], "model.", 6
        )
    # Stages must own increasing layer ranges: [0,4), [5,6), [4,5), [6,8) covers every layer once but reorders.
    with pytest.raises(ValueError, match=r"increasing order.*\(0, 3\), \(5, 5\), \(4, 4\), \(6, 7\)"):
        _check_partition_lists_every_layer_once(
            [
                [f"model.layers.{i}" for i in range(0, 4)],
                ["model.layers.5"],
                ["model.layers.4"],
                [f"model.layers.{i}" for i in range(6, 8)],
            ],
            "model.",
            8,
        )
