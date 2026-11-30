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

from __future__ import annotations

import glob
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Dict, List, Union

import numpy as np
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from nemo_automodel.components.datasets.llm.megatron.builder import BlendedDataset, BlendedMegatronDatasetBuilder
from nemo_automodel.components.datasets.llm.megatron.gpt_dataset import GPTDataset, GPTDatasetConfig
from nemo_automodel.components.datasets.llm.megatron.indexed_dataset import ObjectStorageConfig, _is_object_storage_path
from nemo_automodel.components.datasets.llm.megatron.megatron_utils import compile_helper, get_blend_from_list
from nemo_automodel.components.datasets.loader import DatasetBuildSchedule
from nemo_automodel.components.datasets.mockable import MockableDatasetConfig, MockTokens

logger = logging.getLogger(__name__)

# The setting that gives a mock split its number of samples: without files there is no epoch to fall back on.
_MOCK_SAMPLE_COUNTS = {
    "train": "step_scheduler.max_steps or num_train_samples",
    "validation": "num_val_samples",
    "test": "num_test_samples",
}


@dataclass
class MegatronPretrainingConfig(MockableDatasetConfig):
    """Construction-time configuration for :class:`MegatronPretraining` (tokenizer is a build arg).

    With ``mock: true`` the requested split is a :class:`MockGPTDataset`, which reads no files.
    """

    # The Megatron ``BlendedMegatronDatasetBuilder`` synchronizes index-cache construction across *all* ranks
    # via ``torch.distributed.barrier()``. It must therefore run with every rank participating, not behind the
    # ``FirstRankPerNode`` rank-0-first gate the loader applies by default (which would deadlock the builder's
    # internal collectives). Recipes check this typed capability and do not apply their rank-0-first context.
    builds_on_all_ranks: ClassVar[bool] = True
    accepts_tokenizer: ClassVar[bool] = True
    requires_training_schedule: ClassVar[bool] = True

    paths: Path | list[str] | dict[str, list[str]]
    """Paths of the data distributions (single path, list, dict, or path to a JSON blend file)."""
    seq_length: int = 2048
    """Sequence length."""
    create_attention_mask: bool = False
    """Whether to generate attention masks (not supported with fused/flash attention)."""
    seed: int = 1234
    """Seed for generating the GPT dataset."""
    split: str = "900,50,50"
    """Comma-separated train/validation/test ratios (unused if ``paths`` is a dict)."""
    index_mapping_dir: str | None = None
    """Directory to write index mapping files."""
    num_dataset_builder_threads: int = 1
    """Number of threads to use for dataset building."""
    num_train_samples: int | None = None
    """Number of training samples (defaults to total train steps x global batch size)."""
    num_val_samples: int | None = None
    """Number of validation samples."""
    num_test_samples: int | None = None
    """Number of test samples."""
    trainer_limit_val_batches: int | float = 1
    """Limit for validation batches."""
    trainer_limit_test_batches: int | float = 1
    """Limit for test batches."""
    mmap_bin_files: bool = True
    """Whether to memory-map .bin files."""
    splits_to_build: str | list[str] | None = None
    """Splits to build (None builds all splits)."""
    object_storage_config: dict[str, str | int] | ObjectStorageConfig | None = None
    """Configuration for reading .bin/.idx files from S3/MSC."""

    def build(
        self,
        *,
        tokenizer: PreTrainedTokenizerBase | None,
        training_schedule: DatasetBuildSchedule,
    ) -> GPTDataset | BlendedDataset:
        """Build the Megatron pretraining torch ``Dataset`` (for ``DataloaderConfig.dataset_config``).

        Constructs the :class:`MegatronPretraining` builder, runs its ``build()``, and returns the requested
        split via ``get_dataset``. Batch sizes and scheduler limits are runtime values owned by the recipe's
        step scheduler, so they arrive through ``training_schedule`` rather than being duplicated in YAML.

        Args:
            tokenizer: Runtime tokenizer used by the Megatron GPT dataset.
            training_schedule: Local/global batch sizes and train/validation cadence from the recipe.

        Returns:
            Requested Megatron dataset split; a :class:`MockGPTDataset` when ``mock`` is set.
        """
        if self.mock:
            return self._build_mock(tokenizer, training_schedule)
        mp = MegatronPretraining(
            paths=self.paths,
            seq_length=self.seq_length,
            tokenizer=tokenizer,
            micro_batch_size=training_schedule.local_batch_size,
            global_batch_size=training_schedule.global_batch_size,
            create_attention_mask=self.create_attention_mask,
            seed=self.seed,
            split=self.split,
            index_mapping_dir=self.index_mapping_dir,
            num_dataset_builder_threads=self.num_dataset_builder_threads,
            num_train_samples=self.num_train_samples,
            num_val_samples=self.num_val_samples,
            num_test_samples=self.num_test_samples,
            trainer_max_steps=training_schedule.max_steps,
            trainer_val_check_interval=(
                training_schedule.val_check_interval if training_schedule.val_check_interval is not None else 1000
            ),
            trainer_limit_val_batches=self.trainer_limit_val_batches,
            trainer_limit_test_batches=self.trainer_limit_test_batches,
            mmap_bin_files=self.mmap_bin_files,
            splits_to_build=self.splits_to_build,
            object_storage_config=self.object_storage_config,
        )
        mp.build()
        return mp.get_dataset(split=self.splits_to_build)

    def _build_mock(
        self, tokenizer: PreTrainedTokenizerBase | None, training_schedule: DatasetBuildSchedule
    ) -> MockGPTDataset:
        """Build the requested split from mock tokens, with as many samples as the run draws from it."""
        split = self.splits_to_build
        if not isinstance(split, str) or split not in _MOCK_SAMPLE_COUNTS:
            raise ValueError(
                f"mock data builds one split: set splits_to_build to train, validation or test, got {split!r}"
            )
        max_steps = training_schedule.max_steps
        train_samples = self.num_train_samples
        if train_samples is None and max_steps is not None and max_steps > 0:
            train_samples = max_steps * training_schedule.global_batch_size
        num_samples = {"train": train_samples, "validation": self.num_val_samples, "test": self.num_test_samples}[split]
        if num_samples is None:
            raise ValueError(f"mock {split} data has no files to make one pass over: set {_MOCK_SAMPLE_COUNTS[split]}")
        # The sample settings of MegatronPretraining.gpt_dataset_config.
        config = GPTDatasetConfig(
            random_seed=self.seed,
            sequence_length=self.seq_length,
            tokenizer=tokenizer,
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
            create_attention_mask=self.create_attention_mask,
        )
        return MockGPTDataset(config, self.mock_tokens(tokenizer, self.seq_length + 1), num_samples)


class MockGPTDataset(GPTDataset):
    """A :class:`GPTDataset` whose token ids walk the vocabulary instead of coming from documents.

    :meth:`GPTDataset.__getitem__` makes its samples, so they have the real fields, dtypes and masks. It reads
    no files and builds no index.
    """

    def __init__(self, config: GPTDatasetConfig, tokens: MockTokens, num_samples: int) -> None:
        """Set only the state that :meth:`GPTDataset.__getitem__` reads."""
        self.config = config
        self.tokens = tokens
        self._num_samples = num_samples
        # The config resets no positions or masks, so they are computed once.
        self.masks_and_position_ids_are_cacheable = True
        self.masks_and_position_ids_are_cached = False
        # Mock tokens hold no special ids, so no position is padding; distinct ids keep that check one comparison.
        self._pad_token_id = -1
        self._eos_token_id = None

    def __len__(self) -> int:
        return self._num_samples

    def _query_document_sample_shuffle_indices(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        # A writable copy, as __getitem__ edits the tokens in place; there are no documents.
        return self.tokens.sample(idx).copy(), np.empty(0, dtype=np.int64)


class MegatronPretraining:
    """Build Megatron pretraining datasets and dataloaders."""

    def __init__(
        self,
        paths: Path | List | Dict[str, List],
        seq_length: int = 2048,
        tokenizer: PreTrainedTokenizerBase | None = None,
        micro_batch_size: int = 4,
        global_batch_size: int = 8,
        create_attention_mask: bool = False,
        seed: int = 1234,
        split: str = "900,50,50",
        index_mapping_dir: str | None = None,
        num_dataset_builder_threads: int = 1,
        num_train_samples: int | None = None,
        num_val_samples: int | None = None,
        num_test_samples: int | None = None,
        trainer_max_steps: int | None = None,
        trainer_val_check_interval: int = 1000,
        trainer_limit_val_batches: Union[int, float] = 1,
        trainer_limit_test_batches: Union[int, float] = 1,
        mmap_bin_files: bool = True,
        splits_to_build: Union[str, List[str]] | None = None,
        object_storage_config: Union[Dict, "ObjectStorageConfig"] | None = None,
    ) -> None:
        """Pretraining dataset class for Megatron-LM datasets.
        Args:
            paths (Path | List | Dict[str, List]): Paths of the data distributions. Can be either a
                single path, a list of paths, a dictionary, or a path to a JSON file containing a dictionary.
                If a single path (not JSON) or a list of paths, the given paths will be used to generate
                the train, validation and test datasets. If providing a list of paths, the format can be
                either (1) a list of paths, e.g.
                    ["path/to/dataset_1_prefix", "path/to/dataset_2_prefix"],
                or (2) a flattened, zipped list of weights and paths, e.g.
                    ["30", "path/to/dataset_1_prefix", "70", "path/to/dataset_2_prefix"]
                If a dictionary is provided (either directly or via JSON file), it is expected to have
                the following form:
                    {
                        'train': <TRAIN PATHS>,
                        'validation': <VALID PATHS>,
                        'test': <TEST PATHS>
                    }
                where each value is either a path or a list of paths as described above.
                In this case, each split will be generated using the given paths.
                Split name aliases are supported: 'valid', 'val', 'dev' are normalized to 'validation'.
                Note that if limit_val_batches <= 1, we generate the entire validaton dataset, so
                weights should not be provided for the validation split.

                Example JSON file format (dict-of-splits):
                    {
                        "train": ["30", "path/to/dataset1", "70", "path/to/dataset2"],
                        "valid": ["path/to/val_dataset"],
                        "test": ["path/to/test_dataset"]
                    }
                Alternatively the JSON file may contain a single flattened list
                (Megatron-LM canonical form), paired with the ``split`` argument
                to derive per-split ratios:
                    ["30", "path/to/dataset1", "70", "path/to/dataset2"]
            seq_length (int): Sequence length.
            tokenizer (Optional[PreTrainedTokenizerBase]): An instance of a PreTrainedTokenizerBase object.
            micro_batch_size (int): Batch size per GPU.
            global_batch_size (int): Global batch size.
            create_attention_mask (bool): Option to enable the attention masks generation.
                Not supported with fused and flash attention.
            seed (int): Seed for generating the GPT dataset.
            split (str): A string of 3 comma-separated integers denoting how much of the distribution
                to allocate to train, validation, and test sets, respectively. Unused if ``paths`` is a dict.
            index_mapping_dir (Optional[str]): Path to a directory to write index mapping files.
            num_dataset_builder_threads (int): The number of threads to use for dataset building.
            num_train_samples (Optional[int]): The number of samples to use for training, defaults to total
                train steps times global batch size.
            num_val_samples (Optional[int]): The number of samples to use for validation, defaults to total
                validation steps times global batch size.
            num_test_samples (Optional[int]): The number of samples to use for testing, defaults to total
                test steps times global batch size.
            trainer_max_steps (Optional[int]): Maximum training steps. If None or -1, uses full dataset for one epoch.
            trainer_val_check_interval (int): Interval for validation checks.
            trainer_limit_val_batches (Union[int, float]): Limit for validation batches.
            trainer_limit_test_batches (Union[int, float]): Limit for test batches.
            splits_to_build (Optional[Union[str, List[str]]]): Splits to build. If None, builds all splits.
            object_storage_config (Optional[Union[Dict, ObjectStorageConfig]]): Configuration for
                reading .bin/.idx files from S3/MSC. A dict with ``path_to_idx_cache`` (required)
                and ``bin_chunk_nbytes`` (optional, default 256 MiB) is also accepted.
        """
        compile_helper()

        # Normalise object_storage_config: accept plain dict from YAML
        if isinstance(object_storage_config, dict):
            object_storage_config = ObjectStorageConfig(**object_storage_config)

        if not isinstance(paths, (list, tuple, dict)):
            # Check if paths is a JSON file containing blend configuration
            blend_config_or_none = try_load_blend_from_json(paths)
            if blend_config_or_none is not None:
                paths = blend_config_or_none
            else:
                paths = get_list_of_files(paths)
        validate_dataset_asset_accessibility(paths, object_storage_config=object_storage_config)

        if isinstance(split, (list, tuple)):
            split = [str(s) for s in split]
            split = ", ".join(split)

        build_kwargs = {}
        build_kwargs["mmap_bin_files"] = mmap_bin_files
        if isinstance(paths, dict):
            if split is not None:
                logger.warning(
                    f"{split=} will be ignored since datasets are being created from separate distributions per split."
                )
            build_kwargs["blend_per_split"] = [
                get_blend_from_list(paths.get("train")),
                get_blend_from_list(paths.get("validation")),
                get_blend_from_list(paths.get("test")),
            ]
        else:
            paths, weights = get_blend_from_list(paths)
            if len(paths) == 1:
                weights = None
            build_kwargs["blend"] = [paths, weights]
            build_kwargs["split"] = split

        self.build_kwargs = build_kwargs
        self.seq_length = seq_length
        self.micro_batch_size = micro_batch_size
        self.global_batch_size = global_batch_size
        self.tokenizer = tokenizer
        self.create_attention_mask = create_attention_mask
        self.seed = seed
        self.split = split
        self.index_mapping_dir = index_mapping_dir
        self.num_dataset_builder_threads = num_dataset_builder_threads
        self.num_train_samples = num_train_samples
        self.num_val_samples = num_val_samples
        self.num_test_samples = num_test_samples
        if isinstance(splits_to_build, str):
            assert splits_to_build in ["train", "validation", "test"], f"Invalid split: {splits_to_build}"
        elif isinstance(splits_to_build, list):
            assert all(s in ["train", "validation", "test"] for s in splits_to_build), (
                f"Invalid splits: {splits_to_build}"
            )
        self.splits_to_build = splits_to_build
        self.object_storage_config = object_storage_config

        # Store trainer arguments
        self.trainer_max_steps = trainer_max_steps
        self.trainer_val_check_interval = trainer_val_check_interval
        self.trainer_limit_val_batches = trainer_limit_val_batches
        self.trainer_limit_test_batches = trainer_limit_test_batches

    def build(self):
        """
        Build the datasets using the trainer parameters provided during initialization.
        """
        train_iters = self.trainer_max_steps
        if train_iters is None or train_iters == -1:
            # Full-epoch training: build exhaustive indices
            num_train_samples = None
        else:
            assert train_iters > 0, f"max_steps {train_iters} should be greater than 0"
            num_train_samples = int(train_iters * self.global_batch_size)

        if self.num_train_samples is not None:
            if num_train_samples is not None:
                assert self.num_train_samples >= num_train_samples, (
                    f"num_train_samples must be greater than or equal to {num_train_samples}."
                )
            num_train_samples = self.num_train_samples
            train_iters = int(num_train_samples / self.global_batch_size)

        if self.num_val_samples is not None:
            num_val_samples = self.num_val_samples
        elif train_iters is None or train_iters == -1:
            num_val_samples = None
        else:
            num_val_samples = (
                int(train_iters // self.trainer_val_check_interval)
                * self.trainer_limit_val_batches
                * self.global_batch_size
            )

        if self.num_test_samples is not None:
            num_test_samples = self.num_test_samples
        else:
            num_test_samples = None

        if (
            self.trainer_limit_val_batches > 0.0
            and self.trainer_limit_val_batches <= 1.0
            and isinstance(self.trainer_limit_val_batches, float)
        ):
            assert "blend" not in self.build_kwargs, (
                "When using a single data distribution, limit_val_batches <= 1.0 is not supported. If you'd "
                "like to run with a fractional value of limit_val_batches, please pass in separate datasets for "
                "the train, validation, and test datasets by providing a dictionary of paths, e.g.: \n"
                "    paths={ \n "
                "        'train': [PATHS FOR TRAIN], \n "
                "        'validation': [PATHS FOR VALIDATION], \n "
                "        'test' :[PATHS FOR TEST],  \n"
                "    }"
            )

            # This is to make sure we only have one epoch on every validation iteration
            num_val_samples = None

        train_valid_test_num_samples = [num_train_samples, num_val_samples, num_test_samples]
        self._train_ds, self._validation_ds, self._test_ds = BlendedMegatronDatasetBuilder(
            train_valid_test_num_samples,
            is_built_on_rank=lambda: True,
            config=self.gpt_dataset_config,
            enabled_splits=self.splits_to_build,
        ).build()

    def get_dataset(self, split: str):
        """
        Get the dataset for a given split.
        """
        mapping = {"train": "_train_ds", "validation": "_validation_ds", "test": "_test_ds"}
        assert split in ["train", "validation", "test"], f"Invalid split: {split}"
        if not hasattr(self, mapping[split]) or getattr(self, mapping[split]) is None:
            raise RuntimeError(
                f"Dataset for split {split} was not built. Include '{split}' in splits_to_build to enable it."
            )
        return getattr(self, mapping[split])

    @property
    def gpt_dataset_config(self) -> "GPTDatasetConfig":
        """
        Get the GPT dataset configuration.
        """

        return GPTDatasetConfig(
            random_seed=self.seed,
            sequence_length=self.seq_length,
            tokenizer=self.tokenizer,
            path_to_cache=self.index_mapping_dir,
            reset_position_ids=False,
            create_attention_mask=self.create_attention_mask,
            reset_attention_mask=False,
            eod_mask_loss=False,
            num_dataset_builder_threads=self.num_dataset_builder_threads,
            object_storage_config=self.object_storage_config,
            **self.build_kwargs,
        )


def is_number_tryexcept(s):
    """Returns True if string is a number."""
    if s is None:
        return False
    try:
        float(s)
        return True
    except ValueError:
        return False


def is_zipped_list(paths):
    """
    Check if the paths are zipped.
    """
    # ["30", "path/to/dataset_1_prefix", "70", "path/to/dataset_2_prefix"]
    even = paths[::2]
    if len(even) == 0:
        return False
    is_num = list(map(is_number_tryexcept, even))
    if any(is_num):
        assert all(is_num), "Got malformatted zipped list"
    return is_num[0]


def validate_dataset_asset_accessibility(paths, object_storage_config=None):
    """
    Validate the accessibility of the dataset assets.
    Skips local-filesystem checks for S3/MSC paths when object_storage_config is provided.
    """
    if paths is None:
        raise ValueError("Expected path to have a value.")

    if isinstance(paths, tuple) or isinstance(paths, list):
        if is_zipped_list(paths):
            # remove weights from paths.
            paths = paths[1::2]
        for p in paths:
            validate_dataset_asset_accessibility(p, object_storage_config=object_storage_config)
        return
    elif isinstance(paths, dict):
        for p in paths.values():
            validate_dataset_asset_accessibility(p, object_storage_config=object_storage_config)
        return

    if not isinstance(paths, str) and not isinstance(paths, Path):
        raise ValueError("Expected path to be of string or Path type.")

    # Skip local filesystem checks for object-storage paths
    if object_storage_config is not None and _is_object_storage_path(str(paths)):
        return

    path = Path(paths)

    suffices = (".bin", ".idx")
    if path.is_dir():
        if not os.access(path, os.R_OK):
            raise PermissionError(f"Expected {str(path)} to be readable.")
        # Will let the downstream class confirm contents are ok.
        return
    if path.exists():
        if not os.access(path, os.R_OK):
            raise PermissionError(f"Expected {str(path)} to be readable.")
        return
    for suffix in suffices:
        file_path = path.with_name(path.name + suffix)
        if not file_path.exists():
            raise FileNotFoundError(f"Expected {str(file_path)} to exist.")
        if not os.access(file_path, os.R_OK):
            raise PermissionError(f"Expected {str(file_path)} to be readable.")


def get_list_of_files(path: str):
    """
    Get the list of unique dataset prefixes (full paths without extension) from a glob pattern.
    """
    if not glob.has_magic(path):
        return [path]
    paths = glob.glob(path)
    if not paths:
        raise ValueError(f"No files matching glob {path} found")
    unique_paths = set()
    for path in paths:
        assert path.endswith(".bin") or path.endswith(".idx"), f"Expected {path} to be a .bin or .idx file."
        unique_paths.add(str(Path(path).with_suffix("")))
    return sorted(list(unique_paths))


def try_load_blend_from_json(
    path: Union[str, Path],
) -> Union[Dict[str, List], List] | None:
    """
    Load a data blend configuration from a JSON file.

    Two top-level JSON shapes are accepted:

    1. **Dict-of-splits** (Automodel native form): keys are split names
       ('train', 'valid', 'test'); values are path lists. Common aliases
       'valid' / 'val' / 'dev' are normalized to 'validation'.
    2. **Flat list** (Megatron-LM canonical form): a single zipped list of
       alternating weights and dataset prefixes. The caller uses the
       ``split=`` parameter to allocate this blend across train / validation
       / test splits.

    Args:
        path: Path to a JSON file containing the blend configuration.

    Returns:
        Dictionary or list containing the blend configuration if ``path`` is
        a JSON file. ``None`` if ``path`` is not a ``.json`` file (caller
        should fall back to interpreting ``path`` as a glob or a literal
        prefix).

    Raises:
        FileNotFoundError: If the JSON file does not exist.
        PermissionError: If the JSON file cannot be read.
        ValueError: If the JSON is invalid or is neither a list nor a dict.

    Example dict-of-splits JSON:
        {
            "train": ["30", "path/to/dataset1", "70", "path/to/dataset2"],
            "valid": ["path/to/val_dataset"],
            "test": ["path/to/test_dataset"]
        }

    Example flat-list JSON (Megatron-LM convention, paired with ``split=``):
        ["30", "path/to/dataset1", "70", "path/to/dataset2"]
    """
    path = Path(path)

    # Check if the path is a JSON file
    if path.suffix.lower() != ".json":
        return None

    if not path.exists():
        raise FileNotFoundError(f"Blend JSON file not found: {path}")

    if not os.access(path, os.R_OK):
        raise PermissionError(f"Cannot read blend JSON file: {path}")

    try:
        with open(path, "r") as f:
            blend_config = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in blend file {path}: {e}")

    if isinstance(blend_config, list):
        # Flat Megatron-LM blend form: ["w1", "prefix1", "w2", "prefix2", ...].
        # The caller routes this through `get_blend_from_list` together with
        # `split=` to derive per-split ratios.
        return blend_config
    if not isinstance(blend_config, dict):
        raise ValueError(f"Blend JSON file must contain a list or dictionary, got {type(blend_config)}")

    # Normalize split names (e.g., "valid" -> "validation", "val" -> "validation")
    split_aliases = {
        "valid": "validation",
        "val": "validation",
        "dev": "validation",
    }

    normalized_config = {}
    for key, value in blend_config.items():
        normalized_key = split_aliases.get(key, key)
        normalized_config[normalized_key] = value

    logger.info(f"Loaded blend configuration from JSON file: {path} with splits: {list(normalized_config.keys())}")
    return normalized_config
