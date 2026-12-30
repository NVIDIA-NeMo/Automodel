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

"""Hard negative mining recipe for encoder models."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np
import torch
from tqdm import tqdm

from nemo_automodel._transformers.auto_model import NeMoAutoModelBiEncoder
from nemo_automodel._transformers.auto_tokenizer import NeMoAutoTokenizer
from nemo_automodel.components.datasets.llm.retrieval_dataset import load_datasets
from nemo_automodel.components.distributed.init_utils import DistInfo, initialize_distributed

logger = logging.getLogger(__name__)

# Placeholder for empty questions to preserve index alignment
EMPTY_QUESTION = "##### keep empty questions #####"

# Cache file names
QUERY_EMBEDDINGS_FNAME = "query_embeddings.npz"
DOCUMENT_EMBEDDINGS_FNAME = "passage_embeddings.npz"
EMBEDDINGS_CACHE_METADATA_FNAME = "embedding_cache_metadata.json"
EMBEDDINGS_CACHE_METADATA_VERSION = 1
CORPUS_CHUNKS_DIR = "corpus_chunks"
QUERY_SHARDS_DIR = "query_shards"
MULTIMODAL_SCRATCH_DIR = "multimodal_scratch"

# Mining algorithm constants
TOPK_BUFFER_MULTIPLIER = 2  # Select 2x candidates to ensure enough negatives after filtering positives

# Default values for mining parameters
MINING_DEFAULTS = {
    "hard_negatives_to_mine": 20,
    "hard_neg_margin": 0.95,
    "hard_neg_margin_type": "perc",
    "mining_batch_size": 128,
    "query_embedding_batch_size": 16,
    "document_embedding_batch_size": 16,
    "corpus_chunk_size": 50000,
    "load_embeddings_from_cache": False,
    "use_negatives_from_file": False,
    "overwrite_output": False,
    # Prefix and length configuration for embedding generation
    "query_prefix": "",
    "passage_prefix": "",
    "query_max_length": 512,
    "passage_max_length": 512,
    # Tokenizer special-token behavior:
    #   - None (default): Use Automodel's tokenizer defaults (recommended for Automodel-trained models)
    #     This ensures mining behavior stays in sync with training as Automodel evolves.
    #   - True/False: Explicitly override for models trained in other frameworks.
    #     Use this ONLY when you know the external model used specific tokenizer settings.
    "add_bos_token": None,
    "add_eos_token": None,
    # Model loading parameters (loaded directly, not from config)
    "model_name_or_path": None,  # Required: path to model checkpoint
    "tokenizer_name_or_path": None,  # Optional: defaults to model_name_or_path
    # Attention implementation for model loading
    "attn_implementation": None,  # None = use model default; "sdpa", "flash_attention_2", "eager"
    "trust_remote_code": False,
    "tokenizer_backend": None,
    "tokenizer_force_default": False,
    # Optional checkpoint inference config; saved preprocessing settings are used.
    # Legacy text-only behavior is unchanged when omitted.
    "multimodal_encoder": None,
}
MINING_PATH_FIELDS = {"train_qa_file_path", "train_file_output_path", "cache_embeddings_dir"}
MINING_CONFIG_FIELDS = set(MINING_DEFAULTS) | MINING_PATH_FIELDS


class _EmbeddingCacheFingerprint(TypedDict):
    """Text encoder settings and input identities for one cache generation."""

    model_name_or_path: str
    tokenizer_name_or_path: str
    train_qa_file_path: str
    train_qa_file_hash: str | None
    model_path_state_hash: str | None
    tokenizer_path_state_hash: str | None
    corpus_id: str
    corpus_path: str
    corpus_path_state_hash: str | None
    query_prefix: str
    passage_prefix: str
    query_max_length: int
    passage_max_length: int
    corpus_chunk_size: int
    add_bos_token: bool | None
    add_eos_token: bool | None
    attn_implementation: str | None
    tokenizer_backend: str | None
    tokenizer_force_default: bool
    trust_remote_code: bool
    pooling: str | None
    l2_normalize: bool | None
    world_size: int
    num_questions: int
    num_documents: int
    question_ids_hash: str
    questions_hash: str
    document_ids_hash: str
    document_content_hash: str | None


class _EmbeddingCacheMetadata(TypedDict):
    """Metadata saved alongside the consolidated query and document arrays."""

    version: int
    fingerprint: _EmbeddingCacheFingerprint
    query_shape: list[int]
    document_shape: list[int]


def build_distributed(cfg_dist: dict[str, Any]) -> DistInfo:
    """Build and initialize distributed resources.

    Args:
        cfg_dist: Configuration for distributed environment.

    Returns:
        Distributed environment information from initialize_distributed.
    """
    backend = cfg_dist.get("backend", "nccl")
    timeout = cfg_dist.get("timeout_minutes", 1)
    return initialize_distributed(backend=backend, timeout_minutes=timeout)


def _load_npz_array(path: Path) -> np.ndarray:
    """Load numpy array from NPZ archive.

    Args:
        path: Path to NPZ file.

    Returns:
        Loaded numpy array.
    """
    with np.load(path, allow_pickle=False) as cached:
        if not cached.files:
            raise ValueError(f"NPZ archive contains no arrays: {path}")
        return cached[cached.files[0]]


def _save_npz_array(path: Path, embeddings: np.ndarray) -> None:
    """Atomically save an embeddings array to an NPZ archive."""
    temporary_path = path.with_name(f"{path.name}.tmp.npz")
    np.savez(temporary_path, embeddings)
    os.replace(temporary_path, path)


def _concatenate_embedding_shards(parts: list[np.ndarray]) -> np.ndarray:
    """Concatenate embedding shards while normalizing zero-row metadata shards."""
    nonempty_dims = {part.shape[1] for part in parts if part.ndim == 2 and part.shape[0] > 0}
    if len(nonempty_dims) > 1:
        raise ValueError(f"Embedding shard dimensions do not match: {sorted(nonempty_dims)}")
    embedding_dim = next(iter(nonempty_dims), 0)
    normalized_parts = []
    for part in parts:
        if part.ndim != 2:
            raise ValueError(f"Embedding shards must be 2D, got shape {part.shape}.")
        if part.shape[0] == 0:
            part = np.empty((0, embedding_dim), dtype=part.dtype)
        elif part.shape[1] != embedding_dim:
            raise ValueError(f"Embedding shard dimension mismatch: got {part.shape[1]}, expected {embedding_dim}.")
        normalized_parts.append(part)
    return np.concatenate(normalized_parts, axis=0)


def _compute_rank_partition(total_size: int, world_size: int, rank: int) -> tuple[int, int]:
    """Compute contiguous partition boundaries for a given rank.

    Distributes `total_size` items across `world_size` ranks as evenly as possible,
    with remainder items distributed to lower ranks.

    Args:
        total_size: Total number of items to partition.
        world_size: Number of ranks.
        rank: Current rank (0-indexed).

    Returns:
        Tuple of (start_idx, end_idx) for this rank's partition.
    """
    base = total_size // world_size
    rem = total_size % world_size
    start_idx = rank * base + min(rank, rem)
    end_idx = start_idx + base + (1 if rank < rem else 0)
    return start_idx, end_idx


def _validate_shard_shape(shard_path: Path, expected_size: int, actual_size: int) -> None:
    """Validate that a shard has the expected number of items.

    Args:
        shard_path: Path to the shard file (for error reporting).
        expected_size: Expected number of items.
        actual_size: Actual number of items.

    Raises:
        ValueError: If sizes don't match.
    """
    if actual_size != expected_size:
        raise ValueError(f"Shard shape mismatch for {shard_path}: got {actual_size} items, expected {expected_size}")


class _CorpusEntry(TypedDict, total=False):
    """Corpus descriptor whose other fields pass through unchanged."""

    path: str


class MineHardNegativesRecipe:
    """Recipe for mining hard negatives for encoder training.

    This class orchestrates hard negative mining, from setup to mining execution.
    Hard negatives are documents that are semantically similar to the query but
    are not relevant, making them valuable for training more discriminative models.
    """

    def __init__(self, cfg):
        """Initialize the recipe with configuration.

        Args:
            cfg: Configuration object containing mining parameters.
                 The model is loaded directly from model_name_or_path,
                 not from cfg.model - this allows using saved checkpoints
                 without needing the full model architecture config.
        """
        self.cfg = cfg
        self.dist_env = None
        self.mining_cfg = None

        # Mining parameters (populated in setup)
        self.train_qa_file_path = None
        self.train_file_output_path = None
        self.cache_embeddings_dir = None
        self.hard_negatives_to_mine = None
        self.hard_neg_margin = None
        self.hard_neg_margin_type = None
        self.mining_batch_size = None
        self.query_embedding_batch_size = None
        self.document_embedding_batch_size = None
        self.corpus_chunk_size = None
        self.load_embeddings_from_cache = None
        self.use_negatives_from_file = None
        self.overwrite_output = None

        # Model loading parameters (populated in setup)
        self.model_name_or_path = None
        self.tokenizer_name_or_path = None
        self.add_bos_token = None
        self.add_eos_token = None
        self.attn_implementation = None
        self.trust_remote_code = None
        self.tokenizer_backend = None
        self.tokenizer_force_default = None

        # Model and tokenizer (populated in setup)
        self.model = None
        self._model_pooling: str | None = None
        self._model_l2_normalize: bool | None = None
        self.tokenizer = None
        self.multimodal_encoder = None
        self.multimodal_encoder_config = None

        # Data (populated in setup)
        self.questions_dataset = None
        self.documents_dataset = None
        self.corpus_id = None
        self.corpus_path = None
        self.doc_to_idx = None
        self.idx_to_doc = None

        # Prepared data for mining (populated by _prepare_data)
        self.questions = None
        self.question_ids = None
        self.corpus_ids = None
        self.pos_doc_indices = None
        self.supplied_neg_doc_indices = None

        # Prefix and length configuration (populated in setup)
        self.query_prefix = None
        self.passage_prefix = None
        self.query_max_length = None
        self.passage_max_length = None

        # Embeddings (populated by _generate_embeddings)
        self.query_embeddings = None
        self.document_embeddings = None
        self._reuse_partial_embedding_cache = False

        # Mining results (populated by _mine_hard_negatives)
        self.mined_neg_indices = None  # List[List[int]] - mined negative indices per query
        self.mined_neg_scores = None  # List[List[float]] - similarity scores for negatives
        self.pos_scores = None  # List[List[float]] - similarity scores for positives

    def setup(self):
        """Build all components needed for hard negative mining."""
        # Initialize distributed environment
        self.dist_env = build_distributed(self.cfg.get("dist_env", {}))

        # Validate and extract mining configuration
        self.mining_cfg = self.cfg.get("mining", None)
        if self.mining_cfg is None:
            raise ValueError(
                "Missing mining configuration. Provide mining parameters via command line:\n"
                "  --mining.train_qa_file_path /path/to/input.json\n"
                "  --mining.train_file_output_path /path/to/output.json\n"
                "  --mining.cache_embeddings_dir /path/to/cache (optional)\n"
                "  --mining.hard_neg_margin 0.95 (optional, default: 0.95)"
            )

        # Extract mining parameters with defaults
        self._extract_mining_params()

        # Validate required parameters
        self._validate_mining_params()

        logger.info(f"Loading encoder model from {self.model_name_or_path}...")
        multimodal_encoder_cfg = self._get_mining_param("multimodal_encoder")
        if multimodal_encoder_cfg is None:
            model_kwargs = {"use_liger_kernel": False, "use_sdpa_patching": True}
            if self.trust_remote_code:
                model_kwargs["trust_remote_code"] = True
            if self.attn_implementation is not None:
                model_kwargs["attn_implementation"] = self.attn_implementation
            self.model = NeMoAutoModelBiEncoder.from_pretrained(self.model_name_or_path, **model_kwargs)
            self.model = self.model.to(self.dist_env.device)
            self.model.eval()
            if self.model.pooling == "colbert":
                raise ValueError("ColBERT pooling returns token-level embeddings and is not supported by this miner.")
            self._configure_tokenizer()
        else:
            self.multimodal_encoder_config = multimodal_encoder_cfg.to_yaml_dict(resolve_env=True)
            encoder_config = multimodal_encoder_cfg.instantiate()
            self.multimodal_encoder = encoder_config.build(
                model_name_or_path=self.model_name_or_path,
                device=self.dist_env.device,
                trust_remote_code=self.trust_remote_code,
                attn_implementation=self.attn_implementation,
            )
            self._model_pooling = self.multimodal_encoder.pooling
            self._model_l2_normalize = self.multimodal_encoder.l2_normalize

        # Load dataset and corpus
        self._load_data()

        # Build document-to-index mappings
        self._build_document_mappings()

        # Prepare data for mining (extract queries, IDs, indices)
        self._prepare_data()

    def _get_mining_param(self, name, default=None):
        """Get mining parameter from config, with fallback to defaults.

        Args:
            name: Parameter name.
            default: Default value if not in config or MINING_DEFAULTS.

        Returns:
            Parameter value.
        """
        if default is None:
            default = MINING_DEFAULTS.get(name)
        return self.mining_cfg.get(name, default)

    def _extract_mining_params(self):
        """Extract all mining parameters from configuration."""
        mining_dict = self.mining_cfg.to_yaml_dict(resolve_env=True)
        unknown_fields = sorted(set(mining_dict) - MINING_CONFIG_FIELDS)
        if unknown_fields:
            supported_fields = ", ".join(sorted(MINING_CONFIG_FIELDS))
            raise ValueError(
                f"Unknown mining config field(s): {', '.join(unknown_fields)}. "
                f"Supported mining fields are: {supported_fields}"
            )

        # Required parameters
        self.train_qa_file_path = self._get_mining_param("train_qa_file_path")
        self.train_file_output_path = self._get_mining_param("train_file_output_path")
        self.model_name_or_path = self._get_mining_param("model_name_or_path")

        # Optional parameters with defaults
        self.cache_embeddings_dir = self._get_mining_param("cache_embeddings_dir")
        self.hard_negatives_to_mine = self._get_mining_param("hard_negatives_to_mine")
        self.hard_neg_margin = self._get_mining_param("hard_neg_margin")
        self.hard_neg_margin_type = self._get_mining_param("hard_neg_margin_type")
        self.mining_batch_size = self._get_mining_param("mining_batch_size")
        self.query_embedding_batch_size = self._get_mining_param("query_embedding_batch_size")
        self.document_embedding_batch_size = self._get_mining_param("document_embedding_batch_size")
        self.corpus_chunk_size = self._get_mining_param("corpus_chunk_size")
        self.load_embeddings_from_cache = self._get_mining_param("load_embeddings_from_cache")
        self.use_negatives_from_file = self._get_mining_param("use_negatives_from_file")
        self.overwrite_output = self._get_mining_param("overwrite_output")

        # Model loading: tokenizer defaults to model path if not specified
        self.tokenizer_name_or_path = self._get_mining_param("tokenizer_name_or_path")
        if self.tokenizer_name_or_path is None:
            self.tokenizer_name_or_path = self.model_name_or_path

        # Tokenizer special token behavior (optional; defaults to tokenizer behavior if None)
        self.add_bos_token = self._get_mining_param("add_bos_token")
        self.add_eos_token = self._get_mining_param("add_eos_token")

        # Attention implementation for model loading
        self.attn_implementation = self._get_mining_param("attn_implementation")
        self.trust_remote_code = self._get_mining_param("trust_remote_code")
        self.tokenizer_backend = self._get_mining_param("tokenizer_backend")
        self.tokenizer_force_default = self._get_mining_param("tokenizer_force_default")

        # Prefix and length parameters for embedding generation
        self.query_prefix = self._get_mining_param("query_prefix")
        self.passage_prefix = self._get_mining_param("passage_prefix")
        self.query_max_length = self._get_mining_param("query_max_length")
        self.passage_max_length = self._get_mining_param("passage_max_length")

    def _validate_mining_params(self):
        """Validate required mining parameters.

        Raises:
            ValueError: If any required parameter is missing or invalid.
        """
        if self.train_qa_file_path is None:
            raise ValueError("Missing required parameter: --mining.train_qa_file_path")
        if self.train_file_output_path is None:
            raise ValueError("Missing required parameter: --mining.train_file_output_path")
        if self.model_name_or_path is None:
            raise ValueError("Missing required parameter: --mining.model_name_or_path")

        input_path = Path(self.train_qa_file_path).expanduser().resolve(strict=False)
        output_path = Path(self.train_file_output_path).expanduser().resolve(strict=False)
        if output_path == input_path:
            raise ValueError("train_file_output_path must be different from train_qa_file_path")
        if output_path.exists() and not self.overwrite_output:
            raise ValueError(
                f"Output file already exists: {output_path}. "
                "Choose a new --mining.train_file_output_path or pass --mining.overwrite_output true."
            )

        # Validate margin type if margin is specified
        if self.hard_neg_margin is not None:
            valid_types = ["perc", "abs"]
            if self.hard_neg_margin_type.lower() not in valid_types:
                raise ValueError(
                    f"Invalid hard_neg_margin_type: {self.hard_neg_margin_type}. Must be one of {valid_types}"
                )

    def _configure_tokenizer(self):
        """Load and configure tokenizer with appropriate settings."""
        logger.info(f"Loading tokenizer from {self.tokenizer_name_or_path}...")

        # Build tokenizer kwargs
        tokenizer_kwargs = {}
        if self.add_bos_token is not None:
            tokenizer_kwargs["add_bos_token"] = self.add_bos_token
        if self.add_eos_token is not None:
            tokenizer_kwargs["add_eos_token"] = self.add_eos_token

        # Load tokenizer
        if self.tokenizer_backend is not None:
            tokenizer_kwargs["tokenizer_backend"] = self.tokenizer_backend
        if self.tokenizer_force_default:
            tokenizer_kwargs["force_default"] = True
        if self.trust_remote_code:
            tokenizer_kwargs["trust_remote_code"] = True
        self.tokenizer = NeMoAutoTokenizer.from_pretrained(self.tokenizer_name_or_path, **tokenizer_kwargs)

        # Log tokenizer configuration for transparency
        actual_bos = getattr(self.tokenizer, "add_bos_token", None)
        actual_eos = getattr(self.tokenizer, "add_eos_token", None)

        if self.add_bos_token is None and self.add_eos_token is None:
            logger.info(f"Using Automodel tokenizer defaults: add_bos_token={actual_bos}, add_eos_token={actual_eos}")
        else:
            logger.info(
                f"Using explicit tokenizer settings: "
                f"add_bos_token={self.add_bos_token}, add_eos_token={self.add_eos_token} "
                f"(overriding Automodel defaults)"
            )

        # Set pad token if needed
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"

    def _synchronize_ranks(self):
        """Synchronize all distributed ranks with a barrier.

        Handles device-specific barrier calls for CUDA vs CPU.
        """
        if torch.distributed.is_initialized():
            if self.dist_env.device.type == "cuda" and self.dist_env.device.index is not None:
                torch.distributed.barrier(device_ids=[self.dist_env.device.index])
            else:
                torch.distributed.barrier()

    def _load_data(self):
        """Load dataset and corpus from the input QA file.

        Uses load_datasets() from retrieval_dataset.py to load the questions
        dataset and corpus dictionary. Validates that only a single corpus
        is referenced.
        """
        logger.info(f"Loading dataset from {self.train_qa_file_path}")
        dataset, corpus_dict = load_datasets(self.train_qa_file_path)

        # Verify corpus points to a single path
        if len(corpus_dict) != 1:
            raise ValueError(
                f"Mining requires exactly one corpus, but found {len(corpus_dict)} corpora. "
                f"Corpus paths: {list(corpus_dict.keys())}"
            )

        self.corpus_id = list(corpus_dict.keys())[0]
        self.documents_dataset = corpus_dict[self.corpus_id]
        self.corpus_path = self.documents_dataset.path
        self.questions_dataset = dataset

        logger.info(f"Loaded {len(dataset)} questions from corpus: {self.corpus_id} ({self.corpus_path})")

    def _build_document_mappings(self):
        """Build bidirectional mappings between document IDs and indices.

        Creates doc_to_idx and idx_to_doc dictionaries for efficient lookup
        during the mining process. Documents are sorted by ID for deterministic
        ordering across runs.
        """
        all_doc_ids = sorted(self.documents_dataset.get_all_ids())
        self.doc_to_idx = {doc_id: i for i, doc_id in enumerate(all_doc_ids)}
        self.idx_to_doc = {i: doc_id for i, doc_id in enumerate(all_doc_ids)}

        logger.info(f"Built mappings for {len(all_doc_ids)} documents")

    def _prepare_data(self):
        """Extract query texts and document indices from questions dataset.

        Iterates through the questions dataset and extracts:
        - Query texts (with EMPTY_QUESTION placeholder for empty queries)
        - Question IDs
        - Corpus IDs
        - Positive document indices (mapped via doc_to_idx)
        - Supplied negative document indices (if use_negatives_from_file is True)
        """
        questions = []
        question_ids = []
        corpus_ids = []
        positive_document_indices = []
        supplied_negative_document_indices = []

        for row in tqdm(self.questions_dataset, desc="Processing questions"):
            # Handle empty questions with placeholder
            question_text = row["question"]
            if not question_text:
                question_text = EMPTY_QUESTION

            questions.append(question_text)
            question_ids.append(row["question_id"])
            corpus_id = row["corpus_id"]
            if corpus_id != self.corpus_id:
                raise ValueError(
                    f"Mining input row {row['question_id']} references corpus_id {corpus_id!r}, "
                    f"but this mining run loaded corpus_id {self.corpus_id!r}. Run one corpus per mining job."
                )
            corpus_ids.append(corpus_id)

            # Map positive doc IDs to indices
            pos_indices = [self.doc_to_idx[doc["id"]] for doc in row["pos_doc"]]
            positive_document_indices.append(pos_indices)

            # Map negative doc IDs to indices (only if use_negatives_from_file)
            neg_indices = []
            if self.use_negatives_from_file and row.get("neg_doc"):
                neg_indices = [self.doc_to_idx[doc["id"]] for doc in row["neg_doc"]]
            supplied_negative_document_indices.append(neg_indices)

        assert len(questions) == len(question_ids)
        seen_question_ids = set()
        duplicate_question_ids = []
        for question_id in question_ids:
            if question_id in seen_question_ids:
                duplicate_question_ids.append(question_id)
            seen_question_ids.add(question_id)
        if duplicate_question_ids:
            duplicate_examples = ", ".join(str(question_id) for question_id in duplicate_question_ids[:5])
            raise ValueError(
                "Mining requires unique question_id values so mined negatives can be written back unambiguously. "
                f"Duplicate question_id values include: {duplicate_examples}"
            )

        self.questions = questions
        self.question_ids = question_ids
        self.corpus_ids = corpus_ids
        self.pos_doc_indices = positive_document_indices
        self.supplied_neg_doc_indices = supplied_negative_document_indices

        logger.info(f"Prepared {len(questions)} questions for mining")

    # =========================================================================
    # Embedding Generation Methods
    # =========================================================================

    def _get_document_text(self, doc: dict) -> str:
        """Extract text from document dict, checking common field names.

        Args:
            doc: Document dictionary from corpus.

        Returns:
            Document text string.
        """
        # If a title is present, concatenate "{title} {text}", otherwise use "{text}".
        # Always strip whitespace.
        if "title" in doc:
            return (str(doc["title"]) + " " + doc["text"]).strip()
        return doc["text"].strip()

    def _encode_texts(
        self,
        texts: list[str],
        batch_size: int,
        max_length: int,
        prefix: str = "",
    ) -> np.ndarray:
        """Encode texts into embeddings.

        Args:
            texts: List of text strings to encode.
            batch_size: Batch size for encoding.
            max_length: Maximum sequence length for tokenization.
            prefix: Optional prefix to prepend to each text.

        Returns:
            numpy array of embeddings [num_texts, embedding_dim].
        """
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        embeddings = []
        num_texts = len(texts)
        num_batches = (num_texts + batch_size - 1) // batch_size

        # Some tokenizer backends, including MistralCommonBackend, do not support
        # the return_token_type_ids kwarg and do not advertise token type IDs.
        token_type_kwargs = {}
        if "token_type_ids" in getattr(self.tokenizer, "model_input_names", []):
            token_type_kwargs["return_token_type_ids"] = False

        for i in tqdm(range(0, num_texts, batch_size), desc="Encoding", total=num_batches):
            batch_texts = texts[i : i + batch_size]

            # Apply prefix if provided
            if prefix:
                batch_texts = [prefix + text for text in batch_texts]

            # Tokenize without return_tensors first (NeMo tokenizer compatibility)
            tokenized = self.tokenizer(
                batch_texts,
                max_length=max_length,
                truncation=True,
                padding=False,
                **token_type_kwargs,
            )

            # Convert to list of dicts for padding
            tokenized_list = [{k: tokenized[k][j] for k in tokenized.keys()} for j in range(len(batch_texts))]

            # Pad and convert to tensors
            inputs = self.tokenizer.pad(
                tokenized_list,
                padding="longest",
                return_tensors="pt",
            )
            inputs = {k: v.to(self.dist_env.device) for k, v in inputs.items()}

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                batch_embeds = self.model.encode(inputs)

            embeddings.append(batch_embeds.cpu().float().numpy())

        return np.concatenate(embeddings, axis=0)

    def _encode_queries(self) -> np.ndarray:
        """Encode all queries into embeddings.

        Uses self.query_prefix and self.query_max_length from mining config.

        Returns:
            numpy array of query embeddings [num_queries, embedding_dim].
        """
        if self.multimodal_encoder is not None:
            return self.multimodal_encoder.encode_queries(
                self.questions,
                batch_size=self.query_embedding_batch_size,
            )
        return self._encode_texts(
            texts=self.questions,
            batch_size=self.query_embedding_batch_size,
            max_length=self.query_max_length,
            prefix=self.query_prefix,
        )

    def _encode_queries_sharded(self) -> np.ndarray:
        """Encode queries sharded across ranks and assemble on rank0.

        This is useful when the number of queries is large (e.g., 100k+), and we want
        to utilize multiple GPUs for query embedding generation without sharding mining/scoring.

        Requires cache_embeddings_dir so ranks can write shard files and rank0 can assemble.
        """
        if self.dist_env.world_size == 1:
            return self._encode_queries()

        if not self.cache_embeddings_dir:
            raise ValueError(
                "Distributed query encoding requires --mining.cache_embeddings_dir so ranks can write query shards "
                "and rank0 can assemble them."
            )

        cache_dir = Path(self.cache_embeddings_dir)
        if self.multimodal_encoder is not None:
            cache_dir = cache_dir / MULTIMODAL_SCRATCH_DIR
        shard_dir = cache_dir / QUERY_SHARDS_DIR
        shard_dir.mkdir(parents=True, exist_ok=True)

        num_q = len(self.questions)
        ws = self.dist_env.world_size
        r = self.dist_env.rank

        # Compute this rank's partition
        local_start, local_end = _compute_rank_partition(num_q, ws, r)
        shard_path = shard_dir / f"queries_rank{r:04d}.npz"

        # Empty ranks still publish a shard so assembly remains rank-symmetric.
        if local_start == local_end:
            local_embeds = np.empty((0, 0), dtype=np.float32)
        else:
            local_embeds = self._load_partial_cache_shard(
                shard_path, local_end - local_start, "query shard", self._get_cached_embedding_width("query_shape")
            )
            if local_embeds is None:
                local_texts = self.questions[local_start:local_end]
                if self.multimodal_encoder is not None:
                    local_embeds = self.multimodal_encoder.encode_queries(
                        local_texts, batch_size=self.query_embedding_batch_size
                    )
                else:
                    local_embeds = self._encode_texts(
                        texts=local_texts,
                        batch_size=self.query_embedding_batch_size,
                        max_length=self.query_max_length,
                        prefix=self.query_prefix,
                    )
        _save_npz_array(shard_path, local_embeds)

        # Synchronize so rank0 can safely assemble
        self._synchronize_ranks()

        if not self.dist_env.is_main:
            return np.empty((0, 0), dtype=np.float32)

        # Assemble in rank order to preserve the original query order.
        parts: list[np.ndarray] = []
        for rr in range(ws):
            rr_path = shard_dir / f"queries_rank{rr:04d}.npz"
            if not rr_path.exists():
                raise FileNotFoundError(f"Missing query shard cache: {rr_path}")

            rr_emb = _load_npz_array(rr_path)
            rr_start, rr_end = _compute_rank_partition(num_q, ws, rr)
            expected = rr_end - rr_start
            _validate_shard_shape(rr_path, expected, rr_emb.shape[0])
            if expected > 0:
                parts.append(rr_emb)

        return _concatenate_embedding_shards(parts)

    def _load_partial_cache_shard(
        self,
        cache_path: Path,
        expected_size: int | None = None,
        label: str = "embedding shard",
        expected_width: int | None = None,
    ) -> np.ndarray | None:
        """Load a reusable partial cache shard, validating readability and shape."""
        if self.multimodal_encoder is not None:
            return None
        if not self._should_load_partial_cache(cache_path):
            return None

        try:
            cached_shard = _load_npz_array(cache_path)
        except Exception as exc:
            logger.warning("Ignoring unreadable %s cache %s: %s", label, cache_path, exc)
            return None

        if cached_shard.ndim != 2:
            logger.info("Cached %s %s is %sD, expected 2D; recomputing shard.", label, cache_path, cached_shard.ndim)
            return None

        if expected_size is not None and cached_shard.shape[0] != expected_size:
            logger.info(
                "Cached %s %s has %s rows, expected %s; recomputing shard.",
                label,
                cache_path,
                cached_shard.shape[0],
                expected_size,
            )
            return None

        if expected_width is not None and expected_size != 0 and cached_shard.shape[1] != expected_width:
            logger.info(
                "Cached %s %s has embedding width %s, expected %s; recomputing shard.",
                label,
                cache_path,
                cached_shard.shape[1],
                expected_width,
            )
            return None

        return cached_shard

    def _get_cached_embedding_width(self, shape_key: Literal["query_shape", "document_shape"]) -> int | None:
        """Return expected embedding width from matching cache metadata when available."""
        if self.multimodal_encoder is not None or not self._reuse_partial_embedding_cache:
            return None
        metadata = self._load_cache_metadata()
        if metadata is None or metadata.get("version") != EMBEDDINGS_CACHE_METADATA_VERSION:
            return None
        shape = metadata.get(shape_key)
        if not isinstance(shape, list) or len(shape) != 2:
            return None
        width = shape[1]
        return width if isinstance(width, int) and width > 0 else None

    def _load_cached_chunk(self, cache_path: Path, expected_size: int | None = None) -> np.ndarray | None:
        """Load a fully-assembled chunk cache if it exists and matches the current chunk."""
        cached_chunk = self._load_partial_cache_shard(
            cache_path, expected_size, "document chunk", self._get_cached_embedding_width("document_shape")
        )
        if cached_chunk is None:
            return None
        if self.dist_env.world_size > 1 and not self.dist_env.is_main:
            return np.empty((0, 0), dtype=np.float32)
        return cached_chunk

    def _encode_chunk_distributed(
        self,
        doc_indices: list[int],
        cache_path: Path,
    ) -> np.ndarray:
        """Encode a chunk of documents in distributed mode.

        Shards the documents within the chunk across ranks, encodes each shard,
        and assembles on rank0.

        Args:
            doc_indices: Corpus indices to encode.
            cache_path: Path for caching the assembled chunk.

        Returns:
            Assembled document embeddings for this chunk (rank0 only).
        """
        num_docs_in_chunk = len(doc_indices)
        ws = self.dist_env.world_size
        r = self.dist_env.rank

        # Compute this rank's partition
        local_start, local_end = _compute_rank_partition(num_docs_in_chunk, ws, r)

        # Per-rank cache for this chunk
        rank_cache_path = cache_path.parent / f"{cache_path.stem}_rank{r:04d}{cache_path.suffix}"

        # Compute or load this rank's slice
        local_expected = local_end - local_start
        local_embeds = self._load_partial_cache_shard(
            rank_cache_path, local_expected, "document rank shard", self._get_cached_embedding_width("document_shape")
        )
        if local_embeds is None:
            local_doc_indices = doc_indices[local_start:local_end]
            local_embeds = self._encode_document_indices(local_doc_indices)
            _save_npz_array(rank_cache_path, local_embeds)

        # Synchronize to ensure all rank shard files exist before assembly on rank0
        self._synchronize_ranks()

        # Assemble full chunk on rank0 (in the original doc_indices order)
        if self.dist_env.is_main:
            parts: list[np.ndarray] = []
            for rr in range(ws):
                rr_start, rr_end = _compute_rank_partition(num_docs_in_chunk, ws, rr)
                rr_path = cache_path.parent / f"{cache_path.stem}_rank{rr:04d}{cache_path.suffix}"
                if not rr_path.exists():
                    raise FileNotFoundError(f"Missing rank shard cache for chunk: {rr_path}")

                rr_emb = _load_npz_array(rr_path)
                expected = rr_end - rr_start
                _validate_shard_shape(rr_path, expected, rr_emb.shape[0])
                if expected > 0:
                    parts.append(rr_emb)

            embeddings = _concatenate_embedding_shards(parts)
            # Save assembled chunk for faster reuse next time
            _save_npz_array(cache_path, embeddings)
            return embeddings

        # Non-main ranks do not need the assembled chunk
        return np.empty((0, 0), dtype=np.float32)

    def _encode_chunk_local(
        self,
        doc_indices: list[int],
        cache_path: Path | None,
    ) -> np.ndarray:
        """Encode a chunk of documents locally (single-process).

        Args:
            doc_indices: Corpus indices to encode.
            cache_path: Optional path for caching.

        Returns:
            Document embeddings for this chunk.
        """
        embeddings = self._encode_document_indices(doc_indices)
        if cache_path is not None:
            _save_npz_array(cache_path, embeddings)
        return embeddings

    def _encode_document_indices(self, doc_indices: list[int]) -> np.ndarray:
        """Fetch and encode corpus documents in bounded batches and stable order."""
        if not doc_indices:
            return np.empty((0, 0), dtype=np.float32)
        embeddings = []
        for start in range(0, len(doc_indices), self.document_embedding_batch_size):
            batch_indices = doc_indices[start : start + self.document_embedding_batch_size]
            doc_ids = [self.idx_to_doc[idx] for idx in batch_indices]
            documents = [
                {**self.documents_dataset.get_document_by_id(doc_id), "_mining_document_id": doc_id}
                for doc_id in doc_ids
            ]
            if self.multimodal_encoder is not None:
                batch_embeddings = self.multimodal_encoder.encode_documents(
                    documents,
                    batch_size=self.document_embedding_batch_size,
                )
            else:
                texts = [self._get_document_text(document) for document in documents]
                batch_embeddings = self._encode_texts(
                    texts=texts,
                    batch_size=self.document_embedding_batch_size,
                    max_length=self.passage_max_length,
                    prefix=self.passage_prefix,
                )
            embeddings.append(batch_embeddings)
        return np.concatenate(embeddings, axis=0)

    def _encode_documents_chunk(
        self,
        doc_indices: list[int],
        cache_path: Path | None = None,
    ) -> np.ndarray:
        """Encode a chunk of documents into embeddings.

        Args:
            doc_indices: List of document indices to encode.
            cache_path: Optional path to save/load chunk cache.

        Returns:
            numpy array of document embeddings [num_docs, embedding_dim].
        """
        # Fast path: load from cache if available. In initialized distributed runs, rank0 decides whether the
        # assembled chunk cache is reusable and broadcasts that decision so every rank takes the same branch.
        cached_result = None
        if self.dist_env.world_size > 1 and torch.distributed.is_initialized():
            cache_hit = False
            if self.dist_env.is_main:
                cached_result = self._load_cached_chunk(cache_path, expected_size=len(doc_indices))
                cache_hit = cached_result is not None
            flag_device = self.dist_env.device if self.dist_env.device.type == "cuda" else torch.device("cpu")
            flag = torch.tensor([1 if cache_hit else 0], dtype=torch.int64, device=flag_device)
            torch.distributed.broadcast(flag, src=0)
            cache_hit = bool(flag.item())
            if cache_hit:
                if self.dist_env.is_main:
                    return cached_result
                return np.empty((0, 0), dtype=np.float32)
        else:
            cached_result = self._load_cached_chunk(cache_path, expected_size=len(doc_indices))
            if cached_result is not None:
                return cached_result

        # Encode: distributed or local
        if self.dist_env.world_size > 1:
            if cache_path is None:
                raise ValueError(
                    "Distributed mining requires --mining.cache_embeddings_dir so ranks can shard document encoding "
                    "and rank0 can assemble embeddings from cached corpus chunks."
                )
            return self._encode_chunk_distributed(doc_indices, cache_path)
        else:
            return self._encode_chunk_local(doc_indices, cache_path)

    def _encode_all_documents(self) -> np.ndarray:
        """Encode all documents in corpus, chunk by chunk.

        Returns:
            numpy array of document embeddings [num_docs, embedding_dim].
        """
        # Setup cache directory if caching enabled
        chunk_cache_dir = None
        if self.cache_embeddings_dir:
            cache_dir = Path(self.cache_embeddings_dir)
            if self.multimodal_encoder is not None:
                cache_dir = cache_dir / MULTIMODAL_SCRATCH_DIR
            chunk_cache_dir = cache_dir / CORPUS_CHUNKS_DIR
            chunk_cache_dir.mkdir(parents=True, exist_ok=True)
        elif self.dist_env.world_size > 1:
            raise ValueError(
                "Distributed mining requires --mining.cache_embeddings_dir so ranks can shard document encoding "
                "and rank0 can assemble embeddings from cached corpus chunks."
            )

        total_docs = len(self.idx_to_doc)
        all_embeddings = []  # only populated on rank0

        # Process documents in chunks
        chunk_idx = 0
        num_chunks = (total_docs + self.corpus_chunk_size - 1) // self.corpus_chunk_size
        for start in tqdm(
            range(0, total_docs, self.corpus_chunk_size),
            desc="Encoding document chunks",
            total=num_chunks,
            disable=not self.dist_env.is_main,
        ):
            end = min(start + self.corpus_chunk_size, total_docs)
            doc_indices = list(range(start, end))

            cache_path = None
            if chunk_cache_dir:
                cache_path = chunk_cache_dir / f"chunk_{chunk_idx:04d}.npz"

            chunk_embeddings = self._encode_documents_chunk(doc_indices, cache_path)
            if self.dist_env.is_main:
                all_embeddings.append(chunk_embeddings)

            chunk_idx += 1

        if self.dist_env.is_main:
            return _concatenate_embedding_shards(all_embeddings)
        return np.empty((0, 0), dtype=np.float32)

    def _hash_cache_values(self, values: Sequence[str | int] | None) -> str:
        """Build a stable digest for ordered cache identity values."""
        hasher = hashlib.sha256()
        for value in values or []:
            hasher.update(str(value).encode("utf-8"))
            hasher.update(b"\0")
        return hasher.hexdigest()

    def _hash_file_contents(self, path_value: str | None) -> str | None:
        """Hash the contents of a local file when it is available."""
        if path_value is None:
            return None
        path = Path(str(path_value))
        if not path.is_file():
            return None
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _hash_local_path_state(self, path_value: str | None) -> str | None:
        """Hash local file names, sizes, and mtimes for mutable model/tokenizer paths."""
        if path_value is None:
            return None
        path = Path(str(path_value))
        if not path.exists():
            return None
        # Cache and mined JSON can be nested under a model, tokenizer or corpus.
        # Ignore only generated artifacts so other files in those directories still count.
        path = path.resolve()
        generated_files: set[Path] = set()
        generated_dirs: set[Path] = set()
        if self.cache_embeddings_dir:
            cache = Path(self.cache_embeddings_dir).resolve()
            generated_files.update(
                cache / name
                for name in (QUERY_EMBEDDINGS_FNAME, DOCUMENT_EMBEDDINGS_FNAME, EMBEDDINGS_CACHE_METADATA_FNAME)
            )
            generated_dirs.update(
                cache / name for name in (CORPUS_CHUNKS_DIR, QUERY_SHARDS_DIR, MULTIMODAL_SCRATCH_DIR)
            )
        if self.train_file_output_path:
            output = Path(self.train_file_output_path)
            generated_files.add(output.parent.resolve() / output.name)
        files = [path] if path.is_file() else sorted(file_path for file_path in path.rglob("*") if file_path.is_file())
        root = path if path.is_dir() else path.parent
        hasher = hashlib.sha256()
        hasher.update(str(path).encode("utf-8"))
        for file_path in files:
            if file_path in generated_files or any(file_path.is_relative_to(directory) for directory in generated_dirs):
                continue
            try:
                stat = file_path.stat()
            except OSError:
                continue
            relative_path = file_path.relative_to(root)
            hasher.update(str(relative_path).encode("utf-8"))
            hasher.update(str(stat.st_size).encode("utf-8"))
            hasher.update(str(stat.st_mtime_ns).encode("utf-8"))
        return hasher.hexdigest()

    def _get_ordered_doc_ids(self) -> list[str]:
        """Return document IDs in embedding row order."""
        return [self.idx_to_doc[idx] for idx in sorted(self.idx_to_doc)]

    def _hash_ordered_document_contents(self) -> str | None:
        """Hash ordered corpus document IDs and text used for passage embeddings."""
        if self.documents_dataset is None:
            return None
        hasher = hashlib.sha256()
        for doc_id in self._get_ordered_doc_ids():
            document = self.documents_dataset.get_document_by_id(doc_id)
            hasher.update(str(doc_id).encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(self._get_document_text(document).encode("utf-8"))
            hasher.update(b"\0")
        return hasher.hexdigest()

    def _get_model_pooling(self) -> str | None:
        """Read pooling from the live model or its saved metadata."""
        return self.model.pooling if self.model is not None else self._model_pooling

    def _get_model_l2_normalize(self) -> bool | None:
        """Read l2_normalize from the live model or its saved metadata."""
        return self.model.l2_normalize if self.model is not None else self._model_l2_normalize

    def _build_cache_fingerprint(self) -> _EmbeddingCacheFingerprint:
        """Build the cache identity used to decide whether embeddings are reusable."""
        return {
            "model_name_or_path": str(self.model_name_or_path),
            "tokenizer_name_or_path": str(self.tokenizer_name_or_path),
            "train_qa_file_path": str(self.train_qa_file_path),
            "train_qa_file_hash": self._hash_file_contents(self.train_qa_file_path),
            "model_path_state_hash": self._hash_local_path_state(self.model_name_or_path),
            "tokenizer_path_state_hash": self._hash_local_path_state(self.tokenizer_name_or_path),
            "corpus_id": str(self.corpus_id),
            "corpus_path": str(self.corpus_path),
            "corpus_path_state_hash": self._hash_local_path_state(self.corpus_path),
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
            "query_max_length": self.query_max_length,
            "passage_max_length": self.passage_max_length,
            "corpus_chunk_size": self.corpus_chunk_size,
            "add_bos_token": self.add_bos_token,
            "add_eos_token": self.add_eos_token,
            "attn_implementation": self.attn_implementation,
            "tokenizer_backend": self.tokenizer_backend,
            "tokenizer_force_default": self.tokenizer_force_default,
            "trust_remote_code": self.trust_remote_code,
            "pooling": self._get_model_pooling(),
            "l2_normalize": self._get_model_l2_normalize(),
            "world_size": self.dist_env.world_size,
            "num_questions": len(self.questions or []),
            "num_documents": len(self.idx_to_doc or {}),
            "question_ids_hash": self._hash_cache_values(self.question_ids),
            "questions_hash": self._hash_cache_values(self.questions),
            "document_ids_hash": self._hash_cache_values(self._get_ordered_doc_ids()),
            "document_content_hash": self._hash_ordered_document_contents(),
        }

    def _cache_metadata_path(self) -> Path | None:
        """Return the path to the embedding cache metadata file."""
        if not self.cache_embeddings_dir:
            return None
        return Path(self.cache_embeddings_dir) / EMBEDDINGS_CACHE_METADATA_FNAME

    def _load_cache_metadata(self) -> _EmbeddingCacheMetadata | None:
        """Load embedding cache metadata if it exists and is valid JSON."""
        metadata_path = self._cache_metadata_path()
        if metadata_path is None or not metadata_path.exists():
            return None
        try:
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
        except (OSError, json.JSONDecodeError):
            logger.warning("Ignoring invalid embedding cache metadata at %s", metadata_path)
            return None
        return metadata if isinstance(metadata, dict) else None

    def _cache_metadata_matches(
        self,
        metadata: _EmbeddingCacheMetadata | None,
        query_shape: tuple[int, ...] | None = None,
        document_shape: tuple[int, ...] | None = None,
        expected_fingerprint: _EmbeddingCacheFingerprint | None = None,
    ) -> bool:
        """Check whether cache metadata matches the current mining run."""
        if metadata is None:
            logger.info("Embedding cache metadata is missing; recomputing embeddings.")
            return False
        if metadata.get("version") != EMBEDDINGS_CACHE_METADATA_VERSION:
            logger.info("Embedding cache metadata version changed; recomputing embeddings.")
            return False
        if expected_fingerprint is None:
            expected_fingerprint = self._build_cache_fingerprint()
        if metadata.get("fingerprint") != expected_fingerprint:
            logger.info("Embedding cache fingerprint does not match this mining run; recomputing embeddings.")
            return False

        expected_query_shape = metadata.get("query_shape")
        expected_document_shape = metadata.get("document_shape")
        if (
            not isinstance(expected_query_shape, list)
            or not expected_query_shape
            or not isinstance(expected_document_shape, list)
            or not expected_document_shape
        ):
            logger.info("Embedding cache metadata is missing shape information; recomputing embeddings.")
            return False
        if expected_query_shape[0] != len(self.questions or []):
            logger.info("Query cache metadata shape does not match the current input; recomputing embeddings.")
            return False
        if expected_document_shape[0] != len(self.idx_to_doc or {}):
            logger.info("Document cache metadata shape does not match the current corpus; recomputing embeddings.")
            return False
        if query_shape is not None and expected_query_shape != list(query_shape):
            logger.info("Cached query embedding file shape differs from metadata; recomputing embeddings.")
            return False
        if document_shape is not None and expected_document_shape != list(document_shape):
            logger.info("Cached document embedding file shape differs from metadata; recomputing embeddings.")
            return False
        return True

    def _write_cache_metadata(self, query_embeddings: np.ndarray, document_embeddings: np.ndarray) -> None:
        """Write embedding cache metadata after consolidated embeddings are saved."""
        metadata_path = self._cache_metadata_path()
        if metadata_path is None:
            return
        metadata: _EmbeddingCacheMetadata = {
            "version": EMBEDDINGS_CACHE_METADATA_VERSION,
            "fingerprint": self._build_cache_fingerprint(),
            "query_shape": list(query_embeddings.shape),
            "document_shape": list(document_embeddings.shape),
        }
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2, sort_keys=True)

    def _should_load_partial_cache(self, cache_path: Path | None) -> bool:
        """Return whether query shard or corpus chunk caches may be reused."""
        return (
            self.load_embeddings_from_cache
            and self._reuse_partial_embedding_cache
            and cache_path is not None
            and cache_path.exists()
        )

    def _load_embeddings_from_cache(
        self,
        expected_fingerprint: _EmbeddingCacheFingerprint | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Load query and document embeddings from cache.

        Returns:
            Tuple of (query_embeddings, document_embeddings), or (None, None) if not found.
        """
        if not self.cache_embeddings_dir:
            return None, None

        cache_dir = Path(self.cache_embeddings_dir)
        query_path = cache_dir / QUERY_EMBEDDINGS_FNAME
        doc_path = cache_dir / DOCUMENT_EMBEDDINGS_FNAME

        if not query_path.exists() or not doc_path.exists():
            return None, None

        if expected_fingerprint is None:
            expected_fingerprint = self._build_cache_fingerprint()
        metadata = self._load_cache_metadata()
        if not self._cache_metadata_matches(metadata, expected_fingerprint=expected_fingerprint):
            return None, None

        try:
            query_embeddings = _load_npz_array(query_path)
            doc_embeddings = _load_npz_array(doc_path)
        except Exception as exc:
            logger.warning("Ignoring unreadable embedding cache in %s: %s", cache_dir, exc)
            return None, None

        if not self._cache_metadata_matches(
            metadata,
            query_embeddings.shape,
            doc_embeddings.shape,
            expected_fingerprint=expected_fingerprint,
        ):
            return None, None

        return query_embeddings, doc_embeddings

    def _has_full_embeddings_cache(self) -> bool:
        """Check if the consolidated (rank0) embedding cache matches this run."""
        if not self.cache_embeddings_dir:
            return False
        cache_dir = Path(self.cache_embeddings_dir)
        query_path = cache_dir / QUERY_EMBEDDINGS_FNAME
        doc_path = cache_dir / DOCUMENT_EMBEDDINGS_FNAME
        if not query_path.exists() or not doc_path.exists():
            return False
        query_embeddings, doc_embeddings = self._load_embeddings_from_cache()
        return query_embeddings is not None and doc_embeddings is not None

    def _save_embeddings_to_cache(
        self,
        query_embeddings: np.ndarray,
        document_embeddings: np.ndarray,
    ) -> None:
        """Save query and document embeddings to cache.

        Args:
            query_embeddings: Query embeddings array.
            document_embeddings: Document embeddings array.
        """
        if not self.cache_embeddings_dir:
            return

        cache_dir = Path(self.cache_embeddings_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        _save_npz_array(cache_dir / QUERY_EMBEDDINGS_FNAME, query_embeddings)
        _save_npz_array(cache_dir / DOCUMENT_EMBEDDINGS_FNAME, document_embeddings)
        self._write_cache_metadata(query_embeddings, document_embeddings)

        logger.info(f"Saved embeddings to cache: {cache_dir}")

    def _generate_embeddings(self) -> tuple[np.ndarray, np.ndarray]:
        """Generate embeddings for queries and documents.

        Handles caching and orchestrates the encoding process.

        Returns:
            Tuple of (query_embeddings, document_embeddings).
        """
        if self.multimodal_encoder is not None and self.load_embeddings_from_cache:
            raise ValueError(
                "Reusable embedding caches are not supported for multimodal mining because processor, model, query, "
                "corpus, and source-image identity cannot yet be validated. Set mining.load_embeddings_from_cache=false."
            )

        # Try loading from cache first.
        #
        # In distributed runs, only rank0 needs the consolidated embeddings for mining.
        # To avoid redundant IO, rank0 validates the consolidated cache before broadcasting a hit;
        # non-main ranks only proceed with dummy arrays when rank0 has already loaded a valid cache.
        self._reuse_partial_embedding_cache = self.load_embeddings_from_cache
        if self.load_embeddings_from_cache and self.cache_embeddings_dir:
            cache_hit = False
            query_embeddings = None
            document_embeddings = None
            expected_fingerprint = None
            distributed = self.dist_env.world_size > 1 and torch.distributed.is_initialized()
            cache_error = None
            cache_status = 0
            if not distributed or self.dist_env.is_main:
                try:
                    expected_fingerprint = self._build_cache_fingerprint()
                    query_embeddings, document_embeddings = self._load_embeddings_from_cache(expected_fingerprint)
                    if query_embeddings is not None and document_embeddings is not None:
                        cache_status = 1
                    elif self._cache_metadata_matches(
                        self._load_cache_metadata(), expected_fingerprint=expected_fingerprint
                    ):
                        cache_status = 2
                except Exception as exc:
                    # Every rank must reach the status broadcast even if rank0 cannot read the cache/corpus.
                    cache_error = exc
                    cache_status = -1
            if distributed:
                flag_device = self.dist_env.device if self.dist_env.device.type == "cuda" else torch.device("cpu")
                flag = torch.tensor([cache_status], dtype=torch.int64, device=flag_device)
                torch.distributed.broadcast(flag, src=0)
                cache_status = int(flag.item())
            if cache_status == -1:
                raise RuntimeError("Rank0 could not validate the embedding cache or corpus identity") from cache_error
            cache_hit = cache_status == 1
            self._reuse_partial_embedding_cache = cache_status == 2

            if cache_hit:
                if self.dist_env.is_main:
                    logger.info(
                        f"Loaded embeddings from cache: queries={query_embeddings.shape}, "
                        f"documents={document_embeddings.shape}"
                    )
                    return query_embeddings, document_embeddings
                # Non-main ranks do not need to read large cache files.
                return np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=np.float32)

            if self.dist_env.is_main:
                logger.info("Cache not found or incomplete, generating embeddings...")
        # A refresh must invalidate the previous generation before overwriting any shard or full array.
        # Otherwise an interrupted refresh can leave old metadata authorizing mixed-generation embeddings.
        invalidation_error = None
        if (
            self.cache_embeddings_dir
            and self.dist_env.is_main
            and self.multimodal_encoder is None
            and not self._reuse_partial_embedding_cache
        ):
            try:
                self._cache_metadata_path().unlink(missing_ok=True)
            except OSError as exc:
                invalidation_error = exc
        failed = int(invalidation_error is not None)
        if self.dist_env.world_size > 1 and torch.distributed.is_initialized():
            flag_device = self.dist_env.device if self.dist_env.device.type == "cuda" else torch.device("cpu")
            flag = torch.tensor([failed], dtype=torch.int64, device=flag_device)
            torch.distributed.broadcast(flag, src=0)
            failed = int(flag.item())
        if failed:
            raise RuntimeError(
                "Rank0 could not invalidate the previous embedding cache generation"
            ) from invalidation_error

        # Generate query embeddings (shard across ranks if distributed)
        query_embeddings = None
        logger.info(f"Encoding {len(self.questions)} queries...")
        if self.dist_env.world_size > 1:
            query_embeddings = self._encode_queries_sharded()
        else:
            query_embeddings = self._encode_queries()
        if self.dist_env.is_main:
            logger.info(f"Query embeddings shape: {query_embeddings.shape}")

        # Generate document embeddings
        num_docs = len(self.idx_to_doc)
        logger.info(f"Encoding {num_docs} documents...")
        document_embeddings = self._encode_all_documents()
        if self.dist_env.is_main:
            logger.info(f"Document embeddings shape: {document_embeddings.shape}")

        # Save to cache (rank0 only; writes the consolidated query_embeddings.npz and passage_embeddings.npz)
        if self.cache_embeddings_dir and self.dist_env.is_main and self.multimodal_encoder is None:
            self._save_embeddings_to_cache(query_embeddings, document_embeddings)

        # Only rank0 proceeds to mining/output; other ranks return dummy arrays.
        if not self.dist_env.is_main:
            return np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=np.float32)

        assert query_embeddings is not None
        return query_embeddings, document_embeddings

    def _unload_model(self):
        """Unload the model from GPU memory after embedding generation.

        This frees up GPU memory for the mining phase, which only operates
        on embeddings and doesn't need the model parameters.

        Model metadata (pooling, l2_normalize) is extracted before unloading
        to ensure it's available for output generation.
        """
        if self.multimodal_encoder is not None:
            self.multimodal_encoder.release_model()
        elif self.model is not None:
            # Preserve legacy text-model metadata before releasing the model.
            self._model_pooling = self.model.pooling
            self._model_l2_normalize = self.model.l2_normalize
            self.model.cpu()
            self.model = None
        else:
            return

        # Clear CUDA cache
        torch.cuda.empty_cache()

        if self.dist_env.is_main:
            allocated = torch.cuda.memory_allocated(self.dist_env.device) / 1e9
            logger.info(f"Model unloaded. GPU memory allocated: {allocated:.2f}GB")

    # =========================================================================
    # Hard Negative Mining Methods
    # =========================================================================

    def _mine_hard_negatives(
        self,
        query_embeddings: np.ndarray,
        document_embeddings: np.ndarray,
        pos_doc_indices: list[list[int]],
        batch_size: int,
        num_negs: int,
        hard_neg_margin: float | None = None,
        hard_neg_margin_type: str | None = None,
    ) -> tuple[list[list[int]], list[list[float]], list[list[float | None]]]:
        """Mine hard negatives for each query.

        This implementation uses the following key behaviors:
        - Deduplicates positive indices before masking (avoids double-masking)
        - Preserves original order of positive scores (matches pos_doc order in input)
        - Uses vectorized batch-level margin filtering for efficiency
        - Uses batch-level topk for efficiency

        Args:
            query_embeddings: Query embeddings [num_queries, embedding_dim].
            document_embeddings: Document embeddings [num_docs, embedding_dim].
            pos_doc_indices: List of positive document indices for each query.
            batch_size: Number of queries to process per batch.
            num_negs: Number of hard negatives to mine per query.
            hard_neg_margin: Optional margin for filtering false negatives.
            hard_neg_margin_type: "perc" (percentage) or "abs" (absolute).

        Returns:
            Tuple of:
                - neg_indices: List of hard negative indices per query
                - neg_scores: Similarity scores for each hard negative
                - pos_scores: Similarity scores for each positive document; None when the raw score is non-finite
        """
        if query_embeddings.ndim != 2 or document_embeddings.ndim != 2:
            raise ValueError(
                "Hard negative mining supports 2D single-vector embeddings only. "
                "Token-level embeddings such as ColBERT pooling are not supported by this miner."
            )

        # Convert document embeddings to tensor once (encoder embeddings are 2D)
        mining_device = self.dist_env.device
        doc_embeddings_tensor = torch.tensor(document_embeddings, device=mining_device)

        neg_indices_all = []
        neg_scores_all = []
        pos_scores_all = []

        num_queries = query_embeddings.shape[0]
        num_batches = (num_queries + batch_size - 1) // batch_size

        for batch_idx in tqdm(range(num_batches), desc="Mining hard negatives"):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, num_queries)

            # Get batch of query embeddings and positive indices
            batch_query_embs = query_embeddings[start_idx:end_idx]
            batch_pos_indices = pos_doc_indices[start_idx:end_idx]

            # Compute similarity scores: [batch_size, num_docs]
            batch_query_tensor = torch.tensor(batch_query_embs, device=mining_device)
            batch_scores = batch_query_tensor @ doc_embeddings_tensor.T
            batch_scores[~torch.isfinite(batch_scores)] = float("-inf")

            # Extract positive scores and mask positives
            min_pos_scores = []  # Minimum positive score per query (for margin filtering)
            apply_margin = []
            batch_pos_scores = []

            for i, pos_indices in enumerate(batch_pos_indices):
                # Use dict to store scores by index (for deduplication and order preservation)
                scores_by_idx = {}

                # Deduplicate positive indices before processing
                for pos_idx in list(set(pos_indices)):
                    score = batch_scores[i, pos_idx].item()
                    scores_by_idx[pos_idx] = score
                    # Mask out positive documents
                    batch_scores[i, pos_idx] = float("-inf")

                # Reconstruct scores in original order (preserves pos_doc order for output)
                query_pos_scores = [
                    score if math.isfinite(score) else None
                    for score in (scores_by_idx[pos_idx] for pos_idx in pos_indices)
                ]
                batch_pos_scores.append(query_pos_scores)

                # Track minimum positive score for margin filtering
                finite_pos_scores = [score for score in scores_by_idx.values() if math.isfinite(score)]
                if finite_pos_scores:
                    min_pos_scores.append(min(finite_pos_scores))
                    apply_margin.append(True)
                else:
                    min_pos_scores.append(0.0)  # Handle edge case of no positives
                    apply_margin.append(False)

            # Vectorized margin filtering
            if hard_neg_margin is not None:
                min_pos_tensor = torch.tensor(min_pos_scores, device=mining_device)

                if hard_neg_margin_type.lower() == "abs":
                    threshold = torch.unsqueeze(min_pos_tensor - hard_neg_margin, dim=1)
                elif hard_neg_margin_type.lower() == "perc":
                    threshold = torch.unsqueeze(min_pos_tensor * hard_neg_margin, dim=1)
                else:
                    threshold = None

                if threshold is not None:
                    downscore_mask = batch_scores > threshold
                    apply_margin_tensor = torch.tensor(apply_margin, dtype=torch.bool, device=mining_device).unsqueeze(
                        1
                    )
                    downscore_mask = downscore_mask & apply_margin_tensor
                    batch_scores[downscore_mask] = float("-inf")

            # Batch-level top-k selection. Positives, non-finite scores, and margin-filtered candidates are already
            # set to -inf. If fewer finite candidates remain than requested, return that smaller set.
            k = min(num_negs * TOPK_BUFFER_MULTIPLIER, batch_scores.shape[1])
            topk = batch_scores.topk(k=k, dim=1)
            topk_indices = topk.indices.tolist()
            topk_scores = topk.values.tolist()

            # Post-process: remove any remaining positives and limit to num_negs
            for i, query_pos_indices in enumerate(batch_pos_indices):
                pos_set = set(query_pos_indices)

                # Filter out positives and candidates removed by margin filtering.
                hard_neg_candidates = []
                hard_neg_scores = []
                for idx, score in zip(topk_indices[i], topk_scores[i]):
                    if idx in pos_set or not math.isfinite(score):
                        continue
                    hard_neg_candidates.append(idx)
                    hard_neg_scores.append(score)

                # Limit to num_negs
                neg_indices_all.append(hard_neg_candidates[:num_negs])
                neg_scores_all.append(hard_neg_scores[:num_negs])

            pos_scores_all.extend(batch_pos_scores)

        return neg_indices_all, neg_scores_all, pos_scores_all

    # =========================================================================
    # Output Generation Methods
    # =========================================================================

    def _get_mining_args_dict(self) -> dict[str, Any]:
        """Get dictionary of mining arguments for output metadata.

        Returns:
            Dict containing all mining parameters for reproducibility.
        """
        metadata = {
            "train_qa_file_path": str(self.train_qa_file_path),
            "train_file_output_path": str(self.train_file_output_path),
            "cache_embeddings_dir": str(self.cache_embeddings_dir) if self.cache_embeddings_dir else None,
            "hard_negatives_to_mine": self.hard_negatives_to_mine,
            "hard_neg_margin": self.hard_neg_margin,
            "hard_neg_margin_type": self.hard_neg_margin_type,
            "mining_batch_size": self.mining_batch_size,
            "query_embedding_batch_size": self.query_embedding_batch_size,
            "document_embedding_batch_size": self.document_embedding_batch_size,
            "corpus_chunk_size": self.corpus_chunk_size,
            "use_negatives_from_file": self.use_negatives_from_file,
            "trust_remote_code": self.trust_remote_code,
            "multimodal_encoder": self.multimodal_encoder_config,
            "cache_reuse": self.load_embeddings_from_cache if self.multimodal_encoder is None else False,
            "overwrite_output": self.overwrite_output,
            # Model info (loaded directly from path, not from config)
            "model_name_or_path": str(self.model_name_or_path),
            "pooling": self._get_model_pooling(),
            "l2_normalize": self._get_model_l2_normalize(),
        }
        if self.multimodal_encoder is None:
            metadata.update(
                query_prefix=self.query_prefix,
                passage_prefix=self.passage_prefix,
                query_max_length=self.query_max_length,
                passage_max_length=self.passage_max_length,
                add_bos_token=self.add_bos_token,
                add_eos_token=self.add_eos_token,
                tokenizer_backend=self.tokenizer_backend,
                tokenizer_force_default=self.tokenizer_force_default,
                tokenizer_name_or_path=str(self.tokenizer_name_or_path),
            )
        return metadata

    def _build_negative_docs_by_question_id(self) -> dict[str, list[dict[str, Any]]]:
        """Build mapping from question_id to mined negative documents with scores.

        Keep supplied negatives first, excluding known positives. When a
        supplied negative is also mined, retain its computed score.

        Returns:
            Dict mapping question_id to list of {"id": doc_id, "score": score} dicts.
        """
        negative_docs_by_question_id = {}
        for i, question_id in enumerate(self.question_ids):
            scores: dict[int, float] = {}
            if self.use_negatives_from_file:
                positives = set(self.pos_doc_indices[i])
                for idx in self.supplied_neg_doc_indices[i]:
                    if idx not in positives:
                        scores[idx] = -1  # Unknown unless this document was also mined.
            scores.update(zip(self.mined_neg_indices[i], self.mined_neg_scores[i], strict=True))
            negative_docs_by_question_id[question_id] = [
                {"id": self.idx_to_doc[idx], "score": score} for idx, score in scores.items()
            ]

        return negative_docs_by_question_id

    def _build_positive_scores_by_question_id(self) -> dict[str, list[float | None]]:
        """Build mapping from question_id to positive document scores.

        Scores are in the same order as pos_doc in the original data. Non-finite scores are stored as None.

        Returns:
            Dict mapping question_id to list of positive scores.
        """
        return {question_id: scores for question_id, scores in zip(self.question_ids, self.pos_scores)}

    def _rewrite_corpus_paths_for_output(
        self, corpus_config: _CorpusEntry | list[_CorpusEntry], output_path: Path
    ) -> _CorpusEntry | list[_CorpusEntry]:
        """Rebase paths using the same lexical JSON directories as load_datasets."""
        input_dir = os.path.dirname(os.path.abspath(self.train_qa_file_path))
        output_dir = os.path.dirname(os.path.abspath(output_path))

        def rewrite_entry(entry: _CorpusEntry) -> _CorpusEntry:
            path = entry.get("path")
            if not path or os.path.isabs(path):
                return entry
            return {**entry, "path": os.path.relpath(os.path.join(input_dir, path), output_dir)}

        if isinstance(corpus_config, list):
            return [rewrite_entry(entry) for entry in corpus_config]
        return rewrite_entry(corpus_config)

    def _write_output(self) -> None:
        """Write the output JSON file with mined hard negatives.

        The output format:
        - Preserves all top-level keys from input (corpus, etc.)
        - Adds mining metadata section with parameters used
        - Replaces neg_doc with newly mined negatives
        - Adds similarity scores to all documents (pos_doc and neg_doc)
        - Removes legacy score fields (pos_score, neg_scores) if present
        """
        output_path = Path(self.train_file_output_path)

        # Load original input file (preserves all top-level keys like corpus)
        with open(self.train_qa_file_path, "r") as f:
            output = json.load(f)

        # Build lookup dictionaries
        neg_docs_by_qid = self._build_negative_docs_by_question_id()
        pos_scores_by_qid = self._build_positive_scores_by_question_id()

        # Add mining metadata and keep relative corpus references valid from the output JSON location.
        output["mining"] = {"args": self._get_mining_args_dict()}
        if "corpus" in output:
            output["corpus"] = self._rewrite_corpus_paths_for_output(output["corpus"], output_path)

        # Iterate through original rows when available so custom row metadata round-trips.
        source_rows = output.get("data") or self.questions_dataset
        output["data"] = []
        for source_row in source_rows:
            row = dict(source_row)
            question_id = row["question_id"]

            # Replace neg_doc with mined negatives
            row["neg_doc"] = neg_docs_by_qid.get(question_id, [])

            # Add scores to positive docs
            pos_scores = pos_scores_by_qid.get(question_id, [])
            row["pos_doc"] = [
                dict(pos_doc) if isinstance(pos_doc, dict) else {"id": pos_doc} for pos_doc in row.get("pos_doc", [])
            ]
            for j, pos_doc in enumerate(row["pos_doc"]):
                if j < len(pos_scores):
                    score = pos_scores[j]
                    if score is not None and math.isfinite(float(score)):
                        pos_doc["score"] = score
                    else:
                        pos_doc.pop("score", None)
                else:
                    pos_doc.pop("score", None)

            # Remove legacy score fields if present
            if "pos_score" in row:
                row.pop("pos_score")
            if "neg_scores" in row:
                row.pop("neg_scores")

            output["data"].append(row)

        # Ensure output directory exists
        input_path = Path(self.train_qa_file_path).expanduser().resolve(strict=False)
        resolved_output_path = output_path.expanduser().resolve(strict=False)
        if resolved_output_path == input_path:
            raise ValueError("train_file_output_path must be different from train_qa_file_path")
        if resolved_output_path.exists() and not self.overwrite_output:
            raise ValueError(
                f"Output file already exists: {resolved_output_path}. "
                "Choose a new --mining.train_file_output_path or pass --mining.overwrite_output true."
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Stage privately but let the umask govern new files and retain sharing permissions on refresh.
        with tempfile.TemporaryDirectory(dir=output_path.parent, prefix=f".{output_path.name}.") as staging:
            tmp_output_path = Path(staging) / output_path.name
            with tmp_output_path.open("x", encoding="utf-8") as stream:
                json.dump(output, stream, indent=4, ensure_ascii=False)
            if output_path.is_file() and not output_path.is_symlink():
                tmp_output_path.chmod(output_path.stat().st_mode & 0o777)
            tmp_output_path.replace(output_path)

        logger.info(f"Output written to {output_path}")

    # =========================================================================
    # Run and Configuration Methods
    # =========================================================================

    def run(self):
        """Run the hard negative mining pipeline.

        Generates query and document embeddings, mines hard negatives using
        similarity scores with margin filtering, and writes the output file.
        """
        if self.dist_env.is_main:
            self._print_configuration()

        # Generate embeddings
        logger.info("Generating embeddings...")
        self.query_embeddings, self.document_embeddings = self._generate_embeddings()

        if self.dist_env.is_main:
            logger.info(f"Query embeddings: {self.query_embeddings.shape}")
            logger.info(f"Document embeddings: {self.document_embeddings.shape}")

        # Unload model after embeddings are generated to free GPU memory
        self._unload_model()

        # Synchronize all ranks after model cleanup (if distributed)
        self._synchronize_ranks()

        # Mine hard negatives (only on main process)
        if self.dist_env.is_main:
            logger.info("Mining hard negatives...")
            self.mined_neg_indices, self.mined_neg_scores, self.pos_scores = self._mine_hard_negatives(
                query_embeddings=self.query_embeddings,
                document_embeddings=self.document_embeddings,
                pos_doc_indices=self.pos_doc_indices,
                batch_size=self.mining_batch_size,
                num_negs=self.hard_negatives_to_mine,
                hard_neg_margin=self.hard_neg_margin,
                hard_neg_margin_type=self.hard_neg_margin_type,
            )

            # Log mining statistics
            total_mined = sum(len(negs) for negs in self.mined_neg_indices)
            avg_mined = total_mined / len(self.mined_neg_indices) if self.mined_neg_indices else 0

            logger.info(f"Mined {total_mined} hard negatives for {len(self.mined_neg_indices)} queries")
            logger.info(f"Average negatives per query: {avg_mined:.1f}")

            # Write output
            logger.info("Writing output...")
            self._write_output()

            # Print completion summary
            print("\n" + "=" * 60)
            print("Hard Negative Mining Complete")
            print("=" * 60)
            print(f"  Total queries:           {len(self.mined_neg_indices)}")
            print(f"  Total hard negatives:    {total_mined}")
            print(f"  Avg negatives per query: {avg_mined:.1f}")
            print(f"  Output file:             {self.train_file_output_path}")
            print("=" * 60)

    def _print_configuration(self):
        """Print mining configuration summary."""
        print("=" * 60)
        print("Hard Negative Mining - Configuration")
        print("=" * 60)
        print("\nMining configuration:")
        print(f"  train_qa_file_path:            {self.train_qa_file_path}")
        print(f"  train_file_output_path:        {self.train_file_output_path}")
        print(f"  cache_embeddings_dir:          {self.cache_embeddings_dir}")
        print(f"  hard_negatives_to_mine:        {self.hard_negatives_to_mine}")
        print(f"  hard_neg_margin:               {self.hard_neg_margin}")
        print(f"  hard_neg_margin_type:          {self.hard_neg_margin_type}")
        print(f"  mining_batch_size:             {self.mining_batch_size}")
        print(f"  query_embedding_batch_size:    {self.query_embedding_batch_size}")
        print(f"  document_embedding_batch_size: {self.document_embedding_batch_size}")
        print(f"  corpus_chunk_size:             {self.corpus_chunk_size}")
        print(f"  load_embeddings_from_cache:    {self.load_embeddings_from_cache}")
        print(f"  use_negatives_from_file:       {self.use_negatives_from_file}")
        print(f"  overwrite_output:              {self.overwrite_output}")
        print("\nEmbedding configuration:")
        print(f"  query_prefix:                  '{self.query_prefix}'")
        print(f"  passage_prefix:                '{self.passage_prefix}'")
        print(f"  query_max_length:              {self.query_max_length}")
        print(f"  passage_max_length:            {self.passage_max_length}")
        print("\nModel (loaded directly from checkpoint):")
        print(f"  model_name_or_path:     {self.model_name_or_path}")
        print(f"  tokenizer_name_or_path: {self.tokenizer_name_or_path}")
        # Use cached metadata if available, otherwise get from model
        pooling = self._get_model_pooling()
        l2_normalize = self._get_model_l2_normalize()
        print(f"  pooling:                {pooling}")
        print(f"  l2_normalize:           {l2_normalize}")
        print("\nData:")
        print(f"  corpus_path:        {self.corpus_path}")
        print(f"  num_questions:      {len(self.questions)}")
        print(f"  num_documents:      {len(self.doc_to_idx)}")
        total_positives = sum(len(pos) for pos in self.pos_doc_indices)
        total_supplied_negs = sum(len(neg) for neg in self.supplied_neg_doc_indices)
        print(f"  total_positives:    {total_positives}")
        print(f"  total_supplied_neg: {total_supplied_negs}")
        print("\nDistributed environment:")
        print(f"  rank:       {self.dist_env.rank}")
        print(f"  world_size: {self.dist_env.world_size}")
        print(f"  backend:    {self.dist_env.backend}")
        print("=" * 60)
