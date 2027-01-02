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

"""Construct pipelines exclusively through Zephon's public API."""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol, TypedDict, TypeVar

import torch.distributed as dist

from nemo_automodel.components.datasets.zephon.llm import (
    prepare_text_document_without_packing,
    validate_insertion_token_ids,
)
from nemo_automodel.shared.import_utils import safe_import

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase
    from zephon import Pipeline

    from nemo_automodel.components.datasets.zephon.config import (
        ZephonInstructionDatasetConfig,
        ZephonLanguageDatasetConfig,
        ZephonOptions,
        ZephonPretokenizedTextDatasetConfig,
        ZephonTextDatasetConfig,
    )
    from nemo_automodel.components.datasets.zephon.llm import TokenIds

logger = logging.getLogger(__name__)


class _SourceOverrides(TypedDict, total=False):
    stop_after_passes: int


class _PrefetchOverrides(TypedDict, total=False):
    buffer_size: int
    parallelism: int


def create_source_pipeline(
    options: ZephonOptions,
    *,
    seed: int,
    dp_rank: int,
    dp_world_size: int,
    measure: Callable[[Any], int] | None = None,
) -> Pipeline:
    """Create the shared source/runtime backbone before objective-specific stages.

    ``measure`` is an adapter-owned token counter for pretokenized or multimodal
    documents. Raw text and SFT use Zephon's built-in tokenizer counting.
    """
    available, zephon = safe_import("zephon")
    if not available:
        raise ImportError("Zephon is a core dependency; install AutoModel with uv sync")
    _, io = safe_import("zephon.io")
    _, work = safe_import("zephon.work")
    if not 0 <= dp_rank < dp_world_size:
        raise ValueError("Invalid Zephon data-parallel rank/world size")
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    canonical = options.checkpoint.canonical_replicas
    if canonical is not None and canonical % dp_world_size:
        raise ValueError("canonical_replicas must be a positive multiple of the DP world size")
    if world_size > 1 and not options.checkpoint.run_id:
        raise ValueError("Distributed Zephon checkpointing requires an explicit run_id")
    datasets = [io.Dataset.from_path(name=source.name, path=source.path, fmt=source.fmt) for source in options.sources]
    estimation = options.source.token_estimation
    if estimation == "auto":
        # This is the integration's text mixing policy, not Zephon's default.
        estimation = len(options.sources) > 1
    if isinstance(estimation, dict):
        token_estimation = work.TokenEstimation(measure=measure, **estimation)
    elif estimation:
        token_estimation = work.TokenEstimation(measure=measure)
    else:
        token_estimation = None
    overrides: _SourceOverrides = {}
    if options.source.stop_after_passes is not None:
        overrides["stop_after_passes"] = options.source.stop_after_passes
    logger.info(
        "Zephon token estimation: configured=%s, enabled=%s",
        options.source.token_estimation,
        token_estimation is not None,
    )
    # Omit an unset pass limit so Zephon owns its default and resume semantics.
    source = work.StaticMixtureWorkSource(
        datasets=datasets,
        mixture=work.MixtureSpec({source.name: source.weight for source in options.sources}),
        chunk_size=options.source.chunk_size,
        token_estimation=token_estimation,
        seed=seed,
        shuffle_shards=options.source.shuffle_shards,
        shuffle_within_shard=options.source.shuffle_within_shard,
        shuffle_block_size=options.source.shuffle_block_size,
        exhausted_policy=options.source.exhausted_policy,
        reshuffle_on_repeat=options.source.reshuffle_on_repeat,
        max_repeats=options.source.max_repeats,
        **overrides,
    )
    pipeline = zephon.Pipeline(source)
    prefetch = options.source.prefetch
    if prefetch is not None:
        # Presence inserts cache warmup before Fetch; unset fields leave the
        # operator's defaults to Zephon, independently of runtime queue sizing.
        prefetch_overrides: _PrefetchOverrides = {}
        if prefetch.buffer_size is not None:
            prefetch_overrides["buffer_size"] = prefetch.buffer_size
        if prefetch.parallelism is not None:
            prefetch_overrides["parallelism"] = prefetch.parallelism
        pipeline.prefetch(**prefetch_overrides)
    if options.workers.fetch_parallelism is not None:
        pipeline.fetch_parallelism(options.workers.fetch_parallelism)
    return pipeline


def finalize_pipeline(
    pipeline: Pipeline,
    options: ZephonOptions,
    *,
    batch_size: int,
    seed: int,
    dp_rank: int,
    dp_world_size: int,
) -> None:
    """Batch complete documents and configure/validate the shared runtime.

    Call after objective-specific encoding and packing.
    The pipeline is mutated in place; no iteration or checkpoint is performed.
    The pipeline ends at batch grouping. The loader calls to_training and applies
    model-input adaptations after receiving each original SampleBatch.
    """
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    canonical = (
        options.checkpoint.canonical_replicas if options.checkpoint.canonical_replicas is not None else dp_world_size
    )
    if options.packing.shuffle_after_pack:
        pipeline.shuffle(
            seed=seed,
            buffer_size=options.packing.shuffle_buffer_size,
            parallelism=options.workers.shuffle_parallelism,
        )
    pipeline.batch(batch_size, drop_last=True).options(
        runner=options.runtime.runner,
        deterministic=True,
        dp_degree=dp_world_size,
        dp_group_id=dp_rank,
        canonical_replicas=canonical,
        mtp_mode=options.runtime.mtp_mode,
        # Forward None unchanged: Zephon owns automatic sizing. Explicit zero
        # disables optional prefetch buffers and must not be replaced by a default.
        prefetch_batches=options.runtime.prefetch_batches,
        default_stage_prefetch=options.runtime.default_stage_prefetch,
        op_queue_capacity=options.runtime.op_queue_capacity,
        mtp_buffer=options.runtime.mtp_buffer,
        mtp_prefetch=options.runtime.mtp_prefetch,
    )
    if options.cache.cache_dir is not None or options.cache.parquet_rg_cache is not None:
        pipeline.options(io_options=options.cache.build())
    if dist.is_initialized():
        pipeline.options(world_size=world_size, global_rank=dist.get_rank())
    if options.checkpoint.aggregate_dir is not None:
        pipeline.options(aggregate_dir=options.checkpoint.aggregate_dir)
    aggregate_store = options.checkpoint.aggregate_store
    if aggregate_store is None and options.checkpoint.aggregate_dir is None and dist.is_initialized():
        aggregate_store = "torch://"
    if aggregate_store is not None:
        pipeline.options(aggregate_store=aggregate_store)
    if options.checkpoint.run_id is not None:
        pipeline.options(run_id=options.checkpoint.run_id)
    pipeline.preflight_tokenizers(strict=True)
    report = pipeline.validate(strict=True)
    for warning in report.warnings:
        logger.warning("Zephon pipeline validation: %s", warning)


_TextConfig = TypeVar("_TextConfig", bound="ZephonLanguageDatasetConfig")
_PrepareConfig = TypeVar("_PrepareConfig", bound="ZephonLanguageDatasetConfig", contravariant=True)


class TextPreparation(Protocol[_PrepareConfig]):
    """Construct a source pipeline with the dataset's text preparation stages."""

    def __call__(
        self,
        config: _PrepareConfig,
        /,
        *,
        tokenizer: PreTrainedTokenizerBase,
        ids: TokenIds,
        seed: int,
        dp_rank: int,
        dp_world_size: int,
    ) -> Pipeline: ...


def create_text_pipeline(
    config: _TextConfig,
    *,
    prepare: TextPreparation[_TextConfig],
    batch_size: int,
    tokenizer: PreTrainedTokenizerBase,
    ids: TokenIds,
    seed: int,
    dp_rank: int,
    dp_world_size: int,
) -> Pipeline:
    """Materialize text mixtures with token estimation, optional packing and batching."""
    options = config.zephon
    sequence_length = options.packing.seq_len
    if sequence_length is None:
        raise ValueError("Resolve Zephon seq_len from the model before building the text pipeline")
    max_documents = options.packing.max_num_documents
    if max_documents is not None and options.packing.max_num_documents_scope == "batch":
        max_documents //= batch_size
        if not max_documents:
            raise ValueError("max_num_documents must be at least local_batch_size when scoped to the batch")
    pipeline = prepare(config, tokenizer=tokenizer, ids=ids, seed=seed, dp_rank=dp_rank, dp_world_size=dp_world_size)
    if options.packing.pack_algorithm is not None:
        pipeline.pack_flat(
            max_length=sequence_length + 1,
            algorithm=options.packing.pack_algorithm,
            num_bins=options.packing.pack_num_bins,
            max_sequences_per_bin=max_documents,
            pad_token_id=ids.pad,
            drop_oversized=options.packing.drop_oversized,
            emit_positions=True,
            parallelism=options.workers.pack_parallelism,
        )
    else:
        pipeline.map_transform(
            partial(prepare_text_document_without_packing, max_length=sequence_length + 1),
            parallelism=options.workers.map_parallelism,
        )
    finalize_pipeline(pipeline, options, seed=seed, batch_size=batch_size, dp_rank=dp_rank, dp_world_size=dp_world_size)
    logger.info(
        "Zephon stages: %s -> packing=%s (seq_len=%s) -> batch(%s); token_estimation=%s; sources=%s",
        type(config).__name__,
        options.packing.pack_algorithm,
        sequence_length,
        batch_size,
        options.source.token_estimation,
        [(source.name, source.weight) for source in options.sources],
    )
    return pipeline


def prepare_raw_text(
    config: ZephonTextDatasetConfig,
    /,
    *,
    tokenizer: PreTrainedTokenizerBase,
    ids: TokenIds,
    seed: int,
    dp_rank: int,
    dp_world_size: int,
) -> Pipeline:
    """Build raw-text encoding on the shared source pipeline."""

    options = config.zephon
    validate_insertion_token_ids(tokenizer, bos_token_id=config.bos_token_id, eos_token_id=config.eos_token_id)
    bos_token_id = config.bos_token_id if config.bos_token_id is not None else ids.bos
    eos_token_id = config.eos_token_id if config.eos_token_id is not None else ids.eos
    wrapping = options.packing.pack_algorithm in ("wrap", "best_fit_wrap")
    pipeline = create_source_pipeline(options, seed=seed, dp_rank=dp_rank, dp_world_size=dp_world_size)
    return pipeline.tokenize(
        tokenizer=tokenizer,
        field=config.text_field,
        # Keep token buffers dense through packing and worker transport.
        return_tensors="np",
        add_attention_mask=False,
        max_length=options.packing.seq_len + 1 if wrapping and options.packing.seq_len is not None else None,
        split_long_samples=wrapping,
        special_tokens=config.tokenize_special_tokens,
        bos_token_id=bos_token_id if config.tokenize_special_tokens in ("bos", "bos_eos") else None,
        eos_token_id=eos_token_id if config.tokenize_special_tokens in ("eos", "bos_eos") else None,
        parallelism=options.workers.tokenize_parallelism,
    )


def prepare_instructions(
    config: ZephonInstructionDatasetConfig,
    /,
    *,
    tokenizer: PreTrainedTokenizerBase,
    ids: TokenIds,
    seed: int,
    dp_rank: int,
    dp_world_size: int,
) -> Pipeline:
    """Build normalization and chat encoding with the raw-text token IDs.

    Numeric IDs are supplied only for explicit conversation-level
    insertion. A template or tokenizer-default policy retains its own
    token choices instead of receiving an unused ID override.
    """
    from nemo_automodel.components.datasets.llm.formatting_utils import resolve_chat_template_string
    from nemo_automodel.components.datasets.zephon.llm import missing_eos_token, normalize_instruction_chat

    options = config.zephon
    if config.use_hf_chat_template and not tokenizer.chat_template:
        raise ValueError("use_hf_chat_template requires a tokenizer chat template")
    template = None
    if (
        config.use_hf_chat_template
        and isinstance(tokenizer.chat_template, dict)
        and "default" not in tokenizer.chat_template
    ):
        # Native AutoModel permits a named-only template; select its fallback explicitly.
        template = resolve_chat_template_string(tokenizer.chat_template)
    policy = config.special_tokens or ("none" if config.use_hf_chat_template else "tokenizer_default")
    validate_insertion_token_ids(tokenizer, bos_token_id=config.bos_token_id, eos_token_id=config.eos_token_id)
    bos_token_id = config.bos_token_id if config.bos_token_id is not None else ids.bos
    eos_token_id = config.eos_token_id if config.eos_token_id is not None else ids.eos
    pipeline = create_source_pipeline(options, seed=seed, dp_rank=dp_rank, dp_world_size=dp_world_size)
    if config.column_mapping is not None:
        native_default = config.special_tokens is None and not config.use_hf_chat_template
        pipeline.map_transform(
            partial(
                normalize_instruction_chat,
                column_mapping=config.column_mapping,
                use_hf_chat_template=config.use_hf_chat_template,
                eos_token=missing_eos_token(tokenizer) if native_default else None,
            ),
            parallelism=options.workers.map_parallelism,
        )
    # tokenize_chat already emits NumPy token IDs and loss masks.
    return pipeline.tokenize_chat(
        tokenizer=tokenizer,
        field=config.messages_field or "messages",
        max_length=config.max_length,
        chat_template=template,
        apply_chat_template=config.use_hf_chat_template,
        special_tokens=policy,
        bos_token_id=bos_token_id if policy in ("bos", "bos_eos") else None,
        eos_token_id=eos_token_id if policy in ("eos", "bos_eos") else None,
        supervise_assistant_header=config.use_hf_chat_template and config.answer_only_loss_mask,
        loss_scope="all_assistant" if config.answer_only_loss_mask else "all_tokens",
        parallelism=options.workers.tokenize_parallelism,
    )


def prepare_pretokenized_text(
    config: ZephonPretokenizedTextDatasetConfig,
    /,
    *,
    tokenizer: PreTrainedTokenizerBase,
    ids: TokenIds,
    seed: int,
    dp_rank: int,
    dp_world_size: int,
) -> Pipeline:
    """Validate pretokenized fields and calibrate from their original token counts."""
    import numpy as np

    from nemo_automodel.components.datasets.zephon.llm import (
        measure_pretokenized_document,
        normalize_pretokenized_document,
    )

    options = config.zephon
    del ids
    valid_ids = np.asarray(sorted(set(tokenizer.get_vocab().values())), dtype=np.int64)
    pipeline = create_source_pipeline(
        options,
        seed=seed,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
        measure=partial(measure_pretokenized_document, tokens_field=config.tokens_field),
    )
    return pipeline.map_transform(
        partial(
            normalize_pretokenized_document,
            config=config,
            valid_token_ids=valid_ids,
            preserve_positions=options.packing.pack_algorithm is None,
        ),
        parallelism=options.workers.map_parallelism,
    )
