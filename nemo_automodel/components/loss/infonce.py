# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from nemo_automodel.components.loss.dist_utils import all_gather_no_grad, all_gather_with_grad


def _pad_hard_negatives_for_gather(
    negatives: list[torch.Tensor | None],
    hard_negatives_mask: torch.Tensor | None,
    queries: list[torch.Tensor],
    documents: list[torch.Tensor],
) -> tuple[list[torch.Tensor | None], torch.Tensor | None]:
    """Give hard negatives the same shape on every rank so they can be all-gathered.

    One all-reduce checks the embedding shapes, the min and max negative
    counts and whether any query has zero unmasked negatives. When every rank passes
    ``None`` (or ``K == 0``), returns ``None`` so pure in-batch scoring proceeds
    without hard negatives. When any rank provides hard negatives (``K >= 1``),
    every query on every rank must have at least one unmasked hard negative;
    otherwise every rank raises ``ValueError`` synchronously rather than hanging
    in the gather or masking an upstream FSDP2 skipped-forward mismatch. When
    valid, each rank pads its negatives to the global maximum count with ones
    and marks padded columns 0 in the returned mask so they score ``-inf``.

    Args:
        negatives: Tensors of shape [batch, negatives, hidden_i] that share the
            negatives axis and the mask. The first one decides this rank's local
            negatives count.
        hard_negatives_mask: Optional Tensor of shape [batch, negatives], nonzero
            for a real negative. None means every negative is real.
        queries: Tensors of shape [batch, hidden_i], one per entry of
            ``negatives``, used for batch size and device.
        documents: Positive embeddings matching the corresponding query shapes.
            Each pair must have the same shape on all ranks.

    Returns:
        Tuple of the negatives, each of shape [batch, max_negatives, hidden_i],
        and an int64 mask of shape [batch, max_negatives] with 1 for a real
        negative and 0 for padding. When no rank has negatives, returns Nones and None.

    Raises:
        ValueError: If embedding shapes disagree locally or across ranks, if
            negative tensors disagree with the local query shape or count,
            or if some ranks provide hard negatives while another
            rank passes ``None``/``K == 0`` or a query has zero unmasked negatives.
    """
    # all_gather allocates every output like the local input. Only K can
    # differ across ranks. Student and teacher widths are independent.
    batch = queries[0].shape[0] if queries[0].ndim == 2 else 0
    widths = [q.shape[1] if q.ndim == 2 else 0 for q in queries]
    local_invalid_embeddings = any(
        q.ndim != 2 or q.shape[0] != batch or d.shape != q.shape for q, d in zip(queries, documents, strict=True)
    )
    first = negatives[0]
    local_k = first.shape[1] if first is not None and first.ndim == 3 else 0
    # A missing teacher tensor would make one rank skip a gather. Check both
    # sides before padding, allowing different student and teacher widths.
    local_invalid_negatives = (first is not None and first.ndim != 3) or (
        local_k > 0
        and any(
            neg is None or neg.shape != (batch, local_k, width) for neg, width in zip(negatives, widths, strict=True)
        )
    )
    local_invalid_mask_shape = (
        1
        if (local_k > 0 and hard_negatives_mask is not None and tuple(hard_negatives_mask.shape) != (batch, local_k))
        else 0
    )
    local_empty_query = (
        1
        if (
            local_k > 0
            and not local_invalid_mask_shape
            and hard_negatives_mask is not None
            and bool((hard_negatives_mask.ne(0).sum(dim=1) == 0).any().item())
        )
        else 0
    )
    # MAX over (-size, size) gives both bounds without another collective.
    shape_bounds = [value for size in (batch, *widths) for value in (-size, size)]
    stats = torch.tensor(
        [
            -local_k,
            local_k,
            local_invalid_mask_shape,
            local_empty_query,
            local_invalid_negatives,
            local_invalid_embeddings,
            *shape_bounds,
        ],
        dtype=torch.long,
        device=queries[0].device,
    )
    dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    neg_min_k, global_k, bad_mask, empty_query, bad_negatives, bad_embeddings, *bounds = stats.tolist()
    if bad_embeddings or any(-neg_min != maximum for neg_min, maximum in zip(bounds[::2], bounds[1::2], strict=True)):
        raise ValueError(
            "cross_device_negatives requires matching [B, D] query and document embeddings on every rank "
            "with a common batch size and a consistent width per encoder"
        )
    min_k = -neg_min_k
    if bad_negatives:
        raise ValueError(
            "cross_device_negatives requires hard negatives of shape [B, K, D] on every rank "
            "with matching local B and K and each D matching its query embedding width"
        )
    if bad_mask:
        if local_invalid_mask_shape:
            got_shape = None if hard_negatives_mask is None else tuple(hard_negatives_mask.shape)
            detail = f"got {got_shape}, expected {(batch, local_k)}"
        else:
            detail = "another rank received a malformed hard_negatives_mask shape"
        raise ValueError(
            f"cross_device_negatives requires hard_negatives_mask to have shape [B, K] on every rank; {detail}"
        )
    if global_k == 0:
        return [None] * len(negatives), None
    if min_k == 0 or empty_query:
        raise ValueError(
            "cross_device_negatives requires at least one unmasked hard negative per query on every rank "
            f"when hard negatives are used; got local K={local_k}, min K={min_k}, max K={global_k}"
        )

    if hard_negatives_mask is None:
        hard_negatives_mask = torch.ones(batch, local_k, dtype=torch.long, device=queries[0].device)
    pad = global_k - local_k
    # Pad with ones, not zeros: F.normalize of an all-zero row gives NaN gradients in fp16.
    negatives = [None if n is None else F.pad(n, (0, 0, 0, pad), value=1.0) for n in negatives]
    return negatives, F.pad(hard_negatives_mask.ne(0).long(), (0, pad))


def infonce_loss(
    queries: torch.Tensor,
    documents: torch.Tensor,
    hard_negatives: torch.Tensor | None = None,
    hard_negatives_mask: torch.Tensor | None = None,
    temperature: float | torch.Tensor = 0.05,
    direction: str = "q2d",
    use_in_batch_negatives: bool = True,
    normalize: bool = True,
) -> torch.Tensor:
    """InfoNCE contrastive loss with optional hard negatives.

    Args:
        queries: Tensor of shape [batch, hidden] -- pooled query embeddings.
        documents: Tensor of shape [batch, hidden] -- pooled embeddings of the
            positive document for each query, row-aligned with ``queries``.
        hard_negatives: Optional Tensor of shape [batch, negatives, hidden] --
            mined negative *documents* for each query. Rows are per-query, so
            these are candidates for the ``"q2d"`` direction only.
        hard_negatives_mask: Optional Tensor of shape [batch, negatives] --
            1 for a real negative, 0 for padding in a ragged batch. Padded
            columns are scored as ``-inf`` and contribute nothing.
        temperature: Logit scale divisor; a 0-dim Tensor when it is learned.
        direction: ``"q2d"``, ``"d2q"``, or ``"symmetric"``.
        use_in_batch_negatives: Score every query against every document in the
            batch instead of only its own positive.
        normalize: L2-normalize the embeddings before scoring.

    Returns:
        Scalar Tensor: the mean cross-entropy over the batch.

    Raises:
        ValueError: If the embedding shapes disagree with the layouts above, if
            ``direction`` is unknown, or if the requested directions have no
            candidates to score against -- ``use_in_batch_negatives=False``
            needs ``hard_negatives`` *and* ``direction="q2d"``, because the
            document-to-query direction can only draw candidates from the batch.
    """
    if queries.dim() != 2 or documents.dim() != 2:
        raise ValueError(
            f"infonce_loss: queries and documents must be 2-D [B, D]; got queries={tuple(queries.shape)}, "
            f"documents={tuple(documents.shape)}"
        )
    if queries.shape != documents.shape:
        raise ValueError(
            f"infonce_loss: queries.shape={tuple(queries.shape)} must equal documents.shape={tuple(documents.shape)}"
        )

    batch, hidden = queries.shape
    device = queries.device

    if direction not in ("q2d", "d2q", "symmetric"):
        raise ValueError(f"infonce_loss: unknown direction {direction!r}")

    has_hard_negs = hard_negatives is not None
    if has_hard_negs:
        if hard_negatives.dim() != 3 or hard_negatives.shape[0] != batch or hard_negatives.shape[-1] != hidden:
            raise ValueError(
                f"infonce_loss: hard_negatives must be [B, K, D] with B={batch}, D={hidden}; "
                f"got {tuple(hard_negatives.shape)}"
            )
        if hard_negatives_mask is not None and hard_negatives_mask.shape != (batch, hard_negatives.shape[1]):
            raise ValueError(
                f"infonce_loss: hard_negatives_mask must be [B, K]; got {tuple(hard_negatives_mask.shape)}"
            )

    if not use_in_batch_negatives:
        if not has_hard_negs:
            raise ValueError("infonce_loss: no negatives provided")
        if direction != "q2d":
            raise ValueError(
                f"infonce_loss: direction={direction!r} scores each document against the other "
                "queries in the batch, and hard negatives are document-side candidates that "
                "cannot stand in for them. With use_in_batch_negatives=False that direction has "
                "no candidates at all and its cross-entropy is identically zero. Set "
                "use_in_batch_negatives=True or direction='q2d'."
            )

    if normalize:
        q = F.normalize(queries, dim=-1)
        d = F.normalize(documents, dim=-1)
        n = F.normalize(hard_negatives, dim=-1) if has_hard_negs else None
    else:
        q, d, n = queries, documents, hard_negatives

    def _one_direction(query: torch.Tensor, doc: torch.Tensor, neg: torch.Tensor | None) -> torch.Tensor:
        """Score one direction with the configured temperature.

        Args:
            query: Tensor of shape [batch, hidden].
            doc: Tensor of shape [batch, hidden], row-aligned positives.
            neg: Optional Tensor of shape [batch, negatives, hidden].

        Returns:
            Scalar Tensor: mean cross-entropy over the batch.
        """
        if use_in_batch_negatives:
            logits = query @ doc.T
            target = torch.arange(batch, device=device)
        else:
            pos = (query * doc).sum(dim=-1, keepdim=True)
            logits = pos
            target = torch.zeros(batch, device=device, dtype=torch.long)

        # Scale before inserting -inf padding to keep learnable temperature gradients finite.
        logits = logits / temperature
        if neg is not None:
            sim_qn = torch.einsum("bd,bkd->bk", query, neg) / temperature
            if hard_negatives_mask is not None:
                pad = hard_negatives_mask.to(sim_qn.dtype) == 0
                sim_qn = sim_qn.masked_fill(pad, float("-inf"))
            logits = torch.cat([logits, sim_qn], dim=-1)

        return F.cross_entropy(logits, target)

    if direction == "q2d":
        return _one_direction(q, d, n)
    if direction == "d2q":
        return _one_direction(d, q, None)
    return 0.5 * (_one_direction(q, d, n) + _one_direction(d, q, None))


def infonce_distill_loss(
    student_queries: torch.Tensor,
    student_documents: torch.Tensor,
    teacher_queries: torch.Tensor,
    teacher_documents: torch.Tensor,
    student_hard_negatives: torch.Tensor | None = None,
    teacher_hard_negatives: torch.Tensor | None = None,
    hard_negatives_mask: torch.Tensor | None = None,
    temperature: float | torch.Tensor = 0.05,
    direction: str = "q2d",
    use_in_batch_negatives: bool = True,
    normalize: bool = True,
    divergence: str = "kl",
) -> torch.Tensor:
    """Soft listwise distillation on InfoNCE candidate sets.

    Builds the same candidate sets as :func:`infonce_loss` for the student and
    the (detached) teacher, then matches the student's distribution over those
    candidates to the teacher's.

    Args:
        student_queries: Tensor of shape [batch, student_hidden].
        student_documents: Tensor of shape [batch, student_hidden], row-aligned
            with ``student_queries``.
        teacher_queries: Tensor of shape [batch, teacher_hidden]. Detached.
        teacher_documents: Tensor of shape [batch, teacher_hidden], row-aligned
            with ``teacher_queries``. Detached.
        student_hard_negatives: Optional Tensor of shape
            [batch, negatives, student_hidden] -- mined negative *documents*,
            per query, so they are candidates for ``"q2d"`` only.
        teacher_hard_negatives: Optional Tensor of shape
            [batch, negatives, teacher_hidden], aligned with
            ``student_hard_negatives``. Required when it is given. Detached.
        hard_negatives_mask: Optional Tensor of shape [batch, negatives] -- 1
            for a real negative, 0 for padding. Padded columns are scored as
            ``-inf`` and masked out of the divergence.
        temperature: Logit scale divisor; a 0-dim Tensor when it is learned.
        direction: ``"q2d"``, ``"d2q"``, or ``"symmetric"``.
        use_in_batch_negatives: Score every query against every document in the
            batch instead of only its own positive.
        normalize: L2-normalize the embeddings before scoring.
        divergence: ``"kl"``, ``"ce"``, or ``"mse"``.

    Returns:
        Scalar Tensor: the mean divergence over the batch.

    Raises:
        ValueError: If the embedding shapes disagree with the layouts above, if
            ``direction`` or ``divergence`` is unknown, or if the requested
            directions have no candidates to score against --
            ``use_in_batch_negatives=False`` needs hard negatives *and*
            ``direction="q2d"``, because the document-to-query direction can
            only draw candidates from the batch.
    """
    if student_queries.dim() != 2 or student_documents.dim() != 2:
        raise ValueError(
            f"infonce_distill_loss: student embeddings must be 2-D [B, D_s]; got queries={tuple(student_queries.shape)}, "
            f"documents={tuple(student_documents.shape)}"
        )
    if teacher_queries.dim() != 2 or teacher_documents.dim() != 2:
        raise ValueError(
            f"infonce_distill_loss: teacher embeddings must be 2-D [B, D_t]; got queries={tuple(teacher_queries.shape)}, "
            f"documents={tuple(teacher_documents.shape)}"
        )
    if student_queries.shape != student_documents.shape:
        raise ValueError("infonce_distill_loss: student query/doc shapes must match")
    if teacher_queries.shape != teacher_documents.shape:
        raise ValueError("infonce_distill_loss: teacher query/doc shapes must match")
    if student_queries.shape[0] != teacher_queries.shape[0]:
        raise ValueError("infonce_distill_loss: student/teacher batch sizes must match")

    if direction not in ("q2d", "d2q", "symmetric"):
        raise ValueError(f"infonce_distill_loss: unknown direction {direction!r}")
    if divergence not in ("kl", "ce", "mse"):
        raise ValueError(f"infonce_distill_loss: unknown divergence {divergence!r}")

    batch = student_queries.shape[0]

    has_hard_negs = student_hard_negatives is not None
    if has_hard_negs:
        if teacher_hard_negatives is None:
            raise ValueError("infonce_distill_loss: teacher_hard_negatives required when student_hard_negatives is set")
        if student_hard_negatives.dim() != 3 or student_hard_negatives.shape[0] != batch:
            raise ValueError("infonce_distill_loss: student_hard_negatives must be [B, K, D_s]")
        if (
            teacher_hard_negatives.dim() != 3
            or teacher_hard_negatives.shape[0] != batch
            or teacher_hard_negatives.shape[1] != student_hard_negatives.shape[1]
        ):
            raise ValueError("infonce_distill_loss: teacher_hard_negatives must be [B, K, D_t] with matching B,K")
        if hard_negatives_mask is not None and hard_negatives_mask.shape != (batch, student_hard_negatives.shape[1]):
            raise ValueError("infonce_distill_loss: hard_negatives_mask must be [B, K]")

    if not use_in_batch_negatives:
        if not has_hard_negs:
            raise ValueError("infonce_distill_loss: no negatives available")
        if direction != "q2d":
            raise ValueError(
                f"infonce_distill_loss: direction={direction!r} scores each document against the "
                "other queries in the batch, and hard negatives are document-side candidates that "
                "cannot stand in for them. With use_in_batch_negatives=False that direction leaves "
                "a single candidate, so student and teacher distributions are both degenerate and "
                "the divergence is identically zero. Set use_in_batch_negatives=True or "
                "direction='q2d'."
            )

    s_q = student_queries.float()
    s_d = student_documents.float()
    t_q = teacher_queries.float().detach()
    t_d = teacher_documents.float().detach()
    s_n = student_hard_negatives.float() if has_hard_negs else None
    t_n = teacher_hard_negatives.float().detach() if has_hard_negs else None

    if normalize:
        s_q = F.normalize(s_q, dim=-1)
        s_d = F.normalize(s_d, dim=-1)
        t_q = F.normalize(t_q, dim=-1)
        t_d = F.normalize(t_d, dim=-1)
        if has_hard_negs:
            s_n = F.normalize(s_n, dim=-1)
            t_n = F.normalize(t_n, dim=-1)

    def _build_logits(
        query: torch.Tensor, doc: torch.Tensor, neg: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build scaled logits and the mask of real candidates.

        Args:
            query: Tensor of shape [batch, hidden], for student or teacher.
            doc: Tensor of shape [batch, hidden], row-aligned positives.
            neg: Optional Tensor of shape [batch, negatives, hidden].

        Returns:
            Tuple of logits and boolean validity mask, each of shape [batch,
            candidates], with batch-wide or single-positive columns followed
            by any hard-negative columns.
        """
        if use_in_batch_negatives:
            logits = query @ doc.T
        else:
            logits = (query * doc).sum(dim=-1, keepdim=True)
        # The student temperature can be learned; never divide masked -inf by it.
        logits = logits / temperature
        # In-batch / positive columns are always real candidates.
        valid = torch.ones_like(logits, dtype=torch.bool)
        if neg is not None:
            sim_qn = torch.einsum("bd,bkd->bk", query, neg) / temperature
            neg_valid = torch.ones_like(sim_qn, dtype=torch.bool)
            if hard_negatives_mask is not None:
                pad = hard_negatives_mask.to(sim_qn.dtype) == 0
                sim_qn = sim_qn.masked_fill(pad, float("-inf"))
                neg_valid = ~pad
            logits = torch.cat([logits, sim_qn], dim=-1)
            valid = torch.cat([valid, neg_valid], dim=-1)
        return logits, valid

    def _one_direction(
        s_query: torch.Tensor,
        s_doc: torch.Tensor,
        s_neg: torch.Tensor | None,
        t_query: torch.Tensor,
        t_doc: torch.Tensor,
        t_neg: torch.Tensor | None,
    ) -> torch.Tensor:
        """Match student and detached teacher distributions for one direction.

        Args:
            s_query: Tensor of shape [batch, student_hidden].
            s_doc: Tensor of shape [batch, student_hidden].
            s_neg: Optional Tensor of shape [batch, negatives, student_hidden].
            t_query: Tensor of shape [batch, teacher_hidden].
            t_doc: Tensor of shape [batch, teacher_hidden].
            t_neg: Optional Tensor of shape [batch, negatives, teacher_hidden].

        Returns:
            Scalar Tensor: mean divergence over the batch.
        """
        s_logits, valid = _build_logits(s_query, s_doc, s_neg)
        with torch.no_grad():
            t_logits, _ = _build_logits(t_query, t_doc, t_neg)

        if divergence == "mse":
            p_s = F.softmax(s_logits, dim=-1)
            p_t = F.softmax(t_logits, dim=-1)
            return F.mse_loss(p_s, p_t, reduction="sum") / s_logits.shape[0]

        log_p_s = F.log_softmax(s_logits, dim=-1)
        with torch.no_grad():
            log_p_t = F.log_softmax(t_logits, dim=-1)
            p_t = log_p_t.exp()

        if divergence == "kl":
            # Manual KL (batchmean) so padded columns can be masked before the
            # reduction. F.kl_div sums internally and computes log(target) on the
            # exact-zero teacher probs at padded positions, so it cannot avoid the
            # 0 * -inf -> NaN that ragged hard-negative batches produce.
            term = p_t * (log_p_t - log_p_s)
        else:  # ce
            term = -(p_t * log_p_s)
        # Padded candidates carry zero teacher probability and must contribute
        # nothing; masking the per-element term drops the 0 * -inf NaN while the
        # detached teacher keeps the gradient into log_p_s finite.
        term = torch.where(valid, term, term.new_zeros(()))
        return term.sum(dim=-1).mean()

    if direction == "q2d":
        return _one_direction(s_q, s_d, s_n, t_q, t_d, t_n)
    if direction == "d2q":
        return _one_direction(s_d, s_q, None, t_d, t_q, None)
    return 0.5 * (_one_direction(s_q, s_d, s_n, t_q, t_d, t_n) + _one_direction(s_d, s_q, None, t_d, t_q, None))


class InfoNCELoss(nn.Module):
    """InfoNCE loss module with optional learnable temperature."""

    def __init__(
        self,
        temperature: float = 0.05,
        learnable_temperature: bool = False,
        direction: str = "q2d",
        use_in_batch_negatives: bool = True,
        normalize: bool = True,
        cross_device_negatives: bool = True,
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.direction = direction
        self.use_in_batch_negatives = use_in_batch_negatives
        self.normalize = normalize
        self.cross_device_negatives = cross_device_negatives
        self.learnable_temperature = learnable_temperature

        if learnable_temperature:
            self.log_inv_tau = nn.Parameter(torch.tensor(math.log(1.0 / temperature), dtype=torch.float32))
            self.register_buffer("tau", torch.tensor(temperature, dtype=torch.float32), persistent=False)
        else:
            self.register_buffer("tau", torch.tensor(temperature, dtype=torch.float32), persistent=True)
            self.log_inv_tau = None

    def current_temperature(self) -> torch.Tensor:
        if self.learnable_temperature and self.log_inv_tau is not None:
            return torch.exp(-self.log_inv_tau)
        return self.tau

    def forward(
        self,
        queries: torch.Tensor,
        documents: torch.Tensor,
        hard_negatives: torch.Tensor | None = None,
        hard_negatives_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            self.cross_device_negatives
            and self.use_in_batch_negatives
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            [hard_negatives], hard_negatives_mask = _pad_hard_negatives_for_gather(
                [hard_negatives], hard_negatives_mask, [queries], [documents]
            )
            queries = all_gather_with_grad(queries)
            documents = all_gather_with_grad(documents)
            if hard_negatives is not None:
                hard_negatives = all_gather_with_grad(hard_negatives)
            if hard_negatives_mask is not None:
                hard_negatives_mask = all_gather_no_grad(hard_negatives_mask)

        return infonce_loss(
            queries,
            documents,
            hard_negatives=hard_negatives,
            hard_negatives_mask=hard_negatives_mask,
            temperature=self.current_temperature(),
            direction=self.direction,
            use_in_batch_negatives=self.use_in_batch_negatives,
            normalize=self.normalize,
        )


class InfoNCEDistillLoss(nn.Module):
    """InfoNCE soft listwise distillation loss module."""

    def __init__(
        self,
        temperature: float = 0.05,
        direction: str = "q2d",
        use_in_batch_negatives: bool = True,
        normalize: bool = True,
        divergence: str = "kl",
        cross_device_negatives: bool = True,
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.temperature = temperature
        self.direction = direction
        self.use_in_batch_negatives = use_in_batch_negatives
        self.normalize = normalize
        self.divergence = divergence
        self.cross_device_negatives = cross_device_negatives

    def forward(
        self,
        student_queries: torch.Tensor,
        student_documents: torch.Tensor,
        teacher_queries: torch.Tensor,
        teacher_documents: torch.Tensor,
        student_hard_negatives: torch.Tensor | None = None,
        teacher_hard_negatives: torch.Tensor | None = None,
        hard_negatives_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            self.cross_device_negatives
            and self.use_in_batch_negatives
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            (student_hard_negatives, teacher_hard_negatives), hard_negatives_mask = _pad_hard_negatives_for_gather(
                [student_hard_negatives, teacher_hard_negatives],
                hard_negatives_mask,
                [student_queries, teacher_queries],
                [student_documents, teacher_documents],
            )
            student_queries = all_gather_with_grad(student_queries)
            student_documents = all_gather_with_grad(student_documents)
            teacher_queries = all_gather_no_grad(teacher_queries)
            teacher_documents = all_gather_no_grad(teacher_documents)
            if student_hard_negatives is not None:
                student_hard_negatives = all_gather_with_grad(student_hard_negatives)
            if teacher_hard_negatives is not None:
                teacher_hard_negatives = all_gather_no_grad(teacher_hard_negatives)
            if hard_negatives_mask is not None:
                hard_negatives_mask = all_gather_no_grad(hard_negatives_mask)

        return infonce_distill_loss(
            student_queries,
            student_documents,
            teacher_queries,
            teacher_documents,
            student_hard_negatives=student_hard_negatives,
            teacher_hard_negatives=teacher_hard_negatives,
            hard_negatives_mask=hard_negatives_mask,
            temperature=self.temperature,
            direction=self.direction,
            use_in_batch_negatives=self.use_in_batch_negatives,
            normalize=self.normalize,
            divergence=self.divergence,
        )
