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

"""Router balancing losses and the per-step router statistics a gate records.

Notation used throughout: ``T`` tokens of one microbatch on this rank, ``E`` routed
experts, ``K`` experts selected per token, ``S`` sequences (batch rows) of the
microbatch. Every sequence holds ``T / S`` contiguous tokens on this rank; with
context parallelism each rank holds a shard of every sequence, so per-sequence sums
are reduced over the context-parallel mesh before they are used.

Losses (each multiplied by its ``MoEConfig`` coefficient when attached):

- sequence aux loss: ``mean_s E * sum_e f_se * P_se`` with ``f_se`` the share of
  sequence ``s``'s top-k slots taken by expert ``e`` under unbiased top-k selection
  and ``P_se`` the mean routing probability of ``e`` over the sequence's tokens.
- global aux loss: ``E * sum_e f_e * P_e`` with ``f_e`` the expert's share of the
  unbiased top-k slots of all data- and context-parallel ranks, accumulated over the
  optimizer step's microbatches so far, and ``P_e`` the mean routing probability over
  this rank's tokens (reduced over context parallelism). The token-weighted mean of
  the per-rank values is the loss of the global batch.
- z-loss: mean over valid tokens of ``logsumexp(logits) ** 2``.

A balanced router scores 1.0 on both aux losses. Routing probabilities are the
router's scores normalized to sum to one per token (softmax, or sigmoid and
sqrt-softplus scores divided by their sum), so the losses do not depend on
``norm_topk_prob``, the score-correction bias or group-limited selection.

A gate keeps the statistics of one optimizer step in an immutable
:class:`RouterStepState`; each training forward replaces it with an updated copy.
Activation-checkpoint recomputation therefore runs exactly the operations of the
original forward (selective checkpointing requires that) and the checkpoint context
installed by the MoE parallelizer discards the recomputation's copy.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Partial

ROUTER_LOSS_NAMES: tuple[str, ...] = ("aux_loss", "seq_aux_loss", "global_aux_loss", "z_loss")

# Per-sequence statistics; their sums over valid sequences are accumulated.
SEQUENCE_STATISTICS: tuple[str, ...] = (
    "seq_loss",
    "assignment_imbalance",
    "score_imbalance",
    "imbalance_coupling",
    "imbalance_alignment",
    "actual_imbalance",
    "aux_actual_tv",
    "topk_overlap",
    "aux_max_over_mean",
    "actual_max_over_mean",
    "actual_inactive_fraction",
    "topk_boundary_relative_margin",
)
# Channels of RouterDiagnostics.sums. "sequences" counts the valid sequences of every rank of
# the context-parallel group (each holds the same per-sequence statistics), "tokens" the valid
# tokens of this rank only.
DIAGNOSTIC_SUM_CHANNELS: tuple[str, ...] = (
    "sequences",
    *SEQUENCE_STATISTICS,
    "tokens",
    "decision_entropy",
    "logits_square",
)
DIAGNOSTIC_MAX_CHANNELS: tuple[str, ...] = ("seq_loss", "actual_imbalance", "logits")
DIAGNOSTIC_MIN_CHANNELS: tuple[str, ...] = ("topk_overlap",)
# Rows of RouterDiagnostics.expert_totals.
EXPERT_TOTAL_ROWS: tuple[str, ...] = ("score", "aux_count", "actual_count")


@dataclass(frozen=True, kw_only=True)
class RoutingTraceRequest:
    """What a gate captures of each microbatch for a routing trace.

    Attributes:
        max_tokens: Number of leading tokens of the microbatch to capture.
        save_logits: Capture the router logits of those tokens.
        save_hidden_states: Capture the router inputs of those tokens.
    """

    max_tokens: int
    save_logits: bool = False
    save_hidden_states: bool = False


@dataclass(frozen=True, kw_only=True)
class RouterRecording:
    """What a gate records during one optimizer step.

    Attributes:
        loads: Accumulate the routed expert loads and the values of the enabled router losses.
        diagnostics: Accumulate the router diagnostic statistics.
        microbatch_loads: Keep the expert load of every microbatch.
        trace: Capture routing decisions for a trace, or ``None``.
        logits_sample_stride: Stride of the router-logit sample of the diagnostics.
    """

    loads: bool = False
    diagnostics: bool = False
    microbatch_loads: bool = False
    trace: RoutingTraceRequest | None = None
    logits_sample_stride: int = 100

    @property
    def records_anything(self) -> bool:
        """Whether the recording asks the gate for any statistic."""
        return self.loads or self.diagnostics or self.microbatch_loads or self.trace is not None


@dataclass(frozen=True, kw_only=True)
class RoutingCapture:
    """Routing decisions of the leading tokens of one microbatch, on the CPU.

    Attributes:
        num_tokens: Number of tokens of the microbatch on this rank (``T``).
        token_mask: Bool tensor [n] marking the captured tokens that are not padding.
        indices: Int64 tensor [n, K] of the selected experts.
        logits: Float32 tensor [n, E] of router logits, or ``None``.
        hidden_states: Float32 tensor [n, hidden] of router inputs, or ``None``.
    """

    num_tokens: int
    token_mask: torch.Tensor
    indices: torch.Tensor
    logits: torch.Tensor | None
    hidden_states: torch.Tensor | None


@dataclass(frozen=True, kw_only=True)
class RouterDiagnostics:
    """Diagnostic accumulators of one gate, local to this rank.

    Attributes:
        sums: Float32 tensor [len(DIAGNOSTIC_SUM_CHANNELS)] of sums over microbatches.
        maxima: Float32 tensor [len(DIAGNOSTIC_MAX_CHANNELS)] of maxima (``-inf`` when empty).
        minima: Float32 tensor [len(DIAGNOSTIC_MIN_CHANNELS)] of minima (``inf`` when empty).
        expert_totals: Float32 tensor [len(EXPERT_TOTAL_ROWS), E] summing, over this rank's
            valid tokens, the routing probability, the unbiased top-k indicator and the
            routed (actual) indicator of every expert.
        logits_samples: Float32 tensors of sampled router logits, NaN for padding tokens.
    """

    sums: torch.Tensor
    maxima: torch.Tensor
    minima: torch.Tensor
    expert_totals: torch.Tensor
    logits_samples: tuple[torch.Tensor, ...]

    def merge(self, other: RouterDiagnostics) -> RouterDiagnostics:
        """Return the accumulators of both, without modifying either."""
        return RouterDiagnostics(
            sums=self.sums + other.sums,
            maxima=torch.maximum(self.maxima, other.maxima),
            minima=torch.minimum(self.minima, other.minima),
            expert_totals=self.expert_totals + other.expert_totals,
            logits_samples=self.logits_samples + other.logits_samples,
        )


@dataclass(frozen=True, kw_only=True)
class RouterStepState:
    """Router statistics of one gate over the training forwards of one optimizer step.

    Never modified in place: a forward builds a new state, so an earlier state object stays a
    valid snapshot (see the module docstring).

    Attributes:
        recording: What to record in this step.
        valid_tokens: Float32 scalar tensor of this rank's valid tokens, or ``None``.
        expert_load: Int64 tensor [E] of this rank's routed tokens per expert, or ``None``.
        loss_sums: Token-weighted sums ``sum(loss * valid_tokens)`` keyed by router loss name.
        global_aux_counts: Float32 tensor [E] of the unbiased top-k slots per expert of all
            data- and context-parallel ranks in the step so far, or ``None``.
        global_aux_tokens: Float32 scalar tensor of the valid tokens behind ``global_aux_counts``.
        diagnostics: Diagnostic accumulators, or ``None``.
        microbatch_loads: Int64 tensors [E] of each microbatch's expert load on this rank.
        captures: Routing captures of this step's microbatches.
    """

    recording: RouterRecording
    valid_tokens: torch.Tensor | None = None
    expert_load: torch.Tensor | None = None
    loss_sums: Mapping[str, torch.Tensor] = field(default_factory=dict)
    global_aux_counts: torch.Tensor | None = None
    global_aux_tokens: torch.Tensor | None = None
    diagnostics: RouterDiagnostics | None = None
    microbatch_loads: tuple[torch.Tensor, ...] = ()
    captures: tuple[RoutingCapture, ...] = ()


def sum_over_mesh(tensor: torch.Tensor, mesh: DeviceMesh | None) -> torch.Tensor:
    """Sum ``tensor`` over every rank of ``mesh``; identity when ``mesh`` is ``None``.

    Autograd-aware: the gradient of the result flows unchanged to this rank's input.

    Args:
        tensor: Local tensor of any shape; identical shape on every rank of the mesh.
        mesh: Device mesh to reduce over (all of its dimensions), or ``None``.

    Returns:
        A new tensor of the input's shape holding the sum over the mesh.
    """
    if mesh is None:
        return tensor
    return DTensor.from_local(tensor, device_mesh=mesh, placements=[Partial()] * mesh.ndim).full_tensor()


def normalized_router_probs(logits: torch.Tensor, score_func: str) -> torch.Tensor:
    """Return each token's routing distribution over the experts.

    Args:
        logits: Tensor [T, E] of router logits.
        score_func: The gate's score function. Softmax routers use the softmax; sigmoid and
            ``sqrtsoftplus`` routers divide their scores by the token's score sum.

    Returns:
        Float32 tensor [T, E] whose rows sum to one.
    """
    logits = logits.float()
    if score_func in ("softmax", "softmax_with_bias"):
        return logits.softmax(dim=-1)
    scores = torch.sqrt(F.softplus(logits)) if score_func == "sqrtsoftplus" else torch.sigmoid(logits)
    return scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)


def router_z_loss(logits: torch.Tensor, valid: torch.Tensor, cp_mesh: DeviceMesh | None) -> torch.Tensor:
    """Mean squared log-sum-exp of the router logits over valid tokens.

    Args:
        logits: Tensor [T, E] of router logits.
        valid: Float32 tensor [T]; 1 for valid tokens, 0 for padding.
        cp_mesh: Context-parallel mesh, or ``None``; the mean covers the whole sequence group.

    Returns:
        Float32 scalar tensor, identical on the ranks of ``cp_mesh``.
    """
    log_partition = torch.logsumexp(logits.float(), dim=-1)
    totals = sum_over_mesh(torch.stack([(log_partition.square() * valid).sum(), valid.sum()]), cp_mesh)
    return totals[0] / totals[1].clamp(min=1)


def sequence_aux_loss(
    probs: torch.Tensor,
    aux_map: torch.Tensor,
    valid: torch.Tensor,
    num_sequences: int,
    topk: int,
    cp_mesh: DeviceMesh | None,
) -> torch.Tensor:
    """Load-balancing loss of every sequence, averaged over the sequences with valid tokens.

    Args:
        probs: Float32 tensor [T, E] of routing probabilities.
        aux_map: Float32 tensor [T, E]; 1 where the expert is in the token's unbiased top-k
            and the token is valid, else 0.
        valid: Float32 tensor [T] of valid-token indicators.
        num_sequences: Number of sequences ``S``; ``T`` must be divisible by it.
        topk: Experts selected per token (``K``).
        cp_mesh: Context-parallel mesh, or ``None``.

    Returns:
        Float32 scalar tensor, identical on the ranks of ``cp_mesh``.
    """
    num_experts = probs.shape[1]
    score_sums = (probs * valid.unsqueeze(-1)).view(num_sequences, -1, num_experts).sum(dim=1)
    counts = aux_map.view(num_sequences, -1, num_experts).sum(dim=1)
    tokens = valid.view(num_sequences, -1).sum(dim=1, keepdim=True)
    reduced = sum_over_mesh(torch.cat([score_sums, counts, tokens], dim=1), cp_mesh)
    score_sums, counts, tokens = reduced.split([num_experts, num_experts, 1], dim=1)
    has_tokens = (tokens > 0).float()
    tokens = tokens.clamp(min=1)
    per_sequence = (counts / (topk * tokens) * (score_sums / tokens)).sum(dim=1, keepdim=True) * num_experts
    return (per_sequence * has_tokens).sum() / has_tokens.sum().clamp(min=1)


def global_aux_loss(
    probs: torch.Tensor,
    valid: torch.Tensor,
    global_fraction: torch.Tensor,
    cp_mesh: DeviceMesh | None,
) -> torch.Tensor:
    """Load-balancing loss of this rank's tokens against the global expert load.

    Args:
        probs: Float32 tensor [T, E] of routing probabilities.
        valid: Float32 tensor [T] of valid-token indicators.
        global_fraction: Float32 tensor [E] summing to one: each expert's share of the unbiased
            top-k slots of all data- and context-parallel ranks in the step so far.
        cp_mesh: Context-parallel mesh, or ``None``.

    Returns:
        Float32 scalar tensor, identical on the ranks of ``cp_mesh``.
    """
    num_experts = probs.shape[1]
    reduced = sum_over_mesh(torch.cat([(probs * valid.unsqueeze(-1)).sum(dim=0), valid.sum().view(1)]), cp_mesh)
    score_sums, tokens = reduced.split([num_experts, 1])
    return num_experts * (global_fraction * score_sums / tokens.clamp(min=1)).sum()


def topk_indicator(indices: torch.Tensor, num_experts: int, valid: torch.Tensor) -> torch.Tensor:
    """Return the float32 [T, E] indicator of ``indices``, zeroed for padding tokens.

    A repeated expert ID in a token's row counts once.

    Args:
        indices: Integer tensor of shape [T, k] of expert IDs.
        num_experts: Number of experts (``E``).
        valid: Float32 tensor of shape [T]; 1 for valid tokens, 0 for padding.

    Returns:
        Float32 tensor of shape [T, E].
    """
    indicator = torch.zeros(indices.shape[0], num_experts, dtype=torch.float32, device=indices.device)
    indicator.scatter_(1, indices, 1.0)
    return indicator * valid.unsqueeze(-1)


@torch.no_grad()
def routing_diagnostics(
    probs: torch.Tensor,
    aux_map: torch.Tensor,
    relative_margin: torch.Tensor,
    actual_indices: torch.Tensor,
    logits: torch.Tensor,
    valid: torch.Tensor,
    num_sequences: int,
    cp_mesh: DeviceMesh | None,
    logits_sample_stride: int,
) -> RouterDiagnostics:
    """Compute the diagnostic accumulators of one microbatch.

    For sequence ``s`` with ``n_s`` valid tokens let ``P_s`` be the mean routing probability,
    ``A_s`` the share of unbiased top-k slots and ``R_s`` the share of routed (actual) slots of
    every expert, all summing to one, and ``u = 1 / E``. Then ``seq_loss = E * <A_s, P_s>``,
    ``assignment_imbalance = E * |A_s - u|^2``, ``score_imbalance = E * |P_s - u|^2``,
    ``imbalance_coupling = E * <A_s - u, P_s - u>`` (so ``seq_loss = 1 + imbalance_coupling``),
    ``imbalance_alignment`` is the cosine of ``A_s - u`` and ``P_s - u``,
    ``actual_imbalance = E * |R_s - u|^2``, ``aux_actual_tv = |A_s - R_s|_1 / 2``,
    ``topk_overlap`` is the mean share of a token's routed experts that are in its unbiased
    top-k, ``*_max_over_mean = E * max``, ``actual_inactive_fraction`` the share of experts that
    receive no token of the sequence, and ``topk_boundary_relative_margin`` the token mean of
    ``(p_(K) - p_(K+1)) / p_(K)`` over the sorted routing probabilities.

    Args:
        probs: Float32 tensor [T, E] of routing probabilities.
        aux_map: Float32 tensor [T, E] of the unbiased top-k indicator of valid tokens.
        relative_margin: Float32 tensor [T] of each token's top-k boundary relative margin.
        actual_indices: Integer tensor [T, K] of the routed experts.
        logits: Tensor [T, E] of router logits.
        valid: Float32 tensor [T] of valid-token indicators.
        num_sequences: Number of sequences ``S``; ``T`` must be divisible by it.
        cp_mesh: Context-parallel mesh, or ``None``.
        logits_sample_stride: Stride of the logit sample.

    Returns:
        The accumulators of this microbatch.
    """
    num_tokens, num_experts = probs.shape
    topk = actual_indices.shape[1]
    valid_column = valid.unsqueeze(-1)
    actual_map = topk_indicator(actual_indices, num_experts, valid)
    overlap = (aux_map * actual_map).sum(dim=1, keepdim=True)
    per_token = torch.cat(
        [
            probs * valid_column,
            aux_map,
            actual_map,
            overlap,
            relative_margin.unsqueeze(-1) * valid_column,
            valid_column,
        ],
        dim=1,
    )
    per_sequence = sum_over_mesh(per_token.view(num_sequences, -1, per_token.shape[1]).sum(dim=1), cp_mesh)
    score, aux, actual, overlap, margin, tokens = per_sequence.split(
        [num_experts, num_experts, num_experts, 1, 1, 1], dim=1
    )
    has_tokens = (tokens > 0).float()
    tokens = tokens.clamp(min=1)
    uniform = 1.0 / num_experts
    score = score / tokens
    aux = aux / (topk * tokens)
    actual_share = actual / (topk * tokens)
    aux_delta = aux - uniform
    score_delta = score - uniform
    actual_delta = actual_share - uniform
    coupling = (aux_delta * score_delta).sum(dim=1)
    norms = aux_delta.norm(dim=1) * score_delta.norm(dim=1)
    statistics = torch.stack(
        [
            num_experts * (aux * score).sum(dim=1),
            num_experts * aux_delta.square().sum(dim=1),
            num_experts * score_delta.square().sum(dim=1),
            num_experts * coupling,
            torch.where(norms > 0, coupling / norms.clamp(min=1e-30), torch.zeros_like(norms)),
            num_experts * actual_delta.square().sum(dim=1),
            0.5 * (aux - actual_share).abs().sum(dim=1),
            overlap.squeeze(1) / (topk * tokens.squeeze(1)),
            num_experts * aux.amax(dim=1),
            num_experts * actual_share.amax(dim=1),
            (actual == 0).float().mean(dim=1),
            margin.squeeze(1) / tokens.squeeze(1),
        ],
        dim=1,
    )
    has_sequence = has_tokens.squeeze(1) > 0
    seq_loss = statistics[:, SEQUENCE_STATISTICS.index("seq_loss")]
    actual_imbalance = statistics[:, SEQUENCE_STATISTICS.index("actual_imbalance")]
    topk_overlap = statistics[:, SEQUENCE_STATISTICS.index("topk_overlap")]
    logits = logits.float()
    entropy = -(probs * probs.clamp(min=1e-30).log()).sum(dim=1) / max(math.log(num_experts), 1e-30)
    sums = torch.cat(
        [
            has_tokens.sum().view(1),
            (statistics * has_tokens).sum(dim=0),
            valid.sum().view(1),
            (entropy * valid).sum().view(1),
            (logits.square().sum(dim=1) * valid).sum().view(1),
        ]
    )
    negative_inf = torch.full_like(seq_loss, float("-inf"))
    maxima = torch.stack(
        [
            torch.where(has_sequence, seq_loss, negative_inf).amax(),
            torch.where(has_sequence, actual_imbalance, negative_inf).amax(),
            torch.where(valid_column > 0, logits, torch.full_like(logits, float("-inf"))).amax(),
        ]
    )
    minima = torch.where(has_sequence, topk_overlap, torch.full_like(topk_overlap, float("inf"))).amin().view(1)
    # Clone the strided sample so it does not keep the full [T * E] buffer alive until the step ends.
    samples = torch.where(valid_column > 0, logits, torch.full_like(logits, float("nan"))).flatten()
    return RouterDiagnostics(
        sums=sums,
        maxima=maxima,
        minima=minima,
        expert_totals=torch.stack([(probs * valid_column).sum(dim=0), aux_map.sum(dim=0), actual_map.sum(dim=0)]),
        logits_samples=(samples[::logits_sample_stride].clone(),),
    )


def _pearson(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Pearson correlation of two vectors; 0 when either is constant.

    Args:
        left: Float32 tensor of shape [E].
        right: Float32 tensor of shape [E].

    Returns:
        Float32 tensor of shape [].
    """
    left = left - left.mean()
    right = right - right.mean()
    denominator = left.norm() * right.norm()
    return torch.where(
        denominator > 0, (left * right).sum() / denominator.clamp(min=1e-30), torch.zeros_like(denominator)
    )


def diagnostic_statistics(
    *,
    sums: torch.Tensor,
    maxima: torch.Tensor,
    minima: torch.Tensor,
    expert_totals: torch.Tensor,
    bias: torch.Tensor | None,
    logits_median: torch.Tensor,
    topk: int,
) -> dict[str, torch.Tensor]:
    """Turn one layer's reduced :class:`RouterDiagnostics` accumulators into its statistics.

    The accumulators are those of :func:`routing_diagnostics`, summed (``sums``,
    ``expert_totals``), maximized (``maxima``) or minimized (``minima``) over the step's
    microbatches and the data- and context-parallel ranks.

    Args:
        sums: Float32 tensor of shape [len(DIAGNOSTIC_SUM_CHANNELS)].
        maxima: Float32 tensor of shape [len(DIAGNOSTIC_MAX_CHANNELS)].
        minima: Float32 tensor of shape [len(DIAGNOSTIC_MIN_CHANNELS)].
        expert_totals: Float32 tensor of shape [len(EXPERT_TOTAL_ROWS), E].
        bias: Tensor of shape [E] holding the layer's score-correction bias, or ``None``.
        logits_median: Float32 tensor of shape [] holding the sampled median router logit.
        topk: Experts selected per token (``K``).

    Returns:
        Float32 tensors of shape [] keyed by ``"<family>/<statistic>"``; the ``expert_bias``
        statistics only when ``bias`` is given.
    """
    channel = {name: sums[index] for index, name in enumerate(DIAGNOSTIC_SUM_CHANNELS)}
    sequences = channel["sequences"].clamp(min=1)

    def sequence_mean(statistic: str) -> torch.Tensor:
        return channel[statistic] / sequences

    num_experts = expert_totals.shape[1]
    tokens = channel["tokens"].clamp(min=1)
    score, aux, actual = (
        expert_totals[0] / tokens,
        expert_totals[1] / (topk * tokens),
        expert_totals[2] / (topk * tokens),
    )
    uniform = 1.0 / num_experts
    global_batch_loss = num_experts * (aux * score).sum()
    global_actual_imbalance = num_experts * (actual - uniform).square().sum()
    global_aux_actual_tv = 0.5 * (aux - actual).abs().sum()
    global_aux_max_over_mean = num_experts * aux.max()
    global_actual_max_over_mean = num_experts * actual.max()
    seq_loss = sequence_mean("seq_loss")
    seq_loss_max, actual_imbalance_max, logits_max = maxima.unbind()
    values = {
        "health/seq_loss": seq_loss,
        "health/seq_assignment_imbalance": sequence_mean("assignment_imbalance"),
        "health/seq_score_imbalance": sequence_mean("score_imbalance"),
        "health/global_batch_loss": global_batch_loss,
        "health/seq_global_loss_gap": seq_loss - global_batch_loss,
        "health/global_aux_max_over_mean": global_aux_max_over_mean,
        "health/global_actual_imbalance": global_actual_imbalance,
        "health/global_actual_max_over_mean": global_actual_max_over_mean,
        "health/topk_boundary_relative_margin": sequence_mean("topk_boundary_relative_margin"),
        "seq_aux_decomposition/loss_mean": seq_loss,
        "seq_aux_decomposition/loss_max": seq_loss_max,
        "seq_aux_decomposition/assignment_imbalance_mean": sequence_mean("assignment_imbalance"),
        "seq_aux_decomposition/score_imbalance_mean": sequence_mean("score_imbalance"),
        "seq_aux_decomposition/imbalance_coupling_mean": sequence_mean("imbalance_coupling"),
        "seq_aux_decomposition/imbalance_alignment_mean": sequence_mean("imbalance_alignment"),
        "routing_balance/actual_imbalance_mean": sequence_mean("actual_imbalance"),
        "routing_balance/actual_imbalance_max": actual_imbalance_max,
        "routing_balance/aux_actual_tv_mean": sequence_mean("aux_actual_tv"),
        "routing_balance/topk_overlap_mean": sequence_mean("topk_overlap"),
        "routing_balance/topk_overlap_min": minima[0],
        "routing_balance/aux_max_over_mean": sequence_mean("aux_max_over_mean"),
        "routing_balance/actual_max_over_mean": sequence_mean("actual_max_over_mean"),
        "routing_balance/actual_inactive_fraction": sequence_mean("actual_inactive_fraction"),
        "routing_balance/global_actual_imbalance": global_actual_imbalance,
        "routing_balance/global_aux_actual_tv": global_aux_actual_tv,
        "routing_balance/global_aux_max_over_mean": global_aux_max_over_mean,
        "routing_balance/global_actual_max_over_mean": global_actual_max_over_mean,
        "logits/l2": (channel["logits_square"] / tokens).sqrt(),
        "logits/max": logits_max,
        "logits/sampled_median": logits_median,
        "decision_entropy/mean": channel["decision_entropy"] / tokens,
    }
    if bias is not None:
        bias = bias.float()
        values.update(
            {
                "expert_bias/mean": bias.mean(),
                "expert_bias/std": bias.std(unbiased=False),
                "expert_bias/rms": bias.square().mean().sqrt(),
                "expert_bias/range": bias.max() - bias.min(),
                "expert_bias/abs_max": bias.abs().max(),
                "expert_bias/score_correlation": _pearson(bias, score),
                "expert_bias/aux_load_correlation": _pearson(bias, aux),
                "expert_bias/actual_load_correlation": _pearson(bias, actual),
            }
        )
    return values


def topk_relative_margin(sorted_probs: torch.Tensor, topk: int) -> torch.Tensor:
    """Return ``(p_(K) - p_(K+1)) / p_(K)`` of every token.

    Args:
        sorted_probs: Float32 tensor [T, k] of each token's largest routing probabilities in
            descending order, with ``k = K + 1``, or ``k = K`` when every expert is selected.
        topk: Experts selected per token (``K``).

    Returns:
        Float32 tensor [T]; 1.0 when every expert is selected.
    """
    if sorted_probs.shape[1] <= topk:
        return torch.ones_like(sorted_probs[:, 0])
    floor = sorted_probs[:, topk - 1]
    return (floor - sorted_probs[:, topk]) / floor.clamp(min=1e-30)


__all__ = [
    "DIAGNOSTIC_MAX_CHANNELS",
    "DIAGNOSTIC_MIN_CHANNELS",
    "DIAGNOSTIC_SUM_CHANNELS",
    "EXPERT_TOTAL_ROWS",
    "ROUTER_LOSS_NAMES",
    "SEQUENCE_STATISTICS",
    "RouterDiagnostics",
    "RouterRecording",
    "RouterStepState",
    "RoutingCapture",
    "RoutingTraceRequest",
    "diagnostic_statistics",
    "global_aux_loss",
    "normalized_router_probs",
    "router_z_loss",
    "routing_diagnostics",
    "sequence_aux_loss",
    "sum_over_mesh",
    "topk_indicator",
    "topk_relative_margin",
]
