# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Experimental single-device SGLang reference forward for Ergo logits checks.

Uses AutoModel parameters and the pinned engine's operators, with attention TP4
and expert EP16 simulated on one GPU. It does not instantiate a serving model,
cache scheduler, or distributed inference runtime. This path is forward-only;
training, CP/PP, packing and different serving topologies are explicitly rejected.

The execution contracts were inspected at https://github.com/sgl-project/sglang
revision d87fc00dc1bcc9593d9221ca3283ce597e580fc4 (Apache-2.0), in
python/sglang/srt/models/ergo.py, layers/moe/moe_runner/deep_gemm.py,
layers/attention/trtllm_mha_backend.py and layers/rotary_embedding/base.py.
The projection partitioning and table construction follow those contracts;
engine kernels are imported from that optional installation, not copied.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Self

import torch
import torch.nn.functional as F

from nemo_automodel.components.models.ergo import sglang_kernels as ops
from nemo_automodel.components.models.ergo.sglang_combine import DeepEPCombine

if TYPE_CHECKING:
    from nemo_automodel.components.models.common import BackendConfig
    from nemo_automodel.components.models.ergo.config import ErgoConfig
    from nemo_automodel.components.models.ergo.layers import ErgoAttention, ErgoBlock, ErgoDenseFFN, ErgoMoE
    from nemo_automodel.components.models.ergo.model import ErgoModel


class ErgoSGLangReference(torch.nn.Module):
    """Fixed-layout numerical reference; runtime scratch is owned by this model.

    Parameters remain in AutoModel's native modules. Scratch is created lazily,
    so meta construction neither materializes weights nor initializes CUDA.
    This is a diagnostic forward, not a supported distributed training backend.
    """

    def __init__(self, config: ErgoConfig, backend: BackendConfig, dtype: torch.dtype) -> None:
        super().__init__()
        if dtype != torch.bfloat16 or config.elementwise_backend != "torch":
            raise ValueError("Ergo sglang_reference requires BF16 compute and elementwise_backend='torch'")
        if backend.linear != "torch" or backend.experts != "torch_mm" or backend.dispatcher != "torch":
            raise ValueError("Ergo sglang_reference requires the unsharded torch/torch_mm/torch parameter containers")
        if backend.compile_norm or backend.fake_balanced_gate or backend.benchmark_static_routing:
            raise ValueError("Ergo sglang_reference does not support compilation or synthetic/replayed routing")
        if config.num_attention_heads % 4 or config.num_key_value_heads % 4 or config.num_experts % 16:
            raise ValueError("Ergo sglang_reference requires attention TP4 and expert EP16 divisible geometry")
        if config.head_dim != 128 or config.num_experts_per_tok != 8 or config.hidden_size % 256:
            raise ValueError(
                "Ergo sglang_reference is qualified only for head_dim=128, top-k=8 and hidden_size divisible by 256"
            )
        ops.validate_sglang_source()
        self.config = config
        self._combine = DeepEPCombine()
        self._workspace: torch.Tensor | None = None
        self._table: torch.Tensor | None = None

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        # Scratch is precision-specific and must not retain device storage after
        # the owner moves to CPU/meta, or silently cast the FP32 rotary table.
        self._workspace = None
        self._table = None
        return super()._apply(fn, recurse)

    def _prepare(self, device: torch.device) -> None:
        if torch.is_grad_enabled():
            raise RuntimeError("Ergo sglang_reference is forward-only; use torch.no_grad() for logits verification")
        if device.type != "cuda" or torch.cuda.get_device_capability(device) != (10, 0):
            raise ValueError("Ergo sglang_reference currently requires a CUDA SM100 device")
        if self._workspace is not None and self._workspace.device == device:
            return
        self._workspace = torch.zeros(512 * 1024 * 1024, dtype=torch.uint8, device=device)
        dim = self.config.head_dim
        channels = torch.arange(0, dim, 2, dtype=torch.float32, device=device)
        inverse = 1.0 / (self.config.rope_theta ** (channels / dim))
        positions = torch.arange(1024, dtype=torch.float32, device=device)
        angles = torch.einsum("i,j -> ij", positions, inverse)
        self._table = torch.cat((angles.cos(), angles.sin()), dim=-1)

    def _attention(self, module: ErgoAttention, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        from flashinfer.prefill import trtllm_batch_context_with_kv_cache

        tokens, dim = x.shape[0], self.config.head_dim
        projections = module.wqkv.weight.split(module.widths, dim=0)
        partials = []
        for rank in range(4):
            weight = torch.cat([value.chunk(4, dim=0)[rank] for value in projections], dim=0).contiguous()
            q, k, v = F.linear(x, weight).split([width // 4 for width in module.widths], dim=-1)
            q = ops.rms_norm(q.contiguous().view(-1, dim), module.q_norm.weight, module.q_norm.eps)
            k = ops.rms_norm(k.contiguous().view(-1, dim), module.k_norm.weight, module.k_norm.eps)
            q, k, v = (value.reshape(tokens, -1, dim) for value in (q, k, v))
            if module.is_local:
                q, k = ops.rotary(q, k, self._table, positions)
            pages = (tokens + 63) // 64
            cache = torch.zeros((pages, 2, k.shape[1], 64, dim), dtype=x.dtype, device=x.device)
            for start in range(0, tokens, 64):
                count = min(64, tokens - start)
                cache[start // 64, 0, :, :count, :] = k[start : start + count].transpose(0, 1)
                cache[start // 64, 1, :, :count, :] = v[start : start + count].transpose(0, 1)
            cumulative = torch.tensor([0, tokens], dtype=torch.int32, device=x.device)
            attended = trtllm_batch_context_with_kv_cache(
                query=q.contiguous(),
                kv_cache=cache,
                workspace_buffer=self._workspace,
                block_tables=torch.arange(pages, dtype=torch.int32, device=x.device)[None, :],
                seq_lens=cumulative[1:],
                max_q_len=tokens,
                max_kv_len=1024,
                bmm1_scale=module.scaling,
                bmm2_scale=1.0,
                batch_size=1,
                cum_seq_lens_q=cumulative,
                cum_seq_lens_kv=cumulative,
                window_left=self.config.local_attention_window - 1 if module.is_local else -1,
                out_dtype=x.dtype,
                causal=True,
            )
            partials.append(F.linear(attended.reshape(tokens, -1), module.wo.weight.chunk(4, dim=1)[rank].contiguous()))
        return sum(value.float() for value in partials).to(x.dtype)

    @staticmethod
    def _dense(module: ErgoDenseFFN, x: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.activation.activation import relu2

        partials = (
            F.linear(relu2(F.linear(x, up.contiguous()), fast_math=False), down.contiguous()).float()
            for up, down in zip(module.up.weight.chunk(4, dim=0), module.down.weight.chunk(4, dim=1))
        )
        return sum(partials).to(x.dtype)

    def _expert_subtotal(
        self, module: ErgoMoE, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, rank: int
    ) -> torch.Tensor:
        import deep_gemm
        from sglang.kernels.ops.activation.activation import relu2
        from sglang.kernels.ops.moe.ep_moe_kernels import ep_scatter_from_psum, expert_rmsnorm_weighted_sum

        count = self.config.num_experts // 16
        local_ids = ids - rank * count
        valid = (local_ids >= 0) & (local_ids < count)
        keep = valid.any(dim=-1)
        local_ids = torch.where(valid[keep], local_ids[keep], -1).contiguous()
        received = x[keep].contiguous()
        subtotal = torch.zeros_like(x)
        if received.shape[0] == 0:
            return subtotal
        counts = torch.bincount(local_ids[local_ids >= 0].long(), minlength=count)
        prefix = (((counts + 127) // 128) * 128).cumsum(0).int()
        rows = int(prefix[-1])
        scattered = torch.empty((rows, x.shape[-1]), device=x.device, dtype=x.dtype)
        indices = torch.empty(rows, device=x.device, dtype=torch.int32)
        output_index = torch.empty_like(local_ids)
        ep_scatter_from_psum(
            received, None, local_ids, prefix, torch.empty_like(prefix), scattered, None, indices, output_index
        )
        first, last = rank * count, (rank + 1) * count
        up = module.experts.gate_and_up_projs[first:last].transpose(1, 2).contiguous()
        down = module.experts.down_projs[first:last].transpose(1, 2).contiguous()
        intermediate = torch.empty((rows, up.shape[1]), device=x.device, dtype=x.dtype)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(scattered, up, intermediate, indices)
        intermediate = relu2(intermediate, intermediate, fast_math=False)
        projected = torch.empty_like(scattered)
        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(intermediate, down, projected, indices)
        routes = projected[output_index.clamp_min(0).long()]
        routes.masked_fill_(~(output_index >= 0).unsqueeze(-1), 0)
        subtotal[keep] = expert_rmsnorm_weighted_sum(
            routes.contiguous(),
            local_ids,
            weights[keep],
            module.experts.output_transform.scale[first:last].contiguous(),
            self.config.rms_norm_eps,
        )
        return subtotal

    def _moe(self, module: ErgoMoE, x: torch.Tensor) -> torch.Tensor:
        from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
        from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

        route_weights, route_ids = [], []
        for shard in x.chunk(4, dim=0):
            logits = linear_bf16_fp32(shard.contiguous(), module.gate.weight.bfloat16())
            weights, ids = moe_fused_gate(
                logits,
                module.gate.e_score_correction_bias,
                self.config.num_experts_per_tok,
                scoring_func="sigmoid",
                renormalize=True,
                routed_scaling_factor=self.config.moe_routed_scaling_factor,
                apply_routed_scaling_factor_on_output=True,
            )
            route_weights.append(weights)
            route_ids.append(ids)
        weights, ids = torch.cat(route_weights), torch.cat(route_ids)
        # Preserve the BF16 local subtotal store before FP32 EP reduction. No
        # extra per-node BF16 store: that alternative failed the captured oracle.
        partials = torch.stack([self._expert_subtotal(module, x, ids, weights, rank) for rank in range(16)])
        routed = self._combine(partials, ids, self.config.num_experts)
        shared = self._dense(module.shared, x)
        return ops.rms_norm(shared, module.shared_norm.weight, self.config.rms_norm_eps, routed)

    def forward_block(
        self,
        block: ErgoBlock,
        residual: torch.Tensor,
        attention_input: torch.Tensor,
        next_weight: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute one block using full, unsharded AutoModel parameters.

        Args:
            block: Native block with all its weights materialized on one GPU.
            residual: FP32 [tokens, hidden] residual stream.
            attention_input: BF16 [tokens, hidden] input carried from the previous fusion.
            next_weight: FP32 [hidden] next-block attention norm, or final norm.
            positions: Integer [tokens] contiguous positions starting at zero.

        Returns:
            FP32 residual and BF16 next-input rows. This API permits streaming
            checkpoint validation without assembling the full model in memory.
        """
        self._prepare(residual.device)
        tokens = residual.shape[0]
        if residual.ndim != 2 or tokens == 0 or tokens > 1024 or tokens % 4:
            raise ValueError("Ergo sglang_reference requires 4-divisible unpadded token counts in [4, 1024]")
        if not torch.equal(positions, torch.arange(tokens, device=positions.device)):
            raise ValueError(
                "Ergo sglang_reference requires positions starting at zero with no packing or prefix cache"
            )
        attention = self._attention(block.attention, attention_input, positions)
        residual, ffn_input = ops.norm_residual_norm(
            attention,
            residual,
            block.post_attention_norm.weight,
            block.post_attention_residual.scale,
            block.ffn_norm.weight,
            self.config.rms_norm_eps,
        )
        ffn = (
            self._dense(block.feed_forward, ffn_input)
            if block.layer_idx < self.config.num_dense_blocks
            else self._moe(block.feed_forward, ffn_input)
        )
        return ops.norm_residual_norm(
            ffn,
            residual,
            block.post_ffn_norm.weight,
            block.post_ffn_residual.scale,
            next_weight,
            self.config.rms_norm_eps,
        )

    def hidden_states(
        self, model: ErgoModel, input_ids: torch.Tensor, position_ids: torch.Tensor | None
    ) -> torch.Tensor:
        """Return BF16 [1, tokens, hidden] for one complete, unsharded model.

        Integer input IDs have shape [1, tokens]; optional positions have the
        same shape. Distributed execution, pipeline stages and gradients are
        unsupported. Full-depth validation can instead use ``forward_block``.
        """
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Ergo sglang_reference supports one unpadded request, shape [1, tokens]")
        tokens = input_ids.shape[1]
        if tokens == 0 or tokens > min(1024, self.config.max_position_embeddings) or tokens % 4:
            raise ValueError("Ergo sglang_reference requires 4-divisible unpadded token counts in [4, 1024]")
        if position_ids is not None and position_ids.shape != input_ids.shape:
            raise ValueError("Ergo sglang_reference position_ids must match input_ids")
        if model.cp_mesh is not None or model.embed_tokens is None or model.norm is None:
            raise ValueError("Ergo sglang_reference does not support CP or PP")
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
            raise ValueError(
                "Ergo sglang_reference simulates TP4/EP16 on one device; distributed meshes are unsupported"
            )
        self._prepare(input_ids.device)
        positions = (
            torch.arange(input_ids.shape[1], device=input_ids.device)
            if position_ids is None
            else position_ids.squeeze(0)
        )
        residual = model.embed_tokens(input_ids).squeeze(0)
        attention_input = model.layers["0"].attention_norm(residual).bfloat16()
        for index in range(self.config.num_hidden_layers):
            next_norm = (
                model.layers[str(index + 1)].attention_norm if index + 1 < self.config.num_hidden_layers else model.norm
            )
            residual, attention_input = self.forward_block(
                model.layers[str(index)], residual, attention_input, next_norm.weight, positions
            )
        return attention_input.unsqueeze(0)

    @staticmethod
    def logits(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Project BF16 [1, tokens, hidden] with full [vocab, hidden] head weight.

        Returns FP32 [1, tokens, vocab], preserving the reference's four vocabulary
        shards. The head's master parameter is never replaced or modified.
        """
        from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32

        if torch.is_grad_enabled():
            raise RuntimeError("Ergo sglang_reference logits are forward-only")
        rows = hidden.reshape(-1, hidden.shape[-1])
        result = torch.cat(
            [linear_bf16_fp32(rows, shard.bfloat16().contiguous()) for shard in weight.chunk(4, dim=0)], dim=-1
        )
        return result.view(*hidden.shape[:-1], weight.shape[0])
