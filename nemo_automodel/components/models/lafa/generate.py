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
#
# Provenance: adapted from large-flow-lms (https://github.com/lafa-gh/large-flow-lms) at commit
# 40885e933dd2798e4589e57a8cf1883839c76f0f, Apache License 2.0:
#   src/lafa/flow_model.py (_euler_denoise_block, lines 997-1256; generate_ar, lines 1377-1442; generate, lines
#     1614-1800)
# Changes: greedy decoding only, on the time warper's grid, without the SDE, ode_argmax, euler_alpha and confidence
# threshold options; the hidden-prompt pass of the last Euler step, whose result the original does not use, is skipped;
# the attention masks are always explicit; a per-call generator replaces the global seed.

"""Text generation with Lafa: one token at a time (``ar``) or one block at a time by Euler steps (``flow``).

Flow mode denoises each block of ``bd_size`` positions from noise (time 0) towards clean embeddings (time 1) on the
time warper's per-position grid, with the text so far in a KV cache. Prefix guidance runs each step twice, with and
without the text visible, and moves away from the second. Both modes are greedy and take one prompt at a time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from transformers.cache_utils import DynamicCache

from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.lafa.model import LafaForCausalLM
from nemo_automodel.components.models.lafa.time_warper import LafaTimeWarper
from nemo_automodel.components.models.lafa.warper_file import find_starting_warper

__all__ = [
    "LAFA_GENERATION_BACKEND",
    "LafaGeneration",
    "LafaGenerationSettings",
    "generate_lafa",
    "load_lafa_warper",
]

# Plain PyTorch kernels, so a result does not depend on which fused kernels a machine has.
LAFA_GENERATION_BACKEND = BackendConfig(
    attn="sdpa", linear="torch", rms_norm="torch_fp32", rope="torch", rope_fusion=False
)


@dataclass(frozen=True)
class LafaGenerationSettings:
    """How to generate. The defaults are the original's public ones.

    Attributes:
        mode: ``"flow"`` or ``"ar"``. The remaining fields but ``max_new_tokens`` are for flow mode.
        max_new_tokens: Most tokens to generate.
        num_steps: Euler steps per block.
        guidance_scale: Prefix guidance; 1 turns it off.
        noise_scale: Scale of the starting noise, times the model's ``noise_sigma``. Training's
            ``flow_config.noise_scale_mult`` is not used here.
        self_condition: Feed each prediction back in as a hint; None follows ``flow_config.enable_self_cond``.
        seed: Seed of the noise. Each call starts from it, so a result does not depend on other prompts.
    """

    mode: Literal["ar", "flow"] = "flow"
    max_new_tokens: int = 128
    num_steps: int = 4
    guidance_scale: float = 8.0
    noise_scale: float = 0.1
    self_condition: bool | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        """Check the values.

        Raises:
            ValueError: If the mode is unknown, or a count is below 1.
        """
        if self.mode not in ("ar", "flow"):
            raise ValueError(f"Lafa generation mode must be 'ar' or 'flow', got {self.mode!r}.")
        if self.max_new_tokens < 1 or self.num_steps < 1:
            raise ValueError(
                f"max_new_tokens and num_steps must be at least 1, got {self.max_new_tokens} and {self.num_steps}."
            )


@dataclass(frozen=True)
class LafaGeneration:
    """One generated continuation.

    Attributes:
        tokens: The new token ids, ending with the end token if the model produced one.
        forward_passes: Model passes that predicted tokens: one per token in ar mode; in flow mode the denoising and
            self-conditioning passes, without those that only fill the cache.
        logits: The logits the last tokens were read from, Tensor of shape [read tokens, vocab].
    """

    tokens: list[int]
    forward_passes: int
    logits: torch.Tensor


def _causal_mask(length: int, cached: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Additive mask [1, 1, length, cached + length]: each new position sees the cache and the new ones up to it."""
    mask = torch.full((length, cached + length), float("-inf"), device=device, dtype=dtype)
    return torch.triu(mask, diagonal=cached + 1)[None, None]


def load_lafa_warper(model_path: str, model: LafaForCausalLM) -> LafaTimeWarper | None:
    """Load the time warper that goes with a model's weights.

    Args:
        model_path: A local directory or Hub repository the model was loaded from: a released or exported model, a
            converted autoregressive model, or a training checkpoint's ``model/consolidated``.
        model: The loaded model.

    Returns:
        The warper, or None for a converted model that has none; flow generation then refuses to run.

    Raises:
        FileNotFoundError: If a released or exported model, or a training checkpoint, is missing its warper.
    """
    path = find_starting_warper(model_path, init_path=None, exported=bool(model.config.provenance))
    if path is None:
        return None
    flow = model.flow
    warper = LafaTimeWarper(
        num_bins=flow.time_warp_num_bins, block_size=flow.bd_size, per_position=flow.time_warp_per_position
    )
    warper.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return warper


class _Decoder:
    """The model, the cache of the text so far and the passes over them."""

    def __init__(self, model: LafaForCausalLM) -> None:
        self.model = model
        self.embed_tokens = model.get_input_embeddings()
        self.device = self.embed_tokens.weight.device
        self.dtype = self.embed_tokens.weight.dtype
        self.cache = DynamicCache()

    @property
    def length(self) -> int:
        """Tokens in the cache."""
        return self.cache.get_seq_length()

    def commit(self, token_ids: Sequence[int]) -> torch.Tensor:
        """Add clean tokens to the cache and return their logits, Tensor of shape [tokens, vocab]."""
        cached, length = self.length, len(token_ids)
        ids = torch.tensor([list(token_ids)], device=self.device)
        return self.model.decode(
            self.embed_tokens(ids),
            torch.ones(1, length, device=self.device),
            attention_mask=_causal_mask(length, cached, device=self.device, dtype=self.dtype),
            position_ids=torch.arange(cached, cached + length, device=self.device)[None],
            past_key_values=self.cache,
        )[0]

    def predict(self, embeds: torch.Tensor, t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Predict a block's token logits, leaving the cache as it was.

        Args:
            embeds: Tensor of shape [1, block, hidden].
            t: Flow time of each position, Tensor of shape [1, block].
            mask: Additive attention mask, Tensor of shape [1, 1, block, cached + block].

        Returns:
            Logits, Tensor of shape [1, block, vocab].
        """
        cached, length = self.length, embeds.shape[1]
        logits = self.model.decode(
            embeds,
            t,
            attention_mask=mask,
            position_ids=torch.arange(cached, cached + length, device=self.device)[None],
            past_key_values=self.cache,
        )
        self.cache.crop(-length)
        return logits

    def expected(self, logits: torch.Tensor) -> torch.Tensor:
        """Return the embeddings expected under the logits.

        Args:
            logits: Tensor of shape [1, block, vocab].

        Returns:
            Tensor of shape [1, block, hidden].
        """
        probs = torch.softmax(logits.float(), dim=-1).to(self.dtype)
        return self.embed_tokens(probs=probs)


def _denoise_block(
    decoder: _Decoder,
    grid: torch.Tensor,
    settings: LafaGenerationSettings,
    *,
    self_condition: bool,
    noise_std: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, int]:
    """Denoise one block after the cached text.

    Args:
        decoder: The model and the cache of the text so far.
        grid: Ascending flow times per block position, Tensor of shape [block, num_steps + 1].
        settings: How to generate.
        self_condition: Feed each prediction back in as a hint.
        noise_std: Standard deviation of the starting noise.
        generator: The call's seeded generator, on the model's device.

    Returns:
        ``(logits, passes)``: the block's logits, Tensor of shape [block, vocab], and the passes run.
    """
    model, device, dtype = decoder.model, decoder.device, decoder.dtype
    block, cached = grid.shape[0], decoder.length
    steps = grid.shape[1] - 1
    visible = torch.zeros(1, 1, block, cached + block, device=device, dtype=dtype)
    guided = abs(settings.guidance_scale - 1.0) > 1e-6
    hidden = visible.clone()
    hidden[..., :cached] = float("-inf")

    state = torch.randn(1, block, decoder.embed_tokens.weight.shape[1], device=device, dtype=dtype, generator=generator)
    state = state * noise_std
    passes = 0

    # The prediction with the text visible, and the one with it hidden, each carry their own hint.
    hint = hint_hidden = None
    if self_condition:
        start = grid[:, 0].to(dtype)[None]
        hint = decoder.expected(decoder.predict(state, start, visible))
        passes += 1
        if guided:
            hint_hidden = decoder.expected(decoder.predict(state, start, hidden))
            passes += 1

    for step in range(steps):
        now, then = grid[:, step], grid[:, step + 1]
        t = now.to(dtype)[None]
        inputs = model.self_condition(state, hint) if self_condition else state
        logits = decoder.predict(inputs, t, visible)
        passes += 1
        # The tokens are read from the last step's visible prediction, so nothing after it is used.
        if step == steps - 1:
            break
        predicted = decoder.expected(logits)
        target = predicted
        if guided:
            inputs = model.self_condition(state, hint_hidden) if self_condition else state
            without_text = decoder.expected(decoder.predict(inputs, t, hidden))
            passes += 1
            target = without_text + settings.guidance_scale * (predicted - without_text)
            if self_condition:
                hint_hidden = without_text
        if self_condition:
            hint = predicted
        source = now[None, :, None].float()
        move = (then[None, :, None].float() - source) / (1.0 - source).clamp(min=1e-6)
        state = (state.float() + move * (target.float() - state.float())).to(dtype)
    return logits[0], passes


@torch.no_grad()
def generate_lafa(
    model: LafaForCausalLM,
    warper: LafaTimeWarper | None,
    prompt_ids: Sequence[int],
    settings: LafaGenerationSettings,
) -> LafaGeneration:
    """Continue one prompt.

    Args:
        model: A Lafa model on one device, built with ``sdpa`` or ``eager`` attention.
        warper: The model's time warper, per position and of the model's block size; ar mode does not read it.
        prompt_ids: The prompt's token ids, at least one.
        settings: How to generate.

    Returns:
        The new tokens. Generation stops after the backbone's end token or ``max_new_tokens``.

    Raises:
        ValueError: If the prompt is empty, flow mode has no fitting warper, or self-conditioning is asked of a model
            without it.
    """
    if not prompt_ids:
        raise ValueError("Lafa generation needs a prompt of at least one token.")
    flow = model.flow
    end = model.config.backbone_config.eos_token_id
    end_ids = set() if end is None else set(end if isinstance(end, list) else [end])
    decoder = _Decoder(model)
    prompt_logits = decoder.commit(prompt_ids)
    tokens: list[int] = []
    passes = 0

    if settings.mode == "ar":
        logits = prompt_logits[-1:]
        while True:
            token = int(logits[-1].float().argmax())
            tokens.append(token)
            passes += 1
            if token in end_ids or len(tokens) >= settings.max_new_tokens:
                return LafaGeneration(tokens, passes, logits)
            logits = decoder.commit([token])

    if warper is None or warper.block_size != flow.bd_size or not warper.per_position:
        raise ValueError(f"Lafa flow generation needs a per-position time warper of block size {flow.bd_size}.")
    self_condition = flow.enable_self_cond if settings.self_condition is None else settings.self_condition
    if self_condition and not flow.enable_self_cond:
        raise ValueError("self_condition is set, but the model has `flow_config.enable_self_cond` off.")
    grid = warper.grid_per_position(settings.num_steps).to(decoder.device)
    generator = torch.Generator(device=decoder.device).manual_seed(settings.seed)

    while True:
        logits, block_passes = _denoise_block(
            decoder,
            grid,
            settings,
            self_condition=self_condition,
            noise_std=model.config.noise_sigma * settings.noise_scale,
            generator=generator,
        )
        passes += block_passes
        logits = logits[: settings.max_new_tokens - len(tokens)]
        block = logits.float().argmax(dim=-1).tolist()
        stop = next((index for index, token in enumerate(block) if token in end_ids), None)
        if stop is not None:
            block, logits = block[: stop + 1], logits[: stop + 1]
        tokens.extend(block)
        if stop is not None or len(tokens) >= settings.max_new_tokens:
            return LafaGeneration(tokens, passes, logits)
        decoder.commit(block)
