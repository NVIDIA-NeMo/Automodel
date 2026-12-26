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

"""VLM mRoPE positions under pipeline parallelism, against the whole model.

The decoder's attention layers on every pipeline stage read the mRoPE
positions, but only the first stage receives the media, so a later stage
cannot build them in its forward. Under PP the VLM collate builds them for the
whole batch (wrap_vlm_collate_for_pp with the model's get_rope_index), and the
model splits them on the batch axis (get_pipeline_kwargs_chunk_dims). This
script takes the recipe's steps with real stages and compares the loss and
every gradient with the same model run whole, which builds its own positions.

Run from the repository root:
    # pp2 x cp1: Qwen3.5-MoE, Qwen3.5 and Qwen3-VL-MoE, with an image per row,
    # of different sizes, and a padded row
    torchrun --standalone --nproc-per-node=2 tests/functional_tests/parallelism/run_mrope_pp_parity.py
    # pp2 x cp2: Qwen3.5-MoE on text, because the model rejects media under pp>1 with cp>1. On text the
    # mRoPE positions equal 1-D ones, which the CP sharder also builds when a batch has none, so this run
    # checks that the collate's [axes, batch, seq] positions reach every stage through CP sharding and the
    # PP split; only pp2 x cp1 catches wrong positions.
    torchrun --standalone --nproc-per-node=4 tests/functional_tests/parallelism/run_mrope_pp_parity.py
"""

import copy
import faulthandler
import os
from collections.abc import Callable
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig, Qwen3_5MoeTextConfig
from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import Qwen3VLMoeConfig, Qwen3VLMoeTextConfig

from nemo_automodel._transformers.utils import resolve_get_rope_index
from nemo_automodel.components.datasets.vlm.pp_media import (
    VLM_PP_MEDIA_KEY,
    vlm_microbatch_kwargs,
    wrap_vlm_collate_for_pp,
)
from nemo_automodel.components.distributed.context_parallel import ContextParallelSharder
from nemo_automodel.components.distributed.pipelining import AutoPipeline
from nemo_automodel.components.models.common import BackendConfig
from nemo_automodel.components.models.qwen3_5.model import Qwen3_5ForConditionalGeneration
from nemo_automodel.components.models.qwen3_5_moe.model import Qwen3_5MoeForConditionalGeneration
from nemo_automodel.components.models.qwen3_vl_moe.model import Qwen3VLMoeForConditionalGeneration
from nemo_automodel.components.moe.parallelizer import apply_cp
from nemo_automodel.components.training.batch import move_batch_to_device
from nemo_automodel.components.utils.model_utils import VLM_INPUT_KEYS

# Tokens per row, by cp size. Under cp2, torch's load-balanced ring attention halves each rank's shard on some
# steps, and fp32 SDPA's memory-efficient kernel pads its log-sum-exp to 32 rows, so each half needs 32 tokens:
# 2 * cp * 32 = 128. cp1 stays at 32: with 128 tokens, fp32 rounding in the gradient sums reaches the 1e-5
# tolerance on H100.
SEQUENCE = {1: 32, 2: 128}
IMAGE, VIDEO, VISION_START, VISION_END = 120, 121, 122, 123
TOKEN_IDS = {
    "image_token_id": IMAGE,
    "video_token_id": VIDEO,
    "vision_start_token_id": VISION_START,
    "vision_end_token_id": VISION_END,
}
# One image per row. With spatial_merge_size 1, each patch is one image token.
GRIDS = ((1, 3, 4), (1, 2, 4))
PATCH_FEATURES = 3 * 1 * 2 * 2  # in_channels * temporal_patch_size * patch_size**2
TEXT = {
    "vocab_size": 128,
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    # CP attention needs a fused SDPA kernel; for fp32 that is memory-efficient
    # attention, which needs as many key/value heads as query heads.
    "num_key_value_heads": 4,
    "head_dim": 16,
    "intermediate_size": 128,
    "max_position_embeddings": 128,
    "rms_norm_eps": 1e-6,
    "pad_token_id": 0,
    # Rotate the whole head, and give each of the T/H/W axes frequencies, so that
    # every axis reaches attention. The Qwen3.5 defaults rotate a quarter of a
    # 16-dim head, which leaves the W axis none.
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 1.0,
        "mrope_section": [4, 2, 2],
        "mrope_interleaved": True,
    },
}
# Linear attention reads no positions.
QWEN3_5_LAYERS = {"layer_types": ["full_attention"] * 4}
MOE = {"moe_intermediate_size": 32, "num_experts": 4, "num_experts_per_tok": 2}
VISION = {
    "depth": 1,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_heads": 4,
    "in_channels": 3,
    "patch_size": 2,
    "spatial_merge_size": 1,
    "temporal_patch_size": 1,
    "out_hidden_size": 64,
    "num_position_embeddings": 16,
}


def _backend(*, moe: bool) -> BackendConfig:
    experts = {"experts": "torch", "dispatcher": "torch", "fake_balanced_gate": False} if moe else {}
    return BackendConfig(
        linear="torch", attn="sdpa", rms_norm="torch", rope_fusion=False, enable_hf_state_dict_adapter=False, **experts
    )


def _qwen3_5_moe() -> nn.Module:
    text = Qwen3_5MoeTextConfig(**TEXT, **QWEN3_5_LAYERS, **MOE, shared_expert_intermediate_size=32)
    config = Qwen3_5MoeConfig(text_config=text.to_dict(), vision_config=VISION, **TOKEN_IDS)
    return Qwen3_5MoeForConditionalGeneration(config, backend=_backend(moe=True))


def _qwen3_5() -> nn.Module:
    text = Qwen3_5TextConfig(**TEXT, **QWEN3_5_LAYERS)
    config = Qwen3_5Config(text_config=text.to_dict(), vision_config=VISION, tie_word_embeddings=False, **TOKEN_IDS)
    return Qwen3_5ForConditionalGeneration(config, backend=_backend(moe=False))


def _qwen3_vl_moe() -> nn.Module:
    text = Qwen3VLMoeTextConfig(**TEXT, **MOE, decoder_sparse_step=1)
    # The deepstack features join the first decoder layer, on the first stage.
    vision = {**VISION, "deepstack_visual_indexes": [0]}
    config = Qwen3VLMoeConfig(text_config=text.to_dict(), vision_config=vision, **TOKEN_IDS)
    return Qwen3VLMoeForConditionalGeneration(config, backend=_backend(moe=True))


# Media under pp>1 with cp>1 is rejected by the models, and Qwen3-VL-MoE has no
# CP, so pp2 x cp2 runs Qwen3.5-MoE on text.
MODELS: dict[int, dict[str, Callable[[], nn.Module]]] = {
    1: {"Qwen3.5-MoE": _qwen3_5_moe, "Qwen3.5": _qwen3_5, "Qwen3-VL-MoE": _qwen3_vl_moe},
    2: {"Qwen3.5-MoE": _qwen3_5_moe},
}


def _model(build: Callable[[], nn.Module]) -> nn.Module:
    """Build the same random fp32 four-layer model on every rank, without a broadcast."""
    torch.manual_seed(0)
    # The configs' default dtype is bf16; the pipeline stages exchange fp32 activations.
    model = build().to(torch.float32)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.05)
    return model.train()


def _batch(*, images: bool, sequence: int) -> dict[str, torch.Tensor]:
    """Build two rows as the VLM collate does, before the PP collate wrapper.

    Args:
        images: Whether each row holds an image (the rows get different grids,
            and the second row ends in padding); otherwise the rows are text.
        sequence: Tokens per row.

    Returns:
        ``input_ids``, ``labels``, ``attention_mask`` and ``mm_token_type_ids`` of
        shape [2, sequence]; with images also flat patch rows ``pixel_values`` of
        shape [patches, PATCH_FEATURES], ``image_grid_thw`` of shape [2, 3] and
        ``n_images_per_sample`` of shape [2].
    """
    generator = torch.Generator().manual_seed(1234)
    input_ids = torch.randint(1, 100, (2, sequence), generator=generator)
    attention_mask = torch.ones_like(input_ids)
    batch = {}
    if images:
        for row, (frames, height, width) in enumerate(GRIDS):
            start = 3 + 2 * row
            tokens = frames * height * width
            input_ids[row, start] = VISION_START
            input_ids[row, start + 1 : start + 1 + tokens] = IMAGE
            input_ids[row, start + 1 + tokens] = VISION_END
        input_ids[1, -4:] = 0
        attention_mask[1, -4:] = 0
        patches = sum(frames * height * width for frames, height, width in GRIDS)
        batch.update(
            pixel_values=torch.randn(patches, PATCH_FEATURES, generator=generator),
            image_grid_thw=torch.tensor(GRIDS),
            n_images_per_sample=torch.ones(2, dtype=torch.long),
        )
    labels = torch.where(attention_mask.bool(), input_ids, -100).roll(-1, dims=1)
    labels[:, -1] = -100
    batch.update(
        input_ids=input_ids,
        labels=labels,
        attention_mask=attention_mask,
        mm_token_type_ids=(input_ids == IMAGE).long(),
    )
    return batch


def _loss(output, labels: torch.Tensor) -> torch.Tensor:
    """Sum the cross entropy, so that microbatch and CP-rank losses add up to the batch loss."""
    logits = output[0] if isinstance(output, tuple) else getattr(output, "logits", output)
    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), ignore_index=-100, reduction="sum")


def _reference_loss(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Run each row through the whole model, which builds its own positions, and backpropagate."""
    total = torch.zeros((), device=batch["input_ids"].device)
    first_patch = 0
    for row in range(2):
        inputs = {key: batch[key][row : row + 1] for key in ("input_ids", "attention_mask", "mm_token_type_ids")}
        if "pixel_values" in batch:
            patches = int(batch["image_grid_thw"][row].prod())
            inputs["pixel_values"] = batch["pixel_values"][first_patch : first_patch + patches]
            inputs["image_grid_thw"] = batch["image_grid_thw"][row : row + 1]
            first_patch += patches
        loss = _loss(model(**inputs), batch["labels"][row : row + 1])
        loss.backward()
        total += loss.detach()
    return total


def _pipeline_loss(pp: AutoPipeline, mesh: DeviceMesh, batch: dict[str, torch.Tensor], device: torch.device):
    """Take the VLM recipe's steps for one pipeline batch and return this rank's loss."""
    part = pp.parts[0]
    cp_size = mesh["cp"].size()
    # The dataloader's PP collate, with the builder the recipe resolves from its model part.
    collate = wrap_vlm_collate_for_pp(lambda _: batch, n_microbatches=2, get_rope_index=resolve_get_rope_index(part))
    batch = collate(None)
    if "pixel_values" in batch.get(VLM_PP_MEDIA_KEY, {}):
        positions = batch["position_ids"]
        assert not torch.equal(positions[1], positions[2]), "image rows need distinct height and width positions"
    batch = move_batch_to_device(batch, device)
    if cp_size > 1 and not pp.info.has_first_stage:
        for key in VLM_INPUT_KEYS:
            if key != "input_ids":
                batch.pop(key, None)
    sharder = ContextParallelSharder(part, mesh, batch, padding_token_id=0, num_chunks=2, invoke_pre_embed=True)
    train_ctx, batch = sharder.shard(batch)
    labels = batch.pop("labels")
    input_ids = batch.pop("input_ids")
    pp.update_seq_len(input_ids.shape[1])
    losses = [] if pp.info.has_last_stage else None
    with train_ctx():
        pp.step(
            input_ids,
            target=labels if pp.info.has_last_stage else None,
            losses=losses,
            microbatch_kwargs=vlm_microbatch_kwargs(batch.pop(VLM_PP_MEDIA_KEY, {})),
            **batch,
        )
    loss = torch.stack(losses).sum() if losses is not None else torch.zeros((), device=device)
    if cp_size > 1:
        dist.all_reduce(loss, group=mesh["cp"].get_group())
    return loss


def _compare(name: str, build: Callable[[], nn.Module], mesh: DeviceMesh, device: torch.device) -> None:
    """Compare one model's pipeline loss and gradients with the whole model's."""
    cp_size = mesh["cp"].size()
    model = _model(build).to(device)
    sequence = SEQUENCE[cp_size]
    batch = _batch(images=cp_size == 1, sequence=sequence)
    reference = copy.deepcopy(model)
    reference_loss = _reference_loss(reference, move_batch_to_device(batch, device))

    def cp_only(module, world_mesh, moe_mesh, *, dp_axis_names, cp_axis_name=None, **kwargs):
        if cp_axis_name is not None and world_mesh[cp_axis_name].size() > 1:
            apply_cp(module, world_mesh[cp_axis_name])

    pp = AutoPipeline(
        world_mesh=mesh,
        moe_mesh=None,
        pp_axis_name="pp",
        dp_axis_names=("dp",),
        cp_axis_name="cp",
        pp_schedule="1f1b",
        pp_microbatch_size=1,
        pp_batch_size=2,
        device=device,
        dtype=torch.float32,
        pp_seq_len=sequence,
    ).build(model, loss_fn=_loss, parallelize_fn=cp_only)
    loss = _pipeline_loss(pp, mesh, batch, device)

    rtol, atol = (1e-5, 1e-5) if cp_size == 1 else (1e-4, 1e-4)
    if pp.info.has_last_stage:
        torch.testing.assert_close(loss, reference_loss, rtol=rtol, atol=atol, msg=lambda m: f"{name} loss: {m}")
    reference_parameters = dict(reference.named_parameters())
    compared = 0
    for parameter_name, parameter in pp.parts[0].named_parameters():
        expected = reference_parameters[parameter_name].grad
        grad = parameter.grad
        if grad is not None and cp_size > 1:
            dist.all_reduce(grad, group=mesh["cp"].get_group())
        if expected is None:
            assert grad is None or not grad.any(), f"{name} {parameter_name} has a gradient the whole model does not"
            continue
        assert grad is not None, f"{name} {parameter_name} has no gradient"
        torch.testing.assert_close(grad, expected, rtol=rtol, atol=atol, msg=lambda m: f"{name} {parameter_name}: {m}")
        compared += 1
    assert compared > 0, f"{name}: no gradients compared"
    report = f"rank {dist.get_rank()} {name} pp2 x cp{cp_size}: {compared} gradients match"
    if pp.info.has_last_stage:
        report += f"; loss {float(loss):.6f}, whole model {float(reference_loss):.6f}"
    print(report, flush=True)


def main() -> None:
    """Compare each model's pipeline loss and gradients with the whole model's."""
    faulthandler.dump_traceback_later(600, exit=True)
    # The tolerances are fp32's. NGC images default cuBLAS to TF32 (TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1), whose 10-bit
    # mantissa turns the fp32 rounding differences between the pipeline and the whole model into ~1e-3 ones.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    world = int(os.environ["WORLD_SIZE"])
    if world not in (2, 4):
        raise RuntimeError(f"Run with 2 ranks (pp2 x cp1) or 4 ranks (pp2 x cp2), got {world}")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    # No try/finally: destroying the group with NCCL work in flight hangs and hides the error.
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    cp_size = world // 2
    mesh = init_device_mesh("cuda", (2, 1, cp_size), mesh_dim_names=("pp", "dp", "cp"))
    for name, build in MODELS[cp_size].items():
        _compare(name, build, mesh, device)
    dist.barrier()
    dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
