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

"""Parallelism parity tests for production recipe topologies.

Each script runs a randomly-initialized proxy of a real recipe twice with the
same seed and data order, changing exactly one parallelism axis between the two
runs, and asserts both follow the same loss and gradient-norm trajectory.
Divergence means the sharding changed the computation.

The PP and TP tests compare a parallel run against a single-rank baseline. The
EP test compares two 2-rank runs that differ only in ``ep_size``, so the data
sharding and FSDP wrapping match and the bound can be tighter.

Covers the gap from PR #2983 (commit 00f40419).
"""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from tests.utils.test_utils import run_test_script

TEST_FOLDER = "parallelism"
GEMMA4_PP2_TP2_PARITY_FILENAME = "L2_Parallelism_VLM_Gemma4_PP2_TP2_Parity.sh"
GEMMA4_KV_SHARED_AC_FILENAME = "L2_Parallelism_VLM_Gemma4_KVShared_AC.sh"
PP_GRAD_ACCUM_PARITY_FILENAME = "L2_Parallelism_PP_Grad_Accum_Parity.sh"
DEEPSEEK_V4_PP2_PARITY_FILENAME = "L2_Parallelism_DeepSeekV4_PP2_Parity.sh"
DEEPSEEK_V4_EP2_PARITY_FILENAME = "L2_Parallelism_DeepSeekV4_EP2_Parity.sh"
QWEN3_5_MOE_PP2_PARITY_FILENAME = "L2_Parallelism_Qwen3_5MoE_PP2_Parity.sh"
QWEN3_5_DENSE_TP2_PARITY_FILENAME = "L2_Parallelism_Qwen3_5_Dense_TP2_Parity.sh"
MROPE_PP2_FILENAME = "L2_Parallelism_MRoPE_PP2.sh"
MROPE_PP2_CP2_FILENAME = "L2_Parallelism_MRoPE_PP2_CP2.sh"
MROPE_PP2_CP2_REQUIRED_GPUS = 4

PARITY_SCRIPTS = (
    GEMMA4_PP2_TP2_PARITY_FILENAME,
    DEEPSEEK_V4_PP2_PARITY_FILENAME,
    DEEPSEEK_V4_EP2_PARITY_FILENAME,
    QWEN3_5_MOE_PP2_PARITY_FILENAME,
    QWEN3_5_DENSE_TP2_PARITY_FILENAME,
)


def _run_parity_script(filename: str) -> AssertionError | None:
    """Run one parity script and return its failure instead of raising it."""
    try:
        run_test_script(TEST_FOLDER, filename)
    except AssertionError as error:
        return error
    return None


@pytest.fixture(scope="module")
def parity_failures() -> dict[str, AssertionError | None]:
    """Run the per-model parity scripts at the same time.

    Each script is a few torchrun launches of a small proxy, and most of its time is process
    start-up, so the scripts overlap instead of running one after another. Every test below
    reports the result of its own script.
    """
    with ThreadPoolExecutor(max_workers=len(PARITY_SCRIPTS)) as pool:
        return dict(zip(PARITY_SCRIPTS, pool.map(_run_parity_script, PARITY_SCRIPTS), strict=True))


def _assert_parity_passed(failures: dict[str, AssertionError | None], filename: str) -> None:
    failure = failures[filename]
    if failure is not None:
        raise failure


class TestParallelismParity:
    def test_pp_spawn_dataloader(self) -> None:
        """Train a sub-million-parameter model with PP2 and spawned workers."""
        run_test_script(TEST_FOLDER, "L2_Parallelism_PP_Dataloader.sh")

    def test_pp_grad_accum_parity(self):
        run_test_script(TEST_FOLDER, PP_GRAD_ACCUM_PARITY_FILENAME)

    def test_deepseek_v4_pp2_parity(self, parity_failures: dict[str, AssertionError | None]) -> None:
        _assert_parity_passed(parity_failures, DEEPSEEK_V4_PP2_PARITY_FILENAME)

    def test_deepseek_v4_ep2_parity(self, parity_failures: dict[str, AssertionError | None]) -> None:
        _assert_parity_passed(parity_failures, DEEPSEEK_V4_EP2_PARITY_FILENAME)

    def test_qwen3_5_moe_pp2_parity(self, parity_failures: dict[str, AssertionError | None]) -> None:
        _assert_parity_passed(parity_failures, QWEN3_5_MOE_PP2_PARITY_FILENAME)

    def test_qwen3_5_dense_tp2_parity(self, parity_failures: dict[str, AssertionError | None]) -> None:
        _assert_parity_passed(parity_failures, QWEN3_5_DENSE_TP2_PARITY_FILENAME)

    def test_gemma4_pp2_tp2_parity(self, parity_failures: dict[str, AssertionError | None]) -> None:
        _assert_parity_passed(parity_failures, GEMMA4_PP2_TP2_PARITY_FILENAME)

    def test_gemma4_kv_shared_activation_checkpointing(self):
        run_test_script(TEST_FOLDER, GEMMA4_KV_SHARED_AC_FILENAME)

    def test_mrope_pp2(self):
        """Every pipeline stage of Qwen3.5-MoE, Qwen3.5 and Qwen3-VL-MoE gets the image rows' mRoPE positions."""
        run_test_script(TEST_FOLDER, MROPE_PP2_FILENAME)

    @pytest.mark.skipif(
        torch.cuda.device_count() < MROPE_PP2_CP2_REQUIRED_GPUS,
        reason="requires 4 GPUs for PP=2 x CP=2; remove once parallelism CI runs on a 4-GPU runner",
    )
    def test_mrope_pp2_cp2(self):
        """Every pipeline stage gets context-parallel shards of the mRoPE positions, pp2 x cp2."""
        run_test_script(TEST_FOLDER, MROPE_PP2_CP2_FILENAME)
