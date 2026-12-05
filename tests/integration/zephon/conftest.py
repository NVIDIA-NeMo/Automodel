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

"""Local rendezvous and checkpoint coordination for distributed Zephon tests."""

import sys
from datetime import timedelta

import pytest
import torch.distributed as dist


@pytest.fixture(scope="session")
def zephon_checkpoint_store() -> dist.TCPStore:
    """Keep one parent-owned listener available to Zephon workers across tests."""
    return dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False, timeout=timedelta(seconds=30))


@pytest.fixture
def distributed_environment(monkeypatch: pytest.MonkeyPatch, zephon_checkpoint_store: dist.TCPStore) -> str:
    """Set worker environment and return a shared checkpoint endpoint."""
    # Free-threaded Python currently needs the GIL for local Gloo startup.
    monkeypatch.setenv("PYTHON_GIL", "1")
    if sys.platform == "darwin":
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(zephon_checkpoint_store.port))
    return f"torch://127.0.0.1:{zephon_checkpoint_store.port}"
