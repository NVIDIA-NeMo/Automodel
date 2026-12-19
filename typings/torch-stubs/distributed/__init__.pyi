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

import sys
from typing import Literal

from torch._C._distributed_c10d import FileStore as FileStore
from torch._C._distributed_c10d import ProcessGroupNCCL as ProcessGroupNCCL
from torch.distributed.device_mesh import DeviceMesh as DeviceMesh
from torch.distributed.device_mesh import init_device_mesh as init_device_mesh
from torch.distributed.distributed_c10d import *
from torch.distributed.distributed_c10d import _all_gather_base as _all_gather_base

if sys.platform != "win32":
    from torch._C._distributed_c10d import HashStore as HashStore

def is_available() -> Literal[True]: ...
