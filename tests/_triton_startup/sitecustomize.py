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

"""Install the pytest policy in child interpreters and preserve their normal sitecustomize."""

import sys
from importlib.machinery import PathFinder
from importlib.util import module_from_spec
from pathlib import Path

from automodel_test_autotune import install

startup = Path(__file__).resolve().parent
original = PathFinder.find_spec(__name__, [entry for entry in sys.path if Path(entry).resolve() != startup])
if original is not None and original.loader is not None:
    module = module_from_spec(original)
    sys.modules[__name__] = module
    original.loader.exec_module(module)

install()
