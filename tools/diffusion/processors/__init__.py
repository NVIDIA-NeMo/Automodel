# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

from .base import BaseModelProcessor
from .base_video import BaseVideoProcessor
from .caption_loaders import (
    CaptionLoader,
    CaptionLoadingStats,
    JSONLCaptionLoader,
    JSONSidecarCaptionLoader,
    MetaJSONCaptionLoader,
    get_caption_loader,
)
from .flux import FluxProcessor
from .flux2 import Flux2Processor
from .flux3 import Flux3Processor
from .flux3_image_edit import Flux3ImageEditProcessor
from .hunyuan import HunyuanVideoProcessor
from .hunyuan_image3 import HunyuanImage3Processor
from .ltx2 import LTX2Processor, LTX25Processor
from .qwen_image import QwenImageProcessor
from .qwen_image_21 import QwenImage21Processor
from .qwen_image_edit import QwenImageEditProcessor
from .registry import ProcessorRegistry
from .wan import Wan22Processor, WanProcessor

__all__ = [
    # Base classes
    "BaseModelProcessor",
    "BaseVideoProcessor",
    # Registry
    "ProcessorRegistry",
    # Image processors
    "FluxProcessor",
    "Flux2Processor",
    "HunyuanImage3Processor",
    "Flux3Processor",
    "Flux3ImageEditProcessor",
    "QwenImageProcessor",
    "QwenImage21Processor",
    "QwenImageEditProcessor",
    # Video processors
    "WanProcessor",
    "Wan22Processor",
    "HunyuanVideoProcessor",
    "LTX2Processor",
    "LTX25Processor",
    # Caption loaders
    "CaptionLoader",
    "CaptionLoadingStats",
    "JSONSidecarCaptionLoader",
    "MetaJSONCaptionLoader",
    "JSONLCaptionLoader",
    "get_caption_loader",
]
