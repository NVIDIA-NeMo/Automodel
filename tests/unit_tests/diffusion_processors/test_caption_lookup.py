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

"""Each media file is encoded with its own caption, also when directories reuse filenames."""

import json

import pytest

pytest.importorskip("cv2")

from tools.diffusion import preprocessing_multiprocess as pm
from tools.diffusion.processors.caption_loaders import get_caption_loader


def _write_captions(directory, caption_format, name, caption):
    entry = {"file_name": name, "caption": caption}
    if caption_format == "sidecar":
        (directory / name).with_suffix(".json").write_text(json.dumps(entry))
    elif caption_format == "meta_json":
        (directory / "meta.json").write_text(json.dumps([entry]))
    else:
        (directory / "0001_internvl.json").write_text(json.dumps(entry) + "\n")


@pytest.mark.parametrize("caption_format", ["sidecar", "meta_json", "jsonl"])
@pytest.mark.parametrize("media_type", ["image", "video"])
def test_same_filename_in_two_directories_keeps_its_own_caption(tmp_path, monkeypatch, caption_format, media_type):
    name = "0001.png" if media_type == "image" else "0001.mp4"
    for subdir in ("cats", "dogs"):
        (tmp_path / subdir).mkdir()
        (tmp_path / subdir / name).touch()
        _write_captions(tmp_path / subdir, caption_format, name, f"a video of {subdir}")

    files = pm._get_media_files(tmp_path, pm.IMAGE_EXTENSIONS | pm.VIDEO_EXTENSIONS)
    captions = get_caption_loader(caption_format).load_captions(files, "caption")

    monkeypatch.setattr(pm, "_init_worker", lambda *args: None)
    monkeypatch.setattr(pm, "_init_video_worker", lambda *args: None)
    monkeypatch.setattr(pm, "_process_image", lambda args: (args[0], args[3]))
    monkeypatch.setattr(pm, "_process_video", lambda args: [(args[0], args[2])])
    if media_type == "image":
        encoded = pm._process_shard_on_gpu(0, files, "out", "flux", "model", False, captions, 0)
    else:
        encoded = pm._process_video_shard_on_gpu(0, files, "out", "wan", "model", captions, 0, {})

    assert dict(encoded) == {
        str(tmp_path / "cats" / name): "a video of cats",
        str(tmp_path / "dogs" / name): "a video of dogs",
    }
