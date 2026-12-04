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

import base64
import io
import os
import subprocess
import sys
import tempfile

import pytest
import torch
from PIL import Image
from transformers import AutoConfig, AutoModel, AutoTokenizer

from nemo_automodel.components.datasets.decision.gs1 import convert_gs1_line
from nemo_automodel.components.datasets.decision.records import question_targets
from nemo_automodel.components.loss.decision import DecisionLossConfig
from nemo_automodel.components.loss.decision_batch import DecisionTargets, QuestionLogits, assemble_decision_batch
from nemo_automodel.components.models.gs1.reader import GS1ReaderConfig


@pytest.mark.skipif(
    not os.getenv("GS1_TEST_MODEL"),
    reason="set GS1_TEST_MODEL to run the native checkpoint smoke test",
)
def test_native_checkpoint_reads_and_trains_through_the_decision_reader() -> None:
    model_id = os.environ["GS1_TEST_MODEL"]
    revision = os.getenv("GS1_TEST_REVISION")
    reader_config = GS1ReaderConfig()
    reader_config.prepare(model_id, revision)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    if os.getenv("GS1_TEST_CONFIG_ONLY") == "1":
        config = AutoConfig.from_pretrained(model_id, revision=revision, code_revision=revision, trust_remote_code=True)
        model = AutoModel.from_config(config, trust_remote_code=True, dtype=torch.float32)
    else:
        model = AutoModel.from_pretrained(
            model_id,
            revision=revision,
            code_revision=revision,
            trust_remote_code=True,
            dtype=torch.float32,
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    reader = reader_config.build(
        model, tokenizer, model_path=model_id, revision=revision, max_tokens=4096, peft=False, device=device
    )
    records = convert_gs1_line(
        {
            "request": {
                "id": "smoke",
                "state": "A refund was requested for order 123.",
                "questions": {
                    "refund": {
                        "type": "choice",
                        "instructions": "Should this request be refunded?",
                        "criteria": {"yes": "Approve refund", "no": "Reject refund"},
                    },
                    "priority": {
                        "type": "choice",
                        "instructions": "What is the request priority?",
                        "criteria": {"low": "Low", "medium": "Medium", "high": "High"},
                    },
                },
            },
            "targets": {
                "refund": {"candidate_ids": ["yes", "no"], "distribution": [0.7, 0.3]},
                "priority": {"candidate_ids": ["low", "medium", "high"], "distribution": [0.2, 0.5, 0.3]},
            },
        }
    )
    reads = [(record, reader.encode(record, next(iter(record["questions"])))) for record in records]
    assert all(read is not None for _, read in reads)
    png = io.BytesIO()
    Image.new("RGB", (64, 64)).save(png, format="PNG")
    image = {"type": "image", "image": "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()}
    (visual,) = convert_gs1_line(
        {
            "request": {
                "id": "visual",
                "state": [{"type": "text", "text": "Attached receipt:"}, image],
                "questions": {"flag": {"type": "noul", "instructions": "Is the receipt blank?"}},
            },
            "targets": {"flag": {"candidate_ids": ["false", "true"], "distribution": [0.1, 0.9]}},
        }
    )
    assert reader.encode(visual, "flag") is None  # an image state compiles to visual inputs, which reads do not pass

    model.eval()
    with torch.no_grad():
        for record, read in reads:
            logits = reader.logits(read)
            assert logits.dtype == torch.float32 and logits.shape == (len(read.labels),)
            assert torch.isfinite(logits).all()

    model.train()
    loss_fn = DecisionLossConfig(mode="sft", label_smoothing=0.0, brier_weight=1.0, ordinal_weight=0.0).build()
    for record, read in reads:
        targets = DecisionTargets.from_questions(
            record_ids=[record["id"]],
            questions=[question_targets(record, {read.question_id: read.labels})],
            device=device,
        )
        scores = QuestionLogits(record["id"], read.question_id, read.labels, reader.logits(read))
        batch = assemble_decision_batch(logits=[[scores]], targets=targets)
        loss, _ = loss_fn(batch.logits, batch.targets)
        loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())

    with tempfile.TemporaryDirectory(prefix="gs1-export-") as export_dir:
        model.save_pretrained(export_dir)
        tokenizer.save_pretrained(export_dir)
        reload_code = """
import sys
import torch
from nemo_automodel.components.models.gs1.compat import ensure_gs1_transformers_compat
ensure_gs1_transformers_compat()
from transformers import AutoModel
model = AutoModel.from_pretrained(sys.argv[1], trust_remote_code=True, dtype=torch.float32)
assert model.config.model_type == "gs1"
"""
        subprocess.run([sys.executable, "-c", reload_code, export_dir], check=True)
