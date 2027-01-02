# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate one prediction per Spider validation question against a local vLLM server."""

import argparse
import json
import logging
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LOG = logging.getLogger(__name__)


def _generate(prompt: str) -> str:
    body = {
        "model": "spider",
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "top_p": 1,
        "seed": 23,
        "return_token_ids": True,
        "max_tokens": 256,
    }
    request = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=1200) as response:
        return response.read().decode()


def _normalize(query: str) -> str:
    return " ".join(query.lower().split()).rstrip(";").strip()


def _prediction(answer: str, finish_reason: str) -> str:
    """Keep the entire reply on one line, reserving a row for invalid answers."""
    if finish_reason == "length":
        return "__invalid_prediction__"
    if finish_reason != "stop":
        raise RuntimeError(f"Unexpected finish reason {finish_reason}")
    # The evaluator expects a single line. Flattening a comment or a quoted
    # value can turn a bad query into a different, executable statement.
    answer = answer.strip()
    protected = re.finditer(r"""'[^']*'|"[^"]*"|`[^`]*`|\[[^\]]*\]|--[^\r\n]*[\r\n]|/\*.*?\*/""", answer, re.S)
    if any(re.search(r"[\r\n\t]", match[0]) for match in protected):
        return "__invalid_prediction__"
    line = re.sub(r"[\r\n\t]", " ", answer)
    return line or "__invalid_prediction__"


def main() -> None:
    """Save responses, ordered SQL predictions and the normalized string-match count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for this model's evaluation")
    args = parser.parse_args()
    rows = [json.loads(line)["messages"] for line in Path("data/spider/validation.jsonl").read_text().splitlines()]
    if len(rows) != 1034:
        raise ValueError(f"Expected all 1034 Spider validation rows, got {len(rows)}")
    args.output.mkdir(parents=True, exist_ok=False)
    exact = truncated = 0
    with (
        ThreadPoolExecutor(max_workers=32) as pool,
        (args.output / "responses.jsonl").open("w", encoding="utf-8") as raw,
        (args.output / "predictions.sql").open("w", encoding="utf-8") as predictions,
    ):
        responses = pool.map(_generate, (messages[0]["content"] for messages in rows))
        for i, (messages, response) in enumerate(zip(rows, responses, strict=True), start=1):
            result = json.loads(response)
            print(json.dumps(result, ensure_ascii=False), file=raw)
            choice = result["choices"][0]
            line = _prediction(choice["message"]["content"] or "", choice["finish_reason"])
            truncated += choice["finish_reason"] == "length"
            exact += _normalize(line) == _normalize(messages[1]["content"])
            print(line, file=predictions)
            if i % 100 == 0:
                raw.flush()
                predictions.flush()
                LOG.info("Completed %d questions", i)
    counts = {"questions": len(rows), "normalized_matches": exact, "truncated": truncated}
    (args.output / "counts.json").write_text(json.dumps(counts) + "\n", encoding="utf-8")
    LOG.info("Questions %d, normalized matches %d, truncated %d", len(rows), exact, truncated)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
