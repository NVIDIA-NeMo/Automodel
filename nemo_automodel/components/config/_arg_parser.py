# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
from typing import Any

from nemo_automodel.components.config.loader import ConfigNode, load_yaml_config, translate_value


def parse_cli_argv(default_cfg_path: str | None = None, argv: list[str] | None = None) -> tuple[str, list[str]]:
    """
    Parses CLI args, pulls out --config and collects other --dotted.path options.

    Args:
        default_cfg_path (str, optional): Default config (yaml) path. Defaults to None.
        argv (list[str], optional): Argument list to parse. Defaults to ``sys.argv[1:]``.

    Raises:
        ValueError: if there's no --config and cfg_path = None
        ValueError: if there's --config but not yaml file passed

    Returns:
        (str, list[str]): the config path along with the config overrides.
    """
    if argv is None:
        argv = sys.argv[1:]
    overrides = []
    i = 0
    cfg_path = default_cfg_path
    while i < len(argv):
        tok = argv[i]

        # --config or -c
        if tok in ("--config", "-c"):
            if i + 1 >= len(argv):
                raise ValueError("Expected a path after --config")
            cfg_path = argv[i + 1]
            i += 2
            continue

        # --config=<path>
        if tok.startswith("--config="):
            cfg_path = tok.split("=", 1)[1]
            if not cfg_path:
                raise ValueError("Expected a path after --config")
            i += 1
            continue

        # any other --option or --dotted.path
        if tok.startswith("--"):
            key = tok.lstrip("-")
            # case A) --key=val
            if "=" in key:
                overrides.append(f"{key}")
                i += 1
            else:
                # case B) --key val
                # if next token exists and isn't another --..., take it as the value
                if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                    val = argv[i + 1]
                    overrides.append(f"{key}={val}")
                    i += 2
                else:
                    # case C) bare --flag => True
                    overrides.append(f"{key}=True")
                    i += 1
            continue

        # anything else we skip
        i += 1

    if not cfg_path:
        raise ValueError("You must specify --config <path>")
    return cfg_path, overrides


def parse_args_and_load_config(default_cfg_path: str | None = None, argv: list[str] | None = None) -> ConfigNode:
    """
    Load YAML and apply CLI overrides, including the opt-in benchmark switch.

    ``benchmark: true`` in the YAML runs the recipe as its performance benchmark. ``--benchmark`` is the same key
    on the command line, so ``--benchmark``, ``--benchmark true`` and ``--benchmark false`` override the YAML.
    Benchmark defaults come from ``ci.perf_testing`` and the Core Models measurement budget. Explicit dotted CLI
    overrides take precedence over those defaults.

    Args:
        default_cfg_path: Default YAML configuration path.
        argv: Explicit arguments, or ``sys.argv[1:]`` when omitted.

    Returns:
        Loaded configuration with benchmark defaults and explicit overrides applied.

    Raises:
        ValueError: If the benchmark switch is not a boolean, ``--benchmark`` targets a legacy benchmarking
            recipe, or ``ci.perf_testing`` is invalid for a benchmark run.
    """
    cfg_path, overrides = parse_cli_argv(default_cfg_path, argv=argv)
    print(f"cfg-path: {cfg_path}")
    # load the base YAML
    cfg = load_yaml_config(cfg_path)

    apply_config_overrides(cfg, overrides)
    return cfg


def _has_env_reference(value: Any) -> bool:
    if isinstance(value, ConfigNode):
        return any(_has_env_reference(item) for item in value.to_dict().values())
    if isinstance(value, dict):
        return any(_has_env_reference(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return any(_has_env_reference(item) for item in value)
    return isinstance(value, str) and "$" in value


def apply_config_overrides(cfg: ConfigNode, overrides: list[str], *, defer_env: bool = False) -> bool:
    """Apply recipe overrides and runtime switches to a loaded config.

    Args:
        cfg: Configuration to update in place.
        overrides: Normalized key=value overrides from parse_cli_argv.
        defer_env: Leave runtime switches containing unresolved environment references untouched in a static preview.

    Returns:
        Whether benchmark defaults require runtime resolution.
    """
    # A mapping under `benchmark` is the section of the deprecated benchmarking recipes, not the switch.
    legacy_benchmark_section = isinstance(cfg.get("benchmark"), ConfigNode)
    explicit_keys: set[str] = set()
    # Apply explicit overrides before reading performance metadata, so callers may
    # opt into validation or change the fake-gate choice on the command line too.
    for kv in overrides:
        dotted, val_str = kv.split("=", 1)
        if dotted == "benchmark" and legacy_benchmark_section:
            raise ValueError(
                "--benchmark runs a training recipe as its performance benchmark, but this YAML's `benchmark` "
                "section belongs to a deprecated benchmarking recipe; launch its canonical training recipe "
                "(examples/llm_benchmark/README.md) instead"
            )
        cfg.set_by_dotted(dotted, translate_value(val_str))
        explicit_keys.add(dotted)

    benchmark = cfg.get("benchmark", False)
    benchmark_deferred = defer_env and (
        isinstance(benchmark, str)
        and _has_env_reference(benchmark)
        or benchmark is True
        and _has_env_reference(cfg.get("ci.perf_testing"))
    )
    if not benchmark_deferred and _resolve_benchmark_switch(cfg):
        _apply_benchmark_overrides(cfg, explicit_keys=explicit_keys)

    # Resolve the optional logger toggles after overrides, preserving unresolved
    # environment references during a static preview.
    for section in ("wandb", "trackio"):
        if not defer_env or not _has_env_reference(cfg.get(f"{section}.enable")):
            _resolve_logger_enable(cfg, section)

    return benchmark_deferred


def _resolve_benchmark_switch(cfg: ConfigNode) -> bool:
    """Return whether the top-level ``benchmark`` switch is on, and remove it from ``cfg`` when it is off.

    An on switch stays in ``cfg`` as ``benchmark: true``: the training recipe reads it to summarize the run.

    Args:
        cfg: Loaded configuration after the command-line overrides, updated in place.

    Returns:
        Whether to run the recipe as its performance benchmark. A missing switch is off, and a mapping under
        ``benchmark`` (the section of the deprecated benchmarking recipes) stays in place and is not a switch.

    Raises:
        ValueError: If ``benchmark`` is neither a boolean nor a mapping.
    """
    switch = cfg.get("benchmark", False)
    if isinstance(switch, ConfigNode):
        return False
    if not isinstance(switch, bool):
        raise ValueError(f"benchmark must be true or false, got {switch!r}")
    if not switch:
        cfg.__dict__.pop("benchmark", None)
    return switch


# Performance-only MoE switches. Each one sets the ``BackendConfig`` field of the same name. ``BackendConfig``
# enforces their requirements: ``benchmark_static_routing`` needs the balanced gate without noise, and
# ``dispatcher_equal_token_counts`` needs the HybridEP dispatcher.
_PERF_BACKEND_KEYS = (
    "fake_balanced_gate",
    "fake_gate_noise",
    "benchmark_static_routing",
    "dispatcher_equal_token_counts",
)
# Not overrides: ``schedule`` and ``time`` place the Core Models job, ``warmup_steps`` is the number of leading
# steps that the reported averages (Core Models' and the recipe's own summary) leave out, and ``json_output_path``
# is where a benchmark run writes its summary.
_PERF_MEASUREMENT_KEYS = ("schedule", "time", "warmup_steps", "json_output_path")


def _apply_benchmark_overrides(cfg: ConfigNode, *, explicit_keys: set[str]) -> None:
    """Apply performance measurement defaults without replacing canonical workload settings.

    Args:
        cfg: Loaded configuration, updated in place at the shared YAML boundary.
        explicit_keys: Dotted CLI settings that must retain their explicit values.

    Raises:
        ValueError: If ``ci.perf_testing`` is missing, malformed, or contains unsupported settings.
    """
    perf = cfg.get("ci.perf_testing")
    if not isinstance(perf, ConfigNode):
        raise ValueError("--benchmark requires a ci.perf_testing mapping in the canonical training YAML")
    unknown = set(perf.to_yaml_dict()) - {*_PERF_MEASUREMENT_KEYS, "validation", *_PERF_BACKEND_KEYS}
    if unknown:
        raise ValueError(f"ci.perf_testing contains unsupported settings: {sorted(unknown)}")
    for key in ("fake_balanced_gate", "benchmark_static_routing", "dispatcher_equal_token_counts", "validation"):
        if key in perf and not isinstance(perf.get(key), bool):
            raise ValueError(f"ci.perf_testing.{key} must be a boolean")
    # bool is a subclass of int, so it is rejected explicitly in both numeric checks.
    noise = perf.get("fake_gate_noise", 0.0)
    if isinstance(noise, bool) or not isinstance(noise, (int, float)) or not 0.0 <= noise <= 1.0:
        raise ValueError(f"ci.perf_testing.fake_gate_noise must be a number from 0 to 1, got {noise!r}")
    warmup_steps = perf.get("warmup_steps", 0)
    if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int) or warmup_steps < 0:
        raise ValueError(f"ci.perf_testing.warmup_steps must be a non-negative integer, got {warmup_steps!r}")
    json_output_path = perf.get("json_output_path")
    if "json_output_path" in perf and (not isinstance(json_output_path, str) or not json_output_path):
        raise ValueError(f"ci.perf_testing.json_output_path must be a file path, got {json_output_path!r}")

    defaults: dict[str, bool | int | float | None] = {
        "checkpoint.enabled": False,
        "step_scheduler.max_steps": 50,
        "step_scheduler.num_epochs": None,
    }
    if not perf.get("validation", False):
        defaults["step_scheduler.val_every_steps"] = None
        defaults["step_scheduler.validate_on_checkpoint"] = False
    for key in _PERF_BACKEND_KEYS:
        if key in perf:
            defaults[f"model.backend.{key}"] = perf.get(key)
    for key, value in defaults.items():
        if not any(key == explicit or key.startswith(explicit + ".") for explicit in explicit_keys):
            cfg.set_by_dotted(key, value)


def _resolve_logger_enable(cfg: ConfigNode, section: str) -> None:
    """Apply the optional ``<section>.enable`` toggle of a logger section in place.

    A present ``wandb:`` / ``trackio:`` block enables that logger by default
    (backward compatible). Setting ``enable: false`` disables it: the whole
    section is dropped so every downstream presence check
    (``cfg.wandb``, ``cfg.get("wandb")``, ``hasattr(cfg, "wandb")``) consistently
    sees it as absent. The flag itself is always stripped so it is never
    forwarded to ``wandb.init()`` / ``trackio.init()`` as an unknown keyword argument.

    Args:
        cfg: The loaded recipe configuration. Mutated in place.
        section: Logger section name, ``"wandb"`` or ``"trackio"``.
    """
    node = cfg.get(section, None)
    if not isinstance(node, ConfigNode):
        return
    enabled = bool(node.get("enable", True))
    node.__dict__.pop("enable", None)
    if not enabled:
        cfg.__dict__.pop(section, None)
