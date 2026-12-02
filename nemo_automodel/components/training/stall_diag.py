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

"""Per-step stall diagnostics for a throughput investigation (diagnostic branch, not for main).

On by default here; ``AUTOMODEL_STALL_DIAG=0`` turns it off. For every training step, each rank records:

- Triton JIT compiles: ``JITFunction._do_compile`` calls that take at least 0.2 s, with the kernel
  name and its specialization attributes;
- Triton autotuning: ``Autotuner.run`` calls that take at least 0.2 s or add a cache key;
- CuTe DSL compiles (``cutlass.cute.compile``) with the kernel class;
- TorchDynamo recompile reasons (``torch._logging.set_logs(recompiles=True)``);
- new TorchDynamo graphs (``torch._dynamo.utils.counters["stats"]["unique_graphs"]``);
- new HybridEP JIT ``.so`` files in this process's DeepEP JIT directory;
- the wait between the end of the previous step and the arrival of this step's micro-batches;
- a sample of the main thread's Python stack every ``AUTOMODEL_STALL_DIAG_SAMPLE_S`` seconds
  (default 0.5), tagged by the library it is in, plus the longest gap between samples (time
  the main thread held the GIL).

Rank 0 prints one timing line per step. Every rank prints its compile events and, for a step
longer than ``AUTOMODEL_STALL_DIAG_SLOW_S`` seconds (default 21), its stack-sample summary.
All lines start with ``[stall-diag]``.
"""

import collections
import logging
import os
import pwd
import sys
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

_ENABLED = os.environ.get("AUTOMODEL_STALL_DIAG", "1") != "0"
_SLOW_S = float(os.environ.get("AUTOMODEL_STALL_DIAG_SLOW_S", "21"))
_SAMPLE_S = float(os.environ.get("AUTOMODEL_STALL_DIAG_SAMPLE_S", "0.5"))
_COMPILE_MIN_S = 0.2
_MAX_EVENTS_PRINTED = 12

# Stack-sample tags, checked from the innermost frame outward; the first match names the sample.
_TAGS = (
    ("/triton/compiler/", "triton.compile"),
    ("/triton/runtime/autotuner.py", "triton.autotune"),
    ("/triton/runtime/jit.py", "triton.jit"),
    ("/cutlass/", "cutlass"),
    ("/torch/_inductor/", "inductor"),
    ("/torch/_dynamo/", "dynamo"),
    ("/deep_ep/", "deep_ep"),
    ("/torch/utils/data/", "dataloader"),
    ("/torchdata/", "dataloader"),
    ("subprocess.py", "subprocess"),
    ("/cudnn/", "cudnn_frontend"),
    ("/fla/", "fla"),
    ("/cut_cross_entropy/", "cce"),
    ("/torch/distributed/", "torch.distributed"),
)

_lock = threading.Lock()
_events: list[tuple[str, str, float, str]] = []
_state: dict[str, Any] = {"installed": False}


def _rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _emit(msg: str) -> None:
    sys.stdout.write(f"[stall-diag] rank={_rank()} {msg}\n")
    sys.stdout.flush()


def _record(kind: str, name: str, seconds: float, detail: str = "") -> None:
    with _lock:
        _events.append((kind, name, seconds, detail))


def _short(path: str) -> str:
    for marker in ("site-packages/", "dist-packages/", "nemo_automodel/"):
        idx = path.rfind(marker)
        if idx >= 0:
            return path[idx + len(marker) :]
    return os.path.basename(path)


def _patch_triton() -> str:
    try:
        from triton.runtime.jit import JITFunction
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"triton=unavailable({type(exc).__name__})"
    orig = getattr(JITFunction, "_do_compile", None)
    if orig is None:
        return "triton=no-_do_compile"

    # Triton 3.6-3.9: _do_compile(self, key, signature, device, constexprs, options, attrs, warmup).
    def _do_compile(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            return orig(self, *args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            if elapsed >= _COMPILE_MIN_S:
                name = getattr(self, "__name__", None) or getattr(getattr(self, "fn", None), "__name__", "?")
                constexprs = args[3] if len(args) > 3 else kwargs.get("constexprs")
                attrs = args[5] if len(args) > 5 else kwargs.get("attrs")
                try:
                    const = {k: v for k, v in dict(constexprs or {}).items() if not callable(v)}
                except Exception:  # pragma: no cover - diagnostic only
                    const = constexprs
                _record("triton", str(name), elapsed, f"attrs={str(attrs)[:240]} constexprs={str(const)[:240]}")

    JITFunction._do_compile = _do_compile
    return "triton=patched"


def _patch_autotuner() -> str:
    try:
        from triton.runtime.autotuner import Autotuner
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"autotuner=unavailable({type(exc).__name__})"
    orig = Autotuner.run

    def run(self, *args, **kwargs):
        before = len(getattr(self, "cache", None) or {})
        start = time.perf_counter()
        try:
            return orig(self, *args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            cache = getattr(self, "cache", None) or {}
            if elapsed >= _COMPILE_MIN_S or len(cache) > before:
                name = getattr(getattr(self, "base_fn", None), "__name__", "?")
                new_keys = list(cache)[before:]
                _record("autotune", str(name), elapsed, f"new_keys={str(new_keys)[:240]}")

    Autotuner.run = run
    return "autotuner=patched"


def _enable_recompile_logs() -> str:
    try:
        import torch._logging

        torch._logging.set_logs(recompiles=True)
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"recompile_logs=unavailable({type(exc).__name__})"
    return "recompile_logs=on"


class _TimedCuteCompile:
    """Wraps ``cutlass.cute.compile``; subscripted variants pass through untimed."""

    def __init__(self, orig: Any) -> None:
        self._orig = orig

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return self._orig(*args, **kwargs)
        finally:
            target = args[0] if args else None
            name = getattr(target, "__qualname__", None) or type(target).__name__
            _record("cute", str(name), time.perf_counter() - start)

    def __getitem__(self, item: Any) -> Any:
        return self._orig[item]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig, name)


def _patch_cute() -> str:
    try:
        import cutlass.cute as cute
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"cute=unavailable({type(exc).__name__})"
    if not isinstance(cute.compile, _TimedCuteCompile):
        cute.compile = _TimedCuteCompile(cute.compile)
    return "cute=patched"


def _hybridep_jit_dir() -> str:
    base = os.environ.get("HYBRID_EP_CACHE_DIR")
    if not base:
        try:
            base = pwd.getpwuid(os.getuid()).pw_dir
        except KeyError:
            base = ""
    return os.path.join(base or "/tmp", ".deepep", "hybrid_ep", "jit", f"proc-{os.getpid()}")


def _hybridep_sos() -> set[str]:
    try:
        return {name for name in os.listdir(_hybridep_jit_dir()) if name.endswith(".so")}
    except OSError:
        return set()


def _dynamo_graphs() -> int:
    try:
        from torch._dynamo.utils import counters

        return int(counters["stats"]["unique_graphs"])
    except Exception:  # pragma: no cover - diagnostic only
        return -1


def _sample_tag(frame: Any) -> tuple[str, str]:
    """Return (tag, innermost frames) for one main-thread stack sample."""
    frames = []
    tag = None
    depth = 0
    while frame is not None and depth < 200:
        filename = frame.f_code.co_filename
        if len(frames) < 6:
            frames.append(f"{_short(filename)}:{frame.f_code.co_name}:{frame.f_lineno}")
        if tag is None:
            for marker, name in _TAGS:
                if marker in filename:
                    tag = name
                    break
        frame = frame.f_back
        depth += 1
    innermost = " < ".join(frames)
    return tag or (frames[0].rsplit(":", 1)[0] if frames else "?"), innermost


class _Sampler(threading.Thread):
    def __init__(self, main_ident: int) -> None:
        super().__init__(name="stall-diag-sampler", daemon=True)
        self._main_ident = main_ident
        self._lock = threading.Lock()
        self._reset()

    def _reset(self) -> None:
        self._tags: collections.Counter[str] = collections.Counter()
        self._example: dict[str, str] = {}
        self._count = 0
        self._max_gap = 0.0
        self._gap_where = ""

    def run(self) -> None:
        last = time.perf_counter()
        while True:
            time.sleep(_SAMPLE_S)
            now = time.perf_counter()
            frame = sys._current_frames().get(self._main_ident)
            tag, innermost = _sample_tag(frame)
            with self._lock:
                self._tags[tag] += 1
                self._example.setdefault(tag, innermost)
                self._count += 1
                gap = now - last - _SAMPLE_S
                if gap > self._max_gap:
                    self._max_gap, self._gap_where = gap, innermost
            last = now

    def drain(self) -> tuple[collections.Counter[str], dict[str, str], int, float, str]:
        with self._lock:
            out = (self._tags, self._example, self._count, self._max_gap, self._gap_where)
            self._reset()
        return out


def install() -> None:
    """Patch the compile entry points and start the stack sampler. Call once before the training loop."""
    if not _ENABLED or _state["installed"]:
        return
    statuses = [_patch_triton(), _patch_autotuner(), _patch_cute(), _enable_recompile_logs()]
    sampler = _Sampler(threading.main_thread().ident)
    sampler.start()
    now = time.perf_counter()
    _state.update(
        installed=True,
        sampler=sampler,
        last_done=now,
        ready=now,
        step=None,
        graphs=_dynamo_graphs(),
        sos=_hybridep_sos(),
    )
    if int(os.environ.get("LOCAL_RANK", "0")) == 0 or any("unavailable" in s or "no-" in s for s in statuses):
        _emit(
            f"installed {' '.join(statuses)} slow_s={_SLOW_S} sample_s={_SAMPLE_S} "
            f"hybridep_dir={_hybridep_jit_dir()} pid={os.getpid()}"
        )


def on_batches_ready(step: int) -> None:
    """Mark that this step's micro-batches arrived (the end of the data wait)."""
    if not _state["installed"]:
        return
    _state["ready"] = time.perf_counter()
    _state["step"] = step


def on_step_done(step: int) -> None:
    """Close the step's window: print the timings, the compile events and, for a slow step, the stack samples."""
    if not _state["installed"]:
        return
    now = time.perf_counter()
    total = now - _state["last_done"]
    data_wait = _state["ready"] - _state["last_done"]
    compute = now - _state["ready"]
    _state["last_done"] = now

    with _lock:
        events = list(_events)
        _events.clear()
    graphs = _dynamo_graphs()
    new_graphs = graphs - _state["graphs"] if graphs >= 0 and _state["graphs"] >= 0 else 0
    _state["graphs"] = graphs
    sos = _hybridep_sos()
    new_sos = sorted(sos - _state["sos"])
    _state["sos"] = sos
    tags, examples, samples, max_gap, gap_where = _state["sampler"].drain()

    # Autotuner.run's time includes the JIT compiles it triggers, which are also recorded on their own.
    compile_s = sum(seconds for kind, _, seconds, _ in events if kind != "autotune")
    if step == 0 and int(os.environ.get("LOCAL_RANK", "0")) < 2:
        # Inductor sets a per-GPU TRITON_CACHE_DIR on its first kernel unless one is already set.
        _emit(f"step=0 triton_cache_dir={os.environ.get('TRITON_CACHE_DIR')}")
    if _rank() == 0:
        _emit(
            f"step={step} total={total:.2f}s data_wait={data_wait:.2f}s compute={compute:.2f}s "
            f"compile_events={len(events)} compile_s={compile_s:.2f} new_graphs={new_graphs} "
            f"new_hybridep_so={len(new_sos)}"
        )
    if events or new_graphs or new_sos:
        per_kind: dict[str, list[float]] = collections.defaultdict(list)
        for kind, _, seconds, _ in events:
            per_kind[kind].append(seconds)
        kinds = " ".join(f"{k}:{len(v)}x/{sum(v):.2f}s" for k, v in sorted(per_kind.items()))
        _emit(
            f"step={step} compiles {kinds or '-'} new_graphs={new_graphs} new_hybridep_so={new_sos} total={total:.2f}s"
        )
        for kind, name, seconds, detail in sorted(events, key=lambda e: -e[2])[:_MAX_EVENTS_PRINTED]:
            _emit(f"step={step} compile {kind} {name} {seconds:.2f}s {detail}")
    if total > _SLOW_S:
        top = ", ".join(f"{tag}={count}" for tag, count in tags.most_common(6))
        _emit(
            f"step={step} slow total={total:.2f}s data_wait={data_wait:.2f}s compute={compute:.2f}s "
            f"samples={samples} [{top}] max_gap={max_gap:.2f}s at {gap_where}"
        )
        for tag, _ in tags.most_common(3):
            _emit(f"step={step} sample {tag}: {examples.get(tag, '')}")
