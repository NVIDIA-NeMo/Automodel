# Dependency typing overlays

`torch-stubs` is a partial PEP 561 stub package. Only the
`torch.distributed` package initializer is overridden; other Torch modules and
all collective signatures still come from the installed PyTorch version.

PyTorch conditionally exports distributed APIs when `is_available()` is true.
The type checker cannot evaluate that build-time condition, so enabling
`possibly-missing-attribute` otherwise reports valid distributed calls.
AutoModel's type-check environment requires a distributed-enabled PyTorch build;
`tools/check_types.py` verifies this requirement before checking source files.
The overlay reexports the underlying typed definitions without duplicating
signatures or changing runtime imports. `HashStore` remains platform-dependent.
The overlay also models the CUDA build used by NCCL-specific code. Distributed
support alone does not guarantee NCCL availability at runtime.

Remove this overlay when the minimum supported PyTorch version exposes these
exports unconditionally to type checkers, or ty can infer their availability
from the supported build. Keep the negative type-check probes passing when
updating either dependency.
